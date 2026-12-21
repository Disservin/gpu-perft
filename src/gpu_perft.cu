#include "chess.hpp"
#include "chess_bulk.hpp"
#include "chess_position.hpp"
#include <chrono>
#include <iostream>

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <algorithm>
#include <exception>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace gpu_perft {

namespace {

void check_cuda(cudaError_t error, const char *what) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(error));
  }
}
void initialize_device_slider_tables() {
  Lines lines[64]{};
  Bitboard knights[64]{};
  for (int i = 0; i < 64; ++i) {
    knights[i] = knight_attacks_parallel(bit(i));
    for (int j = 0; j < 64; ++j) {
      if (i == j)
        continue;
      int dx = i % 8 - j % 8, dy = i / 8 - j / 8;
      if (!dy)
        lines[i].rank |= bit(j);
      if (!dx)
        lines[i].file |= bit(j);
      if (dx == dy)
        lines[i].diagonal |= bit(j);
      if (dx == -dy)
        lines[i].anti |= bit(j);
    }
  }
  check_cuda(cudaMemcpyToSymbol(g_knight, knights, sizeof(knights)),
             "upload knight masks");
  check_cuda(cudaMemcpyToSymbol(g_lines, lines, sizeof(lines)),
             "upload attack masks");
}

} // namespace

std::vector<DeviceInfo> query_devices() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess)
    return {};
  std::vector<DeviceInfo> devices(count);
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, i) != cudaSuccess)
      continue;
    DeviceInfo &info = devices[i];
    info.available = true;
    info.name = prop.name;
    info.major = prop.major;
    info.minor = prop.minor;
    info.global_mem_bytes = prop.totalGlobalMem;
    int clock = 0;
    if (cudaDeviceGetAttribute(&clock, cudaDevAttrClockRate, i) != cudaSuccess ||
        clock <= 0)
      clock = 1;
    info.speed = double(prop.multiProcessorCount) * clock;
  }
  return devices;
}

namespace {
// Two 16-bit moves per bank word. Each lane owns one column.
// Rare high-mobility boards replay generation for the next window.
struct Window {
  unsigned *words;
  unsigned first;
  struct Writer {
    unsigned *words;
    unsigned index;
    __device__ void operator=(Move m) {
      if (index < 64) {
        unsigned &word = words[(index >> 1) * blockDim.x];
        word =
            (index & 1) ? word | (unsigned(m.value) << 16) : unsigned(m.value);
      }
    }
  };
  __device__ Writer operator[](unsigned index) const {
    return {words, index - first};
  }
  __device__ Move get(unsigned j) const {
    return Move(words[((j - first) >> 1) * blockDim.x] >> ((j & 1) * 16));
  }
};

// Every lane participates, including padding lanes in the last warp.
__global__ void expand_standard(const Position *input, unsigned n,
                                Position *output, unsigned capacity,
                                unsigned *size) {
  unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  unsigned lane = threadIdx.x % 32;
  Move moves[kMaxMoves];
  Board board{};
  unsigned count = 0, root = 0;
  if (i < n) {
    auto p = input[i];
    root = p.root;
    board = p.unpack();
    count = generate_legal_moves(board, moves);
  }
  unsigned prefix = count;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    unsigned x = __shfl_up_sync(0xffffffff, prefix, d);
    if (lane >= d)
      prefix += x;
  }
  unsigned base = 0;
  if (lane == 31)
    base = atomicAdd(size, prefix);
  base = __shfl_sync(0xffffffff, base, 31);
  if (base + prefix > capacity)
    return;
  for (unsigned j = 0; j < count; ++j)
    output[base + prefix - count + j] =
        Position::pack(make_move(board, moves[j]), root);
}

// Queue items hold an 18-bit parent index and a 14-bit move. Captures need no
// mark because advance() always clears the destination. A promotion stores its
// piece in the destination rank, which is known to be the last one.
struct QueuedMove {
  static constexpr unsigned parent_bits = 18;
  static constexpr unsigned special = 1u << 12, promotion = 2u << 12;
  __device__ __forceinline__ static unsigned pack(unsigned parent, Move m) {
    unsigned code = m.value & 0xfff;
    if (m.is_promotion())
      code = (code & 0x1ff) | promotion |
             (unsigned(m.promotion_piece() - Knight) << 9);
    else if (m.kind() != MoveQuiet && m.kind() != MoveCapture)
      code |= special;
    return (parent << 14) | code;
  }
  __device__ __forceinline__ static Move move(unsigned item) {
    const unsigned squares = item & 0xfff;
    if (item & promotion)
      return Move((squares & 0x1ff) | (7u << 9) |
                  ((MovePromoKnight + (squares >> 9)) << 12));
    if (!(item & special))
      return Move(squares);
    const unsigned from = item & 63, to = (item >> 6) & 63;
    const unsigned kind = to == from + 16 ? MoveDoublePush
                          : from != SQ_E1 ? MoveEnPassant
                          : to == SQ_G1   ? MoveKingCastle
                                          : MoveQueenCastle;
    return Move(squares | (kind << 12));
  }
};

// Every lane participates, including padding lanes in the last warp.
template <class Output>
__global__ void __launch_bounds__(256, 2)
    expand(const Position *input, unsigned n, Output *output, unsigned capacity,
           unsigned *size) {
  unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  unsigned lane = threadIdx.x % 32;
  extern __shared__ unsigned pool[];
  Window moves{pool + threadIdx.x, 0};
  Position p{};
  unsigned count = 0;
  if (i < n) {
    p = input[i];
    const Board board = p.unpack<true>();
    count = detail::generate_legal_moves<White>(board, moves);
  }
  unsigned prefix = count;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    unsigned x = __shfl_up_sync(0xffffffff, prefix, d);
    if (lane >= d)
      prefix += x;
  }
  unsigned base = 0;
  if (lane == 31)
    base = atomicAdd(size, prefix);
  base = __shfl_sync(0xffffffff, base, 31);
  if (base + prefix > capacity)
    return;
  for (unsigned j = 0; j < count; ++j) {
    if (j == moves.first + 64) {
      moves.first = j;
      const Board board = p.unpack<true>();
      detail::generate_legal_moves<White>(board, moves);
    }
    unsigned dst = base + prefix - count + j;
    if constexpr (std::is_same_v<Output, unsigned>)
      output[dst] = QueuedMove::pack(i, moves.get(j));
    else
      output[dst] = p.child(moves.get(j));
  }
}

using Total = unsigned long long;
__device__ __forceinline__ Total position_hash(const Position &p) {
  Bitboard h = (p.a * 0x9e3779b97f4a7c15ULL) ^ (p.b * 0xbf58476d1ce4e5b9ULL) ^
               (p.c * 0x94d049bb133111ebULL) ^ p.white ^ p.state;
  return (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
}
__device__ __forceinline__ unsigned position_slot(Total hash, unsigned mask) {
  return unsigned(hash ^ (hash >> 32)) & mask;
}

// Dense immutable representatives remain live until the host drains this
// table. Low word is the index, high word the accumulated path count.
// A busy slot is skipped to avoid waiting on another lane of the same warp.
__device__ __forceinline__ void collect(const Position &p, Total hash,
                                        Position *dense, Total *slots,
                                        unsigned mask, unsigned *used) {
  constexpr Total busy = 0xffffffffULL;
  const Total weight = Total(p.root) << 32;
  unsigned index = position_slot(hash, mask);
  for (;; index = (index + 1) & mask) {
    cuda::atomic_ref<Total, cuda::thread_scope_device> slot(slots[index]);
    Total old = slot.load(cuda::memory_order_acquire);
    if (!old &&
        slot.compare_exchange_strong(old, busy, cuda::memory_order_acq_rel)) {
      const unsigned dst = atomicAdd(used, 1u);
      dense[dst] = p;
      slot.store(weight | dst, cuda::memory_order_release);
      return;
    }
    if (old == busy)
      continue;
    const Position q = dense[unsigned(old)];
    if (q.a != p.a || q.b != p.b || q.c != p.c || q.white != p.white ||
        q.state != p.state)
      continue;
    while (old <= ~Total(0) - weight) {
      if (slot.compare_exchange_weak(old, old + weight,
                                     cuda::memory_order_relaxed))
        return;
    }
  }
}

// Hashes the pieces of the side that is not to move. A quiet move leaves them
// alone, so all quiet predecessors of a position share this key. Grouping
// parents by it brings equal children together.
__device__ __forceinline__ Total waiting_key(const Position &p) {
  Total h = ((p.a & ~p.white) * 0x9e3779b97f4a7c15ULL) ^
            ((p.b & ~p.white) * 0xbf58476d1ce4e5b9ULL) ^
            ((p.c & ~p.white) * 0x94d049bb133111ebULL);
  h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
  return h ^ (h >> 27);
}

// Captures do change the waiting side. Few of them take pawns, so parents are
// ordered by the waiting pawns first and by all waiting pieces second.
constexpr unsigned group_count = 1u << 12;
__device__ __forceinline__ unsigned waiting_group(const Position &p) {
  const Bitboard pawns = p.a & ~(p.b | p.c | p.white);
  const unsigned high = unsigned((pawns * 0x9e3779b97f4a7c15ULL) >> 58);
  return (high << 6) | (unsigned(waiting_key(p)) & 63);
}

__global__ void count_groups(const Position *input, unsigned n,
                             unsigned *groups) {
  const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n)
    atomicAdd(groups + waiting_group(input[i]), 1u);
}

// `groups` holds the first free place of each group.
__global__ void order_groups(const Position *input, unsigned n,
                             unsigned *groups, unsigned *order) {
  const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n)
    order[atomicAdd(groups + waiting_group(input[i]),
                    1u)] = i;
}

constexpr unsigned max_partitions = 64;

// Selects positions by the top 16 bits of a hash, from `first` up to `last`.
// Ranges divide work between table partitions and between devices. The hash of
// the waiting side gives ranges with few children in common.
struct HashRange {
  unsigned first = 0, last = 1u << 16;
  bool waiting = true;
  bool everything() const { return !first && last == 1u << 16; }
  // One of several equal parts.
  HashRange part(unsigned index, unsigned count) const {
    const unsigned size = last - first;
    return {first + size * index / count, first + size * (index + 1) / count,
            waiting};
  }
  __device__ __forceinline__ bool contains(const Position &p) const {
    const unsigned key =
        unsigned((waiting ? waiting_key(p) : position_hash(p)) >> 48);
    return key >= first && key < last;
  }
};

// Keeps the positions that belong to this device.
__global__ void select_positions(const Position *input, unsigned n,
                                 Position *output, unsigned *size,
                                 HashRange range) {
  const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < n) {
    const Position p = input[i];
    if (range.contains(p))
      output[atomicAdd(size, 1u)] = p;
  }
}

// Expands parents straight into a shared table, keeping children in a range.
__global__ void __launch_bounds__(256, 2)
    expand_into(const Position *input, const unsigned *order, unsigned first,
                unsigned n, Position *dense,
                Total *slots, unsigned mask, unsigned *used, bool filter,
                HashRange range) {
  const unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= n)
    return;
  extern __shared__ unsigned pool[];
  Window moves{pool + threadIdx.x, 0};
  const Position p = input[order ? order[first + i] : first + i];
  unsigned count;
  do {
    const Board board = p.unpack<true>();
    count = detail::generate_legal_moves<White>(board, moves);
    const unsigned end = min(count, moves.first + 64);
    for (unsigned j = moves.first; j < end; ++j) {
      const Position child = p.child(moves.get(j));
      if (filter && !range.contains(child))
        continue;
      collect(child, position_hash(child), dense, slots, mask, used);
    }
    moves.first += 64;
  } while (moves.first < count);
}

__global__ void assign_weights(Position *dense, const Total *slots,
                               unsigned count) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    Total slot = slots[i];
    if (slot)
      dense[unsigned(slot)].root = unsigned(slot >> 32);
  }
}

// Total searches reuse the root field as a path multiplicity. Each bucket
// holds a representative index and weight in one indivisible update.
// Never merge on a hash alone. If a weight fills up, use another bucket.
__global__ void group_positions(const Position *input, unsigned n, Total *table,
                                unsigned mask) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  Position p = input[i];
  unsigned slot = position_slot(position_hash(p), mask);
  Total weight = Total(p.root) << 32;
  for (;; slot = (slot + 1) & mask) {
    Total old = atomicCAS(table + slot, 0ULL, weight | i);
    if (!old)
      return;
    Position q = input[unsigned(old)];
    if (p.a != q.a || p.b != q.b || p.c != q.c || p.white != q.white ||
        p.state != q.state)
      continue;
    while (old <= ~Total(0) - weight) {
      Total seen = atomicCAS(table + slot, old, old + weight);
      if (seen == old)
        return;
      old = seen;
    }
  }
}

__global__ void compact_positions(const Position *input, Position *output,
                                  const Total *table, unsigned slots,
                                  unsigned *size) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= slots || !table[i])
    return;
  Total entry = table[i];
  Position p = input[unsigned(entry)];
  p.root = unsigned(entry >> 32);
  output[atomicAdd(size, 1u)] = p;
}

__device__ __forceinline__ unsigned count_two_plies_classic(const Position &p) {
  unsigned local = 0;
  extern __shared__ unsigned pool[];
  Window moves{pool + threadIdx.x, 0};
  unsigned count;
  do {
    const Board board = p.unpack<true>();
    count = detail::generate_legal_moves<White>(board, moves);
    const unsigned end = min(count, moves.first + 64);
    for (unsigned j = moves.first; j < end; ++j)
      local += detail::count_legal_moves<White>(
          p.child(moves.get(j)).unpack<true>());
    moves.first += 64;
  } while (moves.first < count);
  return local;
}

// Shared memory of one warp for counting two plies. Every lane counts the
// regular moves of its own parent and stages the irregular ones. The warp then
// drains all staged moves together, so lanes with few moves do not idle.
struct WarpQueue {
  static constexpr unsigned slots = 32;
  Bitboard planes[4][32];
  unsigned state[32], weight[32];
  unsigned short moves[slots][32];
  // Lane and slot of each staged move, without gaps.
  unsigned short order[slots * 32];
};
constexpr unsigned queue_bytes = sizeof(WarpQueue) / 32;

// Returns this lane's part of the warp total. Lanes without a parent pass
// valid = false and still help with the queue. With Shared = false each lane
// drains only its own moves, which keeps the results of parents apart.
template <bool Weighted, bool Shared = true>
__device__ __forceinline__ Total count_two_plies(const Position &p,
                                                 bool valid) {
  extern __shared__ WarpQueue queues[];
  WarpQueue &q = queues[threadIdx.x / 32];
  const unsigned lane = threadIdx.x % 32;
  Total sum = 0;
  if (Shared && valid) {
    q.planes[0][lane] = p.a;
    q.planes[1][lane] = p.b;
    q.planes[2][lane] = p.c;
    q.planes[3][lane] = p.white;
    q.state[lane] = p.state;
    if (Weighted)
      q.weight[lane] = p.root;
  }
  // Repeat generation in the rare case that the staging area overflows.
  for (unsigned first = 0;; first += WarpQueue::slots) {
    unsigned count = 0;
    if (valid) {
      const unsigned regular =
          count_regular(p.a, p.b, p.c, p.white, (p.state >> 1) & 15,
                        int(p.state >> 5) - 1, [&](Move m) {
                          const unsigned slot = count++ - first;
                          if (slot < WarpQueue::slots)
                            q.moves[slot][lane] = m.value;
                        });
      if (!first)
        sum += Weighted ? Total(regular) * p.root : regular;
    }
    const bool more = count > first + WarpQueue::slots;
    const unsigned staged =
        count > first ? min(count - first, WarpQueue::slots) : 0;
    if constexpr (Shared) {
      unsigned end = staged;
#pragma unroll
      for (int d = 1; d < 32; d *= 2) {
        const unsigned x = __shfl_up_sync(0xffffffff, end, d);
        if (lane >= d)
          end += x;
      }
      for (unsigned j = 0; j < staged; ++j)
        q.order[end - staged + j] = (j << 5) | lane;
      const unsigned total = __shfl_sync(0xffffffff, end, 31);
      __syncwarp();
      for (unsigned j = lane; j < total; j += 32) {
        const unsigned item = q.order[j], owner = item & 31;
        const Position parent{q.planes[0][owner], q.planes[1][owner],
                              q.planes[2][owner], q.planes[3][owner],
                              q.state[owner], 0};
        const unsigned replies =
            parent.advance(Move(q.moves[item >> 5][owner])).replies();
        sum += Weighted ? Total(replies) * q.weight[owner] : replies;
      }
      __syncwarp();
      if (!__any_sync(0xffffffff, more))
        break;
    } else {
      for (unsigned j = 0; j < staged; ++j)
        sum += p.advance(Move(q.moves[j][lane])).replies();
      if (!more)
        break;
    }
  }
  return sum;
}

__device__ __forceinline__ void add_total(Total *totals, unsigned root,
                                          Total sum, unsigned *overflow) {
  if (sum && atomicAdd(totals + 2ull * root, sum) > ~Total(0) - sum &&
      atomicAdd(totals + 2ull * root + 1, 1ULL) == ~Total(0))
    atomicExch(overflow, 1u);
}

constexpr unsigned max_move_parents = 1u << QueuedMove::parent_bits;

// Each item identifies one move in a batch of at most 2^18 parents.
// Weighted batches multiply each count by the paths reaching its parent.
template <bool Weighted>
__global__ void __launch_bounds__(256, 2)
    finish_moves(const Position *parents, const unsigned *moves,
                 const unsigned *length, Total *totals, unsigned *overflow) {
  const unsigned n = *length;
  Total value = 0;
  const unsigned lane = threadIdx.x % 32;
  // Whole warps advance together since their lanes share a queue.
  for (unsigned i = blockDim.x * blockIdx.x + threadIdx.x; i - lane < n;
       i += blockDim.x * gridDim.x) {
    Position p{};
    if (i < n) {
      const unsigned item = moves[i];
      p = parents[item >> 14].child(QueuedMove::move(item));
    }
    value += count_two_plies<Weighted>(p, i < n);
    // One round adds less than 2^53 per lane. Leave room to sum the warp.
    if (Weighted && (value >> 57)) {
      add_total(totals, 0, value, overflow);
      value = 0;
    }
  }
// Unweighted, even the whole batch is bounded by 2^18 * 256^3.
#pragma unroll
  for (int d = 16; d; d /= 2)
    value += __shfl_down_sync(0xffffffff, value, d);
  if (threadIdx.x % 32 == 0)
    add_total(totals, 0, value, overflow);
}

template <bool Two, bool Split, bool Packed, bool Fast = false>
__global__ void __launch_bounds__(256, 2)
    finish(const Position *input, unsigned n, Total *totals,
           unsigned *overflow) {
  unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  // At most kMaxMoves squared before applying the path weight.
  unsigned local = 0;
  unsigned root = 0;
  Total sum = 0;
  if constexpr (Packed && Two && Fast) {
    Position p{};
    if (i < n)
      p = input[i];
    root = p.root;
    sum = count_two_plies<!Split, !Split>(p, i < n);
  } else if (i < n) {
    auto p = input[i];
    root = p.root;
    if constexpr (!Packed) {
      const Board board = p.unpack();
      if constexpr (Two) {
        Move moves[kMaxMoves];
        int count = generate_legal_moves(board, moves);
        for (int j = 0; j < count; ++j)
          local += count_legal_moves(make_move(board, moves[j]));
      } else
        local = count_legal_moves(board);
    } else if constexpr (Two) {
      local = count_two_plies_classic(p);
    } else {
      const Board board = p.unpack<true>();
      local = detail::count_legal_moves<White>(board);
    }
  }
  sum += Split ? Total(local) : Total(local) * root;
  if constexpr (!Split)
    root = 0;
  // Siblings usually share a root. Mixed warps accumulate individually.
  if (!Split ||
      __all_sync(0xffffffff, root == __shfl_sync(0xffffffff, root, 0))) {
#pragma unroll
    for (int d = 16; d; d /= 2)
      sum += __shfl_down_sync(0xffffffff, sum, d);
    if (threadIdx.x % 32)
      return;
  }
  // A warp contributes at most 32 * 256^2 * (2^32-1). Only
  // a carry out of the low limb requires a second atomic operation.
  add_total(totals, root, sum, overflow);
}

template <class T> struct Buffer {
  T *data = nullptr;
  size_t size = 0;
  explicit Buffer(size_t n) { allocate(n); }
  Buffer(const Buffer &) = delete;
  ~Buffer() { release(); }
  void allocate(size_t n) {
    release();
    if (n)
      check_cuda(cudaMalloc(&data, n * sizeof(T)), "allocate perft buffer");
    size = n;
  }
  void release() {
    if (data)
      cudaFree(data);
    data = nullptr;
    size = 0;
  }
};

// Shares equal positions between batches. The memory is allocated on first use
// because reserving gigabytes takes longer than many searches.
// The part of a search done by one worker. All workers repeat the first plies,
// then each keeps only the positions in its range when `depth` plies remain.
// The choice depends on nothing but the position, so every path is counted by
// exactly one worker, whatever each one merged before.
struct Share {
  int depth = -1;
  HashRange range;
  // Workers on the same device divide its memory.
  unsigned per_device = 1;
};

struct LeafTable {
  unsigned *used;
  unsigned maximum;
  unsigned per_device = 1;
  unsigned limit = 0;
  unsigned count = 0;
  // Parents expanded since the last clear, scaled by the partition kept.
  double parents = 0;
  Buffer<Position> dense{0};
  Buffer<Total> slots{0};

  static constexpr size_t entry_bytes = sizeof(Position) + 2 * sizeof(Total);
  // Leave memory for the CUDA runtime and other applications. `reserve`
  // entries stay available for tables that have not been allocated yet.
  static unsigned affordable(size_t wanted, unsigned per_device,
                             size_t reserve = 0, size_t reusable = 0) {
    size_t available, total;
    check_cuda(cudaMemGetInfo(&available, &total), "query leaf memory");
    const size_t entries = available / 4 * 3 / per_device / entry_bytes + reusable;
    while (wanted && wanted + reserve > entries)
      wanted /= 2;
    return unsigned(wanted);
  }

  // Size the table for the unique children of a complete level. If the level
  // is only a part of the search, or an earlier guess was too small, take all.
  void start(unsigned parents, bool complete, unsigned batch, size_t reserve) {
    size_t wanted = std::max(batch, 1u << 20);
    while (wanted < (complete && !limit ? 16ull * parents : maximum))
      wanted *= 2;
    wanted = std::min<size_t>(wanted, maximum);
    const unsigned size = affordable(wanted, per_device, reserve, limit);
    if (size > limit) {
      if (size < batch)
        throw std::runtime_error("insufficient memory for the leaf table");
      dense.release();
      slots.release();
      limit = 0;
      dense.allocate(size);
      slots.allocate(2ull * size);
      limit = size;
    } else if (!limit)
      throw std::runtime_error("insufficient memory for the leaf table");
    clear();
  }

  void clear() {
    check_cuda(cudaMemset(slots.data, 0, 2ull * limit * sizeof(Total)),
               "clear leaf slots");
    check_cuda(cudaMemset(used, 0, sizeof(unsigned)), "clear leaf count");
    count = 0;
    parents = 0;
  }
};

struct Search {
  Position *arena;
  unsigned capacity;
  unsigned threads;
  unsigned *size;
  Total *totals;
  bool split;
  Position *scratch;
  Total *table;
  bool packed;
  // Shared tables for the last merged levels, the deepest one first.
  LeafTable *tables;
  int table_count;
  Buffer<unsigned> *order;
  bool fast;
  unsigned *move_queue;
  // False below a level that had to be split to fit.
  bool complete = true;
  Share share;

  // The final expansion that produces positions for a shared table. The move
  // queue finishes three plies faster than a table lookup saves one.
  int collect_depth() const { return move_queue ? 4 : 3; }
  LeafTable *table_at(int depth) const {
    const int level = depth - collect_depth();
    return level >= 0 && level < table_count ? tables + level : nullptr;
  }

  template <bool Two, bool Split>
  void launch(const Position *input, unsigned n) {
    unsigned blocks = (n + threads - 1) / threads;
    if (!packed) {
      finish<Two, Split, false>
          <<<blocks, threads>>>(input, n, totals, size + 1);
    } else if (fast && Two) {
      finish<Two, Split, true, true>
          <<<blocks, threads, threads * queue_bytes>>>(input, n, totals,
                                                       size + 1);
    } else {
      finish<Two, Split, true><<<blocks, threads, Two ? threads * 128 : 0>>>(
          input, n, totals, size + 1);
    }
    check_cuda(cudaGetLastError(), "count leaves");
  }

  // Searches everything collected by the expansions at one depth.
  void drain(int depth) {
    LeafTable *leaves = table_at(depth);
    if (!leaves || !leaves->count)
      return;
    unsigned slots = 2 * leaves->limit;
    assign_weights<<<(slots + 255) / 256, 256>>>(leaves->dense.data,
                                                 leaves->slots.data, slots);
    check_cuda(cudaGetLastError(), "assign leaf weights");
    if (move_queue) {
      Search next = *this;
      // The table already left out what belongs to other workers.
      if (depth - 1 == share.depth)
        next.share.depth = -1;
      next.visit(leaves->dense.data, leaves->count, depth - 1);
    }
    else
      launch<true, false>(leaves->dense.data, leaves->count);
  }
  void start(int depth, unsigned parents, bool whole) {
    size_t reserve = 0;
    for (int level = depth - collect_depth(); level-- > 0;)
      reserve += tables[level].limit ? 0 : capacity;
    table_at(depth)->start(parents, whole, capacity, reserve);
  }
  // Lists the parents group by group.
  void sort_parents(const Position *input, unsigned n) {
    if (order->size < n)
      order->allocate(n);
    Buffer<unsigned> groups(group_count);
    std::vector<unsigned> first(group_count);
    const size_t bytes = group_count * sizeof(unsigned);
    check_cuda(cudaMemset(groups.data, 0, bytes), "clear groups");
    count_groups<<<(n + 255) / 256, 256>>>(input, n, groups.data);
    check_cuda(cudaGetLastError(), "count groups");
    check_cuda(cudaMemcpy(first.data(), groups.data, bytes,
                          cudaMemcpyDeviceToHost),
               "read group sizes");
    std::exclusive_scan(first.begin(), first.end(), first.begin(), 0u);
    check_cuda(cudaMemcpy(groups.data, first.data(), bytes,
                          cudaMemcpyHostToDevice),
               "write group offsets");
    order_groups<<<(n + 255) / 256, 256>>>(input, n, groups.data, order->data);
    check_cuda(cudaGetLastError(), "order parents");
  }

  // Expands parents into the shared table of this level. If their children are
  // likely to overflow it, the last level takes the parents in groups with few
  // common children. Levels above sweep the parents once per partition, chosen
  // so that the level below can group them in turn.
  void collect_children(const Position *input, unsigned n, int depth) {
    LeafTable *leaves = table_at(depth);
    HashRange range;
    if (depth - 1 == share.depth)
      range = share.range;
    const double kept = double(range.last - range.first) / (1u << 16);
    unsigned parts = 1;
    bool sorted = false;
    if (const LeafTable *above = table_at(depth + 1); above && above->parents) {
      // Successive levels grow at similar rates.
      const double expected =
          1.2 * above->count / above->parents * n * kept;
      const unsigned limit = leaves->limit ? leaves->limit : leaves->maximum;
      if (expected > limit) {
        sorted = depth == collect_depth();
        if (!sorted)
          parts = unsigned(
              std::min<double>(max_partitions, expected / limit + 1));
      }
    }
    if (sorted)
      sort_parents(input, n);
    if (!leaves->limit)
      start(depth, n, complete);
    const auto flush = [&] {
      drain(depth);
      start(depth, n, false);
    };
    for (unsigned part = 0; part < parts; ++part) {
      const HashRange wanted = range.part(part, parts);
      if (parts > 1 && leaves->count)
        flush();
      for (unsigned done = 0; done < n;) {
        // No chunk can overflow the table, even at maximum fanout. Chunks
        // shrink as it fills up.
        const unsigned room = leaves->limit - leaves->count;
        if (room < leaves->limit / 32) {
          complete = false;
          flush();
          continue;
        }
        const unsigned chunk =
            std::min({n - done, 1u << 17, room / unsigned(kMaxMoves)});
        expand_into<<<(chunk + threads - 1) / threads, threads,
                      threads * 128>>>(
            input, sorted ? order->data : nullptr, done, chunk,
            leaves->dense.data, leaves->slots.data,
            2 * leaves->limit - 1, leaves->used,
            !wanted.everything(), wanted);
        check_cuda(cudaGetLastError(), "collect shared positions");
        check_cuda(cudaMemcpy(&leaves->count, leaves->used, sizeof(unsigned),
                              cudaMemcpyDeviceToHost),
                   "read shared position count");
        leaves->parents += chunk * kept / parts;
        done += chunk;
      }
    }
  }
  void finish_tables() {
    for (int level = table_count; level-- > 0;)
      drain(collect_depth() + level);
  }

  void visit(const Position *input, unsigned n, int depth) {
    if (!n)
      return;
    if (depth == share.depth) {
      Search next = *this;
      next.share.depth = -1;
      next.arena += capacity;
      next.complete = complete && n <= capacity;
      for (unsigned start = 0; start < n; start += capacity) {
        const unsigned chunk = std::min(capacity, n - start);
        unsigned kept;
        check_cuda(cudaMemset(size, 0, sizeof(unsigned)), "clear share size");
        select_positions<<<(chunk + 255) / 256, 256>>>(
            input + start, chunk, arena, size, share.range);
        check_cuda(cudaGetLastError(), "select share");
        check_cuda(
            cudaMemcpy(&kept, size, sizeof(kept), cudaMemcpyDeviceToHost),
            "read share size");
        next.visit(arena, kept, depth);
      }
      return;
    }
    unsigned blocks = (n + threads - 1) / threads;
    if (depth == 1) {
      if (split)
        launch<false, true>(input, n);
      else
        launch<false, false>(input, n);
      return;
    }
    if (depth == 2 && n >= 65536) {
      if (split)
        launch<true, true>(input, n);
      else
        launch<true, false>(input, n);
      return;
    }
    if (depth == 3 && move_queue) {
      // The queue fits every legal child, even at maximum fanout. The
      // default stream orders the producer and consumer without a host read.
      for (unsigned j = 0; j < n; j += max_move_parents) {
        const unsigned parents = std::min(max_move_parents, n - j);
        check_cuda(cudaMemset(size, 0, sizeof(unsigned)), "clear move count");
        expand<<<(parents + threads - 1) / threads, threads, threads * 128>>>(
            input + j, parents, move_queue, parents * kMaxMoves, size);
        check_cuda(cudaGetLastError(), "queue moves");
        // Estimate 32 children per parent only for scheduling. The grid
        // stride loop consumes the exact length written by expand.
        unsigned workers =
            std::min(8192u, (parents * 32 + threads - 1) / threads);
        const auto finish_queue =
            scratch ? finish_moves<true> : finish_moves<false>;
        finish_queue<<<workers, threads, threads * queue_bytes>>>(
            input + j, move_queue, size, totals, size + 1);
        check_cuda(cudaGetLastError(), "count queued moves");
      }
      return;
    }
    if (table_at(depth)) {
      collect_children(input, n, depth);
      return;
    }
    // Avoid first expanding an entire oversized batch when no per-batch
    // merging is needed. The existing retry handles unusually high fanout.
    if (!scratch && n > capacity / 8) {
      unsigned chunk = std::max(1u, capacity / 32);
      for (unsigned start = 0; start < n; start += chunk)
        visit(input + start, std::min(chunk, n - start), depth);
      return;
    }
    if (n > (1u << 23)) {
      complete = false;
      visit(input, n / 2, depth);
      visit(input + n / 2, n - n / 2, depth);
      return;
    }
    // Only this level's output is speculative. No totals are touched until
    // the entire range fits. Retry smaller ranges using the same storage.
    check_cuda(cudaMemset(size, 0, sizeof(unsigned)), "clear frontier size");
    bool merge = scratch && depth >= 3 && n >= 256;
    if (!packed)
      expand_standard<<<blocks, threads>>>(input, n, merge ? scratch : arena,
                                           capacity, size);
    else
      expand<<<blocks, threads, threads * 128>>>(
          input, n, merge ? scratch : arena, capacity, size);
    check_cuda(cudaGetLastError(), "expand frontier");
    unsigned children;
    check_cuda(
        cudaMemcpy(&children, size, sizeof(children), cudaMemcpyDeviceToHost),
        "read frontier size");
    if (children > capacity) {
      unsigned chunk = std::max(
          1u, unsigned(size_t(n) * capacity * 9 / (size_t(children) * 10)));
      complete = false;
      for (unsigned start = 0; start < n; start += chunk)
        visit(input + start, std::min(chunk, n - start), depth);
      return;
    }
    if (merge && children) {
      unsigned slots = 2;
      while (slots < children * 2)
        slots *= 2;
      check_cuda(cudaMemset(table, 0, slots * sizeof(Total)),
                 "clear transpositions");
      check_cuda(cudaMemset(size, 0, sizeof(unsigned)), "clear unique count");
      group_positions<<<(children + 255) / 256, 256>>>(scratch, children, table,
                                                       slots - 1);
      check_cuda(cudaGetLastError(), "group positions");
      compact_positions<<<(slots + 255) / 256, 256>>>(scratch, arena, table,
                                                      slots, size);
      check_cuda(cudaGetLastError(), "compact positions");
      check_cuda(
          cudaMemcpy(&children, size, sizeof(children), cudaMemcpyDeviceToHost),
          "read unique count");
    }
    Search next = *this;
    next.arena += capacity;
    next.visit(arena, children, depth - 1);
  }
};

// Shared tables used by a search if memory allows.
int wanted_levels(int depth) { return std::clamp(depth - 8, 1, 4); }

std::vector<NodeCount> search(const std::vector<Board> &boards, int depth,
                              const GpuConfig &config, bool split,
                              const Share &share = {}) {
  if (boards.empty())
    return {};
  if (depth < 0)
    throw std::invalid_argument("negative perft depth");
  size_t roots = split ? boards.size() : 1;
  if (depth == 0)
    return std::vector<NodeCount>(roots, split ? 1 : boards.size());
  if (roots > 0xffffffffu)
    throw std::overflow_error("too many roots");
  initialize_device_slider_tables();
  if (config.stack_size_bytes > 0)
    check_cuda(cudaDeviceSetLimit(cudaLimitStackSize, config.stack_size_bytes),
               "set stack size");
  unsigned threads = std::clamp(config.threads_per_block, 32, 256) / 32 * 32;
  Buffer<Total> totals(2 * roots);
  Buffer<unsigned> counters(2);
  check_cuda(cudaMemset(totals.data, 0, 2 * roots * sizeof(Total)),
             "clear totals");
  check_cuda(cudaMemset(counters.data, 0, 2 * sizeof(unsigned)),
             "clear counters");
  size_t free, total;
  check_cuda(cudaMemGetInfo(&free, &total), "query free memory");
  free /= share.per_device;
  // Keep the 32-bit reservation counter safe even at maximum fanout.
  bool cache = config.cache && !split && depth >= 3;
  unsigned capacity = std::min<size_t>(
      cache && config.large_frontier ? 1u << 25 : 1u << 22,
      (free / 5 * 3) / sizeof(Position) / (size_t(depth) + (cache ? 2 : 0) +
                                             (share.depth >= 0)));
  if (cache && capacity)
    capacity = 1u << (31 - __builtin_clz(capacity));
  if (capacity < kMaxMoves)
    throw std::runtime_error("insufficient GPU memory for perft");
  size_t batch = std::min<size_t>(capacity, boards.size());
  // A move queue replaces the final two board buffers. Use the regular
  // bounded traversal on devices where those buffers would be smaller.
  constexpr size_t queue_size = size_t(max_move_parents) * kMaxMoves;
  const bool queue =
      depth >= 3 && !split && config.packed &&
      config.fast_count && !config.materialize &&
      queue_size * sizeof(unsigned) <= 2ull * capacity * sizeof(Position);
  Buffer<unsigned> moves(queue ? queue_size : 0);
  Buffer<Position> storage(
      batch + size_t(depth - (queue ? 3 : 1) + (share.depth >= 0)) * capacity);
  Buffer<Position> scratch(cache ? capacity : 1);
  Buffer<Total> table(cache ? capacity * 2 : 1);
  // Sharing across batches pays off once the frontier outgrows one batch.
  const bool automatic = config.leaf_tt < 0 && queue && depth >= 8;
  unsigned limit = 0;
  if ((config.leaf_tt > 0 || automatic) && cache && config.packed) {
    limit = LeafTable::affordable(
        std::max(capacity, 1u << (depth <= 7 ? 22 : depth == 8 ? 25 : 27)),
        share.per_device);
    if (limit < capacity) {
      if (!automatic)
        throw std::runtime_error("insufficient memory for --leaf-tt");
      limit = 0;
    }
  }
  // Upper levels hold far fewer positions. Merging them completely removes
  // repeated work from every level below.
  int levels = !limit ? 0 : queue ? wanted_levels(depth) : 1;
  while (levels > 1 && !LeafTable::affordable(1, share.per_device,
                                              size_t(levels) * capacity))
    --levels;
  Buffer<unsigned> table_counts(std::max(levels, 1));
  Buffer<unsigned> order(0);
  LeafTable tables[4] = {{table_counts.data, limit, share.per_device},
                         {table_counts.data + 1, limit, share.per_device},
                         {table_counts.data + 2, limit, share.per_device},
                         {table_counts.data + 3, limit, share.per_device}};
  Search traversal{storage.data + batch,
                   capacity,
                   threads,
                   counters.data,
                   totals.data,
                   split,
                   cache ? scratch.data : nullptr,
                   table.data,
                   config.packed,
                   tables,
                   levels,
                   &order,
                   config.fast_count,
                   moves.data,
                   true,
                   share};
  auto begin = std::chrono::steady_clock::now();
  std::vector<Position> host(batch);
  for (size_t start = 0; start < boards.size(); start += batch) {
    unsigned n = std::min(batch, boards.size() - start);
    for (unsigned i = 0; i < n; ++i) {
      host[i] = Position::pack(boards[start + i], split ? start + i : 1);
      if (config.packed && (host[i].state & 1))
        host[i] = host[i].reverse();
    }
    check_cuda(cudaMemcpy(storage.data, host.data(), n * sizeof(Position),
                          cudaMemcpyHostToDevice),
               "upload roots");
    traversal.visit(storage.data, n, depth);
  }
  traversal.finish_tables();
  std::vector<NodeCount> result(roots);
  static_assert(sizeof(NodeCount) == 2 * sizeof(Total) &&
                __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
  check_cuda(cudaMemcpy(result.data(), totals.data, 2 * roots * sizeof(Total),
                        cudaMemcpyDeviceToHost),
             "download totals");
  if (config.timing) {
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    std::ostringstream line;
    line << "traversal: "
         << std::chrono::duration<double, std::milli>(elapsed).count()
         << " ms\n";
    std::cerr << line.str();
  }
  unsigned overflow;
  check_cuda(cudaMemcpy(&overflow, counters.data + 1, sizeof(unsigned),
                        cudaMemcpyDeviceToHost),
             "check overflow");
  if (overflow)
    throw std::overflow_error("perft exceeds 128 bits");
  return result;
}

// Decides where workers divide the search. This must not depend on the memory
// or progress of one device, or paths would be lost or counted twice.
Share divide(int depth, const GpuConfig &config, bool split) {
  Share share;
  const bool queue =
      !split && config.packed && config.fast_count && !config.materialize;
  const bool tables = config.cache && !split && config.packed &&
                      (config.leaf_tt > 0 ||
                       (config.leaf_tt < 0 && queue && depth >= 8));
  if (!tables) {
    // Four plies give thousands of positions, enough for an even division.
    share.depth = std::max(3, depth - 4);
    share.range.waiting = false;
  } else if (queue && wanted_levels(depth) >= 2) {
    // The last table then receives parents with few children in common.
    share.depth = 4;
  } else {
    // Only the last table remains. Equal positions meet on the same device.
    share.depth = 3;
    share.range.waiting = false;
  }
  return share;
}

std::vector<NodeCount> search_devices(const std::vector<Board> &boards,
                                      int depth, const GpuConfig &config,
                                      bool split) {
  const auto &devices = config.devices;
  // Searches this shallow finish before a second device has started.
  if (devices.size() < 2 || depth < 4 || boards.empty()) {
    check_cuda(cudaSetDevice(devices.empty() ? 0 : devices[0]),
               "select device");
    return search(boards, depth, config, split);
  }
  if (!config.packed)
    throw std::invalid_argument("several GPUs require packed positions");
  const auto info = query_devices();
  double speed = 0;
  for (int device : devices)
    speed += info.at(device).speed;
  if (!(speed > 0))
    throw std::runtime_error("cannot read GPU properties");

  std::vector<std::vector<NodeCount>> results(devices.size());
  std::vector<std::exception_ptr> errors(devices.size());
  std::vector<std::thread> workers;
  const Share base = divide(depth, config, split);
  double done = 0;
  unsigned first = 0;
  for (size_t i = 0; i < devices.size(); ++i) {
    Share share = base;
    done += info[devices[i]].speed;
    share.range.first = first;
    share.range.last = i + 1 == devices.size()
                           ? 1u << 16
                           : unsigned(done / speed * (1u << 16));
    first = share.range.last;
    share.per_device =
        std::count(devices.begin(), devices.end(), devices[i]);
    workers.emplace_back([&, i, share] {
      try {
        check_cuda(cudaSetDevice(devices[i]), "select device");
        results[i] = search(boards, depth, config, split, share);
      } catch (...) {
        errors[i] = std::current_exception();
      }
    });
  }
  for (auto &worker : workers)
    worker.join();
  for (const auto &error : errors)
    if (error)
      std::rethrow_exception(error);
  auto total = std::move(results[0]);
  for (size_t i = 1; i < results.size(); ++i)
    for (size_t j = 0; j < total.size(); ++j) {
      if (results[i][j] > ~NodeCount(0) - total[j])
        throw std::overflow_error("perft exceeds 128 bits");
      total[j] += results[i][j];
    }
  return total;
}
} // namespace
std::vector<NodeCount> gpu_perft_batch(const std::vector<Board> &boards,
                                       int depth, const GpuConfig &config) {
  return search_devices(boards, depth, config, true);
}
NodeCount gpu_perft_sum_bfs(const std::vector<Board> &boards, int depth,
                            const GpuConfig &config) {
  return boards.empty()
             ? 0
             : search_devices(boards, depth, config, false).front();
}
} // namespace gpu_perft
