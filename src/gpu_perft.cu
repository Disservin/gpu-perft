#include "chess.hpp"
#include "chess_leaf.hpp"
#include "chess_movegen.hpp"
#include <chrono>
#include <iostream>

#include <cuda/atomic>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gpu_perft {

__device__ Lines g_lines[kBoardSquares];
__device__ Bitboard g_knight[kBoardSquares];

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

DeviceInfo query_device_info() {
  DeviceInfo info;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    return info;
  }

  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    return info;
  }

  info.available = true;
  info.name = prop.name;
  info.major = prop.major;
  info.minor = prop.minor;
  info.global_mem_bytes = prop.totalGlobalMem;
  return info;
}

namespace {
// Piece codes 1..6 in three planes. Clocks do not affect perft.
struct Position {
  Bitboard a, b, c, white;
  unsigned state, root;
  GPU_PERFT_HD_INLINE static Position pack(const Board &p, unsigned root) {
    Bitboard t[6];
    for (int i = 0; i < 6; ++i)
      t[i] = p.pieces[White][i] | p.pieces[Black][i];
    int ep = p.ep_square;
    if (ep >= 0 && !(pawn_attacks_parallel(Color(p.side_to_move),
                                           p.pieces[p.side_to_move][Pawn]) &
                     bit(ep)))
      ep = kNoSquare;
    return {
        t[Pawn] | t[Bishop] | t[Queen],
        t[Knight] | t[Bishop] | t[King],
        t[Rook] | t[Queen] | t[King],
        p.occupied[White],
        unsigned(p.side_to_move | (p.castling_rights << 1) | ((ep + 1) << 5)),
        root};
  }
  // Mirror ranks while preserving files so castling retains its direction.
  GPU_PERFT_HD_INLINE static Bitboard flip(Bitboard x) {
#ifdef __CUDA_ARCH__
    return (Bitboard(__byte_perm(unsigned(x), 0, 0x0123)) << 32) |
           __byte_perm(unsigned(x >> 32), 0, 0x0123);
#else
    return __builtin_bswap64(x);
#endif
  }

  GPU_PERFT_HD_INLINE Position reverse() const {
    unsigned rights = (state >> 1) & 15;
    unsigned ep = state >> 5;
    return {flip(a),
            flip(b),
            flip(c),
            flip((a | b | c) & ~white),
            ((rights & 3) << 3) | ((rights & 12) >> 1) |
                (ep ? (((ep - 1) ^ 56) + 1) << 5 : 0),
            root};
  }

  // The moving side always owns the low ranks. Update all three planes
  // directly, clearing the destination even for ordinary captures.
  GPU_PERFT_HD_INLINE Position child(Move m) const {
    Bitboard from = bit(m.from()), to = bit(m.to());
    Bitboard keep = ~(from | to);
    Bitboard x = (a & keep) | ((a & from) ? to : 0);
    Bitboard y = (b & keep) | ((b & from) ? to : 0);
    Bitboard z = (c & keep) | ((c & from) ? to : 0);
    Bitboard us = (white ^ from) | to;
    unsigned rights = (state >> 1) & 15;
    if (from & bit(SQ_E1))
      rights &= ~3u;
    if (from & bit(SQ_H1))
      rights &= ~1u;
    if (from & bit(SQ_A1))
      rights &= ~2u;
    if (to & bit(SQ_H8))
      rights &= ~4u;
    if (to & bit(SQ_A8))
      rights &= ~8u;
    unsigned ep = 0;
    if (m.kind() == MoveDoublePush &&
        ((east_one(to) | west_one(to)) & a & ~(b | c | white)))
      ep = m.to() - 7;
    if (m.kind() == MoveEnPassant)
      x &= ~(to >> 8);
    if (m.is_promotion()) {
      unsigned code = unsigned(m.promotion_piece()) + 1;
      x = (x & ~to) | ((code & 1) ? to : 0);
      y |= (code & 2) ? to : 0;
      z |= (code & 4) ? to : 0;
    }
    if (m.kind() == MoveKingCastle || m.kind() == MoveQueenCastle) {
      Bitboard rook = m.kind() == MoveKingCastle ? 0xa0ULL : 0x09ULL;
      z ^= rook;
      us ^= rook;
    }
    return Position{x, y, z, us, (rights << 1) | (ep << 5), root}.reverse();
  }

  template <bool Normalized = false> GPU_PERFT_HD_INLINE Board unpack() const {
    Board p{};
    p.side_to_move = Normalized ? 0 : (state & 1);
    p.castling_rights = (state >> 1) & 15;
    p.ep_square = int(state >> 5) - 1;
    p.occupied_all = a | b | c;
    p.occupied[White] = white;
    p.occupied[Black] = p.occupied_all & ~white;
    for (int i = 0; i < 2; ++i) {
      auto m = p.occupied[i];
      auto *t = p.pieces[i];
      t[Pawn] = m & a & ~(b | c);
      t[Knight] = m & b & ~(a | c);
      t[Bishop] = m & a & b;
      t[Rook] = m & c & ~(a | b);
      t[Queen] = m & a & c;
      t[King] = m & b & c;
    }
    return p;
  }
};
static_assert(sizeof(Position) == 40);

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
      output[dst] = (i << 16) | moves.get(j).value;
    else
      output[dst] = p.child(moves.get(j));
  }
}

using Total = unsigned long long;
__device__ __forceinline__ unsigned position_slot(Position p, unsigned mask) {
  Bitboard h = (p.a * 0x9e3779b97f4a7c15ULL) ^ (p.b * 0xbf58476d1ce4e5b9ULL) ^
               (p.c * 0x94d049bb133111ebULL) ^ p.white ^ p.state;
  h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
  return unsigned(h ^ (h >> 32)) & mask;
}

// Dense immutable representatives remain live until the host drains this
// table. Low word is the index, high word the accumulated path count.
// A busy slot is skipped to avoid waiting on another lane of the same warp.
__global__ void collect_leaves(const Position *input, unsigned n,
                               Position *dense, Total *slots, unsigned mask,
                               unsigned *used) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  Position p = input[i];
  constexpr Total busy = 0xffffffffULL;
  Total weight = Total(p.root) << 32;
  unsigned index = position_slot(p, mask);
  for (;; index = (index + 1) & mask) {
    cuda::atomic_ref<Total, cuda::thread_scope_device> slot(slots[index]);
    Total old = slot.load(cuda::memory_order_acquire);
    if (!old &&
        slot.compare_exchange_strong(old, busy, cuda::memory_order_acq_rel)) {
      unsigned dst = atomicAdd(used, 1u);
      dense[dst] = p;
      slot.store(weight | dst, cuda::memory_order_release);
      return;
    }
    if (old == busy)
      continue;
    Position q = dense[unsigned(old)];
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
  unsigned slot = position_slot(p, mask);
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

template <bool Fast>
__device__ __forceinline__ unsigned count_two_plies(const Position &p) {
  unsigned local = 0;
  extern __shared__ unsigned pool[];
  Window moves{pool + threadIdx.x, 0};
  unsigned count;
  do {
    const Board board = p.unpack<true>();
    count = detail::generate_legal_moves<White>(board, moves);
    const unsigned end = min(count, moves.first + 64);
    for (unsigned j = moves.first; j < end; ++j) {
      const Board reply = p.child(moves.get(j)).unpack<true>();
      local +=
          Fast ? count_replies(reply) : detail::count_legal_moves<White>(reply);
    }
    moves.first += 64;
  } while (moves.first < count);
  return local;
}

__device__ __forceinline__ void add_total(Total *totals, unsigned root,
                                          Total sum, unsigned *overflow) {
  if (sum && atomicAdd(totals + 2ull * root, sum) > ~Total(0) - sum &&
      atomicAdd(totals + 2ull * root + 1, 1ULL) == ~Total(0))
    atomicExch(overflow, 1u);
}

constexpr unsigned max_move_parents = 1u << 16;

// Each item identifies one move in a batch of at most 2^16 parents.
// No path weights are needed for uncached, unsplit traversal.
__global__ void __launch_bounds__(256, 2)
    finish_moves(const Position *parents, const unsigned *moves,
                 const unsigned *length, Total *totals, unsigned *overflow) {
  const unsigned n = *length;
  Total value = 0;
  for (unsigned i = blockDim.x * blockIdx.x + threadIdx.x; i < n;
       i += blockDim.x * gridDim.x) {
    unsigned item = moves[i];
    Position p = parents[item >> 16].child(Move(item & 65535));
    value += count_two_plies<true>(p);
  }
// Even the whole batch is bounded by 2^16 * 256^3.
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
  if (i < n) {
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
      local = count_two_plies<Fast>(p);
    } else {
      const Board board = p.unpack<true>();
      local = detail::count_legal_moves<White>(board);
    }
  }
  Total sum = local;
  if constexpr (!Split) {
    sum *= root;
    root = 0;
  }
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
  explicit Buffer(size_t n) {
    if (n)
      check_cuda(cudaMalloc(&data, n * sizeof(T)), "allocate perft buffer");
  }
  Buffer(const Buffer &) = delete;
  ~Buffer() {
    if (data)
      cudaFree(data);
  }
};

struct LeafTable {
  Position *dense;
  Total *slots;
  unsigned *used;
  unsigned limit;
  unsigned count = 0;

  void clear() {
    check_cuda(cudaMemset(slots, 0, 2ull * limit * sizeof(Total)),
               "clear leaf slots");
    check_cuda(cudaMemset(used, 0, sizeof(unsigned)), "clear leaf count");
    count = 0;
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
  LeafTable *leaves;
  bool fast;
  unsigned *move_queue;

  template <bool Two, bool Split>
  void launch(const Position *input, unsigned n) {
    unsigned blocks = (n + threads - 1) / threads;
    if (!packed) {
      finish<Two, Split, false>
          <<<blocks, threads>>>(input, n, totals, size + 1);
    } else if (fast && Two) {
      finish<Two, Split, true, true>
          <<<blocks, threads, threads * 128>>>(input, n, totals, size + 1);
    } else {
      finish<Two, Split, true><<<blocks, threads, Two ? threads * 128 : 0>>>(
          input, n, totals, size + 1);
    }
    check_cuda(cudaGetLastError(), "count leaves");
  }

  void drain() {
    if (!leaves || !leaves->count)
      return;
    unsigned slots = 2 * leaves->limit;
    assign_weights<<<(slots + 255) / 256, 256>>>(leaves->dense, leaves->slots,
                                                 slots);
    check_cuda(cudaGetLastError(), "assign leaf weights");
    launch<true, false>(leaves->dense, leaves->count);
  }

  void visit(const Position *input, unsigned n, int depth) {
    if (!n)
      return;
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
        finish_moves<<<workers, threads, threads * 128>>>(
            input + j, move_queue, size, totals, size + 1);
        check_cuda(cudaGetLastError(), "count queued moves");
      }
      return;
    }
    // Avoid first expanding an entire oversized batch when no per-batch
    // merging is needed. The existing retry handles unusually high fanout.
    if ((!scratch || (leaves && depth == 3)) && n > capacity / 8) {
      unsigned chunk = std::max(1u, capacity / 32);
      for (unsigned start = 0; start < n; start += chunk)
        visit(input + start, std::min(chunk, n - start), depth);
      return;
    }
    if (n > (1u << 23)) {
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
      for (unsigned start = 0; start < n; start += chunk)
        visit(input + start, std::min(chunk, n - start), depth);
      return;
    }
    if (leaves && depth == 3 && children) {
      // Even if all children are distinct, the load factor stays <= 1/2.
      if (children > leaves->limit - leaves->count) {
        drain();
        leaves->clear();
      }
      collect_leaves<<<(children + 255) / 256, 256>>>(
          merge ? scratch : arena, children, leaves->dense, leaves->slots,
          2 * leaves->limit - 1, leaves->used);
      check_cuda(cudaGetLastError(), "collect shared leaves");
      check_cuda(cudaMemcpy(&leaves->count, leaves->used, sizeof(unsigned),
                            cudaMemcpyDeviceToHost),
                 "read shared leaf count");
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

std::vector<NodeCount> search(const std::vector<Board> &boards, int depth,
                              const GpuConfig &config, bool split) {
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
  Buffer<unsigned> counters(3);
  check_cuda(cudaMemset(totals.data, 0, 2 * roots * sizeof(Total)),
             "clear totals");
  check_cuda(cudaMemset(counters.data, 0, 2 * sizeof(unsigned)),
             "clear counters");
  size_t free, total;
  check_cuda(cudaMemGetInfo(&free, &total), "query free memory");
  // Keep the 32-bit reservation counter safe even at maximum fanout.
  bool cache = config.cache && !split && depth >= 3;
  unsigned capacity = std::min<size_t>(
      cache && config.large_frontier ? 1u << 25 : 1u << 22,
      (free / 5 * 3) / sizeof(Position) / (size_t(depth) + (cache ? 2 : 0)));
  if (cache && capacity)
    capacity = 1u << (31 - __builtin_clz(capacity));
  if (capacity < kMaxMoves)
    throw std::runtime_error("insufficient GPU memory for perft");
  size_t batch = std::min<size_t>(capacity, boards.size());
  // A move queue replaces the final two board buffers. Use the regular
  // bounded traversal on devices where those buffers would be smaller.
  constexpr size_t queue_size = size_t(max_move_parents) * kMaxMoves;
  const bool queue =
      depth >= 3 && !config.cache && !split && config.packed &&
      config.fast_count && !config.materialize &&
      queue_size * sizeof(unsigned) <= 2ull * capacity * sizeof(Position);
  Buffer<unsigned> moves(queue ? queue_size : 0);
  Buffer<Position> storage(batch + size_t(depth - (queue ? 3 : 1)) * capacity);
  Buffer<Position> scratch(cache ? capacity : 1);
  Buffer<Total> table(cache ? capacity * 2 : 1);
  unsigned limit = 0;
  if (config.leaf_tt && cache && config.packed) {
    size_t available;
    check_cuda(cudaMemGetInfo(&available, &total), "query leaf memory");
    // Reserve room for CUDA runtime allocations and other applications.
    size_t budget =
        (available / 4 * 3) / (sizeof(Position) + 2 * sizeof(Total));
    limit = std::max(capacity, 1u << (depth <= 7 ? 22 : depth == 8 ? 24 : 27));
    while (limit > budget)
      limit >>= 1;
    if (limit < capacity)
      throw std::runtime_error("insufficient memory for --leaf-tt");
  }
  Buffer<Position> dense(limit);
  Buffer<Total> slots(2 * limit);
  LeafTable leaves{dense.data, slots.data, counters.data + 2, limit};
  if (limit)
    leaves.clear();
  Search traversal{storage.data + batch,
                   capacity,
                   threads,
                   counters.data,
                   totals.data,
                   split,
                   cache ? scratch.data : nullptr,
                   table.data,
                   config.packed,
                   limit ? &leaves : nullptr,
                   config.fast_count,
                   moves.data};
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
  traversal.drain();
  std::vector<NodeCount> result(roots);
  static_assert(sizeof(NodeCount) == 2 * sizeof(Total) &&
                __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
  check_cuda(cudaMemcpy(result.data(), totals.data, 2 * roots * sizeof(Total),
                        cudaMemcpyDeviceToHost),
             "download totals");
  if (config.timing) {
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    std::cerr << "traversal: "
              << std::chrono::duration<double, std::milli>(elapsed).count()
              << " ms\n";
  }
  unsigned overflow;
  check_cuda(cudaMemcpy(&overflow, counters.data + 1, sizeof(unsigned),
                        cudaMemcpyDeviceToHost),
             "check overflow");
  if (overflow)
    throw std::overflow_error("perft exceeds 128 bits");
  return result;
}
} // namespace
std::vector<NodeCount> gpu_perft_batch(const std::vector<Board> &boards,
                                       int depth, const GpuConfig &config) {
  return search(boards, depth, config, true);
}
NodeCount gpu_perft_sum_bfs(const std::vector<Board> &boards, int depth,
                            const GpuConfig &config) {
  return boards.empty() ? 0 : search(boards, depth, config, false).front();
}
} // namespace gpu_perft
