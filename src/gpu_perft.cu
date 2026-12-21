#include "chess.hpp"
#include "chess_movegen.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpu_perft {

__device__ Lines g_lines[kBoardSquares];

namespace {

void check_cuda(cudaError_t error, const char *what) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(error));
  }
}
void initialize_device_slider_tables() {
  Lines lines[64]{};
  for (int i = 0; i < 64; ++i) {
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
__global__ void __launch_bounds__(256, 2)
    expand(const Position *input, unsigned n, Position *output,
           unsigned capacity, unsigned *size) {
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
    output[base + prefix - count + j] = p.child(moves.get(j));
  }
}

using Total = unsigned long long;
// Total searches reuse the root field as a path multiplicity. Each bucket
// holds a representative index and weight in one indivisible update.
// Never merge on a hash alone. If a weight fills up, use another bucket.
__global__ void group_positions(const Position *input, unsigned n, Total *table,
                                unsigned mask) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  Position p = input[i];
  Bitboard h = (p.a * 0x9e3779b97f4a7c15ULL) ^ (p.b * 0xbf58476d1ce4e5b9ULL) ^
               (p.c * 0x94d049bb133111ebULL) ^ p.white ^ p.state;
  h = (h ^ (h >> 30)) * 0xbf58476d1ce4e5b9ULL;
  unsigned slot = unsigned(h ^ (h >> 32)) & mask;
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

template <bool Two, bool Split, bool Packed>
__global__ void __launch_bounds__(256, 2)
    finish(const Position *input, unsigned n, Total *totals,
           unsigned *overflow) {
  unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
  Total sum = 0;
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
          sum += count_legal_moves(make_move(board, moves[j]));
      } else
        sum = count_legal_moves(board);
    } else if constexpr (Two) {
      extern __shared__ unsigned pool[];
      Window moves{pool + threadIdx.x, 0};
      unsigned count;
      do {
        const Board board = p.unpack<true>();
        count = detail::generate_legal_moves<White>(board, moves);
        const unsigned end = min(count, moves.first + 64);
        for (unsigned j = moves.first; j < end; ++j) {
          const Board reply = p.child(moves.get(j)).unpack<true>();
          sum += detail::count_legal_moves<White>(reply);
        }
        moves.first += 64;
      } while (moves.first < count);
    } else {
      const Board board = p.unpack<true>();
      sum = detail::count_legal_moves<White>(board);
    }
  }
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
  if (sum && atomicAdd(totals + 2ull * root, sum) > ~Total(0) - sum &&
      atomicAdd(totals + 2ull * root + 1, 1ULL) == ~Total(0))
    atomicExch(overflow, 1u);
}

template <class T> struct Buffer {
  T *data = nullptr;
  explicit Buffer(size_t n) {
    check_cuda(cudaMalloc(&data, n * sizeof(T)), "allocate perft buffer");
  }
  Buffer(const Buffer &) = delete;
  ~Buffer() { cudaFree(data); }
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

  void visit(const Position *input, unsigned n, int depth) {
    if (!n)
      return;
    unsigned blocks = (n + threads - 1) / threads;
    if (depth == 1 || (depth == 2 && n >= 65536)) {
#define LAUNCH(two, divide)                                                    \
  if (packed)                                                                  \
    finish<two, divide, true><<<blocks, threads, two ? threads * 128 : 0>>>(   \
        input, n, totals, size + 1);                                           \
  else                                                                         \
    finish<two, divide, false><<<blocks, threads>>>(input, n, totals, size + 1)
      if (depth == 1) {
        if (split) {
          LAUNCH(false, true);
        } else {
          LAUNCH(false, false);
        }
      } else {
        if (split) {
          LAUNCH(true, true);
        } else {
          LAUNCH(true, false);
        }
      }
#undef LAUNCH
      check_cuda(cudaGetLastError(), "count leaves");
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
  Buffer<unsigned> counters(2);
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
  Buffer<Position> storage(batch + size_t(depth - 1) * capacity);
  Buffer<Position> scratch(cache ? capacity : 1);
  Buffer<Total> table(cache ? capacity * 2 : 1);
  Search traversal{storage.data + batch,
                   capacity,
                   threads,
                   counters.data,
                   totals.data,
                   split,
                   cache ? scratch.data : nullptr,
                   table.data,
                   config.packed};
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
  std::vector<NodeCount> result(roots);
  static_assert(sizeof(NodeCount) == 2 * sizeof(Total) &&
                __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__);
  check_cuda(cudaMemcpy(result.data(), totals.data, 2 * roots * sizeof(Total),
                        cudaMemcpyDeviceToHost),
             "download totals");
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
