#pragma once

// Kernels that generate moves and write child positions.

#include <type_traits>

#include "chess_position.hpp"

namespace gpu_perft {

// 128-bit totals consist of two of these, the low one first.
using Total = unsigned long long;

constexpr unsigned kWarpSize = 32;
constexpr unsigned kFullWarp = 0xffffffff;

__device__ __forceinline__ unsigned global_index() {
  return blockDim.x * blockIdx.x + threadIdx.x;
}
__device__ __forceinline__ unsigned lane_index() {
  return threadIdx.x % kWarpSize;
}

// Sum over this lane and all lower ones. Needs the whole warp.
__device__ __forceinline__ unsigned warp_prefix_sum(unsigned value) {
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    const unsigned lower = __shfl_up_sync(kFullWarp, value, d);
    if (lane_index() >= d)
      value += lower;
  }
  return value;
}

// Leaves the sum over the warp in lane 0. Needs the whole warp.
__device__ __forceinline__ Total warp_sum(Total value) {
#pragma unroll
  for (int d = 16; d; d /= 2)
    value += __shfl_down_sync(kFullWarp, value, d);
  return value;
}

// Output space for `count` items of this lane. The warp reserves it with one
// atomic operation. `fits` is false if the output is too small, but `size`
// still grows, so that the host learns how much space was needed.
struct Reservation {
  unsigned first;
  bool fits;
};
__device__ __forceinline__ Reservation reserve(unsigned count,
                                               unsigned capacity,
                                               unsigned *size) {
  const unsigned end = warp_prefix_sum(count);
  unsigned base = 0;
  if (lane_index() == 31)
    base = atomicAdd(size, end);
  base = __shfl_sync(kFullWarp, base, 31);
  return {base + end - count, base + end <= capacity};
}

// A window of 64 moves in shared memory. Two 16-bit moves share a word and each
// lane owns one column. Rare boards with more moves repeat the generation for
// the next window.
struct MoveWindow {
  static constexpr unsigned size = 64;
  static constexpr unsigned bytes_per_thread = size * sizeof(Move);

  unsigned *words;
  unsigned first = 0;

  __device__ explicit MoveWindow(unsigned *pool) : words(pool + threadIdx.x) {}

  // Returns the number of all legal moves, inside the window or not.
  __device__ __forceinline__ unsigned fill(const Position &p) {
    unsigned count = 0;
    for_each_legal_move<White>(p.unpack(), [&](Move m) {
      const unsigned index = count++ - first;
      if (index < size) {
        unsigned &word = words[(index >> 1) * blockDim.x];
        word = (index & 1) ? word | (unsigned(m.value) << 16) : m.value;
      }
    });
    return count;
  }
  __device__ __forceinline__ Move get(unsigned index) const {
    const unsigned word = words[((index - first) >> 1) * blockDim.x];
    return Move(word >> ((index & 1) * 16));
  }
  __device__ __forceinline__ void set(unsigned index, Move m) const {
    unsigned &word = words[((index - first) >> 1) * blockDim.x];
    const unsigned shift = (index & 1) * 16;
    word = (word & ~(0xffffu << shift)) | (unsigned(m.value) << shift);
  }
};

// Calls `visit` with every child of a packed position.
template <class Visit>
__device__ __forceinline__ void for_each_child(const Position &p,
                                               unsigned *pool, Visit &&visit) {
  MoveWindow moves(pool);
  unsigned count;
  do {
    count = moves.fill(p);
    const unsigned end = min(count, moves.first + MoveWindow::size);
    for (unsigned j = moves.first; j < end; ++j)
      visit(p.child(moves.get(j)));
    moves.first += MoveWindow::size;
  } while (moves.first < count);
}

// Queue items hold an 18-bit parent index and a 14-bit move. Captures need no
// mark because advance() always clears the destination. A promotion stores its
// piece in the destination rank, which is known to be the last one.
struct QueuedMove {
  static constexpr unsigned move_bits = 14;
  static constexpr unsigned max_parents = 1u << (32 - move_bits);
  static constexpr unsigned special = 1u << 12, promotion = 2u << 12;

  unsigned item;

  __device__ __forceinline__ static unsigned pack(unsigned parent, Move m) {
    unsigned code = m.value & 0xfff;
    if (m.is_promotion())
      code = (code & 0x1ff) | promotion |
             (unsigned(m.promotion_piece() - Knight) << 9);
    else if (m.kind() != MoveQuiet && m.kind() != MoveCapture)
      code |= special;
    return (parent << move_bits) | code;
  }
  __device__ __forceinline__ unsigned parent() const {
    return item >> move_bits;
  }
  __device__ __forceinline__ Move move() const {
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

// Boards in memory have White to move, so children are mirrored. Every lane
// takes part, including padding lanes in the last warp.
__global__ void expand_standard(Positions input, unsigned n, Positions output,
                                unsigned capacity, unsigned *size) {
  const unsigned i = global_index();
  Move moves[kMaxMoves];
  Board board;
  unsigned count = 0, root = 0;
  if (i < n) {
    const Position p = input.get(i);
    root = p.root;
    board = p.unpack();
    count = generate_legal_moves(board, moves);
  }
  const auto [first, fits] = reserve(count, capacity, size);
  if (!fits)
    return;
  for (unsigned j = 0; j < count; ++j)
    output.set(first + j,
               Position::pack(make_move(board, moves[j]), root).reverse());
}

// Writes child positions, or queued moves if `Output` points to integers. Every
// lane takes part, including padding lanes in the last warp.
template <class Output>
__global__ void __launch_bounds__(256, 2)
    expand(Positions input, unsigned n, Output output, unsigned capacity,
           unsigned *size) {
  const unsigned i = global_index();
  extern __shared__ unsigned pool[];
  MoveWindow moves(pool);
  Position p{};
  unsigned count = 0;
  if (i < n) {
    p = input.get(i);
    count = moves.fill(p);
  }
  const auto [first, fits] = reserve(count, capacity, size);
  if (!fits)
    return;
  for (unsigned j = 0; j < count; ++j) {
    if (j == moves.first + MoveWindow::size) {
      moves.first = j;
      moves.fill(p);
    }
    if constexpr (std::is_same_v<Output, unsigned *>)
      output[first + j] = QueuedMove::pack(i, moves.get(j));
    else
      output.set(first + j, p.child(moves.get(j)));
  }
}

} // namespace gpu_perft
