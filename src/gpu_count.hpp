#pragma once

// Kernels that count the last one or two plies.

#include "chess_bulk.hpp"
#include "gpu_merge.hpp"

namespace gpu_perft {

// A third block of these kernels can be resident on architectures with enough
// shared memory for its queues. Blocks of 256 threads stage 43 KiB, so three
// fit into Hopper's 228 KiB per SM but not Ada's 100 KiB. The higher occupancy
// outweighs the extra spills from limiting registers to 85 per thread there.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define GPU_PERFT_COUNT_MIN_BLOCKS 3
#else
#define GPU_PERFT_COUNT_MIN_BLOCKS 2
#endif

__device__ __forceinline__ void add_total(Total *totals, unsigned root,
                                          Total sum, unsigned *overflow) {
  // Only a carry out of the low word requires a second atomic operation.
  if (sum && atomicAdd(totals + 2ull * root, sum) > ~Total(0) - sum &&
      atomicAdd(totals + 2ull * root + 1, 1ULL) == ~Total(0))
    atomicExch(overflow, 1u);
}

// Shared memory of one warp for counting two plies in bulk. Every lane counts
// the regular moves of its own parent and stages the irregular ones. The warp
// then drains all staged moves together, so lanes with few moves do not idle.
struct WarpQueue {
  static constexpr unsigned slots = 32;
  Bitboard planes[4][kWarpSize];
  unsigned state[kWarpSize], weight[kWarpSize];
  unsigned short moves[slots][kWarpSize];
  // Lane and slot of each staged move, without gaps.
  unsigned short order[slots * kWarpSize];

  static constexpr unsigned bytes_per_thread();

  __device__ __forceinline__ void set_parent(unsigned lane, const Position &p) {
    planes[0][lane] = p.a;
    planes[1][lane] = p.b;
    planes[2][lane] = p.c;
    planes[3][lane] = p.white;
    state[lane] = p.state;
  }
  __device__ __forceinline__ Position parent(unsigned lane) const {
    return {planes[0][lane], planes[1][lane], planes[2][lane],
            planes[3][lane], state[lane],     0};
  }
};
constexpr unsigned WarpQueue::bytes_per_thread() {
  return sizeof(WarpQueue) / kWarpSize;
}

// Returns this lane's part of the warp total. Lanes without a parent pass
// valid = false and still help with the queue. With Shared = false each lane
// drains only its own moves, which keeps the results of parents apart.
template <bool Weighted, bool Shared>
__device__ __forceinline__ Total count_two_plies_bulk(const Position &p,
                                                      bool valid) {
  extern __shared__ WarpQueue queues[];
  WarpQueue &q = queues[threadIdx.x / kWarpSize];
  const unsigned lane = lane_index();
  Total sum = 0;
  if (Shared && valid) {
    q.set_parent(lane, p);
    if (Weighted)
      q.weight[lane] = p.root;
  }
  // Repeat generation in the rare case that the staging area overflows.
  for (unsigned first = 0;; first += WarpQueue::slots) {
    // `king_only` has a bit for each staged move that needs count_king_moves().
    unsigned count = 0, king_only = 0;
    if (valid) {
      const unsigned regular = count_regular(p, [&](Move m, bool king) {
        const unsigned slot = count++ - first;
        if (slot < WarpQueue::slots) {
          q.moves[slot][lane] = m.value;
          king_only |= unsigned(king) << slot;
        }
      });
      if (!first)
        sum += Weighted ? Total(regular) * p.root : regular;
    }
    const bool more = count > first + WarpQueue::slots;
    const unsigned staged =
        count > first ? min(count - first, WarpQueue::slots) : 0;
    if constexpr (Shared) {
      // Those that need all replies come first.
      const unsigned steps = __popc(king_only), full = staged - steps;
      const unsigned ends = warp_prefix_sum(steps << 16 | full);
      const unsigned totals = __shfl_sync(kFullWarp, ends, 31);
      const unsigned total = totals & 0xffff, all = total + (totals >> 16);
      unsigned at = (ends & 0xffff) - full;
      unsigned king_at = total + (ends >> 16) - steps;
      for (unsigned j = 0; j < staged; ++j)
        q.order[king_only >> j & 1 ? king_at++ : at++] = (j << 5) | lane;
      __syncwarp();
      for (unsigned j = total + lane; j < all; j += kWarpSize) {
        const unsigned item = q.order[j], owner = item & 31;
        const Move move(q.moves[item >> 5][owner]);
        const unsigned replies =
            count_king_moves(q.parent(owner).advance(move));
        sum += Weighted ? Total(replies) * q.weight[owner] : replies;
      }
      for (unsigned j = lane; j < total; j += kWarpSize) {
        const unsigned item = q.order[j], owner = item & 31;
        const Move move(q.moves[item >> 5][owner]);
        const unsigned replies = count_replies(q.parent(owner).advance(move));
        sum += Weighted ? Total(replies) * q.weight[owner] : replies;
      }
      __syncwarp();
      if (!__any_sync(kFullWarp, more))
        break;
    } else {
      for (unsigned j = 0; j < staged; ++j)
        sum += king_only >> j & 1
                   ? count_king_moves(p.advance(Move(q.moves[j][lane])))
                   : count_replies(p.advance(Move(q.moves[j][lane])));
      if (!more)
        break;
    }
  }
  return sum;
}

// Counts two plies below each move in a queue filled by expand(). Weighted
// batches multiply each count by the paths reaching its parent, or by those in
// `merged` if equal children were merged.
template <bool Weighted>
__global__ void __launch_bounds__(256, GPU_PERFT_COUNT_MIN_BLOCKS)
    finish_moves(Positions parents, const unsigned *moves,
                 const unsigned *length, Total *totals, unsigned *overflow,
                 MoveTable merged) {
  const unsigned n = *length, lane = lane_index();
  Total value = 0;
  // Whole warps advance together since their lanes share a queue.
  for (unsigned i = global_index(); i - lane < n; i += blockDim.x * gridDim.x) {
    Position p{};
    if (i < n) {
      const QueuedMove queued{moves[i]};
      p = parents.get(queued.parent()).advance(queued.move());
      if (Weighted && merged.slots)
        p.root = merged.paths(p, queued.item);
      p = p.reverse();
    }
    value += count_two_plies_bulk<Weighted, true>(p, i < n);
    // One round adds less than 2^53 per lane. Leave room to sum the warp.
    if (Weighted && (value >> 57)) {
      add_total(totals, 0, value, overflow);
      value = 0;
    }
  }
  // Unweighted, even the whole batch is bounded by 2^18 * 256^3.
  value = warp_sum(value);
  if (lane == 0)
    add_total(totals, 0, value, overflow);
}

enum class LeafCounter {
  Standard, // boards keep their colors and use make_move()
  Classic,  // packed positions, every child is made
  Bulk,     // packed positions, regular moves are counted in bulk
};

template <LeafCounter Counter, int Plies>
__device__ __forceinline__ unsigned count_leaves(const Position &p) {
  unsigned count = 0;
  if constexpr (Counter == LeafCounter::Standard) {
    const Board board = p.unpack();
    if constexpr (Plies == 1)
      return count_legal_moves(board);
    Move moves[kMaxMoves];
    const int n = generate_legal_moves(board, moves);
    for (int j = 0; j < n; ++j)
      count += count_legal_moves(make_move(board, moves[j]));
  } else {
    if constexpr (Plies == 1)
      return count_legal_moves<White>(p.unpack());
    extern __shared__ unsigned pool[];
    for_each_child(p, pool, [&](const Position &child) {
      count += count_legal_moves<White>(child.unpack());
    });
  }
  return count;
}

// Counts one or two plies. Split searches add to the total of each root move,
// others multiply by the number of paths.
template <LeafCounter Counter, int Plies, bool Split>
__global__ void __launch_bounds__(256, GPU_PERFT_COUNT_MIN_BLOCKS)
    finish(Positions input, unsigned n, Total *totals, unsigned *overflow) {
  const unsigned i = global_index();
  Position p{};
  if (i < n)
    p = input.get(i);
  Total sum = 0;
  if constexpr (Counter == LeafCounter::Bulk && Plies == 2)
    sum = count_two_plies_bulk<!Split, !Split>(p, i < n);
  else if (i < n)
    sum = Total(count_leaves<Counter, Plies>(p)) * (Split ? 1 : p.root);

  // Siblings usually share a root. Mixed warps accumulate individually.
  const unsigned root = Split ? p.root : 0;
  if (!Split ||
      __all_sync(kFullWarp, root == __shfl_sync(kFullWarp, root, 0))) {
    // At most 32 * 256^2 * (2^32-1), which fits.
    sum = warp_sum(sum);
    if (lane_index())
      return;
  }
  add_total(totals, root, sum, overflow);
}

} // namespace gpu_perft
