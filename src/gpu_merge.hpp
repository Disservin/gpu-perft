#pragma once

// Kernels that merge equal positions and select or order them by hash.
//
// Total searches use the root field as the number of paths to a position.
// Positions are never merged on a hash alone. If a count fills up, another slot
// takes over.

#include <cuda/atomic>

#include "gpu_expand.hpp"
#include "side_key.hpp"

namespace gpu_perft {

constexpr Total kMix1 = 0x9e3779b97f4a7c15ULL;
constexpr Total kMix2 = 0xbf58476d1ce4e5b9ULL;
constexpr Total kMix3 = 0x94d049bb133111ebULL;

__device__ __forceinline__ Total hash_planes(Bitboard a, Bitboard b, Bitboard c,
                                             Bitboard rest) {
  const Total h = (a * kMix1) ^ (b * kMix2) ^ (c * kMix3) ^ rest;
  return (h ^ (h >> 30)) * kMix2;
}

__device__ __forceinline__ Total position_hash(const Position &p) {
  return hash_planes(p.a, p.b, p.c, p.white ^ p.state);
}

// Hashes the pieces of the side that is not to move. A quiet move leaves them
// alone, so all quiet predecessors of a position share this key. Grouping
// parents by it brings equal children together.
__device__ __forceinline__ Total waiting_hash(const Position &p) {
  const Total h =
      hash_planes(p.a & ~p.white, p.b & ~p.white, p.c & ~p.white, 0);
  return h ^ (h >> 27);
}

__device__ __forceinline__ unsigned table_slot(Total hash, unsigned mask) {
  return unsigned(hash ^ (hash >> 32)) & mask;
}

// Pruning for one part of a planned search

// Drops positions that cannot reach the part any more.
struct KeyFilter {
  KeyTarget target;
  int plies = -1; // until the division, negative if all positions are kept

  __device__ __forceinline__ bool contains(const Position &p) const {
    return plies < 0 || target.useful(p, plies);
  }
};

// Repeated once per move and capture, this fills the costs of a target. A lane
// may read values that others have just improved, which does no harm.
__global__ void fill_pawn_costs(SideKey mask, const unsigned *index,
                                PawnCosts *costs, unsigned count) {
  const unsigned i = global_index();
  if (i < count)
    costs[i] =
        improve_pawn_costs(PawnIndex::key(mask, i), mask, [&](SideKey pawns) {
          return costs[PawnIndex::get(index, pawns)];
        });
}

// Merging within one batch

// Slots hold the index of a representative in the low word and its path count
// in the high word, so one atomic operation updates both.
__global__ void group_positions(Positions input, unsigned n, Total *table,
                                unsigned mask, KeyFilter filter) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  const PackedBoard board = input.boards[i];
  const Position p = board.unpack(input.roots[i]);
  if (!filter.contains(p))
    return;
  const Total weight = Total(p.root) << 32;
  unsigned slot = table_slot(position_hash(p), mask);
  for (;; slot = (slot + 1) & mask) {
    Total old = atomicCAS(table + slot, 0ULL, weight | i);
    if (!old)
      return;
    if (!(board == input.boards[unsigned(old)]))
      continue;
    while (old <= ~Total(0) - weight) {
      const Total seen = atomicCAS(table + slot, old, old + weight);
      if (seen == old)
        return;
      old = seen;
    }
  }
}

__global__ void compact_positions(Positions input, Positions output,
                                  const Total *table, unsigned slots,
                                  unsigned *size) {
  const unsigned i = global_index();
  if (i >= slots || !table[i])
    return;
  const Total entry = table[i];
  const unsigned dst = atomicAdd(size, 1u);
  output.boards[dst] = input.boards[unsigned(entry)];
  output.roots[dst] = unsigned(entry >> 32);
}

// Selection by hash

// Selects positions by the top 16 bits of a hash, from `first` up to `last`.
// Ranges divide work between table partitions and between devices. The hash of
// the waiting side gives ranges with few children in common.
struct HashRange {
  static constexpr unsigned end = 1u << 16;

  unsigned first = 0, last = end;
  bool waiting = true;

  GPU_PERFT_HD_INLINE bool everything() const { return !first && last == end; }
  double fraction() const { return double(last - first) / end; }
  // One of several equal parts.
  HashRange part(unsigned index, unsigned count) const {
    const unsigned size = last - first;
    return {first + size * index / count, first + size * (index + 1) / count,
            waiting};
  }
  __device__ __forceinline__ bool contains(const Position &p) const {
    const unsigned key =
        unsigned((waiting ? waiting_hash(p) : position_hash(p)) >> 48);
    return key >= first && key < last;
  }
};

__global__ void select_positions(Positions input, unsigned n, Positions output,
                                 unsigned *size, HashRange range) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  const Position p = input.get(i);
  if (range.contains(p))
    output.set(atomicAdd(size, 1u), p);
}

// Ordering positions by group

// Positions with the same waiting pieces have many children in common. Captures
// do change the waiting side. Few of them take pawns, so the waiting pawns come
// first and all waiting pieces second.
constexpr unsigned kGroups = 1u << 12;
__device__ __forceinline__ unsigned waiting_group(const Position &p) {
  const Bitboard pawns = p.a & ~(p.b | p.c | p.white);
  const unsigned high = unsigned((pawns * kMix1) >> 58);
  return (high << 6) | (unsigned(waiting_hash(p)) & 63);
}

template <class Input>
__global__ void count_groups(Input input, unsigned n, unsigned *groups) {
  const unsigned i = global_index();
  if (i < n)
    atomicAdd(groups + waiting_group(input.get(i)), 1u);
}

// `groups` holds the first free place of each group.
template <class Input>
__global__ void order_groups(Input input, unsigned n, unsigned *groups,
                             unsigned *order) {
  const unsigned i = global_index();
  if (i < n)
    order[atomicAdd(groups + waiting_group(input.get(i)), 1u)] = i;
}

// Tables shared between batches

// Slots hold the index of a representative plus one in the low word and other
// bits of its hash in the high word. Most lookups of a different position then
// end without reading its board.
//
// The representatives in `dense` stay valid until the host drains the table. A
// slot that stays busy is skipped, since it may wait for another lane of the
// same warp. Positions beyond `limit` are lost, but still counted in `used`.
__device__ __forceinline__ void insert_shared(const Position &p,
                                              CompactPosition *dense,
                                              Total *slots, unsigned size,
                                              unsigned *used, unsigned limit) {
  constexpr Total busy = 0xffffffffULL;
  const CompactPosition entry = CompactPosition::pack(p);
  const Total hash = position_hash(p);
  const unsigned tag = unsigned(hash >> 32);
  // Scales the hash to a table of any size.
  unsigned index = __umulhi(unsigned(hash) ^ tag, size);
  for (;; index = index + 1 == size ? 0 : index + 1) {
    cuda::atomic_ref<Total, cuda::thread_scope_device> slot(slots[index]);
    Total old = slot.load(cuda::memory_order_acquire);
    if (!old &&
        slot.compare_exchange_strong(old, busy, cuda::memory_order_acq_rel)) {
      const unsigned dst = atomicAdd(used, 1u);
      if (dst >= limit) {
        // Keep some slots empty, so that every lookup ends.
        slot.store(0, cuda::memory_order_release);
        return;
      }
      dense[dst] = entry;
      slot.store(Total(tag) << 32 | (dst + 1), cuda::memory_order_release);
      return;
    }
    // Another lane is about to fill the slot, maybe with the same position.
    // Give it some time, but it could wait for this one.
    for (int i = 0; old == busy && i < 32; ++i)
      old = slot.load(cuda::memory_order_acquire);
    if (old == busy || unsigned(old >> 32) != tag)
      continue;
    CompactPosition &match = dense[unsigned(old) - 1];
    if (!entry.same_board(match))
      continue;
    // If the count would overflow, another slot takes over.
    unsigned paths = match.root;
    while (paths <= ~0u - p.root) {
      const unsigned seen = atomicCAS(&match.root, paths, paths + p.root);
      if (seen == paths)
        return;
      paths = seen;
    }
  }
}

// Hashes the pieces of the mover as they stand after a move, without making it.
// The sum changes only by the squares of the move. Like waiting_hash() of the
// child, it is the same for all parents that lead to equal children.
class MoverHash {
  Total sum;

  __device__ __forceinline__ static Total factor(unsigned code) {
    return ((code & 1) ? kMix1 : 0) + ((code & 2) ? kMix2 : 0) +
           ((code & 4) ? kMix3 : 0);
  }

public:
  __device__ __forceinline__ explicit MoverHash(const Position &p)
      : sum((p.a & p.white) * kMix1 + (p.b & p.white) * kMix2 +
            (p.c & p.white) * kMix3) {}

  __device__ __forceinline__ Total after(const Position &p, Move m) const {
    const unsigned from = m.from(), to = m.to();
    const unsigned code = unsigned(p.a >> from & 1) |
                          unsigned(p.b >> from & 1) << 1 |
                          unsigned(p.c >> from & 1) << 2;
    const Total removed = factor(code);
    const Total added =
        m.is_promotion() ? factor(unsigned(m.promotion_piece()) + 1) : removed;
    Total h = sum + (added << to) - (removed << from);
    if (m.kind() == MoveKingCastle)
      h += (kMix3 << SQ_F1) - (kMix3 << SQ_H1);
    else if (m.kind() == MoveQueenCastle)
      h += (kMix3 << SQ_D1) - (kMix3 << SQ_A1);
    return (h ^ (h >> 32)) * kMix2;
  }
};

// Expands parents straight into a shared table, keeping children in a range.
// They have `plies` plies left.
// Of these, one sweep keeps those whose MoverHash is in another range. `order`
// may be null.
template <class Input>
__global__ void __launch_bounds__(256, 2)
    expand_into(Input input, const unsigned *order, unsigned first, unsigned n,
                CompactPosition *dense, Total *slots, unsigned size,
                unsigned *used, unsigned limit, HashRange range, HashRange sweep,
                KeyFilter filter, int plies) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  extern __shared__ unsigned pool[];
  const Position p = input.get(order ? order[first + i] : first + i);
  const bool everything = range.everything();
  const bool single = sweep.everything();
  const MoverHash hash(p);
  // Drop most useless moves of the key's side before making them. Moves of the
  // other side rarely change the key, so checking them early gains nothing.
  const bool all = filter.plies < 0 || filter.plies % 2;
  const SideKey key = all ? 0 : side_key(p, false);
  MoveWindow moves(pool);
  unsigned count;
  do {
    count = moves.fill(p);
    const unsigned end = min(count, moves.first + MoveWindow::size);
    // Collect the wanted moves first, so that lanes insert together.
    unsigned kept = moves.first;
    if (single && all)
      kept = end;
    else
      for (unsigned j = moves.first; j < end; ++j) {
        const Move m = moves.get(j);
        if (!single) {
          const unsigned group = unsigned(hash.after(p, m) >> 48);
          if (group < sweep.first || group >= sweep.last)
            continue;
        }
        if (all || filter.target.may_be_useful(p, key, m, filter.plies))
          moves.set(kept++, m);
      }
    for (unsigned j = moves.first; j < kept; ++j) {
      const Position child = p.child(moves.get(j));
      if ((everything || range.contains(child)) && filter.contains(child))
        insert_shared(child.without_idle_rights(plies), dense, slots, size,
                      used, limit);
    }
    moves.first += MoveWindow::size;
  } while (moves.first < count);
}

// Thinning out a full table

// Copies the positions with at least one child that the filter keeps.
__global__ void __launch_bounds__(256, 2)
    select_parents(CompactPositions input, unsigned n, CompactPosition *output,
                   unsigned *size, KeyFilter filter) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  extern __shared__ unsigned pool[];
  const Position p = input.get(i);
  MoveWindow moves(pool);
  unsigned count;
  do {
    count = moves.fill(p);
    const unsigned end = min(count, moves.first + MoveWindow::size);
    for (unsigned j = moves.first; j < end; ++j)
      if (filter.contains(p.child(moves.get(j)))) {
        output[atomicAdd(size, 1u)] = input.data[i];
        return;
      }
    moves.first += MoveWindow::size;
  } while (moves.first < count);
}

// Fills empty slots for positions that are all different, see insert_shared().
__global__ void index_positions(CompactPositions input, unsigned n,
                                Total *slots, unsigned size) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  const Total hash = position_hash(input.get(i));
  const unsigned tag = unsigned(hash >> 32);
  unsigned index = __umulhi(unsigned(hash) ^ tag, size);
  while (atomicCAS(slots + index, 0ULL, Total(tag) << 32 | (i + 1)))
    index = index + 1 == size ? 0 : index + 1;
}

// Merging queued moves

// Finds moves of one batch that lead to the same position. Slots hold a queue
// item in the low word and the number of paths in the high word. Boards are not
// stored but made again from the item to compare them.
//
// A move that finds no slot nearby stays in the queue with the paths of its
// parent. Its slots never change their items, so the reader misses it as well.
struct MoveTable {
  static constexpr unsigned max_probes = 16;
  // Small batches keep the table and their boards in the L2 cache.
  static constexpr unsigned max_parents = 1u << 17;
  static constexpr unsigned slots_per_parent = 32;

  Total *slots = nullptr;
  unsigned mask = 0;

  // `p` is the position after the move, before it is mirrored. Returns whether
  // the item represents its position and has to be counted.
  __device__ __forceinline__ bool insert(Positions parents, const Position &p,
                                         unsigned item) const {
    const Total weight = Total(p.root) << 32;
    unsigned slot = table_slot(position_hash(p), mask);
    for (unsigned i = 0; i < max_probes; ++i, slot = (slot + 1) & mask) {
      Total old = atomicCAS(slots + slot, 0ULL, weight | item);
      if (!old)
        return true;
      const QueuedMove other{unsigned(old)};
      if (!p.same_board(parents.get(other.parent()).advance(other.move())))
        continue;
      // If the count would overflow, another slot takes over.
      while (old <= ~Total(0) - weight) {
        const Total seen = atomicCAS(slots + slot, old, old + weight);
        if (seen == old)
          return false;
        old = seen;
      }
    }
    return true;
  }

  // The number of paths to the position of a queued item.
  __device__ __forceinline__ unsigned paths(const Position &p,
                                            unsigned item) const {
    unsigned slot = table_slot(position_hash(p), mask);
    for (unsigned i = 0; i < max_probes; ++i, slot = (slot + 1) & mask) {
      const Total entry = slots[slot];
      if (entry && unsigned(entry) == item)
        return unsigned(entry >> 32);
    }
    return p.root;
  }
};

// Queues one move for each distinct child. Every lane takes part.
__global__ void __launch_bounds__(256, 2)
    expand_distinct(Positions input, unsigned n, unsigned *output,
                    unsigned capacity, unsigned *size, MoveTable table) {
  const unsigned i = global_index();
  extern __shared__ unsigned pool[];
  MoveWindow moves(pool);
  Position p{};
  if (i < n)
    p = input.get(i);
  for (bool more = true; more; moves.first += MoveWindow::size) {
    const unsigned count = i < n ? moves.fill(p) : 0;
    const unsigned end = min(count, moves.first + MoveWindow::size);
    unsigned kept = 0;
    for (unsigned j = moves.first; j < end; ++j) {
      const Move m = moves.get(j);
      if (table.insert(input, p.advance(m), QueuedMove::pack(i, m)))
        moves.set(moves.first + kept++, m);
    }
    const auto [first, fits] = reserve(kept, capacity, size);
    if (fits)
      for (unsigned j = 0; j < kept; ++j)
        output[first + j] = QueuedMove::pack(i, moves.get(moves.first + j));
    more = __any_sync(kFullWarp, count > moves.first + MoveWindow::size);
  }
}

// Prepares a batch from a shared table for counting, which reads every parent
// many times. `order` may be null.
__global__ void unpack_positions(CompactPositions input, const unsigned *order,
                                 unsigned first, unsigned n, Positions output) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  const CompactPosition p = input.data[order ? order[first + i] : first + i];
  output.boards[i] = p.board();
  output.roots[i] = p.root;
}

} // namespace gpu_perft
