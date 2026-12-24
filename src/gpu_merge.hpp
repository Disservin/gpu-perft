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

// Drops positions that cannot reach the part any more. `keys` has one bit for
// every value of the key bits in `mask` and is null if all positions are kept.
struct KeyFilter {
  const unsigned *keys = nullptr;
  // The keys still useful after the next ply, null at the division.
  const unsigned *next = nullptr;
  const unsigned *index = nullptr; // see KeyIndex
  SideKey mask = 0;
  bool waiting = false; // which side the key describes

  __device__ __forceinline__ bool contains(const Position &p) const {
    if (!keys)
      return true;
    const SideKey key = side_key(p, waiting);
    if (!has(keys, key))
      return false;
    if (!next || has(next, key))
      return true;
    // The key has to change. See if this position allows it.
    const auto wanted = [&](SideKey after) { return has(next, after); };
    return waiting ? any_key_after_reply(key, attacked_key(p) & mask, wanted)
                   : any_key_after_move(p, mask, wanted);
  }

  __device__ __forceinline__ bool has(const unsigned *set, SideKey key) const {
    const unsigned i = KeyIndex::get(index, key);
    return set[i >> 5] >> (i & 31) & 1;
  }
};

// Selects the keys that may turn into one of filter.next with one move.
__global__ void select_predecessors(KeyFilter filter, unsigned *keys,
                                    unsigned count) {
  const unsigned word = global_index();
  if (word >= (count + 31) / 32)
    return;
  const auto wanted = [&](SideKey key) { return filter.has(filter.next, key); };
  unsigned bits = 0;
  for (unsigned b = 0; b < 32 && (word << 5 | b) < count; ++b) {
    const SideKey key = KeyIndex::key(filter.mask, word << 5 | b);
    bits |=
        unsigned(filter.waiting ? any_key_after_reply(key, key, wanted)
                                : any_key_after_move(key, filter.mask, wanted))
        << b;
  }
  keys[word] = bits;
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

// Ordering parents by group

// Captures do change the waiting side. Few of them take pawns, so parents are
// ordered by the waiting pawns first and by all waiting pieces second.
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
// busy slot is skipped to avoid waiting on another lane of the same warp.
__device__ __forceinline__ void insert_shared(const Position &p,
                                              CompactPosition *dense,
                                              Total *slots, unsigned size,
                                              unsigned *used) {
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
      dense[dst] = entry;
      slot.store(Total(tag) << 32 | (dst + 1), cuda::memory_order_release);
      return;
    }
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

// Expands parents straight into a shared table, keeping children in a range.
// `order` may be null.
template <class Input>
__global__ void __launch_bounds__(256, 2)
    expand_into(Input input, const unsigned *order, unsigned first, unsigned n,
                CompactPosition *dense, Total *slots, unsigned size,
                unsigned *used, HashRange range, KeyFilter filter) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  extern __shared__ unsigned pool[];
  const Position p = input.get(order ? order[first + i] : first + i);
  const bool everything = range.everything();
  for_each_child(p, pool, [&](const Position &child) {
    if ((everything || range.contains(child)) && filter.contains(child))
      insert_shared(child, dense, slots, size, used);
  });
}

// Prepares a batch from a shared table for counting, which reads every parent
// many times.
__global__ void unpack_positions(CompactPositions input, unsigned n,
                                 Positions output) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  const CompactPosition p = input.data[i];
  output.boards[i] = p.board();
  output.roots[i] = p.root;
}

} // namespace gpu_perft
