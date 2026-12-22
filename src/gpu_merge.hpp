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
// every side key and is null if all positions are kept.
struct KeyFilter {
  const unsigned *keys = nullptr;
  // The keys still useful after the next ply, null at the division.
  const unsigned *next = nullptr;
  bool waiting = false; // which side the key describes

  __device__ __forceinline__ bool contains(const Position &p) const {
    if (!keys)
      return true;
    const unsigned key = side_key(p, waiting);
    if (!has(keys, key))
      return false;
    if (!next || has(next, key))
      return true;
    // The key has to change. See if this position allows it.
    const auto wanted = [&](unsigned after) { return has(next, after); };
    return waiting ? any_key_after_captures(key, attacked_key(p), wanted)
                   : any_key_after_move(key, KeyMoves(p), wanted);
  }

  __device__ __forceinline__ static bool has(const unsigned *set,
                                             unsigned key) {
    return set[key >> 5] >> (key & 31) & 1;
  }
};
constexpr unsigned kKeyWords = 1u << (kSideKeyBits - 5);

__global__ void select_cube(KeyCube cube, unsigned *keys) {
  const unsigned i = global_index();
  if (i >= kKeyWords)
    return;
  unsigned word = 0;
  for (unsigned b = 0; b < 32; ++b)
    word |= unsigned(cube.contains(i << 5 | b)) << b;
  keys[i] = word;
}

// Selects the keys that may turn into one of `next` with one move.
__global__ void select_predecessors(const unsigned *next, unsigned *keys,
                                    bool own_move) {
  const unsigned i = global_index();
  if (i >= kKeyWords)
    return;
  const auto wanted = [&](unsigned key) { return KeyFilter::has(next, key); };
  unsigned word = 0;
  for (unsigned b = 0; b < 32; ++b) {
    const unsigned key = i << 5 | b;
    word |= unsigned(own_move ? any_key_after_move(key, KeyMoves(), wanted)
                              : any_key_after_reply(key, wanted))
            << b;
  }
  keys[i] = word;
}

// Merging within one batch

// Slots hold the index of a representative in the low word and its path count
// in the high word, so one atomic operation updates both.
__global__ void group_positions(const Position *input, unsigned n, Total *table,
                                unsigned mask, KeyFilter filter) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  const Position p = input[i];
  if (!filter.contains(p))
    return;
  const Total weight = Total(p.root) << 32;
  unsigned slot = table_slot(position_hash(p), mask);
  for (;; slot = (slot + 1) & mask) {
    Total old = atomicCAS(table + slot, 0ULL, weight | i);
    if (!old)
      return;
    if (!p.same_board(input[unsigned(old)]))
      continue;
    while (old <= ~Total(0) - weight) {
      const Total seen = atomicCAS(table + slot, old, old + weight);
      if (seen == old)
        return;
      old = seen;
    }
  }
}

__global__ void compact_positions(const Position *input, Position *output,
                                  const Total *table, unsigned slots,
                                  unsigned *size) {
  const unsigned i = global_index();
  if (i >= slots || !table[i])
    return;
  const Total entry = table[i];
  Position p = input[unsigned(entry)];
  p.root = unsigned(entry >> 32);
  output[atomicAdd(size, 1u)] = p;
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

__global__ void select_positions(const Position *input, unsigned n,
                                 Position *output, unsigned *size,
                                 HashRange range) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  const Position p = input[i];
  if (range.contains(p))
    output[atomicAdd(size, 1u)] = p;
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

__global__ void count_groups(const Position *input, unsigned n,
                             unsigned *groups) {
  const unsigned i = global_index();
  if (i < n)
    atomicAdd(groups + waiting_group(input[i]), 1u);
}

// `groups` holds the first free place of each group.
__global__ void order_groups(const Position *input, unsigned n,
                             unsigned *groups, unsigned *order) {
  const unsigned i = global_index();
  if (i < n)
    order[atomicAdd(groups + waiting_group(input[i]), 1u)] = i;
}

// Tables shared between batches

// Slots hold the index of a representative plus one in the low word and other
// bits of its hash in the high word. Most lookups of a different position then
// end without reading its board. Path counts live in the boards, which a match
// has to read anyway.
//
// The representatives in `dense` stay valid until the host drains the table. A
// busy slot is skipped to avoid waiting on another lane of the same warp.
__device__ __forceinline__ void insert_shared(const Position &p,
                                              Position *dense, Total *slots,
                                              unsigned size, unsigned *used) {
  constexpr Total busy = 0xffffffffULL;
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
      dense[dst] = p;
      slot.store(Total(tag) << 32 | (dst + 1), cuda::memory_order_release);
      return;
    }
    if (old == busy || unsigned(old >> 32) != tag)
      continue;
    Position &match = dense[unsigned(old) - 1];
    if (!p.same_board(match))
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
__global__ void __launch_bounds__(256, 2)
    expand_into(const Position *input, const unsigned *order, unsigned first,
                unsigned n, Position *dense, Total *slots, unsigned size,
                unsigned *used, HashRange range, KeyFilter filter) {
  const unsigned i = global_index();
  if (i >= n)
    return;
  extern __shared__ unsigned pool[];
  const Position p = input[order ? order[first + i] : first + i];
  const bool everything = range.everything();
  for_each_child(p, pool, [&](const Position &child) {
    if ((everything || range.contains(child)) && filter.contains(child))
      insert_shared(child, dense, slots, size, used);
  });
}

} // namespace gpu_perft
