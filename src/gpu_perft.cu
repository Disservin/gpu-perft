#include "perft.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "checkpoint.hpp"
#include "gpu_count.hpp"
#include "gpu_expand.hpp"
#include "gpu_merge.hpp"
#include "parts.hpp"
#include "progress.hpp"

namespace gpu_perft {

namespace {

// Host access to device memory

void check_cuda(cudaError_t error, const char *what) {
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             cudaGetErrorString(error));
}
// Reports a failure of the kernel launched last.
void check_launch(const char *what) { check_cuda(cudaGetLastError(), what); }

template <class T>
void clear(T *device, size_t count, const char *what,
           cudaStream_t stream = nullptr) {
  check_cuda(stream ? cudaMemsetAsync(device, 0, count * sizeof(T), stream)
                    : cudaMemset(device, 0, count * sizeof(T)),
             what);
}
template <class T>
void upload(T *device, const T *host, size_t count, const char *what) {
  check_cuda(
      cudaMemcpy(device, host, count * sizeof(T), cudaMemcpyHostToDevice),
      what);
}
template <class T>
void download(T *host, const T *device, size_t count, const char *what) {
  check_cuda(
      cudaMemcpy(host, device, count * sizeof(T), cudaMemcpyDeviceToHost),
      what);
}
unsigned read(const unsigned *device, const char *what) {
  unsigned value;
  download(&value, device, 1, what);
  return value;
}

// Held while sizing buffers by the free memory and allocating them. Otherwise
// workers on one device count the same memory twice, and Windows swaps.
std::mutex allocating;

size_t free_memory() {
  size_t available, total;
  check_cuda(cudaMemGetInfo(&available, &total), "query free memory");
  return available;
}

// Threads per block on the current device, in whole warps. Larger blocks pay
// off from Hopper on, where three of them fit into the shared memory of an SM.
int block_size(int requested) {
  if (requested == 0) {
    int device, major;
    check_cuda(cudaGetDevice(&device), "query device");
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor,
                                      device),
               "query device architecture");
    requested = major >= 9 ? 256 : 128;
  }
  return std::clamp(requested, 32, 256) / 32 * 32;
}

template <class T> struct Buffer {
  T *data = nullptr;
  size_t size = 0;
  bool borrowed = false;

  Buffer() = default;
  explicit Buffer(size_t n) { allocate(n); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  ~Buffer() { release(); }

  void allocate(size_t n) {
    release();
    if (n)
      check_cuda(cudaMalloc(&data, n * sizeof(T)), "allocate perft buffer");
    size = n;
  }
  // Uses memory that belongs to somebody else.
  void borrow(T *memory, size_t n) {
    release();
    data = memory;
    size = n;
    borrowed = true;
  }
  void release() {
    if (data && !borrowed)
      cudaFree(data);
    borrowed = false;
    data = nullptr;
    size = 0;
  }
};

struct PositionBuffer {
  Buffer<PackedBoard> boards;
  Buffer<unsigned> roots;

  void allocate(size_t n) {
    release();
    boards.allocate(n);
    roots.allocate(n);
  }
  void release() {
    boards.release();
    roots.release();
  }
  Positions view() const { return {boards.data, roots.data}; }
};

// Block size of kernels that treat every item alone.
constexpr unsigned kSimpleBlock = 256;

constexpr unsigned blocks_for(unsigned items, unsigned block = kSimpleBlock) {
  return (items + block - 1) / block;
}

// Planning. Workers must agree on the first two answers, which therefore depend
// on the options alone.

// Counts the last three plies through a queue of moves.
bool wants_queue(int depth, const GpuConfig &config, bool split) {
  return depth >= 3 && !split && config.packed && config.fast_count &&
         !config.materialize;
}

// Merges positions across batches. This pays off once the frontier outgrows
// one batch.
bool wants_tables(int depth, const GpuConfig &config, bool split, bool queue) {
  if (depth < 3 || split || !config.cache || !config.packed)
    return false;
  return config.leaf_tables == LeafTables::On ||
         (config.leaf_tables == LeafTables::Auto && queue && depth >= 8);
}

// Upper levels hold far fewer positions than the last one. Merging them
// completely removes repeated work from every level below.
constexpr int kMaxTables = 8;
// Planned searches merge up to 7 plies before the end, from depth 16 up to 9
// and from depth 17 up to 10. Above that, merging within batches is enough.
int planned_levels(int depth) {
  return depth >= 17 ? 8 : depth == 16 ? 7 : std::clamp(depth - 8, 2, 5);
}
int wanted_levels(int depth, bool queue) {
  return queue ? std::clamp(depth - 8, 1, 4) : 1;
}

// Whether to divide the search by a plan. Otherwise the highest table overflows
// in deep searches, and then every level below repeats work.
bool wants_plan(int depth, const GpuConfig &config, bool split) {
  const bool queue = wants_queue(depth, config, split);
  if (!queue || !wants_tables(depth, config, split, queue) || depth < 8 ||
      config.checkpoint_parts > 0)
    return false;
  return config.plan || depth >= 12;
}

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

// Decides where workers divide the search.
Share divide(int depth, const GpuConfig &config, bool split) {
  Share share;
  const bool queue = wants_queue(depth, config, split);
  if (!wants_tables(depth, config, split, queue)) {
    // Four plies give thousands of positions, enough for an even division.
    share.depth = std::max(3, depth - 4);
    share.range.waiting = false;
  } else if (wanted_levels(depth, queue) >= 2) {
    // The last table then receives parents with few children in common.
    share.depth = 4;
  } else {
    // Only the last table remains. Equal positions meet on the same device.
    share.depth = 3;
    share.range.waiting = false;
  }
  return share;
}

// Every part repeats the plies above the division, which takes a growing share
// of deep searches. Startpos parts take seconds up to depth 12.
unsigned default_parts(int depth) { return 4u << std::clamp(depth - 11, 0, 8); }

// Counts batches of a planned part next to other lanes. While the last kernel
// of one batch runs out of work, the next batch already fills the device.
struct CountLane {
  cudaStream_t stream = nullptr;
  Buffer<unsigned> moves, size;
  PositionBuffer unpacked;
  Buffer<Total> move_table;

  CountLane() = default;
  CountLane(const CountLane &) = delete;
  CountLane &operator=(const CountLane &) = delete;
  ~CountLane() {
    if (stream)
      cudaStreamDestroy(stream);
  }

  void allocate() {
    constexpr size_t parents = MoveTable::max_parents;
    check_cuda(cudaStreamCreate(&stream), "create stream");
    moves.allocate(parents * kMaxMoves);
    size.allocate(1);
    unpacked.allocate(parents);
    move_table.allocate(parents * MoveTable::slots_per_parent);
  }
};

// Shares equal positions between batches. The memory is allocated on first use
// because reserving gigabytes takes longer than many searches.
struct SharedTable {
  unsigned maximum = 0;
  unsigned per_device = 1;
  unsigned limit = 0;
  unsigned count = 0;
  // Parents expanded since the last reset, scaled by the partition kept.
  double parents = 0;
  bool started = false;
  // Whether each fill holds only a part of the level, chosen by the side that
  // has just moved.
  bool partitioned = false;
  // Positions per parent when the table was last emptied.
  double growth = 0;
  // Which share of the parents led to the positions of this fill, and where it
  // begins. Only known if they all come from one table.
  double begin = 0, share = 1;
  // For --timing
  double searched = 0;
  int fills = 0;
  double seconds = 0;
  Buffer<CompactPosition> dense;
  Buffer<Total> slots;
  Buffer<unsigned> used;

  // Leave memory for the CUDA runtime and other applications. `reserve`
  // entries stay available for tables that have not been allocated yet, and
  // `reusable` ones are released first.
  static unsigned affordable(size_t wanted, unsigned per_device,
                             size_t reserve = 0, size_t reusable = 0) {
    const size_t entries =
        free_memory() / 4 * 3 / per_device / entry_bytes + reusable;
    while (wanted && wanted + reserve > entries)
      wanted /= 2;
    return unsigned(wanted);
  }

  // Empties the table. It is first sized for the unique children of a complete
  // level. If the level is only a part of the search, or an earlier guess was
  // too small, take all.
  void start(unsigned expected_parents, bool complete, unsigned batch,
             size_t reserve) {
    forget();
    started = true;
    const size_t enough =
        complete && !limit ? 16ull * expected_parents : maximum;
    size_t wanted = std::max(batch, 1u << 20);
    while (wanted < enough)
      wanted *= 2;
    wanted = std::min<size_t>(wanted, maximum);
    {
      const std::lock_guard lock(allocating);
      const unsigned size = affordable(wanted, per_device, reserve, limit);
      if (size > limit)
        resize(size, batch);
      else if (!limit)
        throw std::runtime_error("insufficient memory for the leaf table");
    }
    clear(slots.data, slots.size, "clear leaf slots");
    clear(used.data, 1, "clear leaf count");
  }

  void forget() {
    if (parents >= 1000)
      growth = count / parents;
    searched += count;
    ++fills;
    count = 0;
    parents = 0;
    started = false;
  }

  // The used fraction of a table that was filled once, after the search.
  double fill() const { return limit ? (searched + count) / limit : 0; }

  // Bytes per position including its slots. Three slots for two positions keep
  // lookups short, since most end at the hash bits in the slot.
  static constexpr size_t entry_bytes =
      sizeof(CompactPosition) + 3 * sizeof(Total) / 2;

  // Uses given memory instead of allocating any.
  void place(char *memory, size_t bytes, unsigned batch) {
    // Slots are chosen with 32 bits.
    const size_t size = std::min<size_t>(bytes / entry_bytes, 1u << 30);
    if (size < batch)
      throw std::runtime_error("insufficient GPU memory for a planned search");
    limit = maximum = unsigned(size);
    dense.borrow(reinterpret_cast<CompactPosition *>(memory), size);
    slots.borrow(reinterpret_cast<Total *>(memory + bytes) - size * 3 / 2,
                 size * 3 / 2);
    if (!used.data)
      used.allocate(1);
  }

  void resize(unsigned size, unsigned batch) {
    if (size < batch)
      throw std::runtime_error("insufficient memory for the leaf table");
    dense.release();
    slots.release();
    limit = 0;
    dense.allocate(size);
    slots.allocate(size * 3ull / 2);
    used.allocate(1);
    limit = size;
  }
};

// Memory and settings of one worker.
struct Workspace {
  bool split, packed, fast_count, cache, queue;
  Share share;
  unsigned threads;
  unsigned capacity; // positions per level
  size_t batch;      // roots per batch

  Buffer<Total> totals;
  Buffer<unsigned> counters{2};
  unsigned *size = counters.data;
  unsigned *overflow = counters.data + 1;
  Buffer<unsigned> moves;
  PositionBuffer storage; // one batch of roots, then the levels below
  PositionBuffer scratch;
  PositionBuffer unpacked; // one batch from a shared table
  Buffer<Total> table;
  Buffer<unsigned> order; // of the positions in the last table
  Buffer<unsigned> parent_order;
  Buffer<Total> move_table;
  std::array<CountLane, 2> lanes; // only for planned parts
  // Tables for the last merged levels, the deepest one first.
  std::array<SharedTable, kMaxTables> tables;
  int levels = 0;
  // Which side keys are still useful for a planned part.
  bool planned = false;
  static constexpr int kFilters = kMaxPawnMoves + kMaxCaptures + 1;
  Buffer<PawnCosts> pawn_costs;
  Buffer<unsigned> pawn_index;
  KeyCube part;
  bool look_ahead = false; // see KeyTarget
  double selection_ms = 0;
  Buffer<char> arena;
  // Tables of planned parts take over the memory of levels that are finished.
  // Then some of them must not overflow.
  bool overlapping = false;
  // Children per parent that a table needs room for. The mean of a batch is far
  // below 64 in practice. If not, the search repeats with the safe limit.
  unsigned most_children = kMaxMoves;
  // Which positions to keep with 4 and with 6 plies left. Only parts that the
  // plan cannot divide any further are searched in several ranges.
  HashRange keep_four, keep_six;
  // Whether lower tables have to leave the one with 6 plies left alone, whether
  // they have done so, and where it ends in the arena.
  bool keep_upper = false, upper_intact = false;
  size_t upper_bytes = 0;
  // Whether no key bits are left to divide the part, and into how many ranges
  // the level with 4 plies left is known to need then.
  bool keys_used_up = false;
  unsigned ranges_of_four = 1;
  // Key bits separate positions with equal children, so merging queued moves
  // costs more than it saves for parts with at least this many of them.
  int unmerged_bits = kSideKeyBits + 1;
  bool timing;

  Progress *progress = nullptr; // shared by all workers, null if disabled
  size_t worker = 0;
  Progress::Clock::time_point next_report =
      Progress::Clock::now() + Progress::kInterval;

  Workspace(size_t boards, int depth, const GpuConfig &config, bool split,
            const Share &share, bool planned = false)
      : split(split), packed(config.packed), fast_count(config.fast_count),
        cache(config.cache && !split && depth >= 3), share(share),
        planned(planned), timing(config.timing), threads(block_size(config.threads_per_block)),
        totals(2 * (split ? boards : 1)) {
    const std::lock_guard lock(allocating);
    clear(totals.data, totals.size, "clear totals");
    clear(counters.data, counters.size, "clear counters");

    // Keep the 32-bit reservation counter safe even at maximum fanout.
    const unsigned wanted =
        cache && config.large_frontier ? 1u << 25 : 1u << 22;
    const size_t dividing = share.depth >= 0;
    const size_t buffers = depth + (cache ? 2 : 0) + dividing;
    capacity = std::min<size_t>(wanted, free_memory() / share.per_device / 5 *
                                            3 / Positions::bytes / buffers);
    if (cache)
      capacity = std::bit_floor(capacity);
    if (capacity < kMaxMoves)
      throw std::runtime_error("insufficient GPU memory for perft");
    batch = std::min<size_t>(capacity, boards);

    // A move queue replaces the final two board buffers. Use the regular
    // bounded traversal on devices where those buffers would be smaller.
    constexpr size_t queue_size = size_t(QueuedMove::max_parents) * kMaxMoves;
    queue = wants_queue(depth, config, split) &&
            queue_size * sizeof(unsigned) <= 2ull * capacity * Positions::bytes;
    if (queue)
      moves.allocate(queue_size);
    // Planned searches collect all later plies in tables.
    const int buffered = planned ? depth - planned_levels(depth) - 2
                                 : depth - (queue ? 3 : 1);
    storage.allocate(batch + (buffered + dividing) * capacity);
    if (cache) {
      scratch.allocate(capacity);
      table.allocate(2ull * capacity);
    }
    if (planned || wants_tables(depth, config, split, queue)) {
      unpacked.allocate(MoveTable::max_parents);
      if (queue)
        move_table.allocate(size_t(MoveTable::max_parents) *
                            MoveTable::slots_per_parent);
    }
    if (planned)
      reserve_tables(depth);
    else if (wants_tables(depth, config, split, queue))
      plan_tables(depth, config.leaf_tables == LeafTables::On);
  }

  // Forgets everything about the last search.
  void reset() {
    if (planned && overlapping)
      overlap_tables(true);
    upper_intact = false;
    clear(totals.data, totals.size, "clear totals");
    clear(counters.data, counters.size, "clear counters");
    for (SharedTable &shared : tables) {
      shared.forget();
      shared.searched = 0;
      shared.seconds = 0;
      shared.fills = 0;
      shared.partitioned = false;
    }
  }

  // Prints how many positions each table passed on.
  void describe(std::ostream &out) {
    out << "  " << std::popcount(part.mask) << " key bits, selected in "
        << selection_ms << " ms\n";
    for (int i = levels; i-- > 0;)
      out << "  " << i + 3
          << " plies left: " << tables[i].searched + tables[i].count
          << " positions, " << tables[i].fills << " fills of "
          << tables[i].limit << ", " << tables[i].seconds << " s\n";
  }

  // Limits the next search to one part of a plan.
  void select_part(const KeyCube &cube, bool timing) {
    const auto begin = std::chrono::steady_clock::now();
    part = cube;
    std::vector<unsigned> index(PawnIndex::size);
    PawnIndex::fill(part.mask, index.data());
    upload(pawn_index.data, index.data(), index.size(), "write pawn index");
    const unsigned count = 1u << std::popcount(part.mask & kKeyPawns);
    std::vector<PawnCosts> none(count, kNoWay);
    none[PawnIndex::get(index.data(), part.value)] = 0;
    upload(pawn_costs.data, none.data(), count, "select part");
    for (int i = 1; i < kFilters; ++i)
      fill_pawn_costs<<<blocks_for(count), kSimpleBlock>>>(
          part.mask, pawn_index.data, pawn_costs.data, count);
    check_launch("select earlier positions");
    if (timing) {
      check_cuda(cudaDeviceSynchronize(), "select earlier positions");
      const std::chrono::duration<double, std::milli> elapsed =
          std::chrono::steady_clock::now() - begin;
      selection_ms = elapsed.count();
    }
  }

  // The filter for positions with `depth` plies left.
  KeyFilter filter(int depth) const {
    const int i = depth - kPlanDepth;
    if (!planned || i < 0 || i >= kFilters)
      return {};
    return {{part.mask, part.value, pawn_costs.data, pawn_index.data,
             look_ahead},
            i};
  }

  // All parts use the same memory.
  void reserve_tables(int depth) {
    if (!queue)
      throw std::runtime_error("insufficient GPU memory for a planned search");
    for (CountLane &lane : lanes)
      lane.allocate();
    pawn_costs.allocate(size_t(1) << popcount(kKeyPawns));
    pawn_index.allocate(PawnIndex::size);
    levels = planned_levels(depth);
    // Leave memory for other applications. Windows swaps when it runs out.
    const size_t bytes = size_t(0.9 * free_memory()) / share.per_device;
    // Ordering the last table takes one more word for each position. It never
    // gets more than this share of the arena, see overlap_tables().
    order.allocate(size_t(0.65 * bytes) / SharedTable::entry_bytes);
    arena.allocate(bytes - order.size * sizeof(unsigned));
    overlap_tables(true);
  }

  // Divides the arena. The search finishes the tables from the top down. While
  // it does, at most five of them are in use:
  //
  //   | 6 plies left | 5 plies left | 4 plies left |
  //   |              | 10 | 9 | 8 | 7 plies left  |
  //   |              | 9 | 8 |    7 plies left     |
  //   |        3 plies left         | 4 plies left |
  //
  // These are only the first limits, see release_after(). This works if the
  // tables with 4 and 6 plies left do not overflow. Otherwise TableOverflow ends
  // the search and the part has to be divided.
  void overlap_tables(bool overlap) {
    overlapping = overlap;
    if (overlap) {
      constexpr double four = 0.63;
      const double six = levels > 3 ? 0.5 : 0;
      // Startpos has at most 96 million positions with 10 plies left at depth
      // 17. They fit into this share of 24 GB.
      const double nine = levels > 7 ? six + 0.22 : six;
      const double eight = levels > 7   ? nine + 0.1
                           : levels > 6 ? six + 0.11
                                        : six;
      const double seven =
          levels > 7 ? eight + 0.06 : levels > 6 ? eight + 0.09 : six;
      place(3, 0, six);
      place(2, levels > 3 ? 0.4 : 0, four);
      place(1, four, 1);
      place(7, six, nine);
      place(6, nine, eight);
      place(5, eight, seven);
      place(4, seven, 1);
      place(0, 0, levels > 2 ? four : 0.6);
      return;
    }
    constexpr double shares[kMaxTables] = {0.23, 0.35, 0.32, 0.07, 0.03,
                                             0.03, 0.02, 0.02};
    const double sum = std::accumulate(shares, shares + levels, 0.0);
    double first = 0;
    for (int i = 0; i < levels; ++i) {
      const double last = first + shares[i] / sum;
      place(i, first, std::min(last, 1.0));
      first = last;
    }
  }

  // Gives one table a part of the arena.
  void place(int level, double first, double last) {
    const auto at = [&](double x) {
      return size_t(double(arena.size) * x) / 64 * 64;
    };
    place_bytes(level, at(first), at(last));
  }

  void place_bytes(int level, size_t first, size_t last) {
    if (level < levels)
      tables[level].place(arena.data + first, last - first, capacity);
  }

  // Called when a table and all above it are complete. Only its positions are
  // still needed, so lower tables that have not been started take the memory of
  // its slots, of all higher tables and what it did not use.
  void release_after(int level) {
    if (!overlapping || level == 0 || tables[level - 1].started)
      return;
    // Lower tables may take the place of the one with 6 plies left, unless it is
    // still needed for other ranges of the hash.
    const size_t floor = keep_upper && level < 3 ? upper_bytes : 0;
    if (level + 3 <= 6 && move_to(tables[level], floor) && level < 3 && !floor)
      upper_intact = false;
    const SharedTable &table = tables[level];
    const size_t end = arena.size / 64 * 64;
    const size_t begin = size_t(reinterpret_cast<char *>(table.dense.data) -
                                arena.data);
    const size_t used =
        begin + (size_t(table.count) * sizeof(CompactPosition) + 63) / 64 * 64;
    const auto between = [&](double x) {
      return used + size_t(double(end - used) * x) / 64 * 64;
    };
    switch (level + 3) {
    case 10:
      place_bytes(6, used, between(0.5));
      place_bytes(5, between(0.5), between(0.7));
      place_bytes(4, between(0.7), end);
      break;
    case 9:
      place_bytes(5, used, between(0.3));
      place_bytes(4, between(0.3), end);
      break;
    case 8:
      place_bytes(4, used, end);
      break;
    case 6:
      upper_intact = true;
      upper_bytes = used;
      // The first of both can be swept in ranges but the second must fit.
      place_bytes(2, used, between(0.3));
      place_bytes(1, between(0.3), end);
      break;
    case 5:
      place_bytes(1, used, end);
      break;
    case 4:
      // Either side of the positions, but no more than can be ordered.
      if (begin - floor > end - used) {
        place_bytes(0, floor, floor + std::min(begin - floor, max_ordered()));
        upper_intact = upper_intact && floor;
      } else
        place_bytes(0, used, std::min(end, used + max_ordered()));
      break;
    }
  }

  // Moves the positions of a finished table to `target` in the arena, so that
  // the free memory is in one piece. Returns whether anything was moved.
  bool move_to(SharedTable &table, size_t target) {
    char *const from = reinterpret_cast<char *>(table.dense.data);
    char *const to = arena.data + target;
    const size_t gap = size_t(from - to);
    const size_t bytes = size_t(table.count) * sizeof(CompactPosition);
    // Pieces no longer than the gap do not overlap. Many short ones would take
    // too long to be worth it.
    if (!gap || gap < bytes / 64)
      return false;
    for (size_t done = 0; done < bytes; done += gap)
      check_cuda(cudaMemcpy(to + done, from + done, std::min(gap, bytes - done),
                            cudaMemcpyDeviceToDevice),
                 "move finished table");
    table.dense.borrow(reinterpret_cast<CompactPosition *>(to),
                       table.dense.size);
    return true;
  }

  size_t max_ordered() const {
    return order.size * SharedTable::entry_bytes / 64 * 64;
  }

  void plan_tables(int depth, bool required) {
    const unsigned wanted = 1u << (depth <= 7 ? 22 : depth == 8 ? 25 : 27);
    const unsigned maximum =
        SharedTable::affordable(std::max(capacity, wanted), share.per_device);
    if (maximum < capacity) {
      if (required)
        throw std::runtime_error("insufficient memory for --leaf-tt");
      return;
    }
    levels = wanted_levels(depth, queue);
    while (levels > 1 && !SharedTable::affordable(1, share.per_device,
                                                  size_t(levels) * capacity))
      --levels;
    for (SharedTable &shared : tables) {
      shared.maximum = maximum;
      shared.per_device = share.per_device;
    }
  }
};

// A planned part does not fit into overlapping tables.
struct TableOverflow {
  int depth;       // plies left in the table that is full
  double expanded; // fraction of the parents that did fit

  // Ranges of the hash that should fit
  unsigned pieces() const {
    return unsigned(
        std::clamp(std::ceil(1.1 / std::max(expanded, 1e-3)), 2.0, 16.0));
  }
};

// A batch had more children than expected and some of them are lost.
struct TooManyChildren {};

// Traverses the tree depth first in batches. Copies continue one level deeper.
struct Search {
  Workspace &ws;
  Positions arena;
  // Plies left at which positions of other workers are dropped, or -1.
  int share_depth;
  // False below a level that had to be split to fit.
  bool complete = true;

  explicit Search(Workspace &ws)
      : ws(ws), arena(ws.storage.view() + ws.batch),
        share_depth(ws.share.depth) {}

  // Called between kernels. Only reads the clock unless a report is due, since
  // reading the totals waits for all queued kernels.
  void set_plies_left(int plies) {
    if (ws.progress)
      ws.progress->set_plies_left(ws.worker, plies);
  }

  void poll_progress() {
    if (!ws.progress)
      return;
    const auto now = Progress::Clock::now();
    if (now < ws.next_report)
      return;
    std::vector<Total> words(ws.totals.size);
    download(words.data(), ws.totals.data, words.size(), "read progress");
    double nodes = 0;
    for (size_t i = 0; i < words.size(); i += 2)
      nodes += double(words[i]) + 0x1p64 * double(words[i + 1]);
    ws.progress->report(ws.worker, nodes);
    ws.next_report = now + Progress::kInterval;
  }

  void visit(Positions input, unsigned n, int depth) {
    if (!n)
      return;
    if (depth == share_depth)
      visit_share(input, n, depth);
    else if (depth == 1 || (depth == 2 && n >= 65536))
      count_leaves(input, n, depth);
    else if (depth == 3 && ws.queue)
      count_queued(input, n);
    else if (table_at(depth))
      collect_children(input, n, depth);
    // Avoid first expanding an entire oversized batch when no merging is
    // needed. The retry in expand_batch handles unusually high fanout.
    else if (!ws.cache && n > ws.capacity / 8)
      visit_chunks(input, n, depth, std::max(1u, ws.capacity / 32));
    else if (n > (1u << 23)) {
      complete = false;
      visit_chunks(input, n, depth, (n + 1) / 2);
    } else
      expand_batch(input, n, depth);
  }

  // Searches what is left in the shared tables, from the top down.
  void finish_tables() {
    for (int level = ws.levels; level-- > 0;) {
      // Leaves more memory to the lower tables. Not worth it for a small one.
      if (level == 3 && ws.planned && ws.overlapping &&
          ws.tables[level].count > ws.tables[level].limit / 10)
        discard_useless(collect_depth() + level);
      if (level == 3 && ws.planned && ws.overlapping) {
        finish_below_six(ws.ranges_of_four);
        return;
      }
      ws.release_after(level);
      drain(collect_depth() + level);
    }
  }

private:
  // Searches the finished table with 6 plies left. If the one with 4 plies left
  // is full, only the levels between them are repeated, once for each range of
  // the hash. Dividing by more key bits comes first, since that drops positions.
  void finish_below_six(unsigned ranges) {
    if (ranges > 1) {
      finish_in_ranges(ranges);
      return;
    }
    try {
      for (int level = 3; level >= 0; --level) {
        ws.release_after(level);
        drain(collect_depth() + level);
      }
      return;
    } catch (const TableOverflow &full) {
      if (full.depth != 4 || !ws.keys_used_up || !ws.upper_intact ||
          ws.keep_four.last - ws.keep_four.first < 256)
        throw;
      ranges = full.pieces();
      if (ws.timing)
        std::cerr << "table with 4 plies left is full after "
                  << 100 * full.expanded << "%, continuing with " << ranges
                  << " ranges\n";
    }
    finish_in_ranges(ranges);
  }

  void finish_in_ranges(unsigned ranges) {
    const HashRange whole = ws.keep_four;
    const bool kept = ws.keep_upper;
    const auto restore = [&] {
      ws.keep_four = whole;
      ws.keep_upper = kept;
    };
    try {
      for (unsigned i = 0; i < ranges; ++i) {
        for (int level = 0; level < 3; ++level)
          ws.tables[level].forget();
        ws.keep_four = whole.part(i, ranges);
        // The last range can use all memory.
        ws.keep_upper = kept || i + 1 < ranges;
        finish_below_six(1);
      }
    } catch (...) {
      restore();
      throw;
    }
    restore();
  }

  void visit_chunks(Positions input, unsigned n, int depth, unsigned chunk) {
    for (unsigned start = 0; start < n; start += chunk)
      visit(input + start, std::min(chunk, n - start), depth);
  }

  // Keeps only the positions that belong to this worker.
  void visit_share(Positions input, unsigned n, int depth) {
    Search next = *this;
    next.share_depth = -1;
    next.arena = arena + ws.capacity;
    next.complete = complete && n <= ws.capacity;
    for (unsigned start = 0; start < n; start += ws.capacity) {
      const unsigned chunk = std::min(ws.capacity, n - start);
      clear(ws.size, 1, "clear share size");
      select_positions<<<blocks_for(chunk), kSimpleBlock>>>(
          input + start, chunk, arena, ws.size, ws.share.range);
      check_launch("select share");
      next.visit(arena, read(ws.size, "read share size"), depth);
    }
  }

  // Expands a whole batch and continues with the children. No totals are
  // touched until they all fit. Otherwise retry smaller ranges using the same
  // storage.
  void expand_batch(Positions input, unsigned n, int depth) {
    const bool merge = ws.cache && depth >= 3 && n >= 256;
    const Positions output = merge ? ws.scratch.view() : arena;
    clear(ws.size, 1, "clear frontier size");
    if (ws.packed)
      expand<<<blocks_for(n, ws.threads), ws.threads,
               ws.threads * MoveWindow::bytes_per_thread>>>(
          input, n, output, ws.capacity, ws.size);
    else
      expand_standard<<<blocks_for(n, ws.threads), ws.threads>>>(
          input, n, output, ws.capacity, ws.size);
    check_launch("expand frontier");
    unsigned children = read(ws.size, "read frontier size");
    if (children > ws.capacity) {
      complete = false;
      const size_t fitting =
          size_t(n) * ws.capacity * 9 / (size_t(children) * 10);
      visit_chunks(input, n, depth, std::max(1u, unsigned(fitting)));
      return;
    }
    if (merge && children)
      children = merge_scratch(children, ws.filter(depth - 1));
    Search next = *this;
    next.arena = arena + ws.capacity;
    next.visit(arena, children, depth - 1);
  }

  // Moves the distinct positions from the scratch buffer to the arena and
  // returns their number.
  unsigned merge_scratch(unsigned n, KeyFilter filter) {
    const unsigned slots = std::bit_ceil(2 * n);
    clear(ws.table.data, slots, "clear transpositions");
    clear(ws.size, 1, "clear unique count");
    group_positions<<<blocks_for(n), kSimpleBlock>>>(
        ws.scratch.view(), n, ws.table.data, slots - 1, filter);
    check_launch("group positions");
    compact_positions<<<blocks_for(slots), kSimpleBlock>>>(
        ws.scratch.view(), arena, ws.table.data, slots, ws.size);
    check_launch("compact positions");
    return read(ws.size, "read unique count");
  }

  // Leaves

  void count_leaves(Positions input, unsigned n, int plies) {
    if (!ws.packed)
      launch_finish<LeafCounter::Standard>(input, n, plies, 0);
    else if (plies == 1)
      launch_finish<LeafCounter::Classic>(input, n, plies, 0);
    else if (ws.fast_count)
      launch_finish<LeafCounter::Bulk>(input, n, plies,
                                       WarpQueue::bytes_per_thread());
    else
      launch_finish<LeafCounter::Classic>(input, n, plies,
                                          MoveWindow::bytes_per_thread);
  }

  template <LeafCounter Counter>
  void launch_finish(Positions input, unsigned n, int plies,
                     unsigned shared_bytes) {
    const auto one =
        ws.split ? finish<Counter, 1, true> : finish<Counter, 1, false>;
    const auto two =
        ws.split ? finish<Counter, 2, true> : finish<Counter, 2, false>;
    const auto kernel = plies == 1 ? one : two;
    kernel<<<blocks_for(n, ws.threads), ws.threads,
             ws.threads * shared_bytes>>>(input, n, ws.totals.data,
                                          ws.overflow);
    check_launch("count leaves");
    poll_progress();
  }

  // Queues the moves of one batch that lead to different positions.
  MoveTable queue_distinct(Positions input, unsigned parents) {
    const unsigned slots = std::bit_ceil(parents * MoveTable::slots_per_parent);
    clear(ws.move_table.data, slots, "clear move table");
    const MoveTable merged{ws.move_table.data, slots - 1};
    expand_distinct<<<blocks_for(parents, ws.threads), ws.threads,
                      ws.threads * MoveWindow::bytes_per_thread>>>(
        input, parents, ws.moves.data, parents * kMaxMoves, ws.size, merged);
    check_launch("queue distinct moves");
    return merged;
  }

  // Counts three plies through the move queue, which fits every legal child
  // even at maximum fanout. The default stream orders the producer and consumer
  // without a host read. Up to MoveTable::max_parents parents can merge equal
  // children, which pays off if they are ordered by group.
  void count_queued(Positions input, unsigned n, bool merge = false) {
    const auto finish_queue =
        ws.cache ? finish_moves<true> : finish_moves<false>;
    for (unsigned start = 0; start < n; start += QueuedMove::max_parents) {
      const unsigned parents = std::min(QueuedMove::max_parents, n - start);
      set_plies_left(3);
      clear(ws.size, 1, "clear move count");
      MoveTable merged;
      if (merge)
        merged = queue_distinct(input + start, parents);
      else
        expand<<<blocks_for(parents, ws.threads), ws.threads,
                 ws.threads * MoveWindow::bytes_per_thread>>>(
            input + start, parents, ws.moves.data, parents * kMaxMoves,
            ws.size);
      check_launch("queue moves");
      // Estimate 32 children per parent only for scheduling. The grid
      // stride loop consumes the exact length written by expand.
      const unsigned workers =
          std::min(8192u, blocks_for(parents * 32, ws.threads));
      finish_queue<<<workers, ws.threads,
                     ws.threads * WarpQueue::bytes_per_thread()>>>(
          input + start, ws.moves.data, ws.size, ws.totals.data, ws.overflow,
          merged);
      check_launch("count queued moves");
      poll_progress();
    }
  }

  // Unpacks and counts one batch from the last shared table. Batches of
  // different lanes overlap. Anything in the default stream waits for all.
  void count_in_lane(CountLane &lane, CompactPositions input,
                     const unsigned *order, unsigned start, unsigned n,
                     bool merge) {
    const auto finish_queue =
        ws.cache ? finish_moves<true> : finish_moves<false>;
    const Positions unpacked = lane.unpacked.view();
    set_plies_left(3);
    unpack_positions<<<blocks_for(n), kSimpleBlock, 0, lane.stream>>>(
        input, order, start, n, unpacked);
    clear(lane.size.data, 1, "clear move count", lane.stream);
    MoveTable merged;
    if (merge) {
      const unsigned slots = std::bit_ceil(n * MoveTable::slots_per_parent);
      clear(lane.move_table.data, slots, "clear move table", lane.stream);
      merged = {lane.move_table.data, slots - 1};
      expand_distinct<<<blocks_for(n, ws.threads), ws.threads,
                        ws.threads * MoveWindow::bytes_per_thread,
                        lane.stream>>>(unpacked, n, lane.moves.data,
                                       n * kMaxMoves, lane.size.data, merged);
    } else
      expand<<<blocks_for(n, ws.threads), ws.threads,
               ws.threads * MoveWindow::bytes_per_thread, lane.stream>>>(
          unpacked, n, lane.moves.data, n * kMaxMoves, lane.size.data);
    // See count_queued() for the number of blocks. These smaller batches were
    // fastest with fewer blocks, while 2,048 are slower there.
    const unsigned workers = std::min(2048u, blocks_for(n * 32, ws.threads));
    finish_queue<<<workers, ws.threads,
                   ws.threads * WarpQueue::bytes_per_thread(), lane.stream>>>(
        unpacked, lane.moves.data, lane.size.data, ws.totals.data, ws.overflow,
        merged);
    check_launch("count queued moves");
    poll_progress();
  }

  // Shared tables

  // The final expansion that produces positions for a shared table. The move
  // queue finishes three plies faster than a table lookup saves one.
  int collect_depth() const { return ws.queue ? 4 : 3; }

  SharedTable *table_at(int depth) const {
    const int level = depth - collect_depth();
    return level >= 0 && level < ws.levels ? &ws.tables[level] : nullptr;
  }

  void start_table(int depth, unsigned parents, bool whole) {
    size_t reserve = 0;
    for (int level = depth - collect_depth(); level-- > 0;)
      reserve += ws.tables[level].limit ? 0 : ws.capacity;
    table_at(depth)->start(parents, whole, ws.capacity, reserve);
  }

  // Searches everything collected by the expansions at one depth.
  void drain(int depth) {
    SharedTable &shared = *table_at(depth);
    if (!shared.count)
      return;
    const CompactPositions input{shared.dense.data};
    Search next = *this;
    // The table already left out what belongs to other workers.
    if (depth - 1 == share_depth)
      next.share_depth = -1;
    if (table_at(depth - 1)) {
      next.collect_children(input, shared.count, depth - 1);
      return;
    }
    // The last level is counted.
    const unsigned batch = MoveTable::max_parents;
    const SharedTable *above = table_at(depth + 1);
    // Partitions of the level above leave few equal moves to merge.
    bool merge = ws.queue && !(above && above->partitioned);
    const int bits = std::popcount(ws.part.mask);
    if (ws.planned && bits >= ws.unmerged_bits)
      merge = false;
    const unsigned *order = nullptr;
    if (merge && shared.count > batch &&
        sort_positions(input, shared.count, ws.order))
      order = ws.order.data;
    if (merge && ws.planned && shared.count >= 16 * batch) {
      // Merging makes both kernels slower by about a fifth. Only a clear result
      // counts for other parts.
      const double distinct = distinct_moves(input, order, shared.count);
      merge = distinct < 0.82;
      if (distinct > 0.86)
        ws.unmerged_bits = std::min(ws.unmerged_bits, bits);
      if (ws.timing)
        std::cerr << "merging leaves " << 100 * distinct << "% of moves with "
                  << bits << " key bits\n";
    }
    for (unsigned start = 0; start < shared.count; start += batch) {
      const unsigned n = std::min(batch, shared.count - start);
      if (ws.planned && ws.queue) {
        count_in_lane(ws.lanes[start / batch % ws.lanes.size()], input, order,
                      start, n, merge);
        continue;
      }
      const Positions unpacked = ws.unpacked.view();
      unpack_positions<<<blocks_for(n), kSimpleBlock>>>(input, order, start, n,
                                                        unpacked);
      check_launch("unpack positions");
      if (ws.queue)
        count_queued(unpacked, n, merge);
      else
        count_leaves(unpacked, n, 2);
    }
  }

  // The fraction of queued moves that merging would leave, from a few batches.
  double distinct_moves(CompactPositions input, const unsigned *order,
                        unsigned count) {
    constexpr unsigned n = MoveTable::max_parents, samples = 4;
    const Positions unpacked = ws.unpacked.view();
    double all = 1, distinct = 0;
    for (unsigned i = 0; i < samples; ++i) {
      unpack_positions<<<blocks_for(n), kSimpleBlock>>>(
          input, order, count / samples * i, n, unpacked);
      clear(ws.size, 1, "clear move count");
      expand<<<blocks_for(n, ws.threads), ws.threads,
               ws.threads * MoveWindow::bytes_per_thread>>>(
          unpacked, n, ws.moves.data, n * kMaxMoves, ws.size);
      check_launch("queue moves");
      all += read(ws.size, "read move count");
      clear(ws.size, 1, "clear move count");
      queue_distinct(unpacked, n);
      distinct += read(ws.size, "read move count");
    }
    return distinct / all;
  }

  // Lists positions group by group. Returns false if there is no memory for it,
  // which only makes the search slower.
  template <class Input>
  bool sort_positions(Input input, unsigned n, Buffer<unsigned> &order) {
    if (order.size < n) {
      const std::lock_guard lock(allocating);
      order.release();
      if (n * sizeof(unsigned) > free_memory() / 2)
        return false;
      order.allocate(n);
    }
    Buffer<unsigned> groups(kGroups);
    std::vector<unsigned> first(kGroups);
    clear(groups.data, kGroups, "clear groups");
    count_groups<<<blocks_for(n), kSimpleBlock>>>(input, n, groups.data);
    check_launch("count groups");
    download(first.data(), groups.data, kGroups, "read group sizes");
    std::exclusive_scan(first.begin(), first.end(), first.begin(), 0u);
    upload(groups.data, first.data(), kGroups, "write group offsets");
    order_groups<<<blocks_for(n), kSimpleBlock>>>(input, n, groups.data,
                                                  order.data);
    check_launch("order positions");
    return true;
  }

  // Expands parents into the shared table and drains it whenever it is full.
  // `kept` is the fraction of children in both ranges.
  template <class Input>
  void insert_children(Input input, const unsigned *order, unsigned n,
                       int depth, const HashRange &wanted,
                       const HashRange &sweep, double kept) {
    SharedTable &shared = *table_at(depth);
    const double first = shared.begin, width = shared.share;
    for (unsigned done = 0; done < n;) {
      set_plies_left(depth);
      // Chunks shrink as the table fills up. Small ones make the host wait for
      // the device too often.
      const unsigned room = shared.limit - shared.count;
      if (room < shared.limit / 32) {
        if (ws.overlapping && !may_overflow(depth)) {
          // Nearly all positions with 4 plies left are useful.
          if (depth - 1 == 6 && discard_useless(depth))
            continue;
          double expanded = double(done) / n;
          // The positions with 5 plies left come in several fills.
          if (const SharedTable *above = table_at(depth + 1);
              above && depth - 1 == 4)
            expanded = above->begin + above->share * expanded;
          throw TableOverflow{depth - 1, expanded};
        }
        complete = false;
        shared.share = first + width * done / n - shared.begin;
        drain(depth);
        start_table(depth, n, false);
        shared.begin += shared.share;
        shared.share = first + width - shared.begin;
        continue;
      }
      const unsigned chunk =
          std::min({n - done, 1u << 20, room / ws.most_children});
      const auto begin = std::chrono::steady_clock::now();
      expand_into<<<blocks_for(chunk, ws.threads), ws.threads,
                    ws.threads * MoveWindow::bytes_per_thread>>>(
          input, order, done, chunk, shared.dense.data, shared.slots.data,
          unsigned(shared.slots.size), shared.used.data, shared.limit, wanted,
          sweep,
          ws.filter(depth - 1), depth - 1);
      check_launch("collect shared positions");
      shared.count = read(shared.used.data, "read shared position count");
      if (shared.count > shared.limit)
        throw TooManyChildren{};
      shared.seconds += std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - begin)
                            .count();
      shared.parents += chunk * kept;
      done += chunk;
      poll_progress();
    }
  }

  // Drops the positions of the table at `depth` that have no useful child. The
  // filter keeps many of them, since it only bounds what the last plies can do.
  // Returns whether that left enough room to go on.
  bool discard_useless(int depth) {
    SharedTable &shared = *table_at(depth);
    const auto begin = std::chrono::steady_clock::now();
    // Positions are only ordered once this level is done.
    auto *const selected = reinterpret_cast<CompactPosition *>(ws.order.data);
    const unsigned batch = unsigned(std::min<size_t>(
        ws.order.size * sizeof(unsigned) / sizeof(CompactPosition), 1u << 25));
    unsigned kept = 0;
    for (unsigned start = 0; start < shared.count; start += batch) {
      const unsigned n = std::min(batch, shared.count - start);
      clear(ws.size, 1, "clear selection size");
      select_parents<<<blocks_for(n, ws.threads), ws.threads,
                       ws.threads * MoveWindow::bytes_per_thread>>>(
          CompactPositions{shared.dense.data + start}, n, selected, ws.size,
          ws.filter(depth - 2));
      check_launch("select useful positions");
      const unsigned size = read(ws.size, "read selection size");
      check_cuda(cudaMemcpy(shared.dense.data + kept, selected,
                            size * sizeof(CompactPosition),
                            cudaMemcpyDeviceToDevice),
                 "keep useful positions");
      kept += size;
    }
    clear(shared.slots.data, shared.slots.size, "clear leaf slots");
    index_positions<<<blocks_for(kept), kSimpleBlock>>>(
        CompactPositions{shared.dense.data}, kept, shared.slots.data,
        unsigned(shared.slots.size));
    check_launch("index useful positions");
    if (ws.timing)
      std::cerr << "keeping " << 100.0 * kept / shared.count << "% of "
                << shared.count << " positions with " << depth - 1
                << " plies left\n";
    shared.count = kept;
    upload(shared.used.data, &kept, 1, "write leaf count");
    const std::chrono::duration<double> elapsed =
        std::chrono::steady_clock::now() - begin;
    shared.seconds += elapsed.count();
    return kept < 0.8 * shared.limit;
  }

  // Whether the table can be drained while those above are still in use.
  bool may_overflow(int depth) const {
    const int level = depth - collect_depth();
    return level != 1 && level != 3;
  }

  // Collects an upper level of a planned part. If it does not fit, sweep the
  // parents once per hash range. The first range shows how wide the others may
  // be.
  template <class Input>
  void collect_planned(Input input, unsigned n, int depth) {
    SharedTable &shared = *table_at(depth);
    const HashRange wanted = depth == 5   ? ws.keep_four
                             : depth == 7 ? ws.keep_six
                                          : HashRange{};
    if (!shared.started)
      start_table(depth, n, complete);
    shared.begin = 0;
    shared.share = 1;
    const double expected = shared.growth * n;
    if ((ws.overlapping && !may_overflow(depth)) ||
        shared.count + expected < 0.8 * shared.limit) {
      insert_children(input, nullptr, n, depth, wanted, {}, 1);
      return;
    }
    // Positions per unit of the hash
    double density = expected / HashRange::end;
    for (unsigned first = 0; first < HashRange::end;) {
      if (shared.count) {
        drain(depth);
        start_table(depth, n, false);
      }
      const double width = std::max(0.8 * shared.limit / density, 1024.0);
      const unsigned left = HashRange::end - first;
      const unsigned size = width < left ? unsigned(width) : left;
      HashRange range;
      range.first = first;
      range.last = first + size;
      shared.begin = double(first) / HashRange::end;
      shared.share = range.fraction();
      const double before = shared.searched;
      insert_children(input, nullptr, n, depth, wanted, range,
                      range.fraction());
      density = (shared.searched - before + shared.count) / size;
      density = std::max(density, 1e-3);
      first += size;
    }
  }

  // Expands parents into the shared table of this level. If their children are
  // likely to overflow it, sweep the parents once per partition. Partitions
  // follow the side that has just moved. Equal children share a partition, and
  // so do most positions that lead to equal children one ply later.
  //
  // If the parents are such a partition themselves, their children have little
  // to merge one ply later. One sweep in groups with few common children is
  // faster then.
  template <class Input>
  void collect_children(Input input, unsigned n, int depth) {
    constexpr double max_partitions = 64;
    SharedTable &shared = *table_at(depth);
    const HashRange range =
        depth - 1 == share_depth ? ws.share.range : HashRange{};
    const double kept = range.fraction();

    if (ws.planned && depth > collect_depth()) {
      collect_planned(input, n, depth);
      return;
    }

    unsigned parts = 1;
    const unsigned *order = nullptr;
    const SharedTable *above = table_at(depth + 1);
    // Successive levels grow at similar rates, but not if a plan prunes them.
    // Its parts are alike instead, and the first one starts with a guess.
    const double growth = ws.planned ? (shared.growth > 0 ? shared.growth : 8)
                          : above && above->parents
                              ? above->count / above->parents
                              : 0;
    if (growth > 0) {
      const double expected = 1.2 * growth * n * kept;
      const unsigned limit = shared.limit ? shared.limit : shared.maximum;
      if (expected > limit && depth == collect_depth() && above &&
          above->partitioned && sort_positions(input, n, ws.parent_order))
        order = ws.parent_order.data;
      else if (expected > limit)
        parts = unsigned(std::min(max_partitions, expected / limit + 1));
    }

    if (parts > 1 || !range.everything())
      shared.partitioned = true;

    if (!shared.started)
      start_table(depth, n, complete);
    const auto flush = [&] {
      drain(depth);
      start_table(depth, n, false);
    };
    for (unsigned part = 0; part < parts; ++part) {
      const HashRange sweep = HashRange{}.part(part, parts);
      if (parts > 1 && shared.count)
        flush();
      insert_children(input, order, n, depth, range, sweep, kept / parts);
    }
  }
};

// Searches on the current device and keeps its memory for further parts.
class Worker {
public:
  Worker(size_t boards, int depth, const GpuConfig &config, bool split,
         const Share &share = {}, bool planned = false,
         Progress *progress = nullptr, size_t index = 0)
      : depth(depth), config(config), split(split),
        ws((set_stack_size(config), boards), depth, config, split, share,
           planned) {
    ws.progress = progress;
    ws.worker = index;
  }

  void select_part(const KeyCube &cube) { part = cube; }
  void select_range(const HashRange &range) { ws.share.range = range; }

  // Returns one count per board if split and a single one otherwise.
  std::vector<NodeCount> run(const std::vector<Board> &boards) {
    if (split && boards.size() > 0xffffffffu)
      throw std::overflow_error("too many roots");
    if (!ws.planned)
      return search(boards);
    ws.look_ahead = depth > 16;
    ws.most_children = 64;
    return {run_part(boards, part)};
  }

private:
  // Repeats parts that are too large in pieces, which repeats only the plies
  // above the division.
  NodeCount run_part(const std::vector<Board> &boards, const KeyCube &cube) {
    ws.select_part(cube, config.timing);
    ws.keep_four = ws.keep_six = {};
    ws.overlap_tables(true);
    TableOverflow full{};
    try {
      return search(boards).front();
    } catch (const TableOverflow &overflow) {
      full = overflow;
    }
    // Worth its time where many positions wait for a piece to disappear.
    ws.look_ahead = true;
    if (!splitter)
      splitter = std::make_unique<PartSplitter>(boards.front(), depth);
    // The upper table holds the positions before the move that is divided.
    const double fitting = 0.9 * std::max(full.expanded, 0.02);
    if (const auto pieces = splitter->split(cube, full.depth == 6, fitting);
        !pieces.empty()) {
      NodeCount total = 0;
      for (const KeyCube &piece : pieces)
        add_nodes(total, run_part(boards, piece));
      return total;
    }
    if (ws.progress)
      ws.progress->add_oversized();
    ws.keys_used_up = true;
    const NodeCount total = run_ranges(boards, full);
    ws.keys_used_up = false;
    return total;
  }

  // Searches a part in ranges of the hash of the side that has just moved.
  // Ranges with 4 plies left repeat only the levels above. Those with 6 plies
  // left also repeat many positions below, but still far fewer than separate
  // tables, which remain for devices with little memory.
  NodeCount run_ranges(const std::vector<Board> &boards,
                       const TableOverflow &full) {
    HashRange &kept = full.depth == 6 ? ws.keep_six : ws.keep_four;
    const HashRange whole = kept;
    const unsigned pieces = full.pieces();
    if (whole.last - whole.first < 256) {
      ws.overlap_tables(false);
      const NodeCount nodes = search(boards).front();
      ws.overlap_tables(true);
      return nodes;
    }
    // Repeat the levels above only once if there is enough memory.
    if (full.depth == 4 && ws.levels > 3 && ws.ranges_of_four == 1 &&
        whole.everything() && ws.keep_six.everything()) {
      ws.ranges_of_four = pieces;
      try {
        const NodeCount nodes = search(boards).front();
        ws.ranges_of_four = 1;
        return nodes;
      } catch (const TableOverflow &) {
        ws.ranges_of_four = 1;
      }
    }
    // Each range with 6 plies left shows how wide the next one may be. Equal
    // positions become more common as the table fills up, so that the share of
    // the parents that did fit asks for too many ranges.
    constexpr double wanted_fill = 0.75;
    const bool six = full.depth == 6;
    NodeCount total = 0;
    double width = double(whole.last - whole.first) / pieces;
    for (unsigned first = whole.first; first < whole.last;) {
      const unsigned left = whole.last - first;
      unsigned size = unsigned(std::ceil(std::min(width, double(left))));
      if (left - size < size / 4)
        size = left; // no small rest
      kept.first = first;
      kept.last = first + size;
      try {
        add_nodes(total, search(boards).front());
        if (six)
          width = size * std::clamp(wanted_fill /
                                        std::max(ws.tables[3].fill(), 1e-3),
                                    0.5, 4.0);
      } catch (const TableOverflow &again) {
        if (six && again.depth == 6 && size >= 512) {
          width = 0.6 * size;
          continue;
        }
        add_nodes(total, run_ranges(boards, again));
      }
      first += size;
    }
    kept = whole;
    return total;
  }

  std::vector<NodeCount> search(const std::vector<Board> &boards) {
    try {
      return search_once(boards);
    } catch (const TooManyChildren &) {
      if (config.timing)
        std::cerr << "a batch had too many children, repeating\n";
      ws.most_children = kMaxMoves;
      return search_once(boards);
    }
  }

  std::vector<NodeCount> search_once(const std::vector<Board> &boards) {
    ws.reset();
    Search traversal(ws);

    const auto begin = std::chrono::steady_clock::now();
    std::vector<PackedBoard> host(ws.batch);
    std::vector<unsigned> roots(ws.batch);
    for (size_t start = 0; start < boards.size(); start += ws.batch) {
      const unsigned n = std::min(ws.batch, boards.size() - start);
      for (unsigned i = 0; i < n; ++i) {
        const Board &board = boards[start + i];
        roots[i] = split ? start + i : 1;
        Position p = Position::pack(board, roots[i]);
        if (board.side_to_move == Black)
          p = p.reverse();
        host[i] = PackedBoard::pack(p);
      }
      upload(ws.storage.boards.data, host.data(), n, "upload roots");
      upload(ws.storage.roots.data, roots.data(), n, "upload root counts");
      traversal.visit(ws.storage.view(), n, depth);
    }
    try {
      traversal.finish_tables();
    } catch (const TableOverflow &full) {
      if (config.timing) {
        std::cerr << "table with " << full.depth << " plies left is full after "
                  << 100 * full.expanded << "%\n";
        ws.describe(std::cerr);
      }
      throw;
    }

    std::vector<Total> words(ws.totals.size);
    download(words.data(), ws.totals.data, words.size(), "download totals");
    if (config.timing) {
      const std::chrono::duration<double, std::milli> elapsed =
          std::chrono::steady_clock::now() - begin;
      // Several workers may print at once.
      std::ostringstream line;
      line << "traversal: " << elapsed.count() << " ms\n";
      if (ws.planned && !ws.overlapping)
        line << "  separate tables\n";
      if (ws.planned)
        ws.describe(line);
      std::cerr << line.str();
    }
    if (read(ws.overflow, "check overflow"))
      throw std::overflow_error("perft exceeds 128 bits");

    std::vector<NodeCount> result(words.size() / 2);
    for (size_t i = 0; i < result.size(); ++i)
      result[i] = NodeCount(words[2 * i + 1]) << 64 | words[2 * i];
    return result;
  }

  static void set_stack_size(const GpuConfig &config) {
    if (config.stack_size_bytes > 0)
      check_cuda(
          cudaDeviceSetLimit(cudaLimitStackSize, config.stack_size_bytes),
          "set stack size");
  }

  int depth;
  const GpuConfig &config;
  bool split;
  KeyCube part;
  std::unique_ptr<PartSplitter> splitter; // made for the first large part
  Workspace ws;
};

// Divides the search between one worker per listed device and adds their
// counts.
std::vector<NodeCount> search_devices(const std::vector<Board> &boards,
                                      int depth, const GpuConfig &config,
                                      bool split) {
  if (boards.empty())
    return {};
  if (depth == 0)
    return std::vector<NodeCount>(split ? boards.size() : 1,
                                  split ? 1 : boards.size());
  const auto &devices = config.devices;
  Progress progress(devices, config.expected_nodes, !config.timing);
  Progress *const reporter = config.progress ? &progress : nullptr;
  // Searches this shallow finish before a second device has started.
  if (devices.size() < 2 || depth < 4) {
    check_cuda(cudaSetDevice(devices.empty() ? 0 : devices[0]),
               "select device");
    return Worker(boards.size(), depth, config, split, {}, false, reporter)
        .run(boards);
  }
  if (!config.packed)
    throw std::invalid_argument("several GPUs require packed positions");

  const auto info = query_devices();
  double speed = 0;
  for (const int device : devices)
    speed += info.at(device).speed;
  if (!(speed > 0))
    throw std::runtime_error("cannot read GPU properties");

  std::vector<std::vector<NodeCount>> results(devices.size());
  std::vector<std::exception_ptr> errors(devices.size());
  std::vector<std::thread> workers;
  Share share = divide(depth, config, split);
  share.range.last = 0;
  double done = 0;
  for (size_t i = 0; i < devices.size(); ++i) {
    done += info[devices[i]].speed;
    share.range.first = share.range.last;
    share.range.last = i + 1 == devices.size()
                           ? HashRange::end
                           : unsigned(done / speed * HashRange::end);
    share.per_device = std::count(devices.begin(), devices.end(), devices[i]);
    workers.emplace_back([&, i, share] {
      try {
        check_cuda(cudaSetDevice(devices[i]), "select device");
        results[i] = Worker(boards.size(), depth, config, split, share, false,
                            reporter, i)
                         .run(boards);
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

  std::vector<NodeCount> total(results[0].size());
  for (const auto &result : results)
    for (size_t i = 0; i < total.size(); ++i)
      add_nodes(total[i], result[i]);
  return total;
}

// The plan of the checkpoint or, for a new one, of the first import. Files up
// to depth 16 may have the older plan. Everything else gets the current one.
std::vector<KeyCube> choose_plan(const Board &board, int depth,
                                 const GpuConfig &config) {
  auto plan = plan_parts(board, depth);
  std::uint64_t saved = Checkpoint::saved_plan(config.checkpoint);
  if (!saved && !config.imports.empty())
    saved = Checkpoint::saved_plan(config.imports.front());
  if (saved && saved != plan_fingerprint(plan)) {
    auto older = plan_parts(board, depth, false);
    if (saved == plan_fingerprint(older))
      return older;
  }
  return plan; // files with any other plan are refused later
}

// Searches the parts missing in the checkpoint. Every device takes the next one
// when it is ready, so devices of different speed stay busy. Without a file the
// parts are kept in memory only.
PartsResult search_parts(const std::vector<Board> &boards, int depth,
                         const GpuConfig &config) {
  if (depth < 4 || !config.packed)
    throw std::invalid_argument("--checkpoint requires a deeper GPU search");
  // Side keys describe a single position, so a prefix cannot be planned.
  const bool planned = boards.size() == 1 && wants_plan(depth, config, false);
  const Share share = planned ? Share{} : divide(depth, config, false);
  std::vector<KeyCube> plan;
  if (planned)
    plan = choose_plan(boards.front(), depth, config);
  const bool fixed = config.checkpoint_parts > 0;
  Checkpoint checkpoint(config.checkpoint,
                        {.position = config.position,
                         .depth = depth,
                         .divided_at = planned ? kPlanDepth : share.depth,
                         .waiting = share.range.waiting,
                         .parts = planned ? unsigned(plan.size())
                                  : fixed ? unsigned(config.checkpoint_parts)
                                          : default_parts(depth),
                         .plan = planned ? plan_fingerprint(plan) : 0},
                        fixed || planned);
  for (const std::string &path : config.imports)
    checkpoint.import(path);
  PartsResult result;
  result.earlier_seconds = checkpoint.seconds();
  if (checkpoint.finished_parts())
    std::cerr << "checkpoint: continuing with " << checkpoint.finished_parts()
              << " of " << checkpoint.parts() << " parts finished\n";

  if (config.first_part >= checkpoint.parts())
    throw std::invalid_argument("--part-range starts after the last part, " +
                                std::to_string(checkpoint.parts() - 1));
  std::vector<unsigned> missing;
  for (unsigned part = config.first_part;
       part < checkpoint.parts() && part <= config.last_part; ++part)
    if (!checkpoint.finished(part))
      missing.push_back(part);

  const std::vector<int> devices =
      config.devices.empty() ? std::vector<int>{0} : config.devices;
  const auto size = [&](unsigned part) {
    return planned ? plan[part].size : 1.0;
  };
  const unsigned end =
      std::min<size_t>(checkpoint.parts(), size_t(config.last_part) + 1);
  double selected_size = 0, missing_size = 0;
  for (unsigned part = config.first_part; part < end; ++part)
    selected_size += size(part);
  for (const unsigned part : missing)
    missing_size += size(part);
  const unsigned selected = end - config.first_part;
  Progress progress(devices, config.expected_nodes, !config.timing);
  progress.resume(double(checkpoint.total()), result.earlier_seconds);
  progress.plan(selected, selected - unsigned(missing.size()), selected_size,
                selected_size - missing_size,
                checkpoint.finished_parts() + missing.size() ==
                    checkpoint.parts());
  std::mutex saving, setup;
  std::map<int, unsigned> waiting;
  for (const int device : devices)
    ++waiting[device];
  std::atomic<size_t> next = 0;
  std::atomic<bool> failed = false;
  std::vector<std::exception_ptr> errors(devices.size());
  std::vector<std::thread> workers;
  for (size_t i = 0; i < devices.size() && !missing.empty(); ++i)
    workers.emplace_back([&, i] {
      try {
        check_cuda(cudaSetDevice(devices[i]), "select device");
        Share own = share;
        // Workers start in turn. Each divides the free memory between itself
        // and those on the same device that have not started.
        std::unique_lock starting(setup);
        own.per_device = waiting[devices[i]]--;
        Worker worker(boards.size(), depth, config, false, own, planned,
                      config.progress ? &progress : nullptr, i);
        starting.unlock();
        for (size_t item; !failed && (item = next++) < missing.size();) {
          const unsigned part = missing[item];
          progress.start_part(i, part);
          if (planned)
            worker.select_part(plan[part]);
          else
            worker.select_range(share.range.part(part, checkpoint.parts()));
          const NodeCount nodes = worker.run(boards).front();
          progress.finish_part(i, double(nodes), size(part));
          const std::lock_guard lock(saving);
          checkpoint.save(part, nodes, progress.seconds());
        }
      } catch (...) {
        failed = true;
        errors[i] = std::current_exception();
      }
    });
  for (auto &worker : workers)
    worker.join();
  checkpoint.flush();
  for (const auto &error : errors)
    if (error)
      std::rethrow_exception(error);
  result.nodes = checkpoint.total();
  result.parts = checkpoint.parts();
  result.finished_parts = checkpoint.finished_parts();
  return result;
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
    int clock = 0;
    if (cudaDeviceGetAttribute(&clock, cudaDevAttrClockRate, i) !=
            cudaSuccess ||
        clock <= 0)
      clock = 1;
    devices[i] = {.available = true,
                  .name = prop.name,
                  .major = prop.major,
                  .minor = prop.minor,
                  .speed = double(prop.multiProcessorCount) * clock};
  }
  return devices;
}

std::vector<NodeCount> gpu_perft_split(const std::vector<Board> &boards,
                                       int depth, const GpuConfig &config) {
  return search_devices(boards, depth, config, true);
}

NodeCount gpu_perft_total(const std::vector<Board> &boards, int depth,
                          const GpuConfig &config) {
  return boards.empty() ? 0
                        : search_devices(boards, depth, config, false).front();
}

bool uses_parts(int depth, const GpuConfig &config) {
  return !config.checkpoint.empty() || wants_plan(depth, config, false);
}

PartsResult gpu_perft_parts(const std::vector<Board> &boards, int depth,
                            const GpuConfig &config) {
  return search_parts(boards, depth, config);
}

} // namespace gpu_perft
