#include "perft.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "gpu_count.hpp"
#include "gpu_expand.hpp"
#include "gpu_merge.hpp"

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

template <class T> void clear(T *device, size_t count, const char *what) {
  check_cuda(cudaMemset(device, 0, count * sizeof(T)), what);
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

size_t free_memory() {
  size_t available, total;
  check_cuda(cudaMemGetInfo(&available, &total), "query free memory");
  return available;
}

template <class T> struct Buffer {
  T *data = nullptr;
  size_t size = 0;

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
  void release() {
    if (data)
      cudaFree(data);
    data = nullptr;
    size = 0;
  }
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
constexpr int kMaxTables = 4;
int wanted_levels(int depth, bool queue) {
  return queue ? std::clamp(depth - 8, 1, kMaxTables) : 1;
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
  // All workers divide the host memory.
  unsigned workers = 1;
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

// Host memory that this process can use without swapping, 0 if unknown.
size_t available_host_memory() {
  size_t available = 0;
  std::ifstream info("/proc/meminfo");
  for (std::string line; std::getline(info, line);)
    if (line.starts_with("MemAvailable:"))
      available = std::stoull(line.substr(13)) * 1024;
  // Containers often allow less than the machine has.
  std::ifstream max_file("/sys/fs/cgroup/memory.max");
  std::ifstream used_file("/sys/fs/cgroup/memory.current");
  size_t max, used;
  if (max_file >> max && used_file >> used)
    available = std::min(available, max - std::min(max, used));
  return available;
}

// One block of device memory handed out as a stack, so that every level of
// tables can use whatever the levels above left over.
struct Pool {
  static constexpr size_t alignment = 256;
  Buffer<unsigned char> memory;
  size_t top = 0;

  size_t left() const { return memory.size - top; }
  template <class T> static constexpr size_t bytes(size_t n) {
    return (n * sizeof(T) + alignment - 1) / alignment * alignment;
  }
  template <class T> T *take(size_t n) {
    if (bytes<T>(n) > left())
      throw std::runtime_error("insufficient memory for the shared tables");
    T *const result = reinterpret_cast<T *>(memory.data + top);
    top += bytes<T>(n);
    return result;
  }
};

// Shares equal positions between batches. Only one table is being filled at a
// time. Before the level below starts, the finished positions of this one are
// moved out of the way and its slots are given up.
struct SharedTable {
  Position *dense = nullptr;
  Total *slots = nullptr;
  unsigned slot_count = 0;
  unsigned limit = 0; // 0 while the table is not in use
  unsigned count = 0;
  size_t base = 0; // where its memory starts in the pool
  // Parents expanded since the last reset, scaled by the partition kept.
  double parents = 0;
  // Positions moved to the host. Kept for the next time.
  std::unique_ptr<Position[]> host;
  size_t host_size = 0;
};

// Parents of a shared table, on the device or on the host.
struct Parents {
  const Position *data;
  unsigned n;
  // Parents of the last table are then already grouped by sort_parents.
  bool on_host = false;
};

// Prints how much all workers have counted so far. Doubles are precise enough
// here and the final result does not depend on them.
class Progress {
public:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::seconds kInterval{5};

  Progress(size_t workers, double expected)
      : expected(expected), counted(workers) {}

  void report(size_t worker, double nodes) {
    const std::lock_guard lock(mutex);
    counted[worker] = nodes;
    const auto now = Clock::now();
    if (now < next)
      return;
    next = now + kInterval;
    const double total = std::accumulate(counted.begin(), counted.end(), 0.0);
    const double elapsed = std::chrono::duration<double>(now - begin).count();
    std::ostringstream line;
    line << "progress: " << std::fixed << std::setprecision(1);
    if (expected > 0)
      line << 100 * total / expected << "%, ";
    line << std::scientific << std::setprecision(3) << total
         << " nodes, elapsed " << clock_time(elapsed);
    if (expected > total && total > 0)
      line << ", eta " << clock_time(elapsed * (expected / total - 1));
    line << "\n";
    std::cerr << line.str();
  }

private:
  static std::string clock_time(double seconds) {
    // An early estimate can be absurdly large.
    const auto s = static_cast<long long>(std::min(seconds, 1e15));
    std::ostringstream out;
    out << std::setfill('0');
    if (s >= 3600)
      out << s / 3600 << ':' << std::setw(2);
    out << s / 60 % 60 << ':' << std::setw(2) << s % 60;
    return out.str();
  }

  double expected;
  std::vector<double> counted;
  std::mutex mutex;
  Clock::time_point begin = Clock::now();
  Clock::time_point next = begin + kInterval;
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
  Buffer<Position> storage; // one batch of roots, then the levels below
  Buffer<Position> scratch;
  Buffer<Total> table;
  // Tables for the last merged levels, the deepest one first.
  std::array<SharedTable, kMaxTables> tables;
  int levels = 0;
  Pool pool;
  size_t max_pool = 0;
  size_t max_entries = 0;
  size_t host_budget = 0;
  Buffer<unsigned> used; // length of the table being filled

  Progress *progress = nullptr; // shared by all workers, null if disabled
  size_t worker = 0;
  Progress::Clock::time_point next_report =
      Progress::Clock::now() + Progress::kInterval;

  Workspace(size_t boards, int depth, const GpuConfig &config, bool split,
            const Share &share)
      : split(split), packed(config.packed), fast_count(config.fast_count),
        cache(config.cache && !split && depth >= 3), share(share),
        threads(std::clamp(config.threads_per_block, 32, 256) / 32 * 32),
        totals(2 * (split ? boards : 1)) {
    clear(totals.data, totals.size, "clear totals");
    clear(counters.data, counters.size, "clear counters");

    // Keep the 32-bit reservation counter safe even at maximum fanout.
    const unsigned wanted =
        cache && config.large_frontier ? 1u << 25 : 1u << 22;
    const size_t dividing = share.depth >= 0;
    const size_t buffers = depth + (cache ? 2 : 0) + dividing;
    capacity = std::min<size_t>(wanted, free_memory() / share.per_device / 5 *
                                            3 / sizeof(Position) / buffers);
    if (cache)
      capacity = std::bit_floor(capacity);
    if (capacity < kMaxMoves)
      throw std::runtime_error("insufficient GPU memory for perft");
    batch = std::min<size_t>(capacity, boards);

    // A move queue replaces the final two board buffers. Use the regular
    // bounded traversal on devices where those buffers would be smaller.
    constexpr size_t queue_size = size_t(QueuedMove::max_parents) * kMaxMoves;
    queue = wants_queue(depth, config, split) &&
            queue_size * sizeof(unsigned) <= 2ull * capacity * sizeof(Position);
    if (queue)
      moves.allocate(queue_size);
    storage.allocate(batch + (depth - (queue ? 3 : 1) + dividing) * capacity);
    if (cache) {
      scratch.allocate(capacity);
      table.allocate(2ull * capacity);
    }
    if (wants_tables(depth, config, split, queue))
      plan_tables(depth, config);
  }

  // Bytes the shared tables may take now. Leaves memory for the CUDA runtime
  // and other applications.
  size_t affordable_pool() const {
    return std::min(max_pool, free_memory() / 20 * 17 / share.per_device);
  }

  void plan_tables(int depth, const GpuConfig &config) {
    max_entries = depth <= 7 ? 1u << 22 : depth == 8 ? 1u << 25 : 1u << 31;
    max_entries = std::max<size_t>(max_entries, capacity);
    max_pool = std::numeric_limits<size_t>::max();
    const size_t bytes = affordable_pool();
    constexpr size_t entry_bytes = sizeof(Position) + 2 * sizeof(Total);
    if (bytes / entry_bytes < capacity) {
      if (config.leaf_tables == LeafTables::On)
        throw std::runtime_error("insufficient memory for --leaf-tt");
      return;
    }
    levels = wanted_levels(depth, queue);
    while (levels > 1 && bytes < size_t(levels) * capacity * entry_bytes)
      --levels;
    if (levels > 1)
      host_budget =
          (config.host_memory_mib >= 0 ? size_t(config.host_memory_mib) << 20
                                       : available_host_memory() / 4 * 3) /
          share.workers;
    used.allocate(1);
  }
};

// Traverses the tree depth first in batches. Copies continue one level deeper.
struct Search {
  Workspace &ws;
  Position *arena;
  // Plies left at which positions of other workers are dropped, or -1.
  int share_depth;
  // False below a level that had to be split to fit.
  bool complete = true;

  explicit Search(Workspace &ws)
      : ws(ws), arena(ws.storage.data + ws.batch), share_depth(ws.share.depth) {
  }

  // Called between kernels. Only reads the clock unless a report is due, since
  // reading the totals waits for all queued kernels.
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

  void visit(const Position *input, unsigned n, int depth) {
    if (!n)
      return;
    if (depth == share_depth)
      visit_share(input, n, depth);
    else if (depth == 1 || (depth == 2 && n >= 65536))
      count_leaves(input, n, depth);
    else if (depth == 3 && ws.queue)
      count_queued(input, n);
    else if (table_at(depth))
      collect_children({input, n}, depth);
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

  // Searches what is left in the shared tables.
  void finish_tables() {
    if (ws.levels)
      drain(collect_depth() + ws.levels - 1);
  }

private:
  void visit_chunks(const Position *input, unsigned n, int depth,
                    unsigned chunk) {
    for (unsigned start = 0; start < n; start += chunk)
      visit(input + start, std::min(chunk, n - start), depth);
  }

  // Keeps only the positions that belong to this worker.
  void visit_share(const Position *input, unsigned n, int depth) {
    Search next = *this;
    next.share_depth = -1;
    next.arena += ws.capacity;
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
  void expand_batch(const Position *input, unsigned n, int depth) {
    const bool merge = ws.cache && depth >= 3 && n >= 256;
    Position *output = merge ? ws.scratch.data : arena;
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
      children = merge_scratch(children);
    Search next = *this;
    next.arena += ws.capacity;
    next.visit(arena, children, depth - 1);
  }

  // Moves the distinct positions from the scratch buffer to the arena and
  // returns their number.
  unsigned merge_scratch(unsigned n) {
    const unsigned slots = std::bit_ceil(2 * n);
    clear(ws.table.data, slots, "clear transpositions");
    clear(ws.size, 1, "clear unique count");
    group_positions<<<blocks_for(n), kSimpleBlock>>>(ws.scratch.data, n,
                                                     ws.table.data, slots - 1);
    check_launch("group positions");
    compact_positions<<<blocks_for(slots), kSimpleBlock>>>(
        ws.scratch.data, arena, ws.table.data, slots, ws.size);
    check_launch("compact positions");
    return read(ws.size, "read unique count");
  }

  // Leaves

  void count_leaves(const Position *input, unsigned n, int plies) {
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
  void launch_finish(const Position *input, unsigned n, int plies,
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

  // Counts three plies through the move queue, which fits every legal child
  // even at maximum fanout. The default stream orders the producer and consumer
  // without a host read.
  void count_queued(const Position *input, unsigned n) {
    const auto finish_queue =
        ws.cache ? finish_moves<true> : finish_moves<false>;
    for (unsigned start = 0; start < n; start += QueuedMove::max_parents) {
      const unsigned parents = std::min(QueuedMove::max_parents, n - start);
      clear(ws.size, 1, "clear move count");
      expand<<<blocks_for(parents, ws.threads), ws.threads,
               ws.threads * MoveWindow::bytes_per_thread>>>(
          input + start, parents, ws.moves.data, parents * kMaxMoves, ws.size);
      check_launch("queue moves");
      // Estimate 32 children per parent only for scheduling. The grid
      // stride loop consumes the exact length written by expand.
      const unsigned workers =
          std::min(8192u, blocks_for(parents * 32, ws.threads));
      finish_queue<<<workers, ws.threads,
                     ws.threads * WarpQueue::bytes_per_thread()>>>(
          input + start, ws.moves.data, ws.size, ws.totals.data, ws.overflow);
      check_launch("count queued moves");
      poll_progress();
    }
  }

  // Shared tables

  // The final expansion that produces positions for a shared table. The move
  // queue finishes three plies faster than a table lookup saves one.
  int collect_depth() const { return ws.queue ? 4 : 3; }

  SharedTable *table_at(int depth) const {
    const int level = depth - collect_depth();
    return level >= 0 && level < ws.levels ? &ws.tables[level] : nullptr;
  }

  // Largest table that fits into `bytes`, up to `wanted` entries. The number
  // of slots is a power of two, the number of entries is not.
  struct Shape {
    unsigned entries = 0, slots = 0;
  };
  static Shape shape(size_t bytes, size_t wanted) {
    Shape best;
    for (size_t slots = 1u << 16; slots <= 1u << 31; slots *= 2) {
      const size_t slot_bytes = Pool::bytes<Total>(slots) + Pool::alignment;
      if (slot_bytes >= bytes)
        break;
      const size_t entries = std::min(
          {(bytes - slot_bytes) / sizeof(Position), slots / 8 * 5, wanted});
      if (entries > best.entries)
        best = {unsigned(entries), unsigned(slots)};
    }
    return best;
  }

  // Finished levels up to this size stay on the device. Grouped parents make up
  // for a somewhat smaller last table, so the level above it may take more
  // before a trip through the host pays off.
  size_t parked_entries(int level) const {
    return ws.pool.memory.size / (level == 1 ? 4 : 16) / sizeof(Position);
  }

  size_t host_entries(int level) const {
    size_t taken = 0;
    for (int above = level + 1; above < ws.levels; ++above)
      taken += ws.tables[above].host_size * sizeof(Position);
    const size_t left = ws.host_budget - std::min(ws.host_budget, taken);
    // Leave as much for the levels between this one and the last.
    return left / (level > 1 ? 2 : 1) / sizeof(Position);
  }

  // Entries a level may collect before it has to be searched.
  size_t max_table(int level) const {
    if (!level)
      return ws.max_entries;
    // Without host memory everything has to stay on the device.
    const size_t device = ws.pool.left() / 4 / sizeof(Position);
    return std::min(ws.max_entries, std::max(device, host_entries(level)));
  }

  // The memory is allocated on first use because reserving gigabytes takes
  // longer than many searches. A single table is first sized for the unique
  // children of a complete level.
  void allocate_pool(size_t entries) {
    Pool &pool = ws.pool;
    constexpr size_t entry_bytes = sizeof(Position) + 2 * sizeof(Total);
    const size_t wanted =
        std::max<size_t>(entries, 1u << 20) * entry_bytes + 4 * Pool::alignment;
    // Memory held now is released first.
    const size_t bytes = ws.levels > 1
                             ? ws.affordable_pool()
                             : std::min(wanted, ws.affordable_pool() +
                                                    pool.memory.size / 20 * 17);
    if (bytes > pool.memory.size) {
      pool.memory.allocate(bytes);
      pool.top = 0;
    }
  }

  // Empties the table. If the level is only a part of the search, or an earlier
  // guess was too small, take all memory that is left.
  void start_table(int depth, unsigned parents, bool whole) {
    SharedTable &shared = *table_at(depth);
    const bool first = !shared.limit;
    size_t wanted = ws.max_entries;
    if (whole && first)
      wanted = std::min(wanted, std::bit_ceil(std::max<size_t>(16ull * parents,
                                                               ws.capacity)));
    if (ws.levels == 1 || !ws.pool.memory.size)
      allocate_pool(wanted);
    if (first)
      shared.base = ws.pool.top;
    ws.pool.top = shared.base;
    const Shape size = shape(
        ws.pool.left(), std::min(wanted, max_table(depth - collect_depth())));
    if (size.entries < 1u << 16)
      throw std::runtime_error("insufficient memory for the shared tables");
    shared.limit = size.entries;
    shared.slot_count = size.slots;
    shared.dense = ws.pool.take<Position>(size.entries);
    shared.slots = ws.pool.take<Total>(size.slots);
    clear(shared.slots, size.slots, "clear shared slots");
    clear(ws.used.data, 1, "clear shared count");
    shared.count = 0;
    shared.parents = 0;
  }

  // Searches everything collected by the expansions at one depth, down to the
  // leaves. The tables below are empty before and after.
  void drain(int depth) {
    SharedTable &shared = *table_at(depth);
    if (!shared.count)
      return;
    Search next = *this;
    // The table already left out what belongs to other workers.
    if (depth - 1 == share_depth)
      next.share_depth = -1;
    if (depth == collect_depth()) {
      if (ws.queue)
        next.visit(shared.dense, shared.count, depth - 1);
      else
        count_leaves(shared.dense, shared.count, 2);
      return;
    }
    const Parents parents = move_out(depth);
    next.collect_children(parents, depth - 1);
    next.drain(depth - 1);
    SharedTable &below = *table_at(depth - 1);
    below.limit = below.count = 0;
  }

  // Frees device memory for the level below, first the slots and then the
  // positions if there are many.
  Parents move_out(int depth) {
    SharedTable &shared = *table_at(depth);
    Pool &pool = ws.pool;
    const unsigned n = shared.count;
    pool.top = shared.base + Pool::bytes<Position>(n);
    const int level = depth - collect_depth();
    if (n <= parked_entries(level) || n > host_entries(level))
      return {shared.dense, n};

    if (shared.host_size < n) {
      shared.host.reset();
      shared.host_size = 0;
      shared.host = std::make_unique_for_overwrite<Position[]>(n);
      shared.host_size = n;
    }
    // Group the parents of the last table now, since reading them from the host
    // is only fast in order.
    if (depth - 1 == collect_depth()) {
      const unsigned *order = sort_parents(shared.dense, n);
      const unsigned size =
          std::min<size_t>(1u << 22, pool.left() / sizeof(Position) - 8);
      Position *const staging = pool.take<Position>(size);
      for (unsigned done = 0; done < n;) {
        const unsigned chunk = std::min(size, n - done);
        gather_positions<<<blocks_for(chunk), kSimpleBlock>>>(
            shared.dense, order + done, chunk, staging);
        check_launch("gather parents");
        download(shared.host.get() + done, staging, chunk, "save positions");
        done += chunk;
      }
    } else
      download(shared.host.get(), shared.dense, n, "save positions");
    pool.top = shared.base;
    return {shared.host.get(), n, true};
  }

  // Lists the parents group by group. The list is taken from the pool.
  const unsigned *sort_parents(const Position *input, unsigned n) {
    unsigned *const order = ws.pool.take<unsigned>(n);
    Buffer<unsigned> groups(kGroups);
    std::vector<unsigned> first(kGroups);
    clear(groups.data, kGroups, "clear groups");
    count_groups<<<blocks_for(n), kSimpleBlock>>>(input, n, groups.data);
    check_launch("count groups");
    download(first.data(), groups.data, kGroups, "read group sizes");
    std::exclusive_scan(first.begin(), first.end(), first.begin(), 0u);
    upload(groups.data, first.data(), kGroups, "write group offsets");
    order_groups<<<blocks_for(n), kSimpleBlock>>>(input, n, groups.data, order);
    check_launch("order parents");
    return order;
  }

  // Expands parents into the shared table of this level. If their children are
  // likely to overflow it, the last level takes the parents in groups with few
  // common children. Levels above sweep the parents once per partition, chosen
  // so that the level below can group them in turn.
  void collect_children(const Parents &input, int depth) {
    constexpr double max_partitions = 64;
    constexpr unsigned staged = 1u << 20;
    SharedTable &shared = *table_at(depth);
    const unsigned n = input.n;
    const HashRange range =
        depth - 1 == share_depth ? ws.share.range : HashRange{};
    const double kept = range.fraction();

    // Whatever this level needs besides its table goes below it in the pool.
    // The highest level never needs anything.
    Position *const staging =
        input.on_host ? ws.pool.take<Position>(std::min(staged, n)) : nullptr;
    unsigned parts = 1;
    const unsigned *order = nullptr;
    const SharedTable *above = table_at(depth + 1);
    if (above && above->parents) {
      // Successive levels grow at similar rates.
      const double expected = 1.2 * above->count / above->parents * n * kept;
      const double limit =
          shape(ws.pool.left(), max_table(depth - collect_depth())).entries;
      if (expected > limit && depth == collect_depth()) {
        if (!input.on_host)
          order = sort_parents(input.data, n);
      } else if (expected > limit)
        parts = unsigned(std::min(max_partitions, expected / limit + 1));
    }

    if (!shared.limit)
      start_table(depth, n, complete);
    const auto flush = [&] {
      drain(depth);
      start_table(depth, n, false);
    };
    for (unsigned part = 0; part < parts; ++part) {
      const HashRange wanted = range.part(part, parts);
      if (parts > 1 && shared.count)
        flush();
      unsigned stage_begin = 0, stage_end = 0;
      for (unsigned done = 0; done < n;) {
        // No chunk can overflow the table, even at maximum fanout. Chunks
        // shrink as it fills up.
        const unsigned room = shared.limit - shared.count;
        if (room < std::max(shared.limit / 32, unsigned(kMaxMoves))) {
          complete = false;
          flush();
          continue;
        }
        if (staging && done == stage_end) {
          stage_begin = done;
          stage_end = done + std::min(staged, n - done);
          upload(staging, input.data + done, stage_end - done,
                 "load positions");
        }
        const unsigned chunk = std::min({(staging ? stage_end : n) - done,
                                         1u << 17, room / unsigned(kMaxMoves)});
        expand_into<<<blocks_for(chunk, ws.threads), ws.threads,
                      ws.threads * MoveWindow::bytes_per_thread>>>(
            staging ? staging : input.data, order, done - stage_begin, chunk,
            shared.dense, shared.slots, shared.slot_count - 1, ws.used.data,
            !wanted.everything(), wanted);
        check_launch("collect shared positions");
        shared.count = read(ws.used.data, "read shared position count");
        shared.parents += chunk * kept / parts;
        done += chunk;
        poll_progress();
      }
    }
  }
};

// Runs one worker on the current device. Returns one count per board if split
// and a single one otherwise.
std::vector<NodeCount> search(const std::vector<Board> &boards, int depth,
                              const GpuConfig &config, bool split,
                              const Share &share = {},
                              Progress *progress = nullptr, size_t worker = 0) {
  if (split && boards.size() > 0xffffffffu)
    throw std::overflow_error("too many roots");
  if (config.stack_size_bytes > 0)
    check_cuda(cudaDeviceSetLimit(cudaLimitStackSize, config.stack_size_bytes),
               "set stack size");
  Workspace ws(boards.size(), depth, config, split, share);
  ws.progress = progress;
  ws.worker = worker;
  Search traversal(ws);

  const auto begin = std::chrono::steady_clock::now();
  std::vector<Position> host(ws.batch);
  for (size_t start = 0; start < boards.size(); start += ws.batch) {
    const unsigned n = std::min(ws.batch, boards.size() - start);
    for (unsigned i = 0; i < n; ++i) {
      const Board &board = boards[start + i];
      host[i] = Position::pack(board, split ? start + i : 1);
      if (config.packed && board.side_to_move == Black)
        host[i] = host[i].reverse();
    }
    upload(ws.storage.data, host.data(), n, "upload roots");
    traversal.visit(ws.storage.data, n, depth);
  }
  traversal.finish_tables();

  std::vector<Total> words(ws.totals.size);
  download(words.data(), ws.totals.data, words.size(), "download totals");
  if (config.timing) {
    const std::chrono::duration<double, std::milli> elapsed =
        std::chrono::steady_clock::now() - begin;
    // Several workers may print at once.
    std::ostringstream line;
    line << "traversal: " << elapsed.count() << " ms\n";
    std::cerr << line.str();
  }
  if (read(ws.overflow, "check overflow"))
    throw std::overflow_error("perft exceeds 128 bits");

  std::vector<NodeCount> result(words.size() / 2);
  for (size_t i = 0; i < result.size(); ++i)
    result[i] = NodeCount(words[2 * i + 1]) << 64 | words[2 * i];
  return result;
}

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
  Progress progress(std::max<size_t>(devices.size(), 1), config.expected_nodes);
  Progress *const reporter = config.progress ? &progress : nullptr;
  // Searches this shallow finish before a second device has started.
  if (devices.size() < 2 || depth < 4) {
    check_cuda(cudaSetDevice(devices.empty() ? 0 : devices[0]),
               "select device");
    return search(boards, depth, config, split, {}, reporter);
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
    share.workers = devices.size();
    share.per_device = std::count(devices.begin(), devices.end(), devices[i]);
    workers.emplace_back([&, i, share] {
      try {
        check_cuda(cudaSetDevice(devices[i]), "select device");
        results[i] = search(boards, depth, config, split, share, reporter, i);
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

} // namespace gpu_perft
