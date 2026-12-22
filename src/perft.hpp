#pragma once

#include <string>
#include <vector>

#include "chess_types.hpp"

namespace gpu_perft {

using NodeCount = unsigned __int128;

// Whether a search shares equal positions across its batches.
enum class LeafTables { Auto, On, Off };

struct GpuConfig {
  bool cache = true;
  bool packed = true;
  bool fast_count = true;
  bool materialize = false;
  bool timing = false;
  bool large_frontier = false;
  // Print the running count to stderr every few seconds.
  bool progress = false;
  // Known total used only to report percentages, 0 if unknown.
  double expected_nodes = 0;
  LeafTables leaf_tables = LeafTables::Auto;
  int threads_per_block = 128;
  int stack_size_bytes = 0;
  // Host memory for positions that do not fit on the GPUs, -1 for up to three
  // quarters of what is available.
  int host_memory_mib = -1;
  // CUDA device indices, empty for the first device. A repeated index starts
  // several workers on that device, which is useful for testing.
  std::vector<int> devices;
};

struct PerftConfig {
  bool use_gpu = true;
  bool split = false;
  int launch_depth = 0; // 0 starts on the GPU at the root
  int cpu_fallback_depth = 4;
  GpuConfig gpu;
};

struct SplitEntry {
  Move move{};
  NodeCount nodes = 0;
};

struct PerftResult {
  NodeCount nodes = 0;
  std::vector<SplitEntry> split;
  // Plies searched by each side of a total. Zero if the GPU was not used.
  int gpu_launch_depth = 0;
  int cpu_prefix_depth = 0;
};

struct DeviceInfo {
  bool available = false;
  std::string name;
  int major = 0;
  int minor = 0;
  // Cores times clock, used to divide work between unequal devices.
  double speed = 0;
};

PerftResult run_perft(const Board &board, int depth, const PerftConfig &config);
NodeCount perft_cpu(const Board &board, int depth);

// Adds without wrapping around, throwing std::overflow_error instead.
void add_nodes(NodeCount &total, NodeCount nodes);

std::vector<DeviceInfo> query_devices();
// One count per board.
std::vector<NodeCount> gpu_perft_split(const std::vector<Board> &boards,
                                       int depth, const GpuConfig &config);
// The sum over all boards.
NodeCount gpu_perft_total(const std::vector<Board> &boards, int depth,
                          const GpuConfig &config);

} // namespace gpu_perft
