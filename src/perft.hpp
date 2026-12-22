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
  // File that keeps the finished parts of a total, empty for none. An existing
  // one is continued.
  std::string checkpoint;
  int checkpoint_parts = 0; // 0 chooses by depth
  std::string position;     // written to the checkpoint to recognize the search
  // Print the running count to stderr every few seconds.
  bool progress = false;
  // Known total used only to report percentages, 0 if unknown.
  double expected_nodes = 0;
  LeafTables leaf_tables = LeafTables::Auto;
  int threads_per_block = 128;
  int stack_size_bytes = 0;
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
  // Time spent by earlier runs that a checkpoint continued.
  double earlier_seconds = 0;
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

std::string decimal(NodeCount n);
// Adds without wrapping around, throwing std::overflow_error instead.
void add_nodes(NodeCount &total, NodeCount nodes);

std::vector<DeviceInfo> query_devices();
// One count per board.
std::vector<NodeCount> gpu_perft_split(const std::vector<Board> &boards,
                                       int depth, const GpuConfig &config);
// The sum over all boards.
NodeCount gpu_perft_total(const std::vector<Board> &boards, int depth,
                          const GpuConfig &config);
// The same, divided into parts that are saved to config.checkpoint. Sets the
// time that earlier runs took.
NodeCount gpu_perft_checkpointed(const std::vector<Board> &boards, int depth,
                                 const GpuConfig &config,
                                 double &earlier_seconds);

} // namespace gpu_perft
