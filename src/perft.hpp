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
  // Divides by hash into this many parts, 0 plans them from the position.
  int checkpoint_parts = 0;
  // Search only these parts, both included.
  unsigned first_part = 0, last_part = ~0u;
  // Checkpoints of the same search made elsewhere.
  std::vector<std::string> imports;
  bool plan = false;    // plan parts from depth 8 instead of 12
  std::string position; // written to the checkpoint to recognize the search
  // Print the running count to stderr every few seconds.
  bool progress = false;
  // Known total used only to report percentages, 0 if unknown.
  double expected_nodes = 0;
  LeafTables leaf_tables = LeafTables::Auto;
  int threads_per_block = 0; // 0 selects it from the GPU architecture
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
  // Parts of the search. The total is incomplete until all are finished.
  unsigned parts = 0, finished_parts = 0;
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

struct PartsResult {
  NodeCount nodes = 0;
  double earlier_seconds = 0;
  unsigned parts = 0, finished_parts = 0;
};
// Whether a total should be divided into parts.
bool uses_parts(int depth, const GpuConfig &config);
// The sum over parts that run one after another and are saved to
// config.checkpoint if that is set.
PartsResult gpu_perft_parts(const std::vector<Board> &boards, int depth,
                            const GpuConfig &config);

} // namespace gpu_perft
