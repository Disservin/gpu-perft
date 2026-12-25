#include <algorithm>
#include <chrono>
#include <exception>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chess.hpp"
#include "cli.hpp"
#include "perft.hpp"

namespace {

using namespace gpu_perft;

constexpr const char *kUsage =
    R"(Usage:
  gpu-perft [--startpos | --fen "<fen>"] --depth <n> [options]

Options:
  --split                    Print the count of every root move
  --cpu                      Search on the CPU only
  --gpus all|<id,id,...>     Devices to use, 0 by default
  --cpu-fallback-depth <n>   Deepest search left to the CPU, 4 by default
  --launch-depth <n>         Plies to search on the GPU, all by default
  --no-cache                 Never merge equal positions
  --leaf-tt, --no-leaf-tt    Force merging across batches on or off
  --large-frontier           Allow larger batches
  --packed, --no-packed      Select the move generator
  --classic-count            Make every move of the last two plies
  --materialize              Store boards instead of queueing moves
  --threads <n>              CUDA block size, 0 selects it by GPU (default)
  --stack-size <bytes>       CUDA stack size
  --checkpoint <file>        Save finished parts and continue from them
  --checkpoint-parts <n>     Divide by hash into n parts instead of planning
  --part-range <a>-<b>       Search only these parts, to share the work
  --import <file>            Add the parts of another checkpoint, repeatable
  --plan                     Divide shallower searches like depth 12 and up
  --progress                 Print speed, parts and time left every 5 s
  --timing                   Print the traversal time
  --help                     Print this text
)";

struct Options {
  std::string fen = kStartPosFen;
  int depth = -1;
  bool help = false;
  std::string gpus;
  PerftConfig config;
};

Options parse_options(int argc, char **argv) {
  Options options;
  PerftConfig &config = options.config;
  GpuConfig &gpu = config.gpu;

  const std::map<std::string, std::function<void()>> flags = {
      {"--startpos", [] {}},
      {"--split", [&] { config.split = true; }},
      {"--cpu", [&] { config.use_gpu = false; }},
      {"--no-cache", [&] { gpu.cache = false; }},
      {"--leaf-tt", [&] { gpu.leaf_tables = LeafTables::On; }},
      {"--no-leaf-tt", [&] { gpu.leaf_tables = LeafTables::Off; }},
      {"--large-frontier", [&] { gpu.large_frontier = true; }},
      {"--packed", [&] { gpu.packed = true; }},
      {"--no-packed", [&] { gpu.packed = false; }},
      {"--classic-count", [&] { gpu.fast_count = false; }},
      {"--materialize", [&] { gpu.materialize = true; }},
      {"--progress", [&] { gpu.progress = true; }},
      {"--plan", [&] { gpu.plan = true; }},
      {"--timing", [&] { gpu.timing = true; }},
      {"--help", [&] { options.help = true; }},
      {"-h", [&] { options.help = true; }},
  };
  std::map<std::string, std::string *> strings = {
      {"--fen", &options.fen},
      {"--gpus", &options.gpus},
      {"--checkpoint", &gpu.checkpoint},
  };
  std::string range, import;
  strings.insert({{"--part-range", &range}, {"--import", &import}});
  const std::map<std::string, int *> numbers = {
      {"--depth", &options.depth},
      {"--cpu-fallback-depth", &config.cpu_fallback_depth},
      {"--launch-depth", &config.launch_depth},
      {"--threads", &gpu.threads_per_block},
      {"--stack-size", &gpu.stack_size_bytes},
      {"--checkpoint-parts", &gpu.checkpoint_parts},
  };

  for (int i = 1; i < argc && !options.help; ++i) {
    const std::string arg = argv[i];
    const bool has_value = i + 1 < argc;
    if (const auto flag = flags.find(arg); flag != flags.end())
      flag->second();
    else if (const auto text = strings.find(arg);
             text != strings.end() && has_value) {
      *text->second = argv[++i];
      if (arg == "--import")
        gpu.imports.push_back(import);
    } else if (const auto number = numbers.find(arg);
               number != numbers.end() && has_value)
      *number->second = parse_int(arg, argv[++i]);
    else
      throw UsageError("Unknown or incomplete argument: " + arg);
  }

  if (!range.empty()) {
    const std::size_t dash = range.find('-');
    const int first = parse_int("--part-range", range);
    const int last = dash == std::string::npos
                         ? first
                         : parse_int("--part-range", range.substr(dash + 1));
    if (first < 0 || last < first)
      throw UsageError("--part-range expects two part numbers, such as 0-99");
    gpu.first_part = unsigned(first);
    gpu.last_part = unsigned(last);
  }
  if (!options.help && options.depth < 0)
    throw UsageError("--depth is required");
  return options;
}

std::string format_rate(double nps) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(3);
  if (nps >= 1e12)
    out << nps / 1e12 << " tnps";
  else if (nps >= 1e9)
    out << nps / 1e9 << " bnps";
  else
    out << nps / 1e6 << " mnps";
  return out.str();
}

void print_result(const PerftResult &result, const PerftConfig &config,
                  double seconds) {
  for (const auto &entry : result.split)
    std::cout << move_to_uci(entry.move) << ": " << decimal(entry.nodes)
              << "\n";
  if (result.gpu_launch_depth > 0) {
    std::cout << "gpu launch depth: " << result.gpu_launch_depth;
    if (config.launch_depth <= 0)
      std::cout << " (auto)";
    if (result.cpu_prefix_depth > 0)
      std::cout << ", cpu prefix depth: " << result.cpu_prefix_depth;
    std::cout << "\n";
  }
  const double nps = seconds > 0 ? double(result.nodes) / seconds : 0;
  const bool complete = result.finished_parts == result.parts;
  if (!complete)
    std::cout << "incomplete: " << result.finished_parts << " of "
              << result.parts << " parts finished\n";
  std::cout << (complete ? "nodes: " : "nodes so far: ")
            << decimal(result.nodes) << "\n"
            << "time: " << std::fixed << std::setprecision(3) << seconds
            << " s";
  if (result.earlier_seconds > 0)
    std::cout << " (" << result.earlier_seconds << " s in earlier runs)";
  std::cout << "\n"
            << "nps: " << format_rate(nps) << "\n";
}

void run(int argc, char **argv) {
  Options options = parse_options(argc, argv);
  if (options.help) {
    std::cout << kUsage;
    return;
  }
  PerftConfig &config = options.config;
  if (config.gpu.leaf_tables == LeafTables::On &&
      (!config.use_gpu || config.split || !config.gpu.cache ||
       !config.gpu.packed))
    throw std::invalid_argument("--leaf-tt requires packed, cached GPU totals");
  if (!config.gpu.checkpoint.empty() &&
      (!config.use_gpu || config.split || !config.gpu.packed ||
       config.launch_depth > 0))
    throw std::invalid_argument(
        "--checkpoint requires packed GPU totals without --launch-depth");
  if (config.gpu.checkpoint.empty() &&
      (!config.gpu.imports.empty() || config.gpu.last_part != ~0u))
    throw std::invalid_argument(
        "--import and --part-range require --checkpoint");
  if (config.gpu.checkpoint_parts < 0 ||
      (config.gpu.checkpoint_parts && config.gpu.checkpoint.empty()))
    throw std::invalid_argument(
        "--checkpoint-parts expects a positive number and --checkpoint");
  if (!config.use_gpu && !options.gpus.empty())
    throw std::invalid_argument("--gpus cannot be combined with --cpu");

  Board board;
  std::string error;
  if (!parse_fen(options.fen, board, error))
    throw std::invalid_argument("FEN parse error: " + error);
  if (config.use_gpu)
    prepare_devices(options.gpus, config.gpu);

  // Move clocks do not affect the count.
  std::istringstream fields(options.fen);
  for (std::string field; fields >> field;) {
    if (std::count(config.gpu.position.begin(), config.gpu.position.end(),
                   ' ') == 3)
      break;
    config.gpu.position += (config.gpu.position.empty() ? "" : " ") + field;
  }

  config.gpu.expected_nodes = known_nodes(options.fen, options.depth);

  const auto start = std::chrono::steady_clock::now();
  const PerftResult result = run_perft(board, options.depth, config);
  const std::chrono::duration<double> elapsed =
      std::chrono::steady_clock::now() - start;
  print_result(result, config, elapsed.count() + result.earlier_seconds);
}

} // namespace

int main(int argc, char **argv) {
  try {
    run(argc, argv);
    return 0;
  } catch (const UsageError &error) {
    std::cerr << error.what() << "\n" << kUsage;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
  }
  return 1;
}
