#include "chess.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string decimal(gpu_perft::NodeCount n) {
  char digits[40];
  auto end = digits + sizeof(digits);
  auto it = end;
  do {
    *--it = char('0' + n % 10);
    n /= 10;
  } while (n);
  return {it, end};
}

void print_usage() {
  std::cout
      << "Usage:\n"
      << "  gpu-perft --startpos --depth <n> [--split] [--cpu] [--no-cache] [--packed|--no-packed] [--large-frontier] [--leaf-tt|--no-leaf-tt] [--classic-count] [--materialize] [--timing] [--gpus all|<id,id,...>] [--split-depth <n>] [--launch-depth <n>] [--threads <n>] [--stack-size <bytes>]\n"
      << "  gpu-perft --fen \"<fen>\" --depth <n> [--split] [--cpu] [--no-cache] [--packed|--no-packed] [--large-frontier] [--leaf-tt|--no-leaf-tt] [--classic-count] [--materialize] [--timing] [--gpus all|<id,id,...>] [--split-depth <n>] [--launch-depth <n>] [--threads <n>] [--stack-size <bytes>]\n";
}

std::string format_double(double value) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(3) << value;
  return out.str();
}

// Accepts "all" or comma-separated device numbers. Empty selects device 0.
bool parse_gpus(const std::string& text, const std::vector<gpu_perft::DeviceInfo>& devices, std::vector<int>& out) {
  if (text == "all") {
    for (std::size_t i = 0; i < devices.size(); ++i) {
      if (devices[i].available) out.push_back(static_cast<int>(i));
    }
    return true;
  }
  if (text.empty()) {
    out.push_back(0);
    return true;
  }
  std::size_t begin = 0;
  while (begin <= text.size()) {
    const std::size_t end = std::min(text.find(',', begin), text.size());
    const std::string item = text.substr(begin, end - begin);
    if (item.empty() || item.size() > 4 || item.find_first_not_of("0123456789") != std::string::npos) return false;
    const int id = std::stoi(item);
    if (id >= static_cast<int>(devices.size()) || !devices[id].available) return false;
    out.push_back(id);
    begin = end + 1;
  }
  return true;
}

std::string format_rate(double nps) {
  if (nps >= 1e12) return format_double(nps / 1e12) + " tnps";
  if (nps >= 1e9) return format_double(nps / 1e9) + " bnps";
  return format_double(nps / 1e6) + " mnps";
}

}  // namespace

int main(int argc, char** argv) {
  using namespace gpu_perft;

  std::string fen;
  bool use_startpos = false;
  bool split = false;
  int depth = -1;
  std::string gpus;
  GpuConfig config;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--fen" && i + 1 < argc) {
      fen = argv[++i];
    } else if (arg == "--startpos") {
      use_startpos = true;
    } else if (arg == "--depth" && i + 1 < argc) {
      depth = std::stoi(argv[++i]);
    } else if (arg == "--split") {
      split = true;
    } else if (arg == "--cpu") {
      config.enabled = false;
    } else if (arg == "--no-cache") {
      config.cache = false;
    } else if (arg == "--packed") {
      config.packed = true;
    } else if (arg == "--classic-count") {
      config.fast_count = false;
    } else if (arg == "--materialize") {
      config.materialize = true;
    } else if (arg == "--timing") {
      config.timing = true;
    } else if (arg == "--no-packed") {
      config.packed = false;
    } else if (arg == "--large-frontier") {
      config.large_frontier = true;
    } else if (arg == "--leaf-tt") {
      config.leaf_tt = 1;
    } else if (arg == "--no-leaf-tt") {
      config.leaf_tt = 0;
    } else if (arg == "--gpus" && i + 1 < argc) {
      gpus = argv[++i];
    } else if (arg == "--split-depth" && i + 1 < argc) {
      config.split_depth = std::stoi(argv[++i]);
    } else if (arg == "--launch-depth" && i + 1 < argc) {
      config.launch_depth = std::stoi(argv[++i]);
    } else if (arg == "--cpu-fallback-depth" && i + 1 < argc) {
      config.cpu_fallback_depth = std::stoi(argv[++i]);
    } else if (arg == "--threads" && i + 1 < argc) {
      config.threads_per_block = std::stoi(argv[++i]);
    } else if (arg == "--stack-size" && i + 1 < argc) {
      config.stack_size_bytes = std::stoi(argv[++i]);
    } else if (arg == "--help" || arg == "-h") {
      print_usage();
      return 0;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      print_usage();
      return 1;
    }
  }

  if (config.leaf_tt > 0 && (!config.cache || !config.packed || split || !config.enabled)) {
    std::cerr << "--leaf-tt requires packed, cached GPU totals\n";
    return 1;
  }
  if (depth < 0) {
    std::cerr << "--depth is required\n";
    print_usage();
    return 1;
  }

  if (fen.empty()) {
    if (!use_startpos) {
      use_startpos = true;
    }
    fen = kStartPosFen;
  }

  Board board;
  std::string error;
  if (!parse_fen(fen, board, error)) {
    std::cerr << "FEN parse error: " << error << "\n";
    return 1;
  }

  if (config.enabled) {
    const auto devices = query_devices();
    if (devices.empty() || !devices[0].available) {
      std::cerr << "No CUDA device available, use --cpu or run on a CUDA host\n";
      return 1;
    }
    if (!parse_gpus(gpus, devices, config.devices)) {
      std::cerr << "--gpus expects \"all\" or a list of device numbers from 0 to "
                << devices.size() - 1 << ", such as 0,1\n";
      return 1;
    }
    if (config.devices.size() > 1 && !config.packed) {
      std::cerr << "Several GPUs require packed positions\n";
      return 1;
    }
    for (int id : config.devices) {
      const auto& device = devices[id];
      std::cout << (config.devices.size() > 1 ? "Device " + std::to_string(id) : "Device") << ": "
                << device.name << " (sm_" << device.major << device.minor << ")\n";
    }
  } else if (!gpus.empty()) {
    std::cerr << "--gpus cannot be combined with --cpu\n";
    return 1;
  }

  try {
    const auto start = std::chrono::steady_clock::now();
    const auto result = run_perft(board, depth, split, config);
    const auto end = std::chrono::steady_clock::now();

    const double elapsed = std::chrono::duration<double>(end - start).count();
    const double nps = elapsed > 0.0 ? static_cast<double>(result.nodes) / elapsed : 0.0;

    if (split) {
      for (const auto& entry : result.split) {
        std::cout << move_to_uci(entry.move) << ": " << decimal(entry.nodes) << "\n";
      }
    }

    if (config.enabled && !split && result.gpu_launch_depth > 0) {
      std::cout << "gpu launch depth: " << result.gpu_launch_depth;
      if (result.gpu_launch_depth_auto) {
        std::cout << " (auto)";
      }
      if (result.gpu_prefix_depth > 0) {
        std::cout << ", cpu prefix depth: " << result.gpu_prefix_depth;
      }
      std::cout << "\n";
    }

    std::cout << "nodes: " << decimal(result.nodes) << "\n";
    std::cout << "time: " << format_double(elapsed) << " s\n";
    std::cout << "nps: " << format_rate(nps) << "\n";
  } catch (const std::exception& ex) {
    std::cerr << "perft failed: " << ex.what() << "\n";
    return 1;
  }

  return 0;
}
