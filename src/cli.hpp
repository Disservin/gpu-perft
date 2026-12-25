#pragma once

#include <stdexcept>
#include <string>

#include "perft.hpp"

namespace gpu_perft {

// A wrong command line, reported together with the usage.
struct UsageError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

int parse_int(const std::string &name, const std::string &text);

// Selects and prints the devices. `gpus` is "all" or a list of device numbers,
// and empty for device 0.
void prepare_devices(const std::string &gpus, GpuConfig &config);

// Total from the start position, 0 if unknown. Depths up to 15 are published,
// depth 16 was counted by gpu-perft.
double known_nodes(const std::string &fen, int depth);

} // namespace gpu_perft
