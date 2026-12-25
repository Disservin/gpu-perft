#pragma once

#include <cstddef>
#include <functional>
#include <map>
#include <string>

#include "chess.hpp"
#include "controlled_mean.hpp"

namespace gpu_perft {

// What all programs that estimate perft have in common.
struct Options {
  std::string fen = kStartPosFen;
  int depth = -1;
  int exact_plies = 0; // 0 selects the default of the program
  int seconds = 0;     // 0 for no limit
  int games = 0;       // 0 for no limit
  int seed = 1;
  bool controls = true;
  bool progress = false;
  bool help = false;
};

// Arguments that only one program has.
struct ExtraArguments {
  std::map<std::string, std::function<void()>> flags;
  std::map<std::string, std::string *> strings;
  std::map<std::string, int *> numbers; // have to be positive
};

// Throws UsageError. Nothing is checked if help is requested.
Options parse_options(int argc, char **argv, int default_exact_plies,
                      const ExtraArguments &extra);

std::string format_estimate(const Estimate &estimate);
void print_result(const Estimate &estimate, std::size_t games,
                  std::size_t controls, const Options &options, double seconds);

} // namespace gpu_perft
