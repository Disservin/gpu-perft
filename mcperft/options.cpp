#include "options.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "cli.hpp"

namespace gpu_perft {

namespace {

constexpr int kDefaultSeconds = 60;

std::string percent(double fraction) {
  std::ostringstream out;
  out << std::setprecision(2) << 100 * fraction << "%";
  return out.str();
}

} // namespace

Options parse_options(int argc, char **argv, int default_exact_plies,
                      const ExtraArguments &extra) {
  Options options;
  ExtraArguments all = extra;
  all.flags.insert({
      {"--startpos", [&] { options.fen = kStartPosFen; }},
      {"--no-controls", [&] { options.controls = false; }},
      {"--progress", [&] { options.progress = true; }},
      {"--help", [&] { options.help = true; }},
      {"-h", [&] { options.help = true; }},
  });
  all.strings.insert({"--fen", &options.fen});
  all.numbers.insert({
      {"--depth", &options.depth},
      {"--exact-plies", &options.exact_plies},
      {"--seconds", &options.seconds},
      {"--games", &options.games},
      {"--seed", &options.seed},
  });

  for (int i = 1; i < argc && !options.help; ++i) {
    const std::string arg = argv[i];
    const bool has_value = i + 1 < argc;
    if (const auto flag = all.flags.find(arg); flag != all.flags.end())
      flag->second();
    else if (const auto text = all.strings.find(arg);
             text != all.strings.end() && has_value)
      *text->second = argv[++i];
    else if (const auto number = all.numbers.find(arg);
             number != all.numbers.end() && has_value) {
      *number->second = parse_int(arg, argv[++i]);
      if (*number->second < 1)
        throw UsageError(arg + " expects a positive number");
    } else
      throw UsageError("Unknown or incomplete argument: " + arg);
  }
  if (options.help)
    return options;

  if (options.depth < 2)
    throw UsageError("--depth is required and has to be at least 2");
  if (!options.exact_plies)
    options.exact_plies = std::min(default_exact_plies, options.depth - 1);
  if (options.exact_plies >= options.depth)
    throw UsageError("--exact-plies has to be lower than --depth");
  if (!options.seconds && !options.games)
    options.seconds = kDefaultSeconds;
  return options;
}

std::string format_estimate(const Estimate &estimate) {
  std::ostringstream out;
  out << std::scientific << std::setprecision(7) << estimate.mean << " +- "
      << std::setprecision(1) << estimate.standard_error << " ("
      << percent(estimate.standard_error / estimate.mean) << ")";
  return out.str();
}

void print_result(const Estimate &estimate, std::size_t games,
                  std::size_t controls, const Options &options,
                  double seconds) {
  std::cout << "games: " << games << "\n"
            << "controls: " << controls << "\n"
            << "estimate: " << format_estimate(estimate) << "\n";
  const double known = known_nodes(options.fen, options.depth);
  if (known > 0) {
    const double difference = estimate.mean - known;
    std::cout << "known: " << std::scientific << std::setprecision(7) << known
              << "\n"
              << "difference: " << std::showpos << std::defaultfloat
              << std::setprecision(2) << 100 * difference / known << "%";
    if (estimate.standard_error > 0)
      std::cout << " (" << std::fixed << std::setprecision(2)
                << difference / estimate.standard_error << " standard errors)";
    std::cout << std::noshowpos << "\n";
  }
  std::cout << "time: " << std::fixed << std::setprecision(3) << seconds
            << " s\n";
}

} // namespace gpu_perft
