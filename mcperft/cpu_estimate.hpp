// Estimates perft on all CPU cores, with any move generator.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "cli.hpp"
#include "controlled_mean.hpp"
#include "options.hpp"

namespace gpu_perft {

// Game has restart(), generate(), play() and count(), see NativeGame.
template <class Game> class CpuEstimator {
  using Clock = std::chrono::steady_clock;

public:
  CpuEstimator(const Options &options, int threads)
      : options(options), threads(threads),
        random_plies(options.depth - options.exact_plies), root(options.fen) {
    std::vector<double> means;
    for (int exact = 0; options.controls && exact < options.exact_plies;
         ++exact)
      if (const double known = known_nodes(options.fen, random_plies + exact);
          known > 0) {
        columns.push_back(exact);
        means.push_back(known);
      }
    columns.push_back(options.exact_plies);
    empty = total = ControlledMean(means);
  }

  void run() {
    const std::uint64_t limit =
        options.games
            ? std::uint64_t(options.games)
            : std::numeric_limits<int>::max() * std::uint64_t(kBlockSize);
    const std::uint64_t needed = columns.size() + 1;
    if (limit < needed)
      throw std::invalid_argument("Too few games for an estimate");

    start = Clock::now();
    next_report = start + kProgressInterval;
    std::vector<std::jthread> workers;
    for (int i = 0; i < threads; ++i)
      workers.emplace_back([&] {
        Game game = root;
        // Every block that was started is finished, however late it is.
        // Dropping slow blocks would favor games with few moves.
        for (;;) {
          if (options.seconds && seconds() >= options.seconds &&
              next_block * kBlockSize >= needed)
            return;
          const std::uint64_t block = next_block++;
          if (block * kBlockSize >= limit)
            return;
          const std::uint64_t games =
              std::min(kBlockSize, limit - block * kBlockSize);
          finish(block, play_block(game, block, games));
        }
      });
    workers.clear(); // waits for all of them
    elapsed = seconds();
  }

  void print() const {
    print_result(total.estimate(), total.samples(), columns.size() - 1, options,
                 elapsed);
  }

private:
  // Each block has its own random numbers, so that the games do not depend on
  // the number of threads.
  static constexpr std::uint64_t kBlockSize = 64;
  static constexpr auto kProgressInterval = std::chrono::seconds(5);

  double seconds() const {
    return std::chrono::duration<double>(Clock::now() - start).count();
  }

  ControlledMean play_block(Game &game, std::uint64_t block,
                            std::uint64_t games) const {
    std::seed_seq seeds{std::uint32_t(options.seed), std::uint32_t(block),
                        std::uint32_t(block >> 32)};
    std::mt19937_64 random(seeds);
    ControlledMean mean = empty;
    std::vector<std::uint64_t> nodes(options.exact_plies + 1);
    std::vector<double> sample(columns.size());
    for (std::uint64_t i = 0; i < games; ++i) {
      // Games that end early have no paths of any of these depths.
      std::fill(nodes.begin(), nodes.end(), 0);
      const double weight = play_random_moves(game, random);
      if (weight > 0) {
        nodes[0] = 1;
        game.count(options.exact_plies, nodes.data());
      }
      for (std::size_t column = 0; column < columns.size(); ++column)
        sample[column] = weight * double(nodes[columns[column]]);
      mean.add(sample);
    }
    return mean;
  }

  // Returns the product of the numbers of legal moves.
  double play_random_moves(Game &game, std::mt19937_64 &random) const {
    game.restart();
    double weight = 1;
    for (int ply = 0; ply < random_plies; ++ply) {
      const int count = game.generate();
      if (count == 0)
        return 0;
      // Unlike `random() % count`, this makes all moves equally likely.
      std::uniform_int_distribution<int> choice(0, count - 1);
      game.play(choice(random));
      weight *= count;
    }
    return weight;
  }

  // Merges blocks in order, which makes even the rounding reproducible.
  void finish(std::uint64_t block, ControlledMean mean) {
    const std::lock_guard lock(mutex);
    waiting.emplace(block, std::move(mean));
    for (auto next = waiting.find(merged); next != waiting.end();
         next = waiting.find(merged)) {
      total.merge(next->second);
      waiting.erase(next);
      ++merged;
    }
    if (options.progress && Clock::now() >= next_report &&
        total.samples() > columns.size()) {
      std::cerr << total.samples() << " games | "
                << format_estimate(total.estimate()) << " | "
                << std::lround(seconds()) << " s\n";
      next_report = Clock::now() + kProgressInterval;
    }
  }

  Options options;
  int threads;
  int random_plies;
  Game root;
  // Plies counted after the random moves. The last one gives the requested
  // depth, the others give lower depths with known totals.
  std::vector<int> columns;
  ControlledMean empty{{}}, total{{}};

  Clock::time_point start, next_report;
  double elapsed = 0;
  std::atomic<std::uint64_t> next_block = 0;
  std::mutex mutex;
  std::uint64_t merged = 0;
  std::map<std::uint64_t, ControlledMean> waiting;
};

template <class Game>
int cpu_estimate_main(int argc, char **argv, const std::string &name,
                      const std::string &generator, int default_exact_plies) {
  const std::string usage =
      "Usage:\n  " + name +
      R"( [--startpos | --fen "<fen>"] --depth <n> [options]

Estimates perft from random games on the CPU, with the move generator of
)" + generator +
      R"(.

Options:
  --seconds <n>        Stop starting games after this time, 60 by default
  --games <n>          Stop after this many games, without a time limit unless
                       --seconds is given too
  --exact-plies <n>    Last plies to count exactly, )" +
      std::to_string(default_exact_plies) + R"( by default
  --seed <n>           Selects the random games, 1 by default
  --threads <n>        Threads to use, all by default
  --no-controls        Do not use the known totals of lower depths
  --progress           Print the estimate so far every 5 s
  --help               Print this text
)";
  try {
    int threads = int(std::max(1u, std::thread::hardware_concurrency()));
    ExtraArguments extra;
    extra.numbers["--threads"] = &threads;
    const Options options =
        parse_options(argc, argv, default_exact_plies, extra);
    if (options.help) {
      std::cout << usage;
      return 0;
    }
    CpuEstimator<Game> estimator(options, threads);
    estimator.run();
    estimator.print();
    return 0;
  } catch (const UsageError &error) {
    std::cerr << error.what() << "\n" << usage;
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
  }
  return 1;
}

} // namespace gpu_perft
