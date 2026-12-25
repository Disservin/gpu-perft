// Estimates perft from random games instead of counting every path.
//
// A game plays random legal moves. The product of the numbers of legal moves
// on its way is its weight, and the last plies are counted exactly. Weight
// times count is correct on average as long as every legal move is equally
// likely. Equal positions are never merged and nothing is divided into parts,
// so the estimate checks those steps of a complete search.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "chess.hpp"
#include "chess_movegen.hpp"
#include "cli.hpp"
#include "controlled_mean.hpp"
#include "perft.hpp"

namespace {

using namespace gpu_perft;
using Clock = std::chrono::steady_clock;

constexpr const char *kUsage =
    R"(Usage:
  mcperft [--startpos | --fen "<fen>"] --depth <n> [options]

Estimates perft from random games.

Options:
  --seconds <n>        Stop after the batch that reaches this time, 60 by default
  --games <n>          Stop after this many games, without a time limit unless
                       --seconds is given too
  --exact-plies <n>    Last plies to count exactly, 4 by default
  --seed <n>           Selects the random games, 1 by default
  --batch <n>          Games to play at once, 1048576 by default
  --no-controls        Do not use the known totals of lower depths
  --cpu                Count on the CPU only
  --gpus all|<id,...>  Devices to use, 0 by default
  --progress           Print the estimate so far every 5 s
  --help               Print this text
)";

constexpr int kDefaultSeconds = 60;
constexpr int kDefaultExactPlies = 4;
constexpr auto kProgressInterval = std::chrono::seconds(5);
// Each block has its own random numbers, so that the games do not depend on
// the number of threads.
constexpr std::size_t kBlockSize = 1024;

struct Options {
  std::string fen = kStartPosFen;
  int depth = -1;
  int exact_plies = 0; // 0 selects the default
  int seconds = 0;     // 0 for no limit
  int games = 0;       // 0 for no limit
  int seed = 1;
  int batch = 1 << 20;
  bool controls = true;
  bool use_gpu = true;
  bool progress = false;
  bool help = false;
  std::string gpus;
};

Options parse_options(int argc, char **argv) {
  Options options;
  const std::map<std::string, std::function<void()>> flags = {
      {"--startpos", [&] { options.fen = kStartPosFen; }},
      {"--no-controls", [&] { options.controls = false; }},
      {"--cpu", [&] { options.use_gpu = false; }},
      {"--progress", [&] { options.progress = true; }},
      {"--help", [&] { options.help = true; }},
      {"-h", [&] { options.help = true; }},
  };
  const std::map<std::string, std::string *> strings = {
      {"--fen", &options.fen},
      {"--gpus", &options.gpus},
  };
  const std::map<std::string, int *> numbers = {
      {"--depth", &options.depth},     {"--exact-plies", &options.exact_plies},
      {"--seconds", &options.seconds}, {"--games", &options.games},
      {"--seed", &options.seed},       {"--batch", &options.batch},
  };

  for (int i = 1; i < argc && !options.help; ++i) {
    const std::string arg = argv[i];
    const bool has_value = i + 1 < argc;
    if (const auto flag = flags.find(arg); flag != flags.end())
      flag->second();
    else if (const auto text = strings.find(arg);
             text != strings.end() && has_value)
      *text->second = argv[++i];
    else if (const auto number = numbers.find(arg);
             number != numbers.end() && has_value) {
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
    options.exact_plies = std::min(kDefaultExactPlies, options.depth - 1);
  if (options.exact_plies >= options.depth)
    throw UsageError("--exact-plies has to be lower than --depth");
  if (!options.use_gpu && !options.gpus.empty())
    throw UsageError("--gpus cannot be combined with --cpu");
  if (!options.seconds && !options.games)
    options.seconds = kDefaultSeconds;
  return options;
}

// Calls work(begin, end) for blocks of up to block_size items on all cores.
template <typename Work>
void parallel_blocks(std::size_t items, std::size_t block_size,
                     const Work &work) {
  std::atomic<std::size_t> next = 0;
  std::vector<std::jthread> threads;
  for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency());
       ++i)
    threads.emplace_back([&] {
      for (std::size_t begin; (begin = next.fetch_add(block_size)) < items;)
        work(begin, std::min(begin + block_size, items));
    });
}

struct Game {
  Board board;
  double weight = 1; // 0 if the game ended early
};

Game play_random_game(const Board &root, int plies, std::mt19937_64 &random) {
  Game game{root};
  for (int ply = 0; ply < plies; ++ply) {
    Move moves[kMaxMoves];
    const int count = generate_legal_moves(game.board, moves);
    if (count == 0) {
      game.weight = 0;
      break;
    }
    // Unlike `random() % count`, this makes all moves equally likely.
    std::uniform_int_distribution<int> choice(0, count - 1);
    game.board = make_move(game.board, moves[choice(random)]);
    game.weight *= count;
  }
  return game;
}

// Returns only the games that did not end early.
std::vector<Game> play_batch(const Board &root, int plies, std::size_t games,
                             int seed, std::uint64_t batch) {
  std::vector<Game> played(games);
  parallel_blocks(games, kBlockSize, [&](std::size_t begin, std::size_t end) {
    std::seed_seq seeds{std::uint32_t(seed), std::uint32_t(batch),
                        std::uint32_t(batch >> 32),
                        std::uint32_t(begin / kBlockSize)};
    std::mt19937_64 random(seeds);
    for (std::size_t i = begin; i < end; ++i)
      played[i] = play_random_game(root, plies, random);
  });
  std::erase_if(played, [](const Game &game) { return game.weight == 0; });
  return played;
}

std::vector<NodeCount> count_boards(const std::vector<Board> &boards, int depth,
                                    bool use_gpu, const GpuConfig &gpu) {
  if (boards.empty())
    return {};
  if (use_gpu)
    return gpu_perft_split(boards, depth, gpu);
  std::vector<NodeCount> counts(boards.size());
  parallel_blocks(boards.size(), 64, [&](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i)
      counts[i] = perft_cpu(boards[i], depth);
  });
  return counts;
}

// Samples the requested depth together with lower depths whose totals are
// known. Those are the controls.
class Sampler {
public:
  Sampler(const Board &root, const Options &options, const GpuConfig &gpu)
      : root(root), options(options), gpu(gpu),
        random_plies(options.depth - options.exact_plies),
        exact_depths(find_exact_depths(options)),
        mean(find_control_means(options, exact_depths)) {}

  void run_batch(std::size_t games) {
    const std::vector<Game> played =
        play_batch(root, random_plies, games, options.seed, batches++);
    std::vector<Board> boards;
    boards.reserve(played.size());
    for (const Game &game : played)
      boards.push_back(game.board);

    const std::size_t columns = exact_depths.size();
    // Games that ended early have no paths of any of these depths.
    std::vector<double> samples(games * columns);
    for (std::size_t column = 0; column < columns; ++column) {
      const int depth = exact_depths[column];
      std::vector<NodeCount> counts;
      if (depth > 0)
        counts = count_boards(boards, depth, options.use_gpu, gpu);
      for (std::size_t i = 0; i < played.size(); ++i)
        samples[i * columns + column] =
            played[i].weight * (depth > 0 ? double(counts[i]) : 1.0);
    }
    for (std::size_t i = 0; i < games; ++i)
      mean.add({&samples[i * columns], columns});
  }

  std::size_t games() const { return mean.samples(); }
  std::size_t controls() const { return exact_depths.size() - 1; }
  Estimate estimate() const { return mean.estimate(); }

private:
  // Depths to count after the random moves. The last one is the requested.
  static std::vector<int> find_exact_depths(const Options &options) {
    std::vector<int> depths;
    const int random_plies = options.depth - options.exact_plies;
    for (int exact = 0; options.controls && exact < options.exact_plies;
         ++exact)
      if (known_nodes(options.fen, random_plies + exact) > 0)
        depths.push_back(exact);
    depths.push_back(options.exact_plies);
    return depths;
  }

  static std::vector<double>
  find_control_means(const Options &options, const std::vector<int> &depths) {
    std::vector<double> means;
    for (std::size_t i = 0; i + 1 < depths.size(); ++i)
      means.push_back(known_nodes(
          options.fen, options.depth - options.exact_plies + depths[i]));
    return means;
  }

  Board root;
  Options options;
  GpuConfig gpu;
  int random_plies;
  std::vector<int> exact_depths;
  ControlledMean mean;
  std::uint64_t batches = 0;
};

std::string percent(double fraction) {
  std::ostringstream out;
  out << std::setprecision(2) << 100 * fraction << "%";
  return out.str();
}

std::string format_estimate(const Estimate &estimate) {
  std::ostringstream out;
  out << std::scientific << std::setprecision(7) << estimate.mean << " +- "
      << std::setprecision(1) << estimate.standard_error << " ("
      << percent(estimate.standard_error / estimate.mean) << ")";
  return out.str();
}

void print_result(const Sampler &sampler, const Options &options,
                  double seconds) {
  const Estimate estimate = sampler.estimate();
  std::cout << "games: " << sampler.games() << "\n"
            << "controls: " << sampler.controls() << "\n"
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

void run(int argc, char **argv) {
  const Options options = parse_options(argc, argv);
  if (options.help) {
    std::cout << kUsage;
    return;
  }
  Board root;
  std::string error;
  if (!parse_fen(options.fen, root, error))
    throw std::invalid_argument("FEN parse error: " + error);
  GpuConfig gpu;
  gpu.cache = false;
  gpu.leaf_tables = LeafTables::Off;
  if (options.use_gpu)
    prepare_devices(options.gpus, gpu);

  Sampler sampler(root, options, gpu);
  const std::size_t limit = options.games
                                ? std::size_t(options.games)
                                : std::numeric_limits<std::size_t>::max();
  if (std::min(limit, std::size_t(options.batch)) < sampler.controls() + 2)
    throw std::invalid_argument("Too few games for an estimate");

  const auto start = Clock::now();
  auto next_report = start + kProgressInterval;
  const auto elapsed = [&] {
    return std::chrono::duration<double>(Clock::now() - start).count();
  };
  do {
    sampler.run_batch(
        std::min(limit - sampler.games(), std::size_t(options.batch)));
    if (options.progress && Clock::now() >= next_report) {
      std::cerr << sampler.games() << " games | "
                << format_estimate(sampler.estimate()) << " | "
                << std::lround(elapsed()) << " s\n";
      next_report = Clock::now() + kProgressInterval;
    }
  } while (sampler.games() < limit &&
           (!options.seconds || elapsed() < options.seconds));
  print_result(sampler, options, elapsed());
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
