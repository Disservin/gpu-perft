#include "chess.hpp"

#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using Nodes = std::uint64_t;

struct Options {
  std::string fen = std::string(chess::constants::STARTPOS);
  int depth = -1;
  std::optional<std::string> move;
  bool chess960 = false;
  bool xfen = false;
  bool split = true;
  std::optional<Nodes> expected;
};

[[noreturn]] void usage(const char *program, int exit_code) {
  std::ostream &out = exit_code == 0 ? std::cout : std::cerr;

  out << "Usage:\n"
      << "  " << program << " --depth N [options]\n\n"
      << "Options:\n"
      << "  -d, --depth N       Perft depth. Depth 0 returns one node.\n"
      << "  -f, --fen FEN       Position in FEN. Quote the full FEN.\n"
      << "  -m, --move UCI      Apply one UCI move and print the resulting FEN.\n"
      << "      --chess960      Parse FEN using Chess960 rules.\n"
      << "      --xfen          Parse the position as xFEN and enable "
         "Chess960.\n"
      << "      --expected N    Exit with failure if the total is not N.\n"
      << "      --no-split      Print only the total, not each root move.\n"
      << "  -h, --help          Show this help.\n\n"
      << "Examples:\n"
      << "  " << program << " --depth 5\n"
      << "  " << program
      << " --depth 4 --fen \"r3k2r/p1ppqpb1/bn2pnp1/3PN3/"
         "1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1\"\n"
      << "  " << program
      << " --fen \"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\""
         " --move e7e5\n"
      << "  " << program << " --depth 5 --expected 4865609\n";

  std::exit(exit_code);
}

template <typename T>
T parse_integer(std::string_view text, std::string_view option) {
  T value{};
  const char *begin = text.data();
  const char *end = begin + text.size();
  const auto [ptr, error] = std::from_chars(begin, end, value);

  if (error != std::errc{} || ptr != end) {
    throw std::runtime_error("invalid value for " + std::string(option) + ": " +
                             std::string(text));
  }

  return value;
}

std::string_view require_value(int &index, int argc, char **argv) {
  if (index + 1 >= argc) {
    throw std::runtime_error(std::string("missing value after ") + argv[index]);
  }
  return argv[++index];
}

Options parse_options(int argc, char **argv) {
  Options options;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];

    if (arg == "-h" || arg == "--help") {
      usage(argv[0], 0);
    } else if (arg == "-d" || arg == "--depth") {
      options.depth = parse_integer<int>(require_value(i, argc, argv), arg);
    } else if (arg == "-f" || arg == "--fen") {
      options.fen = require_value(i, argc, argv);
    } else if (arg == "--chess960") {
      options.chess960 = true;
    } else if (arg == "--xfen") {
      options.xfen = true;
      options.chess960 = true;
    } else if (arg == "-m" || arg == "--move") {
      options.move = std::string(require_value(i, argc, argv));
    } else if (arg == "--expected") {
      options.expected =
          parse_integer<Nodes>(require_value(i, argc, argv), arg);
    } else if (arg == "--no-split") {
      options.split = false;
    } else if (!arg.empty() && arg.front() != '-' && !options.move) {
      options.move = std::string(arg);
    } else {
      throw std::runtime_error("unknown argument: " + std::string(arg));
    }
  }

  if (!options.move && options.depth < 0) {
    throw std::runtime_error("--depth is required and must be at least 0");
  }

  return options;
}

Nodes perft(chess::Board &board, int depth) {
  if (depth == 0) {
    return 1;
  }

  chess::Movelist moves;
  chess::movegen::legalmoves(moves, board);

  // This shortcut avoids making and unmaking every leaf move.
  if (depth == 1) {
    return static_cast<Nodes>(moves.size());
  }

  Nodes nodes = 0;

  for (const chess::Move move : moves) {
    board.makeMove(move);
    nodes += perft(board, depth - 1);
    board.unmakeMove(move);
  }

  return nodes;
}

Nodes split_perft(chess::Board &board, int depth, bool print_split) {
  if (depth == 0) {
    return 1;
  }

  chess::Movelist moves;
  chess::movegen::legalmoves(moves, board);

  Nodes total = 0;

  for (const chess::Move move : moves) {
    board.makeMove(move);
    const Nodes nodes = perft(board, depth - 1);
    board.unmakeMove(move);

    total += nodes;

    if (print_split) {
      std::cout << chess::uci::moveToUci(move, board.chess960()) << ": "
                << nodes << '\n';
    }
  }

  return total;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options options = parse_options(argc, argv);

    chess::Board board;
    bool valid = false;

    if (options.xfen) {
      valid = board.setXfen(options.fen);
    } else {
      board.set960(options.chess960);
      valid = board.setFen(options.fen);
    }

    if (!valid) {
      std::cerr << "error: invalid " << (options.xfen ? "xFEN" : "FEN") << ": "
                << options.fen << '\n';
      return 2;
    }

    if (options.move) {
      const chess::Move move = chess::uci::uciToMove(board, *options.move);

      if (move == chess::Move::NO_MOVE || !board.isLegal(move)) {
        std::cerr << "error: invalid or illegal move: " << *options.move << '\n';
        return 2;
      }

      board.makeMove(move);
      std::cout << (options.xfen ? board.getXfen() : board.getFen()) << '\n';
      return 0;
    }

    const auto start = std::chrono::steady_clock::now();
    const Nodes nodes = split_perft(board, options.depth, options.split);
    const auto stop = std::chrono::steady_clock::now();

    const std::chrono::duration<double> elapsed = stop - start;
    const double seconds = elapsed.count();
    const double nps = seconds > 0.0 ? static_cast<double>(nodes) / seconds
                                     : std::numeric_limits<double>::infinity();

    if (options.split && options.depth > 0) {
      std::cout << '\n';
    }

    std::cout << "Nodes: " << nodes << '\n'
              << "Time:  " << std::fixed << std::setprecision(6) << seconds
              << " s\n"
              << "NPS:   " << std::fixed << std::setprecision(0) << nps << '\n';

    if (options.expected) {
      if (nodes != *options.expected) {
        std::cerr << "FAIL: expected " << *options.expected << ", got " << nodes
                  << '\n';
        return 1;
      }
      std::cout << "PASS: total matches --expected\n";
    }

    return 0;
  } catch (const std::exception &error) {
    std::cerr << "error: " << error.what() << '\n';
    std::cerr << "Try --help for usage.\n";
    return 2;
  }
}
