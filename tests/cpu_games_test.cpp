// Checks the counts of both CPU estimators against each other on random games,
// and against known totals.
#include "library_game.hpp"
#include "native_game.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace gpu_perft;

template <class Game>
static std::vector<std::uint64_t> count(Game &game, int depth) {
  std::vector<std::uint64_t> nodes(depth + 1);
  game.count(depth, nodes.data());
  return nodes;
}

int main(int argc, char **argv) {
  const int games = argc > 1 ? std::atoi(argv[1]) : 20;
  struct Case {
    const char *fen;
    std::vector<std::uint64_t> nodes; // from depth 1
  };
  const Case cases[] = {
      {kStartPosFen, {20, 400, 8902, 197281, 4865609}},
      {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
       {48, 2039, 97862, 4085603}},
      {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
       {14, 191, 2812, 43238, 674624}},
      {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
       {6, 264, 9467, 422333}},
      {"n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", {24, 496, 9483, 182838}},
  };
  std::mt19937_64 random(7);
  unsigned long long positions = 0;
  for (const Case &test : cases) {
    NativeGame native(test.fen);
    LibraryGame library(test.fen);
    const int depth = int(test.nodes.size());
    const auto a = count(native, depth), b = count(library, depth);
    for (int i = 0; i < depth; ++i)
      if (a[i + 1] != test.nodes[i] || b[i + 1] != test.nodes[i]) {
        std::printf("depth %d is %llu and %llu, expected %llu, %s\n", i + 1,
                    (unsigned long long)a[i + 1], (unsigned long long)b[i + 1],
                    (unsigned long long)test.nodes[i], test.fen);
        return 1;
      }

    chess::Board start;
    start.setFen(test.fen);
    for (int game = 0; game < games; ++game) {
      chess::Board board = start;
      for (int ply = 0; ply < 100; ++ply) {
        const std::string fen = board.getFen();
        native = NativeGame(fen);
        library = LibraryGame(fen);
        ++positions;
        if (count(native, 3) != count(library, 3)) {
          std::printf("different counts, %s\n", fen.c_str());
          return 1;
        }
        chess::Movelist moves;
        chess::movegen::legalmoves(moves, board);
        if (moves.empty())
          break;
        board.makeMove(moves[int(random() % moves.size())]);
      }
    }
  }
  std::printf("ok: %llu positions\n", positions);
}
