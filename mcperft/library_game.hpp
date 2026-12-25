#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

// Makes sliding attacks faster on CPUs that support it.
#if defined(__BMI2__) && !defined(CHESS_USE_PEXT)
#define CHESS_USE_PEXT
#endif
// Not to be confused with src/chess.hpp.
#include "../perft/chess.hpp"

namespace gpu_perft {

// Plays and counts with https://github.com/Disservin/chess-library, which
// shares no code with gpu-perft.
class LibraryGame {
public:
  explicit LibraryGame(const std::string &fen) {
    if (!root.setFen(fen))
      throw std::invalid_argument("The chess library rejects the FEN");
    restart();
  }

  void restart() { board = root; }

  // Returns the number of legal moves, one of which play() makes.
  int generate() {
    chess::movegen::legalmoves(moves, board);
    return moves.size();
  }
  void play(int index) { board.makeMove(moves[index]); }

  // Adds the paths of every length from 1 to `depth` to nodes[length].
  void count(int depth, std::uint64_t *nodes) {
    if (depth > 0)
      count_here(depth, nodes + 1);
  }

private:
  void count_here(int depth, std::uint64_t *nodes) {
    chess::Movelist list;
    chess::movegen::legalmoves(list, board);
    nodes[0] += list.size();
    if (depth == 1)
      return;
    for (const chess::Move move : list) {
      board.makeMove(move);
      count_here(depth - 1, nodes + 1);
      board.unmakeMove(move);
    }
  }

  chess::Board root, board;
  chess::Movelist moves;
};

} // namespace gpu_perft
