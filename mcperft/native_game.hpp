#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

#include "chess.hpp"
#include "chess_bulk.hpp"

namespace gpu_perft {

// Plays and counts with the move generator of gpu-perft. The last two plies
// are counted together, as on the GPU.
class NativeGame {
public:
  explicit NativeGame(const std::string &fen) {
    Board board;
    std::string error;
    if (!parse_fen(fen, board, error))
      throw std::invalid_argument("FEN parse error: " + error);
    root = Position::pack(board, 1);
    if (board.side_to_move == Black)
      root = root.reverse();
    restart();
  }

  void restart() { position = root; }

  // Returns the number of legal moves, one of which play() makes.
  int generate() { return list_moves(position, moves); }
  void play(int index) { position = position.child(moves[index]); }

  // Adds the paths of every length from 1 to `depth` to nodes[length].
  void count(int depth, std::uint64_t *nodes) const {
    if (depth > 0)
      count(position, depth, nodes + 1);
  }

private:
  // Boards always have White to move.
  static int list_moves(const Position &p, Move *moves) {
    int count = 0;
    for_each_legal_move<White>(p.unpack(),
                               [&](Move move) { moves[count++] = move; });
    return count;
  }

  static void count(const Position &p, int depth, std::uint64_t *nodes) {
    if (depth <= 2) {
      nodes[0] += count_replies(p.reverse());
      if (depth == 2)
        nodes[1] += count_two_plies(p);
      return;
    }
    Move moves[kMaxMoves];
    const int count_here = list_moves(p, moves);
    nodes[0] += count_here;
    for (int i = 0; i < count_here; ++i)
      count(p.child(moves[i]), depth - 1, nodes + 1);
  }

  static int count_two_plies(const Position &p) {
    int irregular = 0;
    const int regular = count_regular(p, [&](Move move, bool king) {
      const Position next = p.advance(move);
      irregular += king ? count_king_moves(next) : count_replies(next);
    });
    return regular + irregular;
  }

  Position root, position;
  Move moves[kMaxMoves];
};

} // namespace gpu_perft
