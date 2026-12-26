// Checks that castling rights are only dropped if nobody can use them any more:
// perft must not change. The men stand mostly between kings and rooks.
#include "chess.hpp"
#include "chess_position.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

using namespace gpu_perft;

static std::uint64_t perft(const Board &board, int plies) {
  if (plies == 1)
    return count_legal_moves(board);
  Move moves[kMaxMoves];
  const int n = generate_legal_moves(board, moves);
  std::uint64_t nodes = 0;
  for (int i = 0; i < n; ++i)
    nodes += perft(make_move(board, moves[i]), plies - 1);
  return nodes;
}

int main(int argc, char **argv) {
  const int wanted = argc > 1 ? std::atoi(argv[1]) : 400;
  std::mt19937 random(argc > 2 ? std::atoi(argv[2]) : 1);
  int dropped[5]{}, kept[5]{};
  for (int tested = 0; tested < wanted;) {
    std::string squares(64, '.');
    squares[0] = squares[7] = 'R';
    squares[4] = 'K';
    squares[56] = squares[63] = 'r';
    squares[60] = 'k';
    const auto place = [&](int square) {
      if (squares[square] == '.')
        squares[square] = "NBRQnbrq"[random() % 8];
    };
    for (const int file : {1, 2, 3, 5, 6})
      for (const int rank : {0, 7})
        if (random() % 5 < 2)
          place(rank * 8 + file);
    for (int i = random() % 4; i > 0; --i)
      place(8 + random() % 48);
    for (int i = random() % 6; i > 0; --i) {
      const int square = 8 + random() % 48;
      if (squares[square] == '.')
        squares[square] = random() % 2 ? 'P' : 'p';
    }
    std::string fen;
    for (int rank = 7; rank >= 0; --rank) {
      for (int file = 0; file < 8; ++file)
        fen += squares[rank * 8 + file] == '.' ? '1' : squares[rank * 8 + file];
      if (rank)
        fen += '/';
    }
    fen += random() % 2 ? " w KQkq - 0 1" : " b KQkq - 0 1";
    Board board;
    std::string error;
    if (!parse_fen(fen, board, error))
      continue; // such as a king that could be taken
    ++tested;
    Position p = Position::pack(board, 1);
    if (board.side_to_move == Black)
      p = p.reverse();
    for (int plies = 1; plies <= 4; ++plies) {
      const Position q = p.without_idle_rights(plies);
      if (q.rights() == p.rights()) {
        ++kept[plies];
        continue;
      }
      ++dropped[plies];
      const std::uint64_t expected = perft(p.unpack(), plies);
      const std::uint64_t actual = perft(q.unpack(), plies);
      if (expected != actual) {
        std::printf("perft %d is %llu instead of %llu without idle rights, %s\n",
                    plies, (unsigned long long)actual,
                    (unsigned long long)expected, fen.c_str());
        return 1;
      }
    }
  }
  for (int plies = 1; plies <= 4; ++plies)
    std::printf("%d plies: %d positions lost rights, %d did not\n", plies,
                dropped[plies], kept[plies]);
  return dropped[3] && dropped[4] ? 0 : 1;
}
