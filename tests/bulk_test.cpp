// Compares the leaf counters against ordinary move generation on random games,
// and checks that boards survive packing.
#include "chess.hpp"
#include "chess_bulk.hpp"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace gpu_perft;

static std::string board_to_fen(const Board &b) {
  std::string out;
  for (int rank = 7; rank >= 0; --rank) {
    int gap = 0;
    for (int file = 0; file < 8; ++file) {
      const Bitboard square = bit(rank * 8 + file);
      char piece = 0;
      for (int type = 0; type < 6; ++type) {
        if (b.pieces[White][type] & square)
          piece = "PNBRQK"[type];
        if (b.pieces[Black][type] & square)
          piece = "pnbrqk"[type];
      }
      if (!piece) {
        ++gap;
        continue;
      }
      if (gap)
        out += char('0' + gap);
      gap = 0;
      out += piece;
    }
    if (gap)
      out += char('0' + gap);
    if (rank)
      out += '/';
  }
  out += b.side_to_move ? " b " : " w ";
  for (int i = 0; i < 4; ++i)
    if (b.castling_rights >> i & 1)
      out += "KQkq"[i];
  if (!b.castling_rights)
    out += '-';
  out += ' ';
  if (b.ep_square < 0)
    return out + "- 0 1";
  out += char('a' + b.ep_square % 8);
  out += char('1' + b.ep_square / 8);
  return out + " 0 1";
}

int main(int argc, char **argv) {
  const int games = argc > 1 ? std::atoi(argv[1]) : 3000;
  const char *fens[] = {
      kStartPosFen,
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
      "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
      "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
      "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
      "r2q1rk1/8/3Q4/2q2B2/1b1R4/8/6K1/R2r2B1 w - - 0 1",
      "3qk3/2q1q3/1b3b2/8/8/2B3B1/3Q1Q2/3QK3 w - - 0 1",
      "4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",
      "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"};
  std::mt19937_64 rng(7);
  unsigned long long moves_seen = 0, irregular = 0, positions = 0;
  for (const char *fen : fens) {
    unsigned long long local = 0, slow = 0;
    for (int game = 0; game < games; ++game) {
      Board board;
      std::string error;
      if (!parse_fen(fen, board, error))
        return 2;
      for (int ply = 0; ply < 120; ++ply) {
        Move moves[kMaxMoves];
        const int n = generate_legal_moves(board, moves);
        if (!n)
          break;
        Position p = Position::pack(board, 1);
        if (p.state & 1)
          p = p.reverse();
        ++positions;
        const Position copy = PackedBoard::pack(p).unpack(p.root);
        if (!copy.same_board(p) || copy.root != p.root) {
          std::printf("packing changes %s\n", board_to_fen(board).c_str());
          return 1;
        }
        const CompactPosition compact = CompactPosition::pack(p);
        if (!(compact.board() == PackedBoard::pack(p)) ||
            compact.root != p.root) {
          std::printf("compacting changes %s\n", board_to_fen(board).c_str());
          return 1;
        }
        int expected = 0;
        for (int i = 0; i < n; ++i)
          expected += count_legal_moves(make_move(board, moves[i]));
        if (int(count_replies(p.reverse())) != n) {
          std::printf("reply count %u, expected %d, %s\n",
                      count_replies(p.reverse()), n,
                      board_to_fen(board).c_str());
          return 1;
        }
        std::vector<Move> rest;
        int king_moves = 0;
        const int regular = count_regular(p, [&](Move m, bool king) {
          if (king)
            king_moves += count_king_moves(p.advance(m));
          else
            rest.push_back(m);
        });
        int actual = regular + king_moves;
        for (Move m : rest)
          actual += count_replies(p.advance(m));
        if (actual != expected) {
          std::printf("two plies %d, expected %d (%zu irregular of %d), %s\n",
                      actual, expected, rest.size(), n,
                      board_to_fen(board).c_str());
          return 1;
        }
        local += n;
        slow += rest.size();
        board = make_move(board, moves[rng() % n]);
      }
    }
    std::printf("%.1f%% irregular  %s\n", 100.0 * slow / local, fen);
    moves_seen += local;
    irregular += slow;
  }
  std::printf("ok: %llu positions, %llu moves\n", positions, moves_seen);
}
