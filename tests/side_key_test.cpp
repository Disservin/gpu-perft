// Checks on random games that no legal move changes a side key in a way that
// pruning does not expect. Such a move would lose positions.
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "chess.hpp"
#include "parts.hpp"

using namespace gpu_perft;

int main(int argc, char **argv) {
  const int games = argc > 1 ? std::atoi(argv[1]) : 1000;
  std::mt19937 random(1);
  std::mt19937_64 random64(1);
  const char *fens[] = {
      kStartPosFen,
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
      "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
  };
  long checked = 0;
  for (int game = 0; game < games; ++game) {
    Board board;
    std::string error;
    if (!parse_fen(fens[game % 4], board, error))
      return 2;
    for (int ply = 0; ply < 120; ++ply) {
      Position p = Position::pack(board, 0);
      if (board.side_to_move == Black)
        p = p.reverse();
      const Board view = p.unpack();
      Move moves[kMaxMoves];
      const int n = generate_legal_moves(view, moves);
      if (!n)
        break;
      const SideKey mover = side_key(p, false), other = side_key(p, true);
      for (int i = 0; i < n; ++i, ++checked) {
        const Position child = p.child(moves[i]);
        // Parts know only some bits of the key.
        const SideKey all = (SideKey(1) << kSideKeyBits) - 1;
        const SideKey mask = i % 4 ? random64() & random64() & all : all;
        const auto is = [mask](SideKey wanted) {
          return
              [mask, wanted](SideKey key) { return !((key ^ wanted) & mask); };
        };
        const auto moved = is(side_key(child, true));
        const auto replied = is(side_key(child, false));
        const SideKey known = other & mask;
        if (!any_key_after_move(p, mask, moved) ||
            !any_key_after_move(mover, mask, moved) ||
            !any_key_after_reply(other, attacked_key(p) & mask, replied) ||
            !any_key_after_reply(known, known, replied)) {
          std::cerr << "unexpected key after " << move_to_uci(moves[i])
                    << " in game " << game << " ply " << ply << "\n";
          return 1;
        }
      }
      board = p.child(moves[random() % n]).unpack();
    }
  }

  // Every key belongs to exactly one part.
  Board start;
  std::string error;
  parse_fen(kStartPosFen, start, error);
  const auto parts = plan_parts(start, 13);
  for (int i = 0; i < 20000; ++i) {
    const SideKey key = random64() & ((SideKey(1) << kSideKeyBits) - 1);
    int owners = 0;
    for (const KeyCube &part : parts)
      owners += part.contains(key);
    if (owners != 1) {
      std::cerr << "key " << key << " has " << owners << " parts\n";
      return 1;
    }
  }
  // Indices are unique and can be turned back into keys.
  for (int i = 0; i < 100; ++i) {
    SideKey mask = 0;
    for (int bits = 0; bits < 12; ++bits)
      mask |= SideKey(1) << random() % kSideKeyBits;
    std::vector<unsigned> table(KeyIndex::size);
    KeyIndex::fill(mask, table.data());
    for (unsigned index = 0; index >> __builtin_popcountll(mask) == 0;
         ++index) {
      const SideKey key = KeyIndex::key(mask, index);
      if (key & ~mask ||
          KeyIndex::get(table.data(), key | (random64() & ~mask)) != index) {
        std::cerr << "wrong index\n";
        return 1;
      }
    }
  }
  std::cout << checked << " moves, " << parts.size() << " parts\n";
}
