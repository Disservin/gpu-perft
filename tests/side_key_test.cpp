// Checks on random games that pruning never drops a position that leads to a
// part. That would lose paths.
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
  // Every key belongs to exactly one part.
  Board start;
  std::string error;
  parse_fen(kStartPosFen, start, error);
  const auto parts = plan_parts(start, 13);
  for (const auto &plan : {parts, plan_parts(start, 13, false)})
    for (int i = 0; i < 20000; ++i) {
      const SideKey key = random64();
      int owners = 0;
      for (const KeyCube &part : plan)
        owners += part.contains(key);
      if (owners != 1) {
        std::cerr << "key " << key << " has " << owners << " parts\n";
        return 1;
      }
    }
  // Finished parts of depth 16 are only valid for this plan.
  if (plan_fingerprint(plan_parts(start, 16, false)) !=
      8553001227202522383ULL) {
    std::cerr << "the plan of depth 16 has changed\n";
    return 1;
  }
  // Indices are unique and can be turned back into pawns.
  for (int i = 0; i < 100; ++i) {
    const SideKey mask = random64() & random64() & kKeyPawns;
    std::vector<unsigned> table(PawnIndex::size);
    PawnIndex::fill(mask, table.data());
    for (unsigned index = 0; index >> __builtin_popcountll(mask) == 0;
         ++index) {
      const SideKey key = PawnIndex::key(mask, index);
      if (key & ~mask ||
          PawnIndex::get(table.data(), key | (random64() & ~mask)) != index) {
        std::cerr << "wrong index\n";
        return 1;
      }
    }
  }
  // Every position of a game can still reach the later ones.
  long pairs = 0, dropped = 0;
  for (int game = 0; game < games; ++game) {
    Board board;
    if (!parse_fen(fens[game % 4], board, error))
      return 2;
    std::vector<Position> line;
    std::vector<Move> played;
    for (int ply = 0; ply < 60; ++ply) {
      Position p = Position::pack(board, 0);
      if (board.side_to_move == Black)
        p = p.reverse();
      line.push_back(p);
      Move moves[kMaxMoves];
      const int n = generate_legal_moves(p.unpack(), moves);
      if (!n)
        break;
      played.push_back(moves[random() % n]);
      board = p.child(played.back()).unpack();
    }
    const int last = int(random() % line.size());
    // Up to 2^12 sets of pawns keep this fast.
    SideKey mask = random64();
    while (popcount(mask & kKeyPawns) > 12)
      mask &= ~(SideKey(1) << (24 + random() % 24));
    const SideKey value = side_key(line[last], true) & mask;
    std::vector<unsigned> index(PawnIndex::size);
    PawnIndex::fill(mask, index.data());
    std::vector<PawnCosts> costs(1u << popcount(mask & kKeyPawns), kNoWay);
    costs[PawnIndex::get(index.data(), value)] = 0;
    for (int i = 0; i < kMaxPawnMoves + kMaxCaptures; ++i) {
      auto next = costs;
      for (unsigned j = 0; j < costs.size(); ++j)
        next[j] = improve_pawn_costs(
            PawnIndex::key(mask, j), mask, [&](SideKey pawns) {
              return costs[PawnIndex::get(index.data(), pawns)];
            });
      costs = next;
    }
    const KeyTarget target{mask, value, costs.data(), index.data(),
                           game / 4 % 2 == 0};
    for (int plies = 0; plies <= kMaxPawnMoves + kMaxCaptures; ++plies) {
      if (plies <= last) {
        ++pairs;
        if (!target.useful(line[last - plies], plies)) {
          std::cerr << "lost a position " << plies << " plies earlier in game "
                    << game << "\n";
          return 1;
        }
      }
      // Moves of the key's side are also checked before they are made.
      if (plies % 2 == 0 && plies < last) {
        const Position &parent = line[last - plies - 1];
        if (!target.may_be_useful(parent, side_key(parent, false),
                                  played[last - plies - 1], plies)) {
          std::cerr << "lost a move " << plies + 1 << " plies earlier in game "
                    << game << "\n";
          return 1;
        }
      }
      // Useful pruning drops most other keys.
      dropped += !target.useful(line[random() % line.size()], plies);
    }
  }
  // Other positions of the game rarely fit, most of all with few plies left.
  if (dropped < 4 * games) {
    std::cerr << "pruning keeps nearly everything\n";
    return 1;
  }
  std::cout << parts.size() << " parts, " << pairs << " earlier positions, "
            << dropped << " others dropped\n";
}
