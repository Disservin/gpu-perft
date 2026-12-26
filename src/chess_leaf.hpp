#pragma once

#include "chess_position.hpp"

namespace gpu_perft {

// Adds two sets to a bit plane and returns the carry. This is two three-input
// logic operations per word, much cheaper than the population count it saves.
GPU_PERFT_HD_INLINE Bitboard full_add(Bitboard &sum, Bitboard a, Bitboard b) {
  const Bitboard carry = (sum & a) | (b & (sum | a));
  sum ^= a ^ b;
  return carry;
}

// Adds eight sets to the lowest three of several bit planes. Returns the carry
// into the fourth.
GPU_PERFT_HD_INLINE Bitboard add_eight(Bitboard &ones, Bitboard &twos,
                                       Bitboard &fours, const EightWays &x) {
  const Bitboard two_a = full_add(ones, x.e, x.w);
  const Bitboard two_b = full_add(ones, x.n, x.s);
  const Bitboard four_a = full_add(twos, two_a, two_b);
  const Bitboard two_c = full_add(ones, x.ne, x.sw);
  const Bitboard two_d = full_add(ones, x.nw, x.se);
  const Bitboard four_b = full_add(twos, two_c, two_d);
  return full_add(fours, four_a, four_b);
}

// Counts the bits of many sets.
struct BitCounter {
  Bitboard ones = 0, twos = 0, fours = 0;
  int rest = 0;

  GPU_PERFT_HD_INLINE void two(Bitboard a, Bitboard b) {
    rest += 2 * popcount(full_add(ones, a, b));
  }
  GPU_PERFT_HD_INLINE void eight(const EightWays &sets) {
    rest += 8 * popcount(add_eight(ones, twos, fours, sets));
  }
  GPU_PERFT_HD_INLINE int total() const {
    return popcount(ones) + 2 * popcount(twos) + 4 * popcount(fours) + rest;
  }
};

// Three moves more for every pawn move of Black that promotes.
GPU_PERFT_HD_INLINE int extra_promotions(Bitboard push, Bitboard left,
                                         Bitboard right) {
  return 3 * popcount(Bitboard((unsigned(push) & 255) |
                               ((unsigned(left) & 255) << 8) |
                               ((unsigned(right) & 255) << 16)));
}

// Castling moves of Black if the king is not in check.
GPU_PERFT_HD_INLINE int count_castling(unsigned rights, Bitboard all,
                                       Bitboard danger) {
  const Bitboard blocked = all | danger;
  return ((rights & CastleBlackKing) &&
          !(blocked & (bit(SQ_F8) | bit(SQ_G8)))) +
         ((rights & CastleBlackQueen) &&
          !(blocked & (bit(SQ_C8) | bit(SQ_D8))) && !(all & bit(SQ_B8)));
}

// Counts only the legal moves of the king of Black, which is not in check.
GPU_PERFT_HD_INLINE int count_king_moves(const Position &p) {
  const PieceSets sets(p);
  const Bitboard them = p.white, us = sets.all & ~them;
  const Bitboard orth = sets.straights & them, diag = sets.diagonals & them;
  const Rays rays(~sets.all);
  const Bitboard danger = rays.attacks({orth, orth, diag, diag}).any() |
                          knight_attacks(sets.knights & them) |
                          king_attacks(sets.kings & them) |
                          pawn_attacks(White, sets.pawns & them);
  return popcount(king_attacks(sets.kings & us) & ~(danger | us)) +
         count_castling(p.rights(), sets.all, danger);
}

// Counts the legal moves of Black after Position::advance. White has just
// moved. Callers therefore skip mirroring the board for every child. Apart
// from en passant and slider checks the code is free of branches.
GPU_PERFT_HD_INLINE int count_replies(const Position &p) {
  const PieceSets sets(p);
  const Bitboard all = sets.all, them = p.white, us = all & ~them;
  const Bitboard empty = ~all, king = sets.kings & us;
  const Bitboard orth = sets.straights & them, diag = sets.diagonals & them;
  const int king_square = first_square(king);

  const Rays rays(empty);
  const EightWays attacks = rays.attacks({orth, orth, diag, diag});
  const Bitboard danger = attacks.any() | behind_king(attacks, king) |
                          knight_attacks(sets.knights & them) |
                          king_attacks(sets.kings & them) |
                          pawn_attacks(White, sets.pawns & them);
  const Bitboard steps = king_attacks(king) & ~(danger | us);

  const Axes lines = line_attacks(king_square, all);
  const Axes pins = lines & attacks.axes();
  const auto [checkers, targets] =
      find_checks(king, lines, orth, diag,
                  (knight_attacks_from(king_square) & sets.knights & them) |
                      (pawn_attacks(Black, king) & sets.pawns & them),
                  us);

  const Bitboard pawns = sets.pawns & us;
  const Bitboard pushes = ((pawns & ~(pins.rank | pins.diag())) >> 8) & empty;
  const Bitboard single = pushes & targets;
  const Bitboard twice = ((pushes & kRank6) >> 8) & empty & targets;
  const Bitboard takes = them & targets;
  const Bitboard right =
      south_east_one(pawns & ~(pins.orth() | pins.up)) & takes;
  const Bitboard left =
      south_west_one(pawns & ~(pins.orth() | pins.down)) & takes;

  BitCounter sum;
  const Axes sliders =
      unpinned_sliders(sets.straights & us, sets.diagonals & us, pins);
  sum.eight(rays.attacks(sliders) & targets);
  sum.eight(knight_jumps(sets.knights & us & ~pins.any()) & targets);
  // Single and double pushes land on different ranks.
  sum.two(single | twice, left);
  sum.two(right, steps);
  int count = sum.total() + extra_promotions(single, left, right);
  if (!checkers)
    count += count_castling(p.rights(), all, danger);

  if (p.ep_square() != kNoSquare) {
    const Bitboard to = bit(p.ep_square()), taken = to << 8;
    Bitboard sources = pawn_attacks(White, to) & pawns;
    while (sources) {
      const Bitboard from = sources & -sources;
      const Bitboard after = (all & ~(from | taken)) | to;
      count += ((to | taken) & targets) &&
               en_passant_is_safe(king_square, after, orth, diag);
      sources ^= from;
    }
  }
  return count;
}

} // namespace gpu_perft
