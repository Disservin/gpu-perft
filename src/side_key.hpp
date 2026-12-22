#pragma once

// A coarse description of one side's pieces, used to divide deep searches.
//
// Bits 0-7 tell which back rank squares hold one of its pieces, bits 8-15 and
// 16-23 where its pawns stand on their second and third rank. A move changes
// few bits, and home pawns never come back. So it is possible to say which keys
// can still turn into a given one, which is what makes parts of a search cheap.

#include "chess_position.hpp"

namespace gpu_perft {

constexpr int kSideKeyBits = 24;

// `own` and `pawns` as seen by the side itself, with its home on low ranks.
GPU_PERFT_HD_INLINE unsigned side_key(Bitboard own, Bitboard pawns) {
  return unsigned(own & ~pawns & kRank1) |
         unsigned(own & pawns & (kRank2 | kRank3));
}

// The key of the side to move or of the waiting side. The side to move must be
// White, as in all packed searches.
GPU_PERFT_HD_INLINE unsigned side_key(const Position &p, bool waiting) {
  const Bitboard pawns = p.a & ~(p.b | p.c);
  if (!waiting)
    return side_key(p.white, pawns);
  return side_key(flip_ranks((p.a | p.b | p.c) & ~p.white), flip_ranks(pawns));
}

// The next two functions pass every key that may follow `key` to `visit`, until
// it returns true. They must not leave out a possible one, or positions get
// lost. Impossible ones only cost time.

// Which changes of its key the side to move can make, in bits of the key. By
// default everything is possible.
struct KeyMoves {
  unsigned enter = 0xff;       // back rank squares a piece can move to
  unsigned leave = 0xff;       // pieces that can leave the back rank
  unsigned push = 0xff00;      // pawns that can go one step,
  unsigned jump = 0xff00;      // two steps,
  unsigned take = 0xff0000;    // or capture on one of these squares
  unsigned advance = 0xff0000; // pawns that can leave the third rank

  KeyMoves() = default;
  // Ignores pins and checks.
  GPU_PERFT_HD_INLINE explicit KeyMoves(const Position &p) {
    const PieceSets sets(p);
    const Bitboard own = p.white, empty = ~sets.all, them = sets.all & ~own;
    const Bitboard orth = sets.straights & own, diag = sets.diagonals & own;
    const Bitboard knights = sets.knights & own, king = sets.kings & own;
    const Bitboard pawns = sets.pawns & own;
    const Bitboard attacks =
        Rays(empty).attacks({orth, orth, diag, diag}).any() |
        knight_attacks(knights) | king_attacks(king);
    enter = unsigned(attacks & ~own & kRank1);
    // Pieces with a free square next to them on the way up
    const Bitboard up = ~own & ~kRank1;
    leave =
        unsigned(((orth & North::back(up)) |
                  (diag & (NorthEast::back(up) | NorthWest::back(up))) |
                  (knights & knight_attacks(up)) | (king & king_attacks(up))) &
                 kRank1);
    push = unsigned(pawns & (empty >> 8) & kRank2);
    jump = unsigned(push & unsigned((empty >> 16) & kRank2));
    take = unsigned(them & kRank3);
    advance =
        unsigned(pawns & ((empty >> 8) | pawn_attacks(Black, them)) & kRank3);
  }
};

// After a move of the side itself.
template <class Visit>
GPU_PERFT_HD_INLINE bool any_key_after_move(unsigned key, const KeyMoves &can,
                                            Visit &&visit) {
  // Moves elsewhere
  if (visit(key))
    return true;
  // Pieces that enter the back rank, leave it or move along it
  const unsigned enter = can.enter & ~key;
  for (unsigned to = enter; to; to &= to - 1)
    if (visit(key | (to & -to)))
      return true;
  for (unsigned from = key & 0xff; from; from &= from - 1) {
    const unsigned piece = from & -from, left = key ^ piece;
    if ((piece & can.leave) && visit(left))
      return true;
    for (unsigned to = enter; to; to &= to - 1)
      if (visit(left | (to & -to)))
        return true;
  }
  // Castling
  if ((key & 0xf0) == 0x90 && visit(key ^ 0xf0))
    return true;
  if ((key & 0x1f) == 0x11 && visit(key ^ 0x1d))
    return true;
  // Pawns from the second rank
  for (unsigned from = key & 0xff00; from; from &= from - 1) {
    const unsigned pawn = from & -from, left = key ^ pawn;
    if ((pawn & can.jump) && visit(left))
      return true;
    const unsigned next =
        ((pawn & can.push) << 8) | ((pawn << 7 | pawn << 9) & can.take);
    for (unsigned to = next & 0xff0000 & ~key; to; to &= to - 1)
      if (visit(left | (to & -to)))
        return true;
  }
  // Pawns from the third rank
  for (unsigned from = key & can.advance & 0xff0000; from; from &= from - 1)
    if (visit(key ^ (from & -from)))
      return true;
  return false;
}

// After a capture of one of the pieces in `taken`.
template <class Visit>
GPU_PERFT_HD_INLINE bool any_key_after_captures(unsigned key, unsigned taken,
                                                Visit &&visit) {
  for (; taken; taken &= taken - 1)
    if (visit(key ^ (taken & -taken)))
      return true;
  return false;
}

// After a move of the opponent, which may capture anything.
template <class Visit>
GPU_PERFT_HD_INLINE bool any_key_after_reply(unsigned key, Visit &&visit) {
  return visit(key) || any_key_after_captures(key, key, visit);
}

// The part of the waiting side's key that belongs to attacked pieces. En
// passant takes pawns that have already left the key.
GPU_PERFT_HD_INLINE unsigned attacked_key(const Position &p) {
  const PieceSets sets(p);
  const Bitboard orth = sets.straights & p.white,
                 diag = sets.diagonals & p.white;
  const Bitboard attacks =
      Rays(~sets.all).attacks({orth, orth, diag, diag}).any() |
      pawn_attacks(White, sets.pawns & p.white) |
      knight_attacks(sets.knights & p.white) |
      king_attacks(sets.kings & p.white);
  return side_key(flip_ranks(sets.all & ~p.white & attacks),
                  flip_ranks(sets.pawns));
}

// All keys that agree with `value` in the bits of `mask`.
struct KeyCube {
  unsigned mask = 0, value = 0;

  GPU_PERFT_HD_INLINE bool contains(unsigned key) const {
    return (key & mask) == value;
  }
};

} // namespace gpu_perft
