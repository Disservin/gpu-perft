#pragma once

// A coarse description of one side's pieces, used to divide deep searches.
//
// Bits 0-23 tell which squares of its first three ranks hold one of its pieces,
// bits 24-47 where its pawns stand on the second to fourth rank. A move changes
// few bits. So it is possible to say which keys can still turn into a given
// one, which is what makes parts of a search cheap.

#include <cstdint>

#include "chess_position.hpp"

namespace gpu_perft {

using SideKey = std::uint64_t;

constexpr int kSideKeyBits = 48;
constexpr SideKey kKeyPieces = 0xffffff, kKeyPawns = kKeyPieces << 24;
constexpr Bitboard kPawnRanks = kRank2 | kRank3 | kRank1 << 24;

// The bits of pawns that may stand anywhere.
GPU_PERFT_HD_INLINE constexpr SideKey pawn_key(Bitboard pawns) {
  return (pawns & kPawnRanks) << 16;
}

// `own` and `pawns` as seen by the side itself, with its home on low ranks.
GPU_PERFT_HD_INLINE constexpr SideKey side_key(Bitboard own, Bitboard pawns) {
  return (own & ~pawns & kKeyPieces) | pawn_key(own & pawns);
}

// The key of the side to move or of the waiting side. The side to move must be
// White, as in all packed searches.
GPU_PERFT_HD_INLINE SideKey side_key(const Position &p, bool waiting) {
  const Bitboard pawns = p.a & ~(p.b | p.c);
  if (!waiting)
    return side_key(p.white, pawns);
  return side_key(flip_ranks((p.a | p.b | p.c) & ~p.white), flip_ranks(pawns));
}

// All keys that agree with `value` in the bits of `mask`.
struct KeyCube {
  SideKey mask = 0, value = 0;
  double size = 0; // estimated positions, only for progress reports

  GPU_PERFT_HD_INLINE bool contains(SideKey key) const {
    return (key & mask) == value;
  }
};

// The following functions pass every key that may follow another one to
// `visit`, until it returns true. Only bits in `mask` count, others may be
// wrong. They must not leave out a possible key, or positions get lost.
// Impossible ones only cost time.

// After a move of the side itself, if only the bits in `mask` are known.
template <class Visit>
GPU_PERFT_HD_INLINE bool any_key_after_move(SideKey key, SideKey mask,
                                            Visit &&visit) {
  key &= mask;
  // Moves that change nothing known
  if (visit(key))
    return true;
  // Pieces that enter a known square, leave one, or both
  const SideKey enter = ~key & mask & kKeyPieces;
  for (SideKey to = enter; to; to &= to - 1)
    if (visit(key | (to & -to)))
      return true;
  for (SideKey from = key & kKeyPieces; from; from &= from - 1) {
    const SideKey left = key ^ (from & -from);
    if (visit(left))
      return true;
    for (SideKey to = enter; to; to &= to - 1)
      if (visit(left | (to & -to)))
        return true;
  }
  const auto change = [&](SideKey from, SideKey to) {
    from &= mask;
    to &= mask;
    return (from | to) && (key & from) == from && !(key & to) &&
           visit(key ^ from ^ to);
  };
  // Castling
  if (change(0x90, 0x60) || change(0x11, 0x0c))
    return true;
  // Pawns: two steps, one step or a capture, then away from the fourth rank
  for (int file = 0; file < 8; ++file) {
    const Bitboard home = bit(8 + file);
    if (change(pawn_key(home), pawn_key(home << 16)) ||
        change(pawn_key(home << 16), 0))
      return true;
    for (Bitboard from = home; from != home << 16; from <<= 8)
      if (change(pawn_key(from), pawn_key(from << 8)) ||
          change(pawn_key(from), pawn_key(north_east_one(from))) ||
          change(pawn_key(from), pawn_key(north_west_one(from))))
        return true;
  }
  return false;
}

// After a move of the side itself in a certain position. Ignores pins and
// checks.
template <class Visit>
GPU_PERFT_HD_INLINE bool any_key_after_move(const Position &p, SideKey mask,
                                            Visit &&visit) {
  const PieceSets sets(p);
  const SideKey key = side_key(p, false);
  if (visit(key))
    return true;
  const Bitboard own = p.white, empty = ~sets.all, them = sets.all & ~own;
  const Bitboard pawns = sets.pawns & own;
  const Bitboard squares = mask & kKeyPieces;
  // Pieces on known squares one by one
  const Bitboard known = own & ~pawns & squares;
  for (Bitboard rest = known; rest;) {
    const int square = pop_first(rest);
    const Bitboard from = bit(square);
    Bitboard to = 0;
    if (from & sets.knights)
      to = knight_attacks_from(square);
    else if (from & sets.kings)
      to = king_attacks(from);
    else {
      const Axes lines = line_attacks(square, sets.all);
      to = ((from & sets.straights) ? lines.orth() : 0) |
           ((from & sets.diagonals) ? lines.diag() : 0);
    }
    to &= ~own;
    const SideKey left = key ^ from;
    if ((to & ~squares) && visit(left))
      return true;
    for (to &= squares; to; to &= to - 1)
      if (visit(left | (to & -to)))
        return true;
  }
  // Other pieces that enter a known square
  const Bitboard others = own & ~known;
  const Bitboard orth = sets.straights & others, diag = sets.diagonals & others;
  const Bitboard attacks = Rays(empty).attacks({orth, orth, diag, diag}).any() |
                           knight_attacks(sets.knights & others) |
                           king_attacks(sets.kings & others);
  for (Bitboard to = attacks & ~own & squares; to; to &= to - 1)
    if (visit(key | (to & -to)))
      return true;
  if (((p.rights() & CastleWhiteKing) && visit(key ^ 0xf0)) ||
      ((p.rights() & CastleWhiteQueen) && visit(key ^ 0x1d)))
    return true;
  // Pawns
  const auto advance = [&](Bitboard to, int shift) {
    for (; to; to &= to - 1) {
      const Bitboard square = to & -to;
      const SideKey changed = pawn_key(square >> shift) | pawn_key(square);
      if ((changed & mask) && visit(key ^ changed))
        return true;
    }
    return false;
  };
  const Bitboard low = pawns & kPawnRanks;
  const Bitboard one = (low << 8) & empty;
  return advance(one, 8) || advance(((one & kRank3) << 8) & empty, 16) ||
         advance(north_east_one(low) & them, 9) ||
         advance(north_west_one(low) & them, 7);
}

// After a capture of one of the pieces in `taken`, or of none.
template <class Visit>
GPU_PERFT_HD_INLINE bool any_key_after_reply(SideKey key, SideKey taken,
                                             Visit &&visit) {
  if (visit(key))
    return true;
  for (; taken; taken &= taken - 1)
    if (visit(key ^ (taken & -taken)))
      return true;
  return false;
}

// The part of the waiting side's key that belongs to attacked pieces.
GPU_PERFT_HD_INLINE SideKey attacked_key(const Position &p) {
  const PieceSets sets(p);
  const Bitboard orth = sets.straights & p.white;
  const Bitboard diag = sets.diagonals & p.white;
  Bitboard attacks = Rays(~sets.all).attacks({orth, orth, diag, diag}).any() |
                     pawn_attacks(White, sets.pawns & p.white) |
                     knight_attacks(sets.knights & p.white) |
                     king_attacks(sets.kings & p.white);
  // En passant takes the pawn behind the square.
  if (p.ep_square() != kNoSquare)
    attacks |= bit(p.ep_square() - 8);
  return side_key(flip_ranks(sets.all & ~p.white & attacks),
                  flip_ranks(sets.pawns));
}

// Numbers the values of the bits in a mask, like the pext instruction.
struct KeyIndex {
  static constexpr int bytes = kSideKeyBits / 8;
  static constexpr int size = bytes * 256;

  // Fills `table`, which has `size` entries.
  static void fill(SideKey mask, unsigned *table) {
    int below = 0;
    for (int i = 0; i < bytes; ++i) {
      const unsigned wanted = unsigned(mask >> (8 * i)) & 255;
      for (unsigned value = 0; value < 256; ++value) {
        unsigned index = 0;
        int bits = below;
        for (int b = 0; b < 8; ++b)
          if (wanted >> b & 1)
            index |= (value >> b & 1) << bits++;
        table[256 * i + value] = index;
      }
      below += __builtin_popcount(wanted);
    }
  }
  GPU_PERFT_HD_INLINE static unsigned get(const unsigned *table, SideKey key) {
    unsigned index = 0;
    for (int i = 0; i < bytes; ++i)
      index |= table[256 * i + (unsigned(key >> (8 * i)) & 255)];
    return index;
  }
  // The key with this index and no bits outside the mask.
  GPU_PERFT_HD_INLINE static SideKey key(SideKey mask, unsigned index) {
    SideKey key = 0;
    for (; mask; mask &= mask - 1, index >>= 1)
      if (index & 1)
        key |= mask & -mask;
    return key;
  }
};

} // namespace gpu_perft
