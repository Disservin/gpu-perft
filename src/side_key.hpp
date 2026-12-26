#pragma once

// A coarse description of one side's pieces, used to divide deep searches.
//
// Bits 0-23 tell which squares of its first three ranks hold one of its pieces,
// bits 24-47 where its pawns stand on the second to fourth rank, and bits 48-63
// which squares of the fourth and fifth rank hold a piece. A move changes few
// bits. So it is possible to say which keys can still turn into a given one,
// which is what makes parts of a search cheap.

#include <cstdint>

#include "chess_position.hpp"

namespace gpu_perft {

using SideKey = std::uint64_t;

constexpr int kSideKeyBits = 64;
constexpr SideKey kKeyPawns = 0xffffffULL << 24, kKeyPieces = ~kKeyPawns;
// The bits of pieces near their home and all pawns. Plans up to depth 16 use no
// others.
constexpr SideKey kNearKey = (SideKey(1) << 48) - 1;
constexpr Bitboard kPawnRanks = kRank2 | kRank3 | kRank1 << 24;

// The bits of pieces on the first five ranks and back.
GPU_PERFT_HD_INLINE constexpr SideKey piece_key(Bitboard pieces) {
  return (pieces & 0xffffff) | (pieces & 0xffff000000) << 24;
}
GPU_PERFT_HD_INLINE constexpr Bitboard piece_squares(SideKey key) {
  return (key & 0xffffff) | (key >> 24 & 0xffff000000);
}

// The bits of pawns that may stand anywhere.
GPU_PERFT_HD_INLINE constexpr SideKey pawn_key(Bitboard pawns) {
  return (pawns & kPawnRanks) << 16;
}

// `own` and `pawns` as seen by the side itself, with its home on low ranks.
GPU_PERFT_HD_INLINE constexpr SideKey side_key(Bitboard own, Bitboard pawns) {
  return piece_key(own & ~pawns) | pawn_key(own & pawns);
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

// Passes every key that may follow a pawn move of the side itself to `visit`,
// until it returns true. Only the bits in `mask` are known. This must not leave
// out a possible key, or positions get lost. Impossible ones only cost time.
template <class Visit>
GPU_PERFT_HD_INLINE bool any_key_after_pawn(SideKey key, SideKey mask,
                                            Visit &&visit) {
  const auto change = [&](SideKey from, SideKey to) {
    from &= mask;
    to &= mask;
    return (from | to) && (key & from) == from && !(key & to) &&
           visit(key ^ from ^ to);
  };
  // Two steps, one step or a capture, then away from the fourth rank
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

// The key of the mover after a move, without making it.
GPU_PERFT_HD_INLINE SideKey after_move(const Position &p, SideKey key, Move m) {
  if (m.kind() == MoveKingCastle)
    return key ^ 0xf0;
  if (m.kind() == MoveQueenCastle)
    return key ^ 0x1d;
  const Bitboard from = bit(m.from()), to = bit(m.to());
  if (p.a & ~(p.b | p.c) & from) // promotions leave the known ranks
    return key ^ pawn_key(from) ^ pawn_key(to);
  return key ^ piece_key(from | to);
}

// Pieces of the waiting side that may be captured.
GPU_PERFT_HD_INLINE Bitboard attacked_pieces(const Position &p) {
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
  return sets.all & ~p.white & attacks;
}

// Numbers the pawns of a key by those in a mask, like the pext instruction.
struct PawnIndex {
  static constexpr int bytes = 3;
  static constexpr int size = bytes * 256;

  // Fills `table`, which has `size` entries.
  static void fill(SideKey mask, unsigned *table) {
    int below = 0;
    for (int i = 0; i < bytes; ++i) {
      const unsigned wanted = unsigned(mask >> (24 + 8 * i)) & 255;
      for (unsigned value = 0; value < 256; ++value) {
        unsigned index = 0;
        int bits = below;
        for (int b = 0; b < 8; ++b)
          if (wanted >> b & 1)
            index |= (value >> b & 1) << bits++;
        table[256 * i + value] = index;
      }
      below += popcount(wanted);
    }
  }
  GPU_PERFT_HD_INLINE static unsigned get(const unsigned *table, SideKey key) {
    const unsigned pawns = unsigned(key >> 24);
    return table[pawns & 255] | table[256 + (pawns >> 8 & 255)] |
           table[512 + (pawns >> 16 & 255)];
  }
  // The pawns with this index and no bits outside the mask.
  GPU_PERFT_HD_INLINE static SideKey key(SideKey mask, unsigned index) {
    SideKey key = 0;
    for (mask &= kKeyPawns; mask; mask &= mask - 1, index >>= 1)
      if (index & 1)
        key |= mask & -mask;
    return key;
  }
};

// The fewest moves that turn the known pawns into those of a part, for up to
// zero to four of them captured on the way. Each number takes three bits.
using PawnCosts = std::uint16_t;
constexpr int kMaxCaptures = 4, kMaxPawnMoves = 4;
constexpr PawnCosts kNoWay = 077777;

// Improves the costs of one set of pawns with those of sets one step closer.
// `cost` returns the current costs of a set. Repeating this for all sets once
// per move and capture finds every way.
template <class Cost>
GPU_PERFT_HD_INLINE PawnCosts improve_pawn_costs(SideKey pawns, SideKey mask,
                                                 Cost &&cost) {
  unsigned best[kMaxCaptures + 1];
  const auto at = [](PawnCosts costs, int captures) {
    return unsigned(costs) >> (3 * captures) & 7;
  };
  const PawnCosts now = cost(pawns);
  for (int c = 0; c <= kMaxCaptures; ++c)
    best[c] = at(now, c);
  for (SideKey rest = pawns; rest; rest &= rest - 1) {
    const PawnCosts after = cost(pawns ^ (rest & -rest));
    for (int c = 1; c <= kMaxCaptures; ++c)
      best[c] = at(after, c - 1) < best[c] ? at(after, c - 1) : best[c];
  }
  any_key_after_pawn(pawns, mask & kKeyPawns, [&](SideKey next) {
    const PawnCosts after = cost(next);
    for (int c = 0; c <= kMaxCaptures; ++c)
      if (at(after, c) < kMaxPawnMoves && at(after, c) + 1 < best[c])
        best[c] = at(after, c) + 1;
    return false;
  });
  unsigned result = 0;
  for (int c = 0; c <= kMaxCaptures; ++c)
    result |= best[c] << (3 * c);
  return PawnCosts(result);
}

// Tells which positions can still lead to the key of a part. May accept too
// many, but never drops a possible one.
//
// Every move puts at most one piece on a new square and takes one from an old
// square. Captures only take. So the pieces need no table. The pawns do, since
// they cannot reach every square.
struct KeyTarget {
  SideKey mask = 0, value = 0;
  const PawnCosts *pawns = nullptr;
  const unsigned *index = nullptr; // see PawnIndex
  // Also look at the move after the next one. Drops more, but takes longer.
  bool look_ahead = false;

  // Whether `plies` plies are enough. The side of the key makes the last one.
  // Looks at the next ply in detail, but ignores pins and checks.
  GPU_PERFT_HD_INLINE bool useful(const Position &p, int plies) const {
    const bool waiting = plies % 2 == 0;
    const SideKey key = side_key(p, waiting) & mask;
    const State now(*this, key);
    const Budget all{(plies + 1) / 2, plies / 2};
    if (may_castle(key, now.costs, p.rights() >> (waiting ? 2 : 0), all))
      return true;
    if (!all.fits(now.enter, now.leave, now.costs))
      return false;
    if (!plies)
      return true;
    const Budget rest{all.moves - !waiting, all.captures - waiting};
    if (rest.fits(now.enter, now.leave, now.costs))
      return !look_ahead || !waiting ||
             move_follows(p, key, now, {rest.moves - 1, rest.captures});
    if (plies == 3 && !fits_after_capture(p, key, now))
      return false;
    // The next ply has to bring the key closer.
    return waiting ? capture_helps(p, key, now, rest)
                   : move_helps(View(p), key, now, rest);
  }

  // Whether a move may lead to a useful position, which has `plies` plies left
  // until the division. Only for moves of the key's side. `key` is the one
  // before the move. Cheaper than making the move, but accepts more.
  GPU_PERFT_HD_INLINE bool may_be_useful(const Position &p, SideKey key, Move m,
                                         int plies) const {
    key = after_move(p, key, m) & mask;
    const State now(*this, key);
    const Budget all{plies / 2, plies / 2};
    return all.fits(now.enter, now.leave, now.costs) ||
           may_castle(key, now.costs, p.rights(), all);
  }

private:
  // Moves and captures that are left
  struct Budget {
    int moves, captures;

    // Whether so many pieces can enter and leave besides the pawn moves, of
    // which `made` are already paid for.
    GPU_PERFT_HD_INLINE bool fits(int enter, int leave, unsigned costs,
                                  int made = 0) const {
      for (int c = 0; c <= captures; ++c, costs >>= 3) {
        const int steps = int(costs & 7);
        const int left = moves - (steps > made ? steps - made : 0);
        if (left >= enter && left + captures - c >= leave)
          return true;
      }
      return false;
    }
  };

  // What is wrong with a key
  struct State {
    Bitboard entering, leaving; // squares
    int enter, leave;
    unsigned costs;

    GPU_PERFT_HD_INLINE State(const KeyTarget &target, SideKey key) {
      const SideKey wrong = (key ^ target.value) & kKeyPieces;
      entering = piece_squares(wrong & target.value);
      leaving = piece_squares(wrong & key);
      enter = popcount(entering);
      leave = popcount(leaving);
      costs = target.pawn_costs(key);
    }
  };

  GPU_PERFT_HD_INLINE unsigned pawn_costs(SideKey key) const {
    return pawns[PawnIndex::get(index, key & mask)];
  }

  // Castling moves two pieces at once.
  GPU_PERFT_HD_INLINE bool may_castle(SideKey key, unsigned costs,
                                      unsigned rights, Budget budget) const {
    if (!budget.moves || !(rights & 3))
      return false;
    --budget.moves;
    const auto fits = [&](SideKey from, SideKey to) {
      const SideKey wrong =
          (((key & ~from) | (to & mask)) ^ value) & kKeyPieces;
      return ((from | to) & mask) &&
             budget.fits(popcount(wrong & value), popcount(wrong & ~value),
                         costs);
    };
    return ((rights & CastleWhiteKing) && fits(0x90, 0x60)) ||
           ((rights & CastleWhiteQueen) && fits(0x11, 0x0c));
  }

  // With three plies left and no move to spare: whether two moves are enough,
  // or the other side can take a man in between that has to go. That man has not
  // moved, or the first move would have been to spare. The move may open a line
  // for the other side, so our men do not block its sliders.
  GPU_PERFT_HD_INLINE bool fits_after_capture(const Position &p, SideKey key,
                                              const State &now) const {
    const Budget moves{2, 0};
    // En passant opens lines through the pawn that it takes.
    if (moves.fits(now.enter, now.leave, now.costs) ||
        p.ep_square() != kNoSquare)
      return true;
    const PieceSets sets(p);
    const Bitboard them = sets.all & ~p.white;
    const Bitboard orth = sets.straights & them;
    const Bitboard diag = sets.diagonals & them;
    const Bitboard taken =
        p.white & (Rays(~them).attacks({orth, orth, diag, diag}).any() |
                   pawn_attacks(Black, sets.pawns & them) |
                   knight_attacks(sets.knights & them) |
                   king_attacks(sets.kings & them));
    const SideKey lost = side_key(taken, sets.pawns) & mask;
    if ((piece_squares(lost) & now.leaving) &&
        moves.fits(now.enter, now.leave - 1, now.costs))
      return true;
    for (SideKey men = lost & kKeyPawns; men; men &= men - 1)
      if (moves.fits(now.enter, now.leave, pawn_costs(key ^ (men & -men))))
        return true;
    return false;
  }

  GPU_PERFT_HD_INLINE bool capture_helps(const Position &p, SideKey key,
                                         const State &now,
                                         const Budget &rest) const {
    const bool piece =
        now.leave && rest.fits(now.enter, now.leave - 1, now.costs);
    // Costs if the best pawn is captured
    const bool pawn =
        rest.fits(now.enter, now.leave, now.costs >> 3 | 7 << 3 * kMaxCaptures);
    if (!piece && !pawn)
      return false;
    const SideKey taken = side_key(flip_ranks(attacked_pieces(p)),
                                   flip_ranks(PieceSets(p).pawns)) &
                          mask;
    if (piece && (piece_squares(taken) & now.leaving))
      return true;
    if (pawn)
      for (SideKey men = taken & kKeyPawns; men; men &= men - 1)
        if (rest.fits(now.enter, now.leave, pawn_costs(key ^ (men & -men))))
          return true;
    return false;
  }

  // What a side sees when it moves. Its home is on low ranks.
  struct View {
    PieceSets sets;
    Bitboard own;
    Bitboard blockers; // of sliders and pawns
    Bitboard targets;  // of pawn captures
    Bitboard closed;   // squares that no piece can enter

    GPU_PERFT_HD_INLINE explicit View(const Position &p)
        : sets(p), own(p.white), blockers(sets.all), targets(sets.all & ~own),
          closed(own) {}
  };

  // Whether the side of the key can bring it closer with its next move, after
  // any reply. The other side may open every line with that reply, enter every
  // square and take pieces that are then recaptured.
  GPU_PERFT_HD_INLINE bool move_follows(const Position &p, SideKey key,
                                        const State &now,
                                        const Budget &rest) const {
    if (rest.fits(now.enter, now.leave, now.costs))
      return true;
    const Position mirrored = p.reverse();
    View view(mirrored);

    const Bitboard taken = flip_ranks(attacked_pieces(p));
    const SideKey lost = side_key(taken, view.sets.pawns) & mask;
    if ((piece_squares(lost) & now.leaving) || (lost & kKeyPawns))
      return true;
    view.blockers = view.own;
    if (p.ep_square() != kNoSquare)
      view.blockers &= ~flip_ranks(bit(p.ep_square() - 8));
    view.closed = view.own & ~taken;
    view.targets = ~view.closed;
    return move_helps(view, key, now, rest);
  }

  GPU_PERFT_HD_INLINE bool move_helps(const View &view, SideKey key,
                                      const State &now,
                                      const Budget &rest) const {
    const PieceSets &sets = view.sets;
    const Bitboard own = view.own, men = sets.pawns & own;
    // Piece moves that would be enough
    const bool enters =
        now.enter && rest.fits(now.enter - 1, now.leave, now.costs);
    const bool leaves =
        now.leave && rest.fits(now.enter, now.leave - 1, now.costs);
    const bool both = now.enter && now.leave &&
                      rest.fits(now.enter - 1, now.leave - 1, now.costs);
    const Bitboard known = piece_squares(mask);
    if (enters) {
      const Bitboard others = own & ~men & ~known;
      const Bitboard orth = sets.straights & others;
      const Bitboard diag = sets.diagonals & others;
      if ((Rays(~view.blockers).attacks({orth, orth, diag, diag}).any() |
           knight_attacks(sets.knights & others) |
           king_attacks(sets.kings & others)) &
          now.entering)
        return true;
    }
    const Bitboard wanted = ~view.closed & ((leaves ? ~(known & ~own) : 0) |
                                            (both ? now.entering : 0));
    if (wanted)
      for (Bitboard from = now.leaving; from;) {
        const int square = pop_first(from);
        const Bitboard piece = bit(square);
        Bitboard to = 0;
        if (piece & sets.knights)
          to = knight_attacks_from(square);
        else if (piece & sets.kings)
          to = king_attacks(piece);
        else {
          const Axes lines = line_attacks(square, view.blockers);
          to = ((piece & sets.straights) ? lines.orth() : 0) |
               ((piece & sets.diagonals) ? lines.diag() : 0);
        }
        if (to & wanted)
          return true;
      }
    // Pawns, if one step could be enough
    if (!rest.fits(now.enter, now.leave, now.costs, 1))
      return false;
    const Bitboard empty = ~view.blockers, them = view.targets;
    const auto advance = [&](Bitboard to, int shift) {
      for (; to; to &= to - 1) {
        const Bitboard square = to & -to;
        const SideKey changed = pawn_key(square >> shift) | pawn_key(square);
        if ((changed & mask) &&
            rest.fits(now.enter, now.leave, pawn_costs(key ^ (changed & mask))))
          return true;
      }
      return false;
    };
    const Bitboard low = men & kPawnRanks;
    const Bitboard one = (low << 8) & empty;
    return advance(one, 8) || advance(((one & kRank3) << 8) & empty, 16) ||
           advance(north_east_one(low) & them, 9) ||
           advance(north_west_one(low) & them, 7);
  }
};

} // namespace gpu_perft
