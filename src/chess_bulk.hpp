#pragma once

#include "chess_leaf.hpp"

namespace gpu_perft {

// Counting two plies without making most of the moves.
//
// Let N be the number of replies if the mover (White, low ranks) passed. A
// move that cannot affect checks, pins or the opposing king's own choices
// changes that number only through its two squares:
//
//     replies = N + P(from) - P(to)
//
// P is a small number per square, stored in six bit planes:
//   own square    replies gained once the piece there leaves
//   empty square  replies lost once a piece arrives
//   enemy square  replies lost once the piece there is captured
//
// Whole destination sets are then summed with population counts. Moves near
// the opposing king, along a line shared with an attacking slider, and special
// moves are "irregular". They are emitted for count_replies() instead.
struct SquareValues {
  Bitboard p[6] = {};

  GPU_PERFT_HD_INLINE void eight(const EightWays &sets) {
    Bitboard carry = add_eight(p[0], p[1], p[2], sets);
    const Bitboard next = p[3] & carry;
    p[3] ^= carry;
    carry = p[4] & next;
    p[4] ^= next;
    p[5] ^= carry;
  }

  // A number up to seven per square.
  struct Length {
    Bitboard b0, b1, b2;
  };
  // Steps available from every square of `mask` in one direction.
  template <class Direction>
  GPU_PERFT_HD_INLINE static Length length(Bitboard mask, Bitboard open,
                                           Bitboard empty) {
    const Bitboard hop = Direction::back(empty);
    const Bitboard n1 = Direction::back(open), n2 = hop & Direction::back(n1);
    const Bitboard n3 = hop & Direction::back(n2);
    const Bitboard n4 = hop & Direction::back(n3);
    const Bitboard n5 = hop & Direction::back(n4);
    const Bitboard n6 = hop & Direction::back(n5);
    const Bitboard n7 = hop & Direction::back(n6);
    // The sets are nested, so parity gives the lowest bit.
    return {(n1 ^ n2 ^ n3 ^ n4 ^ n5 ^ n6 ^ n7) & mask, ((n2 & ~n4) | n6) & mask,
            n4 & mask};
  }
  GPU_PERFT_HD_INLINE void add(const Length &a, const Length &b) {
    const Bitboard c0 = full_add(p[0], a.b0, b.b0);
    const Bitboard c1 = full_add(p[1], a.b1, b.b1);
    const Bitboard d1 = p[1] & c0;
    p[1] ^= c0;
    const Bitboard c2 = full_add(p[2], a.b2, b.b2);
    const Bitboard d2 = full_add(p[2], c1, d1);
    const Bitboard e = full_add(p[3], c2, d2);
    const Bitboard f = p[4] & e;
    p[4] ^= e;
    p[5] ^= f;
  }

  GPU_PERFT_HD_INLINE int at(int square) const {
    int value = 0;
    for (int i = 0; i < 6; ++i)
      value |= int(p[i] >> square & 1) << i;
    return value;
  }
  GPU_PERFT_HD_INLINE int sum(Bitboard set) const {
    int value = 0;
    for (int i = 0; i < 6; ++i)
      value += popcount(p[i] & set) << i;
    return value;
  }
};

// Returns the replies to all regular moves of White and passes each irregular
// legal move to `emit`.
//
// Some moves of pieces near the opposing king change nothing else than the
// moves of that king. They are counted without these and also emitted, with
// true as second argument. count_king_moves() then gives the rest.
template <class Emit>
GPU_PERFT_HD_INLINE int count_regular(const Position &p, Emit &&emit_any) {
  const auto emit = [&](Move m) { emit_any(m, false); };
  const PieceSets sets(p);
  const Bitboard all = sets.all, us = p.white, them = all & ~us, empty = ~all;
  const Bitboard straights = sets.straights, diagonals = sets.diagonals;
  const Bitboard knights = sets.knights, pawns = sets.pawns;
  const Bitboard king = sets.kings & us, target_king = sets.kings & them;
  const int king_square = first_square(king);
  const int target_square = first_square(target_king);
  const unsigned rights = p.rights();
  const Rays rays(empty);

  // Our attacks, seen from the opposing king.
  const Bitboard our_orth = straights & us, our_diag = diagonals & us;
  const Axes ours =
      rays.attacks({our_orth, our_orth, our_diag, our_diag}).axes();
  const Axes target_lines = lines_through(target_square);
  const Axes near = line_attacks(target_lines, target_square, all);
  const Axes their_pins = near & ours;
  // Lines of the opposing king continued through its first blockers.
  const Axes far = line_attacks(target_lines, target_square, all & ~near.any());

  // Opposing pieces and how they may move if we pass.
  const Bitboard orth = straights & them, diag = diagonals & them;
  const Bitboard men = pawns & them;
  const Axes sliders = unpinned_sliders(orth, diag, their_pins);
  // Attacks of all opposing sliders, needed for our own king and pins.
  const EightWays attacks = rays.attacks({orth, orth, diag, diag});
  // The same without moves that a pin forbids.
  EightWays slides = attacks;
  if (their_pins.any() & (orth | diag))
    slides = rays.attacks(sliders);
  const Bitboard leapers = knights & them & ~their_pins.any();
  const EightWays jumps = knight_jumps(leapers);
  const Bitboard front = (men & ~(their_pins.rank | their_pins.diag())) >> 8;
  const Bitboard single = front & empty;
  const Bitboard twice = ((single & kRank6) >> 8) & empty;
  const Bitboard hit_right =
      south_east_one(men & ~(their_pins.orth() | their_pins.up));
  const Bitboard hit_left =
      south_west_one(men & ~(their_pins.orth() | their_pins.down));

  const Bitboard open = ~them;
  const Bitboard ring = king_attacks(target_king);
  const Bitboard our_ring = king_attacks(king);
  const Bitboard danger = ours.any() | knight_attacks(knights & us) | our_ring |
                          pawn_attacks(White, pawns & us);
  const Bitboard their_steps = ring & ~(danger | them);
  const int their_castling = count_castling(rights, all, danger);
  int pass;
  {
    BitCounter sum;
    sum.eight(slides & open);
    sum.eight(jumps & open);
    sum.two(single | twice, hit_left & us);
    sum.two(hit_right & us, their_steps);
    pass = sum.total() +
           extra_promotions(single, hit_left & us, hit_right & us) +
           their_castling;
  }

  // Squares the opposing king may enter now or after a capture next to it.
  Bitboard zone = ring & open;
  Bitboard avoid = ring;
  if (rights & CastleBlackKing) {
    const Bitboard path = bit(SQ_F8) | bit(SQ_G8);
    avoid |= bit(SQ_H8);
    if (!(them & path))
      zone |= path;
  }
  if (rights & CastleBlackQueen) {
    const Bitboard path = bit(SQ_B8) | bit(SQ_C8) | bit(SQ_D8);
    avoid |= bit(SQ_A8);
    if (!(them & path))
      zone |= path;
  }
  const Bitboard zone_orth = rays.orth(zone), zone_diag = rays.diag(zone);
  // Pawns about to promote count four moves per square. Leave them alone.
  const Bitboard last = men & kRank2;
  const Bitboard promoting = last | (last >> 8) | pawn_attacks(Black, last);
  const Bitboard shared =
      zone | promoting | (zone_orth & ours.orth()) | (zone_diag & ours.diag());
  const Bitboard pin_lines =
      (their_pins.rank ? far.rank : 0) | (their_pins.file ? far.file : 0) |
      (their_pins.up ? far.up : 0) | (their_pins.down ? far.down : 0);
  const Bitboard not_to = shared | avoid | pin_lines;
  // Leaving a king line can uncover a check, or pin the piece behind.
  const Axes uncovered = far & ours;
  const Bitboard not_from = shared | (uncovered.rank ? far.rank : 0) |
                            (uncovered.file ? far.file : 0) |
                            (uncovered.up ? far.up : 0) |
                            (uncovered.down ? far.down : 0);
  // Squares from which each kind of piece affects the opposing king.
  const Bitboard keep_orth = zone_orth | far.orth();
  const Bitboard keep_diag = zone_diag | far.diag();
  const Bitboard keep_knight = knight_attacks(zone | target_king);
  const Bitboard keep_pawn = pawn_attacks(Black, zone | target_king);
  const Bitboard keep_king = king_attacks(zone);

  // Squares that rule out that only the moves of the opposing king change.
  const Bitboard hard_to = promoting | pin_lines | (avoid & them);
  const Bitboard hard_from = promoting | (uncovered.rank ? far.rank : 0) |
                             (uncovered.file ? far.file : 0) |
                             (uncovered.up ? far.up : 0) |
                             (uncovered.down ? far.down : 0);
  const Bitboard king_orth = near.orth() | far.orth();
  const Bitboard king_diag = near.diag() | far.diag();
  int without_king = 0;

  // Pieces of ours that block something along these lines.
  const Bitboard front_two = ((single & kRank6) >> 8) & us;
  Axes blocking = slides.axes();
  blocking.file |= front | front_two;

  SquareValues value;
  {
    const auto length = [&]<class Direction>(Direction, Bitboard reached,
                                             Bitboard movers) {
      return SquareValues::length<Direction>((reached & open) | movers, open,
                                             empty);
    };
    value.add(length(rays.east, slides.e, sliders.rank),
              length(rays.west, slides.w, sliders.rank));
    value.add(length(rays.north, slides.n, sliders.file),
              length(rays.south, slides.s, sliders.file));
    value.add(length(rays.northeast, slides.ne, sliders.up),
              length(rays.southwest, slides.sw, sliders.up));
    value.add(length(rays.northwest, slides.nw, sliders.down),
              length(rays.southeast, slides.se, sliders.down));
    // Each defender turns into a recapture. Negated bits keep the sums
    // positive: every enemy square carries an offset of 16.
    value.eight(~slides & them);
    value.eight(~jumps & them);
    value.eight(knight_jumps_into(open) & leapers);
    // Pawn captures appear on every square with an offset of two.
    const Bitboard one = single | (front & us) | (single << 8);
    const Bitboard two = twice | (twice << 8) | (twice << 16) | front_two |
                         (front & us & kRank6 & (empty << 8));
    value.eight({~hit_right, ~hit_left, one, two, (hit_right & us) << 7,
                 (hit_left & us) << 9, 0, 0});
  }

  // Our legal moves.
  const Bitboard threats = attacks.any() | behind_king(attacks, king) |
                           knight_attacks(knights & them) | ring |
                           pawn_attacks(Black, men);
  const Axes lines = line_attacks(king_square, all);
  const Axes pins = lines & attacks.axes();
  const auto [checkers, targets] =
      find_checks(king, lines, orth, diag,
                  (knight_attacks_from(king_square) & knights & them) |
                      (pawn_attacks(White, king) & men),
                  us);

  int total = 0, regular = 0;
  // Pawns move as sets because all of them share one displacement.
  {
    const Bitboard ours = pawns & us;
    const Bitboard fixed = not_from | keep_pawn;
    const Bitboard steps = ((ours & ~(pins.rank | pins.diag())) << 8) & empty;
    const Bitboard one = steps & targets;
    const Bitboard two = ((steps & kRank3) << 8) & empty & targets;
    const Bitboard right =
        north_east_one(ours & ~(pins.orth() | pins.down)) & them & targets;
    const Bitboard left =
        north_west_one(ours & ~(pins.orth() | pins.up)) & them & targets;

    const Bitboard ok = ~(not_to | keep_pawn | kRank8);
    const Bitboard one_ok = one & ok & ~((fixed | blocking.file) << 8);
    const Bitboard two_ok = two & ok & ~((fixed | blocking.file) << 16) &
                            ~(east_one(men) | west_one(men));
    const Bitboard right_ok = right & ok & ~((fixed | blocking.up) << 9);
    const Bitboard left_ok = left & ok & ~((fixed | blocking.down) << 7);

    const int captures = popcount(right_ok) + popcount(left_ok);
    regular += popcount(one_ok | two_ok) + captures;
    total += 16 * captures;
    // A captured pawn that could take ours was counted as losing that capture
    // twice.
    total += popcount((right_ok >> 9) & hit_left) +
             popcount((left_ok >> 7) & hit_right);
    total += value.sum(one_ok >> 8) + value.sum(two_ok >> 16) +
             value.sum(right_ok >> 9) + value.sum(left_ok >> 7);
    total -=
        value.sum(one_ok | two_ok) + value.sum(right_ok) + value.sum(left_ok);

    emit_pawn_moves(one & ~one_ok, 8, MoveQuiet, emit);
    emit_pawn_moves(two & ~two_ok, 16, MoveDoublePush, emit);
    emit_pawn_moves(right & ~right_ok, 9, MoveCapture, emit);
    emit_pawn_moves(left & ~left_ok, 7, MoveCapture, emit);
    if (p.ep_square() != kNoSquare) {
      const Bitboard to = bit(p.ep_square()), taken = to >> 8;
      Bitboard sources = pawn_attacks(Black, to) & ours;
      while (sources) {
        const Bitboard from = sources & -sources;
        const Bitboard after = (all & ~(from | taken)) | to;
        if (((to | taken) & targets) &&
            en_passant_is_safe(king_square, after, orth, diag))
          emit(Move(first_square(from), p.ep_square(), MoveEnPassant));
        sources ^= from;
      }
    }
  }
  const Bitboard blocked = all | threats;
  if (!checkers && (rights & CastleWhiteKing) &&
      !(blocked & (bit(SQ_F1) | bit(SQ_G1))))
    emit(Move(SQ_E1, SQ_G1, MoveKingCastle));
  if (!checkers && (rights & CastleWhiteQueen) &&
      !(blocked & (bit(SQ_C1) | bit(SQ_D1))) && !(all & bit(SQ_B1)))
    emit(Move(SQ_E1, SQ_C1, MoveQueenCastle));

  // Leave out pieces that cannot move. The loop runs as long as the busiest
  // lane needs, and in most positions several pieces are blocked.
  const Axes our_sliders = unpinned_sliders(our_orth, our_diag, pins);
  const Bitboard king_steps = our_ring & ~(us | threats);
  Bitboard pieces = (knights & us & ~pins.any()) | (king_steps ? king : 0) |
                    (our_orth & orth_neighbors(~us)) |
                    (our_diag & diag_neighbors(~us));
  while (pieces) {
    const Bitboard from = pieces & -pieces;
    const int square = first_square(from);
    pieces ^= from;
    const Axes through = lines_through(square);
    Bitboard to =
        slider_moves(from, line_attacks(through, square, all), our_sliders);
    // Destinations and origins that make a move irregular.
    Bitboard bad = not_to, stay = not_from, hard = hard_to;
    if (from & straights)
      bad |= keep_orth, stay |= keep_orth, hard |= king_orth;
    if (from & diagonals)
      bad |= keep_diag, stay |= keep_diag, hard |= king_diag;
    if (from & knights)
      to = knight_attacks_from(square), bad |= keep_knight, stay |= keep_knight,
          hard |= knight_attacks(target_king);
    to &= targets;
    if (from & king)
      to = king_steps, bad |= keep_king, stay |= keep_king;
    Bitboard along = 0;
    if (from & blocking.rank)
      along |= through.rank;
    if (from & blocking.file)
      along |= through.file;
    if (from & blocking.up)
      along |= through.up;
    if (from & blocking.down)
      along |= through.down;

    const Bitboard regular_to = (from & stay) ? 0 : to & ~(bad | along);
    const Bitboard king_to =
        (from & hard_from) ? 0 : to & ~(hard | along | regular_to);
    const Bitboard good = regular_to | king_to;
    without_king += popcount(king_to);
    const int count = popcount(good);
    regular += count;
    total +=
        count * value.at(square) + 16 * popcount(good & them) - value.sum(good);
    total += popcount(good & (((from & hit_left) << 9) |
                              ((from & hit_right) << 7)));
    Bitboard rest = to & ~regular_to;
    while (rest) {
      const int target = pop_first(rest);
      const Move m(square, target,
                   (them & bit(target)) ? MoveCapture : MoveQuiet);
      emit_any(m, bool(king_to >> target & 1));
    }
  }
  return total + regular * pass -
         without_king * (popcount(their_steps) + their_castling);
}

} // namespace gpu_perft
