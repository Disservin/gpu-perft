#pragma once
#include "chess_leaf.hpp"

namespace gpu_perft {

// Counting two plies without making most of the moves.
//
// Let N be the number of replies if the mover ("White", low ranks) passed. A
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

  GPU_PERFT_HD_INLINE static Bitboard full(Bitboard &sum, Bitboard a,
                                           Bitboard b) {
    const Bitboard carry = BitCounter::majority(sum, a, b);
    sum ^= a ^ b;
    return carry;
  }
  GPU_PERFT_HD_INLINE void high(Bitboard carry) {
    Bitboard next = p[3] & carry;
    p[3] ^= carry;
    carry = p[4] & next;
    p[4] ^= next;
    p[5] ^= carry;
  }
  GPU_PERFT_HD_INLINE Bitboard four(Bitboard a, Bitboard b, Bitboard c,
                                    Bitboard d) {
    const Bitboard x = full(p[0], a, b), y = full(p[0], c, d);
    return full(p[1], x, y);
  }
  GPU_PERFT_HD_INLINE void eight(Bitboard a, Bitboard b, Bitboard c, Bitboard d,
                                 Bitboard e, Bitboard f, Bitboard g,
                                 Bitboard h) {
    const Bitboard x = four(a, b, c, d), y = four(e, f, g, h);
    high(full(p[2], x, y));
  }
  struct Length {
    Bitboard b0, b1, b2;
  };
  // Steps available from every square of `mask` in one direction, as binary.
  template <class R>
  GPU_PERFT_HD_INLINE static Length length(Bitboard mask, Bitboard open,
                                           Bitboard empty) {
    const Bitboard hop = R::back(empty);
    const Bitboard n1 = R::back(open), n2 = hop & R::back(n1);
    const Bitboard n3 = hop & R::back(n2), n4 = hop & R::back(n3);
    const Bitboard n5 = hop & R::back(n4), n6 = hop & R::back(n5);
    const Bitboard n7 = hop & R::back(n6);
    // The sets are nested, so parity gives the lowest bit.
    return {(n1 ^ n2 ^ n3 ^ n4 ^ n5 ^ n6 ^ n7) & mask,
            ((n2 & ~n4) | n6) & mask, n4 & mask};
  }
  GPU_PERFT_HD_INLINE void add(Length a, Length b) {
    const Bitboard c0 = full(p[0], a.b0, b.b0);
    Bitboard c1 = full(p[1], a.b1, b.b1);
    const Bitboard d1 = p[1] & c0;
    p[1] ^= c0;
    Bitboard c2 = full(p[2], a.b2, b.b2);
    const Bitboard d2 = full(p[2], c1, d1);
    const Bitboard e = full(p[3], c2, d2);
    const Bitboard f = p[4] & e;
    p[4] ^= e;
    p[5] ^= f;
  }
  GPU_PERFT_HD_INLINE int at(int square) const {
    int v = 0;
    for (int i = 0; i < 6; ++i)
      v |= int(p[i] >> square & 1) << i;
    return v;
  }
  GPU_PERFT_HD_INLINE int sum(Bitboard set) const {
    int v = 0;
    for (int i = 0; i < 6; ++i)
      v += popcount(p[i] & set) << i;
    return v;
  }
};

struct KingLines {
  Bitboard h, v, u, d;
};
struct Compass {
  Bitboard rank, file, up, down;
};
GPU_PERFT_HD_INLINE Compass compass(int sq) {
#if defined(__CUDA_ARCH__)
  const Lines l = g_lines[sq];
  return {l.rank, l.file, l.diagonal, l.anti};
#else
  const Bitboard self = bit(sq);
  const int shift = ((sq >> 3) - (sq & 7)) * 8;
  constexpr Bitboard mainDiag = 0x8040201008040201ULL;
  const Bitboard up = (shift >= 0 ? mainDiag << shift : mainDiag >> -shift);
  return {(kRank1 << (sq & 56)) & ~self, (kFileA << (sq & 7)) & ~self,
          up & ~self, bishop_attacks(sq, 0) & ~up};
#endif
}
GPU_PERFT_HD_INLINE KingLines line_attacks(const Compass &l, int sq,
                                           Bitboard all) {
  const Bitboard origin = bit(sq), flipped = flip_ranks(origin);
  return {rank_attacks(sq, all), steep_attacks(l.file, all, origin, flipped),
          steep_attacks(l.up, all, origin, flipped),
          steep_attacks(l.down, all, origin, flipped)};
}
GPU_PERFT_HD_INLINE Bitboard knight_hops(int sq) {
#if defined(__CUDA_ARCH__)
  return g_knight[sq];
#else
  return knight_attacks_parallel(bit(sq));
#endif
}

// Returns the replies to all regular moves and passes each irregular legal
// move to `emit`. The mover owns the low ranks.
template <class Emit>
GPU_PERFT_HD_INLINE int count_regular(Bitboard a, Bitboard b, Bitboard c,
                                      Bitboard us, unsigned rights,
                                      int ep_square, Emit &&emit) {
  constexpr Bitboard notA = ~kFileA, notH = ~kFileH, any = ~Bitboard(0);
  const Bitboard all = a | b | c, them = all & ~us, empty = ~all;
  const Bitboard kings = b & c, king = kings & us, target_king = kings & them;
  const Bitboard straights = c & ~b, diagonals = a & (b | c);
  const Bitboard knights = b & ~(a | c), pawns = a & ~(b | c);
  const int sq = first_square(king), tsq = first_square(target_king);

  using E = Ray<1, notA>;
  using W = Ray<-1, notH>;
  using N = Ray<8, any>;
  using S = Ray<-8, any>;
  using NE = Ray<9, notA>;
  using SW = Ray<-9, notH>;
  using NW = Ray<7, notH>;
  using SE = Ray<-7, notA>;
  const E east(empty);
  const W west(empty);
  const N north(empty);
  const S south(empty);
  const NE northeast(empty);
  const SW southwest(empty);
  const NW northwest(empty);
  const SE southeast(empty);

  // Our attacks, seen from the opposing king.
  const Bitboard our_orth = straights & us, our_diag = diagonals & us;
  const Bitboard our_h = east_moves(our_orth, all) | west(our_orth);
  const Bitboard our_v = north(our_orth) | south(our_orth);
  const Bitboard our_u = northeast(our_diag) | southwest(our_diag);
  const Bitboard our_d = northwest(our_diag) | southeast(our_diag);
  const Bitboard cover_orth = our_h | our_v, cover_diag = our_u | our_d;
  const Compass tl = compass(tsq);
  const KingLines near = line_attacks(tl, tsq, all);
  const Bitboard tph = near.h & our_h, tpv = near.v & our_v;
  const Bitboard tpu = near.u & our_u, tpd = near.d & our_d;
  const Bitboard tps = tph | tpv, tpx = tpu | tpd;
  // Lines of the opposing king continued through its first blockers.
  const KingLines far =
      line_attacks(tl, tsq, all & ~(near.h | near.v | near.u | near.d));
  const Bitboard far_orth = far.h | far.v, far_diag = far.u | far.d;

  // Opposing pieces and how they may move if we pass.
  const Bitboard rooks = straights & them & ~tpx;
  const Bitboard bishops = diagonals & them & ~tps;
  const Bitboard rh = rooks & ~tpv, rv = rooks & ~tph;
  const Bitboard bu = bishops & ~tpd, bd = bishops & ~tpu;
  const Bitboard leapers = knights & them & ~(tps | tpx);
  const Bitboard men = pawns & them;
  // Attacks of all opposing sliders, needed for our own king and pins.
  const Bitboard orth = straights & them, diag = diagonals & them;
  const Bitboard xe = east_moves(orth, all), xw = west(orth);
  const Bitboard xn = north(orth), xs = south(orth);
  const Bitboard xne = northeast(diag), xsw = southwest(diag);
  const Bitboard xnw = northwest(diag), xse = southeast(diag);
  // The same without moves that a pin forbids.
  Bitboard e = xe, w = xw, n = xn, s = xs, ne = xne, sw = xsw, nw = xnw,
           se = xse;
  if ((tps | tpx) & (orth | diag)) {
    e = east_moves(rh, all), w = west(rh), n = north(rv), s = south(rv);
    ne = northeast(bu), sw = southwest(bu);
    nw = northwest(bd), se = southeast(bd);
  }
  const Bitboard pushers = men & ~(tph | tpx);
  const Bitboard front = pushers >> 8, single = front & empty;
  const Bitboard twice = ((single & kRank6) >> 8) & empty;
  const Bitboard hit_right = south_east_one(men & ~(tps | tpu));
  const Bitboard hit_left = south_west_one(men & ~(tps | tpd));
  constexpr Bitboard notAB = ~(kFileA | (kFileA << 1));
  constexpr Bitboard notGH = ~(kFileH | (kFileH >> 1));
  const Bitboard k1 = (leapers << 17) & notA, k2 = (leapers << 10) & notAB;
  const Bitboard k3 = (leapers >> 6) & notAB, k4 = (leapers >> 15) & notA;
  const Bitboard k5 = (leapers << 15) & notH, k6 = (leapers << 6) & notGH;
  const Bitboard k7 = (leapers >> 10) & notGH, k8 = (leapers >> 17) & notH;

  const Bitboard open = ~them;
  const Bitboard ring = king_attacks_parallel(target_king);
  const Bitboard ring_of_king = king_attacks_parallel(king);
  const Bitboard danger = cover_orth | cover_diag |
                          knight_attacks_parallel(knights & us) |
                          ring_of_king |
                          pawn_attacks_parallel(White, pawns & us);
  int pass;
  {
    BitCounter sum;
    sum.eight(e & open, w & open, n & open, s & open, ne & open, sw & open,
              nw & open, se & open);
    sum.eight(k1 & open, k2 & open, k3 & open, k4 & open, k5 & open, k6 & open,
              k7 & open, k8 & open);
    const Bitboard x = sum.pair(single | twice, hit_left & us);
    const Bitboard y = sum.pair(hit_right & us, ring & ~(danger | them));
    pass = sum.total() + 2 * (popcount(x) + popcount(y));
    pass += 3 * popcount(Bitboard((unsigned(single) & 255) |
                                  ((unsigned(hit_left & us) & 255) << 8) |
                                  ((unsigned(hit_right & us) & 255) << 16)));
    const Bitboard blocked = all | danger;
    pass += (rights & CastleBlackKing) && !(blocked >> 61 & 3);
    pass += (rights & CastleBlackQueen) && !(blocked >> 58 & 3) &&
            !(all >> 57 & 1);
  }

  // Squares the opposing king may enter now or after a capture next to it.
  Bitboard zone = ring & open;
  Bitboard avoid = ring;
  if (rights & CastleBlackKing) {
    avoid |= bit(SQ_H8);
    if (!(them >> 61 & 3))
      zone |= Bitboard(0x60) << 56;
  }
  if (rights & CastleBlackQueen) {
    avoid |= bit(SQ_A8);
    if (!(them >> 57 & 7))
      zone |= Bitboard(0x0e) << 56;
  }
  const Bitboard zone_orth =
      east(zone) | west(zone) | north(zone) | south(zone);
  const Bitboard zone_diag = northeast(zone) | southwest(zone) |
                             northwest(zone) | southeast(zone);
  // Pawns about to promote count four moves per square. Leave them alone.
  const Bitboard last = men & kRank2;
  const Bitboard promoting =
      last | (last >> 8) | south_east_one(last) | south_west_one(last);
  const Bitboard shared = zone | promoting | (zone_orth & cover_orth) |
                          (zone_diag & cover_diag);
  const Bitboard pin_lines = (tph ? far.h : 0) | (tpv ? far.v : 0) |
                             (tpu ? far.u : 0) | (tpd ? far.d : 0);
  const Bitboard not_to = shared | avoid | pin_lines;
  // Leaving a king line can uncover a check, or pin the piece behind.
  const Bitboard not_from =
      shared | ((far.h & our_h) ? far.h : 0) | ((far.v & our_v) ? far.v : 0) |
      ((far.u & our_u) ? far.u : 0) | ((far.d & our_d) ? far.d : 0);
  const Bitboard keep_orth = zone_orth | far_orth;
  const Bitboard keep_diag = zone_diag | far_diag;
  const Bitboard keep_knight = knight_attacks_parallel(zone | target_king);
  const Bitboard keep_pawn = pawn_attacks_parallel(Black, zone | target_king);
  const Bitboard keep_king = king_attacks_parallel(zone);

  // Pieces of ours that block something along these lines.
  const Bitboard front_two = ((single & kRank6) >> 8) & us;
  const Bitboard line_h = e | w;
  const Bitboard line_v = n | s | front | front_two;
  const Bitboard line_u = ne | sw | hit_left;
  const Bitboard line_d = nw | se | hit_right;

  SquareValues value;
  {
    using L = SquareValues;
    value.add(L::length<E>((e & open) | rh, open, empty),
              L::length<W>((w & open) | rh, open, empty));
    value.add(L::length<N>((n & open) | rv, open, empty),
              L::length<S>((s & open) | rv, open, empty));
    value.add(L::length<NE>((ne & open) | bu, open, empty),
              L::length<SW>((sw & open) | bu, open, empty));
    value.add(L::length<NW>((nw & open) | bd, open, empty),
              L::length<SE>((se & open) | bd, open, empty));
    // Each defender turns into a recapture. Negated bits keep the sums
    // positive: every enemy square carries an offset of 16.
    value.eight(them & ~e, them & ~w, them & ~n, them & ~s, them & ~ne,
                them & ~sw, them & ~nw, them & ~se);
    value.eight(them & ~k1, them & ~k2, them & ~k3, them & ~k4, them & ~k5,
                them & ~k6, them & ~k7, them & ~k8);
    const Bitboard hops = open;
    value.eight(leapers & ((hops & notA) >> 17), leapers & ((hops & notAB) >> 10),
                leapers & ((hops & notAB) << 6), leapers & ((hops & notA) << 15),
                leapers & ((hops & notH) >> 15), leapers & ((hops & notGH) >> 6),
                leapers & ((hops & notGH) << 10),
                leapers & ((hops & notH) << 17));
    // Pawn captures appear on every square with an offset of two.
    const Bitboard one = single | (front & us) | (single << 8);
    const Bitboard two = twice | (twice << 8) | (twice << 16) | front_two |
                         (front & us & kRank6 & (empty << 8));
    value.eight(~hit_right, ~hit_left, one, two, (hit_right & us) << 7,
                (hit_left & us) << 9, 0, 0);
  }

  // Our legal moves.
  const Bitboard behind =
      E::step(xe & king) | W::step(xw & king) | N::step(xn & king) |
      S::step(xs & king) | NE::step(xne & king) | SW::step(xsw & king) |
      NW::step(xnw & king) | SE::step(xse & king);
  const Bitboard threats = xe | xw | xn | xs | xne | xsw | xnw | xse | behind |
                           knight_attacks_parallel(knights & them) | ring |
                           pawn_attacks_parallel(Black, men);
  const KingLines own = line_attacks(compass(sq), sq, all);
  const Bitboard sliders = ((own.h | own.v) & orth) | ((own.u | own.d) & diag);
  const Bitboard checkers = sliders | (knight_hops(sq) & knights & them) |
                            (pawn_attacks_parallel(White, king) & men);
  Bitboard targets = ~us;
  if (checkers)
    targets = (checkers & (checkers - 1)) ? 0 : checkers;
  if (sliders && targets) {
    const Bitboard line = (own.h & sliders)   ? own.h
                          : (own.v & sliders) ? own.v
                          : (own.u & sliders) ? own.u
                                              : own.d;
    targets |= line & ((sliders - 1) ^ (king - 1)) & ~king;
  }
  const Bitboard ph = own.h & (xe | xw), pv = own.v & (xn | xs);
  const Bitboard pu = own.u & (xne | xsw), pd = own.d & (xnw | xse);
  const Bitboard ps = ph | pv, px = pu | pd;

  int total = 0, regular = 0;
  // Pawns move as sets because all of them share one displacement.
  {
    const Bitboard men_ = pawns & us;
    const Bitboard fixed = not_from | keep_pawn;
    const Bitboard steps = ((men_ & ~(ph | px)) << 8) & empty;
    const Bitboard one = steps & targets;
    const Bitboard two = ((steps & kRank3) << 8) & empty & targets;
    const Bitboard right = north_east_one(men_ & ~(ps | pd)) & them & targets;
    const Bitboard left = north_west_one(men_ & ~(ps | pu)) & them & targets;
    const Bitboard ok = ~(not_to | keep_pawn | kRank8);
    const Bitboard one_ok = one & ok & ~((fixed | line_v) << 8);
    const Bitboard two_ok = two & ok & ~((fixed | line_v) << 16) &
                            ~(east_one(men) | west_one(men));
    const Bitboard right_ok = right & ok & ~((fixed | line_u) << 9);
    const Bitboard left_ok = left & ok & ~((fixed | line_d) << 7);
    regular += popcount(one_ok | two_ok) +
               popcount(right_ok) + popcount(left_ok);
    total += 16 * (popcount(right_ok) + popcount(left_ok));
    total += value.sum(one_ok >> 8) + value.sum(two_ok >> 16) +
             value.sum(right_ok >> 9) + value.sum(left_ok >> 7);
    total -= value.sum(one_ok | two_ok) + value.sum(right_ok) +
             value.sum(left_ok);
    const auto send = [&](Bitboard set, int back, MoveKind kind) {
      while (set) {
        const int to = pop_lsb(set);
        const unsigned move = unsigned(to - back) | (to << 6);
        if (to >= 56) {
          const unsigned first =
              kind == MoveCapture ? MovePromoCaptureKnight : MovePromoKnight;
          for (unsigned i = 0; i < 4; ++i)
            emit(Move(move | ((first + i) << 12)));
        } else
          emit(Move(move | (unsigned(kind) << 12)));
      }
    };
    send(one & ~one_ok, 8, MoveQuiet);
    send(two & ~two_ok, 16, MoveDoublePush);
    send(right & ~right_ok, 9, MoveCapture);
    send(left & ~left_ok, 7, MoveCapture);
    if (ep_square >= 0) {
      const Bitboard to = bit(ep_square), taken = to >> 8;
      Bitboard sources = pawn_attacks_parallel(Black, to) & men_;
      while (sources) {
        const Bitboard from = sources & -sources;
        const Bitboard after = (all & ~(from | taken)) | to;
        if (((to | taken) & targets) && !(rook_attacks(sq, after) & orth) &&
            !(bishop_attacks(sq, after) & diag))
          emit(Move(first_square(from) | (ep_square << 6) |
                    (MoveEnPassant << 12)));
        sources ^= from;
      }
    }
  }
  const Bitboard blocked = all | threats;
  if (!checkers && (rights & CastleWhiteKing) && !(blocked & 0x60))
    emit(Move::encode(SQ_E1, SQ_G1, KingCastle));
  if (!checkers && (rights & CastleWhiteQueen) && !(blocked & 0xc) &&
      !(all & 2))
    emit(Move::encode(SQ_E1, SQ_C1, QueenCastle));

  // Leave out pieces that cannot move. The loop runs as long as the busiest
  // lane needs, and in most positions several pieces are blocked.
  const Bitboard free = ~us;
  const Bitboard king_steps = ring_of_king & ~(us | threats);
  Bitboard pieces =
      (knights & us & ~(ps | px)) | (king_steps ? king : 0) |
      (our_orth &
       (E::back(free) | W::back(free) | N::back(free) | S::back(free))) |
      (our_diag &
       (NE::back(free) | SW::back(free) | NW::back(free) | SE::back(free)));
  while (pieces) {
    const Bitboard from = pieces & -pieces;
    const int square = first_square(from);
    pieces ^= from;
    const Compass l = compass(square);
    const KingLines hit = line_attacks(l, square, all);
    Bitboard orth_to = hit.h | hit.v, diag_to = hit.u | hit.d;
    if (from & ps)
      orth_to = (from & ph) ? hit.h : hit.v, diag_to = 0;
    if (from & px)
      diag_to = (from & pu) ? hit.u : hit.d, orth_to = 0;
    Bitboard to = 0, bad = not_to, stay = not_from;
    if (from & straights)
      to |= orth_to, bad |= keep_orth, stay |= keep_orth;
    if (from & diagonals)
      to |= diag_to, bad |= keep_diag, stay |= keep_diag;
    if (from & knights)
      to = knight_hops(square), bad |= keep_knight, stay |= keep_knight;
    to &= targets;
    if (from & king) {
      to = king_steps;
      bad |= keep_king, stay |= keep_king;
    }
    if (from & line_h)
      bad |= l.rank;
    if (from & line_v)
      bad |= l.file;
    if (from & line_u)
      bad |= l.up;
    if (from & line_d)
      bad |= l.down;
    const Bitboard good = (from & stay) ? 0 : to & ~bad;
    const int count = popcount(good);
    regular += count;
    total += count * value.at(square) + 16 * popcount(good & them) -
             value.sum(good);
    Bitboard rest = to & ~good;
    while (rest) {
      const Bitboard dst = rest & -rest;
      emit(Move(square | (first_square(dst) << 6) |
                ((dst & them) ? unsigned(MoveCapture) << 12 : 0)));
      rest ^= dst;
    }
  }
  return total + regular * pass;
}
} // namespace gpu_perft
