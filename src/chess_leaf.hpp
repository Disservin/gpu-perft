#pragma once
#include "chess_movegen.hpp"

namespace gpu_perft {

// Sums popcounts through full adders. A full adder is two three-input logic
// operations per word, much cheaper than the population count it replaces.
struct BitCounter {
  Bitboard ones = 0, twos = 0, fours = 0;
  int eights = 0;

  GPU_PERFT_HD_INLINE static Bitboard majority(Bitboard a, Bitboard b,
                                               Bitboard c) {
    return (a & b) | (c & (a | b));
  }
  GPU_PERFT_HD_INLINE Bitboard pair(Bitboard a, Bitboard b) {
    const Bitboard carry = majority(ones, a, b);
    ones ^= a ^ b;
    return carry;
  }
  GPU_PERFT_HD_INLINE Bitboard four(Bitboard a, Bitboard b, Bitboard c,
                                    Bitboard d) {
    const Bitboard x = pair(a, b), y = pair(c, d);
    const Bitboard carry = majority(twos, x, y);
    twos ^= x ^ y;
    return carry;
  }
  GPU_PERFT_HD_INLINE void eight(Bitboard a, Bitboard b, Bitboard c, Bitboard d,
                                 Bitboard e, Bitboard f, Bitboard g,
                                 Bitboard h) {
    const Bitboard x = four(a, b, c, d), y = four(e, f, g, h);
    eights += popcount(majority(fours, x, y));
    fours ^= x ^ y;
  }
  GPU_PERFT_HD_INLINE int total() const {
    return popcount(ones) + 2 * popcount(twos) + 4 * popcount(fours) +
           8 * eights;
  }
};

// Occluded fill along one direction. The empty-square propagators depend only
// on occupancy, so both sides' sliders share them. Two sliders never reach the
// same square in one direction since the nearer one blocks the other. The
// popcount of a fill is therefore the exact number of slider moves.
template <int Shift, Bitboard Wrap> struct Ray {
  Bitboard p1, p2, p4;
  GPU_PERFT_HD_INLINE static Bitboard move(Bitboard b, int n) {
    return Shift * n > 0 ? b << (Shift * n & 63) : b >> (-Shift * n & 63);
  }
  GPU_PERFT_HD_INLINE explicit Ray(Bitboard empty) {
    p1 = empty & Wrap;
    p2 = p1 & move(p1, 1);
    p4 = p2 & move(p2, 2);
  }
  GPU_PERFT_HD_INLINE static Bitboard step(Bitboard b) {
    return move(b, 1) & Wrap;
  }
  // Squares whose next square in this direction belongs to the set.
  GPU_PERFT_HD_INLINE static Bitboard back(Bitboard b) {
    return move(b & Wrap, -1);
  }
  GPU_PERFT_HD_INLINE Bitboard operator()(Bitboard sliders) const {
    sliders |= move(sliders, 1) & p1;
    sliders |= move(sliders, 2) & p2;
    sliders |= move(sliders, 4) & p4;
    return step(sliders);
  }
};

// East is the one direction where a subtraction can carry a whole ray to its
// first blocker. Marking file H as blocked keeps the borrow inside a rank.
// Every source must itself be an occupied square.
GPU_PERFT_HD_INLINE Bitboard east_moves(Bitboard sliders, Bitboard occupied) {
  const Bitboard blockers = occupied | kFileH, movers = sliders & ~kFileH;
  return blockers ^ (blockers - movers - movers);
}

GPU_PERFT_HD_INLINE Bitboard flip_ranks(Bitboard x) {
#ifdef __CUDA_ARCH__
  return (Bitboard(__byte_perm(unsigned(x), 0, 0x0123)) << 32) |
         __byte_perm(unsigned(x >> 32), 0, 0x0123);
#else
  return __builtin_bswap64(x);
#endif
}

// Hyperbola quintessence for lines with at most one square per rank. A byte
// swap reverses them, avoiding the slow bit reversal.
GPU_PERFT_HD_INLINE Bitboard steep_attacks(Bitboard line, Bitboard occupied,
                                           Bitboard origin, Bitboard flipped) {
  const Bitboard blockers = occupied & line;
  return ((blockers - origin) ^ flip_ranks(flip_ranks(blockers) - flipped)) &
         line;
}

GPU_PERFT_HD_INLINE Bitboard rank_attacks(int square, Bitboard occupied) {
  const int base = square & 56;
  const unsigned row = unsigned(occupied >> base) & 255;
  const unsigned origin = 1u << (square & 7);
  const unsigned right = (row & ~origin) | 256;
  unsigned left = row & (origin - 1);
  left |= left >> 1;
  left |= left >> 2;
  left |= left >> 4;
  const unsigned attacks = ((right ^ (right - 2 * origin)) & 255) |
                           ((origin - 1) & ~(left >> 1));
  return Bitboard(attacks) << base;
}

// Counts legal moves for the side on the high ranks ("Black"). The opponent,
// given by `them`, has just moved from the low ranks. This is the orientation
// a move leaves behind, so callers skip mirroring the board for every child.
// Apart from en passant and slider checks the code is free of branches.
GPU_PERFT_HD_INLINE int count_replies(Bitboard a, Bitboard b, Bitboard c,
                                      Bitboard them, unsigned rights,
                                      int ep_square) {
  constexpr Bitboard notA = ~kFileA, notH = ~kFileH, any = ~Bitboard(0);
  const Bitboard all = a | b | c, us = all & ~them, empty = ~all;
  const Bitboard kings = b & c, king = kings & us;
  const Bitboard straights = c & ~b, diagonals = a & (b | c);
  const Bitboard knights = b & ~(a | c), pawns = a & ~(b | c);
  const Bitboard orth = straights & them, diag = diagonals & them;
  const int sq = first_square(king);

  const Ray<-1, notH> west(empty);
  const Ray<8, any> north(empty);
  const Ray<-8, any> south(empty);
  const Ray<9, notA> northeast(empty);
  const Ray<-9, notH> southwest(empty);
  const Ray<7, notH> northwest(empty);
  const Ray<-7, notA> southeast(empty);
  const Bitboard e = east_moves(orth, all), w = west(orth);
  const Bitboard n = north(orth), s = south(orth);
  const Bitboard ne = northeast(diag), sw = southwest(diag);
  const Bitboard nw = northwest(diag), se = southeast(diag);

  // A checking slider also covers the square behind the king.
  const Bitboard behind =
      Ray<1, notA>::step(e & king) | west.step(w & king) | north.step(n & king) |
      south.step(s & king) | northeast.step(ne & king) |
      southwest.step(sw & king) | northwest.step(nw & king) |
      southeast.step(se & king);
  const Bitboard danger = e | w | n | s | ne | sw | nw | se | behind |
                          knight_attacks_parallel(knights & them) |
                          king_attacks_parallel(kings & them) |
                          pawn_attacks_parallel(White, pawns & them);
  const Bitboard steps = king_attacks_parallel(king) & ~(danger | us);

#if defined(__CUDA_ARCH__)
  const Lines lines = g_lines[sq];
  const Bitboard file = lines.file, up = lines.diagonal, down = lines.anti;
  const Bitboard hops = g_knight[sq];
#else
  const Bitboard file = (kFileA << (sq & 7)) & ~king;
  const int shift = ((sq >> 3) - (sq & 7)) * 8;
  constexpr Bitboard mainDiag = 0x8040201008040201ULL;
  const Bitboard up =
      (shift >= 0 ? mainDiag << shift : mainDiag >> -shift) & ~king;
  const Bitboard down = bishop_attacks(sq, 0) & ~up;
  const Bitboard hops = knight_attacks_parallel(king);
#endif
  const Bitboard flipped = flip_ranks(king);
  const Bitboard kh = rank_attacks(sq, all);
  const Bitboard kv = steep_attacks(file, all, king, flipped);
  const Bitboard ku = steep_attacks(up, all, king, flipped);
  const Bitboard kd = steep_attacks(down, all, king, flipped);

  const Bitboard sliders = ((kh | kv) & orth) | ((ku | kd) & diag);
  const Bitboard checkers = sliders | (hops & knights & them) |
                            (pawn_attacks_parallel(Black, king) & pawns & them);
  Bitboard targets = ~us;
  if (checkers)
    targets = (checkers & (checkers - 1)) ? 0 : checkers;
  if (sliders && targets) {
    // Restrict the attacked king line to squares between both pieces.
    const Bitboard line = (kh & sliders)   ? kh
                          : (kv & sliders) ? kv
                          : (ku & sliders) ? ku
                                           : kd;
    const Bitboard between = (sliders - 1) ^ (king - 1);
    targets |= line & between & ~king;
  }

  // Our first blocker on a king line is pinned if an opposing slider attacks
  // it along the same line. Crossing attacks along other lines do not pin.
  const Bitboard ph = kh & (e | w), pv = kv & (n | s);
  const Bitboard pu = ku & (ne | sw), pd = kd & (nw | se);
  const Bitboard ps = ph | pv, px = pu | pd;
  const Bitboard rooks = straights & us & ~px, bishops = diagonals & us & ~ps;
  const Bitboard rh = rooks & ~pv, rv = rooks & ~ph;
  const Bitboard bu = bishops & ~pd, bd = bishops & ~pu;
  const Bitboard leapers = knights & us & ~(ps | px);
  const Bitboard men = pawns & us;

  const Bitboard pushes = ((men & ~(ph | px)) >> 8) & empty;
  const Bitboard single = pushes & targets;
  const Bitboard twice = ((pushes & kRank6) >> 8) & empty & targets;
  const Bitboard takes = them & targets;
  const Bitboard right = south_east_one(men & ~(ps | pu)) & takes;
  const Bitboard left = south_west_one(men & ~(ps | pd)) & takes;

  BitCounter sum;
  sum.eight(east_moves(rh, all) & targets, west(rh) & targets, north(rv) & targets,
            south(rv) & targets, northeast(bu) & targets,
            southwest(bu) & targets, northwest(bd) & targets,
            southeast(bd) & targets);
  constexpr Bitboard notAB = ~(kFileA | (kFileA << 1));
  constexpr Bitboard notGH = ~(kFileH | (kFileH >> 1));
  sum.eight((leapers << 17) & notA & targets, (leapers << 10) & notAB & targets,
            (leapers >> 6) & notAB & targets, (leapers >> 15) & notA & targets,
            (leapers << 15) & notH & targets, (leapers << 6) & notGH & targets,
            (leapers >> 10) & notGH & targets,
            (leapers >> 17) & notH & targets);
  // Single and double pushes land on different ranks.
  const Bitboard carry = sum.pair(single | twice, left);
  const Bitboard carry2 = sum.pair(right, steps);
  int count = sum.total() + 2 * (popcount(carry) + popcount(carry2));
  // Each promotion square stands for four moves.
  count += 3 * popcount(Bitboard((unsigned(single) & 255) |
                                 ((unsigned(left) & 255) << 8) |
                                 ((unsigned(right) & 255) << 16)));

  const Bitboard blocked = all | danger;
  count += !checkers && (rights & CastleBlackKing) && !(blocked >> 61 & 3);
  count += !checkers && (rights & CastleBlackQueen) && !(blocked >> 58 & 3) &&
           !(all >> 57 & 1);

  if (ep_square >= 0) {
    const Bitboard to = bit(ep_square), taken = to << 8;
    Bitboard sources = pawn_attacks_parallel(White, to) & men;
    while (sources) {
      const Bitboard from = sources & -sources;
      const Bitboard after = (all & ~(from | taken)) | to;
      count += ((to | taken) & targets) && !(rook_attacks(sq, after) & orth) &&
               !(bishop_attacks(sq, after) & diag);
      sources ^= from;
    }
  }
  return count;
}
} // namespace gpu_perft
