#pragma once

#include "chess_bitops.hpp"

namespace gpu_perft {

// One set for each line through a square. "Up" is the direction of a1-h8 and
// "down" that of a8-h1.
struct Axes {
  Bitboard rank, file, up, down;

  GPU_PERFT_HD_INLINE Bitboard orth() const { return rank | file; }
  GPU_PERFT_HD_INLINE Bitboard diag() const { return up | down; }
  GPU_PERFT_HD_INLINE Bitboard any() const { return orth() | diag(); }
  GPU_PERFT_HD_INLINE Axes operator&(const Axes &o) const {
    return {rank & o.rank, file & o.file, up & o.up, down & o.down};
  }
};

// One set for each direction of a slider, or for each jump of a knight. Pieces
// moving the same way never share a destination, so counting the bits of all
// sets counts moves.
struct EightWays {
  Bitboard e, w, n, s, ne, sw, nw, se;

  GPU_PERFT_HD_INLINE Bitboard any() const { return axes().any(); }
  GPU_PERFT_HD_INLINE Axes axes() const {
    return {e | w, n | s, ne | sw, nw | se};
  }
  GPU_PERFT_HD_INLINE EightWays operator&(Bitboard m) const {
    return {e & m, w & m, n & m, s & m, ne & m, sw & m, nw & m, se & m};
  }
  GPU_PERFT_HD_INLINE EightWays operator~() const {
    return {~e, ~w, ~n, ~s, ~ne, ~sw, ~nw, ~se};
  }
};

// Leapers

GPU_PERFT_HD_INLINE EightWays knight_jumps(Bitboard knights) {
  return {(knights << 17) & kNotA,  (knights << 10) & kNotAB,
          (knights >> 6) & kNotAB,  (knights >> 15) & kNotA,
          (knights << 15) & kNotH,  (knights << 6) & kNotGH,
          (knights >> 10) & kNotGH, (knights >> 17) & kNotH};
}

// Knights whose jump in each of these directions lands in the set.
GPU_PERFT_HD_INLINE EightWays knight_jumps_into(Bitboard set) {
  return {(set & kNotA) >> 17,  (set & kNotAB) >> 10, (set & kNotAB) << 6,
          (set & kNotA) << 15,  (set & kNotH) >> 15,  (set & kNotGH) >> 6,
          (set & kNotGH) << 10, (set & kNotH) << 17};
}

GPU_PERFT_HD_INLINE constexpr Bitboard knight_attacks(Bitboard knights) {
  const Bitboard one = east_one(knights) | west_one(knights);
  const Bitboard two = ((knights << 2) & kNotAB) | ((knights >> 2) & kNotGH);
  return (one << 16) | (one >> 16) | (two << 8) | (two >> 8);
}

GPU_PERFT_HD_INLINE Bitboard king_attacks(Bitboard kings) {
  const Bitboard sides = east_one(kings) | west_one(kings);
  const Bitboard row = kings | sides;
  return sides | (row << 8) | (row >> 8);
}

GPU_PERFT_HD_INLINE Bitboard pawn_attacks(Color color, Bitboard pawns) {
  return color == White ? north_east_one(pawns) | north_west_one(pawns)
                        : south_east_one(pawns) | south_west_one(pawns);
}

// Attacks of whole sets of sliders

// Occluded fill along one direction. The empty-square propagators depend only
// on occupancy, so both sides' sliders share them. Two sliders never reach the
// same square in one direction since the nearer one blocks the other.
template <int Shift, Bitboard Wrap> struct Ray {
  Bitboard p1, p2, p4;

  GPU_PERFT_HD_INLINE explicit Ray(Bitboard empty) {
    p1 = empty & Wrap;
    p2 = p1 & move(p1, 1);
    p4 = p2 & move(p2, 2);
  }
  GPU_PERFT_HD_INLINE static Bitboard move(Bitboard set, int n) {
    return Shift * n > 0 ? set << (Shift * n & 63) : set >> (-Shift * n & 63);
  }
  GPU_PERFT_HD_INLINE static Bitboard step(Bitboard set) {
    return move(set, 1) & Wrap;
  }
  // Squares whose next square in this direction belongs to the set.
  GPU_PERFT_HD_INLINE static Bitboard back(Bitboard set) {
    return move(set & Wrap, -1);
  }
  GPU_PERFT_HD_INLINE Bitboard operator()(Bitboard sliders) const {
    sliders |= move(sliders, 1) & p1;
    sliders |= move(sliders, 2) & p2;
    sliders |= move(sliders, 4) & p4;
    return step(sliders);
  }
};

using East = Ray<1, kNotA>;
using West = Ray<-1, kNotH>;
using North = Ray<8, kAnywhere>;
using South = Ray<-8, kAnywhere>;
using NorthEast = Ray<9, kNotA>;
using SouthWest = Ray<-9, kNotH>;
using NorthWest = Ray<7, kNotH>;
using SouthEast = Ray<-7, kNotA>;

// East is the one direction where a subtraction can carry a whole ray to its
// first blocker. Marking file H as blocked keeps the borrow inside a rank.
// Every source must itself be an occupied square.
GPU_PERFT_HD_INLINE Bitboard east_moves(Bitboard sliders, Bitboard occupied) {
  const Bitboard blockers = occupied | kFileH, movers = sliders & ~kFileH;
  return blockers ^ (blockers - movers - movers);
}

struct Rays {
  Bitboard empty;
  East east{empty};
  West west{empty};
  North north{empty};
  South south{empty};
  NorthEast northeast{empty};
  SouthWest southwest{empty};
  NorthWest northwest{empty};
  SouthEast southeast{empty};

  GPU_PERFT_HD_INLINE explicit Rays(Bitboard empty) : empty(empty) {}

  // Attacks of the pieces that may slide along each axis.
  GPU_PERFT_HD_INLINE EightWays attacks(const Axes &sliders) const {
    return {east_moves(sliders.rank, ~empty),
            west(sliders.rank),
            north(sliders.file),
            south(sliders.file),
            northeast(sliders.up),
            southwest(sliders.up),
            northwest(sliders.down),
            southeast(sliders.down)};
  }
  // Squares seen from any set, which may contain empty squares.
  GPU_PERFT_HD_INLINE Bitboard orth(Bitboard set) const {
    return east(set) | west(set) | north(set) | south(set);
  }
  GPU_PERFT_HD_INLINE Bitboard diag(Bitboard set) const {
    return northeast(set) | southwest(set) | northwest(set) | southeast(set);
  }
};

// Pieces that have a neighbor in `set` along one of their directions.
GPU_PERFT_HD_INLINE Bitboard orth_neighbors(Bitboard set) {
  return East::back(set) | West::back(set) | North::back(set) |
         South::back(set);
}
GPU_PERFT_HD_INLINE Bitboard diag_neighbors(Bitboard set) {
  return NorthEast::back(set) | SouthWest::back(set) | NorthWest::back(set) |
         SouthEast::back(set);
}

// Attacks from a single square

struct SquareTables {
  Axes lines[64]{}; // without the square itself
  Bitboard knight[64]{};
};

constexpr SquareTables make_square_tables() {
  SquareTables tables;
  for (int i = 0; i < 64; ++i) {
    Axes &lines = tables.lines[i];
    tables.knight[i] = knight_attacks(bit(i));
    for (int j = 0; j < 64; ++j) {
      const int dx = file_of(j) - file_of(i), dy = rank_of(j) - rank_of(i);
      if (i == j)
        continue;
      if (!dy)
        lines.rank |= bit(j);
      if (!dx)
        lines.file |= bit(j);
      if (dx == dy)
        lines.up |= bit(j);
      if (dx == -dy)
        lines.down |= bit(j);
    }
  }
  return tables;
}

inline constexpr SquareTables host_tables = make_square_tables();
#if defined(__CUDACC__)
// The engine has a single CUDA translation unit, which owns this copy.
static __device__ const SquareTables device_tables = make_square_tables();
#endif

GPU_PERFT_HD_INLINE const SquareTables &square_tables() {
#if defined(__CUDA_ARCH__)
  return device_tables;
#else
  return host_tables;
#endif
}

GPU_PERFT_HD_INLINE Axes lines_through(int square) {
  return square_tables().lines[square];
}
GPU_PERFT_HD_INLINE Bitboard knight_attacks_from(int square) {
  return square_tables().knight[square];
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
  const unsigned attacks =
      ((right ^ (right - 2 * origin)) & 255) | ((origin - 1) & ~(left >> 1));
  return Bitboard(attacks) << base;
}

GPU_PERFT_HD_INLINE Axes line_attacks(const Axes &lines, int square,
                                      Bitboard occupied) {
  const Bitboard origin = bit(square), flipped = flip_ranks(origin);
  return {rank_attacks(square, occupied),
          steep_attacks(lines.file, occupied, origin, flipped),
          steep_attacks(lines.up, occupied, origin, flipped),
          steep_attacks(lines.down, occupied, origin, flipped)};
}
GPU_PERFT_HD_INLINE Axes line_attacks(int square, Bitboard occupied) {
  return line_attacks(lines_through(square), square, occupied);
}

// King safety. `lines` are the line attacks of the king and `attacks` those of
// the opposing sliders. Our first blocker on a line of the king is pinned if a
// slider attacks it along the same line, so `lines & attacks.axes()` holds the
// pinned pieces by the axis they are confined to.

// Sliders by the axes along which their pins let them move.
GPU_PERFT_HD_INLINE Axes unpinned_sliders(Bitboard straights,
                                          Bitboard diagonals,
                                          const Axes &pins) {
  const Bitboard rooks = straights & ~pins.diag();
  const Bitboard bishops = diagonals & ~pins.orth();
  return {rooks & ~pins.file, rooks & ~pins.rank, bishops & ~pins.down,
          bishops & ~pins.up};
}

// Destinations of the slider on `origin`, given its line attacks and the
// result of unpinned_sliders.
GPU_PERFT_HD_INLINE Bitboard slider_moves(Bitboard origin, const Axes &reach,
                                          const Axes &sliders) {
  return ((sliders.rank & origin) ? reach.rank : 0) |
         ((sliders.file & origin) ? reach.file : 0) |
         ((sliders.up & origin) ? reach.up : 0) |
         ((sliders.down & origin) ? reach.down : 0);
}

// A checking slider also covers the square behind the king.
GPU_PERFT_HD_INLINE Bitboard behind_king(const EightWays &attacks,
                                         Bitboard king) {
  return East::step(attacks.e & king) | West::step(attacks.w & king) |
         North::step(attacks.n & king) | South::step(attacks.s & king) |
         NorthEast::step(attacks.ne & king) |
         SouthWest::step(attacks.sw & king) |
         NorthWest::step(attacks.nw & king) |
         SouthEast::step(attacks.se & king);
}

struct Checks {
  Bitboard checkers;
  // Squares where a piece other than the king may arrive.
  Bitboard targets;
};

GPU_PERFT_HD_INLINE Checks find_checks(Bitboard king, const Axes &lines,
                                       Bitboard orth, Bitboard diag,
                                       Bitboard leapers, Bitboard us) {
  const Bitboard sliders = (lines.orth() & orth) | (lines.diag() & diag);
  const Bitboard checkers = sliders | leapers;
  Bitboard targets = ~us;
  if (checkers)
    targets = (checkers & (checkers - 1)) ? 0 : checkers;
  if (sliders && targets) {
    // Restrict the attacked king line to squares between both pieces.
    const Bitboard line = (lines.rank & sliders)   ? lines.rank
                          : (lines.file & sliders) ? lines.file
                          : (lines.up & sliders)   ? lines.up
                                                   : lines.down;
    targets |= line & ((sliders - 1) ^ (king - 1)) & ~king;
  }
  return {checkers, targets};
}

// Whether a king is safe from sliders once an en passant capture has removed
// two pawns from their squares and placed one on another.
GPU_PERFT_HD_INLINE bool en_passant_is_safe(int king, Bitboard occupied,
                                            Bitboard orth, Bitboard diag) {
  const Axes lines = line_attacks(king, occupied);
  return !(lines.orth() & orth) && !(lines.diag() & diag);
}

} // namespace gpu_perft
