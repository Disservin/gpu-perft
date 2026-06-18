#pragma once

#include "chess_bitops.hpp"
#include "chess_sliders.hpp"

namespace gpu_perft {

GPU_PERFT_HD_INLINE Bitboard knight_attacks_parallel(Bitboard knights) {
  Bitboard l1 = (knights >> 1) & 0x7F7F7F7F7F7F7F7FULL;
  Bitboard l2 = (knights >> 2) & 0x3F3F3F3F3F3F3F3FULL;
  Bitboard r1 = (knights << 1) & 0xFEFEFEFEFEFEFEFEULL;
  Bitboard r2 = (knights << 2) & 0xFCFCFCFCFCFCFCFCULL;
  Bitboard h1 = l1 | r1;
  Bitboard h2 = l2 | r2;
  return (h1 << 16) | (h1 >> 16) | (h2 << 8) | (h2 >> 8);
}

GPU_PERFT_HD_INLINE Bitboard king_attacks_parallel(Bitboard kings) {
  Bitboard attacks = east_one(kings) | west_one(kings);
  kings |= attacks;
  attacks |= north_one(kings) | south_one(kings);
  return attacks;
}

GPU_PERFT_HD_INLINE Bitboard pawn_attacks_parallel(Color color, Bitboard pawns) {
  if (color == White) {
    return north_east_one(pawns) | north_west_one(pawns);
  }
  return south_east_one(pawns) | south_west_one(pawns);
}

GPU_PERFT_HD_INLINE Bitboard north_attacks(Bitboard gen, Bitboard pro) {
  gen |= (gen << 8) & pro;
  pro &= (pro << 8);
  gen |= (gen << 16) & pro;
  pro &= (pro << 16);
  gen |= (gen << 32) & pro;
  return gen << 8;
}

GPU_PERFT_HD_INLINE Bitboard south_attacks(Bitboard gen, Bitboard pro) {
  gen |= (gen >> 8) & pro;
  pro &= (pro >> 8);
  gen |= (gen >> 16) & pro;
  pro &= (pro >> 16);
  gen |= (gen >> 32) & pro;
  return gen >> 8;
}

GPU_PERFT_HD_INLINE Bitboard east_attacks(Bitboard gen, Bitboard pro) {
  pro &= ~kFileA;
  gen |= (gen << 1) & pro;
  pro &= (pro << 1);
  gen |= (gen << 2) & pro;
  pro &= (pro << 2);
  gen |= (gen << 3) & pro;
  return (gen << 1) & ~kFileA;
}

GPU_PERFT_HD_INLINE Bitboard west_attacks(Bitboard gen, Bitboard pro) {
  pro &= ~kFileH;
  gen |= (gen >> 1) & pro;
  pro &= (pro >> 1);
  gen |= (gen >> 2) & pro;
  pro &= (pro >> 2);
  gen |= (gen >> 3) & pro;
  return (gen >> 1) & ~kFileH;
}

GPU_PERFT_HD_INLINE Bitboard north_east_attacks(Bitboard gen, Bitboard pro) {
  pro &= ~kFileA;
  gen |= (gen << 9) & pro;
  pro &= (pro << 9);
  gen |= (gen << 18) & pro;
  pro &= (pro << 18);
  gen |= (gen << 36) & pro;
  return (gen << 9) & ~kFileA;
}

GPU_PERFT_HD_INLINE Bitboard north_west_attacks(Bitboard gen, Bitboard pro) {
  pro &= ~kFileH;
  gen |= (gen << 7) & pro;
  pro &= (pro << 7);
  gen |= (gen << 14) & pro;
  pro &= (pro << 14);
  gen |= (gen << 28) & pro;
  return (gen << 7) & ~kFileH;
}

GPU_PERFT_HD_INLINE Bitboard south_east_attacks(Bitboard gen, Bitboard pro) {
  pro &= ~kFileA;
  gen |= (gen >> 7) & pro;
  pro &= (pro >> 7);
  gen |= (gen >> 14) & pro;
  pro &= (pro >> 14);
  gen |= (gen >> 28) & pro;
  return (gen >> 7) & ~kFileA;
}

GPU_PERFT_HD_INLINE Bitboard south_west_attacks(Bitboard gen, Bitboard pro) {
  pro &= ~kFileH;
  gen |= (gen >> 9) & pro;
  pro &= (pro >> 9);
  gen |= (gen >> 18) & pro;
  pro &= (pro >> 18);
  gen |= (gen >> 36) & pro;
  return (gen >> 9) & ~kFileH;
}

GPU_PERFT_HD_INLINE Bitboard kogge_stone_bishop_attacks(Bitboard bishops, Bitboard empty) {
  return north_east_attacks(bishops, empty) | north_west_attacks(bishops, empty) |
         south_east_attacks(bishops, empty) | south_west_attacks(bishops, empty);
}

GPU_PERFT_HD_INLINE Bitboard kogge_stone_rook_attacks(Bitboard rooks, Bitboard empty) {
  return north_attacks(rooks, empty) | south_attacks(rooks, empty) |
         east_attacks(rooks, empty) | west_attacks(rooks, empty);
}

GPU_PERFT_HD_INLINE Bitboard kogge_stone_queen_attacks(Bitboard queens, Bitboard empty) {
  return kogge_stone_rook_attacks(queens, empty) | kogge_stone_bishop_attacks(queens, empty);
}

GPU_PERFT_HD_INLINE Bitboard bishop_attacks_fast(int square, Bitboard occupied) {
#if defined(__CUDA_ARCH__)
  return kogge_stone_bishop_attacks(bit(square), ~occupied);
#else
  return bishop_attacks(square, occupied);
#endif
}

GPU_PERFT_HD_INLINE Bitboard rook_attacks_fast(int square, Bitboard occupied) {
#if defined(__CUDA_ARCH__)
  return kogge_stone_rook_attacks(bit(square), ~occupied);
#else
  return rook_attacks(square, occupied);
#endif
}

GPU_PERFT_HD_INLINE Bitboard queen_attacks_fast(int square, Bitboard occupied) {
#if defined(__CUDA_ARCH__)
  return kogge_stone_queen_attacks(bit(square), ~occupied);
#else
  return queen_attacks(square, occupied);
#endif
}

GPU_PERFT_HD_INLINE Bitboard multi_bishop_attacks(Bitboard bishops, Bitboard occupied) {
#if defined(__CUDA_ARCH__)
  return kogge_stone_bishop_attacks(bishops, ~occupied);
#else
  Bitboard attacks = 0;
  while (bishops) {
    attacks |= bishop_attacks(pop_lsb(bishops), occupied);
  }
  return attacks;
#endif
}

GPU_PERFT_HD_INLINE Bitboard multi_rook_attacks(Bitboard rooks, Bitboard occupied) {
#if defined(__CUDA_ARCH__)
  return kogge_stone_rook_attacks(rooks, ~occupied);
#else
  Bitboard attacks = 0;
  while (rooks) {
    attacks |= rook_attacks(pop_lsb(rooks), occupied);
  }
  return attacks;
#endif
}

GPU_PERFT_HD_INLINE Bitboard multi_queen_attacks(Bitboard queens, Bitboard occupied) {
#if defined(__CUDA_ARCH__)
  return kogge_stone_queen_attacks(queens, ~occupied);
#else
  Bitboard attacks = 0;
  while (queens) {
    attacks |= queen_attacks(pop_lsb(queens), occupied);
  }
  return attacks;
#endif
}

GPU_PERFT_HD_INLINE Bitboard squares_between(int sq1, int sq2) {
  const Bitboard m1 = 0xFFFFFFFFFFFFFFFFULL;
  const Bitboard a2a7 = 0x0001010101010100ULL;
  const Bitboard b2g7 = 0x0040201008040200ULL;
  const Bitboard h1b7 = 0x0002040810204080ULL;
  Bitboard btwn = (m1 << sq1) ^ (m1 << sq2);
  int file = (sq2 & 7) - (sq1 & 7);
  int rank = ((sq2 | 7) - sq1) >> 3;
  Bitboard line = ((file & 7) - 1) & a2a7;
  line += 2 * ((Bitboard((rank & 7) - 1)) >> 58);
  line += (((rank - file) & 15) - 1) & b2g7;
  line += (((rank + file) & 15) - 1) & h1b7;
  line *= btwn & -btwn;
  return line & btwn;
}

GPU_PERFT_HD_INLINE Bitboard squares_in_line(int sq1, int sq2) {
  int file_diff = (sq2 & 7) - (sq1 & 7);
  int rank_diff = ((sq2 | 7) - sq1) >> 3;
  int file = sq1 & 7;
  int rank = sq1 >> 3;

  if (file_diff == 0) {
    return kFileA << file;
  }
  if (rank_diff == 0) {
    return kRank1 << (rank * 8);
  }
  if (file_diff - rank_diff == 0) {
    int shift = (rank - file) * 8;
    return shift >= 0 ? (0x8040201008040201ULL << shift) : (0x8040201008040201ULL >> (-shift));
  }
  if (file_diff + rank_diff == 0) {
    int shift = (rank + file - 7) * 8;
    return shift >= 0 ? (0x0102040810204080ULL << shift) : (0x0102040810204080ULL >> (-shift));
  }
  return 0;
}

GPU_PERFT_HD_INLINE bool is_singular(Bitboard bb) {
  return bb && (bb & (bb - 1)) == 0;
}

}  // namespace gpu_perft
