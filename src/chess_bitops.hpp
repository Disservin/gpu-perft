#pragma once

#include "chess_types.hpp"

namespace gpu_perft {

constexpr Bitboard kRank1 = 0x00000000000000FFULL;
constexpr Bitboard kRank2 = kRank1 << 8;
constexpr Bitboard kRank3 = kRank1 << 16;
constexpr Bitboard kRank6 = kRank1 << 40;
constexpr Bitboard kRank8 = kRank1 << 56;

constexpr Bitboard kFileA = 0x0101010101010101ULL;
constexpr Bitboard kFileH = kFileA << 7;

// Destinations that remain after a step east or west wraps around the board.
constexpr Bitboard kAnywhere = ~Bitboard(0);
constexpr Bitboard kNotA = ~kFileA, kNotAB = ~(kFileA | kFileA << 1);
constexpr Bitboard kNotH = ~kFileH, kNotGH = ~(kFileH | kFileH >> 1);

GPU_PERFT_HD_INLINE constexpr Bitboard bit(int square) {
  return Bitboard(1) << square;
}
GPU_PERFT_HD_INLINE constexpr int rank_of(int square) { return square >> 3; }
GPU_PERFT_HD_INLINE constexpr int file_of(int square) { return square & 7; }

GPU_PERFT_HD_INLINE int first_square(Bitboard set) {
#if defined(__CUDA_ARCH__)
  return __ffsll(static_cast<long long>(set)) - 1;
#else
  return __builtin_ctzll(set);
#endif
}

GPU_PERFT_HD_INLINE int pop_first(Bitboard &set) {
  const int square = first_square(set);
  set &= set - 1;
  return square;
}

GPU_PERFT_HD_INLINE int popcount(Bitboard set) {
#if defined(__CUDA_ARCH__)
  return __popcll(set);
#else
  return __builtin_popcountll(set);
#endif
}

// Mirrors ranks while preserving files.
GPU_PERFT_HD_INLINE Bitboard flip_ranks(Bitboard set) {
#if defined(__CUDA_ARCH__)
  return (Bitboard(__byte_perm(unsigned(set), 0, 0x0123)) << 32) |
         __byte_perm(unsigned(set >> 32), 0, 0x0123);
#else
  return __builtin_bswap64(set);
#endif
}

GPU_PERFT_HD_INLINE constexpr Bitboard east_one(Bitboard set) {
  return (set << 1) & kNotA;
}
GPU_PERFT_HD_INLINE constexpr Bitboard west_one(Bitboard set) {
  return (set >> 1) & kNotH;
}
GPU_PERFT_HD_INLINE constexpr Bitboard north_east_one(Bitboard set) {
  return (set << 9) & kNotA;
}
GPU_PERFT_HD_INLINE constexpr Bitboard north_west_one(Bitboard set) {
  return (set << 7) & kNotH;
}
GPU_PERFT_HD_INLINE constexpr Bitboard south_east_one(Bitboard set) {
  return (set >> 7) & kNotA;
}
GPU_PERFT_HD_INLINE constexpr Bitboard south_west_one(Bitboard set) {
  return (set >> 9) & kNotH;
}

} // namespace gpu_perft
