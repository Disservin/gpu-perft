#pragma once

#include "chess_types.hpp"

namespace gpu_perft {

GPU_PERFT_HD_INLINE constexpr Bitboard bit(int square) {
  return Bitboard{1} << square;
}

GPU_PERFT_HD_INLINE constexpr int rank_of(int square) {
  return square >> 3;
}

GPU_PERFT_HD_INLINE constexpr int file_of(int square) {
  return square & 7;
}

GPU_PERFT_HD_INLINE constexpr bool on_board(int square) {
  return square >= 0 && square < kBoardSquares;
}

GPU_PERFT_HD_INLINE int first_square(Bitboard bb) {
#if defined(__CUDA_ARCH__)
  return __ffsll(static_cast<long long>(bb)) - 1;
#else
  return __builtin_ctzll(bb);
#endif
}

GPU_PERFT_HD_INLINE int pop_lsb(Bitboard& bb) {
  const int square = first_square(bb);
  bb &= bb - 1;
  return square;
}

GPU_PERFT_HD_INLINE int popcount(Bitboard bb) {
#if defined(__CUDA_ARCH__)
  return __popcll(bb);
#else
  return __builtin_popcountll(bb);
#endif
}

// Bitboard shift utilities (Kogge-Stone / Ankan-style)
GPU_PERFT_HD_INLINE constexpr Bitboard north_one(Bitboard bb) {
  return bb << 8;
}

GPU_PERFT_HD_INLINE constexpr Bitboard south_one(Bitboard bb) {
  return bb >> 8;
}

GPU_PERFT_HD_INLINE constexpr Bitboard east_one(Bitboard bb) {
  return (bb << 1) & ~Bitboard{0x0101010101010101ULL};  // ~file A
}

GPU_PERFT_HD_INLINE constexpr Bitboard west_one(Bitboard bb) {
  return (bb >> 1) & ~Bitboard{0x8080808080808080ULL};  // ~file H
}

GPU_PERFT_HD_INLINE constexpr Bitboard north_east_one(Bitboard bb) {
  return (bb << 9) & ~Bitboard{0x0101010101010101ULL};  // ~file A
}

GPU_PERFT_HD_INLINE constexpr Bitboard north_west_one(Bitboard bb) {
  return (bb << 7) & ~Bitboard{0x8080808080808080ULL};  // ~file H
}

GPU_PERFT_HD_INLINE constexpr Bitboard south_east_one(Bitboard bb) {
  return (bb >> 7) & ~Bitboard{0x0101010101010101ULL};  // ~file A
}

GPU_PERFT_HD_INLINE constexpr Bitboard south_west_one(Bitboard bb) {
  return (bb >> 9) & ~Bitboard{0x8080808080808080ULL};  // ~file H
}

// Rank/file masks
constexpr Bitboard kRank1 = 0x00000000000000FFULL;
constexpr Bitboard kRank2 = 0x000000000000FF00ULL;
constexpr Bitboard kRank3 = 0x0000000000FF0000ULL;
constexpr Bitboard kRank4 = 0x00000000FF000000ULL;
constexpr Bitboard kRank5 = 0x000000FF00000000ULL;
constexpr Bitboard kRank6 = 0x0000FF0000000000ULL;
constexpr Bitboard kRank7 = 0x00FF000000000000ULL;
constexpr Bitboard kRank8 = 0xFF00000000000000ULL;

constexpr Bitboard kFileA = 0x0101010101010101ULL;
constexpr Bitboard kFileH = 0x8080808080808080ULL;

}  // namespace gpu_perft
