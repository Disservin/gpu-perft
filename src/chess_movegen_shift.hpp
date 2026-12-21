#pragma once

#include "chess_bitops.hpp"

namespace gpu_perft {

enum class ShiftDirection {
  North,
  South,
  NorthWest,
  West,
  SouthWest,
  NorthEast,
  East,
  SouthEast,
};

template <ShiftDirection direction>
GPU_PERFT_HD_INLINE constexpr Bitboard shift(Bitboard b) {
  switch (direction) {
    case ShiftDirection::North: return b << 8;
    case ShiftDirection::South: return b >> 8;
    case ShiftDirection::NorthWest: return (b << 7) & ~kFileH;
    case ShiftDirection::West: return (b >> 1) & ~kFileH;
    case ShiftDirection::SouthWest: return (b >> 9) & ~kFileH;
    case ShiftDirection::NorthEast: return (b << 9) & ~kFileA;
    case ShiftDirection::East: return (b << 1) & ~kFileA;
    case ShiftDirection::SouthEast: return (b >> 7) & ~kFileA;
  }
  return 0;
}

template <Color color>
GPU_PERFT_HD_INLINE constexpr Bitboard forward_one(Bitboard b) {
  if constexpr (color == White) {
    return shift<ShiftDirection::North>(b);
  }
  return shift<ShiftDirection::South>(b);
}

template <Color color>
GPU_PERFT_HD_INLINE constexpr Bitboard backward_one(Bitboard b) {
  if constexpr (color == White) {
    return shift<ShiftDirection::South>(b);
  }
  return shift<ShiftDirection::North>(b);
}

template <Color color>
GPU_PERFT_HD_INLINE constexpr Bitboard pawn_west_attacks(Bitboard b) {
  if constexpr (color == White) {
    return shift<ShiftDirection::NorthWest>(b);
  }
  return shift<ShiftDirection::SouthWest>(b);
}

template <Color color>
GPU_PERFT_HD_INLINE constexpr Bitboard pawn_east_attacks(Bitboard b) {
  if constexpr (color == White) {
    return shift<ShiftDirection::NorthEast>(b);
  }
  return shift<ShiftDirection::SouthEast>(b);
}

template <Color color>
GPU_PERFT_HD_INLINE constexpr Bitboard pawn_attacks(Bitboard pawns) {
  return pawn_west_attacks<color>(pawns) | pawn_east_attacks<color>(pawns);
}

template <Color color>
GPU_PERFT_HD_INLINE constexpr Bitboard promotion_rank() {
  if constexpr (color == White) return kRank8;
  return kRank1;
}

template <Color color>
GPU_PERFT_HD_INLINE constexpr Bitboard double_push_rank() {
  if constexpr (color == White) return kRank3;
  return kRank6;
}

template <Color color>
GPU_PERFT_HD_INLINE constexpr Bitboard ep_captured_square(Bitboard ep_target) {
  return backward_one<color>(ep_target);
}

}  // namespace gpu_perft
