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

GPU_PERFT_HD_INLINE constexpr Bitboard forward_one(Color color, Bitboard b) {
  switch (color) {
    case White: return forward_one<White>(b);
    case Black: return forward_one<Black>(b);
  }
  return 0;
}

GPU_PERFT_HD_INLINE constexpr Bitboard backward_one(Color color, Bitboard b) {
  switch (color) {
    case White: return backward_one<White>(b);
    case Black: return backward_one<Black>(b);
  }
  return 0;
}

GPU_PERFT_HD_INLINE constexpr Bitboard pawn_west_attacks(Color color, Bitboard b) {
  switch (color) {
    case White: return pawn_west_attacks<White>(b);
    case Black: return pawn_west_attacks<Black>(b);
  }
  return 0;
}

GPU_PERFT_HD_INLINE constexpr Bitboard pawn_east_attacks(Color color, Bitboard b) {
  switch (color) {
    case White: return pawn_east_attacks<White>(b);
    case Black: return pawn_east_attacks<Black>(b);
  }
  return 0;
}

GPU_PERFT_HD_INLINE constexpr Bitboard pawn_attacks(Color color, Bitboard pawns) {
  switch (color) {
    case White: return pawn_attacks<White>(pawns);
    case Black: return pawn_attacks<Black>(pawns);
  }
  return 0;
}

GPU_PERFT_HD_INLINE constexpr Bitboard promotion_rank(Color color) {
  switch (color) {
    case White: return promotion_rank<White>();
    case Black: return promotion_rank<Black>();
  }
  return 0;
}

GPU_PERFT_HD_INLINE constexpr Bitboard double_push_rank(Color color) {
  switch (color) {
    case White: return double_push_rank<White>();
    case Black: return double_push_rank<Black>();
  }
  return 0;
}

GPU_PERFT_HD_INLINE constexpr Bitboard ep_captured_square(Color color, Bitboard ep_target) {
  switch (color) {
    case White: return ep_captured_square<White>(ep_target);
    case Black: return ep_captured_square<Black>(ep_target);
  }
  return 0;
}

}  // namespace gpu_perft
