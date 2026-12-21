#pragma once

#include <cstdint>

#include "chess_cuda.hpp"

namespace gpu_perft {

using Bitboard = std::uint64_t;

// clang-format off
enum SquareIndex : int {
  SQ_A1 = 0, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
  SQ_A8 = 56, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
};
// clang-format on

constexpr int kColors = 2;
constexpr int kPieceTypes = 6;
constexpr int kMaxMoves = 256;
constexpr int kNoSquare = -1;

enum Color : std::uint8_t { White, Black };
enum Piece : std::uint8_t { Pawn, Knight, Bishop, Rook, Queen, King, NoPiece };

GPU_PERFT_HD_INLINE constexpr Color opposite(Color color) {
  return color == White ? Black : White;
}

// The rights of Black are those of White shifted by two.
enum CastlingRight : std::uint8_t {
  CastleWhiteKing = 1 << 0,
  CastleWhiteQueen = 1 << 1,
  CastleBlackKing = 1 << 2,
  CastleBlackQueen = 1 << 3,
};

// Promotions are ordered by piece, first quiet and then capturing.
enum MoveKind : std::uint8_t {
  MoveQuiet,
  MoveDoublePush,
  MoveKingCastle,
  MoveQueenCastle,
  MoveCapture,
  MoveEnPassant,
  MovePromoKnight,
  MovePromoCaptureKnight = MovePromoKnight + 4,
};

// Six bits each for origin and destination, then four for the kind.
struct Move {
  std::uint16_t value;

  Move() = default;
  GPU_PERFT_HD_INLINE constexpr explicit Move(std::uint16_t raw) : value(raw) {}
  GPU_PERFT_HD_INLINE constexpr Move(int from, int to, unsigned kind)
      : value(std::uint16_t(from | (to << 6) | (kind << 12))) {}

  GPU_PERFT_HD_INLINE constexpr int from() const { return value & 63; }
  GPU_PERFT_HD_INLINE constexpr int to() const { return (value >> 6) & 63; }
  GPU_PERFT_HD_INLINE constexpr MoveKind kind() const {
    return MoveKind(value >> 12);
  }
  GPU_PERFT_HD_INLINE constexpr bool is_promotion() const {
    return kind() >= MovePromoKnight;
  }
  // Only valid for promotions.
  GPU_PERFT_HD_INLINE constexpr Piece promotion_piece() const {
    return Piece(Knight + ((kind() - MovePromoKnight) & 3));
  }
};
static_assert(sizeof(Move) == 2);

// Move clocks are left out because they do not affect perft.
struct Board {
  Bitboard pieces[kColors][kPieceTypes]{};
  Bitboard occupied[kColors]{};
  Bitboard occupied_all = 0;
  Color side_to_move = White;
  std::uint8_t castling_rights = 0;
  std::int8_t ep_square = kNoSquare;
};

} // namespace gpu_perft
