#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "chess_cuda.hpp"

namespace gpu_perft {

using Bitboard = std::uint64_t;
using NodeCount = unsigned __int128;
using Square = int;

enum SquareIndex : int {
  SQ_A1 = 0, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
  SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
  SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
  SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
  SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
  SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
  SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
  SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
};

constexpr int kBoardSquares = 64;
constexpr int kColors = 2;
constexpr int kPieceTypes = 6;
constexpr int kMaxMoves = 256;
constexpr int kNoSquare = -1;
constexpr const char* kStartPosFen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

enum Color : std::uint8_t { White = 0, Black = 1 };
enum Piece : std::uint8_t { Pawn = 0, Knight = 1, Bishop = 2, Rook = 3, Queen = 4, King = 5, NoPiece = 255 };
enum MoveFlag : std::uint8_t {
  Quiet = 0,
  Capture = 1 << 0,
  DoublePush = 1 << 1,
  KingCastle = 1 << 2,
  QueenCastle = 1 << 3,
  EnPassant = 1 << 4,
  PromotionFlag = 1 << 5,
};
enum MoveKind : std::uint8_t {
  MoveQuiet = 0,
  MoveDoublePush = 1,
  MoveKingCastle = 2,
  MoveQueenCastle = 3,
  MoveCapture = 4,
  MoveEnPassant = 5,
  MovePromoKnight = 6,
  MovePromoBishop = 7,
  MovePromoRook = 8,
  MovePromoQueen = 9,
  MovePromoCaptureKnight = 10,
  MovePromoCaptureBishop = 11,
  MovePromoCaptureRook = 12,
  MovePromoCaptureQueen = 13,
};

struct Move {
  std::uint16_t value;

  constexpr Move() = default;
  GPU_PERFT_HD_INLINE constexpr explicit Move(std::uint16_t raw) : value(raw) {}

  GPU_PERFT_HD_INLINE static constexpr Move encode(
      int from,
      int to,
      std::uint8_t flags = Quiet,
      Piece promotion = NoPiece) {
    return Move(static_cast<std::uint16_t>(from | (to << 6) | (encode_kind(flags, promotion) << 12)));
  }

  GPU_PERFT_HD_INLINE constexpr int from() const {
    return value & 0x3F;
  }

  GPU_PERFT_HD_INLINE constexpr int to() const {
    return (value >> 6) & 0x3F;
  }

  GPU_PERFT_HD_INLINE constexpr MoveKind kind() const {
    return static_cast<MoveKind>((value >> 12) & 0x0F);
  }

  GPU_PERFT_HD_INLINE constexpr bool is_capture() const {
    switch (kind()) {
      case MoveCapture:
      case MoveEnPassant:
      case MovePromoCaptureKnight:
      case MovePromoCaptureBishop:
      case MovePromoCaptureRook:
      case MovePromoCaptureQueen:
        return true;
      default:
        return false;
    }
  }

  GPU_PERFT_HD_INLINE constexpr bool is_promotion() const {
    return kind() >= MovePromoKnight;
  }

  GPU_PERFT_HD_INLINE constexpr Piece promotion_piece() const {
    switch (kind()) {
      case MovePromoKnight:
      case MovePromoCaptureKnight:
        return Knight;
      case MovePromoBishop:
      case MovePromoCaptureBishop:
        return Bishop;
      case MovePromoRook:
      case MovePromoCaptureRook:
        return Rook;
      case MovePromoQueen:
      case MovePromoCaptureQueen:
        return Queen;
      default:
        return NoPiece;
    }
  }

  GPU_PERFT_HD_INLINE constexpr std::uint8_t flags() const {
    switch (kind()) {
      case MoveQuiet:
        return Quiet;
      case MoveDoublePush:
        return DoublePush;
      case MoveKingCastle:
        return KingCastle;
      case MoveQueenCastle:
        return QueenCastle;
      case MoveCapture:
        return Capture;
      case MoveEnPassant:
        return static_cast<std::uint8_t>(Capture | EnPassant);
      case MovePromoKnight:
      case MovePromoBishop:
      case MovePromoRook:
      case MovePromoQueen:
        return PromotionFlag;
      case MovePromoCaptureKnight:
      case MovePromoCaptureBishop:
      case MovePromoCaptureRook:
      case MovePromoCaptureQueen:
        return static_cast<std::uint8_t>(Capture | PromotionFlag);
      default:
        return Quiet;
    }
  }

 private:
  GPU_PERFT_HD_INLINE static constexpr std::uint16_t encode_kind(std::uint8_t flags, Piece promotion) {
    if (flags & PromotionFlag) {
      const bool is_capture = (flags & Capture) != 0;
      switch (promotion) {
        case Knight: return is_capture ? MovePromoCaptureKnight : MovePromoKnight;
        case Bishop: return is_capture ? MovePromoCaptureBishop : MovePromoBishop;
        case Rook: return is_capture ? MovePromoCaptureRook : MovePromoRook;
        case Queen: return is_capture ? MovePromoCaptureQueen : MovePromoQueen;
        default: return is_capture ? MoveCapture : MoveQuiet;
      }
    }
    if (flags & EnPassant) {
      return MoveEnPassant;
    }
    if (flags & KingCastle) {
      return MoveKingCastle;
    }
    if (flags & QueenCastle) {
      return MoveQueenCastle;
    }
    if (flags & DoublePush) {
      return MoveDoublePush;
    }
    if (flags & Capture) {
      return MoveCapture;
    }
    return MoveQuiet;
  }
};

static_assert(sizeof(Move) == 2, "Move must stay 16-bit");

struct Board {
  Bitboard pieces[kColors][kPieceTypes]{};
  Bitboard occupied[kColors]{};
  Bitboard occupied_all = 0;
  std::uint8_t side_to_move = White;
  std::uint8_t castling_rights = 0;
  std::int8_t ep_square = kNoSquare;
  std::uint16_t halfmove_clock = 0;
  std::uint16_t fullmove_number = 1;
};

struct SplitEntry {
  Move move{};
  NodeCount nodes = 0;
};

struct PerftResult {
  NodeCount nodes = 0;
  std::vector<SplitEntry> split;
  int gpu_launch_depth = 0;
  int gpu_prefix_depth = 0;
  bool gpu_launch_depth_auto = false;
};

struct GpuConfig {
  bool enabled = true;
  bool cache = true;
  bool packed = true;
  bool fast_count = true;
  bool materialize = false;
  bool timing = false;
  bool large_frontier = false;
  int leaf_tt = -1;  // -1 selects it automatically
  int split_depth = 4;
  int launch_depth = 0;
  int cpu_fallback_depth = 4;
  int threads_per_block = 128;
  int stack_size_bytes = 0;
  // CUDA device indices, empty for the first device. A repeated index starts
  // several workers on that device, which is useful for testing.
  std::vector<int> devices;
};

struct FrontierEntry {
  Board board{};
  std::uint32_t root_index = 0;
};

struct DeviceInfo {
  bool available = false;
  std::string name;
  int major = 0;
  int minor = 0;
  std::size_t global_mem_bytes = 0;
  // Cores times clock, used to divide work between unequal devices.
  double speed = 0;
};

constexpr std::uint8_t CastleWhiteKing = 1 << 0;
constexpr std::uint8_t CastleWhiteQueen = 1 << 1;
constexpr std::uint8_t CastleBlackKing = 1 << 2;
constexpr std::uint8_t CastleBlackQueen = 1 << 3;

GPU_PERFT_HD_INLINE constexpr Color opposite(Color color) {
  return color == White ? Black : White;
}

}  // namespace gpu_perft
