#pragma once

#include "chess_movegen_shift.hpp"
#include "chess_movegen_attacks.hpp"

namespace gpu_perft {

GPU_PERFT_HD_INLINE Piece piece_on(const Board& board, Color color, int square) {
  const Bitboard mask = bit(square);
  for (int piece = 0; piece < kPieceTypes; ++piece) {
    if (board.pieces[color][piece] & mask) {
      return static_cast<Piece>(piece);
    }
  }
  return NoPiece;
}

GPU_PERFT_HD_INLINE void recompute_occupancy(Board& board) {
  board.occupied[White] = 0;
  board.occupied[Black] = 0;
  for (int piece = 0; piece < kPieceTypes; ++piece) {
    board.occupied[White] |= board.pieces[White][piece];
    board.occupied[Black] |= board.pieces[Black][piece];
  }
  board.occupied_all = board.occupied[White] | board.occupied[Black];
}

GPU_PERFT_HD_INLINE Board make_move(const Board& board, Move move) {
  Board next = board;
  const auto color = static_cast<Color>(board.side_to_move);
  const auto enemy = opposite(color);
  const int from = move.from();
  const int to = move.to();
  const std::uint8_t flags = move.flags();
  const Piece promotion = move.promotion_piece();
  const Bitboard from_mask = bit(from);
  const Bitboard to_mask = bit(to);
  const auto moving_piece = piece_on(board, color, from);

  next.ep_square = kNoSquare;
  if (moving_piece == NoPiece) {
    return next;
  }

  next.pieces[color][moving_piece] &= ~from_mask;

  if (flags & EnPassant) {
    const int captured_square = color == White ? to - 8 : to + 8;
    next.pieces[enemy][Pawn] &= ~bit(captured_square);
  } else if (flags & Capture) {
    for (int piece = 0; piece < kPieceTypes; ++piece) {
      next.pieces[enemy][piece] &= ~to_mask;
    }
  }

  if (flags & KingCastle) {
    next.pieces[color][King] |= to_mask;
    if (color == White) {
      next.pieces[White][Rook] &= ~bit(SQ_H1);
      next.pieces[White][Rook] |= bit(SQ_F1);
    } else {
      next.pieces[Black][Rook] &= ~bit(SQ_H8);
      next.pieces[Black][Rook] |= bit(SQ_F8);
    }
  } else if (flags & QueenCastle) {
    next.pieces[color][King] |= to_mask;
    if (color == White) {
      next.pieces[White][Rook] &= ~bit(SQ_A1);
      next.pieces[White][Rook] |= bit(SQ_D1);
    } else {
      next.pieces[Black][Rook] &= ~bit(SQ_A8);
      next.pieces[Black][Rook] |= bit(SQ_D8);
    }
  } else if (flags & PromotionFlag) {
    next.pieces[color][promotion] |= to_mask;
  } else {
    next.pieces[color][moving_piece] |= to_mask;
  }

  if (flags & DoublePush) {
    next.ep_square = static_cast<std::int8_t>(color == White ? to - 8 : to + 8);
  }

  if (moving_piece == King) {
    if (color == White) {
      next.castling_rights &= static_cast<std::uint8_t>(~(CastleWhiteKing | CastleWhiteQueen));
    } else {
      next.castling_rights &= static_cast<std::uint8_t>(~(CastleBlackKing | CastleBlackQueen));
    }
  }

  if (moving_piece == Rook) {
    if (from == SQ_A1) next.castling_rights &= static_cast<std::uint8_t>(~CastleWhiteQueen);
    if (from == SQ_H1) next.castling_rights &= static_cast<std::uint8_t>(~CastleWhiteKing);
    if (from == SQ_A8) next.castling_rights &= static_cast<std::uint8_t>(~CastleBlackQueen);
    if (from == SQ_H8) next.castling_rights &= static_cast<std::uint8_t>(~CastleBlackKing);
  }

  if ((flags & Capture) && !(flags & EnPassant)) {
    if (to == SQ_A1) next.castling_rights &= static_cast<std::uint8_t>(~CastleWhiteQueen);
    if (to == SQ_H1) next.castling_rights &= static_cast<std::uint8_t>(~CastleWhiteKing);
    if (to == SQ_A8) next.castling_rights &= static_cast<std::uint8_t>(~CastleBlackQueen);
    if (to == SQ_H8) next.castling_rights &= static_cast<std::uint8_t>(~CastleBlackKing);
  }

  next.side_to_move = enemy;
  next.halfmove_clock = (moving_piece == Pawn || (flags & Capture)) ? 0 : static_cast<std::uint16_t>(board.halfmove_clock + 1);
  next.fullmove_number = static_cast<std::uint16_t>(board.fullmove_number + (color == Black ? 1 : 0));
  recompute_occupancy(next);
  return next;
}

}  // namespace gpu_perft
