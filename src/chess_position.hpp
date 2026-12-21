#pragma once

#include "chess_movegen.hpp"

namespace gpu_perft {

// A packed board. Three planes hold piece codes 1 to 6 in binary.
struct Position {
  Bitboard a, b, c, white;
  // Side to move, four castling rights, then the en passant square plus one.
  unsigned state;
  // A path count in total searches, the index of the root move in split ones.
  unsigned root;

  GPU_PERFT_HD_INLINE unsigned rights() const { return (state >> 1) & 15; }
  GPU_PERFT_HD_INLINE int ep_square() const { return int(state >> 5) - 1; }

  GPU_PERFT_HD_INLINE bool same_board(const Position &o) const {
    return a == o.a && b == o.b && c == o.c && white == o.white &&
           state == o.state;
  }

  GPU_PERFT_HD_INLINE static Position pack(const Board &board, unsigned root) {
    Bitboard types[kPieceTypes];
    for (int i = 0; i < kPieceTypes; ++i)
      types[i] = board.pieces[White][i] | board.pieces[Black][i];
    // Boards are equal if no pawn can use the en passant square.
    const Color side = board.side_to_move;
    int ep = board.ep_square;
    if (ep != kNoSquare &&
        !(pawn_attacks(side, board.pieces[side][Pawn]) & bit(ep)))
      ep = kNoSquare;
    return {types[Pawn] | types[Bishop] | types[Queen],
            types[Knight] | types[Bishop] | types[King],
            types[Rook] | types[Queen] | types[King],
            board.occupied[White],
            unsigned(side | (board.castling_rights << 1) | ((ep + 1) << 5)),
            root};
  }

  GPU_PERFT_HD_INLINE Board unpack() const {
    Board board;
    board.side_to_move = Color(state & 1);
    board.castling_rights = rights();
    board.ep_square = ep_square();
    board.occupied_all = a | b | c;
    board.occupied[White] = white;
    board.occupied[Black] = board.occupied_all & ~white;
    for (int color = 0; color < kColors; ++color) {
      const Bitboard own = board.occupied[color];
      Bitboard *pieces = board.pieces[color];
      pieces[Pawn] = own & a & ~(b | c);
      pieces[Knight] = own & b & ~(a | c);
      pieces[Bishop] = own & a & b;
      pieces[Rook] = own & c & ~(a | b);
      pieces[Queen] = own & a & c;
      pieces[King] = own & b & c;
    }
    return board;
  }

  // Mirrors ranks and swaps colors, which leaves White to move. Files stay, so
  // castling retains its direction.
  GPU_PERFT_HD_INLINE Position reverse() const {
    const unsigned castling = rights(), ep = state >> 5;
    return {flip_ranks(a),
            flip_ranks(b),
            flip_ranks(c),
            flip_ranks((a | b | c) & ~white),
            ((castling & 3) << 3) | ((castling & 12) >> 1) |
                (ep ? (((ep - 1) ^ 56) + 1) << 5 : 0),
            root};
  }

  // Applies a move of White but keeps the mover on the low ranks. Reply
  // counting works in this orientation, avoiding a mirror for every leaf
  // parent. All planes are updated directly, clearing the destination even for
  // ordinary captures.
  GPU_PERFT_HD_INLINE Position advance(Move m) const {
    const Bitboard from = bit(m.from()), to = bit(m.to());
    const Bitboard keep = ~(from | to);
    Bitboard x = (a & keep) | ((a & from) ? to : 0);
    Bitboard y = (b & keep) | ((b & from) ? to : 0);
    Bitboard z = (c & keep) | ((c & from) ? to : 0);
    Bitboard us = (white ^ from) | to;
    unsigned castling = rights();
    if (from & bit(SQ_E1))
      castling &= ~unsigned(CastleWhiteKing | CastleWhiteQueen);
    if (from & bit(SQ_H1))
      castling &= ~unsigned(CastleWhiteKing);
    if (from & bit(SQ_A1))
      castling &= ~unsigned(CastleWhiteQueen);
    if (to & bit(SQ_H8))
      castling &= ~unsigned(CastleBlackKing);
    if (to & bit(SQ_A8))
      castling &= ~unsigned(CastleBlackQueen);
    unsigned ep = 0;
    if (m.kind() == MoveDoublePush &&
        ((east_one(to) | west_one(to)) & a & ~(b | c | white)))
      ep = m.to() - 7;
    if (m.kind() == MoveEnPassant)
      x &= ~(to >> 8);
    if (m.is_promotion()) {
      const unsigned code = unsigned(m.promotion_piece()) + 1;
      x = (x & ~to) | ((code & 1) ? to : 0);
      y |= (code & 2) ? to : 0;
      z |= (code & 4) ? to : 0;
    }
    if (m.kind() == MoveKingCastle || m.kind() == MoveQueenCastle) {
      const Bitboard rook = m.kind() == MoveKingCastle
                                ? bit(SQ_H1) | bit(SQ_F1)
                                : bit(SQ_A1) | bit(SQ_D1);
      z ^= rook;
      us ^= rook;
    }
    return {x, y, z, us, (castling << 1) | (ep << 5), root};
  }

  // The position after a move of White, seen by the other side as White.
  GPU_PERFT_HD_INLINE Position child(Move m) const {
    return advance(m).reverse();
  }
};
static_assert(sizeof(Position) == 40);

// Piece sets of both colors, read from the planes. Queens slide both ways.
struct PieceSets {
  Bitboard all, pawns, knights, straights, diagonals, kings;

  GPU_PERFT_HD_INLINE explicit PieceSets(const Position &p)
      : all(p.a | p.b | p.c), pawns(p.a & ~(p.b | p.c)),
        knights(p.b & ~(p.a | p.c)), straights(p.c & ~p.b),
        diagonals(p.a & (p.b | p.c)), kings(p.b & p.c) {}
};

} // namespace gpu_perft
