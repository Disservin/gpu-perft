#pragma once

#include <cstddef>

#include "chess_movegen.hpp"

namespace gpu_perft {

// A board as the kernels work on it. Three planes hold piece codes 1 to 6 in
// binary. Memory holds a PackedBoard instead.
struct Position {
  Bitboard a, b, c, white;
  // Side to move, four castling rights, then the en passant square plus one.
  unsigned state;
  // A path count in total searches, the index of the root move in split ones.
  unsigned root;

  GPU_PERFT_HD_INLINE unsigned rights() const { return (state >> 1) & 15; }
  GPU_PERFT_HD_INLINE int ep_square() const { return int(state >> 5) - 1; }

  // Drops castling rights that nobody can use within `plies` plies, since too
  // many men stand between king and rook. Such positions have the same perft
  // and can be merged. Each man in the way takes a ply to leave. One that is
  // captured there leaves another man in its place.
  GPU_PERFT_HD_INLINE Position without_idle_rights(int plies) const {
    Position p = *this;
    if (plies > 4 || !rights())
      return p;
    const Bitboard them = (a | b | c) & ~white;
    const auto keep = [&](unsigned right, Bitboard way, Bitboard own,
                          Bitboard other, int own_limit, int other_limit) {
      if (popcount(way & own) > own_limit ||
          popcount(way & other) > other_limit)
        p.state &= ~(right << 1);
    };
    const int mine = plies > 2, theirs = plies > 3 ? 2 : 0;
    keep(CastleWhiteKing, 0x60, white, them, mine, mine);
    keep(CastleWhiteQueen, 0x0e, white, them, mine, mine);
    keep(CastleBlackKing, Bitboard(0x60) << 56, them, white, theirs,
         theirs ? 2 : 1);
    keep(CastleBlackQueen, Bitboard(0x0e) << 56, them, white, theirs,
         theirs ? 2 : 1);
    return p;
  }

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

// A board in memory, with White to move. It fits into one 32-byte sector.
//
// Codes that no piece uses hold the state. A rook that may still castle has
// code 7, and an empty square is white if a pawn can capture there en passant.
// Equal boards have equal words.
struct alignas(32) PackedBoard {
  Bitboard a, b, c, white;

  GPU_PERFT_HD_INLINE static PackedBoard pack(const Position &p) {
    const unsigned rights = p.rights();
    const Bitboard rooks = (rights & CastleWhiteKing ? bit(SQ_H1) : 0) |
                           (rights & CastleWhiteQueen ? bit(SQ_A1) : 0) |
                           (rights & CastleBlackKing ? bit(SQ_H8) : 0) |
                           (rights & CastleBlackQueen ? bit(SQ_A8) : 0);
    const int ep = p.ep_square();
    return {p.a | rooks, p.b | rooks, p.c,
            p.white | (ep != kNoSquare ? bit(ep) : 0)};
  }

  GPU_PERFT_HD_INLINE Position unpack(unsigned root) const {
    const Bitboard rooks = a & b & c, all = a | b | c, ep = white & ~all;
    const unsigned rights = (rooks & bit(SQ_H1) ? CastleWhiteKing : 0) |
                            (rooks & bit(SQ_A1) ? CastleWhiteQueen : 0) |
                            (rooks & bit(SQ_H8) ? CastleBlackKing : 0) |
                            (rooks & bit(SQ_A8) ? CastleBlackQueen : 0);
    const unsigned square = ep ? unsigned(first_square(ep)) + 1 : 0;
    return {a ^ rooks, b ^ rooks, c, white & all, (rights << 1) | (square << 5),
            root};
  }

  GPU_PERFT_HD_INLINE bool operator==(const PackedBoard &o) const {
    return a == o.a && b == o.b && c == o.c && white == o.white;
  }
};
static_assert(sizeof(PackedBoard) == 32);

// An array of positions in memory. Path counts, or root indices in split
// searches, are kept apart from the boards.
struct Positions {
  PackedBoard *boards = nullptr;
  unsigned *roots = nullptr;

  // Memory for each position
  static constexpr unsigned bytes = sizeof(PackedBoard) + sizeof(unsigned);

  GPU_PERFT_HD_INLINE Position get(std::size_t i) const {
    return boards[i].unpack(roots[i]);
  }
  GPU_PERFT_HD_INLINE void set(std::size_t i, const Position &p) const {
    boards[i] = PackedBoard::pack(p);
    roots[i] = p.root;
  }
  GPU_PERFT_HD_INLINE Positions operator+(std::size_t n) const {
    return {boards + n, roots + n};
  }
};

// Moves the bits selected by a mask to the low end and back, like the pext and
// pdep instructions. See Hacker's Delight, 7-4 and 7-5. Several words can share
// the work of preparing the mask.
class BitPacker {
  unsigned mask, moved[5];

public:
  GPU_PERFT_HD_INLINE explicit BitPacker(unsigned mask) : mask(mask) {
    unsigned rest = mask, gaps = ~mask << 1;
    for (int i = 0; i < 5; ++i) {
      unsigned odd = gaps ^ (gaps << 1);
      odd ^= odd << 2;
      odd ^= odd << 4;
      odd ^= odd << 8;
      odd ^= odd << 16;
      moved[i] = odd & rest;
      rest = (rest ^ moved[i]) | (moved[i] >> (1 << i));
      gaps &= ~odd;
    }
  }
  GPU_PERFT_HD_INLINE unsigned pack(unsigned x) const {
    x &= mask;
    for (int i = 0; i < 5; ++i) {
      const unsigned part = x & moved[i];
      x = (x ^ part) | (part >> (1 << i));
    }
    return x;
  }
  GPU_PERFT_HD_INLINE unsigned unpack(unsigned x) const {
    for (int i = 5; i-- > 0;)
      x = (x & ~moved[i]) | ((x << (1 << i)) & moved[i]);
    return x & mask;
  }
};

// A board of 24 bytes and its path count, as kept in shared tables. Packing
// takes a few hundred operations, so only these large arrays use it.
//
// The planes of PackedBoard keep only the bits of occupied squares, of which
// there are at most 32. The pawn that can be captured en passant has code 0,
// which replaces the mark on the square behind it. Equal boards have equal
// words. Everything is aligned to 4 bytes to avoid padding.
struct CompactPosition {
  unsigned occupied[2];
  unsigned planes[4];
  unsigned root;

  GPU_PERFT_HD_INLINE static CompactPosition pack(const Position &p) {
    const PackedBoard board = PackedBoard::pack(p);
    const Bitboard all = board.a | board.b | board.c;
    const Bitboard pawn = (board.white & ~all) >> 8;
    const unsigned low = unsigned(all), high = unsigned(all >> 32);
    const BitPacker first(low), second(high);
    const int shift = popcount(low);
    const auto squeeze = [&](Bitboard plane) {
      return first.pack(unsigned(plane)) |
             unsigned(Bitboard(second.pack(unsigned(plane >> 32))) << shift);
    };
    return {{low, high},
            {squeeze(board.a ^ pawn), squeeze(board.b), squeeze(board.c),
             squeeze(board.white)},
            p.root};
  }

  GPU_PERFT_HD_INLINE PackedBoard board() const {
    const Bitboard all = Bitboard(occupied[1]) << 32 | occupied[0];
    const BitPacker first(occupied[0]), second(occupied[1]);
    const int shift = popcount(occupied[0]);
    const auto spread = [&](unsigned plane) {
      return Bitboard(second.unpack(unsigned(Bitboard(plane) >> shift))) << 32 |
             first.unpack(plane);
    };
    const Bitboard a = spread(planes[0]), b = spread(planes[1]),
                   c = spread(planes[2]);
    const Bitboard pawn = all & ~(a | b | c);
    return {a | pawn, b, c, spread(planes[3]) | (pawn << 8)};
  }

  GPU_PERFT_HD_INLINE bool same_board(const CompactPosition &o) const {
    return !((occupied[0] ^ o.occupied[0]) | (occupied[1] ^ o.occupied[1]) |
             (planes[0] ^ o.planes[0]) | (planes[1] ^ o.planes[1]) |
             (planes[2] ^ o.planes[2]) | (planes[3] ^ o.planes[3]));
  }
};
static_assert(sizeof(CompactPosition) == 28);

// Positions as they lie in a shared table
struct CompactPositions {
  CompactPosition *data = nullptr;

  GPU_PERFT_HD_INLINE Position get(std::size_t i) const {
    return data[i].board().unpack(data[i].root);
  }
  GPU_PERFT_HD_INLINE CompactPositions operator+(std::size_t n) const {
    return {data + n};
  }
};

// Piece sets of both colors, read from the planes. Queens slide both ways.
struct PieceSets {
  Bitboard all, pawns, knights, straights, diagonals, kings;

  GPU_PERFT_HD_INLINE explicit PieceSets(const Position &p)
      : all(p.a | p.b | p.c), pawns(p.a & ~(p.b | p.c)),
        knights(p.b & ~(p.a | p.c)), straights(p.c & ~p.b),
        diagonals(p.a & (p.b | p.c)), kings(p.b & p.c) {}
};

} // namespace gpu_perft
