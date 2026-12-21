#pragma once
#include "chess_leaf.hpp"

namespace gpu_perft {
// Piece codes 1..6 in three planes. Clocks do not affect perft.
struct Position {
  Bitboard a, b, c, white;
  unsigned state, root;
  GPU_PERFT_HD_INLINE static Position pack(const Board &p, unsigned root) {
    Bitboard t[6];
    for (int i = 0; i < 6; ++i)
      t[i] = p.pieces[White][i] | p.pieces[Black][i];
    int ep = p.ep_square;
    if (ep >= 0 && !(pawn_attacks_parallel(Color(p.side_to_move),
                                           p.pieces[p.side_to_move][Pawn]) &
                     bit(ep)))
      ep = kNoSquare;
    return {
        t[Pawn] | t[Bishop] | t[Queen],
        t[Knight] | t[Bishop] | t[King],
        t[Rook] | t[Queen] | t[King],
        p.occupied[White],
        unsigned(p.side_to_move | (p.castling_rights << 1) | ((ep + 1) << 5)),
        root};
  }
  // Mirror ranks while preserving files so castling retains its direction.
  GPU_PERFT_HD_INLINE static Bitboard flip(Bitboard x) {
#ifdef __CUDA_ARCH__
    return (Bitboard(__byte_perm(unsigned(x), 0, 0x0123)) << 32) |
           __byte_perm(unsigned(x >> 32), 0, 0x0123);
#else
    return __builtin_bswap64(x);
#endif
  }

  GPU_PERFT_HD_INLINE Position reverse() const {
    unsigned rights = (state >> 1) & 15;
    unsigned ep = state >> 5;
    return {flip(a),
            flip(b),
            flip(c),
            flip((a | b | c) & ~white),
            ((rights & 3) << 3) | ((rights & 12) >> 1) |
                (ep ? (((ep - 1) ^ 56) + 1) << 5 : 0),
            root};
  }

  // The moving side always owns the low ranks. Update all three planes
  // directly, clearing the destination even for ordinary captures.
  GPU_PERFT_HD_INLINE Position child(Move m) const {
    return advance(m).reverse();
  }

  // Applies a move but keeps the mover on the low ranks. Reply counting works
  // in this orientation, avoiding a mirror for every leaf parent.
  GPU_PERFT_HD_INLINE Position advance(Move m) const {
    Bitboard from = bit(m.from()), to = bit(m.to());
    Bitboard keep = ~(from | to);
    Bitboard x = (a & keep) | ((a & from) ? to : 0);
    Bitboard y = (b & keep) | ((b & from) ? to : 0);
    Bitboard z = (c & keep) | ((c & from) ? to : 0);
    Bitboard us = (white ^ from) | to;
    unsigned rights = (state >> 1) & 15;
    if (from & bit(SQ_E1))
      rights &= ~3u;
    if (from & bit(SQ_H1))
      rights &= ~1u;
    if (from & bit(SQ_A1))
      rights &= ~2u;
    if (to & bit(SQ_H8))
      rights &= ~4u;
    if (to & bit(SQ_A8))
      rights &= ~8u;
    unsigned ep = 0;
    if (m.kind() == MoveDoublePush &&
        ((east_one(to) | west_one(to)) & a & ~(b | c | white)))
      ep = m.to() - 7;
    if (m.kind() == MoveEnPassant)
      x &= ~(to >> 8);
    if (m.is_promotion()) {
      unsigned code = unsigned(m.promotion_piece()) + 1;
      x = (x & ~to) | ((code & 1) ? to : 0);
      y |= (code & 2) ? to : 0;
      z |= (code & 4) ? to : 0;
    }
    if (m.kind() == MoveKingCastle || m.kind() == MoveQueenCastle) {
      Bitboard rook = m.kind() == MoveKingCastle ? 0xa0ULL : 0x09ULL;
      z ^= rook;
      us ^= rook;
    }
    return Position{x, y, z, us, (rights << 1) | (ep << 5), root};
  }

  GPU_PERFT_HD_INLINE unsigned replies() const {
    return count_replies(a, b, c, white, (state >> 1) & 15,
                         int(state >> 5) - 1);
  }

  template <bool Normalized = false> GPU_PERFT_HD_INLINE Board unpack() const {
    Board p{};
    p.side_to_move = Normalized ? 0 : (state & 1);
    p.castling_rights = (state >> 1) & 15;
    p.ep_square = int(state >> 5) - 1;
    p.occupied_all = a | b | c;
    p.occupied[White] = white;
    p.occupied[Black] = p.occupied_all & ~white;
    for (int i = 0; i < 2; ++i) {
      auto m = p.occupied[i];
      auto *t = p.pieces[i];
      t[Pawn] = m & a & ~(b | c);
      t[Knight] = m & b & ~(a | c);
      t[Bishop] = m & a & b;
      t[Rook] = m & c & ~(a | b);
      t[Queen] = m & a & c;
      t[King] = m & b & c;
    }
    return p;
  }
};
static_assert(sizeof(Position) == 40);
} // namespace gpu_perft
