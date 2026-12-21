#pragma once
#include "chess_movegen.hpp"

namespace gpu_perft {
// Packed positions have already been oriented with the moving side as White.
GPU_PERFT_HD_INLINE int count_replies(const Board &b) {
  const Bitboard us = b.occupied[White], them = b.occupied[Black];
  const Bitboard all = us | them, king = b.pieces[White][King];
  const int sq = first_square(king);
  const auto &enemy = b.pieces[Black];
  const Bitboard orth = enemy[Rook] | enemy[Queen];
  const Bitboard diag = enemy[Bishop] | enemy[Queen];
  // Keep the four axes separate. A friendly first blocker on a king ray
  // is pinned if an opposing slider attacks it along that same axis.
  const Bitboard open = ~all | king;
  const Bitboard horizontal =
      east_attacks(orth, open) | west_attacks(orth, open);
  const Bitboard vertical =
      north_attacks(orth, open) | south_attacks(orth, open);
  const Bitboard rising =
      north_east_attacks(diag, open) | south_west_attacks(diag, open);
  const Bitboard falling =
      north_west_attacks(diag, open) | south_east_attacks(diag, open);
  const Bitboard danger = horizontal | vertical | rising | falling |
                          knight_attacks_parallel(enemy[Knight]) |
                          king_attacks_parallel(enemy[King]) |
                          pawn_attacks_parallel(Black, enemy[Pawn]);
  int count = popcount(king_attacks_parallel(king) & ~(danger | us));
  const Bitboard straight = rook_attacks(sq, all);
  const Bitboard diagonal = bishop_attacks(sq, all);
  const Bitboard sliders = (straight & orth) | (diagonal & diag);
  const Bitboard attackers = sliders |
                             (knight_attacks_parallel(king) & enemy[Knight]) |
                             (pawn_attacks_parallel(White, king) & enemy[Pawn]);
  Bitboard targets = ~us;
  if (attackers) {
    if (!is_singular(attackers))
      return count;
    targets = attackers;
    if (sliders)
      targets |= squares_between(sq, first_square(sliders));
  }
  const Bitboard blocked = all | danger;
  count +=
      !attackers && (b.castling_rights & CastleWhiteKing) && !(blocked & 0x60);
  count += !attackers && (b.castling_rights & CastleWhiteQueen) &&
           !(blocked & 0xc) && !(all & 2);

#if defined(__CUDA_ARCH__)
  const auto &lines = g_lines[sq];
  const Bitboard rank = lines.rank, file = lines.file;
  const Bitboard up = lines.diagonal, down = lines.anti;
#else
  const Bitboard rank = kRank1 << (sq & 56);
  const Bitboard file = kFileA << (sq & 7);
  const int shift = ((sq >> 3) - (sq & 7)) * 8;
  const Bitboard mainDiag = 0x8040201008040201ULL;
  const Bitboard up = shift >= 0 ? mainDiag << shift : mainDiag >> -shift;
  const Bitboard down = bishop_attacks(sq, 0) & ~up;
#endif
  const Bitboard pinH = straight & horizontal & rank;
  const Bitboard pinV = straight & vertical & file;
  // A diagonal attack crossing the other diagonal is not a pin.
  const Bitboard pinUp = diagonal & rising & up;
  const Bitboard pinDown = diagonal & falling & down;
  const Bitboard pinned = pinH | pinV | pinUp | pinDown;
  const auto &own = b.pieces[White];
  const Bitboard pawns = own[Pawn];
  const Bitboard pushes = ((pawns & ~(pinH | pinUp | pinDown)) << 8) & ~all;
  const Bitboard left =
      north_west_one(pawns & ~(pinH | pinV | pinUp)) & them & targets;
  const Bitboard right =
      north_east_one(pawns & ~(pinH | pinV | pinDown)) & them & targets;
  const Bitboard single = pushes & targets;
  count += popcount(single) + popcount(left) + popcount(right);
  count += 3 * (popcount(single & kRank8) + popcount(left & kRank8) +
                popcount(right & kRank8));
  count += popcount(((pushes & kRank3) << 8) & ~all & targets);
  if (b.ep_square >= 0) {
    const Bitboard to = bit(b.ep_square), taken = to >> 8;
    Bitboard sources = pawn_attacks_parallel(Black, to) & pawns;
    while (sources) {
      Bitboard from = sources & -sources;
      Bitboard after = (all & ~(from | taken)) | to;
      count += ((to | taken) & targets) && !(rook_attacks(sq, after) & orth) &&
               !(bishop_attacks(sq, after) & diag);
      sources ^= from;
    }
  }
  Bitboard pieces = own[Knight] & ~pinned;
  while (pieces) {
    Bitboard src = pieces & -pieces;
#if defined(__CUDA_ARCH__)
    count += popcount(g_knight[first_square(src)] & targets);
#else
    count += popcount(knight_attacks_parallel(src) & targets);
#endif
    pieces ^= src;
  }
  pieces = (own[Bishop] | own[Queen]) & ~(pinH | pinV);
  while (pieces) {
    Bitboard src = pieces & -pieces;
    Bitboard mask = (src & pinUp) ? up : (src & pinDown) ? down : ~Bitboard(0);
    count += popcount(bishop_attacks(first_square(src), all) & mask & targets);
    pieces ^= src;
  }
  pieces = (own[Rook] | own[Queen]) & ~(pinUp | pinDown);
  while (pieces) {
    Bitboard src = pieces & -pieces;
    Bitboard mask = (src & pinH) ? rank : (src & pinV) ? file : ~Bitboard(0);
    count += popcount(rook_attacks(first_square(src), all) & mask & targets);
    pieces ^= src;
  }
  return count;
}
} // namespace gpu_perft
