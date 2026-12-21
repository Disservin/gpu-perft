#pragma once

#include "chess_attacks.hpp"

namespace gpu_perft {

GPU_PERFT_HD_INLINE void update_occupancy(Board &board) {
  for (int color = 0; color < kColors; ++color) {
    board.occupied[color] = 0;
    for (int piece = 0; piece < kPieceTypes; ++piece)
      board.occupied[color] |= board.pieces[color][piece];
  }
  board.occupied_all = board.occupied[White] | board.occupied[Black];
}

GPU_PERFT_HD_INLINE Board make_move(const Board &board, Move move) {
  const Color us = board.side_to_move, them = opposite(us);
  const Bitboard from = bit(move.from()), to = bit(move.to());
  const int home = us == White ? 0 : 56;
  const int behind = move.to() + (us == White ? -8 : 8);

  Board next = board;
  for (int piece = 0; piece < kPieceTypes; ++piece) {
    next.pieces[them][piece] &= ~to;
    if (next.pieces[us][piece] & from)
      next.pieces[us][piece] ^= from | to;
  }

  next.ep_square = kNoSquare;
  if (move.is_promotion()) {
    next.pieces[us][Pawn] ^= to;
    next.pieces[us][move.promotion_piece()] |= to;
  } else if (move.kind() == MoveDoublePush) {
    next.ep_square = std::int8_t(behind);
  } else if (move.kind() == MoveEnPassant) {
    next.pieces[them][Pawn] ^= bit(behind);
  } else if (move.kind() == MoveKingCastle) {
    next.pieces[us][Rook] ^= (bit(SQ_H1) | bit(SQ_F1)) << home;
  } else if (move.kind() == MoveQueenCastle) {
    next.pieces[us][Rook] ^= (bit(SQ_A1) | bit(SQ_D1)) << home;
  }

  // Rights end when a king or rook leaves home or a rook is captured there.
  const Bitboard touched = from | to;
  unsigned lost = 0;
  if (touched & (bit(SQ_E1) | bit(SQ_H1)))
    lost |= CastleWhiteKing;
  if (touched & (bit(SQ_E1) | bit(SQ_A1)))
    lost |= CastleWhiteQueen;
  if (touched & (bit(SQ_E8) | bit(SQ_H8)))
    lost |= CastleBlackKing;
  if (touched & (bit(SQ_E8) | bit(SQ_A8)))
    lost |= CastleBlackQueen;
  next.castling_rights &= ~lost;

  next.side_to_move = them;
  update_occupancy(next);
  return next;
}

// Emits pawn moves given by their destinations. All of them share one
// displacement.
template <class Emit>
GPU_PERFT_HD_INLINE void emit_pawn_moves(Bitboard to_set, int displacement,
                                         MoveKind kind, Emit &&emit) {
  while (to_set) {
    const int to = pop_first(to_set), from = to - displacement;
    if (bit(to) & (kRank1 | kRank8)) {
      const unsigned first =
          kind == MoveCapture ? MovePromoCaptureKnight : MovePromoKnight;
      for (unsigned i = 0; i < 4; ++i)
        emit(Move(from, to, first + i));
    } else
      emit(Move(from, to, kind));
  }
}

template <class Emit>
GPU_PERFT_HD_INLINE void emit_piece_moves(int from, Bitboard to_set,
                                          Bitboard them, Emit &&emit) {
  while (to_set) {
    const int to = pop_first(to_set);
    emit(Move(from, to, (them & bit(to)) ? MoveCapture : MoveQuiet));
  }
}

// Passes the legal moves of one side to a sink in groups. A sink either counts
// a group at once or lists its moves.
template <Color Us, class Sink>
GPU_PERFT_HD_INLINE void visit_legal_moves(const Board &board, Sink &&sink) {
  constexpr bool white = Us == White;
  constexpr Color Them = opposite(Us);
  constexpr int home = white ? 0 : 56;
  const auto &ours = board.pieces[Us], &theirs = board.pieces[Them];
  const Bitboard us = board.occupied[Us], them = board.occupied[Them];
  const Bitboard all = board.occupied_all, empty = ~all;
  const Bitboard king = ours[King];
  const int king_square = first_square(king);

  const Bitboard orth = theirs[Rook] | theirs[Queen];
  const Bitboard diag = theirs[Bishop] | theirs[Queen];
  const EightWays attacks = Rays(empty).attacks({orth, orth, diag, diag});
  const Bitboard threats = attacks.any() | behind_king(attacks, king) |
                           knight_attacks(theirs[Knight]) |
                           king_attacks(theirs[King]) |
                           pawn_attacks(Them, theirs[Pawn]);

  const Axes lines = line_attacks(king_square, all);
  const Axes pins = lines & attacks.axes();
  const auto [checkers, targets] =
      find_checks(king, lines, orth, diag,
                  (knight_attacks_from(king_square) & theirs[Knight]) |
                      (pawn_attacks(Us, king) & theirs[Pawn]),
                  us);

  // Pawns
  const auto forward = [](Bitboard set) { return white ? set << 8 : set >> 8; };
  const Bitboard pawns = ours[Pawn];
  const Bitboard one = forward(pawns & ~(pins.rank | pins.diag())) & empty;
  const Bitboard two = forward(one & (white ? kRank3 : kRank6)) & empty;
  const Bitboard east = pawns & ~(pins.orth() | (white ? pins.down : pins.up));
  const Bitboard west = pawns & ~(pins.orth() | (white ? pins.up : pins.down));
  const Bitboard takes = them & targets;
  sink.pawns(one & targets, white ? 8 : -8, MoveQuiet);
  sink.pawns(two & targets, white ? 16 : -16, MoveDoublePush);
  sink.pawns((white ? north_east_one(east) : south_east_one(east)) & takes,
             white ? 9 : -7, MoveCapture);
  sink.pawns((white ? north_west_one(west) : south_west_one(west)) & takes,
             white ? 7 : -9, MoveCapture);
  if (board.ep_square != kNoSquare) {
    const Bitboard to = bit(board.ep_square);
    const Bitboard taken = white ? to >> 8 : to << 8;
    Bitboard sources = pawn_attacks(Them, to) & pawns;
    while (sources) {
      const int from = pop_first(sources);
      const Bitboard after = (all & ~(bit(from) | taken)) | to;
      if (((to | taken) & targets) &&
          en_passant_is_safe(king_square, after, orth, diag))
        sink.single(Move(from, board.ep_square, MoveEnPassant));
    }
  }

  // King
  const unsigned rights = board.castling_rights >> (white ? 0 : 2);
  const Bitboard blocked = (all | threats) >> home;
  if (!checkers && (rights & CastleWhiteKing) &&
      !(blocked & (bit(SQ_F1) | bit(SQ_G1))))
    sink.single(Move(home + SQ_E1, home + SQ_G1, MoveKingCastle));
  if (!checkers && (rights & CastleWhiteQueen) &&
      !(blocked & (bit(SQ_C1) | bit(SQ_D1))) && !(all & bit(home + SQ_B1)))
    sink.single(Move(home + SQ_E1, home + SQ_C1, MoveQueenCastle));
  sink.piece(king_square, king_attacks(king) & ~(threats | us), them);

  // Other pieces
  Bitboard knights = ours[Knight] & ~pins.any();
  while (knights) {
    const int from = pop_first(knights);
    sink.piece(from, knight_attacks_from(from) & targets, them);
  }
  const Axes sliders = unpinned_sliders(ours[Rook] | ours[Queen],
                                        ours[Bishop] | ours[Queen], pins);
  Bitboard movers = sliders.any();
  while (movers) {
    const int from = pop_first(movers);
    const Bitboard to =
        slider_moves(bit(from), line_attacks(from, all), sliders);
    sink.piece(from, to & targets, them);
  }
}

struct CountingSink {
  int count = 0;

  GPU_PERFT_HD_INLINE void pawns(Bitboard to_set, int, MoveKind) {
    count += popcount(to_set) + 3 * popcount(to_set & (kRank1 | kRank8));
  }
  GPU_PERFT_HD_INLINE void piece(int, Bitboard to_set, Bitboard) {
    count += popcount(to_set);
  }
  GPU_PERFT_HD_INLINE void single(Move) { ++count; }
};

template <class Emit> struct ListingSink {
  Emit &emit;

  GPU_PERFT_HD_INLINE void pawns(Bitboard to_set, int displacement,
                                 MoveKind kind) {
    emit_pawn_moves(to_set, displacement, kind, emit);
  }
  GPU_PERFT_HD_INLINE void piece(int from, Bitboard to_set, Bitboard them) {
    emit_piece_moves(from, to_set, them, emit);
  }
  GPU_PERFT_HD_INLINE void single(Move move) { emit(move); }
};

template <Color Us>
GPU_PERFT_HD_INLINE int count_legal_moves(const Board &board) {
  CountingSink sink;
  visit_legal_moves<Us>(board, sink);
  return sink.count;
}

// Passes each legal move to `emit`, always in the same order.
template <Color Us, class Emit>
GPU_PERFT_HD_INLINE void for_each_legal_move(const Board &board, Emit &&emit) {
  visit_legal_moves<Us>(board, ListingSink<Emit>{emit});
}

GPU_PERFT_HD_INLINE int count_legal_moves(const Board &board) {
  return board.side_to_move == White ? count_legal_moves<White>(board)
                                     : count_legal_moves<Black>(board);
}

// `moves` needs room for kMaxMoves.
GPU_PERFT_HD_INLINE int generate_legal_moves(const Board &board, Move *moves) {
  int count = 0;
  const auto store = [&](Move move) { moves[count++] = move; };
  if (board.side_to_move == White)
    for_each_legal_move<White>(board, store);
  else
    for_each_legal_move<Black>(board, store);
  return count;
}

} // namespace gpu_perft
