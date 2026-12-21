#pragma once

#include "chess_movegen_board.hpp"

namespace gpu_perft {
namespace detail {

GPU_PERFT_HD_INLINE Bitboard find_pinned_pieces(const Board& board, Color color, int king_sq);
GPU_PERFT_HD_INLINE Bitboard find_attacked_squares(
    const Board& board, Color by_color, Bitboard empty_squares, Bitboard my_king);

struct MoveGenerationContext {
  const Board* board = nullptr;
  Color color = White;
  Color enemy = Black;
  Bitboard all_pieces = 0;
  Bitboard my_pieces = 0;
  Bitboard enemy_pieces = 0;
  Bitboard my_king = 0;
  int king_sq = kNoSquare;
  Bitboard pinned = 0;
  Bitboard threatened = 0;

  GPU_PERFT_HD_INLINE Bitboard promotion_rank() const { return color == White ? kRank8 : kRank1; }
  GPU_PERFT_HD_INLINE Bitboard checking_rank_double_push() const { return color == White ? kRank3 : kRank6; }
  GPU_PERFT_HD_INLINE Bitboard ep_target() const { return board->ep_square == kNoSquare ? 0 : bit(board->ep_square); }
  GPU_PERFT_HD_INLINE const Board& board_ref() const { return *board; }
};

struct CheckContext {
  MoveGenerationContext movegen;
  Bitboard attackers = 0;
  Bitboard safe_squares = 0;
  Bitboard ep_target = 0;
};

GPU_PERFT_HD_INLINE MoveGenerationContext make_move_generation_context(const Board& board) {
  MoveGenerationContext ctx;
  ctx.board = &board;
  ctx.color = static_cast<Color>(board.side_to_move);
  ctx.enemy = opposite(ctx.color);
  ctx.all_pieces = board.occupied_all;
  ctx.my_pieces = board.occupied[ctx.color];
  ctx.enemy_pieces = board.occupied[ctx.enemy];
  ctx.my_king = board.pieces[ctx.color][King];
  ctx.king_sq = first_square(ctx.my_king);
  ctx.pinned = find_pinned_pieces(board, ctx.color, ctx.king_sq);
  ctx.threatened = find_attacked_squares(board, ctx.enemy, ~ctx.all_pieces, ctx.my_king);
  return ctx;
}

GPU_PERFT_HD_INLINE CheckContext make_check_context(const MoveGenerationContext& ctx) {
  CheckContext result;
  result.movegen = ctx;
  const auto& board = ctx.board_ref();
  const Bitboard my_king = ctx.my_king;

  const Bitboard enemy_pawns = board.pieces[ctx.enemy][Pawn];
  const Bitboard enemy_knights = board.pieces[ctx.enemy][Knight];
  const Bitboard enemy_bishops = board.pieces[ctx.enemy][Bishop] | board.pieces[ctx.enemy][Queen];
  const Bitboard enemy_rooks = board.pieces[ctx.enemy][Rook] | board.pieces[ctx.enemy][Queen];

  result.attackers |= pawn_attacks_parallel(ctx.color, my_king) & enemy_pawns;
  result.attackers |= knight_attacks_parallel(my_king) & enemy_knights;
  result.attackers |= bishop_attacks_fast(ctx.king_sq, ctx.all_pieces) & enemy_bishops;
  result.attackers |= rook_attacks_fast(ctx.king_sq, ctx.all_pieces) & enemy_rooks;
  if (result.attackers) {
    result.safe_squares = result.attackers;
    const int attacker_sq = first_square(result.attackers);
    const Piece attacker_piece = piece_on(board, ctx.enemy, attacker_sq);
    if (attacker_piece == Bishop || attacker_piece == Rook || attacker_piece == Queen) {
      result.safe_squares |= squares_between(ctx.king_sq, attacker_sq);
    }
  }
  result.ep_target = ctx.ep_target();
  return result;
}

GPU_PERFT_HD_INLINE Bitboard find_pinned_pieces(const Board& board, Color color, int king_sq) {
  const Color enemy = opposite(color);
  const Bitboard all_pieces = board.occupied_all;
  const Bitboard enemy_bishops = board.pieces[enemy][Bishop] | board.pieces[enemy][Queen];
  const Bitboard enemy_rooks = board.pieces[enemy][Rook] | board.pieces[enemy][Queen];

  Bitboard bishop_pinners = bishop_attacks_fast(king_sq, 0) & enemy_bishops;
  Bitboard rook_pinners = rook_attacks_fast(king_sq, 0) & enemy_rooks;

  Bitboard pinned = 0;
  Bitboard attackers = bishop_pinners | rook_pinners;
  while (attackers) {
    const Bitboard attacker = attackers & -attackers;
    const int attacker_sq = first_square(attacker);
    const Bitboard blockers = squares_between(attacker_sq, king_sq) & all_pieces;
    if (is_singular(blockers)) {
      pinned |= blockers;
    }
    attackers ^= attacker;
  }
  return pinned;
}

GPU_PERFT_HD_INLINE Bitboard find_attacked_squares(
    const Board& board, Color by_color, Bitboard empty_squares, Bitboard my_king) {
  const Bitboard enemy_pawns = board.pieces[by_color][Pawn];
  const Bitboard enemy_knights = board.pieces[by_color][Knight];
  const Bitboard enemy_bishops = board.pieces[by_color][Bishop] | board.pieces[by_color][Queen];
  const Bitboard enemy_rooks = board.pieces[by_color][Rook] | board.pieces[by_color][Queen];
  const Bitboard enemy_king = board.pieces[by_color][King];

  Bitboard attacked = 0;
  attacked |= pawn_attacks_parallel(by_color, enemy_pawns);
  attacked |= knight_attacks_parallel(enemy_knights);
  const Bitboard occupancy = ~empty_squares & ~my_king;
  attacked |= multi_bishop_attacks(enemy_bishops, occupancy);
  attacked |= multi_rook_attacks(enemy_rooks, occupancy);
  attacked |= king_attacks_parallel(enemy_king);
  return attacked;
}

template<class Output>
GPU_PERFT_HD_INLINE void push_move(
    Output out_moves,
    int& count,
    int from,
    int to,
    std::uint8_t flags,
    std::uint8_t promotion = NoPiece) {
  out_moves[count++] = Move::encode(from, to, flags, static_cast<Piece>(promotion));
}

template<class Output>
GPU_PERFT_HD_INLINE void append_attacks_as_moves(
    Bitboard attacks,
    int from,
    Output out_moves,
    int& count,
    const Board& board,
    Color color,
    bool is_pawn = false,
    int promotion_rank = -1) {
  const Color enemy = opposite(color);
  while (attacks) {
    const int to = pop_lsb(attacks);
    const bool is_capture = (board.occupied[enemy] & bit(to)) != 0;
    const bool is_promotion = is_pawn && (rank_of(to) == promotion_rank);
    if (is_promotion) {
      push_move(out_moves, count, from, to, (is_capture ? Capture : Quiet) | PromotionFlag, Queen);
      push_move(out_moves, count, from, to, (is_capture ? Capture : Quiet) | PromotionFlag, Rook);
      push_move(out_moves, count, from, to, (is_capture ? Capture : Quiet) | PromotionFlag, Bishop);
      push_move(out_moves, count, from, to, (is_capture ? Capture : Quiet) | PromotionFlag, Knight);
    } else {
      push_move(out_moves, count, from, to, is_capture ? Capture : Quiet);
    }
  }
}

template <Color color>
GPU_PERFT_HD_INLINE int count_moves_out_of_check(const CheckContext& ctx) {
  const auto& board = ctx.movegen.board_ref();
  const Color enemy = opposite(color);
  const Bitboard all_pieces = ctx.movegen.all_pieces;
  const Bitboard my_pieces = ctx.movegen.my_pieces;
  const Bitboard enemy_pieces = ctx.movegen.enemy_pieces;
  const Bitboard pinned = ctx.movegen.pinned;
  const Bitboard threatened = ctx.movegen.threatened;
  const int king_sq = ctx.movegen.king_sq;
  const Bitboard my_king = ctx.movegen.my_king;

  int n_moves = 0;
  Bitboard king_moves = king_attacks_parallel(my_king) & ~(threatened | my_pieces);
  n_moves += popcount(king_moves);
  if (!is_singular(ctx.attackers)) {
    return n_moves;
  }

  const Bitboard safe_squares = ctx.safe_squares;
  Bitboard movable_pieces = my_pieces & ~pinned;

  Bitboard my_pawns = board.pieces[color][Pawn] & movable_pieces;
  while (my_pawns) {
    const Bitboard pawn = my_pawns & -my_pawns;
    const int pawn_sq = first_square(pawn);
    Bitboard dst = forward_one<color>(pawn);
    dst &= ~all_pieces;
    if (dst) {
      if (dst & safe_squares) {
        n_moves += (dst & promotion_rank<color>()) ? 4 : 1;
      } else {
        Bitboard dst2 = forward_one<color>(dst & double_push_rank<color>());
        dst2 &= safe_squares;
        dst2 &= ~all_pieces;
        if (dst2) ++n_moves;
      }
    }
    Bitboard west_cap = pawn_west_attacks<color>(pawn);
    Bitboard east_cap = pawn_east_attacks<color>(pawn);
    Bitboard cap = (west_cap | east_cap) & enemy_pieces & safe_squares;
    if (cap) {
      n_moves += (cap & promotion_rank<color>()) ? 4 : 1;
    }
    cap = (west_cap | east_cap) & ctx.ep_target;
    if (cap) {
      const Bitboard ep_captured = backward_one<color>(ctx.ep_target);
      if ((cap | ep_captured) & safe_squares) {
        const Bitboard propagator = (~all_pieces) | ep_captured | pawn;
        const Bitboard causes_check =
            (east_attacks(board.pieces[enemy][Rook] | board.pieces[enemy][Queen], propagator) |
             west_attacks(board.pieces[enemy][Rook] | board.pieces[enemy][Queen], propagator)) & my_king;
        if (!causes_check) ++n_moves;
      }
    }
    my_pawns ^= pawn;
  }

  Bitboard my_knights = board.pieces[color][Knight] & movable_pieces;
  while (my_knights) {
    const Bitboard knight = my_knights & -my_knights;
    n_moves += popcount(knight_attacks_parallel(knight) & safe_squares);
    my_knights ^= knight;
  }

  Bitboard my_bishops = board.pieces[color][Bishop] | board.pieces[color][Queen];
  Bitboard bishops = my_bishops & pinned;
  while (bishops) {
    const Bitboard bishop = bishops & -bishops;
    const int sq = first_square(bishop);
    Bitboard moves = bishop_attacks_fast(sq, all_pieces) & ~my_pieces;
    moves &= squares_in_line(sq, king_sq) & safe_squares;
    n_moves += popcount(moves);
    bishops ^= bishop;
  }
  bishops = my_bishops & ~pinned;
  while (bishops) {
    const Bitboard bishop = bishops & -bishops;
    const int sq = first_square(bishop);
    n_moves += popcount(bishop_attacks_fast(sq, all_pieces) & safe_squares);
    bishops ^= bishop;
  }

  Bitboard my_rooks = board.pieces[color][Rook] | board.pieces[color][Queen];
  Bitboard rooks = my_rooks & pinned;
  while (rooks) {
    const Bitboard rook = rooks & -rooks;
    const int sq = first_square(rook);
    Bitboard moves = rook_attacks_fast(sq, all_pieces) & ~my_pieces;
    moves &= squares_in_line(sq, king_sq) & safe_squares;
    n_moves += popcount(moves);
    rooks ^= rook;
  }
  rooks = my_rooks & ~pinned;
  while (rooks) {
    const Bitboard rook = rooks & -rooks;
    const int sq = first_square(rook);
    n_moves += popcount(rook_attacks_fast(sq, all_pieces) & safe_squares);
    rooks ^= rook;
  }

  return n_moves;
}

template <Color color>
GPU_PERFT_HD_INLINE int count_legal_moves(const Board& board) {
  const MoveGenerationContext ctx = make_move_generation_context(board);
  const CheckContext check_ctx = make_check_context(ctx);
  if (check_ctx.attackers) {
    return count_moves_out_of_check<color>(check_ctx);
  }

  int n_moves = 0;
  const Bitboard promotion = promotion_rank<color>();
  const Bitboard checking_rank_double_push = double_push_rank<color>();
  Bitboard ep_target = ctx.ep_target();
  if (ep_target) {
    const Bitboard ep_captured = backward_one<color>(ep_target);
    const Bitboard ep_sources = (east_one(ep_captured) | west_one(ep_captured)) & board.pieces[color][Pawn];
    Bitboard sources = ep_sources;
    while (sources) {
      const Bitboard pawn = sources & -sources;
      const int pawn_sq = first_square(pawn);
      if (ctx.pinned & pawn) {
        if (ep_target & squares_in_line(pawn_sq, ctx.king_sq)) ++n_moves;
      } else {
        const Bitboard propagator = (~ctx.all_pieces) | ep_captured | pawn;
        const Bitboard causes_check = (east_attacks(board.pieces[opposite(color)][Rook] | board.pieces[opposite(color)][Queen], propagator) |
                                       west_attacks(board.pieces[opposite(color)][Rook] | board.pieces[opposite(color)][Queen], propagator)) & ctx.my_king;
        if (!causes_check) ++n_moves;
      }
      sources ^= pawn;
    }
  }

  Bitboard my_pawns = board.pieces[color][Pawn];
  Bitboard pinned_pawns = my_pawns & ctx.pinned;
  while (pinned_pawns) {
    const Bitboard pawn = pinned_pawns & -pinned_pawns;
    const int pawn_sq = first_square(pawn);
    const Bitboard line = squares_in_line(pawn_sq, ctx.king_sq);
    Bitboard dst = forward_one<color>(pawn);
    dst &= line;
    dst &= ~ctx.all_pieces;
    if (dst) {
      n_moves += (dst & promotion) ? 4 : 1;
      Bitboard dst2 = forward_one<color>(dst & checking_rank_double_push);
      dst2 &= ~ctx.all_pieces;
      if (dst2) ++n_moves;
    }
    Bitboard cap = pawn_west_attacks<color>(pawn) | pawn_east_attacks<color>(pawn);
    cap &= line & ctx.enemy_pieces;
    if (cap) {
      n_moves += (cap & promotion) ? 4 : 1;
    }
    pinned_pawns ^= pawn;
  }

  my_pawns &= ~ctx.pinned;
  Bitboard dsts = forward_one<color>(my_pawns);
  dsts &= ~ctx.all_pieces;
  n_moves += popcount(dsts);
  n_moves += 3 * popcount(dsts & promotion);
  dsts = forward_one<color>(dsts & checking_rank_double_push);
  dsts &= ~ctx.all_pieces;
  n_moves += popcount(dsts);

  dsts = pawn_west_attacks<color>(my_pawns);
  dsts &= ctx.enemy_pieces;
  n_moves += popcount(dsts);
  n_moves += 3 * popcount(dsts & promotion);

  dsts = pawn_east_attacks<color>(my_pawns);
  dsts &= ctx.enemy_pieces;
  n_moves += popcount(dsts);
  n_moves += 3 * popcount(dsts & promotion);

  if constexpr (color == White) {
    if ((board.castling_rights & CastleWhiteKing) && !(ctx.all_pieces & (bit(SQ_F1) | bit(SQ_G1))) && !(ctx.threatened & (bit(SQ_F1) | bit(SQ_G1)))) ++n_moves;
    if ((board.castling_rights & CastleWhiteQueen) && !(ctx.all_pieces & (bit(SQ_B1) | bit(SQ_C1) | bit(SQ_D1))) && !(ctx.threatened & (bit(SQ_C1) | bit(SQ_D1)))) ++n_moves;
  } else {
    if ((board.castling_rights & CastleBlackKing) && !(ctx.all_pieces & (bit(SQ_F8) | bit(SQ_G8))) && !(ctx.threatened & (bit(SQ_F8) | bit(SQ_G8)))) ++n_moves;
    if ((board.castling_rights & CastleBlackQueen) && !(ctx.all_pieces & (bit(SQ_B8) | bit(SQ_C8) | bit(SQ_D8))) && !(ctx.threatened & (bit(SQ_C8) | bit(SQ_D8)))) ++n_moves;
  }

  n_moves += popcount(king_attacks_parallel(ctx.my_king) & ~(ctx.threatened | ctx.my_pieces));

  Bitboard my_knights = board.pieces[color][Knight] & ~ctx.pinned;
  while (my_knights) {
    const Bitboard knight = my_knights & -my_knights;
    n_moves += popcount(knight_attacks_parallel(knight) & ~ctx.my_pieces);
    my_knights ^= knight;
  }

  Bitboard my_bishops = (board.pieces[color][Bishop] | board.pieces[color][Queen]);
  Bitboard bishops = my_bishops & ctx.pinned;
  while (bishops) {
    const Bitboard bishop = bishops & -bishops;
    const int sq = first_square(bishop);
    Bitboard moves = bishop_attacks_fast(sq, ctx.all_pieces) & ~ctx.my_pieces;
    moves &= squares_in_line(sq, ctx.king_sq);
    n_moves += popcount(moves);
    bishops ^= bishop;
  }
  bishops = my_bishops & ~ctx.pinned;
  while (bishops) {
    const Bitboard bishop = bishops & -bishops;
    const int sq = first_square(bishop);
    n_moves += popcount(bishop_attacks_fast(sq, ctx.all_pieces) & ~ctx.my_pieces);
    bishops ^= bishop;
  }

  Bitboard my_rooks = board.pieces[color][Rook] | board.pieces[color][Queen];
  Bitboard rooks = my_rooks & ctx.pinned;
  while (rooks) {
    const Bitboard rook = rooks & -rooks;
    const int sq = first_square(rook);
    Bitboard moves = rook_attacks_fast(sq, ctx.all_pieces) & ~ctx.my_pieces;
    moves &= squares_in_line(sq, ctx.king_sq);
    n_moves += popcount(moves);
    rooks ^= rook;
  }
  rooks = my_rooks & ~ctx.pinned;
  while (rooks) {
    const Bitboard rook = rooks & -rooks;
    const int sq = first_square(rook);
    n_moves += popcount(rook_attacks_fast(sq, ctx.all_pieces) & ~ctx.my_pieces);
    rooks ^= rook;
  }

  return n_moves;
}

template <Color color, class Output>
GPU_PERFT_HD_INLINE void generate_moves_out_of_check(
    const CheckContext& ctx, Output out_moves, int& count) {
  const auto& board = ctx.movegen.board_ref();
  const Color enemy = opposite(color);
  const Bitboard all_pieces = ctx.movegen.all_pieces;
  const Bitboard my_pieces = ctx.movegen.my_pieces;
  const Bitboard enemy_pieces = ctx.movegen.enemy_pieces;
  const Bitboard pinned = ctx.movegen.pinned;
  const Bitboard threatened = ctx.movegen.threatened;
  const int king_sq = ctx.movegen.king_sq;
  const Bitboard my_king = ctx.movegen.my_king;

  Bitboard king_moves = king_attacks_parallel(my_king) & ~(threatened | my_pieces);
  while (king_moves) {
    const Bitboard dst = king_moves & -king_moves;
    push_move(out_moves, count, king_sq, first_square(dst), (enemy_pieces & dst) ? Capture : Quiet);
    king_moves ^= dst;
  }

  if (!is_singular(ctx.attackers)) {
    return;
  }

  const Bitboard safe_squares = ctx.safe_squares;
  const Bitboard checking_rank_double_push = double_push_rank<color>();
  Bitboard my_pawns = board.pieces[color][Pawn] & ~pinned;

  Bitboard ep_target = ctx.ep_target;
  if (ep_target) {
    const Bitboard ep_captured = backward_one<color>(ep_target);
    const Bitboard ep_resolves_check = (ep_target | ep_captured) & safe_squares;
    const Bitboard ep_sources = (east_one(ep_captured) | west_one(ep_captured)) & board.pieces[color][Pawn];
    if (ep_resolves_check) {
      Bitboard sources = ep_sources;
      while (sources) {
        const Bitboard pawn = sources & -sources;
        const int pawn_sq = first_square(pawn);
        if (pinned & pawn) {
          if (ep_target & squares_in_line(pawn_sq, king_sq)) {
            push_move(out_moves, count, pawn_sq, first_square(ep_target), static_cast<std::uint8_t>(Capture | EnPassant));
          }
        } else {
          const Bitboard propagator = (~all_pieces) | ep_captured | pawn;
          const Bitboard causes_check = (east_attacks(board.pieces[enemy][Rook] | board.pieces[enemy][Queen], propagator) |
                                         west_attacks(board.pieces[enemy][Rook] | board.pieces[enemy][Queen], propagator)) & my_king;
          if (!causes_check) {
            push_move(out_moves, count, pawn_sq, first_square(ep_target), static_cast<std::uint8_t>(Capture | EnPassant));
          }
        }
        sources ^= pawn;
      }
    }
  }

  Bitboard pinned_pawns = board.pieces[color][Pawn] & pinned;
  while (pinned_pawns) {
    const Bitboard pawn = pinned_pawns & -pinned_pawns;
    const int pawn_sq = first_square(pawn);
    const Bitboard line = squares_in_line(pawn_sq, king_sq);
    Bitboard dst = forward_one(color, pawn);
    dst &= line;
    dst &= ~all_pieces;
    if (dst) {
      const Bitboard push = dst & safe_squares;
      if (push) {
        detail::append_attacks_as_moves(push, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
      }
      Bitboard dst2 = forward_one(color, dst & checking_rank_double_push);
      dst2 &= safe_squares;
      dst2 &= ~all_pieces;
      if (dst2) {
        push_move(out_moves, count, pawn_sq, first_square(dst2), DoublePush);
      }
    }
    Bitboard cap = pawn_west_attacks<color>(pawn) | pawn_east_attacks<color>(pawn);
    cap &= line & enemy_pieces & safe_squares;
    if (cap) {
      detail::append_attacks_as_moves(cap, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
    }
    pinned_pawns ^= pawn;
  }

  my_pawns &= ~pinned;
  while (my_pawns) {
    const Bitboard pawn = my_pawns & -my_pawns;
    const int pawn_sq = first_square(pawn);
    Bitboard dst = forward_one<color>(pawn);
    dst &= ~all_pieces;
    if (dst) {
      const Bitboard push = dst & safe_squares;
      if (push) {
        detail::append_attacks_as_moves(push, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
      }
      Bitboard dst2 = forward_one<color>(dst & checking_rank_double_push);
      dst2 &= safe_squares;
      dst2 &= ~all_pieces;
      if (dst2) {
        push_move(out_moves, count, pawn_sq, first_square(dst2), DoublePush);
      }
    }
    Bitboard cap = pawn_west_attacks<color>(pawn);
    cap &= enemy_pieces & safe_squares;
    if (cap) detail::append_attacks_as_moves(cap, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
    cap = pawn_east_attacks<color>(pawn);
    cap &= enemy_pieces & safe_squares;
    if (cap) detail::append_attacks_as_moves(cap, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
    my_pawns ^= pawn;
  }

  Bitboard my_knights = board.pieces[color][Knight] & ~pinned;
  while (my_knights) {
    const Bitboard knight = my_knights & -my_knights;
    const int sq = first_square(knight);
    detail::append_attacks_as_moves(knight_attacks_parallel(bit(sq)) & safe_squares, sq, out_moves, count, board, color);
    my_knights ^= knight;
  }

  Bitboard my_bishops = (board.pieces[color][Bishop] | board.pieces[color][Queen]);
  Bitboard bishops = my_bishops & pinned;
  while (bishops) {
    const Bitboard bishop = bishops & -bishops;
    const int sq = first_square(bishop);
    Bitboard moves = bishop_attacks_fast(sq, all_pieces) & ~my_pieces;
    moves &= squares_in_line(sq, king_sq) & safe_squares;
    detail::append_attacks_as_moves(moves, sq, out_moves, count, board, color);
    bishops ^= bishop;
  }
  bishops = my_bishops & ~pinned;
  while (bishops) {
    const Bitboard bishop = bishops & -bishops;
    const int sq = first_square(bishop);
    detail::append_attacks_as_moves(bishop_attacks_fast(sq, all_pieces) & safe_squares, sq, out_moves, count, board, color);
    bishops ^= bishop;
  }

  Bitboard my_rooks = board.pieces[color][Rook] | board.pieces[color][Queen];
  Bitboard rooks = my_rooks & pinned;
  while (rooks) {
    const Bitboard rook = rooks & -rooks;
    const int sq = first_square(rook);
    Bitboard moves = rook_attacks_fast(sq, all_pieces) & ~my_pieces;
    moves &= squares_in_line(sq, king_sq) & safe_squares;
    detail::append_attacks_as_moves(moves, sq, out_moves, count, board, color);
    rooks ^= rook;
  }
  rooks = my_rooks & ~pinned;
  while (rooks) {
    const Bitboard rook = rooks & -rooks;
    const int sq = first_square(rook);
    detail::append_attacks_as_moves(rook_attacks_fast(sq, all_pieces) & safe_squares, sq, out_moves, count, board, color);
    rooks ^= rook;
  }
}

template <Color color, class Output>
GPU_PERFT_HD_INLINE int generate_legal_moves(const Board& board, Output out_moves) {
  const MoveGenerationContext ctx = make_move_generation_context(board);
  int count = 0;

  const CheckContext check_ctx = make_check_context(ctx);
  if (check_ctx.attackers) {
    generate_moves_out_of_check<color>(check_ctx, out_moves, count);
    return count;
  }

  const Bitboard checking_rank_double_push = double_push_rank<color>();
  const Bitboard promotion_mask = promotion_rank<color>();
  Bitboard ep_target = ctx.ep_target();
  if (ep_target) {
    const Bitboard ep_captured = backward_one<color>(ep_target);
    Bitboard ep_sources = (east_one(ep_captured) | west_one(ep_captured)) & ctx.board_ref().pieces[color][Pawn];
    while (ep_sources) {
      const Bitboard pawn = ep_sources & -ep_sources;
      const int pawn_sq = first_square(pawn);
      if (ctx.pinned & pawn) {
        if (ep_target & squares_in_line(pawn_sq, ctx.king_sq)) {
          push_move(out_moves, count, pawn_sq, first_square(ep_target), static_cast<std::uint8_t>(Capture | EnPassant));
        }
      } else {
        const Bitboard propagator = (~ctx.all_pieces) | ep_captured | pawn;
        const Bitboard causes_check = (east_attacks(ctx.board_ref().pieces[opposite(color)][Rook] | ctx.board_ref().pieces[opposite(color)][Queen], propagator) |
                                       west_attacks(ctx.board_ref().pieces[opposite(color)][Rook] | ctx.board_ref().pieces[opposite(color)][Queen], propagator)) & ctx.my_king;
        if (!causes_check) {
          push_move(out_moves, count, pawn_sq, first_square(ep_target), static_cast<std::uint8_t>(Capture | EnPassant));
        }
      }
      ep_sources ^= pawn;
    }
  }

  Bitboard my_pawns = ctx.board_ref().pieces[color][Pawn];
  Bitboard pinned_pawns = my_pawns & ctx.pinned;
  while (pinned_pawns) {
    const Bitboard pawn = pinned_pawns & -pinned_pawns;
    const int pawn_sq = first_square(pawn);
    const Bitboard line = squares_in_line(pawn_sq, ctx.king_sq);
    Bitboard dst = forward_one<color>(pawn);
    dst &= line;
    dst &= ~ctx.all_pieces;
    if (dst) {
      detail::append_attacks_as_moves(dst, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
      Bitboard dst2 = forward_one<color>(dst & checking_rank_double_push);
      dst2 &= ~ctx.all_pieces;
      if (dst2) push_move(out_moves, count, pawn_sq, first_square(dst2), DoublePush);
    }
    Bitboard cap = pawn_west_attacks<color>(pawn) | pawn_east_attacks<color>(pawn);
    cap &= line & ctx.enemy_pieces;
    if (cap) detail::append_attacks_as_moves(cap, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
    pinned_pawns ^= pawn;
  }

  my_pawns &= ~ctx.pinned;
  while (my_pawns) {
    const Bitboard pawn = my_pawns & -my_pawns;
    const int pawn_sq = first_square(pawn);
    Bitboard dst = forward_one<color>(pawn);
    dst &= ~ctx.all_pieces;
    if (dst) {
      detail::append_attacks_as_moves(dst, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
      Bitboard dst2 = forward_one<color>(dst & checking_rank_double_push);
      dst2 &= ~ctx.all_pieces;
      if (dst2) push_move(out_moves, count, pawn_sq, first_square(dst2), DoublePush);
    }
    Bitboard cap = pawn_west_attacks<color>(pawn);
    cap &= ctx.enemy_pieces;
    if (cap) detail::append_attacks_as_moves(cap, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
    cap = pawn_east_attacks<color>(pawn);
    cap &= ctx.enemy_pieces;
    if (cap) detail::append_attacks_as_moves(cap, pawn_sq, out_moves, count, board, color, true, color == White ? 7 : 0);
    my_pawns ^= pawn;
  }

  if constexpr (color == White) {
    if ((board.castling_rights & CastleWhiteKing) && !(ctx.all_pieces & (bit(SQ_F1) | bit(SQ_G1))) && !(ctx.threatened & (bit(SQ_F1) | bit(SQ_G1)))) {
      push_move(out_moves, count, SQ_E1, SQ_G1, KingCastle);
    }
    if ((board.castling_rights & CastleWhiteQueen) && !(ctx.all_pieces & (bit(SQ_B1) | bit(SQ_C1) | bit(SQ_D1))) && !(ctx.threatened & (bit(SQ_C1) | bit(SQ_D1)))) {
      push_move(out_moves, count, SQ_E1, SQ_C1, QueenCastle);
    }
  } else {
    if ((board.castling_rights & CastleBlackKing) && !(ctx.all_pieces & (bit(SQ_F8) | bit(SQ_G8))) && !(ctx.threatened & (bit(SQ_F8) | bit(SQ_G8)))) {
      push_move(out_moves, count, SQ_E8, SQ_G8, KingCastle);
    }
    if ((board.castling_rights & CastleBlackQueen) && !(ctx.all_pieces & (bit(SQ_B8) | bit(SQ_C8) | bit(SQ_D8))) && !(ctx.threatened & (bit(SQ_C8) | bit(SQ_D8)))) {
      push_move(out_moves, count, SQ_E8, SQ_C8, QueenCastle);
    }
  }

  Bitboard king_moves = king_attacks_parallel(ctx.my_king) & ~(ctx.threatened | ctx.my_pieces);
  while (king_moves) {
    const Bitboard dst = king_moves & -king_moves;
    push_move(out_moves, count, ctx.king_sq, first_square(dst), (ctx.enemy_pieces & dst) ? Capture : Quiet);
    king_moves ^= dst;
  }

  Bitboard my_knights = board.pieces[color][Knight] & ~ctx.pinned;
  while (my_knights) {
    const Bitboard knight = my_knights & -my_knights;
    const int sq = first_square(knight);
    detail::append_attacks_as_moves(knight_attacks_parallel(bit(sq)) & ~ctx.my_pieces, sq, out_moves, count, board, color);
    my_knights ^= knight;
  }

  Bitboard my_bishops = board.pieces[color][Bishop] | board.pieces[color][Queen];
  Bitboard bishops = my_bishops & ctx.pinned;
  while (bishops) {
    const Bitboard bishop = bishops & -bishops;
    const int sq = first_square(bishop);
    Bitboard moves = bishop_attacks_fast(sq, ctx.all_pieces) & ~ctx.my_pieces;
    moves &= squares_in_line(sq, ctx.king_sq);
    detail::append_attacks_as_moves(moves, sq, out_moves, count, board, color);
    bishops ^= bishop;
  }
  bishops = my_bishops & ~ctx.pinned;
  while (bishops) {
    const Bitboard bishop = bishops & -bishops;
    const int sq = first_square(bishop);
    detail::append_attacks_as_moves(bishop_attacks_fast(sq, ctx.all_pieces) & ~ctx.my_pieces, sq, out_moves, count, board, color);
    bishops ^= bishop;
  }

  Bitboard my_rooks = board.pieces[color][Rook] | board.pieces[color][Queen];
  Bitboard rooks = my_rooks & ctx.pinned;
  while (rooks) {
    const Bitboard rook = rooks & -rooks;
    const int sq = first_square(rook);
    Bitboard moves = rook_attacks_fast(sq, ctx.all_pieces) & ~ctx.my_pieces;
    moves &= squares_in_line(sq, ctx.king_sq);
    detail::append_attacks_as_moves(moves, sq, out_moves, count, board, color);
    rooks ^= rook;
  }
  rooks = my_rooks & ~ctx.pinned;
  while (rooks) {
    const Bitboard rook = rooks & -rooks;
    const int sq = first_square(rook);
    detail::append_attacks_as_moves(rook_attacks_fast(sq, ctx.all_pieces) & ~ctx.my_pieces, sq, out_moves, count, board, color);
    rooks ^= rook;
  }

  return count;
}

}  // namespace detail

GPU_PERFT_HD_INLINE Bitboard find_pinned_pieces(const Board& board, Color color, int king_sq) {
  return detail::find_pinned_pieces(board, color, king_sq);
}

GPU_PERFT_HD_INLINE Bitboard find_attacked_squares(
    const Board& board, Color by_color, Bitboard empty_squares, Bitboard my_king) {
  return detail::find_attacked_squares(board, by_color, empty_squares, my_king);
}

GPU_PERFT_HD_INLINE void push_move(
    Move* out_moves,
    int& count,
    int from,
    int to,
    std::uint8_t flags,
    std::uint8_t promotion = NoPiece) {
  detail::push_move(out_moves, count, from, to, flags, promotion);
}

GPU_PERFT_HD_INLINE void append_attacks_as_moves(
    Bitboard attacks,
    int from,
    Move* out_moves,
    int& count,
    const Board& board,
    Color color,
    bool is_pawn = false,
    int promotion_rank = -1) {
  detail::append_attacks_as_moves(attacks, from, out_moves, count, board, color, is_pawn, promotion_rank);
}

GPU_PERFT_HD_INLINE int count_moves_out_of_check(const detail::CheckContext& ctx) {
  switch (ctx.movegen.color) {
    case White: return detail::count_moves_out_of_check<White>(ctx);
    case Black: return detail::count_moves_out_of_check<Black>(ctx);
  }
  return 0;
}

GPU_PERFT_HD_INLINE int count_legal_moves(const Board& board) {
  switch (static_cast<Color>(board.side_to_move)) {
    case White: return detail::count_legal_moves<White>(board);
    case Black: return detail::count_legal_moves<Black>(board);
  }
  return 0;
}

GPU_PERFT_HD_INLINE void generate_moves_out_of_check(
    const detail::CheckContext& ctx, Move* out_moves, int& count) {
  switch (ctx.movegen.color) {
    case White: detail::generate_moves_out_of_check<White>(ctx, out_moves, count); return;
    case Black: detail::generate_moves_out_of_check<Black>(ctx, out_moves, count); return;
  }
}

GPU_PERFT_HD_INLINE int generate_legal_moves(const Board& board, Move* out_moves) {
  switch (static_cast<Color>(board.side_to_move)) {
    case White: return detail::generate_legal_moves<White>(board, out_moves);
    case Black: return detail::generate_legal_moves<Black>(board, out_moves);
  }
  return 0;
}

}  // namespace gpu_perft
