#include "chess.hpp"

#include <cctype>
#include <sstream>

#include "chess_movegen.hpp"

namespace gpu_perft {

namespace {

constexpr std::string_view kPieceLetters = "pnbrqk";
constexpr std::string_view kCastlingLetters = "KQkq";

const char *parse_placement(const std::string &placement, Board &board) {
  int rank = 7;
  int file = 0;
  for (const char c : placement) {
    const auto letter = static_cast<unsigned char>(c);
    if (c == '/') {
      if (file != 8 || rank == 0)
        return "Invalid board layout in FEN";
      --rank;
      file = 0;
    } else if (std::isdigit(letter)) {
      file += c - '0';
      if (file > 8)
        return "Too many squares in FEN rank";
    } else {
      const auto piece = kPieceLetters.find(char(std::tolower(letter)));
      if (piece == std::string_view::npos || file >= 8)
        return "Invalid piece placement in FEN";
      const Color color = std::isupper(letter) ? White : Black;
      board.pieces[color][piece] |= bit(rank * 8 + file);
      ++file;
    }
  }
  return rank == 0 && file == 8 ? nullptr : "Incomplete board layout in FEN";
}

// Returns an error message, or null on success.
const char *parse_fields(std::string_view fen, Board &board) {
  std::istringstream stream{std::string(fen)};
  std::string placement, side, castling, ep;
  if (!(stream >> placement >> side >> castling >> ep))
    return "FEN must contain at least board, side, castling, and ep fields";

  if (const char *error = parse_placement(placement, board))
    return error;

  if (side != "w" && side != "b")
    return "Invalid side to move in FEN";
  board.side_to_move = side == "w" ? White : Black;

  if (castling != "-") {
    for (const char c : castling) {
      const auto right = kCastlingLetters.find(c);
      if (right == std::string_view::npos)
        return "Invalid castling rights in FEN";
      board.castling_rights |= 1 << right;
    }
  }

  if (ep != "-") {
    if (ep.size() != 2 || ep[0] < 'a' || ep[0] > 'h' || ep[1] < '1' ||
        ep[1] > '8')
      return "Invalid en passant square in FEN";
    board.ep_square = std::int8_t((ep[1] - '1') * 8 + (ep[0] - 'a'));
  }

  update_occupancy(board);
  // Packed boards rely on this.
  if (popcount(board.occupied_all) > 32)
    return "More than 32 pieces in FEN";

  // Drop rights without a king and rook at home, and an occupied target square.
  for (int side = 0; side < kColors; ++side) {
    const int home = side == White ? 0 : 56, shift = side == White ? 0 : 2;
    const Bitboard king = board.pieces[side][King];
    const Bitboard rooks = board.pieces[side][Rook];
    if (!(king & bit(home + SQ_E1)) || !(rooks & bit(home + SQ_H1)))
      board.castling_rights &= ~(CastleWhiteKing << shift);
    if (!(king & bit(home + SQ_E1)) || !(rooks & bit(home + SQ_A1)))
      board.castling_rights &= ~(CastleWhiteQueen << shift);
  }
  if (board.ep_square != kNoSquare &&
      (board.occupied_all & bit(board.ep_square)))
    board.ep_square = kNoSquare;
  return nullptr;
}

void append_square(std::string &out, int square) {
  out += char('a' + file_of(square));
  out += char('1' + rank_of(square));
}

} // namespace

bool parse_fen(std::string_view fen, Board &board, std::string &error) {
  board = Board{};
  const char *message = parse_fields(fen, board);
  if (message)
    error = message;
  return !message;
}

std::string move_to_uci(Move move) {
  std::string out;
  append_square(out, move.from());
  append_square(out, move.to());
  if (move.is_promotion())
    out += kPieceLetters[move.promotion_piece()];
  return out;
}

} // namespace gpu_perft
