#include "chess.hpp"
#include "chess_movegen.hpp"

#include <cctype>
#include <cstdlib>
#include <sstream>

namespace gpu_perft {

namespace {

Piece piece_from_char(char c) {
  switch (static_cast<char>(std::tolower(static_cast<unsigned char>(c)))) {
    case 'p': return Pawn;
    case 'n': return Knight;
    case 'b': return Bishop;
    case 'r': return Rook;
    case 'q': return Queen;
    case 'k': return King;
    default: return NoPiece;
  }
}

char promotion_piece_to_char(Piece piece) {
  switch (piece) {
    case Knight: return 'n';
    case Bishop: return 'b';
    case Rook: return 'r';
    case Queen: return 'q';
    default: return 'q';
  }
}

void append_square(std::string& out, int square) {
  out += static_cast<char>('a' + file_of(square));
  out += static_cast<char>('1' + rank_of(square));
}

}  // namespace

bool parse_fen(std::string_view fen, Board& board, std::string& error) {
  board = Board{};

  std::istringstream stream{std::string(fen)};
  std::string placement;
  std::string side_to_move;
  std::string castling;
  std::string ep_square;
  std::string halfmove;
  std::string fullmove;

  if (!(stream >> placement >> side_to_move >> castling >> ep_square)) {
    error = "FEN must contain at least board, side, castling, and ep fields";
    return false;
  }
  stream >> halfmove >> fullmove;

  int rank = 7;
  int file = 0;
  for (char c : placement) {
    if (c == '/') {
      if (file != 8 || rank == 0) {
        error = "Invalid board layout in FEN";
        return false;
      }
      --rank;
      file = 0;
      continue;
    }
    if (std::isdigit(static_cast<unsigned char>(c))) {
      file += c - '0';
      if (file > 8) {
        error = "Too many squares in FEN rank";
        return false;
      }
      continue;
    }

    const auto piece = piece_from_char(c);
    if (piece == NoPiece || file >= 8 || rank < 0) {
      error = "Invalid piece placement in FEN";
      return false;
    }

    const auto color = std::isupper(static_cast<unsigned char>(c)) ? White : Black;
    board.pieces[color][piece] |= bit(rank * 8 + file);
    ++file;
  }

  if (rank != 0 || file != 8) {
    error = "Incomplete board layout in FEN";
    return false;
  }

  if (side_to_move == "w") {
    board.side_to_move = White;
  } else if (side_to_move == "b") {
    board.side_to_move = Black;
  } else {
    error = "Invalid side to move in FEN";
    return false;
  }

  board.castling_rights = 0;
  if (castling != "-") {
    for (char c : castling) {
      switch (c) {
        case 'K': board.castling_rights |= CastleWhiteKing; break;
        case 'Q': board.castling_rights |= CastleWhiteQueen; break;
        case 'k': board.castling_rights |= CastleBlackKing; break;
        case 'q': board.castling_rights |= CastleBlackQueen; break;
        default:
          error = "Invalid castling rights in FEN";
          return false;
      }
    }
  }

  board.ep_square = kNoSquare;
  if (ep_square != "-") {
    if (ep_square.size() != 2 || ep_square[0] < 'a' || ep_square[0] > 'h' || ep_square[1] < '1' || ep_square[1] > '8') {
      error = "Invalid en passant square in FEN";
      return false;
    }
    board.ep_square = static_cast<std::int8_t>((ep_square[1] - '1') * 8 + (ep_square[0] - 'a'));
  }

  board.halfmove_clock = halfmove.empty() ? 0 : static_cast<std::uint16_t>(std::strtoul(halfmove.c_str(), nullptr, 10));
  board.fullmove_number = fullmove.empty() ? 1 : static_cast<std::uint16_t>(std::strtoul(fullmove.c_str(), nullptr, 10));
  recompute_occupancy(board);
  return true;
}

std::string move_to_uci(Move move) {
  std::string out;
  out.reserve(5);
  append_square(out, move.from());
  append_square(out, move.to());
  if (move.is_promotion()) {
    out += promotion_piece_to_char(move.promotion_piece());
  }
  return out;
}

}  // namespace gpu_perft
