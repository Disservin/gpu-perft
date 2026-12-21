#pragma once

#include <string>
#include <string_view>

#include "chess_types.hpp"

namespace gpu_perft {

constexpr const char *kStartPosFen =
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// The move clocks are optional and ignored.
bool parse_fen(std::string_view fen, Board &board, std::string &error);
std::string move_to_uci(Move move);

} // namespace gpu_perft
