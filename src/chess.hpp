#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "chess_types.hpp"

namespace gpu_perft {

bool parse_fen(std::string_view fen, Board& board, std::string& error);
std::string move_to_uci(Move move);
NodeCount perft_cpu(const Board& board, int depth);
std::vector<DeviceInfo> query_devices();
std::vector<NodeCount> gpu_perft_batch(const std::vector<Board>& boards, int depth, const GpuConfig& config);
NodeCount gpu_perft_sum_bfs(const std::vector<Board>& boards, int depth, const GpuConfig& config);
PerftResult run_perft(const Board& board, int depth, bool split, const GpuConfig& config);

}  // namespace gpu_perft
