#include "chess.hpp"
#include "chess_movegen.hpp"

#include <algorithm>
#include <stdexcept>

namespace gpu_perft {

namespace {

NodeCount perft_after_move(const Board& board, Move move, int depth) {
  return perft_cpu(make_move(board, move), depth - 1);
}

// Appends every position reached after exactly `plies` moves.
void build_frontier(const Board& board, int plies, std::vector<Board>& out) {
  if (plies == 0) {
    out.push_back(board);
    return;
  }

  Move moves[kMaxMoves];
  const int move_count = generate_legal_moves(board, moves);
  for (int i = 0; i < move_count; ++i) {
    build_frontier(make_move(board, moves[i]), plies - 1, out);
  }
}

}  // namespace

NodeCount perft_cpu(const Board& board, int depth) {
  if (depth == 0) {
    return 1;
  }

  if (depth == 1) {
    return static_cast<NodeCount>(count_legal_moves(board));
  }

  Move moves[kMaxMoves];
  const int move_count = generate_legal_moves(board, moves);
  if (depth == 2) {
    NodeCount total = 0;
    for (int i = 0; i < move_count; ++i) {
      total += static_cast<NodeCount>(count_legal_moves(make_move(board, moves[i])));
    }
    return total;
  }

  NodeCount total = 0;
  for (int i = 0; i < move_count; ++i) {
    total += perft_after_move(board, moves[i], depth);
  }
  return total;
}

PerftResult run_perft(const Board& board, int depth, bool split, const GpuConfig& config) {
  PerftResult result;
  if (depth < 0) {
    return result;
  }
  if (depth == 0) {
    result.nodes = 1;
    return result;
  }

  if (!split) {
    if (!config.enabled || depth <= config.cpu_fallback_depth) {
      result.nodes = perft_cpu(board, depth);
      return result;
    }

    const int launch_depth = config.launch_depth > 0 ? std::min(depth, config.launch_depth) : depth;
    const int prefix_depth = std::max(0, depth - launch_depth);
    result.gpu_launch_depth = launch_depth;
    result.gpu_prefix_depth = prefix_depth;
    result.gpu_launch_depth_auto = config.launch_depth <= 0;
    if (!prefix_depth) {
      result.nodes = gpu_perft_sum_bfs({board}, depth, config);
      return result;
    }
    std::vector<Board> frontier;
    build_frontier(board, prefix_depth, frontier);
    result.nodes = gpu_perft_sum_bfs(frontier, launch_depth, config);
    return result;
  }

  Move root_moves[kMaxMoves];
  const int move_count = generate_legal_moves(board, root_moves);
  result.split.resize(move_count);
  for (int i = 0; i < move_count; ++i) {
    result.split[i].move = root_moves[i];
  }

  if (depth == 1) {
    for (int i = 0; i < move_count; ++i) {
      result.split[i].nodes = 1;
      result.nodes += 1;
    }
    return result;
  }

  if (!config.enabled || depth - 1 <= config.cpu_fallback_depth) {
    for (int i = 0; i < move_count; ++i) {
      result.split[i].nodes = perft_after_move(board, root_moves[i], depth);
      result.nodes += result.split[i].nodes;
    }
    return result;
  }

  std::vector<Board> child_boards;
  child_boards.reserve(move_count);
  for (int i = 0; i < move_count; ++i) {
    child_boards.push_back(make_move(board, root_moves[i]));
  }

  const auto counts = gpu_perft_batch(child_boards, depth - 1, config);
  for (int i = 0; i < move_count; ++i) {
    result.split[i].nodes = counts[i];
    if (counts[i] > ~NodeCount(0) - result.nodes) throw std::overflow_error("perft exceeds 128 bits");
    result.nodes += counts[i];
  }
  return result;
}

}  // namespace gpu_perft
