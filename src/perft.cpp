#include "chess.hpp"
#include "chess_movegen.hpp"

#include <algorithm>
#include <stdexcept>

namespace gpu_perft {

namespace {

NodeCount perft_after_move(const Board& board, Move move, int depth) {
  return perft_cpu(make_move(board, move), depth - 1);
}

void build_frontier_impl(const Board& board, int remaining_depth, std::uint32_t root_index, std::vector<FrontierEntry>& out) {
  if (remaining_depth == 0) {
    out.push_back(FrontierEntry{board, root_index});
    return;
  }

  Move moves[kMaxMoves];
  const int move_count = generate_legal_moves(board, moves);
  if (remaining_depth == 1) {
    for (int i = 0; i < move_count; ++i) {
      out.push_back(FrontierEntry{make_move(board, moves[i]), root_index});
    }
    return;
  }

  for (int i = 0; i < move_count; ++i) {
    build_frontier_impl(make_move(board, moves[i]), remaining_depth - 1, root_index, out);
  }
}

std::vector<Board> collect_boards(const std::vector<FrontierEntry>& frontier) {
  std::vector<Board> boards;
  boards.reserve(frontier.size());
  for (const auto& entry : frontier) {
    boards.push_back(entry.board);
  }
  return boards;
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

std::vector<FrontierEntry> build_frontier(const Board& board, int split_depth) {
  std::vector<FrontierEntry> frontier;
  build_frontier_impl(board, split_depth, 0, frontier);
  return frontier;
}

std::vector<FrontierEntry> build_frontier_for_roots(const Board& board, int depth, std::vector<Move>& root_moves) {
  Move moves[kMaxMoves];
  const int move_count = generate_legal_moves(board, moves);
  root_moves.assign(moves, moves + move_count);

  std::vector<FrontierEntry> frontier;
  for (int i = 0; i < move_count; ++i) {
    const Board child = make_move(board, moves[i]);
    if (depth <= 1) {
      frontier.push_back(FrontierEntry{child, static_cast<std::uint32_t>(i)});
    } else {
      build_frontier_impl(child, depth - 1, static_cast<std::uint32_t>(i), frontier);
    }
  }
  return frontier;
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
    const auto frontier = build_frontier(board, prefix_depth);
    result.nodes = gpu_perft_sum_bfs(collect_boards(frontier), launch_depth, config);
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
