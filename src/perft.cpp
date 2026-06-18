#include "chess.hpp"
#include "chess_movegen.hpp"

#include <algorithm>
#include <cmath>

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

int estimate_launch_depth(const Board& board, int depth, const GpuConfig& config) {
  if (config.launch_depth > 0) {
    return std::min(config.launch_depth, depth);
  }

  // The current BFS path benefits from starting on the GPU immediately at
  // shallow depths; CPU prefix building costs more than it saves there.
  if (depth <= 6) {
    return depth;
  }

  const auto device = query_device_info();
  if (!device.available || depth <= 2) {
    return depth;
  }

  const double perft1 = static_cast<double>(count_legal_moves(board));
  if (perft1 <= 1.0) {
    return depth;
  }

  Move moves[kMaxMoves];
  const int move_count = generate_legal_moves(board, moves);
  double perft2 = 0.0;
  double perft3 = 0.0;
  for (int i = 0; i < move_count; ++i) {
    const Board child = make_move(board, moves[i]);
    const double child_moves = static_cast<double>(count_legal_moves(child));
    perft2 += child_moves;
    if (depth >= 3) {
      Move grandchild_moves[kMaxMoves];
      const int grandchild_count = generate_legal_moves(child, grandchild_moves);
      for (int j = 0; j < grandchild_count; ++j) {
        perft3 += static_cast<double>(count_legal_moves(make_move(child, grandchild_moves[j])));
      }
    }
  }

  double branching = perft1;
  if (perft2 > 0.0 && perft3 > 0.0) {
    const double b1 = perft2 / perft1;
    const double b2 = perft3 / perft2;
    branching = std::max(2.0, 0.5 * (b1 + b2));
  } else if (perft2 > 0.0) {
    branching = std::max(2.0, perft2 / perft1);
  }

  constexpr double bytes_per_board = sizeof(std::uint64_t) * (kColors * kPieceTypes + kColors + 1) + 8.0;
  const double usable_bytes = static_cast<double>(device.global_mem_bytes) * 0.12;
  const double board_budget = std::max(1.0, usable_bytes / bytes_per_board);
  const int estimated = std::max(2, static_cast<int>(std::floor(std::log(board_budget) / std::log(branching))));
  return std::max(4, std::min(depth, estimated));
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

    const int launch_depth = estimate_launch_depth(board, depth, config);
    const int prefix_depth = std::max(0, depth - launch_depth);
    result.gpu_launch_depth = launch_depth;
    result.gpu_prefix_depth = prefix_depth;
    result.gpu_launch_depth_auto = config.launch_depth <= 0;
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
    result.nodes += counts[i];
  }
  return result;
}

}  // namespace gpu_perft
