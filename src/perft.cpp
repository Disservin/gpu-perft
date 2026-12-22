#include "perft.hpp"

#include <algorithm>
#include <stdexcept>

#include "chess_movegen.hpp"

namespace gpu_perft {

namespace {

std::vector<Move> legal_moves(const Board &board) {
  Move moves[kMaxMoves];
  return {moves, moves + generate_legal_moves(board, moves)};
}

// Appends every position reached after exactly `plies` moves.
void build_frontier(const Board &board, int plies, std::vector<Board> &out) {
  if (plies == 0) {
    out.push_back(board);
    return;
  }
  Move moves[kMaxMoves];
  const int count = generate_legal_moves(board, moves);
  for (int i = 0; i < count; ++i)
    build_frontier(make_move(board, moves[i]), plies - 1, out);
}

PerftResult run_total(const Board &board, int depth,
                      const PerftConfig &config) {
  PerftResult result;
  if (!config.use_gpu || depth <= config.cpu_fallback_depth) {
    if (!config.gpu.checkpoint.empty())
      throw std::invalid_argument("--checkpoint requires a deeper GPU search");
    result.nodes = perft_cpu(board, depth);
    return result;
  }
  result.gpu_launch_depth =
      config.launch_depth > 0 ? std::min(depth, config.launch_depth) : depth;
  result.cpu_prefix_depth = depth - result.gpu_launch_depth;
  std::vector<Board> frontier;
  build_frontier(board, result.cpu_prefix_depth, frontier);
  if (frontier.size() != 1 ||
      !uses_parts(result.gpu_launch_depth, config.gpu)) {
    result.nodes =
        gpu_perft_total(frontier, result.gpu_launch_depth, config.gpu);
    return result;
  }
  const PartsResult parts =
      gpu_perft_parts(frontier, result.gpu_launch_depth, config.gpu);
  result.nodes = parts.nodes;
  result.earlier_seconds = parts.earlier_seconds;
  result.parts = parts.parts;
  result.finished_parts = parts.finished_parts;
  return result;
}

PerftResult run_split(const Board &board, int depth,
                      const PerftConfig &config) {
  std::vector<Board> children;
  PerftResult result;
  for (const Move move : legal_moves(board)) {
    children.push_back(make_move(board, move));
    result.split.push_back({move, 0});
  }

  std::vector<NodeCount> counts;
  if (config.use_gpu && depth - 1 > config.cpu_fallback_depth) {
    counts = gpu_perft_split(children, depth - 1, config.gpu);
  } else {
    for (const Board &child : children)
      counts.push_back(perft_cpu(child, depth - 1));
  }

  for (std::size_t i = 0; i < counts.size(); ++i) {
    result.split[i].nodes = counts[i];
    add_nodes(result.nodes, counts[i]);
  }
  return result;
}

} // namespace

NodeCount perft_cpu(const Board &board, int depth) {
  if (depth == 0)
    return 1;
  if (depth == 1)
    return count_legal_moves(board);

  Move moves[kMaxMoves];
  const int count = generate_legal_moves(board, moves);
  NodeCount total = 0;
  for (int i = 0; i < count; ++i)
    total += perft_cpu(make_move(board, moves[i]), depth - 1);
  return total;
}

PerftResult run_perft(const Board &board, int depth,
                      const PerftConfig &config) {
  if (depth == 0)
    return {.nodes = 1};
  return config.split ? run_split(board, depth, config)
                      : run_total(board, depth, config);
}

} // namespace gpu_perft
