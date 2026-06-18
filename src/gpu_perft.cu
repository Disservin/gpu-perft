#include "chess.hpp"
#include "chess_movegen.hpp"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gpu_perft {

__constant__ SliderEntry g_rook_slider_entries[kBoardSquares];
__constant__ SliderEntry g_bishop_slider_entries[kBoardSquares];
__device__ Bitboard g_rook_slider_lookup[kRookSliderLookupTableSize];
__device__ Bitboard g_bishop_slider_lookup[kBishopSliderLookupTableSize];

namespace {

struct GpuBoardPayload {
  Bitboard pieces[kColors][kPieceTypes];
  Bitboard occupied[kColors];
  Bitboard occupied_all;
};

struct GpuBoardState {
  std::uint8_t castling_rights;
  std::int8_t ep_square;
};

static_assert(sizeof(GpuBoardPayload) == sizeof(Bitboard) * (kColors * kPieceTypes + kColors + 1));

GPU_PERFT_HD_INLINE Board unpack_gpu_board(
    const GpuBoardPayload& payload,
    const GpuBoardState& state,
    Color side_to_move) {
  Board board{};
  for (int color = 0; color < kColors; ++color) {
    for (int piece = 0; piece < kPieceTypes; ++piece) {
      board.pieces[color][piece] = payload.pieces[color][piece];
    }
    board.occupied[color] = payload.occupied[color];
  }
  board.occupied_all = payload.occupied_all;
  board.side_to_move = static_cast<std::uint8_t>(side_to_move);
  board.castling_rights = state.castling_rights;
  board.ep_square = state.ep_square;
  return board;
}

GPU_PERFT_HD_INLINE GpuBoardPayload pack_gpu_payload(const Board& board) {
  GpuBoardPayload payload{};
  for (int color = 0; color < kColors; ++color) {
    for (int piece = 0; piece < kPieceTypes; ++piece) {
      payload.pieces[color][piece] = board.pieces[color][piece];
    }
    payload.occupied[color] = board.occupied[color];
  }
  payload.occupied_all = board.occupied_all;
  return payload;
}

GPU_PERFT_HD_INLINE GpuBoardState pack_gpu_state(const Board& board) {
  return GpuBoardState{board.castling_rights, board.ep_square};
}

__device__ NodeCount perft_device(const Board& board, int depth) {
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
    total += perft_device(make_move(board, moves[i]), depth - 1);
  }
  return total;
}

__global__ void perft_kernel(const Board* boards, NodeCount* counts, int depth, int board_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= board_count) {
    return;
  }
  counts[index] = perft_device(boards[index], depth);
}

__global__ void pack_boards_kernel(
    const Board* boards,
    GpuBoardPayload* payloads,
    GpuBoardState* states,
    int board_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= board_count) {
    return;
  }

  payloads[index] = pack_gpu_payload(boards[index]);
  states[index] = pack_gpu_state(boards[index]);
}

__global__ void count_legal_moves_kernel(
    const GpuBoardPayload* payloads,
    const GpuBoardState* states,
    int* move_counts,
    Color side_to_move,
    int board_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= board_count) {
    return;
  }

  const Board board = unpack_gpu_board(payloads[index], states[index], side_to_move);
  move_counts[index] = count_legal_moves(board);
}

__global__ void interval_expand_parents_kernel(
    const int* move_ends,
    int* child_parents,
    int board_count,
    int child_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= board_count) {
    return;
  }

  const int move_start = index == 0 ? 0 : move_ends[index - 1];
  const int move_end = move_ends[index];
  for (int i = move_start; i < move_end && i < child_count; ++i) {
    child_parents[i] = index;
  }
}

__global__ void generate_staged_moves_kernel(
    const GpuBoardPayload* payloads,
    const GpuBoardState* states,
    const int* move_ends,
    Move* staged_moves,
    Color side_to_move,
    int board_count) {
  extern __shared__ Move shared_moves[];
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const bool active = index < board_count;

  const int block_first = blockIdx.x * blockDim.x;
  const int block_last = min(block_first + blockDim.x, board_count) - 1;
  const int block_move_start = block_first == 0 ? 0 : move_ends[block_first - 1];
  const int block_move_end = move_ends[block_last];
  const int block_move_count = block_move_end - block_move_start;

  int move_start = 0;
  int move_count = 0;
  Board board{};
  if (active) {
    board = unpack_gpu_board(payloads[index], states[index], side_to_move);
    const int move_end = move_ends[index];
    move_start = index == 0 ? 0 : move_ends[index - 1];
    move_count = move_end - move_start;
  }

  const int local_offset = move_start - block_move_start;
  if (block_move_count <= static_cast<int>(blockDim.x * 32)) {
    if (active && move_count > 0) {
      generate_legal_moves(board, shared_moves + local_offset);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < block_move_count; i += blockDim.x) {
      staged_moves[block_move_start + i] = shared_moves[i];
    }
  } else {
    if (active && move_count > 0) {
      generate_legal_moves(board, staged_moves + move_start);
    }
  }
}

__global__ void materialize_children_kernel(
    const GpuBoardPayload* payloads,
    const GpuBoardState* states,
    const Move* staged_moves,
    const int* child_parents,
    GpuBoardPayload* next_payloads,
    GpuBoardState* next_states,
    Color side_to_move,
    int child_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= child_count) {
    return;
  }

  const int parent_index = child_parents[index];
  const Board board = unpack_gpu_board(payloads[parent_index], states[parent_index], side_to_move);
  const Board child = make_move(board, staged_moves[index]);
  next_payloads[index] = pack_gpu_payload(child);
  next_states[index] = pack_gpu_state(child);
}

__device__ __forceinline__ NodeCount warp_reduce_sum(NodeCount value) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(0xFFFFFFFFu, value, offset);
  }
  return value;
}

__global__ void count_leaf_moves_kernel(
    const GpuBoardPayload* payloads,
    const GpuBoardState* states,
    NodeCount* total,
    Color side_to_move,
    int board_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= board_count) {
    return;
  }

  const Board board = unpack_gpu_board(payloads[index], states[index], side_to_move);
  NodeCount count = static_cast<NodeCount>(count_legal_moves(board));
  count = warp_reduce_sum(count);

  if ((threadIdx.x & (warpSize - 1)) == 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(total), static_cast<unsigned long long>(count));
  }
}

__global__ void fused_2level_leaf_kernel(
    const GpuBoardPayload* payloads,
    const GpuBoardState* states,
    NodeCount* total,
    Color side_to_move,
    int board_count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= board_count) {
    return;
  }

  Move moves[kMaxMoves];
  const Board board = unpack_gpu_board(payloads[index], states[index], side_to_move);
  const int move_count = generate_legal_moves(board, moves);

  NodeCount local_total = 0;
  for (int i = 0; i < move_count; ++i) {
    local_total += static_cast<NodeCount>(count_legal_moves(make_move(board, moves[i])));
  }

  local_total = warp_reduce_sum(local_total);
  if ((threadIdx.x & (warpSize - 1)) == 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(total), static_cast<unsigned long long>(local_total));
  }
}

void check_cuda(cudaError_t error, const char* what) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
  }
}

constexpr size_t kArenaAlignment = 256;

GPU_PERFT_HD_INLINE constexpr size_t align_up(size_t value, size_t alignment) {
  return (value + alignment - 1) & ~(alignment - 1);
}

template <typename T>
struct DeviceBuffer {
  T* ptr = nullptr;
  size_t capacity = 0;

  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr), capacity(other.capacity) {
    other.ptr = nullptr;
    other.capacity = 0;
  }

  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      release();
      ptr = other.ptr;
      capacity = other.capacity;
      other.ptr = nullptr;
      other.capacity = 0;
    }
    return *this;
  }

  ~DeviceBuffer() {
    release();
  }

  void ensure(size_t count, const char* what) {
    if (count <= capacity) {
      return;
    }

    T* next = nullptr;
    const size_t next_capacity = capacity == 0 ? count : std::max(count, capacity * 2);
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&next), next_capacity * sizeof(T)), what);
    release();
    ptr = next;
    capacity = next_capacity;
  }

  void release() {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      capacity = 0;
    }
  }
};

struct DeviceArena {
  std::uint8_t* base = nullptr;
  size_t capacity = 0;
  size_t offset = 0;

  DeviceArena() = default;
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;

  ~DeviceArena() {
    release();
  }

  void ensure(size_t bytes, const char* what) {
    if (bytes <= capacity) {
      return;
    }

    std::uint8_t* next = nullptr;
    const size_t next_capacity = capacity == 0 ? bytes : std::max(bytes, capacity * 2);
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&next), next_capacity), what);
    release();
    base = next;
    capacity = next_capacity;
  }

  void reset() {
    offset = 0;
  }

  template <typename T>
  T* alloc(size_t count) {
    const size_t start = align_up(offset, kArenaAlignment);
    const size_t bytes = count * sizeof(T);
    if (start + bytes > capacity) {
      return nullptr;
    }
    offset = start + bytes;
    return reinterpret_cast<T*>(base + start);
  }

  void release() {
    if (base != nullptr) {
      cudaFree(base);
      base = nullptr;
      capacity = 0;
      offset = 0;
    }
  }
};

void initialize_device_slider_tables() {
  static std::once_flag once;
  std::call_once(once, [] {
    check_cuda(
        cudaMemcpyToSymbol(g_rook_slider_entries, rook_slider_entries_host(), sizeof(SliderEntry) * kBoardSquares),
        "cudaMemcpyToSymbol rook slider entries");
    check_cuda(
        cudaMemcpyToSymbol(g_bishop_slider_entries, bishop_slider_entries_host(), sizeof(SliderEntry) * kBoardSquares),
        "cudaMemcpyToSymbol bishop slider entries");
    check_cuda(
        cudaMemcpyToSymbol(g_rook_slider_lookup, rook_slider_lookup_host(), sizeof(Bitboard) * kRookSliderLookupTableSize),
        "cudaMemcpyToSymbol rook slider lookup");
    check_cuda(
        cudaMemcpyToSymbol(g_bishop_slider_lookup, bishop_slider_lookup_host(), sizeof(Bitboard) * kBishopSliderLookupTableSize),
        "cudaMemcpyToSymbol bishop slider lookup");
  });
}

}  // namespace

DeviceInfo query_device_info() {
  DeviceInfo info;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
    return info;
  }

  cudaDeviceProp prop{};
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
    return info;
  }

  info.available = true;
  info.name = prop.name;
  info.major = prop.major;
  info.minor = prop.minor;
  info.global_mem_bytes = prop.totalGlobalMem;
  return info;
}

std::vector<NodeCount> gpu_perft_batch(const std::vector<Board>& boards, int depth, const GpuConfig& config) {
  if (boards.empty()) {
    return {};
  }

  if (depth == 0) {
    return std::vector<NodeCount>(boards.size(), 1);
  }

  int device_count = 0;
  check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
  if (device_count <= 0) {
    throw std::runtime_error("No CUDA device available");
  }

  initialize_device_slider_tables();

  if (config.stack_size_bytes > 0) {
    check_cuda(
        cudaDeviceSetLimit(cudaLimitStackSize, static_cast<size_t>(config.stack_size_bytes)),
        "cudaDeviceSetLimit stack size");
  }

  Board* d_boards = nullptr;
  NodeCount* d_counts = nullptr;
  const auto boards_bytes = boards.size() * sizeof(Board);
  const auto counts_bytes = boards.size() * sizeof(NodeCount);

  check_cuda(cudaMalloc(&d_boards, boards_bytes), "cudaMalloc boards");
  check_cuda(cudaMalloc(&d_counts, counts_bytes), "cudaMalloc counts");
  check_cuda(cudaMemcpy(d_boards, boards.data(), boards_bytes, cudaMemcpyHostToDevice), "cudaMemcpy boards");

  const int threads = config.threads_per_block > 0 ? config.threads_per_block : 256;
  const int blocks = static_cast<int>((boards.size() + threads - 1) / threads);
  perft_kernel<<<blocks, threads>>>(d_boards, d_counts, depth, static_cast<int>(boards.size()));
  check_cuda(cudaGetLastError(), "perft kernel launch");
  check_cuda(cudaDeviceSynchronize(), "perft kernel synchronize");

  std::vector<NodeCount> counts(boards.size());
  check_cuda(cudaMemcpy(counts.data(), d_counts, counts_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy counts");
  cudaFree(d_boards);
  cudaFree(d_counts);
  return counts;
}

NodeCount gpu_perft_sum_bfs(const std::vector<Board>& boards, int depth, const GpuConfig& config) {
  if (boards.empty()) {
    return 0;
  }

  if (depth == 0) {
    return static_cast<NodeCount>(boards.size());
  }

  int device_count = 0;
  check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
  if (device_count <= 0) {
    throw std::runtime_error("No CUDA device available");
  }

  initialize_device_slider_tables();

  if (config.stack_size_bytes > 0) {
    check_cuda(
        cudaDeviceSetLimit(cudaLimitStackSize, static_cast<size_t>(config.stack_size_bytes)),
        "cudaDeviceSetLimit stack size");
  }

  const int threads = config.threads_per_block > 0 ? config.threads_per_block : 256;

  Board* d_boards = nullptr;
  DeviceBuffer<GpuBoardPayload> current_payloads;
  DeviceBuffer<GpuBoardState> current_states;
  DeviceBuffer<GpuBoardPayload> next_payloads;
  DeviceBuffer<GpuBoardState> next_states;
  DeviceBuffer<int> child_parents;
  DeviceBuffer<Move> staged_moves;
  DeviceArena scratch_arena;
  const auto initial_bytes = boards.size() * sizeof(Board);
  check_cuda(cudaMalloc(&d_boards, initial_bytes), "cudaMalloc bfs boards");
  check_cuda(cudaMemcpy(d_boards, boards.data(), initial_bytes, cudaMemcpyHostToDevice), "cudaMemcpy bfs boards");
  current_payloads.ensure(boards.size(), "cudaMalloc bfs payloads");
  current_states.ensure(boards.size(), "cudaMalloc bfs states");

  int current_count = static_cast<int>(boards.size());
  int remaining_depth = depth;
  Color current_color = static_cast<Color>(boards.front().side_to_move);

  {
    const int blocks = (current_count + threads - 1) / threads;
    pack_boards_kernel<<<blocks, threads>>>(d_boards, current_payloads.ptr, current_states.ptr, current_count);
    check_cuda(cudaGetLastError(), "pack boards kernel launch");
    check_cuda(cudaDeviceSynchronize(), "pack boards synchronize");
    cudaFree(d_boards);
  }

  while (remaining_depth > 2) {
    const int blocks = (current_count + threads - 1) / threads;

    size_t scan_temp_bytes = 0;
    check_cuda(
        cub::DeviceScan::InclusiveSum(nullptr, scan_temp_bytes, (int*)nullptr, (int*)nullptr, current_count),
        "cub::DeviceScan::InclusiveSum size query");
    const size_t scratch_bytes =
        align_up(static_cast<size_t>(current_count) * sizeof(int), kArenaAlignment) +
        align_up(static_cast<size_t>(current_count) * sizeof(int), kArenaAlignment) +
        align_up(scan_temp_bytes, kArenaAlignment);
    scratch_arena.ensure(scratch_bytes, "cudaMalloc bfs scratch arena");
    scratch_arena.reset();
    int* d_move_counts = scratch_arena.alloc<int>(current_count);
    int* d_move_ends = scratch_arena.alloc<int>(current_count);
    void* d_scan_temp = scratch_arena.alloc<std::uint8_t>(scan_temp_bytes);

    count_legal_moves_kernel<<<blocks, threads>>>(
        current_payloads.ptr, current_states.ptr, d_move_counts, current_color, current_count);
    check_cuda(cudaGetLastError(), "count legal moves kernel launch");

    check_cuda(
        cub::DeviceScan::InclusiveSum(d_scan_temp, scan_temp_bytes, d_move_counts, d_move_ends, current_count),
        "cub::DeviceScan::InclusiveSum");

    int last_end = 0;
    check_cuda(
        cudaMemcpy(&last_end, d_move_ends + current_count - 1, sizeof(int), cudaMemcpyDeviceToHost),
        "cudaMemcpy bfs last end");
    const int next_count = last_end;

    if (next_count == 0) {
      return 0;
    }

    next_payloads.ensure(next_count, "cudaMalloc bfs next payloads");
    next_states.ensure(next_count, "cudaMalloc bfs next states");
    child_parents.ensure(next_count, "cudaMalloc bfs child parents");
    staged_moves.ensure(next_count, "cudaMalloc bfs staged moves");

    const int child_blocks = (next_count + threads - 1) / threads;
    interval_expand_parents_kernel<<<blocks, threads>>>(
        d_move_ends, child_parents.ptr, current_count, next_count);
    check_cuda(cudaGetLastError(), "interval expand parents kernel launch");

    const size_t staged_shared_bytes = static_cast<size_t>(threads) * 32 * sizeof(Move);
    generate_staged_moves_kernel<<<blocks, threads, staged_shared_bytes>>>(
        current_payloads.ptr,
        current_states.ptr,
        d_move_ends,
        staged_moves.ptr,
        current_color,
        current_count);
    check_cuda(cudaGetLastError(), "generate staged moves kernel launch");

    materialize_children_kernel<<<child_blocks, threads>>>(
        current_payloads.ptr,
        current_states.ptr,
        staged_moves.ptr,
        child_parents.ptr,
        next_payloads.ptr,
        next_states.ptr,
        current_color,
        next_count);
    check_cuda(cudaGetLastError(), "materialize children kernel launch");
    check_cuda(cudaDeviceSynchronize(), "materialize children synchronize");

    std::swap(current_payloads, next_payloads);
    std::swap(current_states, next_states);
    current_count = next_count;
    current_color = opposite(current_color);
    --remaining_depth;
  }

  NodeCount* d_total = nullptr;
  check_cuda(cudaMalloc(&d_total, sizeof(NodeCount)), "cudaMalloc bfs total");
  check_cuda(cudaMemset(d_total, 0, sizeof(NodeCount)), "cudaMemset bfs total");

  const int blocks = (current_count + threads - 1) / threads;
  if (remaining_depth == 1) {
    count_leaf_moves_kernel<<<blocks, threads>>>(
        current_payloads.ptr, current_states.ptr, d_total, current_color, current_count);
    check_cuda(cudaGetLastError(), "count leaf moves kernel launch");
  } else if (remaining_depth == 2) {
    fused_2level_leaf_kernel<<<blocks, threads>>>(
        current_payloads.ptr, current_states.ptr, d_total, current_color, current_count);
    check_cuda(cudaGetLastError(), "fused 2level leaf kernel launch");
  } else {
    throw std::runtime_error("unexpected BFS leaf depth");
  }
  check_cuda(cudaDeviceSynchronize(), "leaf kernel synchronize");

  NodeCount total = 0;
  check_cuda(cudaMemcpy(&total, d_total, sizeof(NodeCount), cudaMemcpyDeviceToHost), "cudaMemcpy bfs total");

  cudaFree(d_total);
  return total;
}

}  // namespace gpu_perft
