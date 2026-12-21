#pragma once

#include <cstddef>

#include "chess_bitops.hpp"

namespace gpu_perft {

struct SliderEntry {
  Bitboard mask = 0;
  std::uint32_t offset = 0;
  std::uint8_t bits = 0;
};

constexpr std::size_t kRookSliderLookupTableSize = 102400;
constexpr std::size_t kBishopSliderLookupTableSize = 5248;

const SliderEntry* rook_slider_entries_host();
const SliderEntry* bishop_slider_entries_host();
const Bitboard* rook_slider_lookup_host();
const Bitboard* bishop_slider_lookup_host();

#if defined(__CUDACC__)
struct Lines { Bitboard rank, file, diagonal, anti; };
// The engine has a single CUDA translation unit, which owns these tables.
static __device__ Lines g_lines[kBoardSquares];
static __device__ Bitboard g_knight[kBoardSquares];
#endif

GPU_PERFT_HD_INLINE bool crosses_file_boundary(int from, int to, int direction) {
  const int from_file = file_of(from);
  const int to_file = file_of(to);
  if (direction == 1 || direction == -7 || direction == 9) {
    return to_file != from_file + 1;
  }
  if (direction == -1 || direction == 7 || direction == -9) {
    return to_file != from_file - 1;
  }
  return false;
}

GPU_PERFT_HD_INLINE Bitboard slider_attacks_by_stepping(
    int square,
    Bitboard occupied,
    const int* directions,
    int direction_count) {
  Bitboard attacks = 0;
  for (int i = 0; i < direction_count; ++i) {
    int current = square;
    while (true) {
      const int next = current + directions[i];
      if (!on_board(next) || crosses_file_boundary(current, next, directions[i])) {
        break;
      }
      current = next;
      attacks |= bit(current);
      if (occupied & bit(current)) {
        break;
      }
    }
  }
  return attacks;
}

GPU_PERFT_HD_INLINE std::size_t compress_occupancy(Bitboard occupied, Bitboard mask) {
  std::size_t index = 0;
  std::size_t out_bit = 0;
  while (mask) {
    const Bitboard lsb = mask & (~mask + 1);
    if (occupied & lsb) {
      index |= std::size_t{1} << out_bit;
    }
    mask ^= lsb;
    ++out_bit;
  }
  return index;
}

Bitboard rook_attacks_lookup(int square, Bitboard occupied);
Bitboard bishop_attacks_lookup(int square, Bitboard occupied);

#if defined(__CUDACC__)
// Hyperbola Quintessence. Remove the origin so queries also work on empty squares.
__device__ __forceinline__ Bitboard line_attacks(Bitboard mask, Bitboard occupied, Bitboard origin) {
  const Bitboard blockers = occupied & mask;
  return ((blockers - origin) ^ __brevll(__brevll(blockers) - __brevll(origin))) & mask;
}

__device__ __forceinline__ Bitboard rook_attacks_device(int square, Bitboard occupied) {
  const auto& lines = g_lines[square];
  return line_attacks(lines.rank, occupied, bit(square)) | line_attacks(lines.file, occupied, bit(square));
}

__device__ __forceinline__ Bitboard bishop_attacks_device(int square, Bitboard occupied) {
  const auto& lines = g_lines[square];
  return line_attacks(lines.diagonal, occupied, bit(square)) | line_attacks(lines.anti, occupied, bit(square));
}
#endif

GPU_PERFT_HD_INLINE Bitboard rook_attacks(int square, Bitboard occupied) {
#if defined(__CUDA_ARCH__)
  return rook_attacks_device(square, occupied);
#else
  return rook_attacks_lookup(square, occupied);
#endif
}

GPU_PERFT_HD_INLINE Bitboard bishop_attacks(int square, Bitboard occupied) {
#if defined(__CUDA_ARCH__)
  return bishop_attacks_device(square, occupied);
#else
  return bishop_attacks_lookup(square, occupied);
#endif
}

GPU_PERFT_HD_INLINE Bitboard queen_attacks(int square, Bitboard occupied) {
  return rook_attacks(square, occupied) | bishop_attacks(square, occupied);
}

}  // namespace gpu_perft
