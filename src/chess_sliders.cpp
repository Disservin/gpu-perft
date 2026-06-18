#include "chess_sliders.hpp"

#include <array>
#include <bit>
#include <vector>

namespace gpu_perft {
namespace {

struct SliderTables {
  std::array<SliderEntry, kBoardSquares> rook_entries{};
  std::array<SliderEntry, kBoardSquares> bishop_entries{};
  std::vector<Bitboard> rook_lookup;
  std::vector<Bitboard> bishop_lookup;
};

Bitboard slider_relevant_mask(int square, const int* directions, int direction_count) {
  Bitboard mask = 0;
  for (int i = 0; i < direction_count; ++i) {
    int current = square;
    while (true) {
      const int next = current + directions[i];
      if (!on_board(next) || crosses_file_boundary(current, next, directions[i])) {
        break;
      }
      current = next;
      const int terminal = current + directions[i];
      if (!on_board(terminal) || crosses_file_boundary(current, terminal, directions[i])) {
        break;
      }
      mask |= bit(current);
    }
  }
  return mask;
}

std::vector<Square> mask_squares(Bitboard mask) {
  std::vector<Square> squares;
  squares.reserve(popcount(mask));
  while (mask) {
    squares.push_back(pop_lsb(mask));
  }
  return squares;
}

Bitboard occupancy_from_index(std::size_t index, const std::vector<Square>& squares) {
  Bitboard occupancy = 0;
  for (std::size_t bit_index = 0; bit_index < squares.size(); ++bit_index) {
    if (index & (std::size_t{1} << bit_index)) {
      occupancy |= bit(squares[bit_index]);
    }
  }
  return occupancy;
}

void initialize_entries(std::array<SliderEntry, kBoardSquares>& entries, const int* directions, int direction_count) {
  std::uint32_t offset = 0;
  for (int square = 0; square < kBoardSquares; ++square) {
    entries[square].mask = slider_relevant_mask(square, directions, direction_count);
    entries[square].bits = static_cast<std::uint8_t>(popcount(entries[square].mask));
    entries[square].offset = offset;
    offset += static_cast<std::uint32_t>(std::size_t{1} << entries[square].bits);
  }
}

void fill_attack_table(
    std::vector<Bitboard>& lookup,
    const std::array<SliderEntry, kBoardSquares>& entries,
    const int* directions,
    int direction_count) {
  const auto& last = entries.back();
  lookup.assign(last.offset + (std::size_t{1} << last.bits), 0);

  for (int square = 0; square < kBoardSquares; ++square) {
    const auto& entry = entries[square];
    const auto squares = mask_squares(entry.mask);
    const std::size_t subset_count = std::size_t{1} << squares.size();
    for (std::size_t subset = 0; subset < subset_count; ++subset) {
      const Bitboard occupancy = occupancy_from_index(subset, squares);
      lookup[entry.offset + subset] = slider_attacks_by_stepping(square, occupancy, directions, direction_count);
    }
  }
}

const SliderTables& slider_tables() {
  static const SliderTables tables = [] {
    SliderTables built;
    const int rook_directions[4] = {8, -8, 1, -1};
    const int bishop_directions[4] = {9, 7, -7, -9};
    initialize_entries(built.rook_entries, rook_directions, 4);
    initialize_entries(built.bishop_entries, bishop_directions, 4);
    fill_attack_table(built.rook_lookup, built.rook_entries, rook_directions, 4);
    fill_attack_table(built.bishop_lookup, built.bishop_entries, bishop_directions, 4);
    return built;
  }();
  return tables;
}

static_assert(kRookSliderLookupTableSize == 102400, "Unexpected rook slider table size");
static_assert(kBishopSliderLookupTableSize == 5248, "Unexpected bishop slider table size");

}  // namespace

const SliderEntry* rook_slider_entries_host() {
  return slider_tables().rook_entries.data();
}

const SliderEntry* bishop_slider_entries_host() {
  return slider_tables().bishop_entries.data();
}

const Bitboard* rook_slider_lookup_host() {
  return slider_tables().rook_lookup.data();
}

const Bitboard* bishop_slider_lookup_host() {
  return slider_tables().bishop_lookup.data();
}

Bitboard rook_attacks_lookup(int square, Bitboard occupied) {
  const auto& tables = slider_tables();
  const auto& entry = tables.rook_entries[square];
  return tables.rook_lookup[entry.offset + compress_occupancy(occupied, entry.mask)];
}

Bitboard bishop_attacks_lookup(int square, Bitboard occupied) {
  const auto& tables = slider_tables();
  const auto& entry = tables.bishop_entries[square];
  return tables.bishop_lookup[entry.offset + compress_occupancy(occupied, entry.mask)];
}

}  // namespace gpu_perft
