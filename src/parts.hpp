#pragma once

#include <cstdint>
#include <vector>

#include "side_key.hpp"

namespace gpu_perft {

// Plies left at which a planned search is divided. The key belongs to the side
// that has just moved there.
constexpr int kPlanDepth = 4;
// No part depends on more bits of the key.
constexpr int kMaxCubeBits = 28;

// Divides a search of `depth` plies by the key of one side. The cubes cover all
// keys without overlap, so every position belongs to exactly one part. Sizes
// are estimates and affect only the speed. Every machine gets the same result.
std::vector<KeyCube> plan_parts(const Board &board, int depth);

// Divides one part further if a device cannot hold it. Both halves together
// count the same paths as the part, so the plan stays valid. Returns nothing if
// the part has all bits or a single key.
std::vector<KeyCube> split_part(const Board &board, int depth,
                                const KeyCube &part);

// Identifies a plan.
std::uint64_t plan_fingerprint(const std::vector<KeyCube> &parts);

} // namespace gpu_perft
