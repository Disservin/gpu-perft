#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "side_key.hpp"

namespace gpu_perft {

// Plies left at which a planned search is divided. The key belongs to the side
// that has just moved there.
constexpr int kPlanDepth = 4;

// Divides a search of `depth` plies by the key of one side. The cubes cover all
// keys without overlap, so every position belongs to exactly one part. Sizes
// are estimates and affect only the speed. Every machine gets the same result.
// Checkpoints up to depth 16 may come from an older plan that left out some
// bits of the key. Without `wide` it is made again. Deeper plans use all bits.
std::vector<KeyCube> plan_parts(const Board &board, int depth,
                                bool wide = true);

// Divides parts further if a device cannot hold them. The pieces together count
// the same paths as the part, so the plan stays valid.
class PartSplitter {
public:
  // Takes seconds for deep searches.
  PartSplitter(const Board &board, int depth);
  ~PartSplitter();
  // Aims for pieces with this fraction of the positions at the division, or one
  // ply above. Returns nothing if the part is a single key.
  std::vector<KeyCube> split(const KeyCube &part, bool above,
                             double fraction) const;

private:
  std::unique_ptr<class Planner> planner;
};

// Identifies a plan.
std::uint64_t plan_fingerprint(const std::vector<KeyCube> &parts);

} // namespace gpu_perft
