#include <algorithm>
#include <stdexcept>
#include <string>

#include "perft.hpp"

namespace gpu_perft {

std::string decimal(NodeCount n) {
  std::string digits;
  do {
    digits += char('0' + int(n % 10));
    n /= 10;
  } while (n);
  std::reverse(digits.begin(), digits.end());
  return digits;
}

void add_nodes(NodeCount &total, NodeCount nodes) {
  if (nodes > ~NodeCount(0) - total)
    throw std::overflow_error("perft exceeds 128 bits");
  total += nodes;
}

} // namespace gpu_perft
