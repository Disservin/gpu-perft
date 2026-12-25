#include "cli.hpp"

#include <iterator>

#include "chess.hpp"

namespace gpu_perft {

int parse_int(const std::string &name, const std::string &text) {
  try {
    return std::stoi(text);
  } catch (const std::logic_error &) {
    throw UsageError(name + " expects a number");
  }
}

double known_nodes(const std::string &fen, int depth) {
  if (fen != kStartPosFen)
    return 0;
  constexpr double kTotals[] = {1.0,
                                20.0,
                                400.0,
                                8902.0,
                                197281.0,
                                4865609.0,
                                119060324.0,
                                3195901860.0,
                                84998978956.0,
                                2439530234167.0,
                                69352859712417.0,
                                2097651003696806.0,
                                62854969236701747.0,
                                1981066775000396239.0,
                                61885021521585529237.0,
                                2015099950053364471960.0,
                                65073183621178338658272.0};
  return depth >= 0 && depth < int(std::size(kTotals)) ? kTotals[depth] : 0;
}

} // namespace gpu_perft
