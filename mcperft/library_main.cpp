// Estimates perft on the CPU with an independent move generator, which can
// reveal errors in the one of gpu-perft.
#include "cpu_estimate.hpp"
#include "library_game.hpp"

int main(int argc, char **argv) {
  return gpu_perft::cpu_estimate_main<gpu_perft::LibraryGame>(
      argc, argv, "mcperft-chess-library", "the chess.hpp library", 2);
}
