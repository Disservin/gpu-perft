// Estimates perft on the CPU only.
#include "cpu_estimate.hpp"
#include "native_game.hpp"

int main(int argc, char **argv) {
  return gpu_perft::cpu_estimate_main<gpu_perft::NativeGame>(
      argc, argv, "mcperft-cpu", "gpu-perft", 2);
}
