// Checks the estimate and its standard error on values with a known mean.
#include "controlled_mean.hpp"
#include <cmath>
#include <cstdio>
#include <random>

using namespace gpu_perft;

static bool near(const char *name, double actual, double expected,
                 double tolerance) {
  if (std::abs(actual - expected) <= tolerance)
    return true;
  std::printf("%s is %g, expected %g\n", name, actual, expected);
  return false;
}

int main() {
  constexpr int kSamples = 100000;
  std::mt19937_64 random(7);
  std::normal_distribution<double> normal;

  ControlledMean plain({}), controlled({5, 10, 3});
  for (int i = 0; i < kSamples; ++i) {
    const double a = normal(random), noise = normal(random);
    const double value = 100 + 4 * a + 0.1 * noise;
    // The second control repeats the first and the third never changes.
    const double sample[] = {5 + a, 10 + 2 * a, 3, value};
    plain.add({&value, 1});
    controlled.add(sample);
  }

  const Estimate without = plain.estimate(), with = controlled.estimate();
  const double root = std::sqrt(double(kSamples));
  const bool ok =
      near("plain mean", without.mean, 100, 5 * without.standard_error) &&
      near("plain error", without.standard_error, std::sqrt(16.01) / root,
           1e-3) &&
      near("controlled mean", with.mean, 100, 5 * with.standard_error) &&
      near("controlled error", with.standard_error, 0.1 / root, 1e-5);
  if (ok)
    std::printf("ok: %d samples\n", kSamples);
  return ok ? 0 : 1;
}
