#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace gpu_perft {

struct Estimate {
  double mean = 0;
  double standard_error = 0;
};

// Estimates the mean of a random value from samples. Every sample also has
// controls, which are values whose exact means are known. Where the controls
// come out too high or too low, a linear regression predicts how far off the
// value is, and that error is subtracted.
class ControlledMean {
public:
  // An empty list gives the ordinary mean.
  explicit ControlledMean(std::vector<double> control_means);

  // Expects one entry per control, followed by the value.
  void add(std::span<const double> sample);

  // Adds all samples of another mean with the same controls.
  void merge(const ControlledMean &other);

  std::size_t samples() const { return count; }
  // Requires at least two samples more than there are controls.
  Estimate estimate() const;

private:
  double &product(std::size_t row, std::size_t column) {
    return products[row * means.size() + column];
  }

  std::vector<double> control_means;
  std::size_t count = 0;
  std::vector<double> means;
  // Sums of the products of deviations from the mean, for every pair.
  std::vector<double> products;
  std::vector<double> deviations; // scratch space of add()
};

} // namespace gpu_perft
