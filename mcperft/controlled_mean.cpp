#include "controlled_mean.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace gpu_perft {

namespace {

// A control that keeps less than this share of its variance after the ones
// before it are accounted for adds nothing but rounding errors.
constexpr double kMinimumVariance = 1e-9;

} // namespace

ControlledMean::ControlledMean(std::vector<double> known)
    : control_means(std::move(known)), means(control_means.size() + 1),
      products(means.size() * means.size()), deviations(means.size()) {}

// Welford's method, which stays exact for many samples.
void ControlledMean::add(std::span<const double> sample) {
  if (sample.size() != means.size())
    throw std::invalid_argument("A sample has the wrong number of controls");
  ++count;
  for (std::size_t i = 0; i < means.size(); ++i) {
    deviations[i] = sample[i] - means[i];
    means[i] += deviations[i] / double(count);
  }
  for (std::size_t i = 0; i < means.size(); ++i)
    for (std::size_t j = i; j < means.size(); ++j)
      product(i, j) += deviations[i] * (sample[j] - means[j]);
}

void ControlledMean::merge(const ControlledMean &other) {
  if (other.control_means != control_means)
    throw std::invalid_argument("The means have different controls");
  if (other.count == 0)
    return;
  const double all = double(count + other.count);
  const double share = double(other.count) / all;
  for (std::size_t i = 0; i < means.size(); ++i)
    deviations[i] = other.means[i] - means[i];
  for (std::size_t i = 0; i < means.size(); ++i)
    for (std::size_t j = i; j < means.size(); ++j)
      product(i, j) += other.products[i * means.size() + j] +
                       deviations[i] * deviations[j] * double(count) * share;
  for (std::size_t i = 0; i < means.size(); ++i)
    means[i] += deviations[i] * share;
  count += other.count;
}

// Eliminates one control after the other from the value. What is left of the
// value's own product is the variance that the controls do not explain.
Estimate ControlledMean::estimate() const {
  const std::size_t controls = control_means.size();
  const std::size_t size = means.size();
  if (count < controls + 2)
    throw std::invalid_argument("Too few samples for an estimate");

  std::vector<double> rest = products;
  const auto at = [&](std::size_t row, std::size_t column) -> double & {
    return rest[row * size + column];
  };
  // How far each mean is off, as far as earlier controls do not explain it.
  std::vector<double> error(size);
  for (std::size_t i = 0; i < controls; ++i)
    error[i] = means[i] - control_means[i];

  std::size_t used = 0;
  for (std::size_t i = 0; i < controls; ++i) {
    const double variance = at(i, i);
    if (variance <= kMinimumVariance * products[i * size + i])
      continue;
    ++used;
    for (std::size_t j = i + 1; j < size; ++j) {
      const double slope = at(i, j) / variance;
      for (std::size_t k = j; k < size; ++k)
        at(j, k) -= slope * at(i, k);
      error[j] -= slope * error[i];
    }
  }

  // The value's entry started at zero, so it now holds the whole correction.
  const double unexplained = std::max(at(controls, controls), 0.0);
  const double variance = unexplained / double(count - 1 - used);
  return {means[controls] + error[controls],
          std::sqrt(variance / double(count))};
}

} // namespace gpu_perft
