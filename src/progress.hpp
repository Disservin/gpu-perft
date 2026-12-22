#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

namespace gpu_perft {

// Prints the state of a long search to stderr every few seconds, in place on a
// terminal. Doubles are precise enough here and the final result does not
// depend on them.
class Progress {
public:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::seconds kInterval{5};

  // One worker per device number. `expected` nodes are 0 if unknown. With
  // `in_place`, new output replaces the last one.
  Progress(const std::vector<int> &devices, double expected, bool in_place);

  // What earlier runs have counted already.
  void resume(double nodes, double seconds);
  // Parts that this run has to finish, by estimated size. `whole` is false if
  // others remain, so that the expected nodes do not apply.
  void plan(unsigned parts, unsigned finished, double size,
            double finished_size, bool whole);

  void start_part(size_t worker, unsigned part);
  // The worker counts the next part from zero.
  void finish_part(size_t worker, double nodes, double size);
  void add_oversized() { ++oversized; }
  void set_plies_left(size_t worker, int plies) {
    workers[worker].plies = plies;
  }
  // Prints if it is time to.
  void report(size_t worker, double nodes);

  // Search time including earlier runs.
  double seconds() const;

private:
  struct Worker {
    int device = 0;
    double nodes = 0;
    int part = -1;
    Clock::time_point started;
    std::atomic<int> plies = 0;
  };
  struct Sample {
    Clock::time_point time;
    double nodes;
  };

  double fraction(double nodes) const;
  void print(const std::string &text);

  std::vector<Worker> workers;
  double expected;
  bool in_place;
  double finished_nodes = 0, earlier_nodes = 0, earlier_seconds = 0;
  unsigned parts = 0, finished_parts = 0;
  double size = 0, finished_size = 0;
  bool whole = true;
  double first_fraction = 0;
  std::atomic<unsigned> oversized = 0;
  std::mutex mutex;
  Clock::time_point begin = Clock::now();
  Clock::time_point next = begin + kInterval;
  std::deque<Sample> samples; // of the last minutes
  int rows = 0;               // on the terminal
};

} // namespace gpu_perft
