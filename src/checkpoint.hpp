#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "perft.hpp"

namespace gpu_perft {

// Finished parts of a long search, kept in a small text file so that a later
// run can continue. Every part counts separate paths, so the total is the sum.
class Checkpoint {
public:
  // Identifies the search and how it is divided. Counts of parts can only be
  // combined if all of this agrees.
  struct Key {
    std::string position;
    int depth = 0;
    int divided_at = 0;   // plies left where the search is divided
    bool waiting = false; // which hash divides it
    unsigned parts = 0;
    std::uint64_t plan = 0; // identifies planned parts, 0 for equal hash ranges
  };

  // Continues the file if it exists. Then `key.parts` comes from the file,
  // unless `fixed_parts` demands the given number. Throws if the file belongs
  // to another search or is damaged. An empty path keeps everything in memory.
  Checkpoint(std::string path, Key key, bool fixed_parts);
  ~Checkpoint();
  Checkpoint(const Checkpoint &) = delete;
  Checkpoint &operator=(const Checkpoint &) = delete;

  // The plan of an existing file, 0 if there is none. Does not check the file.
  static std::uint64_t saved_plan(const std::string &path);

  unsigned parts() const { return key.parts; }
  bool finished(unsigned part) const { return done[part]; }
  unsigned finished_parts() const;
  NodeCount total() const;
  // Search time of all runs up to the last save.
  double seconds() const { return elapsed; }

  // Adds one part and replaces the file, at most every few seconds. An
  // interrupted save leaves the previous file intact.
  void save(unsigned part, NodeCount nodes, double seconds);
  // Writes what save() has postponed.
  void flush();
  // Adds the finished parts of another file of the same search.
  void import(const std::string &other);

private:
  void load(std::istream &in, bool fixed_parts);
  void write();

  std::string path;
  Key key;
  std::vector<bool> done;
  std::vector<NodeCount> counts;
  double elapsed = 0;
  bool pending = false;
  std::chrono::steady_clock::time_point written;
};

} // namespace gpu_perft
