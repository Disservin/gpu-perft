#include "checkpoint.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace gpu_perft {

namespace {

// Raise the version whenever a change to the hashes moves positions between
// parts. Older files would then give wrong totals.
constexpr const char *kHeader = "gpu-perft checkpoint 1";
constexpr unsigned kMaxParts = 1u << 15;
constexpr unsigned kMaxPlannedParts = 1u << 22;
constexpr std::chrono::seconds kSaveInterval{5};

NodeCount parse_count(const std::string &text) {
  if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error("not a number");
  NodeCount n = 0;
  for (const char digit : text) {
    const unsigned value = digit - '0';
    if (n > (~NodeCount(0) - value) / 10)
      throw std::runtime_error("number too large");
    n = 10 * n + value;
  }
  return n;
}

std::string division(const Checkpoint::Key &key) {
  return std::to_string(key.divided_at) +
         (key.plan      ? " plan " + std::to_string(key.plan)
          : key.waiting ? " waiting"
                        : " position");
}

// FNV-1a, which detects damage from truncation or editing.
std::string checksum(const std::string &text) {
  std::uint64_t hash = 0xcbf29ce484222325ULL;
  for (const unsigned char c : text)
    hash = (hash ^ c) * 0x100000001b3ULL;
  return "checksum " + std::to_string(hash) + "\n";
}

void write_durably(const std::string &path, const std::string &text) {
  const auto fail = [&](const std::string &file) {
    throw std::runtime_error("cannot write " + file + ": " +
                             std::strerror(errno));
  };
  const std::string temporary = path + ".tmp";
  const int file =
      ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
  if (file < 0)
    fail(temporary);
  std::size_t written = 0;
  while (written < text.size()) {
    const ssize_t n =
        ::write(file, text.data() + written, text.size() - written);
    if (n < 0 && errno == EINTR)
      continue;
    if (n <= 0)
      break;
    written += n;
  }
  const bool ok = written == text.size() && ::fsync(file) == 0;
  if (::close(file) != 0 || !ok)
    fail(temporary);
  if (::rename(temporary.c_str(), path.c_str()) != 0)
    fail(path);
}

} // namespace

Checkpoint::Checkpoint(std::string name, Key search, bool fixed_parts)
    : path(std::move(name)), key(std::move(search)) {
  if (!path.empty() && std::filesystem::exists(path)) {
    std::ifstream file(path);
    std::stringstream content;
    if (!file || !(content << file.rdbuf()))
      throw std::runtime_error("cannot read checkpoint " + path);
    const std::string text = content.str();
    // The last line covers everything before it.
    const std::size_t end = text.rfind("checksum ");
    if (end == std::string::npos ||
        text.substr(end) != checksum(text.substr(0, end)))
      throw std::runtime_error("checkpoint " + path +
                               " is damaged or not a checkpoint");
    std::istringstream in(text.substr(0, end));
    load(in, fixed_parts);
    return;
  }
  if (!key.parts || key.parts > (key.plan ? kMaxPlannedParts : kMaxParts))
    throw std::invalid_argument("--checkpoint-parts expects 1 to 32768");
  done.resize(key.parts);
  counts.resize(key.parts);
  // Find out now, not after the first part, if the file cannot be written.
  write();
}

void Checkpoint::load(std::istream &in, bool fixed_parts) {
  const auto check = [&](bool ok, const std::string &problem) {
    if (!ok)
      throw std::runtime_error("checkpoint " + path + " " + problem);
  };
  const auto field = [&](const std::string &name) {
    std::string line;
    std::getline(in, line);
    check(line.starts_with(name + " "), "is damaged or not a checkpoint");
    return line.substr(name.size() + 1);
  };
  std::string line;
  std::getline(in, line);
  check(line == kHeader, "is not a checkpoint of this version");
  check(field("position") == key.position, "belongs to another position");
  check(field("depth") == std::to_string(key.depth),
        "belongs to another depth");
  check(field("division") == division(key),
        "was made with other search options");
  try {
    const NodeCount parts = parse_count(field("parts"));
    check(parts && parts <= kMaxPlannedParts, "is damaged");
    check(!fixed_parts || parts == key.parts,
          "has another number of parts, leave out --checkpoint-parts");
    key.parts = unsigned(parts);
    done.resize(key.parts);
    counts.resize(key.parts);
    elapsed = std::stod(field("seconds"));
    check(elapsed >= 0, "is damaged");
    while (std::getline(in, line)) {
      std::istringstream words(line);
      std::string name, index, nodes, extra;
      words >> name >> index >> nodes;
      const NodeCount part = parse_count(index);
      check(name == "part" && !(words >> extra) && part < key.parts &&
                !done[unsigned(part)],
            "is damaged");
      done[unsigned(part)] = true;
      counts[unsigned(part)] = parse_count(nodes);
    }
  } catch (const std::logic_error &) {
    check(false, "is damaged");
  }
  total(); // must not overflow
}

std::uint64_t Checkpoint::saved_plan(const std::string &path) {
  std::ifstream file(path);
  std::string line;
  while (std::getline(file, line) && !line.starts_with("part ")) {
    std::istringstream words(line);
    std::string name, kind;
    int depth = 0;
    std::uint64_t plan = 0;
    if (words >> name >> depth >> kind >> plan && name == "division" &&
        kind == "plan")
      return plan;
  }
  return 0;
}

unsigned Checkpoint::finished_parts() const {
  return unsigned(std::count(done.begin(), done.end(), true));
}

NodeCount Checkpoint::total() const {
  NodeCount sum = 0;
  for (const NodeCount nodes : counts)
    add_nodes(sum, nodes);
  return sum;
}

void Checkpoint::save(unsigned part, NodeCount nodes, double seconds) {
  done[part] = true;
  counts[part] = nodes;
  elapsed = seconds;
  pending = true;
  if (std::chrono::steady_clock::now() - written >= kSaveInterval)
    write();
}

void Checkpoint::flush() {
  if (pending)
    write();
}

Checkpoint::~Checkpoint() {
  try {
    flush();
  } catch (const std::exception &) {
    // Nobody is left to handle it. Searches call flush() themselves.
  }
}

void Checkpoint::import(const std::string &other) {
  if (!std::filesystem::exists(other))
    throw std::runtime_error("cannot read checkpoint " + other);
  const Checkpoint source(other, key, true);
  bool added = false;
  for (unsigned i = 0; i < key.parts; ++i) {
    if (!source.done[i])
      continue;
    if (done[i] && counts[i] != source.counts[i])
      throw std::runtime_error("checkpoint " + other + " disagrees on part " +
                               std::to_string(i));
    added |= !done[i];
    done[i] = true;
    counts[i] = source.counts[i];
  }
  total(); // must not overflow
  if (added) {
    elapsed += source.elapsed;
    write();
  }
}

void Checkpoint::write() {
  pending = false;
  written = std::chrono::steady_clock::now();
  if (path.empty())
    return;
  std::ostringstream out;
  out << kHeader << "\nposition " << key.position << "\ndepth " << key.depth
      << "\ndivision " << division(key) << "\nparts " << key.parts
      << "\nseconds " << elapsed << "\n";
  for (unsigned i = 0; i < key.parts; ++i)
    if (done[i])
      out << "part " << i << " " << decimal(counts[i]) << "\n";
  write_durably(path, out.str() + checksum(out.str()));
}

} // namespace gpu_perft
