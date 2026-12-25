// Checks that checkpoints survive a restart and that unusable ones are refused.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include "checkpoint.hpp"

using namespace gpu_perft;

namespace {

int failures = 0;

void expect(bool ok, const char *what) {
  if (!ok) {
    std::cerr << "failed: " << what << "\n";
    ++failures;
  }
}

template <class F> void expect_throw(F &&f, const char *what) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  expect(false, what);
}

std::string read(const std::string &path) {
  std::ostringstream out;
  out << std::ifstream(path).rdbuf();
  return out.str();
}

void write(const std::string &path, const std::string &text) {
  std::ofstream(path) << text;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  const std::string path = argv[1];
  std::filesystem::remove(path);
  const Checkpoint::Key key{"some position w - -", 12, 4, true, 8};
  const NodeCount large = NodeCount(1) << 100;

  {
    Checkpoint fresh(path, key, false);
    expect(fresh.finished_parts() == 0 && fresh.total() == 0, "starts empty");
    fresh.save(5, large, 1.5);
    fresh.save(2, 7, 2.5);
  }
  auto other = key;
  other.parts = 16;
  {
    // The file decides the number of parts.
    Checkpoint resumed(path, other, false);
    expect(resumed.parts() == 8 && resumed.finished_parts() == 2 &&
               resumed.finished(5) && resumed.finished(2) &&
               !resumed.finished(0),
           "remembers finished parts");
    expect(resumed.total() == large + 7, "adds counts beyond 64 bits");
    expect(resumed.seconds() == 2.5, "remembers the time");
  }
  expect_throw([&] { Checkpoint(path, other, true); }, "other parts");
  other = key;
  other.depth = 13;
  expect_throw([&] { Checkpoint(path, other, false); }, "other depth");
  other = key;
  other.position = "another position b - -";
  expect_throw([&] { Checkpoint(path, other, false); }, "other position");
  other = key;
  other.waiting = false;
  expect_throw([&] { Checkpoint(path, other, false); }, "other division");

  {
    const std::string other_path = path + ".other";
    std::filesystem::remove(other_path);
    {
      Checkpoint elsewhere(other_path, key, true);
      elsewhere.save(3, 11, 4);
      elsewhere.save(2, 7, 5);
    }
    Checkpoint memory("", key, true);
    memory.import(path);
    memory.import(other_path);
    expect(memory.finished_parts() == 3 && memory.total() == large + 18 &&
               memory.seconds() == 7.5,
           "imports parts once");
    Checkpoint conflict("", key, true);
    conflict.save(2, 8, 1);
    expect_throw([&] { conflict.import(path); }, "conflicting import");
    std::filesystem::remove(other_path);
  }
  expect(Checkpoint::saved_plan(path) == 0, "hash ranges have no plan");
  other = key;
  other.plan = ~std::uint64_t(0);
  {
    const std::string planned = path + ".planned";
    std::filesystem::remove(planned);
    expect(Checkpoint::saved_plan(planned) == 0, "no file has no plan");
    Checkpoint(planned, other, true).save(1, 3, 1);
    expect(Checkpoint::saved_plan(planned) == other.plan, "reads the plan");
    std::filesystem::remove(planned);
  }
  expect_throw([&] { Checkpoint(path, other, false); }, "other plan");

  const std::string text = read(path);
  for (std::size_t size = 0; size < text.size(); ++size) {
    write(path, text.substr(0, size));
    expect_throw([&] { Checkpoint(path, key, false); }, "truncated file");
  }
  std::string edited = text;
  edited[edited.find("part 2 7") + 7] = '8';
  write(path, edited);
  expect_throw([&] { Checkpoint(path, key, false); }, "edited count");
  expect(read(path) == edited, "leaves a refused file alone");

  std::filesystem::remove(path);
  return failures ? 1 : 0;
}
