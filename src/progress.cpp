#include "progress.hpp"

#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace gpu_perft {

namespace {

constexpr std::chrono::minutes kRecent{5};

double seconds_between(Progress::Clock::time_point a,
                       Progress::Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

std::string clock_time(double seconds) {
  // An early estimate can be absurdly large.
  const auto s = static_cast<long long>(std::min(seconds, 1e15));
  std::ostringstream out;
  out << std::setfill('0');
  if (s >= 3600)
    out << s / 3600 << ':' << std::setw(2);
  out << s / 60 % 60 << ':' << std::setw(2) << s % 60;
  return out.str();
}

// The local time after so many seconds, with the date if the weekday does not
// tell.
std::string time_after(double seconds) {
  const std::time_t then = std::time(nullptr) + std::time_t(seconds);
  std::tm local{};
  localtime_r(&then, &local);
  char text[64];
  std::strftime(text, sizeof text,
                seconds < 6 * 86400 ? "%a %H:%M" : "%d %b %Y %H:%M", &local);
  return text;
}

// Three digits, such as 372 or 1.41e4.
std::string tnps(double nodes, double seconds) {
  const double rate = seconds > 0 ? nodes / seconds / 1e12 : 0;
  char text[32];
  if (rate < 999.5) {
    std::snprintf(text, sizeof text, "%.3g", rate);
    return text;
  }
  std::snprintf(text, sizeof text, "%.2e", rate);
  const std::string digits = text;
  const std::size_t e = digits.find('e');
  return digits.substr(0, e + 1) +
         std::to_string(std::stoi(digits.substr(e + 1)));
}

} // namespace

Progress::Progress(const std::vector<int> &devices, double expected,
                   bool in_place)
    : workers(std::max<size_t>(devices.size(), 1)), expected(expected),
      in_place(in_place && isatty(STDERR_FILENO)) {
  for (size_t i = 0; i < devices.size(); ++i)
    workers[i].device = devices[i];
}

void Progress::resume(double nodes, double seconds) {
  finished_nodes = earlier_nodes = nodes;
  earlier_seconds = seconds;
  first_fraction = fraction(nodes);
}

void Progress::plan(unsigned count, unsigned finished, double all,
                    double finished_part, bool complete) {
  parts = count;
  finished_parts = finished;
  size = all;
  finished_size = finished_part;
  whole = complete;
  first_fraction = fraction(finished_nodes);
}

double Progress::seconds() const {
  return earlier_seconds + seconds_between(begin, Clock::now());
}

void Progress::start_part(size_t worker, unsigned part) {
  const std::lock_guard lock(mutex);
  workers[worker].part = int(part);
  workers[worker].started = Clock::now();
  workers[worker].plies = 0;
}

void Progress::finish_part(size_t worker, double nodes, double part_size) {
  const std::lock_guard lock(mutex);
  finished_nodes += nodes;
  finished_size += part_size;
  ++finished_parts;
  workers[worker].nodes = 0;
  workers[worker].part = -1;
}

// The known total is exact. Without it, use the estimated sizes of parts.
double Progress::fraction(double nodes) const {
  if (expected > 0 && whole)
    return nodes / expected;
  return size > 0 ? finished_size / size : 0;
}

void Progress::report(size_t worker, double nodes) {
  const std::lock_guard lock(mutex);
  workers[worker].nodes = nodes;
  const auto now = Clock::now();
  if (now < next)
    return;
  next = now + kInterval;

  double total = finished_nodes;
  for (const Worker &w : workers)
    total += w.nodes;
  const double run = seconds_between(begin, now);
  samples.push_back({now, total});
  while (samples.size() > 1 && now - samples[1].time >= kRecent)
    samples.pop_front();

  std::ostringstream out;
  const double done = fraction(total);
  if (done > 0)
    out << std::fixed << std::setprecision(1) << 100 * std::min(done, 1.0)
        << "% | ";
  if (parts)
    out << finished_parts << '/' << parts << " parts | ";
  out << tnps(total - earlier_nodes, run) << " tnps";
  if (now - samples.front().time >= kRecent)
    out << " (5 min: "
        << tnps(std::max(total - samples.front().nodes, 0.0),
                seconds_between(samples.front().time, now))
        << ')';
  out << " | " << clock_time(earlier_seconds + run) << " elapsed";
  // Only this run tells how fast these devices are.
  if (done > first_fraction && done < 1) {
    const double left = run * (1 - done) / (done - first_fraction);
    out << " | " << clock_time(left) << " left";
    if (left < 1e9)
      out << ", done " << time_after(left);
  }
  out << '\n';

  if (parts) {
    const char *separator = "  ";
    for (const Worker &w : workers) {
      out << separator << "GPU " << w.device << ": ";
      separator = " | ";
      if (w.part < 0) {
        out << "idle";
        continue;
      }
      out << "part " << w.part;
      if (const int plies = w.plies)
        out << ", " << plies << " plies left";
      out << ", " << static_cast<long>(seconds_between(w.started, now)) << " s";
    }
    out << separator << oversized << " oversized\n";
  }
  print(out.str());
}

void Progress::print(const std::string &text) {
  if (!in_place) {
    std::cerr << text;
    return;
  }
  winsize window{};
  const bool known = !ioctl(STDERR_FILENO, TIOCGWINSZ, &window);
  const size_t width = known && window.ws_col ? window.ws_col : 80;
  std::string output;
  if (rows)
    output = "\033[" + std::to_string(rows) + "A\r\033[J";
  rows = 0;
  std::istringstream lines(text);
  for (std::string line; std::getline(lines, line);)
    rows += int(std::max<size_t>((line.size() + width - 1) / width, 1));
  std::cerr << output + text << std::flush;
}

} // namespace gpu_perft
