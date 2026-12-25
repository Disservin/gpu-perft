#include "cli.hpp"

#include <iostream>
#include <iterator>
#include <sstream>

#include "chess.hpp"

namespace gpu_perft {

namespace {

// Accepts "all" or comma-separated device numbers. Empty selects device 0.
std::vector<int> parse_gpus(const std::string &text,
                            const std::vector<DeviceInfo> &devices) {
  std::vector<int> ids;
  if (text.empty())
    return {0};
  if (text == "all") {
    for (std::size_t i = 0; i < devices.size(); ++i)
      if (devices[i].available)
        ids.push_back(int(i));
    return ids;
  }
  std::istringstream items(text + ',');
  for (std::string item; std::getline(items, item, ',');) {
    const bool number =
        !item.empty() && item.size() <= 4 &&
        item.find_first_not_of("0123456789") == std::string::npos;
    const std::size_t id = number ? std::stoul(item) : devices.size();
    if (id >= devices.size() || !devices[id].available)
      throw std::invalid_argument(
          "--gpus expects \"all\" or a list of device numbers from 0 to " +
          std::to_string(devices.size() - 1) + ", such as 0,1");
    ids.push_back(int(id));
  }
  return ids;
}

} // namespace

void prepare_devices(const std::string &gpus, GpuConfig &config) {
  const auto devices = query_devices();
  if (devices.empty() || !devices[0].available)
    throw std::runtime_error(
        "No CUDA device available, use --cpu or run on a CUDA host");
  config.devices = parse_gpus(gpus, devices);
  const bool several = config.devices.size() > 1;
  if (several && !config.packed)
    throw std::invalid_argument("Several GPUs require packed positions");
  for (const int id : config.devices) {
    const DeviceInfo &device = devices[id];
    std::cout << "Device" << (several ? " " + std::to_string(id) : "") << ": "
              << device.name << " (sm_" << device.major << device.minor
              << ")\n";
  }
}

int parse_int(const std::string &name, const std::string &text) {
  try {
    return std::stoi(text);
  } catch (const std::logic_error &) {
    throw UsageError(name + " expects a number");
  }
}

double known_nodes(const std::string &fen, int depth) {
  if (fen != kStartPosFen)
    return 0;
  constexpr double kTotals[] = {1.0,
                                20.0,
                                400.0,
                                8902.0,
                                197281.0,
                                4865609.0,
                                119060324.0,
                                3195901860.0,
                                84998978956.0,
                                2439530234167.0,
                                69352859712417.0,
                                2097651003696806.0,
                                62854969236701747.0,
                                1981066775000396239.0,
                                61885021521585529237.0,
                                2015099950053364471960.0,
                                65073183621178338658272.0};
  return depth >= 0 && depth < int(std::size(kTotals)) ? kTotals[depth] : 0;
}

} // namespace gpu_perft
