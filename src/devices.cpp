#include "cli.hpp"

#include <iostream>
#include <sstream>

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

} // namespace gpu_perft
