#include "sys_monitor.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#if defined(__linux__)
#include <dirent.h>
#endif

namespace convnext_rknn {

namespace {

std::string read_first_line(const std::string& path) {
    std::ifstream ifs(path);
    std::string line;
    if (ifs.is_open() && std::getline(ifs, line)) {
        return line;
    }
    return {};
}

}  // namespace

double SysMonitor::monotonic_ms() noexcept {
    using clock = std::chrono::steady_clock;
    const auto now = clock::now().time_since_epoch();
    return std::chrono::duration<double, std::milli>(now).count();
}

ProcessMemoryStats SysMonitor::read_process_memory() noexcept {
    ProcessMemoryStats stats;
#if defined(__linux__)
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        double kb = 0.0;
        if (std::sscanf(line.c_str(), "VmRSS: %lf kB", &kb) == 1) {
            stats.vm_rss_mib = kb / 1024.0;
        } else if (std::sscanf(line.c_str(), "VmHWM: %lf kB", &kb) == 1) {
            stats.vm_hwm_mib = kb / 1024.0;
        }
    }
#endif
    return stats;
}

ThermalSnapshot SysMonitor::read_thermals() noexcept {
    ThermalSnapshot snap;
#if defined(__linux__)
    DIR* dir = opendir("/sys/class/thermal");
    if (!dir) return snap;

    struct dirent* entry = nullptr;
    while ((entry = readdir(dir)) != nullptr) {
        const std::string name(entry->d_name);
        if (name.rfind("thermal_zone", 0) != 0) continue;

        const std::string base = "/sys/class/thermal/" + name;
        const std::string type = read_first_line(base + "/type");
        const std::string temp_str = read_first_line(base + "/temp");
        if (temp_str.empty()) continue;

        const double temp_c = std::strtod(temp_str.c_str(), nullptr) / 1000.0;
        if (temp_c <= 0.0 || temp_c > 150.0) continue;

        snap.max_temp_c = std::max(snap.max_temp_c, temp_c);
        if (type.find("soc") != std::string::npos) {
            snap.soc_temp_c = temp_c;
        } else if (type.find("npu") != std::string::npos) {
            snap.npu_temp_c = temp_c;
        }
    }
    closedir(dir);
#endif
    return snap;
}

int64_t SysMonitor::read_npu_freq_hz() noexcept {
#if defined(__linux__)
    const char* candidates[] = {
        "/sys/class/devfreq/fdab0000.npu/cur_freq",
        "/sys/class/devfreq/rknpu/cur_freq",
    };
    for (const char* path : candidates) {
        const std::string line = read_first_line(path);
        if (!line.empty()) {
            return std::strtoll(line.c_str(), nullptr, 10);
        }
    }
#endif
    return 0;
}

std::string SysMonitor::format_summary() {
    const auto mem = read_process_memory();
    const auto th = read_thermals();
    const int64_t freq = read_npu_freq_hz();
    std::ostringstream oss;
    oss << "VmRSS=" << mem.vm_rss_mib << " MiB"
        << ", VmHWM=" << mem.vm_hwm_mib << " MiB"
        << ", soc_temp=" << th.soc_temp_c << " C"
        << ", npu_temp=" << th.npu_temp_c << " C"
        << ", max_temp=" << th.max_temp_c << " C"
        << ", npu_freq=" << (freq > 0 ? freq / 1000000 : 0) << " MHz";
    return oss.str();
}

}  // namespace convnext_rknn
