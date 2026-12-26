#ifndef CONVNEXT_SYS_MONITOR_HPP
#define CONVNEXT_SYS_MONITOR_HPP

#include <cstdint>
#include <string>

namespace convnext_rknn {

struct ProcessMemoryStats {
    double vm_rss_mib = 0.0;
    double vm_hwm_mib = 0.0;
};

struct ThermalSnapshot {
    double soc_temp_c = 0.0;
    double npu_temp_c = 0.0;
    double max_temp_c = 0.0;
};

// Embedded Linux hardware telemetry reader (/proc/self/status, /sys/class/thermal, devfreq).
// Gracefully returns zero/empty metrics on non-Linux host platforms.
class SysMonitor {
public:
    static ProcessMemoryStats read_process_memory() noexcept;
    static ThermalSnapshot read_thermals() noexcept;
    static int64_t read_npu_freq_hz() noexcept;
    static double monotonic_ms() noexcept;
    static std::string format_summary();
};

}  // namespace convnext_rknn

#endif  // CONVNEXT_SYS_MONITOR_HPP
