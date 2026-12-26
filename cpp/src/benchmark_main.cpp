#include "rknn_worker_pool.hpp"
#include "sys_monitor.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

using namespace convnext_rknn;

namespace {

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double idx = p * static_cast<double>(values.size() - 1);
    const std::size_t i0 = static_cast<std::size_t>(std::floor(idx));
    const std::size_t i1 = std::min(i0 + 1u, values.size() - 1u);
    return values[i0] + (idx - static_cast<double>(i0)) * (values[i1] - values[i0]);
}

void print_usage(const char* prog) {
    std::printf(
        "Usage: %s [options]\n"
        "  --model <path>         Path to .rknn model (ignored in Mock mode)\n"
        "  --mode <name>          single | shared | pool (default: pool)\n"
        "  --workers <n>          Number of single-core contexts for pool mode (default: 3)\n"
        "  --batch-tasks <n>      Number of tasks per iteration (default: 4)\n"
        "  --iterations <n>       Total timed iterations (default: 30)\n"
        "  --warmup <n>           Warmup iterations (default: 5)\n"
        "  --duration-sec <sec>   Optional sustained soak duration (overrides --iterations if > 0)\n"
        "  --input-elems <n>      Synthetic float32 input elements per task (default: 1024)\n",
        prog);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string mode_str = "pool";
    std::size_t workers = 3;
    std::size_t batch_tasks = 4;
    std::size_t iterations = 30;
    std::size_t warmup = 5;
    double duration_sec = 0.0;
    std::size_t input_elems = 1024;

    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto next_arg = [&]() -> const char* {
            return (i + 1 < argc) ? argv[++i] : nullptr;
        };
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--model") {
            if (const char* v = next_arg()) model_path = v;
        } else if (arg == "--mode") {
            if (const char* v = next_arg()) mode_str = v;
        } else if (arg == "--workers") {
            if (const char* v = next_arg()) workers = static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
        } else if (arg == "--batch-tasks") {
            if (const char* v = next_arg()) batch_tasks = static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
        } else if (arg == "--iterations") {
            if (const char* v = next_arg()) iterations = static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
        } else if (arg == "--warmup") {
            if (const char* v = next_arg()) warmup = static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
        } else if (arg == "--duration-sec") {
            if (const char* v = next_arg()) duration_sec = std::strtod(v, nullptr);
        } else if (arg == "--input-elems") {
            if (const char* v = next_arg()) input_elems = static_cast<std::size_t>(std::strtoull(v, nullptr, 10));
        }
    }

    ScheduleMode mode = ScheduleMode::kSingleCorePool;
    if (mode_str == "single") {
        mode = ScheduleMode::kSingleCore;
    } else if (mode_str == "shared") {
        mode = ScheduleMode::kSharedAllCores;
    } else if (mode_str != "pool") {
        std::fprintf(stderr, "Invalid --mode: %s (expected single|shared|pool)\n", mode_str.c_str());
        return 1;
    }

    RknnWorkerPool pool;
    std::string err;
    if (!pool.init(model_path, mode, workers, &err)) {
        std::fprintf(stderr, "Pool init failed: %s\n", err.c_str());
        return 2;
    }

    auto make_batch = [&]() {
        std::vector<InferRequest> reqs(batch_tasks);
        for (std::size_t k = 0; k < batch_tasks; ++k) {
            reqs[k].input_data.assign(input_elems, 0.25f * static_cast<float>(k + 1));
        }
        return reqs;
    };

    for (std::size_t w = 0; w < warmup; ++w) {
        (void)pool.run_batch(make_batch());
    }

    const auto start_temp = SysMonitor::read_thermals();
    double peak_temp = start_temp.max_temp_c;
    const double bench_start = SysMonitor::monotonic_ms();

    std::vector<double> iter_latencies_ms;
    std::size_t completed_iters = 0;

    while (true) {
        if (duration_sec > 0.0) {
            if ((SysMonitor::monotonic_ms() - bench_start) >= duration_sec * 1000.0) break;
        } else if (completed_iters >= iterations) {
            break;
        }

        const double t0 = SysMonitor::monotonic_ms();
        const auto results = pool.run_batch(make_batch());
        const double elapsed_ms = SysMonitor::monotonic_ms() - t0;

        for (const auto& r : results) {
            if (r.status != RKNN_SUCC) {
                std::fprintf(stderr, "Inference failed: %s\n", r.error_msg.c_str());
                return 3;
            }
        }
        iter_latencies_ms.push_back(elapsed_ms);
        ++completed_iters;

        if (completed_iters % 10u == 0u) {
            peak_temp = std::max(peak_temp, SysMonitor::read_thermals().max_temp_c);
        }
    }

    const double total_elapsed_s = (SysMonitor::monotonic_ms() - bench_start) / 1000.0;
    const double mean_ms = std::accumulate(iter_latencies_ms.begin(), iter_latencies_ms.end(), 0.0) /
                           std::max<std::size_t>(1u, iter_latencies_ms.size());
    const double batch_fps = (total_elapsed_s > 0.0) ? (static_cast<double>(completed_iters) / total_elapsed_s) : 0.0;
    const double task_fps = batch_fps * static_cast<double>(batch_tasks);
    const auto mem = SysMonitor::read_process_memory();

    std::printf(
        "[BENCH] mode=%s workers=%zu batch_tasks=%zu iters=%zu elapsed=%.3fs\n"
        "        latency_ms: mean=%.2f p50=%.2f p95=%.2f p99=%.2f\n"
        "        throughput: %.2f batches/s (%.2f tasks/s)\n"
        "        telemetry:  VmRSS=%.2f MiB VmHWM=%.2f MiB temp_start=%.2fC temp_peak=%.2fC npu_freq=%lld MHz\n",
        mode_str.c_str(),
        pool.worker_count(),
        batch_tasks,
        completed_iters,
        total_elapsed_s,
        mean_ms,
        percentile(iter_latencies_ms, 0.50),
        percentile(iter_latencies_ms, 0.95),
        percentile(iter_latencies_ms, 0.99),
        batch_fps,
        task_fps,
        mem.vm_rss_mib,
        mem.vm_hwm_mib,
        start_temp.max_temp_c,
        peak_temp,
        static_cast<long long>(SysMonitor::read_npu_freq_hz() / 1000000));

    return 0;
}
