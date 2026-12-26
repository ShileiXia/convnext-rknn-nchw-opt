#ifndef CONVNEXT_RKNN_WORKER_POOL_HPP
#define CONVNEXT_RKNN_WORKER_POOL_HPP

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#if defined(USE_RKNN_MOCK) && (USE_RKNN_MOCK == 1)
#include "rknn_mock_api.h"
#else
#include "rknn_api.h"
#endif

namespace convnext_rknn {

enum class ScheduleMode {
    kSingleCore,      // 1 context bound to RKNN_NPU_CORE_0
    kSharedAllCores,  // 1 context bound to RKNN_NPU_CORE_0_1_2 (baseline contention mode)
    kSingleCorePool   // N independent contexts, round-robin bound to CORE_0 / CORE_1 / CORE_2
};

struct InferRequest {
    std::vector<float> input_data;
    rknn_tensor_format format = RKNN_TENSOR_NCHW;
    rknn_tensor_type type = RKNN_TENSOR_FLOAT32;
    uint32_t input_index = 0;
    bool want_float_output = true;
};

struct InferResult {
    int status = 0;
    double latency_ms = 0.0;
    int worker_id = -1;
    std::vector<float> output_data;
    std::string error_msg;
};

// Zero-dependency C++17 NPU worker pool with RAII lifetime management.
// Eliminates cross-core synchronization bottlenecks on multi-core RKNN NPUs
// (e.g., RK3588) by binding one independent rknn_context per worker thread.
class RknnWorkerPool {
public:
    RknnWorkerPool();
    ~RknnWorkerPool();

    RknnWorkerPool(const RknnWorkerPool&) = delete;
    RknnWorkerPool& operator=(const RknnWorkerPool&) = delete;
    RknnWorkerPool(RknnWorkerPool&&) = delete;
    RknnWorkerPool& operator=(RknnWorkerPool&&) = delete;

    // Load model bytes (or empty buffer in Mock mode) and launch worker threads.
    bool init(
        const std::string& model_path,
        ScheduleMode mode = ScheduleMode::kSingleCorePool,
        std::size_t num_workers = 3,
        std::string* error_out = nullptr);

    // Enqueue one inference request asynchronously.
    std::future<InferResult> submit(InferRequest request);

    // Execute a batch of requests in parallel and wait for all outputs in input order.
    std::vector<InferResult> run_batch(std::vector<InferRequest> requests);

    // Drain pending tasks, stop worker threads, and release all rknn_context handles.
    void shutdown() noexcept;

    bool is_initialized() const noexcept { return initialized_.load(std::memory_order_acquire); }
    std::size_t worker_count() const noexcept { return workers_.size(); }
    ScheduleMode schedule_mode() const noexcept { return mode_; }

private:
    struct PendingTask {
        InferRequest request;
        std::promise<InferResult> promise;
    };

    struct WorkerContext {
        int id = 0;
        rknn_context ctx = 0;
        rknn_core_mask mask = RKNN_NPU_CORE_AUTO;
    };

    static rknn_core_mask select_core_mask(ScheduleMode mode, std::size_t worker_index) noexcept;
    void worker_loop(WorkerContext wc);
    InferResult execute_one(const WorkerContext& wc, const InferRequest& req);

    std::atomic<bool> initialized_{false};
    ScheduleMode mode_ = ScheduleMode::kSingleCorePool;

    std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::queue<PendingTask> task_queue_;
    bool running_ = false;

    std::vector<std::thread> workers_;
    std::vector<uint8_t> model_buffer_;
};

}  // namespace convnext_rknn

#endif  // CONVNEXT_RKNN_WORKER_POOL_HPP
