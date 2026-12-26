#include "rknn_worker_pool.hpp"
#include "fp16_codec.hpp"
#include "sys_monitor.hpp"

#include <cstring>
#include <exception>
#include <fstream>
#include <utility>

namespace convnext_rknn {

#if !defined(USE_RKNN_MOCK) || (USE_RKNN_MOCK == 0)
namespace {

bool load_file_bytes(const std::string& path, std::vector<uint8_t>& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (err) *err = "Failed to open model file: " + path;
        return false;
    }
    const std::streamsize size = ifs.tellg();
    if (size <= 0) {
        if (err) *err = "Model file is empty: " + path;
        return false;
    }
    out.resize(static_cast<std::size_t>(size));
    ifs.seekg(0, std::ios::beg);
    if (!ifs.read(reinterpret_cast<char*>(out.data()), size)) {
        if (err) *err = "Failed to read model file: " + path;
        return false;
    }
    return true;
}

}  // namespace
#endif

RknnWorkerPool::RknnWorkerPool() = default;

RknnWorkerPool::~RknnWorkerPool() {
    shutdown();
}

rknn_core_mask RknnWorkerPool::select_core_mask(ScheduleMode mode, std::size_t worker_index) noexcept {
    if (mode == ScheduleMode::kSingleCore) {
        return RKNN_NPU_CORE_0;
    }
    if (mode == ScheduleMode::kSharedAllCores) {
        return RKNN_NPU_CORE_0_1_2;
    }
    // Single-core pool: distribute independent contexts evenly across CORE_0 / CORE_1 / CORE_2.
    static constexpr rknn_core_mask kCores[3] = {
        RKNN_NPU_CORE_0,
        RKNN_NPU_CORE_1,
        RKNN_NPU_CORE_2,
    };
    return kCores[worker_index % 3u];
}

bool RknnWorkerPool::init(
    const std::string& model_path,
    ScheduleMode mode,
    std::size_t num_workers,
    std::string* error_out) {
    shutdown();

    mode_ = mode;
    std::size_t effective_workers = num_workers;
    if (mode == ScheduleMode::kSingleCore || mode == ScheduleMode::kSharedAllCores) {
        effective_workers = 1;
    } else if (effective_workers == 0) {
        if (error_out) *error_out = "Worker count must be >= 1 for SingleCorePool mode.";
        return false;
    }

#if defined(USE_RKNN_MOCK) && (USE_RKNN_MOCK == 1)
    (void)model_path;
    model_buffer_.assign(64, 0u);
#else
    if (!load_file_bytes(model_path, model_buffer_, error_out)) {
        std::vector<uint8_t>().swap(model_buffer_);
        return false;
    }
#endif

    std::vector<WorkerContext> contexts;
    contexts.reserve(effective_workers);

    for (std::size_t i = 0; i < effective_workers; ++i) {
        WorkerContext wc;
        wc.id = static_cast<int>(i);
        wc.mask = select_core_mask(mode, i);

        const int init_ret = rknn_init(
            &wc.ctx,
            model_buffer_.data(),
            static_cast<uint32_t>(model_buffer_.size()),
            0,
            nullptr);
        if (init_ret != RKNN_SUCC) {
            if (error_out) *error_out = "rknn_init failed for worker " + std::to_string(i);
            for (auto& prev : contexts) {
                rknn_destroy(prev.ctx);
            }
            std::vector<uint8_t>().swap(model_buffer_);
            return false;
        }

        const int mask_ret = rknn_set_core_mask(wc.ctx, wc.mask);
        if (mask_ret != RKNN_SUCC) {
            if (error_out) *error_out = "rknn_set_core_mask failed for worker " + std::to_string(i);
            rknn_destroy(wc.ctx);
            for (auto& prev : contexts) {
                rknn_destroy(prev.ctx);
            }
            std::vector<uint8_t>().swap(model_buffer_);
            return false;
        }
        contexts.push_back(wc);
    }

    // Release raw model file bytes immediately once all rknn_context handles are created.
    std::vector<uint8_t>().swap(model_buffer_);

    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        running_ = true;
    }

    workers_.reserve(effective_workers);
    for (auto& wc : contexts) {
        workers_.emplace_back(&RknnWorkerPool::worker_loop, this, wc);
    }
    initialized_.store(true, std::memory_order_release);
    return true;
}

std::future<InferResult> RknnWorkerPool::submit(InferRequest request) {
    std::promise<InferResult> prom;
    auto fut = prom.get_future();

    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!running_) {
            InferResult res;
            res.status = RKNN_ERR_FAIL;
            res.error_msg = "RknnWorkerPool is not running.";
            prom.set_value(std::move(res));
            return fut;
        }
        task_queue_.push(PendingTask{std::move(request), std::move(prom)});
    }
    queue_cv_.notify_one();
    return fut;
}

std::vector<InferResult> RknnWorkerPool::run_batch(std::vector<InferRequest> requests) {
    std::vector<std::future<InferResult>> futures;
    futures.reserve(requests.size());
    for (auto& req : requests) {
        futures.push_back(submit(std::move(req)));
    }

    std::vector<InferResult> results;
    results.reserve(futures.size());
    for (auto& fut : futures) {
        results.push_back(fut.get());
    }
    return results;
}

void RknnWorkerPool::shutdown() noexcept {
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        if (!running_ && workers_.empty()) {
            std::vector<uint8_t>().swap(model_buffer_);
            return;
        }
        running_ = false;
        initialized_.store(false, std::memory_order_release);
    }
    queue_cv_.notify_all();

    for (auto& t : workers_) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers_.clear();

    // Drain any tasks that could not run; keep running_ = false so concurrent submits fail cleanly.
    std::queue<PendingTask> leftover;
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        leftover.swap(task_queue_);
    }
    while (!leftover.empty()) {
        InferResult cancelled;
        cancelled.status = RKNN_ERR_FAIL;
        cancelled.error_msg = "Task cancelled during pool shutdown.";
        leftover.front().promise.set_value(std::move(cancelled));
        leftover.pop();
    }

    std::vector<uint8_t>().swap(model_buffer_);
}

void RknnWorkerPool::worker_loop(WorkerContext wc) {
    while (true) {
        PendingTask task;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            queue_cv_.wait(lock, [this]() { return !running_ || !task_queue_.empty(); });
            if (!running_ && task_queue_.empty()) {
                break;
            }
            task = std::move(task_queue_.front());
            task_queue_.pop();
        }
        InferResult result = execute_one(wc, task.request);
        task.promise.set_value(std::move(result));
    }
    rknn_destroy(wc.ctx);
}

InferResult RknnWorkerPool::execute_one(const WorkerContext& wc, const InferRequest& req) {
    InferResult res;
    res.worker_id = wc.id;

    if (req.input_data.empty()) {
        res.status = RKNN_ERR_PARAM_INVALID;
        res.error_msg = "Empty input tensor buffer.";
        return res;
    }

    bool output_acquired = false;
    rknn_output out_desc{};

    try {
        const double t0 = SysMonitor::monotonic_ms();

        rknn_input in_desc{};
        in_desc.index = req.input_index;
        in_desc.buf = const_cast<float*>(req.input_data.data());
        in_desc.size = static_cast<uint32_t>(req.input_data.size() * sizeof(float));
        in_desc.pass_through = 0;
        in_desc.type = req.type;
        in_desc.fmt = req.format;

        int ret = rknn_inputs_set(wc.ctx, 1, &in_desc);
        if (ret != RKNN_SUCC) {
            res.status = ret;
            res.error_msg = "rknn_inputs_set failed.";
            return res;
        }

        ret = rknn_run(wc.ctx, nullptr);
        if (ret != RKNN_SUCC) {
            res.status = ret;
            res.error_msg = "rknn_run failed.";
            return res;
        }

        out_desc.want_float = req.want_float_output ? 1 : 0;
        out_desc.is_prealloc = 0;
        out_desc.index = 0;

        ret = rknn_outputs_get(wc.ctx, 1, &out_desc, nullptr);
        if (ret != RKNN_SUCC) {
            res.status = ret;
            res.error_msg = "rknn_outputs_get failed.";
            return res;
        }
        output_acquired = true;

        if (out_desc.buf != nullptr) {
            if (req.want_float_output) {
                if (out_desc.size >= sizeof(float)) {
                    const std::size_t count = out_desc.size / sizeof(float);
                    res.output_data.resize(count);
                    std::memcpy(res.output_data.data(), out_desc.buf, count * sizeof(float));
                }
            } else {
                if (out_desc.size >= sizeof(uint16_t)) {
                    const std::size_t count = out_desc.size / sizeof(uint16_t);
                    res.output_data.resize(count);
                    fp16_buffer_to_float(
                        reinterpret_cast<const uint16_t*>(out_desc.buf),
                        res.output_data.data(),
                        count);
                }
            }
        }

        rknn_outputs_release(wc.ctx, 1, &out_desc);
        output_acquired = false;

        res.latency_ms = SysMonitor::monotonic_ms() - t0;
        res.status = RKNN_SUCC;
        return res;
    } catch (const std::exception& e) {
        if (output_acquired) {
            rknn_outputs_release(wc.ctx, 1, &out_desc);
        }
        res.status = RKNN_ERR_FAIL;
        res.error_msg = std::string("Exception during inference: ") + e.what();
        return res;
    } catch (...) {
        if (output_acquired) {
            rknn_outputs_release(wc.ctx, 1, &out_desc);
        }
        res.status = RKNN_ERR_FAIL;
        res.error_msg = "Unknown exception during inference.";
        return res;
    }
}

}  // namespace convnext_rknn
