#include "fp16_codec.hpp"
#include "rknn_worker_pool.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <mutex>
#include <thread>
#include <vector>

using namespace convnext_rknn;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void test_fp16_codec_roundtrip() {
    const float values[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 3.140625f, 65504.0f, 1e-5f};
    for (float v : values) {
        const uint16_t h = float_to_fp16(v);
        const float back = fp16_to_float(h);
        const float err = std::fabs(v - back);
        check(err <= 1e-3f || (std::fabs(v) > 1.0f && err / std::fabs(v) <= 1e-3f),
              "FP16 roundtrip precision within tolerance");
    }

    // Exact subnormal roundtrip: min positive/negative (2^-24) and max positive/negative (1023 * 2^-24).
    const uint16_t subnormal_bits[] = {0x0001u, 0x03FFu, 0x8001u, 0x83FFu};
    for (uint16_t raw : subnormal_bits) {
        const float as_f32 = fp16_to_float(raw);
        const uint16_t back_raw = float_to_fp16(as_f32);
        check(std::isfinite(as_f32), "FP16 subnormal decoded to finite float");
        check(back_raw == raw, "FP16 subnormal roundtrip exact bit match");
    }
    check(std::fabs(fp16_to_float(0x0001u) - std::ldexp(1.0f, -24)) == 0.0f,
          "FP16 min positive subnormal equals 2^-24");
    check(std::fabs(fp16_to_float(0x03FFu) - std::ldexp(1023.0f, -24)) == 0.0f,
          "FP16 max positive subnormal equals 1023*2^-24");

    // Special values: +Inf, -Inf, NaN, overflow
    check(std::isinf(fp16_to_float(float_to_fp16(std::numeric_limits<float>::infinity()))),
          "FP16 +Inf preserved");
    check(std::isinf(fp16_to_float(float_to_fp16(-std::numeric_limits<float>::infinity()))),
          "FP16 -Inf preserved");
    check(std::isnan(fp16_to_float(float_to_fp16(std::numeric_limits<float>::quiet_NaN()))),
          "FP16 NaN preserved");
    check(std::isinf(fp16_to_float(float_to_fp16(100000.0f))),
          "FP16 overflow maps to Inf");

    std::vector<float> src = {-2.0f, -0.25f, 0.0f, 1.5f, 12.0f};
    std::vector<uint16_t> mid(src.size());
    std::vector<float> dst(src.size());
    float_buffer_to_fp16(src.data(), mid.data(), src.size());
    fp16_buffer_to_float(mid.data(), dst.data(), src.size());
    for (std::size_t i = 0; i < src.size(); ++i) {
        check(std::fabs(src[i] - dst[i]) < 1e-3f, "FP16 batch codec matches scalar");
    }
    std::printf("[PASS] test_fp16_codec_roundtrip\n");
}

void test_pool_vs_single_parity() {
    std::string err;
    RknnWorkerPool single;
    RknnWorkerPool pool;

    check(single.init("", ScheduleMode::kSingleCore, 1, &err), "single-core init succeeded");
    check(pool.init("", ScheduleMode::kSingleCorePool, 3, &err), "3x single-core pool init succeeded");
    check(pool.worker_count() == 3u, "pool launched 3 workers");

    constexpr std::size_t kTasks = 12;
    std::vector<InferRequest> reqs_a(kTasks);
    std::vector<InferRequest> reqs_b(kTasks);
    for (std::size_t i = 0; i < kTasks; ++i) {
        reqs_a[i].input_data.assign(128, static_cast<float>(i + 1) * 0.1f);
        reqs_b[i].input_data = reqs_a[i].input_data;
    }

    const auto out_single = single.run_batch(std::move(reqs_a));
    const auto out_pool = pool.run_batch(std::move(reqs_b));
    check(out_single.size() == kTasks && out_pool.size() == kTasks, "output count matches requests");

    for (std::size_t i = 0; i < kTasks; ++i) {
        check(out_single[i].status == RKNN_SUCC && out_pool[i].status == RKNN_SUCC, "inference status OK");
        check(out_single[i].output_data.size() == out_pool[i].output_data.size(), "output shape matches");
        for (std::size_t j = 0; j < out_single[i].output_data.size(); ++j) {
            check(std::fabs(out_single[i].output_data[j] - out_pool[i].output_data[j]) < 1e-6f,
                  "pooled output exactly matches single-core output");
        }
    }

    single.shutdown();
    pool.shutdown();
    std::printf("[PASS] test_pool_vs_single_parity\n");
}

void test_fp16_output_decode_parity() {
    std::string err;
    RknnWorkerPool pool;
    check(pool.init("", ScheduleMode::kSingleCorePool, 3, &err), "fp16 parity pool init");

    std::vector<float> input(128);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(static_cast<int>(i) - 64) * 0.125f;
    }

    InferRequest req_fp32;
    req_fp32.input_data = input;
    req_fp32.want_float_output = true;

    InferRequest req_fp16;
    req_fp16.input_data = input;
    req_fp16.want_float_output = false;

    const auto res_fp32 = pool.submit(std::move(req_fp32)).get();
    const auto res_fp16 = pool.submit(std::move(req_fp16)).get();

    check(res_fp32.status == RKNN_SUCC && res_fp16.status == RKNN_SUCC, "both FP32 and FP16 output requests OK");
    check(res_fp32.output_data.size() == res_fp16.output_data.size(), "FP16 decoded output size matches FP32");

    for (std::size_t i = 0; i < res_fp32.output_data.size(); ++i) {
        check(std::fabs(res_fp32.output_data[i] - res_fp16.output_data[i]) < 1e-3f,
              "FP16 decoded output matches FP32 within 1e-3");
    }

    pool.shutdown();
    std::printf("[PASS] test_fp16_output_decode_parity\n");
}

void test_graceful_shutdown_and_reinit() {
    RknnWorkerPool pool;
    std::string err;
    check(pool.init("", ScheduleMode::kSingleCorePool, 3, &err), "initial pool init");

    // Submit several async tasks and immediately tear down to ensure zero deadlock.
    std::vector<std::future<InferResult>> futs;
    for (int i = 0; i < 6; ++i) {
        InferRequest req;
        req.input_data.assign(64, 1.0f);
        futs.push_back(pool.submit(std::move(req)));
    }
    pool.shutdown();

    for (auto& f : futs) {
        const auto r = f.get();
        check(r.status == RKNN_SUCC, "draining task finished cleanly before exit");
    }

    // Submitting after shutdown must fail gracefully without blocking.
    InferRequest late;
    late.input_data.assign(64, 1.0f);
    const auto late_res = pool.submit(std::move(late)).get();
    check(late_res.status != RKNN_SUCC, "post-shutdown submit rejected cleanly");

    // Re-init after shutdown should succeed cleanly.
    check(pool.init("", ScheduleMode::kSharedAllCores, 1, &err), "re-init after shutdown");
    check(pool.worker_count() == 1u, "shared mode forces 1 context");
    pool.shutdown();
    std::printf("[PASS] test_graceful_shutdown_and_reinit\n");
}

void test_concurrent_submit_and_shutdown() {
    RknnWorkerPool pool;
    std::string err;
    check(pool.init("", ScheduleMode::kSingleCorePool, 3, &err), "concurrent stress pool init");

    constexpr int kProducers = 4;
    constexpr int kPerProducer = 25;
    std::mutex futs_mutex;
    std::vector<std::future<InferResult>> all_futures;
    all_futures.reserve(kProducers * kPerProducer);
    std::atomic<int> submitted_count{0};

    std::vector<std::thread> producers;
    producers.reserve(kProducers);
    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p]() {
            for (int k = 0; k < kPerProducer; ++k) {
                InferRequest req;
                req.input_data.assign(64, static_cast<float>(p + k + 1) * 0.05f);
                auto fut = pool.submit(std::move(req));
                {
                    std::lock_guard<std::mutex> lock(futs_mutex);
                    all_futures.push_back(std::move(fut));
                }
                submitted_count.fetch_add(1, std::memory_order_relaxed);
                std::this_thread::yield();
            }
        });
    }

    // Trigger shutdown mid-flight while producers are still submitting.
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    pool.shutdown();

    for (auto& t : producers) {
        if (t.joinable()) t.join();
    }

    check(submitted_count.load() == kProducers * kPerProducer, "all producer submits completed");

    int ok_count = 0;
    int rejected_count = 0;
    for (auto& fut : all_futures) {
        const auto wait_state = fut.wait_for(std::chrono::seconds(5));
        check(wait_state == std::future_status::ready, "concurrent future completed without hang");
        if (wait_state == std::future_status::ready) {
            const auto r = fut.get();
            if (r.status == RKNN_SUCC) {
                ++ok_count;
            } else {
                check(!r.error_msg.empty(), "rejected concurrent submit carries error message");
                ++rejected_count;
            }
        }
    }
    check(ok_count + rejected_count == kProducers * kPerProducer, "no lost or hanging futures");
    std::printf("[PASS] test_concurrent_submit_and_shutdown (ok=%d, rejected=%d)\n", ok_count, rejected_count);
}

}  // namespace

int main() {
    test_fp16_codec_roundtrip();
    test_pool_vs_single_parity();
    test_fp16_output_decode_parity();
    test_graceful_shutdown_and_reinit();
    test_concurrent_submit_and_shutdown();
    if (g_failures != 0) {
        std::fprintf(stderr, "Total unit test failures: %d\n", g_failures);
        return 1;
    }
    std::printf("All C++17 worker pool unit tests passed.\n");
    return 0;
}
