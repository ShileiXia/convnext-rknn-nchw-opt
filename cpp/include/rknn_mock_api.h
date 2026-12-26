#ifndef CONVNEXT_RKNN_MOCK_API_H
#define CONVNEXT_RKNN_MOCK_API_H

#include "fp16_codec.hpp"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>

// C++17 host-side Mock header exposing signatures equivalent to the minimal
// Rockchip RKNN C API subset for unit tests and scheduling benchmarks without
// NPU hardware or proprietary SDK binaries.

#define RKNN_SUCC              0
#define RKNN_ERR_FAIL          (-1)
#define RKNN_ERR_PARAM_INVALID (-5)

#define RKNN_FLAG_PRIOR_HIGH 0x00000000

typedef uint64_t rknn_context;

typedef enum _rknn_core_mask {
    RKNN_NPU_CORE_AUTO  = 0,
    RKNN_NPU_CORE_0     = 1,
    RKNN_NPU_CORE_1     = 2,
    RKNN_NPU_CORE_2     = 4,
    RKNN_NPU_CORE_0_1   = 3,
    RKNN_NPU_CORE_0_1_2 = 7
} rknn_core_mask;

typedef enum _rknn_tensor_type {
    RKNN_TENSOR_FLOAT32 = 0,
    RKNN_TENSOR_FLOAT16 = 1,
    RKNN_TENSOR_INT8    = 2,
    RKNN_TENSOR_UINT8   = 3
} rknn_tensor_type;

typedef enum _rknn_tensor_format {
    RKNN_TENSOR_NCHW = 0,
    RKNN_TENSOR_NHWC = 1
} rknn_tensor_format;

typedef struct _rknn_input {
    uint32_t index;
    void* buf;
    uint32_t size;
    uint8_t pass_through;
    rknn_tensor_type type;
    rknn_tensor_format fmt;
} rknn_input;

typedef struct _rknn_output {
    uint8_t want_float;
    uint8_t is_prealloc;
    uint32_t index;
    void* buf;
    uint32_t size;
} rknn_output;

typedef struct _rknn_mock_state {
    rknn_core_mask mask;
    uint32_t simulated_elems;
    uint32_t simulated_latency_us;
    float* last_output;
    uint16_t* last_output_fp16;
    uint32_t last_output_bytes;
} rknn_mock_state;

inline int rknn_init(rknn_context* ctx, void* model, uint32_t size, uint32_t flag, void* extend) {
    (void)model;
    (void)size;
    (void)flag;
    (void)extend;
    if (!ctx) return RKNN_ERR_PARAM_INVALID;
    auto* st = static_cast<rknn_mock_state*>(std::calloc(1, sizeof(rknn_mock_state)));
    if (!st) return RKNN_ERR_FAIL;
    st->mask = RKNN_NPU_CORE_AUTO;
    st->simulated_elems = 1024u;
    st->simulated_latency_us = 2500u;
    st->last_output = static_cast<float*>(std::calloc(st->simulated_elems, sizeof(float)));
    st->last_output_fp16 = static_cast<uint16_t*>(std::calloc(st->simulated_elems, sizeof(uint16_t)));
    if (!st->last_output || !st->last_output_fp16) {
        std::free(st->last_output);
        std::free(st->last_output_fp16);
        std::free(st);
        return RKNN_ERR_FAIL;
    }
    st->last_output_bytes = st->simulated_elems * static_cast<uint32_t>(sizeof(float));
    *ctx = static_cast<rknn_context>(reinterpret_cast<uintptr_t>(st));
    return RKNN_SUCC;
}

inline int rknn_set_core_mask(rknn_context ctx, rknn_core_mask core_mask) {
    if (!ctx) return RKNN_ERR_PARAM_INVALID;
    auto* st = reinterpret_cast<rknn_mock_state*>(static_cast<uintptr_t>(ctx));
    st->mask = core_mask;
    return RKNN_SUCC;
}

inline int rknn_inputs_set(rknn_context ctx, uint32_t n_inputs, rknn_input inputs[]) {
    if (!ctx || n_inputs == 0 || !inputs || !inputs[0].buf) return RKNN_ERR_PARAM_INVALID;
    auto* st = reinterpret_cast<rknn_mock_state*>(static_cast<uintptr_t>(ctx));
    const auto* in_f = static_cast<const float*>(inputs[0].buf);
    const uint32_t in_count = inputs[0].size / static_cast<uint32_t>(sizeof(float));
    const uint32_t copy_count = (in_count < st->simulated_elems) ? in_count : st->simulated_elems;

    // Deterministic mock transform: scale + small bias so unit tests can verify exact numerical parity
    // between single-core sequential and multi-core pooled execution.
    for (uint32_t i = 0; i < copy_count; ++i) {
        st->last_output[i] = in_f[i] * 0.5f + 0.125f;
    }
    for (uint32_t i = copy_count; i < st->simulated_elems; ++i) {
        st->last_output[i] = 0.0f;
    }
    return RKNN_SUCC;
}

inline int rknn_run(rknn_context ctx, void* extend) {
    (void)extend;
    if (!ctx) return RKNN_ERR_PARAM_INVALID;
    auto* st = reinterpret_cast<rknn_mock_state*>(static_cast<uintptr_t>(ctx));
    // Simulate higher synchronization overhead when binding all three cores to one shared context.
    uint32_t sleep_us = (st->mask == RKNN_NPU_CORE_0_1_2) ? (st->simulated_latency_us * 2u) : st->simulated_latency_us;
    std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
    return RKNN_SUCC;
}

inline int rknn_outputs_get(rknn_context ctx, uint32_t n_outputs, rknn_output outputs[], void* extend) {
    (void)extend;
    if (!ctx || n_outputs == 0 || !outputs) return RKNN_ERR_PARAM_INVALID;
    auto* st = reinterpret_cast<rknn_mock_state*>(static_cast<uintptr_t>(ctx));
    outputs[0].index = 0;

    if (outputs[0].want_float == 0) {
        const uint32_t fp16_bytes = st->simulated_elems * static_cast<uint32_t>(sizeof(uint16_t));
        convnext_rknn::float_buffer_to_fp16(st->last_output, st->last_output_fp16, st->simulated_elems);
        outputs[0].size = fp16_bytes;
        if (outputs[0].is_prealloc && outputs[0].buf) {
            std::memcpy(outputs[0].buf, st->last_output_fp16, fp16_bytes);
        } else {
            outputs[0].buf = st->last_output_fp16;
        }
        return RKNN_SUCC;
    }

    outputs[0].size = st->last_output_bytes;
    if (outputs[0].is_prealloc && outputs[0].buf) {
        std::memcpy(outputs[0].buf, st->last_output, st->last_output_bytes);
    } else {
        outputs[0].buf = st->last_output;
    }
    return RKNN_SUCC;
}

inline int rknn_outputs_release(rknn_context ctx, uint32_t n_outputs, rknn_output outputs[]) {
    (void)ctx;
    (void)n_outputs;
    (void)outputs;
    return RKNN_SUCC;
}

inline int rknn_destroy(rknn_context ctx) {
    if (!ctx) return RKNN_SUCC;
    auto* st = reinterpret_cast<rknn_mock_state*>(static_cast<uintptr_t>(ctx));
    std::free(st->last_output_fp16);
    std::free(st->last_output);
    std::free(st);
    return RKNN_SUCC;
}

#endif  // CONVNEXT_RKNN_MOCK_API_H
