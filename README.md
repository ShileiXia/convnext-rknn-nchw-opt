# convnext-rknn-nchw-opt

[![CI](https://github.com/ShileiXia/convnext-rknn-nchw-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/ShileiXia/convnext-rknn-nchw-opt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ShileiXia/convnext-rknn-nchw-opt?color=1E50A2)](https://github.com/ShileiXia/convnext-rknn-nchw-opt/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F766E.svg)](LICENSE)
![C++17](https://img.shields.io/badge/C%2B%2B-17-475569.svg)

**Zero-retraining pure-NCHW graph rewrite for `ConvNeXt` on Rockchip RKNN NPUs (RK3588 / RK3572) + zero-dependency C++17 multi-core worker pool.**

[English](README.md) | [简体中文](README_ZH.md)

> **Companion Repository (Dual-Ecosystem Study)**: [`convnext-trt-cuda-opt`](https://github.com/ShileiXia/convnext-trt-cuda-opt) tests the identical pure-NCHW rewrite on **NVIDIA RTX 5060 (Blackwell `sm_120`, TensorRT 10.9)** and demonstrates the **opposite compiler fusion outcome**, alongside a single-launch fused CUDA preprocessing kernel, CUDA Graph, symmetric Explicit INT8 Q/DQ, and Nsight Systems profiling.

![Architecture Overview](docs/graph_rewrite_arch.svg)

---

## Why This Repository?

Deploying standard `torchvision` `ConvNeXt` backbones to Rockchip RKNN NPUs (e.g., **RK3588** with RKNPU2 and **RK3572** with RKNN3) exposes two severe engineering bottlenecks:

1. **Operator-Level Bottleneck (`exLayerNorm` & Layout Thrashing)**  
   Standard `CNBlock` modules permute tensors between `NCHW` and `NHWC`, apply `LayerNorm2d` (lowering to `exLayerNorm` with dynamic spatial flattening/broadcasting), execute pointwise `Linear` layers, and multiply by an extra `LayerScale` vector. On RK3588 FP16, this produces severe latency regression and numerical anomalies.
2. **Multi-Core Scheduling Bottleneck (Cross-Core Synchronization Overhead)**  
   Binding a single shared `rknn_context` across all three cores (`NPU_CORE_0_1_2`) introduces serialized inter-core synchronization barriers. For small/medium ConvNeXt graphs, a single shared multi-core context is often *slower* than a single core (`105.27 ms` vs. `53.74 ms` per forward pass in our RK3588 backbone profiling).

This repository provides a clean, standalone, production-oriented solution:

- **Pure-NCHW Exact Graph Rewrite (`python/`)**: Rewrites `LayerNorm2d` into **4 static `1×1 Conv2d` nodes + `1/√C` overflow-safe scaling**, converts pointwise `Linear` to `1×1 Conv2d`, eliminates all `Transpose` nodes, and absorbs `LayerScale` into convolution weights/bias — **zero retraining required**.
- **Zero-Dependency C++17 Multi-Core Worker Pool (`cpp/`)**: RAII-managed pool creating **independent `rknn_context` instances bound to `CORE_0 / CORE_1 / CORE_2`**, paired with a thread-safe task queue, IEEE 754 FP16/FP32 bitwise codec, and embedded Linux thermal/memory (`VmHWM`) telemetry.
- **Board-Free Host Verification**: Ships with a lightweight `rknn_mock_api.h` backend so you can compile C++17 tests and validate concurrency/parity on any x86_64 host without proprietary SDK binaries.

---

## Mathematical Equivalence: `NpuConvLayerNorm2d`

Given an input tensor $x \in \mathbb{R}^{N \times C \times H \times W}$ and learned parameters $\gamma, \beta \in \mathbb{R}^{C}$:

$$\mu_1 = \text{Conv}_{1\times 1}^{(C \to 1)}\!\left(x;\, W=\tfrac{1}{C}\right), \qquad \mu_c = \text{Conv}_{1\times 1}^{(1 \to C)}\!\left(\mu_1;\, W=1\right), \qquad d = x - \mu_c$$

To prevent intermediate **FP16 squaring overflow** ($d^2 > 65{,}504$), we pre-scale by $1/\sqrt{C}$ before squaring and summing via a static `1×1` convolution:

$$d_s = \frac{d}{\sqrt{C}}, \qquad v_1 = \text{Conv}_{1\times 1}^{(C \to 1)}\!\left(d_s \odot d_s;\, W=1\right) = \frac{1}{C}\sum_{i=1}^{C} d_i^2 = \sigma^2$$

$$\text{scale}_c = \text{Conv}_{1\times 1}^{(1 \to C)}\!\left(\frac{1}{\sqrt{v_1 + \varepsilon}};\, W=\gamma\right), \qquad y = d \odot \text{scale}_c + \beta$$

Additionally, per-channel `LayerScale` ($\gamma_{\text{ls}}$) is absorbed offline into the preceding `1×1 Conv2d` (`PW2`):

$$W' = W \cdot \gamma_{\text{ls}}, \qquad b' = b \cdot \gamma_{\text{ls}}$$

---

## Benchmark Highlights (Generic ConvNeXt-Tiny Backbone)

### 1. ONNX Operator Cleanup & Numerical Parity (`torchvision` Standard Model)

Measured directly by `python/export_convnext_nchw.py` and `python/verify_equivalence.py` (FP32 CPU, random-init weights, Opset 13):

| Model Configuration | `Transpose` Ops | `ReduceMean` Ops | `MatMul` Ops | `Conv` Ops | PyTorch MaxAbsErr | ONNX Runtime MaxAbsErr | Min Cosine Sim |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `convnext_tiny` Feature-Only (`192×192`) | `44 → 0` | `44 → 0` | `36 → 0` | `22 → 146` | `6.91×10⁻⁶` | `2.62×10⁻⁶` | `0.999999999999` |
| `convnext_tiny` Full Classifier (`224×224`) | `46 → 0` | `46 → 0` | `36 → 0` | `22 → 150` | `2.53×10⁻⁶` | `1.79×10⁻⁶` | `0.999999999999` |

**FP16 Variance Overflow Stress Test** (`C=768`, `std=150`, true variance $\approx 22{,}500 < 65{,}504$):
- Naive `sum(d^2) / C` in FP16: **`8.68%`** of squared elements overflow to `+Inf` (`all_finite = false`).
- Safe `sum((d / sqrt(C))^2)` in FP16: **`0`** overflows (`all_finite = true`, max relative error `1.58%`).

### 2. Reference Rockchip Hardware Profiling (`192×192` Pure Backbone Input, FP16)

![Hardware Latency & 180s Thermal Stability](docs/benchmark_results.svg)

Measured with `192×192` pure backbone input. Note that **RK3588** uses **RKNPU2 (`rknn-toolkit2`)**, whereas **RK3572** uses the separate **RKNN3 toolchain**.

| Platform & Toolchain | Configuration | Single-Pass Latency | Model Size | FP16 Cosine Fidelity |
| :--- | :--- | :---: | :---: | :---: |
| **RK3588** (RKNPU2 / `rknn-toolkit2`) | Original ConvNeXt-Tiny (`exLayerNorm`, `CORE_0`) | `382.94 ms` | `90.75 MiB` | Output anomaly |
| **RK3588** (RKNPU2 / `rknn-toolkit2`) | Original ConvNeXt-Tiny (`exLayerNorm`, `CORE_0_1_2`) | `461.50 ms` | `90.75 MiB` | Output anomaly |
| **RK3588** (ARM Cortex-A76/A55 CPU) | Pure-NCHW ConvNeXt-Tiny (`FP32` reference) | `213.65 ms` | — | Reference |
| **RK3588** (RKNPU2 / `rknn-toolkit2`) | Rewritten Pure-NCHW (`NPU_CORE_0_1_2` shared) | `105.27 ms` (cross-core contention) | `56.00 MiB` | `> 0.995` |
| **RK3588** (RKNPU2 / `rknn-toolkit2`) | **Rewritten Pure-NCHW FP16 (`NPU_CORE_0`)** | **`53.74 ms` (7.13× faster)** | **`56.00 MiB`** | **`> 0.995`** |
| **RK3588** (RKNPU2 / `rknn-toolkit2`) | **Rewritten Pure-NCHW INT8 (`NPU_CORE_0`)** | **`50.34 ms` (7.61× faster)** | **`29.53 MiB`** | Quantized |
| **RK3572** (RKNN3 toolchain) | Rewritten Pure-NCHW FP16 (default single instance) | `77.23 ms` (amortized) | `53.52 MiB` | **`0.9999`** |

Under a 180-second sustained multi-core worker pool soak test on RK3588 (`3×single-core contexts`), the NPU remained locked at `1 GHz` with zero thermal throttling (`49.92 → 50.85 °C`, `+0.93 °C` rise).

> **Memory-sharing tip (RKNPU2):** On tighter-memory embedded targets, you can reduce weight memory footprint across worker contexts by creating one base handle with `rknn_init` and cloning per-core handles with `rknn_dup_context`. This repository demonstrates independent `rknn_init` contexts by default so the pool stays 1:1 compatible with the minimal host-side Mock API.

---

## Repository Structure

```text
convnext-rknn-nchw-opt/
├── .github/workflows/
│   └── ci.yml                        # GitHub Actions CI (C++17 mock tests + Python parity)
├── docs/
│   ├── graph_rewrite_arch.svg        # Vector architecture diagram (rewrite + scheduling)
│   ├── benchmark_results.svg         # English vector latency & 180s thermal chart
│   └── benchmark_results_zh.png      # Chinese high-DPI latency & 180s thermal chart
├── python/
│   ├── export_convnext_nchw.py       # Torchvision ConvNeXt -> pure-NCHW ONNX exporter
│   ├── verify_equivalence.py         # PyTorch/ORT numerical parity & FP16 overflow verifier
│   └── rknn_convert_template.py      # Parameterized RKNN Toolkit2 conversion template
├── cpp/
│   ├── CMakeLists.txt                # Modern CMake (Mock & real RKNN SDK modes)
│   ├── cmake/toolchain-aarch64.cmake # aarch64-linux-gnu cross-compilation toolchain
│   ├── include/
│   │   ├── rknn_mock_api.h           # Lightweight RKNN C API mock for host testing
│   │   ├── rknn_worker_pool.hpp      # Zero-dependency C++17 NPU worker pool (RAII)
│   │   ├── fp16_codec.hpp            # IEEE 754 FP16 <-> FP32 bitwise codec
│   │   └── sys_monitor.hpp           # Linux thermal_zone, VmRSS/VmHWM & devfreq reader
│   ├── src/
│   │   ├── rknn_worker_pool.cpp
│   │   ├── sys_monitor.cpp
│   │   └── benchmark_main.cpp        # Latency (p50/p95/p99), throughput & soak CLI
│   └── tests/
│       └── test_worker_pool.cpp      # Standalone C++17 unit tests
└── scripts/
    └── run_mock_test.sh              # One-click host build & verification script
```

---

## Quick Start

### 1. Export & Verify Pure-NCHW ConvNeXt ONNX (Python)

Requires PyTorch, `torchvision`, `numpy` (and optionally `onnx`, `onnxruntime` for full graph checks).

```bash
# Export standard ConvNeXt-Tiny (both original and pure-NCHW graphs)
python python/export_convnext_nchw.py \
  --arch convnext_tiny \
  --input-size 224 \
  --export-original \
  --output-dir exports

# Verify numerical equivalence and FP16 scaling safety
python python/verify_equivalence.py \
  --arch convnext_tiny \
  --input-size 224 \
  --num-samples 4 \
  --orig-onnx exports/convnext_tiny_cls_b1_224_orig.onnx \
  --opt-onnx exports/convnext_tiny_cls_b1_224_nchw.onnx
```

### 2. Convert to RKNN (x86_64 Linux with Official `rknn-toolkit2`)

```bash
python python/rknn_convert_template.py \
  --onnx exports/convnext_tiny_cls_b1_224_nchw.onnx \
  --output exports/convnext_tiny_rk3588_fp16.rknn \
  --target rk3588 \
  --dtype fp16
```

> **Input-scale & toolchain notes:** By default, the script bakes `[0, 255]` ImageNet `mean_values`/`std_values` for on-device `UINT8` images. Pass `--no-norm` when the C++ worker pool feeds pre-normalized `FLOAT32` tensors directly (avoids double normalization). This template targets **RKNPU2 (`rknn-toolkit2`)**; for **RK3572**, use Rockchip's **RKNN3 toolchain**.

### 3. Build & Run C++17 Worker Pool (Host Mock Mode)

```bash
bash scripts/run_mock_test.sh
```

### 4. Cross-Compile for RK3588 / aarch64 Linux (Real RKNN SDK)

Point `RKNN_SDK_DIR` to your locally installed official Rockchip `librknn_api` package:

```bash
cmake -S cpp -B cpp/build_arm64 \
  -DCMAKE_TOOLCHAIN_FILE=cpp/cmake/toolchain-aarch64.cmake \
  -DUSE_RKNN_MOCK=OFF \
  -DRKNN_SDK_DIR=/path/to/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api
cmake --build cpp/build_arm64 -j$(nproc)
```

Run a 180-second sustained benchmark on the board:

```bash
./cpp/build_arm64/rknn_pool_bench \
  --model convnext_tiny_rk3588_fp16.rknn \
  --mode pool \
  --workers 3 \
  --batch-tasks 4 \
  --duration-sec 180
```

---

## Notes & Scope

- This repository does **not** bundle any proprietary SDK binaries (`.so`), pretrained weights, or calibration datasets.
- All Python examples use standard `torchvision` architectures directly.
- Hardware latency numbers reflect pure backbone forward-pass profiling; exact latency may vary by RKNN Toolkit2 / driver version, ambient cooling, and input resolution.

## License

Released under the [MIT License](LICENSE).
