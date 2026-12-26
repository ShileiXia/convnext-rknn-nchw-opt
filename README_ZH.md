# convnext-rknn-nchw-opt

[![CI](https://github.com/ShileiXia/convnext-rknn-nchw-opt/actions/workflows/ci.yml/badge.svg)](https://github.com/ShileiXia/convnext-rknn-nchw-opt/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/ShileiXia/convnext-rknn-nchw-opt?color=1E50A2)](https://github.com/ShileiXia/convnext-rknn-nchw-opt/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-0F766E.svg)](LICENSE)
![C++17](https://img.shields.io/badge/C%2B%2B-17-475569.svg)

**面向瑞芯微 RKNN NPU（RK3588 / RK3572）的 ConvNeXt 零重训纯 NCHW 图重构方案与零依赖 C++17 多核推理池。**

[English](README.md) | [简体中文](README_ZH.md)

> **双生态姊妹仓联动**：[`convnext-trt-cuda-opt`](https://github.com/ShileiXia/convnext-trt-cuda-opt) 在 **NVIDIA RTX 5060（Blackwell `sm_120`，TensorRT 10.9）** 上验证了相反的编译器融合结论，并配套手写单核融合 CUDA 预处理、CUDA Graph、对称 Explicit INT8 Q/DQ 与 Nsight Systems 逐核剖析。

![架构对比总览](docs/graph_rewrite_arch.svg)

---

## 项目背景与解决的核心痛点

将标准 `torchvision` `ConvNeXt` 骨干网络部署到瑞芯微 RKNN 平台（例如 **RK3588** / RKNPU2 与 **RK3572** / RKNN3）时，存在两个典型的底层性能瓶颈：

1. **算子级瓶颈（`exLayerNorm` 空间展平与布局反复翻转）**  
   标准 `CNBlock` 在块内反复执行 `NCHW ↔ NHWC` 转置（`Transpose`），`LayerNorm2d` 在 RKNN 编译阶段易触发 `exLayerNorm` 空间展平与动态广播瓶颈，叠加逐点 `Linear` 与独立 `LayerScale` 乘法节点，在 RK3588 FP16 模式下不仅耗时严重劣化，还会引发数值输出异常。
2. **多核调度瓶颈（共享单上下文的跨核同步开销）**  
   在三核 NPU 上将单个 `rknn_context` 绑定至 `NPU_CORE_0_1_2` 时，层间跨核同步屏障会显著拖慢中小尺寸 ConvNeXt 图。在 RK3588 实测中，共享三核单次前向耗时反而高达 `105.27 ms`，远慢于绑定单核 `NPU_CORE_0` 的 `53.74 ms`。

本仓库提供一套干净、独立、可直接复用的工程解决方案：

- **零重训纯 NCHW 算子等价重构（`python/`）**：用 **4 个静态 `1×1 Conv2d` + `1/√C` 预缩放**完全等价替换 `LayerNorm2d`，将逐点 `Linear` 转为 `1×1 Conv2d`，彻底消除所有 `Transpose` 节点，并将 `LayerScale` 离线吸收进输出卷积权重与偏置。
- **零依赖纯 C++17 多核推理池（`cpp/`）**：基于 RAII 管理 **3×独立单核 `rknn_context`（分别绑定 `CORE_0 / CORE_1 / CORE_2`）**，配套线程安全任务队列、IEEE 754 FP16/FP32 位级编解码器以及嵌入式 Linux 结温/峰值内存（`VmHWM`）/频率监控器。
- **无板卡主机端验证**：内置轻量 `rknn_mock_api.h` Mock 接口，无需私有 SDK 或物理开发板即可在主机端完成 C++17 编译、并发调度单元测试与基准演练。

---

## 数学等价性：`NpuConvLayerNorm2d`

对于输入张量 $x \in \mathbb{R}^{N \times C \times H \times W}$ 及仿射参数 $\gamma, \beta \in \mathbb{R}^{C}$：

$$\mu_1 = \text{Conv}_{1\times 1}^{(C \to 1)}\!\left(x;\, W=\tfrac{1}{C}\right), \qquad \mu_c = \text{Conv}_{1\times 1}^{(1 \to C)}\!\left(\mu_1;\, W=1\right), \qquad d = x - \mu_c$$

为防止 **FP16 中间平方项溢出**（$d^2 > 65{,}504$），在平方求和前引入 $1/\sqrt{C}$ 预缩放：

$$d_s = \frac{d}{\sqrt{C}}, \qquad v_1 = \text{Conv}_{1\times 1}^{(C \to 1)}\!\left(d_s \odot d_s;\, W=1\right) = \frac{1}{C}\sum_{i=1}^{C} d_i^2 = \sigma^2$$

$$\text{scale}_c = \text{Conv}_{1\times 1}^{(1 \to C)}\!\left(\frac{1}{\sqrt{v_1 + \varepsilon}};\, W=\gamma\right), \qquad y = d \odot \text{scale}_c + \beta$$

此外，每个残差块的逐通道 `LayerScale`（$\gamma_{\text{ls}}$）被离线融合至 `PW2` 卷积权重与偏置中：$W' = W \cdot \gamma_{\text{ls}}, \; b' = b \cdot \gamma_{\text{ls}}$。

---

## 实测结果（通用 ConvNeXt-Tiny 骨干）

### 1. ONNX 算子消除与数值等价验证（基于标准 `torchvision` 模型）

以下数据由 `python/export_convnext_nchw.py` 与 `python/verify_equivalence.py` 直接实测得到（FP32 CPU，Opset 13，随机初始化权重）：

| 模型配置 | `Transpose` 数量 | `ReduceMean` 数量 | `MatMul` 数量 | `Conv` 数量 | PyTorch 最大绝对误差 | ONNX Runtime 最大绝对误差 | 最低余弦相似度 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `convnext_tiny` 纯特征图（`192×192`） | `44 → 0` | `44 → 0` | `36 → 0` | `22 → 146` | `6.91×10⁻⁶` | `2.62×10⁻⁶` | `0.999999999999` |
| `convnext_tiny` 完整分类（`224×224`） | `46 → 0` | `46 → 0` | `36 → 0` | `22 → 150` | `2.53×10⁻⁶` | `1.79×10⁻⁶` | `0.999999999999` |

**FP16 方差中间值防溢出对比模拟**（`C=768`，`std=150`，真实方差约 $22{,}500 < 65{,}504$）：
- 朴素写法 `sum(d^2) / C`（FP16）：约 **`8.68%`** 的平方项溢出为 `+Inf`，导致方差输出含非有限值。
- 预缩放写法 `sum((d / sqrt(C))^2)`（FP16）：**`0` 溢出**（全部有限），最大相对误差仅 `1.58%`。

### 2. 瑞芯微硬件实测参考（`192×192` 纯骨干输入，FP16）

![硬件延迟对比与 180 秒连续压测温升频率曲线](docs/benchmark_results_zh.png)

以下硬件实测统一基于 **`192×192` 纯骨干输入**。注意工具链差异：**RK3588** 使用 **RKNPU2（`rknn-toolkit2`）**，而 **RK3572** 使用独立的 **RKNN3 工具链**。

| 硬件平台与工具链 | 配置方案 | 单次耗时 | 模型体积 | FP16 特征余弦保真度 |
| :--- | :--- | :---: | :---: | :---: |
| **RK3588**（RKNPU2 / `rknn-toolkit2`） | 原版 ConvNeXt-Tiny（含 `exLayerNorm`，`CORE_0`） | `382.94 ms` | `90.75 MiB` | 存在硬件输出异常 |
| **RK3588**（RKNPU2 / `rknn-toolkit2`） | 原版 ConvNeXt-Tiny（含 `exLayerNorm`，`CORE_0_1_2`） | `461.50 ms` | `90.75 MiB` | 存在硬件输出异常 |
| **RK3588**（ARM CPU） | 纯 NCHW ConvNeXt-Tiny（`FP32` 参考基准） | `213.65 ms` | — | 参考基准 |
| **RK3588**（RKNPU2 / `rknn-toolkit2`） | 重构纯 NCHW（`NPU_CORE_0_1_2` 共享） | `105.27 ms`（跨核同步开销） | `56.00 MiB` | `> 0.995` |
| **RK3588**（RKNPU2 / `rknn-toolkit2`） | **重构纯 NCHW FP16（`NPU_CORE_0`）** | **`53.74 ms`（提速 7.13×）** | **`56.00 MiB`** | **`> 0.995`** |
| **RK3588**（RKNPU2 / `rknn-toolkit2`） | **重构纯 NCHW INT8（`NPU_CORE_0`）** | **`50.34 ms`（提速 7.61×）** | **`29.53 MiB`** | 量化模式 |
| **RK3572**（RKNN3 工具链） | 重构纯 NCHW FP16（默认单实例） | `77.23 ms`（摊销） | `53.52 MiB` | **`0.9999`** |

在 RK3588 上以 **3×单核实例并发池** 持续满载运行 180 秒，NPU 全程锁定 `1 GHz` 零降频，结温仅由 `49.92 °C` 微升至 `50.85 °C`（`+0.93 °C`）。

> **内存共享工程提示（RKNPU2）：** 在内存更紧张的嵌入式平台上，可在 RKNPU2 下通过一次 `rknn_init` 配合 `rknn_dup_context` 派生多核上下文以共享权重内存。本仓库默认演示独立 `rknn_init` 调用，以便与轻量级主机端 Mock 接口保持完全一致。

---

## 目录结构

```text
convnext-rknn-nchw-opt/
├── .github/workflows/
│   └── ci.yml                        # GitHub Actions 自动验证（C++17 Mock 单测 + Python 等价校验）
├── docs/
│   ├── graph_rewrite_arch.svg        # 纯矢量架构对比图（图重构 + 多核并发池）
│   ├── benchmark_results.svg         # 英文纯矢量耗时与 180 秒温升曲线图
│   └── benchmark_results_zh.png      # 中文高清耗时与 180 秒温升曲线图
├── python/
│   ├── export_convnext_nchw.py       # 标准 ConvNeXt -> 纯 NCHW ONNX 导出脚本
│   ├── verify_equivalence.py         # PyTorch / ORT 数值等价与 FP16 防溢出验证
│   └── rknn_convert_template.py      # 参数化 RKNN Toolkit2 转换模板
├── cpp/
│   ├── CMakeLists.txt                # 现代 CMake（支持 Mock 单测与真实 SDK 链接）
│   ├── cmake/toolchain-aarch64.cmake # aarch64-linux-gnu 交叉编译工具链模板
│   ├── include/
│   │   ├── rknn_mock_api.h           # 无板卡轻量 RKNN C API Mock 接口
│   │   ├── rknn_worker_pool.hpp      # 零依赖 C++17 多核并发推理池（RAII）
│   │   ├── fp16_codec.hpp            # IEEE 754 FP16 <-> FP32 位级编解码工具
│   │   └── sys_monitor.hpp           # Linux 结温、VmRSS/VmHWM 与频率采样器
│   ├── src/
│   │   ├── rknn_worker_pool.cpp
│   │   ├── sys_monitor.cpp
│   │   └── benchmark_main.cpp        # 延迟分位（p50/p95/p99）、吞吐与温升压测入口
│   └── tests/
│       └── test_worker_pool.cpp      # 独立 C++17 单元测试
└── scripts/
    └── run_mock_test.sh              # 一键主机端 Mock 编译与单测脚本
```

---

## 快速上手

### 1. 导出与校验纯 NCHW ONNX（Python）

```bash
python python/export_convnext_nchw.py \
  --arch convnext_tiny \
  --input-size 224 \
  --export-original \
  --output-dir exports

python python/verify_equivalence.py \
  --arch convnext_tiny \
  --input-size 224 \
  --num-samples 4 \
  --orig-onnx exports/convnext_tiny_cls_b1_224_orig.onnx \
  --opt-onnx exports/convnext_tiny_cls_b1_224_nchw.onnx
```

### 2. 转换为 RKNN 模型（x86_64 Linux + 官方 `rknn-toolkit2`）

```bash
python python/rknn_convert_template.py \
  --onnx exports/convnext_tiny_cls_b1_224_nchw.onnx \
  --output exports/convnext_tiny_rk3588_fp16.rknn \
  --target rk3588 \
  --dtype fp16
```

> **输入尺度与工具链说明：** 默认模式会在 `rknn.config` 中烘焙 `[0, 255]` 尺度的 ImageNet `mean_values`/`std_values`（适用于端侧直接喂 `UINT8` 图像）；若 C++ 推理池直接喂已完成归一化的 `FLOAT32` 张量，请附加 **`--no-norm`** 避免重复归一化。此外，本模板仅针对 **RKNPU2（`rknn-toolkit2`）**；**RK3572** 请使用瑞芯微 **RKNN3 工具链** 转换。

### 3. 主机端 Mock 模式一键编译与单测

```bash
bash scripts/run_mock_test.sh
```

### 4. RK3588 / aarch64 Linux 交叉编译（链接官方 SDK）

```bash
cmake -S cpp -B cpp/build_arm64 \
  -DCMAKE_TOOLCHAIN_FILE=cpp/cmake/toolchain-aarch64.cmake \
  -DUSE_RKNN_MOCK=OFF \
  -DRKNN_SDK_DIR=/path/to/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api
cmake --build cpp/build_arm64 -j$(nproc)
```

板端执行 180 秒压力测试：

```bash
./cpp/build_arm64/rknn_pool_bench \
  --model convnext_tiny_rk3588_fp16.rknn \
  --mode pool \
  --workers 3 \
  --batch-tasks 4 \
  --duration-sec 180
```

---

## 说明与边界

- 本仓库**不包含**任何第三方闭源 `.so` 动态库、模型权重或校准数据集。
- 全部 Python 脚本均直接基于公开标准 `torchvision` 架构运行。
- 文中硬件参考数据仅反映纯骨干前向计算性能；实际耗时受 RKNN Toolkit2 / 驱动版本、散热条件及输入分辨率影响。

## 开源协议

基于 [MIT License](LICENSE) 发布。
