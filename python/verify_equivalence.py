#!/usr/bin/env python3
"""
verify_equivalence.py

Numerical equivalence verifier for the pure-NCHW ConvNeXt graph rewrite:
  1. PyTorch FP32: original vs. rewritten (MaxAbsErr, MAE, Cosine Similarity)
  2. ONNX Runtime CPU FP32: original ONNX vs. rewritten ONNX (optional if onnxruntime installed)
  3. FP16 dynamic-range overflow stress test: demonstrates why pre-scaling by 1/sqrt(C)
     before squaring prevents intermediate variance overflow in FP16 NPU pipelines.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from export_convnext_nchw import build_convnext_pair


def compute_metrics(ref: np.ndarray, test: np.ndarray) -> Dict[str, float]:
    diff = np.abs(ref.astype(np.float64) - test.astype(np.float64))
    a = ref.astype(np.float64).reshape(-1)
    b = test.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    cosine = float(np.dot(a, b) / denom) if denom > 0.0 else 1.0
    return {
        "max_abs_err": float(np.max(diff)),
        "mean_abs_err": float(np.mean(diff)),
        "cosine_sim": cosine,
    }


def fp16_variance_overflow_demo(channels: int = 768, amplitude: float = 150.0) -> Dict[str, object]:
    """Compare FP16 intermediate variance computation with and without 1/sqrt(C) scaling.

    With std=150 across C=768 channels, true variance is ~22,500 (well inside FP16 max 65,504),
    yet individual outlier elements with |d| > ~255.9 overflow d^2 to +Inf without pre-scaling.
    """
    rng = np.random.default_rng(0)
    d = (rng.standard_normal((1, channels, 8, 8)) * amplitude).astype(np.float16)

    with np.errstate(over="ignore"):
        # Naive FP16: square first, then sum/mean -> outlier d^2 overflows FP16 max (65504).
        d_sq_naive = d * d
        naive_overflow_ratio = float(np.mean(np.isinf(d_sq_naive)))
        naive_var = np.sum(d_sq_naive, axis=1, keepdims=True) / np.float16(channels)
        naive_finite = bool(np.all(np.isfinite(naive_var)))

        # Safe FP16: scale by 1/sqrt(C) first, square, then sum -> keeps magnitudes in range.
        inv_sqrt_c = np.float16(1.0 / math.sqrt(channels))
        d_scaled = d * inv_sqrt_c
        d_sq_safe = d_scaled * d_scaled
        safe_var = np.sum(d_sq_safe, axis=1, keepdims=True)
        safe_finite = bool(np.all(np.isfinite(safe_var)))

    ref_var = np.mean(d.astype(np.float32) ** 2, axis=1, keepdims=True)
    rel_err = float(np.max(np.abs(safe_var.astype(np.float32) - ref_var) / (ref_var + 1e-6)))

    return {
        "channels": channels,
        "input_std": amplitude,
        "naive_square_inf_ratio": round(naive_overflow_ratio, 4),
        "naive_var_all_finite": naive_finite,
        "safe_scaled_var_all_finite": safe_finite,
        "safe_scaled_max_rel_err": round(rel_err, 6),
    }


def verify_onnx_pair(orig_onnx: Path, opt_onnx: Path, samples: np.ndarray) -> Dict[str, object]:
    import onnxruntime as ort

    sess_orig = ort.InferenceSession(str(orig_onnx), providers=["CPUExecutionProvider"])
    sess_opt = ort.InferenceSession(str(opt_onnx), providers=["CPUExecutionProvider"])
    in_name_orig = sess_orig.get_inputs()[0].name
    in_name_opt = sess_opt.get_inputs()[0].name

    max_abs = 0.0
    mean_abs_sum = 0.0
    min_cos = 1.0
    for i in range(samples.shape[0]):
        x = samples[i : i + 1]
        y_orig = sess_orig.run(None, {in_name_orig: x})[0]
        y_opt = sess_opt.run(None, {in_name_opt: x})[0]
        m = compute_metrics(y_orig, y_opt)
        max_abs = max(max_abs, m["max_abs_err"])
        mean_abs_sum += m["mean_abs_err"]
        min_cos = min(min_cos, m["cosine_sim"])
    return {
        "num_samples": int(samples.shape[0]),
        "max_abs_err": max_abs,
        "mean_abs_err": mean_abs_sum / samples.shape[0],
        "min_cosine_sim": min_cos,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify numerical equivalence of pure-NCHW ConvNeXt rewrite.")
    parser.add_argument(
        "--arch",
        default="convnext_tiny",
        choices=["convnext_tiny", "convnext_small", "convnext_base"],
    )
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--feature-only", action="store_true")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--orig-onnx", type=Path, default=None, help="Optional path to original ONNX.")
    parser.add_argument("--opt-onnx", type=Path, default=None, help="Optional path to rewritten ONNX.")
    parser.add_argument("--tol", type=float, default=1e-4, help="Max absolute error tolerance.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    orig_mod, opt_mod = build_convnext_pair(
        arch=args.arch,
        pretrained=args.pretrained,
        feature_only=args.feature_only,
        seed=args.seed,
    )

    rng = np.random.default_rng(args.seed)
    samples = rng.standard_normal((args.num_samples, 3, args.input_size, args.input_size)).astype(np.float32)

    max_abs = 0.0
    mean_abs_sum = 0.0
    min_cos = 1.0
    with torch.no_grad():
        for i in range(args.num_samples):
            x_t = torch.from_numpy(samples[i : i + 1])
            y_orig = orig_mod(x_t).numpy()
            y_opt = opt_mod(x_t).numpy()
            m = compute_metrics(y_orig, y_opt)
            max_abs = max(max_abs, m["max_abs_err"])
            mean_abs_sum += m["mean_abs_err"]
            min_cos = min(min_cos, m["cosine_sim"])

    report: Dict[str, object] = {
        "arch": args.arch,
        "feature_only": args.feature_only,
        "input_shape": [1, 3, args.input_size, args.input_size],
        "pytorch_fp32": {
            "num_samples": args.num_samples,
            "max_abs_err": max_abs,
            "mean_abs_err": mean_abs_sum / args.num_samples,
            "min_cosine_sim": min_cos,
            "passed": max_abs <= args.tol and min_cos >= 0.999999,
        },
        "fp16_overflow_simulation": fp16_variance_overflow_demo(),
    }

    if args.orig_onnx is not None and args.opt_onnx is not None:
        onnx_res = verify_onnx_pair(args.orig_onnx, args.opt_onnx, samples)
        onnx_res["passed"] = onnx_res["max_abs_err"] <= args.tol and onnx_res["min_cosine_sim"] >= 0.999999
        report["onnxruntime_fp32"] = onnx_res

    print(json.dumps(report, indent=2))
    if not report["pytorch_fp32"]["passed"]:
        raise SystemExit(1)
    if "onnxruntime_fp32" in report and not report["onnxruntime_fp32"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
