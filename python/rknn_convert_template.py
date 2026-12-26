#!/usr/bin/env python3
"""
rknn_convert_template.py

Parameterized RKNN Toolkit2 conversion template for pure-NCHW ConvNeXt ONNX models.
Requires Rockchip's official `rknn-toolkit2` installed in an x86_64 Linux environment
(not bundled in this repository).

Note on platform toolchains:
  - This script targets RKNPU2 platforms supported by `rknn-toolkit2`
    (e.g., RK3588, RK3576, RK3568, RK3566).
  - RK3572 uses Rockchip's RKNN3 toolchain; please follow the corresponding
    RKNN3 conversion pipeline rather than this `rknn-toolkit2` template.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List


def parse_float_list(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def convert_model(args: argparse.Namespace) -> None:
    try:
        from rknn.api import RKNN
    except ImportError as exc:
        raise SystemExit(
            "rknn-toolkit2 is not installed. Please install Rockchip's official "
            "rknn-toolkit2 wheel inside an x86_64 Linux host environment."
        ) from exc

    if not args.onnx.is_file():
        raise FileNotFoundError(f"ONNX model not found: {args.onnx}")

    do_quant = args.dtype == "int8"
    if do_quant and (args.dataset is None or not args.dataset.is_file()):
        raise ValueError("INT8 quantization requires --dataset pointing to a calibration list file.")

    config_kwargs: Dict[str, Any] = {
        "target_platform": args.target,
        "optimization_level": args.opt_level,
    }
    if not args.no_norm:
        # Bake ImageNet [0, 1] mean/std scaled to [0, 255] when feeding UINT8 RGB images on-device.
        mean_255 = [m * 255.0 for m in parse_float_list(args.mean)]
        std_255 = [s * 255.0 for s in parse_float_list(args.std)]
        config_kwargs["mean_values"] = [mean_255]
        config_kwargs["std_values"] = [std_255]

    if do_quant:
        config_kwargs["quantized_dtype"] = "w8a8"
    else:
        config_kwargs["float_dtype"] = "float16"

    rknn = RKNN(verbose=args.verbose)
    try:
        norm_mode = "disabled (pre-normalized FLOAT32 input)" if args.no_norm else "baked [0,255] ImageNet norm"
        print(f"[1/4] Configuring RKNN for target={args.target}, dtype={args.dtype}, norm={norm_mode}")
        ret = rknn.config(**config_kwargs)
        if ret != 0:
            raise RuntimeError(f"rknn.config failed with code {ret}")

        print(f"[2/4] Loading ONNX model: {args.onnx}")
        ret = rknn.load_onnx(model=str(args.onnx))
        if ret != 0:
            raise RuntimeError(f"rknn.load_onnx failed with code {ret}")

        print(f"[3/4] Building RKNN graph (do_quantization={do_quant})")
        ret = rknn.build(
            do_quantization=do_quant,
            dataset=str(args.dataset) if do_quant else None,
        )
        if ret != 0:
            raise RuntimeError(f"rknn.build failed with code {ret}")

        args.output.parent.mkdir(parents=True, exist_ok=True)
        print(f"[4/4] Exporting RKNN model: {args.output}")
        ret = rknn.export_rknn(str(args.output))
        if ret != 0:
            raise RuntimeError(f"rknn.export_rknn failed with code {ret}")
        print(f"Done. Exported size: {args.output.stat().st_size / (1024 * 1024):.2f} MiB")
    finally:
        rknn.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert rewritten pure-NCHW ConvNeXt ONNX to RKNN via rknn-toolkit2 (RKNPU2). "
            "Note: RK3572 uses Rockchip RKNN3 toolchain."
        )
    )
    parser.add_argument("--onnx", type=Path, required=True, help="Input ONNX file path.")
    parser.add_argument("--output", type=Path, required=True, help="Output RKNN file path.")
    parser.add_argument(
        "--target",
        default="rk3588",
        choices=["rk3588", "rk3576", "rk3568", "rk3566"],
        help="RKNPU2 target platform for rknn-toolkit2 (RK3572 uses RKNN3 toolchain).",
    )
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "int8"], help="Precision mode.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Calibration image list file (required only when --dtype int8).",
    )
    parser.add_argument(
        "--no-norm",
        action="store_true",
        help=(
            "Omit mean_values/std_values in rknn.config (use when the C++ worker pool "
            "feeds pre-normalized FLOAT32 tensors instead of UINT8 images)."
        ),
    )
    parser.add_argument(
        "--mean",
        default="0.485,0.456,0.406",
        help="Comma-separated RGB normalization mean in [0, 1] (ignored when --no-norm is set).",
    )
    parser.add_argument(
        "--std",
        default="0.229,0.224,0.225",
        help="Comma-separated RGB normalization std in [0, 1] (ignored when --no-norm is set).",
    )
    parser.add_argument("--opt-level", type=int, default=3, choices=[0, 1, 2, 3], help="Graph optimization level.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose RKNN toolkit logs.")
    return parser.parse_args()


if __name__ == "__main__":
    convert_model(parse_args())
