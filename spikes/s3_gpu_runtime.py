#!/usr/bin/env python3
"""Spike S3: choose a GPU runtime for DepthAnything V2 (M10/M12 dependency).

Answers, with measurements rather than opinion:

1. Is `onnxruntime-gpu` actually usable here (CUDA provider available)?
2. What does DepthAnything V2 ViT-L cost in VRAM and latency at 1080p?
3. Is the ONNX route viable without a torch install?

The model is already on disk, so no download:
    ~/Documents/models/diffusion/depthanything/depth_anything_v2_vitl_fp16.safetensors

Usage:
    python spikes/s3_gpu_runtime.py --check          # just report providers
    python spikes/s3_gpu_runtime.py --export out.onnx
    python spikes/s3_gpu_runtime.py --bench out.onnx
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

MODEL = Path.home() / "Documents/models/diffusion/depthanything/depth_anything_v2_vitl_fp16.safetensors"
PATCH = 14                      # DINOv2 ViT-L/14 patch size
DEFAULT_SIZE = (518, 518)       # DepthAnything's nominal inference size


def report_providers() -> dict[str, object]:
    try:
        import onnxruntime as ort
    except ImportError:
        return {"available": False, "error": "onnxruntime not installed"}

    providers = ort.get_available_providers()
    info: dict[str, object] = {
        "available": True,
        "version": ort.__version__,
        "providers": providers,
        "cuda": "CUDAExecutionProvider" in providers,
    }
    if info["cuda"]:
        try:
            import onnxruntime.capi._pybind_state as C

            info["cuda_device"] = C.get_available_providers()
        except Exception as exc:  # noqa: BLE001 - diagnostic only
            info["cuda_device"] = f"probe failed: {exc}"
    return info


def inspect_safetensors(path: Path) -> dict[str, object]:
    """Read the header only: no torch needed, and it validates the file."""
    with path.open("rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    keys = [k for k in header if k != "__metadata__"]
    dtypes: dict[str, int] = {}
    for k in keys:
        dt = header[k]["dtype"]
        dtypes[dt] = dtypes.get(dt, 0) + 1
    return {
        "path": str(path),
        "size_mb": round(path.stat().st_size / 1e6, 1),
        "tensors": len(keys),
        "dtypes": dtypes,
        "has_backbone": any(k.startswith("pretrained.") for k in keys),
        "has_head": any(k.startswith("depth_head.") for k in keys),
    }


def export_to_onnx(out: Path) -> int:
    """Export DepthAnything V2 ViT-L to ONNX.

    Skipped unless torch is present: the safetensors file is weights only, so
    building a graph from it needs the model definition, which lives in the
    depth-anything repo. This function reports that honestly instead of
    pretending the conversion happened.
    """
    try:
        import torch  # noqa: F401
    except ImportError:
        print(
            "torch is NOT installed, so the weights cannot be turned into an ONNX\n"
            "graph from this machine yet. Options:\n"
            "  a) pip install torch (CPU build is enough for graph export), then\n"
            "     clone https://github.com/DepthAnything/Depth-Anything-V2 and export\n"
            "  b) find a prebuilt ONNX of depth-anything-v2-vitl\n"
            "  c) accept a torch runtime for M12 instead of ONNX\n"
            "This is the real cost of the ONNX route and is recorded as such.",
            file=sys.stderr,
        )
        return 2

    print("torch present; wiring the export is M12 work, not spike work.")
    return 0


def bench(model_path: Path, height: int, width: int, iters: int) -> dict[str, object]:
    import numpy as np
    import onnxruntime as ort

    providers = ort.get_available_providers()
    provider = ("CUDAExecutionProvider", "CPUExecutionProvider") if (
        "CUDAExecutionProvider" in providers
    ) else ("CPUExecutionProvider",)

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(model_path), so, providers=list(provider))
    load_ms = (time.perf_counter() - t0) * 1000.0

    inp = sess.get_inputs()[0]
    shape = [1, 3, height, width]
    blob = np.random.rand(*shape).astype(np.float32)

    # Warm up, then time.
    for _ in range(2):
        sess.run(None, {inp.name: blob})
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: blob})
        times.append((time.perf_counter() - t0) * 1000.0)

    times.sort()
    return {
        "providers_used": sess.get_providers(),
        "load_ms": round(load_ms, 1),
        "median_ms": round(times[len(times) // 2], 1),
        "min_ms": round(times[0], 1),
        "input": shape,
    }


def vram_used() -> int:
    try:
        import subprocess

        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout.strip().splitlines()[0]
        return int(out)
    except Exception:  # noqa: BLE001 - diagnostics
        return -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report runtime providers")
    ap.add_argument("--inspect", action="store_true", help="read the safetensors header")
    ap.add_argument("--export", type=Path, default=None)
    ap.add_argument("--bench", type=Path, default=None)
    ap.add_argument("--size", default="518x518")
    ap.add_argument("--iters", type=int, default=5)
    args = ap.parse_args()

    rc = 0
    if args.inspect or not any([args.check, args.export, args.bench]):
        print("safetensors:", json.dumps(inspect_safetensors(MODEL), indent=2))

    if args.check:
        print("runtime:", json.dumps(report_providers(), indent=2))

    if args.export:
        rc |= export_to_onnx(args.export)

    if args.bench:
        h, w = (int(v) for v in args.size.lower().split("x"))
        before = vram_used()
        result = bench(args.bench, h, w, args.iters)
        result["vram_before_mb"] = before
        result["vram_after_mb"] = vram_used()
        print("bench:", json.dumps(result, indent=2))

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
