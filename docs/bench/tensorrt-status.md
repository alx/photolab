# TensorRT status on this machine (2026-12-04)

Not installed, and the failure mode is dangerous rather than merely absent.

## What is claimed vs what is true

```
ort.get_available_providers()
  -> ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
import tensorrt
  -> ModuleNotFoundError: No module named 'tensorrt'
```

`get_available_providers()` describes what the onnxruntime **build** supports,
not what can load on this machine.

## What actually happens

Requesting the TensorRT provider does not fail loudly. It prints an EP error
to stderr, announces a fallback to CPU, and then builds a CPU session:

```
EP Error ... Please install TensorRT libraries as mentioned in the GPU
requirements page, make sure they're in the PATH or LD_LIBRARY_PATH ...
Falling back to ['CPUExecutionProvider'] and retrying.
built. actual providers: ['CPUExecutionProvider']
```

## Why this matters more than a missing feature

Measured on DepthAnything V2 Small, 512x512, identical input:

| requested | actual provider | p50 | VRAM |
|---|---|---|---|
| TensorRT + CUDA + CPU | **CPU** | **605.9 ms** | +0 MiB |
| CUDA + CPU | CUDA + CPU | 18.5 ms | +210 MiB |

A benchmark that requested TensorRT and reported the latency without checking
the built session would publish **"TensorRT: 606 ms"**, and the conclusion
would be that TensorRT is 33x slower than CUDA. It is 33x faster in reality.
The number would be wrong in the most misleading direction: it would argue
against the thing it claims to measure.

This is the second time this exact trap has cost time in this project. The
first was onnxruntime-gpu 1.23+ being built for CUDA 13 while the machine has
CUDA 12: the provider was advertised, the session was CPU, and nothing said so.

## The rule this establishes

**A GPU number is only a GPU number if `InferenceSession.get_providers()`
says so.** `photolab bench` reads that and flags the mismatch
(`!! PROVIDER FELL BACK`). Any future TensorRT work must show that line before
its numbers are accepted, and a TRT figure obtained through a fallback is
worse than no figure at all.

## Notes for whoever installs it

TensorRT would have to match CUDA 12.4 and the driver (590.48.01), and the
pip wheels (`tensorrt`, `tensorrt-cu12`) must not drag in CUDA 13. Given the
CUDA-12-only constraint in PLAN.md §2, this is a real risk of breaking the
working CUDA path for a speedup that the depth model may not even need.
Recorded rather than attempted.
