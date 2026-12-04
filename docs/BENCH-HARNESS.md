# Benchmark harness (issue org-qfvh.1)

The measurement harness every later model benchmark depends on. Built first
because measuring models before standardising the method gives each model a
slightly different measurement, and the comparison becomes worthless.

Run it with:

```bash
photolab bench IMAGE --depth-model PATH/to.onnx [--cpu] [--json out.json]
```

## What it reports, and why each field is there

| Field | Why it exists |
|---|---|
| latency p50/p95/p99 | One run measures warmup and luck. Percentiles are the unit. |
| warmup count | Discarded runs are stated, so a reader knows what was excluded. |
| VRAM delta + idle | Peak *above* idle, both numbers, so another process on the GPU is visible. |
| VRAM method + interval | `nvidia-smi` and `pynvml` disagree, and a long interval misses peaks. Named, not hidden. |
| provider actual | From `InferenceSession.get_providers()`, never `get_available_providers()`. |
| provider fell back | Explicit flag: CPU numbers presented as GPU numbers is the failure mode this guards. |
| model SHA256 | A result can never be attributed to the wrong weights. |
| output checksum | Exact-reproducibility check. See the limit below. |
| repeat delta | Whether the model is deterministic at all. |

## Three findings from building it

### 1. The CUDA depth model is not deterministic

Two identical calls on the same input differ by a mean of **1.1e-3**
(max 3.7e-3). Meanwhile the CUDA and CPU sessions differ by a mean of
**2.7e-3** (max 8.3e-3).

These are the same order of magnitude. **No checksum threshold can separate
"the provider changed" from "the same model ran twice."** So the checksum is
kept only as an exact-reproducibility check, the provider is read from the
session instead of inferred from output, and `bench` measures a repeat delta
so a model's determinism is a reported fact rather than an assumption.

This also means earlier statements in this project that used a checksum as
proof of an identical run were over-claiming. The harness now refuses to.

### 2. `pynvml` was 800x slower than it needed to be

`nvmlInit` + `nvmlShutdown` around every sample costs **~12 ms**, which is as
slow as shelling out to `nvidia-smi` (**~19 ms**), making a "10 ms sampling
interval" a fiction. Holding the handle costs **0.015 ms** per query.

The harness caches the handle and records the *achieved* interval, not the
requested one, because claiming a 10 ms interval while each read costs 19 ms
is the kind of number that reads as precision and is not.

Measured cost per read on this machine: `pynvml` 0.015 ms, `nvidia-smi`
18.8 ms.

### 3. A byte-only checksum cannot see a reshape

`checksum_output` hashes shape and dtype along with the data. Hashing bytes
alone made a 2x3 and a 3x2 array of zeros identical, so a model that changed
its output layout between runs would have looked unchanged.

## Reference measurements (RTX 4070 Laptop, 8188 MiB, CUDA 12.4)

Depth Anything V2 Small fp16, `pynvml` sampling, warmup 3-5.

| input | provider | p50 | p95 | VRAM peak | deterministic |
|---|---|---|---|---|---|
| 256x256 crop | CUDA | 19.3 ms | 19.9 ms | +210 MiB | no (mean 7.8e-4) |
| 256x256 crop | CPU | 686-858 ms | - | +0 MiB | yes |
| 1920x1080 full | CUDA | 39.4 ms | 40.3 ms | +210 MiB | no (mean 4.7e-4) |
| 1920x1080 full | CPU | 674 ms | - | +0 MiB | yes |
| 1920x1080 full | TensorRT requested | **605.9 ms** | - | +0 MiB | - |

The TensorRT row is CPU timing. See [tensorrt-status.md](bench/tensorrt-status.md):
the provider is advertised, fails to load, and onnxruntime silently builds a
CPU session. Reported without checking, it would read as "TensorRT is 33x
slower than CUDA" when the truth is the opposite.

Two things worth carrying forward:

* **CUDA vs CPU is ~35-44x** on this model, consistent with the 21x observed
  earlier on a different frame. The GPU path is real.
* **Full-frame cost is about double the crop cost**, so depth alone is ~40 ms
  at 1080p. Against a 16.7 ms budget for 60 fps, depth is already over it.
  That is a hard constraint for the real-time candidates in org-qfvh.4.

The CPU runs report **+0 MiB VRAM**, which is correct rather than a sampling
failure: ONNX CPU inference uses system RAM. A sampler that reported VRAM
growth for a CPU run would be broken.

## What this harness deliberately does not do

* **No accuracy metric.** It measures cost and honesty, not quality. Identity
  preservation is org-qfvh.3.
* **No multi-model VRAM accounting.** Peak VRAM is measured per model in a
  fresh process. Models held for the process lifetime sum, which is the
  architecture question in org-qfvh.7.
* **No TensorRT path.** Not installed, though ORT advertises
  `TensorrtExecutionProvider`. See org-qfvh.4; a TRT number obtained via
  fallback would be worse than no number.

### 4. A lazy `import torch` reported a p99 of 761 ms

Installing torch for ONNX export exposed a harness bug that had been sitting
there: `_sync_if_cuda()` imported torch inside the timed loop, and that import
costs ~1.1 s on first use. It landed among the samples and reported **p99
761 ms for a model whose worst real iteration was 43 ms**.

Two fixes: torch is now imported once at first use rather than per call, and
the sync decision is resolved *before* the clock starts, because ONNX Runtime
runs synchronously and needs no synchronise at all. p99 went from 761 ms to
42 ms.

This is the kind of number that would have been believed. It argued against a
model that was performing perfectly.

## Test coverage

24 tests in `tests/test_bench.py`, attacking the three lies the harness
exists to prevent rather than checking plumbing: warmup leaking into the
result, a CPU fallback being reported as GPU, a checksum implying a
determinism the model does not have, and a reshape hiding inside identical
bytes.
