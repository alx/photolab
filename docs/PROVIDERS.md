# Provider verification

`photolab.infer.providers` — one place that decides which onnxruntime
execution provider a session uses, and records what actually happened.

Step 1 of `docs/ARCHITECTURE-PROPOSAL.md`.

## The two failures it exists for

Both are silent. That is the whole problem: neither raises, neither returns an
error code, and in both cases the code produces correct output that is just
much slower than it should be.

### 1. `get_available_providers()` does not answer the question

onnxruntime-gpu advertises `CUDAExecutionProvider` whenever the wheel is a GPU
build, regardless of whether the CUDA libraries it needs can be loaded. It then
builds a CPU session without complaint.

Concretely: loading an ONNX model without the CUDA preload fails to `dlopen
libcudnn.so.9`, and the session comes back CPU-only. RVM measured **10.20 ms
instead of 2.86 ms** that way.

**Only `InferenceSession.get_providers()` tells the truth.**

### 2. TensorRT is advertised and not installed

Requesting `TensorrtExecutionProvider` on this build prints an error to stderr,
then builds a CPU session. Measured: **605.9 ms, reported `[CPU]`**, against
CUDA's 18.5 ms.

A benchmark that trusted its own request would have published "TensorRT is 33×
slower than CUDA" — backwards, and plausible enough to survive review. See
`docs/bench/tensorrt-status.md`.

## The mechanism

```python
session, record = make_session("model.onnx")   # preload happens inside
record.summary()   # requested CUDA/CPU -> CUDA/CPU (onnxruntime 1.22.0, 28 cuda libs preloaded)
record.as_dict()   # for the sidecar
```

`ProviderRecord` is frozen and carries:

| field | meaning |
|---|---|
| `requested` | what was asked for |
| `actual` | what `get_providers()` says was built |
| `fell_back` | a GPU provider was requested and none was built |
| `cuda_libs_preloaded` | how many pip CUDA libraries were made resolvable |
| `onnxruntime_version` | pinned builds matter here (1.23+ is CUDA 13) |

Three rules:

1. **`get_available_providers()` is never consulted for a decision.**
2. **The preload happens inside `make_session`, before the session is built.**
   Not a convention callers must remember. Forgetting it is invisible, so it
   cannot be left to discipline.
3. **The record travels with the result.** It goes into the sidecar, because a
   benchmark number is only a GPU number if the session says so.

## Lenient and strict

`fell_back` produces a warning by default, because an interactive run that
quietly uses the CPU is slow but not wrong.

`strict=True` raises `ProviderFallback`. Benchmarks must use it: a benchmark
that silently measures the CPU is exactly the bug that cost a day in `.4`.

A **deliberate** CPU request is not a fallback — asking for `[CPU]` and getting
`[CPU]` is success. Conflating the two would make `--cpu` runs look broken and
train people to ignore the warning.

## TensorRT stays opt-in

Never included in `default_request()`. It is advertised by
`get_available_providers()` on a build where it is not installed, so any policy
that trusts the advertisement selects a provider that does not exist. If it is
ever requested explicitly, the record must still show `fell_back`.

## What replaced what

`depth.py` used to carry its own `_default_providers()` and a private
`_preload_packaged_cuda_libs()`, with the fallback warning written inline. All
three are gone; `OnnxDepthEstimator` now calls `make_session()` and exposes the
record as `provider_record`.

The preload moved because it was **load-bearing and private**. Every new model
path had to know to call it, and the failure mode for not knowing was a
correct-but-slow run. That is the worst shape for a required step.

Nothing changed behaviourally: depth still runs on CUDA at 1080p, 28 libraries
preloaded, and the full suite passes.

## Tests

`tests/test_providers.py`, 18 tests. Most use a fake session, because the
interesting behaviour is "what does the record say" and a fake can produce a
fallback on demand where a real GPU machine cannot.

The four that matter:

* CUDA requested, CUDA built → not a fallback
* CUDA requested, CPU built → **is** a fallback
* CPU requested, CPU built → not a fallback
* TensorRT requested on this machine → caught as a fallback, re-proven as a
  test so the trap cannot regress silently

Plus end-to-end against the real depth model: a GPU session reports the GPU,
and the session's own `get_providers()` matches the record.
