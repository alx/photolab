# RVM as a real-time candidate (measurements, 2026-12-04)

Measured as part of org-qfvh.4. This is the clearest result of the research so
far, and it changes the shape of the architecture question.

## How it was produced

Exported `MattingNetwork("mobilenetv3")` to ONNX at opset 17 with dynamic
spatial axes, from the author's weights (`rvm_mobilenetv3.pth`, 15 MB).
15.0 MB ONNX. Measured with `photolab.bench` on the RTX 4070 Laptop, pynvml
sampling, warmup 5, 30 iterations.

## The numbers

| resolution | provider | p50 | p95 | p99 | VRAM peak |
|---|---|---|---|---|---|
| 512x512 | CUDA | **2.86 ms** | 3.04 ms | 3.13 ms | +58 MiB |
| 512x512 | CPU | 10.20 ms | 10.52 ms | 10.56 ms | +0 MiB |
| 256x256 | CUDA | **1.89 ms** | 2.06 ms | 2.09 ms | +8 MiB |
| 256x256 | CPU | 3.38 ms | 3.59 ms | 3.60 ms | +0 MiB |

## Why this matters

The existing depth stage costs **39 ms** at 1920x1080 on the same GPU. A
60 fps frame budget is 16.7 ms for *everything*. So:

* **RVM fits the budget with room to spare** — 2.86 ms is 17% of a 60 fps
  frame, and its VRAM (+58 MiB) is 3.6x smaller than depth's +210 MiB.
* **Depth does not fit** — it is already 2.3x over the whole 60 fps budget on
  its own, before any other stage runs.

The conclusion the numbers point to is not "the pipeline cannot be real-time".
It is: **the depth stage is the thing that is not real-time, not the
models in general.** A real-time path with RVM is possible; a real-time path
that also runs full-resolution depth is not.

## The recurrent version, measured

RVM's headline feature is temporal recurrence. Exported separately with its
four state tensors threaded as inputs and outputs:

| variant | p50 | p95 | p99 | VRAM peak |
|---|---|---|---|---|
| stateless (no state) | 2.86 ms | 3.04 ms | 3.13 ms | +58 MiB |
| recurrent (4 state tensors) | **3.60 ms** | 6.01 ms | 7.02 ms | +42 MiB |

**Temporal state costs 26% more**, and still leaves 3.6 ms of a 16.7 ms
budget. State is 100,352 floats in four tensors (1x16x64x64, 1x20x32x32,
1x40x16x16, 1x64x8x8) — about 400 KB, small enough to live in memory without
thought.

This changes the recommendation. The stateless path was assumed to be the
only option a per-frame pipeline could take, and its flicker the price of
real-time. At 3.60 ms it is not: the architecture should carry the state,
because carrying it is affordable.

## The caveat that must not be lost

This is the **stateless** path: `forward(src, None, None, None, None, 0.25)`,
no recurrent state (`r1..r4`). RVM's headline feature is temporal
recurrence — it carries state between frames so mattes stop flickering — and
that is exactly what a per-frame stateless call gives up.

The stateless figure above is therefore the **cheapest** RVM, not the quality
RVM. The recurrent version needs four state tensors threaded between frames,
which photolab's stateless stage interface cannot express — that is the
concrete architecture question for org-qfvh.7, and it now has a number
attached: 3.60 ms versus 2.86 ms.

## Licence

**GPL-3.0.** Fine for a source-distributed tool, not for anything linked into
proprietary software. If RVM is chosen, the licence is an architectural
boundary.

## Reproducing

```bash
git clone --depth 1 https://github.com/PeterL1n/RobustVideoMatting
curl -L -o rvm_mobilenetv3.pth \
  https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3.pth
# export: MattingNetwork("mobilenetv3"), load_state_dict, opset 17,
#         output_names ["fgr","pha"], dynamic axes on h/w
```

Needs `torch` and `torchvision` (cu124 wheels) for the export only. The ONNX
file runs without them.

## Trap worth recording

Loading the exported ONNX **without** `_preload_packaged_cuda_libs()` fails
with `libcudnn.so.9: cannot open shared object file` and silently builds a CPU
session — reported as `!! PROVIDER FELL BACK` by the harness, with a p50 of
10 ms instead of 2.86 ms. The cuDNN wheels are in site-packages, which the
dynamic loader does not search.

That helper currently lives inside `depth.py` as a private function. Any new
model path must call it or it will silently run on the CPU. Moving it to a
shared module is architecture work for org-qfvh.7, and this is the evidence
that it is needed rather than tidy-mindedness.
