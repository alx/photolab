# Real-time candidates: measurement summary (org-qfvh.4)

Date 2026-12-04. RTX 4070 Laptop (8188 MiB), CUDA 12.4, onnxruntime-gpu 1.22,
OpenCV 5.1 (CPU-only build: `cv2.cuda.getCudaEnabledDeviceCount() == 0`).

Frame budget for 60 fps is **16.7 ms for everything**. For 30 fps, 33.3 ms.

## Results

| Model | Resolution | Provider | p50 | vs 60 fps | Licence | Verdict |
|---|---|---|---|---|---|---|
| RVM MobileNetV3, stateless | 512x512 | CUDA | **2.86 ms** | fits (17%) | GPL-3.0 | **live candidate** |
| RVM MobileNetV3, recurrent | 512x512 | CUDA | **3.60 ms** | fits (22%) | GPL-3.0 | **live candidate** |
| RVM MobileNetV3, stateless | 256x256 | CUDA | 1.89 ms | fits | GPL-3.0 | live, low-res |
| RVM MobileNetV3, stateless | 512x512 | CPU | 10.20 ms | fits (61%) | GPL-3.0 | CPU viable |
| NAFNet (deblurring, INT8) | 512x512 | CPU (cv2.dnn) | **3931 ms** | 235x too slow | MIT | **post-capture only** |
| Depth Anything V2 Small | 1920x1080 | CUDA | 39.4 ms | 2.4x too slow | Apache-2.0 | **not live at full res** |
| TensorRT | any | - | n/a | - | - | **unavailable**, see tensorrt-status.md |

Not measured: **NVIDIA Maxine**, because it is gated behind an NGC account and
interactive terms acceptance. Recorded as a finding rather than worked around.

## The conclusion

**RVM is the only candidate that is actually real-time**, and it is real-time
by a wide margin — 2.86 ms against a 16.7 ms budget.

**The pipeline's real bottleneck is the depth stage, not the enhancement
models.** Depth at 39 ms is 2.4x over the entire 60 fps budget on its own,
before RVM or anything else runs. So a live path is possible, but only by
running depth at reduced resolution, running it less often than every frame,
or dropping it from the live path entirely.

## NAFNet: two problems, one of them serious

Bought through the `opencv/deblurring_nafnet` ONNX (91 MB, INT8-quantised)
rather than the upstream weights, which are Google-Drive gated and not
scriptable.

1. **It is extremely slow.** 3931 ms at 512x512 on CPU, and `cv2.dnn` offers
   no GPU here. Even at 256x256 it would not approach a frame budget.
2. **It crashes the process at 256x256** — not an exception, a core dump.
   Only 512x512 and up work. A model that segfaults on a valid input shape is
   not something to put behind a camera, whatever its speed.

Running it through onnxruntime directly fails too: the INT8 graph has a
malformed `Pad` node (`Cannot use 'edge' mode to pad dimension with a val`)
and `DequantizeLinear` reports an unsupported type. So the ONNX is only usable
through `cv2.dnn`, which is the path its authors published. That is a shakier
foundation than a model that runs on the standard runtime.

Verdict: **post-capture only**, and even there its crash on a valid shape is a
reason to prefer something else.

## What this changes for the architecture (org-qfvh.7)

Three concrete inputs, each backed by a number rather than a preference:

* **Temporal state is affordable.** Recurrent RVM costs 26% more than
  stateless (3.60 vs 2.86 ms) and 400 KB of state. The assumption that
  per-frame statelessness was the price of real-time is false here, so the
  stage interface should be able to carry state.
* **VRAM is not the constraint.** RVM uses +58 MiB, depth +210 MiB. Both fit
  in 8188 MiB many times over. The budget that matters is latency, not memory.
* **The model-loading preload is load-bearing.** `_preload_packaged_cuda_libs()`
  lives privately in `depth.py`, and any model path that skips it silently
  runs on CPU: RVM measured 10.20 ms instead of 2.86 ms without it. It needs
  to be shared (§org-qfvh.7), not because it is untidy but because forgetting
  it is invisible.

## Not answered here

* **Quality.** A matte is not a portrait enhancement. RVM gives an alpha matte
  and a foreground estimate, which is useful for compositing and for
  background blur, but it does not improve the face. Whether RVM actually helps
  a portrait is org-qfvh.5's and org-qfvh.6's question.
* **The recurrent path under real motion.** Benchmarks above feed zeros as
  state. Whether the recurrence improves stability on a real frame sequence is
  unmeasured, and needs a video fixture.
