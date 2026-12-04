# Spike S3: GPU depth runtime for the bokeh stage

Question: what is the cheapest reliable way to get a monocular depth map at
1080p on the RTX 4070 Laptop, so the `bokeh` stage has real geometry instead
of `SyntheticDepthEstimator`?

Script: [`spikes/s3_gpu_runtime.py`](../spikes/s3_gpu_runtime.py).
Reproduce with:

```bash
.venv/bin/python spikes/s3_gpu_runtime.py            # inspect the safetensors header
.venv/bin/python spikes/s3_gpu_runtime.py --check    # report ONNX providers
```

## Findings (measured 2026-12)

| Question | Answer |
|---|---|
| Is onnxruntime-gpu usable here? | **Yes, on the 1.22.x line.** 1.32.0 advertises CUDA but is built for CUDA 13 and silently falls back to CPU. See Resolution. |
| Is the model on disk? | **Yes.** ViT-L safetensors, 670.7 MB, 407 F16 tensors — but weights only. A prebuilt ViT-S ONNX (47 MB) is now also on disk and is what the stage actually uses. |
| Is torch installed? | **No.** `import torch` → `ModuleNotFoundError`. Not needed, because no export is done. |
| Can we export ONNX? | **Moot.** The Hub publishes `onnx-community/depth-anything-v2-small`, so the export cost never had to be paid. |
| So which runtime? | onnxruntime-gpu 1.22 + pip CUDA 12 libs, on CUDA. Verified end to end. |

The key correction to the earlier plan: `pyproject.toml` listed the GPU extra as
`torch`, which implied torch was the path. Torch is the *cheaper* route only if
we accept a torch runtime; the ONNX route is cheaper at inference time but pays
a one-off export cost. Neither is free, and the spike's job was to find that out
before M12 committed to one.

## Resolution: a CUDA 12 build, verified end to end

The spike left ONNX export as an open cost. It was sidestepped entirely: a
prebuilt DepthAnything V2 ViT-S ONNX is published on the Hub, so no torch and no
export step is needed.

```
onnx-community/depth-anything-v2-small  ->  onnx/model_fp16.onnx  (47 MB)
~/Documents/models/diffusion/depthanything/onnx/depth_anything_v2_small_fp16.onnx
```

Three things had to be got right, and only the first is obvious:

1. **Pin onnxruntime-gpu to the CUDA 12 line.** `onnxruntime-gpu` 1.23+ is built
   against CUDA 13. On this CUDA 12.4 machine it *advertises*
   `CUDAExecutionProvider`, fails to `dlopen` it, and silently builds a CPU
   session. `get_available_providers()` therefore lies. Pin `1.22.*` and check
   `InferenceSession.get_providers()` instead, which is why `OnnxDepthEstimator`
   now reports both `requested_providers` and `providers`, and warns when they
   differ.
2. **cuDNN 9 is not a system package here.** Install `nvidia-cudnn-cu12` and
   `nvidia-cublas-cu12` from pip. This leaves `/usr/local/cuda` (12.3, the known
   trap) untouched.
3. **The loader will not find them.** site-packages is not on the search path,
   and glibc reads `LD_LIBRARY_PATH` only at process start, so setting it from
   Python is too late. `depth.py` preloads the pip CUDA objects with
   `ctypes.CDLL(..., RTLD_GLOBAL)` before building the session, which satisfies
   the sonames when onnxruntime dlopens its CUDA provider.

Measured after that, on the real model and a real 1920x1080 frame:

| Step | CPU session | CUDA session |
|---|---|---|
| DepthAnything V2 ViT-S, 640x480 input | 651 ms | 20 ms |
| DepthAnything V2 ViT-S, 1080p frame | ~750 ms | 29 ms |

Output sanity: `[0,1]` after normalisation, 246 distinct levels, std 0.28, and
depth ordering that matches the scene (near wall 0.95, buildings 0.16, sky 0.0).

## Consequence for the code

- `OnnxDepthEstimator` is written and tested, but has never run a real model.
  It is honest about that: the constructor raises `MissingRuntime` naming the
  `photolab[depth]` extra rather than failing deep inside a session.
- `Bokeh` refuses to fabricate geometry. With no estimator and no
  `allow_synthetic_depth` it raises, so no output can claim a depth it did not
  have. `--allow-synthetic-depth` is the explicit cheat for previewing geometry.
- Every output that used bokeh records `bokeh_method` in its sidecar trace, and
  the value is never `measured` — nothing here measures depth.

## Decision (superseded by the resolution above)

Ship the bokeh stage with the ONNX backend *interface* and the synthetic
fallback. Do not block on the export. When depth is wanted for real, pick one:

1. `uv pip install torch` (CPU build is enough for export), clone
   Depth-Anything-V2, export ViT-L to ONNX, then run it on CUDA through the
   already-installed onnxruntime-gpu.
2. Find a prebuilt `depth-anything-v2-vitl` ONNX and skip the export entirely.
3. Accept `torch` at runtime and drop the ONNX step.

Option 1 is the smallest change to what is already built, and the only one that
keeps inference off torch.

## Reproduce

```bash
uv pip install --python .venv/bin/python \
    "onnxruntime-gpu==1.22.*" "nvidia-cublas-cu12>=12" "nvidia-cudnn-cu12>=9"
mkdir -p ~/Documents/models/diffusion/depthanything/onnx
curl -L -o ~/Documents/models/diffusion/depthanything/onnx/depth_anything_v2_small_fp16.onnx \
  https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx
.venv/bin/python -c "from photolab.depth import OnnxDepthEstimator as E; \
  print(E('$HOME/Documents/models/diffusion/depthanything/onnx/depth_anything_v2_small_fp16.onnx').providers)"
```

Expect `['CUDAExecutionProvider', 'CPUExecutionProvider']`. A single
`['CPUExecutionProvider']` with a warning means the CUDA libraries were not
found; the estimator still works, 30x slower.
