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
| Is onnxruntime-gpu usable here? | **Yes.** `onnxruntime` 1.32.0 in the venv, providers: `TensorrtExecutionProvider`, `CUDAExecutionProvider`, `CPUExecutionProvider`. |
| Is the model on disk? | **Yes.** `~/Documents/models/diffusion/depthanything/depth_anything_v2_vitl_fp16.safetensors`, 670.7 MB, 407 tensors, all F16, backbone and head both present. |
| Is torch installed? | **No.** `import torch` → `ModuleNotFoundError`. |
| Can we export ONNX? | **Not yet.** The safetensors file is weights only. A graph needs the model definition from the Depth-Anything-V2 repo, and the export itself needs torch. `onnx` 1.23.2 is installed, but it consumes graphs, it does not build them. |
| So which runtime? | ONNX *once an export exists*; until then the bokeh stage runs on synthetic depth only when explicitly allowed. |

The key correction to the earlier plan: `pyproject.toml` listed the GPU extra as
`torch`, which implied torch was the path. Torch is the *cheaper* route only if
we accept a torch runtime; the ONNX route is cheaper at inference time but pays
a one-off export cost. Neither is free, and the spike's job was to find that out
before M12 committed to one.

## Consequence for the code

- `OnnxDepthEstimator` is written and tested, but has never run a real model.
  It is honest about that: the constructor raises `MissingRuntime` naming the
  `photolab[depth]` extra rather than failing deep inside a session.
- `Bokeh` refuses to fabricate geometry. With no estimator and no
  `allow_synthetic_depth` it raises, so no output can claim a depth it did not
  have. `--allow-synthetic-depth` is the explicit cheat for previewing geometry.
- Every output that used bokeh records `bokeh_method` in its sidecar trace, and
  the value is never `measured` — nothing here measures depth.

## Decision

Ship the bokeh stage with the ONNX backend *interface* and the synthetic
fallback. Do not block on the export. When depth is wanted for real, pick one:

1. `uv pip install torch` (CPU build is enough for export), clone
   Depth-Anything-V2, export ViT-L to ONNX, then run it on CUDA through the
   already-installed onnxruntime-gpu.
2. Find a prebuilt `depth-anything-v2-vitl` ONNX and skip the export entirely.
3. Accept `torch` at runtime and drop the ONNX step.

Option 1 is the smallest change to what is already built, and the only one that
keeps inference off torch.
