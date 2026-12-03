# Feasibility of the phone-grade feature list

Measured on this machine, 2026-12-03, `/dev/video0` = Luxvisions `30c9:00ac`
"Integrated Camera" in a Lenovo laptop. Every number below was produced by
probing the actual device, not read from a spec sheet.

## Resolution: exposure bracketing DOES work (measured)

An earlier probe showed `CAP_PROP_EXPOSURE` as not writable and this doc
initially called real HDR fusion impossible. **That was wrong.** The property
only rejects writes while in auto mode. After
`set(CAP_PROP_AUTO_EXPOSURE, 1)`, exposure becomes writable and effective:

| exposure | mean | clipped_hi |
|---|---|---|
| 40 | 21.1 | 0.000 |
| 320 | 97.0 | 0.016 |
| 2560 | 184.5 | 0.125 |

Above ~2560 it saturates. A usable 3-stop bracket is therefore **40 / 320 /
2560**, and real (if 8-bit) HDR exposure fusion is on the table.

Trap for whoever implements it: in manual mode the first ~6 frames after each
exposure change return a collapsed grey (~mean 5) regardless of setting. Read
at least 10 frames after every change or the bracket looks broken.

## Verdict per requested feature

| Requested feature | Hardware support | Verdict |
|---|---|---|
| Zero-shutter-lag multi-frame bracketing | MJPEG 14.8 fps @1080p | **Doable, renamed.** No mechanical shutter exists, so "zero shutter lag" is already true. Real deliverable: capture a rolling buffer and keep frames from *before* the button press. || Uncompressed RAW pixel-by-pixel fusion | **None.** YUYV 4:2:2 8-bit only | **Not possible as RAW.** No Bayer, no >8-bit. Fusion becomes YUV-domain 8-bit fusion — real, useful, but do not call it RAW. |
| Photonic Engine / Deep Fusion | no | **Not reproducible.** These are learned ISP models (Apple neural). Nearest honest version: temporal multi-frame fusion + burst median. Ship that, do not claim the name. |
| Smart HDR alignment | MJPEG frames, some rolling-shutter skew | **Doable.** ECC/phase-correlation registration. Already planned as M4. |
| Semantic segmentation for region-specific tone/colour | GPU present (RTX 4070, 7.7 GiB free) | **Doable via an external model.** Needs an ONNX/deeplabv3-class model, ~50-200 MB. Worth a spike. |
| Quad-pixel binning, 24 MP hybrid merge | **Impossible.** Driver hard-caps at 1920x1080 | **Not possible.** Sensor may be 1080p-only or the USB link caps it; either way we never see more than 2.07 MP. Requesting 3840x2160 returns 1920x1080. Binning is a sensor readout mode we cannot select. |
| Gyroscope-guided Night Mode alignment | **No IMU.** No IIO devices, no accel/gyro in input | **Not possible as gyro-guided.** Must use image-based registration (ECC/phase correlation) and long-exposure stacking instead. Would need a phone or external IMU. |
| Optical lens distortion / CA correction | Needs calibration, works on any lens | **Doable.** Already planned as M5. Add lateral CA correction alongside distortion. |
| Stereo / LiDAR depth bokeh | **No depth sensor**, one camera | **Not possible as LiDAR.** No Z16 format. Stereo impossible with one lens. **Replaced by GPU monocular depth** (DepthAnything V2 ViT-L, already on disk) — real inferred depth, not a fake, and labelled as estimated rather than measured. See M12. |
| Customizable tone-mapping styles | pure software | **Doable and cheap.** Recipes already exist; add a style layer. |
| Linear DNG ProRAW export | **Impossible as ProRAW.** No RAW input | **Not possible.** ProRAW is a DNG carrying mosaic/linear sensor data plus depth/masks. We have no mosaic data at any point. Honest alternative: 16-bit TIFF or a `LinearRaw` DNG of *demosaiced* linear data — technically a DNG, honestly labelled as derived, not ProRAW. |

## The hard ceiling, stated once

The camera emits **only** `MJPG` and `YUYV 4:2:2`, at most **1920x1080**, at
most **14.8 fps**, 8 bits per channel, with the colour already demosaiced by
the driver and mixed down to 4:2:2.

Requesting `BA81` (Bayer), `RGGB`, `Y16`, `Z16` or `PAIR` is silently ignored —
the driver hands back YUYV, which is why a naive `fourcc != YUYV` check gives
false hope.

Consequences that cannot be engineered around:

- There is **no moment in the pipeline where more than 8 bits or one sample
  per pixel pair exists**. Anything advertised as RAW/ProRAW/HDR-merge is
  interpolation over already-quantised data.
- **2.07 MP is the maximum image**. 24 MP hybrid merge has no input.
- **No IMU and no depth sensor**, so gyro-guided alignment and LiDAR bokeh have
  no data source at all.

## What is genuinely achievable, and in what order

1. **HDR via exposure bracketing + fusion** (8-bit, but real). Confirmed
   workable: 40/320/2560 gives a 3-stop bracket. This is the single biggest
   quality win available on this hardware.
2. **Rolling buffer / "zero shutter lag"**: keep the last N frames, capture
   retroactively. Pure win, no exotic hardware.
3. **Temporal denoise + burst median** with image-based alignment (substitute
   for gyro).
4. **Semantic region tone curves** via an ONNX segmentation model (GPU present).
5. **Lens distortion + lateral CA correction** from a calibration chart.
6. **Monocular depth bokeh**, labelled approximate.
7. **Linear DNG export** of demosaiced data, labelled derived.
8. **Tone-mapping styles** as recipes.

Everything in 1-8 is worth building. The only thing that must change is the
naming in the UI and docs, because shipping "RAW/ProRAW/LiDAR/24MP" on top of
an 8-bit 2 MP YUYV stream would be a lie visible in every output's metadata.

## Naming policy (operator rule, 2026-12-03)

**No Apple product names anywhere** — not in CLI flags, docs, sidecars, commit
messages or UI. Every feature is named for what it does:

| Rejected name | What we actually build |
|---|---|
| Photonic Engine / Deep Fusion | temporal multi-frame fusion (M9) |
| ProRAW | derived 16-bit DNG export (M14) |
| LiDAR bokeh | GPU monocular depth-of-field bokeh (M12) |
| zero shutter lag | retroactive rolling-buffer capture (M8) |

## Depth: GPU inference, not a stand-in

Operator decision 2026-12-03: replace the depth-sensor feature with **depth
processing on the GPU**, not with a fake.

DepthAnything V2 ViT-L fp16 is **already on disk**:
`~/Documents/models/diffusion/depthanything/depth_anything_v2_vitl_fp16.safetensors`
(verified: 640 MB, 407 tensors, all F16, `depth_head.projects.N.*` keys). No
download needed.

The real blocker: **no torch and no onnxruntime exist anywhere on this machine**
(checked the venv, system python, and the ComfyUI tree, where `comyfui_venv` is
an empty dead directory). So M12 must introduce a GPU runtime as an *optional*
extra. Recommendation: export the safetensors to ONNX and use
`onnxruntime-gpu`, which is far lighter than a full torch/CUDA stack for an
inference-only workload.

Budget: ViT-L fp16 at 1080p is roughly 2-3 GB VRAM with tiling; 7145 MiB is
free, leaving room for the segmentation stage to share the GPU.

Rule for all GPU work: the default install stays CPU-only with no heavy
dependencies. GPU paths live behind `photolab[gpu]` and must fail with a clear
message rather than an import traceback.


## Open spikes (do these before committing to the dependent milestones)

- **S1 — exposure control**: **RESOLVED, works.** See above. 3-stop bracket
  40/320/2560. Remaining work is only the driver loop and re-enabling auto
  exposure afterwards.
- **S2 — frame timing jitter**: measured median 67.8 ms/frame @1080p. What is
  the distribution, and is there tearing/rolling-shutter skew between
  consecutive frames? Blocks fusion quality.
- **S3 — GPU runtime choice** (segmentation M10, depth M12). **No torch and no
  onnxruntime exist on this machine.** Decide and benchmark: export depthanything
  safetensors to ONNX + `onnxruntime-gpu`, versus a full torch/CUDA install.
  Measure cold-start, VRAM and 1080p latency for both before committing.
- **S4 — DNG validity**: does a hand-written `LinearRaw` DNG open in darktable
  and RawTherapee? Blocks M10.
- **S5 — long-exposure stacking**: with exposure in manual mode, can we hold a
  fixed setting and stack N frames to emulate Night Mode without an IMU? Needs
  to confirm drift over a 1-2 s sequence is small enough to register.
