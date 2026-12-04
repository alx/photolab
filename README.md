# photolab

Capture from a laptop webcam and run it through a phone-style enhancement
pipeline: alignment, denoising, white balance, tone mapping, local contrast,
sharpening, and 4:4:4 encoding instead of the driver's muddy default JPEG.

Full design and roadmap: [PLAN.md](PLAN.md).

Status: **M1 complete** — capture and processing plumbing work. The tone stack
(the layers that actually produce the pleasing look) lands in M3.

## Install

```bash
uv venv .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

Requires a **GUI build** of OpenCV (`opencv-python`, not `opencv-python-headless`)
because the live preview in M2 needs `cv2.imshow`.

## Use

```bash
# one shot from the webcam, default 1920x1080
photolab capture -o shot.jpg

# keep the untouched frame next to the result
photolab capture -o shot.jpg --keep-raw

# write one JPEG per pipeline stage, to see what each layer did
photolab capture -o shot.jpg --dump-stages dumps/

# apply a preset, or your own recipe
photolab capture --preset brighter -o shot.jpg
photolab capture --preset tuned -o shot.jpg   # the tone stack
photolab capture --preset portrait-tuned -o shot.jpg  # depth blur + tone

# measure a model: latency percentiles, VRAM, determinism, real provider
photolab bench shot.jpg --depth-model ~/models/depth_anything_v2_small_fp16.onnx

# build a known-answer degradation ladder from a sharp reference
photolab degrade sharp.png --outdir tests/fixtures/sharp
photolab capture --recipe my-recipe.toml -o shot.jpg

# re-process existing files (single file or a whole directory)
photolab process ~/Pictures/batch/ -o ~/Pictures/edited/

# see what would happen without touching hardware or writing files
photolab capture --dry-run
photolab process shot.jpg --dry-run

# introspection
photolab list-stages
photolab presets
photolab presets brighter
```

### Depth-of-field blur (bokeh)

Depth is *inferred* by a monocular model, never measured — there is no depth
sensor here. The stage refuses to run without a backend rather than invent
geometry.

```bash
# one-time: CUDA 12 runtime + the model (47 MB)
uv pip install --python .venv/bin/python 'photolab[depth]'
curl -L -o ~/Documents/models/depth/depth_anything_v2_small_fp16.onnx \
  https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_fp16.onnx

photolab process shot.jpg -o portrait.jpg --preset portrait \
    --depth-model ~/Documents/models/depth/depth_anything_v2_small_fp16.onnx

# preview the geometry with no model at all
photolab process shot.jpg -o preview.jpg --preset portrait --allow-synthetic-depth
```

Measured on this machine: 20-30 ms per 1080p frame on the 4070, ~650 ms on CPU.
`docs/SPIKE-S3-GPU-DEPTH.md` has the details, including why onnxruntime must be
pinned to the CUDA 12 line and why `get_available_providers()` cannot be
trusted.

Every output gets a `.json` sidecar recording the recipe, the source device,
per-stage timings and how much of the image was clipped before and after each
stage. That makes any result reproducible and explainable.

## Capture format: measured, not assumed

On this laptop (`/dev/video0`, USB webcam):

| Format | Resolution | Achieved fps |
|---|---|---|
| MJPEG | 1920x1080 | 15.1 |
| MJPEG | 1280x720 | 15.8 |
| YUYV | 1920x1080 | 2.5 |
| YUYV | 1280x720 | 5.0 |

USB bandwidth is the ceiling, not the sensor. MJPEG is the default because
15 fps at full resolution beats 2.5 fps of uncompressed video. Use
`--format yuyv` only at 720p or below when you want to avoid the driver's
compression.

## Testing

```bash
.venv/bin/python -m pytest              # 235 tests, no camera needed
.venv/bin/python -m pytest -m camera    # real hardware (3 tests)
.venv/bin/ruff check src tests
```

Tests that need a camera are marked and deselected by default, so CI and any
machine without a webcam still runs the full suite via a deterministic fake
backend.

One camera test asserts the frame is not flat. A perfectly uniform image means
the **hardware privacy shutter** is closed on this laptop — slide it open. That
test exists because a shuttered camera silently produces black frames that look
like a software bug.

## Measuring instead of eyeballing

Tuning by eye means tuning to the last photo you happened to look at. Two
commands exist so a change can be argued with numbers.

```bash
# objective metrics over a set of frames
photolab measure tests/fixtures/corpus/

# what a preset actually did to one image, and what it cost
photolab measure --compare before.png after.png
photolab measure --compare before.png after.png --json

# capture a fresh regression corpus
photolab corpus tests/fixtures/corpus --shots frontal --settle 2.0
```

The metrics are exposure (mean, p01/p99, clipped fraction), contrast, local
contrast, sharpness, estimated sensor noise and `subject_delta` — how much
darker the centre of the frame is than the frame average. That last one exists
because the webcam here meters for the room, so a person sitting in front of it
comes out consistently dark.

`tests/fixtures/corpus/` holds real frames and
[explains how they were made](tests/fixtures/corpus/README.md), including why
auto-exposure has to be locked to capture meaningfully different shots.

## Recipes

TOML, hand-editable and diffable:

```toml
[recipe]
name = "my-look"

[[stages]]
name = "passthrough"

[[stages]]
name = "expose"
ev = 0.5
```

Lookup order for `--preset NAME`: your `$XDG_CONFIG_HOME/photolab/presets/NAME.toml`
first, then the shipped presets in `src/photolab/pipeline/presets/`. Copy a
shipped preset into your config directory to tune it without touching the
package.

## Layout

```
src/photolab/
├── cli.py           argparse entry point
├── config.py        recipes, presets, XDG paths
├── imagebuf.py      the one canonical buffer: float32 RGB in [0,1]
├── depth.py         pluggable depth estimators (ONNX, synthetic)
├── capture/         v4l2 (cv2), file, fake backends
├── pipeline/        stage protocol, registry, runner
│   ├── presets/     shipped recipes (passthrough, brighter, portrait)
│   └── stages/      one module per layer
└── io/              encoders and sidecars
```

`docs/SPIKE-S3-GPU-DEPTH.md` records the measured cost of the depth backend.
`spikes/` holds throwaway measurement scripts referenced by the docs.

Two invariants worth knowing before you add a stage:

1. **One pixel model.** float32, RGB, channels-last, `[0, 1]`. BGR uint8 exists
   only at the io boundary. A stage never sees BGR.
2. **Stages are pure.** `apply(buf, ctx) -> ImageBuf`. No I/O, no globals, no
   mutating the input. Returning something that is not an `ImageBuf` is a hard
   error, not a silent bug.
3. **Provenance is recorded, not assumed.** A stage that infers something
   instead of measuring it (bokeh's depth) sets it on `ImageBuf.meta`, and the
   runner copies it into the trace so the sidecar can state it.
