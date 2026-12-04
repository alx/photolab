# photolab — computational photography for laptop webcams

A CLI tool that captures an image from the laptop webcam and processes it
through a stack of enhancement layers modelled on how a modern phone camera
pipeline turns a sensor frame into a pleasing JPEG.

Status: **plan / pre-implementation**. Nothing built yet.

---

## 1. Why

Webcam output is bad for reasons that are all fixable in software:

| Problem | Cause | Fixable layer |
|---|---|---|
| Grainy, noisy shadows | tiny sensor, high gain | temporal + spatial denoise |
| Blown highlights, crushed shadows | 8-bit ISP output, fixed tone curve | HDR bracket + Mertens fusion |
| Flat, grey, colourless | no local contrast, weak saturation | local tone mapping |
| Weird skin tones | AWB locked by driver, unknown illuminant | grey-world / white-patch AWB + skin-aware tint |
| Soft, mushy | cheap fixed-focus lens, 1080p ceiling | guided/non-local-means structure, sharpening |
| Warped faces, fish-eye | wide-angle lens with no undistort | barrel distortion correction |
| Vignetting | short lens, off-axis falloff | flat-field correction |
| Jitter / motion blur | hand-held, 30 ms exposures | multi-frame alignment + burst median |
| Downgraded by JPEG | quality 80 chroma subsampled | 4:4:4, high quality, optional 16-bit TIFF |
| Fake bokeh | small aperture, nothing out of focus | depth-based portrait blur |

The goal is a **reproducible, inspectable pipeline**: every layer can be
switched off, tuned, or exported to a sidecar, and at any stage you can dump
the intermediate image to see exactly what the layer did. That is the opposite
of a black-box "beautify" filter, and it is what makes the tool useful.

## 2. Environment (verified 2026-12)

- Debian 13, Python 3.13.5, `uv` 0.7.2, 16 threads, 15 GiB RAM
- Webcam: `/dev/video0` — MJPEG + YUYV, up to 1920x1080 @ 30 fps (`/dev/video1` is metadata only)
- GPU: RTX 4070 Laptop, 8188 MiB total, ~7.7 GiB free, CUDA 12.4 at `/usr/bin/nvcc`
- Already present system-wide: `cv2` 4.10, `numpy` 2.2.4, `Pillow` 11.1, `ffmpeg` 7.1.5

Consequence: the **default path must be CPU-only** using `opencv-python` +
`numpy` + `Pillow`, installed in the project venv by `uv`. GPU/torch is an
optional extra (`photolab[gpu]`), never a hard requirement. Do not use
`/usr/local/cuda` for anything — it is CUDA 12.3 and cannot compile on this
glibc (known trap).

## 3. Scope

### In scope
- Interactive capture with a live preview and keyboard controls
- Single-shot, burst, and HDR-bracket capture modes
- ~16 enhancement layers, each an independently toggleable, tunable stage
- A human-readable recipe file (`recipe.toml`) plus presets
- Stage-by-stage debug dumps
- Deterministic, reproducible output (same input + recipe => same bytes)
- Batch mode over existing files (so phone photos / old shots can be re-processed)

### Out of scope (v1)
- RAW / DNG capture (V4L2 gives us 8-bit YUV, nothing more)
- ML super-resolution, ML portrait matting, learned ISP (see §11, v2)
- GUI, video, server, web upload
- Windows/macOS capture backends (design for them, don't build them)

## 4. Architecture

```
                    +-----------------------------+
  /dev/video0  -->  |  capture/ (backend-agnostic) |
                    |  v4l2 | ffmpeg | file | fake |
                    +--------------+--------------+
                                   |  Session (frames + metadata + white/flat fields)
                                   v
                    +-----------------------------+
                    |  pipeline/ (ordered stages) |
                    |  1..N Stage objects         |
                    +--------------+--------------+
                                   |  ImageBuf (float32 RGB, linear-ish)
                                   v
                    +-----------------------------+
                    |  io/ encode (JPEG/TIFF/PNG) |
                    |  + sidecar + contact sheet  |
                    +-----------------------------+
```

Two hard rules that keep this clean:

1. **One pixel model.** Internally there is exactly one representation:
   `float32`, RGB, channels-last, values nominally in `[0, 1]`, optionally
   linear light. Every stage reads and writes this. Conversion to/from BGR u8
   happens once at the boundary (`io/`), never inside a stage. This kills the
   single most common bug class in OpenCV image code (BGR/RGB swaps and
   premature 8-bit rounding).
2. **Stages are pure.** `Stage.apply(buf, ctx) -> buf` plus a `params` dataclass.
   No globals, no I/O, no mutating in place. Purity is what makes the
   stage-dump, the determinism test, and the presets all cheap.

### Proposed layout

```
photolab/
├── pyproject.toml            # uv/hatch, console_script: photolab
├── PLAN.md                   # this file
├── README.md
├── src/photolab/
│   ├── __init__.py
│   ├── cli.py                # argparse/typer entry: capture, process, calibrate, presets
│   ├── config.py             # Recipe dataclass, TOML load/save, preset resolution
│   ├── imagebuf.py           # ImageBuf: float32 RGB array + colour-space tag + metadata
│   ├── capture/
│   │   ├── base.py           # CaptureBackend protocol
│   │   ├── v4l2.py           # cv2.VideoCapture(CAP_V4L2), MJPEG 1080p, explicit fourcc/res
│   │   ├── ffmpeg.py         # ffmpeg rawvideo pipe fallback (higher res, YUYV control)
│   │   ├── file.py           # --input for batch mode
│   │   ├── fake.py           # synthetic frames, for tests without a camera
│   │   └── preview.py        # live window, key handling, countdown, bracket loop
│   ├── pipeline/
│   │   ├── base.py           # Stage protocol, Registry, Pipeline runner, dump hooks
│   │   ├── stages/
│   │   │   ├── align.py      # ECC / phase-correlation registration (burst)
│   │   │   ├── merge.py      # Mertens exposure fusion, burst median
│   │   │   ├── flatfield.py  # vignetting/lens shading correction
│   │   │   ├── undistort.py  # barrel distortion (k1,k2) correction
│   │   │   ├── blacklevel.py # pedestal subtraction, hot pixel repair
│   │   │   ├── denoise.py    # guided filter + non-local-means
│   │   │   ├── whitebalance.py
│   │   │   ├── colorspace.py # sRGB/Rec2020/Display-P3 + linear<->gamma
│   │   │   ├── tonemap.py    # global curve / Reinhard / filmic
│   │   │   ├── localcontrast.py  # CLAHE or guided local laplacian
│   │   │   ├── hdrshadow.py  # shadow lift with highlight rolloff
│   │   │   ├── vibrance.py   # SAT/vibrance, skin-protected
│   │   │   ├── skintone.py   # skin mask + hue-preserving lift
│   │   │   ├── sharpen.py    # unsharp mask on luma, edge-aware
│   │   │   ├── vignette.py   # optional *add* vignette (artistic)
│   │   │   └── portrait.py   # optional depth/face-seeded background blur
│   │   └── presets/          # standard.toml, hdr.toml, natural.toml, bw.toml
│   ├── io/
│   │   ├── read.py
│   │   ├── write.py          # JPEG q92 4:4:4, TIFF 16-bit, sidecar XMP-ish json
│   │   └── contact.py        # stage-dump contact sheet
│   └── calibrate.py          # flat-field + distortion chart helpers
├── tests/
│   ├── conftest.py           # synthetic fixtures, fake backend
│   ├── test_imagebuf.py
│   ├── test_stages_unit.py   # each stage: identity-when-disabled, monotonic, range-safe
│   ├── test_pipeline_golden.py  # golden hashes on a fixed synthetic image
│   ├── test_capture_fake.py
│   └── test_cli.py           # subprocess smoke: capture --fake -> file exists
└── docs/
    ├── stages.md             # what each layer does, params, when to touch it
    └── presets.md
```

## 5. The pipeline, layer by layer

Order matters more than any individual parameter. The canonical order:

```
 capture (1 or N frames)
  0  align          multi-frame registration, only if N > 1
  1  merge          exposure fusion (HDR) or median (burst)
  2  flatfield      divide by calibration frame       <- needs calibrate data
  3  undistort      geometric correction              <- needs calibrate data
  4  blacklevel     pedestal removal, dead/hot pixels
  5  denoise        edge-preserving noise reduction
  6  whitebalance   illuminant estimation + gains
  7  colorspace     to linear working space
  8  tonemap        global tone curve (filmic)
  9  localcontrast  local/adaptive contrast
 10  hdrshadow      shadow lift + highlight recovery
 11  vibrance       weight-preserving saturation, skin-protected
 12  skintone       gentle skin hue/luma correction
 13  sharpen        luma unsharp mask, halo-suppressed
 14  vignette       optional artistic vignette
 15  bokeh          optional background blur    <- needs a depth backend
 16  encode         JPEG q92 4:4:4 / 16-bit TIFF / PNG + sidecar
```

Steps 8-10 are where "looks like a good phone photo" actually happens; 0-5 are where
"looks like a good sensor" happens. The dividing line is 6. Skipping 0-5 gives
you a graded noisy image, which is worse than the raw webcam.

### 5.1 Timeline: the minimum viable slice

Do not build all 16 before seeing an image. Build **tracer bullets**:

- **M1 — squelette** (`capture`, `--input`, `write`, ImageBuf, one passthrough stage).
  Success: `photolab capture` writes a 1920x1080 JPEG. No preview window yet, just a countdown.
- **M2 — realtime feel** (`preview.py`): live window, `<space>` capture,
  `r` bracket, `q` quit, on-screen histogram. This is the part that makes the
  tool pleasant; do it early.
- **M3 — tone stack** (colorspace, whitebalance, tonemap, localcontrast,
  sharpen). Success: an image that can survive side-by-side comparison with a phone photo.
- **M4 — multishot** (align, merge): burst median and 3-stop HDR bracket.
- **M5 — calibration** (flatfield, undistort) + `photolab calibrate`.
- **M6 — polish** (vibrance, skintone, vignette, portrait, presets, stage dumps).

Export a contact sheet of every stage after each milestone. That is the review artifact.

### 5.2 Per-stage contracts (what to pin in tests)

- `align`: identity when disabled; recovers a synthetic 3 px translation
  within 0.35 px; rejects a frame with correlation < threshold instead of
  producing garbage.
- `merge`: output stays in `[0,1]`; for identical frames, output ≈ input.
- `flatfield`: dividing by an all-ones flat is a no-op; dividing by a
  radially-dim synthetic flat restores uniform brightness within 1%.
- `undistort`: with `k1=k2=0` it is exactly the identity (bit-exact, not "close").
- `blacklevel`: clamps at 0, never produces negative values downstream.
- `denoise`: reduces variance on a synthetic flat+noise field; preserves a
  step edge (measure the edge profile width before/after).
- `whitebalance`: grey-world on a synthetic grey card with a warm cast returns
  neutral within 1%; document that a mostly-red scene will be wrongly cooled.
- `tonemap`/`localcontrast`: monotonic, maps `[0,1] -> [0,1]`, no clipping
  of the mid-grey anchor.
- `sharpen`: doesn't clip; halo metric bounded near a high-contrast edge.
- `bokeh`: sharpness retained falls monotonically with distance from the
  focus plane; the variable-blur weights are a partition of unity (a half-weight
  pixel lands *between* sharp and blurred); with no depth backend it raises
  rather than inventing geometry; `bokeh_method` reaches the sidecar and is
  never `measured`. See `docs/SPIKE-S3-GPU-DEPTH.md` for the backend decision.
- `pipeline`: same input + same recipe => identical output bytes (golden test).

## 6. CLI surface

```
photolab capture [-o out.jpg] [--preset hdr] [--device /dev/video0]
                 [--size 1920x1080] [--mode single|burst|bracket]
                 [--countdown 3] [--dump-stages DIR] [--keep-raw]
photolab process IN [-o OUT] [--preset NAME] [--recipe FILE] [--dump-stages DIR]
photolab list-stages
photolab presets [--show NAME]
photolab calibrate flat|distort [-o ~/.config/photolab/]
photolab --dry-run capture          # print the effective recipe, don't touch the camera
```

Design decisions worth writing down now:

- `--dry-run` everywhere that touches hardware or writes files.
- `--keep-raw`: always write the untouched capture next to the processed file
  (`foo.raw.jpg`). Cheap insurance, makes recipes re-runnable.
- Recipes are TOML, human-editable, and the tool prints the exact recipe it
  used. Effective-recipe printing is what makes tuning pleasant.
- Config home: `$XDG_CONFIG_HOME/photolab/` (calibration data, user presets).

## 7. "Phone-like" — honest framing

Apple's pipeline is partly algorithmic and partly learned, and partly it is a
better sensor and a faster lens. What we can genuinely reproduce:

- exposure fusion instead of a single exposure (the biggest single win)
- temporal denoise via burst median with alignment
- local tone mapping with highlight rolloff and shadow lift
- a pleasing, slightly-warm white balance plus skin-tone protection
- colour-space aware saturation (vibrance, not saturation slider)
- 4:4:4 chroma at high quality instead of driver-side JPEG

What we cannot reproduce and should not pretend to: sensor dynamic range,
optical stabilisation, per-pixel phase-detect derived depth, and the learned
semantic segmentation used for portrait mode. This machine has no depth sensor
(the driver rejects Z16), so the `bokeh` stage infers depth from a single image
with a monocular model. It is labelled as inferred everywhere — in the code, in
`docs/SPIKE-S3-GPU-DEPTH.md`, and in every sidecar trace via `bokeh_method`. It
is documented as a toy, not a feature to oversell.

Also: "phone-like" is subjective and scene-dependent. The presets should be
tuned against a fixed test set of 10-15 shots (backlit window, incandescent
indoor, mixed daylight, skin in shadow, high-contrast text on white, a red
object that will fool grey-world, a dark room) captured once and committed as
PNG fixtures. Without a fixed test set, everyone tunes to the last photo they looked at.

## 8. Dependencies

```toml
[project]
dependencies = [
  "opencv-python-headless>=4.10",  # headless in lib, but preview needs GUI...
  "numpy>=2.0",
  "pillow>=11",
  "tomli-w>=1.0",   # writing TOML (tomllib reads, stdlib)
  "typer>=0.12",    # optional; argparse is fine if you'd rather avoid it
]
[project.optional-dependencies]
gpu = ["torch>=2.4"]
dev = ["pytest>=8", "ruff", "mypy"]
```

Trap: `opencv-python-headless` has **no** `imshow`/`waitKey`. Live preview
needs `opencv-python` (the GUI build). Resolution: depend on `opencv-python`
and set `QT_QPA_PLATFORM`/use the GTK backend, or keep `headless` as the
default and implement preview by writing frames into a tiny GTK/SDL window.
Decide before M2 — this is the one dependency choice that can force a rewrite
of the preview module.

## 9. Testing strategy

- **No camera in CI.** `capture/fake.py` synthesises frames and a synthetic
  scene generator produces the golden image. Every test runs without
  `/dev/video0`.
- **Golden hashes**, not golden pixels in git, for the pipeline test: hash the
  output and record it in the test. Re-bless deliberately with an
  `UPDATE_GOLDEN=1` env var, never automatically.
- **Determinism**: seed every RNG; ban `cv2.rng` unseeded use via a lint note.
  OpenCV multithreaded ops can be non-deterministic — if a hash test flakes,
  set `cv2.setNumThreads(1)` in tests and record why.
- **Regression corpus**: the 10-15 PNG fixtures from §7 plus their approved
  outputs. `photolab process` over the corpus with a hash comparison is the
  acceptance gate for every preset change.
- **Hardware tests** are marked `@pytest.mark.camera` and skipped by default.

## 10. Milestone acceptance criteria

| Milestone | Definition of done |
|---|---|
| M1 | `photolab capture -o x.jpg` on this laptop produces a valid 1920x1080 JPEG; `--input` batch path works; `pytest` green without a camera |
| M2 | preview window opens, spacebar captures, bracket mode takes 3 frames; no dropped-frame crash on 30 s idle session |
| M3 | **partially done** — tone stack (`shadowlift`, `localcontrast`, `tonemap`) and the `tuned` preset land; measured on `tests/fixtures/corpus/` the stack raises luma 2.5-4.5x, improves local contrast, and never increases clipping. Remaining: contact sheet, and a corpus wide enough to claim "visibly better" rather than "measurably different". |
| M4 | burst of 5 aligned frames visibly reduces noise vs single frame (measured: shadow-region σ down ≥30%); HDR bracket recovers a window that is clipped in the single exposure |
| M5 | `photolab calibrate` produces flat + distortion files; with them, uniform grey wall is uniform within 3%; straight lines stay straight |
| M6 | 4 presets, stage dumping, docs for every stage, recipe round-trip test |

## 11. Explicitly deferred (v2, if this earns it)

- ML face/sky segmentation for gradient-aware local adjustments (U2Net-style, small ONNX)
- Learned denoise (e.g. a small NAFNet) on the 4070 via ONNX Runtime CUDA — a
  plausible win, but it needs a training story before it earns a stage
- Depth-from-defocus portrait blur
- Alternative backends: mac AVFoundation, Windows MediaFoundation
- A minimal TUI for tuning with arrow keys on a preview loop

## 12. Open questions to settle before writing code

1. **Preview stack**: `opencv-python` GUI build, or `headless` + a separate
   window toolkit? (blocks M2)
2. **CLI framework**: `typer` (nice help, extra dep) or `argparse` (zero dep)?
3. **Naming**: `photolab` vs something with more personality. Directory is
   `/home/alx/code/photolab` for now.
4. **Where do user presets live**: shipped presets in-package, user ones in
   `$XDG_CONFIG_HOME`? (proposed yes)
5. **Colour management**: assume sRGB everywhere in v1, or carry a working
   space tag properly from day one? (proposed: tag the buffer, but only sRGB
   and Rec2020 are real, and only sRGB is validated)
6. **Should the tone stack be tuned for JPEG output or for print?** Different
   black points. Propose: JPEG/web for v1, note the difference in `docs/stages.md`.

## 13. Risks

- **OpenCV GUI build vs headless** — the only decision that can force rework. Settle first.
- **Webcam MJPEG quality**: the driver may already be compressing frames at
  quality ~70 before we see them, which caps what denoise/sharpen can do.
  Mitigation: request `YUYV` at 1080p via the ffmpeg backend; measure both and
  pick. Document the finding — it changes what the tool can promise.
- **5 fps raw at 1080p** (observed over ffmpeg YUY2): it suggests the USB link
  or the driver caps throughput in raw mode. Burst/HDR modes need MJPEG or a
  lower resolution. Measure early, because it constrains M4.
- **Over-processing**: more stages is not better. Keep every stage off by
  default in a `neutral` preset and require explicit opt-in for aggressive ones.
- **Scope creep into a GUI**. Resist.

## 14. Next step

Settle §12 questions 1-3, then write M1 only: `pyproject.toml`, `imagebuf.py`,
`capture/v4l2.py`, `capture/file.py`, `io/write.py`, `pipeline/base.py` with a
passthrough stage, and the capture CLI. Goal is a real JPEG out of the real
camera on the first session.

## 15. Measured facts about this camera (2026-12)

Recorded so later decisions start from measurement, not assumption. The corpus
behind them is `tests/fixtures/corpus/`; `photolab measure` reproduces the
numbers.

| Fact | Value | Consequence |
|---|---|---|
| Auto-exposure and auto-WB are on by default | `CAP_PROP_AUTO_EXPOSURE` = 3 | Changing the room lighting does not change the frame; the camera compensates. Lock manual exposure before capturing anything meant to differ. |
| Brightness ceiling in this room | mean 0.21 at exposure 2000 | A well-exposed frame of a person is not reachable here. The tone stack must lift shadows, not multiply. |
| Subject is darker than the frame | `subject_delta` -0.02 to -0.03 | The camera meters for the room. Any preset that brightens globally makes this worse before it makes it better. |
| High-frequency noise | `hf_noise` ~0.001 | MJPEG plus a fixed-focus lens already removed the detail denoise targets. NLM at 570 ms would be spending heavily on very little. |
| Sharpness | < 0.001 | Effectively defocused. Depth-of-field and sharpen have almost nothing to work with. |
| Frame-to-frame variation | 0.015-0.063 mean abs diff | Scene motion (a person), not sensor noise. **Burst median cannot work**: median-of-9 reduced noise 7%, because stacking averages content instead of cancelling noise. |
| OpenCV CUDA | `getCudaEnabledDeviceCount()` = 0 | Every OpenCV-based stage is CPU-bound regardless of the 4070. GPU only pays where the work goes through ONNX. |

Consequences for the roadmap, in order of evidence:

1. **The gap is tone, not denoise or bokeh.** M3 is the right next milestone, and
   the corpus now exists to tune it against.
2. **`expose` is doing harm as written.** On a real frame it lifts the subject
   (+29% luma, `subject_delta` goes negative to positive) but clips 675% more
   (1.7% -> 12.9%) and amplifies noise 81%. A shadow-lifting tone curve is the
   fix, not a gain multiplier.
3. **GPU work should go through ONNX**, where the measured win is 21x (depth:
   31 ms vs 650 ms). Learned denoise via ONNX is the plausible candidate, but
   fact 4 says there is little noise to remove on this source.
4. **M4 should be re-scoped or dropped** for this camera. A burst cannot beat a
   single frame when the variation is the subject moving. It could still work
   for HDR from a *static* scene with locked exposure.
