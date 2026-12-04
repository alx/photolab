# Regression corpus

Real frames from the webcam on this laptop (`/dev/video0`), captured
2026-12-04. They exist so a preset or stage change can be judged by a number
that moves in a direction, instead of by the last photo anyone looked at
(PLAN.md §7).

| File | Mean luma | Notes |
|---|---|---|
| `underexposed.png` | 0.082 | manual exposure 350 |
| `mid.png` | 0.172 | manual exposure 900 |
| `max-bright.png` | 0.226 | manual exposure 2000 — the sensor's ceiling here |

## How these were made, and why the obvious way does not work

The camera runs with **auto-exposure and auto white balance on** by default.
Trying to capture "dim" and "bright" variants by changing the room lighting
produced three frames within 0.013 mean luma of each other: the camera
compensated and normalised every condition back to the same average. A corpus
built that way looks like coverage and is not.

So exposure was set manually before each shot:

```python
cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)     # V4L2 manual; 3 is aperture priority
cap.set(cv2.CAP_PROP_EXPOSURE, 900)        # absolute sensor units, not EV
# discard ~12 frames, then read: the change takes several frames to land
```

Two things to know before regenerating:

- **`CAP_PROP_EXPOSURE` in manual mode is an absolute value**, not the number
  auto mode reported. Auto reported 156; manual 156 gives mean 0.045.
- **This camera tops out around mean 0.21.** Exposures of 1600, 2000 and 2500
  all land at 0.21, so "well-exposed" is not reachable in this room with this
  lens. The corpus reflects that rather than pretending otherwise.

`photolab corpus` captures frames the same way but does not yet lock exposure;
pass `--settle` and change the lighting by a stop or more if you use it.

## What these frames say about the source

Measured with `photolab measure`:

- `subject_delta` is **negative in all three** (between -0.022 and -0.034):
  the centre of the frame — the person seated in front of the camera — is
  consistently darker than the frame average. The camera meters for the room.
- `hf_noise` is ~0.001: a soft, low-noise source. MJPEG at quality ~70 plus a
  fixed-focus lens has already removed the detail that denoising would target.
- `sharpness` is under 0.001, i.e. effectively defocused. Depth-of-field effects
  have little to work with; see `docs/web/pairs/photo-bokeh.json`.

Together these say: the useful work on this source is **tone and subject
exposure**, not denoise or bokeh.

## Regenerating

```bash
photolab corpus tests/fixtures/corpus --shots frontal --settle 2.0
photolab measure tests/fixtures/corpus/
```

Keep the files as PNG: they are the reference input, and a lossy re-encode on
top of the driver's JPEG would change what is being measured.
