# Reference captures

Candidates for the sharp reference that restorer benchmarking needs
(org-qfvh.2.2). A reference is the image a restorer is judged against, so it
must be sharper than anything the degradation ladder produces — otherwise the
ladder blurs detail that was never there, and every restorer scores against
the webcam's own softness.

## `webcam-book-2026-12-04.png` — webcam, book in frame. NOT a reference.

Captured 2026-12-04 from `/dev/video0` at 1920x1080, MJPG, manual exposure
2000 (this camera's ceiling), 15 frames discarded so the exposure change
landed. A book with text is in the lower-left of the frame.

Full frame measurements:

| metric | value |
|---|---|
| mean luma | 0.138 |
| median luma | 0.134 |
| p99 | 0.352 |
| clipped | 0.0010 |
| sharpness | 0.00017 |

It is **too dark and too soft**. 93.7% of pixels sit below level 72 of 255,
and p99 is 0.35, so most of the frame is in shadow. The book is brightest in
the lower-left tile (mean 0.28, sharpness 0.0010 — 6x the frame average), which
is what `webcam-book-crop.png` contains.

### Why it cannot serve, measured rather than assumed

The crop (480x368) does show text-like structure: value range 229, Laplacian
std 8.2, row-variance periodicity 0.57 (the periodic peaks of text lines). Its
contrast-normalised Laplacian (2.21) even beats the phone photo's (1.26), which
is misleading — text is intrinsically high-frequency content, a wet leaf is
smooth, so the comparison says nothing about sharpness.

The test that does say something is how much detail survives further blurring:

| applied blur | Laplacian variance | retained |
|---|---|---|
| none | 67.2 | 100% |
| sigma 0.8 | 13.0 | **19%** |
| sigma 1.5 | 3.1 | 5% |
| sigma 2.5 | 0.7 | 1% |

Detail collapses to 19% at the ladder's *first* rung. The webcam's native
softness is already at or past σ0.8, so using this as a reference would mean
degrading an image that is already degraded, and then measuring how well a
restorer undoes blur that is partly the camera's own.

**Verdict: keep as a portrait/content fixture, not as a reference.** It is
still useful — it is a real frame with the same device and room as the
corpus, and the book gives text content the corpus lacked.

## `webcam-book-lit-2026-12-04.png` — same book, better lighting. Also NOT a reference.

Captured after raising `CAP_PROP_BRIGHTNESS` from 128 to 200, exposure still
2000, saturation 64, **`CAP_PROP_SHARPNESS` left at its native 3**, best of a
6-frame burst. The point of the exercise was to test whether the previous
frame's problem was light or optics.

It is much better *exposed*:

| metric | dim frame | lit frame |
|---|---|---|
| frame mean | 42.8 | **112.0** |
| frame p99 | 87.0 | 170.0 |
| clipped (>=254) | 0.00% | 0.00% |
| book crop mean | 70.0 | **134.0** |

The first attempt looked like it had failed, because the book crop's raw
Laplacian variance *fell* (67.7 -> 53.8) as the frame got brighter. That is a
measurement artefact, and the histogram shows why: in the dim frame 56% of the
crop sat in the darkest bin, crushed against zero, which inflates variance. The
lit frame spreads evenly over levels 96-160. Contrast-normalised detail is
actually higher in the lit frame (9.01 vs 7.20).

### But sharpness did not improve

| applied blur | retained (dim) | retained (lit) |
|---|---|---|
| none | 100% | 100% |
| sigma 0.8 | 19% | **17%** |
| sigma 1.5 | 5% | 4% |

Same collapse at the ladder's first rung. **The blur was never a lighting
problem.** Lighting fixed exposure; it did not add resolving power. This is the
answer to "try better light first": tried, measured, does not help.

## A tempting fix that has to be refused: in-camera sharpening

The camera exposes `CAP_PROP_SHARPNESS`, and it works — at identical brightness
(150), the book crop's Laplacian variance roughly doubles:

| sharpness | lapvar | contrast-normalised |
|---|---|---|
| 3 (native) | 51.0 | 1.96 |
| 128 | 90.2 | 3.44 |
| 255 | 92.5 | 3.53 |

It is *not* simple noise amplification: a mid-tone patch has the same std at
all three settings (2.41, 2.37, 2.37), so it is genuine edge enhancement
rather than gain. It is still unusable here. A reference has to be optical,
and a sharpened frame contains contrast the lens never resolved — degrading it
and asking a restorer to recover it would measure the restorer against
manufactured detail, which is the one thing this benchmark exists to avoid.
So the lit capture was taken with sharpness at its native 3, and the higher
sharpness numbers above are recorded as a rejected option rather than a result.

## What a usable reference needs

* A camera that is actually sharp — a phone, not this webcam (the webcam
  cannot reach it: `tests/fixtures/corpus/README.md` records that its
  sensitivity tops out around mean luma 0.21).
* Text, foliage, or a consented face.
* Exposure locked, so it is well-lit rather than the darkest thing in the room.
* Immovable subject: it must survive repeat capture without registration work.

Until one exists, `recovery_score()` in `degrade.py` has no ground truth and
the restorer comparison (org-qfvh.5) cannot be run honestly.

Testing history, so this is not repeated:

1. **Webcam, dim** (exposure 2000, brightness 128) — too dark, 93.7% of pixels
   below level 72. Not a reference.
2. **Webcam, lit** (exposure 2000, brightness 200) — well exposed (mean 112,
   no clipping), and the detail-retention test is unchanged at 17% vs 19%.
   Lighting fixed brightness, not sharpness.
3. **In-camera sharpening** — doubles measured detail, rejected because it is
   manufactured edge contrast rather than optical detail.

The conclusion after two attempts is that **no capture from this webcam can be
the reference**, for a reason lighting cannot reach. A different device
(phone) is required.
