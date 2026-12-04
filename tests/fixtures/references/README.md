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

## What a usable reference needs

* A camera that is actually sharp — a phone, not this webcam (the webcam
  cannot reach it: `tests/fixtures/corpus/README.md` records that its
  sensitivity tops out around mean luma 0.21).
* Text, foliage, or a consented face.
* Exposure locked, so it is well-lit rather than the darkest thing in the room.
* Immovable subject: it must survive repeat capture without registration work.

Until one exists, `recovery_score()` in `degrade.py` has no ground truth and
the restorer comparison (org-qfvh.5) cannot be run honestly.
