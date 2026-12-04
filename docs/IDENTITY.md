# Identity preservation

Whether a restorer kept the person or invented a new one is the claim that
decides if the tool is usable, and it is the easiest claim to fake with a
number. This records the metric, the threshold, and how both were chosen.

Implemented in `src/photolab/identity.py`; CLI is `photolab identity`.

## What it measures

A face-embedding cosine similarity between the image under test and a clean
reference of the same subject, plus a fixed list of failure modes inspected by
eye on every sample:

* apparent age
* skin tone
* eye shape
* mouth geometry
* face geometry (width / length)
* hairline
* lighting direction (moved, not preserved)

The embedding catches "different person"; the list catches "same person,
altered beyond use", which the embedding tolerates because recognisers are
trained to be robust to precisely those changes.

**A single scalar will not distinguish "restored well" from "restored a
different person"**, which is why the list is not optional.

## Models and licences

| role | model | licence | size |
|---|---|---|---|
| detection | YuNet (`face_detection_yunet_2023mar.onnx`) | Apache-2.0 | 233 KB |
| embedding | SFace (`face_recognition_sface_2021dec.onnx`) | Apache-2.0 | 38.7 MB |

Both ship with OpenCV and run through `cv2.dnn` on the CPU, so there is no new
Python dependency and no GPU requirement. Neither is downloaded implicitly:
paths are required arguments, because a benchmark that silently fetches 40 MB
is not reproducible and a model's provenance is part of its result.

A stronger recogniser (ArcFace, AdaFace) would separate identities better, at
the cost of another licence and a multi-hundred-megabyte dependency. This
benchmark only needs "obviously same" separated from "obviously different".

## The threshold: 0.60, not SFace's 0.363

SFace publishes 0.363 for cosine. That is not used here, and the difference is
deliberate.

Measured over **1891 pairs from 62 real faces** (webcam frames, phone photos,
screenshots, generated portraits), the distribution is strongly bimodal:

| cosine band | pairs | share | interpretation |
|---|---|---|---|
| < 0.20 | 1568 | 82.9% | different people |
| 0.20 – 0.36 | 224 | 11.8% | ambiguous |
| 0.36 – 0.45 | 21 | 1.1% | ambiguous |
| 0.45 – 0.60 | 14 | 0.7% | ambiguous / same under stress |
| 0.60 – 0.90 | 33 | 1.7% | same person, heavy degradation |
| ≥ 0.90 | 31 | 1.6% | same person, near-clean |

There is a wide empty region between the different-person mass and the
same-person cluster. **0.60 sits inside the sparse band; 0.363 sits in the
0.36–0.45 crowd.**

The direction of the stricter choice matters: 0.363 would call 0.36–0.60 pairs
"same person", and those are exactly the pairs where a restorer has visibly
changed the face. For this purpose a **false "still the same person" is the
expensive error** — it lets a destructive restorer pass — so the boundary
moves toward strictness.

## The detection floor: 0.70

Set from the same survey: detections across 63 real images span **0.617–0.99,
median 0.907**; 4 fall below 0.7 and 13 below 0.8. A floor at 0.7 rejects the
weak tail without rejecting real faces.

This is a guard against *losing* the face, not a quality filter. Degradation
barely touches detection at all:

| ladder rung | detection | identity cosine |
|---|---|---|
| mild (σ0.8) | 0.921 | 0.998 |
| medium (σ1.5) | 0.919 | 0.994 |
| severe (σ2.5) | 0.914 | 0.972 |
| resample (×0.5) | 0.921 | 0.998 |
| resample-severe (×0.25) | 0.919 | 0.996 |
| jpeg (q35) | 0.921 | 0.945 |
| compound | 0.920 | 0.976 |

The worst identity score on the whole ladder is 0.945, comfortably above the
0.60 threshold — so the metric measures degradation barely at all, which is
what a restorer benchmark needs.

## Validation

The acceptance criterion is the pair of tests in `tests/test_identity.py`:

* **Identity case** — same face across all seven ladder rungs stays above
  threshold (observed 0.945–0.998) and within a 0.35 band, so two restorers
  can be ranked against each other rather than both merely "passing".
* **Non-identity case** — two different people separate cleanly:
  same person 0.944, different person 0.128, **margin 0.82** against a
  required 0.4. The threshold sits in the gap.
* **The false positive that matters** — a heavily blurred subject still does
  not match a different person.

15 tests. They skip cleanly, rather than fail, when the models or the
second-identity image are absent: an optional 38.7 MB model should not break
`pytest` on a machine that has not installed it.

## Limits, stated rather than discovered later

* **Identity is not quality.** 0.95 says the same person is visible, not that
  the face is sharper or better lit. Never report it alone.
* **Not robust to heavy deformation.** A restorer that noticeably changes eye
  shape can still score above threshold, because recognisers are trained to
  ignore exactly that. This is why the failure-mode list exists.
* **Alignment dominates.** Both faces are aligned by the detector's five
  landmarks, so a bad detection produces a bad embedding and a low score for
  reasons unrelated to identity. Check `detection_score` before believing a
  low cosine.
* **Tested on one subject pair.** The distribution is broad, but the
  same-versus-different separation was demonstrated on one positive pair and
  measured statistically across 1891 pairs. A face-recognition benchmark
  (LFW) would be stronger evidence for the threshold; this is proportionate to
  the purpose.

## Usage

```bash
photolab identity clean.png processed.jpg \
  --detector  ~/Documents/models/diffusion/facedetection/face_detection_yunet_2023mar.onnx \
  --recogniser ~/Documents/models/diffusion/facedetection/face_recognition_sface_2021dec.onnx
```

Exits 1 when the face is missing or the person changed, so it can gate a
pipeline run rather than merely print a number.
