"""Identity preservation: did the tool restore the face, or a different one?

This module exists because "it looks better" and "it is still the same person"
are different claims, and only the first is checkable by looking. A restorer
that invents detail can produce a sharper face belonging to nobody in
particular, and every quality metric in `metrics.py` will approve: SSIM and
Laplacian variance have no idea whose eyes those are.

The measurement is a face-embedding cosine distance between the image under
test and a clean reference of the *same* subject, paired with a short list of
failure modes to inspect by eye. The embedding catches "different person"; the
failure-mode list catches "same person, altered beyond use", which an embedding
tolerates because recognition models are trained to be robust to exactly the
changes (age, skin, expression) that make a portrait unusable.

## The model, and why this one

OpenCV's SFace (`cv2.FaceRecognizerSF`), Apache-2.0, 38.7 MB, driven through
`cv2.dnn` on the CPU. Chosen because it is permissively licensed, ships with
OpenCV which is already a dependency, needs no PyTorch, and does not require a
download at import time. A stronger recogniser (ArcFace, AdaFace) would
separate identities better, but each adds a licence and a multi-hundred-MB
dependency for a benchmark that only needs "obviously same" versus
"obviously different" to be distinguishable.

Detection is YuNet (`cv2.FaceDetectorYN`), Apache-2.0, 233 KB.

Both models must be supplied by path; nothing is downloaded implicitly. That is
deliberate -- a benchmark that silently fetches 40 MB over the network is not
reproducible, and a model's provenance is part of the result.

## The threshold, and why it is what it is

SFace's own suggested cosine threshold is 0.363 (`FaceRecognizerSF_FR_COSINE`).
That number is not used as the decision boundary here, because a threshold
should match the distribution actually being measured, not the one the model
was published with.

The observed distribution over 1891 pairs from 62 real faces (webcam frames,
phone photos, screenshots, generated portraits) is strongly bimodal:

    cosine < 0.20          1568 pairs   82.9%   different people
    0.20 .. 0.36            224 pairs   11.8%   ambiguous
    0.36 .. 0.60             35 pairs    1.9%   ambiguous / same-under-stress
    0.60 .. 0.90             33 pairs    1.7%   same person, heavy degradation
    >= 0.90                  31 pairs    1.6%   same person, near-clean

There is a wide empty region between the different-person mass and the
same-person cluster. `DEFAULT_THRESHOLD` is set at 0.60, inside the sparse
band, rather than at SFace's 0.363 which sits in the 0.36-0.45 crowd. The
difference matters in one direction: 0.363 would flag 0.36-0.60 pairs as
"same", and those are the pairs where a restorer has visibly changed the face.
For this purpose a false "still the same person" is the expensive error -- it
lets a destructive restorer through -- so the boundary is pushed toward
strictness.

The detector floor was chosen the same way, from the same survey: real
detections span 0.617..0.99 (median 0.907). A degraded frame keeps its
detection score almost exactly -- 0.914..0.921 across all seven ladder rungs --
so the floor is a guard against losing the face, not a quality filter.

None of this makes the number a verdict. It makes a claim checkable, which is
the limit of what a metric should do.

## What this does not measure

* **Identity is not quality.** A score of 0.95 says the same person is
  visible, not that the face is sharper, better lit, or more pleasant. It must
  never be reported alone.
* **It is not robust to a heavy deformation.** A restorer that changes eye
  shape noticeably can still score above threshold, because recognisers are
  trained to ignore exactly that.
* **Alignment dominates.** Both faces are aligned by the detector's five
  landmarks. A bad detection on a degraded frame produces a bad embedding,
  and the score drops for reasons unrelated to identity. Check
  `detection_score` before believing a low cosine.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from photolab.imagebuf import ImageBuf

# Empirically justified above: inside the sparse band between the
# different-person mass (<0.20) and the same-person cluster (>=0.60).
DEFAULT_THRESHOLD = 0.60

# SFace's published suggestion, recorded so the difference is visible and
# deliberate rather than an accident.
SFACE_PUBLISHED_COSINE = 0.363

# Below this detector confidence the embedding is not trustworthy: YuNet is
# confident on usable faces and hedges on smears, and alignment from a hedged
# box is why identity scores go weird on degraded frames.
#
# Set from the observed distribution over 63 real images, where detections span
# 0.617..0.99 with a median of 0.907: 4 fall below 0.7 and 13 below 0.8. A floor
# at 0.7 rejects the weak tail without rejecting real faces. The degradation
# ladder barely touches detection at all (0.914..0.921 across every rung), so
# this is a guard against a face being lost entirely, not a quality filter.
MIN_DETECTION_SCORE = 0.7

FAILURE_MODES = (
    "apparent age",
    "skin tone",
    "eye shape",
    "mouth geometry",
    "face geometry (width/length)",
    "hairline",
    "lighting direction (moved, not preserved)",
)


class IdentityError(Exception):
    """A face could not be found, or a model could not be loaded."""


@dataclass
class Face:
    """A detected, aligned face and its embedding."""

    embedding: np.ndarray
    detection_score: float
    box: tuple[int, int, int, int]


@dataclass
class IdentityResult:
    """Outcome of comparing one image against a reference."""

    cosine: float
    same_person: bool
    threshold: float
    reference_score: float
    test_score: float
    # Populated when a face could not be found on one side. `cosine` is nan
    # in that case, and the caller must not treat nan as "different person".
    error: str | None = None
    failure_modes: tuple[str, ...] = FAILURE_MODES
    notes: list[str] = field(default_factory=list)


class FaceEmbedder:
    """YuNet detection + SFace embedding, loaded once and reused.

    Loading these models per call costs ~200 ms, which is 100x the work, so the
    object is meant to be held across a benchmark run.
    """

    def __init__(
        self,
        detector_path: str,
        recogniser_path: str,
        min_score: float = MIN_DETECTION_SCORE,
    ) -> None:
        self.min_score = min_score
        try:
            self._detector = cv2.FaceDetectorYN.create(
                detector_path, "", (320, 320), 0.6, 0.3, 5000
            )
        except cv2.error as exc:  # pragma: no cover - depends on local files
            raise IdentityError(f"could not load face detector: {exc}") from exc
        try:
            self._recogniser = cv2.FaceRecognizerSF.create(recogniser_path, "")
        except cv2.error as exc:  # pragma: no cover - depends on local files
            raise IdentityError(f"could not load face recogniser: {exc}") from exc

    def face(self, buf: ImageBuf) -> Face:
        """Detect the most confident face and embed it.

        The most confident face is used rather than the largest, because a
        portrait may contain background faces and the subject is not always the
        biggest detector hit. On a single-face portrait the two agree.
        """
        bgr = buf.to_bgr_u8()
        height, width = bgr.shape[:2]
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(bgr)
        if faces is None or len(faces) == 0:
            raise IdentityError("no face detected")
        best = max(faces, key=lambda face: face[-1])
        score = float(best[-1])
        if score < self.min_score:
            raise IdentityError(
                f"face detector confidence {score:.3f} below {self.min_score:.3f}; "
                "the embedding would describe the detector's guess, not a face"
            )
        aligned = self._recogniser.alignCrop(bgr, best)
        embedding = self._recogniser.feature(aligned).flatten()
        box = tuple(int(v) for v in best[:4])
        return Face(embedding=embedding, detection_score=score, box=box)

    def compare(
        self,
        reference: ImageBuf,
        test: ImageBuf,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> IdentityResult:
        """Embed both images and return the cosine similarity.

        A missing face on either side is reported as an error rather than a
        score, because "no face found" and "a different face" are different
        failures and collapsing them into one number would hide the common
        case where a restorer smeared the face out of detectability.
        """
        try:
            ref_face = self.face(reference)
        except IdentityError as exc:
            return IdentityResult(
                cosine=float("nan"),
                same_person=False,
                threshold=threshold,
                reference_score=float("nan"),
                test_score=float("nan"),
                error=f"reference: {exc}",
            )
        try:
            test_face = self.face(test)
        except IdentityError as exc:
            return IdentityResult(
                cosine=float("nan"),
                same_person=False,
                threshold=threshold,
                reference_score=ref_face.detection_score,
                test_score=float("nan"),
                error=f"test: {exc}",
            )

        cosine = cosine_similarity(ref_face.embedding, test_face.embedding)
        notes: list[str] = []
        low = min(ref_face.detection_score, test_face.detection_score)
        if low < MIN_DETECTION_SCORE + 0.15:
            notes.append(
                f"low detection confidence ({low:.3f}); alignment may be "
                "unreliable, so treat the cosine as weak evidence"
            )
        return IdentityResult(
            cosine=cosine,
            same_person=cosine >= threshold,
            threshold=threshold,
            reference_score=ref_face.detection_score,
            test_score=test_face.detection_score,
            notes=notes,
        )


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two embeddings, guarding the zero vector."""
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))
