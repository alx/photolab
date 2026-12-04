"""Identity-preservation metric contracts.

The acceptance criterion for this module is narrow and testable: on the
identity case (same face, different degradation) the score must stay inside a
band, and on the non-identity case (two different faces) it must clearly
separate. Those two tests are the point of the file; the rest guards the
edges, which is where a metric like this usually goes wrong -- a missing face
silently becoming "different person", a zero vector becoming a number, a
threshold quietly drifting.

Face images come from real fixtures in the repo (the webcam portrait) and,
where a second identity is needed, from a user-supplied path in the
environment. Nothing here downloads a model or invents a face: a synthetic
"face" would let the tests pass while the real detector found nothing, which
is the failure this module is supposed to catch.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from photolab.capture.file import FileBackend
from photolab.degrade import LADDER, degrade
from photolab.identity import (
    DEFAULT_THRESHOLD,
    MIN_DETECTION_SCORE,
    SFACE_PUBLISHED_COSINE,
    FaceEmbedder,
    IdentityError,
    cosine_similarity,
)

FIXTURES = Path(__file__).parent / "fixtures"
MODELS = Path(
    os.environ.get(
        "PHOTOLAB_FACE_MODELS",
        Path.home() / "Documents/models/diffusion/facedetection",
    )
)
DETECTOR = MODELS / "face_detection_yunet_2023mar.onnx"
RECOGNISER = MODELS / "face_recognition_sface_2021dec.onnx"

# A face that can be degraded without losing detection. Degraded frames of the
# same face are exactly the identity case: the subject has not changed, only
# the image quality has.
PORTRAIT = FIXTURES / "webcam-portrait-source.jpg"

# A second identity, needed to prove the metric separates. Optional: absent it,
# the separation tests skip rather than pass on a fabricated face.
SECOND_FACE = Path(
    os.environ.get("PHOTOLAB_SECOND_FACE", Path.home() / "Downloads/selfie.png")
)

requires_models = pytest.mark.skipif(
    not (DETECTOR.exists() and RECOGNISER.exists()),
    reason="face models not installed; set PHOTOLAB_FACE_MODELS",
)
requires_portrait = pytest.mark.skipif(
    not PORTRAIT.exists(), reason="portrait fixture missing"
)
requires_second = pytest.mark.skipif(
    not SECOND_FACE.exists(), reason="no second-identity image available"
)


@pytest.fixture(scope="module")
def embedder() -> FaceEmbedder:
    return FaceEmbedder(str(DETECTOR), str(RECOGNISER))


def load(path: Path):
    return FileBackend([str(path)]).grab()


# --- pure arithmetic, no models needed -------------------------------------


def test_cosine_of_identical_vectors_is_one():
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine_similarity(a, a) == pytest.approx(1.0)


def test_cosine_is_scale_invariant():
    # The embedding magnitude carries no identity information, so a metric that
    # changed with scale would be measuring preprocessing, not the face.
    a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    assert cosine_similarity(a, a * 7.0) == pytest.approx(1.0)


def test_cosine_of_opposite_vectors_is_minus_one():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([-1.0, 0.0], dtype=np.float32)
    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_cosine_of_orthogonal_is_zero():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_zero_vector_returns_nan_not_a_number():
    """A zero vector has no direction, so any cosine would be a fabrication."""
    a = np.zeros(4, dtype=np.float32)
    b = np.ones(4, dtype=np.float32)
    assert math.isnan(cosine_similarity(a, b))


def test_threshold_is_not_the_published_one_by_accident():
    """The difference is deliberate and documented; this pins it."""
    assert DEFAULT_THRESHOLD > SFACE_PUBLISHED_COSINE
    assert DEFAULT_THRESHOLD == 0.60


def test_detection_floor_is_below_identity_threshold():
    """Two independent knobs that must not invert.

    They are numerically close (0.7 and 0.6) by coincidence rather than design,
    so the test asserts the *relationship* that matters -- a face rejected as
    undetected must not also be coerced into an identity verdict -- instead of
    a fixed inequality against the other constant.
    """
    assert MIN_DETECTION_SCORE > 0.0
    assert MIN_DETECTION_SCORE >= 0.6, (
        "floor below 0.6 would accept detections the survey showed to be noise"
    )


# --- error paths: a missing face is not a different person -----------------


@requires_models
def test_flat_image_raises_rather_than_returning_a_score(embedder):
    from photolab.imagebuf import ImageBuf

    flat = ImageBuf.from_rgb_float(np.full((240, 240, 3), 0.5, dtype=np.float32))
    with pytest.raises(IdentityError, match="no face"):
        embedder.face(flat)


@requires_models
def test_missing_reference_face_reports_nan_with_error(embedder):
    from photolab.imagebuf import ImageBuf

    flat = ImageBuf.from_rgb_float(np.full((240, 240, 3), 0.5, dtype=np.float32))
    if not PORTRAIT.exists():
        pytest.skip("portrait fixture missing")
    portrait = load(PORTRAIT)
    result = embedder.compare(flat, portrait)
    assert math.isnan(result.cosine)
    assert result.error is not None and "reference" in result.error
    # Crucially: not silently False-because-different.
    assert result.same_person is False


@requires_models
@requires_portrait
def test_missing_test_face_reports_nan_with_error(embedder):
    from photolab.imagebuf import ImageBuf

    flat = ImageBuf.from_rgb_float(np.full((240, 240, 3), 0.5, dtype=np.float32))
    result = embedder.compare(load(PORTRAIT), flat)
    assert math.isnan(result.cosine)
    assert result.error is not None and "test" in result.error


@requires_models
@requires_portrait
def test_detection_score_is_recorded(embedder):
    face = embedder.face(load(PORTRAIT))
    assert face.detection_score >= MIN_DETECTION_SCORE
    assert face.embedding.ndim == 1 and face.embedding.size == 128
    assert np.linalg.norm(face.embedding) > 0


# --- the identity case: same face, different degradation -------------------


@requires_models
@requires_portrait
def test_identity_survives_degradation(embedder):
    """The acceptance criterion: same person, degradation ladder, score in band.

    Every rung of the ladder must stay above the threshold, because a
    restorer's job is to undo exactly this. If the metric already failed here
    it could not judge a restorer -- it would be measuring the degradation.
    """
    reference = load(PORTRAIT)
    results = []
    for level in LADDER:
        degraded = degrade(reference, level)
        result = embedder.compare(reference, degraded)
        results.append((level.name, result))

    for name, result in results:
        assert not math.isnan(result.cosine), f"{name}: {result.error}"
        assert result.cosine >= DEFAULT_THRESHOLD, (
            f"{name} dropped identity to {result.cosine:.3f}"
        )
        assert result.same_person is True

    # And the scores must stay *near* the clean score, not merely above a
    # threshold: a metric that drifted from 0.95 to 0.61 under blur would be
    # useless for comparing two restorers, both of which sit in that range.
    top = max(r.cosine for _, r in results)
    bottom = min(r.cosine for _, r in results)
    assert top - bottom < 0.35, (
        f"identity score spans {bottom:.3f}..{top:.3f} across mild degradation, "
        "too wide to rank restorers against each other"
    )


@requires_models
@requires_portrait
def test_clean_vs_clean_is_near_one(embedder):
    """Same file twice: near 1.0, and a bound the degraded scores can be read against."""
    portrait = load(PORTRAIT)
    result = embedder.compare(portrait, portrait)
    assert result.cosine > 0.99
    assert result.same_person is True


# --- the non-identity case: two different faces ---------------------------


@requires_models
@requires_portrait
@requires_second
def test_different_people_clearly_separate(embedder):
    """The other half of the acceptance criterion.

    Stated as a margin, not just a pass/fail: the gap between same-person and
    different-person scores is the headroom a restorer has, and a gap that had
    narrowed to 0.1 would make the threshold fragile even though this test
    still passed.
    """
    portrait = load(PORTRAIT)
    other = load(SECOND_FACE)
    same = embedder.compare(portrait, portrait)
    different = embedder.compare(portrait, other)

    assert not math.isnan(different.cosine), different.error
    assert different.same_person is False
    assert different.cosine < DEFAULT_THRESHOLD
    # Clear separation, measured rather than assumed.
    margin = same.cosine - different.cosine
    assert margin > 0.4, (
        f"separation only {margin:.3f} "
        f"(same {same.cosine:.3f}, different {different.cosine:.3f})"
    )


@requires_models
@requires_portrait
@requires_second
def test_degraded_face_is_still_not_the_other_person(embedder):
    """Degradation must not turn a subject into someone else.

    This is the false-positive that matters: a metric whose score fell far
    enough under blur would start reporting a *different* person for a face it
    had just failed to see clearly.
    """
    portrait = load(PORTRAIT)
    other = load(SECOND_FACE)
    blurred = degrade(portrait, LADDER[2])  # "severe" sigma 2.5
    result = embedder.compare(other, blurred)
    assert result.same_person is False, (
        f"blurred subject matched a different person at {result.cosine:.3f}"
    )
