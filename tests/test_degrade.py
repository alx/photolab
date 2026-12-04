"""Degradation ladder contracts.

The ladder exists to give a restorer a question with a known answer, so the
tests check that it actually removes known detail in a known order, and that
the score does not invent numbers when variance is small.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from photolab.degrade import (
    LADDER,
    Degradation,
    build_ladder,
    degrade,
    recovery_score,
    ssim,
)
from photolab.imagebuf import ImageBuf


def textured(size: int = 128, seed: int = 0) -> ImageBuf:
    """Something with real structure, not noise: a grid of edges and dots."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size, 3), np.float32)
    for i in range(0, size, 16):
        img[i:i + 2, :, :] = 0.85
        img[:, i:i + 2, :] = 0.7
    for _ in range(40):
        y, x = rng.integers(8, size - 8, 2)
        cv2.circle(img, (int(x), int(y)), 3, (0.2, 0.9, 0.3), -1)
    return ImageBuf.from_rgb_float(img)


def sharpness(buf: ImageBuf) -> float:
    g = buf.data.mean(axis=2)
    return float(cv2.Laplacian(g.astype(np.float32), cv2.CV_32F).var())


# -- SSIM -------------------------------------------------------------------

def test_ssim_of_an_image_with_itself_is_one():
    a = textured().data.mean(axis=2)
    assert ssim(a, a) == pytest.approx(1.0, abs=1e-6)


def test_ssim_falls_as_images_diverge():
    a = textured().data.mean(axis=2)
    rng = np.random.default_rng(1)
    close = np.clip(a + rng.normal(0, 0.01, a.shape), 0, 1).astype(np.float32)
    far = np.clip(a + rng.normal(0, 0.2, a.shape), 0, 1).astype(np.float32)
    assert ssim(a, a) > ssim(a, close) > ssim(a, far)


def test_ssim_never_goes_wildly_out_of_range():
    """Regression: a float32 summed-area table gave negative variance for ~18%
    of pixels on a real photograph, making the denominator negative and
    returning values like -1.5e7. SSIM must stay in [-1, 1].
    """
    rng = np.random.default_rng(0)
    for _ in range(5):
        a = rng.random((96, 96))
        b = rng.random((96, 96))
        s = ssim(a, b)
        assert -1.0 <= s <= 1.0, s


def test_ssim_on_a_flat_patch_is_stable():
    """A uniform patch has zero variance; the C1/C2 constants exist so this
    does not divide by zero."""
    flat = np.full((32, 32), 0.5, np.float32)
    assert ssim(flat, flat) == pytest.approx(1.0, abs=1e-5)
    brighter = np.full((32, 32), 0.9, np.float32)
    assert 0.0 <= ssim(flat, brighter) <= 1.0


# -- degradation ------------------------------------------------------------

@pytest.mark.parametrize("level", [lv for lv in LADDER if lv.sigma])
def test_blur_levels_remove_detail_monotonically(level):
    clean = textured()
    out = degrade(clean, level)
    assert sharpness(out) < sharpness(clean), "blur did not remove detail"


def test_stronger_blur_removes_more():
    clean = textured()
    mild = sharpness(degrade(clean, Degradation("a", sigma=0.8)))
    severe = sharpness(degrade(clean, Degradation("b", sigma=2.5)))
    assert severe < mild < sharpness(clean)


def test_downscale_levels_remove_detail():
    clean = textured()
    out = degrade(clean, Degradation("half", scale=0.5))
    assert sharpness(out) < sharpness(clean)


def test_degrade_stays_in_range_and_shape():
    clean = textured()
    for level in LADDER:
        out = degrade(clean, level)
        assert out.shape == clean.shape
        assert out.data.min() >= 0.0 and out.data.max() <= 1.0
        assert np.isfinite(out.data).all()


def test_degrade_records_which_level_was_applied():
    """A result must never be compared against a differently degraded sample."""
    out = degrade(textured(), Degradation("mild", sigma=0.8))
    assert out.meta["degradation"] == "mild"
    assert "sigma=0.8" in out.meta["degradation_detail"]


def test_degrade_does_not_mutate_the_clean_input():
    clean = textured()
    before = clean.data.copy()
    degrade(clean, Degradation("severe", sigma=2.5))
    assert np.array_equal(clean.data, before)


def test_compound_level_is_not_the_same_as_any_single_step():
    """Order matters: blur-then-downscale is not downscale-then-blur, because
    the second resample averages the blur away. The ladder records the order
    it used for exactly this reason."""
    clean = textured()
    compound = degrade(clean, Degradation("c", sigma=1.2, scale=0.5))
    blur_only = degrade(clean, Degradation("b", sigma=1.2))
    scale_only = degrade(clean, Degradation("s", scale=0.5))
    assert not np.allclose(compound.data, blur_only.data)
    assert not np.allclose(compound.data, scale_only.data)


def test_ladder_writes_clean_and_every_rung(tmp_path):
    written = build_ladder(textured(), tmp_path, levels=LADDER[:3])
    assert written["clean"].is_file()
    assert len(written) == 4
    for path in written.values():
        assert path.suffix == ".png", "JPEG would add uncontrolled compression"


def test_unknown_degradation_is_impossible_because_levels_are_named():
    """Levels carry a name, so a stored result cannot be ambiguous."""
    assert all(lv.name for lv in LADDER)
    assert len({lv.name for lv in LADDER}) == len(LADDER)


# -- recovery score ---------------------------------------------------------

def test_recovery_score_is_zero_when_nothing_changes():
    clean = textured()
    damaged = degrade(clean, Degradation("mild", sigma=0.8))
    # "restored" == damaged: the gap is not closed at all.
    r = recovery_score(clean, damaged, damaged)
    assert r["gap_closed"] == pytest.approx(0.0, abs=1e-6)


def test_recovery_score_is_one_for_a_perfect_restore():
    clean = textured()
    damaged = degrade(clean, Degradation("mild", sigma=0.8))
    r = recovery_score(clean, damaged, clean)
    assert r["gap_closed"] == pytest.approx(1.0, abs=1e-6)


def test_similarity_scores_cannot_detect_invention():
    """A documented LIMIT, not a feature: SSIM is bounded at 1.0, so a model
    that hallucinates crisp texture cannot score above a perfect restore.

    Adding detail to the clean reference only ever moves away from it, so
    `gap_closed` approaches 1.0 from below and never exceeds it. Beat-the-
    reference inventiveness is therefore invisible to this score.

    This is why org-qfvh.3 (identity preservation) exists: catching invented
    detail needs a metric that knows what the face should look like, not one
    that measures agreement with a reference image.
    """
    clean = textured()
    damaged = degrade(clean, Degradation("severe", sigma=2.5))
    rng = np.random.default_rng(7)
    extra = rng.normal(0, 0.02, clean.data.shape).astype(np.float32)
    invented = ImageBuf.from_rgb_float(np.clip(clean.data + extra, 0, 1).astype(np.float32))

    r = recovery_score(clean, damaged, invented)
    assert 0.9 < r["gap_closed"] <= 1.0, r
    assert r["gap_closed"] < recovery_score(clean, damaged, clean)["gap_closed"]


def test_recovery_score_cannot_be_used_as_the_only_quality_measure():
    """The score separates 'did nothing' from 'restored', which is all it
    claims. Two very different restorations can share a score."""
    clean = textured()
    damaged = degrade(clean, Degradation("medium", sigma=1.5))
    honest = recovery_score(clean, damaged, clean)
    # A plausible but wrong restoration: the clean reference with a shifted tone.
    shifted = ImageBuf.from_rgb_float(
        np.clip(clean.data * 1.05, 0, 1).astype(np.float32)
    )
    plausible = recovery_score(clean, damaged, shifted)
    assert plausible["gap_closed"] < honest["gap_closed"]
    assert plausible["gap_closed"] > 0.0, "a near-miss still scores above doing nothing"


def test_recovery_score_reports_both_endpoints():
    clean = textured()
    damaged = degrade(clean, Degradation("medium", sigma=1.5))
    r = recovery_score(clean, damaged, clean)
    assert 0.0 <= r["ssim_damaged"] < r["ssim_restored"] <= 1.0
