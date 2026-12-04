"""The metrics must mean what they claim.

Two of these tests are regressions from running the harness on a real webcam
frame: `hf_noise` reported 0.0 because the "flattest" tile was a blown-out
white corner with an exactly-zero Laplacian. A metric that silently returns
zero is worse than no metric, so both failure modes are pinned.
"""

from __future__ import annotations

import numpy as np
import pytest

from photolab.imagebuf import ImageBuf
from photolab.metrics import compare, measure, noise_sigma


def solid(value: float, h: int = 96, w: int = 128) -> ImageBuf:
    return ImageBuf.from_rgb_float(np.full((h, w, 3), value, dtype=np.float32))


def noisy(value: float = 0.5, sigma: float = 0.02, seed: int = 0,
          h: int = 96, w: int = 128) -> ImageBuf:
    rng = np.random.default_rng(seed)
    data = value + rng.normal(0.0, sigma, (h, w, 3)).astype(np.float32)
    return ImageBuf.from_rgb_float(np.clip(data, 0.0, 1.0))


# -- basic measurements -----------------------------------------------------

def test_measure_reports_geometry_and_luma():
    m = measure(solid(0.4))
    assert (m.width, m.height) == (128, 96)
    assert m.mean_luma == pytest.approx(0.4, abs=1e-3)
    assert m.contrast == pytest.approx(0.0, abs=1e-3)


def test_noise_metric_grows_with_noise():
    quiet = measure(noisy(sigma=0.005))
    loud = measure(noisy(sigma=0.04))
    assert loud.hf_noise > quiet.hf_noise * 3, (quiet.hf_noise, loud.hf_noise)


def test_noise_metric_is_not_fooled_by_a_blown_out_corner():
    """Regression: the least-textured tile was a uniform 0.98 wall, whose
    Laplacian is exactly zero, so noise was reported as 0.0."""
    buf = noisy(sigma=0.02)
    data = buf.data.copy()
    data[:40, :40] = 0.999          # a uniform near-white corner
    data[-40:, -40:] = 0.0          # and a pure-black one
    m = measure(ImageBuf.from_rgb_float(data))
    assert m.hf_noise > 0.005, m.hf_noise


def test_noise_sigma_on_a_perfectly_uniform_image_is_zero_not_an_error():
    assert noise_sigma(np.full((96, 128), 0.5, dtype=np.float32)) == 0.0


def test_clipped_fraction_counts_both_rails():
    data = np.full((32, 32, 3), 0.5, dtype=np.float32)
    data[0, 0] = 0.0   # one pixel = three channels at the black rail
    data[0, 1] = 1.0   # another at the white rail
    m = measure(ImageBuf.from_rgb_float(data))
    assert m.clipped == pytest.approx(6 / (32 * 32 * 3), rel=1e-3)


def test_subject_delta_is_negative_when_the_centre_is_dark():
    """The webcam's metering problem, expressed as a number: bright room,
    dimmer subject in the middle."""
    data = np.full((90, 120, 3), 0.8, dtype=np.float32)
    data[30:60, 40:80] = 0.3
    m = measure(ImageBuf.from_rgb_float(data))
    assert m.subject_delta < -0.3


# -- comparison -------------------------------------------------------------

def test_compare_reports_relative_direction():
    before = measure(solid(0.3))
    after = measure(solid(0.4))
    delta = compare(before, after)
    assert delta["mean_luma"] > 0

    flat = measure(solid(0.5))
    detailed = measure(noisy(value=0.5, sigma=0.05))
    assert compare(flat, detailed)["local_contrast"] > 0


def test_measures_are_deterministic():
    buf = noisy(seed=3)
    assert measure(buf).to_dict() == measure(buf).to_dict()
