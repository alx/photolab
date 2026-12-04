"""Depth estimation and depth-of-field bokeh.

The point of these tests is that bokeh must behave like optics (blur rises
monotonically with distance from the focus plane), and must never silently
pretend a depth sensor exists.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from photolab.depth import (
    MissingRuntime,
    OnnxDepthEstimator,
    SyntheticDepthEstimator,
    normalise,
)
from photolab.imagebuf import ImageBuf
from photolab.pipeline.base import StageContext, make_stage
from photolab.pipeline.stages.bokeh import Bokeh, _variable_blur, guided_filter


def checkerboard(h: int = 240, w: int = 320, block: int = 8) -> ImageBuf:
    """High-frequency detail, so blur is measurable as loss of sharpness."""
    yy, xx = np.mgrid[0:h, 0:w]
    cb = (((yy // block + xx // block) % 2).astype(np.float32) * 0.6 + 0.2)
    return ImageBuf.from_rgb_float(np.stack([cb, cb, cb], axis=-1))


def sharpness(buf: ImageBuf, y: int, x: int, r: int = 16) -> float:
    g = cv2.cvtColor(buf.data, cv2.COLOR_RGB2GRAY)[y - r:y + r, x - r:x + r]
    return float(cv2.Laplacian(g, cv2.CV_32F).var())


# -- normalise --------------------------------------------------------------

def test_normalise_maps_to_unit_range():
    raw = np.array([[0.0, 5.0], [10.0, 2.5]], dtype=np.float32)
    out = normalise(raw)
    assert out.min() == 0.0 and out.max() == 1.0


def test_normalise_constant_map_is_zero():
    assert normalise(np.full((4, 4), 7.0, dtype=np.float32)).max() == 0.0


def test_normalise_preserves_ordering():
    raw = np.array([[3.0, 1.0], [2.0, 0.0]], dtype=np.float32)
    out = normalise(raw)
    assert np.array_equal(np.argsort(raw.ravel()), np.argsort(out.ravel()))


# -- synthetic estimator ----------------------------------------------------

def test_synthetic_depth_is_deterministic():
    buf = checkerboard()
    est = SyntheticDepthEstimator()
    assert np.array_equal(est.estimate(buf), est.estimate(buf))


def test_synthetic_depth_is_near_at_centre():
    buf = checkerboard()
    d = SyntheticDepthEstimator().estimate(buf)
    centre = d[buf.height // 2, buf.width // 2]
    corner = d[2, 2]
    assert centre > corner, "centre subject should be nearer than the corner"


def test_synthetic_depth_in_range():
    d = SyntheticDepthEstimator().estimate(checkerboard())
    assert d.min() >= 0.0 and d.max() <= 1.0
    assert d.shape == (240, 320)


# -- guided filter ----------------------------------------------------------

def test_guided_filter_identity_on_flat_guide():
    guide = np.full((16, 16, 3), 0.5, dtype=np.float32)
    src = np.full((16, 16), 0.3, dtype=np.float32)
    out = guided_filter(guide, src, radius=4, eps=1e-3)
    assert np.allclose(out, 0.3, atol=1e-3)


def test_guided_filter_preserves_edges_better_than_plain_blur():
    guide = np.zeros((32, 32, 3), dtype=np.float32)
    guide[:, 16:] = 1.0
    src = guide[..., 0].copy()
    guided = guided_filter(guide, src, radius=3, eps=1e-4)
    plain = cv2.blur(src, (7, 7))
    # The guided edge should stay closer to a step than the box blur does.
    assert guided[16, 15] < plain[16, 15]


def test_guided_filter_radius_zero_is_passthrough():
    guide = np.random.default_rng(0).random((8, 8, 3)).astype(np.float32)
    src = np.random.default_rng(1).random((8, 8)).astype(np.float32)
    assert np.allclose(guided_filter(guide, src, radius=0, eps=1e-3), src)


# -- variable blur ----------------------------------------------------------

def test_variable_blur_zero_weight_preserves_image():
    img = checkerboard(64, 64).data
    w = np.zeros((64, 64), dtype=np.float32)
    out = _variable_blur(img, w, max_radius=8.0)
    assert np.allclose(out, img, atol=1e-5)


def test_variable_blur_full_weight_reduces_detail():
    buf = checkerboard(64, 64)
    w = np.ones((64, 64), dtype=np.float32)
    out = _variable_blur(buf.data, w, max_radius=8.0)
    blurred = ImageBuf.from_rgb_float(np.clip(out, 0, 1))
    assert sharpness(blurred, 32, 32, r=12) < sharpness(buf, 32, 32, r=12)


def test_variable_blur_weights_are_a_partition_of_unity():
    """Regression: an earlier version summed weights to -4.2 and nuked the
    in-focus region. A half-weight pixel must land between sharp and blurred."""
    buf = checkerboard(64, 64)
    ones = np.ones((64, 64), dtype=np.float32)
    zero = np.zeros((64, 64), dtype=np.float32)
    half = np.full((64, 64), 0.5, dtype=np.float32)

    sharp = _variable_blur(buf.data, zero, 8.0)
    full = _variable_blur(buf.data, ones, 8.0)
    mid = _variable_blur(buf.data, half, 8.0)

    assert np.all(np.isfinite(mid))
    assert mid.min() >= 0.0 and mid.max() <= 1.0
    # Midpoint must sit between the two extremes, not outside them.
    assert np.all(mid <= np.maximum(sharp, full) + 1e-5)
    assert np.all(mid >= np.minimum(sharp, full) - 1e-5)


# -- bokeh stage ------------------------------------------------------------

def test_bokeh_blur_increases_with_distance():
    """The defining property of depth of field."""
    buf = checkerboard()
    est = SyntheticDepthEstimator()
    out = Bokeh(strength=12.0, focus=0.75, estimator=est).apply(buf, StageContext())

    regions = {
        "centre": (buf.height // 2, buf.width // 2),
        "edge-mid": (buf.height // 2, 20),
        "corner": (20, 20),
    }
    kept = {}
    for name, (y, x) in regions.items():
        kept[name] = sharpness(out, y, x) / max(sharpness(buf, y, x), 1e-9)

    # Nearer to focus => more sharpness retained.
    assert kept["centre"] > kept["edge-mid"] > kept["corner"], kept
    assert kept["corner"] < 0.2, f"far region not blurred enough: {kept}"


def test_bokeh_strength_zero_is_passthrough():
    buf = checkerboard()
    out = Bokeh(strength=0.0, estimator=SyntheticDepthEstimator()).apply(
        buf, StageContext())
    assert np.array_equal(out.data, buf.data)


def test_bokeh_records_method_in_metadata():
    buf = checkerboard()
    out = Bokeh(strength=8.0, estimator=SyntheticDepthEstimator()).apply(
        buf, StageContext())
    assert out.meta["bokeh_method"] == "synthetic"


def test_bokeh_never_claims_measured_depth():
    buf = checkerboard()
    out = Bokeh(strength=8.0, estimator=SyntheticDepthEstimator()).apply(
        buf, StageContext())
    assert "measured" not in str(out.meta["bokeh_method"])


def test_bokeh_without_backend_refuses_to_invent_geometry():
    """No depth backend and no synthetic opt-in must be an error, not a guess."""
    buf = checkerboard()
    with pytest.raises(MissingRuntime, match="depth backend"):
        Bokeh(strength=8.0).apply(buf, StageContext())


def test_bokeh_allows_synthetic_when_explicitly_requested():
    buf = checkerboard()
    ctx = StageContext(extras={"allow_synthetic_depth": True})
    out = Bokeh(strength=8.0).apply(buf, ctx)
    assert out.meta["bokeh_method"] == "synthetic"


def test_bokeh_uses_cached_depth_map():
    buf = checkerboard()
    est = SyntheticDepthEstimator()
    depth = est.estimate(buf)
    ctx = StageContext(extras={"depth_map": depth, "depth_method": "monocular-estimated"})
    out = Bokeh(strength=10.0).apply(buf, ctx)
    assert out.meta["bokeh_method"] == "monocular-estimated"


def test_bokeh_is_deterministic():
    buf = checkerboard()
    est = SyntheticDepthEstimator()
    a = Bokeh(strength=9.0, estimator=est).apply(buf, StageContext())
    b = Bokeh(strength=9.0, estimator=est).apply(buf, StageContext())
    assert np.array_equal(a.data, b.data)


def test_bokeh_stays_in_range():
    buf = checkerboard()
    out = Bokeh(strength=30.0, estimator=SyntheticDepthEstimator()).apply(
        buf, StageContext())
    assert out.data.min() >= 0.0 and out.data.max() <= 1.0
    assert np.isfinite(out.data).all()


def test_bokeh_registered():
    stage = make_stage("bokeh", strength=5.0)
    assert stage.name == "bokeh"


# -- ONNX backend -----------------------------------------------------------

def test_onnx_backend_missing_runtime_is_a_clear_error():
    """The default install is CPU-only; asking for GPU depth must say so."""
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        with pytest.raises(MissingRuntime, match=r"onnxruntime|photolab\[depth\]"):
            OnnxDepthEstimator("nonexistent.onnx")
    else:
        pytest.skip("onnxruntime installed; missing-model error covered elsewhere")
