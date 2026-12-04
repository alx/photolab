"""Tone stack contracts.

The important properties are not "it looks nicer". They are: the curve is
monotone and exact at both ends, the sRGB transfer functions round-trip, the
stages do not mutate their input, nothing clips more than it started with, and
the sRGB/linear distinction is actually respected (the bug in `expose`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from photolab.imagebuf import ImageBuf
from photolab.metrics import measure
from photolab.pipeline.base import StageContext, make_stage
from photolab.pipeline.stages.tone import (
    filmic_curve,
    linear_to_srgb,
    srgb_to_linear,
)

CORPUS = Path(__file__).parent / "fixtures" / "corpus"


def ramp(n: int = 256) -> ImageBuf:
    v = np.linspace(0.0, 1.0, n, dtype=np.float32)
    data = np.repeat(v[None, :, None], 3, axis=2)
    return ImageBuf.from_rgb_float(np.repeat(data, 8, axis=0))


# -- sRGB transfer ----------------------------------------------------------

def test_srgb_roundtrip_is_accurate():
    x = np.linspace(0.0, 1.0, 1024, dtype=np.float32)
    assert np.abs(linear_to_srgb(srgb_to_linear(x)) - x).max() < 1e-5


def test_srgb_decode_matches_known_values():
    # 0.5 sRGB is 0.2140 in linear light.
    assert srgb_to_linear(np.float32(0.5)) == pytest.approx(0.2140, abs=1e-3)
    assert linear_to_srgb(np.float32(0.2140)) == pytest.approx(0.5, abs=1e-3)


def test_srgb_transfer_handles_zero_and_one():
    for f in (srgb_to_linear, linear_to_srgb):
        assert float(f(np.float32(0.0))) == pytest.approx(0.0, abs=1e-6)
        assert float(f(np.float32(1.0))) == pytest.approx(1.0, abs=1e-5)


# -- the curve --------------------------------------------------------------

def test_curve_is_monotone_and_exact_at_black():
    x = np.linspace(0.0, 1.0, 513, dtype=np.float32)
    y = filmic_curve(x)
    assert np.all(np.diff(y) >= -1e-7), "tone curve must never go backwards"
    assert float(y[0]) == pytest.approx(0.0, abs=1e-6)


def test_curve_maps_white_to_the_knee_not_the_ceiling():
    """`white` is where the linear section ends, not where clipping begins.

    The remaining range above the knee belongs to the shoulder, which is what
    stops a bright cluster from being cut.
    """
    assert float(filmic_curve(np.float32(1.0))) == pytest.approx(0.75, abs=1e-4)
    assert float(filmic_curve(np.float32(1.0), knee=0.9)) == pytest.approx(0.9, abs=1e-4)


def test_curve_does_not_lift_the_black_point():
    """Regression: the raw fit has curve(0) = 0.01, so pure black became dark
    grey and the image looked washed out."""
    assert float(filmic_curve(np.float32(0.0))) < 1e-6


def test_curve_shoulder_compresses_instead_of_clipping():
    """Values above `white` must keep increasing, never jump straight to 1.0."""
    y = filmic_curve(np.array([1.0, 1.25, 1.5, 2.0, 4.0, 50.0], dtype=np.float32))
    assert np.all(np.diff(y) > 0), f"shoulder must keep climbing, got {y}"
    assert y[0] == pytest.approx(0.75, abs=1e-4)   # knee
    assert y[1] < 0.85                              # not an instant cut
    assert y[-1] > 0.99                             # eventually reaches white


def test_lowering_white_does_not_hard_clip_the_frame():
    """Regression: an earlier curve normalised by curve(1), which forced the
    `white` level exactly onto the ceiling and cut everything above it (30-70%
    of a wide frame pinned at 1.0). The shoulder must absorb it instead.

    Note this is a full 0..1 ramp through a very low `white`, the worst case
    the curve can face. The metric counts both rails, so check the white one
    specifically: a ramp whose darkest pixels fall below `black` legitimately
    lands on the black rail, and that is not what this test is about.
    """
    buf = ramp()
    out = make_stage("tonemap", black=0.0, white=0.30).apply(buf, StageContext())

    at_white = float(np.mean(out.data >= 1.0))
    assert at_white < 0.05, f"highlights are being cut: {at_white:.3f} at the white rail"
    # The bright end of the ramp must not collapse to a single value.
    bright = out.data[:, -20:, :]
    assert float(bright.max() - bright.min()) > 1e-4


# -- tonemap ----------------------------------------------------------------

def test_tonemap_is_identity_when_disabled_by_strength(scene):
    out = make_stage("tonemap", strength=0.0).apply(scene, StageContext())
    assert np.array_equal(out.data, scene.data)


def test_tonemap_stays_in_range_and_finite(scene):
    for kwargs in ({"black": 0.0, "white": 1.0}, {"black": 0.02, "white": 0.4},
                   {"black": 0.0, "white": 0.1}):
        out = make_stage("tonemap", **kwargs).apply(scene, StageContext())
        assert out.data.min() >= 0.0 and out.data.max() <= 1.0
        assert np.isfinite(out.data).all()


def test_tonemap_preserves_hue_ratios_with_luma_only(scene):
    """Mapping luminance must not shift colour: the ratio between channels
    has to survive, otherwise highlights drift (the classic orange sky)."""
    out = make_stage("tonemap", black=0.01, white=0.5, luma_only=True).apply(
        scene, StageContext())
    a = scene.data.reshape(-1, 3)
    b = out.data.reshape(-1, 3)
    # Only compare pixels bright enough to have a meaningful ratio.
    mask = a.min(axis=1) > 0.05
    if mask.sum() < 10:
        pytest.skip("scene has too few colourful pixels")
    ratio_a = a[mask] / a[mask].sum(axis=1, keepdims=True)
    ratio_b = b[mask] / np.maximum(b[mask].sum(axis=1, keepdims=True), 1e-6)
    assert np.abs(ratio_a - ratio_b).mean() < 0.02


def test_tonemap_streams_channelwise_when_asked(scene):
    out = make_stage("tonemap", luma_only=False).apply(scene, StageContext())
    assert out.shape == scene.shape


def test_tonemap_does_not_mutate_input(scene):
    before = scene.data.copy()
    make_stage("tonemap", black=0.01, white=0.5).apply(scene, StageContext())
    assert np.array_equal(scene.data, before)


def test_tonemap_records_its_parameters(scene):
    out = make_stage("tonemap", black=0.02, white=0.5).apply(scene, StageContext())
    assert out.meta["tonemap"]["white"] == 0.5


def test_tonemap_rejects_an_inverted_window():
    with pytest.raises(ValueError, match="white"):
        make_stage("tonemap", black=0.6, white=0.3)


# -- shadowlift -------------------------------------------------------------

def test_shadowlift_brightens_a_dim_image():
    buf = ImageBuf.from_rgb_float(np.full((16, 16, 3), 0.12, dtype=np.float32))
    out = make_stage("shadowlift", amount=0.6).apply(buf, StageContext())
    assert out.data.mean() > buf.data.mean() * 1.3


def test_shadowlift_leaves_bright_pixels_alone():
    """The whole point: lift the shadows, do not touch what is already bright."""
    buf = ImageBuf.from_rgb_float(np.full((16, 16, 3), 0.95, dtype=np.float32))
    out = make_stage("shadowlift", amount=0.8).apply(buf, StageContext())
    assert out.data.mean() == pytest.approx(0.95, abs=2e-3)


def test_shadowlift_adds_no_clipping(scene):
    out = make_stage("shadowlift", amount=0.9).apply(scene, StageContext())
    assert measure(out).clipped <= measure(scene).clipped + 1e-6


def test_shadowlift_zero_amount_is_identity(scene):
    out = make_stage("shadowlift", amount=0.0).apply(scene, StageContext())
    assert np.array_equal(out.data, scene.data)


# -- localcontrast ----------------------------------------------------------

def test_localcontrast_raises_local_contrast(scene):
    out = make_stage("localcontrast", clip=2.0, amount=1.0).apply(scene, StageContext())
    assert measure(out).local_contrast > measure(scene).local_contrast


def test_localcontrast_zero_amount_is_identity(scene):
    out = make_stage("localcontrast", amount=0.0).apply(scene, StageContext())
    assert np.array_equal(out.data, scene.data)


def test_localcontrast_stays_in_range(scene):
    out = make_stage("localcontrast", clip=8.0, amount=1.0).apply(scene, StageContext())
    assert out.data.min() >= 0.0 and out.data.max() <= 1.0


def test_localcontrast_rejects_a_bad_grid():
    with pytest.raises(ValueError, match="tiles"):
        make_stage("localcontrast", tiles=0)


# -- the whole stack, on real frames ---------------------------------------

@pytest.mark.skipif(not (CORPUS / "mid.png").is_file(), reason="corpus not captured")
@pytest.mark.parametrize("shot", ["underexposed", "mid", "max-bright"])
def test_tuned_preset_brightens_without_clipping(shot):
    """The corpus asks for a dim subject over a wide range. The stack must
    raise brightness, keep or improve local contrast, and not clip more."""
    from photolab.capture.file import FileBackend
    from photolab.config import load_preset

    buf = FileBackend([str(CORPUS / f"{shot}.png")]).grab()
    before = measure(buf)
    after = measure(load_preset("tuned").to_pipeline().run(buf, StageContext()))

    assert after.mean_luma > before.mean_luma * 1.5, (before.mean_luma, after.mean_luma)
    assert after.local_contrast > before.local_contrast, "detail was flattened, not restored"
    assert after.clipped <= before.clipped + 1e-4, "the stack must not clip more than it found"
    # The subject should end up no further behind the frame than it started.
    # It is not guaranteed to overtake it: on the severely underexposed shot the
    # frame has more headroom to gain than the subject does.
    assert after.subject_delta > before.subject_delta - 0.01, (
        after.subject_delta, before.subject_delta)


@pytest.mark.skipif(not (CORPUS / "mid.png").is_file(), reason="corpus not captured")
def test_a_gain_cannot_reach_the_stacks_brightness_without_destroying_highlights():
    """The reason the stack exists, stated as the limitation it removes.

    `expose` multiplies linear light and clamps at 1.0. On this frame it runs
    out of headroom: at +1.5 EV it reaches mean 0.29 and its p99 is already
    1.0, i.e. the brightest 1% of the image is pinned white. The stack reaches
    0.41 with p99 at 0.96, because the shoulder rolls the highlights off
    instead of cutting them.
    """
    from photolab.capture.file import FileBackend
    from photolab.config import load_preset

    buf = FileBackend([str(CORPUS / "mid.png")]).grab()
    tuned = measure(load_preset("tuned").to_pipeline().run(buf, StageContext()))
    gain = measure(make_stage("expose", ev=1.5).apply(buf, StageContext()))

    # The gain gets neither as bright, nor as detailed, nor as safe.
    assert gain.mean_luma < tuned.mean_luma
    assert gain.p99 >= 0.999, "the gain should be out of headroom here"
    assert tuned.p99 < 0.99, "the stack should keep the highlights below white"
    assert tuned.local_contrast > gain.local_contrast


# -- composing with depth --------------------------------------------------

@pytest.mark.parametrize("preset", ["portrait-tuned"])
def test_composite_preset_exists_and_orders_depth_before_tone(preset):
    """`bokeh` must run before the tone stages, and that is a measured
    preference, not a style choice.

    Blurring first lets the tone curve see highlights that the blur has already
    spread out, so its shoulder rolls them off: clipping went 0.0447 -> 0.0000
    in that order against 0.0105 the other way round. Toning first also
    sharpens detail that the blur immediately removes.
    """
    from photolab.config import load_preset

    names = [s.name for s in load_preset(preset).to_pipeline().stages]
    assert names[0] == "bokeh", names
    assert "tonemap" in names
    assert names.index("bokeh") < names.index("tonemap")


@pytest.mark.skipif(not (CORPUS / "mid.png").is_file(), reason="corpus not captured")
def test_composite_preset_blurs_far_and_tonemaps_without_clipping():
    """End to end with a synthetic depth map, so the test needs no model."""
    import cv2

    from photolab.capture.file import FileBackend
    from photolab.config import load_preset
    from photolab.depth import SyntheticDepthEstimator
    from photolab.pipeline.base import StageContext

    buf = FileBackend([str(CORPUS / "mid.png")]).grab()
    ctx = StageContext(extras={"depth_estimator": SyntheticDepthEstimator()})
    out = load_preset("portrait-tuned").to_pipeline().run(buf, ctx)

    before, after = measure(buf), measure(out)
    assert after.mean_luma > before.mean_luma * 1.5, "the tone half did not run"
    assert after.clipped <= before.clipped + 1e-4, "composing must not clip more"

    # The blur must actually remove detail, or `bokeh` silently did nothing and
    # the preset is a tone stack with a misleading name.
    #
    # Measured on the bokeh stage alone: the full stack cannot show this,
    # because `localcontrast` runs afterwards and puts high-frequency detail
    # back (total mean |laplacian| rose 0.0046 -> 0.0069 even though the blur
    # worked). Assert on the stage, not the composite.
    lap = lambda a: float(np.abs(cv2.Laplacian(a.mean(axis=2), cv2.CV_32F)).mean())
    blurred = load_preset("portrait-tuned").to_pipeline().stages[0].apply(buf, ctx)
    assert lap(blurred.data) < lap(buf.data), "no blur was applied"
