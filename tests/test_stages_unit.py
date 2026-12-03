"""Stage contract tests: identity, purity, range safety, determinism."""

from __future__ import annotations

import numpy as np
import pytest

from photolab.imagebuf import ImageBuf
from photolab.pipeline.base import StageContext, available_stages, make_stage


def test_registry_has_the_m1_stages():
    names = available_stages()
    assert "passthrough" in names
    assert "expose" in names


def test_unknown_stage_raises_with_hint():
    with pytest.raises(KeyError, match="available"):
        make_stage("does-not-exist")


# -- passthrough ------------------------------------------------------------

def test_passthrough_is_pixel_identical(scene):
    stage = make_stage("passthrough")
    out = stage.apply(scene, StageContext())
    assert np.array_equal(out.data, scene.data)


def test_passthrough_does_not_alias_input(scene):
    out = make_stage("passthrough").apply(scene, StageContext())
    assert out.data is not scene.data
    out.data[0, 0, 0] = 0.123
    assert scene.data[0, 0, 0] != 0.123


def test_passthrough_disabled():
    stage = make_stage("passthrough", enabled=False)
    assert stage.enabled is False


# -- expose -----------------------------------------------------------------

def test_expose_zero_ev_is_identity(scene):
    out = make_stage("expose", ev=0.0).apply(scene, StageContext())
    assert np.array_equal(out.data, scene.data)


def test_expose_plus_one_ev_doubles():
    data = np.full((2, 2, 3), 0.25, dtype=np.float32)
    buf = ImageBuf.from_rgb_float(data)
    out = make_stage("expose", ev=1.0).apply(buf, StageContext())
    assert out.data.mean() == pytest.approx(0.5, abs=1e-6)


def test_expose_is_monotonic(scene):
    dim = make_stage("expose", ev=-1.0).apply(scene, StageContext())
    bright = make_stage("expose", ev=1.0).apply(scene, StageContext())
    assert dim.data.mean() < scene.data.mean() < bright.data.mean()


def test_expose_stays_in_range(scene):
    for ev in (-4.0, -1.0, 0.0, 1.0, 4.0):
        out = make_stage("expose", ev=ev).apply(scene, StageContext())
        assert out.data.min() >= 0.0
        assert out.data.max() <= 1.0
        assert np.isfinite(out.data).all()


def test_expose_does_not_mutate_input(scene):
    before = scene.data.copy()
    make_stage("expose", ev=2.0).apply(scene, StageContext())
    assert np.array_equal(scene.data, before)


def test_expose_preserves_meta(scene):
    scene.meta["keepme"] = "yes"
    out = make_stage("expose", ev=0.5).apply(scene, StageContext())
    assert out.meta["keepme"] == "yes"


# -- every stage, generically ----------------------------------------------

@pytest.mark.parametrize("name", available_stages())
def test_stage_returns_imagebuf_of_same_geometry(name, scene):
    out = make_stage(name).apply(scene, StageContext())
    assert isinstance(out, ImageBuf)
    assert out.shape == scene.shape
    assert out.data.dtype == np.float32


@pytest.mark.parametrize("name", available_stages())
def test_stage_is_deterministic(name, scene):
    a = make_stage(name).apply(scene, StageContext())
    b = make_stage(name).apply(scene, StageContext())
    assert np.array_equal(a.data, b.data)


@pytest.mark.parametrize("name", available_stages())
def test_stage_handles_tiny_image(name):
    tiny = ImageBuf.from_rgb_float(np.full((1, 1, 3), 0.5, dtype=np.float32))
    out = make_stage(name).apply(tiny, StageContext())
    assert out.shape == (1, 1, 3)
