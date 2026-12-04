"""Pipeline runner behaviour: ordering, skipping, trace, dump, golden hash."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from photolab.config import load_recipe, neutral_recipe
from photolab.imagebuf import ImageBuf
from photolab.pipeline.base import Pipeline, StageContext, make_stage


def test_stages_run_in_order(scene):
    """Two +1 EV stages must equal one +2 EV stage, in linear light.

    This pins *order independence of identical exposures* rather than the
    arithmetic of a particular multiply: the stage converts sRGB to linear,
    scales, and converts back, so `scene * 4.0` in encoded space is the wrong
    expectation (it was what the buggy version did).
    """
    from photolab.pipeline.stages.tone import linear_to_srgb, srgb_to_linear

    pipe = Pipeline([make_stage("expose", ev=1.0), make_stage("expose", ev=1.0)])
    out = pipe.run(scene, StageContext())

    expected = linear_to_srgb(np.clip(srgb_to_linear(scene.data) * 4.0, 0.0, 1.0))
    assert np.allclose(out.data, expected, atol=1e-5)

    single = make_stage("expose", ev=2.0).apply(scene, StageContext())
    assert np.allclose(out.data, single.data, atol=1e-5)


def test_disabled_stage_is_skipped(scene):
    pipe = Pipeline([
        make_stage("passthrough"),
        make_stage("expose", ev=4.0, enabled=False),
    ])
    out = pipe.run(scene, StageContext())
    assert np.array_equal(out.data, scene.data)
    assert [t["stage"] for t in pipe.trace] == ["passthrough"]


def test_trace_records_each_stage(scene):
    pipe = Pipeline([make_stage("passthrough"), make_stage("expose", ev=0.5)])
    pipe.run(scene, StageContext())
    assert [t["stage"] for t in pipe.trace] == ["passthrough", "expose"]
    for entry in pipe.trace:
        assert entry["ms"] >= 0.0
        assert "clipped_after" in entry


def test_trace_is_reset_between_runs(scene):
    pipe = Pipeline([make_stage("passthrough")])
    pipe.run(scene, StageContext())
    pipe.run(scene, StageContext())
    assert len(pipe.trace) == 1


def test_bad_stage_return_is_rejected(scene):
    class Broken:
        name = "broken"

        def apply(self, buf, ctx):
            return "not an image"

    pipe = Pipeline([Broken()])
    with pytest.raises(TypeError, match="expected ImageBuf"):
        pipe.run(scene, StageContext())


def test_describe_lists_stages():
    pipe = Pipeline([make_stage("passthrough"), make_stage("expose")])
    assert pipe.describe() == ["00 passthrough", "01 expose"]


def test_stage_dumps_written(scene, tmp_path):
    pipe = Pipeline([make_stage("passthrough"), make_stage("expose", ev=0.3)])
    pipe.run(scene, StageContext(), dump_dir=tmp_path)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["00-capture.jpg", "01-passthrough.jpg", "02-expose.jpg"]
    for p in tmp_path.iterdir():
        assert p.stat().st_size > 0


# -- golden hash ------------------------------------------------------------

# If this changes, either the pipeline changed or determinism broke.
# Re-bless deliberately:  UPDATE_GOLDEN=1 pytest tests/test_pipeline_golden.py
GOLDEN = {
    "neutral": "3277b5d4b78b6341d735beed7c7ede1898d3fa562aac0e57033656ba2a62672b",
    "brighter": "7a832825bc6baa27a54bc0dba8d82ced29ecbc97720c30cd5bcb0ffaba81985b",
}


def _hash(buf: ImageBuf) -> str:
    return hashlib.sha256(buf.to_rgb_u8().tobytes()).hexdigest()


@pytest.mark.parametrize("preset", sorted(GOLDEN))
def test_pipeline_golden(preset, scene, monkeypatch):
    import os

    recipe = load_recipe(_preset_path(preset))
    out = recipe.to_pipeline().run(scene, StageContext())
    actual = _hash(out)

    if os.environ.get("UPDATE_GOLDEN"):
        _bless(preset, actual)
        pytest.skip(f"blessed golden for {preset}")

    expected = GOLDEN[preset]
    if expected is None:
        pytest.skip(f"no golden recorded for {preset} yet - run UPDATE_GOLDEN=1")
    assert actual == expected, (
        f"pipeline output changed for preset {preset!r}. "
        "If intentional, re-bless with UPDATE_GOLDEN=1"
    )


def _preset_path(name: str):
    from photolab.config import SHIPPED_PRESET_DIR
    return SHIPPED_PRESET_DIR / f"{name}.toml"


def _bless(name: str, digest: str) -> None:
    import pathlib
    import re

    path = pathlib.Path(__file__)
    text = path.read_text()
    text = re.sub(rf'"{name}": (None|"[0-9a-f]+")', f'"{name}": "{digest}"', text)
    path.write_text(text)


def test_neutral_preset_is_identity(scene):
    out = neutral_recipe().to_pipeline().run(scene, StageContext())
    assert np.array_equal(out.data, scene.data)
