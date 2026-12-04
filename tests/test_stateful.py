"""Stateful stage contracts.

RVM's recurrent path measured 3.60 ms against 2.86 ms stateless
(docs/bench/rvm-realtime.md), so temporal state is affordable and the question
was only where it lives: the runner, keyed by stage name.

The tests here are not about RVM. They are about the protocol's two failure
modes, both of which are invisible in normal use:

1. **State leaking between runs.** Frame 5 of clip A silently influencing frame
   1 of clip B. The existing golden-hash test covers image output only and
   would not catch this, which is exactly why `reset_state()` exists and is
   tested here.
2. **State becoming shared between stages.** Two stateful stages must not see
   each other's state, or a stage silently starts depending on being run after
   another.
"""

from __future__ import annotations

import numpy as np
import pytest

from photolab.imagebuf import ImageBuf
from photolab.pipeline.base import (
    Pipeline,
    StageContext,
    StatefulStage,
)


def _buf(value: float) -> ImageBuf:
    return ImageBuf.from_rgb_float(np.full((8, 8, 3), value, dtype=np.float32))


class Ticker:
    """A stateful stage that records how many frames it has seen.

    Its output encodes the count, so a leaked counter is visible in the pixels
    rather than only in a log line.
    """

    name = "ticker"

    def new_state(self) -> dict[str, int]:
        return {"frames": 0}

    def apply_stateful(self, buf, state, ctx):
        n = state["frames"] + 1
        out = _buf(min(1.0, n / 10.0))
        out.meta["frames_seen"] = n
        return out, {"frames": n}


class PassThrough:
    name = "pass"

    def apply(self, buf, ctx):
        return buf


# --- protocol detection ---------------------------------------------------


def test_a_plain_stage_is_not_stateful():
    assert not isinstance(PassThrough(), StatefulStage)


def test_a_ticker_is_stateful():
    assert isinstance(Ticker(), StatefulStage)


def test_stateless_stages_are_unchanged():
    """The whole point of keeping the old path: presets must not need edits."""
    p = Pipeline([PassThrough()])
    out = p.run(_buf(0.5))
    assert out.data[0, 0, 0] == pytest.approx(0.5)
    assert p.state == {}


# --- state threads between frames ----------------------------------------


def test_state_advances_across_frames():
    p = Pipeline([Ticker()])
    seen = [p.run(_buf(0.0)).meta["frames_seen"] for _ in range(3)]
    assert seen == [1, 2, 3]


def test_state_does_not_leak_between_runs_when_reset():
    """The failure the golden-hash test cannot see."""
    p = Pipeline([Ticker()])
    for _ in range(5):
        p.run(_buf(0.0))
    assert p.state["ticker"]["frames"] == 5

    # A new clip must start at frame 1, not frame 6.
    assert p.run(_buf(0.0), reset=True).meta["frames_seen"] == 1
    assert p.state["ticker"]["frames"] == 1


def test_without_reset_state_continues():
    """Continuation is the correct default for video, and must keep working.

    Reset-by-default would be just as wrong as leak-by-default: it would make
    every frame frame-1 and silently disable the recurrence.
    """
    p = Pipeline([Ticker()])
    p.run(_buf(0.0))
    assert p.run(_buf(0.0)).meta["frames_seen"] == 2


def test_reset_state_clears_everything():
    p = Pipeline([Ticker()])
    p.run(_buf(0.0))
    p.reset_state()
    assert p.state == {}


# --- isolation between stages --------------------------------------------


class OtherTicker(Ticker):
    name = "other"


def test_two_stateful_stages_have_independent_state():
    """Keyed by name so neither can reach the other's counter."""
    p = Pipeline([Ticker(), OtherTicker()])
    p.run(_buf(0.0))
    p.run(_buf(0.0))
    assert p.state["ticker"]["frames"] == 2
    assert p.state["other"]["frames"] == 2


def test_stage_state_is_not_visible_through_the_context():
    """The rejected design was putting state in StageContext.

    This asserts the state lives on the pipeline, not in anything a stage is
    handed, so one stage cannot read another's.
    """
    p = Pipeline([Ticker()])
    ctx = StageContext()
    p.run(_buf(0.0), ctx)
    assert p.state  # held by the runner
    assert "ticker" not in ctx.extras


# --- provenance ----------------------------------------------------------


def test_stateful_output_is_marked_temporal():
    """A frame that depended on prior frames must not be presented as
    reproducible from itself alone -- the sidecar needs to say so."""
    p = Pipeline([Ticker()])
    out = p.run(_buf(0.0))
    assert out.meta.get("temporal_state") is True


def test_stateless_output_is_not_marked_temporal():
    p = Pipeline([PassThrough()])
    assert "temporal_state" not in p.run(_buf(0.0)).meta


def test_enabled_flag_still_skips_a_stateful_stage():
    stage = Ticker()
    stage.enabled = False
    p = Pipeline([stage])
    p.run(_buf(0.0))
    assert p.state == {}


# --- trace and describe --------------------------------------------------


def test_trace_records_a_stateful_stage():
    p = Pipeline([Ticker()])
    p.run(_buf(0.0))
    assert [e["stage"] for e in p.trace] == ["ticker"]
    assert "ms" in p.trace[0]


def test_describe_marks_stateful_stages():
    p = Pipeline([Ticker(), PassThrough()])
    described = p.describe()
    assert "stateful" in described[0]
    assert "stateful" not in described[1]


def test_stateful_stage_must_return_a_tuple():
    """A silent single return would make the next frame's state `None` and the
    failure would appear frames later, far from its cause."""

    class Broken:
        name = "broken"

        def new_state(self):
            return {}

        def apply_stateful(self, buf, state, ctx):
            return buf  # missing the state

    p = Pipeline([Broken()])
    with pytest.raises((TypeError, ValueError)):
        p.run(_buf(0.0))


def test_state_does_not_cross_pipelines():
    a = Pipeline([Ticker()])
    b = Pipeline([Ticker()])
    a.run(_buf(0.0))
    a.run(_buf(0.0))
    assert b.run(_buf(0.0)).meta["frames_seen"] == 1
