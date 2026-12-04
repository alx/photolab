"""Model lifetime and VRAM accounting contracts.

Two behaviours matter. First, that a session's VRAM figure is the *peak during
inference*, not the load-time weight size — the architecture doc showed those
differ by 20x for depth, and a budget written from the wrong one is wrong in the
dangerous direction. Second, that the budget check refuses rather than
attempting an allocation that dies mid-run, because an OOM halfway through a
tiled restore leaves partial output and an unhelpful traceback.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from photolab.infer import (
    CONTEXT_OVERHEAD_MIB,
    ModelSession,
    VRAMError,
    check_budget,
    device_used_mib,
    session,
)

DEPTH_MODEL = Path(
    os.environ.get(
        "PHOTOLAB_DEPTH_MODEL",
        Path.home()
        / "Documents/models/diffusion/depthanything/onnx/depth_anything_v2_small_fp16.onnx",
    )
)
requires_model = pytest.mark.skipif(
    not DEPTH_MODEL.exists(), reason="depth model not installed"
)


def _has_vram() -> bool:
    return device_used_mib() is not None


requires_vram = pytest.mark.skipif(not _has_vram(), reason="no pynvml; VRAM unknown")


# --- the budget check is pure arithmetic, so it is testable anywhere -------


def test_a_small_model_fits(caplog):
    fits, message = check_budget(500, card_mib=8188)
    assert fits is True
    assert "fits" in message


def test_a_model_that_exceeds_the_card_is_refused():
    with pytest.raises(VRAMError, match="Tile the input or release a model"):
        check_budget(9000, card_mib=8188)


def test_the_check_accounts_for_resident_models():
    """The point of the check: a model that fits alone may not fit alongside.

    Uses the measured compound figures from docs/MODEL-DECISION.md. depth@768
    (676) + CodeFormer (1348) comfortably fits. depth@1080p (4516) + CodeFormer
    (1348) + context is 6018 MiB -- it also fits, which is exactly why the
    decision doc says tiling keeps a THIRD model from OOMing. Both are asserted
    so the arithmetic is pinned rather than assumed.
    """
    assert check_budget(676, resident_mib=1348, card_mib=8188)[0] is True
    assert check_budget(4516, resident_mib=1348, card_mib=8188)[0] is True
    # Three big models at full resolution: 8012 of 8188 MiB, so it technically
    # fits with 176 MiB spare. That is the margin the decision doc calls out --
    # one more allocation and it dies. Asserted precisely so the razor-thin
    # number is recorded rather than felt.
    assert check_budget(4516, resident_mib=1348 + 1994, card_mib=8188)[0] is True
    # A fourth model does not.
    with pytest.raises(VRAMError):
        check_budget(4516, resident_mib=1348 + 1994 + 500, card_mib=8188)


def test_the_context_overhead_is_counted():
    """A model that would only just fit without the context must be refused.

    The CUDA context is ~154 MiB and is not free; ignoring it is how a run gets
    OOM halfway through.
    """
    card = 1000.0
    just_fits = card - CONTEXT_OVERHEAD_MIB - 1
    assert check_budget(just_fits, card_mib=card)[0] is True
    with pytest.raises(VRAMError):
        check_budget(card, card_mib=card)


def test_lenient_mode_returns_false_instead_of_raising():
    fits, message = check_budget(9000, card_mib=8188, strict=False)
    assert fits is False
    assert "8188" in message


def test_unknown_vram_is_reported_not_guessed(monkeypatch):
    """Without pynvml the check cannot know, and refusing would make the tool
    unusable on a machine where VRAM simply is not queryable. It must say so
    rather than treat the absence as zero or as infinite."""
    # Patch the module, not the function re-exported under the same name.
    import importlib

    mod = importlib.import_module("photolab.infer.session")
    monkeypatch.setattr(mod, "device_used_mib", lambda: None)
    fits, message = check_budget(99999)
    assert fits is True
    assert "not measurable" in message


# --- the report shape, without needing a GPU ------------------------------


def test_report_delta_is_peak_minus_baseline():
    from photolab.infer.session import VRAMReport

    r = VRAMReport(
        model="m.onnx", baseline_mib=900, loaded_mib=1100, peak_mib=5000, card_mib=8188
    )
    assert r.delta_mib == 4100
    assert r.share == pytest.approx(4100 / 8188)


def test_report_without_measurements_says_so_rather_than_zero():
    """A zero would read as 'free', which is the opposite of unknown."""
    from photolab.infer.session import VRAMReport

    r = VRAMReport(
        model="m.onnx", baseline_mib=None, loaded_mib=None, peak_mib=None, card_mib=8188
    )
    assert r.delta_mib is None
    assert "not measurable" in r.summary()


# --- end to end against the real model -----------------------------------


@requires_model
@requires_vram
def test_peak_grows_with_input_size_not_weights():
    """The measurement that makes the budget meaningful.

    Weights load at ~210 MiB; a 1080p inference needs thousands. A session that
    reported only the load figure would understate the cost by 20x.
    """
    with session(str(DEPTH_MODEL)) as ms:
        loaded = ms.vram.delta_mib
        assert loaded is not None and loaded > 0
        small = np.zeros((1, 3, 518, 518), dtype=np.float32)
        ms.run(None, {ms.input_names[0]: small})
        after_small = ms.vram.delta_mib

        big = np.zeros((1, 3, 1080, 1920), dtype=np.float32)
        ms.run(None, {ms.input_names[0]: big})
        after_big = ms.vram.delta_mib

    assert after_small >= loaded, "peak should never fall below the load figure"
    assert after_big > after_small * 3, (
        f"1080p peak {after_big} MiB was not much larger than 518px peak "
        f"{after_small} MiB; the peak is not being tracked"
    )


@requires_model
def test_context_manager_releases_the_session():
    ms = None
    with session(str(DEPTH_MODEL)) as opened:
        ms = opened
        assert ms.session is not None
    # The attribute is deleted on close, so a later use fails loudly rather
    # than silently working against a released session.
    assert not hasattr(ms, "session")


@requires_model
def test_close_is_idempotent():
    """Double-release must not raise: `with` plus an explicit close is a
    reasonable thing for a caller to write."""
    ms = ModelSession(str(DEPTH_MODEL))
    ms.close()
    ms.close()


@requires_model
def test_session_reports_verified_providers():
    with session(str(DEPTH_MODEL)) as ms:
        record = ms.providers
        assert record.actual == tuple(ms.session.get_providers())
        assert record.onnxruntime_version
