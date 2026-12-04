"""Provider verification contracts.

The point of this module is that two specific silent failures stop being
silent, so the tests are about *detection* rather than about providers being
fast. A fake session is used for most of them: the interesting behaviour is
"what does the record say", and a fake can produce a fallback on demand, which
a real GPU machine cannot.

The one test that uses a real model proves the mechanism works end to end on
the model that actually caught the trap.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from photolab.infer import (
    CPU,
    CUDA,
    TENSORRT,
    ProviderFallback,
    default_request,
    make_session,
    verify,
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


class FakeSession:
    """An object that reports whatever providers a test wants to see."""

    def __init__(self, providers: list[str]) -> None:
        self._providers = providers

    def get_providers(self) -> list[str]:
        return list(self._providers)


# --- request policy --------------------------------------------------------


def test_default_request_puts_cuda_before_cpu():
    # Order matters to onnxruntime: it assigns nodes greedily to the first
    # provider that claims them, so CPU first would pin everything to the CPU.
    assert default_request() == [CUDA, CPU]


def test_cpu_request_never_mentions_cuda():
    assert default_request(cpu=True) == [CPU]


def test_default_request_never_asks_for_tensorrt():
    """TensorRT is advertised by get_available_providers() and not installed.

    Asking for it builds a CPU session that measured 605.9 ms against CUDA's
    18.5 ms. Automatic selection would therefore pick the slowest option while
    reporting success.
    """
    assert TENSORRT not in default_request()
    assert TENSORRT not in default_request(cpu=True)


# --- fallback detection ---------------------------------------------------


def test_cuda_request_that_builds_cuda_is_not_a_fallback():
    record = verify(FakeSession([CUDA, CPU]), [CUDA, CPU])
    assert record.fell_back is False
    assert record.on_gpu is True


def test_cuda_request_that_builds_cpu_IS_a_fallback():
    """The bug this module exists for."""
    record = verify(FakeSession([CPU]), [CUDA, CPU])
    assert record.fell_back is True
    assert record.on_gpu is False


def test_tensorrt_request_that_builds_cpu_is_a_fallback():
    record = verify(FakeSession([CPU]), [TENSORRT, CPU])
    assert record.fell_back is True


def test_deliberate_cpu_request_is_not_a_fallback():
    """Asking for the CPU and getting it is success, not a silent downgrade.

    Conflating the two would make `--cpu` runs look broken and train people to
    ignore the warning.
    """
    record = verify(FakeSession([CPU]), [CPU])
    assert record.fell_back is False


def test_fallback_warns_but_returns_in_lenient_mode(caplog):
    with caplog.at_level(logging.WARNING):
        record = verify(FakeSession([CPU]), [CUDA, CPU])
    assert record.fell_back is True
    assert any("FELL BACK" in r.message for r in caplog.records)


def test_fallback_raises_in_strict_mode():
    """Benchmarks must fail rather than record a CPU number as a GPU one."""
    with pytest.raises(ProviderFallback, match="CPU-only session"):
        verify(FakeSession([CPU]), [CUDA, CPU], strict=True)


def test_strict_mode_does_not_raise_on_success():
    record = verify(FakeSession([CUDA, CPU]), [CUDA, CPU], strict=True)
    assert record.fell_back is False


# --- the record -----------------------------------------------------------


def test_summary_marks_a_fallback_visibly():
    record = verify(FakeSession([CPU]), [CUDA, CPU])
    assert "!! PROVIDER FELL BACK" in record.summary()


def test_summary_strips_the_noisy_suffix():
    # "CUDAExecutionProvider" repeated four times is unreadable in a log line.
    record = verify(FakeSession([CUDA, CPU]), [CUDA, CPU])
    assert "CUDAExecutionProvider" not in record.summary()
    assert "CUDA/CPU" in record.summary()


def test_record_is_immutable():
    """A record travels with a result; mutating it after the fact would let a
    CPU number be relabelled as a GPU one."""
    record = verify(FakeSession([CUDA, CPU]), [CUDA, CPU])
    # A frozen dataclass raises FrozenInstanceError, a subclass of
    # AttributeError. Asserting the specific type keeps this test honest if the
    # dataclass is ever unfrozen and the assignment starts silently working.
    with pytest.raises(AttributeError):
        record.fell_back = True  # type: ignore[misc]


def test_record_serialises_to_flat_dict():
    record = verify(FakeSession([CUDA, CPU]), [CUDA, CPU])
    d = record.as_dict()
    assert set(d) == {
        "requested",
        "actual",
        "fell_back",
        "cuda_libs_preloaded",
        "onnxruntime_version",
    }
    assert d["requested"] == [CUDA, CPU]
    assert isinstance(d["fell_back"], bool)


def test_cpu_only_request_reports_no_preload():
    """Loading 28 CUDA libraries for a deliberate CPU run is wasted startup,
    and the record should not imply it mattered."""
    record = verify(FakeSession([CPU]), [CPU])
    assert record.cuda_libs_preloaded == 0


# --- end to end on the real model that caught the trap --------------------


@requires_model
def test_real_gpu_session_reports_the_gpu():
    session, record = make_session(str(DEPTH_MODEL))
    if not record.on_gpu:
        pytest.skip("no GPU on this machine")
    assert record.fell_back is False
    assert record.cuda_libs_preloaded > 0
    # And the session really is the one described.
    assert list(session.get_providers()) == list(record.actual)


@requires_model
def test_real_cpu_session_reports_cpu_only():
    _, record = make_session(str(DEPTH_MODEL), [CPU])
    assert record.actual == (CPU,)
    assert record.fell_back is False


@requires_model
def test_tensorrt_request_is_caught_as_a_fallback():
    """Recorded trap, re-proven as a test so it cannot regress silently.

    TensorRT is advertised by get_available_providers() on this build and is not
    installed, so this must be flagged rather than reported as a TensorRT run.
    """
    _, record = make_session(str(DEPTH_MODEL), [TENSORRT, CPU])
    if record.on_gpu:
        pytest.skip("TensorRT genuinely available here")
    assert record.fell_back is True
