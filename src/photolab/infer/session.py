"""Model lifetime and VRAM accounting.

The architecture proposal's step 2. Two problems it solves, both of which the
benchmarks showed are real:

1. **Loaded weights are not the VRAM cost.** Depth loads at +212 MiB and needs
   +4516 MiB at 1080p, because a ViT's activations scale with token count. A
   budget written from load-time numbers is wrong by 20x. This module measures
   the peak achieved by a session, not the weight size.

2. **Models accumulate silently.** Each `InferenceSession` holds GPU memory
   until it is freed, and nothing in the current code ever frees one. A
   post-capture run that touches depth, a restorer and an upscaler in sequence
   holds all three, which `docs/MODEL-DECISION.md` shows can exceed 8 GiB
   (depth@1080p + CodeFormer = 5864 MiB, leaving 2.3 GiB for everything else).

The design is one class that owns a session and knows when to let go:

    with session("depth.onnx") as s:
        depth = s.run(image)
    # released here

and a budget check that refuses to start a model the card cannot hold
alongside what is already resident.

## What "released" means, and its limit

`onnxruntime.InferenceSession` has no explicit free. Dropping the last
reference and calling `gc.collect()` returns most memory, but the CUDA context
(~154 MiB measured) stays for the process lifetime — that is the driver, not
onnxruntime, and no amount of collecting returns it. The measurements in this
module account for that: they report the delta over a baseline taken after the
context exists, so a release is measured against what is actually recoverable.

## Deliberately not a cache

A model cache keyed by path would keep every model ever loaded resident, which
is the exact failure this is meant to prevent. Callers that want to hold a
session (the live path, which reloads depth every frame otherwise) hold the
object themselves. The `with` form exists for the post-capture path, where
holding two large models at once is the mistake.
"""

from __future__ import annotations

import gc
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Self

from photolab.infer.providers import make_session

# Total on the measured machine. Not hard-coded as truth: `device_total_mib()`
# reads it when pynvml is present, and this is the documented fallback.
KNOWN_CARD_MIB = 8188.0

# What is already spent before any model loads: the CUDA context and the
# onnxruntime runtime. Measured as the residual after releasing every session.
CONTEXT_OVERHEAD_MIB = 154.0


class VRAMError(RuntimeError):
    """A model cannot be loaded without exceeding the card."""


def _nvml() -> Any | None:
    """pynvml, or None when the optional dependency is absent."""
    try:
        import pynvml
    except ImportError:
        return None
    return pynvml


def _nvml_error() -> type[BaseException]:
    """The exception pynvml raises on a driver problem.

    Caught specifically rather than with bare `except Exception`: on a machine
    where NVML is present but the driver is unhappy (a container without the
    device, a driver mismatch), measurement must degrade to "unknown", never
    crash a capture.
    """
    nvml = _nvml()
    if nvml is None:
        return OSError
    return getattr(nvml, "NVMLError", OSError)


def device_used_mib() -> float | None:
    """Currently allocated device memory in MiB, or None without pynvml."""
    nvml = _nvml()
    if nvml is None:
        return None
    try:
        nvml.nvmlInit()
        handle = nvml.nvmlDeviceGetHandleByIndex(0)
        return nvml.nvmlDeviceGetMemoryInfo(handle).used / 2**20
    except _nvml_error():  # pragma: no cover - driver dependent
        return None


def device_total_mib() -> float:
    nvml = _nvml()
    if nvml is None:
        return KNOWN_CARD_MIB
    try:
        nvml.nvmlInit()
        handle = nvml.nvmlDeviceGetHandleByIndex(0)
        return nvml.nvmlDeviceGetMemoryInfo(handle).total / 2**20
    except _nvml_error():  # pragma: no cover - driver dependent
        return KNOWN_CARD_MIB


@dataclass
class VRAMReport:
    """What one session cost, measured rather than assumed."""

    model: str
    baseline_mib: float | None
    loaded_mib: float | None
    peak_mib: float | None
    card_mib: float

    @property
    def delta_mib(self) -> float | None:
        """Peak minus baseline: the number a budget should use."""
        if self.baseline_mib is None or self.peak_mib is None:
            return None
        return self.peak_mib - self.baseline_mib

    @property
    def share(self) -> float | None:
        d = self.delta_mib
        return None if d is None else d / self.card_mib

    def summary(self) -> str:
        if self.delta_mib is None:
            return f"{self.model}: VRAM not measurable (no pynvml)"
        return (
            f"{self.model}: +{self.delta_mib:.0f} MiB peak "
            f"({self.share:.0%} of {self.card_mib:.0f} MiB), "
            f"loaded +{(self.loaded_mib or 0) - (self.baseline_mib or 0):.0f} MiB"
        )


class ModelSession:
    """An inference session plus the record of how it was created.

    Constructed through `open_session()` or the `session()` context manager,
    both of which measure the VRAM baseline *before* the session exists so the
    delta is attributable to this model.
    """

    def __init__(
        self,
        model_path: str,
        providers: list[str] | None = None,
        *,
        strict: bool = False,
        sample_peak: bool = True,
    ) -> None:
        self.model_path = model_path
        self._baseline = device_used_mib() if sample_peak else None
        self._card = device_total_mib()
        self.session, self.providers = make_session(
            model_path, providers, strict=strict
        )
        loaded = device_used_mib() if sample_peak else None
        self.vram = VRAMReport(
            model=model_path.rsplit("/", 1)[-1],
            baseline_mib=self._baseline,
            loaded_mib=loaded,
            peak_mib=loaded,
            card_mib=self._card,
        )
        self._closed = False

    def run(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate to the session, updating the measured peak."""
        out = self.session.run(*args, **kwargs)
        self._sample()
        return out

    def _sample(self) -> None:
        used = device_used_mib()
        if used is not None and self.vram.peak_mib is not None:
            self.vram.peak_mib = max(self.vram.peak_mib, used)

    @property
    def input_names(self) -> list[str]:
        return [i.name for i in self.session.get_inputs()]

    def close(self) -> None:
        """Drop the session and collect, so the next model can have the memory."""
        if self._closed:
            return
        self._closed = True
        # The object may be referenced by onnxruntime internals; deleting the
        # attribute is what actually releases the reference.
        session = getattr(self, "session", None)
        if session is not None:
            del self.session
        gc.collect()
        try:  # torch may be resident even when this model is not
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass
        del session

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<ModelSession {self.model_path.rsplit('/', 1)[-1]} {self.providers.summary()}>"


@contextmanager
def session(
    model_path: str,
    providers: list[str] | None = None,
    *,
    strict: bool = False,
) -> Iterator[ModelSession]:
    """Open a model for the duration of a block, then release its memory.

    Use this in post-capture code, where holding two large models at once is
    how a run runs out of card.
    """
    ms = ModelSession(model_path, providers, strict=strict)
    try:
        yield ms
    finally:
        ms.close()


def check_budget(
    needed_mib: float,
    *,
    resident_mib: float = 0.0,
    card_mib: float | None = None,
    strict: bool = True,
) -> tuple[bool, str]:
    """Will `needed_mib` fit alongside `resident_mib` plus the context?

    Returns (fits, message). Refuses rather than attempting an allocation that
    will die mid-run, because an OOM halfway through a tiled restore leaves
    partial output and a confusing traceback.
    """
    card = card_mib if card_mib is not None else device_total_mib()
    used_now = device_used_mib()
    if used_now is None:
        return True, "VRAM not measurable (no pynvml); cannot check the budget"
    total_needed = needed_mib + resident_mib + CONTEXT_OVERHEAD_MIB
    if total_needed > card:
        msg = (
            f"needs {total_needed:.0f} MiB ({needed_mib:.0f} requested + "
            f"{resident_mib:.0f} resident + {CONTEXT_OVERHEAD_MIB:.0f} context) "
            f"but the card has {card:.0f} MiB. Tile the input or release a model."
        )
        if strict:
            raise VRAMError(msg)
        return False, msg
    return True, f"fits: {total_needed:.0f} of {card:.0f} MiB"
