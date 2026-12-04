"""One place that decides which execution provider a session will use, and
records what actually happened.

This module exists because of two specific failures, both of which were silent:

1. **`get_available_providers()` lies.** onnxruntime-gpu advertises
   `CUDAExecutionProvider` whenever the wheel is a GPU build, even when the CUDA
   libraries it needs are missing. It then builds a CPU session without
   complaint. Only `InferenceSession.get_providers()` reports the truth.

2. **TensorRT is advertised and not installed.** Requesting it prints an error
   to stderr and then builds a CPU session, which measured 605.9 ms against
   CUDA's 18.5 ms. A benchmark that trusted the request would have published
   "TensorRT is 33x slower than CUDA" -- backwards, and plausible enough to
   survive review.

Both are the same failure shape: the requested provider is not the built
provider, and nothing raises. So the mechanism here is a single function that
returns a `ProviderRecord` describing both, plus a decision about whether the
fallback is acceptable. The record is meant to travel with every result -- a
benchmark number is only a GPU number if the session says so.

## The preload, and why it lives here

`_preload_packaged_cuda_libs()` makes the pip-installed `nvidia-*-cu12` wheels
resolvable. They install `libcudnn.so.9` under `site-packages/nvidia/*/lib`,
where the dynamic loader does not search, and `LD_LIBRARY_PATH` is read once at
process start so setting it at runtime does nothing.

Forgetting it is invisible in the worst way: the session builds, runs, and
produces correct output -- on the CPU. RVM measured 10.20 ms instead of
2.86 ms that way, and the only symptom was a slow number.

It used to be a private function inside `depth.py`, which meant every new model
path had to know to call it. A helper that silently degrades performance when
omitted does not belong inside one of its callers.
"""

from __future__ import annotations

import ctypes
import logging
import sysconfig
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import onnxruntime as ort

log = logging.getLogger(__name__)

CUDA = "CUDAExecutionProvider"
CPU = "CPUExecutionProvider"
TENSORRT = "TensorrtExecutionProvider"


class ProviderFallback(RuntimeError):
    """A GPU provider was requested and the session came back CPU-only.

    Raised only in strict mode. In lenient mode the same condition produces a
    warning and a `ProviderRecord` with `fell_back=True`, because an
    interactive run that quietly uses the CPU is slow but not wrong, whereas a
    benchmark that does so is a wrong number.
    """


@dataclass(frozen=True)
class ProviderRecord:
    """What was asked for, what was built, and whether they differ."""

    requested: tuple[str, ...]
    actual: tuple[str, ...]
    fell_back: bool
    cuda_libs_preloaded: int
    onnxruntime_version: str

    @property
    def on_gpu(self) -> bool:
        return CUDA in self.actual

    def summary(self) -> str:
        mark = "!! PROVIDER FELL BACK" if self.fell_back else ""
        return (
            f"requested {'/'.join(_short(self.requested))} "
            f"-> {'/'.join(_short(self.actual))} "
            f"(onnxruntime {self.onnxruntime_version}, "
            f"{self.cuda_libs_preloaded} cuda libs preloaded) {mark}"
        ).strip()

    def as_dict(self) -> dict[str, Any]:
        """Sidecar form. Deliberately flat: this is read by humans debugging
        a surprising number, not by the pipeline."""
        return {
            "requested": list(self.requested),
            "actual": list(self.actual),
            "fell_back": self.fell_back,
            "cuda_libs_preloaded": self.cuda_libs_preloaded,
            "onnxruntime_version": self.onnxruntime_version,
        }


def _short(providers: tuple[str, ...]) -> list[str]:
    return [p.replace("ExecutionProvider", "") for p in providers]


@lru_cache(maxsize=1)
def preload_cuda_libs() -> int:
    """Make pip-installed CUDA libraries resolvable, returning how many loaded.

    `nvidia-*-cu12` wheels install libcudnn.so.9 and friends under
    `site-packages/nvidia/*/lib`. The dynamic loader does not search there, and
    glibc reads `LD_LIBRARY_PATH` exactly once at process start, so setting it
    from Python is too late. Importing the nvidia namespace package does not fix
    it either. Preloading with RTLD_GLOBAL does, because the loader then already
    has the sonames satisfied when onnxruntime dlopens its CUDA provider.

    Cached: `ctypes.CDLL` on an already-loaded library is cheap but not free,
    and the answer cannot change within a process.
    """
    nvidia = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    if not nvidia.is_dir():
        return 0

    loaded = 0
    for so in sorted(nvidia.glob("*/lib/*.so*")):
        try:
            ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            # A lib needing a CUDA 13 runtime fails on a CUDA 12 box; that is
            # not fatal, the ones that matter load.
            log.debug("could not preload %s", so.name)
        else:
            loaded += 1
    return loaded


def default_request(cpu: bool = False) -> list[str]:
    """The provider list to ask for.

    CUDA first with CPU as fallback, rather than CPU-only, so a machine with a
    working GPU uses it and a machine without one still runs. TensorRT is never
    included: see `verify` and the module docstring.
    """
    if cpu:
        return [CPU]
    return [CUDA, CPU]


def verify(
    session: Any,
    requested: list[str] | tuple[str, ...],
    *,
    strict: bool = False,
) -> ProviderRecord:
    """Build a record from a session that has already been created.

    `session` is anything exposing `get_providers()` -- an
    `InferenceSession`, including the ones held by `OnnxDepthEstimator`.
    """
    actual = tuple(session.get_providers())
    requested_t = tuple(requested)
    wanted_gpu = any(p in (CUDA, TENSORRT) for p in requested_t)
    fell_back = wanted_gpu and not any(p in actual for p in (CUDA, TENSORRT))
    record = ProviderRecord(
        requested=requested_t,
        actual=actual,
        fell_back=fell_back,
        cuda_libs_preloaded=preload_cuda_libs() if wanted_gpu else 0,
        onnxruntime_version=ort.__version__,
    )
    if fell_back:
        message = (
            f"{record.summary()} -- requested a GPU provider and onnxruntime "
            f"built a CPU-only session. Numbers measured now are CPU numbers. "
            f"If you asked for TensorRT: it is advertised by "
            f"get_available_providers() even when not installed."
        )
        if strict:
            raise ProviderFallback(message)
        log.warning(message)
    return record


def make_session(
    model_path: str,
    providers: list[str] | None = None,
    *,
    strict: bool = False,
    options: ort.SessionOptions | None = None,
) -> tuple[Any, ProviderRecord]:
    """Create a session and the record describing how it was created.

    The preload happens before the session is built, so a caller cannot forget
    it and silently get a CPU session. That ordering is the whole point of this
    function existing.
    """
    chosen = list(providers) if providers is not None else default_request()
    # Only preload when a GPU provider is actually wanted: loading 28 CUDA
    # libraries for a deliberate CPU run is wasted startup time, and it would
    # make the record claim a preload that had no bearing on the result.
    if any(p in (CUDA, TENSORRT) for p in chosen):
        preload_cuda_libs()
    session = ort.InferenceSession(
        model_path,
        options or ort.SessionOptions(),
        providers=chosen,
    )
    record = verify(session, chosen, strict=strict)
    return session, record
