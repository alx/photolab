"""Measurement harness for model benchmarks.

Every number in a photolab benchmark comes from here, so the harness is built
before any model is measured. Measuring first and standardising afterwards
means each model gets measured slightly differently, and the comparison is
worthless.

Three things this refuses to do, each because it has already caused a wrong
answer somewhere in this project:

* **Trust `get_available_providers()`.** onnxruntime-gpu lists providers its
  *build* supports, not ones that can actually load. A CUDA 13 build on a
  CUDA 12 machine advertises CUDA, then builds a CPU session. Only
  `InferenceSession.get_providers()` answers "what am I actually running on".
  Every result carries the session's own answer.

* **Report a single latency.** One run of a GPU model measures warmup, cache
  misses and luck. The harness discards a stated warmup, runs a stated
  number of iterations, and reports p50/p95/p99. The percentile is the unit.

* **Report VRAM without saying where it came from.** `nvidia-smi` polling and
  `pynvml` sampling disagree, and a long sampling interval under-reports peaks
  because it misses them. The method and interval are recorded in the result.

Determinism: the output checksum is the point. Two runs that produce different
checksums on the same input and seed means something changed that the
latency number cannot show -- a provider fallback, a nondeterministic kernel,
or a different code path. It is the cheapest lie-detector available.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

# A run is only meaningful if it is long enough to leave warmup behind and
# short enough to be repeatable. These are defaults, not laws: a caller with a
# slow model may lower `iterations`, and the result records what was used.
DEFAULT_WARMUP = 5
DEFAULT_ITERATIONS = 50
DEFAULT_VRAM_INTERVAL_MS = 10.0


@dataclass
class LatencyStats:
    """Percentiles, in milliseconds, over steady-state iterations."""

    iterations: int
    warmup: int
    p50: float
    p95: float
    p99: float
    mean: float
    stdev: float
    min: float
    max: float

    def summary(self) -> str:
        return (
            f"p50 {self.p50:7.2f} ms  p95 {self.p95:7.2f} ms  "
            f"p99 {self.p99:7.2f} ms  (n={self.iterations}, warmup={self.warmup})"
        )


@dataclass
class VramSample:
    """Peak VRAM above the idle baseline, and how it was observed."""

    method: str
    interval_ms: float
    idle_mib: float
    peak_mib: float
    delta_mib: float

    def summary(self) -> str:
        return (
            f"peak +{self.delta_mib:6.1f} MiB over {self.idle_mib:.0f} MiB idle "
            f"({self.method} @ {self.interval_ms:g} ms)"
        )


@dataclass
class BenchResult:
    """One model, one input, one environment. Everything needed to distrust it."""

    model: str
    model_path: str = ""
    model_sha256: str = ""
    input_shape: tuple[int, ...] = ()
    provider_requested: list[str] = field(default_factory=list)
    provider_actual: list[str] = field(default_factory=list)
    latency: LatencyStats | None = None
    vram: VramSample | None = None
    output_checksum: str = ""
    output_shape: tuple[int, ...] = ()
    # Two runs of the same call. Reports whether the model is even
    # deterministic, which decides whether its checksum means anything.
    repeat_delta: OutputDelta | None = None
    runtime: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def provider_fell_back(self) -> bool:
        """True when a non-CPU provider was asked for and the session is CPU."""
        wanted = [p for p in self.provider_requested if p != "CPUExecutionProvider"]
        return bool(wanted) and not any(
            p in self.provider_actual for p in wanted
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["provider_fell_back"] = self.provider_fell_back
        return d

    @property
    def deterministic(self) -> bool | None:
        """None when no repeat was measured -- not the same as deterministic."""
        return None if self.repeat_delta is None else self.repeat_delta.identical

    def row(self) -> str:
        prov = ",".join(p.replace("ExecutionProvider", "") for p in self.provider_actual)
        lat = self.latency.summary() if self.latency else "no latency"
        vram = f"  {self.vram.summary()}" if self.vram else ""
        det = ""
        if self.deterministic is False:
            det = f"  repeat: {self.repeat_delta.summary()}"
        flag = "  !! PROVIDER FELL BACK" if self.provider_fell_back else ""
        return f"{self.model:28s} [{prov}] {lat}{vram}{det}{flag}"


# -- VRAM sampling ----------------------------------------------------------
#
# Two ways to read VRAM, and the choice is recorded rather than hidden:
#
#   pynvml  - direct NVML query. Holding the handle is essential: nvmlInit and
#             nvmlShutdown cost ~12 ms together, against ~0.015 ms for a query
#             on a cached handle. Re-initialising per sample would make this as
#             slow as nvidia-smi and just as likely to miss a peak.
#   nvidia-smi - subprocess poll, works without pynvml, but costs ~19 ms per
#             call, so any interval below that is a fiction and peaks between
#             calls are invisible.
#
# Neither is exact at sub-interval granularity. A peak that lasts less than one
# interval is missed by both. That is why the effective interval goes in the
# result, not just the requested one.


class _NvmlReader:
    """Cached NVML handle so sampling stays cheap enough to be useful."""

    def __init__(self) -> None:
        self._pynvml = None
        self._handle = None

    def available(self) -> bool:
        try:
            import pynvml
        except ImportError:
            return False
        try:
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # NVML raises its own type plus OSError on odd drivers
            log.debug("NVML unavailable", exc_info=True)
            self._pynvml = None
            self._handle = None
            return False
        return True

    def read(self) -> float | None:
        if self._handle is None or self._pynvml is None:
            return None
        try:
            info = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
            return info.used / (1024 * 1024)
        except Exception:  # a dead handle must not kill a benchmark
            log.debug("NVML read failed", exc_info=True)
            return None

    def close(self) -> None:
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:  # shutdown failure is not actionable
                log.debug("NVML shutdown failed", exc_info=True)
            self._pynvml = None
            self._handle = None


_NVML = _NvmlReader()
_NVML_READY = _NVML.available()


_SMI_CALL_MS = 19.0  # measured on this machine; see docs/bench/


def _vram_total_mib_pynvml() -> float | None:
    return _NVML.read() if _NVML_READY else None


def _vram_total_mib_smi() -> float | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = out.stdout.strip().splitlines()[0].strip()
    try:
        return float(line)
    except ValueError:
        return None


class VramMonitor:
    """Samples total GPU memory while a callable runs.

    Deliberately samples *total* device memory rather than per-process
    allocations: it works for any backend, including ones that keep their own
    allocator (torch, TensorRT). The cost is that other processes on the GPU
    are also counted, so the idle baseline is taken immediately before the run
    and subtracted, and the result records both numbers.
    """

    def __init__(self, interval_ms: float = DEFAULT_VRAM_INTERVAL_MS) -> None:
        self.requested_interval_ms = interval_ms
        if _vram_total_mib_pynvml() is not None:
            self.method = "pynvml"
            self._read = _vram_total_mib_pynvml
            cost_ms = 0.015
        elif _vram_total_mib_smi() is not None:
            self.method = "nvidia-smi"
            self._read = _vram_total_mib_smi
            cost_ms = _SMI_CALL_MS
        else:
            self.method = "unavailable"
            self._read = lambda: None
            cost_ms = 0.0

        # Claiming a 10 ms interval while each read costs 19 ms is the kind of
        # number that reads as precision and is not. Record what is achieved.
        self.interval_ms = max(interval_ms, cost_ms)

    @property
    def available(self) -> bool:
        return self.method != "unavailable"

    def measure(self, fn: Callable[[], Any]) -> VramSample | None:
        if not self.available:
            return None
        idle = self._read()
        if idle is None:
            return None

        peak = idle
        stop = time.perf_counter()
        # Sample on a thread so a blocking GPU call still gets samples in.
        import threading

        running = threading.Event()
        running.set()

        def sampler() -> None:
            nonlocal peak
            while running.is_set():
                v = self._read()
                if v is not None and v > peak:
                    peak = v
                time.sleep(self.interval_ms / 1000.0)

        t = threading.Thread(target=sampler, daemon=True)
        t.start()
        try:
            fn()
        finally:
            running.clear()
            t.join(timeout=1.0)
            _ = stop

        return VramSample(
            method=self.method,
            interval_ms=self.interval_ms,
            idle_mib=float(idle),
            peak_mib=float(peak),
            delta_mib=float(peak - idle),
        )


# -- latency ---------------------------------------------------------------


def measure_latency(
    fn: Callable[[], Any],
    warmup: int = DEFAULT_WARMUP,
    iterations: int = DEFAULT_ITERATIONS,
) -> LatencyStats:
    """Time `fn` and return percentiles, discarding warmup runs.

    Warmup is not decoration: the first CUDA call triggers context creation,
    cuDNN autotuning and kernel compilation. Including it would report a number
    tens of times too high and make every model look broken.
    """
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")

    # Resolve the sync decision and pay any one-off import before the clock
    # starts. This is not part of warmup: it is measurement setup.
    _sync_if_cuda()

    for _ in range(warmup):
        fn()

    samples: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        fn()
        _sync_if_cuda()
        samples.append((time.perf_counter() - t0) * 1000.0)

    return _stats(samples, warmup)


# Resolved once at import, never inside a timed loop. `import torch` costs
# ~1.1 s on this machine, so importing it lazily inside the sync helper put a
# one-second spike into the samples and produced a p99 of 761 ms for a model
# whose worst real iteration was 43 ms.
_TORCH = None
_TORCH_CHECKED = False


def _torch_module():
    global _TORCH, _TORCH_CHECKED
    if not _TORCH_CHECKED:
        _TORCH_CHECKED = True
        try:
            import torch  # no import cost matters here: done once, at first use
        except ImportError:
            _TORCH = None
        else:
            _TORCH = torch
    return _TORCH


def _sync_needed() -> bool:
    """Whether the backend returns before the work is done.

    Only a genuinely asynchronous backend needs a synchronise. onnxruntime
    runs synchronously to its caller, so synchronising around it adds device
    round-trips for nothing; torch queues work and does need it.

    Resolved once, at first use, so the check never lands inside a timed
    iteration.
    """
    torch = _torch_module()
    return torch is not None and torch.cuda.is_available()


_SYNC = None


def _sync_if_cuda() -> None:
    """Make a timing measure completion rather than enqueue."""
    global _SYNC
    if _SYNC is None:
        _SYNC = _sync_needed()
    if not _SYNC:
        return
    torch = _torch_module()
    if torch is not None:
        torch.cuda.synchronize()


def _stats(samples: list[float], warmup: int) -> LatencyStats:
    arr = np.asarray(samples, dtype=np.float64)
    return LatencyStats(
        iterations=len(samples),
        warmup=warmup,
        p50=float(np.percentile(arr, 50)),
        p95=float(np.percentile(arr, 95)),
        p99=float(np.percentile(arr, 99)),
        mean=float(arr.mean()),
        # Sample stdev: the numbers are a sample of runs, not the population.
        stdev=float(statistics.stdev(arr)) if len(arr) > 1 else 0.0,
        min=float(arr.min()),
        max=float(arr.max()),
    )


# -- provenance ------------------------------------------------------------


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Hash a model file so a result can never be attributed to the wrong weights."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def checksum_output(out: np.ndarray) -> str:
    """Stable checksum of a model output, independent of array identity.

    Shape and dtype are hashed along with the data: hashing bytes alone makes
    a 2x3 and a 3x2 array of zeros identical, so a model that changed its
    output layout between runs would look unchanged. That is exactly the kind
    of silent change this checksum exists to catch.

    Rounding is applied so that last-bit float noise does not read as a
    different result -- but see `compare_outputs` for the limit of this
    approach. The whole-array checksum is an exact-reproducibility check only,
    and some CUDA kernels are not deterministic at all.
    """
    a = np.asarray(out)
    if a.dtype.kind == "f":
        a = np.round(a.astype(np.float64), 6)
    h = hashlib.sha256()
    h.update(f"{a.shape}|{a.dtype}".encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


@dataclass
class OutputDelta:
    """Numerical difference between two runs, because a checksum cannot say how much."""

    max_abs: float
    mean_abs: float
    identical: bool

    def summary(self) -> str:
        if self.identical:
            return "identical"
        return f"max {self.max_abs:.2e}  mean {self.mean_abs:.2e}"


def compare_outputs(a: np.ndarray, b: np.ndarray) -> OutputDelta:
    """Compare two outputs numerically.

    The checksum alone cannot answer the question this benchmark asks. Measured
    on DepthAnything V2 via CUDA on this machine, two identical calls on the
    same input differ by a mean of 1.1e-3, while the CUDA and CPU sessions
    differ by 2.7e-3 -- the same order of magnitude. So *no* checksum threshold
    separates "the provider changed" from "the same model ran twice".

    The provider must therefore be read from the session (which `bench`
    does), and this numeric delta is reported alongside so a reader can see
    how large the disagreement actually is. Quoting a checksum as proof of
    determinism would be quoting a number that cannot bear the weight.
    """
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        return OutputDelta(max_abs=float("inf"), mean_abs=float("inf"), identical=False)
    d = np.abs(x - y)
    return OutputDelta(
        max_abs=float(d.max()) if d.size else 0.0,
        mean_abs=float(d.mean()) if d.size else 0.0,
        identical=bool(np.array_equal(x, y)),
    )


def runtime_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for name in ("numpy", "onnxruntime", "cv2", "torch"):
        try:
            mod = __import__(name)
        except ImportError:
            continue
        versions[name] = str(getattr(mod, "__version__", "?"))
    try:
        import onnxruntime as ort

        versions["ort_build_providers"] = ",".join(ort.get_available_providers())
    except ImportError:
        pass
    return versions


def gpu_name() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return "unknown"


# -- the whole thing -------------------------------------------------------


def bench(
    model: str,
    fn: Callable[[], np.ndarray | Any],
    *,
    model_path: str | Path | None = None,
    input_shape: tuple[int, ...] = (),
    providers_requested: list[str] | None = None,
    providers_actual: list[str] | None = None,
    warmup: int = DEFAULT_WARMUP,
    iterations: int = DEFAULT_ITERATIONS,
    measure_vram: bool = True,
    vram_interval_ms: float = DEFAULT_VRAM_INTERVAL_MS,
) -> BenchResult:
    """Run one model and return a result complete enough to be checked.

    `fn` must run one inference and return the output array. `providers_actual`
    should be the session's own answer (`InferenceSession.get_providers()`);
    if omitted the result cannot claim a provider, which is itself recorded.
    """
    notes: list[str] = []
    checksum = ""
    out_shape: tuple[int, ...] = ()
    latency: LatencyStats | None = None
    vram: VramSample | None = None

    # VRAM first, then latency: they need separate passes because sampling
    # VRAM while timing adds overhead to every iteration.
    if measure_vram:
        def once() -> None:
            nonlocal checksum, out_shape
            out = fn()
            arr = np.asarray(out)
            checksum = checksum_output(arr)
            out_shape = tuple(arr.shape)

        vram = VramMonitor(vram_interval_ms).measure(once)
        if vram is None:
            notes.append("VRAM unavailable: no pynvml and no usable nvidia-smi")

    def timed() -> None:
        nonlocal checksum, out_shape
        out = fn()
        if not checksum:
            arr = np.asarray(out)
            checksum = checksum_output(arr)
            out_shape = tuple(arr.shape)

    latency = measure_latency(timed, warmup=warmup, iterations=iterations)

    if providers_actual is None:
        notes.append(
            "provider not reported by caller: actual provider unknown, so GPU "
            "use cannot be asserted from this result"
        )
        providers_actual = []

    # Is the model even deterministic? If not, its checksum cannot be used to
    # detect a provider change, and a reader needs to know that before
    # trusting any comparison between runs.
    repeat_delta: OutputDelta | None = None
    try:
        first = np.asarray(fn())
        second = np.asarray(fn())
        repeat_delta = compare_outputs(first, second)
        if not repeat_delta.identical:
            notes.append(
                f"model is not deterministic: two identical calls differ by "
                f"{repeat_delta.summary()}, so a checksum cannot distinguish a "
                f"provider change from run-to-run noise"
            )
    except Exception as exc:  # noqa: BLE001 - the model is a caller-supplied callable
        notes.append(f"repeat check failed: {exc}")

    result = BenchResult(
        model=model,
        model_path=str(model_path) if model_path else "",
        model_sha256=sha256_file(model_path) if model_path and Path(model_path).is_file() else "",
        input_shape=input_shape,
        provider_requested=list(providers_requested or []),
        provider_actual=list(providers_actual),
        latency=latency,
        vram=vram,
        output_checksum=checksum,
        output_shape=out_shape,
        repeat_delta=repeat_delta,
        runtime=runtime_versions(),
        notes=notes,
    )
    if result.provider_fell_back:
        result.notes.append(
            f"requested {result.provider_requested} but session built "
            f"{result.provider_actual}: this is CPU timing, not GPU"
        )
    return result


def dumps(results: list[BenchResult]) -> str:
    """JSON for keeping. Includes the environment, so a stale result is obvious."""
    return json.dumps(
        {
            "generated_by": "photolab.bench",
            "gpu": gpu_name(),
            "environment": runtime_versions(),
            "results": [r.to_dict() for r in results],
        },
        indent=2,
    )


def report(results: list[BenchResult]) -> str:
    """Human-readable table. Aligned so a regression is visible, not hunted."""
    if not results:
        return "no results"
    lines = [f"GPU: {gpu_name()}", ""]
    lines.extend(r.row() for r in results)
    notes = [(r.model, n) for r in results for n in r.notes]
    if notes:
        lines.append("")
        for model, note in notes:
            lines.append(f"  {model}: {note}")
    return "\n".join(lines)


def _force_cpu_env() -> None:
    """Helper for tests: make the next onnxruntime session CPU-only."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
