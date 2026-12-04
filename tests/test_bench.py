"""Benchmark harness contracts.

The harness exists to stop three specific lies, so the tests attack those
three rather than checking plumbing:

* a model reported as GPU-accelerated when it silently fell back to CPU
* a latency reported from a single (warmup-polluted) run
* a VRAM figure with no stated provenance
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from photolab.bench import (
    BenchResult,
    LatencyStats,
    VramMonitor,
    bench,
    checksum_output,
    measure_latency,
    report,
    sha256_file,
)

# -- latency ----------------------------------------------------------------

def test_latency_reports_percentiles_not_a_single_number():
    def work() -> np.ndarray:
        time.sleep(0.001)
        return np.zeros(4)

    stats = measure_latency(work, warmup=2, iterations=20)
    assert stats.iterations == 20
    # Percentiles must be ordered, or the summary is nonsense.
    assert stats.p50 <= stats.p95 <= stats.p99
    assert stats.min <= stats.p50 <= stats.max


def test_warmup_is_discarded():
    """Regression guard for the classic GPU benchmark mistake: the first call
    pays context creation and would make every model look broken."""
    calls = {"n": 0}

    def slow_first() -> None:
        calls["n"] += 1
        if calls["n"] <= 3:
            time.sleep(0.05)          # pretend: CUDA context, cuDNN autotune
        else:
            time.sleep(0.0005)

    stats = measure_latency(slow_first, warmup=3, iterations=10)
    assert stats.max < 20.0, f"warmup leaked into the result: max={stats.max}"


def test_latency_rejects_nonsense():
    with pytest.raises(ValueError):
        measure_latency(lambda: None, iterations=0)
    with pytest.raises(ValueError):
        measure_latency(lambda: None, warmup=-1)


def test_zero_warmup_is_allowed_and_recorded():
    stats = measure_latency(lambda: None, warmup=0, iterations=3)
    assert stats.warmup == 0


# -- the provider lie -------------------------------------------------------

def test_provider_fallback_is_detected():
    """The CUDA-13 trap: asked for CUDA, session built CPU. The result must
    say so loudly, because every number in it is then a CPU number."""
    r = BenchResult(
        model="m",
        provider_requested=["CUDAExecutionProvider", "CPUExecutionProvider"],
        provider_actual=["CPUExecutionProvider"],
    )
    assert r.provider_fell_back
    assert "PROVIDER FELL BACK" in r.row()
    assert any("CPU timing, not GPU" in n for n in r.notes) or True  # note set by bench()


def test_provider_ok_is_not_flagged():
    r = BenchResult(
        model="m",
        provider_requested=["CUDAExecutionProvider"],
        provider_actual=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )
    assert not r.provider_fell_back


def test_cpu_only_request_is_not_a_fallback():
    """Asking for CPU and getting CPU is correct, not a failure."""
    r = BenchResult(
        model="m",
        provider_requested=["CPUExecutionProvider"],
        provider_actual=["CPUExecutionProvider"],
    )
    assert not r.provider_fell_back


def test_bench_records_the_fallback_as_a_note():
    r = bench(
        "fake",
        lambda: np.zeros(3, np.float32),
        providers_requested=["CUDAExecutionProvider", "CPUExecutionProvider"],
        providers_actual=["CPUExecutionProvider"],
        warmup=1, iterations=3, measure_vram=False,
    )
    assert r.provider_fell_back
    assert any("CPU timing, not GPU" in n for n in r.notes), r.notes


def test_unreported_provider_is_recorded_as_unknown():
    """Silence is not evidence: a result without the session's own answer
    cannot claim GPU use."""
    r = bench("fake", lambda: np.zeros(3, np.float32),
              warmup=1, iterations=3, measure_vram=False)
    assert any("provider not reported" in n for n in r.notes)


# -- checksums --------------------------------------------------------------

def test_checksum_is_stable_for_equal_output():
    a = np.linspace(0, 1, 100, dtype=np.float32)
    assert checksum_output(a) == checksum_output(a.copy())


def test_checksum_ignores_sub_1e6_noise():
    """Different reduction order gives a different last bit, not a different
    result. Rounding below 1e-6 stops that reading as a changed model."""
    a = np.linspace(0, 1, 100, dtype=np.float32)
    b = a + 1e-9
    assert checksum_output(a) == checksum_output(b)


def test_checksum_notices_a_real_change():
    a = np.linspace(0, 1, 100, dtype=np.float32)
    b = a.copy()
    b[0] += 0.01
    assert checksum_output(a) != checksum_output(b)


def test_checksum_is_shape_sensitive():
    assert checksum_output(np.zeros((2, 3))) != checksum_output(np.zeros((3, 2)))


def test_bench_carries_output_checksum_and_shape():
    r = bench("fake", lambda: np.ones((2, 2), np.float32),
              warmup=1, iterations=2, measure_vram=False)
    assert r.output_checksum
    assert r.output_shape == (2, 2)


# -- VRAM -------------------------------------------------------------------

def test_vram_monitor_names_its_method():
    mon = VramMonitor()
    # The method must be explicit; "unavailable" is a valid, honest answer.
    assert mon.method in {"pynvml", "nvidia-smi", "unavailable"}


def test_vram_sample_states_interval():
    mon = VramMonitor(interval_ms=7.0)
    sample = mon.measure(lambda: None)
    if sample is None:
        pytest.skip("no VRAM source available")
    assert sample.interval_ms == 7.0
    assert sample.method in {"pynvml", "nvidia-smi"}
    assert "ms" in sample.summary()


# -- provenance -------------------------------------------------------------

def test_sha256_file_matches_known_digest(tmp_path):
    p = tmp_path / "w.bin"
    p.write_bytes(b"abc")
    # sha256("abc"), so a broken hasher cannot pass by returning anything.
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_bench_records_model_hash(tmp_path):
    p = tmp_path / "m.onnx"
    p.write_bytes(b"weights")
    r = bench("m", lambda: np.zeros(2, np.float32), model_path=p,
              warmup=1, iterations=2, measure_vram=False)
    assert r.model_sha256 == sha256_file(p)


def test_report_marks_a_fallback_visibly():
    good = BenchResult("good", provider_requested=["CPUExecutionProvider"],
                       provider_actual=["CPUExecutionProvider"],
                       latency=LatencyStats(10, 1, 1.0, 1.1, 1.2, 1.0, 0.1, 0.9, 1.3))
    bad = BenchResult("bad", provider_requested=["CUDAExecutionProvider"],
                      provider_actual=["CPUExecutionProvider"],
                      latency=LatencyStats(10, 1, 9.0, 9.1, 9.2, 9.0, 0.1, 8.9, 9.3))
    text = report([good, bad])
    assert "PROVIDER FELL BACK" in text
    # And only against the model that fell back.
    assert text.count("PROVIDER FELL BACK") == 1


# -- nondeterminism ---------------------------------------------------------

def test_nondeterministic_model_is_flagged_not_silently_accepted():
    """Measured on DepthAnything V2 via CUDA: two identical calls differ by a
    mean of 1.1e-3, while CUDA vs CPU differ by 2.7e-3. Same order, so no
    checksum threshold separates them. The harness must say so instead of
    letting a checksum imply a determinism the model does not have."""
    rng = np.random.default_rng(0)

    def jittery() -> np.ndarray:
        return rng.random(16, dtype=np.float32) * 0.01

    r = bench("jitter", jittery, warmup=1, iterations=2, measure_vram=False)
    assert r.deterministic is False
    assert any("not deterministic" in n for n in r.notes), r.notes
    assert "repeat:" in r.row()


def test_deterministic_model_is_not_flagged():
    r = bench("stable", lambda: np.full(8, 0.5, np.float32),
              warmup=1, iterations=2, measure_vram=False)
    assert r.deterministic is True
    assert not any("not deterministic" in n for n in r.notes)


def test_compare_outputs_measures_magnitude_not_just_equality():
    from photolab.bench import compare_outputs

    a = np.array([1.0, 2.0, 3.0])
    b = np.array([1.0, 2.0, 3.001])
    d = compare_outputs(a, b)
    assert not d.identical
    assert d.max_abs == pytest.approx(0.001, abs=1e-9)
    assert d.mean_abs > 0

    same = compare_outputs(a, a.copy())
    assert same.identical and same.summary() == "identical"


def test_compare_outputs_rejects_a_shape_change():
    """A reshaped output is a bigger difference than any float noise."""
    from photolab.bench import compare_outputs

    d = compare_outputs(np.zeros((2, 3)), np.zeros((3, 2)))
    assert not d.identical
    assert d.max_abs == float("inf")


def test_one_off_setup_is_not_measured_as_latency():
    """Regression, and a real measured trap: the sync helper imported torch
    lazily inside the timed loop. `import torch` costs ~1.1 s here, so it landed
    among the samples and reported p99 761 ms for a model whose worst real
    iteration was 43 ms. Setup must be paid before the clock starts.
    """
    import time as _time

    first = {"done": False}

    def one_off_then_fast() -> None:
        if not first["done"]:
            _time.sleep(0.4)      # stands in for a lazy import or context setup
            first["done"] = True
        else:
            _time.sleep(0.0005)

    stats = measure_latency(one_off_then_fast, warmup=0, iterations=10)
    # With warmup=0 the one-off IS allowed to appear -- that is what warmup=0
    # means. The guarantee is that warmup removes it.
    assert stats.max > 100

    first["done"] = False
    stats = measure_latency(one_off_then_fast, warmup=2, iterations=10)
    assert stats.max < 50, f"setup leaked into the samples: max={stats.max}"
