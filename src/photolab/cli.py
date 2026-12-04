"""Command line interface.

argparse rather than a framework: zero dependencies, and `--dry-run`-everywhere
is easy to reason about when every subcommand builds its plan before acting.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from photolab import __version__
from photolab.capture.file import FileBackend, expand_inputs
from photolab.capture.v4l2 import DEFAULT_FORMAT, DEFAULT_SIZE, FORMATS, V4L2Backend
from photolab.config import (
    Recipe,
    calibration_dir,
    list_presets,
    load_preset,
    load_recipe,
    neutral_recipe,
)
from photolab.io.write import DEFAULT_SUFFIX, write
from photolab.metrics import (
    compare,
    dumps,
    report,
)
from photolab.metrics import measure as measure_buf
from photolab.pipeline.base import (
    Pipeline,
    StageContext,
    available_stages,
    make_stage,
)

log = logging.getLogger("photolab")


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    level = logging.DEBUG if args.verbose else logging.INFO
    _configure_logging(level)

    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        log.info("interrupted")
        return 130
    except (RuntimeError, ValueError, FileNotFoundError, KeyError, TypeError) as exc:
        log.error("%s", exc)
        if args.verbose:
            raise
        return 1


def _configure_logging(level: int) -> None:
    """Install a stderr handler idempotently.

    `logging.basicConfig` only does anything on the first call in a process,
    so a second main() invocation (tests, or a library embedding photolab)
    would silently log nowhere. Attach our own handler instead and replace any
    handler we previously installed.
    """
    root = logging.getLogger("photolab")
    root.setLevel(level)
    for handler in list(root.handlers):
        if getattr(handler, "_photolab", False):
            root.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    handler._photolab = True  # type: ignore[attr-defined]
    root.addHandler(handler)
    root.propagate = False


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="photolab",
        description="Capture from a laptop webcam and run an enhancement pipeline.",
    )
    p.add_argument("--version", action="version", version=f"photolab {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    _add_capture(sub)
    _add_process(sub)
    _add_measure(sub)
    _add_corpus(sub)
    _add_list_stages(sub)
    _add_bench(sub)
    _add_degrade(sub)
    _add_identity(sub)
    _add_presets(sub)
    return p


def _add_capture(sub: argparse._SubParsersAction) -> None:
    c = sub.add_parser("capture", help="capture from the webcam and process")
    c.add_argument("-o", "--output", default=None,
                   help=f"output path (default: capture-<timestamp>{DEFAULT_SUFFIX})")
    c.add_argument("--preset", default=None, help="preset name to apply")
    c.add_argument("--recipe", default=None, help="recipe TOML to apply (overrides --preset)")
    c.add_argument("--device", default="/dev/video0", help="V4L2 device (default /dev/video0)")
    c.add_argument("--format", default=DEFAULT_FORMAT, choices=sorted(FORMATS),
                   help=f"capture format (default {DEFAULT_FORMAT}; mjpeg is ~6x faster)")
    c.add_argument("--size", default=f"{DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]}",
                   help=f"WxH to request (default {DEFAULT_SIZE[0]}x{DEFAULT_SIZE[1]})")
    c.add_argument("--countdown", type=float, default=0.0,
                   help="seconds to wait before grabbing (default 0)")
    c.add_argument("--dump-stages", default=None, metavar="DIR",
                   help="write one JPEG per pipeline stage into DIR")
    c.add_argument("--keep-raw", action="store_true",
                   help="also write the unprocessed capture next to the output")
    c.add_argument("--dry-run", action="store_true",
                   help="print the effective recipe and exit without touching hardware")
    c.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)
    _add_depth_options(c)
    c.set_defaults(func=cmd_capture)


def _add_depth_options(p: argparse.ArgumentParser) -> None:
    """Depth flags shared by capture and process.

    Bokeh needs a depth map and refuses to invent one, so the backend is an
    explicit choice rather than a silent default. `--allow-synthetic-depth` is
    named to sound like the cheat it is.
    """
    p.add_argument("--depth-model", default=None, metavar="PATH",
                   help="ONNX depth model for the bokeh stage (DepthAnything V2)")
    p.add_argument("--allow-synthetic-depth", action="store_true",
                   help="let bokeh use fake geometry instead of a model (preview only)")


def _add_process(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("process", help="run the pipeline over existing files")
    p.add_argument("inputs", nargs="+", help="image files or directories")
    p.add_argument("-o", "--output", default=None,
                   help="output file (single input) or directory (multiple inputs)")
    p.add_argument("--preset", default=None, help="preset name to apply")
    p.add_argument("--recipe", default=None, help="recipe TOML to apply (overrides --preset)")
    p.add_argument("--dump-stages", default=None, metavar="DIR",
                   help="write one JPEG per pipeline stage into DIR")
    p.add_argument("--dry-run", action="store_true",
                   help="print the effective recipe and the files that would be written")
    _add_depth_options(p)
    p.set_defaults(func=cmd_process)


def _add_measure(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "measure",
        help="print objective metrics for images (and optionally compare a pair)",
    )
    p.add_argument("inputs", nargs="*", help="image files or directories")
    p.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), default=None,
                   help="report the relative change between two images")
    p.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    p.set_defaults(func=cmd_measure)


def _add_corpus(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "corpus",
        help="capture a regression corpus from the webcam (one PNG per shot)",
    )
    p.add_argument("outdir", nargs="?", default="tests/fixtures/corpus",
                   help="directory to write into (default tests/fixtures/corpus)")
    p.add_argument("--device", default="/dev/video0", help="V4L2 device")
    p.add_argument("--size", default="1920x1080", help="WxH to request")
    p.add_argument("--settle", type=float, default=0.6,
                   help="seconds to discard frames before each shot, to let exposure settle")
    p.add_argument("--shots", default="neutral",
                   help="comma-separated shot names; hold still during each")
    p.set_defaults(func=cmd_corpus)


def _add_list_stages(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("list-stages", help="list registered pipeline stages")
    p.set_defaults(func=cmd_list_stages)


def _add_identity(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "identity",
        help="check that a processed face is still the same person",
    )
    p.add_argument("reference", help="clean reference image of the subject")
    p.add_argument("test", nargs="+", help="processed image(s) to check")
    p.add_argument("--detector", required=True, metavar="PATH",
                   help="YuNet ONNX face detector")
    p.add_argument("--recogniser", required=True, metavar="PATH",
                   help="SFace ONNX face recogniser")
    p.add_argument("--threshold", type=float, default=None,
                   help="cosine threshold (default: module default, 0.60)")
    p.add_argument("--json", default=None, metavar="PATH",
                   help="also write results as JSON to PATH")
    p.set_defaults(func=cmd_identity)


def _add_bench(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "bench",
        help="measure a model's latency, VRAM and determinism on one image",
    )
    p.add_argument("image", help="input image")
    p.add_argument("--depth-model", default=None, metavar="PATH",
                   help="ONNX depth model to benchmark")
    p.add_argument("--cpu", action="store_true",
                   help="force the CPU provider, to prove the GPU path is real")
    p.add_argument("--warmup", type=int, default=5, help="runs to discard first")
    p.add_argument("--iterations", type=int, default=30, help="timed runs")
    p.add_argument("--no-vram", action="store_true", help="skip VRAM sampling")
    p.add_argument("--json", default=None, metavar="PATH",
                   help="also write the raw result as JSON to PATH")
    p.set_defaults(func=cmd_bench)


def _add_degrade(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "degrade",
        help="build a known-answer degradation ladder from one sharp reference",
    )
    p.add_argument("reference", help="a genuinely sharp image")
    p.add_argument("--outdir", default="tests/fixtures/sharp",
                   help="where to write clean.png and the rungs")
    p.add_argument("--levels", default=None,
                   help="comma-separated level names to keep (default: all)")
    p.set_defaults(func=cmd_degrade)


def _add_presets(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("presets", help="list or show presets")
    p.add_argument("name", nargs="?", default=None, help="show one preset")
    p.add_argument("--dry-run", action="store_true",
                   help="validate presets without constructing their stages")
    p.set_defaults(func=cmd_presets)


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------

def cmd_capture(args: argparse.Namespace) -> int:
    recipe = _resolve_recipe(args)
    pipe = recipe.to_pipeline()
    ctx = _stage_context(args)

    out = Path(args.output) if args.output else Path(f"capture-{_stamp()}{DEFAULT_SUFFIX}")
    size = _parse_size(args.size)

    if args.dry_run:
        _print_plan(recipe, pipe, out, inputs=None)
        return 0

    if args.fake:
        from photolab.capture.fake import FakeBackend
        backend: Any = FakeBackend(size=size, count=1)
    else:
        backend = V4L2Backend(device=args.device, size=size, fmt=args.format)

    try:
        if args.countdown > 0:
            _countdown(args.countdown)
        raw = backend.grab()
        log.info("captured %dx%d from %s (%s)", raw.width, raw.height,
                 getattr(backend, "device", "fake"), getattr(backend, "format", "-"))
    finally:
        backend.close()

    dump_dir = Path(args.dump_stages) if args.dump_stages else None
    started = time.perf_counter()
    result = pipe.run(raw, ctx, dump_dir=dump_dir)
    elapsed = time.perf_counter() - started

    sidecar = {
        "tool": f"photolab {__version__}",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "recipe": recipe.to_dict(),
        "source": raw.meta,
        "trace": pipe.trace,
        "elapsed_ms": round(elapsed * 1000.0, 2),
    }
    write(result, out, sidecar=sidecar, keep_raw=args.keep_raw, raw_buf=raw)
    log.info("wrote %s in %.0f ms", out, elapsed * 1000.0)
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    recipe = _resolve_recipe(args)
    pipe = recipe.to_pipeline()
    ctx = _stage_context(args)

    paths = expand_inputs(args.inputs)
    if not paths:
        raise FileNotFoundError(f"no input images found in {args.inputs}")
    missing = [p for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "input file(s) not found: " + ", ".join(str(p) for p in missing)
        )

    outputs = _plan_outputs(paths, args.output)
    if args.dry_run:
        _print_plan(recipe, pipe, None, inputs=list(zip(paths, outputs)))
        return 0

    dump_dir = Path(args.dump_stages) if args.dump_stages else None
    failures = 0
    for src, dst in zip(paths, outputs):
        try:
            raw = FileBackend([src]).grab()
            result = pipe.run(raw, ctx, dump_dir=dump_dir)
            write(result, dst, sidecar={
                "tool": f"photolab {__version__}",
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "recipe": recipe.to_dict(),
                "source": {"path": str(src)},
                "trace": pipe.trace,
            })
            log.info("%s -> %s", src.name, dst)
        except Exception as exc:  # noqa: BLE001 - one bad file must not abort a batch
            log.error("%s: %s", src, exc)
            failures += 1

    if failures:
        log.error("%d of %d file(s) failed", failures, len(paths))
        return 1
    return 0


def cmd_measure(args: argparse.Namespace) -> int:
    """Print metrics. This is the tool that replaces "looks better to me"."""
    max_width = 46
    if args.compare:
        before_path, after_path = args.compare
        for p in (before_path, after_path):
            if not Path(p).is_file():
                raise FileNotFoundError(f"image not found: {p}")
        before = measure_buf(FileBackend([before_path]).grab())
        after = measure_buf(FileBackend([after_path]).grab())
        if args.json:
            import json as _json

            print(_json.dumps({
                "before": {"path": before_path, **before.to_dict()},
                "after": {"path": after_path, **after.to_dict()},
                "delta": compare(before, after),
            }, indent=2))
            return 0

        print(f"{'metric':<16} {'before':>10} {'after':>10} {'change':>10}")
        for key in ("mean_luma", "contrast", "local_contrast", "sharpness",
                    "hf_noise", "chroma", "subject_delta", "clipped"):
            b = getattr(before, key)
            a = getattr(after, key)
            change = "" if abs(b) < 1e-9 else f"{(a - b) / b * 100:+.1f}%"
            print(f"{key:<16} {b:>10.4f} {a:>10.4f} {change:>10}")
        return 0

    if not args.inputs:
        raise ValueError("give some images to measure, or use --compare BEFORE AFTER")
    paths = expand_inputs(args.inputs)
    if not paths:
        raise FileNotFoundError(f"no input images found in {args.inputs}")
    rows = report([str(p) for p in paths])

    if args.json:
        print(dumps(rows))
        return 0

    header = f"{'file':<{max_width}} {'luma':>6} {'subj':>7} {'contr':>7} {'local':>7} {'noise':>8} {'clip':>6}"
    print(header)
    print("-" * len(header))
    for row in rows:
        name = Path(row["path"]).name
        print(
            f"{name[:max_width]:<{max_width}} {row['mean_luma']:>6.3f} "
            f"{row['subject_delta']:>+7.3f} {row['contrast']:>7.3f} "
            f"{row['local_contrast']:>7.3f} {row['hf_noise']:>8.4f} {row['clipped']:>6.3f}"
        )
    return 0


def cmd_corpus(args: argparse.Namespace) -> int:
    """Capture named shots, discarding frames first so exposure settles.

    Frames arriving while the sensor is still adjusting are the main reason a
    "baseline" is not reproducible, so every shot throws away `--settle`
    seconds of them before grabbing.
    """
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    size = _parse_size(args.size)
    shots = [s.strip() for s in args.shots.split(",") if s.strip()]
    if not shots:
        raise ValueError("--shots must name at least one shot")

    backend = V4L2Backend(device=args.device, size=size, fmt=DEFAULT_FORMAT)
    written = []
    try:
        # One throwaway frame: the first read after open is often mis-exposed.
        backend.grab()
        for name in shots:
            log.info("shot %r — hold still", name)
            deadline = time.perf_counter() + args.settle
            while time.perf_counter() < deadline:
                backend.grab()
            raw = backend.grab()
            path = write(raw, outdir / f"{name}.png")
            written.append(path)
            log.info("wrote %s", path)
    finally:
        backend.close()

    # Report immediately: a corpus whose shots are indistinguishable (a light
    # that never changed) is worse than no corpus, because it looks like
    # coverage. Say so here rather than discovering it months later.
    print(f"{'shot':<18} {'mean':>6} {'contr':>7} {'local':>7} {'noise':>8} {'sharp':>9}")
    for path in written:
        m = measure_buf(FileBackend([path]).grab())
        print(f"{path.stem:<18} {m.mean_luma:>6.3f} {m.contrast:>7.3f} "
              f"{m.local_contrast:>7.3f} {m.hf_noise:>8.4f} {m.sharpness:>9.5f}")

    if len(written) > 1:
        ms = [measure_buf(FileBackend([p]).grab()) for p in written]
        spread = max(m.mean_luma for m in ms) - min(m.mean_luma for m in ms)
        if spread < 0.02:
            log.warning(
                "all shots have nearly identical brightness (spread %.3f); "
                "the intended difference between them probably did not happen",
                spread,
            )
    return 0


def cmd_list_stages(args: argparse.Namespace) -> int:
    for name in available_stages():
        stage = make_stage(name)
        doc = (stage.__doc__ or "").strip().splitlines()
        summary = doc[0] if doc else ""
        print(f"{name:16s} {summary}")
    return 0


def cmd_presets(args: argparse.Namespace) -> int:
    names = list_presets()
    if args.name:
        recipe = load_preset(args.name)
        if not args.dry_run:
            recipe.to_pipeline()  # validates that every stage exists
        print(recipe.to_toml())
        return 0
    if not names:
        print("no presets found", file=sys.stderr)
        return 1
    for name in names:
        try:
            recipe = load_preset(name)
            detail = f"{len(recipe.stages)} stage(s)"
            if not args.dry_run:
                recipe.to_pipeline()
        except Exception as exc:  # noqa: BLE001 - a broken preset must not hide the others
            detail = f"INVALID: {exc}"
        print(f"{name:20s} {detail}")
    return 0


def cmd_degrade(args: argparse.Namespace) -> int:
    """Write a clean reference and its damaged copies for restorer benchmarks."""
    from photolab.degrade import LADDER, build_ladder
    from photolab.metrics import measure as measure_buf

    ref = Path(args.reference)
    if not ref.is_file():
        raise FileNotFoundError(f"reference not found: {ref}")

    levels = LADDER
    if args.levels:
        wanted = {s.strip() for s in args.levels.split(",") if s.strip()}
        levels = tuple(lv for lv in LADDER if lv.name in wanted)
        missing = wanted - {lv.name for lv in LADDER}
        if missing:
            raise ValueError(
                f"unknown level(s): {', '.join(sorted(missing))}; "
                f"choose from {', '.join(lv.name for lv in LADDER)}"
            )

    buf = FileBackend([args.reference]).grab()
    written = build_ladder(buf, Path(args.outdir), levels=levels)

    print(f"{'sample':<18} {'sharpness':>10} {'detail':<40}")
    for name, path in written.items():
        m = measure_buf(FileBackend([path]).grab())
        detail = "reference" if name == "clean" else path.stem
        print(f"{path.stem:<18} {m.sharpness:>10.5f} {detail:<40}")

    # A ladder whose top rung is not sharper than its bottom rung is not a
    # ladder, and would silently make every restorer look identical.
    clean_sharp = measure_buf(FileBackend([written["clean"]]).grab()).sharpness
    if levels:
        worst = measure_buf(FileBackend([written[levels[-1].name]]).grab()).sharpness
        if worst >= clean_sharp:
            log.warning(
                "the most degraded level is not measurably softer than the "
                "reference (%.5f vs %.5f); the reference may already be soft",
                worst, clean_sharp,
            )
    return 0


def cmd_identity(args: argparse.Namespace) -> int:
    """Compare each test image's face against a clean reference of the subject.

    Exits non-zero when a face is missing or the subject changed, so this can
    gate a pipeline run rather than merely print a number.
    """
    from dataclasses import asdict

    from photolab.identity import (
        DEFAULT_THRESHOLD,
        FAILURE_MODES,
        FaceEmbedder,
        IdentityError,
    )

    threshold = DEFAULT_THRESHOLD if args.threshold is None else args.threshold
    try:
        embedder = FaceEmbedder(args.detector, args.recogniser)
    except IdentityError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    reference = FileBackend([args.reference]).grab()
    rows: list[dict[str, Any]] = []
    failures = 0
    for path in args.test:
        test = FileBackend([path]).grab()
        result = embedder.compare(reference, test, threshold=threshold)
        row = {"image": str(path), **asdict(result)}
        rows.append(row)
        if result.error is not None:
            failures += 1
            print(f"{path}: NO FACE — {result.error}")
        elif not result.same_person:
            failures += 1
            print(
                f"{path}: DIFFERENT PERSON — cosine {result.cosine:.3f} "
                f"< {threshold:.2f}"
            )
        else:
            print(
                f"{path}: same person — cosine {result.cosine:.3f} "
                f"(threshold {threshold:.2f})"
            )
        for note in result.notes:
            print(f"    note: {note}")

    print()
    print("also inspect by eye, on every sample:")
    for mode in FAILURE_MODES:
        print(f"  - {mode}")

    if args.json:
        from photolab.metrics import dumps as json_dumps

        Path(args.json).write_text(json_dumps(rows))
    return 1 if failures else 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Benchmark one model on one image.

    Deliberately narrow: it measures what the harness can defend (latency
    percentiles, VRAM delta with its method, provider as the session reports
    it, and whether the model is even deterministic) and refuses to imply more.
    """
    from photolab.bench import bench, dumps, report

    if not args.depth_model:
        print("nothing to benchmark: pass --depth-model PATH", file=sys.stderr)
        return 2

    path = Path(args.depth_model)
    if not path.is_file():
        raise FileNotFoundError(f"model not found: {path}")

    buf = FileBackend([args.image]).grab()
    from photolab.depth import OnnxDepthEstimator

    providers = ["CPUExecutionProvider"] if args.cpu else None
    est = OnnxDepthEstimator(str(path), providers=providers)

    result = bench(
        f"depth:{path.stem}",
        lambda: est.estimate(buf),
        model_path=path,
        input_shape=buf.shape,
        providers_requested=est.requested_providers,
        providers_actual=est.providers,
        warmup=args.warmup,
        iterations=args.iterations,
        measure_vram=not args.no_vram,
    )
    print(report([result]))

    if args.json:
        Path(args.json).write_text(dumps([result]) + "\n")
        log.info("wrote %s", args.json)
    return 0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _resolve_recipe(args: argparse.Namespace) -> Recipe:
    if args.recipe:
        return load_recipe(args.recipe)
    if args.preset:
        return load_preset(args.preset)
    return neutral_recipe()


def _stage_context(args: argparse.Namespace) -> StageContext:
    """Build the stage context, wiring a depth backend only when asked for.

    The model path is checked here so a typo fails before the camera opens or
    the batch starts, and the ONNX session is built once and shared by every
    stage and every file rather than reloaded per image.
    """
    ctx = StageContext(calibration_dir=calibration_dir())

    model = getattr(args, "depth_model", None)
    if model:
        path = Path(model)
        if not path.is_file():
            raise FileNotFoundError(f"depth model not found: {path}")
        from photolab.depth import OnnxDepthEstimator

        ctx.extras["depth_estimator"] = OnnxDepthEstimator(str(path))

    if getattr(args, "allow_synthetic_depth", False):
        ctx.extras["allow_synthetic_depth"] = True

    return ctx


def _parse_size(text: str) -> tuple[int, int]:
    try:
        w, h = text.lower().split("x")
        size = (int(w), int(h))
    except ValueError:
        raise ValueError(f"--size must look like 1280x720, got {text!r}") from None
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError(f"--size must be positive, got {text!r}")
    return size


def _plan_outputs(paths: list[Path], output: str | None) -> list[Path]:
    if output is None:
        return [p.with_name(p.stem + ".edited" + DEFAULT_SUFFIX) for p in paths]
    target = Path(output)
    if len(paths) == 1 and target.suffix:
        return [target]
    return [target / (p.stem + ".edited" + DEFAULT_SUFFIX) for p in paths]


def _print_plan(recipe: Recipe, pipe: Pipeline, out: Path | None,
                inputs: list[tuple[Path, Path]] | None) -> None:
    print(f"recipe: {recipe.name}")
    for line in pipe.describe():
        print(f"  {line}")
    if inputs is not None:
        print(f"inputs: {len(inputs)}")
        for src, dst in inputs:
            print(f"  {src} -> {dst}")
    elif out is not None:
        print(f"output: {out}")


def _countdown(seconds: float) -> None:
    log.info("capturing in %.0f s", seconds)
    step = 0.25
    remaining = seconds
    while remaining > 0:
        time.sleep(min(step, remaining))
        remaining -= step


def _stamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


if __name__ == "__main__":
    raise SystemExit(main())
