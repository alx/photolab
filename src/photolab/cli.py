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
    _add_list_stages(sub)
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


def _add_list_stages(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser("list-stages", help="list registered pipeline stages")
    p.set_defaults(func=cmd_list_stages)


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
