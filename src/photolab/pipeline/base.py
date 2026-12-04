"""Stage protocol, registry and pipeline runner.

Stages are pure: `apply(buf, ctx) -> ImageBuf`, no I/O, no globals, no mutation
of the input. That purity is what makes stage dumps, presets and the
determinism test all cheap to implement.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from photolab.imagebuf import ImageBuf

log = logging.getLogger(__name__)


@dataclass
class StageContext:
    """Everything a stage may need beyond the image itself.

    Calibration frames, target dimensions and user-supplied hints live here so
    that stages stay free of file paths and environment lookups.
    """

    calibration_dir: Path | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        return self.extras.get(key, default)


@runtime_checkable
class Stage(Protocol):
    """A single, reversible-in-spirit transformation of an image."""

    name: str

    def apply(self, buf: ImageBuf, ctx: StageContext) -> ImageBuf:
        ...


class Pipeline:
    """An ordered list of stages, run against one image.

    Every run records a trace of stage name, wall time and a cheap summary of
    the image after each step, which becomes the sidecar JSON and the input to
    the contact sheet.
    """

    def __init__(self, stages: list[Stage] | None = None) -> None:
        self.stages: list[Stage] = list(stages or [])
        self.trace: list[dict[str, Any]] = []

    def add(self, stage: Stage) -> Pipeline:
        self.stages.append(stage)
        return self

    def extend(self, stages: list[Stage]) -> Pipeline:
        self.stages.extend(stages)
        return self

    def run(self, buf: ImageBuf, ctx: StageContext | None = None,
            dump_dir: Path | None = None) -> ImageBuf:
        ctx = ctx or StageContext()
        self.trace = []
        current = buf

        if dump_dir is not None:
            dump_dir.mkdir(parents=True, exist_ok=True)
            _dump(dump_dir, 0, "capture", current)

        for i, stage in enumerate(self.stages, start=1):
            if not _enabled(stage):
                log.debug("stage %s disabled, skipped", stage.name)
                continue
            before = current
            started = time.perf_counter()
            current = stage.apply(before, ctx)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if not isinstance(current, ImageBuf):
                raise TypeError(
                    f"stage {stage.name!r} returned {type(current).__name__}, "
                    "expected ImageBuf"
                )
            entry = _summarise(stage.name, before, current, elapsed_ms)
            # Stages may annotate provenance (e.g. bokeh's depth method); carry
            # anything new into the trace so the sidecar can state it.
            for key, value in current.meta.items():
                if key not in before.meta and key not in entry:
                    entry[key] = value
            self.trace.append(entry)
            log.debug("stage %-16s %6.1f ms", stage.name, entry["ms"])
            if dump_dir is not None:
                _dump(dump_dir, i, stage.name, current)

        return current

    def describe(self) -> list[str]:
        return [f"{i:02d} {s.name}" for i, s in enumerate(self.stages)]


def _enabled(stage: Stage) -> bool:
    """A stage with an `enabled` attribute set to False is skipped."""
    return bool(getattr(stage, "enabled", True))


def _summarise(name: str, before: ImageBuf, after: ImageBuf,
               elapsed_ms: float) -> dict[str, Any]:
    return {
        "stage": name,
        "shape": list(after.shape),
        "clipped_before": round(before.clipped_fraction(), 6),
        "clipped_after": round(after.clipped_fraction(), 6),
        "mean_before": round(float(before.data.mean()), 6),
        "mean_after": round(float(after.data.mean()), 6),
        "ms": round(elapsed_ms, 3),
    }


def _dump(dump_dir: Path, index: int, name: str, buf: ImageBuf) -> None:
    import cv2

    path = dump_dir / f"{index:02d}-{name}.jpg"
    ok = cv2.imwrite(str(path), buf.to_bgr_u8(), [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        log.warning("could not write stage dump %s", path)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

StageFactory = Callable[..., Stage]

_REGISTRY: dict[str, StageFactory] = {}


def register(name: str) -> Callable[[StageFactory], StageFactory]:
    """Decorator: make a stage class constructible by name from a recipe."""

    def deco(factory: StageFactory) -> StageFactory:
        if name in _REGISTRY:
            raise ValueError(f"stage {name!r} already registered")
        _REGISTRY[name] = factory
        factory.stage_name = name
        return factory

    return deco


def available_stages() -> list[str]:
    return sorted(_REGISTRY)


def make_stage(name: str, **params: Any) -> Stage:
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown stage {name!r}; available: {', '.join(available_stages())}"
        ) from None
    return factory(**params)
