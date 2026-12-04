"""Objective measures of what the pipeline did to an image.

Eyeballing a result is how "everyone tunes to the last photo they looked at"
happens (PLAN.md §7). These metrics exist so a preset change can be judged by a
number that moves in a direction, on a fixture that never changes.

Every function takes an `ImageBuf` and returns plain numbers, so a report is
JSON and a regression is a diff. Nothing here decides whether an image is
*good*; it decides whether a stage did what it claims.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from photolab.imagebuf import ImageBuf


@dataclass
class Metrics:
    """The numbers recorded for one image."""

    width: int
    height: int
    mean_luma: float
    median_luma: float
    p01: float
    p99: float
    # Fraction of channels pinned at a rail. A stage that raises this is
    # destroying detail, which is the most common way a "look" goes wrong.
    clipped: float
    # Standard deviation of the luma channel: overall contrast.
    contrast: float
    # Local contrast: std of a difference-of-Gaussians. This is what "flat"
    # looks like numerically, and what local tone mapping is supposed to raise.
    local_contrast: float
    # Sharpness proxy. Sensitive to noise, so read it next to hf_noise.
    sharpness: float
    # High-frequency energy in the flattest region: an estimate of sensor noise
    # with the actual scene detail mostly excluded.
    hf_noise: float
    # Mean chroma magnitude. Subsampling and desaturation both cut this.
    chroma: float
    # Subject-region brightness relative to the frame: the measure that made
    # the webcam's metering problem visible (face dim, bright wall up top).
    subject_delta: float
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def _flattest_patch(gray: np.ndarray, patch: int = 64) -> np.ndarray:
    """The least-detailed patch, so high-frequency energy is mostly noise.

    Picking the flattest region is the cheap version of a flat-field estimate:
    on a textured patch, "noise" would just be real detail. Returns the whole
    image when it is too small to tile.

    Note the failure mode this guards against: the *minimum* variance patch is
    often a completely uniform wall (one distinct value, Laplacian exactly
    zero), which reports noise as 0.0 and tells you nothing. `noise_sigma`
    therefore measures deviation from a blurred version, and callers should
    prefer several low-variance patches over the single flattest one.
    """
    h, w = gray.shape
    patch = min(patch, h, w)
    if h < patch * 2 or w < patch * 2:
        return gray

    best_var = float("inf")
    best = None
    step = max(patch // 2, 1)
    for y in range(0, h - patch + 1, step):
        for x in range(0, w - patch + 1, step):
            tile = gray[y:y + patch, x:x + patch]
            v = float(np.var(cv2.Laplacian(tile, cv2.CV_32F)))
            if v < best_var:
                best_var, best = v, tile
    return best if best is not None else gray


def noise_sigma(gray: np.ndarray, patch: int = 64, tiles: int = 8) -> float:
    """Estimate sensor noise as deviation from a locally smooth signal.

    For the `tiles` least-textured patches, measure `gray - blur(gray)`: on a
    flat-ish region that residual is noise rather than detail.

    Two traps, both found by running this on a real frame:

    * The lowest-Laplacian tile is usually a *blown-out* region (a white wall
      corner measured 0.984) or a uniform block, whose Laplacian is exactly
      zero. Such a tile carries no noise information at all, and letting it win
      reports the noise as 0.0. Tiles are therefore filtered to a plausible
      mid-tone band before scoring.
    * A solid-colour tile has zero residual for the same reason. Those are
      skipped rather than medianed in, because one of them drags the estimate
      down by an order of magnitude.
    """
    h, w = gray.shape
    patch = min(patch, h, w)
    if h < patch * 2 or w < patch * 2:
        return float((gray - cv2.GaussianBlur(gray, (0, 0), 1.5)).std())

    step = max(patch // 2, 1)
    scored = []
    for y in range(0, h - patch + 1, step):
        for x in range(0, w - patch + 1, step):
            tile = gray[y:y + patch, x:x + patch]
            # Mid-tone only: clipping and pure black both flatten the residual.
            mean = float(tile.mean())
            if not (0.10 < mean < 0.90):
                continue
            if float(tile.std()) < 1e-3:
                continue
            scored.append((float(np.var(cv2.Laplacian(tile, cv2.CV_32F))), tile))
    if not scored:
        return 0.0
    scored.sort(key=lambda t: t[0])

    return float(np.median([
        (tile - cv2.GaussianBlur(tile, (0, 0), 1.5)).std()
        for _, tile in scored[:tiles]
    ]))


def _subject_region(rgb: np.ndarray) -> np.ndarray:
    """Approximate the subject as the central third, plus a tolerance band.

    Not a face detector: a detection would need a model and would fail on a
    soft frame, which is exactly when the measurement is most needed. The
    camera points at a seated person, so the centre is the subject.
    """
    h, w = rgb.shape[:2]
    return rgb[h // 3: 2 * h // 3, w // 3: 2 * w // 3]


def measure(buf: ImageBuf) -> Metrics:
    """Compute every metric for one image."""
    rgb = np.clip(buf.data, 0.0, 1.0).astype(np.float32)
    gray = _luma(rgb)

    frame = rgb.reshape(-1, 3)
    chroma = float(np.mean(np.abs(
        cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 1:].astype(np.float32) / 128.0
    )))

    subject_luma = float(_luma(_subject_region(rgb)).mean())

    return Metrics(
        width=buf.width,
        height=buf.height,
        mean_luma=round(float(gray.mean()), 5),
        median_luma=round(float(np.median(gray)), 5),
        p01=round(float(np.percentile(gray, 1)), 5),
        p99=round(float(np.percentile(gray, 99)), 5),
        clipped=round(float(np.mean((frame <= 0.0) | (frame >= 1.0))), 6),
        contrast=round(float(gray.std()), 5),
        local_contrast=round(float((gray - cv2.GaussianBlur(gray, (0, 0), 16.0)).std()), 5),
        sharpness=round(float(np.var(cv2.Laplacian(gray, cv2.CV_32F))), 6),
        hf_noise=round(noise_sigma(gray), 6),
        chroma=round(chroma, 5),
        subject_delta=round(subject_luma - float(gray.mean()), 5),
    )


def compare(before: Metrics, after: Metrics) -> dict[str, float]:
    """Relative change per metric, for a readable report."""
    out: dict[str, float] = {}
    for key in ("mean_luma", "contrast", "local_contrast", "sharpness",
                "hf_noise", "chroma", "subject_delta", "clipped"):
        b, a = getattr(before, key), getattr(after, key)
        out[key] = round(a - b, 6) if abs(b) < 1e-9 else round((a - b) / b, 4)
    return out


def report(paths: list[str]) -> list[dict[str, Any]]:
    """Measure files, for the CLI and for a committed baseline."""
    from photolab.capture.file import FileBackend

    rows = []
    for path in paths:
        buf = FileBackend([path]).grab()
        rows.append({"path": path, **measure(buf).to_dict()})
    return rows


def dumps(rows: list[dict[str, Any]]) -> str:
    return json.dumps(rows, indent=2, sort_keys=True)
