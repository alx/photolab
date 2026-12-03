"""Synthetic frames: lets the whole test suite run with no camera attached.

These are not decorative gradients. Each one exercises something the pipeline
is supposed to handle, and the golden-hash test pins a fixed seed so the output
is byte-reproducible.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Self

import numpy as np

from photolab.imagebuf import ImageBuf


class FakeBackend:
    """Deterministic frames from a seeded generator or a fixed pattern."""

    def __init__(self, size: tuple[int, int] = (320, 240), count: int | None = None,
                 seed: int = 0, pattern: str = "scene") -> None:
        self._size = size
        self._remaining = count
        self._rng = np.random.default_rng(seed)
        self._pattern = pattern
        self._i = 0

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    def grab(self) -> ImageBuf:
        if self._remaining is not None and self._remaining <= 0:
            raise StopIteration("fake backend exhausted")
        img = _render(self._pattern, self._size, self._rng, self._i)
        self._i += 1
        if self._remaining is not None:
            self._remaining -= 1
        return img

    def frames(self, count: int) -> Iterator[ImageBuf]:
        for _ in range(count):
            yield self.grab()

    def close(self) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _render(pattern: str, size: tuple[int, int], rng: np.random.Generator,
            index: int) -> ImageBuf:
    w, h = size
    if pattern == "noise":
        data = rng.random((h, w, 3)).astype(np.float32)
        return ImageBuf.from_rgb_float(data)
    if pattern == "flat":
        return ImageBuf.from_rgb_float(np.full((h, w, 3), 0.5, dtype=np.float32))
    if pattern == "greycard":
        # A neutral card under a warm illuminant: white balance must undo this.
        gains = np.array([1.0, 0.82, 0.62], dtype=np.float32)
        data = np.broadcast_to(gains, (h, w, 3)).astype(np.float32) * 0.5
        return ImageBuf.from_rgb_float(np.ascontiguousarray(data))
    if pattern == "scene":
        return ImageBuf.from_rgb_float(_scene(h, w, rng, index))
    raise ValueError(f"unknown pattern {pattern!r}")


def _scene(h: int, w: int, rng: np.random.Generator, index: int) -> np.ndarray:
    """A crude synthetic photograph: gradient sky, ground, a bright window, noise.

    Contains the things stage tests need: a smooth gradient (for tone curves),
    a hard edge (for sharpening and denoise), a clipped highlight (for HDR),
    and a colour patch (for white balance / vibrance).
    """
    yy, _xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / max(h - 1, 1)

    img = np.empty((h, w, 3), dtype=np.float32)
    # Sky: vertical gradient, slightly blue.
    img[..., 0] = 0.35 + 0.30 * yn
    img[..., 1] = 0.45 + 0.28 * yn
    img[..., 2] = 0.70 + 0.20 * yn

    # Ground: everything below 65% height.
    ground = yn > 0.65
    img[ground] = np.stack([
        0.18 + 0.10 * (1.0 - yn[ground]),
        np.full(ground.sum(), 0.16, dtype=np.float32),
        np.full(ground.sum(), 0.12, dtype=np.float32),
    ], axis=-1)

    # A hard-edged bright window (clipped highlight).
    wy0, wy1 = int(0.15 * h), int(0.45 * h)
    wx0, wx1 = int(0.55 * w), int(0.85 * w)
    img[wy0:wy1, wx0:wx1] = 1.0

    # A saturated red patch (fools grey-world white balance on purpose).
    ry0, ry1 = int(0.72 * h), int(0.88 * h)
    rx0, rx1 = int(0.10 * w), int(0.28 * w)
    img[ry0:ry1, rx0:rx1] = np.array([0.75, 0.12, 0.10], dtype=np.float32)

    # Mild noise, so denoise has something to chew on.
    img += rng.normal(0.0, 0.012, img.shape).astype(np.float32)

    # Slight per-frame jitter, so align has something to register.
    shift = index % 3
    if shift:
        img = np.roll(img, shift, axis=1)

    return np.clip(img, 0.0, 1.0).astype(np.float32)
