"""The one canonical pixel buffer used by every stage.

Pixels are float32, RGB, channels-last, nominally in [0, 1]. Conversion to and
from the BGR uint8 world of OpenCV happens only at the io/ boundary, never
inside a stage. This is the single most important invariant in the codebase:
it removes the BGR/RGB swap and premature 8-bit rounding bug classes.

`linear=True` marks buffers holding linear-light values rather than
gamma-encoded sRGB. Stages that average or divide pixels must know which.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Stages upstream of white balance operate on whatever the sensor gave us;
# this tag records that we have not yet made any colour claim.
SPACE_CAMERA = "camera"
SPACE_SRGB = "srgb"
SPACE_LINEAR_SRGB = "linear-srgb"


@dataclass
class ImageBuf:
    """A float32 RGB image plus the metadata needed to reason about it."""

    data: np.ndarray
    space: str = SPACE_SRGB
    linear: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.data, np.ndarray):
            raise TypeError(f"data must be ndarray, got {type(self.data).__name__}")
        if self.data.dtype != np.float32:
            raise TypeError(f"data must be float32, got {self.data.dtype}")
        if self.data.ndim != 3 or self.data.shape[2] != 3:
            raise ValueError(f"data must be HxWx3, got {self.data.shape}")
        if not np.isfinite(self.data).all():
            raise ValueError("data contains NaN or Inf")

    # -- geometry ---------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int, int]:
        return self.data.shape  # type: ignore[return-value]

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    @property
    def size(self) -> tuple[int, int]:
        """(width, height), matching PIL and cv2 convention."""
        return self.width, self.height

    def copy(self) -> ImageBuf:
        return ImageBuf(
            self.data.copy(), self.space, self.linear, dict(self.meta)
        )

    def clipped_fraction(self) -> float:
        """Fraction of channel values at or beyond the [0, 1] rails."""
        return float(np.mean((self.data <= 0.0) | (self.data >= 1.0)))

    # -- construction -----------------------------------------------------
    @classmethod
    def from_bgr_u8(cls, bgr: np.ndarray, **meta: Any) -> ImageBuf:
        """Build from OpenCV's native BGR uint8 array (camera frames, imread)."""
        if bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"expected HxWx3 BGR, got {bgr.shape}")
        if bgr.dtype != np.uint8:
            raise TypeError(f"expected uint8, got {bgr.dtype}")
        rgb = bgr[:, :, ::-1].astype(np.float32) / np.float32(255.0)
        return cls(np.ascontiguousarray(rgb), space=SPACE_CAMERA, linear=False, meta=dict(meta))

    @classmethod
    def from_rgb_u8(cls, rgb: np.ndarray, **meta: Any) -> ImageBuf:
        arr = rgb.astype(np.float32) / np.float32(255.0)
        return cls(np.ascontiguousarray(arr), space=SPACE_SRGB, linear=False, meta=dict(meta))

    @classmethod
    def from_rgb_float(cls, rgb: np.ndarray, *, space: str = SPACE_SRGB,
                       linear: bool = False, **meta: Any) -> ImageBuf:
        return cls(np.ascontiguousarray(rgb, dtype=np.float32), space=space,
                   linear=linear, meta=dict(meta))

    # -- export -----------------------------------------------------------
    def to_rgb_u8(self) -> np.ndarray:
        """Round to uint8 RGB, clamping out-of-range values."""
        return _to_u8(self.data)

    def to_bgr_u8(self) -> np.ndarray:
        """Round to uint8 BGR for OpenCV display and encoding."""
        return np.ascontiguousarray(_to_u8(self.data)[:, :, ::-1])


def _to_u8(data: np.ndarray) -> np.ndarray:
    """Deterministic float32 [0,1] -> uint8, with round-half-up.

    Uses an explicit formula rather than np.round so the golden-hash tests are
    stable across numpy versions.
    """
    scaled = np.clip(data, 0.0, 1.0) * np.float32(255.0)
    return (scaled + np.float32(0.5)).astype(np.uint8)
