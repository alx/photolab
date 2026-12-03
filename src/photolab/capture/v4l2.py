"""V4L2 webcam capture via OpenCV.

Measured on this laptop (2026-12, /dev/video0, USB webcam):
    MJPEG 1920x1080  15.1 fps
    MJPEG 1280x720   15.8 fps
    YUYV  1920x1080   2.5 fps
    YUYV  1280x720    5.0 fps

USB bandwidth is the ceiling, not the sensor, so MJPEG is the default: the
driver's own JPEG compression is lossy, but 15 fps at full resolution beats
2.5 fps of clean YUYV for anything involving multiple frames. Request YUYV
only when you are at 720p or below and want to avoid the driver's compression.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Self

import cv2
import numpy as np

from photolab.imagebuf import ImageBuf

log = logging.getLogger(__name__)

# Format name -> OpenCV fourcc. MJPEG is the throughput winner on this hardware.
FORMATS = {"mjpeg": "MJPG", "yuyv": "YUYV"}

DEFAULT_FORMAT = "mjpeg"
DEFAULT_SIZE = (1920, 1080)


class V4L2Backend:
    """Frames from a V4L2 device, delivered as ImageBuf."""

    def __init__(
        self,
        device: str | int = 0,
        size: tuple[int, int] = DEFAULT_SIZE,
        fmt: str = DEFAULT_FORMAT,
        warmup: int = 4,
    ) -> None:
        if fmt not in FORMATS:
            raise ValueError(f"unknown format {fmt!r}, expected one of {sorted(FORMATS)}")

        self._device = device
        self._requested = size
        self._fmt = fmt

        cap = cv2.VideoCapture(_device_index(device), cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(
                f"could not open video device {device!r}. "
                "Check `ls /dev/video*` and that you are in the `video` group."
            )

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*FORMATS[fmt]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(size[0]))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(size[1]))
        # Keep latency low: without this, cv2 queues several driverside frames
        # and a single shot returns a stale image.
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._cap = cap

        # Discard the first frames: many drivers emit black or garbage while
        # the sensor settles, and the first auto-exposure cycle is unreliable.
        for _ in range(max(0, warmup)):
            cap.read()

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            raise RuntimeError(f"device {device!r} opened but delivered no frames")

        actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                  int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if actual != tuple(size):
            log.warning(
                "device delivered %dx%d, requested %dx%d (driver picked a "
                "supported mode instead)", actual[0], actual[1], size[0], size[1]
            )
        self._size = actual
        self._first = frame

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    @property
    def device(self) -> str | int:
        return self._device

    @property
    def format(self) -> str:
        return self._fmt

    def grab(self) -> ImageBuf:
        if self._first is not None:
            frame, self._first = self._first, None
            return self._wrap(frame)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"failed to read a frame from {self._device!r}")
        return self._wrap(frame)

    def _wrap(self, frame: np.ndarray) -> ImageBuf:
        return ImageBuf.from_bgr_u8(
            frame,
            device=str(self._device),
            format=self._fmt,
            requested_size=self._requested,
        )

    def frames(self, count: int) -> Iterator[ImageBuf]:
        for _ in range(count):
            yield self.grab()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None  # type: ignore[assignment]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _device_index(device: str | int) -> int:
    """cv2 wants an int index or an explicit path form; normalise both."""
    if isinstance(device, int):
        return device
    if device.startswith("/dev/video") and device[10:].isdigit():
        # cv2 also accepts a path string on Unix builds, but the index form is
        # more portable across builds, so prefer it.
        return int(device[10:])
    return device  # type: ignore[return-value]
