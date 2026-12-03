"""Capture backend protocol.

Every backend yields the same thing: an ImageBuf per frame, plus the ability
to release hardware. Keeping the protocol this narrow is what lets the fake
backend stand in for CI and `--input` stand in for batch mode.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable

from photolab.imagebuf import ImageBuf


@runtime_checkable
class CaptureBackend(Protocol):
    """A source of frames."""

    @property
    def size(self) -> tuple[int, int]:
        """Frame (width, height) as actually delivered by the device."""
        ...

    def grab(self) -> ImageBuf:
        """Return the next frame."""
        ...

    def frames(self, count: int) -> Iterator[ImageBuf]:
        """Yield `count` consecutive frames."""
        ...

    def close(self) -> None:
        ...
