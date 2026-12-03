"""Read frames from existing image files, for batch (`--input`) mode."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Self

import cv2
import numpy as np

from photolab.imagebuf import ImageBuf

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


class FileBackend:
    """Frames from one or more files, in order."""

    def __init__(self, paths: Sequence[str | Path]) -> None:
        self._paths = [Path(p) for p in paths]
        if not self._paths:
            raise ValueError("no input files given")
        self._index = 0
        self._size: tuple[int, int] | None = None

    @property
    def size(self) -> tuple[int, int]:
        if self._size is None:
            raise RuntimeError("size is unknown until the first frame is read")
        return self._size

    def grab(self) -> ImageBuf:
        if self._index >= len(self._paths):
            raise StopIteration("no more input files")
        path = self._paths[self._index]
        self._index += 1

        if not path.is_file():
            raise RuntimeError(f"could not decode image {path}: no such file")

        # OpenCV is used here rather than PIL so that EXIF orientation is not
        # silently applied twice later; the raw stored orientation is kept in
        # metadata for the io layer to handle explicitly.
        buf = np.fromfile(str(path), dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"could not decode image {path}")

        self._size = (int(img.shape[1]), int(img.shape[0]))
        return ImageBuf.from_bgr_u8(img, source=str(path))

    def frames(self, count: int) -> Iterator[ImageBuf]:
        for _ in range(count):
            yield self.grab()

    def close(self) -> None:
        pass

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def expand_inputs(paths: Sequence[str | Path]) -> list[Path]:
    """Expand directories into the image files they contain, sorted."""
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out.extend(sorted(q for q in p.iterdir()
                              if q.is_file() and q.suffix.lower() in IMAGE_SUFFIXES))
        else:
            out.append(p)
    return out
