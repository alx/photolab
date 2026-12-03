"""Encoding to disk.

Decisions baked in here, because they are what makes output look better than
what the webcam driver gives you:

* JPEG at quality 92 with 4:4:4 chroma (no subsampling). The default 4:2:0
  halves colour resolution and is a large part of why webcam JPEGs look muddy.
* 16-bit TIFF when the recipe says so, for anyone who wants to inspect the
  pipeline's real output rather than its quantised version.
* A sidecar JSON next to every output recording the recipe and the stage trace,
  so any result can be reproduced and explained.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from photolab.imagebuf import ImageBuf

log = logging.getLogger(__name__)

JPEG_QUALITY = 92
DEFAULT_SUFFIX = ".jpg"


def write(buf: ImageBuf, path: str | Path, quality: int = JPEG_QUALITY,
          sidecar: dict[str, Any] | None = None, keep_raw: bool = False,
          raw_buf: ImageBuf | None = None) -> Path:
    """Write `buf` to `path`, choosing the encoder from the suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()

    if suffix in (".jpg", ".jpeg"):
        _write_jpeg(buf, path, quality)
    elif suffix in (".tif", ".tiff"):
        _write_tiff16(buf, path)
    elif suffix == ".png":
        _write_png(buf, path)
    else:
        raise ValueError(f"unsupported output suffix {suffix!r} "
                         "(use .jpg, .png or .tif)")

    if keep_raw and raw_buf is not None:
        raw_path = path.with_suffix(f".raw{suffix or DEFAULT_SUFFIX}")
        if suffix in (".jpg", ".jpeg"):
            _write_jpeg(raw_buf, raw_path, quality)
        elif suffix == ".png":
            _write_png(raw_buf, raw_path)
        else:
            _write_tiff16(raw_buf, raw_path)
        log.info("wrote unprocessed capture to %s", raw_path)
        if sidecar is not None:
            sidecar["raw_path"] = str(raw_path)

    if sidecar is not None:
        _write_sidecar(path, sidecar)

    return path


def _write_jpeg(buf: ImageBuf, path: Path, quality: int) -> None:
    params = [
        cv2.IMWRITE_JPEG_QUALITY, int(quality),
        # chroma subsampling 4:4:4 -> no colour resolution loss.
        cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444,
    ]
    ok = cv2.imwrite(str(path), buf.to_bgr_u8(), params)
    if not ok:
        raise RuntimeError(f"failed to write JPEG {path}")


def _write_png(buf: ImageBuf, path: Path) -> None:
    ok = cv2.imwrite(str(path), buf.to_bgr_u8())
    if not ok:
        raise RuntimeError(f"failed to write PNG {path}")


def _write_tiff16(buf: ImageBuf, path: Path) -> None:
    """16-bit RGB TIFF, written by hand.

    Pillow 13 cannot construct a uint16 RGB image (neither `fromarray` nor
    `frombytes` accepts a 16-bit, 3-channel mode), and tifffile is not a
    dependency we want for one format. Uncompressed 16-bit RGB TIFF is a
    small, stable spec, so we emit it directly. The pipeline is float
    internally; 16 bit keeps the headroom that an 8-bit JPEG throws away.
    """
    arr = np.clip(buf.data, 0.0, 1.0)
    arr16 = (arr * 65535.0 + 0.5).astype(np.uint16)
    path.write_bytes(_tiff16_bytes(arr16))


def _tiff16_bytes(arr: np.ndarray) -> bytes:
    """Encode an HxWx3 uint16 array as a little-endian uncompressed TIFF."""
    import struct

    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HxWx3, got {arr.shape}")
    height, width, _ = arr.shape
    payload = arr.astype("<u2", copy=False).tobytes()

    # Layout: 8-byte header, then pixel data, then IFD, then extra values.
    header_size = 8
    data_offset = header_size
    pixel_bytes = len(payload)

    # Tags needed to describe a stripped RGB image.
    entries: list[tuple[int, int, int, int]] = [
        (256, 3, 1, width),            # ImageWidth      SHORT
        (257, 3, 1, height),           # ImageLength     SHORT
        (258, 3, 3, 0),                # BitsPerSample   -> offset, patched below
        (259, 3, 1, 1),                # Compression     1 = none
        (262, 3, 1, 2),                # PhotometricInterpretation 2 = RGB
        (273, 4, 1, data_offset),      # StripOffsets    LONG
        (277, 3, 1, 3),                # SamplesPerPixel
        (278, 4, 1, height),           # RowsPerStrip    (single strip)
        (279, 4, 1, pixel_bytes),      # StripByteCounts
        (284, 3, 1, 1),                # PlanarConfiguration 1 = chunky
    ]

    ifd_offset = data_offset + pixel_bytes
    ifd_size = 2 + 12 * len(entries) + 4
    extra_offset = ifd_offset + ifd_size

    # BitsPerSample is 3 SHORTs and does not fit inline, so point at it.
    entries = [
        (tag, typ, count, extra_offset if tag == 258 else val)
        for tag, typ, count, val in entries
    ]

    out = bytearray()
    out += b"II"                      # little-endian
    out += struct.pack("<H", 42)      # magic
    out += struct.pack("<I", ifd_offset)
    out += payload

    out += struct.pack("<H", len(entries))
    for tag, typ, count, val in entries:
        out += struct.pack("<HHI", tag, typ, count)
        if typ == 3 and count == 1:
            out += struct.pack("<HH", val, 0)   # SHORT value padded to 4 bytes
        else:
            out += struct.pack("<I", val)
    out += struct.pack("<I", 0)       # no next IFD

    out += struct.pack("<HHH", 16, 16, 16)   # BitsPerSample values
    return bytes(out)


def _write_sidecar(path: Path, sidecar: dict[str, Any]) -> Path:
    side = path.with_suffix(path.suffix + ".json")
    side.write_text(json.dumps(sidecar, indent=2, default=str) + "\n")
    return side


def read(path: str | Path) -> ImageBuf:
    """Read an image file into the canonical buffer."""
    path = Path(path)
    arr = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"could not decode {path}")
    return ImageBuf.from_bgr_u8(img, source=str(path))
