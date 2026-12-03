"""Encoding decisions that make output better than the driver's own JPEG."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from photolab.capture.fake import FakeBackend
from photolab.imagebuf import ImageBuf
from photolab.io.write import JPEG_QUALITY, read, write


@pytest.fixture
def color_buf() -> ImageBuf:
    """High-frequency colour detail: the thing 4:2:0 subsampling destroys."""
    h, w = 64, 64
    data = np.zeros((h, w, 3), dtype=np.float32)
    data[..., 0] = 0.5
    data[::2, ::2, 1] = 1.0   # R/G checkerboard
    data[1::2, 1::2, 2] = 1.0  # B in the gaps
    return ImageBuf.from_rgb_float(data)


def test_jpeg_is_written(tmp_path):
    path = write(FakeBackend(size=(32, 24)).grab(), tmp_path / "out.jpg")
    assert path.exists()
    assert cv2.imread(str(path)) is not None


def test_jpeg_keeps_full_chroma_resolution(tmp_path):
    """4:4:4 means Y, Cb, Cr all stay at full width in the SOF0 header."""
    path = write(FakeBackend(size=(64, 64)).grab(), tmp_path / "c444.jpg",
                 quality=95)
    raw = path.read_bytes()
    # Scan for the SOF0 marker (0xFFC0) and read its sampling factors.
    idx = raw.find(b"\xff\xc0")
    assert idx > 0, "no SOF0 marker found"
    n_components = raw[idx + 9]
    factors = [raw[idx + 11 + 3 * i] for i in range(n_components)]
    # 0x11 = 1x1 sampling for every component => 4:4:4, no subsampling.
    assert factors == [0x11, 0x11, 0x11], f"chroma is subsampled: {factors}"


def test_jpeg_quality_92_by_default():
    assert JPEG_QUALITY == 92


def test_png_roundtrip_is_lossless(tmp_path):
    buf = FakeBackend(size=(32, 24), seed=3).grab()
    path = write(buf, tmp_path / "x.png")
    back = read(path)
    assert np.array_equal(back.to_rgb_u8(), buf.to_rgb_u8())


def test_tiff_is_16_bit(tmp_path):
    """Read back with OpenCV: PIL can open it but downgrades RGB to 8 bit."""
    import cv2

    write(FakeBackend(size=(16, 16)).grab(), tmp_path / "x.tif")
    arr = cv2.imread(str(tmp_path / "x.tif"), cv2.IMREAD_UNCHANGED)
    assert arr is not None
    assert arr.dtype == np.uint16
    assert arr.shape == (16, 16, 3)


def test_tiff_preserves_sub_u8_gradients(tmp_path):
    """16-bit output must keep more than 256 distinct levels."""
    import cv2

    data = np.zeros((256, 1, 3), dtype=np.float32)
    data[:, 0, :] = np.linspace(0.0, 1.0, 256, dtype=np.float32)[:, None]
    write(ImageBuf.from_rgb_float(data), tmp_path / "grad.tif")
    arr = cv2.imread(str(tmp_path / "grad.tif"), cv2.IMREAD_UNCHANGED)
    assert arr.dtype == np.uint16
    red = arr[:, 0, 2].ravel()
    assert red.max() == 65535
    assert red.min() == 0
    # A monotonic ramp: strictly increasing in the 16-bit domain.
    assert (np.diff(red.astype(np.int32)) > 0).all()


def test_sidecar_is_written(tmp_path):
    path = write(FakeBackend(size=(8, 8)).grab(), tmp_path / "s.jpg",
                 sidecar={"recipe": {"name": "x"}, "trace": [{"stage": "a"}]})
    side = path.with_suffix(path.suffix + ".json")
    assert side.exists()
    doc = json.loads(side.read_text())
    assert doc["recipe"]["name"] == "x"


def test_keep_raw_writes_unprocessed_copy(tmp_path):
    raw = FakeBackend(size=(32, 24), seed=1).grab()
    import numpy as np

    processed_data = np.clip(raw.data * 2.0, 0.0, 1.0)
    processed = ImageBuf(processed_data, space=raw.space, linear=raw.linear)
    sidecar: dict = {}

    path = write(processed, tmp_path / "p.jpg", sidecar=sidecar,
                 keep_raw=True, raw_buf=raw)
    raw_path = tmp_path / "p.raw.jpg"
    assert raw_path.exists()
    assert sidecar["raw_path"] == str(raw_path)
    # The raw copy must not contain the processed pixels.
    assert not np.array_equal(read(raw_path).to_rgb_u8(), read(path).to_rgb_u8())


def test_unsupported_suffix_raises(tmp_path):
    with pytest.raises(ValueError, match="unsupported output suffix"):
        write(FakeBackend().grab(), tmp_path / "x.gif")


def test_output_directories_are_created(tmp_path):
    path = write(FakeBackend(size=(8, 8)).grab(), tmp_path / "deep" / "nested" / "x.jpg")
    assert path.exists()


def test_read_rejects_garbage(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(RuntimeError, match="could not decode"):
        read(bad)


def test_clipping_is_clamped_not_wrapped(tmp_path):
    data = np.array([[[-5.0, 0.5, 9.0]]], dtype=np.float32)
    path = write(ImageBuf.from_rgb_float(data), tmp_path / "clip.png")
    back = read(path).to_rgb_u8()
    assert back[0, 0].tolist() == [0, 128, 255]
