"""ImageBuf is the one invariant every stage depends on. Test it hard."""

from __future__ import annotations

import numpy as np
import pytest

from photolab.imagebuf import ImageBuf


def test_rejects_wrong_dtype():
    with pytest.raises(TypeError, match="float32"):
        ImageBuf(np.zeros((4, 4, 3), dtype=np.uint8))


def test_rejects_wrong_shape():
    with pytest.raises(ValueError, match="HxWx3"):
        ImageBuf(np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="HxWx3"):
        ImageBuf(np.zeros((4, 4, 4), dtype=np.float32))


def test_rejects_nan():
    data = np.zeros((4, 4, 3), dtype=np.float32)
    data[1, 1, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ImageBuf(data)


def test_bgr_to_rgb_swaps_channels():
    # OpenCV order is BGR, so a pure blue pixel is (255, 0, 0) there.
    bgr = np.zeros((2, 2, 3), dtype=np.uint8)
    bgr[..., 0] = 255
    buf = ImageBuf.from_bgr_u8(bgr)
    assert buf.data[0, 0, 2] == pytest.approx(1.0)   # blue in the red slot
    assert buf.data[0, 0, 0] == pytest.approx(0.0)


def test_roundtrip_u8_is_lossless():
    rng = np.random.default_rng(0)
    rgb = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    buf = ImageBuf.from_rgb_u8(rgb)
    assert np.array_equal(buf.to_rgb_u8(), rgb)


def test_roundtrip_bgr_is_lossless():
    rng = np.random.default_rng(1)
    bgr = rng.integers(0, 256, (16, 16, 3), dtype=np.uint8)
    buf = ImageBuf.from_bgr_u8(bgr)
    assert np.array_equal(buf.to_bgr_u8(), bgr)


def test_to_u8_clamps_out_of_range():
    data = np.array([[[-1.0, 0.5, 2.0]]], dtype=np.float32)
    out = ImageBuf.from_rgb_float(data).to_rgb_u8()
    assert out[0, 0].tolist() == [0, 128, 255]


def test_to_u8_rounds_half_up():
    # 0.5/255 is exactly the boundary between 0 and 1.
    data = np.array([[[0.5 / 255.0, 0.0, 0.0]]], dtype=np.float32)
    assert ImageBuf.from_rgb_float(data).to_rgb_u8()[0, 0, 0] == 1


def test_size_and_shape():
    buf = ImageBuf(np.zeros((10, 20, 3), dtype=np.float32))
    assert buf.shape == (10, 20, 3)
    assert buf.height == 10 and buf.width == 20
    assert buf.size == (20, 10)          # (width, height)


def test_copy_does_not_alias():
    buf = ImageBuf(np.zeros((4, 4, 3), dtype=np.float32))
    dup = buf.copy()
    dup.data[0, 0, 0] = 1.0
    assert buf.data[0, 0, 0] == 0.0
    assert dup.meta == buf.meta


def test_copy_of_meta_is_independent():
    buf = ImageBuf(np.zeros((4, 4, 3), dtype=np.float32), meta={"a": 1})
    dup = buf.copy()
    dup.meta["a"] = 2
    assert buf.meta["a"] == 1


def test_clipped_fraction():
    # 3 ones (one pixel) and 9 zeros: every value sits on a rail.
    data = np.zeros((2, 2, 3), dtype=np.float32)
    data[0, 0] = 1.0
    assert ImageBuf(data).clipped_fraction() == pytest.approx(1.0)


def test_clipped_fraction_counts_partial_rails():
    # Two of twelve values at 1.0, none at 0.0.
    data = np.full((2, 2, 3), 0.5, dtype=np.float32)
    data[0, 0, 0] = 1.0
    data[1, 1, 1] = 1.0
    assert ImageBuf(data).clipped_fraction() == pytest.approx(2 / 12)


def test_clipped_fraction_of_midtones_is_zero(flat_grey):
    assert flat_grey.clipped_fraction() == 0.0


def test_meta_kwargs_collected():
    buf = ImageBuf.from_rgb_float(np.zeros((2, 2, 3), dtype=np.float32), source="x.jpg")
    assert buf.meta["source"] == "x.jpg"


def test_rejects_u8_construction_from_wrong_shape():
    with pytest.raises(ValueError, match="HxWx3"):
        ImageBuf.from_bgr_u8(np.zeros((4, 4), dtype=np.uint8))


def test_rejects_non_uint8_for_bgr_constructor():
    with pytest.raises(TypeError, match="uint8"):
        ImageBuf.from_bgr_u8(np.zeros((4, 4, 3), dtype=np.float32))
