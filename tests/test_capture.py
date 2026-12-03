"""Capture backends: the fake one in CI, the real one only when marked."""

from __future__ import annotations

import numpy as np
import pytest

from photolab.capture.fake import FakeBackend
from photolab.capture.file import FileBackend, expand_inputs
from photolab.imagebuf import ImageBuf


def test_fake_backend_is_deterministic():
    a = FakeBackend(size=(32, 24), seed=42).grab()
    b = FakeBackend(size=(32, 24), seed=42).grab()
    assert np.array_equal(a.data, b.data)


def test_fake_backend_different_seeds_differ():
    a = FakeBackend(size=(32, 24), seed=1).grab()
    b = FakeBackend(size=(32, 24), seed=2).grab()
    assert not np.array_equal(a.data, b.data)


def test_fake_backend_respects_size():
    buf = FakeBackend(size=(50, 30)).grab()
    assert buf.size == (50, 30)


def test_fake_backend_count_exhausts():
    backend = FakeBackend(count=2)
    assert len(list(backend.frames(2))) == 2
    with pytest.raises(StopIteration):
        backend.grab()


def test_fake_scene_has_structure():
    """The scene must contain edges and a highlight, or stage tests are vacuous."""
    buf = FakeBackend(size=(160, 120), count=1, seed=1234).grab()
    assert buf.data.std() > 0.1              # not flat
    assert (buf.data >= 0.99).any()          # has a clipped highlight
    assert buf.data.min() >= 0.0 and buf.data.max() <= 1.0


def test_fake_frames_differ_over_time():
    backend = FakeBackend(size=(64, 48), count=3, seed=5)
    frames = list(backend.frames(3))
    assert not np.array_equal(frames[0].data, frames[1].data)


def test_fake_presets():
    for pattern in ("noise", "flat", "greycard", "scene"):
        buf = FakeBackend(size=(16, 16), pattern=pattern).grab()
        assert isinstance(buf, ImageBuf)
        assert buf.data.min() >= 0.0 and buf.data.max() <= 1.0


def test_fake_greycard_is_warm():
    """Grey card is deliberately warm so white balance has something to fix."""
    buf = FakeBackend(size=(16, 16), pattern="greycard").grab()
    r, g, b = buf.data.reshape(-1, 3).mean(0)
    assert r > g > b


def test_unknown_pattern_raises():
    with pytest.raises(ValueError, match="unknown pattern"):
        FakeBackend(pattern="nope").grab()


# -- file backend -----------------------------------------------------------

def test_file_backend_reads_png(tmp_path):
    from photolab.io.write import write

    src = tmp_path / "a.png"
    write(FakeBackend(size=(20, 10)).grab(), src)
    buf = FileBackend([src]).grab()
    assert buf.size == (20, 10)
    assert buf.meta["source"] == str(src)


def test_file_backend_exhausts(tmp_path):
    from photolab.io.write import write

    src = tmp_path / "a.png"
    write(FakeBackend(size=(8, 8)).grab(), src)
    backend = FileBackend([src])
    backend.grab()
    with pytest.raises(StopIteration):
        backend.grab()


def test_file_backend_missing_file_raises(tmp_path):
    with pytest.raises(RuntimeError, match="could not decode"):
        FileBackend([tmp_path / "nope.png"]).grab()


def test_file_backend_empty_list_raises():
    with pytest.raises(ValueError, match="no input files"):
        FileBackend([])


def test_expand_inputs_reads_directory_sorted(tmp_path):
    from photolab.io.write import write

    buf = FakeBackend(size=(8, 8)).grab()
    for name in ("b.png", "a.png", "c.jpg"):
        write(buf, tmp_path / name)
    (tmp_path / "notes.txt").write_text("ignored")

    paths = expand_inputs([tmp_path])
    assert [p.name for p in paths] == ["a.png", "b.png", "c.jpg"]


# -- real hardware ----------------------------------------------------------

@pytest.mark.camera
def test_v4l2_capture_returns_a_frame():
    from photolab.capture.v4l2 import V4L2Backend

    with V4L2Backend(size=(640, 480)) as backend:
        buf = backend.grab()
    assert buf.size == (640, 480)


@pytest.mark.camera
def test_v4l2_shutter_not_closed():
    """A flat frame means the hardware privacy shutter is shut. Tell the user."""
    from photolab.capture.v4l2 import V4L2Backend

    with V4L2Backend(size=(640, 480)) as backend:
        buf = backend.grab()
    std = float(buf.data.std())
    assert std > 0.02, (
        f"frame standard deviation is {std:.4f}, which means the image is flat. "
        "On this laptop that is the hardware privacy shutter: slide it open."
    )
