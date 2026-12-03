"""Shared fixtures. Nothing here touches a camera."""

from __future__ import annotations

import numpy as np
import pytest

from photolab.capture.fake import FakeBackend
from photolab.imagebuf import ImageBuf


@pytest.fixture
def scene() -> ImageBuf:
    """The seeded synthetic photograph used by the golden-hash test."""
    return FakeBackend(size=(160, 120), count=1, seed=1234).grab()


@pytest.fixture
def flat_grey() -> ImageBuf:
    data = np.full((32, 32, 3), 0.5, dtype=np.float32)
    return ImageBuf.from_rgb_float(data)


@pytest.fixture
def fake_backend() -> FakeBackend:
    return FakeBackend(size=(64, 48), count=3, seed=7)
