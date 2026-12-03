"""Minimal stages that M1 needs to prove the plumbing."""

from __future__ import annotations

import numpy as np

from photolab.imagebuf import SPACE_SRGB, ImageBuf
from photolab.pipeline.base import StageContext, register


@register("passthrough")
class Passthrough:
    """No-op stage. Proves the pipeline runs without touching pixels."""

    name = "passthrough"

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled

    def apply(self, buf: ImageBuf, ctx: StageContext) -> ImageBuf:
        return buf.copy()


@register("expose")
class Expose:
    """Multiply by an exposure factor in linear light, then back to sRGB-ish.

    Deliberately simple: this is the placeholder that makes the effect of a
    stage visible in the contact sheet before the real tone stack lands in M3.
    """

    name = "expose"

    def __init__(self, ev: float = 0.0, enabled: bool = True) -> None:
        self.ev = float(ev)
        self.enabled = enabled

    def apply(self, buf: ImageBuf, ctx: StageContext) -> ImageBuf:
        gain = np.float32(2.0 ** self.ev)
        out = np.clip(buf.data * gain, 0.0, 1.0).astype(np.float32)
        return ImageBuf(out, space=buf.space or SPACE_SRGB, linear=buf.linear,
                        meta=dict(buf.meta))
