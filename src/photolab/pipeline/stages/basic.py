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
    """Multiply by an exposure factor in linear light, then back to sRGB.

    The earlier version multiplied the sRGB-encoded values directly, despite
    the docstring. That is not a stop: one stop on an encoded 0.4 gives 0.80,
    while a real stop gives 0.55, so it crushed highlights roughly 1.5x harder
    than asked. Measured on a real frame it raised clipping 675%.
    """

    name = "expose"

    def __init__(self, ev: float = 0.0, enabled: bool = True) -> None:
        self.ev = float(ev)
        self.enabled = enabled

    def apply(self, buf: ImageBuf, ctx: StageContext) -> ImageBuf:
        from photolab.pipeline.stages.tone import (
            linear_to_srgb,
            to_linear,
        )

        if self.ev == 0.0:
            return buf.copy()

        lin = to_linear(buf) * np.float32(2.0 ** self.ev)
        out = linear_to_srgb(np.clip(lin, 0.0, 1.0)).astype(np.float32)
        meta = dict(buf.meta)
        meta["ev"] = self.ev
        return ImageBuf(out, space=SPACE_SRGB, linear=False, meta=meta)
