"""Depth-of-field bokeh driven by an estimated depth map.

Not a depth sensor and not stereo: the map comes from a monocular model, so it
is inferred. That is recorded in the sidecar via `method`, and the docs say so
plainly. The blur is variable-radius (inverse depth), with a guided-filter
matte so subject edges do not bleed — a naive depth-masked blur haloes badly,
which is the failure mode worth engineering against.
"""

from __future__ import annotations

import cv2
import numpy as np

from photolab.depth import (
    METHOD_ESTIMATED,
    DepthEstimator,
    MissingRuntime,
    SyntheticDepthEstimator,
)
from photolab.imagebuf import ImageBuf
from photolab.pipeline.base import StageContext, register


def _method_of(estimator: DepthEstimator) -> str:
    """How this depth was obtained, for the sidecar. Never claims 'measured'."""
    if isinstance(estimator, SyntheticDepthEstimator):
        return "synthetic"
    return getattr(estimator, "method", METHOD_ESTIMATED)


@register("bokeh")
class Bokeh:
    """Blur by inverse depth, keeping the subject plane sharp.

    Parameters
    ----------
    strength:
        Maximum blur radius in pixels at the farthest point. 0 disables.
    focus:
        Depth value treated as sharp, in [0, 1] where 1.0 is nearest.
    falloff:
        How quickly focus rolls off. Higher = flatter in-focus region.
    matte_radius:
        Guided-filter radius for the edge-aware matte. Larger = cleaner edges,
        slower.
    """

    name = "bokeh"

    def __init__(
        self,
        strength: float = 12.0,
        focus: float = 0.75,
        falloff: float = 2.0,
        matte_radius: int = 24,
        estimator: DepthEstimator | None = None,
        enabled: bool = True,
    ) -> None:
        self.strength = float(strength)
        self.focus = float(focus)
        self.falloff = float(falloff)
        self.matte_radius = int(matte_radius)
        self.estimator = estimator
        self.enabled = enabled
        self.last_depth: np.ndarray | None = None
        self.last_method: str | None = None

    def apply(self, buf: ImageBuf, ctx: StageContext) -> ImageBuf:
        if self.strength <= 0.0:
            return buf.copy()

        depth = self._depth_for(buf, ctx)
        self.last_depth = depth

        # Blur amount rises with distance from the focus plane.
        dist = np.abs(depth - self.focus)
        blur_map = np.clip(dist / max(self.falloff, 1e-6), 0.0, 1.0)

        # Edge-aware matte so the subject boundary does not smear.
        matte = guided_filter(buf.data, blur_map, self.matte_radius, 1e-3)

        out = _variable_blur(buf.data, matte, self.strength)
        meta = dict(buf.meta)
        meta["bokeh_method"] = self.last_method
        return ImageBuf(out.astype(np.float32), space=buf.space, linear=buf.linear, meta=meta)

    def _depth_for(self, buf: ImageBuf, ctx: StageContext) -> np.ndarray:
        # A precomputed map wins: lets one depth pass feed several stages.
        cached = ctx.get("depth_map")
        if cached is not None:
            self.last_method = ctx.get("depth_method", METHOD_ESTIMATED)
            return np.asarray(cached, dtype=np.float32)

        estimator = self.estimator or ctx.get("depth_estimator")
        if estimator is None:
            # Refuse to silently fake it: an absent backend is a configuration
            # error, not a reason to invent geometry. Synthesised depth is only
            # used when explicitly requested (tests, --dry-run).
            if not ctx.get("allow_synthetic_depth", False):
                raise MissingRuntime(
                    "bokeh needs a depth backend. Pass --depth-model PATH, or use "
                    "--allow-synthetic-depth to preview the geometry without one."
                )
            estimator = SyntheticDepthEstimator()

        self.last_method = _method_of(estimator)
        return estimator.estimate(buf)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int,
                  eps: float) -> np.ndarray:
    """Guided filter (He et al.), edge-preserving smoothing of a mask.

    Implemented here instead of using cv2.ximgproc because that lives in
    opencv-contrib-python, which is not installed and would duplicate most of
    the OpenCV build for one function. The edge-aware behaviour is what stops
    the bokeh matte haloing at subject boundaries, so it is worth the 20 lines.
    """
    if radius < 1:
        return src.astype(np.float32)

    g = guide.astype(np.float32)
    p = src.astype(np.float32)
    r = int(radius)
    ksize = (2 * r + 1, 2 * r + 1)

    mean_i = np.stack(
        [cv2.blur(g[..., c], ksize, borderType=cv2.BORDER_REFLECT) for c in range(3)],
        axis=-1,
    )
    mean_p = cv2.blur(p, ksize, borderType=cv2.BORDER_REFLECT)
    cov_ip = np.stack(
        [
            cv2.blur(g[..., c] * p, ksize, borderType=cv2.BORDER_REFLECT) - mean_i[..., c] * mean_p
            for c in range(3)
        ],
        axis=-1,
    )
    var_i = np.stack(
        [
            cv2.blur(g[..., c] * g[..., c], ksize, borderType=cv2.BORDER_REFLECT)
            - mean_i[..., c] * mean_i[..., c]
            for c in range(3)
        ],
        axis=-1,
    )

    a = cov_ip / (var_i + eps)
    b = mean_p - np.sum(a * mean_i, axis=-1)

    mean_a = np.stack(
        [cv2.blur(a[..., c], ksize, borderType=cv2.BORDER_REFLECT) for c in range(3)],
        axis=-1,
    )
    mean_b = cv2.blur(b, ksize, borderType=cv2.BORDER_REFLECT)

    q = np.sum(mean_a * g, axis=-1) + mean_b
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def _variable_blur(rgb: np.ndarray, weight: np.ndarray, max_radius: float,
                   levels: int = 6) -> np.ndarray:
    """Approximate a spatially-varying blur by blending a stack of blurs.

    Levels of progressively larger Gaussian blur, linearly interpolated per
    pixel by `weight` (0 = sharp, 1 = maximum blur). Cheap and smooth; avoids
    running a real disk kernel per pixel.

    Each pixel sits between two adjacent levels, so it gets exactly two
    weights that sum to 1. An earlier version cross-faded with a running
    maximum and produced negative coverage (weights summing to -4.2), which
    blurred the in-focus region to nothing.
    """
    # Precompute the blur pyramid: levels[layer] for layer 0..levels.
    pyramid = [rgb]
    for i in range(1, levels + 1):
        sigma = max((max_radius * i / levels) / 2.0, 0.1)
        pyramid.append(cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma))

    pos = np.clip(weight, 0.0, 1.0) * levels      # fractional layer index
    lo = np.floor(pos).astype(np.int32)
    lo = np.clip(lo, 0, levels - 1)
    frac = (pos - lo).astype(np.float32)[..., None]   # 0..1 between lo and lo+1

    acc = np.zeros_like(rgb, dtype=np.float32)
    for i in range(levels):
        sel = lo == i
        if not sel.any():
            continue
        # Both contributions go into one masked add. An earlier version used
        # two `np.where(sel, value, acc)` statements, and the `else acc` branch
        # added `acc` back into itself, doubling everything accumulated so far.
        # With constant weights every pixel lands in the same layer and the bug
        # is invisible; with a spatial ramp it blew a mid-grey image to white.
        blended = pyramid[i] * (1.0 - frac) + pyramid[i + 1] * frac
        acc += np.where(sel[..., None], blended, 0.0)

    return np.clip(acc, 0.0, 1.0)
