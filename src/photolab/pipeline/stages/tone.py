"""Tone mapping: getting a dim 8-bit frame to look like a photo.

The corpus measurements (PLAN.md §15) say what this has to do:

* The subject sits darker than the frame, because the camera meters for the
  room. So the fix is not "brighten everything", it is "lift shadows, hold
  midtones, roll off highlights".
* The frame is bimodal: a huge mass at 0.06-0.31 and a bright cluster near
  0.9. A gain multiplier pushes that cluster straight to white, which is
  exactly the +675% clipping `expose` caused.
* Everything arrives sRGB-encoded. Averaging or scaling those values is not
  the same as doing it in light, and the difference at one stop is large
  (0.4 * 2 = 0.80 encoded, but 0.55 if you convert, double, convert back).

So the stages here convert to linear, do the light-domain work, and convert
back. `linear_io` exists so that is written once.
"""

from __future__ import annotations

import numpy as np

from photolab.imagebuf import SPACE_SRGB, ImageBuf
from photolab.pipeline.base import StageContext, register

# ---------------------------------------------------------------------------
# sRGB transfer function
# ---------------------------------------------------------------------------

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    """Decode sRGB to linear light. Exact piecewise curve, not a 2.2 power."""
    x = np.asarray(x, dtype=np.float32)
    return np.where(
        x <= 0.04045,
        x / 12.92,
        ((np.maximum(x, 0.0) + 0.055) / 1.055) ** 2.4,
    ).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    """Encode linear light as sRGB."""
    x = np.asarray(x, dtype=np.float32)
    return np.where(
        x <= 0.0031308,
        x * 12.92,
        1.055 * np.maximum(x, 0.0) ** (1.0 / 2.4) - 0.055,
    ).astype(np.float32)


def to_linear(buf: ImageBuf) -> np.ndarray:
    """Buffer -> linear-light float array, regardless of how it was tagged."""
    return buf.data if buf.linear else srgb_to_linear(buf.data)


# ---------------------------------------------------------------------------
# filler: shadow-lifting tone curve
# ---------------------------------------------------------------------------

def filmic_curve(x: np.ndarray, black: float = 0.0, white: float = 1.0,
                  knee: float = 0.75, sharpness: float = 1.6) -> np.ndarray:
    """Monotone tone curve: linear up to a knee, exponential shoulder above it.

    Two properties are wanted and a single rational fit cannot give both:

    * `curve(0) == 0` exactly, so black stays black.
    * Inputs above `white` keep climbing and compress *towards* 1 instead of
      being cut, so a bright cluster is rolled off rather than clipped.

    An earlier version used the Hable rational fit normalised by `curve(1)`.
    That forced t=1 to land exactly at the ceiling and turned the shoulder into
    a hard cut: every input above `white` became exactly 1.0. Rescaling the
    other way (toe only) preserved the shoulder but dragged the whole image
    down (mean luma 0.226 -> 0.050).

    So: the range `[black, white]` maps linearly onto `[0, knee]`, and anything
    above `white` follows `knee + (1-knee) * (1 - exp(-(t-1)*sharpness))`, which
    is smooth at the knee and asymptotic to 1.

    Parameters
    ----------
    black, white:
        Input levels that should land at 0 and at `knee`.
    knee:
        Where the linear section ends, as a fraction of the output range.
        Higher keeps more of the frame linear and compresses less.
    sharpness:
        How fast the shoulder approaches white. Higher clips sooner.
    """
    x = np.asarray(x, dtype=np.float32)
    span = max(white - black, 1e-6)
    t = np.maximum(x - black, 0.0) / span

    linear = np.clip(t, 0.0, 1.0) * knee
    above = t > 1.0
    shoulder = knee + (1.0 - knee) * (1.0 - np.exp(-(t - 1.0) * sharpness))

    return np.clip(np.where(above, shoulder, linear), 0.0, 1.0).astype(np.float32)


@register("tonemap")
class ToneMap:
    """Global filmic tone curve, applied in linear light.

    Defaults are tuned against `tests/fixtures/corpus/`, where the useful
    signal lives in the bottom third of the range.

    Parameters
    ----------
    black:
        Linear input level treated as black. Raising it recovers contrast from
        a frame that never used the bottom of its range.
    white:
        Linear input level treated as white. Lowering it brings highlights back
        under the shoulder instead of clipping them.
    strength:
        Blend between the original (0) and the fully mapped image (1). Below 1
        keeps some of the camera's look.
    luma_only:
        Map luminance and keep the colour ratios, rather than mapping each
        channel. Channel-wise mapping shifts hue in coloured highlights, which
        is the classic "orange sky" artefact.
    """

    name = "tonemap"

    def __init__(
        self,
        black: float = 0.0,
        white: float = 1.0,
        strength: float = 1.0,
        luma_only: bool = True,
        enabled: bool = True,
    ) -> None:
        if white <= black:
            raise ValueError(f"white ({white}) must be above black ({black})")
        self.black = float(black)
        self.white = float(white)
        self.strength = float(strength)
        self.luma_only = bool(luma_only)
        self.enabled = enabled

    def apply(self, buf: ImageBuf, ctx: StageContext) -> ImageBuf:
        if self.strength <= 0.0:
            return buf.copy()

        lin = to_linear(buf)

        if self.luma_only:
            # Map luminance, then scale the channels by the ratio. This keeps
            # chroma ratios exactly, so no hue shift in the highlights.
            lum = luma_linear(lin)
            mapped = filmic_curve(lum, self.black, self.white)
            scale = np.where(lum > 1e-6, mapped / np.maximum(lum, 1e-6), 0.0)
            out_lin = (lin * scale[..., None]).astype(np.float32)
            # A pure-black pixel has no ratio to preserve; use the mapped value.
            out_lin = np.where(
                (lum <= 1e-6)[..., None],
                mapped[..., None],
                out_lin,
            )
        else:
            out_lin = filmic_curve(lin, self.black, self.white)

        if self.strength < 1.0:
            out_lin = lin + (out_lin - lin) * self.strength

        out = linear_to_srgb(np.clip(out_lin, 0.0, 1.0)).astype(np.float32)
        meta = dict(buf.meta)
        meta["tonemap"] = {"black": self.black, "white": self.white,
                           "strength": self.strength, "luma_only": self.luma_only}
        return ImageBuf(out, space=SPACE_SRGB, linear=False, meta=meta)


def luma_linear(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luminance of a linear-light RGB array."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (0.2126 * r + 0.7152 * g + 0.0722 * b).astype(np.float32)


@register("shadowlift")
class ShadowLift:
    """Raise shadows without touching highlights, by gamma on luma only.

    A gamma curve with `gamma < 1` lifts everything, so this applies the lift
    weighted by how dark each pixel already is: the adjustment fades out as
    luminance approaches the pivot. That is the behaviour the corpus asks for
    (a dim subject over a wide tonal range) and it cannot clip a highlight that
    was already bright.

    Parameters
    ----------
    amount:
        How far to lift, 0 (nothing) to 1 (doubles the shadow region).
    pivot:
        Luminance above which nothing is lifted.
    """

    name = "shadowlift"

    def __init__(self, amount: float = 0.35, pivot: float = 0.5,
                 enabled: bool = True) -> None:
        self.amount = float(amount)
        self.pivot = float(pivot)
        self.enabled = enabled

    def apply(self, buf: ImageBuf, ctx: StageContext) -> ImageBuf:
        if self.amount <= 0.0:
            return buf.copy()

        lin = to_linear(buf)
        lum = luma_linear(lin)
        # Weight peaks at black and reaches zero at the pivot.
        weight = np.clip(1.0 - lum / max(self.pivot, 1e-6), 0.0, 1.0)
        # sqrt lifts darkest pixels the most; scaled by amount.
        lifted = lum + (np.sqrt(np.maximum(lum, 0.0)) - lum) * self.amount
        new_lum = lum + (lifted - lum) * weight

        scale = np.where(lum > 1e-6, new_lum / np.maximum(lum, 1e-6), 0.0)
        out_lin = (lin * scale[..., None]).astype(np.float32)
        out_lin = np.where((lum <= 1e-6)[..., None], new_lum[..., None], out_lin)

        out = linear_to_srgb(np.clip(out_lin, 0.0, 1.0)).astype(np.float32)
        meta = dict(buf.meta)
        meta["shadowlift"] = {"amount": self.amount, "pivot": self.pivot}
        return ImageBuf(out, space=SPACE_SRGB, linear=False, meta=meta)


@register("localcontrast")
class LocalContrast:
    """Locally adaptive contrast, applied to luminance only.

    Lifting shadows flattens the image (measured: local contrast 0.035 -> 0.027
    on the corpus), and a global curve cannot put that back without clipping.
    A local operator can, because it stretches contrast relative to each
    neighbourhood rather than to the whole histogram.

    Two implementations worth knowing about:

    * CLAHE (this stage) is a tiled histogram equalisation with a contrast cap.
      It is fast (~1.4 ms at 1080p) and its clip limit is what stops it from
      amplifying noise into blotches.
    * A guided-filter detail boost is smoother but costs ~210 ms at 1080p and
      needs very different tuning.

    CLAHE is the default because the cost difference at 1080p is the difference
    between a usable preview and a slideshow, and the corpus has little noise
    for CLAHE to amplify (hf_noise ~0.001).

    Parameters
    ----------
    clip:
        CLAHE clip limit. 1.0 is mild; above ~4 the flat regions start to
        mottle. Defaults are chosen against the corpus.
    tiles:
        Grid size. Small tiles follow local structure more closely and are
        more prone to halos.
    amount:
        Blend between the original luma (0) and the equalised luma (1).
    """

    name = "localcontrast"

    def __init__(self, clip: float = 2.0, tiles: int = 8, amount: float = 0.5,
                 enabled: bool = True) -> None:
        if tiles < 1:
            raise ValueError(f"tiles must be >= 1, got {tiles}")
        self.clip = float(clip)
        self.tiles = int(tiles)
        self.amount = float(amount)
        self.enabled = enabled

    def apply(self, buf: ImageBuf, ctx: StageContext) -> ImageBuf:
        import cv2

        if self.amount <= 0.0:
            return buf.copy()

        lin = to_linear(buf)
        lum = luma_linear(lin)

        # Work in a perceptual encoding, because CLAHE equalises the histogram
        # it is given and a linear one is extremely bottom-heavy here.
        enc = linear_to_srgb(np.clip(lum, 0.0, 1.0))
        u8 = np.clip(enc * 255.0 + 0.5, 0, 255).astype(np.uint8)
        clahe = cv2.createCLAHE(clipLimit=self.clip, tileGridSize=(self.tiles, self.tiles))
        equalised = clahe.apply(u8).astype(np.float32) / 255.0

        target = srgb_to_linear(equalised)
        new_lum = lum + (target - lum) * self.amount

        scale = np.where(lum > 1e-6, new_lum / np.maximum(lum, 1e-6), 0.0)
        out_lin = (lin * scale[..., None]).astype(np.float32)
        out_lin = np.where((lum <= 1e-6)[..., None], new_lum[..., None], out_lin)

        out = linear_to_srgb(np.clip(out_lin, 0.0, 1.0)).astype(np.float32)
        meta = dict(buf.meta)
        meta["localcontrast"] = {"clip": self.clip, "tiles": self.tiles,
                                 "amount": self.amount}
        return ImageBuf(out, space=SPACE_SRGB, linear=False, meta=meta)
