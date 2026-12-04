"""Degradation ladder: give a restorer a question with a known answer.

A face restorer recovers detail that is not in the input. Benchmarking one on
a soft webcam frame measures the source's softness and tells you nothing about
the model, while looking impressive. This module supplies the missing ground
truth: take a clean reference, remove a *known* amount of detail, and hand the
restorer the damaged copy. What comes back can then be scored against the
original instead of against a feeling.

Two things this gets right that a naive version would not:

* **The ladder is applied in a defined order**, and the order matters. Blurring
  then downscaling is not the same degradation as downscaling then blurring,
  because the second resample averages away the blur. The order is recorded
  with every sample so a result can never be compared against a differently
  degraded one.

* **Levels are named by what they measure**, not by a number. "blur1.5" says
  the Gaussian sigma; "webcam-like" says which real measurement it was matched
  to. A number alone invites two people to mean different things.

Privacy note: this module only transforms images. The policy on capturing
faces lives in the fixture README, because it is a decision about what to
commit, not a code question.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from photolab.imagebuf import ImageBuf


@dataclass(frozen=True)
class Degradation:
    """One rung of the ladder: how the clean reference was damaged.

    `sigma` is Gaussian blur sigma in *pixels of the reference*, `scale` is the
    downscale factor applied before restoring to full size, and `quality` is
    JPEG quality with 4:2:0 chroma when set. Each is `None` when unused.
    """

    name: str
    sigma: float | None = None
    scale: float | None = None
    quality: int | None = None

    def describe(self) -> str:
        parts = []
        if self.sigma:
            parts.append(f"blur sigma={self.sigma:g}")
        if self.scale:
            parts.append(f"downscale x{self.scale:g}")
        if self.quality:
            parts.append(f"jpeg q{self.quality} 4:2:0")
        return ", ".join(parts) or "none"


# The ladder, cheapest first. The blur levels span sub-pixel to multi-pixel
# because "recoverable detail" and "gone forever" sit on either side of sigma
# 1: below it the information is still there and a good model should return it,
# well above it the model can only invent. Having both is the point -- it
# separates restoring from hallucinating.
LADDER: tuple[Degradation, ...] = (
    Degradation("mild", sigma=0.8),
    Degradation("medium", sigma=1.5),
    Degradation("severe", sigma=2.5),
    Degradation("resample", scale=0.5),
    Degradation("resample-severe", scale=0.25),
    Degradation("jpeg", quality=35),
    Degradation("compound", sigma=1.2, scale=0.5, quality=50),
)


def degrade(buf: ImageBuf, level: Degradation) -> ImageBuf:
    """Apply one rung. Order is fixed and documented: blur, resample, encode.

    Blur is applied before downscaling on purpose. Downscaling first would
    average away much of the blur, making the two levels overlap and the ladder
    stop being a ladder.
    """
    data = buf.data.astype(np.float32)

    if level.sigma:
        # Kernel sized from sigma so it is always wide enough to contain the
        # distribution; a fixed 5x5 kernel truncates sigma=2.5 almost entirely.
        k = int(2 * round(3 * level.sigma) + 1)
        data = cv2.GaussianBlur(data, (k, k), level.sigma, borderType=cv2.BORDER_REFLECT)

    if level.scale:
        h, w = data.shape[:2]
        small = (max(1, int(w * level.scale)), max(1, int(h * level.scale)))
        # INTER_AREA is a proper box average for downscaling; INTER_LINEAR
        # would alias and add high-frequency artefacts the restorer could
        # mistake for detail.
        data = cv2.resize(data, small, interpolation=cv2.INTER_AREA)
        data = cv2.resize(data, (w, h), interpolation=cv2.INTER_CUBIC)

    if level.quality:
        # Encode/decode through an in-memory JPEG with 4:2:0, which is what a
        # webcam or chat app actually hands you.
        bgr = cv2.cvtColor((np.clip(data, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(level.quality),
                          int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), cv2.IMWRITE_JPEG_SAMPLING_FACTOR_420]
        )
        if not ok:
            raise RuntimeError(f"could not encode at quality {level.quality}")
        data = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR),
                            cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    return ImageBuf.from_rgb_float(
        np.clip(data, 0.0, 1.0),
        degradation=level.name,
        degradation_detail=level.describe(),
    )


def build_ladder(clean: ImageBuf, outdir: Path,
                 levels: tuple[Degradation, ...] = LADDER) -> dict[str, Path]:
    """Write the clean reference and every rung as PNG into `outdir`.

    PNG on purpose for the damaged copies too: saving them as JPEG would add a
    second, uncontrolled compression on top of the intended one, and "jpeg"
    level would then be double-compressed while "mild" would not.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    clean_path = outdir / "clean.png"
    _write_png(clean, clean_path)
    written["clean"] = clean_path

    for level in levels:
        path = outdir / f"{level.name}.png"
        _write_png(degrade(clean, level), path)
        written[level.name] = path
    return written


def _write_png(buf: ImageBuf, path: Path) -> Path:
    import cv2

    bgr = cv2.cvtColor((np.clip(buf.data, 0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), bgr):
        raise RuntimeError(f"could not write {path}")
    return path


def _uniform(a: np.ndarray, size: int) -> np.ndarray:
    """Box filter via integral image, so no SciPy dependency.

    A summed-area table gives an O(1) mean per pixel regardless of window size,
    which is exact and fast for the uniform window SSIM uses.
    """
    # float64 throughout: a summed-area table over a large image accumulates
    # enough error in float32 that E[x^2] - E[x]^2 goes negative for ~18% of
    # pixels on a real photograph, which drives the SSIM denominator negative
    # and returns values like -1.5e7.
    pad = size // 2
    padded = np.pad(np.asarray(a, dtype=np.float64), pad, mode="reflect")
    integral = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)), mode="constant")
    h, w = a.shape
    total = (
        integral[size:size + h, size:size + w]
        - integral[:h, size:size + w]
        - integral[size:size + h, :w]
        + integral[:h, :w]
    )
    return total / (size * size)


def ssim(a: np.ndarray, b: np.ndarray, data_range: float = 1.0) -> float:
    """Structural similarity over an 11x11 uniform window (Wang et al. 2004).

    Implemented locally rather than importing scikit-image: twenty lines
    against a large scientific dependency, for a project that has to stay
    easy to install.

    This is the UNIFORM-window variant, which is not what scikit-image returns
    by default -- it uses a Gaussian window (sigma 1.5). Verified against
    scikit-image on a blurred random image: 0.0759 here against 0.0749 with
    `gaussian_weights=False` and 0.0640 with the default. So a number from this
    function must not be compared against a published SSIM that used the
    default window. Within this project it is always compared like for like.
    """
    win = 11
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    mu_a = _uniform(a, win)
    mu_b = _uniform(b, win)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    # Clamped at zero: a variance cannot be negative, and any negative value
    # here is residual cancellation rather than information. Clamping is the
    # physically correct reading, not a fudge -- it makes a flat patch score
    # on its means alone, which is what the SSIM formula intends.
    var_a = np.maximum(_uniform(a * a, win) - mu_a2, 0.0)
    var_b = np.maximum(_uniform(b * b, win) - mu_b2, 0.0)
    cov = _uniform(a * b, win) - mu_ab

    num = (2 * mu_ab + c1) * (2 * cov + c2)
    den = (mu_a2 + mu_b2 + c1) * (var_a + var_b + c2)
    return float(np.mean(num / np.maximum(den, 1e-12)))


def recovery_score(clean: ImageBuf, damaged: ImageBuf, restored: ImageBuf) -> dict[str, float]:
    """How much of the removed detail came back, and how much was invented.

    Returns SSIM against the clean reference for the damaged and restored
    inputs, and the fraction of the gap that was closed. A score above 1.0
    means the model went past the reference, which can only be invention.
    """
    c = _gray(clean)
    d = _gray(damaged)
    r = _gray(restored)

    s_damaged = float(ssim(c, d, data_range=1.0))
    s_restored = float(ssim(c, r, data_range=1.0))
    gap = 1.0 - s_damaged
    closed = (s_restored - s_damaged) / gap if gap > 1e-6 else 0.0
    return {
        "ssim_damaged": s_damaged,
        "ssim_restored": s_restored,
        "gap_closed": closed,
    }


def _gray(buf: ImageBuf) -> np.ndarray:
    d = np.asarray(buf.data, dtype=np.float32)
    return (0.2126 * d[..., 0] + 0.7152 * d[..., 1] + 0.0722 * d[..., 2]).astype(np.float32)
