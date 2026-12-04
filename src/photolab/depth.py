"""Depth estimation backends.

Depth here is *inferred*, never measured. There is no depth sensor on this
machine (the driver rejects Z16), so every map this module produces is an
estimate from a single image. Callers must label it as such.

The backend is pluggable so the GPU runtime can be chosen independently of the
pipeline: M12 spike S3 compares onnxruntime-gpu against torch, and either can
implement `DepthEstimator` without the bokeh stage changing.
"""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import numpy as np

from photolab.imagebuf import ImageBuf
from photolab.infer import make_session

log = logging.getLogger(__name__)

# What a depth map means, recorded in every sidecar.
METHOD_ESTIMATED = "monocular-estimated"
METHOD_SYNTHETIC = "synthetic"          # tests only


@runtime_checkable
class DepthEstimator(Protocol):
    """Turns one image into a normalised depth map.

    Convention: near = 1.0, far = 0.0. Monocular models output *relative*
    inverse depth, which is exactly this ordering, so no metric scale exists
    and none is claimed.
    """

    name: str

    def estimate(self, buf: ImageBuf) -> np.ndarray:
        """Return an HxW float32 map in [0, 1]; 1.0 is nearest."""
        ...


def normalise(depth: np.ndarray) -> np.ndarray:
    """Scale a raw model output to [0, 1] without distorting its ordering."""
    d = depth.astype(np.float32)
    lo, hi = float(d.min()), float(d.max())
    if hi - lo < 1e-8:
        return np.zeros_like(d)
    return ((d - lo) / (hi - lo)).astype(np.float32)


class MissingRuntime(RuntimeError):
    """Raised when a GPU depth backend is requested but its runtime is absent."""


class OnnxDepthEstimator:
    """DepthAnything-style model run through onnxruntime.

    The model produces relative inverse depth; it is normalised to near=1.0.
    `input_size` must be a multiple of the ViT patch size (14 for ViT-L/14).

    An ONNX graph is required; the DepthAnything V2 release ships safetensors
    weights, so it has to be exported first, which needs torch and the model
    definition. See `spikes/s3_gpu_runtime.py` for that cost, measured.

    CUDA 12 only: onnxruntime-gpu is pinned to the 1.22.x line because that is
    the last release built against CUDA 12, which is what this machine has.
    Newer builds want CUDA 13 and quietly fall back to CPU here.
    """

    name = "depth-anything-onnx"
    PATCH = 14

    def __init__(self, model_path: str, providers: list[str] | None = None,
                 input_size: tuple[int, int] = (518, 518)) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise MissingRuntime(
                "GPU depth needs onnxruntime: uv pip install 'photolab[depth]' "
                "(installs the CUDA 12 build of onnxruntime-gpu). The default "
                "install is CPU-only by design, so this is an explicit opt-in."
            ) from exc

        self.name = f"depth-onnx:{model_path.rsplit('/', 1)[-1]}"
        self._input_size = _fit_patch(input_size, self.PATCH)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Provider selection, the CUDA preload and the fallback warning are one
        # mechanism in photolab.infer, not this class's business. Building the
        # session through make_session() is what guarantees the preload happens
        # before the provider is created -- the ordering that, when forgotten,
        # silently produces a CPU session.
        self._sess, record = make_session(
            model_path, providers, options=so
        )
        self._input_name = self._sess.get_inputs()[0].name
        # The record is the single source of truth for what happened, including
        # whether the GPU was silently not used. Kept on the instance as well as
        # returned so existing callers (and the sidecar writer) can read it.
        self.provider_record = record
        self.cuda_libs_preloaded = record.cuda_libs_preloaded
        self.providers = list(record.actual)
        self.requested_providers = list(record.requested)

    def estimate(self, buf: ImageBuf) -> np.ndarray:
        import cv2

        h, w = self._input_size
        # Resize to the model's expected size, run, then scale the map back.
        resized = cv2.resize(buf.data, (w, h), interpolation=cv2.INTER_AREA)
        # ImageNet normalisation, as DepthAnything expects.
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        blob = ((resized - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)

        out = self._sess.run(None, {self._input_name: blob})[0]
        depth = np.squeeze(out)
        depth = cv2.resize(depth, (buf.width, buf.height), interpolation=cv2.INTER_CUBIC)
        return normalise(depth)


def _fit_patch(size: tuple[int, int], patch: int) -> tuple[int, int]:
    w, h = size
    return (max(patch, round(w / patch) * patch), max(patch, round(h / patch) * patch))


class SyntheticDepthEstimator:
    """Deterministic fake depth, for tests and for --dry-run paths.

    Not a stand-in for the real thing: it produces a vertical gradient plus a
    centre-weighted subject, so bokeh geometry can be tested without a GPU.
    """

    name = "synthetic"

    def estimate(self, buf: ImageBuf) -> np.ndarray:
        h, w = buf.height, buf.width
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        # A centred elliptical "subject" at near depth over a far background.
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
        r = np.sqrt(((yy - cy) / max(cy, 1)) ** 2 + ((xx - cx) / max(cx, 1)) ** 2)
        subject = np.clip(1.2 - r * 1.6, 0.0, 1.0)
        ramp = (yy / max(h - 1, 1)) * 0.4
        return np.clip(subject * 0.75 + ramp + 0.15, 0.0, 1.0).astype(np.float32)
