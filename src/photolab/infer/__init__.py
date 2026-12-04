"""Inference plumbing shared by every model photolab runs.

`photolab.infer` knows about sessions, providers and tensors. It does not know
about images, stages or presets -- those live in `photolab.pipeline`. Keeping
that line sharp is what stops a stage from constructing an
`InferenceSession` of its own, which is how the provider logic previously ended
up duplicated inside one estimator.
"""

from photolab.infer.providers import (
    CPU,
    CUDA,
    TENSORRT,
    ProviderFallback,
    ProviderRecord,
    default_request,
    make_session,
    preload_cuda_libs,
    verify,
)

__all__ = [
    "CPU",
    "CUDA",
    "TENSORRT",
    "ProviderFallback",
    "ProviderRecord",
    "default_request",
    "make_session",
    "preload_cuda_libs",
    "verify",
]
