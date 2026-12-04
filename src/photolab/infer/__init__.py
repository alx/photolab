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
from photolab.infer.session import (
    CONTEXT_OVERHEAD_MIB,
    ModelSession,
    VRAMError,
    VRAMReport,
    check_budget,
    device_total_mib,
    device_used_mib,
    session,
)

__all__ = [
    "CONTEXT_OVERHEAD_MIB",
    "CPU",
    "CUDA",
    "TENSORRT",
    "ModelSession",
    "ProviderFallback",
    "ProviderRecord",
    "VRAMError",
    "VRAMReport",
    "check_budget",
    "default_request",
    "device_total_mib",
    "device_used_mib",
    "make_session",
    "preload_cuda_libs",
    "session",
    "verify",
]
