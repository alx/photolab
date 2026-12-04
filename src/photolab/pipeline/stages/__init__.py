"""Importing this package registers every built-in stage."""

from photolab.pipeline.stages.basic import Expose, Passthrough  # noqa: F401
from photolab.pipeline.stages.bokeh import Bokeh  # noqa: F401
from photolab.pipeline.stages.tone import (  # noqa: F401
    LocalContrast,
    ShadowLift,
    ToneMap,
)
