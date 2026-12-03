"""Pipeline core. Importing registers all built-in stages."""

from photolab.pipeline import stages  # noqa: F401  (registers stages)
from photolab.pipeline.base import (  # noqa: F401
    Pipeline,
    Stage,
    StageContext,
    available_stages,
    make_stage,
    register,
)
