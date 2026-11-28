"""Official InstructPix2Pix extensions for paired dual-stream training."""

from .jca import JCAController
from .plan_adapter import SurgicalPlanAdapter
from .runtime import assert_runtime_versions, load_official_pipeline

__all__ = [
    "JCAController",
    "SurgicalPlanAdapter",
    "assert_runtime_versions",
    "load_official_pipeline",
]

