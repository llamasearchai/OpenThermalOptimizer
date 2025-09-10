"""OpenThermalOptimizer - Thermal imaging data processing and optimization system."""

__version__ = "0.1.0"
__author__ = "Nik Jois"
__email__ = "nikjois@llamasearch.ai"

from .config import Config
from .exceptions import (
    OpenThermalOptimizerError,
    DataIngestionError,
    ProcessingError,
    ModelingError,
    OptimizationError,
    ControlError,
)

__all__ = [
    "__version__",
    "__author__",
    "__email__",
    "Config",
    "OpenThermalOptimizerError",
    "DataIngestionError",
    "ProcessingError",
    "ModelingError",
    "OptimizationError",
    "ControlError",
]
