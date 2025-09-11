"""Processing package public API.

Do not eagerly import submodules to avoid requiring optional heavy deps
at package import time. Import submodules directly as needed, e.g.:
    from openthermaloptimizer.processing.calibration import ThermalCalibration
"""

__all__ = []
