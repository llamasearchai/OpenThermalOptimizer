"""Optimization package public API.

Avoid importing heavy optional dependencies at package import time.
Users should import concrete optimizers directly, e.g.:
    from openthermaloptimizer.optimization.pso import PSOOptimizer
"""

__all__ = [
    # Intentionally empty to prevent eager imports of optional deps.
]
