"""Tests for PSO optimizer."""

import numpy as np

from openthermaloptimizer.optimization.pso import PSOOptimizer


def test_pso_simple_sphere():
    # Minimize sphere function f(x) = sum(x^2)
    def sphere(params):
        return float(sum(p * p for p in params))

    bounds = [(-5.0, 5.0), (-5.0, 5.0), (-5.0, 5.0)]
    opt = PSOOptimizer(config={})
    best_params, best_cost, history = opt.optimize(
        sphere, bounds, max_generations=10, population_size=20
    )

    assert isinstance(best_params, list)
    assert isinstance(best_cost, float)
    assert isinstance(history, list)
    # Should get reasonably close to zero in a few iterations
    assert best_cost <= 1.0

