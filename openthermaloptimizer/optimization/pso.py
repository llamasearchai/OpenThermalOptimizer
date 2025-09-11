"""Particle Swarm Optimization wrapper with optional dependency.

Uses pyswarms when available; falls back to a lightweight PSO implementation
to keep unit tests runnable without external packages.
"""

from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from ..exceptions import OptimizationError

try:  # pragma: no cover - optional
    from pyswarms.single import GlobalBestPSO  # type: ignore
except Exception:  # pragma: no cover - test fallback path
    GlobalBestPSO = None  # type: ignore


class PSOOptimizer:
    """PSO optimizer wrapping pyswarms with a simple interface."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def optimize(
        self,
        objective_function: Callable[[List[float]], float],
        bounds: List[Tuple[float, float]],
        max_generations: int = 100,
        population_size: int = 50,
        **kwargs,
    ) -> Tuple[List[float], float, List[Dict[str, Any]]]:
        """Run PSO optimization.

        Returns: (best_params, best_fitness, history)
        """
        try:
            dim = len(bounds)
            lb = np.array([b[0] for b in bounds])
            ub = np.array([b[1] for b in bounds])

            def obj_batch(X: np.ndarray) -> np.ndarray:
                # X shape: (n_particles, dimensions)
                return np.array([objective_function(list(row)) for row in X])

            if GlobalBestPSO is not None:
                optimizer = GlobalBestPSO(
                    n_particles=population_size,
                    dimensions=dim,
                    bounds=(lb, ub),
                )

                cost, pos = optimizer.optimize(obj_batch, iters=max_generations)
                history: List[Dict[str, Any]] = [
                    {"generation": i, "best_cost": float(c)} for i, c in enumerate(optimizer.cost_history)
                ]
                return list(pos.tolist()), float(cost), history

            # Fallback: simple PSO-like algorithm
            rng = np.random.default_rng(42)
            n = population_size
            X = rng.uniform(lb, ub, size=(n, dim))
            V = np.zeros_like(X)
            P = X.copy()
            P_cost = obj_batch(P)
            g_idx = int(np.argmin(P_cost))
            G = P[g_idx].copy()
            G_cost = float(P_cost[g_idx])

            w, c1, c2 = 0.7, 1.5, 1.5
            history: List[Dict[str, Any]] = []
            for it in range(max_generations):
                r1, r2 = rng.random(size=X.shape), rng.random(size=X.shape)
                V = w * V + c1 * r1 * (P - X) + c2 * r2 * (G - X)
                X = X + V
                X = np.clip(X, lb, ub)
                costs = obj_batch(X)
                better = costs < P_cost
                P[better] = X[better]
                P_cost[better] = costs[better]
                g_idx = int(np.argmin(P_cost))
                G = P[g_idx].copy()
                G_cost = float(P_cost[g_idx])
                history.append({"generation": it, "best_cost": G_cost})

            return list(G.tolist()), float(G_cost), history

        except Exception as e:
            raise OptimizationError(f"PSO optimization failed: {e}")
