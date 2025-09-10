"""Base optimizer classes."""

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple


class BaseOptimizer(ABC):
    """Base class for optimization algorithms."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def optimize(
        self,
        objective_function: Callable[[List[float]], float],
        bounds: List[Tuple[float, float]],
        **kwargs
    ) -> Tuple[List[float], float, List[Dict[str, Any]]]:
        """Run optimization.

        Args:
            objective_function: Function to optimize
            bounds: Parameter bounds as (min, max) tuples
            **kwargs: Additional optimization parameters

        Returns:
            Tuple of (best_parameters, best_fitness, history)
        """
        pass
