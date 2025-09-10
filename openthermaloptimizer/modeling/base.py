"""Base thermal modeling classes."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional


class BaseThermalModel(ABC):
    """Base class for thermal models."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    @abstractmethod
    def setup_model(self, **kwargs) -> None:
        """Setup the thermal model."""
        pass

    @abstractmethod
    def solve(self, **kwargs) -> Dict[str, Any]:
        """Solve the thermal model."""
        pass

    @abstractmethod
    def get_temperature_field(self) -> Any:
        """Get the temperature field from the model."""
        pass

    @abstractmethod
    def validate_solution(self) -> Dict[str, Any]:
        """Validate the model solution."""
        pass
