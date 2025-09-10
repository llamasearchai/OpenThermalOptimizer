"""Heat transfer modeling utilities."""

import logging
from typing import Any, Dict, Optional

import numpy as np

from ..exceptions import ModelingError
from .base import BaseThermalModel

logger = logging.getLogger(__name__)


class HeatTransferModel(BaseThermalModel):
    """Heat transfer modeling for thermal systems."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.temperature_field = None
        self.material_properties = {}
        self.boundary_conditions = {}

    def setup_model(
        self,
        domain_size: tuple = (100, 100),
        material_properties: Optional[Dict[str, Any]] = None,
        boundary_conditions: Optional[Dict[str, Any]] = None
    ) -> None:
        """Setup the heat transfer model."""
        try:
            self.domain_size = domain_size

            # Set default material properties
            self.material_properties = {
                'thermal_conductivity': 0.5,  # W/m·K
                'density': 1000,              # kg/m³
                'specific_heat': 1000,        # J/kg·K
                'heat_source': 0.0,           # W/m³
            }

            if material_properties:
                self.material_properties.update(material_properties)

            # Set default boundary conditions
            self.boundary_conditions = {
                'left': {'type': 'temperature', 'value': 20.0},
                'right': {'type': 'flux', 'value': 0.0},
                'top': {'type': 'flux', 'value': 0.0},
                'bottom': {'type': 'temperature', 'value': 25.0},
            }

            if boundary_conditions:
                self.boundary_conditions.update(boundary_conditions)

            # Initialize temperature field
            self.temperature_field = np.full(domain_size, 20.0, dtype=np.float64)

            logger.info(f"Heat transfer model setup complete. Domain size: {domain_size}")

        except Exception as e:
            raise ModelingError(f"Model setup failed: {e}")

    def solve(self, time_steps: int = 100, dt: float = 0.01) -> Dict[str, Any]:
        """Solve the heat transfer equation."""
        try:
            if self.temperature_field is None:
                raise ModelingError("Model not properly initialized")

            # Simple explicit finite difference solver
            alpha = self.material_properties['thermal_conductivity'] / (
                self.material_properties['density'] * self.material_properties['specific_heat']
            )

            dx = dy = 1.0  # Grid spacing (meters)

            for step in range(time_steps):
                # Create copy for updating
                new_temp = self.temperature_field.copy()

                # Apply heat equation (2D diffusion)
                for i in range(1, self.domain_size[0] - 1):
                    for j in range(1, self.domain_size[1] - 1):
                        # Laplacian approximation
                        d2T_dx2 = (self.temperature_field[i+1, j] - 2*self.temperature_field[i, j] + self.temperature_field[i-1, j]) / dx**2
                        d2T_dy2 = (self.temperature_field[i, j+1] - 2*self.temperature_field[i, j] + self.temperature_field[i, j-1]) / dy**2

                        # Heat equation: dT/dt = alpha * (d²T/dx² + d²T/dy²) + Q/(rho*cp)
                        heat_source = self.material_properties['heat_source']
                        new_temp[i, j] = self.temperature_field[i, j] + dt * alpha * (d2T_dx2 + d2T_dy2) + dt * heat_source / (
                            self.material_properties['density'] * self.material_properties['specific_heat']
                        )

                # Apply boundary conditions
                self._apply_boundary_conditions(new_temp)

                # Update temperature field
                self.temperature_field = new_temp

                if step % 10 == 0:
                    logger.debug(f"Time step {step}/{time_steps} completed")

            result = {
                'final_temperature': self.temperature_field.copy(),
                'time_steps': time_steps,
                'dt': dt,
                'alpha': alpha,
                'converged': True
            }

            return result

        except Exception as e:
            raise ModelingError(f"Model solution failed: {e}")

    def _apply_boundary_conditions(self, temperature_field: np.ndarray) -> None:
        """Apply boundary conditions to the temperature field."""
        # Left boundary
        if self.boundary_conditions['left']['type'] == 'temperature':
            temperature_field[0, :] = self.boundary_conditions['left']['value']
        elif self.boundary_conditions['left']['type'] == 'flux':
            # Neumann boundary condition
            temperature_field[0, :] = temperature_field[1, :] + self.boundary_conditions['left']['value']

        # Right boundary
        if self.boundary_conditions['right']['type'] == 'temperature':
            temperature_field[-1, :] = self.boundary_conditions['right']['value']
        elif self.boundary_conditions['right']['type'] == 'flux':
            temperature_field[-1, :] = temperature_field[-2, :] + self.boundary_conditions['right']['value']

        # Top boundary
        if self.boundary_conditions['top']['type'] == 'temperature':
            temperature_field[:, 0] = self.boundary_conditions['top']['value']
        elif self.boundary_conditions['top']['type'] == 'flux':
            temperature_field[:, 0] = temperature_field[:, 1] + self.boundary_conditions['top']['value']

        # Bottom boundary
        if self.boundary_conditions['bottom']['type'] == 'temperature':
            temperature_field[:, -1] = self.boundary_conditions['bottom']['value']
        elif self.boundary_conditions['bottom']['type'] == 'flux':
            temperature_field[:, -1] = temperature_field[:, -2] + self.boundary_conditions['bottom']['value']

    def get_temperature_field(self) -> np.ndarray:
        """Get the current temperature field."""
        if self.temperature_field is None:
            raise ModelingError("Model not solved yet")
        return self.temperature_field.copy()

    def validate_solution(self) -> Dict[str, Any]:
        """Validate the model solution."""
        if self.temperature_field is None:
            return {'valid': False, 'issues': ['Model not solved yet']}

        validation_results = {
            'valid': True,
            'issues': [],
            'statistics': {
                'min_temperature': float(np.min(self.temperature_field)),
                'max_temperature': float(np.max(self.temperature_field)),
                'mean_temperature': float(np.mean(self.temperature_field)),
                'std_temperature': float(np.std(self.temperature_field)),
            }
        }

        # Check for unrealistic temperatures
        if np.any(self.temperature_field < -273.15):
            validation_results['valid'] = False
            validation_results['issues'].append('Temperature below absolute zero detected')

        if np.any(self.temperature_field > 1000):
            validation_results['valid'] = False
            validation_results['issues'].append('Unrealistically high temperature detected')

        # Check for NaN values
        if np.any(np.isnan(self.temperature_field)):
            validation_results['valid'] = False
            validation_results['issues'].append('NaN values found in solution')

        return validation_results

    def add_heat_source(self, position: tuple, power: float, radius: float = 5.0) -> None:
        """Add a heat source to the model."""
        if self.temperature_field is None:
            raise ModelingError("Model not initialized")

        # Create circular heat source
        y, x = np.ogrid[:self.domain_size[0], :self.domain_size[1]]
        dist_from_center = np.sqrt((x - position[1])**2 + (y - position[0])**2)

        # Add heat source to material properties (will be applied in solve)
        heat_mask = dist_from_center <= radius
        self.material_properties['heat_source'] = np.zeros(self.domain_size)
        self.material_properties['heat_source'][heat_mask] = power / np.sum(heat_mask) if np.sum(heat_mask) > 0 else 0
