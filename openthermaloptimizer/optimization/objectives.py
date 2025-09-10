"""Objective functions for thermal optimization."""

import numpy as np
from typing import Any, Callable, Dict, List


class ObjectiveFunctions:
    """Collection of objective functions for thermal optimization."""

    @staticmethod
    def thermal_efficiency(params: List[float], thermal_data: np.ndarray) -> float:
        """Thermal efficiency objective function."""
        temp_setpoint, flow_rate, efficiency_factor = params

        mean_temp = np.nanmean(thermal_data)
        temp_deviation = abs(mean_temp - temp_setpoint)

        # Efficiency calculation
        efficiency = efficiency_factor * (1.0 - temp_deviation / 100.0) * flow_rate

        # Return negative for minimization
        return -efficiency

    @staticmethod
    def energy_consumption(params: List[float], thermal_data: np.ndarray) -> float:
        """Energy consumption objective function."""
        temp_setpoint, flow_rate, efficiency_factor = params

        # Energy consumption model (simplified)
        base_consumption = flow_rate * 10.0  # Base consumption proportional to flow
        temp_penalty = max(0, temp_setpoint - 50) * 0.1  # Penalty for high temperatures

        total_consumption = base_consumption + temp_penalty

        return total_consumption

    @staticmethod
    def thermal_uniformity(params: List[float], thermal_data: np.ndarray) -> float:
        """Thermal uniformity objective function."""
        temp_setpoint, flow_rate, efficiency_factor = params

        # Calculate temperature uniformity (lower std is better)
        temp_std = np.nanstd(thermal_data)

        # Penalty for deviation from setpoint
        mean_temp = np.nanmean(thermal_data)
        setpoint_penalty = abs(mean_temp - temp_setpoint) / 10.0

        uniformity_score = temp_std + setpoint_penalty

        return uniformity_score

    @staticmethod
    def multi_objective_efficiency(
        params: List[float],
        thermal_data: np.ndarray
    ) -> List[float]:
        """Multi-objective function combining efficiency and uniformity."""
        efficiency = ObjectiveFunctions.thermal_efficiency(params, thermal_data)
        uniformity = ObjectiveFunctions.thermal_uniformity(params, thermal_data)

        return [efficiency, uniformity]

    @staticmethod
    def constrained_efficiency(
        params: List[float],
        thermal_data: np.ndarray,
        constraints: Dict[str, Any]
    ) -> float:
        """Constrained efficiency optimization."""
        temp_setpoint, flow_rate, efficiency_factor = params

        # Check constraints
        if not (constraints.get('temp_min', 20) <= temp_setpoint <= constraints.get('temp_max', 80)):
            return float('inf')

        if not (constraints.get('flow_min', 0.1) <= flow_rate <= constraints.get('flow_max', 10)):
            return float('inf')

        if not (constraints.get('efficiency_min', 0.5) <= efficiency_factor <= constraints.get('efficiency_max', 1.0)):
            return float('inf')

        # Return efficiency if constraints satisfied
        return ObjectiveFunctions.thermal_efficiency(params, thermal_data)

    @staticmethod
    def create_custom_objective(
        weights: Dict[str, float],
        thermal_data: np.ndarray
    ) -> Callable[[List[float]], float]:
        """Create a custom weighted objective function."""
        def objective_function(params: List[float]) -> float:
            total_score = 0.0

            if 'efficiency' in weights:
                total_score += weights['efficiency'] * ObjectiveFunctions.thermal_efficiency(params, thermal_data)

            if 'energy' in weights:
                total_score += weights['energy'] * ObjectiveFunctions.energy_consumption(params, thermal_data)

            if 'uniformity' in weights:
                total_score += weights['uniformity'] * ObjectiveFunctions.thermal_uniformity(params, thermal_data)

            return total_score

        return objective_function

    @staticmethod
    def thermal_safety(params: List[float], thermal_data: np.ndarray) -> float:
        """Safety-focused objective function."""
        temp_setpoint, flow_rate, efficiency_factor = params

        # Count hotspots (temperatures above safe threshold)
        safe_threshold = 70.0  # °F
        hotspot_count = np.sum(thermal_data > safe_threshold)

        # Safety score (lower is better)
        safety_score = hotspot_count * 10.0

        # Add penalty for high setpoint
        if temp_setpoint > 65.0:
            safety_score += (temp_setpoint - 65.0) * 2.0

        return safety_score

    @staticmethod
    def environmental_impact(params: List[float], thermal_data: np.ndarray) -> float:
        """Environmental impact objective function."""
        temp_setpoint, flow_rate, efficiency_factor = params

        # Simplified environmental impact model
        # Higher flow rates and temperatures generally increase environmental impact
        impact_score = flow_rate * 5.0 + max(0, temp_setpoint - 50) * 2.0

        # Efficiency reduces environmental impact
        impact_score /= max(0.1, efficiency_factor)

        return impact_score
