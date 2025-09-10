"""Data interfaces for ingestion module."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

import numpy as np


@dataclass
class DataSource:
    """Data source configuration."""
    id: str
    type: str  # 'ecostress', 'landsat', 'aster', 'thermal_camera', 'weather'
    name: str
    config: Dict[str, Any]
    active: bool = True


@dataclass
class ThermalData:
    """Thermal data container."""
    id: str
    timestamp: datetime
    source: str
    data: np.ndarray
    metadata: Dict[str, Any]
    quality_score: Optional[float] = None


@dataclass
class WeatherData:
    """Weather data container."""
    id: str
    timestamp: datetime
    source: str
    temperature: float
    humidity: float
    wind_speed: float
    wind_direction: float
    pressure: float
    cloud_cover: float
    metadata: Dict[str, Any]


@dataclass
class GroundThermalData:
    """Ground-based thermal camera data."""
    id: str
    timestamp: datetime
    source: str
    data: np.ndarray
    camera_config: Dict[str, Any]
    calibration_params: Dict[str, Any]
    metadata: Dict[str, Any]
