"""Data ingestion module for OpenThermalOptimizer."""

from .base import BaseIngestionService
from .satellite import SatelliteDataService
from .ground import GroundCameraService
from .weather import WeatherDataService
from .interfaces import DataSource, ThermalData, WeatherData

__all__ = [
    "BaseIngestionService",
    "SatelliteDataService",
    "GroundCameraService",
    "WeatherDataService",
    "DataSource",
    "ThermalData",
    "WeatherData",
]
