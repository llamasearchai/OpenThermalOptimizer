"""Custom exceptions for OpenThermalOptimizer."""


class OpenThermalOptimizerError(Exception):
    """Base exception for OpenThermalOptimizer."""
    pass


class DataIngestionError(OpenThermalOptimizerError):
    """Exception raised during data ingestion."""
    pass


class ProcessingError(OpenThermalOptimizerError):
    """Exception raised during image processing."""
    pass


class ModelingError(OpenThermalOptimizerError):
    """Exception raised during modeling operations."""
    pass


class OptimizationError(OpenThermalOptimizerError):
    """Exception raised during optimization."""
    pass


class ControlError(OpenThermalOptimizerError):
    """Exception raised during control operations."""
    pass


class ValidationError(OpenThermalOptimizerError):
    """Exception raised during validation."""
    pass


class ConfigurationError(OpenThermalOptimizerError):
    """Exception raised for configuration errors."""
    pass


class APIError(OpenThermalOptimizerError):
    """Exception raised for API errors."""
    pass


class MLError(OpenThermalOptimizerError):
    """Exception raised during ML operations."""
    pass
