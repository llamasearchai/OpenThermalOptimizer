"""Configuration management for OpenThermalOptimizer."""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic_settings import BaseSettings
from pydantic import Field


class DatabaseConfig(BaseSettings):
    """Database configuration."""

    url: str = Field(default="sqlite:///oto.db", env="DATABASE_URL")
    echo: bool = Field(default=False, env="DATABASE_ECHO")
    pool_size: int = Field(default=10, env="DATABASE_POOL_SIZE")
    max_overflow: int = Field(default=20, env="DATABASE_MAX_OVERFLOW")


class RedisConfig(BaseSettings):
    """Redis configuration."""

    url: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")
    max_connections: int = Field(default=10, env="REDIS_MAX_CONNECTIONS")


class APIConfig(BaseSettings):
    """API configuration."""

    host: str = Field(default="0.0.0.0", env="API_HOST")
    port: int = Field(default=8000, env="API_PORT")
    debug: bool = Field(default=False, env="API_DEBUG")
    workers: int = Field(default=1, env="API_WORKERS")
    reload: bool = Field(default=False, env="API_RELOAD")
    enable_metrics: bool = Field(default=True, env="API_ENABLE_METRICS")
    request_max_size_mb: int = Field(default=50, env="API_REQUEST_MAX_SIZE_MB")
    request_timeout_sec: int = Field(default=60, env="API_REQUEST_TIMEOUT_SEC")
    require_api_key: bool = Field(default=False, env="API_REQUIRE_API_KEY")
    api_key: Optional[str] = Field(default=None, env="API_API_KEY")
    rate_limit_per_minute: int = Field(default=120, env="API_RATE_LIMIT_PER_MINUTE")


class SatelliteConfig(BaseSettings):
    """Satellite data configuration."""

    ecostress_api_key: Optional[str] = Field(default=None, env="ECOSTRESS_API_KEY")
    landsat_api_key: Optional[str] = Field(default=None, env="LANDSAT_API_KEY")
    aster_api_key: Optional[str] = Field(default=None, env="ASTER_API_KEY")
    data_dir: Path = Field(default=Path("data/satellite"), env="SATELLITE_DATA_DIR")
    cache_ttl: int = Field(default=3600, env="SATELLITE_CACHE_TTL")


class WeatherConfig(BaseSettings):
    """Weather API configuration."""

    openweather_api_key: Optional[str] = Field(default=None, env="OPENWEATHER_API_KEY")
    meteomatics_username: Optional[str] = Field(default=None, env="METEOMATICS_USERNAME")
    meteomatics_password: Optional[str] = Field(default=None, env="METEOMATICS_PASSWORD")
    forecast_horizon_hours: int = Field(default=72, env="WEATHER_FORECAST_HORIZON")


class ProcessingConfig(BaseSettings):
    """Image processing configuration."""

    temperature_unit: str = Field(default="fahrenheit", env="TEMPERATURE_UNIT")
    spatial_resolution: float = Field(default=30.0, env="SPATIAL_RESOLUTION")
    temporal_resolution: int = Field(default=60, env="TEMPORAL_RESOLUTION")
    calibration_method: str = Field(default="radiance_to_temperature", env="CALIBRATION_METHOD")
    alignment_method: str = Field(default="feature_based", env="ALIGNMENT_METHOD")


class OptimizationConfig(BaseSettings):
    """Optimization configuration."""

    algorithm: str = Field(default="genetic", env="OPTIMIZATION_ALGORITHM")
    population_size: int = Field(default=50, env="OPTIMIZATION_POPULATION_SIZE")
    generations: int = Field(default=100, env="OPTIMIZATION_GENERATIONS")
    mutation_rate: float = Field(default=0.1, env="OPTIMIZATION_MUTATION_RATE")
    crossover_rate: float = Field(default=0.8, env="OPTIMIZATION_CROSSOVER_RATE")
    convergence_threshold: float = Field(default=1e-6, env="OPTIMIZATION_CONVERGENCE_THRESHOLD")


class ControlConfig(BaseSettings):
    """Control system configuration."""

    scada_host: Optional[str] = Field(default=None, env="SCADA_HOST")
    scada_port: int = Field(default=502, env="SCADA_PORT")
    opcua_endpoint: Optional[str] = Field(default=None, env="OPCUA_ENDPOINT")
    modbus_host: Optional[str] = Field(default=None, env="MODBUS_HOST")
    modbus_port: int = Field(default=502, env="MODBUS_PORT")
    control_loop_interval: int = Field(default=30, env="CONTROL_LOOP_INTERVAL")


class MLConfig(BaseSettings):
    """Machine learning configuration."""

    model_dir: Path = Field(default=Path("models"), env="ML_MODEL_DIR")
    training_data_dir: Path = Field(default=Path("data/training"), env="ML_TRAINING_DATA_DIR")
    batch_size: int = Field(default=32, env="ML_BATCH_SIZE")
    epochs: int = Field(default=100, env="ML_EPOCHS")
    learning_rate: float = Field(default=0.001, env="ML_LEARNING_RATE")
    validation_split: float = Field(default=0.2, env="ML_VALIDATION_SPLIT")


class LoggingConfig(BaseSettings):
    """Logging configuration."""

    level: str = Field(default="INFO", env="LOG_LEVEL")
    format: str = Field(
        default="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        env="LOG_FORMAT"
    )
    file: Optional[Path] = Field(default=None, env="LOG_FILE")
    max_bytes: int = Field(default=10485760, env="LOG_MAX_BYTES")  # 10MB
    backup_count: int = Field(default=5, env="LOG_BACKUP_COUNT")


class OpenAIConfig(BaseSettings):
    """OpenAI configuration."""

    api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    organization: Optional[str] = Field(default=None, env="OPENAI_ORGANIZATION")
    model: str = Field(default="gpt-4", env="OPENAI_MODEL")
    temperature: float = Field(default=0.1, env="OPENAI_TEMPERATURE")
    max_tokens: int = Field(default=2000, env="OPENAI_MAX_TOKENS")


class Config(BaseSettings):
    """Main configuration class."""

    # Environment
    environment: str = Field(default="development", env="ENVIRONMENT")
    debug: bool = Field(default=False, env="DEBUG")

    # Data directories
    data_dir: Path = Field(default=Path("data"), env="DATA_DIR")
    output_dir: Path = Field(default=Path("output"), env="OUTPUT_DIR")
    log_dir: Path = Field(default=Path("logs"), env="LOG_DIR")

    # Sub-configurations
    database: DatabaseConfig = DatabaseConfig()
    redis: RedisConfig = RedisConfig()
    api: APIConfig = APIConfig()
    satellite: SatelliteConfig = SatelliteConfig()
    weather: WeatherConfig = WeatherConfig()
    processing: ProcessingConfig = ProcessingConfig()
    optimization: OptimizationConfig = OptimizationConfig()
    control: ControlConfig = ControlConfig()
    ml: MLConfig = MLConfig()
    logging: LoggingConfig = LoggingConfig()
    openai: OpenAIConfig = OpenAIConfig()

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Ensure required directories exist."""
        directories = [
            self.data_dir,
            self.output_dir,
            self.log_dir,
            self.satellite.data_dir,
            self.ml.model_dir,
            self.ml.training_data_dir,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


# Global configuration instance
config = Config()
