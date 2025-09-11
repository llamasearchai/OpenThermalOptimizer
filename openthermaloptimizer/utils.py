"""Utility functions for OpenThermalOptimizer."""

import hashlib
import json
import logging
import time
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel

logger = logging.getLogger(__name__)

T = TypeVar('T')


def setup_logging(config: Dict[str, Any]) -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, config.get('level', 'INFO').upper()),
        format=config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s'),
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(config.get('file', 'oto.log'))
        ] if config.get('file') else [logging.StreamHandler()]
    )


def timer(func: Callable[..., T]) -> Callable[..., T]:
    """Decorator to time function execution."""
    @wraps(func)
    def wrapper(*args, **kwargs) -> T:
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        logger.info(f"{func.__name__} executed in {end_time - start_time:.4f} seconds")
        return result
    return wrapper


def retry(max_attempts: int = 3, delay: float = 1.0, backoff: float = 2.0):
    """Decorator to retry function execution on failure."""
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            attempts = 0
            current_delay = delay

            while attempts < max_attempts:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    attempts += 1
                    if attempts == max_attempts:
                        logger.error(f"{func.__name__} failed after {max_attempts} attempts: {e}")
                        raise

                    logger.warning(f"{func.__name__} attempt {attempts} failed: {e}. Retrying in {current_delay}s...")
                    time.sleep(current_delay)
                    current_delay *= backoff

            return func(*args, **kwargs)  # This should never be reached
        return wrapper
    return decorator


def validate_temperature_unit(unit: str) -> str:
    """Validate and normalize temperature unit."""
    unit = unit.lower()
    valid_units = ['celsius', 'fahrenheit', 'kelvin', 'c', 'f', 'k']

    if unit not in valid_units:
        raise ValueError(f"Invalid temperature unit: {unit}. Valid units: {valid_units}")

    # Normalize to full names
    unit_map = {'c': 'celsius', 'f': 'fahrenheit', 'k': 'kelvin'}
    return unit_map.get(unit, unit)


def convert_temperature(value: Union[float, np.ndarray], from_unit: str, to_unit: str) -> Union[float, np.ndarray]:
    """Convert temperature between units."""
    from_unit = validate_temperature_unit(from_unit)
    to_unit = validate_temperature_unit(to_unit)

    if from_unit == to_unit:
        return value

    # Convert to Celsius first
    if from_unit == 'fahrenheit':
        celsius = (value - 32) * 5/9
    elif from_unit == 'kelvin':
        celsius = value - 273.15
    else:
        celsius = value

    # Convert from Celsius to target unit
    if to_unit == 'fahrenheit':
        return celsius * 9/5 + 32
    elif to_unit == 'kelvin':
        return celsius + 273.15
    else:
        return celsius


def calculate_hash(data: Union[str, bytes, Dict, List]) -> str:
    """Calculate SHA-256 hash of data."""
    if isinstance(data, (dict, list)):
        data = json.dumps(data, sort_keys=True)

    if isinstance(data, str):
        data = data.encode('utf-8')

    return hashlib.sha256(data).hexdigest()


def load_config_file(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load configuration from JSON or YAML file."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")

    if file_path.suffix.lower() == '.json':
        with open(file_path, 'r') as f:
            return json.load(f)
    elif file_path.suffix.lower() in ['.yaml', '.yml']:
        try:
            import yaml
            with open(file_path, 'r') as f:
                return yaml.safe_load(f)
        except ImportError:
            raise ImportError("PyYAML is required to load YAML configuration files")
    else:
        raise ValueError(f"Unsupported configuration file format: {file_path.suffix}")


def save_results(data: Union[Dict, BaseModel, pd.DataFrame], output_path: Union[str, Path], format: str = 'json') -> None:
    """Save results to file in specified format."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if isinstance(data, BaseModel):
        data = data.model_dump()

    if format.lower() == 'json':
        if isinstance(data, pd.DataFrame):
            data.to_json(output_path, orient='records', indent=2)
        else:
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2, default=str)
    elif format.lower() == 'csv':
        if isinstance(data, pd.DataFrame):
            data.to_csv(output_path, index=False)
        else:
            pd.DataFrame([data] if isinstance(data, dict) else data).to_csv(output_path, index=False)
    elif format.lower() == 'parquet':
        if isinstance(data, pd.DataFrame):
            data.to_parquet(output_path, index=False)
        else:
            pd.DataFrame([data] if isinstance(data, dict) else data).to_parquet(output_path, index=False)
    else:
        raise ValueError(f"Unsupported output format: {format}")


def create_grid(bounds: Dict[str, float], resolution: float) -> np.ndarray:
    """Create spatial grid for thermal mapping."""
    x_min, x_max = bounds['x_min'], bounds['x_max']
    y_min, y_max = bounds['y_min'], bounds['y_max']

    x_coords = np.arange(x_min, x_max + resolution, resolution)
    y_coords = np.arange(y_min, y_max + resolution, resolution)

    xx, yy = np.meshgrid(x_coords, y_coords)
    return np.column_stack([xx.ravel(), yy.ravel()])


def interpolate_thermal_data(points: np.ndarray, values: np.ndarray, grid: np.ndarray, method: str = 'linear') -> np.ndarray:
    """Interpolate thermal data onto regular grid."""
    from scipy.interpolate import griddata

    interpolated = griddata(points, values, grid, method=method, fill_value=np.nan)
    return interpolated


def calculate_thermal_metrics(temperature_data: np.ndarray) -> Dict[str, float]:
    """Calculate thermal metrics from temperature data."""
    valid_data = temperature_data[~np.isnan(temperature_data)]

    if len(valid_data) == 0:
        return {
            'mean_temperature': np.nan,
            'max_temperature': np.nan,
            'min_temperature': np.nan,
            'std_temperature': np.nan,
            'thermal_range': np.nan,
            'hot_spot_count': 0,
        }

    mean_temp = np.mean(valid_data)
    std_temp = np.std(valid_data)
    hot_spot_threshold = mean_temp + 2 * std_temp

    return {
        'mean_temperature': float(mean_temp),
        'max_temperature': float(np.max(valid_data)),
        'min_temperature': float(np.min(valid_data)),
        'std_temperature': float(std_temp),
        'thermal_range': float(np.max(valid_data) - np.min(valid_data)),
        'hot_spot_count': int(np.sum(valid_data > hot_spot_threshold)),
    }


def validate_bounds(bounds: Dict[str, float]) -> None:
    """Validate spatial bounds."""
    required_keys = ['x_min', 'x_max', 'y_min', 'y_max']

    for key in required_keys:
        if key not in bounds:
            raise ValueError(f"Missing required bound: {key}")

    if bounds['x_min'] >= bounds['x_max']:
        raise ValueError("x_min must be less than x_max")

    if bounds['y_min'] >= bounds['y_max']:
        raise ValueError("y_min must be less than y_max")


def chunk_array(array: np.ndarray, chunk_size: int) -> List[np.ndarray]:
    """Split array into chunks for batch processing."""
    return [array[i:i + chunk_size] for i in range(0, len(array), chunk_size)]


class ProgressTracker:
    """Simple progress tracker for long-running operations."""

    def __init__(self, total: int, description: str = "Processing"):
        self.total = total
        self.current = 0
        self.description = description
        self.start_time = time.time()

    def update(self, increment: int = 1) -> None:
        """Update progress."""
        self.current += increment
        if self.current % max(1, self.total // 20) == 0 or self.current == self.total:
            self._print_progress()

    def _print_progress(self) -> None:
        """Print current progress."""
        percent = (self.current / self.total) * 100
        elapsed = time.time() - self.start_time
        rate = self.current / elapsed if elapsed > 0 else 0

        logger.info(f"{self.description}: {self.current}/{self.total} ({percent:.1f}%) - {rate:.1f} items/sec")

    def finish(self) -> None:
        """Mark as finished."""
        self.current = self.total
        elapsed = time.time() - self.start_time
        logger.info(f"{self.description} completed in {elapsed:.2f} seconds")
