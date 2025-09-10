"""Test configuration and fixtures."""

import pytest
import numpy as np
from pathlib import Path

from openthermaloptimizer.config import Config


@pytest.fixture
def config():
    """Provide test configuration."""
    return Config()


@pytest.fixture
def sample_thermal_data():
    """Provide sample thermal data for testing."""
    # Create synthetic thermal data
    np.random.seed(42)  # For reproducible tests
    height, width = 100, 100
    thermal_data = np.random.uniform(20, 80, (height, width)).astype(np.float32)

    # Add some structure (hotspots)
    thermal_data[20:30, 20:30] = np.random.uniform(70, 90, (10, 10))
    thermal_data[60:70, 60:70] = np.random.uniform(75, 95, (10, 10))

    return thermal_data


@pytest.fixture
def temp_dir(tmp_path):
    """Provide temporary directory for tests."""
    return tmp_path


@pytest.fixture
def mock_openai_config():
    """Mock OpenAI configuration for testing."""
    return {
        'api_key': 'test-key',
        'model': 'gpt-4',
        'temperature': 0.1,
        'max_tokens': 1000
    }


@pytest.fixture
def sample_reference_points():
    """Sample reference temperature points for calibration testing."""
    return [
        (25, 25, 75.0),
        (75, 75, 85.0),
        (50, 50, 60.0)
    ]
