"""Tests for thermal calibration."""

import numpy as np
import pytest

from openthermaloptimizer.processing.calibration import ThermalCalibration


class TestThermalCalibration:
    """Test thermal calibration functionality."""

    def test_calibration_initialization(self, config):
        """Test calibration initialization."""
        calibration = ThermalCalibration(config.processing.model_dump())

        assert calibration.config is not None
        assert calibration.calibration_params == {}

    def test_radiance_to_temperature_conversion(self, config):
        """Test radiance to temperature conversion."""
        calibration = ThermalCalibration(config.processing.model_dump())

        # Create mock radiance data
        radiance = np.array([1000.0, 2000.0, 3000.0])

        # Mock sensor parameters
        sensor_params = {
            'wavelength': 10.9e-6,  # 10.9 μm
            'gain': 1.0,
            'offset': 0.0
        }

        temperature = calibration.radiance_to_temperature(radiance, sensor_params)

        assert temperature.shape == radiance.shape
        assert np.all(np.isfinite(temperature))  # Should be finite
        assert np.all(temperature > 0)  # Should be positive (Kelvin)

    def test_calibrate_with_reference(self, config, sample_thermal_data, sample_reference_points):
        """Test calibration with reference points."""
        calibration = ThermalCalibration(config.processing.model_dump())

        calibrated_data, metrics = calibration.calibrate_with_reference(
            sample_thermal_data,
            sample_reference_points,
            method='linear'
        )

        assert calibrated_data.shape == sample_thermal_data.shape
        assert 'rmse' in metrics
        assert 'r2' in metrics
        assert 'method' in metrics
        assert metrics['method'] == 'linear'

        # Check that calibration parameters were stored
        assert calibration.calibration_params is not None
        assert 'slope' in calibration.calibration_params
        assert 'intercept' in calibration.calibration_params

    def test_bad_pixel_detection(self, config, sample_thermal_data):
        """Test bad pixel detection."""
        calibration = ThermalCalibration(config.processing.model_dump())

        # Add some bad pixels (NaN values)
        test_data = sample_thermal_data.copy()
        test_data[10, 10] = np.nan
        test_data[20:25, 20:25] = np.nan

        bad_pixel_mask = calibration.detect_bad_pixels(test_data)

        assert bad_pixel_mask.shape == test_data.shape
        assert bad_pixel_mask.dtype == bool

        # Should detect the NaN pixels we added
        assert bad_pixel_mask[10, 10] == True
        assert np.sum(bad_pixel_mask[20:25, 20:25]) > 0

    def test_atmospheric_correction(self, config, sample_thermal_data):
        """Test atmospheric correction."""
        calibration = ThermalCalibration(config.processing.model_dump())

        atmospheric_params = {
            'transmission': 0.85,
            'upwelling': 0.0,
            'downwelling': 0.0,
            'emissivity': 0.95
        }

        corrected_data = calibration.apply_atmospheric_correction(
            sample_thermal_data,
            atmospheric_params
        )

        assert corrected_data.shape == sample_thermal_data.shape
        assert np.all(np.isfinite(corrected_data))

    def test_temperature_unit_conversion(self):
        """Test temperature unit validation and conversion."""
        from openthermaloptimizer.utils import validate_temperature_unit, convert_temperature

        # Test unit validation
        assert validate_temperature_unit('celsius') == 'celsius'
        assert validate_temperature_unit('F') == 'fahrenheit'
        assert validate_temperature_unit('K') == 'kelvin'

        with pytest.raises(ValueError):
            validate_temperature_unit('invalid_unit')

        # Test temperature conversion
        celsius_temp = 25.0
        fahrenheit = convert_temperature(celsius_temp, 'celsius', 'fahrenheit')
        kelvin = convert_temperature(celsius_temp, 'celsius', 'kelvin')

        assert abs(fahrenheit - 77.0) < 0.1  # 25°C = 77°F
        assert abs(kelvin - 298.15) < 0.1   # 25°C = 298.15K
