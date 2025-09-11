"""Thermal calibration utilities."""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit
try:  # Optional dependency; provide fallbacks
    from sklearn.metrics import mean_squared_error, r2_score  # type: ignore
except Exception:
    def mean_squared_error(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        return float(np.mean((y_true - y_pred) ** 2))

    def r2_score(y_true, y_pred):
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0

from ..exceptions import ProcessingError
from ..utils import convert_temperature, timer

logger = logging.getLogger(__name__)


class ThermalCalibration:
    """Thermal calibration and radiometric correction."""

    def __init__(self, config: Dict):
        self.config = config
        self.calibration_params = {}

    @timer
    def radiance_to_temperature(
        self,
        radiance: np.ndarray,
        sensor_params: Dict,
        emissivity: float = 0.95
    ) -> np.ndarray:
        """Convert radiance values to brightness temperature."""
        try:
            # Planck's law constants
            h = 6.62607015e-34  # Planck constant (J⋅s)
            c = 299792458  # Speed of light (m/s)
            k = 1.380649e-23  # Boltzmann constant (J/K)

            # Sensor-specific parameters
            wavelength = sensor_params.get('wavelength', 10.9e-6)  # meters
            gain = sensor_params.get('gain', 1.0)
            offset = sensor_params.get('offset', 0.0)

            # Apply gain and offset corrections
            corrected_radiance = radiance * gain + offset

            # Apply emissivity correction
            corrected_radiance = corrected_radiance / emissivity

            # Convert to brightness temperature using Planck's law (Kelvin)
            c1 = 2 * h * c**2
            c2 = h * c / k

            # Avoid division by zero and negative values
            corrected_radiance = np.maximum(corrected_radiance, 1e-10)

            temperature = c2 / (wavelength * np.log((c1 / (corrected_radiance * wavelength**5)) + 1))
            # Always return Kelvin for physical correctness; callers can convert

            return temperature

        except Exception as e:
            raise ProcessingError(f"Failed to convert radiance to temperature: {e}")

    @timer
    def calibrate_with_reference(
        self,
        thermal_data: np.ndarray,
        reference_temperatures: List[Tuple[int, int, float]],
        method: str = 'linear'
    ) -> Tuple[np.ndarray, Dict]:
        """Calibrate thermal data using reference temperature measurements."""
        try:
            if not reference_temperatures:
                raise ProcessingError("No reference temperatures provided")

            # Extract reference points
            reference_pixels = []
            reference_temps = []

            for x, y, temp in reference_temperatures:
                # Convert coordinates to integers for indexing
                x_int, y_int = int(x), int(y)
                if 0 <= x_int < thermal_data.shape[1] and 0 <= y_int < thermal_data.shape[0]:
                    reference_pixels.append(thermal_data[y_int, x_int])
                    reference_temps.append(temp)

            if len(reference_pixels) < 2:
                raise ProcessingError("At least 2 valid reference points required")

            reference_pixels = np.array(reference_pixels)
            reference_temps = np.array(reference_temps)

            # Fit calibration curve
            if method == 'linear':
                calibration_func, params = self._fit_linear_calibration(reference_pixels, reference_temps)
            elif method == 'polynomial':
                calibration_func, params = self._fit_polynomial_calibration(reference_pixels, reference_temps)
            else:
                raise ProcessingError(f"Unsupported calibration method: {method}")

            # Apply calibration
            calibrated_data = calibration_func(thermal_data)

            # Calculate calibration metrics
            predicted_temps = calibration_func(reference_pixels)
            metrics = {
                'rmse': float(np.sqrt(mean_squared_error(reference_temps, predicted_temps))),
                'r2': float(r2_score(reference_temps, predicted_temps)),
                'method': method,
                'parameters': params,
                'reference_points': len(reference_temperatures),
            }

            self.calibration_params = params

            return calibrated_data, metrics

        except Exception as e:
            raise ProcessingError(f"Calibration failed: {e}")

    def _fit_linear_calibration(self, pixels: np.ndarray, temps: np.ndarray) -> Tuple[callable, Dict]:
        """Fit linear calibration curve."""
        def linear_func(x, a, b):
            return a * x + b

        popt, pcov = curve_fit(linear_func, pixels, temps)

        def calibration_func(data):
            return popt[0] * data + popt[1]

        params = {
            'slope': float(popt[0]),
            'intercept': float(popt[1]),
            'covariance': pcov.tolist(),
        }

        return calibration_func, params

    def _fit_polynomial_calibration(self, pixels: np.ndarray, temps: np.ndarray, degree: int = 2) -> Tuple[callable, Dict]:
        """Fit polynomial calibration curve."""
        coeffs = np.polyfit(pixels, temps, degree)
        poly_func = np.poly1d(coeffs)

        def calibration_func(data):
            return poly_func(data)

        params = {
            'coefficients': coeffs.tolist(),
            'degree': degree,
        }

        return calibration_func, params

    def apply_atmospheric_correction(
        self,
        thermal_data: np.ndarray,
        atmospheric_params: Dict
    ) -> np.ndarray:
        """Apply atmospheric correction to thermal data."""
        try:
            # Atmospheric transmission
            transmission = atmospheric_params.get('transmission', 0.85)

            # Upwelling radiance
            upwelling = atmospheric_params.get('upwelling', 0.0)

            # Downwelling radiance
            downwelling = atmospheric_params.get('downwelling', 0.0)

            # Surface emissivity
            emissivity = atmospheric_params.get('emissivity', 0.95)

            # Apply atmospheric correction
            corrected = (thermal_data - upwelling - (1 - emissivity) * downwelling) / (transmission * emissivity)

            return corrected

        except Exception as e:
            raise ProcessingError(f"Atmospheric correction failed: {e}")

    def detect_bad_pixels(
        self,
        thermal_data: np.ndarray,
        method: str = 'statistical',
        threshold: float = 3.0
    ) -> np.ndarray:
        """Detect bad pixels in thermal data."""
        try:
            mask = np.zeros(thermal_data.shape, dtype=bool)

            if method == 'statistical':
                # Statistical outlier detection
                mean_temp = np.nanmean(thermal_data)
                std_temp = np.nanstd(thermal_data)

                lower_bound = mean_temp - threshold * std_temp
                upper_bound = mean_temp + threshold * std_temp

                mask = (thermal_data < lower_bound) | (thermal_data > upper_bound)

            elif method == 'median_filter':
                # Median filter-based detection
                from scipy.ndimage import median_filter

                filtered = median_filter(thermal_data, size=3)
                diff = np.abs(thermal_data - filtered)
                threshold_value = threshold * np.nanstd(diff)

                mask = diff > threshold_value

            else:
                raise ProcessingError(f"Unsupported bad pixel detection method: {method}")

            # Also mark NaN values as bad pixels
            mask |= np.isnan(thermal_data)

            return mask

        except Exception as e:
            raise ProcessingError(f"Bad pixel detection failed: {e}")

    def interpolate_bad_pixels(
        self,
        thermal_data: np.ndarray,
        bad_pixel_mask: np.ndarray,
        method: str = 'bilinear'
    ) -> np.ndarray:
        """Interpolate bad pixels in thermal data."""
        try:
            from scipy.interpolate import griddata

            # Get coordinates of good and bad pixels
            y_coords, x_coords = np.mgrid[0:thermal_data.shape[0], 0:thermal_data.shape[1]]

            good_mask = ~bad_pixel_mask
            good_points = np.column_stack([x_coords[good_mask], y_coords[good_mask]])
            good_values = thermal_data[good_mask]

            bad_points = np.column_stack([x_coords[bad_pixel_mask], y_coords[bad_pixel_mask]])

            if len(good_points) == 0:
                raise ProcessingError("No good pixels available for interpolation")

            if len(bad_points) == 0:
                return thermal_data.copy()

            # Interpolate bad pixels
            interpolated_values = griddata(
                good_points,
                good_values,
                bad_points,
                method=method,
                fill_value=np.nanmean(good_values)
            )

            # Create corrected data
            corrected_data = thermal_data.copy()
            corrected_data[bad_pixel_mask] = interpolated_values

            return corrected_data

        except Exception as e:
            raise ProcessingError(f"Bad pixel interpolation failed: {e}")
