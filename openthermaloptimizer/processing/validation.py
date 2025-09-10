"""Temperature validation utilities."""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from ..exceptions import ValidationError

logger = logging.getLogger(__name__)


class TemperatureValidator:
    """Temperature data validation and quality assessment."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def validate_against_reference(
        self,
        thermal_data: np.ndarray,
        reference_data: pd.DataFrame,
        tolerance: float = 5.0
    ) -> Dict[str, Any]:
        """Validate thermal data against reference measurements."""
        try:
            validation_results = {
                'validation_type': 'reference_comparison',
                'total_reference_points': len(reference_data),
                'valid_points': 0,
                'accuracy': 0.0,
                'precision': 0.0,
                'rmse': 0.0,
                'mae': 0.0,
                'r2': 0.0,
                'outliers': 0,
                'issues': []
            }

            measured_temps = []
            reference_temps = []

            for _, row in reference_data.iterrows():
                x, y = int(row['x']), int(row['y'])

                if (0 <= x < thermal_data.shape[1] and
                    0 <= y < thermal_data.shape[0] and
                    not np.isnan(thermal_data[y, x])):

                    measured_temps.append(thermal_data[y, x])
                    reference_temps.append(row['temperature'])
                    validation_results['valid_points'] += 1

            if len(measured_temps) == 0:
                validation_results['issues'].append('No valid reference points found')
                return validation_results

            measured_temps = np.array(measured_temps)
            reference_temps = np.array(reference_temps)

            # Calculate metrics
            validation_results['rmse'] = float(np.sqrt(mean_squared_error(reference_temps, measured_temps)))
            validation_results['mae'] = float(mean_absolute_error(reference_temps, measured_temps))
            validation_results['r2'] = float(r2_score(reference_temps, measured_temps))

            # Calculate accuracy (percentage within tolerance)
            errors = np.abs(measured_temps - reference_temps)
            within_tolerance = np.sum(errors <= tolerance)
            validation_results['accuracy'] = float(within_tolerance / len(errors) * 100)

            # Detect outliers
            mean_error = np.mean(errors)
            std_error = np.std(errors)
            outlier_threshold = mean_error + 3 * std_error
            validation_results['outliers'] = int(np.sum(errors > outlier_threshold))

            # Calculate precision (1 / std of errors)
            if std_error > 0:
                validation_results['precision'] = float(1.0 / std_error)

            # Add validation summary
            if validation_results['accuracy'] > 90:
                validation_results['summary'] = 'Excellent validation results'
            elif validation_results['accuracy'] > 75:
                validation_results['summary'] = 'Good validation results'
            else:
                validation_results['summary'] = 'Poor validation results'
                validation_results['issues'].append('Low accuracy - calibration may be needed')

            return validation_results

        except Exception as e:
            raise ValidationError(f"Reference validation failed: {e}")

    def validate_internal_consistency(self, thermal_data: np.ndarray) -> Dict[str, Any]:
        """Validate internal consistency of thermal data."""
        try:
            validation_results = {
                'validation_type': 'internal_consistency',
                'data_shape': thermal_data.shape,
                'total_pixels': thermal_data.size,
                'valid_pixels': 0,
                'nan_pixels': 0,
                'infinite_pixels': 0,
                'outliers': 0,
                'spatial_consistency': 0.0,
                'temporal_consistency': 0.0,
                'issues': []
            }

            # Check for NaN and infinite values
            nan_mask = np.isnan(thermal_data)
            inf_mask = np.isinf(thermal_data)

            validation_results['nan_pixels'] = int(np.sum(nan_mask))
            validation_results['infinite_pixels'] = int(np.sum(inf_mask))
            validation_results['valid_pixels'] = int(np.sum(~nan_mask & ~inf_mask))

            # Calculate data quality percentage
            if validation_results['total_pixels'] > 0:
                quality_percentage = (validation_results['valid_pixels'] /
                                    validation_results['total_pixels'] * 100)
                validation_results['data_quality'] = float(quality_percentage)

            # Detect statistical outliers
            if validation_results['valid_pixels'] > 0:
                valid_data = thermal_data[~nan_mask & ~inf_mask]
                mean_temp = np.mean(valid_data)
                std_temp = np.std(valid_data)

                outlier_threshold = mean_temp + 3 * std_temp
                validation_results['outliers'] = int(np.sum(valid_data > outlier_threshold))

            # Check spatial consistency (gradient analysis)
            if thermal_data.shape[0] > 1 and thermal_data.shape[1] > 1:
                grad_y, grad_x = np.gradient(thermal_data)
                gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
                mean_gradient = np.nanmean(gradient_magnitude)
                validation_results['spatial_consistency'] = float(mean_gradient)

            # Identify potential issues
            if validation_results['nan_pixels'] > validation_results['total_pixels'] * 0.1:
                validation_results['issues'].append('High percentage of missing data')

            if validation_results['outliers'] > validation_results['valid_pixels'] * 0.05:
                validation_results['issues'].append('High number of statistical outliers')

            if validation_results['data_quality'] < 90:
                validation_results['issues'].append('Low data quality - processing may be unreliable')

            return validation_results

        except Exception as e:
            raise ValidationError(f"Internal validation failed: {e}")

    def validate_calibration_quality(
        self,
        original_data: np.ndarray,
        calibrated_data: np.ndarray,
        calibration_params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate calibration quality."""
        try:
            validation_results = {
                'validation_type': 'calibration_quality',
                'calibration_method': calibration_params.get('method', 'unknown'),
                'improvement_metrics': {},
                'issues': []
            }

            # Compare basic statistics
            orig_mean = np.nanmean(original_data)
            calib_mean = np.nanmean(calibrated_data)

            orig_std = np.nanstd(original_data)
            calib_std = np.nanstd(calibrated_data)

            validation_results['improvement_metrics'] = {
                'mean_difference': float(calib_mean - orig_mean),
                'std_difference': float(calib_std - orig_std),
                'data_range_expansion': float(np.nanmax(calibrated_data) - np.nanmin(calibrated_data) -
                                           (np.nanmax(original_data) - np.nanmin(original_data)))
            }

            # Check for calibration issues
            if abs(calib_mean - orig_mean) > orig_std:
                validation_results['issues'].append('Large mean shift - calibration may be incorrect')

            if calib_std < orig_std * 0.1:
                validation_results['issues'].append('Calibration may have reduced data variability excessively')

            return validation_results

        except Exception as e:
            raise ValidationError(f"Calibration validation failed: {e}")

    def generate_validation_report(
        self,
        validation_results: Dict[str, Any],
        output_path: Optional[str] = None
    ) -> str:
        """Generate a validation report."""
        try:
            report_lines = [
                "# Thermal Data Validation Report",
                f"Generated: {pd.Timestamp.now().isoformat()}",
                "",
                f"Validation Type: {validation_results.get('validation_type', 'Unknown')}",
                "",
                "## Summary",
            ]

            if 'summary' in validation_results:
                report_lines.append(f"Overall Assessment: {validation_results['summary']}")

            if 'accuracy' in validation_results:
                report_lines.append(f"Accuracy: {validation_results['accuracy']:.1f}%")

            if 'data_quality' in validation_results:
                report_lines.append(f"Data Quality: {validation_results['data_quality']:.1f}%")

            report_lines.append("")
            report_lines.append("## Detailed Metrics")

            for key, value in validation_results.items():
                if key not in ['validation_type', 'summary', 'issues']:
                    if isinstance(value, float):
                        report_lines.append(f"{key}: {value:.3f}")
                    else:
                        report_lines.append(f"{key}: {value}")

            if validation_results.get('issues'):
                report_lines.append("")
                report_lines.append("## Issues Identified")
                for issue in validation_results['issues']:
                    report_lines.append(f"- {issue}")

            report = "\n".join(report_lines)

            if output_path:
                with open(output_path, 'w') as f:
                    f.write(report)

            return report

        except Exception as e:
            raise ValidationError(f"Report generation failed: {e}")
