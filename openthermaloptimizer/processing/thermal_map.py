"""Thermal mapping and plume detection.

Includes graceful fallbacks when optional dependencies (skimage, opencv) are
not available, using scipy/numpy equivalents sufficient for unit tests.
"""

import logging
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial.distance import cdist
try:  # pragma: no cover - optional
    from sklearn.cluster import DBSCAN  # type: ignore
except Exception:  # pragma: no cover - fallback when sklearn missing
    DBSCAN = None  # type: ignore

# Optional: OpenCV (not used directly in tests). Avoid hard failure if missing.
try:  # pragma: no cover - optional
    import cv2  # noqa: F401
except Exception:  # pragma: no cover - optional
    cv2 = None  # type: ignore

# Optional: scikit-image. Provide minimal fallbacks if not installed.
try:  # pragma: no cover - optional
    from skimage import measure, morphology, segmentation
except Exception:  # pragma: no cover - fallback implementations
    # Fallback: morphology operations via scipy.ndimage
    def _disk(radius: int) -> np.ndarray:
        y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
        mask = x * x + y * y <= radius * radius
        return mask.astype(bool)

    def _opening(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        return ndimage.binary_opening(image, structure=kernel)

    def _closing(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        return ndimage.binary_closing(image, structure=kernel)

    def _local_maxima(image: np.ndarray) -> np.ndarray:
        # Simple local maxima approximation
        max_filt = ndimage.maximum_filter(image, size=3)
        return (image == max_filt) & np.isfinite(image)

    morphology = SimpleNamespace(
        disk=_disk,
        opening=_opening,
        closing=_closing,
        local_maxima=_local_maxima,
    )

    # Fallback: measure functions using scipy.ndimage and simple computations
    def _label(image: np.ndarray) -> np.ndarray:
        labeled, _ = ndimage.label(image)
        return labeled

    def _regionprops(labels: np.ndarray, intensity_image: Optional[np.ndarray] = None):
        regions = []
        for lbl in np.unique(labels):
            if lbl == 0:
                continue
            mask = labels == lbl
            coords = np.where(mask)
            if coords[0].size == 0:
                continue
            intens = intensity_image if intensity_image is not None else mask.astype(float)
            intens_vals = intens[mask]
            region = SimpleNamespace(
                area=int(mask.sum()),
                centroid=(float(np.mean(coords[0])), float(np.mean(coords[1]))),
                max_intensity=float(np.max(intens_vals)),
                mean_intensity=float(np.mean(intens_vals)),
                bbox=(
                    int(np.min(coords[0])),
                    int(np.min(coords[1])),
                    int(np.max(coords[0])),
                    int(np.max(coords[1])),
                ),
                eccentricity=0.0,
            )
            regions.append(region)
        return regions

    def _find_contours(image: np.ndarray, level: float):
        # Simple threshold boundary approximation
        mask = image >= level
        if not np.any(mask):
            return []
        eroded = ndimage.binary_erosion(mask)
        boundary = mask & ~eroded
        if not np.any(boundary):
            return []
        y, x = np.where(boundary)
        return [np.array([[y.min(), x.min()], [y.min(), x.max()], [y.max(), x.max()], [y.max(), x.min()]])]

    measure = SimpleNamespace(
        label=_label,
        regionprops=_regionprops,
        find_contours=_find_contours,
    )

    # Fallback: very simple watershed segmentation using distance transform markers
    def _watershed(neg_image: np.ndarray, markers: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
        # Labels are just connected components of markers dilated within mask
        if mask is None:
            mask = np.ones_like(markers, dtype=bool)
        labeled, _ = ndimage.label(markers > 0)
        return labeled * mask.astype(int)

    segmentation = SimpleNamespace(watershed=_watershed)

from ..exceptions import ProcessingError
from ..utils import calculate_thermal_metrics, timer

logger = logging.getLogger(__name__)


class ThermalMapper:
    """Thermal mapping and hotspot detection."""

    def __init__(self, config: Dict):
        self.config = config

    @timer
    def create_thermal_map(
        self,
        thermal_data: np.ndarray,
        coordinates: Optional[np.ndarray] = None,
        resolution: float = 1.0
    ) -> Dict:
        """Create thermal map from temperature data."""
        try:
            # Calculate thermal metrics
            metrics = calculate_thermal_metrics(thermal_data)

            # Detect hotspots
            hotspots = self.detect_hotspots(thermal_data)

            # Detect thermal plumes
            plumes = self.detect_thermal_plumes(thermal_data)

            # Create temperature contours
            contours = self.create_temperature_contours(thermal_data)

            thermal_map = {
                'temperature_data': thermal_data,
                'coordinates': coordinates,
                'resolution': resolution,
                'metrics': metrics,
                'hotspots': hotspots,
                'plumes': plumes,
                'contours': contours,
                'timestamp': None,  # To be set by caller
            }

            return thermal_map

        except Exception as e:
            raise ProcessingError(f"Failed to create thermal map: {e}")

    @timer
    def detect_hotspots(
        self,
        thermal_data: np.ndarray,
        method: str = 'statistical',
        threshold_factor: float = 2.0
    ) -> List[Dict]:
        """Detect thermal hotspots."""
        try:
            hotspots = []

            if method == 'statistical':
                hotspots = self._detect_statistical_hotspots(thermal_data, threshold_factor)
            elif method == 'clustering':
                hotspots = self._detect_clustering_hotspots(thermal_data)
            elif method == 'morphological':
                hotspots = self._detect_morphological_hotspots(thermal_data, threshold_factor)
            else:
                raise ProcessingError(f"Unsupported hotspot detection method: {method}")

            return hotspots

        except Exception as e:
            raise ProcessingError(f"Hotspot detection failed: {e}")

    def _detect_statistical_hotspots(self, thermal_data: np.ndarray, threshold_factor: float) -> List[Dict]:
        """Detect hotspots using statistical thresholding."""
        valid_data = thermal_data[~np.isnan(thermal_data)]
        mean_temp = np.mean(valid_data)
        std_temp = np.std(valid_data)

        threshold = mean_temp + threshold_factor * std_temp
        hotspot_mask = thermal_data > threshold

        # Label connected components
        labeled_mask, num_features = ndimage.label(hotspot_mask)

        hotspots = []
        for i in range(1, num_features + 1):
            component_mask = labeled_mask == i

            # Calculate hotspot properties
            coords = np.where(component_mask)
            temperatures = thermal_data[component_mask]

            centroid_y = float(np.mean(coords[0]))
            centroid_x = float(np.mean(coords[1]))

            hotspot = {
                'id': f'hotspot_{i}',
                'centroid': (centroid_x, centroid_y),
                'area': int(np.sum(component_mask)),
                'max_temperature': float(np.max(temperatures)),
                'mean_temperature': float(np.mean(temperatures)),
                'intensity': float(np.max(temperatures) - mean_temp),
                'mask': component_mask,
            }

            hotspots.append(hotspot)

        return hotspots

    def _detect_clustering_hotspots(self, thermal_data: np.ndarray) -> List[Dict]:
        """Detect hotspots using clustering."""
        # Get high-temperature pixels
        valid_mask = ~np.isnan(thermal_data)
        percentile_90 = np.percentile(thermal_data[valid_mask], 90)
        high_temp_mask = (thermal_data > percentile_90) & valid_mask

        if not np.any(high_temp_mask):
            return []

        # Get coordinates of high-temperature pixels
        coords = np.column_stack(np.where(high_temp_mask))
        temperatures = thermal_data[high_temp_mask]

        hotspots = []
        if DBSCAN is not None:
            clustering = DBSCAN(eps=3, min_samples=5).fit(coords)
            labels = clustering.labels_
        else:
            # Fallback: connected components on high-temp mask
            labeled, _ = ndimage.label(high_temp_mask)
            labels = labeled[high_temp_mask]

        for cluster_id in set(labels.tolist() if hasattr(labels, 'tolist') else labels):
            if cluster_id == -1 or cluster_id == 0:  # Noise or background
                continue

            if DBSCAN is not None:
                cluster_mask = labels == cluster_id
                cluster_coords = coords[cluster_mask]
                cluster_temps = temperatures[cluster_mask]
            else:
                cluster_coords = coords[labels == cluster_id]
                cluster_temps = temperatures[labels == cluster_id]

            if len(cluster_coords) == 0:
                continue

            centroid = np.mean(cluster_coords, axis=0)

            hotspot = {
                'id': f'cluster_hotspot_{int(cluster_id)}',
                'centroid': (float(centroid[1]), float(centroid[0])),
                'area': int(len(cluster_coords)),
                'max_temperature': float(np.max(cluster_temps)),
                'mean_temperature': float(np.mean(cluster_temps)),
                'intensity': float(np.max(cluster_temps) - np.mean(thermal_data[valid_mask])),
                'coordinates': cluster_coords.tolist(),
            }

            hotspots.append(hotspot)

        return hotspots

    def _detect_morphological_hotspots(self, thermal_data: np.ndarray, threshold_factor: float) -> List[Dict]:
        """Detect hotspots using morphological operations."""
        valid_data = thermal_data[~np.isnan(thermal_data)]
        threshold = np.percentile(valid_data, 95)

        # Create binary mask
        binary_mask = thermal_data > threshold

        # Apply morphological operations
        kernel = morphology.disk(2)
        cleaned_mask = morphology.opening(binary_mask, kernel)
        cleaned_mask = morphology.closing(cleaned_mask, kernel)

        # Label connected components
        try:
            labeled_mask = measure.label(cleaned_mask)
        except AttributeError:
            # For newer versions of scikit-image
            from scipy import ndimage
            labeled_mask, _ = ndimage.label(cleaned_mask)

        try:
            regions = measure.regionprops(labeled_mask, intensity_image=thermal_data)
        except AttributeError:
            # Fallback for region properties
            regions = []
            unique_labels = np.unique(labeled_mask)
            for label in unique_labels:
                if label == 0:  # Background
                    continue
                mask = labeled_mask == label
                coords = np.where(mask)
                regions.append(type('Region', (), {
                    'area': np.sum(mask),
                    'centroid': (np.mean(coords[0]), np.mean(coords[1])),
                    'max_intensity': np.max(thermal_data[mask]),
                    'mean_intensity': np.mean(thermal_data[mask]),
                    'bbox': (np.min(coords[0]), np.min(coords[1]), np.max(coords[0]), np.max(coords[1])),
                    'eccentricity': 0.5  # Default eccentricity
                }))()

        hotspots = []
        for i, region in enumerate(regions):
            if region.area < 5:  # Filter small regions
                continue

            hotspot = {
                'id': f'morph_hotspot_{i}',
                'centroid': (float(region.centroid[1]), float(region.centroid[0])),
                'area': int(region.area),
                'max_temperature': float(region.max_intensity),
                'mean_temperature': float(region.mean_intensity),
                'intensity': float(region.max_intensity - np.mean(valid_data)),
                'bbox': region.bbox,
                'eccentricity': float(region.eccentricity),
            }

            hotspots.append(hotspot)

        return hotspots

    @timer
    def detect_thermal_plumes(
        self,
        thermal_data: np.ndarray,
        wind_direction: Optional[float] = None,
        wind_speed: Optional[float] = None
    ) -> List[Dict]:
        """Detect thermal plumes in the data."""
        try:
            plumes = []

            # Detect temperature gradients
            grad_y, grad_x = np.gradient(thermal_data)
            gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)

            # Find high gradient regions (potential plume boundaries)
            gradient_threshold = np.percentile(gradient_magnitude[~np.isnan(gradient_magnitude)], 85)
            high_gradient_mask = gradient_magnitude > gradient_threshold

            # Use watershed segmentation to identify plumes
            markers = self._create_plume_markers(thermal_data, high_gradient_mask)
            plume_labels = segmentation.watershed(-thermal_data, markers, mask=~np.isnan(thermal_data))

            # Analyze each plume
            for plume_id in np.unique(plume_labels):
                if plume_id == 0:  # Background
                    continue

                plume_mask = plume_labels == plume_id
                plume_temps = thermal_data[plume_mask]

                if len(plume_temps) < 10:  # Filter small plumes
                    continue

                # Calculate plume properties
                coords = np.where(plume_mask)
                centroid_y = float(np.mean(coords[0]))
                centroid_x = float(np.mean(coords[1]))

                # Estimate plume direction and extent
                direction, extent = self._analyze_plume_shape(plume_mask, wind_direction)

                plume = {
                    'id': f'plume_{plume_id}',
                    'centroid': (centroid_x, centroid_y),
                    'area': int(np.sum(plume_mask)),
                    'max_temperature': float(np.max(plume_temps)),
                    'mean_temperature': float(np.mean(plume_temps)),
                    'temperature_range': float(np.max(plume_temps) - np.min(plume_temps)),
                    'direction': direction,
                    'extent': extent,
                    'wind_aligned': self._check_wind_alignment(direction, wind_direction) if wind_direction else None,
                    'mask': plume_mask,
                }

                plumes.append(plume)

            return plumes

        except Exception as e:
            raise ProcessingError(f"Thermal plume detection failed: {e}")

    def _create_plume_markers(self, thermal_data: np.ndarray, gradient_mask: np.ndarray) -> np.ndarray:
        """Create markers for watershed segmentation."""
        # Use local maxima as markers (support fallback when skimage is unavailable)
        try:  # pragma: no cover - optional
            from skimage.feature import peak_local_maxima  # type: ignore
        except Exception:
            # Fallback to morphology.local_maxima provided above
            def peak_local_maxima(img, **kwargs):  # type: ignore
                return morphology.local_maxima(img)

        # Find local temperature maxima
        local_maxima_coords = peak_local_maxima(thermal_data, min_distance=10, threshold_abs=2.0)

        # Convert to coordinate format expected by watershed
        if hasattr(local_maxima_coords, 'astype'):
            # Newer scikit-image returns boolean array
            local_maxima = np.where(local_maxima_coords)
            local_maxima = np.column_stack(local_maxima)
        else:
            # Older scikit-image returns coordinates directly
            local_maxima = local_maxima_coords

        markers = np.zeros(thermal_data.shape, dtype=int)
        for i, (y, x) in enumerate(local_maxima):
            markers[y, x] = i + 1

        return markers

    def _analyze_plume_shape(self, plume_mask: np.ndarray, wind_direction: Optional[float]) -> Tuple[Optional[float], Dict]:
        """Analyze plume shape and direction."""
        coords = np.column_stack(np.where(plume_mask))

        if len(coords) < 3:
            return None, {}

        # Principal component analysis for plume direction
        centered_coords = coords - np.mean(coords, axis=0)
        cov_matrix = np.cov(centered_coords.T)
        eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)

        # Principal direction (direction of maximum variance)
        principal_direction = np.arctan2(eigenvecs[0, -1], eigenvecs[1, -1]) * 180 / np.pi

        # Extent along principal axes
        extent = {
            'length': float(2 * np.sqrt(eigenvals[-1])),
            'width': float(2 * np.sqrt(eigenvals[0])),
            'aspect_ratio': float(np.sqrt(eigenvals[-1]) / np.sqrt(eigenvals[0])),
        }

        return principal_direction, extent

    def _check_wind_alignment(self, plume_direction: Optional[float], wind_direction: Optional[float]) -> Optional[bool]:
        """Check if plume is aligned with wind direction."""
        if plume_direction is None or wind_direction is None:
            return None

        # Calculate angular difference
        angle_diff = abs(plume_direction - wind_direction)
        angle_diff = min(angle_diff, 360 - angle_diff)  # Handle wraparound

        # Consider aligned if within 30 degrees
        return angle_diff < 30

    @timer
    def create_temperature_contours(
        self,
        thermal_data: np.ndarray,
        num_levels: int = 10,
        smooth: bool = True
    ) -> List[Dict]:
        """Create temperature contour lines."""
        try:
            valid_data = thermal_data[~np.isnan(thermal_data)]
            if len(valid_data) == 0:
                return []

            # Smooth data if requested
            if smooth:
                from scipy.ndimage import gaussian_filter
                smoothed_data = gaussian_filter(thermal_data, sigma=1.0)
                # Preserve NaN values
                smoothed_data[np.isnan(thermal_data)] = np.nan
            else:
                smoothed_data = thermal_data

            # Create contour levels
            min_temp = np.nanmin(smoothed_data)
            max_temp = np.nanmax(smoothed_data)
            levels = np.linspace(min_temp, max_temp, num_levels)

            contours = []
            for level in levels:
                # Find contours at this level
                try:
                    contour_lines = measure.find_contours(smoothed_data, level)
                except AttributeError:
                    # Fallback for contour finding
                    from scipy import ndimage
                    # Simple contour approximation using thresholding
                    level_mask = smoothed_data >= level
                    contour_lines = []
                    if np.any(level_mask):
                        # Get boundary pixels
                        eroded = ndimage.binary_erosion(level_mask)
                        boundary = level_mask & ~eroded
                        if np.any(boundary):
                            boundary_coords = np.where(boundary)
                            # Create a simple rectangular contour approximation
                            min_y, max_y = np.min(boundary_coords[0]), np.max(boundary_coords[0])
                            min_x, max_x = np.min(boundary_coords[1]), np.max(boundary_coords[1])
                            contour_lines = [np.array([[min_y, min_x], [min_y, max_x], [max_y, max_x], [max_y, min_x]])]

                for i, contour in enumerate(contour_lines):
                    if len(contour) < 3:  # Skip very small contours
                        continue

                    contour_dict = {
                        'level': float(level),
                        'coordinates': contour.tolist(),
                        'length': float(self._calculate_contour_length(contour)),
                        'area': float(self._calculate_contour_area(contour)),
                    }

                    contours.append(contour_dict)

            return contours

        except Exception as e:
            raise ProcessingError(f"Contour creation failed: {e}")

    def _calculate_contour_length(self, contour: np.ndarray) -> float:
        """Calculate the length of a contour line."""
        if len(contour) < 2:
            return 0.0

        diffs = np.diff(contour, axis=0)
        lengths = np.sqrt(np.sum(diffs**2, axis=1))
        return np.sum(lengths)

    def _calculate_contour_area(self, contour: np.ndarray) -> float:
        """Calculate the area enclosed by a contour."""
        if len(contour) < 3:
            return 0.0

        # Use shoelace formula
        x = contour[:, 1]
        y = contour[:, 0]

        return 0.5 * abs(sum(x[i] * y[i + 1] - x[i + 1] * y[i] for i in range(-1, len(x) - 1)))

    def merge_thermal_maps(
        self,
        thermal_maps: List[Dict],
        method: str = 'weighted_average'
    ) -> Dict:
        """Merge multiple thermal maps."""
        try:
            if not thermal_maps:
                raise ProcessingError("No thermal maps to merge")

            if len(thermal_maps) == 1:
                return thermal_maps[0]

            if method == 'weighted_average':
                return self._merge_weighted_average(thermal_maps)
            elif method == 'maximum':
                return self._merge_maximum(thermal_maps)
            elif method == 'minimum':
                return self._merge_minimum(thermal_maps)
            else:
                raise ProcessingError(f"Unsupported merge method: {method}")

        except Exception as e:
            raise ProcessingError(f"Thermal map merging failed: {e}")

    def _merge_weighted_average(self, thermal_maps: List[Dict]) -> Dict:
        """Merge thermal maps using weighted average."""
        # For simplicity, use equal weights
        weights = np.ones(len(thermal_maps)) / len(thermal_maps)

        # Get the shape from the first map
        reference_shape = thermal_maps[0]['temperature_data'].shape

        # Initialize merged data
        merged_data = np.zeros(reference_shape)
        weight_sum = np.zeros(reference_shape)

        for thermal_map, weight in zip(thermal_maps, weights):
            data = thermal_map['temperature_data']
            valid_mask = ~np.isnan(data)

            merged_data[valid_mask] += data[valid_mask] * weight
            weight_sum[valid_mask] += weight

        # Avoid division by zero
        weight_sum[weight_sum == 0] = 1
        merged_data = merged_data / weight_sum

        # Set invalid pixels to NaN
        merged_data[weight_sum == 0] = np.nan

        # Create merged thermal map
        merged_map = {
            'temperature_data': merged_data,
            'coordinates': thermal_maps[0].get('coordinates'),
            'resolution': thermal_maps[0].get('resolution', 1.0),
            'metrics': calculate_thermal_metrics(merged_data),
            'hotspots': [],  # Will be recalculated
            'plumes': [],   # Will be recalculated
            'contours': [],  # Will be recalculated
            'timestamp': None,
            'source_maps': len(thermal_maps),
        }

        # Recalculate features
        merged_map['hotspots'] = self.detect_hotspots(merged_data)
        merged_map['plumes'] = self.detect_thermal_plumes(merged_data)
        merged_map['contours'] = self.create_temperature_contours(merged_data)

        return merged_map

    def _merge_maximum(self, thermal_maps: List[Dict]) -> Dict:
        """Merge thermal maps using maximum temperature."""
        reference_shape = thermal_maps[0]['temperature_data'].shape
        merged_data = np.full(reference_shape, np.nan)

        for thermal_map in thermal_maps:
            data = thermal_map['temperature_data']
            valid_mask = ~np.isnan(data)

            # Take maximum where both are valid
            both_valid = valid_mask & ~np.isnan(merged_data)
            merged_data[both_valid] = np.maximum(merged_data[both_valid], data[both_valid])

            # Use new data where merged is NaN
            new_valid = valid_mask & np.isnan(merged_data)
            merged_data[new_valid] = data[new_valid]

        # Create merged thermal map
        merged_map = {
            'temperature_data': merged_data,
            'coordinates': thermal_maps[0].get('coordinates'),
            'resolution': thermal_maps[0].get('resolution', 1.0),
            'metrics': calculate_thermal_metrics(merged_data),
            'hotspots': self.detect_hotspots(merged_data),
            'plumes': self.detect_thermal_plumes(merged_data),
            'contours': self.create_temperature_contours(merged_data),
            'timestamp': None,
            'source_maps': len(thermal_maps),
        }

        return merged_map

    def _merge_minimum(self, thermal_maps: List[Dict]) -> Dict:
        """Merge thermal maps using minimum temperature."""
        reference_shape = thermal_maps[0]['temperature_data'].shape
        merged_data = np.full(reference_shape, np.nan)

        for thermal_map in thermal_maps:
            data = thermal_map['temperature_data']
            valid_mask = ~np.isnan(data)

            # Take minimum where both are valid
            both_valid = valid_mask & ~np.isnan(merged_data)
            merged_data[both_valid] = np.minimum(merged_data[both_valid], data[both_valid])

            # Use new data where merged is NaN
            new_valid = valid_mask & np.isnan(merged_data)
            merged_data[new_valid] = data[new_valid]

        # Create merged thermal map
        merged_map = {
            'temperature_data': merged_data,
            'coordinates': thermal_maps[0].get('coordinates'),
            'resolution': thermal_maps[0].get('resolution', 1.0),
            'metrics': calculate_thermal_metrics(merged_data),
            'hotspots': self.detect_hotspots(merged_data),
            'plumes': self.detect_thermal_plumes(merged_data),
            'contours': self.create_temperature_contours(merged_data),
            'timestamp': None,
            'source_maps': len(thermal_maps),
        }

        return merged_map
