"""Image processing utilities for thermal data."""

import logging
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage
from skimage import filters, morphology, restoration

from ..exceptions import ProcessingError

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Image processing utilities for thermal data."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def enhance_thermal_image(
        self,
        thermal_data: np.ndarray,
        method: str = 'histogram_equalization'
    ) -> np.ndarray:
        """Enhance thermal image for better visualization and analysis."""
        try:
            if method == 'histogram_equalization':
                return self._histogram_equalization(thermal_data)
            elif method == 'contrast_stretching':
                return self._contrast_stretching(thermal_data)
            elif method == 'adaptive_histogram':
                return self._adaptive_histogram_equalization(thermal_data)
            else:
                raise ProcessingError(f"Unsupported enhancement method: {method}")

        except Exception as e:
            raise ProcessingError(f"Image enhancement failed: {e}")

    def _histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """Apply histogram equalization."""
        # Normalize to 0-255 range for OpenCV
        image_norm = self._normalize_image(image)

        # Apply histogram equalization
        if len(image_norm.shape) == 2:
            enhanced = cv2.equalizeHist(image_norm.astype(np.uint8))
        else:
            # For multi-channel images
            enhanced = np.zeros_like(image_norm)
            for i in range(image_norm.shape[2]):
                enhanced[:, :, i] = cv2.equalizeHist(image_norm[:, :, i].astype(np.uint8))

        # Convert back to original range
        return self._denormalize_image(enhanced, image)

    def _contrast_stretching(self, image: np.ndarray) -> np.ndarray:
        """Apply contrast stretching."""
        valid_data = image[~np.isnan(image)]

        if len(valid_data) == 0:
            return image.copy()

        min_val = np.min(valid_data)
        max_val = np.max(valid_data)

        if max_val == min_val:
            return image.copy()

        # Apply contrast stretching
        stretched = (image - min_val) / (max_val - min_val)

        # Scale to original range
        original_range = np.nanmax(image) - np.nanmin(image)
        stretched = stretched * original_range + np.nanmin(image)

        return stretched

    def _adaptive_histogram_equalization(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive histogram equalization."""
        image_norm = self._normalize_image(image)

        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

        if len(image_norm.shape) == 2:
            enhanced = clahe.apply(image_norm.astype(np.uint8))
        else:
            enhanced = np.zeros_like(image_norm)
            for i in range(image_norm.shape[2]):
                enhanced[:, :, i] = clahe.apply(image_norm[:, :, i].astype(np.uint8))

        return self._denormalize_image(enhanced, image)

    def denoise_thermal_image(
        self,
        thermal_data: np.ndarray,
        method: str = 'median',
        **kwargs
    ) -> np.ndarray:
        """Remove noise from thermal images."""
        try:
            if method == 'median':
                return self._median_denoise(thermal_data, **kwargs)
            elif method == 'gaussian':
                return self._gaussian_denoise(thermal_data, **kwargs)
            elif method == 'bilateral':
                return self._bilateral_denoise(thermal_data, **kwargs)
            elif method == 'tv':
                return self._total_variation_denoise(thermal_data, **kwargs)
            else:
                raise ProcessingError(f"Unsupported denoising method: {method}")

        except Exception as e:
            raise ProcessingError(f"Image denoising failed: {e}")

    def _median_denoise(self, image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        """Apply median filtering for denoising."""
        return ndimage.median_filter(image, size=kernel_size)

    def _gaussian_denoise(self, image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        """Apply Gaussian filtering for denoising."""
        return ndimage.gaussian_filter(image, sigma=sigma)

    def _bilateral_denoise(self, image: np.ndarray, d: int = 9, sigma_color: float = 75, sigma_space: float = 75) -> np.ndarray:
        """Apply bilateral filtering for denoising."""
        image_norm = self._normalize_image(image)
        denoised = cv2.bilateralFilter(image_norm.astype(np.uint8), d, sigma_color, sigma_space)
        return self._denormalize_image(denoised, image)

    def _total_variation_denoise(self, image: np.ndarray, weight: float = 0.1) -> np.ndarray:
        """Apply total variation denoising."""
        return restoration.denoise_tv_chambolle(image, weight=weight)

    def detect_edges(self, thermal_data: np.ndarray, method: str = 'canny') -> np.ndarray:
        """Detect edges in thermal images."""
        try:
            if method == 'canny':
                return self._canny_edge_detection(thermal_data)
            elif method == 'sobel':
                return self._sobel_edge_detection(thermal_data)
            elif method == 'scharr':
                return self._scharr_edge_detection(thermal_data)
            else:
                raise ProcessingError(f"Unsupported edge detection method: {method}")

        except Exception as e:
            raise ProcessingError(f"Edge detection failed: {e}")

    def _canny_edge_detection(self, image: np.ndarray) -> np.ndarray:
        """Apply Canny edge detection."""
        image_norm = self._normalize_image(image)
        edges = cv2.Canny(image_norm.astype(np.uint8), 50, 150)
        return edges.astype(bool)

    def _sobel_edge_detection(self, image: np.ndarray) -> np.ndarray:
        """Apply Sobel edge detection."""
        sobelx = cv2.Sobel(image.astype(np.float32), cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(image.astype(np.float32), cv2.CV_64F, 0, 1, ksize=3)
        edges = np.sqrt(sobelx**2 + sobely**2)
        return edges > np.percentile(edges, 80)

    def _scharr_edge_detection(self, image: np.ndarray) -> np.ndarray:
        """Apply Scharr edge detection."""
        scharrx = cv2.Scharr(image.astype(np.float32), cv2.CV_64F, 1, 0)
        scharry = cv2.Scharr(image.astype(np.float32), cv2.CV_64F, 0, 1)
        edges = np.sqrt(scharrx**2 + scharry**2)
        return edges > np.percentile(edges, 80)

    def segment_thermal_regions(
        self,
        thermal_data: np.ndarray,
        method: str = 'threshold',
        **kwargs
    ) -> Dict[str, Any]:
        """Segment thermal image into regions."""
        try:
            if method == 'threshold':
                return self._threshold_segmentation(thermal_data, **kwargs)
            elif method == 'watershed':
                return self._watershed_segmentation(thermal_data, **kwargs)
            elif method == 'morphological':
                return self._morphological_segmentation(thermal_data, **kwargs)
            else:
                raise ProcessingError(f"Unsupported segmentation method: {method}")

        except Exception as e:
            raise ProcessingError(f"Image segmentation failed: {e}")

    def _threshold_segmentation(self, image: np.ndarray, threshold: Optional[float] = None) -> Dict[str, Any]:
        """Apply threshold-based segmentation."""
        if threshold is None:
            threshold = np.nanmean(image) + np.nanstd(image)

        binary_mask = image > threshold
        labeled_mask, num_features = ndimage.label(binary_mask)

        return {
            'labeled_image': labeled_mask,
            'num_regions': num_features,
            'binary_mask': binary_mask,
            'region_properties': self._calculate_region_properties(labeled_mask, image)
        }

    def _watershed_segmentation(self, image: np.ndarray, **kwargs) -> Dict[str, Any]:
        """Apply watershed segmentation."""
        from skimage import segmentation
        from scipy.ndimage import distance_transform_edt

        # Create markers
        markers = np.zeros_like(image, dtype=int)
        markers[image > np.nanmean(image) + np.nanstd(image)] = 1
        markers[image < np.nanmean(image) - np.nanstd(image)] = 2

        # Apply watershed
        labeled_mask = segmentation.watershed(-image, markers, mask=~np.isnan(image))

        return {
            'labeled_image': labeled_mask,
            'num_regions': len(np.unique(labeled_mask)) - 1,  # Exclude background
            'region_properties': self._calculate_region_properties(labeled_mask, image)
        }

    def _morphological_segmentation(self, image: np.ndarray, **kwargs) -> Dict[str, Any]:
        """Apply morphological segmentation."""
        # Apply morphological operations
        threshold = np.nanmean(image) + np.nanstd(image)
        binary_mask = image > threshold

        # Morphological opening and closing
        opened = morphology.opening(binary_mask, morphology.disk(3))
        closed = morphology.closing(opened, morphology.disk(3))

        labeled_mask, num_features = ndimage.label(closed)

        return {
            'labeled_image': labeled_mask,
            'num_regions': num_features,
            'binary_mask': closed,
            'region_properties': self._calculate_region_properties(labeled_mask, image)
        }

    def _calculate_region_properties(self, labeled_image: np.ndarray, original_image: np.ndarray) -> list:
        """Calculate properties of segmented regions."""
        from skimage import measure

        properties = []
        regions = measure.regionprops(labeled_image, intensity_image=original_image)

        for region in regions:
            if region.area > 10:  # Filter small regions
                properties.append({
                    'area': region.area,
                    'centroid': region.centroid,
                    'mean_intensity': region.mean_intensity,
                    'max_intensity': region.max_intensity,
                    'min_intensity': region.min_intensity,
                    'bbox': region.bbox,
                    'eccentricity': region.eccentricity
                })

        return properties

    def _normalize_image(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to 0-255 range."""
        valid_data = image[~np.isnan(image)]
        if len(valid_data) == 0:
            return np.zeros_like(image, dtype=np.uint8)

        min_val = np.min(valid_data)
        max_val = np.max(valid_data)

        if max_val == min_val:
            return np.full_like(image, 127, dtype=np.uint8)

        normalized = (image - min_val) / (max_val - min_val) * 255
        normalized = np.clip(normalized, 0, 255)

        # Fill NaN values with 0
        normalized = np.nan_to_num(normalized, nan=0)

        return normalized.astype(np.uint8)

    def _denormalize_image(self, normalized_image: np.ndarray, original_image: np.ndarray) -> np.ndarray:
        """Convert normalized image back to original range."""
        valid_data = original_image[~np.isnan(original_image)]
        if len(valid_data) == 0:
            return original_image.copy()

        min_val = np.min(valid_data)
        max_val = np.max(valid_data)

        denormalized = normalized_image.astype(np.float64) / 255 * (max_val - min_val) + min_val

        # Restore NaN values
        denormalized[np.isnan(original_image)] = np.nan

        return denormalized

    def create_thermal_colormap(self, thermal_data: np.ndarray, colormap: str = 'hot') -> np.ndarray:
        """Create a colorized version of thermal data."""
        try:
            image_norm = self._normalize_image(thermal_data)

            if colormap == 'hot':
                colorized = cv2.applyColorMap(image_norm, cv2.COLORMAP_HOT)
            elif colormap == 'jet':
                colorized = cv2.applyColorMap(image_norm, cv2.COLORMAP_JET)
            elif colormap == 'plasma':
                colorized = cv2.applyColorMap(image_norm, cv2.COLORMAP_PLASMA)
            elif colormap == 'inferno':
                colorized = cv2.applyColorMap(image_norm, cv2.COLORMAP_INFERNO)
            else:
                colorized = cv2.applyColorMap(image_norm, cv2.COLORMAP_HOT)

            return colorized

        except Exception as e:
            raise ProcessingError(f"Colormap creation failed: {e}")
