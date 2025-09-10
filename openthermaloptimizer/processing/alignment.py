"""Image alignment utilities."""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import cv2

from ..exceptions import ProcessingError

logger = logging.getLogger(__name__)


class ImageAlignment:
    """Image alignment and registration utilities."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def align_images(
        self,
        reference_image: np.ndarray,
        target_image: np.ndarray,
        method: str = 'feature_based'
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Align two images using the specified method."""
        try:
            if method == 'feature_based':
                return self._feature_based_alignment(reference_image, target_image)
            elif method == 'ecc':
                return self._ecc_alignment(reference_image, target_image)
            elif method == 'phase_correlation':
                return self._phase_correlation_alignment(reference_image, target_image)
            else:
                raise ProcessingError(f"Unsupported alignment method: {method}")

        except Exception as e:
            raise ProcessingError(f"Image alignment failed: {e}")

    def _feature_based_alignment(
        self,
        reference_image: np.ndarray,
        target_image: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Feature-based image alignment using ORB features."""
        # Convert to uint8 for feature detection
        ref_uint8 = self._prepare_for_feature_detection(reference_image)
        target_uint8 = self._prepare_for_feature_detection(target_image)

        # Detect ORB features
        orb = cv2.ORB_create()

        keypoints1, descriptors1 = orb.detectAndCompute(ref_uint8, None)
        keypoints2, descriptors2 = orb.detectAndCompute(target_uint8, None)

        if descriptors1 is None or descriptors2 is None:
            raise ProcessingError("Failed to detect features in images")

        # Match features
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(descriptors1, descriptors2)
        matches = sorted(matches, key=lambda x: x.distance)

        if len(matches) < 4:
            raise ProcessingError("Not enough good matches found")

        # Extract matched keypoints
        src_pts = np.float32([keypoints1[m.queryIdx].pt for m in matches])
        dst_pts = np.float32([keypoints2[m.trainIdx].pt for m in matches])

        # Find homography
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        if H is None:
            raise ProcessingError("Failed to compute homography")

        # Warp target image
        aligned_image = cv2.warpPerspective(target_image, H, (reference_image.shape[1], reference_image.shape[0]))

        alignment_info = {
            'method': 'feature_based',
            'matches_found': len(matches),
            'inliers': int(np.sum(mask)),
            'homography_matrix': H.tolist()
        }

        return aligned_image, alignment_info

    def _ecc_alignment(
        self,
        reference_image: np.ndarray,
        target_image: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Enhanced Correlation Coefficient (ECC) alignment."""
        # Prepare images for ECC
        ref_prep = self._prepare_for_ecc(reference_image)
        target_prep = self._prepare_for_ecc(target_image)

        # Define motion model
        motion_type = cv2.MOTION_HOMOGRAPHY

        # Initialize warp matrix
        if motion_type == cv2.MOTION_HOMOGRAPHY:
            warp_matrix = np.eye(3, 3, dtype=np.float32)
        else:
            warp_matrix = np.eye(2, 3, dtype=np.float32)

        # Run ECC algorithm
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 1000, 1e-10)
            cc, warp_matrix = cv2.findTransformECC(
                ref_prep, target_prep, warp_matrix, motion_type, criteria
            )

            # Apply transformation
            if motion_type == cv2.MOTION_HOMOGRAPHY:
                aligned_image = cv2.warpPerspective(
                    target_image, warp_matrix,
                    (reference_image.shape[1], reference_image.shape[0])
                )
            else:
                aligned_image = cv2.warpAffine(
                    target_image, warp_matrix,
                    (reference_image.shape[1], reference_image.shape[0])
                )

            alignment_info = {
                'method': 'ecc',
                'correlation_coefficient': float(cc),
                'warp_matrix': warp_matrix.tolist()
            }

            return aligned_image, alignment_info

        except cv2.error as e:
            raise ProcessingError(f"ECC alignment failed: {e}")

    def _phase_correlation_alignment(
        self,
        reference_image: np.ndarray,
        target_image: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Phase correlation-based alignment."""
        # Convert to float32
        ref_float = reference_image.astype(np.float32)
        target_float = target_image.astype(np.float32)

        # Compute phase correlation
        shift, response = cv2.phaseCorrelate(ref_float, target_float)

        # Create translation matrix
        M = np.float32([[1, 0, shift[0]], [0, 1, shift[1]]])

        # Apply translation
        aligned_image = cv2.warpAffine(
            target_image, M,
            (reference_image.shape[1], reference_image.shape[0])
        )

        alignment_info = {
            'method': 'phase_correlation',
            'shift_x': float(shift[0]),
            'shift_y': float(shift[1]),
            'response': float(response)
        }

        return aligned_image, alignment_info

    def _prepare_for_feature_detection(self, image: np.ndarray) -> np.ndarray:
        """Prepare image for feature detection."""
        # Normalize to 0-255 range
        valid_data = image[~np.isnan(image)]
        if len(valid_data) == 0:
            return np.zeros_like(image, dtype=np.uint8)

        min_val = np.min(valid_data)
        max_val = np.max(valid_data)

        if max_val == min_val:
            return np.full_like(image, 127, dtype=np.uint8)

        normalized = (image - min_val) / (max_val - min_val) * 255
        normalized = np.clip(normalized, 0, 255)

        # Fill NaN values with median
        median_val = np.median(valid_data)
        normalized = np.nan_to_num(normalized, nan=(median_val - min_val) / (max_val - min_val) * 255)

        return normalized.astype(np.uint8)

    def _prepare_for_ecc(self, image: np.ndarray) -> np.ndarray:
        """Prepare image for ECC alignment."""
        # Convert to grayscale if needed
        if len(image.shape) > 2:
            image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2GRAY)

        # Convert to float32
        image_float = image.astype(np.float32)

        # Apply Gaussian blur to reduce noise
        image_float = cv2.GaussianBlur(image_float, (5, 5), 0)

        return image_float

    def align_multiple_images(
        self,
        images: List[np.ndarray],
        reference_index: int = 0,
        method: str = 'feature_based'
    ) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
        """Align multiple images to a common reference."""
        if len(images) <= 1:
            return images, []

        reference_image = images[reference_index]
        aligned_images = [reference_image]  # Reference stays as-is
        alignment_infos = [{}]  # Empty info for reference

        for i, image in enumerate(images):
            if i == reference_index:
                continue

            aligned_image, alignment_info = self.align_images(
                reference_image, image, method
            )

            aligned_images.append(aligned_image)
            alignment_infos.append(alignment_info)

        return aligned_images, alignment_infos
