"""Ground-based thermal camera data ingestion service."""

import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from ..exceptions import DataIngestionError
from ..utils import retry, timer
from .base import BaseIngestionService
from .interfaces import DataSource, ThermalData

logger = logging.getLogger(__name__)


class GroundCameraService(BaseIngestionService):
    """Service for ingesting ground-based thermal camera data."""

    SUPPORTED_FORMATS = ['mp4', 'avi', 'mov', 'mkv', 'tif', 'tiff', 'png', 'jpg', 'jpeg']

    def _validate_config(self) -> None:
        """Validate ground camera service configuration."""
        required_keys = ['data_dir', 'cache_ttl']
        for key in required_keys:
            if key not in self.config:
                raise DataIngestionError(f"Missing required config key: {key}")

        self.data_dir = Path(self.config['data_dir'])
        self.data_dir.mkdir(parents=True, exist_ok=True)

    async def fetch_data(
        self,
        source: DataSource,
        start_time: datetime,
        end_time: datetime,
        **kwargs
    ) -> List[ThermalData]:
        """Fetch ground-based thermal camera data."""
        self.validate_time_range(start_time, end_time)

        if source.type != 'thermal_camera':
            raise DataIngestionError(f"Unsupported source type: {source.type}")

        # Parse source configuration
        camera_config = source.config
        data_path = camera_config.get('data_path')

        if not data_path:
            raise DataIngestionError("No data path specified for thermal camera")

        data_path = Path(data_path)
        if not data_path.exists():
            raise DataIngestionError(f"Data path does not exist: {data_path}")

        # Process data based on file type
        if data_path.is_file():
            return await self._process_single_file(data_path, camera_config, start_time, end_time)
        elif data_path.is_dir():
            return await self._process_directory(data_path, camera_config, start_time, end_time)
        else:
            raise DataIngestionError(f"Invalid data path: {data_path}")

    async def list_available_data(
        self,
        source: DataSource,
        start_time: datetime,
        end_time: datetime,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """List available ground camera data."""
        camera_config = source.config
        data_path = camera_config.get('data_path')

        if not data_path:
            return []

        data_path = Path(data_path)
        available_data = []

        if data_path.is_file():
            file_info = self._get_file_info(data_path, camera_config)
            if file_info:
                available_data.append(file_info)
        elif data_path.is_dir():
            for file_path in data_path.glob('*'):
                if file_path.is_file() and file_path.suffix.lower()[1:] in self.SUPPORTED_FORMATS:
                    file_info = self._get_file_info(file_path, camera_config)
                    if file_info:
                        available_data.append(file_info)

        return available_data

    def _get_file_info(self, file_path: Path, camera_config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Get information about a data file."""
        try:
            stat = file_path.stat()
            file_timestamp = datetime.fromtimestamp(stat.st_mtime)

            return {
                'id': f"ground_{file_path.stem}",
                'path': str(file_path),
                'timestamp': file_timestamp,
                'size': stat.st_size,
                'format': file_path.suffix.lower()[1:],
                'camera_config': camera_config,
            }
        except Exception as e:
            logger.warning(f"Failed to get info for {file_path}: {e}")
            return None

    async def _process_single_file(
        self,
        file_path: Path,
        camera_config: Dict[str, Any],
        start_time: datetime,
        end_time: datetime
    ) -> List[ThermalData]:
        """Process a single thermal camera file."""
        file_format = file_path.suffix.lower()[1:]

        if file_format in ['mp4', 'avi', 'mov', 'mkv']:
            return await self._process_video_file(file_path, camera_config, start_time, end_time)
        elif file_format in ['tif', 'tiff', 'png', 'jpg', 'jpeg']:
            return await self._process_image_file(file_path, camera_config)
        else:
            raise DataIngestionError(f"Unsupported file format: {file_format}")

    async def _process_video_file(
        self,
        file_path: Path,
        camera_config: Dict[str, Any],
        start_time: datetime,
        end_time: datetime
    ) -> List[ThermalData]:
        """Process thermal video file."""
        try:
            # Open video file
            cap = cv2.VideoCapture(str(file_path))

            if not cap.isOpened():
                raise DataIngestionError(f"Failed to open video file: {file_path}")

            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0

            logger.info(f"Processing video: {file_path} ({frame_count} frames, {fps} fps)")

            thermal_frames = []
            frame_interval = camera_config.get('frame_interval', 1.0)  # seconds
            current_time = start_time

            frame_idx = 0
            while current_time < end_time and frame_idx < frame_count:
                # Seek to appropriate frame
                target_frame = int(frame_idx * fps * frame_interval)
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)

                ret, frame = cap.read()
                if not ret:
                    break

                # Convert to thermal data (assuming grayscale thermal image)
                if len(frame.shape) == 3:
                    thermal_data = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
                else:
                    thermal_data = frame.astype(np.float32)

                # Apply calibration if available
                if 'calibration_params' in camera_config:
                    thermal_data = self._apply_calibration(thermal_data, camera_config['calibration_params'])

                thermal_frame = ThermalData(
                    id=f"{file_path.stem}_frame_{frame_idx}",
                    timestamp=current_time,
                    source='thermal_camera',
                    data=thermal_data,
                    metadata={
                        'file_path': str(file_path),
                        'frame_index': frame_idx,
                        'camera_config': camera_config,
                        'calibration_applied': 'calibration_params' in camera_config,
                    }
                )

                thermal_frames.append(thermal_frame)

                frame_idx += 1
                current_time += timedelta(seconds=frame_interval)

            cap.release()
            return thermal_frames

        except Exception as e:
            raise DataIngestionError(f"Failed to process video file {file_path}: {e}")

    async def _process_image_file(
        self,
        file_path: Path,
        camera_config: Dict[str, Any]
    ) -> List[ThermalData]:
        """Process thermal image file."""
        try:
            # Read image
            image = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)

            if image is None:
                raise DataIngestionError(f"Failed to read image file: {file_path}")

            # Convert to thermal data
            if len(image.shape) == 3:
                thermal_data = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            else:
                thermal_data = image.astype(np.float32)

            # Apply calibration if available
            if 'calibration_params' in camera_config:
                thermal_data = self._apply_calibration(thermal_data, camera_config['calibration_params'])

            # Get timestamp from file modification time
            file_timestamp = datetime.fromtimestamp(file_path.stat().st_mtime)

            thermal_image = ThermalData(
                id=f"{file_path.stem}",
                timestamp=file_timestamp,
                source='thermal_camera',
                data=thermal_data,
                metadata={
                    'file_path': str(file_path),
                    'camera_config': camera_config,
                    'calibration_applied': 'calibration_params' in camera_config,
                }
            )

            return [thermal_image]

        except Exception as e:
            raise DataIngestionError(f"Failed to process image file {file_path}: {e}")

    async def _process_directory(
        self,
        dir_path: Path,
        camera_config: Dict[str, Any],
        start_time: datetime,
        end_time: datetime
    ) -> List[ThermalData]:
        """Process directory of thermal camera files."""
        thermal_data = []

        for file_path in sorted(dir_path.glob('*')):
            if file_path.is_file() and file_path.suffix.lower()[1:] in self.SUPPORTED_FORMATS:
                try:
                    file_data = await self._process_single_file(file_path, camera_config, start_time, end_time)
                    thermal_data.extend(file_data)
                except Exception as e:
                    logger.warning(f"Failed to process {file_path}: {e}")
                    continue

        return thermal_data

    def _apply_calibration(self, thermal_data: np.ndarray, calibration_params: Dict[str, Any]) -> np.ndarray:
        """Apply calibration to thermal data."""
        try:
            # Simple linear calibration: calibrated = gain * raw + offset
            gain = calibration_params.get('gain', 1.0)
            offset = calibration_params.get('offset', 0.0)

            calibrated = gain * thermal_data + offset

            # Apply temperature unit conversion if specified
            if 'temperature_unit' in calibration_params:
                from ..utils import convert_temperature
                calibrated = convert_temperature(calibrated, 'celsius', calibration_params['temperature_unit'])

            return calibrated

        except Exception as e:
            logger.warning(f"Failed to apply calibration: {e}")
            return thermal_data
