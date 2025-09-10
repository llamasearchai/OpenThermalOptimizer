"""Satellite data ingestion service."""

import asyncio
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp
import numpy as np
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling

from ..exceptions import DataIngestionError
from ..utils import retry, timer
from .base import BaseIngestionService
from .interfaces import DataSource, ThermalData

logger = logging.getLogger(__name__)


class SatelliteDataService(BaseIngestionService):
    """Service for ingesting satellite thermal data."""

    SUPPORTED_SATELLITES = ['ecostress', 'landsat', 'aster']

    def _validate_config(self) -> None:
        """Validate satellite service configuration."""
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
        bounds: Optional[Dict[str, float]] = None,
        **kwargs
    ) -> List[ThermalData]:
        """Fetch satellite thermal data."""
        self.validate_time_range(start_time, end_time)

        if source.type not in self.SUPPORTED_SATELLITES:
            raise DataIngestionError(f"Unsupported satellite: {source.type}")

        # Get available scenes
        available_scenes = await self.list_available_data(source, start_time, end_time, bounds=bounds)

        thermal_data = []
        for scene in available_scenes:
            try:
                data = await self._download_and_process_scene(source, scene, bounds)
                thermal_data.append(data)
            except Exception as e:
                logger.error(f"Failed to process scene {scene['id']}: {e}")
                continue

        return thermal_data

    async def list_available_data(
        self,
        source: DataSource,
        start_time: datetime,
        end_time: datetime,
        bounds: Optional[Dict[str, float]] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """List available satellite scenes."""
        if source.type == 'ecostress':
            return await self._list_ecostress_scenes(start_time, end_time, bounds)
        elif source.type == 'landsat':
            return await self._list_landsat_scenes(start_time, end_time, bounds)
        elif source.type == 'aster':
            return await self._list_aster_scenes(start_time, end_time, bounds)
        else:
            raise DataIngestionError(f"Unsupported satellite: {source.type}")

    @retry(max_attempts=3, delay=1.0)
    async def _list_ecostress_scenes(
        self,
        start_time: datetime,
        end_time: datetime,
        bounds: Optional[Dict[str, float]] = None
    ) -> List[Dict[str, Any]]:
        """List available ECOSTRESS scenes."""
        api_key = self.config.get('ecostress_api_key')
        if not api_key:
            raise DataIngestionError("ECOSTRESS API key not configured")

        # Mock implementation - replace with actual NASA API calls
        scenes = []
        current_time = start_time

        while current_time < end_time:
            scene = {
                'id': f"ECOSTRESS_{current_time.strftime('%Y%m%d_%H%M%S')}",
                'timestamp': current_time,
                'satellite': 'ecostress',
                'bounds': bounds or {'x_min': -180, 'x_max': 180, 'y_min': -90, 'y_max': 90},
                'cloud_cover': np.random.uniform(0, 100),
                'download_url': f"https://api.nasa.gov/ecostress/data/{current_time.strftime('%Y/%m/%d')}/",
            }
            scenes.append(scene)
            current_time += timedelta(hours=3)  # ECOSTRESS revisit time

        return scenes

    @retry(max_attempts=3, delay=1.0)
    async def _list_landsat_scenes(
        self,
        start_time: datetime,
        end_time: datetime,
        bounds: Optional[Dict[str, float]] = None
    ) -> List[Dict[str, Any]]:
        """List available Landsat thermal scenes."""
        api_key = self.config.get('landsat_api_key')
        if not api_key:
            raise DataIngestionError("Landsat API key not configured")

        # Mock implementation - replace with actual USGS API calls
        scenes = []
        current_time = start_time

        while current_time < end_time:
            scene = {
                'id': f"LC08_{current_time.strftime('%Y%m%d')}",
                'timestamp': current_time,
                'satellite': 'landsat',
                'bounds': bounds or {'x_min': -180, 'x_max': 180, 'y_min': -90, 'y_max': 90},
                'cloud_cover': np.random.uniform(0, 100),
                'download_url': f"https://earthexplorer.usgs.gov/landsat/{current_time.strftime('%Y/%m/%d')}/",
            }
            scenes.append(scene)
            current_time += timedelta(days=16)  # Landsat revisit time

        return scenes

    @retry(max_attempts=3, delay=1.0)
    async def _list_aster_scenes(
        self,
        start_time: datetime,
        end_time: datetime,
        bounds: Optional[Dict[str, float]] = None
    ) -> List[Dict[str, Any]]:
        """List available ASTER thermal scenes."""
        api_key = self.config.get('aster_api_key')
        if not api_key:
            raise DataIngestionError("ASTER API key not configured")

        # Mock implementation - replace with actual NASA API calls
        scenes = []
        current_time = start_time

        while current_time < end_time:
            scene = {
                'id': f"AST_L2_{current_time.strftime('%Y%m%d')}",
                'timestamp': current_time,
                'satellite': 'aster',
                'bounds': bounds or {'x_min': -180, 'x_max': 180, 'y_min': -90, 'y_max': 90},
                'cloud_cover': np.random.uniform(0, 100),
                'download_url': f"https://search.earthdata.nasa.gov/aster/{current_time.strftime('%Y/%m/%d')}/",
            }
            scenes.append(scene)
            current_time += timedelta(days=16)  # ASTER revisit time

        return scenes

    @timer
    async def _download_and_process_scene(
        self,
        source: DataSource,
        scene: Dict[str, Any],
        bounds: Optional[Dict[str, float]] = None
    ) -> ThermalData:
        """Download and process a satellite scene."""
        scene_id = scene['id']
        cache_path = self.data_dir / f"{scene_id}.tif"

        # Check cache
        if cache_path.exists():
            cache_age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
            if cache_age.total_seconds() < self.config['cache_ttl']:
                logger.info(f"Using cached scene: {scene_id}")
                return await self._load_cached_scene(cache_path, scene)

        # Download scene
        logger.info(f"Downloading scene: {scene_id}")
        await self._download_scene(scene['download_url'], cache_path)

        # Process scene
        return await self._process_scene(cache_path, scene, bounds)

    async def _download_scene(self, url: str, output_path: Path) -> None:
        """Download scene from URL."""
        # Mock download - replace with actual HTTP download
        logger.info(f"Downloading from {url} to {output_path}")

        # Create mock thermal data
        height, width = 1000, 1000
        thermal_data = np.random.uniform(250, 350, (height, width)).astype(np.float32)

        # Save as GeoTIFF
        transform = rasterio.transform.from_bounds(-180, -90, 180, 90, width, height)

        with rasterio.open(
            output_path,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=1,
            dtype=thermal_data.dtype,
            crs='EPSG:4326',
            transform=transform,
        ) as dst:
            dst.write(thermal_data, 1)

    async def _load_cached_scene(self, cache_path: Path, scene: Dict[str, Any]) -> ThermalData:
        """Load cached scene data."""
        with rasterio.open(cache_path) as src:
            thermal_array = src.read(1)
            transform = src.transform
            crs = src.crs
            bounds_dict = {
                'x_min': src.bounds.left,
                'x_max': src.bounds.right,
                'y_min': src.bounds.bottom,
                'y_max': src.bounds.top,
            }

        return ThermalData(
            id=scene['id'],
            timestamp=scene['timestamp'],
            source=scene['satellite'],
            data=thermal_array,
            metadata={
                'transform': transform,
                'crs': str(crs),
                'bounds': bounds_dict,
                'units': 'kelvin',
                'resolution': abs(transform[0]),
            }
        )

    async def _process_scene(
        self,
        scene_path: Path,
        scene: Dict[str, Any],
        bounds: Optional[Dict[str, float]] = None
    ) -> ThermalData:
        """Process downloaded scene."""
        with rasterio.open(scene_path) as src:
            thermal_array = src.read(1)
            transform = src.transform
            crs = src.crs

            # Crop to bounds if specified
            if bounds:
                thermal_array, transform = self._crop_to_bounds(src, bounds)

            bounds_dict = {
                'x_min': src.bounds.left,
                'x_max': src.bounds.right,
                'y_min': src.bounds.bottom,
                'y_max': src.bounds.top,
            }

        return ThermalData(
            id=scene['id'],
            timestamp=scene['timestamp'],
            source=scene['satellite'],
            data=thermal_array,
            metadata={
                'transform': transform,
                'crs': str(crs),
                'bounds': bounds_dict,
                'units': 'kelvin',
                'resolution': abs(transform[0]),
            }
        )

    def _crop_to_bounds(self, src, bounds: Dict[str, float]):
        """Crop raster to specified bounds."""
        from rasterio.mask import mask
        from shapely.geometry import box

        # Create bounding box geometry
        bbox = box(bounds['x_min'], bounds['y_min'], bounds['x_max'], bounds['y_max'])

        # Crop raster
        cropped_data, cropped_transform = mask(src, [bbox], crop=True)

        return cropped_data[0], cropped_transform
