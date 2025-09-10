"""Weather data ingestion service."""

import asyncio
import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import aiohttp

from ..exceptions import DataIngestionError
from ..utils import retry
from .base import BaseIngestionService
from .interfaces import DataSource, WeatherData

logger = logging.getLogger(__name__)


class WeatherDataService(BaseIngestionService):
    """Service for ingesting weather data."""

    SUPPORTED_APIS = ['openweather', 'meteomatics']

    def _validate_config(self) -> None:
        """Validate weather service configuration."""
        # Weather service doesn't require specific directories
        pass

    async def fetch_data(
        self,
        source: DataSource,
        start_time: datetime,
        end_time: datetime,
        location: Optional[Dict[str, float]] = None,
        **kwargs
    ) -> List[WeatherData]:
        """Fetch weather data from source."""
        self.validate_time_range(start_time, end_time)

        if source.type != 'weather':
            raise DataIngestionError(f"Unsupported source type: {source.type}")

        if not location:
            raise DataIngestionError("Location (lat/lon) required for weather data")

        # Get weather data based on API type
        api_type = source.config.get('api_type', 'openweather')

        if api_type == 'openweather':
            return await self._fetch_openweather_data(source, start_time, end_time, location)
        elif api_type == 'meteomatics':
            return await self._fetch_meteomatics_data(source, start_time, end_time, location)
        else:
            raise DataIngestionError(f"Unsupported weather API: {api_type}")

    async def list_available_data(
        self,
        source: DataSource,
        start_time: datetime,
        end_time: datetime,
        location: Optional[Dict[str, float]] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """List available weather data."""
        # Weather APIs typically provide data on demand
        # Return time ranges where data is available
        time_ranges = []
        current_time = start_time

        while current_time < end_time:
            time_ranges.append({
                'start_time': current_time,
                'end_time': min(current_time + timedelta(hours=24), end_time),
                'location': location,
                'api_type': source.config.get('api_type', 'openweather'),
            })
            current_time += timedelta(hours=24)

        return time_ranges

    @retry(max_attempts=3, delay=1.0)
    async def _fetch_openweather_data(
        self,
        source: DataSource,
        start_time: datetime,
        end_time: datetime,
        location: Dict[str, float]
    ) -> List[WeatherData]:
        """Fetch weather data from OpenWeather API."""
        api_key = source.config.get('api_key')
        if not api_key:
            raise DataIngestionError("OpenWeather API key not configured")

        lat, lon = location['lat'], location['lon']
        weather_data = []

        # OpenWeather API provides 5-day forecast with 3-hour intervals
        current_time = start_time

        while current_time < end_time:
            try:
                # Mock API call - replace with actual OpenWeather API
                forecast_data = await self._mock_openweather_api_call(api_key, lat, lon, current_time)

                for forecast in forecast_data:
                    weather_item = WeatherData(
                        id=f"openweather_{current_time.strftime('%Y%m%d_%H%M%S')}",
                        timestamp=forecast['timestamp'],
                        source='openweather',
                        temperature=forecast['temperature'],
                        humidity=forecast['humidity'],
                        wind_speed=forecast['wind_speed'],
                        wind_direction=forecast['wind_direction'],
                        pressure=forecast['pressure'],
                        cloud_cover=forecast['cloud_cover'],
                        metadata={
                            'location': location,
                            'api_response': forecast,
                        }
                    )
                    weather_data.append(weather_item)

                current_time += timedelta(hours=3)  # OpenWeather interval

            except Exception as e:
                logger.error(f"Failed to fetch OpenWeather data for {current_time}: {e}")
                current_time += timedelta(hours=3)
                continue

        return weather_data

    @retry(max_attempts=3, delay=1.0)
    async def _fetch_meteomatics_data(
        self,
        source: DataSource,
        start_time: datetime,
        end_time: datetime,
        location: Dict[str, float]
    ) -> List[WeatherData]:
        """Fetch weather data from MeteoMatics API."""
        username = source.config.get('username')
        password = source.config.get('password')

        if not username or not password:
            raise DataIngestionError("MeteoMatics credentials not configured")

        lat, lon = location['lat'], location['lon']
        weather_data = []

        # MeteoMatics provides high-resolution weather data
        current_time = start_time

        while current_time < end_time:
            try:
                # Mock API call - replace with actual MeteoMatics API
                forecast_data = await self._mock_meteomatics_api_call(username, password, lat, lon, current_time)

                for forecast in forecast_data:
                    weather_item = WeatherData(
                        id=f"meteomatics_{current_time.strftime('%Y%m%d_%H%M%S')}",
                        timestamp=forecast['timestamp'],
                        source='meteomatics',
                        temperature=forecast['temperature'],
                        humidity=forecast['humidity'],
                        wind_speed=forecast['wind_speed'],
                        wind_direction=forecast['wind_direction'],
                        pressure=forecast['pressure'],
                        cloud_cover=forecast['cloud_cover'],
                        metadata={
                            'location': location,
                            'api_response': forecast,
                        }
                    )
                    weather_data.append(weather_item)

                current_time += timedelta(hours=1)  # MeteoMatics interval

            except Exception as e:
                logger.error(f"Failed to fetch MeteoMatics data for {current_time}: {e}")
                current_time += timedelta(hours=1)
                continue

        return weather_data

    async def _mock_openweather_api_call(
        self,
        api_key: str,
        lat: float,
        lon: float,
        timestamp: datetime
    ) -> List[Dict[str, Any]]:
        """Mock OpenWeather API call for development."""
        # Simulate API response
        await asyncio.sleep(0.1)  # Simulate network delay

        return [{
            'timestamp': timestamp,
            'temperature': 25.0 + np.random.normal(0, 5),  # Celsius
            'humidity': 60.0 + np.random.normal(0, 10),    # %
            'wind_speed': 5.0 + np.random.normal(0, 2),    # m/s
            'wind_direction': np.random.uniform(0, 360),   # degrees
            'pressure': 1013.0 + np.random.normal(0, 10),  # hPa
            'cloud_cover': np.random.uniform(0, 100),      # %
        }]

    async def _mock_meteomatics_api_call(
        self,
        username: str,
        password: str,
        lat: float,
        lon: float,
        timestamp: datetime
    ) -> List[Dict[str, Any]]:
        """Mock MeteoMatics API call for development."""
        # Simulate API response
        await asyncio.sleep(0.1)  # Simulate network delay

        return [{
            'timestamp': timestamp,
            'temperature': 24.0 + np.random.normal(0, 3),  # Celsius
            'humidity': 65.0 + np.random.normal(0, 8),    # %
            'wind_speed': 4.5 + np.random.normal(0, 1.5), # m/s
            'wind_direction': np.random.uniform(0, 360),  # degrees
            'pressure': 1015.0 + np.random.normal(0, 8),  # hPa
            'cloud_cover': np.random.uniform(0, 100),     # %
        }]
