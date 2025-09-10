"""Base classes for data ingestion."""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional

from ..exceptions import DataIngestionError
from .interfaces import DataSource, ThermalData


class BaseIngestionService(ABC):
    """Base class for data ingestion services."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self._validate_config()

    @abstractmethod
    def _validate_config(self) -> None:
        """Validate service configuration."""
        pass

    @abstractmethod
    async def fetch_data(
        self,
        source: DataSource,
        start_time: datetime,
        end_time: datetime,
        **kwargs
    ) -> List[ThermalData]:
        """Fetch thermal data from source."""
        pass

    @abstractmethod
    async def list_available_data(
        self,
        source: DataSource,
        start_time: datetime,
        end_time: datetime,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """List available data for the specified time range."""
        pass

    def validate_time_range(self, start_time: datetime, end_time: datetime) -> None:
        """Validate time range parameters."""
        if start_time >= end_time:
            raise DataIngestionError("start_time must be before end_time")

        if end_time > datetime.now():
            raise DataIngestionError("end_time cannot be in the future")
