"""Shared type definitions and data models for SwachhZero.

Provides Pydantic models and type aliases used across the system
for consistent data representation and validation.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class DataModality(str, Enum):
    """Supported data modalities."""
    SATELLITE = "satellite"
    SENSOR = "sensor"
    OCEAN = "ocean"
    ATMOSPHERE = "atmosphere"
    ACOUSTIC = "acoustic"
    SOCIOECONOMIC = "socioeconomic"


class DataTier(str, Enum):
    """Medallion architecture data tiers."""
    BRONZE = "bronze"
    SILVER = "silver"
    GOLD = "gold"


class ModelFamily(str, Enum):
    """ML model families."""
    FOUNDATION = "foundation"
    PHYSICS = "physics"
    GRAPH = "graph"
    REINFORCEMENT = "reinforcement"
    FEDERATED = "federated"


class PredictionType(str, Enum):
    """Types of predictions."""
    CLIMATE = "climate"
    BIODIVERSITY = "biodiversity"
    AIR_QUALITY = "air_quality"
    WATER_QUALITY = "water_quality"
    LAND_USE = "land_use"
    CARBON = "carbon"
    POLICY = "policy"


class TimestampedModel(BaseModel):
    """Base model with automatic timestamps."""
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)


class IdentifiedModel(TimestampedModel):
    """Base model with UUID and timestamps."""
    id: UUID = Field(default_factory=uuid4)


class BoundingBox(BaseModel):
    """Geographic bounding box (WGS84)."""
    min_lon: float = Field(ge=-180.0, le=180.0)
    min_lat: float = Field(ge=-90.0, le=90.0)
    max_lon: float = Field(ge=-180.0, le=180.0)
    max_lat: float = Field(ge=-90.0, le=90.0)

    @property
    def as_tuple(self) -> tuple[float, float, float, float]:
        """Return bounding box as (min_lon, min_lat, max_lon, max_lat)."""
        return (self.min_lon, self.min_lat, self.max_lon, self.max_lat)


class GeoPoint(BaseModel):
    """Geographic point (WGS84)."""
    longitude: float = Field(ge=-180.0, le=180.0)
    latitude: float = Field(ge=-90.0, le=90.0)
    altitude: float | None = Field(default=None, description="Altitude in meters")


class SpatioTemporalExtent(BaseModel):
    """Combined spatial and temporal extent."""
    bbox: BoundingBox
    start_time: datetime
    end_time: datetime
    spatial_resolution: float | None = Field(default=None, description="Resolution in meters")
    temporal_resolution: str | None = Field(default=None, description="ISO 8601 duration")


class DataSource(IdentifiedModel):
    """Metadata for an external data source."""
    name: str
    modality: DataModality
    provider: str
    url: str
    description: str = ""
    update_frequency: str | None = None
    license: str | None = None


class DataRecord(IdentifiedModel):
    """A single ingested data record."""
    source_id: UUID
    modality: DataModality
    tier: DataTier = DataTier.BRONZE
    extent: SpatioTemporalExtent | None = None
    storage_path: str = ""
    size_bytes: int = 0
    checksum: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class Prediction(IdentifiedModel):
    """A model prediction result."""
    model_id: str
    model_version: str
    prediction_type: PredictionType
    extent: SpatioTemporalExtent
    values: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(ge=0.0, le=1.0, default=0.0)
    interpretability: dict[str, Any] = Field(default_factory=dict)
