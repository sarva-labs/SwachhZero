"""GraphQL type definitions for the SwachhZero API.

Defines class-based GraphQL types corresponding to core Pydantic models.
Uses a lightweight approach that works with or without the strawberry-graphql
library (falls back to plain dataclasses when strawberry is not installed).

Types
-----
* :class:`GQLDataSource` — data source metadata
* :class:`GQLDataRecord` — ingested data record
* :class:`GQLPrediction` — prediction result
* :class:`GQLScenario` — scenario simulation result
* :class:`GQLObservation` — citizen science observation
* :class:`GQLBoundingBox` — geographic bounding box
* :class:`GQLPageInfo` — pagination info
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from swachhzero.core.logging import get_logger

__all__ = [
    "GQLBoundingBox",
    "GQLCampaign",
    "GQLDataRecord",
    "GQLDataSource",
    "GQLModelInfo",
    "GQLObservation",
    "GQLPageInfo",
    "GQLPrediction",
    "GQLScenario",
    "GQLScenarioOutcome",
    "GQLTimeSeriesPoint",
]

logger = get_logger(__name__)

# Try to import strawberry for native GraphQL type decorators.
# Falls back to plain dataclasses if not installed.
try:
    import strawberry
    from strawberry.scalars import JSON

    _HAS_STRAWBERRY = True
except ImportError:
    _HAS_STRAWBERRY = False
    JSON = Any  # type: ignore[misc, assignment]

    class _StrawberryStub:
        """Stub decorator when strawberry is not installed."""
        @staticmethod
        def type(cls: type | None = None, **kwargs: Any) -> Any:
            if cls is None:
                return lambda c: dataclass(c)
            return dataclass(cls)

        @staticmethod
        def input(cls: type | None = None, **kwargs: Any) -> Any:
            if cls is None:
                return lambda c: dataclass(c)
            return dataclass(cls)

    strawberry = _StrawberryStub()  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Shared types
# ---------------------------------------------------------------------------

@strawberry.type(description="Geographic bounding box in WGS84")  # type: ignore[misc]
class GQLBoundingBox:
    """Geographic bounding box."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float


@strawberry.type(description="Pagination metadata")  # type: ignore[misc]
class GQLPageInfo:
    """Pagination information for list queries."""

    total: int = 0
    page: int = 1
    size: int = 20
    pages: int = 1
    has_next: bool = False
    has_previous: bool = False


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@strawberry.type(description="Registered data source metadata")  # type: ignore[misc]
class GQLDataSource:
    """Data source metadata for GraphQL queries."""

    id: str = ""
    name: str = ""
    modality: str = ""
    provider: str = ""
    url: str = ""
    description: str = ""
    update_frequency: str | None = None
    license: str | None = None
    record_count: int = 0
    created_at: str = ""


@strawberry.type(description="Ingested data record")  # type: ignore[misc]
class GQLDataRecord:
    """Data record for GraphQL queries."""

    id: str = ""
    source_id: str = ""
    modality: str = ""
    tier: str = ""
    storage_path: str = ""
    size_bytes: int = 0
    checksum: str = ""
    created_at: str = ""


# ---------------------------------------------------------------------------
# Prediction types
# ---------------------------------------------------------------------------

@strawberry.type(description="ML model information")  # type: ignore[misc]
class GQLModelInfo:
    """Available model metadata."""

    name: str = ""
    version: str = ""
    family: str = ""
    prediction_types: list[str] = field(default_factory=list)
    description: str = ""
    status: str = "available"


@strawberry.type(description="Model prediction result")  # type: ignore[misc]
class GQLPrediction:
    """Prediction result for GraphQL queries."""

    prediction_id: str = ""
    model_name: str = ""
    model_version: str = ""
    prediction_type: str = ""
    status: str = "pending"
    confidence: float = 0.0
    processing_time_ms: float | None = None
    created_at: str = ""
    completed_at: str | None = None


# ---------------------------------------------------------------------------
# Scenario types
# ---------------------------------------------------------------------------

@strawberry.type(description="Time-series data point")  # type: ignore[misc]
class GQLTimeSeriesPoint:
    """Single point in a projected time series."""

    year: int = 0
    value: float = 0.0
    lower_bound: float | None = None
    upper_bound: float | None = None


@strawberry.type(description="Scenario outcome metric with projections")  # type: ignore[misc]
class GQLScenarioOutcome:
    """Outcome metric from a scenario simulation."""

    metric: str = ""
    unit: str = ""
    final_value: float = 0.0
    change_from_baseline: float = 0.0
    description: str = ""


@strawberry.type(description="Scenario simulation result")  # type: ignore[misc]
class GQLScenario:
    """Scenario simulation result for GraphQL queries."""

    scenario_id: str = ""
    name: str = ""
    template: str | None = None
    description: str = ""
    status: str = "completed"
    region: str = "global"
    baseline_year: int = 2024
    time_horizon_years: int = 30
    summary: str = ""
    processing_time_ms: float = 0.0
    created_at: str = ""


# ---------------------------------------------------------------------------
# Citizen science types
# ---------------------------------------------------------------------------

@strawberry.type(description="Citizen science observation")  # type: ignore[misc]
class GQLObservation:
    """Citizen science observation for GraphQL queries."""

    id: str = ""
    observation_type: str = ""
    latitude: float = 0.0
    longitude: float = 0.0
    description: str = ""
    submitted_by: str = ""
    validation_score: float = 0.0
    validation_count: int = 0
    status: str = "pending"
    campaign_id: str | None = None
    created_at: str = ""


@strawberry.type(description="Citizen science campaign")  # type: ignore[misc]
class GQLCampaign:
    """Active campaign for GraphQL queries."""

    id: str = ""
    name: str = ""
    description: str = ""
    observation_type: str = ""
    status: str = "active"
    region: str = "global"
    start_date: str = ""
    end_date: str = ""
    goal_observations: int = 0
    current_observations: int = 0


# ---------------------------------------------------------------------------
# Input types
# ---------------------------------------------------------------------------

@strawberry.input(description="Prediction submission input")  # type: ignore[misc]
class GQLPredictionInput:
    """GraphQL input type for submitting predictions."""

    model_name: str = ""
    prediction_type: str = ""
    bbox: list[float] | None = None
    start_date: str | None = None
    end_date: str | None = None


@strawberry.input(description="Observation submission input")  # type: ignore[misc]
class GQLObservationInput:
    """GraphQL input type for submitting observations."""

    observation_type: str = ""
    latitude: float = 0.0
    longitude: float = 0.0
    description: str = ""
    campaign_id: str | None = None
