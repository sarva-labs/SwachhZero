"""Shared test fixtures for SwachhZero test suite."""

from __future__ import annotations

from typing import Any, Generator
from unittest.mock import MagicMock
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from swachhzero.api.app import create_app
from swachhzero.core.config import Environment, Settings
from swachhzero.core.types import (
    BoundingBox,
    DataModality,
    DataRecord,
    DataTier,
    SpatioTemporalExtent,
)


# ---------------------------------------------------------------------------
# Settings & API client
# ---------------------------------------------------------------------------


@pytest.fixture
def test_settings() -> Settings:
    """Create test settings with safe defaults."""
    return Settings(environment=Environment.TESTING, debug=True, log_level="DEBUG")


@pytest.fixture
def client() -> TestClient:
    """Create a test client for the API."""
    app = create_app()
    return TestClient(app)


# ---------------------------------------------------------------------------
# Mock services
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_redis() -> Generator[MagicMock, None, None]:
    """Mock Redis client."""
    mock = MagicMock()
    mock.get.return_value = None
    mock.set.return_value = True
    yield mock


# ---------------------------------------------------------------------------
# Data fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_bbox() -> BoundingBox:
    """Standard bounding box for testing (roughly Western Europe)."""
    return BoundingBox(
        min_lon=-10.0,
        min_lat=35.0,
        max_lon=30.0,
        max_lat=60.0,
    )


@pytest.fixture
def sample_data_record() -> DataRecord:
    """A sample DataRecord with all fields populated."""
    from datetime import datetime, timezone

    return DataRecord(
        source_id=uuid4(),
        modality=DataModality.SATELLITE,
        tier=DataTier.BRONZE,
        extent=SpatioTemporalExtent(
            bbox=BoundingBox(
                min_lon=-5.0,
                min_lat=40.0,
                max_lon=10.0,
                max_lat=50.0,
            ),
            start_time=datetime(2024, 1, 1, tzinfo=timezone.utc),
            end_time=datetime(2024, 1, 31, tzinfo=timezone.utc),
            spatial_resolution=10.0,
            temporal_resolution="P1D",
        ),
        storage_path="s3://swachhzero-data/bronze/sentinel2/2024/01/",
        size_bytes=1_048_576,
        checksum="sha256:abc123",
        metadata={"bands": 12, "crs": "EPSG:4326"},
    )


# ---------------------------------------------------------------------------
# Model fixtures (tiny configs for CPU-only testing)
# ---------------------------------------------------------------------------


@pytest.fixture
def tiny_model_config() -> dict[str, Any]:
    """Small EarthModelConfig dict for CPU tests.

    Can be passed to ``EarthModelConfig(**tiny_model_config)``.
    """
    return {
        "embed_dim": 32,
        "num_heads": 2,
        "depth": 1,
        "mlp_ratio": 2.0,
        "dropout": 0.0,
        "num_latents": 8,
        "modalities": ["satellite"],
        "patch_size": 8,
        "image_size": 32,
        "in_channels": 3,
        "climate_variables": 2,
        "climate_time_steps": 4,
        "climate_grid_h": 8,
        "climate_grid_w": 8,
        "ts_input_dim": 4,
        "max_seq_len": 16,
        "freq_bins": 32,
        "time_frames": 32,
        "num_continuous": 4,
        "categorical_sizes": [],
        "num_classes": 3,
        "regression_targets": 1,
        "modality_drop_rate": 0.0,
        "encoder_depth": 1,
    }


# ---------------------------------------------------------------------------
# RL fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_climate_state() -> np.ndarray:
    """Numpy array representing a climate environment state (8-D).

    Layout: [temp_anomaly, co2, renewable_frac, gdp_per_capita,
             forest_cover, ocean_ph, population, energy_demand]
    """
    return np.array(
        [1.2, 420.0, 0.15, 12_000.0, 0.31, 8.07, 8.0, 580.0],
        dtype=np.float32,
    )
