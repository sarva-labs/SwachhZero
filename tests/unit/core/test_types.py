"""Tests for shared type definitions."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from swachhzero.core.types import BoundingBox, DataModality, GeoPoint


class TestBoundingBox:
    def test_valid_bbox(self) -> None:
        bbox = BoundingBox(min_lon=-10.0, min_lat=40.0, max_lon=10.0, max_lat=50.0)
        assert bbox.as_tuple == (-10.0, 40.0, 10.0, 50.0)

    def test_invalid_longitude(self) -> None:
        with pytest.raises(ValidationError):
            BoundingBox(min_lon=-200.0, min_lat=0.0, max_lon=0.0, max_lat=0.0)


class TestGeoPoint:
    def test_valid_point(self) -> None:
        point = GeoPoint(longitude=77.5946, latitude=12.9716)
        assert point.altitude is None

    def test_point_with_altitude(self) -> None:
        point = GeoPoint(longitude=0.0, latitude=0.0, altitude=100.0)
        assert point.altitude == 100.0


class TestDataModality:
    def test_all_modalities(self) -> None:
        assert len(list(DataModality)) == 6
