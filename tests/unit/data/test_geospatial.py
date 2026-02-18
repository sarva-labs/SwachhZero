"""Tests for geospatial processing utilities.

Validates HaversineDistance, BoundingBoxOps, TileCalculator,
GeoHashEncoder, and CoordinateTransformer.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from swachhzero.core.types import BoundingBox, GeoPoint
from swachhzero.data.processing.geospatial import (
    BoundingBoxOps,
    CoordinateTransformer,
    GeoHashEncoder,
    HaversineDistance,
    TileCalculator,
)


# ---------------------------------------------------------------------------
# HaversineDistance
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestHaversineDistance:
    def test_london_paris_distance(self) -> None:
        """London ↔ Paris ≈ 344 km (known geodesic)."""
        london = GeoPoint(longitude=-0.1278, latitude=51.5074)
        paris = GeoPoint(longitude=2.3522, latitude=48.8566)
        dist_km = HaversineDistance.distance_km(london, paris)
        assert 340.0 < dist_km < 350.0

    def test_zero_distance_same_point(self) -> None:
        p = GeoPoint(longitude=0.0, latitude=0.0)
        assert HaversineDistance.distance_m(p, p) == pytest.approx(0.0, abs=1e-6)

    def test_antipodal_half_circumference(self) -> None:
        """Distance between antipodal points ≈ half Earth circumference (~20015 km)."""
        a = GeoPoint(longitude=0.0, latitude=0.0)
        b = GeoPoint(longitude=180.0, latitude=0.0)
        dist_km = HaversineDistance.distance_km(a, b)
        assert 20000.0 < dist_km < 20100.0

    def test_distance_matrix_shape(self) -> None:
        points = [
            GeoPoint(longitude=0.0, latitude=0.0),
            GeoPoint(longitude=1.0, latitude=1.0),
            GeoPoint(longitude=2.0, latitude=2.0),
        ]
        matrix = HaversineDistance.distance_matrix(points)
        assert matrix.shape == (3, 3)
        # Diagonal should be zero
        np.testing.assert_array_almost_equal(np.diag(matrix), 0.0, decimal=3)

    def test_distance_matrix_symmetry(self) -> None:
        points = [
            GeoPoint(longitude=-73.9857, latitude=40.7484),
            GeoPoint(longitude=2.3522, latitude=48.8566),
        ]
        matrix = HaversineDistance.distance_matrix(points)
        assert matrix[0, 1] == pytest.approx(matrix[1, 0], rel=1e-6)


# ---------------------------------------------------------------------------
# BoundingBoxOps
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBoundingBoxOps:
    def test_intersection_overlapping(self) -> None:
        a = BoundingBox(min_lon=0, min_lat=0, max_lon=10, max_lat=10)
        b = BoundingBox(min_lon=5, min_lat=5, max_lon=15, max_lat=15)
        result = BoundingBoxOps.intersection(a, b)
        assert result is not None
        assert result.min_lon == 5
        assert result.min_lat == 5
        assert result.max_lon == 10
        assert result.max_lat == 10

    def test_intersection_no_overlap(self) -> None:
        a = BoundingBox(min_lon=0, min_lat=0, max_lon=5, max_lat=5)
        b = BoundingBox(min_lon=10, min_lat=10, max_lon=15, max_lat=15)
        assert BoundingBoxOps.intersection(a, b) is None

    def test_union_encloses_both(self) -> None:
        a = BoundingBox(min_lon=-10, min_lat=-10, max_lon=0, max_lat=0)
        b = BoundingBox(min_lon=5, min_lat=5, max_lon=15, max_lat=15)
        result = BoundingBoxOps.union(a, b)
        assert result.min_lon == -10
        assert result.max_lon == 15
        assert result.min_lat == -10
        assert result.max_lat == 15

    def test_contains_point(self) -> None:
        bbox = BoundingBox(min_lon=0, min_lat=0, max_lon=10, max_lat=10)
        inside = GeoPoint(longitude=5.0, latitude=5.0)
        outside = GeoPoint(longitude=15.0, latitude=5.0)
        assert BoundingBoxOps.contains_point(bbox, inside) is True
        assert BoundingBoxOps.contains_point(bbox, outside) is False

    def test_area_approx(self) -> None:
        bbox = BoundingBox(min_lon=0, min_lat=0, max_lon=1, max_lat=1)
        area = BoundingBoxOps.area_approx_km2(bbox)
        # ~1° × 1° at equator ≈ 111 km × 111 km ≈ 12,321 km²
        assert 12000 < area < 12500


# ---------------------------------------------------------------------------
# TileCalculator
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTileCalculator:
    def test_lat_lon_to_tile_zoom_0(self) -> None:
        """At zoom 0 everything is tile (0, 0)."""
        x, y = TileCalculator.lat_lon_to_tile(0, 0, 0)
        assert x == 0
        assert y == 0

    def test_roundtrip_tile_to_latlon(self) -> None:
        """Converting to tile and back gives approximate original location."""
        lat_orig, lon_orig = 48.8566, 2.3522  # Paris
        zoom = 10
        x, y = TileCalculator.lat_lon_to_tile(lat_orig, lon_orig, zoom)
        lat_back, lon_back = TileCalculator.tile_to_lat_lon(x, y, zoom)
        # Should be within ~0.5° at zoom 10
        assert abs(lat_back - lat_orig) < 0.5
        assert abs(lon_back - lon_orig) < 0.5

    def test_tiles_for_bbox(self) -> None:
        bbox = BoundingBox(min_lon=2.0, min_lat=48.0, max_lon=3.0, max_lat=49.0)
        tiles = TileCalculator.tiles_for_bbox(bbox, zoom=8)
        assert len(tiles) > 0
        assert all(isinstance(t, tuple) and len(t) == 2 for t in tiles)

    def test_tile_bbox_returns_valid_bbox(self) -> None:
        bbox = TileCalculator.tile_bbox(0, 0, 1)
        assert bbox.min_lon < bbox.max_lon
        assert bbox.min_lat < bbox.max_lat


# ---------------------------------------------------------------------------
# GeoHashEncoder
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGeoHashEncoder:
    def test_encode_decode_roundtrip(self) -> None:
        """Encoding then decoding produces coordinates within precision tolerance."""
        lat_orig, lon_orig = 48.8566, 2.3522
        precision = 8
        geohash = GeoHashEncoder.encode(lat_orig, lon_orig, precision)
        lat_dec, lon_dec = GeoHashEncoder.decode(geohash)
        # Precision 8 ≈ ±19m → should be within 0.001°
        assert abs(lat_dec - lat_orig) < 0.001
        assert abs(lon_dec - lon_orig) < 0.001

    def test_encode_length(self) -> None:
        geohash = GeoHashEncoder.encode(51.5074, -0.1278, precision=7)
        assert len(geohash) == 7

    def test_bbox_covers_point(self) -> None:
        lat, lon = 40.7484, -73.9857
        geohash = GeoHashEncoder.encode(lat, lon, precision=6)
        bbox = GeoHashEncoder.bbox(geohash)
        assert bbox.min_lat <= lat <= bbox.max_lat
        assert bbox.min_lon <= lon <= bbox.max_lon

    def test_neighbours_count(self) -> None:
        geohash = GeoHashEncoder.encode(0.0, 0.0, precision=5)
        neighbours = GeoHashEncoder.neighbours(geohash)
        assert len(neighbours) == 8


# ---------------------------------------------------------------------------
# CoordinateTransformer
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCoordinateTransformer:
    def test_wgs84_to_web_mercator_roundtrip(self) -> None:
        lon, lat = 2.3522, 48.8566
        x, y = CoordinateTransformer.wgs84_to_web_mercator(lon, lat)
        lon2, lat2 = CoordinateTransformer.web_mercator_to_wgs84(x, y)
        assert lon2 == pytest.approx(lon, abs=1e-4)
        assert lat2 == pytest.approx(lat, abs=1e-4)

    def test_web_mercator_origin(self) -> None:
        x, y = CoordinateTransformer.wgs84_to_web_mercator(0.0, 0.0)
        assert x == pytest.approx(0.0, abs=1.0)
        assert y == pytest.approx(0.0, abs=1.0)

    def test_transform_identity(self) -> None:
        lon, lat = 10.0, 20.0
        result = CoordinateTransformer.transform(lon, lat, from_crs=4326, to_crs=4326)
        assert result == (lon, lat)

    def test_utm_zone_from_lon(self) -> None:
        assert CoordinateTransformer.utm_zone_from_lon(0.0) == 31
        assert CoordinateTransformer.utm_zone_from_lon(-180.0) == 1
        assert CoordinateTransformer.utm_zone_from_lon(179.0) == 60
