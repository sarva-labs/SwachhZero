"""Geospatial processing utilities.

Provides coordinate transformations (WGS84 ↔ Web Mercator ↔ UTM),
bounding-box operations, Slippy-map tile calculations, Haversine
distance, a lightweight spatial index, and geohash encoding/decoding.
All routines are pure-Python + NumPy with no GDAL dependency.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from swachhzero.core.logging import get_logger
from swachhzero.core.types import BoundingBox, GeoPoint

__all__ = [
    "CoordinateTransformer",
    "BoundingBoxOps",
    "TileCalculator",
    "HaversineDistance",
    "SpatialIndex",
    "GeoHashEncoder",
]

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_EARTH_RADIUS_M = 6_371_000.0
_WEB_MERCATOR_MAX_LAT = 85.06  # Mercator projection clip latitude
_BASE32 = "0123456789bcdefghjkmnpqrstuvwxyz"
_BASE32_MAP: dict[str, int] = {c: i for i, c in enumerate(_BASE32)}


# ---------------------------------------------------------------------------
# Coordinate Transformer
# ---------------------------------------------------------------------------

class CoordinateTransformer:
    """Convert between common coordinate reference systems.

    Supported CRS identifiers (EPSG codes):
    - **4326** — WGS 84 (lon/lat degrees)
    - **3857** — Web Mercator (meters)
    - **326xx** — UTM North zones (auto-detected from longitude)
    - **327xx** — UTM South zones
    """

    @staticmethod
    def wgs84_to_web_mercator(lon: float, lat: float) -> tuple[float, float]:
        """Convert WGS 84 (lon, lat) to Web Mercator (x, y) in metres."""
        lat = max(-_WEB_MERCATOR_MAX_LAT, min(_WEB_MERCATOR_MAX_LAT, lat))
        x = math.radians(lon) * _EARTH_RADIUS_M
        y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * _EARTH_RADIUS_M
        return x, y

    @staticmethod
    def web_mercator_to_wgs84(x: float, y: float) -> tuple[float, float]:
        """Convert Web Mercator (x, y) metres to WGS 84 (lon, lat)."""
        lon = math.degrees(x / _EARTH_RADIUS_M)
        lat = math.degrees(2 * math.atan(math.exp(y / _EARTH_RADIUS_M)) - math.pi / 2)
        return lon, lat

    @staticmethod
    def utm_zone_from_lon(longitude: float) -> int:
        """Return the UTM zone number (1–60) for a longitude."""
        return int((longitude + 180) / 6) % 60 + 1

    @staticmethod
    def wgs84_to_utm(lon: float, lat: float) -> tuple[float, float, int, str]:
        """Convert WGS 84 to UTM easting/northing.

        Returns:
            Tuple of (easting, northing, zone_number, zone_letter).
        """
        zone = CoordinateTransformer.utm_zone_from_lon(lon)
        hemisphere = "N" if lat >= 0 else "S"

        lat_rad = math.radians(lat)
        lon_rad = math.radians(lon)

        # WGS 84 ellipsoid
        a = 6_378_137.0
        f = 1 / 298.257223563
        e2 = 2 * f - f * f
        e_prime2 = e2 / (1 - e2)

        lon0 = math.radians((zone - 1) * 6 - 180 + 3)  # central meridian

        N = a / math.sqrt(1 - e2 * math.sin(lat_rad) ** 2)
        T = math.tan(lat_rad) ** 2
        C = e_prime2 * math.cos(lat_rad) ** 2
        A = math.cos(lat_rad) * (lon_rad - lon0)

        # Meridional arc
        M = a * (
            (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256) * lat_rad
            - (3 * e2 / 8 + 3 * e2**2 / 32 + 45 * e2**3 / 1024) * math.sin(2 * lat_rad)
            + (15 * e2**2 / 256 + 45 * e2**3 / 1024) * math.sin(4 * lat_rad)
            - (35 * e2**3 / 3072) * math.sin(6 * lat_rad)
        )

        k0 = 0.9996
        easting = k0 * N * (
            A
            + (1 - T + C) * A**3 / 6
            + (5 - 18 * T + T**2 + 72 * C - 58 * e_prime2) * A**5 / 120
        ) + 500_000.0

        northing = k0 * (
            M
            + N * math.tan(lat_rad) * (
                A**2 / 2
                + (5 - T + 9 * C + 4 * C**2) * A**4 / 24
                + (61 - 58 * T + T**2 + 600 * C - 330 * e_prime2) * A**6 / 720
            )
        )
        if lat < 0:
            northing += 10_000_000.0

        return easting, northing, zone, hemisphere

    @staticmethod
    def transform(
        lon: float,
        lat: float,
        from_crs: int = 4326,
        to_crs: int = 3857,
    ) -> tuple[float, float]:
        """Generic transform dispatcher.

        Args:
            lon: X coordinate / longitude.
            lat: Y coordinate / latitude.
            from_crs: Source EPSG code.
            to_crs: Target EPSG code.

        Returns:
            Tuple of (x, y) in the target CRS.
        """
        if from_crs == to_crs:
            return lon, lat
        if from_crs == 4326 and to_crs == 3857:
            return CoordinateTransformer.wgs84_to_web_mercator(lon, lat)
        if from_crs == 3857 and to_crs == 4326:
            return CoordinateTransformer.web_mercator_to_wgs84(lon, lat)
        if from_crs == 4326 and 32601 <= to_crs <= 32660:
            e, n, _z, _h = CoordinateTransformer.wgs84_to_utm(lon, lat)
            return e, n
        raise ValueError(f"Unsupported CRS transform: EPSG:{from_crs} → EPSG:{to_crs}")


# ---------------------------------------------------------------------------
# Bounding-box operations
# ---------------------------------------------------------------------------

class BoundingBoxOps:
    """Utility operations on :class:`BoundingBox` instances."""

    @staticmethod
    def intersection(a: BoundingBox, b: BoundingBox) -> BoundingBox | None:
        """Return the intersection of two bounding boxes, or ``None``."""
        min_lon = max(a.min_lon, b.min_lon)
        min_lat = max(a.min_lat, b.min_lat)
        max_lon = min(a.max_lon, b.max_lon)
        max_lat = min(a.max_lat, b.max_lat)
        if min_lon > max_lon or min_lat > max_lat:
            return None
        return BoundingBox(
            min_lon=min_lon, min_lat=min_lat, max_lon=max_lon, max_lat=max_lat,
        )

    @staticmethod
    def union(a: BoundingBox, b: BoundingBox) -> BoundingBox:
        """Return the smallest box enclosing both *a* and *b*."""
        return BoundingBox(
            min_lon=min(a.min_lon, b.min_lon),
            min_lat=min(a.min_lat, b.min_lat),
            max_lon=max(a.max_lon, b.max_lon),
            max_lat=max(a.max_lat, b.max_lat),
        )

    @staticmethod
    def contains(outer: BoundingBox, inner: BoundingBox) -> bool:
        """``True`` if *outer* fully contains *inner*."""
        return (
            outer.min_lon <= inner.min_lon
            and outer.min_lat <= inner.min_lat
            and outer.max_lon >= inner.max_lon
            and outer.max_lat >= inner.max_lat
        )

    @staticmethod
    def contains_point(bbox: BoundingBox, point: GeoPoint) -> bool:
        """``True`` if *point* lies inside *bbox*."""
        return (
            bbox.min_lon <= point.longitude <= bbox.max_lon
            and bbox.min_lat <= point.latitude <= bbox.max_lat
        )

    @staticmethod
    def buffer(bbox: BoundingBox, degrees: float) -> BoundingBox:
        """Expand *bbox* by *degrees* on each side (clamped to valid range)."""
        return BoundingBox(
            min_lon=max(-180.0, bbox.min_lon - degrees),
            min_lat=max(-90.0, bbox.min_lat - degrees),
            max_lon=min(180.0, bbox.max_lon + degrees),
            max_lat=min(90.0, bbox.max_lat + degrees),
        )

    @staticmethod
    def area_approx_km2(bbox: BoundingBox) -> float:
        """Approximate area of the bounding box in km².

        Uses a spherical Earth model; accuracy degrades near the poles.
        """
        lat_mid = math.radians((bbox.min_lat + bbox.max_lat) / 2)
        d_lat = math.radians(bbox.max_lat - bbox.min_lat)
        d_lon = math.radians(bbox.max_lon - bbox.min_lon)
        r_km = _EARTH_RADIUS_M / 1000.0
        height = d_lat * r_km
        width = d_lon * r_km * math.cos(lat_mid)
        return abs(height * width)


# ---------------------------------------------------------------------------
# Tile calculator (Slippy Map / TMS)
# ---------------------------------------------------------------------------

class TileCalculator:
    """Compute Slippy-map tile indices from geographic coordinates.

    Uses the standard OSM / Google Maps tiling scheme.
    """

    @staticmethod
    def lat_lon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int]:
        """Return (x_tile, y_tile) at the given zoom level.

        Args:
            lat: Latitude in degrees.
            lon: Longitude in degrees.
            zoom: Zoom level (0–22).

        Returns:
            Tuple of integer tile indices (x, y).
        """
        n = 2 ** zoom
        x = int((lon + 180.0) / 360.0 * n)
        lat_rad = math.radians(lat)
        y = int((1.0 - math.log(math.tan(lat_rad) + 1.0 / math.cos(lat_rad)) / math.pi) / 2.0 * n)
        x = max(0, min(n - 1, x))
        y = max(0, min(n - 1, y))
        return x, y

    @staticmethod
    def tile_to_lat_lon(x: int, y: int, zoom: int) -> tuple[float, float]:
        """Return the (lat, lon) of the north-west corner of a tile."""
        n = 2 ** zoom
        lon = x / n * 360.0 - 180.0
        lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
        lat = math.degrees(lat_rad)
        return lat, lon

    @staticmethod
    def tile_bbox(x: int, y: int, zoom: int) -> BoundingBox:
        """Return the bounding box of a tile."""
        nw_lat, nw_lon = TileCalculator.tile_to_lat_lon(x, y, zoom)
        se_lat, se_lon = TileCalculator.tile_to_lat_lon(x + 1, y + 1, zoom)
        return BoundingBox(
            min_lon=nw_lon, min_lat=se_lat, max_lon=se_lon, max_lat=nw_lat,
        )

    @staticmethod
    def tiles_for_bbox(bbox: BoundingBox, zoom: int) -> list[tuple[int, int]]:
        """Return all tiles covering a bounding box at a given zoom.

        Returns:
            List of (x, y) tile indices.
        """
        x_min, y_min = TileCalculator.lat_lon_to_tile(bbox.max_lat, bbox.min_lon, zoom)
        x_max, y_max = TileCalculator.lat_lon_to_tile(bbox.min_lat, bbox.max_lon, zoom)
        return [
            (x, y)
            for x in range(x_min, x_max + 1)
            for y in range(y_min, y_max + 1)
        ]


# ---------------------------------------------------------------------------
# Haversine distance
# ---------------------------------------------------------------------------

class HaversineDistance:
    """Great-circle distance between two :class:`GeoPoint` instances."""

    @staticmethod
    def distance_m(a: GeoPoint, b: GeoPoint) -> float:
        """Haversine distance in metres between *a* and *b*."""
        lat1, lat2 = math.radians(a.latitude), math.radians(b.latitude)
        dlat = lat2 - lat1
        dlon = math.radians(b.longitude - a.longitude)
        h = (
            math.sin(dlat / 2) ** 2
            + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
        )
        return 2 * _EARTH_RADIUS_M * math.asin(math.sqrt(h))

    @staticmethod
    def distance_km(a: GeoPoint, b: GeoPoint) -> float:
        """Haversine distance in kilometres."""
        return HaversineDistance.distance_m(a, b) / 1000.0

    @staticmethod
    def distance_matrix(points: list[GeoPoint]) -> np.ndarray:
        """Return an N×N distance matrix (metres) for a list of points.

        Uses vectorised NumPy for efficiency on large point sets.
        """
        n = len(points)
        lats = np.radians([p.latitude for p in points])
        lons = np.radians([p.longitude for p in points])

        dlat = lats[:, None] - lats[None, :]
        dlon = lons[:, None] - lons[None, :]

        h = (
            np.sin(dlat / 2) ** 2
            + np.cos(lats[:, None]) * np.cos(lats[None, :]) * np.sin(dlon / 2) ** 2
        )
        return 2 * _EARTH_RADIUS_M * np.arcsin(np.sqrt(h))


# ---------------------------------------------------------------------------
# Lightweight spatial index (R-tree-like grid)
# ---------------------------------------------------------------------------

@dataclass
class _SpatialEntry:
    """Internal entry stored in the spatial index."""
    id: str
    point: GeoPoint | None = None
    bbox: BoundingBox | None = None
    data: Any = None


class SpatialIndex:
    """Simple grid-based spatial index for point and bounding-box queries.

    Divides the world into a regular grid; each cell holds the entries
    whose location falls within it.  Supports insert, point-in-radius,
    and bbox-intersection queries.

    Args:
        resolution: Grid cell size in degrees (default 1.0).
    """

    def __init__(self, resolution: float = 1.0) -> None:
        self._res = resolution
        self._grid: dict[tuple[int, int], list[_SpatialEntry]] = {}
        self._entries: dict[str, _SpatialEntry] = {}
        logger.debug("spatial_index_created", resolution=resolution)

    def _cell(self, lon: float, lat: float) -> tuple[int, int]:
        return int(math.floor(lon / self._res)), int(math.floor(lat / self._res))

    def insert_point(self, id: str, point: GeoPoint, data: Any = None) -> None:  # noqa: A002
        """Insert a point with an identifier."""
        entry = _SpatialEntry(id=id, point=point, data=data)
        cell = self._cell(point.longitude, point.latitude)
        self._grid.setdefault(cell, []).append(entry)
        self._entries[id] = entry

    def insert_bbox(self, id: str, bbox: BoundingBox, data: Any = None) -> None:  # noqa: A002
        """Insert a bounding box with an identifier."""
        entry = _SpatialEntry(id=id, bbox=bbox, data=data)
        # Insert into all grid cells the bbox overlaps
        x_min, y_min = self._cell(bbox.min_lon, bbox.min_lat)
        x_max, y_max = self._cell(bbox.max_lon, bbox.max_lat)
        for cx in range(x_min, x_max + 1):
            for cy in range(y_min, y_max + 1):
                self._grid.setdefault((cx, cy), []).append(entry)
        self._entries[id] = entry

    def query_point(self, point: GeoPoint, radius_m: float) -> list[str]:
        """Return IDs of entries within *radius_m* metres of *point*."""
        # Estimate degree range from radius
        deg_approx = radius_m / (_EARTH_RADIUS_M * math.pi / 180)
        cx_min, cy_min = self._cell(
            point.longitude - deg_approx, point.latitude - deg_approx,
        )
        cx_max, cy_max = self._cell(
            point.longitude + deg_approx, point.latitude + deg_approx,
        )

        seen: set[str] = set()
        results: list[str] = []

        for cx in range(cx_min, cx_max + 1):
            for cy in range(cy_min, cy_max + 1):
                for entry in self._grid.get((cx, cy), []):
                    if entry.id in seen:
                        continue
                    seen.add(entry.id)
                    if entry.point is not None:
                        dist = HaversineDistance.distance_m(point, entry.point)
                        if dist <= radius_m:
                            results.append(entry.id)
                    elif entry.bbox is not None:
                        if BoundingBoxOps.contains_point(entry.bbox, point):
                            results.append(entry.id)

        return results

    def query_bbox(self, bbox: BoundingBox) -> list[str]:
        """Return IDs of entries intersecting *bbox*."""
        x_min, y_min = self._cell(bbox.min_lon, bbox.min_lat)
        x_max, y_max = self._cell(bbox.max_lon, bbox.max_lat)

        seen: set[str] = set()
        results: list[str] = []

        for cx in range(x_min, x_max + 1):
            for cy in range(y_min, y_max + 1):
                for entry in self._grid.get((cx, cy), []):
                    if entry.id in seen:
                        continue
                    seen.add(entry.id)
                    if entry.point is not None:
                        if BoundingBoxOps.contains_point(bbox, entry.point):
                            results.append(entry.id)
                    elif entry.bbox is not None:
                        if BoundingBoxOps.intersection(bbox, entry.bbox) is not None:
                            results.append(entry.id)

        return results

    @property
    def size(self) -> int:
        """Number of entries in the index."""
        return len(self._entries)


# ---------------------------------------------------------------------------
# Geohash encoder / decoder
# ---------------------------------------------------------------------------

class GeoHashEncoder:
    """Encode and decode `Geohash <https://en.wikipedia.org/wiki/Geohash>`_
    strings for spatial hashing at configurable precision.

    Precision guide (approx cell size):
    - 5 → ~4.9 km × 4.9 km
    - 6 → ~1.2 km × 0.6 km
    - 7 → ~153 m × 153 m
    - 8 → ~38 m × 19 m
    """

    @staticmethod
    def encode(lat: float, lon: float, precision: int = 7) -> str:
        """Encode (lat, lon) to a geohash string.

        Args:
            lat: Latitude (-90 to 90).
            lon: Longitude (-180 to 180).
            precision: Length of the resulting hash (default 7).

        Returns:
            Geohash string.
        """
        lat_range = (-90.0, 90.0)
        lon_range = (-180.0, 180.0)
        bits = 0
        bit_count = 0
        chars: list[str] = []
        even = True  # start with longitude

        while len(chars) < precision:
            if even:
                mid = (lon_range[0] + lon_range[1]) / 2
                if lon >= mid:
                    bits = (bits << 1) | 1
                    lon_range = (mid, lon_range[1])
                else:
                    bits <<= 1
                    lon_range = (lon_range[0], mid)
            else:
                mid = (lat_range[0] + lat_range[1]) / 2
                if lat >= mid:
                    bits = (bits << 1) | 1
                    lat_range = (mid, lat_range[1])
                else:
                    bits <<= 1
                    lat_range = (lat_range[0], mid)

            even = not even
            bit_count += 1

            if bit_count == 5:
                chars.append(_BASE32[bits])
                bits = 0
                bit_count = 0

        return "".join(chars)

    @staticmethod
    def decode(geohash: str) -> tuple[float, float]:
        """Decode a geohash string to the centre (lat, lon).

        Returns:
            Tuple of (latitude, longitude).
        """
        lat_range = [-90.0, 90.0]
        lon_range = [-180.0, 180.0]
        even = True

        for ch in geohash:
            idx = _BASE32_MAP.get(ch)
            if idx is None:
                raise ValueError(f"Invalid geohash character: '{ch}'")
            for bit in range(4, -1, -1):
                val = (idx >> bit) & 1
                if even:
                    mid = (lon_range[0] + lon_range[1]) / 2
                    if val:
                        lon_range[0] = mid
                    else:
                        lon_range[1] = mid
                else:
                    mid = (lat_range[0] + lat_range[1]) / 2
                    if val:
                        lat_range[0] = mid
                    else:
                        lat_range[1] = mid
                even = not even

        lat = (lat_range[0] + lat_range[1]) / 2
        lon = (lon_range[0] + lon_range[1]) / 2
        return lat, lon

    @staticmethod
    def bbox(geohash: str) -> BoundingBox:
        """Return the bounding box for a geohash cell."""
        lat_range = [-90.0, 90.0]
        lon_range = [-180.0, 180.0]
        even = True

        for ch in geohash:
            idx = _BASE32_MAP.get(ch)
            if idx is None:
                raise ValueError(f"Invalid geohash character: '{ch}'")
            for bit in range(4, -1, -1):
                val = (idx >> bit) & 1
                if even:
                    mid = (lon_range[0] + lon_range[1]) / 2
                    if val:
                        lon_range[0] = mid
                    else:
                        lon_range[1] = mid
                else:
                    mid = (lat_range[0] + lat_range[1]) / 2
                    if val:
                        lat_range[0] = mid
                    else:
                        lat_range[1] = mid
                even = not even

        return BoundingBox(
            min_lon=lon_range[0],
            min_lat=lat_range[0],
            max_lon=lon_range[1],
            max_lat=lat_range[1],
        )

    @staticmethod
    def neighbours(geohash: str) -> list[str]:
        """Return the 8 neighbouring geohash cells."""
        lat, lon = GeoHashEncoder.decode(geohash)
        prec = len(geohash)
        cell_bbox = GeoHashEncoder.bbox(geohash)
        dlat = cell_bbox.max_lat - cell_bbox.min_lat
        dlon = cell_bbox.max_lon - cell_bbox.min_lon

        offsets = [
            (-dlat, -dlon), (-dlat, 0), (-dlat, dlon),
            (0, -dlon),                   (0, dlon),
            (dlat, -dlon),  (dlat, 0),   (dlat, dlon),
        ]
        result: list[str] = []
        for olat, olon in offsets:
            nlat = lat + olat
            nlon = lon + olon
            if -90 <= nlat <= 90 and -180 <= nlon <= 180:
                result.append(GeoHashEncoder.encode(nlat, nlon, prec))
        return result
