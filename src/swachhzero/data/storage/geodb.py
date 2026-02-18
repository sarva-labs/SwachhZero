"""PostGIS geospatial database interface.

Provides an async client for inserting GeoJSON features, querying
by bounding box (ST_Intersects), k-nearest-neighbour queries,
radius/distance queries, and area computations.  Supports Point,
Polygon, and MultiPolygon geometries over an ``asyncpg`` pool.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from swachhzero.core.config import DatabaseSettings, get_settings
from swachhzero.core.exceptions import DataNotFoundError, DataStorageError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import BoundingBox, GeoPoint

__all__ = [
    "GeoDBClient",
    "GeoFeature",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class GeoFeature(BaseModel):
    """A geospatial feature with GeoJSON geometry and properties.

    Attributes:
        id: Feature identifier (auto-generated if omitted).
        geometry: GeoJSON-compliant geometry dict.
        properties: Arbitrary feature properties.
        srid: Spatial Reference System Identifier (default WGS 84).
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    geometry: dict[str, Any]
    properties: dict[str, Any] = Field(default_factory=dict)
    srid: int = 4326


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class GeoDBClient:
    """Async interface for PostGIS geospatial queries.

    Args:
        dsn: PostgreSQL+PostGIS connection string.  Falls back to
            :pyattr:`DatabaseSettings.postgres_dsn` when *None*.
        pool_size: Connection pool size.
    """

    def __init__(
        self,
        dsn: str | None = None,
        pool_size: int | None = None,
    ) -> None:
        settings = get_settings().database
        self._dsn = dsn or str(settings.postgres_dsn)
        self._pool_size = pool_size or settings.pool_size
        self._pool: Any = None
        logger.info("geodb_client_init", dsn=self._dsn[:40] + "…")

    # -- lifecycle -----------------------------------------------------------

    async def connect(self) -> None:
        """Create the ``asyncpg`` connection pool.

        Raises:
            DataStorageError: If the pool cannot be created.
        """
        try:
            import asyncpg  # type: ignore[import-untyped]

            self._pool = await asyncpg.create_pool(
                dsn=self._dsn,
                min_size=2,
                max_size=self._pool_size,
            )
            logger.info("geodb_connected", pool_size=self._pool_size)
        except Exception as exc:
            raise DataStorageError(
                "Failed to connect to PostGIS",
                details={"dsn": self._dsn, "error": str(exc)},
            ) from exc

    async def disconnect(self) -> None:
        """Close all pooled connections."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            logger.info("geodb_disconnected")

    async def __aenter__(self) -> GeoDBClient:
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.disconnect()

    def _ensure_pool(self) -> Any:
        if self._pool is None:
            raise DataStorageError(
                "GeoDBClient is not connected; call connect() first"
            )
        return self._pool

    # -- write operations ----------------------------------------------------

    async def insert_feature(
        self,
        table: str,
        geometry: dict[str, Any],
        properties: dict[str, Any] | None = None,
        *,
        srid: int = 4326,
    ) -> str:
        """Insert a GeoJSON feature.

        Uses ``ST_GeomFromGeoJSON`` to convert the geometry dict
        and ``ST_SetSRID`` to tag the coordinate system.

        Args:
            table: Target table (must have ``id``, ``geom``, ``properties`` columns).
            geometry: GeoJSON geometry dictionary.
            properties: Feature properties (stored as JSONB).
            srid: Spatial Reference ID.

        Returns:
            Inserted feature ID.

        Raises:
            DataStorageError: On insertion failure.
        """
        pool = self._ensure_pool()
        _validate_identifier(table)

        feature_id = str(uuid4())
        geojson_str = json.dumps(geometry)
        props_str = json.dumps(properties or {})

        query = (
            f"INSERT INTO {table} (id, geom, properties) VALUES ("
            f"$1, ST_SetSRID(ST_GeomFromGeoJSON($2), $3), $4::jsonb"
            f") RETURNING id"
        )

        try:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(query, feature_id, geojson_str, srid, props_str)
            fid = row["id"] if row else feature_id
            logger.info("feature_inserted", table=table, id=fid)
            return str(fid)
        except Exception as exc:
            raise DataStorageError(
                f"Failed to insert feature into {table}",
                details={"error": str(exc)},
            ) from exc

    # -- spatial queries -----------------------------------------------------

    async def query_bbox(
        self,
        table: str,
        bbox: BoundingBox,
        *,
        columns: list[str] | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Query features intersecting a bounding box.

        Uses ``ST_Intersects`` with ``ST_MakeEnvelope`` for the filter.

        Args:
            table: Table name.
            bbox: Geographic bounding box.
            columns: Optional column list (default ``*``).
            limit: Max rows.

        Returns:
            List of feature dicts.
        """
        pool = self._ensure_pool()
        _validate_identifier(table)

        select_cols = "*"
        if columns:
            for c in columns:
                _validate_identifier(c)
            select_cols = ", ".join(columns)

        query = (
            f"SELECT {select_cols} FROM {table} "
            f"WHERE ST_Intersects(geom, ST_MakeEnvelope($1, $2, $3, $4, 4326)) "
            f"LIMIT $5"
        )
        params = [bbox.min_lon, bbox.min_lat, bbox.max_lon, bbox.max_lat, limit]

        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(query, *params)
            result = [dict(row) for row in rows]
            logger.debug("bbox_query", table=table, hits=len(result))
            return result
        except Exception as exc:
            raise DataStorageError(
                f"BBox query failed on {table}",
                details={"error": str(exc)},
            ) from exc

    async def query_nearest(
        self,
        table: str,
        point: GeoPoint,
        *,
        limit: int = 10,
        max_distance_m: float = 10_000.0,
    ) -> list[dict[str, Any]]:
        """Find the *k* nearest features to a geographic point.

        Uses PostGIS ``<->`` distance operator with a distance filter.

        Args:
            table: Table name.
            point: Query centre.
            limit: Maximum results.
            max_distance_m: Radius cap in metres.

        Returns:
            Feature dicts ordered by distance (closest first).
        """
        pool = self._ensure_pool()
        _validate_identifier(table)

        query = (
            f"SELECT *, "
            f"ST_Distance(geom::geography, ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography) "
            f"  AS distance_m "
            f"FROM {table} "
            f"WHERE ST_DWithin(geom::geography, "
            f"  ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography, $3) "
            f"ORDER BY geom <-> ST_SetSRID(ST_MakePoint($1, $2), 4326) "
            f"LIMIT $4"
        )
        params = [point.longitude, point.latitude, max_distance_m, limit]

        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(query, *params)
            result = [dict(row) for row in rows]
            logger.debug("nearest_query", table=table, hits=len(result))
            return result
        except Exception as exc:
            raise DataStorageError(
                f"Nearest query failed on {table}",
                details={"error": str(exc)},
            ) from exc

    async def query_within_distance(
        self,
        table: str,
        point: GeoPoint,
        distance_m: float,
        *,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Query features within a radius of a point.

        Args:
            table: Table name.
            point: Query centre.
            distance_m: Radius in metres.
            limit: Maximum rows.

        Returns:
            Feature dicts within the radius, with ``distance_m`` column.
        """
        pool = self._ensure_pool()
        _validate_identifier(table)

        query = (
            f"SELECT *, "
            f"ST_Distance(geom::geography, ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography) "
            f"  AS distance_m "
            f"FROM {table} "
            f"WHERE ST_DWithin(geom::geography, "
            f"  ST_SetSRID(ST_MakePoint($1, $2), 4326)::geography, $3) "
            f"ORDER BY distance_m "
            f"LIMIT $4"
        )
        params = [point.longitude, point.latitude, distance_m, limit]

        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(query, *params)
            result = [dict(row) for row in rows]
            logger.debug("distance_query", table=table, hits=len(result))
            return result
        except Exception as exc:
            raise DataStorageError(
                f"Distance query failed on {table}",
                details={"error": str(exc)},
            ) from exc

    async def compute_area(
        self,
        table: str,
        geometry_col: str = "geom",
    ) -> list[dict[str, Any]]:
        """Compute the area of polygon geometries (in m²).

        Args:
            table: Table name.
            geometry_col: Geometry column.

        Returns:
            List of dicts with ``id`` and ``area_m2``.
        """
        pool = self._ensure_pool()
        _validate_identifier(table)
        _validate_identifier(geometry_col)

        query = (
            f"SELECT id, ST_Area({geometry_col}::geography) AS area_m2 "
            f"FROM {table}"
        )

        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(query)
            return [dict(row) for row in rows]
        except Exception as exc:
            raise DataStorageError(
                f"Area computation failed on {table}",
                details={"error": str(exc)},
            ) from exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_identifier(name: str) -> None:
    """Guard against SQL injection in dynamic identifiers."""
    import re

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise DataStorageError(
            f"Invalid SQL identifier: {name!r}",
            details={"hint": "Only [A-Za-z0-9_] allowed, must start with letter/underscore"},
        )
