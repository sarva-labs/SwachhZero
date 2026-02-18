"""TimescaleDB interface for time-series environmental data.

Provides an async client for batch-inserting sensor readings,
querying time ranges, retrieving latest values, running
time-bucketed aggregations, and creating downsampled views.
Uses connection pooling and parameterized queries throughout.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import uuid4

from pydantic import BaseModel, Field

from swachhzero.core.config import DatabaseSettings, get_settings
from swachhzero.core.exceptions import DataNotFoundError, DataStorageError
from swachhzero.core.logging import get_logger

__all__ = [
    "TimeSeriesClient",
    "Reading",
    "AggregationResult",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Reading(BaseModel):
    """A single sensor / measurement reading.

    Attributes:
        timestamp: Observation time (UTC).
        sensor_id: Identifier of the source sensor.
        value: Measured numeric value.
        unit: Measurement unit (e.g. ``"°C"``, ``"ppm"``).
        metadata: Arbitrary tags/labels.
    """

    timestamp: datetime
    sensor_id: str
    value: float
    unit: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class AggregationResult(BaseModel):
    """Result row from a time-bucketed aggregation query.

    Attributes:
        bucket: Start of the time bucket (UTC).
        agg_value: Aggregated value (avg, min, max, sum, count, …).
        agg_func: Name of the aggregation function applied.
        count: Number of readings in the bucket.
    """

    bucket: datetime
    agg_value: float
    agg_func: str = ""
    count: int = 0


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class TimeSeriesClient:
    """Async interface for TimescaleDB time-series operations.

    Wraps an ``asyncpg`` connection pool and exposes high-level
    methods for batch writes, range queries, latest-value lookups,
    aggregations, and continuous-aggregate creation.

    Args:
        dsn: PostgreSQL connection string.  Falls back to
            :pyattr:`DatabaseSettings.timescale_dsn` when *None*.
        pool_size: Connection pool size.
    """

    def __init__(
        self,
        dsn: str | None = None,
        pool_size: int | None = None,
    ) -> None:
        settings = get_settings().database
        self._dsn = dsn or str(settings.timescale_dsn)
        self._pool_size = pool_size or settings.pool_size
        self._pool: Any = None  # asyncpg.Pool once connected
        logger.info("timeseries_client_init", dsn=self._dsn[:40] + "…")

    # -- lifecycle -----------------------------------------------------------

    async def connect(self) -> None:
        """Establish the ``asyncpg`` connection pool.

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
            logger.info("timeseries_connected", pool_size=self._pool_size)
        except Exception as exc:
            raise DataStorageError(
                "Failed to connect to TimescaleDB",
                details={"dsn": self._dsn, "error": str(exc)},
            ) from exc

    async def disconnect(self) -> None:
        """Close all pooled connections."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            logger.info("timeseries_disconnected")

    async def __aenter__(self) -> TimeSeriesClient:
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.disconnect()

    def _ensure_pool(self) -> Any:
        if self._pool is None:
            raise DataStorageError(
                "TimeSeriesClient is not connected; call connect() first"
            )
        return self._pool

    # -- write operations ----------------------------------------------------

    async def write_readings(
        self,
        table: str,
        readings: Sequence[Reading | dict[str, Any]],
    ) -> int:
        """Batch-insert readings into a hypertable.

        Args:
            table: Target hypertable name.
            readings: Sequence of :class:`Reading` instances or dicts
                with at least ``timestamp``, ``sensor_id``, ``value``.

        Returns:
            Number of rows inserted.

        Raises:
            DataStorageError: On insertion failure.
        """
        pool = self._ensure_pool()

        rows: list[tuple[Any, ...]] = []
        for r in readings:
            if isinstance(r, dict):
                r = Reading(**r)
            rows.append((r.timestamp, r.sensor_id, r.value, r.unit, str(r.metadata)))

        _validate_identifier(table)

        query = (
            f"INSERT INTO {table} (time, sensor_id, value, unit, metadata) "
            "VALUES ($1, $2, $3, $4, $5)"
        )

        try:
            async with pool.acquire() as conn:
                await conn.executemany(query, rows)
        except Exception as exc:
            raise DataStorageError(
                f"Failed to insert readings into {table}",
                details={"count": len(rows), "error": str(exc)},
            ) from exc

        logger.info("readings_written", table=table, count=len(rows))
        return len(rows)

    # -- read operations -----------------------------------------------------

    async def query_range(
        self,
        table: str,
        start: datetime,
        end: datetime,
        *,
        filters: dict[str, Any] | None = None,
        order: str = "ASC",
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query readings within a time range.

        Args:
            table: Hypertable name.
            start: Inclusive start of the range (UTC).
            end: Exclusive end of the range (UTC).
            filters: Optional column=value equality filters.
            order: ``"ASC"`` or ``"DESC"``.
            limit: Maximum rows to return.

        Returns:
            List of row dicts.
        """
        pool = self._ensure_pool()
        _validate_identifier(table)

        conditions = ["time >= $1 AND time < $2"]
        params: list[Any] = [start, end]
        idx = 3

        if filters:
            for col, val in filters.items():
                _validate_identifier(col)
                conditions.append(f"{col} = ${idx}")
                params.append(val)
                idx += 1

        where = " AND ".join(conditions)
        order_clause = "ASC" if order.upper() == "ASC" else "DESC"
        query = f"SELECT * FROM {table} WHERE {where} ORDER BY time {order_clause}"

        if limit is not None:
            query += f" LIMIT ${idx}"
            params.append(limit)

        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(query, *params)
            return [dict(row) for row in rows]
        except Exception as exc:
            raise DataStorageError(
                f"Failed to query {table}",
                details={"error": str(exc)},
            ) from exc

    async def query_latest(
        self,
        table: str,
        *,
        filters: dict[str, Any] | None = None,
        limit: int = 1,
    ) -> list[dict[str, Any]]:
        """Retrieve the most recent readings.

        Args:
            table: Hypertable name.
            filters: Optional column=value equality filters.
            limit: Number of latest rows.

        Returns:
            List of row dicts ordered newest first.
        """
        pool = self._ensure_pool()
        _validate_identifier(table)

        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if filters:
            for col, val in filters.items():
                _validate_identifier(col)
                conditions.append(f"{col} = ${idx}")
                params.append(val)
                idx += 1

        where = (" WHERE " + " AND ".join(conditions)) if conditions else ""
        query = f"SELECT * FROM {table}{where} ORDER BY time DESC LIMIT ${idx}"
        params.append(limit)

        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(query, *params)
            return [dict(row) for row in rows]
        except Exception as exc:
            raise DataStorageError(
                f"Failed to query latest from {table}",
                details={"error": str(exc)},
            ) from exc

    async def aggregate(
        self,
        table: str,
        start: datetime,
        end: datetime,
        *,
        interval: str = "1 hour",
        agg_func: str = "avg",
        value_column: str = "value",
        filters: dict[str, Any] | None = None,
    ) -> list[AggregationResult]:
        """Run a time-bucketed aggregation.

        Args:
            table: Hypertable name.
            start: Range start (UTC).
            end: Range end (UTC).
            interval: Bucket width (PostgreSQL interval literal).
            agg_func: Aggregation function: ``avg``, ``min``, ``max``,
                ``sum``, or ``count``.
            value_column: Column to aggregate.
            filters: Optional equality filters.

        Returns:
            List of :class:`AggregationResult` rows.
        """
        pool = self._ensure_pool()
        _validate_identifier(table)
        _validate_identifier(value_column)

        allowed_aggs = {"avg", "min", "max", "sum", "count"}
        if agg_func.lower() not in allowed_aggs:
            raise DataStorageError(
                f"Unsupported aggregation function: {agg_func}",
                details={"allowed": list(allowed_aggs)},
            )

        conditions = ["time >= $1 AND time < $2"]
        params: list[Any] = [start, end]
        idx = 3

        if filters:
            for col, val in filters.items():
                _validate_identifier(col)
                conditions.append(f"{col} = ${idx}")
                params.append(val)
                idx += 1

        where = " AND ".join(conditions)
        agg_fn = agg_func.lower()

        query = (
            f"SELECT time_bucket('{interval}', time) AS bucket, "
            f"{agg_fn}({value_column}) AS agg_value, "
            f"count(*) AS cnt "
            f"FROM {table} WHERE {where} "
            f"GROUP BY bucket ORDER BY bucket"
        )

        try:
            async with pool.acquire() as conn:
                rows = await conn.fetch(query, *params)
            return [
                AggregationResult(
                    bucket=row["bucket"],
                    agg_value=float(row["agg_value"]) if row["agg_value"] is not None else 0.0,
                    agg_func=agg_fn,
                    count=row["cnt"],
                )
                for row in rows
            ]
        except Exception as exc:
            raise DataStorageError(
                f"Aggregation query failed on {table}",
                details={"error": str(exc)},
            ) from exc

    async def downsample(
        self,
        table: str,
        target_table: str,
        interval: str = "1 hour",
        *,
        agg_func: str = "avg",
        value_column: str = "value",
    ) -> None:
        """Create a continuous aggregate for down-sampling.

        Generates a materialized view that TimescaleDB keeps
        automatically up-to-date.

        Args:
            table: Source hypertable.
            target_table: Name for the continuous aggregate view.
            interval: Bucket interval.
            agg_func: Aggregation function.
            value_column: Column to aggregate.
        """
        pool = self._ensure_pool()
        _validate_identifier(table)
        _validate_identifier(target_table)
        _validate_identifier(value_column)

        ddl = (
            f"CREATE MATERIALIZED VIEW IF NOT EXISTS {target_table} "
            f"WITH (timescaledb.continuous) AS "
            f"SELECT time_bucket('{interval}', time) AS bucket, "
            f"sensor_id, "
            f"{agg_func}({value_column}) AS agg_value, "
            f"count(*) AS sample_count "
            f"FROM {table} "
            f"GROUP BY bucket, sensor_id "
            f"WITH NO DATA"
        )

        try:
            async with pool.acquire() as conn:
                await conn.execute(ddl)
            logger.info(
                "continuous_aggregate_created",
                source=table,
                target=target_table,
                interval=interval,
            )
        except Exception as exc:
            raise DataStorageError(
                f"Failed to create continuous aggregate {target_table}",
                details={"error": str(exc)},
            ) from exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_identifier(name: str) -> None:
    """Reject SQL identifiers that look suspicious.

    Only alphanumerics and underscores are allowed—this is a simple
    guard against SQL injection in dynamically composed queries.
    """
    import re

    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise DataStorageError(
            f"Invalid SQL identifier: {name!r}",
            details={"hint": "Only [A-Za-z0-9_] allowed, must start with letter/underscore"},
        )
