"""IoT sensor network data ingestion pipeline.

Queries the OpenAQ v3 API for air-quality monitoring stations and
measurements (PM2.5, PM10, O₃, NO₂, SO₂, CO, etc.) within a
geographic bounding box and date range, then produces Bronze-tier
DataRecords for downstream processing.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, Field

from swachhzero.core.exceptions import DataIngestionError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import (
    BoundingBox,
    DataModality,
    DataRecord,
    DataTier,
    GeoPoint,
    SpatioTemporalExtent,
)

__all__ = [
    "SensorIngestor",
    "SensorStation",
    "SensorReading",
    "AirQualityParameter",
]

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_OPENAQ_BASE_URL = "https://api.openaq.org/v3"
_DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=30.0, write=10.0, pool=10.0)
_MAX_PAGE_SIZE = 1000


class AirQualityParameter(str, Enum):
    """Standard air-quality parameters supported by OpenAQ."""

    PM25 = "pm25"
    PM10 = "pm10"
    O3 = "o3"
    NO2 = "no2"
    SO2 = "so2"
    CO = "co"
    BC = "bc"
    NO = "no"
    NOX = "nox"
    PM1 = "pm1"


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class SensorStation(BaseModel):
    """An air-quality monitoring station from OpenAQ."""

    station_id: int = Field(description="OpenAQ location (station) ID")
    name: str = Field(description="Human-readable station name")
    location: GeoPoint = Field(description="Station geographic position")
    city: str | None = Field(default=None, description="City the station resides in")
    country: str | None = Field(default=None, description="ISO-3166-1 alpha-2 country code")
    is_mobile: bool = Field(default=False, description="Whether the station is mobile")
    parameters: list[str] = Field(
        default_factory=list,
        description="Parameters measured at this station (e.g. pm25, no2)",
    )
    source_name: str | None = Field(
        default=None,
        description="Data provider / source network name",
    )
    last_updated: datetime | None = Field(
        default=None,
        description="Timestamp of the most recent measurement",
    )


class SensorReading(BaseModel):
    """A single air-quality measurement from OpenAQ."""

    station_id: int = Field(description="OpenAQ location ID that produced this reading")
    parameter: str = Field(description="Measured parameter (e.g. pm25)")
    value: float = Field(description="Measured value")
    unit: str = Field(description="Measurement unit (e.g. µg/m³, ppm)")
    timestamp: datetime = Field(description="UTC timestamp of the measurement")
    location: GeoPoint | None = Field(default=None, description="Measurement location")
    averaging_period: str | None = Field(
        default=None,
        description="Averaging period (e.g. '1 hour')",
    )


# ---------------------------------------------------------------------------
# Ingestor
# ---------------------------------------------------------------------------


class SensorIngestor:
    """Ingests real-time and historical air-quality data from OpenAQ.

    Provides methods to discover monitoring stations within a bounding box,
    fetch individual parameter readings, and run a full ingestion pipeline
    that produces ``DataRecord`` objects.

    Example::

        ingestor = SensorIngestor(api_key="your-openaq-key")
        records = await ingestor.ingest(
            bbox=BoundingBox(min_lon=72.8, min_lat=18.9, max_lon=72.9, max_lat=19.1),
            start_date=datetime(2024, 6, 1),
            end_date=datetime(2024, 6, 30),
            parameters=[AirQualityParameter.PM25, AirQualityParameter.NO2],
        )
        await ingestor.close()
    """

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = _OPENAQ_BASE_URL,
        timeout: httpx.Timeout | None = None,
        source_id: UUID | None = None,
    ) -> None:
        """Initialise the sensor ingestor.

        Args:
            api_key: Optional OpenAQ API key for higher rate limits.
            base_url: Base URL for the OpenAQ API (v3).
            timeout: Custom ``httpx.Timeout``.
            source_id: UUID stamped on all produced ``DataRecord`` objects.
        """
        self.source_id = source_id or uuid4()
        headers: dict[str, str] = {"Accept": "application/json"}
        if api_key:
            headers["X-API-Key"] = api_key

        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout or _DEFAULT_TIMEOUT,
            headers=headers,
            follow_redirects=True,
        )
        logger.info(
            "sensor_ingestor_initialized",
            base_url=base_url,
            has_api_key=bool(api_key),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def fetch_stations(
        self,
        bbox: BoundingBox,
        *,
        limit: int = 200,
    ) -> list[SensorStation]:
        """List air-quality monitoring stations inside *bbox*.

        Args:
            bbox: Geographic bounding box to search within.
            limit: Maximum number of stations to return.

        Returns:
            List of :class:`SensorStation` objects.

        Raises:
            DataIngestionError: On HTTP or parsing errors.
        """
        logger.info("sensor_fetch_stations_start", bbox=bbox.as_tuple)

        params: dict[str, Any] = {
            "bbox": f"{bbox.min_lon},{bbox.min_lat},{bbox.max_lon},{bbox.max_lat}",
            "limit": min(limit, _MAX_PAGE_SIZE),
        }

        try:
            resp = await self._client.get("/locations", params=params)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            raise DataIngestionError(
                f"OpenAQ locations request failed (HTTP {exc.response.status_code})",
                details={"url": str(exc.request.url), "status": exc.response.status_code},
            ) from exc
        except httpx.RequestError as exc:
            raise DataIngestionError(
                f"OpenAQ locations request error: {exc}",
                details={"url": str(exc.request.url)},
            ) from exc

        stations: list[SensorStation] = []
        for item in data.get("results", []):
            station = self._parse_station(item)
            if station is not None:
                stations.append(station)

        logger.info("sensor_fetch_stations_complete", count=len(stations))
        return stations

    async def fetch_readings(
        self,
        bbox: BoundingBox,
        start_date: datetime,
        end_date: datetime,
        parameter: str = AirQualityParameter.PM25.value,
        *,
        limit: int = 5000,
    ) -> list[SensorReading]:
        """Fetch air-quality measurements within *bbox* and date range.

        Args:
            bbox: Geographic bounding box.
            start_date: Start of temporal range (UTC).
            end_date: End of temporal range (UTC).
            parameter: The pollutant parameter to query (e.g. ``"pm25"``).
            limit: Maximum readings to fetch.

        Returns:
            List of :class:`SensorReading` objects.

        Raises:
            DataIngestionError: On HTTP or parsing errors.
        """
        logger.info(
            "sensor_fetch_readings_start",
            bbox=bbox.as_tuple,
            parameter=parameter,
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
        )

        readings: list[SensorReading] = []
        page = 1

        while len(readings) < limit:
            params: dict[str, Any] = {
                "bbox": f"{bbox.min_lon},{bbox.min_lat},{bbox.max_lon},{bbox.max_lat}",
                "parameter": parameter,
                "date_from": start_date.isoformat(),
                "date_to": end_date.isoformat(),
                "limit": min(limit - len(readings), _MAX_PAGE_SIZE),
                "page": page,
            }

            try:
                resp = await self._client.get("/measurements", params=params)
                resp.raise_for_status()
                data = resp.json()
            except httpx.HTTPStatusError as exc:
                raise DataIngestionError(
                    f"OpenAQ measurements request failed (HTTP {exc.response.status_code})",
                    details={"url": str(exc.request.url), "status": exc.response.status_code},
                ) from exc
            except httpx.RequestError as exc:
                raise DataIngestionError(
                    f"OpenAQ measurements request error: {exc}",
                    details={"url": str(exc.request.url)},
                ) from exc

            results = data.get("results", [])
            if not results:
                break

            for item in results:
                reading = self._parse_reading(item)
                if reading is not None:
                    readings.append(reading)

            page += 1

        logger.info(
            "sensor_fetch_readings_complete",
            parameter=parameter,
            count=len(readings),
        )
        return readings

    async def ingest(
        self,
        bbox: BoundingBox,
        start_date: datetime,
        end_date: datetime,
        parameters: list[str] | None = None,
        *,
        limit_per_parameter: int = 5000,
    ) -> list[DataRecord]:
        """Run the full sensor ingestion pipeline.

        Fetches readings for each requested air-quality parameter inside
        *bbox* and date range, then wraps them into ``DataRecord`` objects.

        Args:
            bbox: Geographic bounding box.
            start_date: Start of temporal range.
            end_date: End of temporal range.
            parameters: List of pollutant parameter names; defaults to
                ``["pm25", "pm10", "o3", "no2"]``.
            limit_per_parameter: Max readings to fetch per parameter.

        Returns:
            List of :class:`DataRecord` objects (one per parameter).

        Raises:
            DataIngestionError: On upstream API failures.
        """
        if parameters is None:
            parameters = [
                AirQualityParameter.PM25.value,
                AirQualityParameter.PM10.value,
                AirQualityParameter.O3.value,
                AirQualityParameter.NO2.value,
            ]

        logger.info(
            "sensor_ingest_start",
            bbox=bbox.as_tuple,
            parameters=parameters,
        )

        records: list[DataRecord] = []

        for param in parameters:
            try:
                readings = await self.fetch_readings(
                    bbox=bbox,
                    start_date=start_date,
                    end_date=end_date,
                    parameter=param,
                    limit=limit_per_parameter,
                )
            except DataIngestionError:
                logger.warning(
                    "sensor_ingest_param_failed",
                    parameter=param,
                    exc_info=True,
                )
                continue

            if not readings:
                logger.debug("sensor_ingest_no_readings", parameter=param)
                continue

            # Serialise readings into a DataRecord
            values = [
                {
                    "station_id": r.station_id,
                    "value": r.value,
                    "unit": r.unit,
                    "timestamp": r.timestamp.isoformat(),
                }
                for r in readings
            ]

            record = DataRecord(
                source_id=self.source_id,
                modality=DataModality.SENSOR,
                tier=DataTier.BRONZE,
                extent=SpatioTemporalExtent(
                    bbox=bbox,
                    start_time=start_date,
                    end_time=end_date,
                ),
                size_bytes=len(str(values).encode()),
                metadata={
                    "parameter": param,
                    "reading_count": len(readings),
                    "readings": values,
                },
            )
            records.append(record)

        logger.info(
            "sensor_ingest_complete",
            records_created=len(records),
            parameters=parameters,
        )
        return records

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_station(item: dict[str, Any]) -> SensorStation | None:
        """Parse an OpenAQ ``/locations`` result into a :class:`SensorStation`.

        Returns ``None`` if essential fields are missing.
        """
        try:
            coords = item.get("coordinates", {})
            lon = coords.get("longitude")
            lat = coords.get("latitude")
            if lon is None or lat is None:
                return None

            param_names: list[str] = []
            for p in item.get("parameters", []):
                name = p.get("parameter") if isinstance(p, dict) else str(p)
                if name:
                    param_names.append(name)

            last_updated = None
            if item.get("lastUpdated"):
                try:
                    last_updated = datetime.fromisoformat(
                        str(item["lastUpdated"]).replace("Z", "+00:00")
                    )
                except ValueError:
                    pass

            return SensorStation(
                station_id=int(item.get("id", 0)),
                name=item.get("name", "Unknown"),
                location=GeoPoint(longitude=float(lon), latitude=float(lat)),
                city=item.get("city"),
                country=item.get("country"),
                is_mobile=bool(item.get("isMobile", False)),
                parameters=param_names,
                source_name=item.get("sourceName"),
                last_updated=last_updated,
            )
        except (TypeError, ValueError) as exc:
            logger.debug("sensor_parse_station_error", error=str(exc))
            return None

    @staticmethod
    def _parse_reading(item: dict[str, Any]) -> SensorReading | None:
        """Parse an OpenAQ ``/measurements`` result into a :class:`SensorReading`.

        Returns ``None`` if essential fields are missing.
        """
        try:
            value = item.get("value")
            if value is None:
                return None

            coords = item.get("coordinates", {})
            location: GeoPoint | None = None
            if coords.get("longitude") is not None and coords.get("latitude") is not None:
                location = GeoPoint(
                    longitude=float(coords["longitude"]),
                    latitude=float(coords["latitude"]),
                )

            ts_str = item.get("date", {}).get("utc", "")
            try:
                timestamp = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                timestamp = datetime.utcnow()

            return SensorReading(
                station_id=int(item.get("locationId", item.get("location", 0))),
                parameter=item.get("parameter", "unknown"),
                value=float(value),
                unit=item.get("unit", ""),
                timestamp=timestamp,
                location=location,
                averaging_period=item.get("averagingPeriod", {}).get("value"),
            )
        except (TypeError, ValueError) as exc:
            logger.debug("sensor_parse_reading_error", error=str(exc))
            return None

    async def close(self) -> None:
        """Close the underlying HTTP client and release resources."""
        await self._client.aclose()
        logger.info("sensor_ingestor_closed")
