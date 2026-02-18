"""Ocean data ingestion pipeline.

Queries the ArgoVis API for Argo float temperature/salinity profiles
and the NDBC (National Data Buoy Center) for real-time and historical
buoy observations.  Produces Bronze-tier DataRecords for downstream
processing.
"""

from __future__ import annotations

import re
from datetime import datetime
from io import StringIO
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
    "OceanDataIngestor",
    "ArgoProfile",
    "BuoyReading",
]

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ARGOVIS_BASE_URL = "https://argovis-api.colorado.edu"
_NDBC_BASE_URL = "https://www.ndbc.noaa.gov/data/realtime2"
_DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class ArgoProfile(BaseModel):
    """A single Argo float vertical profile."""

    profile_id: str = Field(description="Unique Argo profile identifier (e.g. '4901283_042')")
    float_id: str = Field(description="Argo float WMO number")
    cycle: int = Field(description="Profile cycle number")
    location: GeoPoint = Field(description="Surfacing position of the float")
    timestamp: datetime = Field(description="UTC time of the profile")
    pressure: list[float] = Field(
        default_factory=list,
        description="Pressure levels in dbar",
    )
    temperature: list[float] = Field(
        default_factory=list,
        description="In-situ temperature (°C) at each pressure level",
    )
    salinity: list[float] = Field(
        default_factory=list,
        description="Practical salinity (PSU) at each pressure level",
    )
    max_depth: float | None = Field(
        default=None,
        description="Maximum sampling depth in metres",
    )
    data_mode: str | None = Field(
        default=None,
        description="QC mode — R (real-time), A (adjusted), D (delayed)",
    )


class BuoyReading(BaseModel):
    """A single observation row from an NDBC buoy station."""

    buoy_id: str = Field(description="NDBC station ID (e.g. '41049')")
    timestamp: datetime = Field(description="UTC observation time")
    wind_direction: float | None = Field(default=None, description="Wind direction (°true)")
    wind_speed: float | None = Field(default=None, description="Wind speed (m/s)")
    gust: float | None = Field(default=None, description="Gust speed (m/s)")
    wave_height: float | None = Field(default=None, description="Significant wave height (m)")
    dominant_wave_period: float | None = Field(default=None, description="Dominant wave period (s)")
    avg_wave_period: float | None = Field(default=None, description="Average wave period (s)")
    pressure: float | None = Field(default=None, description="Sea-level pressure (hPa)")
    air_temperature: float | None = Field(default=None, description="Air temperature (°C)")
    water_temperature: float | None = Field(default=None, description="Sea surface temperature (°C)")
    dewpoint: float | None = Field(default=None, description="Dewpoint temperature (°C)")
    visibility: float | None = Field(default=None, description="Visibility (nautical miles)")
    tide: float | None = Field(default=None, description="Tide height (ft)")


# ---------------------------------------------------------------------------
# Ingestor
# ---------------------------------------------------------------------------


class OceanDataIngestor:
    """Ingests ocean monitoring data from ArgoVis and NDBC.

    Provides methods to:

    * Retrieve Argo float temperature/salinity profiles via ArgoVis.
    * Download and parse NDBC real-time buoy observation text files.
    * Run a combined ingestion pipeline producing ``DataRecord`` objects.

    Example::

        ingestor = OceanDataIngestor()
        profiles = await ingestor.fetch_argo_profiles(
            bbox=BoundingBox(min_lon=-80, min_lat=25, max_lon=-60, max_lat=45),
            start_date=datetime(2024, 1, 1),
            end_date=datetime(2024, 1, 31),
        )
        buoy = await ingestor.fetch_buoy_readings(["41049", "44025"])
        await ingestor.close()
    """

    def __init__(
        self,
        *,
        argovis_url: str = _ARGOVIS_BASE_URL,
        ndbc_url: str = _NDBC_BASE_URL,
        timeout: httpx.Timeout | None = None,
        source_id: UUID | None = None,
    ) -> None:
        """Initialise the ocean data ingestor.

        Args:
            argovis_url: Base URL for the ArgoVis API.
            ndbc_url: Base URL for NDBC real-time data files.
            timeout: Custom ``httpx.Timeout``.
            source_id: UUID stamped on all produced ``DataRecord`` objects.
        """
        self.source_id = source_id or uuid4()
        self._argovis_url = argovis_url.rstrip("/")
        self._ndbc_url = ndbc_url.rstrip("/")
        self._client = httpx.AsyncClient(
            timeout=timeout or _DEFAULT_TIMEOUT,
            follow_redirects=True,
        )
        logger.info(
            "ocean_ingestor_initialized",
            argovis_url=self._argovis_url,
            ndbc_url=self._ndbc_url,
        )

    # ------------------------------------------------------------------
    # Argo float profiles
    # ------------------------------------------------------------------

    async def fetch_argo_profiles(
        self,
        bbox: BoundingBox,
        start_date: datetime,
        end_date: datetime,
        *,
        max_profiles: int = 200,
    ) -> list[ArgoProfile]:
        """Retrieve Argo float profiles within *bbox* and date range.

        Queries the ArgoVis ``/argo`` endpoint, which returns profiles
        matching a spatial polygon and temporal filter.

        Args:
            bbox: Geographic bounding box.
            start_date: Start of temporal window (UTC).
            end_date: End of temporal window (UTC).
            max_profiles: Maximum profiles to return.

        Returns:
            List of :class:`ArgoProfile` objects.

        Raises:
            DataIngestionError: On HTTP or parsing errors.
        """
        logger.info(
            "argo_fetch_start",
            bbox=bbox.as_tuple,
            start_date=start_date.isoformat(),
            end_date=end_date.isoformat(),
        )

        # ArgoVis expects a polygon as a list of [lon, lat] vertices (closed ring)
        polygon = [
            [bbox.min_lon, bbox.min_lat],
            [bbox.max_lon, bbox.min_lat],
            [bbox.max_lon, bbox.max_lat],
            [bbox.min_lon, bbox.max_lat],
            [bbox.min_lon, bbox.min_lat],
        ]

        params: dict[str, Any] = {
            "startDate": start_date.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "endDate": end_date.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "polygon": str(polygon),
        }

        try:
            resp = await self._client.get(
                f"{self._argovis_url}/argo",
                params=params,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPStatusError as exc:
            raise DataIngestionError(
                f"ArgoVis request failed (HTTP {exc.response.status_code})",
                details={"url": str(exc.request.url), "status": exc.response.status_code},
            ) from exc
        except httpx.RequestError as exc:
            raise DataIngestionError(
                f"ArgoVis request error: {exc}",
                details={"url": str(exc.request.url)},
            ) from exc

        if not isinstance(data, list):
            data = data.get("data", []) if isinstance(data, dict) else []

        profiles: list[ArgoProfile] = []
        for item in data[:max_profiles]:
            profile = self._parse_argo_profile(item)
            if profile is not None:
                profiles.append(profile)

        logger.info("argo_fetch_complete", profiles_found=len(profiles))
        return profiles

    # ------------------------------------------------------------------
    # NDBC buoy data
    # ------------------------------------------------------------------

    async def fetch_buoy_readings(
        self,
        buoy_ids: list[str],
    ) -> list[BuoyReading]:
        """Download and parse real-time standard meteorological data for NDBC buoys.

        NDBC publishes space-delimited text files at
        ``https://www.ndbc.noaa.gov/data/realtime2/{station_id}.txt``.

        Args:
            buoy_ids: List of NDBC station IDs (e.g. ``["41049", "44025"]``).

        Returns:
            List of :class:`BuoyReading` objects across all requested buoys.

        Raises:
            DataIngestionError: On HTTP or parsing errors.
        """
        logger.info("ndbc_fetch_start", buoy_ids=buoy_ids)

        all_readings: list[BuoyReading] = []

        for buoy_id in buoy_ids:
            url = f"{self._ndbc_url}/{buoy_id}.txt"
            try:
                resp = await self._client.get(url)
                resp.raise_for_status()
                readings = self._parse_ndbc_text(buoy_id, resp.text)
                all_readings.extend(readings)
                logger.debug(
                    "ndbc_buoy_parsed",
                    buoy_id=buoy_id,
                    readings=len(readings),
                )
            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "ndbc_buoy_http_error",
                    buoy_id=buoy_id,
                    status=exc.response.status_code,
                )
                continue
            except httpx.RequestError as exc:
                logger.warning(
                    "ndbc_buoy_request_error",
                    buoy_id=buoy_id,
                    error=str(exc),
                )
                continue

        logger.info("ndbc_fetch_complete", total_readings=len(all_readings))
        return all_readings

    # ------------------------------------------------------------------
    # Combined ingestion
    # ------------------------------------------------------------------

    async def ingest(
        self,
        bbox: BoundingBox,
        start_date: datetime,
        end_date: datetime,
        *,
        buoy_ids: list[str] | None = None,
    ) -> list[DataRecord]:
        """Run the full ocean-data ingestion pipeline.

        Fetches Argo profiles and (optionally) NDBC buoy readings, then
        wraps the results into Bronze-tier ``DataRecord`` objects.

        Args:
            bbox: Geographic bounding box.
            start_date: Start of temporal range.
            end_date: End of temporal range.
            buoy_ids: Optional NDBC station IDs to include.

        Returns:
            List of :class:`DataRecord` objects.
        """
        logger.info("ocean_ingest_start", bbox=bbox.as_tuple)
        records: list[DataRecord] = []

        # --- Argo profiles ---
        try:
            profiles = await self.fetch_argo_profiles(bbox, start_date, end_date)
            if profiles:
                profile_data = [p.model_dump(mode="json") for p in profiles]
                record = DataRecord(
                    source_id=self.source_id,
                    modality=DataModality.OCEAN,
                    tier=DataTier.BRONZE,
                    extent=SpatioTemporalExtent(
                        bbox=bbox,
                        start_time=start_date,
                        end_time=end_date,
                    ),
                    size_bytes=len(str(profile_data).encode()),
                    metadata={
                        "source": "argovis",
                        "profile_count": len(profiles),
                        "profiles": profile_data,
                    },
                )
                records.append(record)
        except DataIngestionError:
            logger.warning("ocean_ingest_argo_failed", exc_info=True)

        # --- NDBC buoy readings ---
        if buoy_ids:
            try:
                readings = await self.fetch_buoy_readings(buoy_ids)
                if readings:
                    reading_data = [r.model_dump(mode="json") for r in readings]
                    record = DataRecord(
                        source_id=self.source_id,
                        modality=DataModality.OCEAN,
                        tier=DataTier.BRONZE,
                        extent=SpatioTemporalExtent(
                            bbox=bbox,
                            start_time=start_date,
                            end_time=end_date,
                        ),
                        size_bytes=len(str(reading_data).encode()),
                        metadata={
                            "source": "ndbc",
                            "buoy_ids": buoy_ids,
                            "reading_count": len(readings),
                            "readings": reading_data,
                        },
                    )
                    records.append(record)
            except DataIngestionError:
                logger.warning("ocean_ingest_ndbc_failed", exc_info=True)

        logger.info("ocean_ingest_complete", records_created=len(records))
        return records

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_argo_profile(item: dict[str, Any]) -> ArgoProfile | None:
        """Parse an ArgoVis JSON profile into an :class:`ArgoProfile`.

        Returns ``None`` when essential data is missing.
        """
        try:
            geolocation = item.get("geolocation", {})
            coords = geolocation.get("coordinates", [None, None])
            if coords[0] is None or coords[1] is None:
                return None

            lon, lat = float(coords[0]), float(coords[1])

            ts_str = item.get("timestamp") or item.get("date", "")
            try:
                timestamp = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                timestamp = datetime.utcnow()

            # Extract profile measurements
            pressure = _extract_floats(item, "pres")
            temperature = _extract_floats(item, "temp")
            salinity = _extract_floats(item, "psal")

            float_id = str(item.get("platform_number", item.get("_id", "").split("_")[0]))
            cycle = int(item.get("cycle_number", 0))
            profile_id = item.get("_id", f"{float_id}_{cycle:03d}")

            max_depth = max(pressure) if pressure else None

            return ArgoProfile(
                profile_id=str(profile_id),
                float_id=float_id,
                cycle=cycle,
                location=GeoPoint(longitude=lon, latitude=lat),
                timestamp=timestamp,
                pressure=pressure,
                temperature=temperature,
                salinity=salinity,
                max_depth=max_depth,
                data_mode=item.get("data_mode"),
            )
        except (TypeError, ValueError, KeyError) as exc:
            logger.debug("argo_parse_error", error=str(exc))
            return None

    @staticmethod
    def _parse_ndbc_text(buoy_id: str, text: str) -> list[BuoyReading]:
        """Parse NDBC standard meteorological text data.

        NDBC files have two header rows (column names + units) followed
        by space-separated data rows.  Missing values are encoded as ``"MM"``.

        Args:
            buoy_id: Station ID used to tag each reading.
            text: Raw text content of the downloaded file.

        Returns:
            List of :class:`BuoyReading` objects.
        """
        readings: list[BuoyReading] = []
        lines = text.strip().splitlines()

        if len(lines) < 3:
            return readings

        # First line is the header; second is units — both start with '#'
        header_line = lines[0].lstrip("#").strip()
        columns = re.split(r"\s+", header_line)

        # Build a column-name → index map
        col_idx: dict[str, int] = {c.upper(): i for i, c in enumerate(columns)}

        for line in lines[2:]:
            if line.startswith("#"):
                continue
            parts = re.split(r"\s+", line.strip())
            if len(parts) < 5:
                continue

            try:
                year = int(parts[col_idx.get("YY", col_idx.get("#YY", 0))])
                month = int(parts[col_idx.get("MM", 1)])
                day = int(parts[col_idx.get("DD", 2)])
                hour = int(parts[col_idx.get("HH", 3)])
                minute = int(parts[col_idx.get("MN", col_idx.get("MM2", 4))])
                ts = datetime(year, month, day, hour, minute)
            except (ValueError, KeyError):
                continue

            def _val(key: str) -> float | None:
                idx = col_idx.get(key)
                if idx is None or idx >= len(parts):
                    return None
                raw = parts[idx]
                if raw in ("MM", "99.0", "999", "9999", "99.00", "999.0", "9999.0"):
                    return None
                try:
                    return float(raw)
                except ValueError:
                    return None

            readings.append(
                BuoyReading(
                    buoy_id=buoy_id,
                    timestamp=ts,
                    wind_direction=_val("WDIR"),
                    wind_speed=_val("WSPD"),
                    gust=_val("GST"),
                    wave_height=_val("WVHT"),
                    dominant_wave_period=_val("DPD"),
                    avg_wave_period=_val("APD"),
                    pressure=_val("PRES"),
                    air_temperature=_val("ATMP"),
                    water_temperature=_val("WTMP"),
                    dewpoint=_val("DEWP"),
                    visibility=_val("VIS"),
                    tide=_val("TIDE"),
                )
            )

        return readings

    async def close(self) -> None:
        """Close the underlying HTTP client and release resources."""
        await self._client.aclose()
        logger.info("ocean_ingestor_closed")


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------


def _extract_floats(item: dict[str, Any], key: str) -> list[float]:
    """Safely extract a list of floats from an Argo profile dict.

    ArgoVis may nest measurements under a top-level list or under
    a ``measurements`` / ``data`` sub-key.
    """
    raw = item.get(key) or item.get("measurements", {}).get(key, [])
    if not isinstance(raw, list):
        return []
    result: list[float] = []
    for v in raw:
        try:
            result.append(float(v))
        except (TypeError, ValueError):
            pass
    return result
