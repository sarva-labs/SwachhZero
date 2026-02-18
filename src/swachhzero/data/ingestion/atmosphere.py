"""Atmospheric data ingestion pipeline.

Interfaces with the Copernicus Climate Data Store (CDS) API for ERA5
reanalysis data and the NOAA Global Monitoring Laboratory for global
CO₂ trend data.  Produces Bronze-tier DataRecords for downstream
climate and air-quality analysis.
"""

from __future__ import annotations

import re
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
    SpatioTemporalExtent,
)

__all__ = [
    "AtmosphereIngestor",
    "ERA5Request",
    "AtmosphericVariable",
    "CO2Record",
]

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CDS_API_URL = "https://cds.climate.copernicus.eu/api"
_NOAA_CO2_TREND_URL = (
    "https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_trend_gl.csv"
)
_DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=120.0, write=10.0, pool=10.0)


# ---------------------------------------------------------------------------
# Enumerations & catalogs
# ---------------------------------------------------------------------------


class AtmosphericVariable(str, Enum):
    """Standard ERA5 atmospheric variable short names."""

    TEMPERATURE_2M = "2m_temperature"
    DEWPOINT_2M = "2m_dewpoint_temperature"
    SURFACE_PRESSURE = "surface_pressure"
    MEAN_SEA_LEVEL_PRESSURE = "mean_sea_level_pressure"
    U_WIND_10M = "10m_u_component_of_wind"
    V_WIND_10M = "10m_v_component_of_wind"
    TOTAL_PRECIPITATION = "total_precipitation"
    TOTAL_CLOUD_COVER = "total_cloud_cover"
    SOIL_TEMPERATURE_L1 = "soil_temperature_level_1"
    GEOPOTENTIAL = "geopotential"
    RELATIVE_HUMIDITY = "relative_humidity"
    SPECIFIC_HUMIDITY = "specific_humidity"
    BOUNDARY_LAYER_HEIGHT = "boundary_layer_height"
    TOTAL_COLUMN_OZONE = "total_column_ozone"
    SOLAR_RADIATION = "surface_solar_radiation_downwards"
    UV_RADIATION = "downward_uv_radiation_at_the_surface"


# Convenience groupings
ERA5_SURFACE_VARIABLES: list[str] = [
    AtmosphericVariable.TEMPERATURE_2M.value,
    AtmosphericVariable.DEWPOINT_2M.value,
    AtmosphericVariable.SURFACE_PRESSURE.value,
    AtmosphericVariable.U_WIND_10M.value,
    AtmosphericVariable.V_WIND_10M.value,
    AtmosphericVariable.TOTAL_PRECIPITATION.value,
    AtmosphericVariable.TOTAL_CLOUD_COVER.value,
    AtmosphericVariable.BOUNDARY_LAYER_HEIGHT.value,
]

ERA5_PRESSURE_VARIABLES: list[str] = [
    AtmosphericVariable.TEMPERATURE_2M.value,
    AtmosphericVariable.GEOPOTENTIAL.value,
    AtmosphericVariable.RELATIVE_HUMIDITY.value,
    AtmosphericVariable.SPECIFIC_HUMIDITY.value,
]

DEFAULT_PRESSURE_LEVELS: list[int] = [
    1000, 925, 850, 700, 500, 300, 250, 200, 100, 50,
]


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class ERA5Request(BaseModel):
    """Parameters for a Copernicus CDS ERA5 retrieval request."""

    product_type: str = Field(
        default="reanalysis",
        description="ERA5 product type (reanalysis | ensemble_mean | ensemble_spread)",
    )
    variables: list[str] = Field(
        description="ERA5 variable short names to retrieve",
    )
    pressure_levels: list[int] | None = Field(
        default=None,
        description="Pressure levels in hPa; None for single-level data",
    )
    bbox: BoundingBox = Field(
        description="Geographic bounding box (N, W, S, E convention in CDS)",
    )
    start_date: datetime = Field(description="Start of temporal range")
    end_date: datetime = Field(description="End of temporal range")
    hours: list[int] = Field(
        default_factory=lambda: list(range(0, 24)),
        description="Hours of day to retrieve (0–23)",
    )
    format: str = Field(
        default="netcdf",
        description="Output format (netcdf | grib)",
    )
    grid: list[float] = Field(
        default_factory=lambda: [0.25, 0.25],
        description="Lat/lon grid resolution in degrees [lat, lon]",
    )


class CO2Record(BaseModel):
    """A single global CO₂ concentration record from NOAA GML."""

    year: int = Field(description="Year of observation")
    month: int = Field(description="Month of observation (1–12)")
    day: int = Field(description="Day of observation (1–31)")
    co2_ppm: float = Field(description="Smoothed CO₂ concentration (ppm)")
    trend_ppm: float | None = Field(
        default=None,
        description="De-seasonalised CO₂ trend value (ppm)",
    )


# ---------------------------------------------------------------------------
# Ingestor
# ---------------------------------------------------------------------------


class AtmosphereIngestor:
    """Ingests atmospheric and climate reanalysis data.

    Provides methods to:

    * Submit ERA5 retrieval jobs to the Copernicus CDS API.
    * Poll for job completion and download results.
    * Fetch the latest NOAA GML global CO₂ trend data.

    Example::

        ingestor = AtmosphereIngestor(cds_api_key="uid:api-key")
        request = ERA5Request(
            variables=["2m_temperature", "total_precipitation"],
            bbox=BoundingBox(min_lon=68, min_lat=6, max_lon=98, max_lat=38),
            start_date=datetime(2024, 1, 1),
            end_date=datetime(2024, 1, 31),
        )
        job_id = await ingestor.submit_era5_request(request)
        records = await ingestor.fetch_era5_result(job_id)
        await ingestor.close()
    """

    def __init__(
        self,
        *,
        cds_api_key: str = "",
        cds_url: str = _CDS_API_URL,
        timeout: httpx.Timeout | None = None,
        source_id: UUID | None = None,
    ) -> None:
        """Initialise the atmosphere ingestor.

        Args:
            cds_api_key: Copernicus CDS API key in ``UID:KEY`` format.
            cds_url: Base URL for the CDS API.
            timeout: Custom ``httpx.Timeout``.
            source_id: UUID stamped on all produced ``DataRecord`` objects.
        """
        self.source_id = source_id or uuid4()
        self._cds_url = cds_url.rstrip("/")
        self._cds_api_key = cds_api_key

        cds_headers: dict[str, str] = {"Accept": "application/json"}
        if cds_api_key:
            cds_headers["Authorization"] = f"Bearer {cds_api_key}"

        self._cds_client = httpx.AsyncClient(
            base_url=self._cds_url,
            timeout=timeout or _DEFAULT_TIMEOUT,
            headers=cds_headers,
            follow_redirects=True,
        )
        self._http_client = httpx.AsyncClient(
            timeout=timeout or _DEFAULT_TIMEOUT,
            follow_redirects=True,
        )
        logger.info(
            "atmosphere_ingestor_initialized",
            cds_url=self._cds_url,
            has_cds_key=bool(cds_api_key),
        )

    # ------------------------------------------------------------------
    # ERA5 CDS API
    # ------------------------------------------------------------------

    async def submit_era5_request(self, request: ERA5Request) -> str:
        """Submit an ERA5 data retrieval job to the CDS API.

        Args:
            request: An :class:`ERA5Request` describing the data to retrieve.

        Returns:
            A job/request identifier string that can be polled for completion.

        Raises:
            DataIngestionError: If the submission request fails.
        """
        logger.info(
            "era5_submit_start",
            variables=request.variables,
            bbox=request.bbox.as_tuple,
            start_date=request.start_date.isoformat(),
            end_date=request.end_date.isoformat(),
        )

        # Build the CDS request body
        dataset = (
            "reanalysis-era5-pressure-levels"
            if request.pressure_levels
            else "reanalysis-era5-single-levels"
        )

        # Collect unique year/month/day sets
        years = sorted({str(y) for y in range(request.start_date.year, request.end_date.year + 1)})
        months = sorted({f"{m:02d}" for m in range(1, 13)})
        days = sorted({f"{d:02d}" for d in range(1, 32)})
        hours = [f"{h:02d}:00" for h in request.hours]

        body: dict[str, Any] = {
            "product_type": request.product_type,
            "variable": request.variables,
            "year": years,
            "month": months,
            "day": days,
            "time": hours,
            "area": [
                request.bbox.max_lat,  # North
                request.bbox.min_lon,  # West
                request.bbox.min_lat,  # South
                request.bbox.max_lon,  # East
            ],
            "format": request.format,
            "grid": request.grid,
        }

        if request.pressure_levels:
            body["pressure_level"] = [str(p) for p in request.pressure_levels]

        try:
            resp = await self._cds_client.post(
                f"/resources/{dataset}",
                json=body,
            )
            resp.raise_for_status()
            result = resp.json()
        except httpx.HTTPStatusError as exc:
            raise DataIngestionError(
                f"CDS ERA5 submission failed (HTTP {exc.response.status_code})",
                details={
                    "url": str(exc.request.url),
                    "status": exc.response.status_code,
                    "body": exc.response.text[:500],
                },
            ) from exc
        except httpx.RequestError as exc:
            raise DataIngestionError(
                f"CDS ERA5 request error: {exc}",
                details={"url": str(exc.request.url)},
            ) from exc

        job_id = result.get("request_id") or result.get("jobId") or ""
        logger.info("era5_submit_complete", job_id=job_id, dataset=dataset)
        return str(job_id)

    async def poll_era5_status(self, job_id: str) -> dict[str, Any]:
        """Poll the CDS API for the status of a retrieval job.

        Args:
            job_id: The job identifier returned by :meth:`submit_era5_request`.

        Returns:
            Status dictionary with at least ``"state"`` key
            (``"queued"`` | ``"running"`` | ``"completed"`` | ``"failed"``).

        Raises:
            DataIngestionError: On HTTP errors.
        """
        try:
            resp = await self._cds_client.get(f"/tasks/{job_id}")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as exc:
            raise DataIngestionError(
                f"CDS status poll failed (HTTP {exc.response.status_code})",
                details={"job_id": job_id, "status": exc.response.status_code},
            ) from exc
        except httpx.RequestError as exc:
            raise DataIngestionError(
                f"CDS status poll error: {exc}",
                details={"job_id": job_id},
            ) from exc

    async def fetch_era5_result(
        self,
        job_id: str,
        output_path: str = "data/atmosphere",
    ) -> DataRecord:
        """Download a completed ERA5 retrieval and wrap as a DataRecord.

        Args:
            job_id: CDS job/request ID.
            output_path: Directory to save the downloaded file.

        Returns:
            A :class:`DataRecord` referencing the downloaded file.

        Raises:
            DataIngestionError: If the job has not completed or download fails.
        """
        from pathlib import Path

        status = await self.poll_era5_status(job_id)
        state = status.get("state", "unknown")
        if state != "completed":
            raise DataIngestionError(
                f"ERA5 job not ready (state={state})",
                details={"job_id": job_id, "state": state},
            )

        download_url = status.get("location") or status.get("result", {}).get("download_url", "")
        if not download_url:
            raise DataIngestionError(
                "No download URL in CDS job result",
                details={"job_id": job_id},
            )

        dest_dir = Path(output_path)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_file = dest_dir / f"era5_{job_id}.nc"

        try:
            async with self._http_client.stream("GET", download_url) as resp:
                resp.raise_for_status()
                total = 0
                with dest_file.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=65_536):
                        fh.write(chunk)
                        total += len(chunk)
        except (httpx.HTTPStatusError, httpx.RequestError, OSError) as exc:
            raise DataIngestionError(
                f"ERA5 download failed: {exc}",
                details={"url": download_url, "job_id": job_id},
            ) from exc

        record = DataRecord(
            source_id=self.source_id,
            modality=DataModality.ATMOSPHERE,
            tier=DataTier.BRONZE,
            storage_path=str(dest_file),
            size_bytes=total,
            metadata={
                "source": "era5",
                "job_id": job_id,
                "state": state,
            },
        )

        logger.info(
            "era5_download_complete",
            job_id=job_id,
            record_id=str(record.id),
            size_bytes=total,
        )
        return record

    # ------------------------------------------------------------------
    # NOAA GML CO₂
    # ------------------------------------------------------------------

    async def fetch_global_co2(
        self,
        *,
        url: str = _NOAA_CO2_TREND_URL,
    ) -> list[CO2Record]:
        """Fetch the latest NOAA GML global CO₂ trend data.

        Downloads the CSV from NOAA's Global Monitoring Laboratory and
        parses it into :class:`CO2Record` objects.

        Args:
            url: Override URL for the CO₂ trend CSV.

        Returns:
            List of :class:`CO2Record` entries.

        Raises:
            DataIngestionError: On HTTP or parsing errors.
        """
        logger.info("co2_fetch_start", url=url)

        try:
            resp = await self._http_client.get(url)
            resp.raise_for_status()
            text = resp.text
        except httpx.HTTPStatusError as exc:
            raise DataIngestionError(
                f"NOAA CO₂ fetch failed (HTTP {exc.response.status_code})",
                details={"url": url, "status": exc.response.status_code},
            ) from exc
        except httpx.RequestError as exc:
            raise DataIngestionError(
                f"NOAA CO₂ request error: {exc}",
                details={"url": url},
            ) from exc

        records = self._parse_co2_csv(text)
        logger.info("co2_fetch_complete", records=len(records))
        return records

    async def ingest_co2(self) -> DataRecord:
        """Fetch NOAA CO₂ data and wrap it in a DataRecord.

        Returns:
            A :class:`DataRecord` containing the CO₂ trend data.
        """
        co2_records = await self.fetch_global_co2()
        data = [r.model_dump(mode="json") for r in co2_records]

        record = DataRecord(
            source_id=self.source_id,
            modality=DataModality.ATMOSPHERE,
            tier=DataTier.BRONZE,
            size_bytes=len(str(data).encode()),
            metadata={
                "source": "noaa_gml",
                "variable": "co2_global",
                "record_count": len(co2_records),
                "records": data,
            },
        )

        logger.info(
            "co2_ingest_complete",
            record_id=str(record.id),
            count=len(co2_records),
        )
        return record

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_co2_csv(text: str) -> list[CO2Record]:
        """Parse NOAA GML CO₂ trend CSV into :class:`CO2Record` objects.

        The CSV typically has comment lines starting with ``#`` followed
        by header row and data rows with columns:
        ``year, month, day, smoothed, trend``.
        """
        records: list[CO2Record] = []

        for line in text.strip().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("year"):
                continue

            parts = re.split(r"[,\s]+", line)
            if len(parts) < 4:
                continue

            try:
                year = int(parts[0])
                month = int(parts[1])
                day = int(parts[2])
                co2_ppm = float(parts[3])
                trend_ppm = float(parts[4]) if len(parts) > 4 else None

                records.append(
                    CO2Record(
                        year=year,
                        month=month,
                        day=day,
                        co2_ppm=co2_ppm,
                        trend_ppm=trend_ppm,
                    )
                )
            except (ValueError, IndexError):
                continue

        return records

    async def close(self) -> None:
        """Close the underlying HTTP clients and release resources."""
        await self._cds_client.aclose()
        await self._http_client.aclose()
        logger.info("atmosphere_ingestor_closed")
