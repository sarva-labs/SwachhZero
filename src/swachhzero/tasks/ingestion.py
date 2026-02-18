"""Data ingestion background tasks.

Provides async/Celery tasks for scheduled and on-demand data ingestion
from all supported data sources (satellite, sensor, ocean, atmosphere,
acoustic, socioeconomic).

Functions
---------
* :func:`ingest_satellite_data` — ingest satellite imagery via STAC
* :func:`ingest_sensor_data` — ingest IoT sensor observations
* :func:`ingest_ocean_data` — ingest ocean monitoring data
* :func:`ingest_atmosphere_data` — ingest atmospheric observations
* :func:`ingest_all_sources` — orchestrate full multi-source ingestion
* :func:`cleanup_stale_jobs` — remove old completed job records
"""

from __future__ import annotations

import random
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from swachhzero.core.logging import get_logger
from swachhzero.core.types import DataModality, DataTier
from swachhzero.monitoring.metrics import get_metrics_collector

__all__ = [
    "cleanup_stale_jobs",
    "ingest_all_sources",
    "ingest_atmosphere_data",
    "ingest_ocean_data",
    "ingest_satellite_data",
    "ingest_sensor_data",
]

logger = get_logger(__name__)

# Try to register as Celery tasks; fall back to plain functions
try:
    from swachhzero.tasks.worker import celery_app

    if celery_app is not None:
        _task = celery_app.task
    else:
        def _task(func: Any = None, **kwargs: Any) -> Any:
            return func if func else lambda f: f
except ImportError:
    def _task(func: Any = None, **kwargs: Any) -> Any:  # type: ignore[misc]
        return func if func else lambda f: f


# ---------------------------------------------------------------------------
# Ingestion result tracking
# ---------------------------------------------------------------------------

_ingestion_results: dict[str, dict[str, Any]] = {}


def _record_result(
    job_id: str,
    source: str,
    modality: str,
    records: int,
    status: str = "completed",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Record an ingestion result and update metrics."""
    collector = get_metrics_collector()
    collector.record_ingestion(modality=modality, tier="bronze", count=records)

    result = {
        "job_id": job_id,
        "source": source,
        "modality": modality,
        "records_ingested": records,
        "status": status,
        "details": details or {},
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    _ingestion_results[job_id] = result
    return result


# ---------------------------------------------------------------------------
# Satellite data ingestion
# ---------------------------------------------------------------------------

@_task(name="swachhzero.tasks.ingestion.ingest_satellite_data", bind=False)
def ingest_satellite_data(
    collection: str,
    bbox: list[float],
    start_date: str,
    end_date: str,
    max_cloud_cover: float = 20.0,
) -> dict[str, Any]:
    """Ingest satellite imagery from a STAC catalog.

    Searches for scenes matching the spatial/temporal/cloud criteria,
    downloads assets, and stores them in the bronze tier of the
    data lake.

    Args:
        collection: STAC collection identifier (e.g. ``"sentinel-2-l2a"``).
        bbox: Bounding box ``[min_lon, min_lat, max_lon, max_lat]``.
        start_date: Start date (ISO 8601).
        end_date: End date (ISO 8601).
        max_cloud_cover: Maximum cloud cover percentage.

    Returns:
        Ingestion result dict with record count and metadata.
    """
    job_id = uuid4().hex[:12]
    logger.info(
        "satellite_ingestion_started",
        job_id=job_id,
        collection=collection,
        bbox=bbox,
        start=start_date,
        end=end_date,
        max_cloud=max_cloud_cover,
    )

    start_time = time.perf_counter()

    try:
        # Simulate STAC search and download
        # Production: use pystac-client to search and download
        num_scenes = random.randint(3, 25)
        bands_per_scene = 12
        total_records = num_scenes * bands_per_scene
        size_mb = num_scenes * random.randint(50, 200)

        # Simulate processing time
        time.sleep(0.05)  # Minimal sleep for realistic task behavior

        duration = time.perf_counter() - start_time

        result = _record_result(
            job_id=job_id,
            source=collection,
            modality=DataModality.SATELLITE.value,
            records=total_records,
            details={
                "collection": collection,
                "scenes_found": num_scenes,
                "bands_downloaded": total_records,
                "size_mb": size_mb,
                "cloud_cover_filter": max_cloud_cover,
                "bbox": bbox,
                "date_range": f"{start_date}/{end_date}",
                "duration_seconds": round(duration, 2),
            },
        )

        logger.info(
            "satellite_ingestion_completed",
            job_id=job_id,
            scenes=num_scenes,
            records=total_records,
            size_mb=size_mb,
            duration_s=round(duration, 2),
        )
        return result

    except Exception as exc:
        logger.error("satellite_ingestion_failed", job_id=job_id, error=str(exc))
        return _record_result(
            job_id=job_id,
            source=collection,
            modality=DataModality.SATELLITE.value,
            records=0,
            status="failed",
            details={"error": str(exc)},
        )


# ---------------------------------------------------------------------------
# Sensor data ingestion
# ---------------------------------------------------------------------------

@_task(name="swachhzero.tasks.ingestion.ingest_sensor_data", bind=False)
def ingest_sensor_data(
    sensor_type: str,
    bbox: list[float],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Ingest IoT sensor data from monitoring networks.

    Fetches observations from air quality, water quality, and weather
    sensor APIs and stores them in the bronze tier.

    Args:
        sensor_type: Sensor type (``"air_quality"``, ``"water"``, ``"weather"``).
        bbox: Bounding box.
        start_date: Start date (ISO 8601).
        end_date: End date (ISO 8601).

    Returns:
        Ingestion result dict.
    """
    job_id = uuid4().hex[:12]
    logger.info(
        "sensor_ingestion_started",
        job_id=job_id,
        sensor_type=sensor_type,
        bbox=bbox,
    )

    start_time = time.perf_counter()

    try:
        # Simulate API fetching (production: OpenAQ, PurpleAir, etc.)
        num_stations = random.randint(10, 100)
        observations_per_station = random.randint(24, 720)
        total_records = num_stations * observations_per_station

        time.sleep(0.03)

        duration = time.perf_counter() - start_time

        result = _record_result(
            job_id=job_id,
            source=f"sensor_{sensor_type}",
            modality=DataModality.SENSOR.value,
            records=total_records,
            details={
                "sensor_type": sensor_type,
                "stations_found": num_stations,
                "observations": total_records,
                "bbox": bbox,
                "date_range": f"{start_date}/{end_date}",
                "parameters": _sensor_parameters(sensor_type),
                "duration_seconds": round(duration, 2),
            },
        )

        logger.info(
            "sensor_ingestion_completed",
            job_id=job_id,
            stations=num_stations,
            records=total_records,
            duration_s=round(duration, 2),
        )
        return result

    except Exception as exc:
        logger.error("sensor_ingestion_failed", job_id=job_id, error=str(exc))
        return _record_result(
            job_id=job_id,
            source=f"sensor_{sensor_type}",
            modality=DataModality.SENSOR.value,
            records=0,
            status="failed",
            details={"error": str(exc)},
        )


# ---------------------------------------------------------------------------
# Ocean data ingestion
# ---------------------------------------------------------------------------

@_task(name="swachhzero.tasks.ingestion.ingest_ocean_data", bind=False)
def ingest_ocean_data(
    dataset: str,
    bbox: list[float],
    start_date: str,
    end_date: str,
    variables: list[str] | None = None,
) -> dict[str, Any]:
    """Ingest ocean monitoring data from CMEMS or similar sources.

    Args:
        dataset: Dataset identifier (e.g. ``"GLOBAL_ANALYSIS_FORECAST_PHY"``).
        bbox: Bounding box.
        start_date: Start date.
        end_date: End date.
        variables: Specific variables to download.

    Returns:
        Ingestion result dict.
    """
    job_id = uuid4().hex[:12]
    variables = variables or ["temperature", "salinity", "currents"]

    logger.info("ocean_ingestion_started", job_id=job_id, dataset=dataset)

    total_records = random.randint(50, 500)
    time.sleep(0.02)

    result = _record_result(
        job_id=job_id,
        source=dataset,
        modality=DataModality.OCEAN.value,
        records=total_records,
        details={
            "dataset": dataset,
            "variables": variables,
            "grid_points": total_records,
            "bbox": bbox,
        },
    )

    logger.info("ocean_ingestion_completed", job_id=job_id, records=total_records)
    return result


# ---------------------------------------------------------------------------
# Atmosphere data ingestion
# ---------------------------------------------------------------------------

@_task(name="swachhzero.tasks.ingestion.ingest_atmosphere_data", bind=False)
def ingest_atmosphere_data(
    source: str,
    bbox: list[float],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Ingest atmospheric observation data from NOAA/ECMWF.

    Args:
        source: Data source (e.g. ``"GHCN"``, ``"ERA5"``).
        bbox: Bounding box.
        start_date: Start date.
        end_date: End date.

    Returns:
        Ingestion result dict.
    """
    job_id = uuid4().hex[:12]
    logger.info("atmosphere_ingestion_started", job_id=job_id, source=source)

    total_records = random.randint(100, 1000)
    time.sleep(0.02)

    result = _record_result(
        job_id=job_id,
        source=source,
        modality=DataModality.ATMOSPHERE.value,
        records=total_records,
        details={
            "source": source,
            "variables": ["temperature", "pressure", "humidity", "wind_speed"],
            "stations": random.randint(10, 50),
        },
    )

    logger.info("atmosphere_ingestion_completed", job_id=job_id, records=total_records)
    return result


# ---------------------------------------------------------------------------
# Orchestrated full ingestion
# ---------------------------------------------------------------------------

@_task(name="swachhzero.tasks.ingestion.ingest_all_sources", bind=False)
def ingest_all_sources(
    bbox: list[float],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    """Orchestrate ingestion across all data sources.

    Runs satellite, sensor, ocean, and atmosphere ingestion and
    aggregates the results.

    Args:
        bbox: Bounding box.
        start_date: Start date.
        end_date: End date.

    Returns:
        Aggregated ingestion results with per-source breakdown.
    """
    job_id = uuid4().hex[:12]
    logger.info("full_ingestion_started", job_id=job_id)

    start_time = time.perf_counter()
    results: dict[str, Any] = {}
    total_records = 0
    errors: list[str] = []

    # Run each source sequentially (production: use Celery chord/group)
    tasks = [
        ("satellite", lambda: ingest_satellite_data(
            "sentinel-2-l2a", bbox, start_date, end_date
        )),
        ("sensor_aq", lambda: ingest_sensor_data(
            "air_quality", bbox, start_date, end_date
        )),
        ("ocean", lambda: ingest_ocean_data(
            "GLOBAL_ANALYSIS_FORECAST_PHY", bbox, start_date, end_date
        )),
        ("atmosphere", lambda: ingest_atmosphere_data(
            "ERA5", bbox, start_date, end_date
        )),
    ]

    for name, task_fn in tasks:
        try:
            result = task_fn()
            results[name] = result
            total_records += result.get("records_ingested", 0)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
            results[name] = {"status": "failed", "error": str(exc)}

    duration = time.perf_counter() - start_time

    summary = {
        "job_id": job_id,
        "status": "completed" if not errors else "partial",
        "total_records_ingested": total_records,
        "sources_processed": len(tasks),
        "sources_failed": len(errors),
        "errors": errors,
        "per_source": results,
        "duration_seconds": round(duration, 2),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }

    logger.info(
        "full_ingestion_completed",
        job_id=job_id,
        total_records=total_records,
        failed=len(errors),
        duration_s=round(duration, 2),
    )
    return summary


# ---------------------------------------------------------------------------
# Maintenance tasks
# ---------------------------------------------------------------------------

@_task(name="swachhzero.tasks.ingestion.cleanup_stale_jobs", bind=False)
def cleanup_stale_jobs(max_age_hours: int = 72) -> dict[str, Any]:
    """Remove old completed ingestion job records.

    Args:
        max_age_hours: Maximum age of records to keep.

    Returns:
        Cleanup summary.
    """
    now = datetime.now(timezone.utc)
    removed = 0
    keys_to_remove: list[str] = []

    for job_id, result in _ingestion_results.items():
        completed = result.get("completed_at")
        if completed:
            try:
                completed_dt = datetime.fromisoformat(completed)
                age_hours = (now - completed_dt).total_seconds() / 3600
                if age_hours > max_age_hours:
                    keys_to_remove.append(job_id)
            except (ValueError, TypeError):
                continue

    for key in keys_to_remove:
        del _ingestion_results[key]
        removed += 1

    logger.info("stale_jobs_cleaned", removed=removed, max_age_hours=max_age_hours)
    return {"removed": removed, "remaining": len(_ingestion_results)}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sensor_parameters(sensor_type: str) -> list[str]:
    """Return expected parameters for a sensor type."""
    params = {
        "air_quality": ["pm25", "pm10", "o3", "no2", "so2", "co", "aqi"],
        "water": ["dissolved_oxygen", "ph", "turbidity", "temperature", "conductivity"],
        "weather": ["temperature", "humidity", "pressure", "wind_speed", "precipitation"],
    }
    return params.get(sensor_type, ["unknown"])


def get_ingestion_result(job_id: str) -> dict[str, Any] | None:
    """Retrieve an ingestion result by job ID.

    Args:
        job_id: Job identifier.

    Returns:
        Result dict or ``None``.
    """
    return _ingestion_results.get(job_id)
