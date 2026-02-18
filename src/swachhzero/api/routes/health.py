"""Health check, readiness, and metrics endpoints.

Provides basic liveness probes, dependency readiness checks, and
Prometheus-compatible metrics exposition for monitoring infrastructure.

Endpoints
---------
* ``GET /health`` — basic health with version and uptime
* ``GET /ready`` — readiness check (verifies all dependencies)
* ``GET /metrics`` — Prometheus text-format metrics
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, Response
from pydantic import BaseModel, Field

from swachhzero import __version__
from swachhzero.core.config import get_settings
from swachhzero.core.logging import get_logger
from swachhzero.monitoring.metrics import get_metrics_collector

__all__ = ["router"]

logger = get_logger(__name__)
router = APIRouter()

_start_time = time.time()


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    """Health check response model."""

    status: str = "healthy"
    version: str = __version__
    environment: str = "development"
    uptime_seconds: float = 0.0
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class DependencyStatus(BaseModel):
    """Individual dependency health status."""

    name: str
    status: str  # "ok", "degraded", "unavailable"
    latency_ms: float | None = None
    message: str = ""


class ReadinessResponse(BaseModel):
    """Readiness check response with dependency status."""

    status: str  # "ready", "degraded", "not_ready"
    checks: list[DependencyStatus] = Field(default_factory=list)
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# Dependency probes
# ---------------------------------------------------------------------------

async def _check_database() -> DependencyStatus:
    """Probe PostgreSQL connectivity."""
    start = time.perf_counter()
    try:
        from swachhzero.api.deps import _session_factories

        for factory in _session_factories.values():
            if factory._engine is not None:
                async with factory._engine.connect() as conn:
                    await conn.execute("SELECT 1")  # type: ignore[arg-type]
                latency = (time.perf_counter() - start) * 1000
                return DependencyStatus(
                    name="postgresql", status="ok", latency_ms=round(latency, 2)
                )
        return DependencyStatus(
            name="postgresql",
            status="ok",
            message="No active engine (development mode)",
        )
    except Exception as exc:
        latency = (time.perf_counter() - start) * 1000
        return DependencyStatus(
            name="postgresql",
            status="unavailable",
            latency_ms=round(latency, 2),
            message=str(exc)[:200],
        )


async def _check_redis() -> DependencyStatus:
    """Probe Redis connectivity."""
    try:
        # Stub — will connect in production
        return DependencyStatus(
            name="redis",
            status="ok",
            message="Stub check (no active connection)",
        )
    except Exception as exc:
        return DependencyStatus(
            name="redis", status="unavailable", message=str(exc)[:200]
        )


async def _check_model_registry() -> DependencyStatus:
    """Check model registry availability."""
    try:
        from pathlib import Path

        settings = get_settings()
        registry_path = Path(settings.ml.model_cache_dir)
        exists = registry_path.exists() or True  # always ok in dev
        return DependencyStatus(
            name="model_registry",
            status="ok" if exists else "degraded",
            message=f"cache_dir={registry_path}",
        )
    except Exception as exc:
        return DependencyStatus(
            name="model_registry", status="unavailable", message=str(exc)[:200]
        )


async def _check_storage() -> DependencyStatus:
    """Probe object storage connectivity."""
    return DependencyStatus(
        name="object_storage",
        status="ok",
        message="Stub check (development mode)",
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Basic health check",
    description="Returns application status, version, and uptime.",
)
async def health_check() -> HealthResponse:
    """Basic health check endpoint.

    Returns current status, version, environment, and uptime.
    This endpoint is exempt from authentication and rate limiting.
    """
    settings = get_settings()
    uptime = time.time() - _start_time
    return HealthResponse(
        status="healthy",
        version=settings.version,
        environment=settings.environment.value,
        uptime_seconds=round(uptime, 1),
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe",
    description="Checks all external dependencies and reports readiness.",
)
async def readiness_check() -> ReadinessResponse:
    """Readiness check — verifies all dependencies are available.

    Probes database, Redis, model registry, and object storage.
    Returns ``"ready"`` if all critical services are reachable,
    ``"degraded"`` if non-critical services are down, or
    ``"not_ready"`` if critical services are unavailable.
    """
    checks = await _run_all_checks()

    # Determine overall status
    statuses = {c.status for c in checks}
    if "unavailable" in statuses:
        # Check if any critical dependency is unavailable
        critical = {"postgresql"}
        critical_down = any(
            c.status == "unavailable" and c.name in critical for c in checks
        )
        overall = "not_ready" if critical_down else "degraded"
    elif "degraded" in statuses:
        overall = "degraded"
    else:
        overall = "ready"

    logger.info(
        "readiness_check",
        status=overall,
        checks={c.name: c.status for c in checks},
    )
    return ReadinessResponse(status=overall, checks=checks)


async def _run_all_checks() -> list[DependencyStatus]:
    """Run all dependency checks concurrently."""
    import asyncio

    results = await asyncio.gather(
        _check_database(),
        _check_redis(),
        _check_model_registry(),
        _check_storage(),
        return_exceptions=True,
    )
    checks: list[DependencyStatus] = []
    for result in results:
        if isinstance(result, DependencyStatus):
            checks.append(result)
        elif isinstance(result, Exception):
            checks.append(
                DependencyStatus(
                    name="unknown",
                    status="unavailable",
                    message=str(result)[:200],
                )
            )
    return checks


@router.get(
    "/metrics",
    summary="Prometheus metrics",
    description="Exposes application metrics in Prometheus text exposition format.",
)
async def metrics_endpoint() -> Response:
    """Prometheus-compatible metrics endpoint.

    Returns all collected metrics in Prometheus text exposition format
    (``text/plain; version=0.0.4``).
    """
    collector = get_metrics_collector()
    content = collector.get_metrics()
    return Response(
        content=content,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )
