"""Celery worker configuration and application setup.

Configures a Celery application with Redis broker, result backend,
task routing, serialization settings, and beat scheduling. Falls back
to a lightweight in-process task runner when Celery is not installed.

Attributes
----------
* ``celery_app`` — configured Celery application (or stub)
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from typing import Any, Callable
from uuid import uuid4

from swachhzero.core.config import get_settings
from swachhzero.core.logging import get_logger

__all__ = ["celery_app", "task_runner"]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Try Celery; fall back to in-process runner
# ---------------------------------------------------------------------------

celery_app: Any = None

try:
    from celery import Celery
    from celery.schedules import crontab

    settings = get_settings()
    redis_dsn = str(settings.database.redis_dsn)

    celery_app = Celery(
        "swachhzero",
        broker=f"{redis_dsn}/1",
        backend=f"{redis_dsn}/2",
    )

    celery_app.conf.update(
        # Serialization
        task_serializer="json",
        accept_content=["json"],
        result_serializer="json",
        timezone="UTC",
        enable_utc=True,

        # Routing
        task_routes={
            "swachhzero.tasks.ingestion.*": {"queue": "ingestion"},
            "swachhzero.tasks.training.*": {"queue": "training"},
        },

        # Reliability
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        task_reject_on_worker_lost=True,
        task_track_started=True,
        result_expires=86400,  # 24 hours

        # Concurrency
        worker_concurrency=4,
        worker_max_tasks_per_child=100,

        # Beat schedule
        beat_schedule={
            "ingest-sensor-hourly": {
                "task": "swachhzero.tasks.ingestion.ingest_sensor_data",
                "schedule": 3600.0,
                "args": ("air_quality", [-180, -90, 180, 90], "", ""),
                "options": {"queue": "ingestion"},
            },
            "cleanup-stale-results": {
                "task": "swachhzero.tasks.ingestion.cleanup_stale_jobs",
                "schedule": crontab(hour="*/6"),
                "options": {"queue": "ingestion"},
            },
        },
    )

    logger.info(
        "celery_configured",
        broker=redis_dsn,
        queues=["ingestion", "training"],
    )

except ImportError:
    logger.info("celery_not_installed", msg="Using in-process task runner")


# ---------------------------------------------------------------------------
# In-process task runner (fallback when Celery is unavailable)
# ---------------------------------------------------------------------------

class _TaskResult:
    """Result wrapper compatible with Celery AsyncResult interface."""

    def __init__(self, task_id: str) -> None:
        self.id = task_id
        self._result: Any = None
        self._status: str = "PENDING"
        self._error: Exception | None = None

    @property
    def status(self) -> str:
        return self._status

    @property
    def result(self) -> Any:
        return self._result

    def get(self, timeout: float | None = None) -> Any:
        """Block until result is available (already completed in sync mode)."""
        if self._error:
            raise self._error
        return self._result

    @property
    def successful(self) -> bool:
        return self._status == "SUCCESS"


class TaskRunner:
    """In-process synchronous task runner.

    Provides a Celery-compatible interface for running tasks when
    Celery is not installed (development / testing).
    """

    def __init__(self) -> None:
        self._tasks: dict[str, Callable[..., Any]] = {}
        self._results: dict[str, _TaskResult] = {}
        self._history: list[dict[str, Any]] = []

    def register(self, name: str, func: Callable[..., Any]) -> None:
        """Register a task function.

        Args:
            name: Task name (dotted path).
            func: Task callable.
        """
        self._tasks[name] = func
        logger.debug("task_registered", name=name)

    def send_task(
        self,
        name: str,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> _TaskResult:
        """Execute a registered task synchronously.

        Args:
            name: Task name.
            args: Positional arguments.
            kwargs: Keyword arguments.

        Returns:
            :class:`_TaskResult` with the result.
        """
        task_id = uuid4().hex[:12]
        result = _TaskResult(task_id)
        kwargs = kwargs or {}

        func = self._tasks.get(name)
        if func is None:
            result._status = "FAILURE"
            result._error = ValueError(f"Task '{name}' not registered")
            logger.error("task_not_found", name=name)
            return result

        start = time.perf_counter()
        result._status = "STARTED"

        try:
            output = func(*args, **kwargs)
            result._result = output
            result._status = "SUCCESS"
            duration = time.perf_counter() - start

            self._history.append({
                "task_id": task_id,
                "name": name,
                "status": "SUCCESS",
                "duration_ms": round(duration * 1000, 2),
                "completed_at": datetime.now(timezone.utc).isoformat(),
            })

            logger.info(
                "task_completed",
                task_id=task_id,
                name=name,
                duration_ms=round(duration * 1000, 2),
            )

        except Exception as exc:
            result._status = "FAILURE"
            result._error = exc
            duration = time.perf_counter() - start

            self._history.append({
                "task_id": task_id,
                "name": name,
                "status": "FAILURE",
                "error": str(exc),
                "duration_ms": round(duration * 1000, 2),
                "completed_at": datetime.now(timezone.utc).isoformat(),
            })

            logger.error(
                "task_failed",
                task_id=task_id,
                name=name,
                error=str(exc),
            )

        self._results[task_id] = result
        return result

    def get_result(self, task_id: str) -> _TaskResult | None:
        """Retrieve a task result by ID."""
        return self._results.get(task_id)

    def get_history(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent task execution history."""
        return list(reversed(self._history[-limit:]))


# Module-level task runner singleton
task_runner = TaskRunner()


def get_task_executor() -> Any:
    """Return the Celery app if available, otherwise the in-process runner.

    Returns:
        Celery app or :class:`TaskRunner`.
    """
    if celery_app is not None:
        return celery_app
    return task_runner
