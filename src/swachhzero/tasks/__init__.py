"""Celery async task definitions.

Provides background task infrastructure for data ingestion,
model training, and scheduled processing jobs.
"""

from __future__ import annotations

__all__ = [
    "celery_app",
    "ingestion_tasks",
    "training_tasks",
]
