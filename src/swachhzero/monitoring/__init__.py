"""Observability infrastructure.

Provides Prometheus metrics, OpenTelemetry tracing,
and alert definitions for system monitoring.
"""

from __future__ import annotations

__all__ = [
    "setup_metrics",
    "setup_tracing",
    "AlertManager",
]
