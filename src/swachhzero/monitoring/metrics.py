"""Prometheus-compatible metrics for SwachhZero system monitoring.

Defines application-level metrics for API performance, model inference,
data pipeline throughput, and system health. Provides a lightweight
Prometheus text-format exporter without requiring the prometheus_client
library at runtime (zero external dependency).

Classes
-------
* :class:`MetricsCollector` — singleton that collects and exposes all metrics
"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from swachhzero.core.logging import get_logger

__all__ = [
    "MetricsCollector",
    "get_metrics_collector",
    "record_request",
    "record_inference",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Metric data structures
# ---------------------------------------------------------------------------

@dataclass
class CounterMetric:
    """A monotonically increasing counter."""

    name: str
    help_text: str
    labels: list[str] = field(default_factory=list)
    _values: dict[tuple[str, ...], float] = field(default_factory=lambda: defaultdict(float))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def inc(self, amount: float = 1.0, **label_values: str) -> None:
        """Increment counter by *amount* for the given label combination."""
        key = tuple(label_values.get(lbl, "") for lbl in self.labels)
        with self._lock:
            self._values[key] += amount

    def get(self, **label_values: str) -> float:
        """Return current value for a label combination."""
        key = tuple(label_values.get(lbl, "") for lbl in self.labels)
        return self._values.get(key, 0.0)

    def collect(self) -> list[dict[str, Any]]:
        """Return all series for Prometheus export."""
        with self._lock:
            return [
                {"labels": dict(zip(self.labels, k)), "value": v}
                for k, v in self._values.items()
            ]


@dataclass
class HistogramMetric:
    """A cumulative histogram with configurable bucket boundaries."""

    name: str
    help_text: str
    labels: list[str] = field(default_factory=list)
    buckets: tuple[float, ...] = (
        0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
    )
    _sums: dict[tuple[str, ...], float] = field(default_factory=lambda: defaultdict(float))
    _counts: dict[tuple[str, ...], int] = field(default_factory=lambda: defaultdict(int))
    _bucket_counts: dict[tuple[str, ...], list[int]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def observe(self, value: float, **label_values: str) -> None:
        """Record an observation."""
        key = tuple(label_values.get(lbl, "") for lbl in self.labels)
        with self._lock:
            self._sums[key] += value
            self._counts[key] += 1
            if key not in self._bucket_counts:
                self._bucket_counts[key] = [0] * len(self.buckets)
            for i, bound in enumerate(self.buckets):
                if value <= bound:
                    self._bucket_counts[key][i] += 1

    def collect(self) -> list[dict[str, Any]]:
        """Return all series for Prometheus export."""
        with self._lock:
            results: list[dict[str, Any]] = []
            for key in self._sums:
                labels = dict(zip(self.labels, key))
                results.append({
                    "labels": labels,
                    "sum": self._sums[key],
                    "count": self._counts[key],
                    "buckets": list(zip(self.buckets, self._bucket_counts.get(key, []))),
                })
            return results


@dataclass
class GaugeMetric:
    """A metric that can increase and decrease."""

    name: str
    help_text: str
    labels: list[str] = field(default_factory=list)
    _values: dict[tuple[str, ...], float] = field(default_factory=lambda: defaultdict(float))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def set(self, value: float, **label_values: str) -> None:
        """Set gauge to an absolute *value*."""
        key = tuple(label_values.get(lbl, "") for lbl in self.labels)
        with self._lock:
            self._values[key] = value

    def inc(self, amount: float = 1.0, **label_values: str) -> None:
        """Increment gauge."""
        key = tuple(label_values.get(lbl, "") for lbl in self.labels)
        with self._lock:
            self._values[key] += amount

    def dec(self, amount: float = 1.0, **label_values: str) -> None:
        """Decrement gauge."""
        key = tuple(label_values.get(lbl, "") for lbl in self.labels)
        with self._lock:
            self._values[key] -= amount

    def get(self, **label_values: str) -> float:
        """Return current value for a label combination."""
        key = tuple(label_values.get(lbl, "") for lbl in self.labels)
        return self._values.get(key, 0.0)

    def collect(self) -> list[dict[str, Any]]:
        """Return all series for Prometheus export."""
        with self._lock:
            return [
                {"labels": dict(zip(self.labels, k)), "value": v}
                for k, v in self._values.items()
            ]


# ---------------------------------------------------------------------------
# Metrics collector
# ---------------------------------------------------------------------------

class MetricsCollector:
    """Central collector that owns all application metrics.

    Exposes ``get_metrics()`` which returns Prometheus text exposition format.
    Thread-safe — all underlying metric types use locks.

    Usage::

        collector = MetricsCollector()
        collector.record_request("GET", "/health", 200, 0.003)
        print(collector.get_metrics())
    """

    def __init__(self) -> None:
        self._start_time = time.monotonic()

        # --- Counters ---
        self.request_count = CounterMetric(
            name="swachhzero_http_requests_total",
            help_text="Total HTTP requests processed",
            labels=["method", "path", "status"],
        )
        self.prediction_count = CounterMetric(
            name="swachhzero_predictions_total",
            help_text="Total predictions served",
            labels=["model", "prediction_type"],
        )
        self.data_ingestion_count = CounterMetric(
            name="swachhzero_data_ingestion_total",
            help_text="Total data ingestion records processed",
            labels=["modality", "tier"],
        )
        self.cache_hits = CounterMetric(
            name="swachhzero_cache_hits_total",
            help_text="Total prediction cache hits",
            labels=["cache_type"],
        )
        self.cache_misses = CounterMetric(
            name="swachhzero_cache_misses_total",
            help_text="Total prediction cache misses",
            labels=["cache_type"],
        )
        self.error_count = CounterMetric(
            name="swachhzero_errors_total",
            help_text="Total errors encountered",
            labels=["error_type", "component"],
        )

        # --- Histograms ---
        self.request_duration = HistogramMetric(
            name="swachhzero_http_request_duration_seconds",
            help_text="HTTP request duration in seconds",
            labels=["method", "path"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
        )
        self.inference_duration = HistogramMetric(
            name="swachhzero_inference_duration_seconds",
            help_text="Model inference duration in seconds",
            labels=["model", "device"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
        )

        # --- Gauges ---
        self.active_connections = GaugeMetric(
            name="swachhzero_active_connections",
            help_text="Currently active WebSocket connections",
            labels=["channel"],
        )
        self.loaded_models = GaugeMetric(
            name="swachhzero_loaded_models",
            help_text="Number of currently loaded ML models",
            labels=[],
        )
        self.uptime_seconds = GaugeMetric(
            name="swachhzero_uptime_seconds",
            help_text="Application uptime in seconds",
            labels=[],
        )

        logger.info("metrics_collector_initialized")

    # -- Convenience recording methods --------------------------------------

    def record_request(
        self,
        method: str,
        path: str,
        status: int,
        duration: float,
    ) -> None:
        """Record an HTTP request metric.

        Args:
            method: HTTP method (GET, POST, etc.).
            path: Request path.
            status: HTTP response status code.
            duration: Request duration in seconds.
        """
        status_str = str(status)
        self.request_count.inc(method=method, path=path, status=status_str)
        self.request_duration.observe(duration, method=method, path=path)

    def record_inference(
        self,
        model: str,
        duration: float,
        success: bool,
        device: str = "cpu",
        prediction_type: str = "unknown",
    ) -> None:
        """Record a model inference metric.

        Args:
            model: Model name.
            duration: Inference duration in seconds.
            success: Whether inference succeeded.
            device: Compute device used.
            prediction_type: Type of prediction made.
        """
        self.inference_duration.observe(duration, model=model, device=device)
        if success:
            self.prediction_count.inc(model=model, prediction_type=prediction_type)
        else:
            self.error_count.inc(error_type="inference_failure", component=model)

    def record_cache_access(self, hit: bool, cache_type: str = "prediction") -> None:
        """Record a cache hit or miss."""
        if hit:
            self.cache_hits.inc(cache_type=cache_type)
        else:
            self.cache_misses.inc(cache_type=cache_type)

    def record_ingestion(self, modality: str, tier: str, count: int = 1) -> None:
        """Record data ingestion records processed."""
        self.data_ingestion_count.inc(amount=float(count), modality=modality, tier=tier)

    # -- Prometheus text exposition ------------------------------------------

    def get_metrics(self) -> str:
        """Return all metrics in Prometheus text exposition format.

        Returns:
            Multi-line string in Prometheus text format.
        """
        self.uptime_seconds.set(time.monotonic() - self._start_time)
        lines: list[str] = []

        # Counters
        for counter in (
            self.request_count,
            self.prediction_count,
            self.data_ingestion_count,
            self.cache_hits,
            self.cache_misses,
            self.error_count,
        ):
            lines.append(f"# HELP {counter.name} {counter.help_text}")
            lines.append(f"# TYPE {counter.name} counter")
            for series in counter.collect():
                label_str = self._format_labels(series["labels"])
                lines.append(f"{counter.name}{label_str} {series['value']}")

        # Histograms
        for hist in (self.request_duration, self.inference_duration):
            lines.append(f"# HELP {hist.name} {hist.help_text}")
            lines.append(f"# TYPE {hist.name} histogram")
            for series in hist.collect():
                label_str = self._format_labels(series["labels"])
                cumulative = 0
                for bound, count in series["buckets"]:
                    cumulative += count
                    le_labels = {**series["labels"], "le": str(bound)}
                    le_str = self._format_labels(le_labels)
                    lines.append(f"{hist.name}_bucket{le_str} {cumulative}")
                inf_labels = {**series["labels"], "le": "+Inf"}
                inf_str = self._format_labels(inf_labels)
                lines.append(f"{hist.name}_bucket{inf_str} {series['count']}")
                lines.append(f"{hist.name}_sum{label_str} {series['sum']}")
                lines.append(f"{hist.name}_count{label_str} {series['count']}")

        # Gauges
        for gauge in (
            self.active_connections,
            self.loaded_models,
            self.uptime_seconds,
        ):
            lines.append(f"# HELP {gauge.name} {gauge.help_text}")
            lines.append(f"# TYPE {gauge.name} gauge")
            for series in gauge.collect():
                label_str = self._format_labels(series["labels"])
                lines.append(f"{gauge.name}{label_str} {series['value']}")

        return "\n".join(lines) + "\n"

    @staticmethod
    def _format_labels(labels: dict[str, str]) -> str:
        """Format label dict as Prometheus label string."""
        if not labels:
            return ""
        parts = [f'{k}="{v}"' for k, v in sorted(labels.items()) if v]
        return "{" + ",".join(parts) + "}" if parts else ""


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_collector: MetricsCollector | None = None
_collector_lock = threading.Lock()


def get_metrics_collector() -> MetricsCollector:
    """Get or create the global :class:`MetricsCollector` singleton."""
    global _collector
    if _collector is None:
        with _collector_lock:
            if _collector is None:
                _collector = MetricsCollector()
    return _collector


def record_request(method: str, path: str, status: int, duration: float) -> None:
    """Convenience: record an HTTP request on the global collector."""
    get_metrics_collector().record_request(method, path, status, duration)


def record_inference(
    model: str, duration: float, success: bool, device: str = "cpu"
) -> None:
    """Convenience: record model inference on the global collector."""
    get_metrics_collector().record_inference(model, duration, success, device)
