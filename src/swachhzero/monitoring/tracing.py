"""OpenTelemetry distributed tracing configuration.

Provides trace context propagation, span creation, and export to
observability backends (Jaeger, Tempo, OTLP). Includes a lightweight
``trace_function`` decorator for automatic instrumentation and manual
span creation utilities.

Functions
---------
* :func:`setup_tracing` — configure the global tracer provider
* :func:`trace_function` — decorator for automatic span creation
* :func:`create_span` — manual span creation context manager
* :func:`get_tracer` — obtain a named tracer instance
"""

from __future__ import annotations

import functools
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Generator, TypeVar
from uuid import uuid4

from swachhzero.core.logging import get_logger

__all__ = [
    "setup_tracing",
    "trace_function",
    "create_span",
    "get_tracer",
    "Span",
    "Tracer",
    "TracingConfig",
]

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


# ---------------------------------------------------------------------------
# Span & Tracer (lightweight, no OTel dependency required)
# ---------------------------------------------------------------------------

@dataclass
class Span:
    """Lightweight span representation for distributed tracing.

    When OpenTelemetry SDK is available, this wraps a real OTel span.
    Otherwise it provides a compatible in-memory fallback for local
    development and testing.
    """

    trace_id: str = field(default_factory=lambda: uuid4().hex)
    span_id: str = field(default_factory=lambda: uuid4().hex[:16])
    parent_id: str | None = None
    name: str = ""
    attributes: dict[str, Any] = field(default_factory=dict)
    start_time: float = field(default_factory=time.monotonic)
    end_time: float | None = None
    status: str = "OK"
    events: list[dict[str, Any]] = field(default_factory=list)

    def set_attribute(self, key: str, value: Any) -> None:
        """Attach a key-value attribute to this span."""
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        """Record a timestamped event on this span."""
        self.events.append({
            "name": name,
            "timestamp": time.monotonic(),
            "attributes": attributes or {},
        })

    def set_status(self, status: str, description: str = "") -> None:
        """Set span status (OK, ERROR)."""
        self.status = status
        if description:
            self.set_attribute("status_description", description)

    def end(self) -> None:
        """Mark the span as finished."""
        self.end_time = time.monotonic()

    @property
    def duration_ms(self) -> float:
        """Span duration in milliseconds."""
        end = self.end_time if self.end_time is not None else time.monotonic()
        return (end - self.start_time) * 1000


@dataclass
class TracingConfig:
    """Configuration for the tracing subsystem."""

    service_name: str = "swachhzero"
    exporter: str = "otlp"
    endpoint: str = "http://localhost:4317"
    sample_rate: float = 1.0
    enabled: bool = True
    propagation_format: str = "w3c"
    max_export_batch_size: int = 512
    export_timeout_ms: int = 30_000


class Tracer:
    """Named tracer that creates spans for a specific component.

    Acts as a lightweight wrapper. When the OpenTelemetry SDK is installed,
    :func:`setup_tracing` upgrades this to delegate to a real OTel tracer.

    Parameters
    ----------
    name:
        Instrumentation scope name (e.g. ``"swachhzero.api"``).
    """

    def __init__(self, name: str, config: TracingConfig | None = None) -> None:
        self.name = name
        self.config = config or TracingConfig()
        self._active_spans: list[Span] = []
        self._otel_tracer: Any = None  # real OTel tracer if available

    @contextmanager
    def start_span(
        self,
        name: str,
        attributes: dict[str, Any] | None = None,
        parent: Span | None = None,
    ) -> Generator[Span, None, None]:
        """Create and yield a span, ending it on context exit.

        Args:
            name: Span name / operation.
            attributes: Initial span attributes.
            parent: Optional parent span for nesting.

        Yields:
            The active :class:`Span`.
        """
        if self._otel_tracer is not None:
            yield from self._start_otel_span(name, attributes, parent)
            return

        span = Span(
            name=name,
            parent_id=parent.span_id if parent else None,
            trace_id=parent.trace_id if parent else uuid4().hex,
            attributes=attributes or {},
        )
        self._active_spans.append(span)
        try:
            yield span
        except Exception as exc:
            span.set_status("ERROR", str(exc))
            raise
        finally:
            span.end()
            self._active_spans.pop()
            if span.duration_ms > 1000:
                logger.warning(
                    "slow_span_detected",
                    span_name=name,
                    duration_ms=round(span.duration_ms, 2),
                    tracer=self.name,
                )

    def _start_otel_span(
        self,
        name: str,
        attributes: dict[str, Any] | None,
        parent: Span | None,
    ) -> Generator[Span, None, None]:
        """Delegate to real OpenTelemetry tracer when available."""
        try:
            from opentelemetry import trace as otel_trace

            with self._otel_tracer.start_as_current_span(
                name, attributes=attributes
            ) as otel_span:
                span = Span(
                    name=name,
                    trace_id=format(otel_span.get_span_context().trace_id, "032x"),
                    span_id=format(otel_span.get_span_context().span_id, "016x"),
                    attributes=attributes or {},
                )
                try:
                    yield span
                except Exception as exc:
                    otel_span.set_status(
                        otel_trace.StatusCode.ERROR, str(exc)
                    )
                    span.set_status("ERROR", str(exc))
                    raise
                finally:
                    span.end()
        except ImportError:
            span = Span(name=name, attributes=attributes or {})
            yield span
            span.end()


# ---------------------------------------------------------------------------
# Module-level tracer registry
# ---------------------------------------------------------------------------

_tracers: dict[str, Tracer] = {}
_global_config = TracingConfig()
_initialized = False


def get_tracer(name: str) -> Tracer:
    """Obtain a named :class:`Tracer` instance.

    Args:
        name: Instrumentation scope (e.g. ``"swachhzero.inference"``).

    Returns:
        Cached :class:`Tracer` for the given name.
    """
    if name not in _tracers:
        _tracers[name] = Tracer(name, _global_config)
    return _tracers[name]


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup_tracing(
    service_name: str = "swachhzero",
    exporter: str = "otlp",
    endpoint: str = "http://localhost:4317",
    sample_rate: float = 1.0,
) -> None:
    """Initialize OpenTelemetry tracing for the application.

    Attempts to configure the OTel SDK if installed; otherwise falls back
    to the lightweight built-in tracer for development.

    Args:
        service_name: Service name for traces.
        exporter: Exporter type (``"otlp"``, ``"jaeger"``, ``"console"``).
        endpoint: Exporter endpoint URL.
        sample_rate: Trace sampling rate (0.0 – 1.0).
    """
    global _global_config, _initialized

    _global_config = TracingConfig(
        service_name=service_name,
        exporter=exporter,
        endpoint=endpoint,
        sample_rate=sample_rate,
    )

    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.sampling import TraceIdRatioBased

        resource = Resource.create({"service.name": service_name})
        sampler = TraceIdRatioBased(sample_rate)
        provider = TracerProvider(resource=resource, sampler=sampler)

        if exporter == "otlp":
            from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                OTLPSpanExporter,
            )
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            otlp_exporter = OTLPSpanExporter(endpoint=endpoint)
            provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
        elif exporter == "console":
            from opentelemetry.sdk.trace.export import (
                ConsoleSpanExporter,
                SimpleSpanProcessor,
            )

            provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

        otel_trace.set_tracer_provider(provider)

        # Upgrade existing tracers
        for name, tracer in _tracers.items():
            tracer._otel_tracer = otel_trace.get_tracer(name)
            tracer.config = _global_config

        _initialized = True
        logger.info(
            "otel_tracing_configured",
            service=service_name,
            exporter=exporter,
            endpoint=endpoint,
            sample_rate=sample_rate,
        )

    except ImportError:
        _initialized = True
        logger.info(
            "tracing_fallback_mode",
            reason="opentelemetry SDK not installed",
            service=service_name,
        )


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------

def trace_function(
    name: str | None = None,
    tracer_name: str = "swachhzero",
    attributes: dict[str, Any] | None = None,
) -> Callable[[F], F]:
    """Decorator that wraps a function in a tracing span.

    Works for both sync and async functions.

    Args:
        name: Span name. Defaults to ``<module>.<function>``.
        tracer_name: Tracer scope name.
        attributes: Extra span attributes.

    Returns:
        Decorated function.

    Example::

        @trace_function(name="compute_features")
        async def compute_features(data):
            ...
    """
    def decorator(func: F) -> F:
        span_name = name or f"{func.__module__}.{func.__qualname__}"
        tracer = get_tracer(tracer_name)

        if _is_async(func):
            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                with tracer.start_span(span_name, attributes=attributes) as span:
                    span.set_attribute("function", func.__qualname__)
                    try:
                        result = await func(*args, **kwargs)
                        return result
                    except Exception as exc:
                        span.set_status("ERROR", str(exc))
                        raise
            return async_wrapper  # type: ignore[return-value]
        else:
            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                with tracer.start_span(span_name, attributes=attributes) as span:
                    span.set_attribute("function", func.__qualname__)
                    try:
                        result = func(*args, **kwargs)
                        return result
                    except Exception as exc:
                        span.set_status("ERROR", str(exc))
                        raise
            return sync_wrapper  # type: ignore[return-value]

    return decorator


def _is_async(func: Callable[..., Any]) -> bool:
    """Check if a function is a coroutine function."""
    import asyncio
    return asyncio.iscoroutinefunction(func)


# ---------------------------------------------------------------------------
# Manual span creation
# ---------------------------------------------------------------------------

@contextmanager
def create_span(
    name: str,
    attributes: dict[str, Any] | None = None,
    tracer_name: str = "swachhzero",
) -> Generator[Span, None, None]:
    """Create a manual tracing span as a context manager.

    Args:
        name: Span / operation name.
        attributes: Initial span attributes.
        tracer_name: Which tracer to use.

    Yields:
        Active :class:`Span` instance.

    Example::

        with create_span("db_query", {"table": "predictions"}) as span:
            result = await db.execute(query)
            span.set_attribute("row_count", len(result))
    """
    tracer = get_tracer(tracer_name)
    with tracer.start_span(name, attributes=attributes) as span:
        yield span
