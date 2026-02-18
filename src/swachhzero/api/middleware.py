"""Custom middleware for the SwachhZero API.

Provides request-ID injection, structured request logging, token-bucket
rate limiting per client IP, and security header injection.

Classes
-------
* :class:`RequestIdMiddleware` — adds ``X-Request-ID`` header (UUID)
* :class:`RequestLoggingMiddleware` — logs method, path, status, duration
* :class:`RateLimitMiddleware` — per-IP token-bucket rate limiting
* :class:`SecurityHeadersMiddleware` — injects security response headers
"""

from __future__ import annotations

import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable

import structlog
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from swachhzero.core.logging import get_logger
from swachhzero.monitoring.metrics import get_metrics_collector

__all__ = [
    "RateLimitMiddleware",
    "RequestIdMiddleware",
    "RequestLoggingMiddleware",
    "SecurityHeadersMiddleware",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Request ID middleware
# ---------------------------------------------------------------------------

class RequestIdMiddleware(BaseHTTPMiddleware):
    """Inject a unique ``X-Request-ID`` into every request and response.

    If the incoming request already carries the header, it is propagated.
    Otherwise a new UUIDv4 is generated. The ID is also bound to
    structlog context variables for correlated logging.
    """

    async def dispatch(
        self, request: Request, call_next: Callable[..., Response]
    ) -> Response:
        """Process request with request-ID injection."""
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id

        # Bind to structlog context for downstream correlated logs
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


# ---------------------------------------------------------------------------
# Request logging middleware
# ---------------------------------------------------------------------------

class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log all incoming requests with timing information.

    Captures method, path, status code, response time, and client IP
    as structured log events. Also feeds the metrics collector.
    """

    def __init__(self, app: Any, exclude_paths: set[str] | None = None) -> None:
        super().__init__(app)
        self._exclude_paths = exclude_paths or {"/health", "/ready", "/metrics"}

    async def dispatch(
        self, request: Request, call_next: Callable[..., Response]
    ) -> Response:
        """Process request with logging and metrics recording."""
        start_time = time.perf_counter()
        client_ip = self._get_client_ip(request)

        response: Response
        try:
            response = await call_next(request)
        except Exception:
            duration = time.perf_counter() - start_time
            logger.exception(
                "http_request_error",
                method=request.method,
                path=str(request.url.path),
                client_ip=client_ip,
                duration_ms=round(duration * 1000, 2),
            )
            raise

        duration = time.perf_counter() - start_time
        path = str(request.url.path)

        # Record metrics
        collector = get_metrics_collector()
        collector.record_request(request.method, path, response.status_code, duration)

        # Skip noisy health-check logs
        if path not in self._exclude_paths:
            logger.info(
                "http_request",
                method=request.method,
                path=path,
                status_code=response.status_code,
                duration_ms=round(duration * 1000, 2),
                client_ip=client_ip,
                request_id=getattr(request.state, "request_id", None),
                content_length=response.headers.get("content-length"),
            )

        # Inject server timing header
        response.headers["Server-Timing"] = f"total;dur={duration * 1000:.1f}"
        return response

    @staticmethod
    def _get_client_ip(request: Request) -> str:
        """Extract client IP, respecting X-Forwarded-For behind proxies."""
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"


# ---------------------------------------------------------------------------
# Rate limiting middleware (token bucket)
# ---------------------------------------------------------------------------

@dataclass
class _TokenBucket:
    """In-memory token bucket for a single client."""

    tokens: float
    max_tokens: float
    refill_rate: float  # tokens per second
    last_refill: float = field(default_factory=time.monotonic)

    def consume(self, tokens: float = 1.0) -> bool:
        """Attempt to consume *tokens*. Returns ``True`` if allowed."""
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.max_tokens, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

    @property
    def retry_after(self) -> float:
        """Seconds until at least one token is available."""
        if self.tokens >= 1.0:
            return 0.0
        return (1.0 - self.tokens) / self.refill_rate


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-client-IP token-bucket rate limiting.

    Parameters
    ----------
    app:
        ASGI application.
    requests_per_minute:
        Maximum sustained request rate per client IP.
    burst_size:
        Maximum burst size (bucket capacity).
    exclude_paths:
        Paths exempt from rate limiting (e.g. health checks).
    """

    def __init__(
        self,
        app: Any,
        requests_per_minute: int = 60,
        burst_size: int | None = None,
        exclude_paths: set[str] | None = None,
    ) -> None:
        super().__init__(app)
        self._rate = requests_per_minute / 60.0  # tokens per second
        self._burst = float(burst_size or requests_per_minute)
        self._buckets: dict[str, _TokenBucket] = defaultdict(
            lambda: _TokenBucket(
                tokens=self._burst,
                max_tokens=self._burst,
                refill_rate=self._rate,
            )
        )
        self._exclude = exclude_paths or {"/health", "/ready", "/metrics"}
        self._cleanup_counter = 0
        self._cleanup_interval = 1000  # cleanup every N requests

    async def dispatch(
        self, request: Request, call_next: Callable[..., Response]
    ) -> Response:
        """Apply rate limiting to the request."""
        path = str(request.url.path)

        # Skip rate limiting for exempt paths
        if path in self._exclude:
            return await call_next(request)

        client_ip = RequestLoggingMiddleware._get_client_ip(request)
        bucket = self._buckets[client_ip]

        if not bucket.consume():
            retry_after = max(1.0, bucket.retry_after)
            logger.warning(
                "rate_limit_exceeded",
                client_ip=client_ip,
                path=path,
                retry_after=round(retry_after, 1),
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limit_exceeded",
                    "message": "Too many requests. Please retry later.",
                    "retry_after_seconds": round(retry_after, 1),
                },
                headers={
                    "Retry-After": str(int(retry_after)),
                    "X-RateLimit-Limit": str(int(self._burst)),
                    "X-RateLimit-Remaining": "0",
                },
            )

        response = await call_next(request)

        # Add rate limit headers
        response.headers["X-RateLimit-Limit"] = str(int(self._burst))
        response.headers["X-RateLimit-Remaining"] = str(int(bucket.tokens))

        # Periodic cleanup of stale buckets
        self._cleanup_counter += 1
        if self._cleanup_counter >= self._cleanup_interval:
            self._cleanup_stale_buckets()
            self._cleanup_counter = 0

        return response

    def _cleanup_stale_buckets(self) -> None:
        """Remove buckets that haven't been used in over 10 minutes."""
        now = time.monotonic()
        stale_keys = [
            ip
            for ip, bucket in self._buckets.items()
            if (now - bucket.last_refill) > 600
        ]
        for key in stale_keys:
            del self._buckets[key]
        if stale_keys:
            logger.debug("rate_limit_buckets_cleaned", removed=len(stale_keys))


# ---------------------------------------------------------------------------
# Security headers middleware
# ---------------------------------------------------------------------------

class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Inject standard security response headers.

    Adds ``X-Content-Type-Options``, ``X-Frame-Options``,
    ``Strict-Transport-Security``, ``Referrer-Policy``,
    ``Permissions-Policy``, and ``X-XSS-Protection``.
    """

    # Default security headers applied to every response
    DEFAULT_HEADERS: dict[str, str] = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY",
        "X-XSS-Protection": "1; mode=block",
        "Referrer-Policy": "strict-origin-when-cross-origin",
        "Permissions-Policy": (
            "accelerometer=(), camera=(), geolocation=(), gyroscope=(), "
            "magnetometer=(), microphone=(), payment=(), usb=()"
        ),
        "Cache-Control": "no-store, no-cache, must-revalidate",
        "Pragma": "no-cache",
    }

    def __init__(
        self,
        app: Any,
        hsts_enabled: bool = True,
        hsts_max_age: int = 63072000,
        custom_headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(app)
        self._headers = dict(self.DEFAULT_HEADERS)
        if hsts_enabled:
            self._headers["Strict-Transport-Security"] = (
                f"max-age={hsts_max_age}; includeSubDomains; preload"
            )
        if custom_headers:
            self._headers.update(custom_headers)

    async def dispatch(
        self, request: Request, call_next: Callable[..., Response]
    ) -> Response:
        """Add security headers to every response."""
        response = await call_next(request)
        for header, value in self._headers.items():
            response.headers.setdefault(header, value)
        return response
