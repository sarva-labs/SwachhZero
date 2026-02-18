"""FastAPI application factory for SwachhZero API.

Creates and configures the FastAPI application with the full middleware
stack, exception handlers, route registration, and lifecycle management.

Functions
---------
* :func:`create_app` — build and return the configured FastAPI instance
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from swachhzero.core.config import get_settings
from swachhzero.core.constants import API_V1_PREFIX, GRAPHQL_PATH
from swachhzero.core.exceptions import (
    APIError,
    AuthenticationError,
    AuthorizationError,
    ConfigurationError,
    DataError,
    DataNotFoundError,
    InfrastructureError,
    ModelError,
    ModelNotFoundError,
    RateLimitError,
    SwachhZeroError,
)
from swachhzero.core.logging import get_logger, setup_logging
from swachhzero.monitoring.metrics import get_metrics_collector

__all__ = ["create_app"]

logger = get_logger(__name__)

# Application start time for uptime calculation
_start_time: float = 0.0


# ---------------------------------------------------------------------------
# Lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager for startup and shutdown events.

    **Startup:**
    - Configure structured logging
    - Initialize metrics collector
    - Set up tracing (if configured)
    - Log application metadata

    **Shutdown:**
    - Flush metrics
    - Close database connections
    - Log shutdown event
    """
    global _start_time
    settings = get_settings()

    # --- Startup ---
    json_fmt = settings.environment.value != "development"
    setup_logging(log_level=settings.log_level, json_format=json_fmt)

    _start_time = time.time()

    # Initialize metrics
    collector = get_metrics_collector()

    # Set up tracing (best-effort; no hard dependency on OTel)
    try:
        from swachhzero.monitoring.tracing import setup_tracing

        setup_tracing(service_name=settings.app_name)
    except Exception:
        logger.debug("tracing_setup_skipped", reason="optional dependency missing")

    logger.info(
        "swachhzero_starting",
        version=settings.version,
        environment=settings.environment.value,
        debug=settings.debug,
        api_prefix=API_V1_PREFIX,
        host=settings.api.host,
        port=settings.api.port,
    )

    yield

    # --- Shutdown ---
    logger.info("swachhzero_shutting_down", uptime_seconds=round(time.time() - _start_time, 1))

    # Close DB session factories
    try:
        from swachhzero.api.deps import _session_factories

        for factory in _session_factories.values():
            await factory.close()
        logger.info("db_connections_closed")
    except Exception:
        logger.debug("db_cleanup_skipped")


# ---------------------------------------------------------------------------
# Exception handlers
# ---------------------------------------------------------------------------

def _error_status(exc: SwachhZeroError) -> int:
    """Map exception type to HTTP status code."""
    mapping: dict[type, int] = {
        AuthenticationError: 401,
        AuthorizationError: 403,
        RateLimitError: 429,
        DataNotFoundError: 404,
        ModelNotFoundError: 404,
        DataError: 400,
        ModelError: 422,
        APIError: 400,
        ConfigurationError: 500,
        InfrastructureError: 503,
    }
    for exc_type, status_code in mapping.items():
        if isinstance(exc, exc_type):
            return status_code
    return 500


async def _swachhzero_error_handler(
    request: Request, exc: SwachhZeroError
) -> JSONResponse:
    """Handle all errors in the SwachhZeroError hierarchy.

    Maps exception classes to appropriate HTTP status codes and returns
    a consistent JSON error envelope.
    """
    status_code = _error_status(exc)
    request_id = getattr(request.state, "request_id", None)

    body: dict[str, Any] = {
        "error": type(exc).__name__,
        "message": exc.message,
        "status_code": status_code,
    }
    if exc.details:
        body["details"] = exc.details
    if request_id:
        body["request_id"] = request_id

    if status_code >= 500:
        logger.error(
            "unhandled_swachhzero_error",
            error_type=type(exc).__name__,
            message=exc.message,
            status_code=status_code,
            request_id=request_id,
        )
    else:
        logger.warning(
            "client_error",
            error_type=type(exc).__name__,
            message=exc.message,
            status_code=status_code,
        )

    return JSONResponse(status_code=status_code, content=body)


async def _generic_error_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Catch-all handler for unhandled exceptions.

    Prevents leaking internal details to clients while logging the full
    stack trace for debugging.
    """
    request_id = getattr(request.state, "request_id", None)
    logger.exception(
        "unhandled_exception",
        error_type=type(exc).__name__,
        path=str(request.url.path),
        request_id=request_id,
    )
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred.",
            "request_id": request_id,
        },
    )


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Assembles the full middleware stack, exception handlers, and route
    modules into a production-ready FastAPI instance.

    Returns:
        Configured :class:`FastAPI` application.
    """
    settings = get_settings()

    # OpenAPI tag metadata
    tags_metadata = [
        {
            "name": "health",
            "description": "Health checks, readiness probes, and Prometheus metrics.",
        },
        {
            "name": "data",
            "description": "Data source management, ingestion, and catalog operations.",
        },
        {
            "name": "predictions",
            "description": "Model inference, prediction submission, and results.",
        },
        {
            "name": "scenarios",
            "description": "Climate and policy scenario simulation and comparison.",
        },
        {
            "name": "citizen",
            "description": "Citizen science observations, validation, and campaigns.",
        },
        {
            "name": "websocket",
            "description": "Real-time WebSocket streaming for sensor data and alerts.",
        },
    ]

    app = FastAPI(
        title="SwachhZero API",
        description=(
            "AI Platform for Planetary Well-Being — providing multi-modal earth "
            "observation data integration, ML-powered predictions, scenario "
            "simulation, and citizen science engagement."
        ),
        version=settings.version,
        docs_url=f"{API_V1_PREFIX}/docs",
        redoc_url=f"{API_V1_PREFIX}/redoc",
        openapi_url=f"{API_V1_PREFIX}/openapi.json",
        openapi_tags=tags_metadata,
        lifespan=lifespan,
        license_info={
            "name": "Apache 2.0",
            "url": "https://www.apache.org/licenses/LICENSE-2.0.html",
        },
        contact={
            "name": "SwachhZero Team",
            "url": "https://github.com/swachhzero",
        },
    )

    # ---- Middleware stack (outermost → innermost) ----
    # Note: Starlette applies middleware in reverse registration order,
    # so we register innermost first.

    from swachhzero.api.middleware import (
        RateLimitMiddleware,
        RequestIdMiddleware,
        RequestLoggingMiddleware,
        SecurityHeadersMiddleware,
    )

    # 4. Security headers (innermost — runs last on request, first on response)
    app.add_middleware(SecurityHeadersMiddleware)

    # 3. Rate limiting
    app.add_middleware(
        RateLimitMiddleware,
        requests_per_minute=settings.api.rate_limit_per_minute,
    )

    # 2. Request logging
    app.add_middleware(RequestLoggingMiddleware)

    # 1. Request ID (outermost — runs first)
    app.add_middleware(RequestIdMiddleware)

    # CORS — handled by Starlette's built-in middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-RateLimit-Limit", "X-RateLimit-Remaining"],
    )

    # ---- Exception handlers ----
    app.add_exception_handler(SwachhZeroError, _swachhzero_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, _generic_error_handler)

    # ---- Route registration ----
    from swachhzero.api.routes.health import router as health_router

    app.include_router(health_router, prefix=API_V1_PREFIX, tags=["health"])

    from swachhzero.api.routes.data import router as data_router

    app.include_router(data_router, prefix=API_V1_PREFIX, tags=["data"])

    from swachhzero.api.routes.predictions import router as predictions_router

    app.include_router(predictions_router, prefix=API_V1_PREFIX, tags=["predictions"])

    from swachhzero.api.routes.scenarios import router as scenarios_router

    app.include_router(scenarios_router, prefix=API_V1_PREFIX, tags=["scenarios"])

    from swachhzero.api.routes.citizen import router as citizen_router

    app.include_router(citizen_router, prefix=API_V1_PREFIX, tags=["citizen"])

    # WebSocket routes
    from swachhzero.api.websocket.streams import router as ws_router

    app.include_router(ws_router, tags=["websocket"])

    # GraphQL mount (best-effort)
    try:
        from swachhzero.api.graphql.schema import graphql_app

        if graphql_app is not None:
            app.include_router(graphql_app, prefix=GRAPHQL_PATH, tags=["graphql"])
    except Exception:
        logger.debug("graphql_mount_skipped", reason="schema not available")

    logger.info(
        "swachhzero_app_configured",
        routes=len(app.routes),
        middleware_count=len(app.user_middleware),
    )
    return app
