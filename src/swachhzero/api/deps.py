"""Dependency injection for FastAPI endpoints.

Provides reusable dependencies for settings, database sessions,
authentication, rate limiting, and pagination.

Functions / Classes
-------------------
* :func:`get_settings` — inject application settings
* :func:`get_db_session` — async DB session factory
* :func:`get_current_user` — API key or JWT authentication
* :func:`get_rate_limiter` — in-memory token bucket rate limiter
* :func:`verify_api_key` — header-based API key verification
* :class:`PaginationParams` — common pagination dependency
"""

from __future__ import annotations

import hashlib
import hmac
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator

from fastapi import Depends, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from swachhzero.core.config import Settings, get_settings as _get_settings
from swachhzero.core.exceptions import AuthenticationError, RateLimitError
from swachhzero.core.logging import get_logger

__all__ = [
    "PaginationParams",
    "get_current_user",
    "get_db_session",
    "get_rate_limiter",
    "get_settings",
    "verify_api_key",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

async def get_settings() -> Settings:
    """FastAPI dependency: inject application settings singleton.

    Returns:
        Cached :class:`Settings` instance.
    """
    return _get_settings()


# ---------------------------------------------------------------------------
# Database session
# ---------------------------------------------------------------------------

class _AsyncSessionFactory:
    """Lightweight async DB session context manager.

    In production this wraps ``sqlalchemy.ext.asyncio.AsyncSession``.
    For development / testing it provides a no-op stub that doesn't
    require a running database.
    """

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._engine: Any = None
        self._session_factory: Any = None

    async def _ensure_engine(self) -> None:
        """Lazily create the async engine and session factory."""
        if self._engine is not None:
            return
        try:
            from sqlalchemy.ext.asyncio import (
                AsyncSession,
                async_sessionmaker,
                create_async_engine,
            )

            self._engine = create_async_engine(
                str(self.dsn),
                pool_size=20,
                max_overflow=10,
                pool_pre_ping=True,
                echo=False,
            )
            self._session_factory = async_sessionmaker(
                self._engine, class_=AsyncSession, expire_on_commit=False
            )
        except ImportError:
            logger.warning("sqlalchemy_not_installed", msg="Using stub DB session")

    async def create_session(self) -> AsyncGenerator[Any, None]:
        """Yield an async database session."""
        await self._ensure_engine()

        if self._session_factory is not None:
            async with self._session_factory() as session:
                try:
                    yield session
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise
        else:
            # Stub session for development without a DB
            yield _StubSession()

    async def close(self) -> None:
        """Dispose the engine connection pool."""
        if self._engine is not None:
            await self._engine.dispose()
            self._engine = None
            self._session_factory = None


class _StubSession:
    """No-op session stub for development without a database."""

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        return None

    async def commit(self) -> None:
        pass

    async def rollback(self) -> None:
        pass

    async def close(self) -> None:
        pass


_session_factories: dict[str, _AsyncSessionFactory] = {}


async def get_db_session(
    settings: Settings = Depends(get_settings),
) -> AsyncGenerator[Any, None]:
    """FastAPI dependency: yield an async database session.

    Creates a session from the connection pool, commits on success,
    rolls back on exception.

    Yields:
        Async database session.
    """
    dsn = str(settings.database.postgres_dsn)
    if dsn not in _session_factories:
        _session_factories[dsn] = _AsyncSessionFactory(dsn)

    factory = _session_factories[dsn]
    async for session in factory.create_session():
        yield session


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------

# In-memory API key store (production: use DB / secrets manager)
_VALID_API_KEYS: dict[str, dict[str, Any]] = {
    # SHA-256 hash of key → user metadata
}


def _hash_key(key: str) -> str:
    """SHA-256 hash of an API key for safe comparison."""
    return hashlib.sha256(key.encode()).hexdigest()


def register_api_key(
    api_key: str,
    user_id: str = "system",
    roles: list[str] | None = None,
) -> None:
    """Register an API key for authentication (development helper).

    Args:
        api_key: Raw API key string.
        user_id: Associated user identifier.
        roles: List of role names.
    """
    key_hash = _hash_key(api_key)
    _VALID_API_KEYS[key_hash] = {
        "user_id": user_id,
        "roles": roles or ["reader"],
        "created_at": time.time(),
    }
    logger.info("api_key_registered", user_id=user_id)


async def verify_api_key(
    request: Request,
    x_api_key: str | None = Header(None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """FastAPI dependency: verify an API key from the request header.

    Checks the ``X-API-Key`` header against registered keys using
    constant-time comparison to prevent timing attacks.

    Args:
        request: Current request.
        x_api_key: API key header value.
        settings: Application settings.

    Returns:
        User metadata dict with ``user_id`` and ``roles``.

    Raises:
        HTTPException: 401 if key is missing or invalid.
    """
    if x_api_key is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    # Check against the configured master key first
    master_key = settings.security.secret_key
    if master_key and master_key != "change-me-in-production":
        if hmac.compare_digest(x_api_key, master_key):
            return {"user_id": "admin", "roles": ["admin"], "auth_method": "master_key"}

    # Check registered keys
    key_hash = _hash_key(x_api_key)
    user_meta = _VALID_API_KEYS.get(key_hash)
    if user_meta is not None:
        return {**user_meta, "auth_method": "api_key"}

    logger.warning(
        "invalid_api_key",
        client_ip=request.client.host if request.client else "unknown",
        path=str(request.url.path),
    )
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid API key.",
        headers={"WWW-Authenticate": "ApiKey"},
    )


async def get_current_user(
    request: Request,
    x_api_key: str | None = Header(None, alias="X-API-Key"),
    authorization: str | None = Header(None),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """FastAPI dependency: authenticate via API key or JWT bearer token.

    Tries API key first, then falls back to JWT if ``Authorization:
    Bearer <token>`` is provided. In development mode with no keys
    configured, returns an anonymous user.

    Args:
        request: Current request.
        x_api_key: Optional API key header.
        authorization: Optional Authorization header.
        settings: Application settings.

    Returns:
        Authenticated user dict with ``user_id``, ``roles``, ``auth_method``.

    Raises:
        HTTPException: 401 on authentication failure.
    """
    # Try API key
    if x_api_key:
        try:
            return await verify_api_key(request, x_api_key, settings)
        except HTTPException:
            pass  # Fall through to JWT

    # Try JWT bearer token
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
        return await _verify_jwt(token, settings)

    # Development mode: allow anonymous access
    if settings.debug or settings.environment.value == "development":
        return {
            "user_id": "anonymous",
            "roles": ["reader"],
            "auth_method": "anonymous",
        }

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Provide X-API-Key or Bearer token.",
        headers={"WWW-Authenticate": 'Bearer realm="swachhzero"'},
    )


async def _verify_jwt(token: str, settings: Settings) -> dict[str, Any]:
    """Verify a JWT bearer token.

    Uses PyJWT if available; otherwise rejects all tokens.

    Args:
        token: Raw JWT string.
        settings: Application settings for secret/algorithm.

    Returns:
        Decoded user claims.

    Raises:
        HTTPException: 401 on verification failure.
    """
    try:
        import jwt

        payload = jwt.decode(
            token,
            settings.security.secret_key,
            algorithms=[settings.security.jwt_algorithm],
            options={"verify_exp": True},
        )
        return {
            "user_id": payload.get("sub", "unknown"),
            "roles": payload.get("roles", ["reader"]),
            "auth_method": "jwt",
        }
    except ImportError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="JWT verification not available (PyJWT not installed).",
        )
    except Exception as exc:
        logger.warning("jwt_verification_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired token: {exc}",
        )


# ---------------------------------------------------------------------------
# Rate limiter dependency
# ---------------------------------------------------------------------------

@dataclass
class _DepTokenBucket:
    """Per-key token bucket for dependency-level rate limiting."""

    tokens: float
    max_tokens: float
    refill_rate: float
    last_refill: float = field(default_factory=time.monotonic)

    def consume(self) -> bool:
        now = time.monotonic()
        self.tokens = min(self.max_tokens, self.tokens + (now - self.last_refill) * self.refill_rate)
        self.last_refill = now
        if self.tokens >= 1.0:
            self.tokens -= 1.0
            return True
        return False


class RateLimiter:
    """In-memory token-bucket rate limiter for use as a FastAPI dependency.

    Parameters
    ----------
    requests_per_minute:
        Sustained request rate per key.
    burst:
        Maximum burst size.
    """

    def __init__(self, requests_per_minute: int = 60, burst: int | None = None) -> None:
        self._rate = requests_per_minute / 60.0
        self._burst = float(burst or requests_per_minute)
        self._buckets: dict[str, _DepTokenBucket] = defaultdict(
            lambda: _DepTokenBucket(
                tokens=self._burst,
                max_tokens=self._burst,
                refill_rate=self._rate,
            )
        )

    def check(self, key: str) -> bool:
        """Return ``True`` if the request is allowed for *key*."""
        return self._buckets[key].consume()


_rate_limiter: RateLimiter | None = None


async def get_rate_limiter(
    settings: Settings = Depends(get_settings),
) -> RateLimiter:
    """FastAPI dependency: get the global rate limiter instance.

    Returns:
        Shared :class:`RateLimiter` instance.
    """
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = RateLimiter(
            requests_per_minute=settings.api.rate_limit_per_minute,
        )
    return _rate_limiter


# ---------------------------------------------------------------------------
# Pagination
# ---------------------------------------------------------------------------

class PaginationParams(BaseModel):
    """Common pagination parameters for list endpoints.

    Used as a FastAPI dependency via ``Depends(PaginationParams)``.

    Attributes:
        page: Page number (1-based).
        size: Items per page.
    """

    page: int = Field(default=1, ge=1, le=10000, description="Page number (1-based)")
    size: int = Field(default=20, ge=1, le=100, description="Items per page")

    @property
    def offset(self) -> int:
        """Calculate SQL OFFSET from page and size."""
        return (self.page - 1) * self.size

    @property
    def limit(self) -> int:
        """Alias for size, for SQL LIMIT clauses."""
        return self.size


def pagination_params(
    page: int = Query(1, ge=1, le=10000, description="Page number (1-based)"),
    size: int = Query(20, ge=1, le=100, description="Items per page"),
) -> PaginationParams:
    """FastAPI dependency function for pagination parameters.

    Args:
        page: Page number.
        size: Items per page.

    Returns:
        :class:`PaginationParams` instance.
    """
    return PaginationParams(page=page, size=size)
