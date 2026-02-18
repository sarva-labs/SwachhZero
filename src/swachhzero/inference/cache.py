"""Prediction caching layer.

Provides an in-memory LRU cache with TTL for prediction results,
avoiding recomputation of identical inference requests. Tracks
hit/miss metrics and supports pattern-based invalidation.

Classes
-------
* :class:`PredictionCache` — LRU + TTL prediction cache
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from swachhzero.core.logging import get_logger
from swachhzero.core.types import Prediction
from swachhzero.monitoring.metrics import get_metrics_collector

__all__ = ["PredictionCache"]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Cache entry
# ---------------------------------------------------------------------------

@dataclass
class _CacheEntry:
    """A single cached prediction with expiry tracking."""

    key: str
    prediction: Prediction
    created_at: float = field(default_factory=time.monotonic)
    expires_at: float = 0.0
    access_count: int = 0
    last_accessed: float = field(default_factory=time.monotonic)

    @property
    def is_expired(self) -> bool:
        """Check whether this entry has passed its TTL."""
        return time.monotonic() > self.expires_at

    def touch(self) -> None:
        """Mark the entry as recently accessed."""
        self.access_count += 1
        self.last_accessed = time.monotonic()


# ---------------------------------------------------------------------------
# Prediction cache
# ---------------------------------------------------------------------------

class PredictionCache:
    """In-memory LRU prediction cache with TTL.

    Caches :class:`~swachhzero.core.types.Prediction` objects keyed
    by a deterministic hash of the model name, inputs, and prediction
    type. Entries expire after a configurable TTL. The cache is
    bounded by ``max_size`` and evicts least-recently-used entries.

    Parameters
    ----------
    max_size:
        Maximum number of cached predictions.
    default_ttl:
        Default time-to-live in seconds.
    """

    def __init__(
        self,
        max_size: int = 1000,
        default_ttl: int = 3600,
    ) -> None:
        self.max_size = max_size
        self.default_ttl = default_ttl

        self._cache: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self._metrics = get_metrics_collector()

        # Stats
        self._total_hits = 0
        self._total_misses = 0
        self._total_evictions = 0

        logger.info(
            "prediction_cache_initialized",
            max_size=max_size,
            default_ttl=default_ttl,
        )

    # -- Key generation -----------------------------------------------------

    @staticmethod
    def generate_key(
        model_name: str,
        inputs: dict[str, Any],
        prediction_type: str = "",
        extra: dict[str, Any] | None = None,
    ) -> str:
        """Generate a deterministic cache key from input parameters.

        Uses SHA-256 of the JSON-serialized inputs for collision resistance.

        Args:
            model_name: Model name.
            inputs: Model input data.
            prediction_type: Prediction type string.
            extra: Additional key components.

        Returns:
            Hex digest cache key.
        """
        key_data = {
            "model": model_name,
            "type": prediction_type,
            "inputs": _make_hashable(inputs),
        }
        if extra:
            key_data["extra"] = _make_hashable(extra)

        serialized = json.dumps(key_data, sort_keys=True, default=str)
        return hashlib.sha256(serialized.encode()).hexdigest()[:32]

    # -- Core operations ----------------------------------------------------

    async def get(self, key: str) -> Prediction | None:
        """Retrieve a cached prediction by key.

        Returns ``None`` on miss or expired entry. Moves the entry to
        the end of the LRU on hit.

        Args:
            key: Cache key (from :meth:`generate_key`).

        Returns:
            Cached :class:`Prediction` or ``None``.
        """
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                self._total_misses += 1
                self._metrics.record_cache_access(hit=False)
                return None

            if entry.is_expired:
                del self._cache[key]
                self._total_misses += 1
                self._metrics.record_cache_access(hit=False)
                logger.debug("cache_entry_expired", key=key[:8])
                return None

            # LRU: move to end
            self._cache.move_to_end(key)
            entry.touch()
            self._total_hits += 1
            self._metrics.record_cache_access(hit=True)
            logger.debug(
                "cache_hit",
                key=key[:8],
                access_count=entry.access_count,
            )
            return entry.prediction

    async def set(
        self,
        key: str,
        prediction: Prediction,
        ttl: int | None = None,
    ) -> None:
        """Cache a prediction result.

        If the cache is full, evicts the least recently used entry.

        Args:
            key: Cache key.
            prediction: Prediction to cache.
            ttl: Optional TTL override in seconds.
        """
        actual_ttl = ttl if ttl is not None else self.default_ttl

        with self._lock:
            # Update existing entry
            if key in self._cache:
                entry = self._cache[key]
                entry.prediction = prediction
                entry.expires_at = time.monotonic() + actual_ttl
                entry.touch()
                self._cache.move_to_end(key)
                logger.debug("cache_entry_updated", key=key[:8])
                return

            # Evict if at capacity
            while len(self._cache) >= self.max_size:
                evicted_key, evicted_entry = self._cache.popitem(last=False)
                self._total_evictions += 1
                logger.debug(
                    "cache_entry_evicted",
                    key=evicted_key[:8],
                    accesses=evicted_entry.access_count,
                )

            # Insert new entry
            entry = _CacheEntry(
                key=key,
                prediction=prediction,
                expires_at=time.monotonic() + actual_ttl,
            )
            self._cache[key] = entry
            logger.debug("cache_entry_stored", key=key[:8], ttl=actual_ttl)

    async def invalidate(self, pattern: str) -> int:
        """Invalidate cache entries matching a pattern.

        Performs prefix matching on cache keys.

        Args:
            pattern: Key prefix pattern to match.

        Returns:
            Number of entries invalidated.
        """
        with self._lock:
            keys_to_remove = [
                k for k in self._cache
                if k.startswith(pattern) or pattern in k
            ]
            for key in keys_to_remove:
                del self._cache[key]

        if keys_to_remove:
            logger.info(
                "cache_invalidated",
                pattern=pattern,
                count=len(keys_to_remove),
            )
        return len(keys_to_remove)

    async def invalidate_model(self, model_name: str) -> int:
        """Invalidate all cached predictions for a specific model.

        Args:
            model_name: Model name to invalidate.

        Returns:
            Number of entries invalidated.
        """
        # Since keys are hashes, we need to check entries
        with self._lock:
            keys_to_remove: list[str] = []
            for key, entry in self._cache.items():
                if entry.prediction.model_id == model_name:
                    keys_to_remove.append(key)
            for key in keys_to_remove:
                del self._cache[key]

        if keys_to_remove:
            logger.info(
                "cache_model_invalidated",
                model=model_name,
                count=len(keys_to_remove),
            )
        return len(keys_to_remove)

    async def clear(self) -> int:
        """Remove all entries from the cache.

        Returns:
            Number of entries cleared.
        """
        with self._lock:
            count = len(self._cache)
            self._cache.clear()
        logger.info("cache_cleared", count=count)
        return count

    # -- Cleanup ------------------------------------------------------------

    async def cleanup_expired(self) -> int:
        """Remove all expired entries from the cache.

        Returns:
            Number of entries removed.
        """
        with self._lock:
            expired = [k for k, e in self._cache.items() if e.is_expired]
            for key in expired:
                del self._cache[key]

        if expired:
            logger.debug("cache_expired_cleanup", removed=len(expired))
        return len(expired)

    # -- Stats --------------------------------------------------------------

    @property
    def size(self) -> int:
        """Current number of cached entries."""
        return len(self._cache)

    @property
    def hit_rate(self) -> float:
        """Cache hit rate (0.0 – 1.0)."""
        total = self._total_hits + self._total_misses
        return self._total_hits / total if total > 0 else 0.0

    def get_stats(self) -> dict[str, Any]:
        """Return comprehensive cache statistics.

        Returns:
            Dict with size, hit rate, hits, misses, evictions.
        """
        return {
            "size": self.size,
            "max_size": self.max_size,
            "default_ttl": self.default_ttl,
            "total_hits": self._total_hits,
            "total_misses": self._total_misses,
            "total_evictions": self._total_evictions,
            "hit_rate": round(self.hit_rate, 4),
            "utilization": round(self.size / max(self.max_size, 1), 4),
        }

    def __repr__(self) -> str:
        return (
            f"PredictionCache(size={self.size}/{self.max_size}, "
            f"hit_rate={self.hit_rate:.2%})"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_hashable(obj: Any) -> Any:
    """Convert an object to a JSON-serializable form for hashing.

    Handles nested dicts, lists, and non-serializable types by
    falling back to ``str()``.
    """
    if isinstance(obj, dict):
        return {k: _make_hashable(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [_make_hashable(item) for item in obj]
    if isinstance(obj, (str, int, float, bool, type(None))):
        return obj
    # Fallback for non-serializable types
    return str(obj)
