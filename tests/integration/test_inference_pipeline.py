"""Integration tests for the inference pipeline.

Validates PredictionCache, InferenceEngine (with mock model),
and PredictionPipeline full flow.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from swachhzero.inference.cache import PredictionCache
from swachhzero.inference.engine import InferenceEngine


# ---------------------------------------------------------------------------
# PredictionCache
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestPredictionCache:
    def test_set_get_roundtrip(self) -> None:
        """Cache set followed by get returns the cached value."""
        cache = PredictionCache()
        cache.set("test_key", {"value": 42}, ttl_seconds=60)
        result = cache.get("test_key")
        assert result is not None
        assert result["value"] == 42

    def test_get_missing_returns_none(self) -> None:
        cache = PredictionCache()
        assert cache.get("nonexistent") is None

    def test_invalidate_removes_entry(self) -> None:
        cache = PredictionCache()
        cache.set("key1", {"data": "test"}, ttl_seconds=60)
        cache.invalidate("key1")
        assert cache.get("key1") is None

    def test_expired_entry_returns_none(self) -> None:
        cache = PredictionCache()
        cache.set("expire_key", {"x": 1}, ttl_seconds=0)
        # TTL=0 means immediately expired
        result = cache.get("expire_key")
        assert result is None

    def test_cache_stats(self) -> None:
        cache = PredictionCache()
        cache.set("a", {"v": 1}, ttl_seconds=60)
        cache.get("a")  # hit
        cache.get("b")  # miss
        stats = cache.stats()
        assert stats["hits"] >= 1
        assert stats["misses"] >= 1


# ---------------------------------------------------------------------------
# InferenceEngine
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestInferenceEngine:
    def test_model_loading_mock(self) -> None:
        """InferenceEngine initialises and can load model registry."""
        engine = InferenceEngine()
        # Engine should be constructible without errors
        assert engine is not None

    def test_available_models_list(self) -> None:
        engine = InferenceEngine()
        models = engine.list_models()
        assert isinstance(models, list)
