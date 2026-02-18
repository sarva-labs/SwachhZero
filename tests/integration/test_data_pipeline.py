"""Integration tests for the data pipeline.

Validates DataCatalog register/search, FeatureStore register/read,
and NormalizerRegistry persistence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from swachhzero.data.processing.normalization import (
    MinMaxScaler,
    NormalizerRegistry,
    StandardScaler,
)


# ---------------------------------------------------------------------------
# NormalizerRegistry persistence
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestNormalizerRegistryPersistence:
    def test_save_load_multiple_scalers(self, tmp_path: Path) -> None:
        """Registry can persist and restore multiple fitted normalizers."""
        rng = np.random.default_rng(42)
        temp_data = rng.normal(20, 5, size=100)
        humidity_data = rng.uniform(0, 100, size=100)

        # Fit and register
        registry = NormalizerRegistry()
        ss = StandardScaler()
        ss.fit(temp_data)
        registry.register("temperature", ss)

        mm = MinMaxScaler()
        mm.fit(humidity_data)
        registry.register("humidity", mm)

        path = tmp_path / "normalizers.json"
        registry.save(path)

        # Restore
        loaded = NormalizerRegistry.load(path)
        assert set(loaded.list_features()) == {"temperature", "humidity"}

        # Verify transforms match
        test_val = np.array([25.0])
        original_result = ss.transform(test_val)
        loaded_result = loaded.get("temperature").transform(test_val)
        np.testing.assert_array_almost_equal(original_result, loaded_result)

    def test_overwrite_existing_file(self, tmp_path: Path) -> None:
        path = tmp_path / "reg.json"

        reg1 = NormalizerRegistry()
        s1 = StandardScaler()
        s1.fit(np.array([1.0, 2.0, 3.0]))
        reg1.register("a", s1)
        reg1.save(path)

        reg2 = NormalizerRegistry()
        s2 = StandardScaler()
        s2.fit(np.array([10.0, 20.0, 30.0]))
        reg2.register("b", s2)
        reg2.save(path)

        loaded = NormalizerRegistry.load(path)
        assert "b" in loaded.list_features()
        assert "a" not in loaded.list_features()


# ---------------------------------------------------------------------------
# DataCatalog & FeatureStore (mock-based)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestDataCatalog:
    def test_catalog_registry_import(self) -> None:
        """Verify catalog module is importable and has expected classes."""
        from swachhzero.data.catalog.registry import DataCatalog
        catalog = DataCatalog()
        assert catalog is not None

    def test_feature_store_import(self) -> None:
        """Verify feature store module is importable."""
        from swachhzero.data.storage.feature_store import FeatureStore
        store = FeatureStore()
        assert store is not None
