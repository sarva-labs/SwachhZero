"""Tests for feature normalization scalers and NormalizerRegistry.

Validates StandardScaler, MinMaxScaler, RobustScaler, inverse_transform,
and NormalizerRegistry save/load roundtrip.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from swachhzero.core.exceptions import DataValidationError
from swachhzero.data.processing.normalization import (
    MinMaxScaler,
    NormalizerRegistry,
    RobustScaler,
    StandardScaler,
)


# ---------------------------------------------------------------------------
# StandardScaler
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestStandardScaler:
    def test_zero_mean_unit_variance(self) -> None:
        rng = np.random.default_rng(42)
        data = rng.normal(loc=50, scale=10, size=(200, 3))
        scaler = StandardScaler()
        transformed = scaler.fit_transform(data)
        means = np.mean(transformed, axis=0)
        stds = np.std(transformed, axis=0)
        np.testing.assert_array_almost_equal(means, 0.0, decimal=1)
        np.testing.assert_array_almost_equal(stds, 1.0, decimal=1)

    def test_transform_before_fit_raises(self) -> None:
        scaler = StandardScaler()
        with pytest.raises(DataValidationError, match="not been fitted"):
            scaler.transform(np.array([1.0, 2.0]))

    def test_inverse_recovers_original(self) -> None:
        data = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
        scaler = StandardScaler()
        transformed = scaler.fit_transform(data)
        recovered = scaler.inverse_transform(transformed)
        np.testing.assert_array_almost_equal(recovered, data, decimal=10)

    def test_name(self) -> None:
        assert StandardScaler().name == "standard_scaler"


# ---------------------------------------------------------------------------
# MinMaxScaler
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMinMaxScaler:
    def test_scales_to_0_1(self) -> None:
        data = np.array([[0.0], [50.0], [100.0]])
        scaler = MinMaxScaler()
        transformed = scaler.fit_transform(data)
        assert transformed.min() == pytest.approx(0.0)
        assert transformed.max() == pytest.approx(1.0)

    def test_inverse_recovers_original(self) -> None:
        data = np.array([[5.0, 10.0], [15.0, 20.0]])
        scaler = MinMaxScaler()
        transformed = scaler.fit_transform(data)
        recovered = scaler.inverse_transform(transformed)
        np.testing.assert_array_almost_equal(recovered, data, decimal=10)

    def test_name(self) -> None:
        assert MinMaxScaler().name == "min_max_scaler"


# ---------------------------------------------------------------------------
# RobustScaler
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRobustScaler:
    def test_uses_median_iqr(self) -> None:
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0])  # outlier at 100
        scaler = RobustScaler()
        transformed = scaler.fit_transform(data)
        # Median of [1,2,3,4,5,100] = 3.5; IQR = Q75-Q25
        # After robust scaling, median should be near 0
        median_transformed = np.median(transformed)
        assert abs(median_transformed) < 0.1

    def test_inverse_recovers_original(self) -> None:
        data = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
        scaler = RobustScaler()
        transformed = scaler.fit_transform(data)
        recovered = scaler.inverse_transform(transformed)
        np.testing.assert_array_almost_equal(recovered, data, decimal=10)

    def test_name(self) -> None:
        assert RobustScaler().name == "robust_scaler"


# ---------------------------------------------------------------------------
# NormalizerRegistry save/load roundtrip
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestNormalizerRegistry:
    def test_register_and_get(self) -> None:
        registry = NormalizerRegistry()
        scaler = StandardScaler()
        scaler.fit(np.array([1.0, 2.0, 3.0]))
        registry.register("temperature", scaler)
        retrieved = registry.get("temperature")
        assert retrieved.name == "standard_scaler"

    def test_get_unknown_raises(self) -> None:
        registry = NormalizerRegistry()
        with pytest.raises(DataValidationError, match="No normalizer"):
            registry.get("missing")

    def test_save_load_roundtrip(self, tmp_path: Path) -> None:
        # Fit scalers
        data = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
        ss = StandardScaler()
        ss.fit(data)
        mm = MinMaxScaler()
        mm.fit(data)

        # Register and save
        registry = NormalizerRegistry()
        registry.register("temp", ss)
        registry.register("pressure", mm)

        filepath = tmp_path / "normalizers.json"
        registry.save(filepath)

        # Load and verify
        loaded = NormalizerRegistry.load(filepath)
        assert set(loaded.list_features()) == {"temp", "pressure"}

        # Verify transform produces same results
        original = ss.transform(np.array([25.0]))
        restored = loaded.get("temp").transform(np.array([25.0]))
        np.testing.assert_array_almost_equal(original, restored)

    def test_list_features(self) -> None:
        registry = NormalizerRegistry()
        ss = StandardScaler()
        ss.fit(np.array([1.0, 2.0]))
        registry.register("a", ss)
        registry.register("b", ss)
        assert sorted(registry.list_features()) == ["a", "b"]
