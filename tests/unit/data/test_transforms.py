"""Tests for the data transformation pipeline.

Validates DropNullsTransform, ClipOutliersTransform, TransformPipeline,
TransformResult, and UnitConversionTransform behaviour.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

from swachhzero.core.exceptions import DataValidationError
from swachhzero.core.types import DataModality, DataRecord, DataTier
from swachhzero.data.processing.transforms import (
    ClipOutliersTransform,
    DropNullsTransform,
    TransformPipeline,
    TransformResult,
    UnitConversionTransform,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_record(**kwargs: Any) -> DataRecord:
    """Create a minimal DataRecord for testing."""
    from uuid import uuid4

    defaults = {
        "source_id": uuid4(),
        "modality": DataModality.SENSOR,
        "tier": DataTier.BRONZE,
    }
    defaults.update(kwargs)
    return DataRecord(**defaults)


def _run(coro):
    """Run an async coroutine synchronously."""
    return asyncio.get_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# DropNullsTransform
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDropNullsTransform:
    """Tests for DropNullsTransform."""

    def test_removes_nan_from_1d_array(self) -> None:
        """NaN values in a 1-D numpy array are removed."""
        data = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
        transform = DropNullsTransform()
        result = _run(transform.apply(_make_record(), data))
        assert result.shape == (3,)
        np.testing.assert_array_equal(result, [1.0, 3.0, 5.0])

    def test_removes_nan_rows_from_2d_array(self) -> None:
        """Rows containing any NaN in a 2-D array are dropped."""
        data = np.array([[1.0, 2.0], [np.nan, 4.0], [5.0, 6.0]])
        transform = DropNullsTransform()
        result = _run(transform.apply(_make_record(), data))
        assert result.shape == (2, 2)
        np.testing.assert_array_equal(result, [[1.0, 2.0], [5.0, 6.0]])

    def test_drops_none_from_list_of_dicts(self) -> None:
        """Rows with None values in list-of-dicts format are dropped."""
        data = [
            {"a": 1, "b": 2},
            {"a": None, "b": 3},
            {"a": 4, "b": 5},
        ]
        transform = DropNullsTransform()
        result = _run(transform.apply(_make_record(), data))
        assert len(result) == 2
        assert result[0]["a"] == 1
        assert result[1]["a"] == 4

    def test_dict_of_arrays_filters_columns(self) -> None:
        """NaN values are removed from specified columns in dict-of-arrays."""
        data = {
            "temp": np.array([1.0, np.nan, 3.0]),
            "humidity": np.array([10.0, 20.0, 30.0]),
        }
        transform = DropNullsTransform(columns=["temp"])
        result = _run(transform.apply(_make_record(), data))
        assert len(result["temp"]) == 2
        assert len(result["humidity"]) == 3  # untouched

    def test_unsupported_type_raises(self) -> None:
        """Passing unsupported data type raises DataValidationError."""
        transform = DropNullsTransform()
        with pytest.raises(DataValidationError):
            _run(transform.apply(_make_record(), "not_array"))

    def test_name_property(self) -> None:
        """Transform has the correct name."""
        assert DropNullsTransform().name == "drop_nulls"


# ---------------------------------------------------------------------------
# ClipOutliersTransform
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestClipOutliersTransform:
    """Tests for ClipOutliersTransform."""

    def test_clips_to_specified_sigma(self) -> None:
        """Values beyond ±sigma*std from mean are clipped."""
        rng = np.random.default_rng(42)
        data = rng.normal(loc=50.0, scale=10.0, size=1000)
        data[0] = 200.0  # extreme outlier
        data[1] = -100.0  # extreme outlier

        transform = ClipOutliersTransform(sigma=2.0)
        result = _run(transform.apply(_make_record(), data))

        mean = np.nanmean(data)
        std = np.nanstd(data)
        lo, hi = mean - 2.0 * std, mean + 2.0 * std
        assert result.min() >= lo - 1e-6
        assert result.max() <= hi + 1e-6

    def test_sigma_must_be_positive(self) -> None:
        """Negative or zero sigma raises ValueError."""
        with pytest.raises(ValueError, match="sigma must be positive"):
            ClipOutliersTransform(sigma=0.0)
        with pytest.raises(ValueError, match="sigma must be positive"):
            ClipOutliersTransform(sigma=-1.0)

    def test_no_clipping_for_well_behaved_data(self) -> None:
        """Data within bounds is not altered when sigma is large."""
        data = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
        transform = ClipOutliersTransform(sigma=10.0)
        result = _run(transform.apply(_make_record(), data))
        np.testing.assert_array_almost_equal(result, data)

    def test_name_property(self) -> None:
        assert ClipOutliersTransform(sigma=3.0).name == "clip_outliers"


# ---------------------------------------------------------------------------
# TransformResult
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTransformResult:
    """Tests for TransformResult model."""

    def test_records_metrics(self) -> None:
        """TransformResult correctly stores metrics."""
        result = TransformResult(
            success=True,
            transform_name="test",
            records_in=100,
            records_out=95,
            duration_seconds=0.5,
            metrics={"dropped": 5},
        )
        assert result.success is True
        assert result.records_in == 100
        assert result.records_out == 95
        assert result.metrics["dropped"] == 5

    def test_defaults(self) -> None:
        """Default values are sensible."""
        result = TransformResult()
        assert result.success is True
        assert result.records_in == 0
        assert result.errors == []


# ---------------------------------------------------------------------------
# TransformPipeline
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTransformPipeline:
    """Tests for TransformPipeline chaining."""

    def test_chains_transforms_correctly(self) -> None:
        """Pipeline applies transforms in sequence."""
        data = np.array([1.0, np.nan, 200.0, 3.0, 4.0])
        record = _make_record()

        pipeline = TransformPipeline("test_pipe")
        pipeline.add(DropNullsTransform())
        pipeline.add(ClipOutliersTransform(sigma=1.5))

        result, transformed = _run(pipeline.execute(record, data))
        assert result.success is True
        assert result.transform_name == "test_pipe"
        # NaN removed first, then outlier clipped
        assert not np.isnan(transformed).any()
        assert len(pipeline.step_results) == 2

    def test_aggregate_metrics(self) -> None:
        """Pipeline result contains aggregate step counts."""
        data = np.array([1.0, 2.0, 3.0])
        pipeline = TransformPipeline("metrics_test")
        pipeline.add(ClipOutliersTransform(sigma=3.0))

        result, _ = _run(pipeline.execute(_make_record(), data))
        assert result.metrics["steps_total"] == 1
        assert result.metrics["steps_succeeded"] == 1

    def test_fluent_add(self) -> None:
        """add() returns the pipeline for fluent chaining."""
        pipeline = TransformPipeline("fluent")
        ret = pipeline.add(DropNullsTransform())
        assert ret is pipeline


# ---------------------------------------------------------------------------
# UnitConversionTransform
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestUnitConversionTransform:
    """Tests for UnitConversionTransform."""

    def test_celsius_to_kelvin(self) -> None:
        """Celsius → Kelvin conversion is correct."""
        data = np.array([0.0, 100.0, -40.0])
        transform = UnitConversionTransform(from_unit="celsius", to_unit="kelvin")
        result = _run(transform.apply(_make_record(), data))
        np.testing.assert_array_almost_equal(result, [273.15, 373.15, 233.15])

    def test_kelvin_to_celsius(self) -> None:
        """Kelvin → Celsius conversion roundtrips correctly."""
        data = np.array([273.15, 373.15])
        transform = UnitConversionTransform(from_unit="kelvin", to_unit="celsius")
        result = _run(transform.apply(_make_record(), data))
        np.testing.assert_array_almost_equal(result, [0.0, 100.0])

    def test_ms_to_kmh(self) -> None:
        """m/s → km/h conversion is correct."""
        data = np.array([1.0, 10.0])
        transform = UnitConversionTransform(from_unit="m/s", to_unit="km/h")
        result = _run(transform.apply(_make_record(), data))
        np.testing.assert_array_almost_equal(result, [3.6, 36.0])

    def test_custom_scale_offset(self) -> None:
        """Custom scale and offset are applied correctly."""
        data = np.array([1.0, 2.0, 3.0])
        transform = UnitConversionTransform(
            from_unit="x", to_unit="y", scale=2.0, offset=10.0
        )
        result = _run(transform.apply(_make_record(), data))
        np.testing.assert_array_almost_equal(result, [12.0, 14.0, 16.0])

    def test_unknown_conversion_raises(self) -> None:
        """Unknown unit pair without explicit scale/offset raises ValueError."""
        with pytest.raises(ValueError, match="No known conversion"):
            UnitConversionTransform(from_unit="foo", to_unit="bar")

    def test_name_contains_units(self) -> None:
        """Name property includes the unit conversion pair."""
        t = UnitConversionTransform(from_unit="celsius", to_unit="kelvin")
        assert "celsius" in t.name
        assert "kelvin" in t.name
