"""Tests for data quality validation rules and DataValidator.

Validates CompletenessRule, RangeRule, TemporalConsistencyRule,
SpatialBoundsRule, DuplicateDetectionRule, and DataValidator scoring.
"""

from __future__ import annotations

import asyncio

import numpy as np
import pytest

from swachhzero.core.exceptions import DataValidationError
from swachhzero.core.types import BoundingBox
from swachhzero.data.processing.validation import (
    CompletenessRule,
    DataValidator,
    DuplicateDetectionRule,
    RangeRule,
    SpatialBoundsRule,
    TemporalConsistencyRule,
    ValidationResult,
)


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro)


# ---------------------------------------------------------------------------
# CompletenessRule
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCompletenessRule:
    def test_detects_missing_required_field(self) -> None:
        rule = CompletenessRule(required_fields=["temperature", "humidity"])
        data = {"temperature": np.array([1.0, 2.0])}
        result = _run(rule.validate(data))
        assert result.passed is False
        assert any("humidity" in i for i in result.issues)

    def test_detects_low_completeness(self) -> None:
        rule = CompletenessRule(min_non_null_fraction=0.9)
        data = {"temp": np.array([1.0, np.nan, np.nan, 4.0, 5.0])}
        result = _run(rule.validate(data))
        assert result.passed is False
        assert result.score < 0.9

    def test_passes_complete_data(self) -> None:
        rule = CompletenessRule(required_fields=["temp"], min_non_null_fraction=0.8)
        data = {"temp": np.array([1.0, 2.0, 3.0, 4.0, 5.0])}
        result = _run(rule.validate(data))
        assert result.passed is True
        assert result.score == 1.0

    def test_name(self) -> None:
        assert CompletenessRule().name == "completeness"


# ---------------------------------------------------------------------------
# RangeRule
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRangeRule:
    def test_catches_out_of_bounds(self) -> None:
        rule = RangeRule(field="temperature", min_val=-90.0, max_val=60.0)
        data = {"temperature": np.array([-100.0, 20.0, 70.0, 30.0])}
        result = _run(rule.validate(data))
        assert result.passed is False
        assert result.details["below_min"] == 1
        assert result.details["above_max"] == 1

    def test_passes_valid_range(self) -> None:
        rule = RangeRule(field="temperature", min_val=-90.0, max_val=60.0)
        data = {"temperature": np.array([0.0, 20.0, 40.0])}
        result = _run(rule.validate(data))
        assert result.passed is True
        assert result.score == 1.0

    def test_missing_field_returns_zero_score(self) -> None:
        rule = RangeRule(field="pressure", min_val=900, max_val=1100)
        data = {"temperature": np.array([20.0])}
        result = _run(rule.validate(data))
        assert result.passed is False
        assert result.score == 0.0

    def test_name_contains_field(self) -> None:
        rule = RangeRule(field="temp", min_val=0, max_val=100)
        assert "temp" in rule.name


# ---------------------------------------------------------------------------
# TemporalConsistencyRule
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTemporalConsistencyRule:
    def test_detects_gaps(self) -> None:
        # 1-hour intervals with one 5-hour gap
        ts = [0.0, 3600.0, 7200.0, 25200.0, 28800.0]  # gap at idx 2→3
        rule = TemporalConsistencyRule(max_gap_seconds=7200.0)
        data = {"timestamps": np.array(ts)}
        result = _run(rule.validate(data))
        assert result.passed is False
        assert any("gap" in i.lower() for i in result.issues)

    def test_detects_non_monotonic(self) -> None:
        ts = [0.0, 3600.0, 2000.0, 7200.0]  # out of order
        rule = TemporalConsistencyRule(require_monotonic=True, max_gap_seconds=100000)
        data = {"timestamps": np.array(ts)}
        result = _run(rule.validate(data))
        assert result.passed is False
        assert any("monotonic" in i.lower() for i in result.issues)

    def test_passes_consistent_series(self) -> None:
        ts = np.arange(0, 3600 * 10, 3600, dtype=np.float64)  # hourly, 10 pts
        rule = TemporalConsistencyRule(max_gap_seconds=7200.0)
        data = {"timestamps": ts}
        result = _run(rule.validate(data))
        assert result.passed is True
        assert result.score == 1.0

    def test_name(self) -> None:
        assert TemporalConsistencyRule().name == "temporal_consistency"


# ---------------------------------------------------------------------------
# SpatialBoundsRule
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSpatialBoundsRule:
    def test_validates_coordinates_within_global_bounds(self) -> None:
        rule = SpatialBoundsRule()
        data = {"longitude": np.array([0.0, 50.0]), "latitude": np.array([0.0, 45.0])}
        result = _run(rule.validate(data))
        assert result.passed is True

    def test_detects_out_of_bounds_coordinates(self) -> None:
        rule = SpatialBoundsRule()
        data = {
            "longitude": np.array([0.0, 200.0]),  # 200 is out
            "latitude": np.array([0.0, 45.0]),
        }
        result = _run(rule.validate(data))
        assert result.passed is False

    def test_custom_bbox(self) -> None:
        bbox = BoundingBox(min_lon=-10, min_lat=35, max_lon=5, max_lat=45)
        rule = SpatialBoundsRule(bbox=bbox)
        data = {
            "longitude": np.array([0.0, 20.0]),  # 20 outside bbox
            "latitude": np.array([40.0, 40.0]),
        }
        result = _run(rule.validate(data))
        assert result.passed is False

    def test_name(self) -> None:
        assert SpatialBoundsRule().name == "spatial_bounds"


# ---------------------------------------------------------------------------
# DuplicateDetectionRule
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDuplicateDetectionRule:
    def test_finds_duplicates_in_list_of_dicts(self) -> None:
        data = [
            {"id": 1, "val": "a"},
            {"id": 2, "val": "b"},
            {"id": 1, "val": "c"},  # duplicate by id
        ]
        rule = DuplicateDetectionRule(key_fields=["id"])
        result = _run(rule.validate(data))
        assert result.passed is False
        assert result.details["duplicates"] == 1

    def test_no_duplicates(self) -> None:
        data = [{"id": i} for i in range(10)]
        rule = DuplicateDetectionRule(key_fields=["id"])
        result = _run(rule.validate(data))
        assert result.passed is True
        assert result.score == 1.0

    def test_empty_key_fields_raises(self) -> None:
        with pytest.raises(ValueError, match="key_fields must not be empty"):
            DuplicateDetectionRule(key_fields=[])

    def test_name(self) -> None:
        assert DuplicateDetectionRule(key_fields=["id"]).name == "duplicate_detection"


# ---------------------------------------------------------------------------
# DataValidator
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDataValidator:
    def test_computes_quality_score_correctly(self) -> None:
        validator = DataValidator(pass_threshold=0.7)
        validator.add_rule(CompletenessRule(required_fields=["temp"]))
        validator.add_rule(RangeRule(field="temp", min_val=-50, max_val=50))

        data = {"temp": np.array([10.0, 20.0, 30.0])}
        result = _run(validator.run(data))
        assert result.passed is True
        assert result.score > 0.7

    def test_fails_below_threshold(self) -> None:
        validator = DataValidator(pass_threshold=0.95)
        validator.add_rule(CompletenessRule(required_fields=["temp", "missing_field"]))

        data = {"temp": np.array([10.0])}
        result = _run(validator.run(data))
        assert result.passed is False

    def test_no_rules_raises(self) -> None:
        validator = DataValidator()
        with pytest.raises(DataValidationError, match="No validation rules"):
            _run(validator.run({"temp": [1]}))

    def test_weighted_scoring(self) -> None:
        validator = DataValidator(
            pass_threshold=0.5,
            weights={"completeness": 2.0, "range(temp)": 1.0},
        )
        validator.add_rule(CompletenessRule(required_fields=["temp"]))
        validator.add_rule(RangeRule(field="temp", min_val=0, max_val=100))

        data = {"temp": np.array([50.0, 60.0])}
        result = _run(validator.run(data))
        assert result.passed is True
        assert result.rule_name == "aggregate"
