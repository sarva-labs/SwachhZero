"""Data quality validation framework.

Provides configurable validation rules for environmental data
with support for completeness, range, temporal consistency,
spatial bounds, and duplicate detection checks.  Each rule
produces a :class:`ValidationResult` with a quality score in
[0.0, 1.0] and descriptive issue messages.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from swachhzero.core.exceptions import DataValidationError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import BoundingBox

__all__ = [
    "ValidationRule",
    "ValidationResult",
    "DataValidator",
    "CompletenessRule",
    "RangeRule",
    "TemporalConsistencyRule",
    "SpatialBoundsRule",
    "DuplicateDetectionRule",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------

class ValidationResult(BaseModel):
    """Outcome of a single validation rule or an aggregate run.

    Attributes:
        passed: ``True`` when the quality score meets the pass threshold.
        score: Quality score from 0.0 (worst) to 1.0 (perfect).
        rule_name: Name of the rule that produced this result.
        issues: Human-readable descriptions of every detected problem.
        details: Arbitrary structured diagnostics.
    """

    passed: bool = True
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    rule_name: str = ""
    issues: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Abstract rule
# ---------------------------------------------------------------------------

class ValidationRule(ABC):
    """Abstract base class for a data-quality validation rule.

    Subclasses implement :meth:`validate` which inspects the provided
    data payload and returns a :class:`ValidationResult`.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier for this rule."""

    @abstractmethod
    async def validate(self, data: Any) -> ValidationResult:
        """Validate *data* and return a result.

        Args:
            data: The data payload to validate (array, dict, list, etc.).

        Returns:
            A :class:`ValidationResult` describing data quality.
        """


# ---------------------------------------------------------------------------
# Validator engine
# ---------------------------------------------------------------------------

class DataValidator:
    """Runs a collection of :class:`ValidationRule` instances and
    computes an overall quality score.

    The overall score is the *weighted mean* of individual rule scores
    (equal weights by default).  A configurable ``pass_threshold``
    determines whether the aggregate result passes.

    Example::

        validator = DataValidator(pass_threshold=0.8)
        validator.add_rule(CompletenessRule(required_fields=["temperature"]))
        validator.add_rule(RangeRule(field="temperature", min_val=-90.0, max_val=60.0))
        result = await validator.run(data)
    """

    def __init__(
        self,
        *,
        pass_threshold: float = 0.8,
        weights: dict[str, float] | None = None,
    ) -> None:
        if not 0.0 <= pass_threshold <= 1.0:
            raise ValueError("pass_threshold must be in [0.0, 1.0]")
        self._rules: list[ValidationRule] = []
        self._threshold = pass_threshold
        self._weights = weights or {}
        logger.info("data_validator_created", threshold=pass_threshold)

    def add_rule(self, rule: ValidationRule) -> DataValidator:
        """Register a validation rule.

        Returns:
            Self for fluent chaining.
        """
        self._rules.append(rule)
        return self

    @property
    def rules(self) -> list[ValidationRule]:
        return list(self._rules)

    async def run(self, data: Any) -> ValidationResult:
        """Execute every registered rule and aggregate results.

        Args:
            data: Data payload to validate.

        Returns:
            Aggregate :class:`ValidationResult`.

        Raises:
            DataValidationError: If no rules are registered.
        """
        if not self._rules:
            raise DataValidationError("No validation rules registered")

        rule_results: list[ValidationResult] = []
        all_issues: list[str] = []

        for rule in self._rules:
            try:
                result = await rule.validate(data)
            except Exception as exc:  # noqa: BLE001
                result = ValidationResult(
                    passed=False,
                    score=0.0,
                    rule_name=rule.name,
                    issues=[f"Rule raised an exception: {exc}"],
                )
                logger.warning(
                    "validation_rule_error",
                    rule=rule.name,
                    error=str(exc),
                )
            result.rule_name = rule.name
            rule_results.append(result)
            all_issues.extend(result.issues)

        # Weighted mean score
        total_weight = 0.0
        weighted_sum = 0.0
        for r in rule_results:
            w = self._weights.get(r.rule_name, 1.0)
            weighted_sum += r.score * w
            total_weight += w

        overall_score = weighted_sum / total_weight if total_weight > 0 else 0.0
        passed = overall_score >= self._threshold

        logger.info(
            "validation_completed",
            overall_score=round(overall_score, 4),
            passed=passed,
            rules_count=len(self._rules),
            issues_count=len(all_issues),
        )

        return ValidationResult(
            passed=passed,
            score=round(overall_score, 4),
            rule_name="aggregate",
            issues=all_issues,
            details={
                "rule_results": [r.model_dump() for r in rule_results],
                "pass_threshold": self._threshold,
            },
        )


# ---------------------------------------------------------------------------
# Concrete rules
# ---------------------------------------------------------------------------

class CompletenessRule(ValidationRule):
    """Check that required fields exist and that a minimum fraction of
    values are non-null.

    Works with dict-of-arrays, list-of-dicts, or numpy structured arrays.

    Args:
        required_fields: Field names that must be present.
        min_non_null_fraction: Minimum fraction of non-null values per
            field to consider it "complete" (default 0.9 = 90 %).
    """

    def __init__(
        self,
        *,
        required_fields: list[str] | None = None,
        min_non_null_fraction: float = 0.9,
    ) -> None:
        self._required = required_fields or []
        self._min_frac = min_non_null_fraction

    @property
    def name(self) -> str:
        return "completeness"

    async def validate(self, data: Any) -> ValidationResult:
        issues: list[str] = []
        field_scores: list[float] = []

        fields = _extract_fields(data)

        # Check required presence
        for req in self._required:
            if req not in fields:
                issues.append(f"Missing required field: '{req}'")
                field_scores.append(0.0)

        # Non-null fraction per field
        for fname, values in fields.items():
            arr = np.asarray(values)
            total = arr.size
            if total == 0:
                issues.append(f"Field '{fname}' is empty")
                field_scores.append(0.0)
                continue
            if arr.dtype.kind == "f":
                non_null = int(np.count_nonzero(~np.isnan(arr)))
            else:
                non_null = int(np.count_nonzero(arr != None))  # noqa: E711
            frac = non_null / total
            field_scores.append(frac)
            if frac < self._min_frac:
                issues.append(
                    f"Field '{fname}' completeness {frac:.1%} < "
                    f"required {self._min_frac:.1%}"
                )

        score = float(np.mean(field_scores)) if field_scores else 1.0
        return ValidationResult(
            passed=len(issues) == 0,
            score=round(score, 4),
            issues=issues,
        )


class RangeRule(ValidationRule):
    """Validate that numeric values fall within physically plausible bounds.

    Args:
        field: Column / key name to check.
        min_val: Lower bound (inclusive).
        max_val: Upper bound (inclusive).
    """

    def __init__(
        self,
        *,
        field: str,
        min_val: float = -float("inf"),
        max_val: float = float("inf"),
    ) -> None:
        self._field = field
        self._min = min_val
        self._max = max_val

    @property
    def name(self) -> str:
        return f"range({self._field})"

    async def validate(self, data: Any) -> ValidationResult:
        issues: list[str] = []
        fields = _extract_fields(data)

        if self._field not in fields:
            return ValidationResult(
                passed=False,
                score=0.0,
                issues=[f"Field '{self._field}' not found in data"],
            )

        arr = np.asarray(fields[self._field], dtype=np.float64)
        valid_mask = ~np.isnan(arr)
        valid_values = arr[valid_mask]

        if valid_values.size == 0:
            return ValidationResult(
                passed=False,
                score=0.0,
                issues=[f"No valid values in field '{self._field}'"],
            )

        below = int(np.sum(valid_values < self._min))
        above = int(np.sum(valid_values > self._max))
        in_range = valid_values.size - below - above
        score = in_range / valid_values.size

        if below > 0:
            issues.append(
                f"{below} values in '{self._field}' below minimum {self._min}"
            )
        if above > 0:
            issues.append(
                f"{above} values in '{self._field}' above maximum {self._max}"
            )

        return ValidationResult(
            passed=len(issues) == 0,
            score=round(score, 4),
            issues=issues,
            details={"below_min": below, "above_max": above, "total": int(valid_values.size)},
        )


class TemporalConsistencyRule(ValidationRule):
    """Check time-series monotonicity and gap detection.

    Args:
        timestamp_field: Key containing timestamps (epoch seconds or datetime).
        max_gap_seconds: Maximum allowed gap between consecutive timestamps.
        require_monotonic: If ``True``, timestamps must be strictly increasing.
    """

    def __init__(
        self,
        *,
        timestamp_field: str = "timestamps",
        max_gap_seconds: float = 7200.0,
        require_monotonic: bool = True,
    ) -> None:
        self._ts_field = timestamp_field
        self._max_gap = max_gap_seconds
        self._mono = require_monotonic

    @property
    def name(self) -> str:
        return "temporal_consistency"

    async def validate(self, data: Any) -> ValidationResult:
        issues: list[str] = []
        fields = _extract_fields(data)

        if self._ts_field not in fields:
            return ValidationResult(
                passed=False,
                score=0.0,
                issues=[f"Timestamp field '{self._ts_field}' not found"],
            )

        raw = fields[self._ts_field]
        # Convert datetime objects to epoch seconds
        if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], datetime):
            ts = np.array([dt.timestamp() for dt in raw], dtype=np.float64)
        else:
            ts = np.asarray(raw, dtype=np.float64)

        if ts.size < 2:
            return ValidationResult(passed=True, score=1.0, issues=[])

        diffs = np.diff(ts)

        penalty = 0.0

        # Monotonicity
        if self._mono:
            non_mono = int(np.sum(diffs <= 0))
            if non_mono > 0:
                issues.append(
                    f"{non_mono} non-monotonic timestamp transitions detected"
                )
                penalty += non_mono / len(diffs) * 0.5

        # Gap detection
        large_gaps = int(np.sum(diffs > self._max_gap))
        if large_gaps > 0:
            issues.append(
                f"{large_gaps} temporal gaps exceed {self._max_gap}s threshold"
            )
            penalty += large_gaps / len(diffs) * 0.5

        score = max(0.0, 1.0 - penalty)

        return ValidationResult(
            passed=len(issues) == 0,
            score=round(score, 4),
            issues=issues,
            details={
                "total_intervals": int(len(diffs)),
                "non_monotonic": int(np.sum(diffs <= 0)) if self._mono else 0,
                "large_gaps": large_gaps,
            },
        )


class SpatialBoundsRule(ValidationRule):
    """Validate geographic coordinates are within expected bounds.

    Args:
        lon_field: Key for longitude values.
        lat_field: Key for latitude values.
        bbox: Optional restricting bounding box (defaults to global).
    """

    def __init__(
        self,
        *,
        lon_field: str = "longitude",
        lat_field: str = "latitude",
        bbox: BoundingBox | None = None,
    ) -> None:
        self._lon_field = lon_field
        self._lat_field = lat_field
        self._bbox = bbox or BoundingBox(
            min_lon=-180.0, min_lat=-90.0, max_lon=180.0, max_lat=90.0,
        )

    @property
    def name(self) -> str:
        return "spatial_bounds"

    async def validate(self, data: Any) -> ValidationResult:
        issues: list[str] = []
        fields = _extract_fields(data)

        for fname, (lo, hi, label) in {
            self._lon_field: (self._bbox.min_lon, self._bbox.max_lon, "longitude"),
            self._lat_field: (self._bbox.min_lat, self._bbox.max_lat, "latitude"),
        }.items():
            if fname not in fields:
                issues.append(f"Missing {label} field '{fname}'")
                continue
            arr = np.asarray(fields[fname], dtype=np.float64)
            valid = arr[~np.isnan(arr)]
            below = int(np.sum(valid < lo))
            above = int(np.sum(valid > hi))
            if below > 0:
                issues.append(f"{below} {label} values below {lo}")
            if above > 0:
                issues.append(f"{above} {label} values above {hi}")

        if issues:
            return ValidationResult(passed=False, score=0.5, issues=issues)
        return ValidationResult(passed=True, score=1.0, issues=[])


class DuplicateDetectionRule(ValidationRule):
    """Detect duplicate records based on key fields.

    Args:
        key_fields: Field names whose combined values determine uniqueness.
    """

    def __init__(self, *, key_fields: list[str]) -> None:
        if not key_fields:
            raise ValueError("key_fields must not be empty")
        self._keys = key_fields

    @property
    def name(self) -> str:
        return "duplicate_detection"

    async def validate(self, data: Any) -> ValidationResult:
        issues: list[str] = []

        # Works best with list-of-dicts
        if isinstance(data, list):
            seen: set[tuple[Any, ...]] = set()
            duplicates = 0
            for row in data:
                if not isinstance(row, dict):
                    continue
                key = tuple(row.get(k) for k in self._keys)
                if key in seen:
                    duplicates += 1
                else:
                    seen.add(key)
            total = len(data)
            if duplicates > 0:
                issues.append(
                    f"{duplicates} duplicate records detected on keys {self._keys}"
                )
            score = (total - duplicates) / total if total > 0 else 1.0
            return ValidationResult(
                passed=duplicates == 0,
                score=round(score, 4),
                issues=issues,
                details={"duplicates": duplicates, "total": total},
            )

        # For dict-of-arrays, build composite key per row
        if isinstance(data, dict):
            cols = {k: np.asarray(data[k]) for k in self._keys if k in data}
            if not cols:
                return ValidationResult(
                    passed=False,
                    score=0.0,
                    issues=["None of the key fields found in data"],
                )
            length = len(next(iter(cols.values())))
            seen_set: set[tuple[Any, ...]] = set()
            duplicates = 0
            for i in range(length):
                key = tuple(col[i] for col in cols.values())
                if key in seen_set:
                    duplicates += 1
                else:
                    seen_set.add(key)
            if duplicates > 0:
                issues.append(
                    f"{duplicates} duplicate records detected on keys {self._keys}"
                )
            score = (length - duplicates) / length if length > 0 else 1.0
            return ValidationResult(
                passed=duplicates == 0,
                score=round(score, 4),
                issues=issues,
                details={"duplicates": duplicates, "total": length},
            )

        return ValidationResult(
            passed=False,
            score=0.0,
            issues=["DuplicateDetectionRule: unsupported data format"],
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_fields(data: Any) -> dict[str, Any]:
    """Extract a field-name → values mapping from common data shapes."""
    if isinstance(data, dict):
        return data
    if isinstance(data, list) and data and isinstance(data[0], dict):
        keys = data[0].keys()
        return {k: [row.get(k) for row in data] for k in keys}
    return {}
