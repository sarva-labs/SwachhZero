"""Composable data transformation pipeline for medallion architecture.

Implements Bronze → Silver → Gold transformations with configurable
processing steps, metrics tracking, and data lineage support.
Transforms are async-first and designed for streaming and batch modes.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from swachhzero.core.exceptions import DataValidationError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import DataRecord, DataTier

__all__ = [
    "Transform",
    "TransformPipeline",
    "TransformResult",
    "DropNullsTransform",
    "ClipOutliersTransform",
    "TemporalResampleTransform",
    "SpatialRegridTransform",
    "UnitConversionTransform",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result model
# ---------------------------------------------------------------------------

class TransformResult(BaseModel):
    """Outcome of a single transform or full pipeline execution.

    Attributes:
        success: Whether the transform completed without fatal errors.
        transform_name: Name of the transform that produced this result.
        records_in: Number of input records/rows.
        records_out: Number of output records/rows after transform.
        duration_seconds: Wall-clock time taken by the transform.
        metrics: Arbitrary key-value metrics collected during execution.
        errors: List of non-fatal error messages encountered.
    """

    success: bool = True
    transform_name: str = ""
    records_in: int = 0
    records_out: int = 0
    duration_seconds: float = 0.0
    metrics: dict[str, Any] = Field(default_factory=dict)
    errors: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Abstract transform
# ---------------------------------------------------------------------------

class Transform(ABC):
    """Abstract base class for a single data transform.

    Subclasses must implement :pymethod:`apply` which receives a
    :class:`DataRecord` and the associated raw data payload, returning
    the transformed data.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier for this transform."""

    @abstractmethod
    async def apply(self, record: DataRecord, data: Any) -> Any:
        """Apply the transform to *data* described by *record*.

        Args:
            record: Metadata describing the data payload.
            data: The raw data (numpy array, dict, list, etc.).

        Returns:
            Transformed data in the same or compatible structure.

        Raises:
            DataValidationError: If *data* is incompatible with this transform.
        """


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

class TransformPipeline:
    """Chains multiple :class:`Transform` instances and executes them
    sequentially, collecting per-step and aggregate metrics.

    Example::

        pipeline = TransformPipeline("bronze_to_silver", target_tier=DataTier.SILVER)
        pipeline.add(DropNullsTransform())
        pipeline.add(ClipOutliersTransform(sigma=3.0))
        result, transformed = await pipeline.execute(record, raw_data)
    """

    def __init__(self, name: str, target_tier: DataTier = DataTier.SILVER) -> None:
        self.name = name
        self.target_tier = target_tier
        self._transforms: list[Transform] = []
        self._step_results: list[TransformResult] = []
        logger.info(
            "transform_pipeline_created",
            name=name,
            target_tier=target_tier.value,
        )

    # -- construction helpers ------------------------------------------------

    def add(self, transform: Transform) -> TransformPipeline:
        """Append a transform to the pipeline.

        Returns:
            Self for fluent method chaining.
        """
        self._transforms.append(transform)
        logger.debug("transform_added", pipeline=self.name, transform=transform.name)
        return self

    @property
    def transforms(self) -> list[Transform]:
        """Read-only view of registered transforms."""
        return list(self._transforms)

    @property
    def step_results(self) -> list[TransformResult]:
        """Results from the most recent :meth:`execute` call."""
        return list(self._step_results)

    # -- execution -----------------------------------------------------------

    async def execute(
        self,
        record: DataRecord,
        data: Any,
    ) -> tuple[TransformResult, Any]:
        """Run all transforms in order.

        Args:
            record: Metadata for the payload.
            data: Raw data to transform.

        Returns:
            A tuple of (aggregate result, final transformed data).
        """
        self._step_results = []
        aggregate_errors: list[str] = []
        total_start = time.perf_counter()
        current_data = data

        for transform in self._transforms:
            step_start = time.perf_counter()
            step_result = TransformResult(transform_name=transform.name)

            try:
                # Measure input size
                step_result.records_in = _measure_size(current_data)

                current_data = await transform.apply(record, current_data)

                step_result.records_out = _measure_size(current_data)
                step_result.success = True
            except DataValidationError as exc:
                step_result.success = False
                step_result.errors.append(str(exc))
                aggregate_errors.append(f"{transform.name}: {exc}")
                logger.warning(
                    "transform_step_failed",
                    pipeline=self.name,
                    transform=transform.name,
                    error=str(exc),
                )
            except Exception as exc:  # noqa: BLE001
                step_result.success = False
                step_result.errors.append(str(exc))
                aggregate_errors.append(f"{transform.name}: {exc}")
                logger.error(
                    "transform_step_error",
                    pipeline=self.name,
                    transform=transform.name,
                    error=str(exc),
                    exc_info=True,
                )

            step_result.duration_seconds = time.perf_counter() - step_start
            self._step_results.append(step_result)

        total_duration = time.perf_counter() - total_start
        aggregate = TransformResult(
            success=all(r.success for r in self._step_results),
            transform_name=self.name,
            records_in=self._step_results[0].records_in if self._step_results else 0,
            records_out=self._step_results[-1].records_out if self._step_results else 0,
            duration_seconds=total_duration,
            metrics={
                "steps_total": len(self._transforms),
                "steps_succeeded": sum(1 for r in self._step_results if r.success),
            },
            errors=aggregate_errors,
        )
        logger.info(
            "pipeline_executed",
            pipeline=self.name,
            success=aggregate.success,
            duration=round(total_duration, 4),
            steps=len(self._transforms),
        )
        return aggregate, current_data


# ---------------------------------------------------------------------------
# Concrete transforms
# ---------------------------------------------------------------------------

class DropNullsTransform(Transform):
    """Remove null / NaN values from numeric datasets.

    For numpy arrays, NaN entries are removed along ``axis``.
    For dicts of arrays, each column is filtered independently.
    For lists of dicts, rows with any ``None`` value are dropped.
    """

    def __init__(self, *, axis: int = 0, columns: list[str] | None = None) -> None:
        self._axis = axis
        self._columns = columns

    @property
    def name(self) -> str:
        return "drop_nulls"

    async def apply(self, record: DataRecord, data: Any) -> Any:
        """Drop null / NaN values from *data*."""
        if isinstance(data, np.ndarray):
            if data.ndim == 1:
                return data[~np.isnan(data)]
            # For 2-D arrays, drop rows containing any NaN
            mask = ~np.isnan(data).any(axis=1)
            return data[mask]

        if isinstance(data, dict):
            result: dict[str, Any] = {}
            cols = self._columns or list(data.keys())
            for key in data:
                val = data[key]
                if key in cols and isinstance(val, np.ndarray):
                    result[key] = val[~np.isnan(val)]
                else:
                    result[key] = val
            return result

        if isinstance(data, list):
            return [
                row
                for row in data
                if isinstance(row, dict) and all(v is not None for v in row.values())
            ]

        raise DataValidationError(
            "DropNullsTransform: unsupported data type",
            details={"type": type(data).__name__},
        )


class ClipOutliersTransform(Transform):
    """Clip numeric values to ±``sigma`` standard deviations from the mean.

    Values outside [mean - sigma*std, mean + sigma*std] are clamped.
    """

    def __init__(self, *, sigma: float = 3.0) -> None:
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self._sigma = sigma

    @property
    def name(self) -> str:
        return "clip_outliers"

    async def apply(self, record: DataRecord, data: Any) -> Any:
        """Clip outliers in numeric data."""
        arr = _to_ndarray(data, self.name)
        mean = np.nanmean(arr)
        std = np.nanstd(arr)
        lo = mean - self._sigma * std
        hi = mean + self._sigma * std
        return np.clip(arr, lo, hi)


class TemporalResampleTransform(Transform):
    """Resample time-series data to a target frequency.

    Expects *data* as a dict with a ``"timestamps"`` key (array of
    epoch-seconds or numpy datetime64) and one or more value columns.
    Uses linear interpolation onto the new time grid.
    """

    def __init__(self, *, target_freq_seconds: float = 3600.0) -> None:
        if target_freq_seconds <= 0:
            raise ValueError("target_freq_seconds must be positive")
        self._freq = target_freq_seconds

    @property
    def name(self) -> str:
        return "temporal_resample"

    async def apply(self, record: DataRecord, data: Any) -> Any:
        """Resample all value columns to the target frequency."""
        if not isinstance(data, dict) or "timestamps" not in data:
            raise DataValidationError(
                "TemporalResampleTransform requires a dict with 'timestamps' key",
                details={"keys": list(data.keys()) if isinstance(data, dict) else []},
            )

        ts = np.asarray(data["timestamps"], dtype=np.float64)
        if ts.size < 2:
            return data

        new_ts = np.arange(ts[0], ts[-1], self._freq)
        result: dict[str, Any] = {"timestamps": new_ts}

        for key, values in data.items():
            if key == "timestamps":
                continue
            arr = np.asarray(values, dtype=np.float64)
            result[key] = np.interp(new_ts, ts, arr)

        return result


class SpatialRegridTransform(Transform):
    """Regrid 2-D geospatial arrays to a target resolution.

    Uses simple bilinear-style interpolation via ``numpy`` for
    up/down-sampling raster grids.
    """

    def __init__(self, *, target_shape: tuple[int, int] = (256, 256)) -> None:
        self._target = target_shape

    @property
    def name(self) -> str:
        return "spatial_regrid"

    async def apply(self, record: DataRecord, data: Any) -> Any:
        """Regrid a 2-D array to *target_shape*."""
        arr = _to_ndarray(data, self.name)
        if arr.ndim != 2:
            raise DataValidationError(
                "SpatialRegridTransform requires a 2-D array",
                details={"ndim": arr.ndim},
            )
        src_h, src_w = arr.shape
        tgt_h, tgt_w = self._target

        row_idx = np.linspace(0, src_h - 1, tgt_h)
        col_idx = np.linspace(0, src_w - 1, tgt_w)

        # Row-wise interpolation
        row_lo = np.floor(row_idx).astype(int)
        row_hi = np.minimum(row_lo + 1, src_h - 1)
        row_frac = row_idx - row_lo

        interp_rows = (
            arr[row_lo, :] * (1 - row_frac[:, None])
            + arr[row_hi, :] * row_frac[:, None]
        )

        # Column-wise interpolation
        col_lo = np.floor(col_idx).astype(int)
        col_hi = np.minimum(col_lo + 1, src_w - 1)
        col_frac = col_idx - col_lo

        result = (
            interp_rows[:, col_lo] * (1 - col_frac[None, :])
            + interp_rows[:, col_hi] * col_frac[None, :]
        )
        return result


class UnitConversionTransform(Transform):
    """Convert measurement units using a simple linear mapping.

    Supports common environmental conversions (e.g. Celsius→Kelvin,
    m/s→km/h).  The conversion is ``value * scale + offset``.
    """

    # Pre-defined conversions: (from, to) → (scale, offset)
    _PRESETS: dict[tuple[str, str], tuple[float, float]] = {
        ("celsius", "kelvin"): (1.0, 273.15),
        ("kelvin", "celsius"): (1.0, -273.15),
        ("celsius", "fahrenheit"): (1.8, 32.0),
        ("fahrenheit", "celsius"): (1.0 / 1.8, -32.0 / 1.8),
        ("m/s", "km/h"): (3.6, 0.0),
        ("km/h", "m/s"): (1.0 / 3.6, 0.0),
        ("m", "km"): (0.001, 0.0),
        ("km", "m"): (1000.0, 0.0),
        ("hpa", "pa"): (100.0, 0.0),
        ("pa", "hpa"): (0.01, 0.0),
        ("mg/l", "ug/l"): (1000.0, 0.0),
        ("ug/l", "mg/l"): (0.001, 0.0),
    }

    def __init__(
        self,
        *,
        from_unit: str,
        to_unit: str,
        scale: float | None = None,
        offset: float | None = None,
    ) -> None:
        self._from = from_unit.lower()
        self._to = to_unit.lower()

        key = (self._from, self._to)
        if scale is not None and offset is not None:
            self._scale = scale
            self._offset = offset
        elif key in self._PRESETS:
            self._scale, self._offset = self._PRESETS[key]
        else:
            raise ValueError(
                f"No known conversion from '{from_unit}' to '{to_unit}'; "
                "provide explicit scale and offset."
            )

    @property
    def name(self) -> str:
        return f"unit_conversion({self._from}->{self._to})"

    async def apply(self, record: DataRecord, data: Any) -> Any:
        """Apply linear unit conversion."""
        arr = _to_ndarray(data, self.name)
        return arr * self._scale + self._offset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_ndarray(data: Any, caller: str) -> np.ndarray:
    """Coerce *data* to a numpy ndarray or raise."""
    if isinstance(data, np.ndarray):
        return data
    try:
        return np.asarray(data, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise DataValidationError(
            f"{caller}: cannot convert data to numpy array",
            details={"type": type(data).__name__, "error": str(exc)},
        ) from exc


def _measure_size(data: Any) -> int:
    """Best-effort size measurement for common data shapes."""
    if isinstance(data, np.ndarray):
        return int(data.shape[0]) if data.ndim >= 1 else 1
    if isinstance(data, (list, tuple)):
        return len(data)
    if isinstance(data, dict):
        first = next(iter(data.values()), None)
        if isinstance(first, np.ndarray):
            return int(first.shape[0])
        if isinstance(first, (list, tuple)):
            return len(first)
    return 1
