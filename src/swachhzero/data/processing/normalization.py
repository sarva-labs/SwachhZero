"""Feature normalization and standardization for ML pipelines.

Provides :class:`Normalizer` base class and concrete scalers
(:class:`StandardScaler`, :class:`MinMaxScaler`, :class:`RobustScaler`,
:class:`LogTransformer`) with fit/transform/inverse semantics.

All normalizers support JSON serialization via :class:`NormalizerRegistry`
for reproducible preprocessing in training and inference.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

from swachhzero.core.exceptions import DataValidationError
from swachhzero.core.logging import get_logger

__all__ = [
    "Normalizer",
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "LogTransformer",
    "NormalizerRegistry",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class Normalizer(ABC):
    """Abstract base class for feature normalizers.

    Lifecycle: ``fit(data)`` → ``transform(data)`` / ``fit_transform(data)``
    → ``inverse_transform(data)``.

    Subclasses must also implement :meth:`state_dict` and
    :meth:`load_state_dict` for JSON-based serialization.
    """

    _fitted: bool = False

    @property
    @abstractmethod
    def name(self) -> str:
        """Normalizer identifier."""

    @abstractmethod
    def fit(self, data: np.ndarray) -> Normalizer:
        """Compute parameters from training data.

        Args:
            data: 1-D or 2-D numpy array of training samples.

        Returns:
            Self for fluent chaining.
        """

    @abstractmethod
    def transform(self, data: np.ndarray) -> np.ndarray:
        """Apply normalization to *data* using fitted parameters.

        Args:
            data: Array of the same feature space used during fit.

        Returns:
            Normalized array.

        Raises:
            DataValidationError: If the normalizer has not been fitted.
        """

    @abstractmethod
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Reverse normalization to recover original scale.

        Args:
            data: Previously normalized array.

        Returns:
            De-normalized array.
        """

    def fit_transform(self, data: np.ndarray) -> np.ndarray:
        """Convenience: fit then transform in a single call."""
        return self.fit(data).transform(data)

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Return serializable dict of fitted parameters."""

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore fitted parameters from *state*."""

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise DataValidationError(
                f"{self.name} has not been fitted; call fit() first"
            )


# ---------------------------------------------------------------------------
# Standard (z-score) scaler
# ---------------------------------------------------------------------------

class StandardScaler(Normalizer):
    """Zero-mean, unit-variance normalization.

    ``z = (x - mean) / std``
    """

    def __init__(self) -> None:
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._fitted = False

    @property
    def name(self) -> str:
        return "standard_scaler"

    def fit(self, data: np.ndarray) -> StandardScaler:
        arr = np.asarray(data, dtype=np.float64)
        self._mean = np.nanmean(arr, axis=0)
        self._std = np.nanstd(arr, axis=0)
        # Replace zero std with 1 to avoid division by zero
        self._std = np.where(self._std == 0, 1.0, self._std)
        self._fitted = True
        logger.debug("standard_scaler_fitted", shape=arr.shape)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(data, dtype=np.float64)
        return (arr - self._mean) / self._std  # type: ignore[operator]

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(data, dtype=np.float64)
        return arr * self._std + self._mean  # type: ignore[operator]

    def state_dict(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "name": self.name,
            "mean": self._mean.tolist(),  # type: ignore[union-attr]
            "std": self._std.tolist(),  # type: ignore[union-attr]
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._mean = np.array(state["mean"], dtype=np.float64)
        self._std = np.array(state["std"], dtype=np.float64)
        self._fitted = True


# ---------------------------------------------------------------------------
# Min-Max scaler
# ---------------------------------------------------------------------------

class MinMaxScaler(Normalizer):
    """Scale features to [0, 1] range.

    ``x_scaled = (x - min) / (max - min)``
    """

    def __init__(self) -> None:
        self._min: np.ndarray | None = None
        self._range: np.ndarray | None = None
        self._fitted = False

    @property
    def name(self) -> str:
        return "min_max_scaler"

    def fit(self, data: np.ndarray) -> MinMaxScaler:
        arr = np.asarray(data, dtype=np.float64)
        self._min = np.nanmin(arr, axis=0)
        data_max = np.nanmax(arr, axis=0)
        self._range = data_max - self._min
        self._range = np.where(self._range == 0, 1.0, self._range)
        self._fitted = True
        logger.debug("min_max_scaler_fitted", shape=arr.shape)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(data, dtype=np.float64)
        return (arr - self._min) / self._range  # type: ignore[operator]

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(data, dtype=np.float64)
        return arr * self._range + self._min  # type: ignore[operator]

    def state_dict(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "name": self.name,
            "min": self._min.tolist(),  # type: ignore[union-attr]
            "range": self._range.tolist(),  # type: ignore[union-attr]
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._min = np.array(state["min"], dtype=np.float64)
        self._range = np.array(state["range"], dtype=np.float64)
        self._fitted = True


# ---------------------------------------------------------------------------
# Robust (median / IQR) scaler
# ---------------------------------------------------------------------------

class RobustScaler(Normalizer):
    """Median / inter-quartile-range based scaler, robust to outliers.

    ``x_scaled = (x - median) / IQR``
    """

    def __init__(self) -> None:
        self._median: np.ndarray | None = None
        self._iqr: np.ndarray | None = None
        self._fitted = False

    @property
    def name(self) -> str:
        return "robust_scaler"

    def fit(self, data: np.ndarray) -> RobustScaler:
        arr = np.asarray(data, dtype=np.float64)
        self._median = np.nanmedian(arr, axis=0)
        q25 = np.nanpercentile(arr, 25, axis=0)
        q75 = np.nanpercentile(arr, 75, axis=0)
        self._iqr = q75 - q25
        self._iqr = np.where(self._iqr == 0, 1.0, self._iqr)
        self._fitted = True
        logger.debug("robust_scaler_fitted", shape=arr.shape)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(data, dtype=np.float64)
        return (arr - self._median) / self._iqr  # type: ignore[operator]

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(data, dtype=np.float64)
        return arr * self._iqr + self._median  # type: ignore[operator]

    def state_dict(self) -> dict[str, Any]:
        self._check_fitted()
        return {
            "name": self.name,
            "median": self._median.tolist(),  # type: ignore[union-attr]
            "iqr": self._iqr.tolist(),  # type: ignore[union-attr]
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._median = np.array(state["median"], dtype=np.float64)
        self._iqr = np.array(state["iqr"], dtype=np.float64)
        self._fitted = True


# ---------------------------------------------------------------------------
# Log transformer
# ---------------------------------------------------------------------------

class LogTransformer(Normalizer):
    """Log(1 + x) transform for right-skewed distributions.

    Optionally applies standard scaling after the log step.
    """

    def __init__(self, *, apply_standard_scaling: bool = False) -> None:
        self._apply_ss = apply_standard_scaling
        self._ss: StandardScaler | None = None
        self._fitted = False

    @property
    def name(self) -> str:
        return "log_transformer"

    def fit(self, data: np.ndarray) -> LogTransformer:
        arr = np.asarray(data, dtype=np.float64)
        if np.any(arr < 0):
            raise DataValidationError(
                "LogTransformer requires non-negative values",
                details={"min_value": float(np.nanmin(arr))},
            )
        if self._apply_ss:
            self._ss = StandardScaler()
            self._ss.fit(np.log1p(arr))
        self._fitted = True
        logger.debug("log_transformer_fitted", shape=arr.shape)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(data, dtype=np.float64)
        result = np.log1p(arr)
        if self._ss is not None:
            result = self._ss.transform(result)
        return result

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        self._check_fitted()
        arr = np.asarray(data, dtype=np.float64)
        if self._ss is not None:
            arr = self._ss.inverse_transform(arr)
        return np.expm1(arr)

    def state_dict(self) -> dict[str, Any]:
        self._check_fitted()
        state: dict[str, Any] = {
            "name": self.name,
            "apply_standard_scaling": self._apply_ss,
        }
        if self._ss is not None:
            state["standard_scaler"] = self._ss.state_dict()
        return state

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._apply_ss = state.get("apply_standard_scaling", False)
        if "standard_scaler" in state:
            self._ss = StandardScaler()
            self._ss.load_state_dict(state["standard_scaler"])
        self._fitted = True


# ---------------------------------------------------------------------------
# Registry for managing named normalizers
# ---------------------------------------------------------------------------

_NORMALIZER_CLASSES: dict[str, type[Normalizer]] = {
    "standard_scaler": StandardScaler,
    "min_max_scaler": MinMaxScaler,
    "robust_scaler": RobustScaler,
    "log_transformer": LogTransformer,
}


class NormalizerRegistry:
    """Registry for named normalizer instances with JSON persistence.

    Example::

        registry = NormalizerRegistry()
        registry.register("temperature", StandardScaler())
        registry.get("temperature").fit(temp_data)
        registry.save("normalizers.json")

        # Later…
        restored = NormalizerRegistry.load("normalizers.json")
        scaled = restored.get("temperature").transform(new_temp_data)
    """

    def __init__(self) -> None:
        self._normalizers: dict[str, Normalizer] = {}

    def register(self, feature_name: str, normalizer: Normalizer) -> NormalizerRegistry:
        """Associate *feature_name* with a :class:`Normalizer` instance.

        Returns:
            Self for fluent chaining.
        """
        self._normalizers[feature_name] = normalizer
        logger.debug(
            "normalizer_registered",
            feature=feature_name,
            normalizer=normalizer.name,
        )
        return self

    def get(self, feature_name: str) -> Normalizer:
        """Retrieve the normalizer for *feature_name*.

        Raises:
            DataValidationError: If no normalizer is registered for the name.
        """
        if feature_name not in self._normalizers:
            raise DataValidationError(
                f"No normalizer registered for '{feature_name}'",
                details={"available": list(self._normalizers.keys())},
            )
        return self._normalizers[feature_name]

    def list_features(self) -> list[str]:
        """Return names of all registered features."""
        return list(self._normalizers.keys())

    def save(self, path: str | Path) -> None:
        """Persist all fitted normalizers to a JSON file.

        Args:
            path: Destination file path.
        """
        payload: dict[str, Any] = {}
        for feature_name, norm in self._normalizers.items():
            payload[feature_name] = norm.state_dict()

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info("normalizer_registry_saved", path=str(out), features=len(payload))

    @classmethod
    def load(cls, path: str | Path) -> NormalizerRegistry:
        """Load a :class:`NormalizerRegistry` from a JSON file.

        Args:
            path: Source file path.

        Returns:
            Restored registry with fitted normalizers.
        """
        text = Path(path).read_text(encoding="utf-8")
        payload: dict[str, Any] = json.loads(text)

        registry = cls()
        for feature_name, state in payload.items():
            norm_name = state.get("name", "standard_scaler")
            norm_cls = _NORMALIZER_CLASSES.get(norm_name)
            if norm_cls is None:
                logger.warning(
                    "unknown_normalizer_type",
                    feature=feature_name,
                    normalizer=norm_name,
                )
                continue
            norm = norm_cls()
            norm.load_state_dict(state)
            registry.register(feature_name, norm)

        logger.info(
            "normalizer_registry_loaded",
            path=str(path),
            features=len(registry._normalizers),
        )
        return registry
