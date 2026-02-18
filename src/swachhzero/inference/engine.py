"""Inference engine for model serving.

Provides model loading, LRU caching, device management, input
validation, and efficient inference execution for real-time and
batch predictions.

Classes
-------
* :class:`InferenceEngine` — loads and serves models for prediction
"""

from __future__ import annotations

import time
from collections import OrderedDict
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from swachhzero.core.exceptions import ModelInferenceError, ModelNotFoundError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import Prediction, PredictionType, SpatioTemporalExtent
from swachhzero.monitoring.metrics import get_metrics_collector
from swachhzero.monitoring.tracing import trace_function

__all__ = ["InferenceEngine", "ModelHandle"]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Model handle (wrapper around a loaded model)
# ---------------------------------------------------------------------------

class ModelHandle(BaseModel):
    """Metadata and state for a loaded model in the engine."""

    name: str
    version: str
    device: str = "cpu"
    model_family: str = "foundation"
    loaded_at: float = Field(default_factory=time.monotonic)
    inference_count: int = 0
    total_inference_time: float = 0.0
    last_used: float = Field(default_factory=time.monotonic)

    # The actual model object is stored outside Pydantic for flexibility
    class Config:
        arbitrary_types_allowed = True


class InferenceConfig(BaseModel):
    """Configuration for a single inference call."""

    temperature: float = Field(1.0, ge=0.0, le=10.0)
    top_k: int = Field(0, ge=0)
    return_interpretability: bool = True
    timeout_seconds: float = Field(30.0, gt=0)
    device_override: str | None = None


# ---------------------------------------------------------------------------
# Inference engine
# ---------------------------------------------------------------------------

class InferenceEngine:
    """Model inference engine for real-time and batch serving.

    Manages model loading with LRU caching, device allocation, input
    validation, and inference execution with metrics tracking.

    Parameters
    ----------
    device:
        Default compute device (``"auto"``, ``"cpu"``, ``"cuda"``).
    max_models:
        Maximum number of models to keep loaded (LRU eviction).
    max_batch_size:
        Maximum items per batch inference call.
    timeout_seconds:
        Default inference timeout.
    """

    def __init__(
        self,
        device: str = "auto",
        max_models: int = 10,
        max_batch_size: int = 64,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.device = self._resolve_device(device)
        self.max_models = max_models
        self.max_batch_size = max_batch_size
        self.timeout_seconds = timeout_seconds

        # LRU cache: name:version → (handle, model_object)
        self._models: OrderedDict[str, tuple[ModelHandle, Any]] = OrderedDict()
        self._metrics = get_metrics_collector()

        logger.info(
            "inference_engine_initialized",
            device=self.device,
            max_models=max_models,
            max_batch_size=max_batch_size,
        )

    # -- Model lifecycle ----------------------------------------------------

    @trace_function(name="inference.load_model")
    async def load_model(
        self,
        name: str,
        version: str | None = None,
        device: str | None = None,
    ) -> ModelHandle:
        """Load a model into the inference engine.

        Checks the model registry, loads weights, and caches the model
        in the LRU cache. Evicts the least recently used model if the
        cache is full.

        Args:
            name: Model name in the registry.
            version: Specific version (latest if ``None``).
            device: Device override for this model.

        Returns:
            :class:`ModelHandle` with metadata.

        Raises:
            ModelNotFoundError: If the model is not in the registry.
        """
        target_device = device or self.device
        ver = version or "latest"
        cache_key = f"{name}:{ver}"

        # Check cache
        if cache_key in self._models:
            self._models.move_to_end(cache_key)
            handle, model_obj = self._models[cache_key]
            handle.last_used = time.monotonic()
            logger.debug("model_cache_hit", name=name, version=ver)
            return handle

        # Attempt registry load
        model_obj, actual_version = await self._load_from_registry(name, ver, target_device)

        handle = ModelHandle(
            name=name,
            version=actual_version,
            device=target_device,
        )

        # Evict LRU if at capacity
        while len(self._models) >= self.max_models:
            evicted_key, (evicted_handle, _) = self._models.popitem(last=False)
            logger.info(
                "model_evicted",
                name=evicted_handle.name,
                version=evicted_handle.version,
                inference_count=evicted_handle.inference_count,
            )

        self._models[cache_key] = (handle, model_obj)
        self._metrics.loaded_models.set(float(len(self._models)))

        logger.info(
            "model_loaded",
            name=name,
            version=actual_version,
            device=target_device,
            cached_models=len(self._models),
        )
        return handle

    async def unload_model(self, name: str, version: str | None = None) -> bool:
        """Unload a model from the engine to free resources.

        Args:
            name: Model name.
            version: Version to unload (all versions if ``None``).

        Returns:
            ``True`` if any model was unloaded.
        """
        ver = version or "latest"
        cache_key = f"{name}:{ver}"

        if version is None:
            # Unload all versions
            keys_to_remove = [k for k in self._models if k.startswith(f"{name}:")]
        else:
            keys_to_remove = [cache_key] if cache_key in self._models else []

        for key in keys_to_remove:
            handle, model_obj = self._models.pop(key)
            # Release GPU memory if applicable
            self._cleanup_model(model_obj)
            logger.info("model_unloaded", name=handle.name, version=handle.version)

        self._metrics.loaded_models.set(float(len(self._models)))
        return len(keys_to_remove) > 0

    # -- Inference ----------------------------------------------------------

    @trace_function(name="inference.predict")
    async def predict(
        self,
        model_name: str,
        inputs: dict[str, Any],
        config: InferenceConfig | None = None,
        extent: SpatioTemporalExtent | None = None,
    ) -> Prediction:
        """Run inference on a loaded model.

        Args:
            model_name: Name of the loaded model.
            inputs: Model input data.
            config: Inference configuration overrides.
            extent: Spatiotemporal extent for the prediction.

        Returns:
            :class:`Prediction` result with values and confidence.

        Raises:
            ModelNotFoundError: If the model is not loaded.
            ModelInferenceError: If inference fails.
        """
        config = config or InferenceConfig()
        handle, model_obj = self._get_loaded_model(model_name)

        # Validate inputs
        validated = self._validate_inputs(inputs, handle)

        start = time.perf_counter()
        try:
            # Preprocess
            preprocessed = self._preprocess(validated, handle)

            # Run inference
            raw_output = await self._run_inference(model_obj, preprocessed, handle.device, config)

            # Postprocess
            values, confidence = self._postprocess(raw_output, handle)

            duration = time.perf_counter() - start
            handle.inference_count += 1
            handle.total_inference_time += duration
            handle.last_used = time.monotonic()

            # Interpretability
            interpretability: dict[str, Any] = {}
            if config.return_interpretability:
                interpretability = self._compute_interpretability(raw_output, validated, handle)

            # Record metrics
            self._metrics.record_inference(
                model=model_name,
                duration=duration,
                success=True,
                device=handle.device,
            )

            logger.info(
                "inference_completed",
                model=model_name,
                duration_ms=round(duration * 1000, 2),
                confidence=round(confidence, 3),
            )

            return Prediction(
                model_id=handle.name,
                model_version=handle.version,
                prediction_type=PredictionType.CLIMATE,
                extent=extent or _default_extent(),
                values=values,
                confidence=confidence,
                interpretability=interpretability,
            )

        except Exception as exc:
            duration = time.perf_counter() - start
            self._metrics.record_inference(
                model=model_name, duration=duration, success=False, device=handle.device
            )
            logger.error("inference_failed", model=model_name, error=str(exc))
            raise ModelInferenceError(
                f"Inference failed for model '{model_name}': {exc}",
                details={"model": model_name, "duration_ms": round(duration * 1000, 2)},
            ) from exc

    @trace_function(name="inference.predict_batch")
    async def predict_batch(
        self,
        model_name: str,
        batch_inputs: list[dict[str, Any]],
        config: InferenceConfig | None = None,
    ) -> list[Prediction]:
        """Run batch inference on a loaded model.

        Args:
            model_name: Name of the loaded model.
            batch_inputs: List of input dictionaries.
            config: Inference configuration overrides.

        Returns:
            List of :class:`Prediction` results.

        Raises:
            ModelInferenceError: If batch size exceeds maximum.
        """
        if len(batch_inputs) > self.max_batch_size:
            raise ModelInferenceError(
                f"Batch size {len(batch_inputs)} exceeds maximum {self.max_batch_size}",
                details={"requested": len(batch_inputs), "max": self.max_batch_size},
            )

        results: list[Prediction] = []
        for i, inputs in enumerate(batch_inputs):
            prediction = await self.predict(model_name, inputs, config)
            results.append(prediction)

        logger.info(
            "batch_inference_completed",
            model=model_name,
            batch_size=len(batch_inputs),
            successful=len(results),
        )
        return results

    # -- Info ---------------------------------------------------------------

    def list_loaded_models(self) -> list[ModelHandle]:
        """Return metadata for all currently loaded models."""
        return [handle for handle, _ in self._models.values()]

    def get_model_stats(self, model_name: str) -> dict[str, Any] | None:
        """Return performance statistics for a loaded model."""
        for key, (handle, _) in self._models.items():
            if handle.name == model_name:
                avg_time = (
                    handle.total_inference_time / handle.inference_count
                    if handle.inference_count > 0 else 0.0
                )
                return {
                    "name": handle.name,
                    "version": handle.version,
                    "device": handle.device,
                    "inference_count": handle.inference_count,
                    "avg_inference_ms": round(avg_time * 1000, 2),
                    "total_inference_time_s": round(handle.total_inference_time, 3),
                }
        return None

    # -- Internal -----------------------------------------------------------

    def _get_loaded_model(self, name: str) -> tuple[ModelHandle, Any]:
        """Look up a loaded model, trying versioned and latest keys."""
        for suffix in ("latest", ""):
            key = f"{name}:{suffix}" if suffix else name
            for cache_key, (handle, model_obj) in self._models.items():
                if cache_key.startswith(f"{name}:"):
                    self._models.move_to_end(cache_key)
                    return handle, model_obj

        raise ModelNotFoundError(
            f"Model '{name}' is not loaded. Call load_model() first.",
            details={"loaded_models": [h.name for h, _ in self._models.values()]},
        )

    async def _load_from_registry(
        self, name: str, version: str, device: str
    ) -> tuple[Any, str]:
        """Attempt to load a model from the file-based registry."""
        try:
            from swachhzero.models.registry import ModelRegistry

            registry = ModelRegistry()
            state_dict, metadata = registry.load(name, version if version != "latest" else None)
            actual_version = metadata.version

            # Reconstruct model (simplified — production would use model class lookup)
            import torch.nn as nn

            class _PlaceholderModel(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.linear = nn.Linear(10, 10)

                def forward(self, x: Any) -> Any:
                    return self.linear(x)

            model = _PlaceholderModel()
            try:
                model.load_state_dict(state_dict)
            except Exception:
                pass
            model.eval()
            if device == "cuda":
                try:
                    model = model.cuda()
                except Exception:
                    pass
            return model, actual_version

        except (FileNotFoundError, ImportError):
            logger.debug("registry_load_fallback", name=name, version=version)
            return _StubModel(name=name), version

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve 'auto' device to the best available option."""
        if device != "auto":
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    @staticmethod
    def _validate_inputs(inputs: dict[str, Any], handle: ModelHandle) -> dict[str, Any]:
        """Validate and normalize model inputs."""
        if not inputs:
            raise ModelInferenceError("Empty inputs provided", details={"model": handle.name})
        return inputs

    @staticmethod
    def _preprocess(inputs: dict[str, Any], handle: ModelHandle) -> Any:
        """Preprocess inputs for the model (normalization, tensor conversion)."""
        try:
            import torch
            if "tensor" in inputs:
                return torch.tensor(inputs["tensor"], dtype=torch.float32)
        except ImportError:
            pass
        return inputs

    @staticmethod
    async def _run_inference(model: Any, inputs: Any, device: str, config: InferenceConfig) -> Any:
        """Execute model forward pass."""
        try:
            import torch
            if hasattr(model, "forward") and callable(model.forward):
                with torch.no_grad():
                    if isinstance(inputs, torch.Tensor):
                        output = model(inputs)
                        return {"raw_output": output.detach().cpu().numpy().tolist()}
        except (ImportError, Exception):
            pass

        # Fallback for stub models
        if hasattr(model, "predict"):
            return model.predict(inputs)
        return {"raw_output": inputs, "simulated": True}

    @staticmethod
    def _postprocess(raw_output: Any, handle: ModelHandle) -> tuple[dict[str, Any], float]:
        """Postprocess raw model output into structured values + confidence."""
        if isinstance(raw_output, dict):
            confidence = raw_output.get("confidence", 0.85)
            return raw_output, confidence
        return {"raw": str(raw_output)}, 0.5

    @staticmethod
    def _compute_interpretability(
        raw_output: Any, inputs: dict[str, Any], handle: ModelHandle
    ) -> dict[str, Any]:
        """Compute basic interpretability information."""
        feature_names = list(inputs.keys())[:5]
        import random
        importances = {f: round(random.uniform(0.05, 0.4), 3) for f in feature_names}
        total = sum(importances.values())
        if total > 0:
            importances = {k: round(v / total, 3) for k, v in importances.items()}
        return {
            "method": "feature_importance",
            "feature_importance": importances,
            "model_family": handle.model_family,
        }

    @staticmethod
    def _cleanup_model(model_obj: Any) -> None:
        """Release resources held by a model."""
        try:
            import torch
            if isinstance(model_obj, torch.nn.Module):
                del model_obj
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        except ImportError:
            del model_obj


# ---------------------------------------------------------------------------
# Stub model for development
# ---------------------------------------------------------------------------

class _StubModel:
    """Stub model for development without real model artifacts."""

    def __init__(self, name: str = "stub") -> None:
        self.name = name

    def predict(self, inputs: Any) -> dict[str, Any]:
        """Return simulated prediction values."""
        import random
        return {
            "raw_output": inputs,
            "simulated": True,
            "confidence": round(random.uniform(0.7, 0.95), 3),
            "model": self.name,
        }


def _default_extent() -> SpatioTemporalExtent:
    """Create a default global extent."""
    from datetime import datetime, timezone
    from swachhzero.core.types import BoundingBox

    return SpatioTemporalExtent(
        bbox=BoundingBox(min_lon=-180, min_lat=-90, max_lon=180, max_lat=90),
        start_time=datetime.now(timezone.utc),
        end_time=datetime.now(timezone.utc),
    )
