"""Prediction pipeline orchestrating data retrieval, processing, and inference.

Provides end-to-end prediction orchestration with validation, preprocessing,
inference, postprocessing, result caching, and async job tracking.

Classes
-------
* :class:`PredictionRequest` — input request model
* :class:`PredictionResponse` — output response model
* :class:`PredictionPipeline` — end-to-end pipeline orchestrator
"""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from swachhzero.core.exceptions import ModelInferenceError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import BoundingBox, Prediction, PredictionType, SpatioTemporalExtent
from swachhzero.monitoring.metrics import get_metrics_collector
from swachhzero.monitoring.tracing import trace_function

__all__ = [
    "PredictionPipeline",
    "PredictionRequest",
    "PredictionResponse",
    "PipelineStatus",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums & models
# ---------------------------------------------------------------------------

class PipelineStatus(str, Enum):
    """Status of a pipeline execution."""

    QUEUED = "queued"
    VALIDATING = "validating"
    PREPROCESSING = "preprocessing"
    INFERRING = "inferring"
    POSTPROCESSING = "postprocessing"
    COMPLETED = "completed"
    FAILED = "failed"
    CACHED = "cached"


class PredictionRequest(BaseModel):
    """Input request for the prediction pipeline."""

    request_id: str = Field(default_factory=lambda: uuid4().hex[:16])
    model_name: str
    model_version: str | None = None
    prediction_type: PredictionType
    bbox: BoundingBox | None = None
    start_date: str | None = None
    end_date: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    config: dict[str, Any] = Field(default_factory=dict)
    chain_models: list[str] = Field(
        default_factory=list,
        description="Additional models to chain (e.g. foundation → task head)",
    )
    use_cache: bool = True


class PredictionResponse(BaseModel):
    """Output response from the prediction pipeline."""

    request_id: str
    prediction_id: str = Field(default_factory=lambda: uuid4().hex[:16])
    model_name: str
    model_version: str = "latest"
    prediction_type: str
    status: PipelineStatus = PipelineStatus.COMPLETED
    values: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 0.0
    interpretability: dict[str, Any] = Field(default_factory=dict)
    processing_time_ms: float = 0.0
    pipeline_stages: dict[str, float] = Field(
        default_factory=dict, description="Duration of each pipeline stage in ms"
    )
    from_cache: bool = False
    chain_results: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    error: str | None = None


# ---------------------------------------------------------------------------
# Job tracker
# ---------------------------------------------------------------------------

class _JobTracker:
    """Tracks async prediction jobs."""

    def __init__(self) -> None:
        self._jobs: dict[str, PredictionResponse] = {}

    def register(self, response: PredictionResponse) -> None:
        self._jobs[response.request_id] = response

    def get(self, request_id: str) -> PredictionResponse | None:
        return self._jobs.get(request_id)

    def update_status(self, request_id: str, status: PipelineStatus) -> None:
        if request_id in self._jobs:
            self._jobs[request_id].status = status

    def list_recent(self, limit: int = 20) -> list[PredictionResponse]:
        jobs = list(self._jobs.values())
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs[:limit]


# ---------------------------------------------------------------------------
# Prediction pipeline
# ---------------------------------------------------------------------------

class PredictionPipeline:
    """End-to-end prediction orchestration pipeline.

    Chains validation → preprocessing → inference → postprocessing → cache,
    with support for model chaining and async execution.

    Parameters
    ----------
    engine:
        Inference engine instance. Created lazily if ``None``.
    cache:
        Prediction cache instance. Created lazily if ``None``.
    """

    def __init__(
        self,
        engine: Any | None = None,
        cache: Any | None = None,
    ) -> None:
        self._engine = engine
        self._cache = cache
        self._jobs = _JobTracker()
        self._metrics = get_metrics_collector()
        logger.info("prediction_pipeline_initialized")

    @property
    def engine(self) -> Any:
        """Lazily create the inference engine."""
        if self._engine is None:
            from swachhzero.inference.engine import InferenceEngine
            self._engine = InferenceEngine()
        return self._engine

    @property
    def cache(self) -> Any:
        """Lazily create the prediction cache."""
        if self._cache is None:
            from swachhzero.inference.cache import PredictionCache
            self._cache = PredictionCache()
        return self._cache

    # -- Main pipeline entry ------------------------------------------------

    @trace_function(name="pipeline.run")
    async def run(self, request: PredictionRequest) -> PredictionResponse:
        """Execute the full prediction pipeline.

        Steps: validate → check cache → preprocess → infer → chain →
        postprocess → store in cache → return response.

        Args:
            request: Prediction request with model, inputs, and config.

        Returns:
            :class:`PredictionResponse` with results.
        """
        stage_times: dict[str, float] = {}
        pipeline_start = time.perf_counter()

        response = PredictionResponse(
            request_id=request.request_id,
            model_name=request.model_name,
            prediction_type=request.prediction_type.value,
            status=PipelineStatus.VALIDATING,
        )
        self._jobs.register(response)

        try:
            # --- Stage 1: Validate ---
            t0 = time.perf_counter()
            validated = await self._validate(request)
            stage_times["validate"] = round((time.perf_counter() - t0) * 1000, 2)

            # --- Stage 2: Check cache ---
            if request.use_cache:
                t0 = time.perf_counter()
                cached = await self._check_cache(request)
                stage_times["cache_lookup"] = round((time.perf_counter() - t0) * 1000, 2)

                if cached is not None:
                    response.values = cached.values
                    response.confidence = cached.confidence
                    response.interpretability = cached.interpretability
                    response.status = PipelineStatus.CACHED
                    response.from_cache = True
                    response.processing_time_ms = round(
                        (time.perf_counter() - pipeline_start) * 1000, 2
                    )
                    response.pipeline_stages = stage_times
                    self._metrics.record_cache_access(hit=True)
                    logger.info("pipeline_cache_hit", request_id=request.request_id)
                    return response

                self._metrics.record_cache_access(hit=False)

            # --- Stage 3: Preprocess ---
            self._jobs.update_status(request.request_id, PipelineStatus.PREPROCESSING)
            t0 = time.perf_counter()
            features = await self._preprocess(validated, request)
            stage_times["preprocess"] = round((time.perf_counter() - t0) * 1000, 2)

            # --- Stage 4: Infer ---
            self._jobs.update_status(request.request_id, PipelineStatus.INFERRING)
            t0 = time.perf_counter()

            # Ensure model is loaded
            await self.engine.load_model(
                request.model_name, request.model_version
            )

            prediction = await self.engine.predict(
                model_name=request.model_name,
                inputs=features,
                extent=self._build_extent(request),
            )
            stage_times["inference"] = round((time.perf_counter() - t0) * 1000, 2)

            # --- Stage 4b: Chain models ---
            chain_results: list[dict[str, Any]] = []
            if request.chain_models:
                t0 = time.perf_counter()
                chain_results = await self._run_chain(
                    request.chain_models, prediction, request
                )
                stage_times["chain"] = round((time.perf_counter() - t0) * 1000, 2)

            # --- Stage 5: Postprocess ---
            self._jobs.update_status(request.request_id, PipelineStatus.POSTPROCESSING)
            t0 = time.perf_counter()
            final = await self._postprocess(prediction, request)
            stage_times["postprocess"] = round((time.perf_counter() - t0) * 1000, 2)

            # --- Stage 6: Cache result ---
            if request.use_cache:
                t0 = time.perf_counter()
                await self._store_cache(request, final)
                stage_times["cache_store"] = round((time.perf_counter() - t0) * 1000, 2)

            # Build response
            total_time = (time.perf_counter() - pipeline_start) * 1000
            response.values = final.values
            response.confidence = final.confidence
            response.interpretability = final.interpretability
            response.model_version = final.model_version
            response.status = PipelineStatus.COMPLETED
            response.processing_time_ms = round(total_time, 2)
            response.pipeline_stages = stage_times
            response.chain_results = chain_results

            logger.info(
                "pipeline_completed",
                request_id=request.request_id,
                model=request.model_name,
                total_ms=round(total_time, 2),
                stages=stage_times,
            )
            return response

        except Exception as exc:
            response.status = PipelineStatus.FAILED
            response.error = str(exc)
            response.processing_time_ms = round(
                (time.perf_counter() - pipeline_start) * 1000, 2
            )
            response.pipeline_stages = stage_times

            logger.error(
                "pipeline_failed",
                request_id=request.request_id,
                model=request.model_name,
                error=str(exc),
            )
            return response

    # -- Async job submission -----------------------------------------------

    async def submit(self, request: PredictionRequest) -> str:
        """Submit a prediction for async processing.

        Returns the request ID immediately. The result can be retrieved
        later via :meth:`get_result`.

        Args:
            request: Prediction request.

        Returns:
            Request ID for tracking.
        """
        # Run in background
        asyncio.create_task(self.run(request))
        logger.info("pipeline_submitted_async", request_id=request.request_id)
        return request.request_id

    def get_result(self, request_id: str) -> PredictionResponse | None:
        """Retrieve the result of a previously submitted prediction.

        Args:
            request_id: Request ID from :meth:`submit`.

        Returns:
            :class:`PredictionResponse` or ``None`` if not found.
        """
        return self._jobs.get(request_id)

    def list_jobs(self, limit: int = 20) -> list[PredictionResponse]:
        """List recent prediction jobs."""
        return self._jobs.list_recent(limit)

    # -- Pipeline stages (internal) -----------------------------------------

    async def _validate(self, request: PredictionRequest) -> dict[str, Any]:
        """Validate the prediction request."""
        if not request.model_name:
            raise ModelInferenceError("model_name is required")

        validated = dict(request.inputs)
        if request.bbox:
            validated["bbox"] = request.bbox.as_tuple

        return validated

    async def _check_cache(self, request: PredictionRequest) -> Prediction | None:
        """Check if a matching prediction exists in the cache."""
        try:
            cache_key = self.cache.generate_key(
                model_name=request.model_name,
                inputs=request.inputs,
                prediction_type=request.prediction_type.value,
            )
            return await self.cache.get(cache_key)
        except Exception:
            return None

    async def _preprocess(
        self, validated: dict[str, Any], request: PredictionRequest
    ) -> dict[str, Any]:
        """Fetch and engineer features for prediction."""
        features = dict(validated)

        # Add temporal context
        if request.start_date:
            features["start_date"] = request.start_date
        if request.end_date:
            features["end_date"] = request.end_date

        # Add prediction type context
        features["prediction_type"] = request.prediction_type.value

        return features

    async def _run_chain(
        self,
        chain_models: list[str],
        initial_prediction: Prediction,
        request: PredictionRequest,
    ) -> list[dict[str, Any]]:
        """Run chained models sequentially."""
        results: list[dict[str, Any]] = []
        current_values = initial_prediction.values

        for model_name in chain_models:
            try:
                await self.engine.load_model(model_name)
                prediction = await self.engine.predict(
                    model_name=model_name,
                    inputs=current_values,
                )
                current_values = prediction.values
                results.append({
                    "model": model_name,
                    "values": prediction.values,
                    "confidence": prediction.confidence,
                })
            except Exception as exc:
                results.append({
                    "model": model_name,
                    "error": str(exc),
                })
                break

        return results

    async def _postprocess(
        self, prediction: Prediction, request: PredictionRequest
    ) -> Prediction:
        """Post-process the raw prediction result."""
        # Apply any output transformations based on prediction type
        return prediction

    async def _store_cache(
        self, request: PredictionRequest, prediction: Prediction
    ) -> None:
        """Store prediction result in the cache."""
        try:
            cache_key = self.cache.generate_key(
                model_name=request.model_name,
                inputs=request.inputs,
                prediction_type=request.prediction_type.value,
            )
            await self.cache.set(cache_key, prediction)
        except Exception as exc:
            logger.debug("cache_store_failed", error=str(exc))

    @staticmethod
    def _build_extent(request: PredictionRequest) -> SpatioTemporalExtent | None:
        """Build a SpatioTemporalExtent from the request."""
        if request.bbox is None:
            return None
        try:
            start = datetime.fromisoformat(request.start_date) if request.start_date else datetime.now(timezone.utc)
            end = datetime.fromisoformat(request.end_date) if request.end_date else datetime.now(timezone.utc)
            return SpatioTemporalExtent(
                bbox=request.bbox,
                start_time=start,
                end_time=end,
            )
        except Exception:
            return None
