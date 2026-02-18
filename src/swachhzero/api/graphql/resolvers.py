"""GraphQL resolvers for data queries and mutations.

Implements resolver functions for all GraphQL operations including
data source queries, prediction submission, scenario lookup, and
observation management.

Functions
---------
* :func:`resolve_data_sources` — list data sources
* :func:`resolve_predictions` — list predictions
* :func:`resolve_scenario` — get scenario by ID
* :func:`resolve_observations` — list observations
* :func:`resolve_submit_prediction` — mutation: submit prediction
* :func:`resolve_submit_observation` — mutation: submit observation
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from swachhzero.core.logging import get_logger
from swachhzero.api.graphql.types import (
    GQLCampaign,
    GQLDataSource,
    GQLModelInfo,
    GQLObservation,
    GQLPrediction,
    GQLScenario,
    GQLScenarioOutcome,
)

__all__ = [
    "resolve_campaigns",
    "resolve_data_sources",
    "resolve_models",
    "resolve_observations",
    "resolve_predictions",
    "resolve_scenario",
    "resolve_submit_observation",
    "resolve_submit_prediction",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Query resolvers
# ---------------------------------------------------------------------------

async def resolve_data_sources(
    modality: str | None = None,
    limit: int = 20,
) -> list[GQLDataSource]:
    """Resolve data sources query.

    Reads from the REST route's in-memory store for consistency.

    Args:
        modality: Optional filter by data modality.
        limit: Maximum results to return.

    Returns:
        List of :class:`GQLDataSource` instances.
    """
    try:
        from swachhzero.api.routes.data import _data_sources, _seed_demo_sources

        _seed_demo_sources()
        sources = list(_data_sources.values())
        if modality:
            sources = [s for s in sources if s.modality.value == modality]

        results: list[GQLDataSource] = []
        for s in sources[:limit]:
            results.append(GQLDataSource(
                id=str(s.id),
                name=s.name,
                modality=s.modality.value,
                provider=s.provider,
                url=s.url,
                description=s.description,
                update_frequency=s.update_frequency,
                license=s.license,
                created_at=s.created_at.isoformat(),
            ))
        logger.info("gql_resolve_data_sources", count=len(results), modality=modality)
        return results
    except Exception as exc:
        logger.error("gql_resolve_data_sources_error", error=str(exc))
        return []


async def resolve_predictions(
    prediction_type: str | None = None,
    model_name: str | None = None,
    limit: int = 20,
) -> list[GQLPrediction]:
    """Resolve predictions query.

    Args:
        prediction_type: Optional filter by prediction type.
        model_name: Optional filter by model name.
        limit: Maximum results to return.

    Returns:
        List of :class:`GQLPrediction` instances.
    """
    try:
        from swachhzero.api.routes.predictions import _predictions

        preds = list(_predictions.values())
        if prediction_type:
            preds = [p for p in preds if p.get("prediction_type") == prediction_type]
        if model_name:
            preds = [p for p in preds if p.get("model_name") == model_name]

        # Sort newest first
        preds.sort(key=lambda p: p.get("created_at", ""), reverse=True)

        results: list[GQLPrediction] = []
        for p in preds[:limit]:
            results.append(GQLPrediction(
                prediction_id=p["prediction_id"],
                model_name=p["model_name"],
                model_version=p.get("model_version", ""),
                prediction_type=p.get("prediction_type", ""),
                status=p.get("status", "unknown"),
                confidence=p.get("confidence", 0.0),
                processing_time_ms=p.get("processing_time_ms"),
                created_at=p.get("created_at", ""),
                completed_at=p.get("completed_at"),
            ))
        logger.info("gql_resolve_predictions", count=len(results))
        return results
    except Exception as exc:
        logger.error("gql_resolve_predictions_error", error=str(exc))
        return []


async def resolve_models() -> list[GQLModelInfo]:
    """Resolve available models query.

    Returns:
        List of :class:`GQLModelInfo` instances.
    """
    try:
        from swachhzero.api.routes.predictions import _available_models

        return [
            GQLModelInfo(
                name=m.name,
                version=m.version,
                family=m.family,
                prediction_types=m.prediction_types,
                description=m.description,
                status=m.status,
            )
            for m in _available_models
        ]
    except Exception as exc:
        logger.error("gql_resolve_models_error", error=str(exc))
        return []


async def resolve_scenario(scenario_id: str) -> GQLScenario | None:
    """Resolve a single scenario by ID.

    Args:
        scenario_id: Scenario identifier.

    Returns:
        :class:`GQLScenario` or ``None`` if not found.
    """
    try:
        from swachhzero.api.routes.scenarios import _scenarios

        data = _scenarios.get(scenario_id)
        if data is None:
            return None

        return GQLScenario(
            scenario_id=data["scenario_id"],
            name=data["name"],
            template=data.get("template"),
            description=data.get("description", ""),
            status=data.get("status", "unknown"),
            region=data.get("region", "global"),
            baseline_year=data.get("baseline_year", 2024),
            time_horizon_years=data.get("time_horizon_years", 30),
            summary=data.get("summary", ""),
            processing_time_ms=data.get("processing_time_ms", 0.0),
            created_at=data.get("created_at", ""),
        )
    except Exception as exc:
        logger.error("gql_resolve_scenario_error", error=str(exc))
        return None


async def resolve_observations(
    observation_type: str | None = None,
    limit: int = 20,
) -> list[GQLObservation]:
    """Resolve observations query.

    Args:
        observation_type: Optional filter by type.
        limit: Maximum results.

    Returns:
        List of :class:`GQLObservation` instances.
    """
    try:
        from swachhzero.api.routes.citizen import _observations

        obs_list = list(_observations.values())
        if observation_type:
            obs_list = [o for o in obs_list if o["observation_type"] == observation_type]

        obs_list.sort(key=lambda o: o.get("created_at", ""), reverse=True)

        return [
            GQLObservation(
                id=o["id"],
                observation_type=o["observation_type"],
                latitude=o["latitude"],
                longitude=o["longitude"],
                description=o.get("description", ""),
                submitted_by=o.get("submitted_by", ""),
                validation_score=o.get("validation_score", 0.0),
                validation_count=o.get("validation_count", 0),
                status=o.get("status", "pending"),
                campaign_id=o.get("campaign_id"),
                created_at=o.get("created_at", ""),
            )
            for o in obs_list[:limit]
        ]
    except Exception as exc:
        logger.error("gql_resolve_observations_error", error=str(exc))
        return []


async def resolve_campaigns(
    status_filter: str | None = None,
) -> list[GQLCampaign]:
    """Resolve campaigns query.

    Args:
        status_filter: Optional filter by campaign status.

    Returns:
        List of :class:`GQLCampaign` instances.
    """
    try:
        from swachhzero.api.routes.citizen import _campaigns

        campaigns = list(_campaigns)
        if status_filter:
            campaigns = [c for c in campaigns if c.status == status_filter]

        return [
            GQLCampaign(
                id=c.id,
                name=c.name,
                description=c.description,
                observation_type=c.observation_type,
                status=c.status,
                region=c.region,
                start_date=c.start_date,
                end_date=c.end_date,
                goal_observations=c.goal_observations,
                current_observations=c.current_observations,
            )
            for c in campaigns
        ]
    except Exception as exc:
        logger.error("gql_resolve_campaigns_error", error=str(exc))
        return []


# ---------------------------------------------------------------------------
# Mutation resolvers
# ---------------------------------------------------------------------------

async def resolve_submit_prediction(
    model_name: str,
    prediction_type: str,
    bbox: list[float] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> GQLPrediction:
    """Mutation resolver: submit a prediction request.

    Creates a prediction via the REST route's internal store.

    Args:
        model_name: Model name to use.
        prediction_type: Type of prediction.
        bbox: Optional bounding box.
        start_date: Optional start date.
        end_date: Optional end date.

    Returns:
        Created :class:`GQLPrediction`.
    """
    prediction_id = uuid4().hex[:16]
    now = datetime.now(timezone.utc).isoformat()

    try:
        from swachhzero.api.routes.predictions import _predictions, _simulate_prediction
        from swachhzero.core.types import PredictionType

        ptype = PredictionType(prediction_type)
        values = _simulate_prediction(ptype, {"bbox": bbox})

        result = {
            "prediction_id": prediction_id,
            "model_name": model_name,
            "model_version": "latest",
            "prediction_type": prediction_type,
            "status": "completed",
            "values": values,
            "confidence": 0.82,
            "interpretability": {},
            "processing_time_ms": 12.5,
            "created_at": now,
            "completed_at": now,
        }
        _predictions[prediction_id] = result
    except Exception as exc:
        logger.error("gql_submit_prediction_error", error=str(exc))
        return GQLPrediction(
            prediction_id=prediction_id,
            model_name=model_name,
            prediction_type=prediction_type,
            status="failed",
            created_at=now,
        )

    logger.info("gql_prediction_submitted", prediction_id=prediction_id, model=model_name)
    return GQLPrediction(
        prediction_id=prediction_id,
        model_name=model_name,
        model_version="latest",
        prediction_type=prediction_type,
        status="completed",
        confidence=0.82,
        processing_time_ms=12.5,
        created_at=now,
        completed_at=now,
    )


async def resolve_submit_observation(
    observation_type: str,
    latitude: float,
    longitude: float,
    description: str = "",
    campaign_id: str | None = None,
) -> GQLObservation:
    """Mutation resolver: submit a citizen science observation.

    Args:
        observation_type: Type of observation.
        latitude: WGS84 latitude.
        longitude: WGS84 longitude.
        description: Free-text description.
        campaign_id: Optional campaign ID.

    Returns:
        Created :class:`GQLObservation`.
    """
    obs_id = uuid4().hex[:12]
    now = datetime.now(timezone.utc).isoformat()

    try:
        from swachhzero.api.routes.citizen import _observations

        observation = {
            "id": obs_id,
            "observation_type": observation_type,
            "latitude": latitude,
            "longitude": longitude,
            "description": description,
            "measurements": {},
            "media_urls": [],
            "tags": [],
            "submitted_by": "graphql_user",
            "validation_score": 0.0,
            "validation_count": 0,
            "status": "pending",
            "campaign_id": campaign_id,
            "created_at": now,
        }
        _observations[obs_id] = observation
    except Exception as exc:
        logger.error("gql_submit_observation_error", error=str(exc))

    logger.info("gql_observation_submitted", observation_id=obs_id, type=observation_type)
    return GQLObservation(
        id=obs_id,
        observation_type=observation_type,
        latitude=latitude,
        longitude=longitude,
        description=description,
        submitted_by="graphql_user",
        status="pending",
        campaign_id=campaign_id,
        created_at=now,
    )
