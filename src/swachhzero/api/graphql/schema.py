"""GraphQL schema definition for the SwachhZero API.

Provides the unified GraphQL schema combining all query and mutation
types. Uses strawberry-graphql when available; otherwise exposes a
simple REST-backed GraphQL endpoint via Starlette.

Attributes
----------
* ``graphql_app`` — FastAPI-mountable router (``None`` if unavailable)
* ``schema`` — strawberry schema object (``None`` if unavailable)
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from swachhzero.api.graphql.resolvers import (
    resolve_campaigns,
    resolve_data_sources,
    resolve_models,
    resolve_observations,
    resolve_predictions,
    resolve_scenario,
    resolve_submit_observation,
    resolve_submit_prediction,
)
from swachhzero.api.graphql.types import (
    GQLCampaign,
    GQLDataSource,
    GQLModelInfo,
    GQLObservation,
    GQLPrediction,
    GQLScenario,
)
from swachhzero.core.logging import get_logger

__all__ = ["graphql_app", "schema"]

logger = get_logger(__name__)

schema: Any = None
graphql_app: APIRouter | None = None

# ---------------------------------------------------------------------------
# Try native strawberry schema
# ---------------------------------------------------------------------------

try:
    import strawberry
    from strawberry.fastapi import GraphQLRouter

    @strawberry.type
    class Query:
        """Root GraphQL query type for SwachhZero."""

        @strawberry.field(description="List registered data sources")
        async def data_sources(
            self,
            modality: str | None = None,
            limit: int = 20,
        ) -> list[GQLDataSource]:
            return await resolve_data_sources(modality, limit)

        @strawberry.field(description="List prediction results")
        async def predictions(
            self,
            prediction_type: str | None = None,
            model_name: str | None = None,
            limit: int = 20,
        ) -> list[GQLPrediction]:
            return await resolve_predictions(prediction_type, model_name, limit)

        @strawberry.field(description="List available ML models")
        async def models(self) -> list[GQLModelInfo]:
            return await resolve_models()

        @strawberry.field(description="Get scenario simulation by ID")
        async def scenario(self, scenario_id: str) -> GQLScenario | None:
            return await resolve_scenario(scenario_id)

        @strawberry.field(description="List citizen science observations")
        async def observations(
            self,
            observation_type: str | None = None,
            limit: int = 20,
        ) -> list[GQLObservation]:
            return await resolve_observations(observation_type, limit)

        @strawberry.field(description="List citizen science campaigns")
        async def campaigns(
            self,
            status: str | None = None,
        ) -> list[GQLCampaign]:
            return await resolve_campaigns(status)

    @strawberry.type
    class Mutation:
        """Root GraphQL mutation type for SwachhZero."""

        @strawberry.mutation(description="Submit a prediction request")
        async def submit_prediction(
            self,
            model_name: str,
            prediction_type: str,
            bbox: list[float] | None = None,
            start_date: str | None = None,
            end_date: str | None = None,
        ) -> GQLPrediction:
            return await resolve_submit_prediction(
                model_name, prediction_type, bbox, start_date, end_date
            )

        @strawberry.mutation(description="Submit a citizen observation")
        async def submit_observation(
            self,
            observation_type: str,
            latitude: float,
            longitude: float,
            description: str = "",
            campaign_id: str | None = None,
        ) -> GQLObservation:
            return await resolve_submit_observation(
                observation_type, latitude, longitude, description, campaign_id
            )

    schema = strawberry.Schema(query=Query, mutation=Mutation)
    graphql_app = GraphQLRouter(schema)  # type: ignore[assignment]

    logger.info("graphql_schema_created", backend="strawberry")

except ImportError:
    # Strawberry not installed — provide a lightweight REST-based GraphQL endpoint
    logger.info("graphql_fallback_mode", reason="strawberry-graphql not installed")

    _router = APIRouter()

    @_router.post(
        "",
        summary="GraphQL endpoint (fallback)",
        description="Simplified GraphQL endpoint without strawberry-graphql.",
    )
    async def graphql_fallback(request: Request) -> JSONResponse:
        """Lightweight GraphQL handler for when strawberry is not installed.

        Supports a subset of queries by dispatching to the resolver functions
        based on the operation name in the request body.
        """
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={"errors": [{"message": "Invalid JSON body"}]},
            )

        query_str: str = body.get("query", "")
        variables: dict[str, Any] = body.get("variables", {})

        # Simple dispatcher based on query content
        data: dict[str, Any] = {}
        errors: list[dict[str, str]] = []

        try:
            if "dataSources" in query_str or "data_sources" in query_str:
                sources = await resolve_data_sources(
                    modality=variables.get("modality"),
                    limit=variables.get("limit", 20),
                )
                data["dataSources"] = [_to_dict(s) for s in sources]

            if "predictions" in query_str:
                preds = await resolve_predictions(
                    prediction_type=variables.get("predictionType"),
                    model_name=variables.get("modelName"),
                    limit=variables.get("limit", 20),
                )
                data["predictions"] = [_to_dict(p) for p in preds]

            if "models" in query_str:
                models = await resolve_models()
                data["models"] = [_to_dict(m) for m in models]

            if "scenario" in query_str:
                sid = variables.get("scenarioId", "")
                scenario = await resolve_scenario(sid)
                data["scenario"] = _to_dict(scenario) if scenario else None

            if "observations" in query_str:
                obs = await resolve_observations(
                    observation_type=variables.get("observationType"),
                    limit=variables.get("limit", 20),
                )
                data["observations"] = [_to_dict(o) for o in obs]

            if "campaigns" in query_str:
                camps = await resolve_campaigns(
                    status_filter=variables.get("status"),
                )
                data["campaigns"] = [_to_dict(c) for c in camps]

            # Mutations
            if "submitPrediction" in query_str or "submit_prediction" in query_str:
                pred = await resolve_submit_prediction(
                    model_name=variables.get("modelName", ""),
                    prediction_type=variables.get("predictionType", ""),
                    bbox=variables.get("bbox"),
                    start_date=variables.get("startDate"),
                    end_date=variables.get("endDate"),
                )
                data["submitPrediction"] = _to_dict(pred)

            if "submitObservation" in query_str or "submit_observation" in query_str:
                obs = await resolve_submit_observation(
                    observation_type=variables.get("observationType", ""),
                    latitude=variables.get("latitude", 0.0),
                    longitude=variables.get("longitude", 0.0),
                    description=variables.get("description", ""),
                    campaign_id=variables.get("campaignId"),
                )
                data["submitObservation"] = _to_dict(obs)

            if not data:
                errors.append({"message": "No recognized query fields found."})

        except Exception as exc:
            logger.exception("graphql_fallback_error")
            errors.append({"message": str(exc)})

        response: dict[str, Any] = {"data": data}
        if errors:
            response["errors"] = errors

        return JSONResponse(content=response)

    @_router.get(
        "",
        summary="GraphQL introspection info",
        description="Returns basic schema information.",
    )
    async def graphql_info() -> JSONResponse:
        """Return basic schema info for the fallback GraphQL endpoint."""
        return JSONResponse(content={
            "message": "SwachhZero GraphQL API (fallback mode)",
            "note": "Install strawberry-graphql for full GraphQL support.",
            "queries": [
                "dataSources", "predictions", "models",
                "scenario", "observations", "campaigns",
            ],
            "mutations": ["submitPrediction", "submitObservation"],
        })

    graphql_app = _router


def _to_dict(obj: Any) -> dict[str, Any]:
    """Convert a dataclass or object to a dictionary."""
    if obj is None:
        return {}
    if hasattr(obj, "__dataclass_fields__"):
        from dataclasses import asdict
        return asdict(obj)
    if hasattr(obj, "__dict__"):
        return {k: v for k, v in obj.__dict__.items() if not k.startswith("_")}
    return {}
