"""Scenario simulation API endpoints for what-if analysis.

Provides REST endpoints for running climate/policy scenario simulations,
retrieving results, listing templates, and comparing outcomes.

Endpoints
---------
* ``POST /scenarios/simulate`` — run a scenario simulation
* ``GET  /scenarios/{scenario_id}`` — get simulation results
* ``GET  /scenarios/templates`` — list available scenario templates
* ``POST /scenarios/compare`` — compare multiple scenario outcomes
"""

from __future__ import annotations

import random
import time
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger
from swachhzero.api.deps import PaginationParams, get_current_user, pagination_params

__all__ = ["router"]

logger = get_logger(__name__)
router = APIRouter(prefix="/scenarios")


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ScenarioParameter(BaseModel):
    """A single adjustable scenario parameter."""

    name: str
    value: float
    unit: str = ""
    min_value: float | None = None
    max_value: float | None = None
    description: str = ""


class SimulateRequest(BaseModel):
    """Scenario simulation request."""

    name: str = Field(..., description="Scenario name")
    template: str | None = Field(None, description="Template to base scenario on")
    description: str = Field("", description="Free-text description")
    parameters: list[ScenarioParameter] = Field(
        default_factory=list, description="Adjustable scenario parameters"
    )
    region: str = Field("global", description="Geographic region or country code")
    time_horizon_years: int = Field(30, ge=1, le=100, description="Simulation horizon")
    baseline_year: int = Field(2024, ge=1990, le=2030, description="Baseline year")
    config: dict[str, Any] = Field(default_factory=dict, description="Extra simulation config")


class TimeSeriesPoint(BaseModel):
    """Single point in a time-series projection."""

    year: int
    value: float
    lower_bound: float | None = None
    upper_bound: float | None = None


class ScenarioOutcome(BaseModel):
    """Outcome metric with projected time series."""

    metric: str
    unit: str
    time_series: list[TimeSeriesPoint] = Field(default_factory=list)
    final_value: float = 0.0
    change_from_baseline: float = 0.0
    description: str = ""


class ScenarioResult(BaseModel):
    """Full scenario simulation result."""

    scenario_id: str
    name: str
    template: str | None = None
    description: str = ""
    status: str = "completed"
    region: str = "global"
    baseline_year: int = 2024
    time_horizon_years: int = 30
    parameters: list[ScenarioParameter] = Field(default_factory=list)
    outcomes: list[ScenarioOutcome] = Field(default_factory=list)
    summary: str = ""
    processing_time_ms: float = 0.0
    created_at: str = ""


class ScenarioTemplate(BaseModel):
    """Pre-defined scenario template."""

    id: str
    name: str
    description: str
    category: str
    default_parameters: list[ScenarioParameter] = Field(default_factory=list)
    expected_outcomes: list[str] = Field(default_factory=list)


class CompareRequest(BaseModel):
    """Request to compare multiple scenarios."""

    scenario_ids: list[str] = Field(
        ..., min_length=2, max_length=10,
        description="IDs of scenarios to compare",
    )
    metrics: list[str] | None = Field(
        None, description="Specific metrics to compare (all if omitted)"
    )


class ComparisonResult(BaseModel):
    """Multi-scenario comparison result."""

    scenarios: list[dict[str, Any]] = Field(default_factory=list)
    metrics_compared: list[str] = Field(default_factory=list)
    rankings: dict[str, list[str]] = Field(default_factory=dict)
    summary: str = ""


# ---------------------------------------------------------------------------
# In-memory store & templates
# ---------------------------------------------------------------------------

_scenarios: dict[str, dict[str, Any]] = {}

_templates: list[ScenarioTemplate] = [
    ScenarioTemplate(
        id="net_zero_2050",
        name="Net Zero by 2050",
        description="Aggressive decarbonisation pathway reaching net-zero emissions by 2050.",
        category="climate",
        default_parameters=[
            ScenarioParameter(name="carbon_tax_usd", value=150.0, unit="USD/tCO2", min_value=50, max_value=300),
            ScenarioParameter(name="renewable_share_pct", value=90.0, unit="%", min_value=50, max_value=100),
            ScenarioParameter(name="forest_restoration_mha", value=350.0, unit="Mha", min_value=100, max_value=500),
            ScenarioParameter(name="ev_adoption_pct", value=95.0, unit="%", min_value=40, max_value=100),
        ],
        expected_outcomes=["temperature_anomaly", "co2_concentration", "sea_level_rise"],
    ),
    ScenarioTemplate(
        id="business_as_usual",
        name="Business as Usual",
        description="Current policies and trends continue without significant new climate action.",
        category="climate",
        default_parameters=[
            ScenarioParameter(name="carbon_tax_usd", value=0.0, unit="USD/tCO2"),
            ScenarioParameter(name="renewable_share_pct", value=35.0, unit="%"),
            ScenarioParameter(name="forest_restoration_mha", value=50.0, unit="Mha"),
            ScenarioParameter(name="ev_adoption_pct", value=30.0, unit="%"),
        ],
        expected_outcomes=["temperature_anomaly", "co2_concentration", "sea_level_rise"],
    ),
    ScenarioTemplate(
        id="rapid_transition",
        name="Rapid Transition",
        description="Accelerated technology deployment and policy action starting immediately.",
        category="climate",
        default_parameters=[
            ScenarioParameter(name="carbon_tax_usd", value=250.0, unit="USD/tCO2"),
            ScenarioParameter(name="renewable_share_pct", value=95.0, unit="%"),
            ScenarioParameter(name="forest_restoration_mha", value=500.0, unit="Mha"),
            ScenarioParameter(name="ev_adoption_pct", value=100.0, unit="%"),
        ],
        expected_outcomes=["temperature_anomaly", "co2_concentration", "sea_level_rise", "biodiversity_index"],
    ),
    ScenarioTemplate(
        id="delayed_action",
        name="Delayed Action",
        description="Significant climate action delayed until 2035, then rapid catch-up.",
        category="climate",
        default_parameters=[
            ScenarioParameter(name="carbon_tax_usd", value=50.0, unit="USD/tCO2"),
            ScenarioParameter(name="renewable_share_pct", value=45.0, unit="%"),
            ScenarioParameter(name="delay_years", value=10.0, unit="years"),
            ScenarioParameter(name="catchup_rate_multiplier", value=2.5, unit="x"),
        ],
        expected_outcomes=["temperature_anomaly", "co2_concentration", "economic_cost"],
    ),
]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/simulate",
    response_model=ScenarioResult,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Run scenario simulation",
    description="Execute a climate/policy scenario simulation.",
)
async def simulate_scenario(
    request: SimulateRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> ScenarioResult:
    """Run a climate/policy scenario simulation.

    Accepts scenario parameters and returns projected outcomes over
    the specified time horizon.
    """
    start = time.perf_counter()
    scenario_id = uuid4().hex[:12]
    now = datetime.now(timezone.utc).isoformat()

    # Merge template defaults if specified
    params = list(request.parameters)
    if request.template:
        template = _find_template(request.template)
        if template:
            existing_names = {p.name for p in params}
            for tp in template.default_parameters:
                if tp.name not in existing_names:
                    params.append(tp)

    # Simulate outcomes
    outcomes = _generate_outcomes(params, request.time_horizon_years, request.baseline_year)
    processing_time = (time.perf_counter() - start) * 1000

    summary = _generate_summary(request.name, outcomes)

    result_data = {
        "scenario_id": scenario_id,
        "name": request.name,
        "template": request.template,
        "description": request.description,
        "status": "completed",
        "region": request.region,
        "baseline_year": request.baseline_year,
        "time_horizon_years": request.time_horizon_years,
        "parameters": [p.model_dump() for p in params],
        "outcomes": [o.model_dump() for o in outcomes],
        "summary": summary,
        "processing_time_ms": round(processing_time, 2),
        "created_at": now,
        "submitted_by": user.get("user_id", "unknown"),
    }
    _scenarios[scenario_id] = result_data

    logger.info(
        "scenario_simulated",
        scenario_id=scenario_id,
        name=request.name,
        template=request.template,
        processing_ms=round(processing_time, 2),
    )

    return ScenarioResult(**{k: v for k, v in result_data.items() if k != "submitted_by"})


@router.get(
    "/templates",
    response_model=list[ScenarioTemplate],
    summary="List scenario templates",
    description="Returns available pre-defined scenario templates.",
)
async def list_templates(
    category: str | None = Query(None, description="Filter by category"),
    user: dict[str, Any] = Depends(get_current_user),
) -> list[ScenarioTemplate]:
    """List available scenario templates."""
    templates = list(_templates)
    if category:
        templates = [t for t in templates if t.category == category]
    logger.info("list_templates", count=len(templates), category=category)
    return templates


@router.get(
    "/{scenario_id}",
    response_model=ScenarioResult,
    summary="Get scenario results",
)
async def get_scenario(
    scenario_id: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> ScenarioResult:
    """Retrieve simulation results for a specific scenario."""
    data = _scenarios.get(scenario_id)
    if data is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Scenario '{scenario_id}' not found.",
        )
    logger.info("get_scenario", scenario_id=scenario_id)
    return ScenarioResult(**{k: v for k, v in data.items() if k != "submitted_by"})


@router.post(
    "/compare",
    response_model=ComparisonResult,
    summary="Compare scenarios",
    description="Compare outcomes across multiple scenario simulations.",
)
async def compare_scenarios(
    request: CompareRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> ComparisonResult:
    """Compare multiple scenario outcomes side-by-side.

    Returns rankings for each metric showing which scenario
    performs best.
    """
    scenarios_data: list[dict[str, Any]] = []
    for sid in request.scenario_ids:
        data = _scenarios.get(sid)
        if data is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Scenario '{sid}' not found.",
            )
        scenarios_data.append(data)

    # Collect all metrics
    all_metrics: set[str] = set()
    for s in scenarios_data:
        for outcome in s.get("outcomes", []):
            metric = outcome.get("metric", outcome) if isinstance(outcome, dict) else outcome.metric
            all_metrics.add(metric)

    if request.metrics:
        all_metrics = all_metrics & set(request.metrics)

    # Build comparison
    rankings: dict[str, list[str]] = {}
    for metric in sorted(all_metrics):
        values: list[tuple[str, float]] = []
        for s in scenarios_data:
            for o in s.get("outcomes", []):
                o_metric = o.get("metric") if isinstance(o, dict) else o.metric
                if o_metric == metric:
                    final_val = o.get("final_value", 0.0) if isinstance(o, dict) else o.final_value
                    values.append((s["scenario_id"], final_val))
        # Lower is typically better for climate metrics
        values.sort(key=lambda x: x[1])
        rankings[metric] = [v[0] for v in values]

    summary_parts = [
        f"Compared {len(scenarios_data)} scenarios across {len(all_metrics)} metrics."
    ]

    logger.info(
        "scenarios_compared",
        scenario_ids=request.scenario_ids,
        metrics=len(all_metrics),
    )

    return ComparisonResult(
        scenarios=[
            {"scenario_id": s["scenario_id"], "name": s["name"]}
            for s in scenarios_data
        ],
        metrics_compared=sorted(all_metrics),
        rankings=rankings,
        summary=" ".join(summary_parts),
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_template(template_id: str) -> ScenarioTemplate | None:
    """Find a template by ID."""
    for t in _templates:
        if t.id == template_id:
            return t
    return None


def _generate_outcomes(
    params: list[ScenarioParameter],
    horizon: int,
    baseline: int,
) -> list[ScenarioOutcome]:
    """Generate simulated scenario outcomes.

    Production: replaced by actual scenario simulation engine.
    """
    carbon_tax = next((p.value for p in params if p.name == "carbon_tax_usd"), 0)
    renewable_share = next((p.value for p in params if p.name == "renewable_share_pct"), 30)

    # Temperature anomaly projection
    temp_baseline = 1.1
    temp_sensitivity = max(0.1, 3.0 - carbon_tax / 100 - renewable_share / 100)
    temp_series = []
    for year_offset in range(0, horizon + 1, 5):
        year = baseline + year_offset
        progress = year_offset / max(horizon, 1)
        anomaly = temp_baseline + temp_sensitivity * progress + random.gauss(0, 0.05)
        temp_series.append(TimeSeriesPoint(
            year=year,
            value=round(anomaly, 2),
            lower_bound=round(anomaly - 0.3, 2),
            upper_bound=round(anomaly + 0.3, 2),
        ))

    # CO2 concentration
    co2_baseline = 420.0
    co2_rate = max(0.5, 2.5 - carbon_tax / 150)
    co2_series = []
    for year_offset in range(0, horizon + 1, 5):
        year = baseline + year_offset
        co2 = co2_baseline + co2_rate * year_offset + random.gauss(0, 1)
        co2_series.append(TimeSeriesPoint(
            year=year, value=round(co2, 1),
            lower_bound=round(co2 - 5, 1), upper_bound=round(co2 + 5, 1),
        ))

    # Sea level rise
    slr_baseline = 0.0
    slr_rate = max(1.0, 5.0 - renewable_share / 30)
    slr_series = []
    for year_offset in range(0, horizon + 1, 5):
        year = baseline + year_offset
        slr = slr_baseline + slr_rate * year_offset + random.gauss(0, 0.5)
        slr_series.append(TimeSeriesPoint(
            year=year, value=round(slr, 1),
            lower_bound=round(max(0, slr - 2), 1), upper_bound=round(slr + 2, 1),
        ))

    return [
        ScenarioOutcome(
            metric="temperature_anomaly",
            unit="°C above pre-industrial",
            time_series=temp_series,
            final_value=temp_series[-1].value if temp_series else 0.0,
            change_from_baseline=round((temp_series[-1].value - temp_baseline) if temp_series else 0.0, 2),
            description="Global mean surface temperature anomaly",
        ),
        ScenarioOutcome(
            metric="co2_concentration",
            unit="ppm",
            time_series=co2_series,
            final_value=co2_series[-1].value if co2_series else 0.0,
            change_from_baseline=round((co2_series[-1].value - co2_baseline) if co2_series else 0.0, 1),
            description="Atmospheric CO₂ concentration",
        ),
        ScenarioOutcome(
            metric="sea_level_rise",
            unit="cm",
            time_series=slr_series,
            final_value=slr_series[-1].value if slr_series else 0.0,
            change_from_baseline=round(slr_series[-1].value if slr_series else 0.0, 1),
            description="Cumulative sea level rise from baseline year",
        ),
    ]


def _generate_summary(name: str, outcomes: list[ScenarioOutcome]) -> str:
    """Generate a human-readable summary of scenario results."""
    parts = [f"Scenario '{name}' projects:"]
    for o in outcomes:
        parts.append(f"  • {o.description}: {o.final_value} {o.unit} (Δ {o.change_from_baseline:+})")
    return "\n".join(parts)
