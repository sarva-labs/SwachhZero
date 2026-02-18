"""Citizen science API endpoints for community contributions.

Provides REST endpoints for submitting environmental observations,
querying observations with filters, viewing leaderboards, validating
observations, and listing active campaigns.

Endpoints
---------
* ``POST /citizen/observations`` — submit an environmental observation
* ``GET  /citizen/observations`` — query observations with filters
* ``GET  /citizen/leaderboard`` — top contributors
* ``POST /citizen/validate`` — validate another user's observation
* ``GET  /citizen/campaigns`` — active citizen science campaigns
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger
from swachhzero.api.deps import PaginationParams, get_current_user, pagination_params

__all__ = ["router"]

logger = get_logger(__name__)
router = APIRouter(prefix="/citizen")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class ObservationType(str, Enum):
    """Types of citizen science observations."""

    AIR_QUALITY = "air_quality"
    WATER_QUALITY = "water_quality"
    BIODIVERSITY = "biodiversity"
    NOISE_LEVEL = "noise_level"
    WASTE = "waste"
    WEATHER = "weather"
    LAND_USE = "land_use"
    OTHER = "other"


class ValidationVerdict(str, Enum):
    """Validation verdicts for peer review."""

    CONFIRMED = "confirmed"
    UNCERTAIN = "uncertain"
    REJECTED = "rejected"


class CampaignStatus(str, Enum):
    """Campaign lifecycle status."""

    ACTIVE = "active"
    UPCOMING = "upcoming"
    COMPLETED = "completed"


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class ObservationSubmission(BaseModel):
    """Citizen science observation submission."""

    observation_type: ObservationType = Field(..., description="Type of observation")
    latitude: float = Field(..., ge=-90, le=90, description="Latitude (WGS84)")
    longitude: float = Field(..., ge=-180, le=180, description="Longitude (WGS84)")
    description: str = Field("", max_length=2000, description="Text description")
    measurements: dict[str, Any] = Field(
        default_factory=dict,
        description="Numeric measurements (e.g. {'pm25': 35.2, 'temperature_c': 28.5})",
    )
    media_urls: list[str] = Field(
        default_factory=list, max_length=5,
        description="URLs to attached photos/audio",
    )
    tags: list[str] = Field(default_factory=list, description="Searchable tags")
    campaign_id: str | None = Field(None, description="Associated campaign ID")


class ObservationResponse(BaseModel):
    """Observation detail response."""

    id: str
    observation_type: str
    latitude: float
    longitude: float
    description: str = ""
    measurements: dict[str, Any] = Field(default_factory=dict)
    media_urls: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    submitted_by: str
    validation_score: float = 0.0
    validation_count: int = 0
    status: str = "pending"  # pending, verified, rejected
    campaign_id: str | None = None
    created_at: str


class ValidateRequest(BaseModel):
    """Observation validation / peer-review request."""

    observation_id: str = Field(..., description="ID of observation to validate")
    verdict: ValidationVerdict = Field(..., description="Validation verdict")
    confidence: float = Field(0.8, ge=0.0, le=1.0, description="Reviewer confidence")
    comment: str = Field("", max_length=500, description="Optional review comment")


class ValidationResponse(BaseModel):
    """Validation result response."""

    validation_id: str
    observation_id: str
    verdict: str
    reviewer_id: str
    confidence: float
    comment: str = ""
    observation_new_score: float
    created_at: str


class LeaderboardEntry(BaseModel):
    """Leaderboard entry for a contributor."""

    rank: int
    user_id: str
    display_name: str
    total_observations: int
    verified_observations: int
    total_validations: int
    score: float
    badges: list[str] = Field(default_factory=list)


class Campaign(BaseModel):
    """Citizen science campaign."""

    id: str
    name: str
    description: str
    observation_type: str
    status: str
    region: str = "global"
    start_date: str
    end_date: str
    goal_observations: int
    current_observations: int = 0
    organizer: str = ""
    guidelines_url: str = ""


class PaginatedObservations(BaseModel):
    """Paginated observations response."""

    items: list[ObservationResponse] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    size: int = 20
    pages: int = 1


# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------

_observations: dict[str, dict[str, Any]] = {}
_validations: dict[str, list[dict[str, Any]]] = {}
_user_stats: dict[str, dict[str, int]] = {}

_campaigns: list[Campaign] = [
    Campaign(
        id="camp-aq-2024",
        name="Urban Air Quality Watch",
        description="Help map air quality across cities using portable sensors and observations.",
        observation_type="air_quality",
        status="active",
        region="global",
        start_date="2024-01-01",
        end_date="2024-12-31",
        goal_observations=10000,
        current_observations=3247,
        organizer="SwachhZero Foundation",
        guidelines_url="https://swachhzero.org/campaigns/air-quality",
    ),
    Campaign(
        id="camp-bio-2024",
        name="Biodiversity Blitz",
        description="Document species sightings to build a comprehensive biodiversity map.",
        observation_type="biodiversity",
        status="active",
        start_date="2024-03-01",
        end_date="2024-09-30",
        goal_observations=50000,
        current_observations=18432,
        organizer="SwachhZero Foundation",
    ),
    Campaign(
        id="camp-water-2024",
        name="River Health Monitor",
        description="Track water quality indicators across rivers and streams.",
        observation_type="water_quality",
        status="active",
        start_date="2024-04-01",
        end_date="2024-11-30",
        goal_observations=5000,
        current_observations=1823,
        organizer="SwachhZero Foundation",
    ),
    Campaign(
        id="camp-waste-2025",
        name="Plastic Pollution Tracker",
        description="Map and quantify plastic waste in coastal and urban areas.",
        observation_type="waste",
        status="upcoming",
        start_date="2025-01-01",
        end_date="2025-06-30",
        goal_observations=20000,
        organizer="SwachhZero Foundation",
    ),
]


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.post(
    "/observations",
    response_model=ObservationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Submit observation",
    description="Submit a geolocated environmental observation.",
)
async def submit_observation(
    request: ObservationSubmission,
    user: dict[str, Any] = Depends(get_current_user),
) -> ObservationResponse:
    """Submit a citizen science observation.

    Accepts geolocated environmental observations with optional
    measurements and media attachments.
    """
    obs_id = uuid4().hex[:12]
    user_id = user.get("user_id", "anonymous")
    now = datetime.now(timezone.utc).isoformat()

    observation = {
        "id": obs_id,
        "observation_type": request.observation_type.value,
        "latitude": request.latitude,
        "longitude": request.longitude,
        "description": request.description,
        "measurements": request.measurements,
        "media_urls": request.media_urls,
        "tags": request.tags,
        "submitted_by": user_id,
        "validation_score": 0.0,
        "validation_count": 0,
        "status": "pending",
        "campaign_id": request.campaign_id,
        "created_at": now,
    }
    _observations[obs_id] = observation
    _validations[obs_id] = []

    # Update user stats
    _update_user_stats(user_id, "observations")

    # Update campaign count if applicable
    if request.campaign_id:
        for camp in _campaigns:
            if camp.id == request.campaign_id:
                camp.current_observations += 1
                break

    logger.info(
        "observation_submitted",
        observation_id=obs_id,
        type=request.observation_type.value,
        user=user_id,
        lat=request.latitude,
        lon=request.longitude,
    )

    return ObservationResponse(**observation)


@router.get(
    "/observations",
    response_model=PaginatedObservations,
    summary="Query observations",
    description="Query citizen science observations with spatial and type filters.",
)
async def list_observations(
    observation_type: ObservationType | None = Query(None, description="Filter by type"),
    min_lat: float | None = Query(None, ge=-90, le=90),
    max_lat: float | None = Query(None, ge=-90, le=90),
    min_lon: float | None = Query(None, ge=-180, le=180),
    max_lon: float | None = Query(None, ge=-180, le=180),
    status_filter: str | None = Query(None, alias="status", description="Filter by status"),
    campaign_id: str | None = Query(None, description="Filter by campaign"),
    pagination: PaginationParams = Depends(pagination_params),
    user: dict[str, Any] = Depends(get_current_user),
) -> PaginatedObservations:
    """List citizen science observations with filters."""
    obs_list = list(_observations.values())

    if observation_type:
        obs_list = [o for o in obs_list if o["observation_type"] == observation_type.value]
    if status_filter:
        obs_list = [o for o in obs_list if o["status"] == status_filter]
    if campaign_id:
        obs_list = [o for o in obs_list if o.get("campaign_id") == campaign_id]

    # Spatial filter
    if all(v is not None for v in (min_lat, max_lat, min_lon, max_lon)):
        obs_list = [
            o for o in obs_list
            if min_lat <= o["latitude"] <= max_lat  # type: ignore[operator]
            and min_lon <= o["longitude"] <= max_lon  # type: ignore[operator]
        ]

    # Sort newest first
    obs_list.sort(key=lambda o: o.get("created_at", ""), reverse=True)

    total = len(obs_list)
    start = pagination.offset
    end = start + pagination.size
    page_items = obs_list[start:end]

    items = [ObservationResponse(**o) for o in page_items]

    return PaginatedObservations(
        items=items,
        total=total,
        page=pagination.page,
        size=pagination.size,
        pages=max(1, (total + pagination.size - 1) // pagination.size),
    )


@router.get(
    "/leaderboard",
    response_model=list[LeaderboardEntry],
    summary="Contributor leaderboard",
    description="Top citizen science contributors ranked by score.",
)
async def get_leaderboard(
    limit: int = Query(20, ge=1, le=100, description="Number of entries"),
    user: dict[str, Any] = Depends(get_current_user),
) -> list[LeaderboardEntry]:
    """Get citizen science contribution leaderboard."""
    # Build from user stats
    entries: list[LeaderboardEntry] = []
    for uid, stats in _user_stats.items():
        obs_count = stats.get("observations", 0)
        val_count = stats.get("validations", 0)
        verified = stats.get("verified", 0)
        score = obs_count * 10 + verified * 5 + val_count * 2

        badges: list[str] = []
        if obs_count >= 50:
            badges.append("prolific_observer")
        if val_count >= 20:
            badges.append("trusted_reviewer")
        if verified >= 10:
            badges.append("quality_contributor")

        entries.append(LeaderboardEntry(
            rank=0,
            user_id=uid,
            display_name=f"User {uid[:8]}",
            total_observations=obs_count,
            verified_observations=verified,
            total_validations=val_count,
            score=score,
            badges=badges,
        ))

    # Sort by score descending and assign ranks
    entries.sort(key=lambda e: e.score, reverse=True)
    for i, entry in enumerate(entries[:limit], 1):
        entry.rank = i

    logger.info("leaderboard_fetched", entries=len(entries[:limit]))
    return entries[:limit]


@router.post(
    "/validate",
    response_model=ValidationResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Validate observation",
    description="Peer-review and validate another user's observation.",
)
async def validate_observation(
    request: ValidateRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> ValidationResponse:
    """Validate/verify another user's observation.

    Allows peer review and quality scoring of submitted observations.
    Updates the observation's validation score based on aggregated reviews.
    """
    observation = _observations.get(request.observation_id)
    if observation is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Observation '{request.observation_id}' not found.",
        )

    reviewer_id = user.get("user_id", "anonymous")

    # Prevent self-validation
    if reviewer_id == observation["submitted_by"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot validate your own observation.",
        )

    validation_id = uuid4().hex[:12]
    now = datetime.now(timezone.utc).isoformat()

    validation = {
        "validation_id": validation_id,
        "observation_id": request.observation_id,
        "verdict": request.verdict.value,
        "reviewer_id": reviewer_id,
        "confidence": request.confidence,
        "comment": request.comment,
        "created_at": now,
    }

    _validations.setdefault(request.observation_id, []).append(validation)

    # Recalculate observation score
    new_score = _recalculate_score(request.observation_id)
    observation["validation_score"] = new_score
    observation["validation_count"] = len(_validations[request.observation_id])

    # Auto-verify if score is high enough
    if new_score >= 0.7 and observation["validation_count"] >= 3:
        observation["status"] = "verified"
        _update_user_stats(observation["submitted_by"], "verified")
    elif new_score <= 0.3 and observation["validation_count"] >= 3:
        observation["status"] = "rejected"

    _update_user_stats(reviewer_id, "validations")

    logger.info(
        "observation_validated",
        validation_id=validation_id,
        observation_id=request.observation_id,
        verdict=request.verdict.value,
        new_score=round(new_score, 3),
    )

    return ValidationResponse(
        validation_id=validation_id,
        observation_id=request.observation_id,
        verdict=request.verdict.value,
        reviewer_id=reviewer_id,
        confidence=request.confidence,
        comment=request.comment,
        observation_new_score=round(new_score, 3),
        created_at=now,
    )


@router.get(
    "/campaigns",
    response_model=list[Campaign],
    summary="Active campaigns",
    description="List active and upcoming citizen science campaigns.",
)
async def list_campaigns(
    campaign_status: CampaignStatus | None = Query(None, alias="status", description="Filter by status"),
    observation_type: ObservationType | None = Query(None, description="Filter by observation type"),
    user: dict[str, Any] = Depends(get_current_user),
) -> list[Campaign]:
    """List active citizen science campaigns."""
    campaigns = list(_campaigns)

    if campaign_status:
        campaigns = [c for c in campaigns if c.status == campaign_status.value]
    if observation_type:
        campaigns = [c for c in campaigns if c.observation_type == observation_type.value]

    logger.info("list_campaigns", count=len(campaigns), status=campaign_status)
    return campaigns


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _update_user_stats(user_id: str, stat_key: str) -> None:
    """Increment a user statistic counter."""
    if user_id not in _user_stats:
        _user_stats[user_id] = {}
    _user_stats[user_id][stat_key] = _user_stats[user_id].get(stat_key, 0) + 1


def _recalculate_score(observation_id: str) -> float:
    """Recalculate validation score from all reviews.

    Score is a weighted average of verdicts (confirmed=1.0, uncertain=0.5,
    rejected=0.0), weighted by reviewer confidence.
    """
    reviews = _validations.get(observation_id, [])
    if not reviews:
        return 0.0

    verdict_values = {
        "confirmed": 1.0,
        "uncertain": 0.5,
        "rejected": 0.0,
    }

    total_weight = 0.0
    weighted_sum = 0.0
    for review in reviews:
        confidence = review.get("confidence", 0.5)
        verdict_val = verdict_values.get(review.get("verdict", "uncertain"), 0.5)
        weighted_sum += verdict_val * confidence
        total_weight += confidence

    return weighted_sum / total_weight if total_weight > 0 else 0.0
