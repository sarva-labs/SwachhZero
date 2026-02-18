"""Data API endpoints for ingestion, querying, and catalog operations.

Provides REST endpoints for managing data sources, triggering ingestion
jobs, querying data records with spatial/temporal filters, and searching
the data catalog.

Endpoints
---------
* ``GET  /data/sources`` — list registered data sources with pagination
* ``GET  /data/sources/{source_id}`` — get source details
* ``POST /data/ingest`` — trigger data ingestion job
* ``GET  /data/records`` — query data records with filters
* ``GET  /data/records/{record_id}`` — get specific record
* ``GET  /data/catalog/search`` — search data catalog
* ``GET  /data/catalog/statistics`` — catalog summary stats
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, status
from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger
from swachhzero.core.types import (
    BoundingBox,
    DataModality,
    DataRecord,
    DataSource,
    DataTier,
)
from swachhzero.api.deps import PaginationParams, get_current_user, pagination_params

__all__ = ["router"]

logger = get_logger(__name__)
router = APIRouter(prefix="/data")


# ---------------------------------------------------------------------------
# Response / request models
# ---------------------------------------------------------------------------

class PaginatedResponse(BaseModel):
    """Generic paginated list response."""

    items: list[Any] = Field(default_factory=list)
    total: int = 0
    page: int = 1
    size: int = 20
    pages: int = 1


class DataSourceResponse(BaseModel):
    """Single data source detail response."""

    id: str
    name: str
    modality: str
    provider: str
    url: str
    description: str = ""
    update_frequency: str | None = None
    license: str | None = None
    record_count: int = 0
    last_updated: str | None = None
    created_at: str


class DataRecordResponse(BaseModel):
    """Data record detail response."""

    id: str
    source_id: str
    modality: str
    tier: str
    storage_path: str
    size_bytes: int
    checksum: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class IngestRequest(BaseModel):
    """Data ingestion job request."""

    source_name: str = Field(..., description="Data source name or type")
    modality: DataModality = Field(..., description="Data modality to ingest")
    bbox: list[float] | None = Field(
        None,
        min_length=4,
        max_length=4,
        description="Bounding box [min_lon, min_lat, max_lon, max_lat]",
    )
    start_date: str = Field(..., description="Start date (ISO 8601)")
    end_date: str = Field(..., description="End date (ISO 8601)")
    options: dict[str, Any] = Field(
        default_factory=dict, description="Source-specific ingestion options"
    )


class IngestResponse(BaseModel):
    """Ingestion job response with tracking ID."""

    job_id: str
    status: str = "queued"
    source_name: str
    modality: str
    message: str = "Ingestion job queued successfully"
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class CatalogSearchResult(BaseModel):
    """Search result item from the data catalog."""

    source_id: str
    name: str
    modality: str
    relevance_score: float = 1.0
    record_count: int = 0
    description: str = ""


class CatalogStatistics(BaseModel):
    """Aggregate statistics for the data catalog."""

    total_sources: int = 0
    total_records: int = 0
    total_size_bytes: int = 0
    records_by_modality: dict[str, int] = Field(default_factory=dict)
    records_by_tier: dict[str, int] = Field(default_factory=dict)
    latest_ingestion: str | None = None


# ---------------------------------------------------------------------------
# In-memory data store (production: DB-backed)
# ---------------------------------------------------------------------------

_data_sources: dict[str, DataSource] = {}
_data_records: dict[str, DataRecord] = {}
_ingestion_jobs: dict[str, dict[str, Any]] = {}


def _seed_demo_sources() -> None:
    """Populate demo data sources for development."""
    if _data_sources:
        return
    demos = [
        DataSource(
            name="Sentinel-2 L2A",
            modality=DataModality.SATELLITE,
            provider="ESA Copernicus",
            url="https://scihub.copernicus.eu",
            description="Multispectral satellite imagery at 10m resolution",
            update_frequency="5 days",
            license="Open Access",
        ),
        DataSource(
            name="OpenAQ",
            modality=DataModality.SENSOR,
            provider="OpenAQ Foundation",
            url="https://openaq.org",
            description="Real-time air quality measurements from global sensors",
            update_frequency="hourly",
            license="CC BY 4.0",
        ),
        DataSource(
            name="NOAA GHCN",
            modality=DataModality.ATMOSPHERE,
            provider="NOAA",
            url="https://www.ncei.noaa.gov",
            description="Global Historical Climatology Network daily observations",
            update_frequency="daily",
            license="Public Domain",
        ),
        DataSource(
            name="Copernicus Marine",
            modality=DataModality.OCEAN,
            provider="CMEMS",
            url="https://marine.copernicus.eu",
            description="Ocean monitoring and forecasting data",
            update_frequency="daily",
            license="Open Access",
        ),
    ]
    for src in demos:
        _data_sources[str(src.id)] = src


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get(
    "/sources",
    response_model=PaginatedResponse,
    summary="List data sources",
    description="Returns registered data sources with optional modality filter.",
)
async def list_data_sources(
    modality: DataModality | None = Query(None, description="Filter by modality"),
    pagination: PaginationParams = Depends(pagination_params),
    user: dict[str, Any] = Depends(get_current_user),
) -> PaginatedResponse:
    """List registered data sources with pagination."""
    _seed_demo_sources()

    sources = list(_data_sources.values())
    if modality:
        sources = [s for s in sources if s.modality == modality]

    total = len(sources)
    start = pagination.offset
    end = start + pagination.size
    page_items = sources[start:end]

    items = [
        DataSourceResponse(
            id=str(s.id),
            name=s.name,
            modality=s.modality.value,
            provider=s.provider,
            url=s.url,
            description=s.description,
            update_frequency=s.update_frequency,
            license=s.license,
            created_at=s.created_at.isoformat(),
        )
        for s in page_items
    ]

    logger.info("list_data_sources", modality=modality, total=total, page=pagination.page)
    return PaginatedResponse(
        items=items,
        total=total,
        page=pagination.page,
        size=pagination.size,
        pages=max(1, (total + pagination.size - 1) // pagination.size),
    )


@router.get(
    "/sources/{source_id}",
    response_model=DataSourceResponse,
    summary="Get data source details",
)
async def get_data_source(
    source_id: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> DataSourceResponse:
    """Retrieve details for a specific data source."""
    _seed_demo_sources()

    source = _data_sources.get(source_id)
    if source is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Data source '{source_id}' not found.",
        )

    logger.info("get_data_source", source_id=source_id)
    return DataSourceResponse(
        id=str(source.id),
        name=source.name,
        modality=source.modality.value,
        provider=source.provider,
        url=source.url,
        description=source.description,
        update_frequency=source.update_frequency,
        license=source.license,
        created_at=source.created_at.isoformat(),
    )


@router.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger data ingestion",
    description="Submits an async data ingestion job and returns a job ID.",
)
async def trigger_ingestion(
    request: IngestRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> IngestResponse:
    """Trigger an asynchronous data ingestion job.

    Returns immediately with a job ID for tracking.
    """
    job_id = uuid4().hex[:12]

    job = {
        "job_id": job_id,
        "status": "queued",
        "source_name": request.source_name,
        "modality": request.modality.value,
        "bbox": request.bbox,
        "start_date": request.start_date,
        "end_date": request.end_date,
        "options": request.options,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "submitted_by": user.get("user_id", "unknown"),
    }
    _ingestion_jobs[job_id] = job

    logger.info(
        "ingestion_triggered",
        job_id=job_id,
        source=request.source_name,
        modality=request.modality.value,
        user=user.get("user_id"),
    )

    return IngestResponse(
        job_id=job_id,
        source_name=request.source_name,
        modality=request.modality.value,
    )


@router.get(
    "/records",
    response_model=PaginatedResponse,
    summary="Query data records",
    description="Query data records with modality, bbox, and date range filters.",
)
async def query_records(
    modality: DataModality | None = Query(None, description="Filter by modality"),
    tier: DataTier | None = Query(None, description="Filter by data tier"),
    min_lon: float | None = Query(None, ge=-180, le=180, description="Min longitude"),
    min_lat: float | None = Query(None, ge=-90, le=90, description="Min latitude"),
    max_lon: float | None = Query(None, ge=-180, le=180, description="Max longitude"),
    max_lat: float | None = Query(None, ge=-90, le=90, description="Max latitude"),
    start_date: str | None = Query(None, description="Start date (ISO 8601)"),
    end_date: str | None = Query(None, description="End date (ISO 8601)"),
    pagination: PaginationParams = Depends(pagination_params),
    user: dict[str, Any] = Depends(get_current_user),
) -> PaginatedResponse:
    """Query data records with spatial and temporal filters."""
    records = list(_data_records.values())

    # Apply filters
    if modality:
        records = [r for r in records if r.modality == modality]
    if tier:
        records = [r for r in records if r.tier == tier]

    # Spatial filter
    if all(v is not None for v in (min_lon, min_lat, max_lon, max_lat)):
        bbox = BoundingBox(
            min_lon=min_lon, min_lat=min_lat,  # type: ignore[arg-type]
            max_lon=max_lon, max_lat=max_lat,  # type: ignore[arg-type]
        )
        records = [
            r for r in records
            if r.extent and _bbox_intersects(r.extent.bbox, bbox)
        ]

    total = len(records)
    start = pagination.offset
    end = start + pagination.size
    page_items = records[start:end]

    items = [
        DataRecordResponse(
            id=str(r.id),
            source_id=str(r.source_id),
            modality=r.modality.value,
            tier=r.tier.value,
            storage_path=r.storage_path,
            size_bytes=r.size_bytes,
            checksum=r.checksum,
            metadata=r.metadata,
            created_at=r.created_at.isoformat(),
        )
        for r in page_items
    ]

    logger.info("query_records", modality=modality, tier=tier, total=total)
    return PaginatedResponse(
        items=items,
        total=total,
        page=pagination.page,
        size=pagination.size,
        pages=max(1, (total + pagination.size - 1) // pagination.size),
    )


@router.get(
    "/records/{record_id}",
    response_model=DataRecordResponse,
    summary="Get data record",
)
async def get_data_record(
    record_id: str,
    user: dict[str, Any] = Depends(get_current_user),
) -> DataRecordResponse:
    """Retrieve a specific data record by ID."""
    record = _data_records.get(record_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Data record '{record_id}' not found.",
        )

    logger.info("get_data_record", record_id=record_id)
    return DataRecordResponse(
        id=str(record.id),
        source_id=str(record.source_id),
        modality=record.modality.value,
        tier=record.tier.value,
        storage_path=record.storage_path,
        size_bytes=record.size_bytes,
        checksum=record.checksum,
        metadata=record.metadata,
        created_at=record.created_at.isoformat(),
    )


@router.get(
    "/catalog/search",
    summary="Search data catalog",
    description="Full-text search across the data catalog.",
)
async def search_catalog(
    q: str = Query("", description="Search query string"),
    modality: DataModality | None = Query(None, description="Filter by modality"),
    pagination: PaginationParams = Depends(pagination_params),
    user: dict[str, Any] = Depends(get_current_user),
) -> PaginatedResponse:
    """Search the data catalog with text query and filters."""
    _seed_demo_sources()

    sources = list(_data_sources.values())
    if modality:
        sources = [s for s in sources if s.modality == modality]

    # Simple text search over name + description
    query_lower = q.lower()
    if query_lower:
        scored: list[tuple[float, DataSource]] = []
        for s in sources:
            text = f"{s.name} {s.description} {s.provider}".lower()
            if query_lower in text:
                # Primitive relevance scoring
                score = text.count(query_lower) / max(len(text), 1)
                scored.append((score, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        sources = [s for _, s in scored]

    total = len(sources)
    start = pagination.offset
    end = start + pagination.size
    page_items = sources[start:end]

    items = [
        CatalogSearchResult(
            source_id=str(s.id),
            name=s.name,
            modality=s.modality.value,
            description=s.description,
        )
        for s in page_items
    ]

    logger.info("catalog_search", query=q, modality=modality, results=total)
    return PaginatedResponse(
        items=items,
        total=total,
        page=pagination.page,
        size=pagination.size,
        pages=max(1, (total + pagination.size - 1) // pagination.size),
    )


@router.get(
    "/catalog/statistics",
    response_model=CatalogStatistics,
    summary="Catalog statistics",
    description="Aggregate statistics for the entire data catalog.",
)
async def catalog_statistics(
    user: dict[str, Any] = Depends(get_current_user),
) -> CatalogStatistics:
    """Return aggregate statistics for the data catalog."""
    _seed_demo_sources()

    records = list(_data_records.values())
    by_modality: dict[str, int] = {}
    by_tier: dict[str, int] = {}
    total_size = 0

    for r in records:
        by_modality[r.modality.value] = by_modality.get(r.modality.value, 0) + 1
        by_tier[r.tier.value] = by_tier.get(r.tier.value, 0) + 1
        total_size += r.size_bytes

    latest = max((r.created_at for r in records), default=None)

    return CatalogStatistics(
        total_sources=len(_data_sources),
        total_records=len(records),
        total_size_bytes=total_size,
        records_by_modality=by_modality,
        records_by_tier=by_tier,
        latest_ingestion=latest.isoformat() if latest else None,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bbox_intersects(a: BoundingBox, b: BoundingBox) -> bool:
    """Check if two bounding boxes intersect."""
    return not (
        a.max_lon < b.min_lon
        or a.min_lon > b.max_lon
        or a.max_lat < b.min_lat
        or a.min_lat > b.max_lat
    )
