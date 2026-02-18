"""Data catalog and lineage tracking.

Provides :class:`DataCatalog` for registering data sources, records,
and transformations, with full lineage graph traversal and
multi-criteria search.  Uses an in-memory index with JSON persistence,
suitable for development and testing — production deployments can
swap the backend for a graph database or metadata store.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from swachhzero.core.exceptions import DataNotFoundError, DataStorageError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import (
    BoundingBox,
    DataModality,
    DataRecord,
    DataSource,
    DataTier,
    SpatioTemporalExtent,
)

__all__ = [
    "DataCatalog",
    "LineageEdge",
    "CatalogEntry",
    "CatalogStatistics",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class LineageEdge(BaseModel):
    """Represents a parent → child data transformation in the lineage graph.

    Attributes:
        id: Unique edge identifier.
        input_ids: Record IDs consumed by the transform.
        output_id: Record ID produced by the transform.
        transform_name: Name of the transform that was applied.
        timestamp: When the transform was executed.
        metadata: Additional provenance metadata.
    """

    id: UUID = Field(default_factory=uuid4)
    input_ids: list[UUID]
    output_id: UUID
    transform_name: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


class CatalogEntry(BaseModel):
    """A searchable entry in the data catalog.

    May represent either a :class:`DataSource` or a :class:`DataRecord`.

    Attributes:
        id: Entry identifier.
        entry_type: ``"source"`` or ``"record"``.
        name: Display name.
        modality: Data modality.
        tier: Data tier (only for records).
        extent: Spatio-temporal extent (only for records).
        tags: Searchable tags.
        created_at: Registration time.
        metadata: Arbitrary extra metadata.
    """

    id: UUID = Field(default_factory=uuid4)
    entry_type: str = "record"
    name: str = ""
    modality: DataModality | None = None
    tier: DataTier | None = None
    extent: SpatioTemporalExtent | None = None
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


class CatalogStatistics(BaseModel):
    """Summary statistics for the catalog.

    Attributes:
        total_sources: Number of registered data sources.
        total_records: Number of registered data records.
        total_lineage_edges: Number of lineage edges.
        records_by_modality: Count per modality.
        records_by_tier: Count per tier.
    """

    total_sources: int = 0
    total_records: int = 0
    total_lineage_edges: int = 0
    records_by_modality: dict[str, int] = Field(default_factory=dict)
    records_by_tier: dict[str, int] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Catalog
# ---------------------------------------------------------------------------

class DataCatalog:
    """Tracks all data assets and their lineage.

    Maintains three in-memory indices:

    * **sources** — registered :class:`DataSource` instances.
    * **entries** — :class:`CatalogEntry` for every source and record.
    * **lineage** — :class:`LineageEdge` edges forming a DAG.

    All data can be persisted to / loaded from a single JSON file.

    Args:
        persist_path: Optional file path for JSON persistence.
    """

    def __init__(self, *, persist_path: str | Path | None = None) -> None:
        self._sources: dict[UUID, DataSource] = {}
        self._entries: dict[UUID, CatalogEntry] = {}
        self._lineage: list[LineageEdge] = []
        self._persist_path = Path(persist_path) if persist_path else None
        logger.info("data_catalog_initialized", persist_path=str(persist_path))

    # -- source registration -------------------------------------------------

    async def register_source(self, source: DataSource) -> UUID:
        """Register an external data source.

        Args:
            source: Data source metadata.

        Returns:
            The source's UUID.
        """
        self._sources[source.id] = source
        entry = CatalogEntry(
            id=source.id,
            entry_type="source",
            name=source.name,
            modality=source.modality,
            tags=[source.provider, source.modality.value],
            metadata={"url": source.url, "description": source.description},
        )
        self._entries[source.id] = entry

        logger.info(
            "source_registered",
            source_id=str(source.id),
            name=source.name,
            modality=source.modality.value,
        )
        return source.id

    # -- record registration -------------------------------------------------

    async def register_record(self, record: DataRecord) -> UUID:
        """Register an ingested data record.

        Args:
            record: Data record metadata.

        Returns:
            The record's UUID.
        """
        entry = CatalogEntry(
            id=record.id,
            entry_type="record",
            name=record.storage_path or str(record.id),
            modality=record.modality,
            tier=record.tier,
            extent=record.extent,
            tags=[record.modality.value, record.tier.value],
            metadata=record.metadata,
        )
        self._entries[record.id] = entry

        logger.info(
            "record_registered",
            record_id=str(record.id),
            modality=record.modality.value,
            tier=record.tier.value,
        )
        return record.id

    # -- lineage tracking ----------------------------------------------------

    async def register_transform(
        self,
        input_ids: list[UUID],
        output_id: UUID,
        transform_name: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> LineageEdge:
        """Record a data transformation in the lineage graph.

        Args:
            input_ids: Record IDs consumed by the transform.
            output_id: Record ID produced.
            transform_name: Human-readable transform identifier.
            metadata: Optional provenance metadata.

        Returns:
            The created :class:`LineageEdge`.
        """
        edge = LineageEdge(
            input_ids=input_ids,
            output_id=output_id,
            transform_name=transform_name,
            metadata=metadata or {},
        )
        self._lineage.append(edge)

        logger.info(
            "lineage_registered",
            transform=transform_name,
            inputs=len(input_ids),
            output=str(output_id),
        )
        return edge

    async def get_lineage(self, record_id: UUID) -> dict[str, Any]:
        """Trace the full lineage graph for a record.

        Walks backwards through the lineage edges to find all
        ancestors, and forwards to find all descendants.

        Args:
            record_id: Record to trace.

        Returns:
            Dict with ``"ancestors"`` and ``"descendants"`` lists
            plus the ``"edges"`` involved.
        """
        ancestors: list[UUID] = []
        descendants: list[UUID] = []
        involved_edges: list[LineageEdge] = []

        # Backward traversal (find parents)
        queue: list[UUID] = [record_id]
        visited: set[UUID] = {record_id}
        while queue:
            current = queue.pop(0)
            for edge in self._lineage:
                if edge.output_id == current:
                    involved_edges.append(edge)
                    for inp in edge.input_ids:
                        if inp not in visited:
                            visited.add(inp)
                            ancestors.append(inp)
                            queue.append(inp)

        # Forward traversal (find children)
        queue = [record_id]
        visited_fwd: set[UUID] = {record_id}
        while queue:
            current = queue.pop(0)
            for edge in self._lineage:
                if current in edge.input_ids:
                    if edge.output_id not in visited_fwd:
                        visited_fwd.add(edge.output_id)
                        descendants.append(edge.output_id)
                        queue.append(edge.output_id)
                        if edge not in involved_edges:
                            involved_edges.append(edge)

        return {
            "record_id": str(record_id),
            "ancestors": [str(a) for a in ancestors],
            "descendants": [str(d) for d in descendants],
            "edges": [e.model_dump(mode="json") for e in involved_edges],
        }

    # -- search --------------------------------------------------------------

    async def search(
        self,
        *,
        modality: DataModality | None = None,
        tier: DataTier | None = None,
        bbox: BoundingBox | None = None,
        date_range: tuple[datetime, datetime] | None = None,
        tags: list[str] | None = None,
        query: str | None = None,
        limit: int = 100,
    ) -> list[CatalogEntry]:
        """Search the catalog with multi-criteria filtering.

        All filters are combined with AND logic.

        Args:
            modality: Filter by data modality.
            tier: Filter by data tier.
            bbox: Filter by spatial bounding box intersection.
            date_range: Filter by ``(start, end)`` time range.
            tags: Filter entries that have *all* specified tags.
            query: Free-text substring match on entry name/metadata.
            limit: Maximum results to return.

        Returns:
            Matching :class:`CatalogEntry` instances.
        """
        results: list[CatalogEntry] = []

        for entry in self._entries.values():
            # Modality filter
            if modality is not None and entry.modality != modality:
                continue

            # Tier filter
            if tier is not None and entry.tier != tier:
                continue

            # Spatial filter
            if bbox is not None:
                if entry.extent is None:
                    continue
                eb = entry.extent.bbox
                if (
                    eb.max_lon < bbox.min_lon
                    or eb.min_lon > bbox.max_lon
                    or eb.max_lat < bbox.min_lat
                    or eb.min_lat > bbox.max_lat
                ):
                    continue

            # Temporal filter
            if date_range is not None:
                if entry.extent is None:
                    continue
                range_start, range_end = date_range
                if entry.extent.end_time < range_start or entry.extent.start_time > range_end:
                    continue

            # Tags filter (AND logic)
            if tags is not None:
                if not all(t in entry.tags for t in tags):
                    continue

            # Free-text filter
            if query is not None:
                q = query.lower()
                if q not in entry.name.lower() and q not in json.dumps(entry.metadata).lower():
                    continue

            results.append(entry)
            if len(results) >= limit:
                break

        logger.debug("catalog_search", hits=len(results))
        return results

    # -- statistics ----------------------------------------------------------

    async def get_statistics(self) -> CatalogStatistics:
        """Compute summary statistics for the catalog.

        Returns:
            :class:`CatalogStatistics` with counts by modality and tier.
        """
        by_modality: dict[str, int] = {}
        by_tier: dict[str, int] = {}
        sources = 0
        records = 0

        for entry in self._entries.values():
            if entry.entry_type == "source":
                sources += 1
            else:
                records += 1

            if entry.modality:
                by_modality[entry.modality.value] = by_modality.get(entry.modality.value, 0) + 1
            if entry.tier:
                by_tier[entry.tier.value] = by_tier.get(entry.tier.value, 0) + 1

        return CatalogStatistics(
            total_sources=sources,
            total_records=records,
            total_lineage_edges=len(self._lineage),
            records_by_modality=by_modality,
            records_by_tier=by_tier,
        )

    # -- persistence ---------------------------------------------------------

    def save(self, path: str | Path | None = None) -> None:
        """Persist the catalog to a JSON file.

        Args:
            path: Destination file.  Defaults to the init-time path.
        """
        out = Path(path) if path else self._persist_path
        if out is None:
            raise DataStorageError("No persist path configured for the catalog")

        payload: dict[str, Any] = {
            "sources": {
                str(k): v.model_dump(mode="json") for k, v in self._sources.items()
            },
            "entries": {
                str(k): v.model_dump(mode="json") for k, v in self._entries.items()
            },
            "lineage": [e.model_dump(mode="json") for e in self._lineage],
        }

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        logger.info("catalog_saved", path=str(out), entries=len(self._entries))

    @classmethod
    def load(cls, path: str | Path) -> DataCatalog:
        """Load a :class:`DataCatalog` from a JSON file.

        Args:
            path: Source file path.

        Returns:
            Restored catalog.
        """
        text = Path(path).read_text(encoding="utf-8")
        payload = json.loads(text)

        catalog = cls(persist_path=path)

        for sid, sdata in payload.get("sources", {}).items():
            source = DataSource(**sdata)
            catalog._sources[source.id] = source

        for eid, edata in payload.get("entries", {}).items():
            entry = CatalogEntry(**edata)
            catalog._entries[entry.id] = entry

        for ldata in payload.get("lineage", []):
            edge = LineageEdge(**ldata)
            catalog._lineage.append(edge)

        logger.info(
            "catalog_loaded",
            path=str(path),
            sources=len(catalog._sources),
            entries=len(catalog._entries),
            lineage_edges=len(catalog._lineage),
        )
        return catalog
