"""ML Feature Store for versioned feature-set management.

Provides registration of named feature sets with schemas,
point-in-time correct feature writes and reads, time-range
retrieval, and multi-feature-set joins for training data
assembly.  Uses an in-memory store with optional JSON persistence,
designed to be backed by a real database in production.
"""

from __future__ import annotations

import bisect
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from swachhzero.core.exceptions import DataNotFoundError, DataStorageError, DataValidationError
from swachhzero.core.logging import get_logger

__all__ = [
    "FeatureStore",
    "FeatureSetSchema",
    "FeatureRecord",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class FeatureSetSchema(BaseModel):
    """Schema definition for a registered feature set.

    Attributes:
        name: Unique feature-set name.
        description: Human-readable description.
        entity_id_column: Column that identifies the entity (e.g.
            ``"sensor_id"``).
        features: Mapping of feature name → data type string.
        created_at: Registration timestamp.
        version: Schema version (auto-incremented on re-registration).
    """

    name: str
    description: str = ""
    entity_id_column: str = "entity_id"
    features: dict[str, str] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    version: int = 1


class FeatureRecord(BaseModel):
    """A single time-stamped row of feature values.

    Attributes:
        entity_id: Identifier for the entity (sensor, location, …).
        timestamp: Observation / event time (UTC).
        values: Mapping of feature name → value.
    """

    entity_id: str
    timestamp: datetime
    values: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Feature Store
# ---------------------------------------------------------------------------

class FeatureStore:
    """Manages versioned feature sets for ML training and serving.

    Features are organised by *feature-set name*.  Each feature set
    has a schema (registered once) and contains time-stamped
    :class:`FeatureRecord` rows keyed by ``entity_id``.

    Point-in-time correctness is enforced: :meth:`read_features`
    returns the latest feature row *at or before* the requested
    timestamp for each entity.

    Example::

        store = FeatureStore()
        store.register_feature_set("weather", schema={
            "temperature": "float",
            "humidity": "float",
        }, entity_id_column="station_id")

        await store.write_features("weather", [
            FeatureRecord(entity_id="S1", timestamp=t1, values={"temperature": 22.5}),
        ])

        data = await store.read_features("weather", entity_ids=["S1"], timestamp=t2)
    """

    def __init__(self, *, persist_path: str | Path | None = None) -> None:
        self._schemas: dict[str, FeatureSetSchema] = {}
        # feature_set_name → entity_id → sorted list of (timestamp, values)
        self._data: dict[str, dict[str, list[tuple[datetime, dict[str, Any]]]]] = {}
        self._persist_path = Path(persist_path) if persist_path else None
        logger.info("feature_store_initialized", persist_path=str(persist_path))

    # -- schema management ---------------------------------------------------

    def register_feature_set(
        self,
        name: str,
        schema: dict[str, str],
        *,
        description: str = "",
        entity_id_column: str = "entity_id",
    ) -> FeatureSetSchema:
        """Register a new feature set (or bump the version of an existing one).

        Args:
            name: Unique feature-set name.
            schema: Mapping of feature name → data type string.
            description: Optional description.
            entity_id_column: Column identifying the entity.

        Returns:
            The registered :class:`FeatureSetSchema`.
        """
        version = 1
        if name in self._schemas:
            version = self._schemas[name].version + 1

        fs = FeatureSetSchema(
            name=name,
            description=description,
            entity_id_column=entity_id_column,
            features=schema,
            version=version,
        )
        self._schemas[name] = fs
        self._data.setdefault(name, {})
        logger.info(
            "feature_set_registered",
            name=name,
            version=version,
            features=list(schema.keys()),
        )
        return fs

    def list_feature_sets(self) -> list[FeatureSetSchema]:
        """Return all registered feature-set schemas."""
        return list(self._schemas.values())

    def get_schema(self, name: str) -> FeatureSetSchema:
        """Retrieve the schema for *name*.

        Raises:
            DataNotFoundError: If the feature set is not registered.
        """
        if name not in self._schemas:
            raise DataNotFoundError(
                f"Feature set '{name}' not registered",
                details={"available": list(self._schemas.keys())},
            )
        return self._schemas[name]

    # -- write ---------------------------------------------------------------

    async def write_features(
        self,
        name: str,
        features: list[FeatureRecord] | list[dict[str, Any]],
        *,
        timestamp: datetime | None = None,
    ) -> int:
        """Write feature values for one or more entities.

        If *timestamp* is provided it overrides the per-record timestamps.

        Args:
            name: Feature-set name.
            features: Records to write.
            timestamp: Optional override timestamp.

        Returns:
            Number of records written.

        Raises:
            DataNotFoundError: If the feature set is not registered.
        """
        self.get_schema(name)  # validate existence
        store = self._data[name]

        count = 0
        for raw in features:
            if isinstance(raw, dict):
                raw = FeatureRecord(**raw)
            ts = timestamp or raw.timestamp
            entity_store = store.setdefault(raw.entity_id, [])
            # Insert maintaining sorted order by timestamp
            entry = (ts, raw.values)
            idx = bisect.bisect_right(
                [e[0] for e in entity_store], ts,
            )
            entity_store.insert(idx, entry)
            count += 1

        logger.info("features_written", feature_set=name, count=count)
        return count

    # -- read ----------------------------------------------------------------

    async def read_features(
        self,
        name: str,
        entity_ids: list[str],
        timestamp: datetime | None = None,
    ) -> list[FeatureRecord]:
        """Point-in-time feature lookup.

        For each entity, returns the latest record whose timestamp
        is ≤ *timestamp*.  If *timestamp* is ``None``, returns the
        most recent record.

        Args:
            name: Feature-set name.
            entity_ids: Entity identifiers to look up.
            timestamp: Point-in-time cutoff (UTC).

        Returns:
            List of :class:`FeatureRecord` (one per found entity).
        """
        self.get_schema(name)
        store = self._data.get(name, {})
        results: list[FeatureRecord] = []

        for eid in entity_ids:
            entries = store.get(eid, [])
            if not entries:
                continue

            if timestamp is None:
                ts, vals = entries[-1]
            else:
                timestamps = [e[0] for e in entries]
                idx = bisect.bisect_right(timestamps, timestamp) - 1
                if idx < 0:
                    continue
                ts, vals = entries[idx]

            results.append(
                FeatureRecord(entity_id=eid, timestamp=ts, values=vals)
            )

        return results

    async def read_features_range(
        self,
        name: str,
        start: datetime,
        end: datetime,
        *,
        entity_ids: list[str] | None = None,
    ) -> list[FeatureRecord]:
        """Retrieve all feature records within a time range.

        Args:
            name: Feature-set name.
            start: Inclusive start of range.
            end: Exclusive end of range.
            entity_ids: Optional subset of entities to query.

        Returns:
            List of :class:`FeatureRecord`.
        """
        self.get_schema(name)
        store = self._data.get(name, {})
        results: list[FeatureRecord] = []

        target_entities = entity_ids if entity_ids else list(store.keys())

        for eid in target_entities:
            entries = store.get(eid, [])
            timestamps = [e[0] for e in entries]
            lo = bisect.bisect_left(timestamps, start)
            hi = bisect.bisect_left(timestamps, end)
            for i in range(lo, hi):
                ts, vals = entries[i]
                results.append(
                    FeatureRecord(entity_id=eid, timestamp=ts, values=vals)
                )

        return results

    async def get_training_data(
        self,
        feature_sets: list[str],
        entity_ids: list[str],
        start: datetime,
        end: datetime,
    ) -> list[dict[str, Any]]:
        """Join multiple feature sets for training-data assembly.

        For each entity and each unique timestamp within [start, end),
        the latest feature values from *every* requested feature set
        are joined into a single row.

        Args:
            feature_sets: Names of feature sets to join.
            entity_ids: Entity identifiers.
            start: Range start.
            end: Range end.

        Returns:
            List of joined row dicts with ``entity_id``, ``timestamp``,
            and all feature values.
        """
        # Collect all timestamps per entity across feature sets
        entity_timestamps: dict[str, set[datetime]] = {eid: set() for eid in entity_ids}

        for fs_name in feature_sets:
            self.get_schema(fs_name)
            store = self._data.get(fs_name, {})
            for eid in entity_ids:
                entries = store.get(eid, [])
                for ts, _ in entries:
                    if start <= ts < end:
                        entity_timestamps[eid].add(ts)

        rows: list[dict[str, Any]] = []

        for eid in entity_ids:
            for ts in sorted(entity_timestamps.get(eid, set())):
                row: dict[str, Any] = {"entity_id": eid, "timestamp": ts.isoformat()}
                for fs_name in feature_sets:
                    # Point-in-time lookup per feature set
                    records = await self.read_features(fs_name, [eid], timestamp=ts)
                    if records:
                        for k, v in records[0].values.items():
                            row[f"{fs_name}__{k}"] = v
                rows.append(row)

        logger.info(
            "training_data_assembled",
            feature_sets=feature_sets,
            entities=len(entity_ids),
            rows=len(rows),
        )
        return rows

    # -- persistence ---------------------------------------------------------

    def save(self, path: str | Path | None = None) -> None:
        """Persist the feature store state to JSON.

        Args:
            path: Destination path.  Defaults to the path given at init.
        """
        out = Path(path) if path else self._persist_path
        if out is None:
            raise DataStorageError("No persist path configured")

        payload: dict[str, Any] = {
            "schemas": {n: s.model_dump(mode="json") for n, s in self._schemas.items()},
            "data": {},
        }
        for fs_name, entities in self._data.items():
            payload["data"][fs_name] = {}
            for eid, entries in entities.items():
                payload["data"][fs_name][eid] = [
                    {"timestamp": ts.isoformat(), "values": vals}
                    for ts, vals in entries
                ]

        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        logger.info("feature_store_saved", path=str(out))

    @classmethod
    def load(cls, path: str | Path) -> FeatureStore:
        """Load a :class:`FeatureStore` from a JSON file.

        Args:
            path: Source file path.

        Returns:
            Restored :class:`FeatureStore`.
        """
        text = Path(path).read_text(encoding="utf-8")
        payload = json.loads(text)

        store = cls(persist_path=path)
        for name, schema_dict in payload.get("schemas", {}).items():
            store._schemas[name] = FeatureSetSchema(**schema_dict)
            store._data.setdefault(name, {})

        for fs_name, entities in payload.get("data", {}).items():
            for eid, entries in entities.items():
                store._data.setdefault(fs_name, {})[eid] = [
                    (datetime.fromisoformat(e["timestamp"]), e["values"])
                    for e in entries
                ]

        logger.info(
            "feature_store_loaded",
            path=str(path),
            feature_sets=len(store._schemas),
        )
        return store
