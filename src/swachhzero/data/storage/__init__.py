"""Data storage interfaces for multi-database backend.

Provides unified interfaces for object storage, time-series,
geospatial, graph databases, and ML feature store with
connection pooling and async operation support.
"""

from __future__ import annotations

from swachhzero.data.storage.datalake import DataLakeClient, ObjectInfo
from swachhzero.data.storage.feature_store import FeatureRecord, FeatureSetSchema, FeatureStore
from swachhzero.data.storage.geodb import GeoDBClient, GeoFeature
from swachhzero.data.storage.graphdb import (
    GraphDBClient,
    GraphNode,
    GraphRelationship,
    SubGraph,
)
from swachhzero.data.storage.timeseries import AggregationResult, Reading, TimeSeriesClient

__all__ = [
    # datalake
    "DataLakeClient",
    "ObjectInfo",
    # timeseries
    "TimeSeriesClient",
    "Reading",
    "AggregationResult",
    # geodb
    "GeoDBClient",
    "GeoFeature",
    # graphdb
    "GraphDBClient",
    "GraphNode",
    "GraphRelationship",
    "SubGraph",
    # feature store
    "FeatureStore",
    "FeatureSetSchema",
    "FeatureRecord",
]
