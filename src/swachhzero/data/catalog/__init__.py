"""Data catalog and lineage tracking.

Provides data asset registration, discovery, and provenance
tracking for all datasets in the SwachhZero platform.
"""

from __future__ import annotations

from swachhzero.data.catalog.registry import (
    CatalogEntry,
    CatalogStatistics,
    DataCatalog,
    LineageEdge,
)

__all__ = [
    "DataCatalog",
    "LineageEdge",
    "CatalogEntry",
    "CatalogStatistics",
]
