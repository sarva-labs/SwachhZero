"""Data processing and transformation pipelines.

Provides data transformation, validation, normalization,
and geospatial processing utilities for the medallion architecture.
"""

from __future__ import annotations

from swachhzero.data.processing.geospatial import (
    BoundingBoxOps,
    CoordinateTransformer,
    GeoHashEncoder,
    HaversineDistance,
    SpatialIndex,
    TileCalculator,
)
from swachhzero.data.processing.normalization import (
    LogTransformer,
    MinMaxScaler,
    Normalizer,
    NormalizerRegistry,
    RobustScaler,
    StandardScaler,
)
from swachhzero.data.processing.transforms import (
    ClipOutliersTransform,
    DropNullsTransform,
    SpatialRegridTransform,
    TemporalResampleTransform,
    Transform,
    TransformPipeline,
    TransformResult,
    UnitConversionTransform,
)
from swachhzero.data.processing.validation import (
    CompletenessRule,
    DataValidator,
    DuplicateDetectionRule,
    RangeRule,
    SpatialBoundsRule,
    TemporalConsistencyRule,
    ValidationResult,
    ValidationRule,
)

__all__ = [
    # transforms
    "Transform",
    "TransformPipeline",
    "TransformResult",
    "DropNullsTransform",
    "ClipOutliersTransform",
    "TemporalResampleTransform",
    "SpatialRegridTransform",
    "UnitConversionTransform",
    # validation
    "ValidationRule",
    "ValidationResult",
    "DataValidator",
    "CompletenessRule",
    "RangeRule",
    "TemporalConsistencyRule",
    "SpatialBoundsRule",
    "DuplicateDetectionRule",
    # normalization
    "Normalizer",
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "LogTransformer",
    "NormalizerRegistry",
    # geospatial
    "CoordinateTransformer",
    "BoundingBoxOps",
    "TileCalculator",
    "HaversineDistance",
    "SpatialIndex",
    "GeoHashEncoder",
]
