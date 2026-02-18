# Data Processing Guide

SwachhZero's processing pipeline transforms raw ingested data into ML-ready features through composable transforms, validation, normalisation, and geospatial utilities — following a medallion architecture (Bronze → Silver → Gold).

**Source:** [`src/swachhzero/data/processing/`](../../src/swachhzero/data/processing/)

---

## Processing Pipeline

```mermaid
graph LR
    B[Bronze Layer<br/>Raw ingested data] --> V[Validation<br/>Quality checks]
    V --> T[Transforms<br/>Composable pipeline]
    T --> S[Silver Layer<br/>Cleaned & normalised]
    S --> F[Feature Engineering<br/>Geospatial, temporal]
    F --> G[Gold Layer<br/>ML-ready features]
```

---

## Transform Pipeline

The [`transforms.py`](../../src/swachhzero/data/processing/transforms.py) module provides composable data transforms.

### Composing Transforms

```python
from swachhzero.data.processing.transforms import (
    Compose,
    DropNulls,
    ClipOutliers,
    TemporalResample,
    SpatialInterpolate,
    NormalizeColumns,
    AddDerivedFeatures,
)

pipeline = Compose([
    DropNulls(threshold=0.3),              # drop rows with >30% nulls
    ClipOutliers(method="iqr", factor=3),  # clip IQR×3 outliers
    TemporalResample(freq="1H"),           # resample to hourly
    SpatialInterpolate(method="kriging"),   # fill spatial gaps
    NormalizeColumns(method="standard"),    # z-score normalisation
    AddDerivedFeatures([                    # domain-specific features
        "wind_chill",
        "heat_index",
        "ndvi",
    ]),
])

# Apply to a DataFrame
df_silver = pipeline(df_bronze)
```

### Built-in Transforms

| Transform | Description |
|-----------|-------------|
| `DropNulls` | Remove rows or columns exceeding a null threshold |
| `ClipOutliers` | Clip or remove outliers (IQR, z-score, percentile) |
| `TemporalResample` | Resample time series to a target frequency |
| `SpatialInterpolate` | Interpolate missing spatial data (kriging, IDW, nearest) |
| `NormalizeColumns` | Normalise features (standard, minmax, robust) |
| `AddDerivedFeatures` | Compute domain-specific derived features |
| `BandMath` | Compute spectral indices (NDVI, NDWI, EVI) from satellite bands |
| `CloudMask` | Apply cloud masking to satellite imagery |
| `Harmonize` | Harmonise units and coordinate reference systems |

---

## Data Validation Framework

The [`validation.py`](../../src/swachhzero/data/processing/validation.py) module enforces data quality rules and computes quality scores.

### Defining Quality Rules

```python
from swachhzero.data.processing.validation import (
    DataValidator,
    RangeRule,
    NotNullRule,
    UniquenessRule,
    TemporalConsistencyRule,
    SpatialBoundsRule,
)

validator = DataValidator(rules=[
    RangeRule(column="temperature_c", min_val=-90, max_val=60),
    RangeRule(column="pm25", min_val=0, max_val=1000),
    NotNullRule(columns=["latitude", "longitude", "timestamp"]),
    UniquenessRule(columns=["record_id"]),
    TemporalConsistencyRule(
        column="timestamp",
        max_gap="6H",        # flag gaps > 6 hours
        allow_future=False,
    ),
    SpatialBoundsRule(
        lat_col="latitude",
        lon_col="longitude",
        bbox=[-180, -90, 180, 90],
    ),
])

# Validate a dataset
report = validator.validate(df)
print(f"Quality score: {report.score:.2f}")
print(f"Passed: {report.passed_rules}/{report.total_rules}")
print(f"Flagged rows: {report.flagged_count}/{report.total_rows}")
```

### Quality Score

The quality score is a weighted average of individual rule pass rates:

| Component | Weight | Description |
|-----------|--------|-------------|
| Completeness | 0.3 | Fraction of non-null values |
| Accuracy | 0.25 | Fraction within valid ranges |
| Consistency | 0.25 | Temporal and referential consistency |
| Uniqueness | 0.2 | Duplicate-free records |

Data records with a quality score below **0.7** are flagged for manual review.

---

## Feature Normalisation

The [`normalization.py`](../../src/swachhzero/data/processing/normalization.py) module provides scalers with a persistent registry.

### Scaler Types

| Scaler | Formula | Best For |
|--------|---------|----------|
| `StandardScaler` | (x - μ) / σ | Normally distributed features |
| `MinMaxScaler` | (x - min) / (max - min) | Bounded features |
| `RobustScaler` | (x - median) / IQR | Features with outliers |
| `LogScaler` | log(1 + x) | Right-skewed distributions |
| `QuantileScaler` | Quantile transform → N(0,1) | Non-parametric normalisation |

### Scaler Registry

Fitted scalers are persisted so inference uses the same statistics as training:

```python
from swachhzero.data.processing.normalization import ScalerRegistry

registry = ScalerRegistry(storage_path="models/scalers/")

# Fit and register a scaler
registry.fit_register(
    name="air_quality_v1",
    scaler_type="robust",
    data=training_df[["pm25", "pm10", "o3", "no2", "temperature"]],
)

# Transform new data using the registered scaler
df_normalised = registry.transform("air_quality_v1", inference_df)

# Inverse transform for interpretable outputs
df_original = registry.inverse_transform("air_quality_v1", predictions)
```

---

## Geospatial Utilities

The [`geospatial.py`](../../src/swachhzero/data/processing/geospatial.py) module provides coordinate transforms, tiling, and spatial indexing.

### Coordinate Transforms

```python
from swachhzero.data.processing.geospatial import (
    reproject,
    bbox_to_polygon,
    haversine_distance,
)

# Reproject between CRS
gdf_utm = reproject(gdf_wgs84, target_crs="EPSG:32643")  # WGS84 → UTM 43N

# Compute distance between points
dist_km = haversine_distance(lat1=28.6, lon1=77.2, lat2=19.0, lon2=72.8)
```

### Tile Generation

Split large geospatial datasets into manageable tiles for parallel processing:

```python
from swachhzero.data.processing.geospatial import TileGenerator

tiler = TileGenerator(
    tile_size_m=10000,  # 10 km × 10 km tiles
    overlap_m=500,      # 500 m overlap
    crs="EPSG:32643",
)

tiles = tiler.generate(bbox=[77.0, 28.4, 77.5, 28.8])
for tile in tiles:
    print(f"Tile {tile.id}: {tile.bounds}")
```

### Geohash Indexing

Encode coordinates for efficient spatial queries:

```python
from swachhzero.data.processing.geospatial import (
    encode_geohash,
    decode_geohash,
    geohash_neighbours,
)

# Encode a point (precision 7 ≈ 153m × 153m)
gh = encode_geohash(lat=28.6139, lon=77.2090, precision=7)  # "ttnfv0q"

# Decode back to coordinates
lat, lon = decode_geohash(gh)

# Find neighbouring geohash cells
neighbours = geohash_neighbours(gh)  # 8 adjacent cells
```

---

## Medallion Architecture

Data flows through three quality tiers:

| Tier | Description | Format | Storage |
|------|-------------|--------|---------|
| **Bronze** | Raw ingested data, as-received | Original (GeoTIFF, CSV, NetCDF) | `swachhzero-raw` bucket |
| **Silver** | Cleaned, validated, normalised | Parquet / Zarr | `swachhzero-processed` bucket |
| **Gold** | ML-ready features, aggregated | PyTorch tensors / Arrow | Feature store |

### Tier Promotion

```python
from swachhzero.data.processing import promote_to_silver, promote_to_gold

# Bronze → Silver: validate + clean + normalise
silver_record = await promote_to_silver(
    bronze_record,
    validator=validator,
    transforms=pipeline,
)

# Silver → Gold: feature engineering + aggregation
gold_record = await promote_to_gold(
    silver_record,
    feature_config={
        "temporal_window": "7D",
        "spatial_resolution": 1000,  # metres
        "target_variables": ["pm25", "temperature", "ndvi"],
    },
)
```

---

## Batch Processing with Dask

For large datasets, transforms execute in parallel using Dask:

```python
import dask.dataframe as dd

# Read Bronze data
ddf = dd.read_parquet("s3://swachhzero-raw/sensors/openaq/2024/")

# Apply transforms (Dask-compatible)
ddf_silver = pipeline(ddf)

# Write Silver output
ddf_silver.to_parquet("s3://swachhzero-processed/sensors/openaq/2024/")
```

---

## Related Documentation

- [Data Ingestion](ingestion.md) — upstream data sources
- [Storage Architecture](storage.md) — data lake and databases
- [Configuration](../getting-started/configuration.md) — storage settings
