# Storage Architecture

SwachhZero uses a polyglot persistence strategy — each data type is stored in the database best suited to its access patterns. All storage backends are configured via [environment variables](../getting-started/configuration.md).

**Source:** [`src/swachhzero/data/storage/`](../../src/swachhzero/data/storage/)

---

## Overview

```mermaid
graph TB
    subgraph Object Storage
        DL[Data Lake<br/>MinIO / S3]
        DL --> RAW[swachhzero-raw<br/>Bronze tier]
        DL --> PROC[swachhzero-processed<br/>Silver tier]
        DL --> MOD[swachhzero-models<br/>Model artifacts]
    end

    subgraph Relational
        PG[PostgreSQL + PostGIS<br/>Metadata, geospatial]
    end

    subgraph Time-Series
        TS[TimescaleDB<br/>Sensor readings, metrics]
    end

    subgraph Graph
        N4J[Neo4j<br/>Ecosystems, knowledge graph]
    end

    subgraph Caching
        RD[Redis<br/>Inference cache, sessions]
    end

    subgraph Feature Store
        FS[Feature Store<br/>ML-ready features]
    end

    FS --> DL
    FS --> TS
    FS --> PG
```

---

## Data Lake (S3 / MinIO)

**Module:** [`datalake.py`](../../src/swachhzero/data/storage/datalake.py)

The data lake stores all raw and processed datasets in S3-compatible object storage.

### Buckets

| Bucket | Purpose | Tier |
|--------|---------|------|
| `swachhzero-raw` | Raw ingested data (GeoTIFF, NetCDF, CSV, WAV) | Bronze |
| `swachhzero-processed` | Cleaned and validated data (Parquet, Zarr) | Silver |
| `swachhzero-models` | Model checkpoints, artifacts, configs | — |

### Usage

```python
from swachhzero.data.storage.datalake import DataLakeClient

lake = DataLakeClient(
    endpoint="http://localhost:9000",
    access_key="minioadmin",
    secret_key="minioadmin",
)

# Upload data
await lake.put_object(
    bucket="swachhzero-raw",
    key="satellite/sentinel2/2024/01/tile_001.tif",
    data=geotiff_bytes,
    metadata={"source": "sentinel-2", "cloud_cover": "12"},
)

# Download data
data = await lake.get_object(
    bucket="swachhzero-processed",
    key="sensors/openaq/2024/delhi_pm25.parquet",
)

# List objects with prefix
objects = await lake.list_objects(
    bucket="swachhzero-raw",
    prefix="satellite/sentinel2/2024/",
)

# Generate presigned URL (for frontend downloads)
url = lake.presigned_url(
    bucket="swachhzero-processed",
    key="reports/monthly_summary.pdf",
    expires_in=3600,
)
```

### Storage Layout

```
swachhzero-raw/
├── satellite/
│   ├── sentinel2/{year}/{month}/tile_{id}.tif
│   ├── landsat/{year}/{month}/scene_{id}.tif
│   └── modis/{year}/{doy}/{product}.hdf
├── sensors/
│   └── openaq/{year}/{location}_{param}.csv
├── ocean/
│   ├── argo/{year}/profile_{id}.nc
│   └── ndbc/{station_id}/{year}.csv
├── atmosphere/
│   ├── era5/{year}/{variable}.nc
│   └── noaa/{parameter}_{year}.csv
├── acoustic/
│   └── {site_id}/{date}/{recording}.wav
└── socioeconomic/
    └── worldbank/{indicator}_{year}.json
```

---

## Time-Series Database (TimescaleDB)

**Module:** [`timeseries.py`](../../src/swachhzero/data/storage/timeseries.py)

TimescaleDB handles high-frequency sensor data, monitoring metrics, and temporal predictions.

### Schema

```sql
-- Hypertable for sensor readings
CREATE TABLE sensor_readings (
    time        TIMESTAMPTZ NOT NULL,
    sensor_id   TEXT        NOT NULL,
    parameter   TEXT        NOT NULL,
    value       DOUBLE PRECISION,
    unit        TEXT,
    quality     SMALLINT DEFAULT 0,
    location    GEOMETRY(Point, 4326)
);
SELECT create_hypertable('sensor_readings', 'time');

-- Continuous aggregate for hourly averages
CREATE MATERIALIZED VIEW sensor_hourly
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', time) AS bucket,
    sensor_id,
    parameter,
    AVG(value) AS avg_value,
    MIN(value) AS min_value,
    MAX(value) AS max_value,
    COUNT(*) AS sample_count
FROM sensor_readings
GROUP BY bucket, sensor_id, parameter;
```

### Usage

```python
from swachhzero.data.storage.timeseries import TimeSeriesStore

ts = TimeSeriesStore(dsn="postgresql+asyncpg://swachhzero:swachhzero@localhost:5433/timeseries")

# Insert readings
await ts.insert_readings([
    {"time": "2024-06-15T10:00:00Z", "sensor_id": "aq-001", "parameter": "pm25", "value": 42.5},
    {"time": "2024-06-15T10:00:00Z", "sensor_id": "aq-001", "parameter": "temperature", "value": 34.2},
])

# Query time range
readings = await ts.query(
    sensor_id="aq-001",
    parameter="pm25",
    start="2024-06-01",
    end="2024-06-30",
    aggregation="1H",  # hourly averages
)
```

---

## Geospatial Database (PostGIS)

**Module:** [`geodb.py`](../../src/swachhzero/data/storage/geodb.py)

PostgreSQL with PostGIS stores geospatial metadata, spatial indexes, and region definitions.

### Capabilities

| Feature | Description |
|---------|-------------|
| Spatial indexing | GiST indexes on geometry columns |
| Spatial queries | ST_Contains, ST_Intersects, ST_DWithin |
| Raster storage | In-database raster tiles (optional) |
| Vector tiles | ST_AsMVT for map rendering |
| Geocoding | Address-to-coordinate resolution |

### Usage

```python
from swachhzero.data.storage.geodb import GeoDatabase

geodb = GeoDatabase(dsn="postgresql+asyncpg://swachhzero:swachhzero@localhost:5432/swachhzero")

# Query data within a bounding box
records = await geodb.query_bbox(
    table="observations",
    bbox=[77.0, 28.4, 77.5, 28.8],
    filters={"observation_type": "air_quality"},
)

# Find nearest stations to a point
stations = await geodb.nearest(
    table="sensor_stations",
    lat=28.6139,
    lon=77.2090,
    limit=10,
    max_distance_km=50,
)
```

---

## Graph Database (Neo4j)

**Module:** [`graphdb.py`](../../src/swachhzero/data/storage/graphdb.py)

Neo4j stores ecological relationships, knowledge graphs, and entity networks.

### Graph Schema

```cypher
// Node types
(:Species {name, taxonomy, conservation_status, population})
(:Habitat {name, type, area_km2, condition_index})
(:Region {name, country, coordinates})
(:Threat {name, type, severity})
(:Policy {name, jurisdiction, effectiveness})

// Relationships
(:Species)-[:INHABITS]->(:Habitat)
(:Species)-[:PREYS_ON]->(:Species)
(:Habitat)-[:LOCATED_IN]->(:Region)
(:Threat)-[:AFFECTS]->(:Species)
(:Policy)-[:PROTECTS]->(:Habitat)
```

### Usage

```python
from swachhzero.data.storage.graphdb import GraphStore

graph = GraphStore(uri="bolt://localhost:7687", user="neo4j", password="swachhzero")

# Query species at risk in a region
at_risk = await graph.query("""
    MATCH (s:Species)-[:INHABITS]->(h:Habitat)-[:LOCATED_IN]->(r:Region)
    WHERE r.name = $region AND s.conservation_status IN ['endangered', 'critical']
    RETURN s.name, s.population, h.name, h.condition_index
    ORDER BY s.population ASC
""", region="Western Ghats")

# Find impact chains
chains = await graph.query("""
    MATCH path = (t:Threat)-[:AFFECTS*1..3]->(s:Species)
    WHERE t.name = $threat
    RETURN path
""", threat="Deforestation")
```

---

## Feature Store

**Module:** [`feature_store.py`](../../src/swachhzero/data/storage/feature_store.py)

The feature store provides ML-ready features with versioning, point-in-time lookups, and consistency between training and inference.

### Feature Registration

```python
from swachhzero.data.storage.feature_store import FeatureStore

store = FeatureStore()

# Register a feature set
store.register_feature_set(
    name="air_quality_features_v2",
    features=[
        {"name": "pm25_7d_avg", "dtype": "float32", "description": "7-day PM2.5 rolling average"},
        {"name": "temperature_c", "dtype": "float32"},
        {"name": "humidity_pct", "dtype": "float32"},
        {"name": "wind_speed_ms", "dtype": "float32"},
        {"name": "ndvi_500m", "dtype": "float32", "description": "NDVI in 500m radius"},
        {"name": "population_density", "dtype": "float32"},
    ],
    entity_key="location_id",
    timestamp_key="timestamp",
)
```

### Feature Retrieval

```python
# Point-in-time lookup (training)
training_features = await store.get_historical(
    feature_set="air_quality_features_v2",
    entity_ids=["loc_001", "loc_002", "loc_003"],
    timestamps=["2024-06-15", "2024-06-16"],
)

# Latest features (inference)
live_features = await store.get_online(
    feature_set="air_quality_features_v2",
    entity_ids=["loc_001"],
)
```

---

## Data Catalog and Lineage

The [catalog registry](../../src/swachhzero/data/catalog/registry.py) tracks all datasets with metadata and lineage:

```python
from swachhzero.data.catalog.registry import DataCatalog

catalog = DataCatalog()

# Search datasets
results = catalog.search(
    query="sentinel-2 india 2024",
    modality="satellite",
)

# Get lineage for a processed dataset
lineage = catalog.get_lineage(record_id="silver_001")
# Returns: bronze_source → validation → transforms → silver_001
```

### Lineage Tracking

Every processing step records:

- **Input records** (parent IDs)
- **Transform applied** (function name, version, parameters)
- **Output record** (child ID)
- **Timestamp** and **operator** (user or system)
- **Quality score** before and after

---

## Service Ports Reference

| Service | Port | Connection String |
|---------|------|-------------------|
| PostgreSQL + PostGIS | 5432 | `postgresql://swachhzero:swachhzero@localhost:5432/swachhzero` |
| TimescaleDB | 5433 | `postgresql://swachhzero:swachhzero@localhost:5433/timeseries` |
| Redis | 6379 | `redis://localhost:6379/0` |
| Neo4j (Bolt) | 7687 | `bolt://localhost:7687` |
| Neo4j (HTTP) | 7474 | `http://localhost:7474` |
| MinIO (API) | 9000 | `http://localhost:9000` |
| MinIO (Console) | 9001 | `http://localhost:9001` |

---

## Related Documentation

- [Data Ingestion](ingestion.md) — how data enters the system
- [Data Processing](processing.md) — transforms and validation
- [Configuration](../getting-started/configuration.md) — database connection strings
- [Docker Deployment](../deployment/docker.md) — running storage services
