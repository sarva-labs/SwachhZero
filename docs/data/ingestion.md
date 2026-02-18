# Data Ingestion Guide

SwachhZero ingests data from diverse environmental sources — satellite imagery, sensor networks, ocean buoys, atmospheric stations, acoustic monitors, and socioeconomic databases. Each source has a dedicated ingestion module with standardised interfaces.

**Source:** [`src/swachhzero/data/ingestion/`](../../src/swachhzero/data/ingestion/)

---

## Ingestion Architecture

```mermaid
graph LR
    subgraph Sources
        SAT[Sentinel-2 / Landsat<br/>STAC API]
        AQ[OpenAQ<br/>Air Quality API]
        OCN[Argo / NDBC<br/>Ocean APIs]
        ATM[ERA5 / NOAA<br/>Climate APIs]
        ACO[AudioMoth<br/>Recordings]
        SOC[World Bank<br/>Indicators API]
    end

    SAT & AQ & OCN & ATM & ACO & SOC --> IP[Ingestion Pipeline]
    IP --> KF[Kafka Topic<br/>swachhzero.ingest]
    KF --> WK[Celery Worker]
    WK --> DL[Data Lake<br/>MinIO / S3]
    WK --> CAT[Data Catalog<br/>Registry]
```

---

## Satellite Imagery

**Module:** [`satellite.py`](../../src/swachhzero/data/ingestion/satellite.py)

Ingests multi-spectral satellite data via the SpatioTemporal Asset Catalog (STAC) protocol.

### Supported Sources

| Source | Resolution | Revisit | Bands | Provider |
|--------|-----------|---------|-------|----------|
| Sentinel-2 L2A | 10m | 5 days | 12 | ESA Copernicus |
| Landsat 8/9 | 30m | 16 days | 11 | USGS |
| MODIS | 250m–1km | Daily | 36 | NASA |

### Usage

```python
from swachhzero.data.ingestion.satellite import SatelliteIngester

ingester = SatelliteIngester(
    stac_api_url="https://earth-search.aws.element84.com/v1",
    collection="sentinel-2-l2a",
)

# Search for imagery
items = await ingester.search(
    bbox=[77.0, 28.4, 77.5, 28.8],
    datetime="2024-01-01/2024-01-31",
    max_cloud_cover=20,
    limit=10,
)

# Download and store in data lake
for item in items:
    record = await ingester.ingest(item, bands=["B04", "B03", "B02", "B08"])
    print(f"Ingested {record.id}: {record.size_bytes / 1e6:.1f} MB")
```

### Via API

```bash
curl -X POST http://localhost:8000/api/data/ingest \
  -H "X-API-Key: dev-key" \
  -H "Content-Type: application/json" \
  -d '{
    "source_name": "Sentinel-2 L2A",
    "modality": "satellite",
    "bbox": [77.0, 28.4, 77.5, 28.8],
    "start_date": "2024-01-01",
    "end_date": "2024-01-31",
    "options": {"max_cloud_cover": 20, "bands": ["B04","B03","B02","B08"]}
  }'
```

---

## Sensor Networks

**Module:** [`sensors.py`](../../src/swachhzero/data/ingestion/sensors.py)

Ingests real-time and historical air quality measurements.

### OpenAQ Air Quality

```python
from swachhzero.data.ingestion.sensors import OpenAQIngester

ingester = OpenAQIngester(
    api_url="https://api.openaq.org/v3",
)

# Fetch PM2.5 readings for a location
readings = await ingester.fetch(
    parameter="pm25",
    coordinates=(28.6139, 77.2090),
    radius_km=25,
    date_from="2024-01-01",
    date_to="2024-01-31",
    limit=1000,
)
```

### Supported Parameters

| Parameter | Unit | Description |
|-----------|------|-------------|
| `pm25` | µg/m³ | Fine particulate matter |
| `pm10` | µg/m³ | Coarse particulate matter |
| `o3` | ppm | Ozone |
| `no2` | ppm | Nitrogen dioxide |
| `so2` | ppm | Sulphur dioxide |
| `co` | ppm | Carbon monoxide |

---

## Ocean Data

**Module:** [`ocean.py`](../../src/swachhzero/data/ingestion/ocean.py)

### Argo Floats

Global ocean temperature and salinity profiles from the Argo programme:

```python
from swachhzero.data.ingestion.ocean import ArgoIngester

ingester = ArgoIngester()

profiles = await ingester.fetch_profiles(
    bbox=[-180, -90, 180, 90],
    date_range=("2024-01-01", "2024-03-31"),
    max_depth=2000,
)
```

### NDBC Buoys

Real-time and historical data from NOAA's National Data Buoy Center:

```python
from swachhzero.data.ingestion.ocean import NDBCIngester

ingester = NDBCIngester()

buoy_data = await ingester.fetch_station(
    station_id="46042",
    parameters=["wave_height", "sea_temp", "wind_speed"],
    date_range=("2024-01-01", "2024-06-30"),
)
```

---

## Atmospheric Data

**Module:** [`atmosphere.py`](../../src/swachhzero/data/ingestion/atmosphere.py)

### ERA5 Reanalysis

Global climate reanalysis from ECMWF's Climate Data Store:

```python
from swachhzero.data.ingestion.atmosphere import ERA5Ingester

ingester = ERA5Ingester(
    cds_api_key="your-cds-api-key",
)

data = await ingester.fetch(
    variables=["2m_temperature", "total_precipitation", "surface_pressure"],
    bbox=[60, 5, 100, 40],  # South Asia
    date_range=("2024-01-01", "2024-12-31"),
    resolution="0.25",  # degrees
)
```

### NOAA GML CO₂

Global atmospheric CO₂ concentration from the Global Monitoring Laboratory:

```python
from swachhzero.data.ingestion.atmosphere import NOAACO2Ingester

ingester = NOAACO2Ingester()

co2_data = await ingester.fetch_mauna_loa(
    date_range=("2020-01-01", "2024-12-31"),
    frequency="monthly",
)
# Returns: date, co2_ppm, trend, seasonally_adjusted
```

---

## Acoustic Monitoring

**Module:** [`acoustic.py`](../../src/swachhzero/data/ingestion/acoustic.py)

Ingests environmental audio recordings from field devices (AudioMoth, Wildlife Acoustics).

```python
from swachhzero.data.ingestion.acoustic import AcousticIngester

ingester = AcousticIngester(
    storage_bucket="swachhzero-raw",
)

# Ingest WAV recordings
records = await ingester.ingest_directory(
    path="/data/audiomoth/site_001/",
    site_id="forest-reserve-01",
    metadata={
        "device": "AudioMoth",
        "sample_rate": 48000,
        "location": {"lat": 12.9716, "lon": 77.5946},
    },
)
```

Recordings are converted to mel spectrograms for the [Acoustic Encoder](../models/foundation.md#acoustic-encoder).

---

## Socioeconomic Data

**Module:** [`socioeconomic.py`](../../src/swachhzero/data/ingestion/socioeconomic.py)

Fetches development indicators from the World Bank API and other public sources.

```python
from swachhzero.data.ingestion.socioeconomic import WorldBankIngester

ingester = WorldBankIngester()

indicators = await ingester.fetch(
    indicators=[
        "EN.ATM.CO2E.PC",     # CO₂ emissions per capita
        "EG.ELC.RNEW.ZS",     # Renewable electricity share
        "AG.LND.FRST.ZS",     # Forest area percentage
        "SP.POP.TOTL",        # Total population
    ],
    countries=["IND", "BRA", "USA", "CHN"],
    date_range=("2000", "2023"),
)
```

---

## Adding Custom Data Sources

Implement the base ingester interface to add new data sources:

```python
from swachhzero.data.ingestion import BaseIngester

class MyCustomIngester(BaseIngester):
    """Ingester for a custom data source."""

    source_name = "my-custom-source"
    modality = "sensor"  # satellite, sensor, atmosphere, ocean, acoustic, socioeconomic

    async def search(self, **kwargs):
        """Discover available data items."""
        ...

    async def ingest(self, item, **kwargs):
        """Download and store a single data item."""
        raw_data = await self._download(item)
        record = await self._store(raw_data, tier="bronze")
        await self._register(record)  # add to data catalog
        return record

    async def validate(self, record):
        """Run quality checks on ingested data."""
        ...
```

Register the new source in the [catalog registry](../../src/swachhzero/data/catalog/registry.py):

```python
from swachhzero.data.catalog.registry import register_source

register_source(
    name="My Custom Source",
    ingester_class=MyCustomIngester,
    modality="sensor",
    schedule="0 */6 * * *",  # cron: every 6 hours
)
```

---

## Ingestion Tasks

Background ingestion is managed by [Celery workers](../../src/swachhzero/tasks/ingestion.py):

```bash
# Start ingestion worker
celery -A swachhzero.tasks.worker worker -Q ingestion --concurrency=4
```

---

## Related Documentation

- [Data Processing](processing.md) — transform and validate ingested data
- [Storage Architecture](storage.md) — where data is stored
- [REST API — Data Endpoints](../api/rest.md#data-endpoints) — trigger ingestion via API
