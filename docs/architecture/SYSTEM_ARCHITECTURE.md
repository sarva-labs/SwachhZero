# SwachhZero — System Architecture

> **Version**: 2.0.0-rc1  
> **Status**: Pre-release Architecture Specification  
> **Authors**: SwachhZero Core Engineering Team  
> **Last Updated**: 2026
> **Target Release**: Public GitHub — Q3 2026  
> **Classification**: Open Source (Apache 2.0)

---

## Table of Contents

1. [System Overview & Vision](#1-system-overview--vision)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Data Architecture](#3-data-architecture)
4. [ML/AI Model Layer — Detailed Architecture](#4-mlai-model-layer--detailed-architecture)
5. [Infrastructure Architecture](#5-infrastructure-architecture)
6. [Security Architecture](#6-security-architecture)
7. [API Design](#7-api-design)
8. [Technology Stack](#8-technology-stack)
9. [Repository Structure](#9-repository-structure)
10. [Scalability & Performance](#10-scalability--performance)
11. [Component Interaction Diagrams](#11-component-interaction-diagrams)
12. [Appendices](#12-appendices)

---

## 1. System Overview & Vision

### 1.1 Mission Statement

SwachhZero is an **open-source AI platform that integrates multi-modal earth observation data to monitor, predict, and optimize planetary health outcomes**. The system fuses satellite imagery, ground-sensor networks, ocean telemetry, atmospheric models, biodiversity acoustics, and socioeconomic indicators into a unified intelligence layer that serves researchers, governments, NGOs, and citizens worldwide.

The name "SwachhZero" reflects the convergence of two ideas: *Swachh* (Sanskrit: clean/pure) and *Zero* (the target state — zero ecological debt). The platform's thesis is that **planetary well-being is a solvable optimization problem** when the right data, models, and incentive structures are combined with production-grade engineering.

**Rationale**: Existing earth observation systems (Copernicus, NASA Earthdata, Google Earth Engine) are powerful but siloed. Climate models, biodiversity trackers, and socioeconomic dashboards operate independently. SwachhZero provides the missing integration layer — a unified AI system that reasons across all planetary data modalities simultaneously, drawing from the approach of DeepMind's AlphaFold (solving protein structure by fusing sequence + structural data) and applying it to earth systems science.

### 1.2 Target Users

| User Segment | Primary Use Cases | Access Pattern |
|---|---|---|
| **Climate Researchers** | Foundation model fine-tuning, custom analysis pipelines, dataset access | API + Jupyter integration |
| **Government Agencies** | Real-time environmental monitoring, policy simulation, early warning | Dashboard + Alerts |
| **NGOs & Nonprofits** | Impact measurement, grant reporting, field data collection | Dashboard + Mobile |
| **Institutional Investors** | ESG risk scoring, climate risk assessment, portfolio screening | API + Batch Reports |
| **Citizen Scientists** | Data contribution, local monitoring, community engagement | Mobile App + Portal |
| **Municipal Corporations** | Waste management optimization, urban heat mapping, air quality | Dashboard + API |
| **Academic Institutions** | Reproducible research, model benchmarking, dataset curation | API + Notebooks |

### 1.3 Design Principles

Every architectural decision in SwachhZero is governed by six non-negotiable principles:

1. **Scalability**: The system must handle petabyte-scale earth observation data. All components are horizontally scalable. No single points of failure exist in the data or inference paths. We follow Google's "design for 10x" philosophy — every component is built to handle 10x current projected load without architectural changes.

2. **Reproducibility**: Every model prediction must be traceable to a specific data version, model checkpoint, and configuration. Inspired by DeepMind's internal reproducibility standards and the ML reproducibility crisis literature (Pineau et al., 2021 — "Improving Reproducibility in Machine Learning Research"), we enforce deterministic pipelines with full provenance tracking.

3. **Interpretability**: No black-box predictions reach end users. Every model output includes confidence intervals, attention visualizations, feature attributions, or counterfactual explanations. This follows the EU AI Act's "right to explanation" framework and DeepMind's own responsible AI principles.

4. **Scientific Validity**: Model architectures and evaluation protocols are grounded in peer-reviewed earth science literature. We adopt the FAIR data principles (Findable, Accessible, Interoperable, Reusable) and OGC standards for geospatial data.

5. **Privacy-Preserving**: Cross-institutional collaboration uses federated learning. No raw citizen data leaves the collection jurisdiction. Differential privacy mechanisms protect individual contributions. This aligns with GDPR, India's DPDP Act 2023, and WHO data sharing guidelines.

6. **Open Source**: Every component — from training code to model weights to evaluation datasets — is released under Apache 2.0. Proprietary dependencies are strictly avoided. This mirrors the approach of Hugging Face, PyTorch, and the Allen Institute for AI (AI2).

### 1.4 System Context

```mermaid
C4Context
    title SwachhZero System Context Diagram

    Person[Researcher, Uses API and notebooks]
    Person[Government Official, Uses dashboard and alerts]
    Person[Citizen Scientist, Uses mobile app]
    Person[NGO Worker, Uses dashboard and reports]

    System[SwachhZero Platform, AI platform for planetary well-being]

    System_Ext[Copernicus Hub, Sentinel satellite data]
    System_Ext[NASA Earthdata, Landsat and MODIS]
    System_Ext[ECMWF CAMS, Atmospheric composition data]
    System_Ext[Argo Program, Ocean float telemetry]
    System_Ext[World Bank API, Socioeconomic indicators]
    System_Ext[BirdNET, Biodiversity acoustic analysis]
```

### 1.5 Key Architectural Decisions Record

| ID | Decision | Rationale | Alternatives Considered |
|---|---|---|---|
| ADR-001 | Microservices over monolith | Independent scaling of data ingestion vs. ML inference; team autonomy | Monolith (rejected: scaling bottleneck), Modular monolith (rejected: deployment coupling) |
| ADR-002 | PyTorch 2.x as primary ML framework | torch.compile for performance, dominant in research, JAX interop via jax2torch | JAX/Flax (retained for PINNs), TensorFlow (rejected: declining research adoption) |
| ADR-003 | Kubernetes as orchestration layer | Industry standard, multi-cloud portable, ecosystem maturity | Nomad (rejected: smaller ecosystem), ECS (rejected: AWS lock-in) |
| ADR-004 | Apache Kafka for event streaming | Exactly-once semantics, proven at scale, broad connector ecosystem | Pulsar (considered: superior multi-tenancy but smaller community), Redis Streams (rejected: persistence concerns) |
| ADR-005 | PostGIS for geospatial data | PostgreSQL ecosystem, mature spatial indexing, FOSS | MongoDB geospatial (rejected: weaker spatial query), BigQuery GIS (rejected: vendor lock-in) |
| ADR-006 | GraphQL alongside REST | Complex relational queries for ecosystem models; REST for simple CRUD | gRPC (retained for internal service-to-service), REST-only (rejected: over/under-fetching for dashboard) |
| ADR-007 | Federated Learning via Flower framework | Production-ready FL, framework-agnostic, supports differential privacy | PySyft (rejected: less mature serving), TFF (rejected: TensorFlow-only) |
| ADR-008 | DVC for data versioning | Git-native workflow, storage-agnostic, pipeline DAG support | LakeFS (considered: better for large orgs), Git LFS (rejected: no pipeline support) |
| ADR-009 | Next.js 15 for frontend | SSR for SEO, React Server Components, excellent DX | SvelteKit (rejected: smaller ecosystem for geospatial libs), Remix (rejected: less community adoption) |
| ADR-010 | Rust for performance-critical paths | Memory safety without GC, 10-100x speedup for raster processing | C++ (rejected: memory safety concerns in OSS), Go (rejected: no SIMD/GPU interop) |

---

## 2. High-Level Architecture

### 2.1 Architecture Overview

SwachhZero follows a **layered microservices architecture** with event-driven communication between layers and synchronous communication within layers. The system is decomposed into seven major subsystems, each independently deployable and scalable.

```mermaid
graph TB
    subgraph External Data Sources
        SAT[Satellite Imagery<br/>Sentinel, Landsat, MODIS]
        SENSOR[Sensor Networks<br/>IoT, Weather Stations]
        OCEAN[Ocean Readings<br/>Argo Floats, Buoys]
        ATMO[Atmospheric Data<br/>CAMS, ERA5]
        BIO[Biodiversity Acoustics<br/>AudioMoth, BirdNET]
        SOCIO[Socioeconomic Data<br/>World Bank, UN SDG]
    end

    subgraph Layer 1 - Data Ingestion
        DI_SAT[Satellite Ingestion Service]
        DI_SENSOR[Sensor Ingestion Service]
        DI_OCEAN[Ocean Telemetry Service]
        DI_ATMO[Atmospheric Ingestion Service]
        DI_BIO[Acoustic Ingestion Service]
        DI_SOCIO[Socioeconomic ETL Service]
    end

    subgraph Layer 2 - Event Bus
        KAFKA[Apache Kafka Cluster<br/>Event Streaming Backbone]
    end

    subgraph Layer 3 - Data Processing and Storage
        SPARK[Apache Spark<br/>Batch Processing]
        FLINK[Apache Flink<br/>Stream Processing]
        DL[Data Lake<br/>Object Storage - MinIO/S3]
        FS[Feature Store<br/>Feast]
        TSDB[Time-Series DB<br/>TimescaleDB]
        GEO[Geospatial DB<br/>PostGIS]
        GRAPH[Graph DB<br/>Neo4j]
        CATALOG[Data Catalog<br/>DataHub]
    end

    subgraph Layer 4 - ML and AI Models
        EFM[Earth Foundation Model<br/>Multi-modal Transformer]
        PINN[Physics-Informed NNs<br/>Climate Dynamics]
        GNN[Graph Neural Networks<br/>Ecosystem Modeling]
        RL[Reinforcement Learning<br/>Policy Optimization]
        FL[Federated Learning<br/>Cross-Institution Training]
    end

    subgraph Layer 5 - Inference and Serving
        SERVE[Model Serving<br/>TorchServe / Triton]
        BATCH[Batch Prediction<br/>Spark ML]
        RT[Real-time Inference<br/>FastAPI Workers]
        CACHE[Prediction Cache<br/>Redis Cluster]
    end

    subgraph Layer 6 - API Gateway
        GW[API Gateway<br/>Kong / Envoy]
        REST[REST API<br/>FastAPI]
        GQL[GraphQL API<br/>Strawberry]
        WS[WebSocket Server<br/>Real-time Streams]
    end

    subgraph Layer 7 - Frontend
        DASH[Monitoring Dashboard<br/>Next.js + Deck.gl]
        MAP[Interactive Maps<br/>Mapbox GL]
        SIM[Scenario Planning<br/>Policy Simulator]
        CITIZEN[Citizen Science Portal<br/>Data Contribution]
    end

    subgraph Cross-Cutting - MLOps and Orchestration
        MLFLOW[MLflow<br/>Experiment Tracking]
        DVC_SYS[DVC<br/>Data Versioning]
        WANDB[Weights and Biases<br/>Model Registry]
        AIRFLOW[Apache Airflow<br/>Pipeline Orchestration]
        ARGO[Argo Workflows<br/>K8s-native Pipelines]
    end

    SAT --> DI_SAT
    SENSOR --> DI_SENSOR
    OCEAN --> DI_OCEAN
    ATMO --> DI_ATMO
    BIO --> DI_BIO
    SOCIO --> DI_SOCIO

    DI_SAT --> KAFKA
    DI_SENSOR --> KAFKA
    DI_OCEAN --> KAFKA
    DI_ATMO --> KAFKA
    DI_BIO --> KAFKA
    DI_SOCIO --> KAFKA

    KAFKA --> SPARK
    KAFKA --> FLINK
    SPARK --> DL
    FLINK --> DL
    DL --> FS
    DL --> TSDB
    DL --> GEO
    DL --> GRAPH
    DL --> CATALOG

    FS --> EFM
    FS --> PINN
    FS --> GNN
    FS --> RL
    FS --> FL

    EFM --> SERVE
    PINN --> SERVE
    GNN --> SERVE
    RL --> BATCH
    FL --> EFM

    SERVE --> CACHE
    BATCH --> CACHE
    RT --> CACHE

    CACHE --> GW
    GW --> REST
    GW --> GQL
    GW --> WS

    REST --> DASH
    GQL --> MAP
    WS --> SIM
    REST --> CITIZEN
```

### 2.2 Subsystem Descriptions

#### 2.2.1 Data Ingestion Layer

The Data Ingestion Layer is responsible for acquiring, validating, and normalizing data from six primary modality categories. Each ingestion service runs as an independent Kubernetes deployment with its own scaling policy.

**Satellite Ingestion Service**

| Attribute | Specification |
|---|---|
| Data Sources | Copernicus Open Access Hub (Sentinel-1/2/3/5P), USGS EarthExplorer (Landsat 8/9), NASA LAADS DAAC (MODIS/VIIRS) |
| Ingestion Method | SentinelSat API + STAC (SpatioTemporal Asset Catalog) compliant crawlers |
| Data Volume | ~5 TB/day (Sentinel-2 global coverage), ~2 TB/day (Landsat), ~500 GB/day (MODIS) |
| Processing | Cloud-Optimized GeoTIFF (COG) conversion, tile indexing via MGRS grid, atmospheric correction (Sen2Cor) |
| Scheduling | Cron-triggered batch pulls (6h intervals) + webhook-triggered on new scene availability |
| Quality Control | Cloud mask generation (s2cloudless), nodata detection, geometric accuracy validation against GCPs |

**Rationale**: STAC is the emerging standard for spatiotemporal data catalogs, adopted by Microsoft Planetary Computer, Google Earth Engine, and AWS Earth. COG format enables HTTP range requests for efficient partial reads, critical for tiled model inference.

**Sensor Network Ingestion Service**

| Attribute | Specification |
|---|---|
| Data Sources | MQTT brokers for IoT sensors, NOAA ISD (weather stations), OpenAQ (air quality), municipal IoT networks |
| Protocols | MQTT 5.0 for IoT, HTTP REST for station APIs, OGC SensorThings API |
| Data Volume | ~100M sensor readings/day across all networks |
| Processing | Outlier detection (z-score + IQR), gap filling (linear interpolation for <1h gaps), unit normalization |
| Latency Target | <30 seconds from sensor reading to Kafka topic |
| Quality Control | Sensor health monitoring, calibration drift detection, duplicate deduplication |

**Ocean Telemetry Service**

| Attribute | Specification |
|---|---|
| Data Sources | Argo Program (4000+ profiling floats), NDBC (ocean buoys), Saildrone missions, OceanSITES |
| Data Types | Temperature/salinity profiles (0-2000m depth), surface currents, wave height, biogeochemical parameters |
| Ingestion Method | Argo GDAC FTP sync, ERDDAP API for buoy data, GTS (Global Telecommunication System) feed |
| Data Volume | ~10 GB/day (Argo profiles), ~5 GB/day (buoy data) |
| Processing | WOD quality flags, profile interpolation to standard depths, coordinate validation |

**Atmospheric Data Service**

| Attribute | Specification |
|---|---|
| Data Sources | ECMWF CAMS (Copernicus Atmosphere Monitoring Service), ERA5 reanalysis, GFS forecasts |
| Data Types | Aerosol optical depth, greenhouse gas concentrations, meteorological fields (T, RH, wind, pressure) |
| Format | GRIB2 and NetCDF4, converted to Zarr for cloud-native access |
| Data Volume | ~2 TB/day (ERA5 hourly global), ~500 GB/day (CAMS near-real-time) |
| Processing | Regridding to common resolution (0.25 degree), variable standardization, temporal alignment |

**Rationale**: Zarr format is chosen over traditional NetCDF for cloud storage because it supports chunked, compressed, N-dimensional arrays with parallel read/write — essential for distributed ML training on atmospheric data. This follows the Pangeo community standards.

**Biodiversity Acoustic Monitoring Service**

| Attribute | Specification |
|---|---|
| Data Sources | AudioMoth deployments, BirdNET API, Rainforest Connection (RFCx), citizen science uploads (xeno-canto) |
| Data Types | Raw audio (WAV/FLAC, 44.1-96 kHz), mel spectrograms, species detection events |
| Ingestion Method | Edge inference on AudioMoth (BirdNET-Lite) + raw upload for reprocessing; API polling for community platforms |
| Data Volume | ~200 GB/day raw audio, ~5 GB/day processed spectrograms |
| Processing | Spectrogram generation (n_fft=2048, hop=512, n_mels=128), noise reduction (spectral gating), species embedding extraction |

**Socioeconomic Data Service**

| Attribute | Specification |
|---|---|
| Data Sources | World Bank Open Data, UN SDG Indicators, WHO GHO, national census databases, OpenStreetMap |
| Data Types | Tabular indicators (GDP, HDI, health metrics), administrative boundaries, POI data |
| Ingestion Method | Scheduled API pulls (daily for real-time, weekly for quarterly indicators), SDMX protocol for statistical agencies |
| Data Volume | ~1 GB/day (incremental updates), ~50 GB (full historical backfill) |
| Processing | Missing value imputation (multiple imputation by chained equations), indicator normalization, spatial join to admin boundaries |

#### 2.2.2 Data Processing & Storage Layer

This layer transforms raw ingested data into analysis-ready features and persists them across purpose-built storage systems.

**Data Lake (Object Storage)**

- **Technology**: MinIO (self-hosted, S3-compatible) with GCS/S3 for multi-cloud
- **Organization**: Medallion architecture (Bronze → Silver → Gold)
  - **Bronze**: Raw data exactly as received, immutable, partitioned by source/date
  - **Silver**: Cleaned, validated, schema-enforced, deduplicated
  - **Gold**: Feature-engineered, joined across modalities, ML-ready
- **Format Standards**: Parquet for tabular, COG for raster, Zarr for N-dimensional, Arrow for in-memory
- **Retention**: Bronze (indefinite), Silver (5 years rolling), Gold (tied to model versions)
- **Access Control**: Bucket-level IAM + row-level security for sensitive datasets

**Rationale**: The Medallion architecture (coined by Databricks) provides clear data quality tiers. We prefer MinIO over direct cloud storage for portability — deployments in air-gapped environments (military, certain government agencies) require on-premises object storage.

**Feature Store**

- **Technology**: Feast (open-source) with Redis for online serving, Parquet for offline
- **Purpose**: Serve consistent feature vectors for training and inference, preventing training-serving skew
- **Feature Groups**:
  - `satellite_features`: NDVI, EVI, land surface temperature, cloud fraction per tile
  - `atmospheric_features`: PM2.5, O3, CO2, temperature anomaly per grid cell
  - `ocean_features`: SST anomaly, mixed layer depth, chlorophyll-a per Argo region
  - `biodiversity_features`: Species richness index, acoustic diversity index per monitoring station
  - `socioeconomic_features`: GDP per capita, urbanization rate, waste generation per admin region
- **Materialization**: Hourly for real-time features, daily for batch features

**Time-Series Database**

- **Technology**: TimescaleDB (PostgreSQL extension)
- **Rationale**: Native PostgreSQL compatibility (joins with PostGIS), continuous aggregates, compression (10-20x), chunk-based partitioning. Benchmarked at 1M inserts/second on commodity hardware.
- **Schema**: Hypertable per data source, automatic chunk management by time interval
- **Retention Policies**: Raw (90 days), hourly aggregates (2 years), daily aggregates (indefinite)

**Geospatial Database**

- **Technology**: PostGIS 3.4+ on PostgreSQL 16
- **Rationale**: De facto standard for vector geospatial data, supports raster operations, integrates with QGIS/GDAL ecosystem, GIST indexing for spatial queries
- **Use Cases**: Administrative boundary lookups, point-in-polygon queries for sensor data, spatial joins between satellite tiles and ground truth
- **Indexing**: GIST indexes on geometry columns, BRIN indexes on timestamp columns for time-range queries

**Graph Database**

- **Technology**: Neo4j 5.x (Community Edition for OSS, Enterprise for production)
- **Rationale**: Ecosystem relationships are inherently graph-structured. Species interactions, food webs, supply chains, and policy dependencies are best modeled as property graphs. Cypher query language has the best developer ergonomics for graph traversal.
- **Use Cases**: Ecosystem modeling (species → habitat → threat relationships), supply chain traceability, policy impact propagation analysis
- **Schema**: Nodes (Species, Habitat, Region, Policy, Indicator), Relationships (DEPENDS_ON, THREATENS, INHABITS, AFFECTS)

#### 2.2.3 ML/AI Model Layer

Detailed in [Section 4](#4-mlai-model-layer--detailed-architecture).

#### 2.2.4 Inference & Serving Layer

**Model Serving Infrastructure**

| Component | Technology | Use Case |
|---|---|---|
| GPU Inference Server | NVIDIA Triton Inference Server | High-throughput batch inference for foundation model |
| CPU Inference | TorchServe on K8s | Lightweight models (fraud detection, anomaly scoring) |
| Real-time API Workers | FastAPI + uvicorn | Sub-100ms predictions for dashboard queries |
| Batch Prediction | Apache Spark ML pipelines | Daily/weekly large-scale scoring jobs |
| Prediction Cache | Redis Cluster (6 nodes) | Cache frequent predictions, TTL-based invalidation |

**Serving Architecture**:

```mermaid
graph LR
    REQ[Inference Request] --> LB[Load Balancer]
    LB --> CACHE_CHECK{Redis Cache<br/>Hit?}
    CACHE_CHECK -->|Yes| CACHED[Return Cached Result]
    CACHE_CHECK -->|No| ROUTER[Model Router]
    ROUTER -->|GPU Model| TRITON[Triton Server<br/>Earth Foundation Model]
    ROUTER -->|CPU Model| TORCH[TorchServe<br/>Lightweight Models]
    ROUTER -->|Batch| SPARK_INF[Spark Batch<br/>Scoring Pipeline]
    TRITON --> POSTPROC[Post-processing<br/>+ Explainability]
    TORCH --> POSTPROC
    POSTPROC --> CACHE_WRITE[Write to Redis]
    CACHE_WRITE --> RESPONSE[Return Response]
```

**Model Versioning and Canary Deployment**:
- All models are versioned in MLflow Model Registry
- New model versions are deployed via canary releases (10% → 50% → 100% traffic)
- Automated rollback triggers: prediction latency p99 > 500ms, error rate > 1%, drift score > threshold
- Shadow mode: new models receive production traffic but results are not served, only logged for comparison

**Rationale**: Triton Inference Server is chosen over TFServing because it supports PyTorch, ONNX, TensorFlow, and custom Python backends — essential for our multi-framework model zoo. Its dynamic batching and model ensembling capabilities reduce GPU cost by 40-60% compared to naive deployment.

#### 2.2.5 API Gateway

- **Technology**: Kong Gateway (OSS) with Envoy sidecar proxies via Istio service mesh
- **Features**: Rate limiting, authentication, request/response transformation, circuit breaking, load balancing
- **API Types**: REST (primary), GraphQL (complex queries), WebSocket (real-time streaming), gRPC (internal service-to-service)
- **Documentation**: OpenAPI 3.1 spec auto-generated from FastAPI, GraphQL schema introspection

#### 2.2.6 Frontend Dashboard

- **Technology**: Next.js 15 with React 19, Deck.gl for WebGL-accelerated geospatial visualization, Mapbox GL JS for base maps
- **Key Modules**:
  - **Real-time Monitoring**: Live sensor feeds, satellite imagery viewers, alert panels
  - **Interactive Maps**: Multi-layer geospatial visualization with temporal controls
  - **Scenario Planning**: Policy simulation interface with what-if parameter adjustment
  - **Citizen Science Portal**: Data upload, validation feedback, contribution tracking
- **Performance**: Core Web Vitals compliant (LCP < 2.5s, FID < 100ms, CLS < 0.1)

#### 2.2.7 Orchestration & MLOps

| Component | Technology | Purpose |
|---|---|---|
| Experiment Tracking | MLflow + Weights & Biases | Hyperparameter logging, metric comparison, artifact storage |
| Model Registry | MLflow Model Registry | Centralized model versioning, stage transitions (Staging → Production) |
| Feature Store | Feast | Consistent feature serving for training and inference |
| Pipeline Orchestration | Apache Airflow + Argo Workflows | DAG-based scheduling (Airflow) + K8s-native ML pipelines (Argo) |
| Data Versioning | DVC 3.x | Git-native data and model versioning with remote storage |
| CI/CD for ML | GitHub Actions + CML (Continuous Machine Learning) | Automated training on PR, model performance comparison |

**Rationale**: We use both Airflow and Argo Workflows because they serve different purposes. Airflow excels at scheduled DAG orchestration (ETL jobs, retraining schedules) with a mature UI and alerting system. Argo Workflows is Kubernetes-native and handles dynamic, parallelized ML pipeline steps (distributed training, hyperparameter search) more efficiently. This dual-orchestrator pattern is used at Spotify, Netflix, and Lyft.

---

## 3. Data Architecture

### 3.1 Data Catalog & Lineage Tracking

**Technology**: DataHub (LinkedIn open-source) for data catalog, Apache Atlas for lineage

**Data Catalog Schema**:

```yaml
# Example catalog entry for Sentinel-2 dataset
dataset:
  id: "sentinel2-l2a-global"
  name: "Sentinel-2 Level-2A Surface Reflectance"
  description: "Atmospherically corrected Sentinel-2 imagery at 10-60m resolution"
  owner: "data-engineering-team"
  domain: "satellite-imagery"
  tags:
    - satellite
    - optical
    - multispectral
    - copernicus
  schema:
    format: "Cloud-Optimized GeoTIFF"
    bands:
      - name: B02
        description: Blue
        wavelength_nm: 490
        resolution_m: 10
      - name: B03
        description: Green
        wavelength_nm: 560
        resolution_m: 10
      - name: B04
        description: Red
        wavelength_nm: 665
        resolution_m: 10
      - name: B08
        description: NIR
        wavelength_nm: 842
        resolution_m: 10
      - name: B11
        description: SWIR
        wavelength_nm: 1610
        resolution_m: 20
      - name: SCL
        description: Scene Classification Layer
        resolution_m: 20
  spatial_coverage:
    type: global
    crs: "EPSG:4326"
    tile_grid: "MGRS"
  temporal_coverage:
    start: "2015-06-23"
    end: "present"
    cadence: "5 days"
  quality:
    cloud_mask_available: true
    atmospheric_correction: "Sen2Cor"
    geometric_accuracy_m: 12.5
  lineage:
    source: "Copernicus Open Access Hub"
    ingestion_pipeline: "satellite-ingestion-sentinel2"
    processing_pipeline: "satellite-processing-cog-conversion"
    last_updated: "2026-01-01T00:00:00Z"  # Example timestamp
  access:
    storage_location: "s3://swachhzero-bronze/satellite/sentinel2/"
    access_level: "public"
    license: "Copernicus Open Licence"
```

**Lineage Tracking**:

Every data transformation is logged with:
- Input dataset version (DVC hash or catalog ID)
- Transformation code version (Git SHA)
- Output dataset version
- Execution timestamp and duration
- Compute resources used

This enables "time-travel" — reconstructing the exact data state used for any historical model training run.

```mermaid
graph LR
    RAW_S2[Sentinel-2 Raw<br/>Bronze Layer] -->|Sen2Cor + COG| CLEAN_S2[Sentinel-2 L2A<br/>Silver Layer]
    RAW_WX[Weather Station Raw<br/>Bronze Layer] -->|QC + Gap Fill| CLEAN_WX[Weather Cleaned<br/>Silver Layer]
    CLEAN_S2 -->|NDVI Calculation| FEAT_SAT[Satellite Features<br/>Gold Layer]
    CLEAN_WX -->|Aggregation| FEAT_WX[Weather Features<br/>Gold Layer]
    FEAT_SAT -->|Spatial Join| TRAINING_SET[Training Dataset<br/>v2.3.1]
    FEAT_WX -->|Spatial Join| TRAINING_SET
    TRAINING_SET -->|DVC tracked| MODEL[Earth Foundation Model<br/>v1.2.0]
```

### 3.2 Multi-Modal Data Schemas

#### 3.2.1 Satellite Tile Schema

```protobuf
// satellite_tile.proto — Satellite imagery tile schema
message SatelliteTile {
  string tile_id = 1;           // MGRS tile identifier e.g. "32TQM"
  string source = 2;            // "sentinel2", "landsat8", "modis"
  string product_level = 3;     // "L1C", "L2A", "L3"
  
  Timestamp acquisition_time = 4;
  Timestamp processing_time = 5;
  
  BoundingBox bbox = 6;
  string crs = 7;               // "EPSG:32632"
  float resolution_m = 8;       // Ground sample distance
  
  repeated Band bands = 9;
  CloudMask cloud_mask = 10;
  QualityFlags quality = 11;
  
  string storage_uri = 12;      // "s3://bucket/path/tile.tif"
  int64 file_size_bytes = 13;
  string checksum_sha256 = 14;
  
  map<string, string> metadata = 15;
}

message Band {
  string name = 1;              // "B04", "NDVI"
  string description = 2;
  float wavelength_nm = 3;
  float bandwidth_nm = 4;
  float resolution_m = 5;
  DataType dtype = 6;           // UINT16, FLOAT32
  float scale_factor = 7;
  float offset = 8;
  float nodata_value = 9;
}

message CloudMask {
  float cloud_fraction = 1;     // 0.0 - 1.0
  string algorithm = 2;         // "s2cloudless", "Fmask"
  string mask_uri = 3;
}

message QualityFlags {
  bool geometric_valid = 1;
  bool radiometric_valid = 2;
  float spatial_coverage = 3;   // Fraction of tile with valid data
  repeated string warnings = 4;
}
```

#### 3.2.2 Time-Series Observation Schema

```sql
-- TimescaleDB hypertable for sensor observations
CREATE TABLE sensor_observations (
    time            TIMESTAMPTZ     NOT NULL,
    sensor_id       TEXT            NOT NULL,
    station_id      TEXT            NOT NULL,
    parameter       TEXT            NOT NULL,  -- 'temperature', 'pm25', 'humidity'
    value           DOUBLE PRECISION NOT NULL,
    unit            TEXT            NOT NULL,  -- 'celsius', 'ug_m3', 'percent'
    quality_flag    SMALLINT        DEFAULT 0, -- 0=good, 1=suspect, 2=bad
    latitude        DOUBLE PRECISION,
    longitude       DOUBLE PRECISION,
    elevation_m     DOUBLE PRECISION,
    source          TEXT            NOT NULL,
    raw_value       DOUBLE PRECISION,         -- Pre-calibration value
    calibration_id  TEXT                       -- Reference to calibration record
);

SELECT create_hypertable('sensor_observations', 'time',
    chunk_time_interval => INTERVAL '1 day',
    number_partitions => 4
);

-- Continuous aggregate for hourly means
CREATE MATERIALIZED VIEW sensor_hourly
WITH (timescaledb.continuous) AS
SELECT
    time_bucket('1 hour', time) AS hour,
    station_id,
    parameter,
    AVG(value) AS mean_value,
    MIN(value) AS min_value,
    MAX(value) AS max_value,
    STDDEV(value) AS std_value,
    COUNT(*) AS observation_count
FROM sensor_observations
WHERE quality_flag < 2
GROUP BY hour, station_id, parameter;
```

#### 3.2.3 Acoustic Spectrogram Schema

```python
# Acoustic monitoring data schema (Pydantic)
from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional
import numpy as np

class AcousticRecording(BaseModel):
    recording_id: str = Field(description="UUID for this recording")
    station_id: str = Field(description="Monitoring station identifier")
    start_time: datetime
    duration_seconds: float
    sample_rate_hz: int = Field(default=44100)
    bit_depth: int = Field(default=16)
    channels: int = Field(default=1)
    
    # Location
    latitude: float
    longitude: float
    elevation_m: Optional[float] = None
    habitat_type: str = Field(description="forest, wetland, urban, grassland, marine")
    
    # Storage
    raw_audio_uri: str = Field(description="s3://bucket/audio/recording.flac")
    spectrogram_uri: Optional[str] = Field(description="s3://bucket/spectrograms/recording.zarr")
    file_size_bytes: int
    
    # Processing metadata
    noise_level_db: Optional[float] = None
    signal_to_noise_ratio: Optional[float] = None
    weather_conditions: Optional[dict] = None  # temp, wind, rain
    
    # Species detections (post-BirdNET processing)
    detections: list = Field(default_factory=list)
    # Each detection: {species, confidence, start_s, end_s, frequency_range_hz}

class SpectrogramConfig(BaseModel):
    """Standard spectrogram generation parameters for consistency"""
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    fmin: float = 50.0    # Hz — excludes sub-bass noise
    fmax: float = 15000.0 # Hz — covers most bird/insect vocalizations
    power: float = 2.0    # Power spectrogram
    normalized: bool = True
    # Output shape: (n_mels, time_frames) where time_frames = duration * sample_rate / hop_length
```

#### 3.2.4 Socioeconomic Indicator Schema

```sql
-- PostGIS table for socioeconomic indicators
CREATE TABLE socioeconomic_indicators (
    id              SERIAL PRIMARY KEY,
    region_id       TEXT NOT NULL,          -- ISO 3166-2 or custom admin ID
    region_name     TEXT NOT NULL,
    admin_level     SMALLINT NOT NULL,      -- 0=country, 1=state, 2=district, 3=municipality
    geometry        GEOMETRY(MultiPolygon, 4326),
    
    indicator_code  TEXT NOT NULL,          -- 'GDP_PER_CAPITA', 'WASTE_GENERATION_KG_DAY'
    indicator_name  TEXT NOT NULL,
    value           DOUBLE PRECISION,
    unit            TEXT NOT NULL,
    year            INTEGER NOT NULL,
    quarter         SMALLINT,              -- NULL for annual indicators
    
    source          TEXT NOT NULL,          -- 'world_bank', 'un_sdg', 'census'
    confidence      TEXT,                  -- 'measured', 'estimated', 'projected'
    methodology     TEXT,
    
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    updated_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX idx_socio_region ON socioeconomic_indicators USING GIST (geometry);
CREATE INDEX idx_socio_indicator ON socioeconomic_indicators (indicator_code, year);
CREATE INDEX idx_socio_admin ON socioeconomic_indicators (region_id, admin_level);
```

### 3.3 Data Versioning Strategy

**Tool**: DVC 3.x with remote storage backends (GCS primary, S3 secondary)

**Versioning Hierarchy**:

```
Level 1 — Source Version
  Each raw dataset pull is tagged: sentinel2-raw-YYYY-MM-DD
  
Level 2 — Processing Version  
  Each pipeline run produces versioned outputs
  DVC pipeline DAG ensures reproducibility
  
Level 3 — Feature Version
  Feature store snapshots are versioned
  Training datasets reference specific feature versions
  
Level 4 — Model Version
  Each trained model references its training data version
  Full lineage: model → training data → features → processed data → raw data
```

**DVC Pipeline Definition**:

```yaml
# dvc.yaml — Reproducible ML pipeline
stages:
  ingest-sentinel2:
    cmd: python -m swachhzero.ingestion.satellite --source sentinel2 --date ${date}
    deps:
      - swachhzero/ingestion/satellite.py
    params:
      - ingestion.sentinel2.bands
      - ingestion.sentinel2.cloud_threshold
    outs:
      - data/bronze/satellite/sentinel2/${date}/

  process-satellite:
    cmd: python -m swachhzero.processing.satellite
    deps:
      - data/bronze/satellite/sentinel2/${date}/
      - swachhzero/processing/satellite.py
    params:
      - processing.satellite.target_resolution
      - processing.satellite.atmospheric_correction
    outs:
      - data/silver/satellite/${date}/
    metrics:
      - metrics/satellite_processing.json:
          cache: false

  compute-features:
    cmd: python -m swachhzero.features.compute --modalities satellite,atmospheric,sensor
    deps:
      - data/silver/satellite/${date}/
      - data/silver/atmospheric/${date}/
      - data/silver/sensor/${date}/
      - swachhzero/features/compute.py
    params:
      - features.satellite.indices
      - features.atmospheric.variables
      - features.sensor.aggregations
    outs:
      - data/gold/features/${date}/

  train-foundation-model:
    cmd: >
      torchrun --nproc_per_node=8
      -m swachhzero.training.train_foundation
      --config configs/foundation_model.yaml
    deps:
      - data/gold/features/
      - swachhzero/models/foundation/
      - configs/foundation_model.yaml
    params:
      - training.foundation.epochs
      - training.foundation.learning_rate
      - training.foundation.batch_size
    outs:
      - models/foundation/latest/
    metrics:
      - metrics/foundation_training.json:
          cache: false
    plots:
      - plots/foundation_loss.csv:
          x: epoch
          y: loss
```

### 3.4 Privacy & Data Governance Framework

**Governance Principles**:

1. **Data Classification**:
   - **Public**: Satellite imagery, atmospheric data, published indicators — no access restrictions
   - **Internal**: Processed features, model weights, experiment logs — authenticated access
   - **Confidential**: Citizen submissions with location data, sensor IDs — encrypted, access-logged
   - **Restricted**: PII (names, phone numbers, precise home locations) — federated only, never centralized

2. **Privacy Mechanisms**:
   - **Differential Privacy**: All aggregate statistics published with (ε, δ)-differential privacy guarantees. We use Google's DP library with ε ≤ 1.0 for citizen data aggregations.
   - **K-Anonymity**: Geospatial data released at minimum k=50 (any published location covers at least 50 individuals)
   - **Federated Learning**: Cross-institutional model training happens without raw data transfer (see Section 4.5)
   - **Data Minimization**: Only necessary fields are collected; PII is hashed at ingestion

3. **Compliance**:
   - GDPR (EU data subjects) — right to erasure, data portability, consent management
   - DPDP Act 2023 (Indian data principals) — consent notices, data fiduciary obligations
   - CCPA (California residents) — opt-out mechanisms, sale disclosure
   - WHO International Health Regulations — health data sharing protocols

4. **Access Control**:
   - Data access is role-based (RBAC) with attribute-based extensions (ABAC) for sensitive datasets
   - All data access is audit-logged with immutable logs in a separate security database
   - Cross-border data transfers require explicit DPA (Data Processing Agreement) approval

### 3.5 Federated Data Mesh Architecture

SwachhZero adopts a **data mesh** philosophy for cross-border data sharing, inspired by Zhamak Dehghani's data mesh principles (Dehghani, 2022 — "Data Mesh: Delivering Data-Driven Value at Scale").

```mermaid
graph TB
    subgraph Domain: India
        IN_PROD[India Data Products<br/>Air quality, waste metrics,<br/>satellite-derived features]
        IN_INFRA[Local Infrastructure<br/>PostGIS + TimescaleDB + MinIO]
        IN_GOV[Data Governance<br/>DPDP Act compliance]
    end

    subgraph Domain: EU
        EU_PROD[EU Data Products<br/>Copernicus data, CAMS,<br/>biodiversity indicators]
        EU_INFRA[Local Infrastructure<br/>PostGIS + TimescaleDB + S3]
        EU_GOV[Data Governance<br/>GDPR compliance]
    end

    subgraph Domain: Africa
        AF_PROD[Africa Data Products<br/>Ground sensor data,<br/>agricultural indicators]
        AF_INFRA[Local Infrastructure<br/>PostGIS + TimescaleDB + MinIO]
        AF_GOV[Data Governance<br/>AU Data Policy Framework]
    end

    subgraph Global Federation Layer
        CATALOG_FED[Federated Data Catalog<br/>DataHub Federation]
        FL_SERVER[Federated Learning Server<br/>Flower Framework]
        API_FED[Federated API Gateway<br/>Cross-domain queries]
    end

    IN_PROD --> CATALOG_FED
    EU_PROD --> CATALOG_FED
    AF_PROD --> CATALOG_FED

    IN_INFRA --> FL_SERVER
    EU_INFRA --> FL_SERVER
    AF_INFRA --> FL_SERVER

    CATALOG_FED --> API_FED
```

**Key Data Mesh Principles Applied**:

| Principle | Implementation |
|---|---|
| Domain Ownership | Each geographic/institutional domain owns its data products and SLAs |
| Data as a Product | Each domain exposes well-documented, versioned data products with quality guarantees |
| Self-Serve Platform | Common tooling (PostGIS, TimescaleDB, MinIO) deployed per domain via Helm charts |
| Federated Governance | Global schema standards and interoperability contracts; local privacy enforcement |

---

## 4. ML/AI Model Layer — Detailed Architecture

### 4.1 Earth Foundation Model (EFM)

The Earth Foundation Model is a multi-modal transformer that jointly encodes satellite imagery, climate time-series, sensor readings, and acoustic features into a unified representation space. It serves as the backbone for all downstream prediction tasks via fine-tuning or prompt-based adaptation.

**Inspiration**: This architecture draws from:
- **Prithvi** (NASA/IBM, 2023): Geospatial foundation model for satellite imagery
- **ClimaX** (Microsoft Research, 2023): Foundation model for weather and climate
- **ImageBind** (Meta, 2023): Multi-modal embedding alignment across 6 modalities
- **Perceiver IO** (DeepMind, 2021): Architecture for arbitrary input/output modalities

#### 4.1.1 Input Specifications

| Modality | Input Format | Tensor Shape | Tokenization |
|---|---|---|---|
| Satellite Imagery | Multi-band GeoTIFF tiles | `[B, C, H, W]` where C=12 bands, H=W=256 pixels | Patch embedding (16x16 patches → 256 tokens per tile) |
| Climate Time-Series | Zarr arrays | `[B, T, V]` where T=365 timesteps, V=50 variables | Temporal embedding (daily → 365 tokens) |
| Sensor Readings | Parquet tables | `[B, T, S]` where T=8760 hourly, S=sensors | Sensor tokenizer (hierarchical: station → readings) |
| Acoustic Features | Mel spectrograms | `[B, 1, 128, T]` where T=time frames | Spectrogram patches (8x8 → variable tokens) |
| Socioeconomic | Tabular vectors | `[B, F]` where F=200 features | MLP tokenizer (linear projection to d_model) |

#### 4.1.2 Architecture Details

```
Earth Foundation Model Architecture
====================================

Input Tokenizers (modality-specific)
    ├── Vision Tokenizer: Patch embedding + 2D sinusoidal positional encoding
    │   Configuration: patch_size=16, d_model=768, learnable cls_token
    │   
    ├── Temporal Tokenizer: 1D conv → temporal positional encoding
    │   Configuration: kernel_size=7, d_model=768, rotary positional encoding
    │   
    ├── Sensor Tokenizer: Hierarchical attention (sensor → station → region)
    │   Configuration: d_model=768, num_heads=12, station_pooling=attention
    │   
    ├── Acoustic Tokenizer: 2D patch embedding on mel spectrogram
    │   Configuration: patch_size=8, d_model=768, frequency_encoding=sinusoidal
    │   
    └── Tabular Tokenizer: Feature-wise linear projection + LayerNorm
        Configuration: d_model=768, dropout=0.1

Modality Alignment Layer
    ├── Contrastive alignment loss (CLIP-style) between all modality pairs
    ├── Shared projection to 768-dim common space
    └── Modality-specific [CLS] tokens for retrieval tasks

Cross-Modal Transformer Encoder
    ├── Layers: 24 transformer blocks
    ├── Hidden dimension: 768
    ├── Attention heads: 12 (64 dim per head)
    ├── FFN dimension: 3072 (4x expansion)
    ├── Activation: GELU
    ├── Normalization: RMSNorm (pre-norm architecture)
    ├── Attention: FlashAttention-2 (Dao, 2023) for memory efficiency
    ├── Context length: Up to 8192 tokens across all modalities
    ├── Modality-aware attention mask: Full attention within modality, 
    │   cross-attention between modalities via routing tokens
    └── Total parameters: ~350M (base), ~1.2B (large)

Task-Specific Heads (attached during fine-tuning)
    ├── Classification Head: Linear → Softmax (land cover, species ID)
    ├── Regression Head: Linear → continuous output (temperature, PM2.5)
    ├── Segmentation Head: UPerNet decoder (pixel-level predictions)
    ├── Detection Head: DETR-style set prediction (object detection)
    └── Generation Head: Autoregressive decoder (forecast generation)
```

#### 4.1.3 Training Infrastructure

| Attribute | Specification |
|---|---|
| Pre-training Objective | Masked multi-modal modeling (mask 30% of tokens across all modalities, predict masked tokens) + contrastive alignment between paired modalities |
| Pre-training Data | 10TB: 2M satellite tiles, 5 years of ERA5 global climate data, 100K acoustic recordings, 500K station-years of sensor data |
| Compute | 64x NVIDIA A100 80GB GPUs (8 nodes x 8 GPUs), distributed via PyTorch FSDP (Fully Sharded Data Parallel) |
| Training Time | ~14 days for base model (350M params), ~6 weeks for large model (1.2B params) |
| Batch Size | Global batch size 2048 (32 per GPU x 64 GPUs), gradient accumulation steps=4 |
| Optimizer | AdamW (lr=1e-4, β1=0.9, β2=0.95, weight_decay=0.1) |
| LR Schedule | Cosine decay with linear warmup (2000 steps warmup) |
| Precision | BFloat16 mixed precision |
| Checkpointing | Every 1000 steps, kept for 5 most recent + best validation loss |
| Gradient Clipping | Max norm = 1.0 |

#### 4.1.4 Evaluation Metrics

| Task | Metric | Target | Validation Protocol |
|---|---|---|---|
| Land Cover Classification | Overall Accuracy, per-class F1 | >90% OA on EuroSAT benchmark | 5-fold cross-validation, geographic stratification |
| Vegetation Index Regression | RMSE, R-squared | RMSE < 0.05 for NDVI | Temporal holdout (last 6 months) |
| Change Detection | IoU, F1 | >0.75 IoU on OSCD benchmark | Paired before/after evaluation |
| Species Identification | Top-1 accuracy, mAP | >85% top-1 on BirdCLEF | Stratified by species rarity |
| Climate Downscaling | RMSE, bias, spatial correlation | Outperform ERA5 at 0.1° resolution | Cross-validation against weather station ground truth |
| Zero-shot Transfer | Performance on unseen tasks | >70% of supervised baseline | Evaluation on held-out task suite |

#### 4.1.5 Interpretability Mechanisms

1. **Attention Visualization**: Extract and render cross-modal attention maps showing which satellite regions attend to which climate variables. Uses the attention rollout technique (Abnar & Zuidema, 2020).

2. **SHAP Feature Attribution**: KernelSHAP applied to tabular feature inputs; GradientSHAP for image and spectrogram inputs. Every prediction endpoint includes an optional `?explain=true` parameter that returns feature importance scores.

3. **Counterfactual Explanations**: For classification tasks, DiCE (Diverse Counterfactual Explanations, Mothilal et al., 2020) generates "what-if" scenarios: "This region would be classified as low-risk if PM2.5 decreased by 15 μg/m³".

4. **Uncertainty Quantification**: MC Dropout (Gal & Ghahramani, 2016) with 30 forward passes for epistemic uncertainty estimation. Predictions include confidence intervals: `{prediction: 0.85, ci_lower: 0.78, ci_upper: 0.91}`.

### 4.2 Physics-Informed Neural Networks (PINNs)

PINNs encode known physical laws (conservation of mass, energy, momentum) directly into the neural network loss function, constraining predictions to be physically plausible.

**Rationale**: Pure data-driven models can make physically impossible predictions (e.g., negative concentrations, energy non-conservation). PINNs guarantee physical consistency, critical for climate dynamics where we have well-established governing equations (Navier-Stokes, radiative transfer, advection-diffusion).

#### 4.2.1 Input/Output Specifications

| PINN Variant | Input | Output | Physics Constraint |
|---|---|---|---|
| Atmospheric Transport PINN | Spatial coordinates (x, y, z), time t, boundary conditions, source terms | Pollutant concentration field C(x, y, z, t) | Advection-diffusion equation: ∂C/∂t + u·∇C = D∇²C + S |
| Ocean Circulation PINN | Sea surface temperature, wind stress, bathymetry | Ocean current velocity (u, v, w), temperature field | Navier-Stokes + continuity + thermodynamic equation |
| Carbon Cycle PINN | Atmospheric CO2, vegetation indices, soil data | Carbon flux estimates (GPP, NEE, Reco) | Mass conservation: NEE = GPP - Reco |
| Hydrological PINN | Precipitation, topography, soil properties | Runoff, soil moisture, groundwater level | Richards equation + Saint-Venant equations |

#### 4.2.2 Architecture Details

```python
# PINNs implemented in JAX/Flax for automatic differentiation
# JAX is preferred over PyTorch here because JAX's function transformation
# model (jax.grad, jax.vmap, jax.jit) is more natural for PDE-constrained
# optimization where we need high-order derivatives efficiently.

class AtmosphericTransportPINN:
    """
    Architecture: Modified DeepONet (Lu et al., 2021) with physics residual
    
    Branch Network: Encodes boundary/initial conditions
        - Input: [boundary_values, source_terms, wind_field]
        - Architecture: 4-layer MLP [256, 256, 256, 128] with GELU
    
    Trunk Network: Encodes spatiotemporal coordinates  
        - Input: [x, y, z, t]
        - Architecture: 4-layer MLP [256, 256, 256, 128] with GELU
        - Uses Fourier feature encoding (Tancik et al., 2020) for 
          high-frequency spatial patterns
    
    Output: Inner product of branch and trunk outputs → C(x,y,z,t)
    
    Loss Function:
        L_total = L_data + λ_physics * L_physics + λ_boundary * L_boundary
        
        L_data = MSE(C_predicted, C_observed) on sensor locations
        L_physics = MSE(∂C/∂t + u·∇C - D∇²C - S, 0) on collocation points
        L_boundary = MSE(C_predicted, C_boundary) on domain boundaries
        
        λ_physics = 1.0 (adaptively tuned via gradient balancing)
        λ_boundary = 10.0
    """
```

#### 4.2.3 Training Infrastructure

| Attribute | Specification |
|---|---|
| Framework | JAX/Flax with Optax optimizers |
| Compute | 8x NVIDIA A100 GPUs (single node), pjit for data parallelism |
| Collocation Points | 1M randomly sampled spatiotemporal points per training epoch |
| Optimizer | L-BFGS (first 5000 steps for physics convergence) → Adam (lr=1e-3, decay to 1e-5) |
| Training Time | 4-8 hours per PINN variant |
| Validation | Comparison against reference numerical simulations (WRF-Chem for atmospheric, ROMS for ocean) |

### 4.3 Graph Neural Networks (GNNs) for Ecosystem Modeling

GNNs model the complex interdependencies in ecological systems — species interactions, habitat connectivity, pollutant propagation through watersheds, and disease transmission pathways.

#### 4.3.1 Input/Output Specifications

| GNN Application | Node Types | Edge Types | Output |
|---|---|---|---|
| Biodiversity Risk Assessment | Species, Habitat, Region | INHABITS, PREYS_ON, COMPETES_WITH, THREATENS | Per-species extinction risk score (0-1) |
| Watershed Pollution Tracking | Monitoring Station, River Segment, Pollutant Source | FLOWS_TO, DISCHARGES_INTO, MEASURES | Downstream pollutant concentration prediction |
| Urban Heat Island Modeling | City Block, Green Space, Road, Building | ADJACENT_TO, SHADES, HEATS | Per-block temperature anomaly prediction |
| Supply Chain Emissions | Factory, Transport Route, Warehouse, Consumer | SUPPLIES, TRANSPORTS, STORES | Scope 1/2/3 carbon footprint per node |

#### 4.3.2 Architecture Details

```
GNN Architecture: Heterogeneous Graph Transformer (HGT)
=========================================================
Reference: Hu et al., 2020 — "Heterogeneous Graph Transformer"

Node Embedding:
    - Type-specific linear projections to d_model=256
    - Node features: 50-200 dimensional depending on type
    - Temporal features: Sinusoidal encoding of observation time

Message Passing Layers:
    - 6 HGT layers with type-specific attention
    - Multi-head attention: 8 heads, 32 dim per head
    - Edge-type-specific attention weights
    - Residual connections + LayerNorm
    
Pooling:
    - Task-dependent: Node-level for risk scoring, graph-level for 
      watershed assessment
    - Hierarchical pooling via DiffPool for multi-scale analysis

Output Heads:
    - Node classification: MLP [256, 128, num_classes]
    - Link prediction: Bilinear decoder for interaction probability
    - Graph regression: Set2Set pooling → MLP for graph-level prediction

Training:
    - Framework: PyTorch Geometric (PyG)
    - Optimizer: AdamW, lr=5e-4, weight_decay=1e-4
    - Batch: Mini-batch via NeighborLoader (15 neighbors per layer)
    - GPU: 4x A100 for large graphs (>10M nodes)
```

#### 4.3.3 Evaluation Metrics

| Task | Metric | Target |
|---|---|---|
| Species risk classification | Weighted F1, AUC-ROC | F1 > 0.82, AUC > 0.90 |
| Pollutant propagation | RMSE, MAE | RMSE < 5 μg/L |
| Link prediction (interactions) | Hits@10, MRR | Hits@10 > 0.60 |
| Graph-level regression | R², Spearman correlation | R² > 0.85 |

### 4.4 Reinforcement Learning for Policy Optimization

The RL module enables policymakers to simulate interventions and discover optimal strategies for environmental outcomes. It models the planet-policy interaction as a Markov Decision Process (MDP).

#### 4.4.1 MDP Formulation

```
State Space S:
    - Environmental indicators: [air_quality, water_quality, biodiversity_index,
      forest_cover, waste_diversion_rate, carbon_emissions, temperature_anomaly]
    - Socioeconomic indicators: [GDP_per_capita, population_density, 
      urbanization_rate, poverty_rate, education_index]
    - Infrastructure indicators: [renewable_energy_fraction, public_transport_coverage,
      waste_processing_capacity, green_space_per_capita]
    - Dimensions: ~200 continuous features per region

Action Space A:
    - Policy levers (continuous): [carbon_tax_rate, renewable_subsidy,
      waste_collection_budget, green_space_investment, emission_regulation_stringency,
      recycling_incentive_amount]
    - Dimensions: ~20 continuous actions bounded by feasibility constraints

Reward Function R(s, a):
    R = w1 * ΔEnvironmentalHealth + w2 * ΔSocioeconomicWelfare 
        - w3 * PolicyCost - w4 * TransitionDisruption
    
    Where weights w1-w4 are configurable by the user to reflect
    different value systems and priorities.

Transition Function T(s, a) -> s':
    - Learned from historical data using the Earth Foundation Model
    - Physics-constrained via PINN sub-models for climate dynamics
    - Stochastic: models uncertainty in environmental response

Discount Factor γ = 0.99 (long-horizon, reflecting intergenerational equity)
```

#### 4.4.2 Architecture Details

| Component | Specification |
|---|---|
| Algorithm | SAC (Soft Actor-Critic) for continuous action spaces — chosen over PPO for better sample efficiency in multi-dimensional action spaces (Haarnoja et al., 2018) |
| Actor Network | 3-layer MLP [512, 512, 256] → Gaussian policy (mean + log_std) |
| Critic Network | Twin Q-networks, 3-layer MLP [512, 512, 256] → Q-value |
| World Model | Dreamer-v3 style (Hafner et al., 2023) latent dynamics model for sample-efficient learning |
| Environment | Differentiable simulator built on EFM + PINNs, stepped at quarterly intervals |
| Safety Constraints | Constrained RL via Lagrangian relaxation — hard constraints on minimum air quality, biodiversity thresholds |

#### 4.4.3 Training Infrastructure

| Attribute | Specification |
|---|---|
| Framework | CleanRL (single-file RL implementations) + custom environment |
| Compute | 16x A100 GPUs for parallel environment rollouts |
| Training Episodes | 100K episodes, each spanning 20 years (80 quarterly steps) |
| Evaluation | Policy evaluated on held-out regions not seen during training |
| Baselines | Compared against: (1) no-action, (2) historical policy, (3) expert-designed heuristics |

### 4.5 Federated Learning Infrastructure

Federated Learning (FL) enables cross-institutional model training without centralizing sensitive data. This is critical for SwachhZero because environmental data is often jurisdictionally restricted (e.g., military satellite imagery, health-linked pollution data).

#### 4.5.1 Architecture

```mermaid
sequenceDiagram
    participant Server as FL Server<br/>SwachhZero Central
    participant Client1 as Client: India MoEFCC<br/>Air Quality Data
    participant Client2 as Client: EU Copernicus<br/>Satellite Features
    participant Client3 as Client: WHO Regional<br/>Health Indicators

    Note over Server: Round k begins
    Server->>Client1: Send global model weights W_k
    Server->>Client2: Send global model weights W_k
    Server->>Client3: Send global model weights W_k

    Note over Client1: Local training on<br/>private data
    Note over Client2: Local training on<br/>private data
    Note over Client3: Local training on<br/>private data

    Client1->>Server: Send model update ΔW_1
    Client2->>Server: Send model update ΔW_2
    Client3->>Server: Send model update ΔW_3

    Note over Server: Aggregate updates<br/>FedAvg with DP noise
    Note over Server: W_k+1 = W_k + η * Σ ΔW_i / n + N of 0 and σ²

    Server->>Client1: Send updated global model W_k+1
    Server->>Client2: Send updated global model W_k+1
    Server->>Client3: Send updated global model W_k+1
```

#### 4.5.2 Technical Specifications

| Attribute | Specification |
|---|---|
| Framework | Flower 1.x (framework-agnostic FL) |
| Aggregation Strategy | FedAvg (default), FedProx (heterogeneous data), FedBN (domain shift) |
| Privacy | Gaussian DP noise injection (σ calibrated to target ε=1.0 per round), secure aggregation via CKKS homomorphic encryption |
| Communication | gRPC with TLS 1.3, model compression via top-k sparsification (99% compression ratio) |
| Client Requirements | Minimum: 4-core CPU, 16GB RAM, 100 Mbps network. GPU optional but recommended |
| Rounds | 100-500 rounds for convergence depending on data heterogeneity |
| Client Selection | Random subset per round (min 3 clients), weighted by data quality score |
| Fault Tolerance | Asynchronous updates accepted within 2x round timeout; stale updates discounted |

#### 4.5.3 Deployment Model

Each participating institution deploys a **SwachhZero FL Client** as a Docker container within their infrastructure. The client:

1. Connects to the central FL server via gRPC over mTLS
2. Receives the global model weights
3. Trains locally on institution-private data for N local epochs
4. Computes model updates (weight deltas)
5. Applies local differential privacy (clip gradients, add calibrated Gaussian noise)
6. Sends compressed updates to the server
7. Never transmits raw data or full model weights

**Rationale**: Flower is chosen over PySyft (less production-ready), TensorFlow Federated (TensorFlow-only), and NVIDIA FLARE (GPU-centric) because it supports arbitrary ML frameworks (PyTorch, JAX, scikit-learn), has a clean strategy pattern for aggregation algorithms, and offers built-in differential privacy integration.

---

## 5. Infrastructure Architecture

### 5.1 Kubernetes-Based Deployment

SwachhZero runs on Kubernetes (K8s) as the universal orchestration layer. All services are deployed as K8s workloads organized by namespace.

**Namespace Organization**:

| Namespace | Workloads | Scaling Policy |
|---|---|---|
| `ingestion` | Satellite, sensor, ocean, atmospheric, acoustic, socioeconomic services | HPA based on Kafka consumer lag |
| `processing` | Spark operator, Flink operator | Spark: dynamic allocation; Flink: reactive scaling |
| `storage` | PostgreSQL HA, TimescaleDB, Neo4j, Redis Cluster, MinIO | StatefulSets with PVCs; manual scaling |
| `ml-training` | GPU training jobs, Argo Workflows controller | Scale-to-zero GPU nodes; Karpenter for just-in-time provisioning |
| `ml-serving` | Triton (GPU), TorchServe (CPU), FastAPI inference workers | HPA based on request latency p95 and GPU utilization |
| `api` | Kong Gateway, GraphQL server, WebSocket server | HPA based on request rate |
| `frontend` | Next.js app, CDN origin (nginx) | HPA based on CPU; CDN handles burst |
| `observability` | Prometheus, Grafana, Loki, OpenTelemetry Collector, Tempo | DaemonSet for OTel; StatefulSet for storage |
| `istio-system` | Istiod control plane, Istio ingress gateway | HA: 3 replicas for control plane |

### 5.2 Multi-Cloud Support

**Primary**: Google Cloud Platform (GCP) — chosen for GKE Autopilot, BigQuery ML integration, and Vertex AI compatibility.

**Secondary**: AWS (EKS) and Azure (AKS) — supported via Terraform abstraction layer.

**Rationale**: Government and institutional partners often have cloud mandates. The Indian government's MeghRaj cloud policy, EU's Gaia-X initiative, and African Union's data sovereignty framework each have preferences. Terraform abstraction ensures deployment anywhere without code changes.

**Terraform Module Structure**:

```
infra/terraform/
├── modules/
│   ├── kubernetes/        # Cloud-agnostic K8s cluster
│   ├── storage/           # Object storage (GCS/S3/Azure Blob)
│   ├── networking/        # VPC, subnets, firewalls
│   ├── databases/         # Managed database instances
│   └── monitoring/        # Observability stack
├── environments/
│   ├── dev/               # Development environment
│   ├── staging/           # Staging environment
│   └── production/        # Production environment
└── main.tf                # Root module composition
```

**GPU Node Pool Configuration**:

| Pool | Machine Type | GPU | Min/Max Nodes | Use Case |
|---|---|---|---|---|
| `general` | n2-standard-8 | None | 3 / 50 | API, ingestion, processing |
| `gpu-training` | a2-highgpu-8g | 8x A100 80GB | 0 / 8 | Foundation model training |
| `gpu-inference` | n1-standard-8 + T4 | 1x T4 | 2 / 20 | Model serving |
| `high-memory` | n2-highmem-16 | None | 2 / 30 | Spark/Flink workers |

### 5.3 Event-Driven Architecture (Kafka)

Apache Kafka serves as the central nervous system for all asynchronous communication.

| Attribute | Specification |
|---|---|
| Deployment | Strimzi Kafka Operator on Kubernetes |
| Brokers | 5 brokers, KRaft mode (no ZooKeeper) |
| Replication Factor | 3 (tolerates 1 broker failure) |
| Partitions | Auto-scaled based on throughput (default: 12 per topic) |
| Retention | 7 days for streaming, 30 days for event sourcing, indefinite for audit |
| Serialization | Apache Avro with Confluent Schema Registry |
| Throughput Target | 1M messages/second aggregate |

**Topic Hierarchy**:

```
swachhzero.ingestion.{source}.{stage}     # Data pipeline events
swachhzero.processing.{type}               # Processing completion events
swachhzero.ml.{lifecycle_stage}            # ML training/inference events
swachhzero.api.requests.log                # API audit log
swachhzero.alerts.{region}.{severity}      # Environmental alerts
swachhzero.citizen.submissions             # Citizen science data
swachhzero.cache.invalidation              # Cache invalidation events
```

### 5.4 Caching Strategy (Redis)

**Redis Cluster** (6 nodes: 3 primary + 3 replica):

| Cache Type | Key Pattern | TTL | Use Case |
|---|---|---|---|
| Prediction Cache | `pred:{model}:{input_hash}` | 1 hour | Avoid recomputation for identical inputs |
| Feature Cache | `feat:{entity}:{feature_group}` | 15 min | Online feature serving from Feast |
| API Response Cache | `api:{endpoint}:{params_hash}` | 5 min | Frequently queried dashboard data |
| Session Cache | `session:{user_id}` | 24 hours | User session and preferences |
| Tile Cache | `tile:{layer}:{z}/{x}/{y}` | 6 hours | Pre-rendered map tiles |
| Rate Limit Counters | `ratelimit:{api_key}:{window}` | 1 min | Sliding window rate limiting |

**Invalidation**: Event-driven via Kafka — when new data is processed or a model is updated, invalidation events are published and Redis subscribers purge matching keys.

### 5.5 Service Mesh (Istio)

| Capability | Configuration | Rationale |
|---|---|---|
| mTLS | Strict mode for all inter-service traffic | Zero-trust internal network |
| Traffic Management | Canary deployments, circuit breaking, retries | Safe model deployments, resilience |
| Observability | Distributed tracing (Jaeger), service metrics | Debug cross-service request flows |
| Authorization | AuthorizationPolicy CRDs | Least privilege service-to-service access |
| Rate Limiting | EnvoyFilter for per-service limits | Protect downstream from cascading load |

### 5.6 Observability Stack

| Component | Technology | Purpose |
|---|---|---|
| Metrics | Prometheus + Grafana | Time-series metrics, dashboards, alerting |
| Logs | Loki + Grafana | Log aggregation and querying |
| Traces | Tempo + Grafana | Distributed request tracing |
| Collection | OpenTelemetry (DaemonSet) | Unified telemetry collection across all services |
| Alerting | Alertmanager → PagerDuty / Slack | On-call escalation and team notifications |

**Key Alerts**:

| Category | Alert Condition | Severity |
|---|---|---|
| Infrastructure | CPU > 80% for 5 min | Warning |
| Data Pipeline | Ingestion lag > 1 hour | Critical |
| ML Models | Inference p99 > 500ms | Warning |
| ML Models | Prediction distribution shift > 2σ | Critical |
| API | 5xx error rate > 0.5% for 5 min | Critical |
| Security | Unauthorized access attempt spike | Critical |

---

## 6. Security Architecture

### 6.1 Zero-Trust Network Architecture

SwachhZero implements a **zero-trust security model** — no entity is inherently trusted. Every request is authenticated, authorized, and encrypted regardless of origin.

**Security Layers**:

1. **Edge**: WAF (ModSecurity/Cloud Armor) → CDN with DDoS protection → Load Balancer with TLS termination
2. **Identity**: Keycloak (OIDC/OAuth2) → MFA (TOTP/WebAuthn)
3. **API**: Kong Gateway with JWT validation → OPA (RBAC/ABAC) → Redis rate limiter
4. **Internal**: Istio service mesh (mTLS) → HashiCorp Vault (secrets) → Trivy (vulnerability scanning)
5. **Data**: AES-256-GCM at rest → TLS 1.3 in transit → Immutable audit logs

### 6.2 Authentication (OAuth2/OIDC)

**Identity Provider**: Keycloak (open-source, CNCF-aligned)

| User Type | Auth Flow | Token Lifetime |
|---|---|---|
| Dashboard Users | Authorization Code + PKCE | Access: 15 min, Refresh: 7 days |
| API Consumers | Client Credentials | Access: 1 hour |
| Citizen Scientists | Authorization Code + PKCE + MFA | Access: 30 min, Refresh: 30 days |
| FL Clients | Mutual TLS + X.509 Certificates | Certificate: 90 days (auto-renewal) |
| Service-to-Service | Istio mTLS (SPIFFE identity) | SVID: 24 hours (auto-rotated) |

### 6.3 Role-Based Access Control (RBAC)

**Engine**: Open Policy Agent (OPA) with Rego policies.

| Role | Key Permissions | Typical User |
|---|---|---|
| `viewer` | Read public datasets, view dashboards | Anonymous / basic registration |
| `researcher` | + Access internal datasets, run predictions | Academic researchers |
| `data_contributor` | + Submit data, upload observations | Citizen scientists, NGO workers |
| `model_developer` | + Train models, access experiments, deploy to staging | ML engineers |
| `data_engineer` | + Manage pipelines, modify schemas, access raw data | Data team |
| `admin` | Full access + user/model/infra management | Platform administrators |
| `org_admin` | Admin scoped to organization | Institutional leads |

### 6.4 Data Encryption

| Layer | Technology | Standard |
|---|---|---|
| At Rest (Storage) | Server-side encryption with CMEK | AES-256-GCM |
| At Rest (Databases) | Transparent Data Encryption | AES-256 |
| In Transit (External) | TLS 1.3 with ECDHE | FIPS 140-2 |
| In Transit (Internal) | Istio mTLS with auto-rotated certs | X.509 / SPIFFE |
| Application-Level PII | Vault Transit Engine | AES-256-GCM |
| Backups | Encrypted with separate key hierarchy | AES-256 + RSA-4096 wrapping |

**Key Management**: HashiCorp Vault (OSS) with auto-unseal via cloud KMS. Key rotation every 90 days.

### 6.5 Audit Logging

All security-relevant events logged to an **immutable, append-only audit log** (separate PostgreSQL instance, INSERT-only permissions). Replicated to object storage daily. Retained 7 years per regulatory requirements.

**Audit fields**: event_id, timestamp, event_type, actor (user_id, role, org, IP), resource (type, id, classification), action, result, policy_evaluated, metadata.

### 6.6 Vulnerability Scanning Pipeline

| Scan Type | Tool | Frequency | Gate |
|---|---|---|---|
| SAST | Semgrep + Bandit | Every PR | Block on Critical/High |
| Dependency Scan | Snyk + pip-audit | Every PR + daily | Block on CVSS >= 7.0 |
| Container Scan | Trivy | Every image build | Block on Critical CVEs |
| IaC Scan | tfsec + Kubesec | Every PR | Block on misconfigurations |
| Runtime Detection | Falco | Continuous | Alert + auto-remediate |
| Pen Testing | OWASP ZAP + manual | Quarterly | Report to security team |

---

## 7. API Design

### 7.1 RESTful API Specification

**Base URL**: `https://api.swachhzero.org/v1`

**Design Principles**: Resource-oriented URIs, JSON:API response format, HATEOAS links, idempotent operations, RFC 7807 error responses.

**Core Endpoints**:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/v1/predictions/earth-health` | Multi-indicator health assessment for a geographic area |
| POST | `/v1/predictions/batch` | Submit batch prediction job |
| GET | `/v1/predictions/{id}` | Get prediction result with confidence intervals |
| GET | `/v1/predictions/{id}/explain` | Get SHAP values, attention maps, counterfactuals |
| GET | `/v1/datasets` | Paginated dataset catalog |
| GET | `/v1/datasets/{id}/features` | Feature vectors from feature store |
| POST | `/v1/datasets/{id}/export` | Export dataset in specified format |
| GET | `/v1/models` | Model registry listing |
| POST | `/v1/models/{id}/predict` | Single prediction request |
| POST | `/v1/citizen/observations` | Submit citizen science observation |
| GET | `/v1/citizen/leaderboard` | Contributor rankings |
| GET | `/v1/monitoring/alerts` | Active environmental alerts |
| GET | `/v1/monitoring/stations/{id}/readings` | Time-series sensor readings |
| WS | `/v1/monitoring/stream` | Real-time sensor and alert streaming |
| POST | `/v1/simulation/scenario` | Create policy simulation scenario |
| GET | `/v1/simulation/{id}/results` | Get simulation projected outcomes |

### 7.2 GraphQL Schema

**Technology**: Strawberry GraphQL (Python, type-safe, async-native)

Key types: `RegionHealthAssessment`, `SpeciesRiskProfile`, `EcosystemGraph`, `TimeSeries`, `DashboardSummary`. Supports queries, mutations (submit observation, create scenario), and subscriptions (sensor updates, alert triggers, prediction updates).

**Rationale**: GraphQL complements REST for complex nested queries — the dashboard and ecosystem modeling interfaces need to fetch related data across multiple entities in a single request, avoiding N+1 query patterns.

### 7.3 WebSocket Real-Time Streaming

**Protocol**: WebSocket over TLS (wss://)

**Channel subscription model**: Clients subscribe to channels matching patterns like `station.{id}.*` or `alerts.{region}.{severity}`. Server pushes JSON messages with type, channel, timestamp, and data payload.

**Use Cases**: Live sensor feeds to dashboard, environmental alert notifications, simulation progress updates, citizen science submission status.

### 7.4 Rate Limiting

| Tier | Rate Limit | Daily Quota |
|---|---|---|
| Anonymous | 10 req/min | 1,000 |
| Free (registered) | 60 req/min | 10,000 |
| Researcher | 300 req/min | 100,000 |
| Institutional | 1,000 req/min | 1,000,000 |
| Partner | 5,000 req/min | Unlimited |

**Implementation**: Redis sliding window counters with token bucket algorithm. Standard `X-RateLimit-*` headers in every response.

### 7.5 API Versioning

**Strategy**: URI-based (`/v1/`, `/v2/`) with header-based minor versions.

| Phase | Duration | Policy |
|---|---|---|
| Current | Active | Full support, new features added |
| Deprecated | 12 months after next major | Bug fixes only, deprecation warnings |
| Sunset | After deprecation | Returns 410 Gone with migration guide |

---

## 8. Technology Stack

### 8.1 Summary Table

| Category | Technology | Version | Justification |
|---|---|---|---|
| **Languages** | Python | 3.12+ | ML ecosystem dominance; type hints; pattern matching |
| | TypeScript | 5.x | Type safety for frontend; React/Next.js ecosystem |
| | Rust | 1.75+ | Memory-safe perf for raster ops; PyO3 Python extensions |
| **ML Frameworks** | PyTorch | 2.x | torch.compile; FSDP; >80% of research papers |
| | JAX/Flax | Latest | Superior autodiff for PINNs; XLA/TPU support |
| | HuggingFace Transformers | Latest | Model hub; tokenizers; evaluation harness |
| | PyTorch Geometric | Latest | 200+ GNN layers; heterogeneous graph support |
| | Flower | 1.x | Framework-agnostic FL with built-in DP |
| **Data** | Apache Spark | 3.5 | Batch processing; PySpark; native Parquet/Delta |
| | Apache Kafka | 3.7 | Exactly-once streaming; 200+ connectors |
| | DuckDB | Latest | In-process OLAP; 10-100x faster than pandas |
| | PostGIS | 3.4 | Spatial database standard; GIST indexing |
| | Neo4j | 5.x | Property graph for ecosystems; Cypher; GDS |
| | TimescaleDB | 2.x | PostgreSQL-native TSDB; continuous aggregates |
| **Backend** | FastAPI | Latest | Async; auto OpenAPI; Pydantic v2 validation |
| | Celery | 5.x | Distributed task queue; retry policies |
| | Redis | 7.x | Sub-ms caching; cluster mode; pub/sub |
| | Strawberry GraphQL | Latest | Python-native; type-safe; async resolvers |
| **Frontend** | Next.js | 15 | RSC; App Router; SSR/SSG; middleware |
| | React | 19 | Concurrent features; Server Components |
| | Deck.gl | 9.x | GPU-accelerated geospatial viz |
| | Mapbox GL JS | 3.x | Vector tiles; 3D terrain; satellite layers |
| **Infrastructure** | Kubernetes | 1.29 | Auto-scaling; GPU scheduling; RBAC |
| | Terraform | 1.7 | Multi-cloud IaC; state management |
| | Docker | Latest | OCI images; multi-stage builds |
| | Helm | 3.x | K8s package management |
| | ArgoCD | Latest | GitOps continuous deployment |
| **MLOps** | MLflow | 2.x | Experiment tracking; model registry |
| | DVC | 3.x | Git-native data/model versioning |
| | Weights and Biases | Latest | Experiment viz; HPO sweeps |
| | CML | Latest | CI/CD for ML; auto experiment reports |
| **Testing** | pytest | Latest | Fixtures; parametrize; plugin ecosystem |
| | Playwright | Latest | Cross-browser E2E; visual regression |
| | k6 | Latest | Load testing; Grafana integration |
| | Great Expectations | Latest | Data quality validation |
| **Security** | Keycloak | Latest | OIDC/OAuth2 IdP; MFA; RBAC |
| | OPA | Latest | Policy-as-code; Rego language |
| | HashiCorp Vault | Latest | Secrets management; encryption |
| | Trivy + Falco | Latest | Container scanning; runtime security |

---

## 9. Repository Structure

### 9.1 Monorepo Layout

SwachhZero uses a **monorepo** managed with Git, DVC, and language-specific workspace tools (Python `pyproject.toml`, TypeScript `pnpm` workspaces).

**Rationale**: Monorepo over polyrepo for: (1) atomic cross-service changes; (2) shared libraries without publishing overhead; (3) unified CI/CD; (4) easier contributor onboarding. This mirrors Google, Vercel, and Meta's approach.

```
swachhzero/
├── .github/
│   ├── workflows/
│   │   ├── ci.yaml                     # Lint, type-check, unit tests on every PR
│   │   ├── ml-training.yaml            # Training pipeline on data/model changes
│   │   ├── ml-evaluation.yaml          # CML model comparison reports on PR
│   │   ├── deploy-staging.yaml         # Auto-deploy to staging on merge to main
│   │   ├── deploy-production.yaml      # Manual approval gate for production
│   │   ├── security-scan.yaml          # Trivy, Snyk, Semgrep on every PR
│   │   └── data-quality.yaml           # Great Expectations on data changes
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.yaml
│   │   ├── feature_request.yaml
│   │   ├── model_proposal.yaml         # Template for proposing new ML models
│   │   └── data_source_request.yaml    # Template for new data source requests
│   ├── PULL_REQUEST_TEMPLATE.md
│   └── CODEOWNERS
│
├── .dvc/                               # DVC configuration
│   └── config                          # Remote storage configuration
│
├── configs/                            # Hydra-style hierarchical configs
│   ├── model/                          # Per-model configuration files
│   │   ├── foundation_base.yaml
│   │   ├── foundation_large.yaml
│   │   ├── pinn_atmospheric.yaml
│   │   ├── gnn_biodiversity.yaml
│   │   └── rl_policy.yaml
│   ├── data/                           # Per-source data pipeline config
│   │   ├── satellite.yaml
│   │   ├── sensor.yaml
│   │   ├── acoustic.yaml
│   │   └── socioeconomic.yaml
│   ├── training/                       # Training hyperparameters
│   │   ├── default.yaml
│   │   ├── distributed.yaml
│   │   └── federated.yaml
│   ├── serving/                        # Inference server config
│   │   ├── triton.yaml
│   │   └── torchserve.yaml
│   └── infrastructure/                 # Environment-specific infra config
│       ├── dev.yaml
│       ├── staging.yaml
│       └── production.yaml
│
├── data/                               # DVC-tracked (not in Git)
│   ├── bronze/                         # Raw ingested data by source
│   ├── silver/                         # Cleaned and validated data
│   ├── gold/                           # Feature-engineered, ML-ready
│   └── external/                       # Third-party reference datasets
│
├── src/
│   ├── swachhzero/                     # Core Python package
│   │   ├── __init__.py
│   │   ├── ingestion/                  # Data ingestion services
│   │   │   ├── satellite.py            # Sentinel, Landsat, MODIS
│   │   │   ├── sensor.py               # IoT, weather stations
│   │   │   ├── ocean.py                # Argo floats, buoys
│   │   │   ├── atmospheric.py          # CAMS, ERA5
│   │   │   ├── acoustic.py             # AudioMoth, BirdNET
│   │   │   ├── socioeconomic.py        # World Bank, UN SDG
│   │   │   └── base.py                 # Abstract ingestion interface
│   │   │
│   │   ├── processing/                 # Data processing pipelines
│   │   │   ├── satellite.py            # COG conversion, cloud masking
│   │   │   ├── sensor.py               # QC, gap filling, aggregation
│   │   │   ├── acoustic.py             # Spectrogram generation
│   │   │   ├── spatial.py              # Regridding, reprojection
│   │   │   └── quality.py              # Great Expectations validation
│   │   │
│   │   ├── features/                   # Feature engineering
│   │   │   ├── compute.py              # Feature computation orchestrator
│   │   │   ├── satellite_features.py   # NDVI, EVI, LST indices
│   │   │   ├── atmospheric_features.py # PM2.5, O3, CO2 features
│   │   │   ├── ocean_features.py       # SST anomaly, chlorophyll
│   │   │   ├── biodiversity_features.py# Species richness, acoustic indices
│   │   │   ├── socioeconomic_features.py
│   │   │   └── feature_store.py        # Feast integration
│   │   │
│   │   ├── models/                     # ML model implementations
│   │   │   ├── foundation/             # Earth Foundation Model
│   │   │   │   ├── model.py            # Main architecture
│   │   │   │   ├── tokenizers.py       # Modality-specific tokenizers
│   │   │   │   ├── attention.py        # Cross-modal attention layers
│   │   │   │   ├── heads.py            # Task-specific output heads
│   │   │   │   └── config.py           # Model configuration
│   │   │   ├── pinn/                   # Physics-Informed NNs
│   │   │   │   ├── atmospheric.py
│   │   │   │   ├── ocean.py
│   │   │   │   ├── carbon.py
│   │   │   │   └── physics_loss.py     # PDE residual loss functions
│   │   │   ├── gnn/                    # Graph Neural Networks
│   │   │   │   ├── biodiversity.py
│   │   │   │   ├── watershed.py
│   │   │   │   ├── urban_heat.py
│   │   │   │   └── layers.py           # Custom HGT layers
│   │   │   ├── rl/                     # Reinforcement Learning
│   │   │   │   ├── policy.py           # SAC networks
│   │   │   │   ├── world_model.py      # Dreamer-v3
│   │   │   │   ├── environment.py      # Differentiable simulator
│   │   │   │   └── safety.py           # Constrained RL
│   │   │   ├── federated/              # Federated Learning
│   │   │   │   ├── server.py           # Flower FL server
│   │   │   │   ├── client.py           # Flower FL client
│   │   │   │   ├── strategies.py       # Aggregation strategies
│   │   │   │   └── privacy.py          # Differential privacy
│   │   │   └── waste/                  # Waste management (V0.1 legacy)
│   │   │       ├── classifier.py       # YOLOv8 waste classification
│   │   │       ├── fraud_detector.py   # Isolation Forest
│   │   │       └── demand_forecaster.py# Prophet forecasting
│   │   │
│   │   ├── training/                   # Training infrastructure
│   │   │   ├── trainer.py              # Lightning trainer wrapper
│   │   │   ├── distributed.py          # FSDP / DDP utilities
│   │   │   ├── callbacks.py            # W&B, checkpointing
│   │   │   └── schedulers.py           # LR schedulers
│   │   │
│   │   ├── evaluation/                 # Model evaluation
│   │   │   ├── metrics.py              # Custom metrics
│   │   │   ├── benchmarks.py           # Benchmark suite runner
│   │   │   ├── reports.py              # Model card generation
│   │   │   └── drift.py               # Drift detection (Evidently)
│   │   │
│   │   ├── serving/                    # Model serving
│   │   │   ├── api.py                  # FastAPI inference endpoints
│   │   │   ├── triton_handler.py       # Triton model handler
│   │   │   ├── torchserve_handler.py   # TorchServe handler
│   │   │   ├── batch.py                # Batch prediction pipeline
│   │   │   ├── explainability.py       # SHAP, attention viz
│   │   │   └── cache.py               # Redis prediction caching
│   │   │
│   │   ├── api/                        # API layer
│   │   │   ├── main.py                 # FastAPI application factory
│   │   │   ├── routes/                 # REST endpoint modules
│   │   │   │   ├── predictions.py
│   │   │   │   ├── datasets.py
│   │   │   │   ├── models.py
│   │   │   │   ├── citizen.py
│   │   │   │   ├── monitoring.py
│   │   │   │   ├── simulation.py
│   │   │   │   └── health.py
│   │   │   ├── graphql/                # GraphQL schema and resolvers
│   │   │   │   ├── schema.py
│   │   │   │   ├── resolvers.py
│   │   │   │   └── subscriptions.py
│   │   │   ├── middleware/             # Auth, rate limit, logging
│   │   │   │   ├── auth.py
│   │   │   │   ├── rate_limit.py
│   │   │   │   └── logging.py
│   │   │   └── websocket/             # Real-time streaming
│   │   │       ├── server.py
│   │   │       └── channels.py
│   │   │
│   │   └── utils/                      # Shared utilities
│   │       ├── logging.py              # Structured logging (structlog)
│   │       ├── monitoring.py           # Prometheus metrics helpers
│   │       ├── geo.py                  # Geospatial utilities
│   │       ├── io.py                   # I/O helpers (COG, Zarr, Parquet)
│   │       └── config.py              # Hydra config management
│   │
│   ├── frontend/                       # Next.js 15 application
│   │   ├── package.json
│   │   ├── next.config.ts
│   │   ├── tsconfig.json
│   │   ├── app/                        # Next.js App Router
│   │   │   ├── layout.tsx
│   │   │   ├── page.tsx                # Landing page
│   │   │   ├── dashboard/page.tsx      # Main dashboard
│   │   │   ├── maps/page.tsx           # Interactive map explorer
│   │   │   ├── simulation/page.tsx     # Scenario planning tool
│   │   │   └── citizen/page.tsx        # Citizen science portal
│   │   ├── components/                 # Reusable React components
│   │   │   ├── maps/                   # Deck.gl + Mapbox components
│   │   │   ├── charts/                 # Recharts wrappers
│   │   │   ├── data/                   # Data table/grid components
│   │   │   └── ui/                     # Design system primitives
│   │   ├── lib/                        # Client-side utilities
│   │   │   ├── api.ts                  # API client (TanStack Query)
│   │   │   ├── websocket.ts            # WebSocket client
│   │   │   └── auth.ts                 # Authentication helpers
│   │   └── public/                     # Static assets
│   │
│   └── rust/                           # Rust performance modules
│       ├── Cargo.toml
│       ├── crates/
│       │   ├── raster-ops/             # High-perf raster processing
│       │   │   ├── src/lib.rs          # COG reader, tile ops
│       │   │   └── Cargo.toml
│       │   └── spatial-index/          # Spatial indexing (R-tree)
│       │       ├── src/lib.rs
│       │       └── Cargo.toml
│       └── python-bindings/            # PyO3 bindings to Python
│           ├── src/lib.rs
│           └── Cargo.toml
│
├── pipelines/                          # ML pipeline definitions
│   ├── training_pipeline.py            # Kubeflow/Argo training pipeline
│   ├── inference_pipeline.py           # Batch inference pipeline
│   ├── retraining_pipeline.py          # Automated retraining triggers
│   └── data_pipeline.py               # Data processing DAG
│
├── notebooks/                          # Research notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_baseline_models.ipynb
│   ├── 03_foundation_model_analysis.ipynb
│   ├── 04_pinn_experiments.ipynb
│   └── 05_gnn_ecosystem_modeling.ipynb
│
├── tests/                              # Test suites
│   ├── unit/                           # Unit tests (per module)
│   ├── integration/                    # Integration tests
│   ├── e2e/                            # End-to-end tests (Playwright)
│   ├── load/                           # Load tests (k6)
│   ├── data/                           # Data quality tests (GE)
│   └── conftest.py                     # Shared pytest fixtures
│
├── infra/                              # Infrastructure as Code
│   ├── terraform/                      # Multi-cloud Terraform
│   │   ├── modules/                    # Reusable modules
│   │   ├── environments/               # Per-environment configs
│   │   └── main.tf
│   ├── k8s/                            # Kubernetes manifests
│   │   ├── base/                       # Kustomize base
│   │   ├── overlays/                   # Per-env overlays
│   │   └── crds/                       # Custom Resource Definitions
│   ├── helm/                           # Helm charts
│   │   ├── swachhzero/                 # Main application chart
│   │   └── dependencies/              # Third-party charts
│   └── docker/                         # Dockerfiles
│       ├── Dockerfile.api
│       ├── Dockerfile.training
│       ├── Dockerfile.serving
│       ├── Dockerfile.ingestion
│       └── Dockerfile.frontend
│
├── docs/                               # Documentation
│   ├── architecture/
│   │   └── SYSTEM_ARCHITECTURE.md      # This document
│   ├── api/
│   │   ├── openapi.yaml                # OpenAPI 3.1 spec
│   │   └── graphql-schema.graphql      # GraphQL schema
│   ├── model-cards/                    # Per-model documentation
│   ├── runbooks/                       # Operational runbooks
│   ├── research/                       # Research notes and papers
│   └── onboarding/                     # Contributor onboarding guides
│
├── scripts/                            # Utility scripts
│   ├── setup-dev.sh                    # Development environment setup
│   ├── seed-data.py                    # Seed development databases
│   ├── benchmark.py                    # Run model benchmarks
│   └── generate-model-card.py          # Auto-generate model cards
│
├── pyproject.toml                      # Python project configuration
├── dvc.yaml                            # DVC pipeline definition
├── dvc.lock                            # DVC reproducibility lock
├── docker-compose.yaml                 # Local development stack
├── Makefile                            # Common development commands
├── CONTRIBUTING.md                     # Contributor guidelines
├── CODE_OF_CONDUCT.md                  # Community code of conduct
├── LICENSE                             # Apache 2.0
└── README.md                           # Project overview
```

---

## 10. Scalability & Performance

### 10.1 Horizontal Scaling Strategy

Every stateless service in SwachhZero scales horizontally via Kubernetes HPA (Horizontal Pod Autoscaler) or Karpenter for node-level scaling.

**Scaling Policies**:

| Service | Scale Metric | Target | Min/Max Replicas |
|---|---|---|---|
| API Gateway | Request rate | 1000 req/s per pod | 3 / 20 |
| Inference Workers (CPU) | CPU utilization | 70% | 4 / 40 |
| Inference Workers (GPU) | GPU utilization | 80% | 2 / 16 |
| Ingestion Services | Kafka consumer lag | < 1000 messages | 2 / 20 |
| WebSocket Server | Connection count | 5000 per pod | 2 / 20 |
| Frontend (Next.js) | CPU utilization | 60% | 2 / 10 |
| Spark Workers | Queue depth | Dynamic allocation | 2 / 100 |

**Karpenter Node Provisioning** (for GPU workloads):

```yaml
# infra/k8s/karpenter-provisioner.yaml
apiVersion: karpenter.sh/v1alpha5
kind: Provisioner
metadata:
  name: gpu-inference
spec:
  requirements:
    - key: node.kubernetes.io/instance-type
      operator: In
      values:
        - n1-standard-8   # GCP
        - g4dn.2xlarge    # AWS
    - key: nvidia.com/gpu
      operator: Exists
  limits:
    resources:
      nvidia.com/gpu: 20  # Max 20 GPU nodes
  ttlSecondsAfterEmpty: 300  # Scale to zero after 5 min idle
  providerRef:
    name: default
```

### 10.2 Data Partitioning & Sharding

| Data Store | Partitioning Strategy | Shard Key |
|---|---|---|
| TimescaleDB | Time-based chunks (1 day) + space partitions (4) | `time` + `station_id` hash |
| PostGIS | Table partitioning by admin_level + spatial index | `admin_level` + `geometry` |
| Neo4j | Fabric (multi-database) by region | `region_id` |
| Redis Cluster | Hash slots (16384) across 3 primaries | Key hash |
| Object Storage (MinIO) | Erasure coding (EC:4) across 4 nodes | Object key prefix |
| Kafka | Topic partitions (12 default) | Message key (source_id or region) |

**Satellite Data Partitioning**: Satellite tiles are organized by MGRS grid zone and acquisition date:

```
s3://swachhzero-silver/satellite/sentinel2/
  └── 2026/
      └── 02/
          └── 17/
              ├── T32TQM/   # MGRS tile
              │   ├── B02.tif
              │   ├── B03.tif
              │   ├── B04.tif
              │   ├── B08.tif
              │   └── metadata.json
              └── T32TQL/
                  └── ...
```

This enables efficient spatial+temporal queries: "Give me all tiles within this bounding box for this date range" maps directly to S3 prefix listing.

### 10.3 Caching Layers

SwachhZero implements a **four-tier caching hierarchy**:

```
Tier 1: Browser Cache
  ├── Static assets (JS, CSS, images): 1 year with content hash
  ├── Map tiles: 6 hours with stale-while-revalidate
  └── API responses: Cache-Control headers per endpoint

Tier 2: CDN (Cloudflare / Cloud CDN)
  ├── Static frontend assets: Edge-cached globally
  ├── Pre-rendered map tiles: Edge-cached with purge on update
  └── API responses for public endpoints: 5 min edge cache

Tier 3: Redis Application Cache
  ├── Prediction results: 1 hour TTL
  ├── Feature vectors: 15 min TTL
  ├── Dashboard aggregations: 5 min TTL
  └── Session data: 24 hour TTL

Tier 4: Database Query Cache
  ├── TimescaleDB continuous aggregates (materialized views)
  ├── PostGIS spatial index cache (shared_buffers)
  └── Neo4j page cache (configured to fit working set)
```

### 10.4 CDN for Static Assets & Tile Serving

**CDN Provider**: Cloudflare (free tier for OSS) or Cloud CDN (GCP-integrated)

**Tile Serving Architecture**:

```mermaid
graph LR
    CLIENT[Map Client<br/>Deck.gl / Mapbox] --> CDN[CDN Edge<br/>200+ PoPs]
    CDN -->|Cache Miss| TILE_SERVER[Tile Server<br/>titiler / martin]
    TILE_SERVER --> COG_STORE[COG Storage<br/>MinIO / S3]
    TILE_SERVER --> PG_MVT[PostGIS<br/>MVT Generation]
```

- **Raster Tiles**: Served via `titiler` (FastAPI-based dynamic tile server that reads COGs directly from object storage via HTTP range requests). No pre-generation needed.
- **Vector Tiles**: Generated by `martin` (Rust-based PostGIS vector tile server) for administrative boundaries, sensor locations, and points of interest.
- **Cache Hit Rate Target**: >95% for commonly viewed regions (configurable TTL per layer)

### 10.5 Performance Budgets & SLOs

| SLO | Target | Measurement |
|---|---|---|
| API Availability | 99.9% (8.76h downtime/year) | Uptime probe every 30s from 3 regions |
| API Latency (p50) | < 100ms | Prometheus histogram |
| API Latency (p95) | < 500ms | Prometheus histogram |
| API Latency (p99) | < 2000ms | Prometheus histogram |
| ML Inference Latency (GPU) | < 200ms per prediction | Triton metrics |
| ML Inference Latency (CPU) | < 500ms per prediction | TorchServe metrics |
| Dashboard Load Time (LCP) | < 2.5s | Lighthouse CI |
| Dashboard Interactivity (FID) | < 100ms | Lighthouse CI |
| Map Tile Response | < 300ms (cache miss) | CDN analytics |
| Data Freshness (sensors) | < 5 min from observation | Kafka consumer lag |
| Data Freshness (satellite) | < 24h from acquisition | Ingestion pipeline metric |
| Batch Prediction | < 4h for global daily run | Airflow SLA |

**Error Budgets**: Based on Google SRE practices. If the error budget for a service is exhausted (e.g., availability drops below 99.9% in a rolling 30-day window), new feature deployments are frozen and the team focuses on reliability improvements.

---

## 11. Component Interaction Diagrams

### 11.1 Satellite Data Ingestion to Prediction Pipeline

```mermaid
sequenceDiagram
    participant COP as Copernicus Hub
    participant ING as Satellite Ingestion Service
    participant KFK as Kafka
    participant PROC as Processing Service<br/>Spark
    participant DL as Data Lake<br/>MinIO
    participant FS as Feature Store<br/>Feast
    participant INF as Inference Service<br/>Triton
    participant CACHE as Redis Cache
    participant API as API Gateway

    Note over COP,API: Satellite Data Ingestion to Prediction

    COP->>ING: New Sentinel-2 scene available<br/>via STAC webhook
    ING->>ING: Download scene via SentinelSat API
    ING->>ING: Validate checksums and metadata
    ING->>DL: Store raw scene in Bronze layer
    ING->>KFK: Publish to<br/>ingestion.satellite.raw

    KFK->>PROC: Consume raw scene event
    PROC->>PROC: Atmospheric correction via Sen2Cor
    PROC->>PROC: Convert to Cloud-Optimized GeoTIFF
    PROC->>PROC: Generate cloud mask via s2cloudless
    PROC->>PROC: Compute spectral indices NDVI, EVI, LST
    PROC->>DL: Store processed tiles in Silver layer
    PROC->>KFK: Publish to<br/>ingestion.satellite.processed

    KFK->>FS: Materialize satellite features
    FS->>FS: Update online and offline stores
    FS->>KFK: Publish to<br/>processing.features.computed

    Note over INF: Triggered by feature update or API request
    INF->>FS: Fetch feature vector for region
    INF->>INF: Run Earth Foundation Model inference
    INF->>INF: Generate SHAP explanations
    INF->>CACHE: Cache prediction result
    INF->>KFK: Publish to<br/>ml.predictions.realtime

    API->>CACHE: Check prediction cache
    CACHE-->>API: Return cached prediction
    API-->>API: Serve to dashboard/API client
```

### 11.2 Real-Time Sensor Data Streaming to Dashboard

```mermaid
sequenceDiagram
    participant SENSOR as IoT Sensor<br/>Air Quality Station
    participant MQTT as MQTT Broker
    participant ING as Sensor Ingestion<br/>Service
    participant KFK as Kafka
    participant FLINK as Flink<br/>Stream Processor
    participant TSDB as TimescaleDB
    participant WS as WebSocket Server
    participant DASH as Dashboard<br/>Next.js

    Note over SENSOR,DASH: Real-time Sensor to Dashboard

    SENSOR->>MQTT: Publish PM2.5 reading<br/>every 60 seconds
    MQTT->>ING: MQTT subscription
    ING->>ING: Validate reading range and quality
    ING->>ING: Apply calibration offset
    ING->>KFK: Publish to<br/>ingestion.sensor.readings

    KFK->>FLINK: Consume sensor reading stream
    FLINK->>FLINK: Apply sliding window aggregation<br/>5-min moving average
    FLINK->>FLINK: Detect anomalies via z-score
    FLINK->>TSDB: Write to hypertable
    FLINK->>KFK: Publish aggregated reading

    alt Anomaly Detected
        FLINK->>KFK: Publish to<br/>alerts.india.warning
        KFK->>WS: Alert event consumed
        WS->>DASH: Push alert via WebSocket
    end

    KFK->>WS: Sensor reading consumed
    WS->>DASH: Push real-time reading<br/>via WebSocket subscription
    DASH->>DASH: Update live chart and map layer
```

### 11.3 Federated Learning Training Round

```mermaid
sequenceDiagram
    participant FL_S as FL Server<br/>Flower - SwachhZero Central
    participant FL_A as FL Client A<br/>India MoEFCC
    participant FL_B as FL Client B<br/>EU Copernicus
    participant FL_C as FL Client C<br/>WHO Regional
    participant REG as Model Registry<br/>MLflow
    participant EVAL as Evaluation Service

    Note over FL_S,EVAL: Federated Learning Round k

    FL_S->>FL_S: Initialize round k<br/>Select participating clients
    FL_S->>FL_A: Send global model W_k via gRPC+TLS
    FL_S->>FL_B: Send global model W_k via gRPC+TLS
    FL_S->>FL_C: Send global model W_k via gRPC+TLS

    par Local Training
        FL_A->>FL_A: Train on local air quality data<br/>5 local epochs
        FL_A->>FL_A: Clip gradients norm <= C
        FL_A->>FL_A: Add calibrated Gaussian noise
        FL_A->>FL_A: Compress update via top-k sparsification
    and
        FL_B->>FL_B: Train on satellite features<br/>5 local epochs
        FL_B->>FL_B: Apply DP mechanisms
        FL_B->>FL_B: Compress update
    and
        FL_C->>FL_C: Train on health indicators<br/>5 local epochs
        FL_C->>FL_C: Apply DP mechanisms
        FL_C->>FL_C: Compress update
    end

    FL_A->>FL_S: Send compressed delta_W_A
    FL_B->>FL_S: Send compressed delta_W_B
    FL_C->>FL_S: Send compressed delta_W_C

    FL_S->>FL_S: Aggregate via weighted FedAvg<br/>W_k+1 = W_k + eta * weighted_sum
    FL_S->>FL_S: Add server-side DP noise

    FL_S->>EVAL: Evaluate W_k+1 on holdout set
    EVAL->>EVAL: Compare metrics vs W_k

    alt Improvement detected
        EVAL->>REG: Register W_k+1 as new version
        FL_S->>FL_S: Proceed to round k+1
    else No improvement
        FL_S->>FL_S: Adjust learning rate<br/>Retry round with different client sample
    end
```

### 11.4 Policy Optimization Simulation Loop

```mermaid
sequenceDiagram
    participant USER as Policymaker<br/>Dashboard
    participant API as Simulation API
    participant ENV as World Model<br/>EFM + PINNs
    participant RL as RL Agent<br/>SAC Policy
    participant VIZ as Visualization<br/>Service
    participant DB as Results DB

    Note over USER,DB: Policy Optimization Simulation

    USER->>API: Create scenario<br/>Region: Maharashtra<br/>Horizon: 10 years<br/>Priorities: w1=0.4, w2=0.3, w3=0.2, w4=0.1

    API->>ENV: Initialize world state S_0<br/>from current observations
    API->>RL: Load trained SAC policy

    loop For each quarter t = 0 to 39
        RL->>RL: Select action a_t from policy<br/>given state s_t
        RL->>ENV: Apply action a_t
        ENV->>ENV: Step physics simulation<br/>EFM predicts next state<br/>PINNs enforce physical constraints
        ENV->>ENV: Compute reward R_t<br/>based on user-defined weights
        ENV->>RL: Return s_t+1, R_t, done
        ENV->>DB: Store trajectory step
        
        alt Every 4 quarters
            DB->>VIZ: Generate intermediate results
            VIZ->>USER: Push progress update<br/>via WebSocket
        end
    end

    RL->>DB: Store complete trajectory<br/>and cumulative reward
    DB->>VIZ: Generate final visualizations<br/>Charts, maps, comparisons
    VIZ->>API: Return scenario results
    API->>USER: Display results with<br/>confidence intervals and<br/>comparison to baseline
```

### 11.5 Citizen Science Data Submission Flow

```mermaid
sequenceDiagram
    participant CIT as Citizen Scientist<br/>Mobile App
    participant API as API Gateway
    participant AUTH as Auth Service<br/>Keycloak
    participant VAL as Validation<br/>Service
    participant ML as ML Classifier
    participant KFK as Kafka
    participant DB as Database
    participant POINTS as Points Ledger
    participant NOTIFY as Notification<br/>Service

    Note over CIT,NOTIFY: Citizen Science Submission Flow

    CIT->>API: POST /citizen/observations<br/>with photo + location + notes
    API->>AUTH: Validate JWT token
    AUTH-->>API: Token valid, role=data_contributor

    API->>VAL: Validate submission
    VAL->>VAL: Check GPS coordinates plausibility
    VAL->>VAL: Verify image is not duplicate<br/>perceptual hash comparison
    VAL->>VAL: Check submission rate limit<br/>max 20 per day per user

    alt Validation passes
        VAL->>ML: Classify submitted image
        ML->>ML: Run waste/species classifier
        ML->>ML: Generate confidence score
        ML-->>VAL: Classification result<br/>confidence: 0.87

        alt Confidence >= 0.70
            VAL->>KFK: Publish to<br/>citizen.submissions
            VAL->>DB: Store observation<br/>status=verified_auto
            VAL->>POINTS: Award contribution points<br/>+10 for verified observation
            POINTS->>CIT: Points balance updated
            VAL->>NOTIFY: Send confirmation
            NOTIFY->>CIT: Push notification<br/>Observation verified automatically
        else Confidence < 0.70
            VAL->>DB: Store observation<br/>status=pending_review
            VAL->>KFK: Publish to<br/>citizen.submissions.review_queue
            VAL->>NOTIFY: Send pending notice
            NOTIFY->>CIT: Push notification<br/>Observation under human review
        end
    else Validation fails
        VAL-->>API: Return 422 with error details
        API-->>CIT: Show validation error
    end
```

---

## 12. Appendices

### Appendix A: Referenced Papers & Standards

| Reference | Full Citation | Relevance |
|---|---|---|
| Prithvi | Jakubik et al., 2023. "Foundation Models for Generalist Geospatial Artificial Intelligence." arXiv:2310.18660 | EFM architecture inspiration |
| ClimaX | Nguyen et al., 2023. "ClimaX: A Foundation Model for Weather and Climate." ICML 2023 | Climate foundation model approach |
| ImageBind | Girdhar et al., 2023. "ImageBind: One Embedding Space To Bind Them All." CVPR 2023 | Multi-modal alignment technique |
| Perceiver IO | Jaegle et al., 2021. "Perceiver IO: A General Architecture." ICML 2022 | Arbitrary modality handling |
| FlashAttention-2 | Dao, 2023. "FlashAttention-2: Faster Attention with Better Parallelism." arXiv:2307.08691 | Memory-efficient attention |
| PINNs | Raissi et al., 2019. "Physics-informed neural networks." Journal of Computational Physics | Physics-constrained learning |
| DeepONet | Lu et al., 2021. "Learning nonlinear operators via DeepONet." Nature Machine Intelligence | Operator learning for PDEs |
| HGT | Hu et al., 2020. "Heterogeneous Graph Transformer." WWW 2020 | Heterogeneous graph modeling |
| SAC | Haarnoja et al., 2018. "Soft Actor-Critic." ICML 2018 | Policy optimization algorithm |
| Dreamer-v3 | Hafner et al., 2023. "Mastering Diverse Domains through World Models." arXiv:2301.04104 | World model for RL |
| FedAvg | McMahan et al., 2017. "Communication-Efficient Learning of Deep Networks." AISTATS 2017 | Federated aggregation |
| SHAP | Lundberg and Lee, 2017. "A Unified Approach to Interpreting Model Predictions." NeurIPS 2017 | Feature attribution |
| DiCE | Mothilal et al., 2020. "Explaining ML Classifiers through Diverse Counterfactual Explanations." FAT* 2020 | Counterfactual explanations |
| MC Dropout | Gal and Ghahramani, 2016. "Dropout as a Bayesian Approximation." ICML 2016 | Uncertainty quantification |
| Data Mesh | Dehghani, 2022. "Data Mesh: Delivering Data-Driven Value at Scale." O Reilly Media | Data architecture philosophy |
| FAIR Data | Wilkinson et al., 2016. "The FAIR Guiding Principles." Scientific Data | Data management principles |
| ML Reproducibility | Pineau et al., 2021. "Improving Reproducibility in ML Research." JMLR | Reproducibility standards |
| STAC | Radiant Earth, 2023. "SpatioTemporal Asset Catalog Specification." | Geospatial data catalog standard |
| OGC Standards | Open Geospatial Consortium, 2023. WMS/WFS/WCS standards | Geospatial interoperability |

### Appendix B: Glossary

| Term | Definition |
|---|---|
| COG | Cloud-Optimized GeoTIFF — raster format supporting HTTP range requests for partial reads |
| MGRS | Military Grid Reference System — tile grid used by Sentinel-2 |
| NDVI | Normalized Difference Vegetation Index — satellite-derived vegetation health metric |
| STAC | SpatioTemporal Asset Catalog — metadata standard for geospatial data |
| FSDP | Fully Sharded Data Parallel — PyTorch distributed training strategy |
| PINN | Physics-Informed Neural Network — NN constrained by physical laws |
| GNN | Graph Neural Network — NN operating on graph-structured data |
| HGT | Heterogeneous Graph Transformer — GNN variant for multi-type node/edge graphs |
| SAC | Soft Actor-Critic — off-policy RL algorithm for continuous action spaces |
| FL | Federated Learning — distributed ML without centralizing data |
| DP | Differential Privacy — mathematical framework for privacy guarantees |
| OPA | Open Policy Agent — policy engine for authorization decisions |
| SPIFFE | Secure Production Identity Framework for Everyone — service identity standard |
| mTLS | Mutual TLS — both client and server authenticate via certificates |
| HPA | Horizontal Pod Autoscaler — K8s automatic pod scaling |
| SLO | Service Level Objective — target reliability metric |

### Appendix C: Environment Configuration

```yaml
# configs/infrastructure/production.yaml
environment: production
region: asia-south1

kubernetes:
  cluster_name: swachhzero-prod
  version: "1.29"
  namespaces:
    - ingestion
    - processing
    - storage
    - ml-training
    - ml-serving
    - api
    - frontend
    - observability
    - istio-system

databases:
  postgresql:
    version: "16"
    instances: 3
    storage_gb: 500
    max_connections: 200
  timescaledb:
    version: "2.14"
    instances: 3
    storage_gb: 2000
    chunk_interval: "1 day"
  neo4j:
    version: "5.15"
    core_instances: 3
    read_replicas: 2
    storage_gb: 200
  redis:
    version: "7.2"
    cluster_size: 6
    memory_gb: 32

kafka:
  brokers: 5
  replication_factor: 3
  default_partitions: 12
  retention_hours: 168

object_storage:
  provider: gcs
  buckets:
    bronze: swachhzero-prod-bronze
    silver: swachhzero-prod-silver
    gold: swachhzero-prod-gold
    models: swachhzero-prod-models

monitoring:
  prometheus_retention: 30d
  loki_retention: 90d
  alert_channels:
    - type: pagerduty
      integration_key: ${PAGERDUTY_KEY}
    - type: slack
      webhook: ${SLACK_WEBHOOK}

security:
  tls_version: "1.3"
  certificate_provider: cert-manager
  vault_address: https://vault.swachhzero.internal
  audit_log_retention_years: 7
```

### Appendix D: Decision Log

This appendix tracks architectural decisions made post-initial design. Each entry follows the MADR (Markdown Any Decision Records) format.

| Phase | Decision | Context | Outcome |
|---|---|---|---|
| V0.1 | Start with FastAPI + SQLite for V0.1 | Needed fastest path to prove deposit ledger viability | Validated core financial loop; migrating to PostgreSQL for V1 |
| V1 Design | Adopt PyTorch over TensorFlow | Research community momentum; torch.compile performance | Unified on PyTorch 2.x; JAX retained for PINNs only |
| V1 Design | Choose Flower over PySyft for FL | PySyft lacked production serving; Flower framework-agnostic | FL prototype operational with 3 simulated clients |
| V1 Design | Adopt Medallion architecture for data lake | Clear quality tiers; familiar to data engineers | Bronze/Silver/Gold implemented on MinIO |
| V1 Design | Use Triton over TorchServe for GPU inference | Dynamic batching; multi-framework support; NVIDIA ecosystem | 40% GPU cost reduction via batching |
| V1 Release | Finalize system architecture for open-source release | Community needs clear, comprehensive architecture doc | This document |

---

> **Document Status**: This architecture specification is a living document. It will be updated as the system evolves. All changes are tracked via Git history on this file.
>
> **Contributing**: To propose architectural changes, open a GitHub issue with the `architecture` label and reference the relevant ADR (Architectural Decision Record) ID from this document.
>
> **License**: This document is released under Apache 2.0, consistent with the SwachhZero project license.