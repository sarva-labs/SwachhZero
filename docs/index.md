# SwachhZero Documentation

<p align="center">
  <strong>AI Platform for Planetary Well-Being</strong><br/>
  Multi-modal Earth observation, prediction, and policy optimisation
</p>

<p align="center">
  <a href="getting-started/quickstart.md">Quickstart</a> ·
  <a href="api/rest.md">API Reference</a> ·
  <a href="models/foundation.md">Models</a> ·
  <a href="architecture/SYSTEM_ARCHITECTURE.md">Architecture</a>
</p>

---

## What is SwachhZero?

SwachhZero is an open-source AI platform that fuses satellite imagery, climate data, sensor networks, acoustic monitoring, and socioeconomic indicators to understand, predict, and optimise planetary health. It provides:

- **Foundation Earth Model** — a multi-modal transformer that learns unified representations across five data modalities
- **Physics-Informed Neural Networks** — PDE-constrained models for atmospheric transport, ocean circulation, and carbon cycle dynamics
- **Graph Neural Networks** — ecosystem modelling, species risk prediction, and environmental knowledge graphs
- **Reinforcement Learning** — policy optimisation for climate action, water management, and urban sustainability
- **Federated Learning** — privacy-preserving collaborative training across institutions
- **Citizen Science** — community-powered environmental observations with peer validation

---

## Key Features

| Feature | Description |
|---------|-------------|
| 🌍 Multi-modal AI | Fuse satellite, climate, sensor, acoustic, and tabular data |
| 🔬 Physics-aware | PDE constraints ensure physically consistent predictions |
| 🗺️ Geospatial-native | PostGIS, STAC, tile generation, geohash indexing |
| 📊 Real-time dashboards | Next.js frontend with interactive maps and charts |
| 🔒 Privacy-first | Differential privacy and secure aggregation for federated learning |
| 🚀 Production-ready | Docker Compose, Helm charts, Terraform, CI/CD |
| 📡 Multi-database | PostgreSQL, TimescaleDB, Neo4j, Redis, MinIO |
| 🤝 Citizen science | Community observations, campaigns, gamified leaderboards |

---

## Architecture

```mermaid
graph TB
    subgraph Data Sources
        SAT[🛰️ Satellite]
        SEN[📡 Sensors]
        OCN[🌊 Ocean]
        ATM[🌤️ Atmosphere]
        ACO[🎤 Acoustic]
        SOC[📊 Socioeconomic]
    end

    subgraph SwachhZero Platform
        ING[Ingestion Pipeline] --> DL[Data Lake<br/>MinIO/S3]
        DL --> PROC[Processing<br/>Transforms & Validation]
        PROC --> FS[Feature Store]

        FS --> FM[Foundation Model]
        FS --> PINN[Physics-Informed NN]
        FS --> GNN[Graph NN]
        FS --> RL[Reinforcement Learning]

        FM & PINN & GNN & RL --> INF[Inference Engine]
        INF --> API[REST & GraphQL API]
        API --> FE[Dashboard<br/>Next.js]
        API --> CS[Citizen Science]
    end

    SAT & SEN & OCN & ATM & ACO & SOC --> ING

    subgraph Infrastructure
        PG[(PostgreSQL)]
        TS[(TimescaleDB)]
        N4J[(Neo4j)]
        RD[(Redis)]
        KF[Kafka]
        ML[MLflow]
        MON[Prometheus + Grafana]
    end
```

→ [Full Architecture Documentation](architecture/SYSTEM_ARCHITECTURE.md)

---

## Quick Navigation

### 🚀 Getting Started

| Guide | Description |
|-------|-------------|
| [Installation](getting-started/installation.md) | Prerequisites, setup, and verify |
| [Quickstart](getting-started/quickstart.md) | Running in 5 minutes |
| [Configuration](getting-started/configuration.md) | All settings and environment variables |

### 📡 API

| Guide | Description |
|-------|-------------|
| [REST API](api/rest.md) | Complete endpoint reference with curl examples |
| [GraphQL API](api/graphql.md) | Schema, queries, mutations, and subscriptions |

### 🧠 Models

| Guide | Description |
|-------|-------------|
| [Earth Foundation Model](models/foundation.md) | Multi-modal transformer architecture |
| [Physics-Informed Models](models/physics.md) | PINNs for atmospheric, ocean, and carbon cycle |
| [Graph Neural Networks](models/graphs.md) | Ecosystem GNN and knowledge graph embeddings |
| [Reinforcement Learning](models/rl.md) | Climate, water, and urban policy optimisation |
| [Federated Learning](models/federated.md) | Privacy-preserving collaborative training |

### 📂 Data

| Guide | Description |
|-------|-------------|
| [Data Ingestion](data/ingestion.md) | Satellite, sensor, ocean, atmosphere, acoustic sources |
| [Data Processing](data/processing.md) | Transforms, validation, normalisation |
| [Storage Architecture](data/storage.md) | Data lake, time-series, graph, feature store |

### 🚢 Deployment

| Guide | Description |
|-------|-------------|
| [Docker](deployment/docker.md) | Docker Compose for dev and single-server |
| [Kubernetes](deployment/kubernetes.md) | Helm charts, scaling, GPU, Terraform |

### 📐 Architecture

| Guide | Description |
|-------|-------------|
| [System Architecture](architecture/SYSTEM_ARCHITECTURE.md) | Complete system design document |

---

## Target Audience

SwachhZero is built for:

- **Researchers** — climate scientists, ecologists, environmental engineers
- **Governments** — environmental ministries, urban planners, policy makers
- **NGOs** — conservation organisations, public health agencies
- **Developers** — data engineers, ML engineers, full-stack developers
- **Citizens** — community scientists contributing environmental observations

---

## Technology Stack

| Layer | Technologies |
|-------|-------------|
| **Backend** | Python 3.12, FastAPI, Celery, Pydantic |
| **Frontend** | Next.js, React, TypeScript, Tailwind CSS |
| **ML** | PyTorch, JAX, Transformers, PyTorch Lightning |
| **Data** | Pandas, GeoPandas, Xarray, Dask, Polars |
| **Databases** | PostgreSQL + PostGIS, TimescaleDB, Neo4j, Redis |
| **Storage** | MinIO / S3, Kafka, Zarr |
| **Monitoring** | Prometheus, Grafana, OpenTelemetry, structlog |
| **DevOps** | Docker, Kubernetes, Helm, Terraform, GitHub Actions |

---

## Community

- **Repository:** [github.com/swachhzero/swachhzero](https://github.com/swachhzero/swachhzero)
- **Documentation:** [docs.swachhzero.earth](https://docs.swachhzero.earth)
- **Website:** [swachhzero.earth](https://swachhzero.earth)
- **Issues:** [GitHub Issues](https://github.com/swachhzero/swachhzero/issues)
- **Discussions:** [GitHub Discussions](https://github.com/swachhzero/swachhzero/discussions)
- **Contributing:** [CONTRIBUTING.md](../CONTRIBUTING.md)
- **Code of Conduct:** [CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md)
- **Security:** [SECURITY.md](../SECURITY.md)
- **License:** [Apache 2.0](../LICENSE)

---

<p align="center">
  <em>Built with ❤️ for the planet</em>
</p>
