# Installation Guide

Complete instructions for setting up SwachhZero on your local machine or server.

## Prerequisites

| Software | Version | Purpose |
|----------|---------|---------|
| Python | 3.12+ | Backend runtime |
| Node.js | 22+ | Frontend runtime |
| Docker | 24+ | Container orchestration |
| Docker Compose | 2.20+ | Multi-service management |
| Git | 2.40+ | Version control |
| CUDA *(optional)* | 12.x | GPU-accelerated training |

> **Tip:** Run `python --version`, `node --version`, and `docker --version` to verify installed versions.

---

## 1. Clone the Repository

```bash
git clone https://github.com/swachhzero/swachhzero.git
cd swachhzero
```

To include sample data and model weights:

```bash
git lfs install
git lfs pull
```

---

## 2. Python Environment Setup

### 2.1 Create a Virtual Environment

```bash
python -m venv .venv

# Linux / macOS
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Windows (cmd)
.venv\Scripts\activate.bat
```

### 2.2 Install the Package

**Core only** (API, data pipeline, monitoring):

```bash
pip install -e "."
```

**Full installation** (ML, federated learning, geospatial, streaming, dev tools, docs):

```bash
pip install -e ".[all]"
```

**Selective extras** — install only what you need:

```bash
# ML models (PyTorch, JAX, transformers, MLflow)
pip install -e ".[ml]"

# Federated learning (Flower, differential privacy)
pip install -e ".[federated]"

# Geospatial tools (STAC, planetary-computer, leafmap)
pip install -e ".[geo]"

# Kafka streaming
pip install -e ".[streaming]"

# Development tools (pytest, ruff, mypy)
pip install -e ".[dev]"

# Documentation generation (MkDocs)
pip install -e ".[docs]"
```

### 2.3 Configure Pre-commit Hooks

```bash
pre-commit install
```

---

## 3. Frontend Setup

```bash
cd src/frontend
npm install
```

For development mode:

```bash
npm run dev
```

The frontend will be available at [http://localhost:3000](http://localhost:3000).

Return to the project root:

```bash
cd ../..
```

---

## 4. Docker Compose Quickstart

The fastest way to start all services (API, frontend, databases, Kafka, MinIO, monitoring):

```bash
# Copy environment template
cp .env.example .env

# Start all services
docker compose up -d
```

This launches **13 services**:

| Service | Port | Description |
|---------|------|-------------|
| API | 8000 | FastAPI backend |
| Frontend | 3000 | Next.js dashboard |
| PostgreSQL + PostGIS | 5432 | Primary database |
| TimescaleDB | 5433 | Time-series database |
| Redis | 6379 | Cache & message broker |
| Neo4j | 7474 / 7687 | Graph database |
| MinIO | 9000 / 9001 | Object storage (S3-compatible) |
| Kafka | 9092 | Event streaming |
| MLflow | 5000 | Experiment tracking |
| Prometheus | 9090 | Metrics collection |
| Grafana | 3001 | Monitoring dashboards |

Check service status:

```bash
docker compose ps
docker compose logs api --tail 50
```

---

## 5. Verify Installation

### CLI Check

```bash
swachhzero --help
```

### Run the Test Suite

```bash
# Unit tests (fast)
pytest tests/unit -v

# Integration tests
pytest tests/integration -v

# Full suite with coverage
pytest --cov=src/swachhzero --cov-report=html
```

### Health Check

With the API running:

```bash
curl http://localhost:8000/api/health
```

Expected response:

```json
{
  "status": "healthy",
  "version": "0.1.0",
  "environment": "development",
  "uptime_seconds": 12.3,
  "timestamp": "2025-01-15T10:30:00Z"
}
```

---

## 6. Environment Configuration

Copy the example environment file and customise:

```bash
cp .env.example .env
```

Key variables to configure — see the [Configuration Reference](configuration.md) for the full list:

```bash
# Application
SZ_ENVIRONMENT=development
SZ_LOG_LEVEL=INFO

# Database
SZ_DB_POSTGRES_DSN=postgresql+asyncpg://swachhzero:swachhzero@localhost:5432/swachhzero

# Storage
SZ_STORAGE_ENDPOINT=http://localhost:9000
SZ_STORAGE_ACCESS_KEY=minioadmin
SZ_STORAGE_SECRET_KEY=minioadmin

# ML
SZ_ML_DEVICE=auto
```

---

## 7. Troubleshooting

### Port Conflicts

If a port is already in use, override it in your `.env`:

```bash
# Example: PostgreSQL on a different port
POSTGRES_PORT=5434
```

Or edit [`docker-compose.yml`](../../docker-compose.yml) port mappings.

### GPU Setup (NVIDIA)

1. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).
2. Verify with `nvidia-smi` and `docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi`.
3. Enable GPU in the worker service:

```yaml
# docker-compose.override.yml
services:
  worker:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
```

### Apple Silicon (M1/M2/M3)

- Use Docker Desktop 4.25+ with Rosetta emulation enabled.
- Set `SZ_ML_DEVICE=mps` to use Metal Performance Shaders for PyTorch.
- Some JAX features require the `jax-metal` package:

```bash
pip install jax-metal
```

### Python Dependency Conflicts

```bash
# Create a fresh environment
python -m venv .venv-clean
source .venv-clean/bin/activate
pip install -e ".[all]"
```

### Docker Memory Issues

Increase Docker Desktop memory allocation to at least **8 GB** (16 GB recommended for ML workloads):

- **Docker Desktop → Settings → Resources → Memory**

---

## Next Steps

- [Quickstart Guide](quickstart.md) — get running in 5 minutes
- [Configuration Reference](configuration.md) — all settings explained
- [Architecture Overview](../architecture/SYSTEM_ARCHITECTURE.md) — understand the system design
