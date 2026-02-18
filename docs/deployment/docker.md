# Docker Deployment Guide

Deploy SwachhZero using Docker Compose for development, testing, and single-server production environments.

**Source:** [`docker/`](../../docker/) · [`docker-compose.yml`](../../docker-compose.yml)

---

## Quick Start

```bash
# Clone and configure
git clone https://github.com/swachhzero/swachhzero.git
cd swachhzero
cp .env.example .env

# Start all services
docker compose up -d

# Verify
docker compose ps
curl http://localhost:8000/api/health
```

---

## Service Architecture

```mermaid
graph TB
    subgraph Application
        API[API Service<br/>:8000]
        FE[Frontend<br/>:3000]
        WK[Worker<br/>Celery]
    end

    subgraph Databases
        PG[PostgreSQL + PostGIS<br/>:5432]
        TS[TimescaleDB<br/>:5433]
        RD[Redis<br/>:6379]
        N4J[Neo4j<br/>:7687]
    end

    subgraph Infrastructure
        MN[MinIO<br/>:9000 / :9001]
        KF[Kafka<br/>:9092]
        ML[MLflow<br/>:5000]
    end

    subgraph Monitoring
        PR[Prometheus<br/>:9090]
        GR[Grafana<br/>:3001]
    end

    API --> PG & TS & RD & N4J & MN & KF
    WK --> PG & TS & RD & MN & KF & ML
    FE --> API
    PR --> API
    GR --> PR
```

---

## Individual Service Images

### API Server

```dockerfile
# docker/Dockerfile.api
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
RUN pip install -e "."
COPY src/ ./src/
EXPOSE 8000
CMD ["uvicorn", "swachhzero.api.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run independently:

```bash
docker build -f docker/Dockerfile.api -t swachhzero/api:latest .
docker run -p 8000:8000 --env-file .env swachhzero/api:latest
```

### Frontend

```bash
docker build -f docker/Dockerfile.frontend -t swachhzero/frontend:latest .
docker run -p 3000:3000 -e NEXT_PUBLIC_API_URL=http://localhost:8000 swachhzero/frontend:latest
```

### Worker

```bash
docker build -f docker/Dockerfile.worker -t swachhzero/worker:latest .
docker run --env-file .env swachhzero/worker:latest
```

---

## Environment Variables

Key variables to set in your `.env` file:

```bash
# Database credentials
POSTGRES_USER=swachhzero
POSTGRES_PASSWORD=change-in-production
POSTGRES_DB=swachhzero

# TimescaleDB
TIMESCALEDB_USER=swachhzero
TIMESCALEDB_PASSWORD=change-in-production
TIMESCALEDB_DB=swachhzero_timeseries

# Neo4j
NEO4J_AUTH=neo4j/change-in-production

# MinIO
MINIO_ROOT_USER=swachhzero
MINIO_ROOT_PASSWORD=change-in-production-min-8-chars

# Grafana
GRAFANA_ADMIN_USER=admin
GRAFANA_ADMIN_PASSWORD=change-in-production

# Frontend
NEXT_PUBLIC_API_URL=http://localhost:8000
```

See [Configuration Reference](../getting-started/configuration.md) for the complete list of `SZ_*` variables.

---

## Volume Management

Persistent data is stored in named Docker volumes:

| Volume | Service | Data |
|--------|---------|------|
| `postgres_data` | PostgreSQL | Relational data, geospatial metadata |
| `timescaledb_data` | TimescaleDB | Time-series sensor data |
| `redis_data` | Redis | Cache, session data |
| `neo4j_data` | Neo4j | Graph database |
| `neo4j_logs` | Neo4j | Graph database logs |
| `minio_data` | MinIO | Object storage (data lake) |
| `kafka_data` | Kafka | Event streams |
| `prometheus_data` | Prometheus | Metrics history |
| `grafana_data` | Grafana | Dashboards, configurations |

### Backup Volumes

```bash
# Backup PostgreSQL
docker exec swachhzero-postgres pg_dump -U swachhzero swachhzero > backup.sql

# Backup a named volume
docker run --rm -v postgres_data:/data -v $(pwd):/backup alpine \
  tar czf /backup/postgres_data_backup.tar.gz /data
```

### Reset Volumes

```bash
# Stop services and remove volumes (⚠️ destroys all data)
docker compose down -v
```

---

## GPU Support

### Prerequisites

1. Install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
2. Verify: `docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi`

### Enable GPU for Worker

Create a `docker-compose.override.yml`:

```yaml
services:
  worker:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    environment:
      - SZ_ML_DEVICE=cuda
      - NVIDIA_VISIBLE_DEVICES=all
```

Then restart:

```bash
docker compose up -d worker
```

### GPU for API (Inference)

```yaml
services:
  api:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - SZ_ML_DEVICE=cuda:0
```

---

## Production Configuration

### Production Docker Compose

Use the production override file:

```bash
docker compose -f docker-compose.yml -f docker/docker-compose.prod.yml up -d
```

Key production changes:

```yaml
# docker/docker-compose.prod.yml
services:
  api:
    restart: always
    environment:
      - SZ_ENVIRONMENT=production
      - SZ_DEBUG=false
      - SZ_LOG_LEVEL=WARNING
      - SZ_SECURITY_SECRET_KEY=${SECRET_KEY}
      - SZ_API_WORKERS=8
    deploy:
      replicas: 3
      resources:
        limits:
          cpus: "2.0"
          memory: 4G

  frontend:
    restart: always
    environment:
      - NODE_ENV=production

  postgres:
    restart: always
    environment:
      - POSTGRES_PASSWORD=${POSTGRES_PASSWORD}
    deploy:
      resources:
        limits:
          memory: 8G
    command: >
      postgres
      -c shared_buffers=2GB
      -c effective_cache_size=6GB
      -c work_mem=256MB
      -c max_connections=200
```

### Health Checks

All critical services include health checks in [`docker-compose.yml`](../../docker-compose.yml):

| Service | Health Check | Interval |
|---------|-------------|----------|
| API | `curl -f http://localhost:8000/api/health` | 30s |
| Frontend | `wget -qO- http://localhost:3000/api/health` | 30s |
| PostgreSQL | `pg_isready -U swachhzero` | 10s |
| TimescaleDB | `pg_isready -U swachhzero` | 10s |
| Redis | `redis-cli ping` | 10s |
| MinIO | `curl -f http://localhost:9000/minio/health/live` | 30s |

---

## Development Docker Compose

For local development with hot-reload and source mounting:

```bash
docker compose -f docker-compose.yml -f docker/docker-compose.dev.yml up -d
```

The dev override mounts source code for live reloading:

```yaml
# docker/docker-compose.dev.yml
services:
  api:
    volumes:
      - ./src:/app/src
    environment:
      - SZ_DEBUG=true
      - SZ_LOG_LEVEL=DEBUG
    command: >
      uvicorn swachhzero.api.app:create_app --factory
      --host 0.0.0.0 --port 8000 --reload
```

---

## Common Operations

```bash
# View logs for a service
docker compose logs api -f --tail 100

# Restart a single service
docker compose restart worker

# Scale workers
docker compose up -d --scale worker=4

# Execute command in a container
docker compose exec api python -c "from swachhzero.core.config import get_settings; print(get_settings())"

# Access PostgreSQL shell
docker compose exec postgres psql -U swachhzero

# Access Redis CLI
docker compose exec redis redis-cli
```

---

## Related Documentation

- [Installation Guide](../getting-started/installation.md) — full setup instructions
- [Kubernetes Deployment](kubernetes.md) — production-scale deployment
- [Configuration Reference](../getting-started/configuration.md) — all environment variables
