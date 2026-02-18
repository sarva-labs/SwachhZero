# Configuration Reference

SwachhZero uses a hierarchical configuration system built on [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/). Settings are resolved in this priority order:

1. **Environment variables** (highest priority)
2. **`.env` file** in the project root
3. **YAML config files** ([`configs/default.yaml`](../../configs/default.yaml), [`configs/production.yaml`](../../configs/production.yaml))
4. **Built-in defaults** (lowest priority)

All environment variables use the `SZ_` prefix. Nested settings use double-underscore delimiters (e.g., `SZ_DB__POOL_SIZE=50`).

---

## Application Settings

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `SZ_APP_NAME` | `str` | `SwachhZero` | Application display name |
| `SZ_ENVIRONMENT` | `enum` | `development` | `development`, `staging`, `production`, `testing` |
| `SZ_DEBUG` | `bool` | `false` | Enable debug mode (verbose logging, auto-reload) |
| `SZ_LOG_LEVEL` | `str` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` |
| `SZ_VERSION` | `str` | `0.1.0` | Application version |

---

## Database Configuration

Prefix: `SZ_DB_`

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `SZ_DB_POSTGRES_DSN` | `PostgresDsn` | `postgresql+asyncpg://swachhzero:swachhzero@localhost:5432/swachhzero` | PostgreSQL/PostGIS connection string |
| `SZ_DB_TIMESCALE_DSN` | `PostgresDsn` | `postgresql+asyncpg://swachhzero:swachhzero@localhost:5433/timeseries` | TimescaleDB connection string |
| `SZ_DB_REDIS_DSN` | `RedisDsn` | `redis://localhost:6379/0` | Redis connection string |
| `SZ_DB_NEO4J_URI` | `str` | `bolt://localhost:7687` | Neo4j Bolt protocol URI |
| `SZ_DB_NEO4J_USER` | `str` | `neo4j` | Neo4j username |
| `SZ_DB_NEO4J_PASSWORD` | `str` | `swachhzero` | Neo4j password |
| `SZ_DB_POOL_SIZE` | `int` | `20` | Connection pool size (5–100) |
| `SZ_DB_POOL_OVERFLOW` | `int` | `10` | Maximum pool overflow (0–50) |

---

## Storage Configuration

Prefix: `SZ_STORAGE_`

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `SZ_STORAGE_ENDPOINT` | `str` | `http://localhost:9000` | S3/MinIO endpoint URL |
| `SZ_STORAGE_ACCESS_KEY` | `str` | `minioadmin` | S3 access key |
| `SZ_STORAGE_SECRET_KEY` | `str` | `minioadmin` | S3 secret key |
| `SZ_STORAGE_BUCKET_RAW` | `str` | `swachhzero-raw` | Raw data bucket name |
| `SZ_STORAGE_BUCKET_PROCESSED` | `str` | `swachhzero-processed` | Processed data bucket |
| `SZ_STORAGE_BUCKET_MODELS` | `str` | `swachhzero-models` | Model artifacts bucket |
| `SZ_STORAGE_USE_SSL` | `bool` | `false` | Enable SSL for storage connections |

### Using AWS S3 Instead of MinIO

```bash
SZ_STORAGE_ENDPOINT=https://s3.amazonaws.com
SZ_STORAGE_ACCESS_KEY=AKIA...
SZ_STORAGE_SECRET_KEY=wJal...
SZ_STORAGE_USE_SSL=true
```

---

## Kafka Streaming

Prefix: `SZ_KAFKA_`

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `SZ_KAFKA_BOOTSTRAP_SERVERS` | `str` | `localhost:9092` | Kafka broker addresses |
| `SZ_KAFKA_SCHEMA_REGISTRY_URL` | `str` | `http://localhost:8081` | Schema Registry URL |
| `SZ_KAFKA_CONSUMER_GROUP` | `str` | `swachhzero-default` | Default consumer group ID |
| `SZ_KAFKA_AUTO_OFFSET_RESET` | `str` | `earliest` | Offset reset policy (`earliest`, `latest`) |

---

## ML Settings

Prefix: `SZ_ML_`

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `SZ_ML_DEVICE` | `str` | `auto` | Compute device: `auto`, `cpu`, `cuda`, `cuda:0`, `mps`, `tpu` |
| `SZ_ML_MIXED_PRECISION` | `bool` | `true` | Enable FP16/BF16 mixed-precision training |
| `SZ_ML_DEFAULT_BATCH_SIZE` | `int` | `32` | Default batch size (≥1) |
| `SZ_ML_NUM_WORKERS` | `int` | `4` | DataLoader worker processes (≥0) |
| `SZ_ML_MODEL_CACHE_DIR` | `Path` | `models/cache` | Local model cache directory |
| `SZ_ML_CHECKPOINT_DIR` | `Path` | `models/checkpoints` | Training checkpoint directory |
| `SZ_ML_MLFLOW_TRACKING_URI` | `str` | `http://localhost:5000` | MLflow tracking server URI |
| `SZ_ML_WANDB_PROJECT` | `str` | `swachhzero` | Weights & Biases project name |

### Device Auto-Detection

When `SZ_ML_DEVICE=auto`, the system selects the best available device:

1. NVIDIA GPU (`cuda`) — if CUDA is available
2. Apple Silicon (`mps`) — if Metal Performance Shaders is available
3. CPU (`cpu`) — fallback

---

## API Settings

Prefix: `SZ_API_`

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `SZ_API_HOST` | `str` | `0.0.0.0` | API server bind address |
| `SZ_API_PORT` | `int` | `8000` | API server port (1–65535) |
| `SZ_API_WORKERS` | `int` | `4` | Number of uvicorn worker processes |
| `SZ_API_CORS_ORIGINS` | `list[str]` | `["http://localhost:3000"]` | Allowed CORS origins |
| `SZ_API_RATE_LIMIT_PER_MINUTE` | `int` | `60` | Rate limit per API key per minute |
| `SZ_API_API_KEY_HEADER` | `str` | `X-API-Key` | Header name for API key auth |

### CORS Configuration

For production with a custom domain:

```bash
SZ_API_CORS_ORIGINS='["https://dashboard.swachhzero.earth","https://api.swachhzero.earth"]'
```

---

## Security Settings

Prefix: `SZ_SECURITY_`

| Variable | Type | Default | Description |
|----------|------|---------|-------------|
| `SZ_SECURITY_SECRET_KEY` | `str` | `change-me-in-production` | Application secret key (JWT signing) |
| `SZ_SECURITY_JWT_ALGORITHM` | `str` | `RS256` | JWT signing algorithm |
| `SZ_SECURITY_JWT_EXPIRY_MINUTES` | `int` | `30` | JWT token lifetime (≥5 minutes) |
| `SZ_SECURITY_OIDC_ISSUER` | `str` | *(empty)* | OpenID Connect issuer URL |
| `SZ_SECURITY_OIDC_CLIENT_ID` | `str` | *(empty)* | OIDC client ID |
| `SZ_SECURITY_ENCRYPTION_KEY` | `str` | *(empty)* | Fernet key for data encryption |

> ⚠️ **Production:** Always set `SZ_SECURITY_SECRET_KEY` to a cryptographically random value. Generate one with:
> ```bash
> python -c "import secrets; print(secrets.token_urlsafe(64))"
> ```

---

## Configuration Files

### [`configs/default.yaml`](../../configs/default.yaml)

Base configuration applied in all environments:

```yaml
app_name: SwachhZero
environment: development
debug: false
log_level: INFO

database:
  postgres_dsn: postgresql+asyncpg://swachhzero:swachhzero@localhost:5432/swachhzero
  timescale_dsn: postgresql+asyncpg://swachhzero:swachhzero@localhost:5433/timeseries
  redis_dsn: redis://localhost:6379/0
  neo4j_uri: bolt://localhost:7687
  pool_size: 20

storage:
  endpoint: http://localhost:9000
  bucket_raw: swachhzero-raw
  bucket_processed: swachhzero-processed
  bucket_models: swachhzero-models

kafka:
  bootstrap_servers: localhost:9092
  schema_registry_url: http://localhost:8081

ml:
  device: auto
  mixed_precision: true
  default_batch_size: 32
  num_workers: 4

api:
  host: 0.0.0.0
  port: 8000
  workers: 4
  rate_limit_per_minute: 60
```

### [`configs/production.yaml`](../../configs/production.yaml)

Production overrides — typically with higher pool sizes, stricter security, and external service endpoints.

---

## Settings Hierarchy Diagram

```mermaid
graph TD
    A[Environment Variables<br/>SZ_*] -->|highest priority| D[Resolved Settings]
    B[.env File] --> D
    C[YAML Config Files<br/>configs/*.yaml] --> D
    E[Built-in Defaults<br/>Pydantic Field defaults] -->|lowest priority| D
    D --> F[Settings Singleton<br/>get_settings]
```

---

## Programmatic Access

Access settings in Python via the cached singleton:

```python
from swachhzero.core.config import get_settings

settings = get_settings()

# Access nested settings
print(settings.database.postgres_dsn)
print(settings.ml.device)
print(settings.api.rate_limit_per_minute)
print(settings.environment)  # Environment.DEVELOPMENT
```

---

## Related Documentation

- [Installation Guide](installation.md) — initial setup
- [Docker Deployment](../deployment/docker.md) — environment variables in Docker
- [Kubernetes Deployment](../deployment/kubernetes.md) — Helm values configuration
