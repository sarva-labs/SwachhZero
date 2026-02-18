# REST API Reference

Complete reference for the SwachhZero REST API. All endpoints are served under `/api`.

**Base URL:** `http://localhost:8000/api`  
**Interactive docs:** [Swagger UI](http://localhost:8000/docs) · [ReDoc](http://localhost:8000/redoc)

---

## Authentication

All endpoints (except health checks) require authentication via one of:

| Method | Header | Description |
|--------|--------|-------------|
| API Key | `X-API-Key: <key>` | Recommended for server-to-server calls |
| JWT Bearer | `Authorization: Bearer <token>` | For user sessions (OIDC/OAuth2) |

```bash
# API Key authentication
curl -H "X-API-Key: your-api-key" http://localhost:8000/api/data/sources

# JWT authentication
curl -H "Authorization: Bearer eyJhbG..." http://localhost:8000/api/data/sources
```

---

## Common Response Format

All responses return JSON. Paginated endpoints use this structure:

```json
{
  "items": [],
  "total": 100,
  "page": 1,
  "size": 20,
  "pages": 5
}
```

---

## Health Endpoints

Health checks are **unauthenticated** and exempt from rate limiting.

### `GET /health`

Basic liveness probe returning version and uptime.

```bash
curl http://localhost:8000/api/health
```

```json
{
  "status": "healthy",
  "version": "0.1.0",
  "environment": "development",
  "uptime_seconds": 3612.4,
  "timestamp": "2025-01-15T10:30:00Z"
}
```

### `GET /ready`

Readiness probe — verifies all dependencies (PostgreSQL, Redis, model registry, object storage).

```bash
curl http://localhost:8000/api/ready
```

```json
{
  "status": "ready",
  "checks": [
    {"name": "postgresql", "status": "ok", "latency_ms": 2.34},
    {"name": "redis", "status": "ok", "latency_ms": 0.8},
    {"name": "model_registry", "status": "ok"},
    {"name": "object_storage", "status": "ok"}
  ],
  "timestamp": "2025-01-15T10:30:00Z"
}
```

Status values: `ready`, `degraded`, `not_ready`.

### `GET /metrics`

Prometheus-format metrics endpoint.

```bash
curl http://localhost:8000/api/metrics
```

Returns `text/plain; version=0.0.4` format.

---

## Data Endpoints

Prefix: `/api/data`

### `GET /data/sources`

List registered data sources with optional modality filter.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `modality` | `string` | No | Filter: `satellite`, `sensor`, `atmosphere`, `ocean`, `acoustic`, `socioeconomic` |
| `page` | `int` | No | Page number (default: 1) |
| `size` | `int` | No | Page size (default: 20, max: 100) |

```bash
curl -H "X-API-Key: dev-key" \
  "http://localhost:8000/api/data/sources?modality=satellite"
```

### `GET /data/sources/{source_id}`

Retrieve details for a specific data source.

```bash
curl -H "X-API-Key: dev-key" \
  http://localhost:8000/api/data/sources/abc123
```

### `POST /data/ingest`

Trigger an asynchronous data ingestion job. Returns `202 Accepted` with a job ID.

**Request body:**

```json
{
  "source_name": "Sentinel-2 L2A",
  "modality": "satellite",
  "bbox": [77.0, 28.4, 77.5, 28.8],
  "start_date": "2024-01-01",
  "end_date": "2024-01-31",
  "options": {}
}
```

```bash
curl -X POST -H "X-API-Key: dev-key" \
  -H "Content-Type: application/json" \
  -d '{"source_name":"Sentinel-2 L2A","modality":"satellite","bbox":[77.0,28.4,77.5,28.8],"start_date":"2024-01-01","end_date":"2024-01-31"}' \
  http://localhost:8000/api/data/ingest
```

### `GET /data/records`

Query data records with spatial, temporal, and modality filters.

| Parameter | Type | Description |
|-----------|------|-------------|
| `modality` | `string` | Filter by data modality |
| `tier` | `string` | Filter by tier: `bronze`, `silver`, `gold` |
| `min_lon`, `min_lat`, `max_lon`, `max_lat` | `float` | Bounding box filter |
| `start_date`, `end_date` | `string` | ISO 8601 date range |

```bash
curl -H "X-API-Key: dev-key" \
  "http://localhost:8000/api/data/records?modality=satellite&tier=silver&min_lon=77&min_lat=28&max_lon=78&max_lat=29"
```

### `GET /data/records/{record_id}`

Retrieve a specific data record by ID.

### `GET /data/catalog/search`

Full-text search across the data catalog.

| Parameter | Type | Description |
|-----------|------|-------------|
| `q` | `string` | Search query |
| `modality` | `string` | Filter by modality |

```bash
curl -H "X-API-Key: dev-key" \
  "http://localhost:8000/api/data/catalog/search?q=sentinel+ocean"
```

### `GET /data/catalog/statistics`

Aggregate statistics for the entire data catalog.

```bash
curl -H "X-API-Key: dev-key" \
  http://localhost:8000/api/data/catalog/statistics
```

---

## Prediction Endpoints

Prefix: `/api/predictions`

### `POST /predictions/predict`

Submit a prediction request. Returns `202 Accepted`.

**Request body:**

```json
{
  "model_name": "air-quality-gnn",
  "prediction_type": "air_quality",
  "inputs": {
    "latitude": 28.6139,
    "longitude": 77.2090,
    "temperature_c": 32.5
  },
  "bbox": [77.0, 28.4, 77.4, 28.8],
  "start_date": "2024-06-01",
  "end_date": "2024-06-30",
  "config": {}
}
```

**Prediction types:** `climate`, `air_quality`, `biodiversity`, `water_quality`, `carbon`, `land_use`, `policy`

```bash
curl -X POST -H "X-API-Key: dev-key" \
  -H "Content-Type: application/json" \
  -d '{"model_name":"air-quality-gnn","prediction_type":"air_quality","inputs":{"latitude":28.6,"longitude":77.2}}' \
  http://localhost:8000/api/predictions/predict
```

**Response:**

```json
{
  "prediction_id": "a1b2c3d4e5f67890",
  "model_name": "air-quality-gnn",
  "model_version": "2.1.0",
  "prediction_type": "air_quality",
  "status": "completed",
  "values": {"aqi": 142, "pm25_ugm3": 55.3},
  "confidence": 0.85,
  "interpretability": {
    "feature_importance": {"temperature": 0.35, "humidity": 0.25},
    "method": "SHAP"
  },
  "processing_time_ms": 12.45
}
```

### `GET /predictions/{prediction_id}`

Retrieve a prediction result by ID.

### `GET /predictions/models`

List available models with optional filters.

| Parameter | Type | Description |
|-----------|------|-------------|
| `family` | `string` | Filter: `foundation`, `graph`, `physics`, `reinforcement` |
| `prediction_type` | `string` | Filter by supported prediction type |

```bash
curl -H "X-API-Key: dev-key" \
  "http://localhost:8000/api/predictions/models?family=foundation"
```

### `POST /predictions/batch`

Submit up to 100 predictions in a single request. Returns `202 Accepted`.

```json
{
  "model_name": "swachhzero-earth-v1",
  "prediction_type": "climate",
  "items": [
    {"latitude": 28.6, "longitude": 77.2},
    {"latitude": 19.0, "longitude": 72.8}
  ]
}
```

### `GET /predictions/history`

Query prediction history with filters and pagination.

| Parameter | Type | Description |
|-----------|------|-------------|
| `prediction_type` | `string` | Filter by type |
| `model_name` | `string` | Filter by model |
| `status` | `string` | Filter: `pending`, `running`, `completed`, `failed` |

---

## Scenario Endpoints

Prefix: `/api/scenarios`

### `POST /scenarios/simulate`

Run a climate/policy scenario simulation. Returns `202 Accepted`.

```json
{
  "name": "Net Zero India 2050",
  "template": "net_zero_2050",
  "parameters": [
    {"name": "carbon_tax_usd", "value": 150.0, "unit": "USD/tCO2"},
    {"name": "renewable_share_pct", "value": 90.0, "unit": "%"}
  ],
  "region": "IN",
  "time_horizon_years": 30,
  "baseline_year": 2024
}
```

```bash
curl -X POST -H "X-API-Key: dev-key" \
  -H "Content-Type: application/json" \
  -d '{"name":"Test","template":"net_zero_2050","time_horizon_years":30}' \
  http://localhost:8000/api/scenarios/simulate
```

### `GET /scenarios/{scenario_id}`

Retrieve simulation results including outcome time series.

### `GET /scenarios/templates`

List pre-defined scenario templates.

| Parameter | Type | Description |
|-----------|------|-------------|
| `category` | `string` | Filter by category (e.g., `climate`) |

Available templates: `net_zero_2050`, `business_as_usual`, `rapid_transition`, `delayed_action`.

### `POST /scenarios/compare`

Compare outcomes across 2–10 scenarios.

```json
{
  "scenario_ids": ["abc123", "def456"],
  "metrics": ["temperature_anomaly", "co2_concentration"]
}
```

---

## Citizen Science Endpoints

Prefix: `/api/citizen`

### `POST /citizen/observations`

Submit a geolocated environmental observation. Returns `201 Created`.

```json
{
  "observation_type": "air_quality",
  "latitude": 19.076,
  "longitude": 72.877,
  "description": "Heavy smog near highway",
  "measurements": {"pm25": 85.2, "temperature_c": 34.0},
  "media_urls": ["https://storage.example.com/photo1.jpg"],
  "tags": ["urban", "traffic"],
  "campaign_id": "camp-aq-2024"
}
```

**Observation types:** `air_quality`, `water_quality`, `biodiversity`, `noise_level`, `waste`, `weather`, `land_use`, `other`

### `GET /citizen/observations`

Query observations with spatial and type filters.

| Parameter | Type | Description |
|-----------|------|-------------|
| `observation_type` | `string` | Filter by type |
| `status` | `string` | Filter: `pending`, `verified`, `rejected` |
| `campaign_id` | `string` | Filter by campaign |
| `min_lat`, `max_lat`, `min_lon`, `max_lon` | `float` | Bounding box |

### `GET /citizen/leaderboard`

Top contributors ranked by score.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `limit` | `int` | `20` | Number of entries (1–100) |

### `POST /citizen/validate`

Peer-review another user's observation. Returns `201 Created`.

```json
{
  "observation_id": "obs123",
  "verdict": "confirmed",
  "confidence": 0.9,
  "comment": "Consistent with nearby sensor data"
}
```

Verdicts: `confirmed`, `uncertain`, `rejected`. Observations are auto-verified when score ≥ 0.7 with ≥ 3 reviews.

### `GET /citizen/campaigns`

List citizen science campaigns.

| Parameter | Type | Description |
|-----------|------|-------------|
| `status` | `string` | Filter: `active`, `upcoming`, `completed` |
| `observation_type` | `string` | Filter by observation type |

---

## Error Handling

All errors return a consistent JSON structure:

```json
{
  "detail": "Data source 'xyz' not found."
}
```

| Status Code | Meaning |
|-------------|---------|
| `400` | Bad request — invalid parameters or body |
| `401` | Unauthorized — missing or invalid credentials |
| `403` | Forbidden — insufficient permissions |
| `404` | Not found — resource does not exist |
| `422` | Validation error — Pydantic schema violation |
| `429` | Rate limited — too many requests |
| `500` | Internal server error |
| `503` | Service unavailable — dependency down |

---

## Rate Limiting

Requests are rate-limited per API key. The default is **60 requests/minute**.

| Tier | Limit | Description |
|------|-------|-------------|
| Free | 60/min | Default for development keys |
| Standard | 600/min | Registered organisations |
| Premium | 6,000/min | Partner institutions |
| Unlimited | — | Internal services |

Rate limit headers are included in every response:

```
X-RateLimit-Limit: 60
X-RateLimit-Remaining: 58
X-RateLimit-Reset: 1705312260
```

---

## Related Documentation

- [GraphQL API](graphql.md) — alternative query interface
- [Quickstart Guide](../getting-started/quickstart.md) — first API calls
- [Configuration](../getting-started/configuration.md) — API settings
