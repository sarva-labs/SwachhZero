# Quickstart Guide

Get SwachhZero running and make your first API calls in under 5 minutes.

> **Prerequisites:** Docker and Docker Compose installed. See [Installation Guide](installation.md) for full setup.

---

## 1. Start All Services

```bash
git clone https://github.com/swachhzero/swachhzero.git
cd swachhzero
cp .env.example .env
docker compose up -d
```

Wait for services to become healthy (~60 seconds):

```bash
docker compose ps
```

---

## 2. Access the Dashboard

Open [http://localhost:3000](http://localhost:3000) in your browser.

The dashboard provides:

- **Earth Metrics** — real-time planetary health indicators
- **Interactive Map** — geospatial data layers with time slider
- **Predictions** — AI model inference results
- **Scenarios** — climate what-if simulations
- **Citizen Science** — community observation portal
- **Data Explorer** — browse ingested datasets

---

## 3. Health Check

Verify the API is running:

```bash
curl http://localhost:8000/api/health
```

```json
{
  "status": "healthy",
  "version": "0.1.0",
  "environment": "development",
  "uptime_seconds": 45.2,
  "timestamp": "2025-01-15T10:30:00Z"
}
```

Check dependency readiness:

```bash
curl http://localhost:8000/api/ready
```

---

## 4. Make Your First Prediction

Submit an air quality prediction using the Foundation Earth Model:

```bash
curl -X POST http://localhost:8000/api/predictions/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key" \
  -d '{
    "model_name": "air-quality-gnn",
    "prediction_type": "air_quality",
    "inputs": {
      "latitude": 28.6139,
      "longitude": 77.2090,
      "temperature_c": 32.5,
      "humidity_pct": 65,
      "wind_speed_ms": 3.2
    },
    "bbox": [77.0, 28.4, 77.4, 28.8]
  }'
```

Response:

```json
{
  "prediction_id": "a1b2c3d4e5f67890",
  "model_name": "air-quality-gnn",
  "model_version": "2.1.0",
  "prediction_type": "air_quality",
  "status": "completed",
  "values": {
    "aqi": 142,
    "pm25_ugm3": 55.3,
    "pm10_ugm3": 98.7,
    "o3_ppb": 45.2
  },
  "confidence": 0.85,
  "processing_time_ms": 12.45
}
```

---

## 5. Run a Climate Scenario Simulation

Simulate a "Net Zero by 2050" pathway:

```bash
curl -X POST http://localhost:8000/api/scenarios/simulate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key" \
  -d '{
    "name": "My Net Zero Scenario",
    "template": "net_zero_2050",
    "parameters": [
      {"name": "carbon_tax_usd", "value": 200.0, "unit": "USD/tCO2"},
      {"name": "renewable_share_pct", "value": 85.0, "unit": "%"}
    ],
    "region": "global",
    "time_horizon_years": 30,
    "baseline_year": 2024
  }'
```

The response includes projected temperature anomaly, CO₂ concentration, and sea-level rise time series.

---

## 6. Ingest Sample Data

Trigger satellite imagery ingestion for a region:

```bash
curl -X POST http://localhost:8000/api/data/ingest \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key" \
  -d '{
    "source_name": "Sentinel-2 L2A",
    "modality": "satellite",
    "bbox": [77.0, 28.4, 77.5, 28.8],
    "start_date": "2024-01-01",
    "end_date": "2024-01-31"
  }'
```

```json
{
  "job_id": "f8e7d6c5b4a3",
  "status": "queued",
  "source_name": "Sentinel-2 L2A",
  "modality": "satellite",
  "message": "Ingestion job queued successfully"
}
```

Browse available data sources:

```bash
curl http://localhost:8000/api/data/sources \
  -H "X-API-Key: dev-key"
```

---

## 7. Explore the Interactive Map

Navigate to [http://localhost:3000/map](http://localhost:3000/map) to:

- Toggle data layers (air quality, land use, biodiversity, ocean)
- Use the **time slider** to animate changes over time
- Click any point for detailed readings and predictions
- Switch between satellite, terrain, and data-overlay base maps

---

## 8. Python SDK Usage

Use SwachhZero programmatically in your Python scripts or notebooks:

```python
import httpx

API_BASE = "http://localhost:8000/api"
HEADERS = {"X-API-Key": "dev-key"}

# List available models
response = httpx.get(f"{API_BASE}/predictions/models", headers=HEADERS)
models = response.json()
for model in models:
    print(f"{model['name']} v{model['version']} — {model['description']}")

# Submit a prediction
prediction = httpx.post(
    f"{API_BASE}/predictions/predict",
    headers=HEADERS,
    json={
        "model_name": "swachhzero-earth-v1",
        "prediction_type": "climate",
        "inputs": {
            "latitude": 51.5074,
            "longitude": -0.1278,
            "time_horizon_days": 90,
        },
    },
).json()

print(f"Temperature anomaly: {prediction['values']['temperature_anomaly_c']}°C")
print(f"Confidence: {prediction['confidence']:.0%}")

# Run a scenario
scenario = httpx.post(
    f"{API_BASE}/scenarios/simulate",
    headers=HEADERS,
    json={
        "name": "Rapid Transition",
        "template": "rapid_transition",
        "time_horizon_years": 50,
    },
).json()

for outcome in scenario["outcomes"]:
    print(f"{outcome['metric']}: {outcome['final_value']} {outcome['unit']}")
```

---

## 9. Submit a Citizen Science Observation

Contribute environmental data via the API:

```bash
curl -X POST http://localhost:8000/api/citizen/observations \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key" \
  -d '{
    "observation_type": "air_quality",
    "latitude": 19.0760,
    "longitude": 72.8777,
    "description": "Hazy conditions near the coast",
    "measurements": {"pm25": 42.5, "temperature_c": 30.2},
    "tags": ["urban", "coastal"],
    "campaign_id": "camp-aq-2024"
  }'
```

---

## Service URLs Reference

| Service | URL |
|---------|-----|
| Dashboard | [http://localhost:3000](http://localhost:3000) |
| API Docs (Swagger) | [http://localhost:8000/docs](http://localhost:8000/docs) |
| API Docs (ReDoc) | [http://localhost:8000/redoc](http://localhost:8000/redoc) |
| GraphQL Playground | [http://localhost:8000/graphql](http://localhost:8000/graphql) |
| MinIO Console | [http://localhost:9001](http://localhost:9001) |
| Neo4j Browser | [http://localhost:7474](http://localhost:7474) |
| MLflow UI | [http://localhost:5000](http://localhost:5000) |
| Grafana | [http://localhost:3001](http://localhost:3001) |
| Prometheus | [http://localhost:9090](http://localhost:9090) |

---

## Next Steps

- [Configuration Reference](configuration.md) — customise all settings
- [REST API Reference](../api/rest.md) — complete endpoint documentation
- [Data Ingestion Guide](../data/ingestion.md) — connect real-world data sources
- [Earth Foundation Model](../models/foundation.md) — understand the core AI model
