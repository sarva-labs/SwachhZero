# GraphQL API Reference

SwachhZero provides a GraphQL API alongside the [REST API](rest.md) for flexible, client-driven queries.

**Endpoint:** `POST /graphql`  
**Playground:** [http://localhost:8000/graphql](http://localhost:8000/graphql)

---

## Overview

The GraphQL API is powered by [Strawberry GraphQL](https://strawberry.rocks/) when installed. A lightweight fallback mode is available without the `strawberry-graphql` dependency.

```bash
# Install with full GraphQL support
pip install strawberry-graphql[fastapi]
```

---

## Schema Overview

```mermaid
graph LR
    subgraph Queries
        A[dataSources] --> D[GQLDataSource]
        B[predictions] --> E[GQLPrediction]
        C[models] --> F[GQLModelInfo]
        G[scenario] --> H[GQLScenario]
        I[observations] --> J[GQLObservation]
        K[campaigns] --> L[GQLCampaign]
    end

    subgraph Mutations
        M[submitPrediction] --> E
        N[submitObservation] --> J
    end
```

### Types

| Type | Description |
|------|-------------|
| `GQLDataSource` | Registered data source (name, modality, provider, URL) |
| `GQLPrediction` | Prediction result with values and confidence |
| `GQLModelInfo` | Available model metadata |
| `GQLScenario` | Scenario simulation result with outcomes |
| `GQLObservation` | Citizen science observation |
| `GQLCampaign` | Citizen science campaign |

---

## Queries

### `dataSources`

List registered data sources with optional filtering.

```graphql
query {
  dataSources(modality: "satellite", limit: 10) {
    id
    name
    modality
    provider
    url
    description
    updateFrequency
    license
    recordCount
  }
}
```

**Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `modality` | `String` | `null` | Filter by data modality |
| `limit` | `Int` | `20` | Maximum results |

### `predictions`

Query prediction results.

```graphql
query {
  predictions(predictionType: "air_quality", modelName: "air-quality-gnn", limit: 5) {
    predictionId
    modelName
    modelVersion
    predictionType
    status
    values
    confidence
    processingTimeMs
    createdAt
  }
}
```

**Arguments:**

| Argument | Type | Default | Description |
|----------|------|---------|-------------|
| `predictionType` | `String` | `null` | Filter by type |
| `modelName` | `String` | `null` | Filter by model |
| `limit` | `Int` | `20` | Maximum results |

### `models`

List all available ML models.

```graphql
query {
  models {
    name
    version
    family
    predictionTypes
    description
    status
    metrics
  }
}
```

### `scenario`

Retrieve a specific scenario simulation by ID.

```graphql
query {
  scenario(scenarioId: "abc123def456") {
    scenarioId
    name
    template
    description
    status
    region
    baselineYear
    timeHorizonYears
    parameters {
      name
      value
      unit
    }
    outcomes {
      metric
      unit
      finalValue
      changeFromBaseline
      timeSeries {
        year
        value
        lowerBound
        upperBound
      }
    }
    summary
    processingTimeMs
  }
}
```

### `observations`

Query citizen science observations.

```graphql
query {
  observations(observationType: "biodiversity", limit: 10) {
    id
    observationType
    latitude
    longitude
    description
    measurements
    submittedBy
    validationScore
    status
    campaignId
    createdAt
  }
}
```

### `campaigns`

List citizen science campaigns.

```graphql
query {
  campaigns(status: "active") {
    id
    name
    description
    observationType
    status
    region
    startDate
    endDate
    goalObservations
    currentObservations
    organizer
  }
}
```

---

## Mutations

### `submitPrediction`

Submit a prediction request through GraphQL.

```graphql
mutation {
  submitPrediction(
    modelName: "swachhzero-earth-v1"
    predictionType: "climate"
    bbox: [77.0, 28.4, 77.5, 28.8]
    startDate: "2024-06-01"
    endDate: "2024-12-31"
  ) {
    predictionId
    modelName
    status
    values
    confidence
  }
}
```

**Arguments:**

| Argument | Type | Required | Description |
|----------|------|----------|-------------|
| `modelName` | `String!` | Yes | Model to use |
| `predictionType` | `String!` | Yes | Prediction type |
| `bbox` | `[Float]` | No | Bounding box |
| `startDate` | `String` | No | Start date (ISO 8601) |
| `endDate` | `String` | No | End date (ISO 8601) |

### `submitObservation`

Submit a citizen science observation.

```graphql
mutation {
  submitObservation(
    observationType: "water_quality"
    latitude: 19.076
    longitude: 72.877
    description: "Clear water at the estuary"
    campaignId: "camp-water-2024"
  ) {
    id
    observationType
    latitude
    longitude
    status
    createdAt
  }
}
```

**Arguments:**

| Argument | Type | Required | Description |
|----------|------|----------|-------------|
| `observationType` | `String!` | Yes | Observation type |
| `latitude` | `Float!` | Yes | Latitude (WGS84) |
| `longitude` | `Float!` | Yes | Longitude (WGS84) |
| `description` | `String` | No | Text description |
| `campaignId` | `String` | No | Associated campaign |

---

## Subscription Support

WebSocket-based subscriptions are available for real-time data streaming:

```graphql
subscription {
  predictionUpdates(modelName: "air-quality-gnn") {
    predictionId
    status
    values
    completedAt
  }
}
```

Connect via WebSocket at `ws://localhost:8000/graphql` using the `graphql-ws` protocol.

> **Note:** Subscriptions require the full Strawberry GraphQL installation and WebSocket support in your client.

---

## Using with `curl`

```bash
# Query data sources
curl -X POST http://localhost:8000/graphql \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key" \
  -d '{
    "query": "{ dataSources(limit: 5) { name modality provider } }"
  }'

# Submit prediction via mutation
curl -X POST http://localhost:8000/graphql \
  -H "Content-Type: application/json" \
  -H "X-API-Key: dev-key" \
  -d '{
    "query": "mutation { submitPrediction(modelName: \"air-quality-gnn\", predictionType: \"air_quality\") { predictionId status values } }"
  }'
```

---

## Using with Python

```python
import httpx

GRAPHQL_URL = "http://localhost:8000/graphql"
HEADERS = {"X-API-Key": "dev-key", "Content-Type": "application/json"}

# Query all models
query = """
{
  models {
    name
    version
    family
    description
    predictionTypes
  }
}
"""

response = httpx.post(GRAPHQL_URL, headers=HEADERS, json={"query": query})
data = response.json()["data"]

for model in data["models"]:
    print(f"  {model['name']} v{model['version']} ({model['family']})")
```

---

## Fallback Mode

If `strawberry-graphql` is not installed, the GraphQL endpoint operates in **fallback mode** — a lightweight REST-based handler that supports a subset of operations by dispatching to the same resolvers.

Check the current mode:

```bash
curl http://localhost:8000/graphql
```

Fallback response:

```json
{
  "message": "SwachhZero GraphQL API (fallback mode)",
  "note": "Install strawberry-graphql for full GraphQL support.",
  "queries": ["dataSources", "predictions", "models", "scenario", "observations", "campaigns"],
  "mutations": ["submitPrediction", "submitObservation"]
}
```

---

## Related Documentation

- [REST API Reference](rest.md) — full REST endpoint documentation
- [Quickstart Guide](../getting-started/quickstart.md) — first API calls
- [Architecture Overview](../architecture/SYSTEM_ARCHITECTURE.md) — API layer design
