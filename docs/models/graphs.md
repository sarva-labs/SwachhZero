# Graph Neural Networks

SwachhZero uses Graph Neural Networks (GNNs) to model complex ecological relationships, species interactions, and environmental knowledge graphs where relational structure is critical.

**Source:** [`src/swachhzero/models/graphs/`](../../src/swachhzero/models/graphs/)

---

## Architecture Overview

```mermaid
graph TB
    subgraph Data
        S[Species Nodes] --> HG[Heterogeneous Graph]
        H[Habitat Nodes] --> HG
        E[Environmental Nodes] --> HG
        R[Region Nodes] --> HG
    end

    HG --> GNN[Ecosystem GNN<br/>HeteroGAT + GraphSAGE]
    GNN --> SR[Species Risk<br/>Prediction]
    GNN --> BI[Biodiversity<br/>Index]
    GNN --> EC[Ecosystem<br/>Connectivity]

    subgraph Knowledge Graph
        KG[Environmental KG] --> KGE[Knowledge Graph<br/>Embeddings]
        KGE --> RE[Relation<br/>Reasoning]
    end
```

---

## Ecosystem GNN

The [`ecosystem.py`](../../src/swachhzero/models/graphs/ecosystem.py) module implements heterogeneous graph neural networks for ecosystem modelling.

### Heterogeneous Graph Construction

The ecosystem graph contains multiple node and edge types:

**Node types:**

| Type | Features | Description |
|------|----------|-------------|
| `species` | Taxonomy, traits, population | Individual species entities |
| `habitat` | Area, type, condition | Ecosystem habitats |
| `region` | Coordinates, climate zone | Geographic regions |
| `sensor` | Type, location, readings | Monitoring stations |
| `threat` | Type, severity, scope | Environmental threats |

**Edge types:**

| Relation | Source → Target | Description |
|----------|-----------------|-------------|
| `inhabits` | species → habitat | Species-habitat association |
| `preys_on` | species → species | Predator-prey relationship |
| `competes_with` | species → species | Competition for resources |
| `located_in` | habitat → region | Geographic containment |
| `monitors` | sensor → habitat | Monitoring coverage |
| `threatens` | threat → species | Threat-species impact |

### Building a Graph

```python
import torch
from swachhzero.models.graphs.ecosystem import EcosystemGraphBuilder

builder = EcosystemGraphBuilder()

# Add nodes with features
builder.add_species(
    node_id="species_001",
    features={
        "taxonomy_embedding": torch.randn(64),
        "population": 15000,
        "conservation_status": "vulnerable",
        "body_mass_kg": 45.0,
    },
)

builder.add_habitat(
    node_id="habitat_001",
    features={
        "area_km2": 1200.0,
        "type": "tropical_forest",
        "condition_index": 0.72,
        "fragmentation": 0.35,
    },
)

# Add edges
builder.add_edge("species_001", "habitat_001", relation="inhabits")
builder.add_edge("species_001", "species_002", relation="preys_on")

# Build PyG heterogeneous graph
graph = builder.build()
```

---

## Species Risk Prediction

The GNN predicts IUCN-style risk categories for species based on network topology and environmental features.

**Risk categories:** Least Concern, Near Threatened, Vulnerable, Endangered, Critically Endangered

```python
from swachhzero.models.graphs.ecosystem import SpeciesRiskPredictor

predictor = SpeciesRiskPredictor(
    hidden_dim=256,
    num_heads=8,
    num_layers=4,
    num_risk_classes=5,
    dropout=0.1,
)

# Forward pass on heterogeneous graph
risk_logits = predictor(graph)  # (num_species, 5)
```

### Model Architecture

1. **Node embedding** — type-specific linear projections
2. **Message passing** — HeteroGAT layers with attention across edge types
3. **Aggregation** — GraphSAGE-style neighbourhood sampling for scalability
4. **Prediction** — MLP classification head per species node

---

## Biodiversity Index Estimation

Predicts continuous biodiversity metrics for geographic regions:

| Metric | Range | Description |
|--------|-------|-------------|
| Shannon Index | 0–5 | Species diversity |
| Simpson Index | 0–1 | Dominance measure |
| Species Richness | 0–∞ | Total species count |
| Functional Diversity | 0–1 | Trait-based diversity |

```python
from swachhzero.models.graphs.ecosystem import BiodiversityEstimator

estimator = BiodiversityEstimator(
    hidden_dim=256,
    num_layers=3,
    output_metrics=4,  # Shannon, Simpson, richness, functional
)

# Predict biodiversity metrics per region node
metrics = estimator(graph)  # (num_regions, 4)
```

---

## Knowledge Graph Embeddings

The [`knowledge.py`](../../src/swachhzero/models/graphs/knowledge.py) module implements knowledge graph embedding methods for environmental reasoning.

### Supported Methods

| Method | Description | Best For |
|--------|-------------|----------|
| **TransE** | Translation-based: h + r ≈ t | Simple relationships |
| **RotatE** | Rotation in complex space | Hierarchical patterns |
| **DistMult** | Bilinear diagonal model | Symmetric relations |
| **ComplEx** | Complex-valued embeddings | Asymmetric & symmetric |

### Usage

```python
from swachhzero.models.graphs.knowledge import KnowledgeGraphEmbedder

embedder = KnowledgeGraphEmbedder(
    method="rotate",
    num_entities=50000,
    num_relations=25,
    embedding_dim=256,
    gamma=12.0,  # margin parameter
)

# Training on triples (head, relation, tail)
triples = torch.tensor([
    [0, 1, 42],    # species_0 --inhabits--> habitat_42
    [42, 5, 100],  # habitat_42 --located_in--> region_100
])
loss = embedder.training_step(triples)

# Link prediction
scores = embedder.predict(head=0, relation=1)  # scores for all tails
```

### Knowledge Graph Schema

The environmental KG captures:

- **Taxonomic hierarchies** — Kingdom → Phylum → Class → Order → Family → Genus → Species
- **Ecological relationships** — predation, symbiosis, competition, pollination
- **Geographic containment** — continent → country → region → habitat → site
- **Causal chains** — deforestation → habitat loss → species decline
- **Policy linkages** — regulation → protected area → conservation outcome

---

## Graph Data Preparation

### From Geospatial Data

```python
from swachhzero.models.graphs.ecosystem import graph_from_geodataframe

# Convert GeoDataFrame to graph
graph = graph_from_geodataframe(
    gdf=species_observations,
    spatial_threshold_km=50.0,  # connect nodes within 50 km
    node_features=["population", "elevation", "landcover"],
    edge_weight="distance",
)
```

### From Sensor Networks

```python
# Build graph from IoT sensor network topology
graph = graph_from_sensors(
    sensors=sensor_metadata,
    connectivity="knn",      # k-nearest neighbours
    k=5,
    features=["pm25", "temperature", "humidity"],
)
```

---

## GNN Layers

The [`layers.py`](../../src/swachhzero/models/graphs/layers.py) module provides reusable graph convolution layers:

| Layer | Description |
|-------|-------------|
| `HeteroGATConv` | Heterogeneous Graph Attention with multi-head attention per edge type |
| `GraphSAGEConv` | Inductive neighbourhood aggregation (mean, LSTM, pool) |
| `GINConv` | Graph Isomorphism Network for expressive message passing |
| `EdgeConv` | Dynamic edge convolution for point clouds |

---

## Training Example

```python
import torch
from swachhzero.models.graphs.ecosystem import SpeciesRiskPredictor

model = SpeciesRiskPredictor(hidden_dim=256, num_layers=4)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(100):
    model.train()
    optimizer.zero_grad()

    logits = model(train_graph)
    loss = criterion(logits[train_mask], labels[train_mask])
    loss.backward()
    optimizer.step()

    # Evaluate
    model.eval()
    with torch.no_grad():
        val_logits = model(val_graph)
        val_acc = (val_logits[val_mask].argmax(1) == labels[val_mask]).float().mean()
        print(f"Epoch {epoch}: loss={loss:.4f}, val_acc={val_acc:.3f}")
```

---

## Related Documentation

- [Earth Foundation Model](foundation.md) — multi-modal feature extraction
- [Data Ingestion](../data/ingestion.md) — biodiversity data sources
- [Reinforcement Learning](rl.md) — policy optimisation for conservation
