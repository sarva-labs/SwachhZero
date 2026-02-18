# Federated Learning

SwachhZero's federated learning framework enables collaborative model training across institutions while preserving data privacy — critical for sensitive environmental, health, and government datasets.

**Source:** [`src/swachhzero/models/federated/`](../../src/swachhzero/models/federated/)

---

## Architecture Overview

```mermaid
graph TB
    subgraph Server
        S[Federated Server<br/>Aggregation Strategy] --> GM[Global Model]
        GM --> D[Model Distribution]
    end

    subgraph Clients
        C1[Client A<br/>Government Agency] --> L1[Local Training]
        C2[Client B<br/>Research Institute] --> L2[Local Training]
        C3[Client C<br/>NGO Field Data] --> L3[Local Training]
    end

    D -->|global weights| C1 & C2 & C3
    L1 & L2 & L3 -->|model updates| S

    subgraph Privacy
        DP[Differential Privacy<br/>Noise Injection]
        SA[Secure Aggregation<br/>Encrypted Updates]
    end

    L1 & L2 & L3 --> DP --> S
    L1 & L2 & L3 --> SA --> S
```

---

## Server

The [`FederatedServer`](../../src/swachhzero/models/federated/server.py) orchestrates multi-round training:

```python
from swachhzero.models.federated.server import FederatedServer

server = FederatedServer(
    model_fn=create_earth_model,      # factory for the global model
    strategy="fedavg",                 # aggregation strategy
    num_rounds=50,                     # communication rounds
    min_clients=3,                     # minimum clients per round
    fraction_fit=0.8,                  # fraction of clients selected per round
    checkpoint_dir="models/federated",
)

# Start training
server.run(client_pool=registered_clients)
```

### Server Lifecycle

1. **Initialise** global model
2. **Select** clients for the current round (random sampling or criteria-based)
3. **Distribute** global model weights to selected clients
4. **Collect** updated model weights (or gradients) from clients
5. **Aggregate** updates using the chosen strategy
6. **Evaluate** global model on held-out validation set
7. **Repeat** until convergence or round limit

---

## Client

The [`FederatedClient`](../../src/swachhzero/models/federated/client.py) performs local training on private data:

```python
from swachhzero.models.federated.client import FederatedClient

client = FederatedClient(
    client_id="gov-agency-in",
    data_loader=local_train_loader,
    local_epochs=5,
    learning_rate=1e-3,
    device="cuda",
    privacy_config={
        "mechanism": "gaussian",
        "epsilon": 1.0,
        "delta": 1e-5,
        "max_grad_norm": 1.0,
    },
)

# Receive global weights and train locally
updated_weights = client.fit(global_weights)
```

### Local Training Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `local_epochs` | 5 | Training epochs per round |
| `learning_rate` | 1e-3 | Local SGD learning rate |
| `batch_size` | 32 | Local mini-batch size |
| `device` | `auto` | Compute device |
| `max_grad_norm` | 1.0 | Gradient clipping norm |

---

## Privacy Mechanisms

The [`privacy.py`](../../src/swachhzero/models/federated/privacy.py) module implements formal privacy guarantees.

### Differential Privacy

Each client adds calibrated noise to model updates before sharing with the server:

```python
from swachhzero.models.federated.privacy import DifferentialPrivacyManager

dp = DifferentialPrivacyManager(
    mechanism="gaussian",   # gaussian or laplace
    epsilon=1.0,            # privacy budget (lower = more private)
    delta=1e-5,             # failure probability
    max_grad_norm=1.0,      # per-sample gradient clipping
    noise_multiplier=None,  # auto-computed from ε, δ
)

# Apply DP to model updates
private_updates = dp.privatise(model_updates)
```

| Mechanism | Noise Distribution | Best For |
|-----------|--------------------|----------|
| Gaussian | N(0, σ²) | Continuous model weights |
| Laplace | Lap(0, b) | Sparse gradients |

### Secure Aggregation

Cryptographic protocols ensure the server only sees the aggregate, never individual client updates:

```python
from swachhzero.models.federated.privacy import SecureAggregator

secure_agg = SecureAggregator(
    protocol="masking",     # masking or homomorphic
    threshold=3,            # minimum clients for reconstruction
)

# Clients encrypt their updates
encrypted = secure_agg.encrypt(client_updates)

# Server aggregates without seeing individual updates
aggregate = secure_agg.aggregate(encrypted_updates)
```

---

## Aggregation Strategies

Implemented in [`strategies.py`](../../src/swachhzero/models/federated/strategies.py):

| Strategy | Description | When to Use |
|----------|-------------|-------------|
| **FedAvg** | Weighted average of client models | Homogeneous data distributions |
| **FedProx** | FedAvg + proximal regularisation term | Heterogeneous (non-IID) data |
| **FedAdam** | Server-side adaptive optimisation (Adam) | Fast convergence |
| **Robust** | Trimmed mean / median aggregation | Byzantine-resilient settings |

### FedAvg

```python
server = FederatedServer(
    strategy="fedavg",
    # Weights proportional to dataset size
    weight_by="num_samples",
)
```

### FedProx

Adds a proximal term ‖w − w_global‖² to each client's local objective:

```python
server = FederatedServer(
    strategy="fedprox",
    proximal_mu=0.01,  # regularisation strength
)
```

### FedAdam

Server-side adaptive optimisation for smoother convergence:

```python
server = FederatedServer(
    strategy="fedadam",
    server_lr=1e-2,
    beta1=0.9,
    beta2=0.99,
    tau=1e-3,  # adaptivity dampening
)
```

### Robust Aggregation

Defends against corrupted or malicious client updates:

```python
server = FederatedServer(
    strategy="robust",
    robust_method="trimmed_mean",
    trim_fraction=0.1,  # discard top/bottom 10% of updates
)
```

---

## Setting Up a Federated Training Run

### 1. Define the Model Factory

```python
def create_model():
    from swachhzero.models.foundation.earth_model import (
        EarthFoundationModel, EarthModelConfig,
    )
    config = EarthModelConfig(
        modalities=["satellite", "tabular"],
        embed_dim=384,
        num_classes=5,
    )
    return EarthFoundationModel(config)
```

### 2. Register Clients

```python
clients = [
    FederatedClient(
        client_id="india-env-ministry",
        data_loader=india_loader,
        local_epochs=5,
        privacy_config={"epsilon": 2.0, "delta": 1e-5},
    ),
    FederatedClient(
        client_id="brazil-inpe",
        data_loader=brazil_loader,
        local_epochs=3,
    ),
    FederatedClient(
        client_id="eu-copernicus",
        data_loader=eu_loader,
        local_epochs=5,
    ),
]
```

### 3. Configure and Run Server

```python
server = FederatedServer(
    model_fn=create_model,
    strategy="fedadam",
    num_rounds=50,
    min_clients=2,
    fraction_fit=1.0,
)

history = server.run(client_pool=clients)

# Access training metrics
for round_metrics in history:
    print(f"Round {round_metrics['round']}: "
          f"loss={round_metrics['global_loss']:.4f}, "
          f"accuracy={round_metrics['global_accuracy']:.3f}")
```

---

## Privacy Budget Tracking

The framework automatically tracks cumulative privacy expenditure using Rényi Differential Privacy (RDP) accounting:

```python
from swachhzero.models.federated.privacy import PrivacyAccountant

accountant = PrivacyAccountant(
    total_epsilon=10.0,    # total budget
    delta=1e-5,
)

# After each round
accountant.step(noise_multiplier=1.1, sample_rate=0.01)
current_epsilon = accountant.get_epsilon()
remaining = accountant.remaining_budget()

if remaining <= 0:
    print("Privacy budget exhausted — stopping training")
```

---

## Cross-Institutional Collaboration Guide

### Data Requirements

Each participating institution needs:

1. **Local dataset** in a compatible format (PyTorch DataLoader)
2. **Network connectivity** to the federated server (HTTPS or gRPC)
3. **Compute resources** for local training (GPU recommended)

### Communication Protocol

```
Client                          Server
  |                               |
  |<---- global_weights ---------|  (Round start)
  |                               |
  |  [local training]             |
  |  [apply DP noise]            |
  |                               |
  |---- encrypted_updates ------>|  (Round end)
  |                               |
  |                    [aggregate] |
  |                    [evaluate]  |
```

### Governance

| Concern | Solution |
|---------|----------|
| Data never leaves the institution | Federated learning by design |
| Individual updates are private | Differential privacy + secure aggregation |
| Model fairness across regions | Weighted aggregation by representation |
| Audit trail | Round-level logging with privacy accounting |
| Institutional approval | Standard data-sharing agreements (no raw data shared) |

---

## Related Documentation

- [Earth Foundation Model](foundation.md) — model architecture for federated training
- [Configuration](../getting-started/configuration.md) — ML and security settings
- [Kubernetes Deployment](../deployment/kubernetes.md) — distributed training infrastructure
