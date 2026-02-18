# Earth Foundation Model

The Earth Foundation Model is SwachhZero's core multi-modal transformer that fuses satellite imagery, climate data, sensor readings, acoustic monitoring, and socioeconomic indicators into unified planetary representations.

**Source:** [`src/swachhzero/models/foundation/`](../../src/swachhzero/models/foundation/)

---

## Architecture Overview

The model operates in three stages — **Encode → Fuse → Predict** — and gracefully handles missing modalities at inference time.

```mermaid
graph TB
    subgraph Encoders
        S[Satellite Encoder<br/>ViT-based] --> E1[Tokens]
        C[Climate Encoder<br/>3D CNN + Transformer] --> E2[Tokens]
        T[Time-Series Encoder<br/>Temporal Transformer] --> E3[Tokens]
        A[Acoustic Encoder<br/>Spectrogram ViT] --> E4[Tokens]
        Tab[Tabular Encoder<br/>MLP + Embedding] --> E5[Tokens]
    end

    E1 & E2 & E3 & E4 & E5 --> MD[Modality Dropout]
    MD --> PF[Perceiver IO Fusion<br/>256 latent vectors]
    PF --> TH{Task Head}
    TH --> CLS[Classification]
    TH --> REG[Regression]
    TH --> SEG[Segmentation]
    TH --> EMB[Embedding]
```

---

## Modality Encoders

Each encoder independently tokenises its input modality and projects to the shared [`embed_dim`](../../src/swachhzero/models/foundation/earth_model.py:69) (default: 768).

### Satellite Encoder

Vision Transformer (ViT) for multi-spectral imagery.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `in_channels` | 12 | Spectral bands (Sentinel-2: 12 bands) |
| `patch_size` | 16 | Spatial patch size |
| `image_size` | 224 | Input spatial resolution |
| `depth` | 4 | Transformer layers |

**Input shape:** `(B, C, H, W)` or `(B, T, C, H, W)` for temporal stacks  
**Output shape:** `(B, num_patches, embed_dim)`

### Climate Encoder

3D CNN followed by transformer layers for spatio-temporal climate volumes.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `climate_variables` | 6 | Number of variables (temperature, pressure, humidity, etc.) |
| `climate_time_steps` | 12 | Temporal depth |
| `climate_grid_h` | 32 | Latitude grid size |
| `climate_grid_w` | 64 | Longitude grid size |

**Input shape:** `(B, V, T, H, W)`

### Time-Series Encoder

Temporal transformer for sensor readings, IoT streams, and monitoring data.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ts_input_dim` | 16 | Channels per time step |
| `max_seq_len` | 512 | Maximum sequence length |

**Input shape:** `(B, T, D)`

### Acoustic Encoder

Spectrogram-based ViT for environmental audio (bioacoustics, noise monitoring).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `freq_bins` | 128 | Frequency bins |
| `time_frames` | 256 | Time frames |

**Input shape:** `(B, 1, F, T)`

### Tabular Encoder

MLP-based encoder for structured socioeconomic and categorical data.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_continuous` | 32 | Continuous feature count |
| `categorical_sizes` | `[]` | Vocabulary sizes for categorical features |

**Input shape:** `(B, num_continuous)` or dict with `continuous` and `categorical` keys

---

## Cross-Modal Fusion

Token embeddings from all active encoders are combined using **Perceiver IO**-style fusion — a set of learned latent vectors cross-attend to all modality tokens.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_latents` | 256 | Learnable latent query vectors |
| `depth` | 12 | Cross-attention + self-attention layers |
| `num_heads` | 12 | Attention heads |
| `mlp_ratio` | 4.0 | Feed-forward expansion ratio |

**Modality Dropout:** During training, entire modalities are randomly dropped at rate `modality_drop_rate=0.1`, forcing the model to learn robust cross-modal representations.

**Gated Fusion:** An auxiliary gated mechanism provides quick pooled output for lightweight downstream tasks.

---

## Task Heads

| Head | Output Shape | Use Case |
|------|-------------|----------|
| `classify` | `(B, num_classes)` | Land-use classification, event detection |
| `regress` | `(B, num_targets)` | Temperature, AQI, carbon flux prediction |
| `segment` | `(B, num_classes, H, W)` | Deforestation mapping, land cover |
| `embed` | `(B, proj_dim)` | Retrieval, contrastive learning, similarity |

---

## Pre-training Strategies

The foundation model supports three self-supervised pre-training objectives:

### Masked Autoencoding (MAE)

Randomly mask 75% of input patches and reconstruct them. Effective for learning spatial features from satellite imagery without labels.

### Contrastive Learning

Align representations across modalities — satellite and climate data from the same location/time should produce similar embeddings (inspired by ImageBind).

### Multitask Pre-training

Simultaneously optimise multiple prediction heads on heterogeneous datasets, sharing the encoder and fusion backbone.

---

## Fine-Tuning

```python
from swachhzero.models.foundation.earth_model import (
    EarthFoundationModel,
    EarthModelConfig,
)

# Load pre-trained model
config = EarthModelConfig(
    modalities=["satellite", "climate", "timeseries"],
    num_classes=5,
    embed_dim=768,
)
model = EarthFoundationModel(config)
# model.load_state_dict(torch.load("checkpoints/pretrained.pt"))

# Freeze encoders, train only fusion + task head
model.freeze_encoders()

# Forward pass
outputs = model(
    inputs={
        "satellite": satellite_tensor,   # (B, 12, 224, 224)
        "climate": climate_tensor,       # (B, 6, 12, 32, 64)
    },
    task="classify",
)
```

To unfreeze for full fine-tuning:

```python
model.unfreeze_encoders()
```

---

## Model Configuration

Full configuration via [`EarthModelConfig`](../../src/swachhzero/models/foundation/earth_model.py:60):

```python
config = EarthModelConfig(
    embed_dim=768,
    num_heads=12,
    depth=12,
    mlp_ratio=4.0,
    dropout=0.1,
    num_latents=256,
    modalities=["satellite", "climate", "timeseries", "acoustic", "tabular"],
    patch_size=16,
    image_size=224,
    in_channels=12,
    num_classes=10,
    regression_targets=1,
    modality_drop_rate=0.1,
    encoder_depth=4,
)
```

---

## Training Infrastructure

| Scale | GPU | Batch Size | Time (pre-train) |
|-------|-----|-----------|-------------------|
| Development | 1× A100 40GB | 32 | ~24 hours |
| Standard | 4× A100 80GB | 128 | ~6 hours |
| Full scale | 8× H100 | 256 | ~3 hours |

Mixed precision (`SZ_ML_MIXED_PRECISION=true`) reduces memory usage by ~40%.

---

## Benchmark Results

| Task | Dataset | Metric | Score |
|------|---------|--------|-------|
| Land Use Classification | EuroSAT | Accuracy | 0.92 |
| Air Quality Prediction | OpenAQ | R² | 0.94 |
| Deforestation Detection | Hansen GFC | F1 | 0.89 |
| Carbon Flux Estimation | FLUXNET | MAE | 1.2 gC/m²/day |

> Results on development checkpoint. Full benchmark suite in progress.

---

## References

- **Prithvi** (IBM/NASA) — Geospatial foundation model for Earth observation
- **ClimaX** (Microsoft) — Weather and climate foundation model
- **ImageBind** (Meta) — Multi-modal embedding alignment across six modalities
- **Perceiver IO** (DeepMind) — General-purpose architecture for arbitrary inputs/outputs

---

## Related Documentation

- [Physics-Informed Models](physics.md) — PDE-constrained neural networks
- [Graph Neural Networks](graphs.md) — ecosystem and knowledge graphs
- [Architecture Overview](../architecture/SYSTEM_ARCHITECTURE.md) — system design
