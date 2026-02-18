# Models Directory

This directory contains model artifacts for local development. **Do not commit large model files to the repository.**

## Structure

```
models/
├── checkpoints/        # Training checkpoints
│   ├── foundation/     # Earth Foundation Model checkpoints
│   ├── physics/        # Physics-informed NN checkpoints
│   ├── graphs/         # GNN model checkpoints
│   ├── rl/             # RL policy checkpoints
│   └── federated/      # Federated learning aggregated models
├── artifacts/          # Exported model artifacts for serving
│   ├── onnx/           # ONNX-exported models
│   └── torchscript/    # TorchScript-exported models
├── cache/              # Cached pre-trained model weights
│   └── huggingface/    # HuggingFace model cache
└── configs/            # Model configuration files
    └── training/       # Training hyperparameter configs
```

## Guidelines

- Use the model registry (`swachhzero model list`) to track model versions
- Large model files should be stored in the model store (MinIO/S3)
- Keep training configs in YAML format for reproducibility
- Tag all model artifacts with version, dataset, and training metadata
- Use DVC or similar for versioning large binary files if needed

## Model Registry

Production models are managed via the model registry. See
`src/swachhzero/models/registry.py` for the registry interface.
