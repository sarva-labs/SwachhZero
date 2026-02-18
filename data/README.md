# Data Directory

This directory contains local data for development and testing. **Do not commit large datasets to the repository.**

## Structure

```
data/
├── raw/            # Original, immutable data (Bronze tier)
│   ├── satellite/  # Satellite imagery downloads
│   ├── sensors/    # IoT sensor data exports
│   ├── ocean/      # Ocean monitoring datasets
│   ├── atmosphere/ # Atmospheric/air quality data
│   ├── acoustic/   # Biodiversity audio recordings
│   └── socioeconomic/ # Census and economic datasets
├── processed/      # Cleaned and transformed data (Silver tier)
│   ├── features/   # Engineered features for ML
│   └── validated/  # Quality-validated datasets
├── interim/        # Intermediate processing artifacts
└── curated/        # Analysis-ready datasets (Gold tier)
```

## Guidelines

- **Raw data is immutable** — never modify files in `raw/`
- Use the data catalog (`swachhzero data catalog`) to track datasets
- Large files should be stored in the object store (MinIO/S3), not here
- Add dataset-specific README files in each subdirectory
- All data processing should be reproducible via pipeline configurations

## Data Sources

See `configs/default.yaml` for configured data source endpoints and the
[System Architecture](../docs/architecture/SYSTEM_ARCHITECTURE.md) for the
complete data flow diagram.
