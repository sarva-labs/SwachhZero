# Scripts Directory

This directory contains utility scripts for development, deployment, and maintenance operations.

## Structure

```
scripts/
├── setup/            # Environment and infrastructure setup
│   ├── init-db.sh    # Initialize database schemas
│   ├── seed-data.sh  # Seed development data
│   └── setup-k8s.sh  # Kubernetes cluster setup
├── data/             # Data management utilities
│   ├── download-samples.py  # Download sample datasets
│   └── validate-data.py     # Bulk data validation
├── deploy/           # Deployment scripts
│   ├── deploy.sh     # Production deployment
│   └── rollback.sh   # Deployment rollback
├── monitoring/       # Monitoring and maintenance
│   ├── healthcheck.py  # System health verification
│   └── cleanup.py      # Storage cleanup utility
└── benchmarks/       # Performance benchmarking
    ├── benchmark-inference.py  # Model inference benchmarks
    └── benchmark-pipeline.py   # Data pipeline benchmarks
```

## Guidelines

- **Shell scripts**: Use `#!/usr/bin/env bash` with `set -euo pipefail`
- **Python scripts**: Include `if __name__ == "__main__":` guard
- **Documentation**: Add usage comments at the top of each script
- **Idempotent**: Scripts should be safe to run multiple times
- **Environment**: Use environment variables for configuration, not hardcoded values
- **Logging**: Include appropriate logging for debugging
- **Exit codes**: Use meaningful exit codes (0 for success, non-zero for errors)

## Running Scripts

Most scripts can be run directly:

```bash
# Python scripts
python scripts/data/download-samples.py --region india --year 2025

# Shell scripts
bash scripts/setup/init-db.sh
```

For recurring tasks, prefer using the CLI (`swachhzero`) or Makefile targets.
