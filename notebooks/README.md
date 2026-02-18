# Notebooks Directory

This directory contains Jupyter notebooks for exploration, analysis, and visualization.

## Conventions

### Naming

Use a structured naming convention:

```
[number]-[author_initials]-[short_description].ipynb
```

Examples:
- `01-ak-satellite-data-exploration.ipynb`
- `02-np-air-quality-eda.ipynb`
- `03-ak-foundation-model-evaluation.ipynb`

### Structure

```
notebooks/
├── exploration/      # Data exploration and EDA
├── analysis/         # In-depth analysis and experiments
├── visualization/    # Visualization and reporting
├── tutorials/        # Onboarding tutorials and examples
└── scratch/          # Temporary/work-in-progress (gitignored)
```

### Guidelines

- **Clear outputs**: Clear all cell outputs before committing (use pre-commit hook)
- **Imports at top**: Keep all imports in the first cell
- **Markdown headers**: Use markdown cells to explain each section
- **Reproducibility**: Pin random seeds and document data sources
- **No secrets**: Never hardcode API keys or credentials in notebooks
- **Parameterize**: Use environment variables or config files for parameters
- **Convert to modules**: Promote validated notebook code to `src/swachhzero/`

### Tools

- Use `jupytext` for notebook version control (`.py` paired files)
- Use `nbstripout` pre-commit hook to strip outputs
- Consider `papermill` for parameterized notebook execution
