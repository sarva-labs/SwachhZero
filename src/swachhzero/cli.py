"""SwachhZero Command-Line Interface.

Provides commands for managing data pipelines, training models,
running the API server, and system administration.
"""

from __future__ import annotations

import click
from rich.console import Console

from swachhzero import __version__

console = Console()


@click.group()
@click.version_option(version=__version__, prog_name="SwachhZero")
def main() -> None:
    """SwachhZero — AI Platform for Planetary Well-Being."""


@main.group()
def data() -> None:
    """Data pipeline management commands."""


@data.command()
@click.option("--source", type=str, required=True, help="Data source name")
@click.option("--start-date", type=str, help="Start date (YYYY-MM-DD)")
@click.option("--end-date", type=str, help="End date (YYYY-MM-DD)")
@click.option("--bbox", type=str, help="Bounding box (min_lon,min_lat,max_lon,max_lat)")
def ingest(source: str, start_date: str | None, end_date: str | None, bbox: str | None) -> None:
    """Ingest data from an external source."""
    console.print(f"[bold green]Starting ingestion from:[/] {source}")
    console.print(f"  Date range: {start_date} → {end_date}")
    console.print(f"  Bounding box: {bbox}")
    console.print("[yellow]Ingestion pipeline — implementation in Phase 3.[/]")


@data.command()
@click.option("--tier", type=click.Choice(["bronze", "silver", "gold"]), default="bronze")
def validate(tier: str) -> None:
    """Validate data quality for a given tier."""
    console.print(f"[bold green]Validating {tier} tier data...[/]")
    console.print("[yellow]Validation — implementation in Phase 3.[/]")


@main.group()
def model() -> None:
    """Model training and management commands."""


@model.command()
@click.option("--name", type=str, required=True, help="Model name")
@click.option("--config", type=click.Path(exists=True), help="Training config YAML")
@click.option("--gpus", type=int, default=1, help="Number of GPUs")
def train(name: str, config: str | None, gpus: int) -> None:
    """Train a model."""
    console.print(f"[bold green]Training model:[/] {name}")
    console.print(f"  Config: {config}")
    console.print(f"  GPUs: {gpus}")
    console.print("[yellow]Training pipeline — implementation in Phase 4.[/]")


@model.command()
@click.option("--name", type=str, required=True, help="Model name")
@click.option("--version", "model_version", type=str, help="Model version")
def evaluate(name: str, model_version: str | None) -> None:
    """Evaluate a trained model."""
    console.print(f"[bold green]Evaluating model:[/] {name} v{model_version}")
    console.print("[yellow]Evaluation — implementation in Phase 4.[/]")


@main.group()
def serve() -> None:
    """API server commands."""


@serve.command()
@click.option("--host", type=str, default="0.0.0.0", help="Server host")
@click.option("--port", type=int, default=8000, help="Server port")
@click.option("--workers", type=int, default=4, help="Number of workers")
@click.option("--reload", is_flag=True, help="Enable auto-reload")
def api(host: str, port: int, workers: int, reload: bool) -> None:
    """Start the API server."""
    import uvicorn
    console.print(f"[bold green]Starting SwachhZero API server[/] on {host}:{port}")
    uvicorn.run(
        "swachhzero.api.app:create_app",
        host=host,
        port=port,
        workers=workers,
        reload=reload,
        factory=True,
    )


@main.command()
def info() -> None:
    """Display system information."""
    from swachhzero.core.config import get_settings
    settings = get_settings()
    console.print(f"[bold]{settings.app_name}[/] v{settings.version}")
    console.print(f"  Environment: {settings.environment.value}")
    console.print(f"  Debug: {settings.debug}")
    console.print(f"  Log Level: {settings.log_level}")


if __name__ == "__main__":
    main()
