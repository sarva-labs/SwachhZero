"""Core utilities, configuration, and shared infrastructure.

Provides the foundational building blocks used across all SwachhZero modules:
    - Configuration management (Pydantic Settings)
    - Structured logging (structlog)
    - Custom exception hierarchy
    - Shared type definitions and data models
    - Global constants
"""

from __future__ import annotations

from swachhzero.core.config import Settings, get_settings
from swachhzero.core.exceptions import SwachhZeroError
from swachhzero.core.logging import get_logger, setup_logging

__all__ = [
    "Settings",
    "SwachhZeroError",
    "get_logger",
    "get_settings",
    "setup_logging",
]
