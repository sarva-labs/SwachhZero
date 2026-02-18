"""Custom exception hierarchy for SwachhZero.

Provides a structured exception tree for consistent error handling
across all system components.
"""

from __future__ import annotations

from typing import Any


class SwachhZeroError(Exception):
    """Base exception for all SwachhZero errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        self.message = message
        self.details = details or {}
        super().__init__(self.message)


# --- Data Errors ---
class DataError(SwachhZeroError):
    """Base class for data-related errors."""

class DataIngestionError(DataError):
    """Error during data ingestion from external sources."""

class DataValidationError(DataError):
    """Error when data fails quality validation checks."""

class DataStorageError(DataError):
    """Error during data persistence operations."""

class DataNotFoundError(DataError):
    """Requested data resource was not found."""


# --- Model Errors ---
class ModelError(SwachhZeroError):
    """Base class for ML model errors."""

class ModelTrainingError(ModelError):
    """Error during model training."""

class ModelInferenceError(ModelError):
    """Error during model inference/prediction."""

class ModelNotFoundError(ModelError):
    """Requested model was not found in registry."""

class ModelValidationError(ModelError):
    """Model output failed validation checks."""


# --- API Errors ---
class APIError(SwachhZeroError):
    """Base class for API-related errors."""

class AuthenticationError(APIError):
    """Authentication failure."""

class AuthorizationError(APIError):
    """Authorization/permission failure."""

class RateLimitError(APIError):
    """Rate limit exceeded."""


# --- Infrastructure Errors ---
class InfrastructureError(SwachhZeroError):
    """Base class for infrastructure errors."""

class ServiceConnectionError(InfrastructureError):
    """Failed to connect to external service."""

class ServiceTimeoutError(InfrastructureError):
    """Operation timed out."""

class ConfigurationError(InfrastructureError):
    """Invalid or missing configuration."""
