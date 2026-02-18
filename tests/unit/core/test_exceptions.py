"""Tests for custom exception hierarchy."""

from __future__ import annotations

from swachhzero.core.exceptions import (
    DataIngestionError,
    ModelTrainingError,
    SwachhZeroError,
)


class TestExceptions:
    def test_base_error(self) -> None:
        err = SwachhZeroError("test error", details={"key": "value"})
        assert err.message == "test error"
        assert err.details == {"key": "value"}
        assert str(err) == "test error"

    def test_data_error_hierarchy(self) -> None:
        err = DataIngestionError("ingestion failed")
        assert isinstance(err, SwachhZeroError)

    def test_model_error_hierarchy(self) -> None:
        err = ModelTrainingError("training failed")
        assert isinstance(err, SwachhZeroError)
