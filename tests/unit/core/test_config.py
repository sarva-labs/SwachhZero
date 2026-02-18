"""Tests for configuration management."""

from __future__ import annotations

import pytest

from swachhzero.core.config import DatabaseSettings, Environment, Settings, get_settings


class TestSettings:
    def test_default_settings(self) -> None:
        settings = Settings()
        assert settings.app_name == "SwachhZero"
        assert settings.environment == Environment.DEVELOPMENT
        assert settings.debug is False

    def test_environment_enum(self) -> None:
        assert Environment.DEVELOPMENT.value == "development"
        assert Environment.PRODUCTION.value == "production"

    def test_log_level_validation(self) -> None:
        settings = Settings(log_level="debug")
        assert settings.log_level == "DEBUG"
        with pytest.raises(ValueError, match="Invalid log level"):
            Settings(log_level="invalid")

    def test_database_defaults(self) -> None:
        db = DatabaseSettings()
        assert db.pool_size == 20

    def test_settings_cached(self) -> None:
        get_settings.cache_clear()
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2
