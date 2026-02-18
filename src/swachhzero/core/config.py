"""Application configuration management using Pydantic Settings.

Supports hierarchical configuration from environment variables, .env files,
and YAML configuration files with validation and type safety.
"""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, PostgresDsn, RedisDsn, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(str, Enum):
    """Deployment environment."""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    TESTING = "testing"


class DatabaseSettings(BaseSettings):
    """Database connection settings."""

    model_config = SettingsConfigDict(env_prefix="SZ_DB_")

    postgres_dsn: PostgresDsn = Field(
        default="postgresql+asyncpg://swachhzero:swachhzero@localhost:5432/swachhzero",
        description="PostgreSQL connection string",
    )
    timescale_dsn: PostgresDsn = Field(
        default="postgresql+asyncpg://swachhzero:swachhzero@localhost:5433/timeseries",
        description="TimescaleDB connection string",
    )
    redis_dsn: RedisDsn = Field(
        default="redis://localhost:6379/0",
        description="Redis connection string",
    )
    neo4j_uri: str = Field(default="bolt://localhost:7687", description="Neo4j connection URI")
    neo4j_user: str = Field(default="neo4j", description="Neo4j username")
    neo4j_password: str = Field(default="swachhzero", description="Neo4j password")
    pool_size: int = Field(default=20, ge=5, le=100, description="Connection pool size")
    pool_overflow: int = Field(default=10, ge=0, le=50, description="Max pool overflow")


class StorageSettings(BaseSettings):
    """Object storage settings."""

    model_config = SettingsConfigDict(env_prefix="SZ_STORAGE_")

    endpoint: str = Field(default="http://localhost:9000", description="S3/MinIO endpoint")
    access_key: str = Field(default="minioadmin", description="Access key")
    secret_key: str = Field(default="minioadmin", description="Secret key")
    bucket_raw: str = Field(default="swachhzero-raw", description="Raw data bucket")
    bucket_processed: str = Field(
        default="swachhzero-processed", description="Processed data bucket"
    )
    bucket_models: str = Field(default="swachhzero-models", description="Model artifacts bucket")
    use_ssl: bool = Field(default=False, description="Use SSL for storage connections")


class KafkaSettings(BaseSettings):
    """Kafka streaming settings."""

    model_config = SettingsConfigDict(env_prefix="SZ_KAFKA_")

    bootstrap_servers: str = Field(
        default="localhost:9092", description="Kafka bootstrap servers"
    )
    schema_registry_url: str = Field(
        default="http://localhost:8081", description="Schema registry URL"
    )
    consumer_group: str = Field(
        default="swachhzero-default", description="Default consumer group"
    )
    auto_offset_reset: str = Field(default="earliest", description="Auto offset reset policy")


class MLSettings(BaseSettings):
    """Machine learning configuration."""

    model_config = SettingsConfigDict(env_prefix="SZ_ML_")

    device: str = Field(default="auto", description="Compute device (auto, cpu, cuda, tpu)")
    mixed_precision: bool = Field(default=True, description="Enable mixed precision training")
    default_batch_size: int = Field(default=32, ge=1, description="Default batch size")
    num_workers: int = Field(default=4, ge=0, description="DataLoader workers")
    model_cache_dir: Path = Field(
        default=Path("models/cache"), description="Model cache directory"
    )
    checkpoint_dir: Path = Field(
        default=Path("models/checkpoints"), description="Checkpoint directory"
    )
    mlflow_tracking_uri: str = Field(
        default="http://localhost:5000", description="MLflow tracking URI"
    )
    wandb_project: str = Field(default="swachhzero", description="Weights & Biases project")


class APISettings(BaseSettings):
    """API server settings."""

    model_config = SettingsConfigDict(env_prefix="SZ_API_")

    host: str = Field(default="0.0.0.0", description="API server host")
    port: int = Field(default=8000, ge=1, le=65535, description="API server port")
    workers: int = Field(default=4, ge=1, description="Number of API workers")
    cors_origins: list[str] = Field(
        default=["http://localhost:3000"],
        description="Allowed CORS origins",
    )
    rate_limit_per_minute: int = Field(default=60, ge=1, description="Rate limit per minute")
    api_key_header: str = Field(default="X-API-Key", description="API key header name")


class SecuritySettings(BaseSettings):
    """Security configuration."""

    model_config = SettingsConfigDict(env_prefix="SZ_SECURITY_")

    secret_key: str = Field(
        default="change-me-in-production", description="Application secret key"
    )
    jwt_algorithm: str = Field(default="RS256", description="JWT signing algorithm")
    jwt_expiry_minutes: int = Field(default=30, ge=5, description="JWT token expiry in minutes")
    oidc_issuer: str = Field(default="", description="OIDC issuer URL")
    oidc_client_id: str = Field(default="", description="OIDC client ID")
    encryption_key: str = Field(default="", description="Data encryption key (Fernet)")


class Settings(BaseSettings):
    """Root application settings aggregating all configuration sections."""

    model_config = SettingsConfigDict(
        env_prefix="SZ_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
    )

    app_name: str = Field(default="SwachhZero", description="Application name")
    environment: Environment = Field(
        default=Environment.DEVELOPMENT, description="Deployment environment"
    )
    debug: bool = Field(default=False, description="Debug mode")
    log_level: str = Field(default="INFO", description="Logging level")
    version: str = Field(default="0.1.0", description="Application version")

    # Sub-configurations
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    kafka: KafkaSettings = Field(default_factory=KafkaSettings)
    ml: MLSettings = Field(default_factory=MLSettings)
    api: APISettings = Field(default_factory=APISettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate that log_level is a recognized Python logging level."""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid_levels:
            msg = f"Invalid log level: {v}. Must be one of {valid_levels}"
            raise ValueError(msg)
        return upper


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached application settings singleton."""
    return Settings()
