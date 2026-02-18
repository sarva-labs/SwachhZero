"""Model registry for versioning, artifact storage, and lifecycle management.

Provides a file-based model registry that tracks model versions,
metadata, metrics, stage transitions, and artifact checksums.

Classes
-------
* :class:`ModelMetadata` — Pydantic model for version metadata
* :class:`ModelRegistry` — full registry with register / load / promote / delete
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger
from swachhzero.core.types import ModelFamily

__all__ = [
    "ModelMetadata",
    "ModelRegistry",
    "ModelStage",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums & metadata
# ---------------------------------------------------------------------------

class ModelStage(str, Enum):
    """Lifecycle stage of a registered model version."""

    DEVELOPMENT = "development"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


class ModelMetadata(BaseModel):
    """Metadata stored alongside a registered model version."""

    name: str
    version: str
    model_family: ModelFamily = ModelFamily.FOUNDATION
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    metrics: dict[str, float] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)
    stage: ModelStage = ModelStage.DEVELOPMENT
    artifact_path: str = ""
    checksum: str = ""
    description: str = ""


# ---------------------------------------------------------------------------
# File-based index helpers
# ---------------------------------------------------------------------------

_INDEX_FILENAME = "registry_index.json"


def _load_index(root: Path) -> dict[str, Any]:
    """Load or initialise the JSON index."""
    idx_path = root / _INDEX_FILENAME
    if idx_path.exists():
        with idx_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {"models": {}}


def _save_index(root: Path, index: dict[str, Any]) -> None:
    """Persist the JSON index atomically (write-then-rename)."""
    idx_path = root / _INDEX_FILENAME
    tmp_path = idx_path.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, default=str)
    tmp_path.replace(idx_path)


def _sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 16):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

class ModelRegistry:
    """File-based model registry for versioning and serving.

    Models are stored under ``<root>/<name>/<version>/`` with a
    ``model.pt`` artifact and ``metadata.json`` sidecar.  A global
    ``registry_index.json`` at the root provides fast look-ups.

    Parameters
    ----------
    root:
        Root directory for artifact storage. Created if it does not exist.
    """

    def __init__(self, root: str | Path = "models/registry") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index = _load_index(self.root)
        logger.info("model_registry_init", root=str(self.root))

    # -- register ------------------------------------------------------------

    def register(
        self,
        name: str,
        version: str,
        model: nn.Module,
        metadata: dict[str, Any] | None = None,
        metrics: dict[str, float] | None = None,
        tags: list[str] | None = None,
        model_family: ModelFamily = ModelFamily.FOUNDATION,
        description: str = "",
    ) -> ModelMetadata:
        """Save a model version with metadata.

        Parameters
        ----------
        name:
            Model name (e.g., ``"climate-policy-sac"``).
        version:
            Semantic version string (e.g., ``"1.0.0"``).
        model:
            Trained PyTorch model.
        metadata:
            Extra key-value metadata (stored in ``parameters``).
        metrics:
            Evaluation metrics (loss, accuracy, etc.).
        tags:
            Searchable tags.
        model_family:
            :class:`~swachhzero.core.types.ModelFamily` enum value.
        description:
            Free-text description.

        Returns
        -------
        :class:`ModelMetadata` of the registered version.
        """
        version_dir = self.root / name / version
        version_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = version_dir / "model.pt"

        # save model artifact
        torch.save(model.state_dict(), artifact_path)
        checksum = _sha256_file(artifact_path)

        meta = ModelMetadata(
            name=name,
            version=version,
            model_family=model_family,
            metrics=metrics or {},
            parameters=metadata or {},
            tags=tags or [],
            stage=ModelStage.DEVELOPMENT,
            artifact_path=str(artifact_path),
            checksum=checksum,
            description=description,
        )

        # write sidecar metadata
        meta_path = version_dir / "metadata.json"
        with meta_path.open("w", encoding="utf-8") as f:
            f.write(meta.model_dump_json(indent=2))

        # update index
        if name not in self._index["models"]:
            self._index["models"][name] = {"versions": {}}
        self._index["models"][name]["versions"][version] = {
            "stage": meta.stage.value,
            "created_at": meta.created_at,
            "checksum": checksum,
            "artifact_path": str(artifact_path),
        }
        _save_index(self.root, self._index)

        logger.info(
            "model_registered",
            name=name,
            version=version,
            checksum=checksum[:12],
        )
        return meta

    # -- load ----------------------------------------------------------------

    def load(
        self,
        name: str,
        version: str | None = None,
        model: nn.Module | None = None,
    ) -> tuple[dict[str, torch.Tensor], ModelMetadata]:
        """Load model weights and metadata.

        Parameters
        ----------
        name:
            Model name.
        version:
            Specific version. If ``None``, loads the latest version
            (by creation timestamp).
        model:
            Optional model instance to load weights into via
            ``model.load_state_dict``.

        Returns
        -------
        (state_dict, metadata)
        """
        if version is None:
            version = self._latest_version(name)

        version_dir = self.root / name / version
        if not version_dir.exists():
            raise FileNotFoundError(
                f"Model '{name}' version '{version}' not found."
            )

        artifact_path = version_dir / "model.pt"
        state_dict = torch.load(artifact_path, map_location="cpu", weights_only=True)

        meta_path = version_dir / "metadata.json"
        meta = ModelMetadata.model_validate_json(meta_path.read_text(encoding="utf-8"))

        # integrity check
        actual_checksum = _sha256_file(artifact_path)
        if meta.checksum and actual_checksum != meta.checksum:
            logger.warning(
                "model_checksum_mismatch",
                name=name,
                version=version,
                expected=meta.checksum[:12],
                actual=actual_checksum[:12],
            )

        if model is not None:
            model.load_state_dict(state_dict)

        logger.info("model_loaded", name=name, version=version)
        return state_dict, meta

    # -- listing -------------------------------------------------------------

    def list_models(self) -> list[str]:
        """Return names of all registered models."""
        return list(self._index["models"].keys())

    def list_versions(self, name: str) -> list[str]:
        """Return all versions of a model (newest first)."""
        entry = self._index["models"].get(name)
        if entry is None:
            return []
        versions = list(entry["versions"].keys())
        # sort by created_at descending
        versions.sort(
            key=lambda v: entry["versions"][v].get("created_at", ""),
            reverse=True,
        )
        return versions

    def get_metadata(self, name: str, version: str) -> ModelMetadata:
        """Load metadata for a specific version."""
        meta_path = self.root / name / version / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Metadata for '{name}' v{version} not found."
            )
        return ModelMetadata.model_validate_json(
            meta_path.read_text(encoding="utf-8")
        )

    # -- promote / stage transition ------------------------------------------

    def promote(self, name: str, version: str, stage: ModelStage | str) -> ModelMetadata:
        """Transition a model version to a new lifecycle stage.

        Parameters
        ----------
        name:
            Model name.
        version:
            Version string.
        stage:
            Target stage (``"staging"``, ``"production"``, ``"archived"``).

        Returns
        -------
        Updated metadata.
        """
        if isinstance(stage, str):
            stage = ModelStage(stage)

        meta = self.get_metadata(name, version)
        meta.stage = stage

        # persist
        meta_path = self.root / name / version / "metadata.json"
        with meta_path.open("w", encoding="utf-8") as f:
            f.write(meta.model_dump_json(indent=2))

        self._index["models"][name]["versions"][version]["stage"] = stage.value
        _save_index(self.root, self._index)

        logger.info(
            "model_promoted",
            name=name,
            version=version,
            stage=stage.value,
        )
        return meta

    # -- delete --------------------------------------------------------------

    def delete(self, name: str, version: str) -> None:
        """Remove a model version from the registry.

        Parameters
        ----------
        name:
            Model name.
        version:
            Version to delete.
        """
        version_dir = self.root / name / version
        if version_dir.exists():
            shutil.rmtree(version_dir)

        entry = self._index["models"].get(name)
        if entry and version in entry["versions"]:
            del entry["versions"][version]
            if not entry["versions"]:
                del self._index["models"][name]
        _save_index(self.root, self._index)

        logger.info("model_deleted", name=name, version=version)

    # -- helpers -------------------------------------------------------------

    def _latest_version(self, name: str) -> str:
        """Return the most-recently registered version of *name*."""
        versions = self.list_versions(name)
        if not versions:
            raise FileNotFoundError(f"No versions found for model '{name}'.")
        return versions[0]

    def get_production_model(
        self, name: str
    ) -> tuple[str, ModelMetadata] | None:
        """Find the version currently in production.

        Returns
        -------
        ``(version, metadata)`` or ``None`` if no production version exists.
        """
        entry = self._index["models"].get(name)
        if entry is None:
            return None
        for ver, info in entry["versions"].items():
            if info.get("stage") == ModelStage.PRODUCTION.value:
                return ver, self.get_metadata(name, ver)
        return None

    def search_by_tag(self, tag: str) -> list[tuple[str, str]]:
        """Find all model versions carrying *tag*.

        Returns
        -------
        List of ``(name, version)`` tuples.
        """
        results: list[tuple[str, str]] = []
        for model_name in self.list_models():
            for ver in self.list_versions(model_name):
                try:
                    meta = self.get_metadata(model_name, ver)
                    if tag in meta.tags:
                        results.append((model_name, ver))
                except FileNotFoundError:
                    continue
        return results

    def compare_versions(
        self, name: str, version_a: str, version_b: str
    ) -> dict[str, Any]:
        """Compare metrics between two versions.

        Returns
        -------
        Dict with ``version_a``, ``version_b``, and ``metric_deltas``.
        """
        meta_a = self.get_metadata(name, version_a)
        meta_b = self.get_metadata(name, version_b)
        all_keys = set(meta_a.metrics) | set(meta_b.metrics)
        deltas: dict[str, float] = {}
        for k in all_keys:
            va = meta_a.metrics.get(k, 0.0)
            vb = meta_b.metrics.get(k, 0.0)
            deltas[k] = vb - va
        return {
            "version_a": version_a,
            "version_b": version_b,
            "metrics_a": meta_a.metrics,
            "metrics_b": meta_b.metrics,
            "metric_deltas": deltas,
        }
