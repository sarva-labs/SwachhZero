"""Federated Learning client for distributed, privacy-preserving training.

Provides the client-side training logic that runs on each participating
node.  The client receives global model parameters from the server,
trains locally on private data, and returns compressed model updates.

Classes
-------
* :class:`ClientConfig` — Pydantic configuration for a FL client
* :class:`FederatedClient` — local training + model-update extraction
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader, TensorDataset

from swachhzero.core.logging import get_logger

__all__ = [
    "ClientConfig",
    "FederatedClient",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ClientConfig(BaseModel):
    """Per-client hyperparameter configuration."""

    client_id: str = Field(..., description="Unique client identifier")
    local_epochs: int = Field(5, ge=1, description="Local training epochs per round")
    local_batch_size: int = Field(32, ge=1, description="Local mini-batch size")
    local_lr: float = Field(1e-3, gt=0.0, description="Local learning rate")
    gradient_clip: float = Field(1.0, gt=0.0, description="Max gradient norm")
    compression_ratio: float = Field(
        1.0, ge=0.0, le=1.0,
        description="Top-k sparsification ratio (1.0 = no compression)",
    )
    proximal_mu: float = Field(
        0.0, ge=0.0,
        description="FedProx proximal term coefficient (0 = pure FedAvg)",
    )
    weight_decay: float = Field(0.0, ge=0.0, description="L2 regularisation")


# ---------------------------------------------------------------------------
# Top-k sparsification helper
# ---------------------------------------------------------------------------

def _topk_sparsify(
    delta: dict[str, torch.Tensor],
    ratio: float,
) -> dict[str, torch.Tensor]:
    """Keep only the top-*ratio* fraction of elements by magnitude.

    Parameters
    ----------
    delta:
        Parameter-update tensors.
    ratio:
        Fraction of elements to keep (1.0 = keep all).

    Returns
    -------
    Sparsified update with the same keys; zeroed-out entries removed.
    """
    if ratio >= 1.0:
        return delta

    sparse: dict[str, torch.Tensor] = {}
    for name, tensor in delta.items():
        flat = tensor.flatten()
        k = max(int(flat.numel() * ratio), 1)
        topk_vals, topk_idx = torch.topk(flat.abs(), k)
        mask = torch.zeros_like(flat)
        mask.scatter_(0, topk_idx, 1.0)
        sparse[name] = (flat * mask).reshape(tensor.shape)
    return sparse


# ---------------------------------------------------------------------------
# Federated client
# ---------------------------------------------------------------------------

class FederatedClient:
    """Local FL training client.

    Holds a local model copy, trains on private data, and produces
    compressed model updates for aggregation by the server.

    Parameters
    ----------
    config:
        Client configuration.
    model:
        A PyTorch model (will be deep-copied internally).
    dataset:
        Local training data as ``(X, y)`` tensors or a
        :class:`torch.utils.data.TensorDataset`.
    device:
        Torch device string.
    """

    def __init__(
        self,
        config: ClientConfig,
        model: nn.Module,
        dataset: TensorDataset | tuple[torch.Tensor, torch.Tensor] | None = None,
        device: str = "cpu",
    ) -> None:
        self.config = config
        self.device = torch.device(device)
        self.model = copy.deepcopy(model).to(self.device)

        # wrap raw tensors into TensorDataset
        if dataset is not None and not isinstance(dataset, TensorDataset):
            x, y = dataset
            dataset = TensorDataset(x, y)
        self._dataset: TensorDataset | None = dataset

        self._num_samples: int = len(dataset) if dataset is not None else 0
        logger.info(
            "fl_client_init",
            client_id=config.client_id,
            num_samples=self._num_samples,
        )

    # -- public API ----------------------------------------------------------

    @property
    def client_id(self) -> str:
        return self.config.client_id

    @property
    def num_samples(self) -> int:
        return self._num_samples

    def set_dataset(
        self, dataset: TensorDataset | tuple[torch.Tensor, torch.Tensor]
    ) -> None:
        """Attach or replace the local dataset."""
        if not isinstance(dataset, TensorDataset):
            x, y = dataset
            dataset = TensorDataset(x, y)
        self._dataset = dataset
        self._num_samples = len(dataset)

    def train_local(
        self,
        global_params: dict[str, torch.Tensor],
        config: ClientConfig | None = None,
    ) -> tuple[dict[str, torch.Tensor], int, dict[str, float]]:
        """Run local training starting from *global_params*.

        Parameters
        ----------
        global_params:
            State dict of the current global model.
        config:
            Optional per-round config override.

        Returns
        -------
        local_params : dict[str, Tensor]
            Updated (optionally compressed) model parameters.
        num_samples : int
            Number of local training samples used.
        metrics : dict[str, float]
            ``loss``, ``accuracy``, ``train_time_s``.
        """
        cfg = config or self.config
        if self._dataset is None or len(self._dataset) == 0:
            raise RuntimeError(f"Client {self.client_id}: no local data available.")

        # load global weights
        self.model.load_state_dict(
            {k: v.clone().to(self.device) for k, v in global_params.items()}
        )
        global_copy = {k: v.clone() for k, v in global_params.items()}

        loader = DataLoader(
            self._dataset,
            batch_size=cfg.local_batch_size,
            shuffle=True,
            drop_last=False,
        )
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=cfg.local_lr,
            weight_decay=cfg.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        self.model.train()
        total_loss = 0.0
        total_correct = 0
        total_seen = 0
        t0 = time.monotonic()

        for _epoch in range(cfg.local_epochs):
            for batch in loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                optimizer.zero_grad()
                logits = self.model(x)
                loss = criterion(logits, y)

                # FedProx proximal term
                if cfg.proximal_mu > 0.0:
                    prox = 0.0
                    for name, param in self.model.named_parameters():
                        if name in global_copy:
                            prox += ((param - global_copy[name].to(self.device)) ** 2).sum()
                    loss = loss + (cfg.proximal_mu / 2.0) * prox

                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), cfg.gradient_clip)
                optimizer.step()

                total_loss += loss.item() * x.size(0)
                preds = logits.argmax(dim=-1)
                total_correct += (preds == y).sum().item()
                total_seen += x.size(0)

        elapsed = time.monotonic() - t0
        local_params = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}

        # optional top-k sparsification on the delta
        if cfg.compression_ratio < 1.0:
            delta = {
                k: local_params[k] - global_copy[k].cpu()
                for k in local_params
            }
            delta = _topk_sparsify(delta, cfg.compression_ratio)
            local_params = {
                k: global_copy[k].cpu() + delta[k] for k in local_params
            }

        metrics = {
            "loss": total_loss / max(total_seen, 1),
            "accuracy": total_correct / max(total_seen, 1),
            "train_time_s": elapsed,
        }
        logger.info(
            "fl_client_trained",
            client_id=self.client_id,
            loss=round(metrics["loss"], 4),
            accuracy=round(metrics["accuracy"], 4),
            time_s=round(elapsed, 2),
        )
        return local_params, self._num_samples, metrics

    def evaluate_local(
        self,
        params: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, float]:
        """Evaluate the model on local data (no gradient computation).

        Parameters
        ----------
        params:
            If provided, load these weights before evaluation.

        Returns
        -------
        metrics : dict
            ``loss``, ``accuracy``.
        """
        if self._dataset is None or len(self._dataset) == 0:
            return {"loss": float("inf"), "accuracy": 0.0}

        if params is not None:
            self.model.load_state_dict(
                {k: v.clone().to(self.device) for k, v in params.items()}
            )

        loader = DataLoader(
            self._dataset,
            batch_size=self.config.local_batch_size,
            shuffle=False,
        )
        criterion = nn.CrossEntropyLoss()
        self.model.eval()
        total_loss = 0.0
        total_correct = 0
        total_seen = 0

        with torch.no_grad():
            for batch in loader:
                x = batch[0].to(self.device)
                y = batch[1].to(self.device)
                logits = self.model(x)
                loss = criterion(logits, y)
                total_loss += loss.item() * x.size(0)
                preds = logits.argmax(dim=-1)
                total_correct += (preds == y).sum().item()
                total_seen += x.size(0)

        return {
            "loss": total_loss / max(total_seen, 1),
            "accuracy": total_correct / max(total_seen, 1),
        }

    def get_data_stats(self) -> dict[str, int]:
        """Report local dataset statistics without revealing data.

        Returns
        -------
        dict with ``num_samples`` and ``num_features`` (inferred from first sample).
        """
        stats: dict[str, int] = {"num_samples": self._num_samples}
        if self._dataset is not None and len(self._dataset) > 0:
            sample = self._dataset[0]
            if isinstance(sample, (tuple, list)) and len(sample) > 0:
                stats["num_features"] = int(np.prod(sample[0].shape))
        return stats
