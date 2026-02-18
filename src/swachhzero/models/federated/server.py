"""Federated Learning server / aggregator.

Orchestrates FL training rounds — client selection, parameter
distribution, local training coordination, aggregation, and
convergence monitoring.

Classes
-------
* :class:`ServerConfig` — Pydantic configuration
* :class:`FLRoundMetrics` — per-round metric container
* :class:`FederatedServer` — central FL coordinator
"""

from __future__ import annotations

import copy
import random
import time
from typing import Any

import torch
import torch.nn as nn
from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger
from swachhzero.models.federated.client import FederatedClient
from swachhzero.models.federated.strategies import (
    AggregationStrategy,
    ClientUpdate,
    FedAvg,
    _make_update,
)

__all__ = [
    "ServerConfig",
    "FLRoundMetrics",
    "FederatedServer",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class ServerConfig(BaseModel):
    """Server-side hyperparameters for federated training."""

    num_rounds: int = Field(100, ge=1, description="Total FL rounds")
    clients_per_round: int = Field(
        10, ge=1, description="Target number of clients per round"
    )
    fraction_fit: float = Field(
        0.5, gt=0.0, le=1.0,
        description="Fraction of registered clients to sample",
    )
    min_available_clients: int = Field(
        2, ge=1, description="Minimum clients required to start a round"
    )
    evaluate_every: int = Field(
        1, ge=1, description="Evaluate global model every N rounds"
    )
    early_stop_rounds: int = Field(
        0, ge=0,
        description="Stop if no improvement for this many rounds (0 = off)",
    )
    target_accuracy: float = Field(
        0.0, ge=0.0, le=1.0,
        description="Stop early if global accuracy reaches this (0 = off)",
    )


# ---------------------------------------------------------------------------
# Round metrics
# ---------------------------------------------------------------------------

class FLRoundMetrics(BaseModel):
    """Metrics collected from a single FL round."""

    round_num: int
    num_clients: int
    avg_loss: float
    avg_accuracy: float
    aggregation_time_s: float
    round_time_s: float


# ---------------------------------------------------------------------------
# Federated server
# ---------------------------------------------------------------------------

class FederatedServer:
    """Orchestrates federated training across registered clients.

    Parameters
    ----------
    model:
        Global model architecture (will be deep-copied).
    strategy:
        Aggregation strategy (default :class:`FedAvg`).
    config:
        Server configuration.
    """

    def __init__(
        self,
        model: nn.Module,
        strategy: AggregationStrategy | None = None,
        config: ServerConfig | None = None,
    ) -> None:
        self.config = config or ServerConfig()
        self.strategy = strategy or FedAvg()
        self._global_model = copy.deepcopy(model)
        self._global_params: dict[str, torch.Tensor] = {
            k: v.clone().detach().cpu()
            for k, v in self._global_model.state_dict().items()
        }
        self._clients: dict[str, FederatedClient] = {}
        self._history: list[FLRoundMetrics] = []
        self._best_accuracy: float = 0.0
        self._rounds_no_improve: int = 0
        logger.info(
            "fl_server_init",
            strategy=self.strategy.name,
            num_rounds=self.config.num_rounds,
        )

    # -- client management ---------------------------------------------------

    def register_client(self, client: FederatedClient) -> None:
        """Register a :class:`FederatedClient` instance."""
        self._clients[client.client_id] = client
        logger.info("fl_client_registered", client_id=client.client_id)

    def initialize(self, model: nn.Module) -> None:
        """Replace the global model (e.g., after architecture change)."""
        self._global_model = copy.deepcopy(model)
        self._global_params = {
            k: v.clone().detach().cpu()
            for k, v in self._global_model.state_dict().items()
        }

    @property
    def global_params(self) -> dict[str, torch.Tensor]:
        """Current global model parameter snapshot."""
        return {k: v.clone() for k, v in self._global_params.items()}

    @property
    def history(self) -> list[FLRoundMetrics]:
        return list(self._history)

    # -- client selection ----------------------------------------------------

    def select_clients(
        self, round_num: int, fraction: float | None = None
    ) -> list[str]:
        """Randomly select a subset of registered clients.

        Parameters
        ----------
        round_num:
            Current round (used as seed offset for reproducibility).
        fraction:
            Override for ``config.fraction_fit``.

        Returns
        -------
        List of selected client IDs.
        """
        frac = fraction or self.config.fraction_fit
        available = list(self._clients.keys())
        if len(available) < self.config.min_available_clients:
            raise RuntimeError(
                f"Only {len(available)} clients available, "
                f"need >= {self.config.min_available_clients}."
            )
        k = max(int(len(available) * frac), 1)
        k = min(k, self.config.clients_per_round, len(available))
        rng = random.Random(round_num)
        selected = rng.sample(available, k)
        logger.info(
            "fl_clients_selected",
            round_num=round_num,
            num_selected=len(selected),
        )
        return selected

    # -- single round --------------------------------------------------------

    def run_round(self, round_num: int) -> FLRoundMetrics:
        """Execute one federated training round.

        1. Select clients.
        2. Distribute global params.
        3. Clients train locally.
        4. Aggregate updates.
        5. Update global params.

        Returns
        -------
        FLRoundMetrics
        """
        t0 = time.monotonic()
        selected_ids = self.select_clients(round_num)

        # --- local training ---
        client_updates: list[ClientUpdate] = []
        losses: list[float] = []
        accuracies: list[float] = []

        for cid in selected_ids:
            client = self._clients[cid]
            try:
                local_params, n_samples, metrics = client.train_local(
                    self._global_params
                )
                update = _make_update(
                    client_id=cid,
                    parameters=local_params,
                    num_samples=n_samples,
                    metrics=metrics,
                )
                client_updates.append(update)
                losses.append(metrics.get("loss", 0.0))
                accuracies.append(metrics.get("accuracy", 0.0))
            except Exception:
                logger.warning("fl_client_train_failed", client_id=cid, exc_info=True)
                continue

        if not client_updates:
            raise RuntimeError("All clients failed in round {round_num}.")

        # --- aggregation ---
        t_agg = time.monotonic()
        new_params = self.strategy.aggregate(
            client_updates, global_params=self._global_params
        )
        agg_time = time.monotonic() - t_agg
        self._global_params = {k: v.clone().detach().cpu() for k, v in new_params.items()}

        round_time = time.monotonic() - t0
        metrics = FLRoundMetrics(
            round_num=round_num,
            num_clients=len(client_updates),
            avg_loss=sum(losses) / max(len(losses), 1),
            avg_accuracy=sum(accuracies) / max(len(accuracies), 1),
            aggregation_time_s=agg_time,
            round_time_s=round_time,
        )
        self._history.append(metrics)
        logger.info(
            "fl_round_complete",
            round_num=round_num,
            avg_loss=round(metrics.avg_loss, 4),
            avg_accuracy=round(metrics.avg_accuracy, 4),
        )
        return metrics

    # -- full training loop --------------------------------------------------

    def run_training(
        self,
        num_rounds: int | None = None,
        config: ServerConfig | None = None,
    ) -> list[FLRoundMetrics]:
        """Run the complete FL training loop.

        Parameters
        ----------
        num_rounds:
            Override for ``config.num_rounds``.
        config:
            Optional per-run config override.

        Returns
        -------
        Full training history.
        """
        cfg = config or self.config
        rounds = num_rounds or cfg.num_rounds
        logger.info("fl_training_start", total_rounds=rounds)

        for r in range(1, rounds + 1):
            metrics = self.run_round(r)

            # early stopping on accuracy
            if cfg.target_accuracy > 0.0 and metrics.avg_accuracy >= cfg.target_accuracy:
                logger.info(
                    "fl_early_stop_target_reached",
                    round_num=r,
                    accuracy=metrics.avg_accuracy,
                )
                break

            # early stopping on stagnation
            if cfg.early_stop_rounds > 0:
                if metrics.avg_accuracy > self._best_accuracy:
                    self._best_accuracy = metrics.avg_accuracy
                    self._rounds_no_improve = 0
                else:
                    self._rounds_no_improve += 1
                if self._rounds_no_improve >= cfg.early_stop_rounds:
                    logger.info(
                        "fl_early_stop_no_improve",
                        round_num=r,
                        rounds_no_improve=self._rounds_no_improve,
                    )
                    break

        logger.info("fl_training_complete", total_rounds=len(self._history))
        return list(self._history)

    # -- evaluation ----------------------------------------------------------

    def evaluate_global(self) -> dict[str, float]:
        """Evaluate the global model across all registered clients.

        Returns
        -------
        Averaged evaluation metrics.
        """
        all_loss: list[float] = []
        all_acc: list[float] = []
        for client in self._clients.values():
            m = client.evaluate_local(self._global_params)
            all_loss.append(m.get("loss", 0.0))
            all_acc.append(m.get("accuracy", 0.0))
        return {
            "global_loss": sum(all_loss) / max(len(all_loss), 1),
            "global_accuracy": sum(all_acc) / max(len(all_acc), 1),
            "num_clients_evaluated": len(all_loss),
        }
