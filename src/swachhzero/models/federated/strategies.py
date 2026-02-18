"""Aggregation strategies for federated learning.

Provides pluggable server-side aggregation algorithms that combine
client model updates into a new global model.

Classes
-------
* :class:`ClientUpdate` — Pydantic model for a single client's update
* :class:`AggregationStrategy` — abstract base
* :class:`FedAvg` — Federated Averaging (McMahan et al., 2017)
* :class:`FedProx` — FedProx with proximal term signalling
* :class:`FedAdam` — Server-side Adam on pseudo-gradients
* :class:`WeightedMedian` — Byzantine-robust coordinate-wise median
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import Any

import torch
from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger

__all__ = [
    "ClientUpdate",
    "AggregationStrategy",
    "FedAvg",
    "FedProx",
    "FedAdam",
    "WeightedMedian",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Client update container
# ---------------------------------------------------------------------------

class ClientUpdate(BaseModel):
    """Payload returned by each client after local training.

    ``parameters`` stores tensors serialised as lists so the Pydantic model
    validates; however the aggregation strategies accept the raw
    ``dict[str, Tensor]`` via the helper :pymeth:`tensors` property.
    """

    client_id: str
    num_samples: int = Field(ge=0)
    metrics: dict[str, float] = Field(default_factory=dict)
    # NOTE: actual parameter tensors are attached at runtime as a non-validated
    # attribute because Pydantic v2 does not natively handle Tensor.
    model_config = {"arbitrary_types_allowed": True}

    # We store raw tensors in a private dict via a thin wrapper.
    _parameters: dict[str, torch.Tensor] | None = None

    @property
    def parameters(self) -> dict[str, torch.Tensor]:
        if self._parameters is None:
            raise ValueError("ClientUpdate has no attached parameters.")
        return self._parameters

    @parameters.setter
    def parameters(self, value: dict[str, torch.Tensor]) -> None:  # type: ignore[override]
        object.__setattr__(self, "_parameters", value)


def _make_update(
    client_id: str,
    parameters: dict[str, torch.Tensor],
    num_samples: int,
    metrics: dict[str, float] | None = None,
) -> ClientUpdate:
    """Helper to build a :class:`ClientUpdate` with tensor attachment."""
    update = ClientUpdate(
        client_id=client_id,
        num_samples=num_samples,
        metrics=metrics or {},
    )
    update.parameters = parameters
    return update


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class AggregationStrategy(ABC):
    """Abstract base for federated aggregation strategies."""

    def __init__(self, name: str = "base") -> None:
        self.name = name

    @abstractmethod
    def aggregate(
        self,
        updates: list[ClientUpdate],
        global_params: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Combine client updates into new global parameters.

        Parameters
        ----------
        updates:
            List of :class:`ClientUpdate` from participating clients.
        global_params:
            Current global model parameters (needed by some strategies).

        Returns
        -------
        Aggregated parameter dict ready for ``model.load_state_dict``.
        """

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


# ---------------------------------------------------------------------------
# FedAvg — Federated Averaging
# ---------------------------------------------------------------------------

class FedAvg(AggregationStrategy):
    """Federated Averaging (McMahan et al., 2017).

    Computes a weighted average of client parameters proportional to
    each client's local dataset size.
    """

    def __init__(self) -> None:
        super().__init__(name="fedavg")
        logger.info("fedavg_strategy_init")

    def aggregate(
        self,
        updates: list[ClientUpdate],
        global_params: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if not updates:
            raise ValueError("FedAvg requires at least one client update.")

        total_samples = sum(u.num_samples for u in updates)
        if total_samples == 0:
            # equal weighting fallback
            total_samples = len(updates)
            for u in updates:
                object.__setattr__(u, "num_samples", 1)

        # initialise with zeros
        ref = updates[0].parameters
        agg: dict[str, torch.Tensor] = {
            k: torch.zeros_like(v) for k, v in ref.items()
        }

        for update in updates:
            weight = update.num_samples / total_samples
            for k in agg:
                agg[k] += weight * update.parameters[k].to(agg[k].device)

        logger.info(
            "fedavg_aggregated",
            num_clients=len(updates),
            total_samples=total_samples,
        )
        return agg


# ---------------------------------------------------------------------------
# FedProx — FedAvg + proximal term awareness
# ---------------------------------------------------------------------------

class FedProx(AggregationStrategy):
    """FedProx aggregation (Li et al., 2020).

    Identical server-side aggregation to FedAvg — the proximal term
    is applied client-side during local training (see
    :class:`~swachhzero.models.federated.client.FederatedClient`).
    This class stores the ``mu`` parameter so the server can propagate it
    to clients.
    """

    def __init__(self, mu: float = 0.01) -> None:
        super().__init__(name="fedprox")
        self.mu = mu
        self._inner = FedAvg()
        logger.info("fedprox_strategy_init", mu=mu)

    def aggregate(
        self,
        updates: list[ClientUpdate],
        global_params: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        # Server-side aggregation is identical to FedAvg.
        return self._inner.aggregate(updates, global_params)


# ---------------------------------------------------------------------------
# FedAdam — Server-side adaptive optimiser
# ---------------------------------------------------------------------------

class FedAdam(AggregationStrategy):
    """Server-side Adam optimizer on pseudo-gradients.

    Treats the average client update (delta from global) as a gradient
    and applies Adam momentum / variance tracking on the server.

    Parameters
    ----------
    lr:
        Server-side learning rate.
    beta1:
        First moment decay.
    beta2:
        Second moment decay.
    eps:
        Numerical stability constant.
    """

    def __init__(
        self,
        lr: float = 1e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(name="fedadam")
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self._m: dict[str, torch.Tensor] = {}
        self._v: dict[str, torch.Tensor] = {}
        self._t: int = 0
        logger.info("fedadam_strategy_init", lr=lr)

    def aggregate(
        self,
        updates: list[ClientUpdate],
        global_params: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if not updates:
            raise ValueError("FedAdam requires at least one client update.")
        if global_params is None:
            raise ValueError("FedAdam requires global_params for delta computation.")

        self._t += 1

        # compute weighted-average delta
        total_samples = sum(u.num_samples for u in updates) or len(updates)
        ref_keys = list(global_params.keys())
        delta: dict[str, torch.Tensor] = {
            k: torch.zeros_like(global_params[k]) for k in ref_keys
        }
        for update in updates:
            w = (update.num_samples or 1) / total_samples
            for k in ref_keys:
                delta[k] += w * (update.parameters[k].to(delta[k].device) - global_params[k])

        # Adam update
        new_params: dict[str, torch.Tensor] = {}
        for k in ref_keys:
            if k not in self._m:
                self._m[k] = torch.zeros_like(delta[k])
                self._v[k] = torch.zeros_like(delta[k])
            self._m[k] = self.beta1 * self._m[k] + (1 - self.beta1) * delta[k]
            self._v[k] = self.beta2 * self._v[k] + (1 - self.beta2) * delta[k] ** 2
            m_hat = self._m[k] / (1 - self.beta1 ** self._t)
            v_hat = self._v[k] / (1 - self.beta2 ** self._t)
            new_params[k] = global_params[k] + self.lr * m_hat / (v_hat.sqrt() + self.eps)

        logger.info(
            "fedadam_aggregated",
            num_clients=len(updates),
            step=self._t,
        )
        return new_params


# ---------------------------------------------------------------------------
# WeightedMedian — Byzantine-robust aggregation
# ---------------------------------------------------------------------------

class WeightedMedian(AggregationStrategy):
    """Coordinate-wise weighted median aggregation.

    Robust to up to ~50 % malicious clients because the median is
    not affected by extreme outliers.
    """

    def __init__(self) -> None:
        super().__init__(name="weighted_median")
        logger.info("weighted_median_strategy_init")

    def aggregate(
        self,
        updates: list[ClientUpdate],
        global_params: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if not updates:
            raise ValueError("WeightedMedian requires at least one client update.")

        total_samples = sum(u.num_samples for u in updates) or len(updates)
        weights = torch.tensor(
            [(u.num_samples or 1) / total_samples for u in updates],
            dtype=torch.float32,
        )

        ref_keys = list(updates[0].parameters.keys())
        agg: dict[str, torch.Tensor] = {}

        for k in ref_keys:
            # stack all client values: (num_clients, *param_shape)
            stacked = torch.stack(
                [u.parameters[k].float() for u in updates], dim=0
            )
            agg[k] = self._weighted_median(stacked, weights)

        logger.info(
            "weighted_median_aggregated",
            num_clients=len(updates),
        )
        return agg

    @staticmethod
    def _weighted_median(
        values: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """Compute the weighted median along dim-0 for each coordinate.

        Parameters
        ----------
        values:
            Tensor of shape ``(n_clients, *param_shape)``.
        weights:
            1-d tensor of shape ``(n_clients,)``.

        Returns
        -------
        Tensor with shape ``(*param_shape)``.
        """
        n = values.shape[0]
        orig_shape = values.shape[1:]
        flat = values.reshape(n, -1)  # (n_clients, D)
        d = flat.shape[1]

        # sort each coordinate across clients
        sorted_vals, sorted_idx = flat.sort(dim=0)
        sorted_weights = weights[sorted_idx]  # (n, D)

        # cumulative weights per coordinate
        cum_weights = sorted_weights.cumsum(dim=0)  # (n, D)

        # find the index where cumulative weight crosses 0.5
        half = 0.5 * cum_weights[-1:, :]  # (1, D)
        mask = cum_weights >= half  # (n, D)
        # first True index along dim-0 for each coordinate
        first_true = mask.float().argmax(dim=0)  # (D,)
        result = sorted_vals.gather(0, first_true.unsqueeze(0)).squeeze(0)
        return result.reshape(orig_shape)
