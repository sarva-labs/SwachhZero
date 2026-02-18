"""Differential privacy mechanisms for federated learning.

Provides calibrated noise addition, per-sample gradient clipping,
privacy budget accounting (RDP composition), and a masking-based
secure aggregation protocol.

Classes
-------
* :class:`DPMechanism` — abstract base for DP noise mechanisms
* :class:`GaussianMechanism` — Gaussian noise for (ε,δ)-DP
* :class:`LaplaceMechanism` — Laplace noise for ε-DP
* :class:`DPGradientClipper` — per-sample gradient clipping + noise
* :class:`PrivacyAccountant` — RDP-based cumulative budget tracking
* :class:`SecureAggregation` — masking-based secure aggregation
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch

from swachhzero.core.logging import get_logger

__all__ = [
    "DPMechanism",
    "GaussianMechanism",
    "LaplaceMechanism",
    "DPGradientClipper",
    "PrivacyAccountant",
    "SecureAggregation",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Abstract DP mechanism
# ---------------------------------------------------------------------------

class DPMechanism(ABC):
    """Abstract base for differential privacy noise mechanisms."""

    @abstractmethod
    def add_noise(
        self,
        tensor: torch.Tensor,
        sensitivity: float,
        epsilon: float,
        delta: float = 1e-5,
    ) -> torch.Tensor:
        """Add calibrated noise to *tensor*.

        Parameters
        ----------
        tensor:
            Input tensor to privatise.
        sensitivity:
            L2 (Gaussian) or L1 (Laplace) sensitivity of the query.
        epsilon:
            Privacy parameter ε.
        delta:
            Privacy parameter δ (Gaussian only).

        Returns
        -------
        Noised tensor.
        """

    @abstractmethod
    def get_noise_scale(
        self, sensitivity: float, epsilon: float, delta: float = 1e-5
    ) -> float:
        """Compute the noise standard deviation / scale parameter."""


# ---------------------------------------------------------------------------
# Gaussian mechanism
# ---------------------------------------------------------------------------

class GaussianMechanism(DPMechanism):
    """Gaussian mechanism for (ε, δ)-differential privacy.

    Noise σ = sensitivity · √(2 · ln(1.25 / δ)) / ε
    """

    def get_noise_scale(
        self, sensitivity: float, epsilon: float, delta: float = 1e-5
    ) -> float:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        if delta <= 0 or delta >= 1:
            raise ValueError("delta must be in (0, 1)")
        return sensitivity * math.sqrt(2.0 * math.log(1.25 / delta)) / epsilon

    def add_noise(
        self,
        tensor: torch.Tensor,
        sensitivity: float,
        epsilon: float,
        delta: float = 1e-5,
    ) -> torch.Tensor:
        sigma = self.get_noise_scale(sensitivity, epsilon, delta)
        noise = torch.randn_like(tensor) * sigma
        return tensor + noise


# ---------------------------------------------------------------------------
# Laplace mechanism
# ---------------------------------------------------------------------------

class LaplaceMechanism(DPMechanism):
    """Laplace mechanism for ε-differential privacy.

    Scale b = sensitivity / ε.
    """

    def get_noise_scale(
        self, sensitivity: float, epsilon: float, delta: float = 1e-5
    ) -> float:
        if epsilon <= 0:
            raise ValueError("epsilon must be positive")
        return sensitivity / epsilon

    def add_noise(
        self,
        tensor: torch.Tensor,
        sensitivity: float,
        epsilon: float,
        delta: float = 1e-5,
    ) -> torch.Tensor:
        b = self.get_noise_scale(sensitivity, epsilon)
        # Laplace(0, b) via inverse CDF on Uniform
        u = torch.rand_like(tensor) - 0.5
        noise = -b * u.sign() * torch.log1p(-2.0 * u.abs() + 1e-10)
        return tensor + noise


# ---------------------------------------------------------------------------
# Per-sample gradient clipper + noise
# ---------------------------------------------------------------------------

class DPGradientClipper:
    """Per-sample gradient clipping followed by calibrated noise addition.

    Clips each sample's gradient to ``max_norm`` (L2), then aggregates
    and adds Gaussian noise scaled by ``noise_multiplier × max_norm``.

    Parameters
    ----------
    max_norm:
        Per-sample gradient L2 clipping bound (sensitivity).
    noise_multiplier:
        Multiplier for noise scale (σ = noise_multiplier × max_norm).
    mechanism:
        DP noise mechanism (default Gaussian).
    """

    def __init__(
        self,
        max_norm: float = 1.0,
        noise_multiplier: float = 1.0,
        mechanism: DPMechanism | None = None,
    ) -> None:
        self.max_norm = max_norm
        self.noise_multiplier = noise_multiplier
        self.mechanism = mechanism or GaussianMechanism()
        logger.info(
            "dp_gradient_clipper_init",
            max_norm=max_norm,
            noise_multiplier=noise_multiplier,
        )

    def clip_and_noise(
        self,
        gradients: dict[str, torch.Tensor],
        num_samples: int = 1,
    ) -> dict[str, torch.Tensor]:
        """Clip aggregated gradients and add calibrated noise.

        For simplicity this operates on already-aggregated gradients
        (mean over the batch).  It clips the global gradient norm,
        then adds noise proportional to ``max_norm / num_samples``.

        Parameters
        ----------
        gradients:
            Named gradient tensors.
        num_samples:
            Number of samples aggregated (for noise calibration).

        Returns
        -------
        Clipped and noised gradient dict.
        """
        # compute global L2 norm
        total_norm = torch.sqrt(
            sum(g.float().pow(2).sum() for g in gradients.values())
        )
        clip_coeff = min(self.max_norm / (total_norm.item() + 1e-8), 1.0)

        private_grads: dict[str, torch.Tensor] = {}
        sigma = self.noise_multiplier * self.max_norm / max(num_samples, 1)

        for name, grad in gradients.items():
            clipped = grad * clip_coeff
            noise = torch.randn_like(clipped) * sigma
            private_grads[name] = clipped + noise

        return private_grads

    def clip_per_sample(
        self,
        per_sample_grads: list[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """Clip each sample's gradient independently, then average + noise.

        Parameters
        ----------
        per_sample_grads:
            List of gradient dicts, one per sample.

        Returns
        -------
        Private aggregated gradient dict.
        """
        n = len(per_sample_grads)
        if n == 0:
            return {}

        keys = list(per_sample_grads[0].keys())
        agg: dict[str, torch.Tensor] = {
            k: torch.zeros_like(per_sample_grads[0][k]) for k in keys
        }

        for sample_grad in per_sample_grads:
            # per-sample L2 norm
            norm = torch.sqrt(
                sum(g.float().pow(2).sum() for g in sample_grad.values())
            )
            coeff = min(self.max_norm / (norm.item() + 1e-8), 1.0)
            for k in keys:
                agg[k] += sample_grad[k] * coeff

        # average
        for k in keys:
            agg[k] /= n

        # add noise
        sigma = self.noise_multiplier * self.max_norm / n
        for k in keys:
            agg[k] += torch.randn_like(agg[k]) * sigma

        return agg


# ---------------------------------------------------------------------------
# Privacy accountant (RDP composition)
# ---------------------------------------------------------------------------

class PrivacyAccountant:
    """Tracks cumulative privacy expenditure using Rényi DP composition.

    Supports both simple (ε, δ)-composition and tighter RDP bounds.

    Parameters
    ----------
    target_epsilon:
        Total privacy budget.
    target_delta:
        Total δ budget.
    rdp_orders:
        Rényi divergence orders for RDP accounting.
    """

    def __init__(
        self,
        target_epsilon: float = 1.0,
        target_delta: float = 1e-5,
        rdp_orders: list[float] | None = None,
    ) -> None:
        self.target_epsilon = target_epsilon
        self.target_delta = target_delta
        self.orders = rdp_orders or [
            1 + x / 10.0 for x in range(1, 100)
        ] + list(range(12, 64))
        self._rdp_spent = np.zeros(len(self.orders), dtype=np.float64)
        self._num_steps: int = 0
        logger.info(
            "privacy_accountant_init",
            target_epsilon=target_epsilon,
            target_delta=target_delta,
        )

    @staticmethod
    def _compute_rdp_single(
        noise_multiplier: float, sample_rate: float, order: float
    ) -> float:
        """Compute RDP of a single Gaussian mechanism application.

        Uses the analytical formula for the subsampled Gaussian mechanism.
        """
        if noise_multiplier <= 0:
            return float("inf")
        if sample_rate <= 0:
            return 0.0
        if sample_rate >= 1.0:
            # full-batch: standard Gaussian RDP
            return order / (2.0 * noise_multiplier ** 2)

        # subsampled Gaussian RDP upper bound (Mironov et al., 2019)
        # For small sample_rate, use the log1p-based bound
        if order <= 1:
            return 0.0
        log_q = math.log(sample_rate)
        log_1mq = math.log1p(-sample_rate)

        # upper bound from Proposition 3 of Mironov et al.
        terms: list[float] = [float("-inf")]  # log-space accumulator
        for k in range(2, int(order) + 1):
            log_binom = (
                math.lgamma(order + 1)
                - math.lgamma(k + 1)
                - math.lgamma(order - k + 1)
            )
            log_term = (
                log_binom
                + k * log_q
                + (order - k) * log_1mq
                + k * (k - 1) / (2.0 * noise_multiplier ** 2)
            )
            terms.append(log_term)

        # log-sum-exp for numerical stability
        max_term = max(terms)
        if math.isinf(max_term) and max_term < 0:
            return 0.0
        lse = max_term + math.log(sum(math.exp(t - max_term) for t in terms))
        return float(lse / (order - 1))

    def step(
        self, noise_multiplier: float, sample_rate: float = 1.0
    ) -> float:
        """Account for one mechanism application.

        Parameters
        ----------
        noise_multiplier:
            σ / sensitivity ratio.
        sample_rate:
            Fraction of data sampled for this step.

        Returns
        -------
        Current cumulative ε at ``target_delta``.
        """
        for i, alpha in enumerate(self.orders):
            rdp = self._compute_rdp_single(noise_multiplier, sample_rate, alpha)
            self._rdp_spent[i] += rdp
        self._num_steps += 1
        return self.get_epsilon(self.target_delta)

    def get_epsilon(self, delta: float | None = None) -> float:
        """Convert accumulated RDP to (ε, δ)-DP.

        Uses the standard RDP → (ε, δ) conversion:
        ε = min_α [ RDP(α) + log(1/δ) / (α − 1) ]
        """
        d = delta or self.target_delta
        if d <= 0:
            return float("inf")
        log_delta = math.log(d)
        best_eps = float("inf")
        for i, alpha in enumerate(self.orders):
            if alpha <= 1:
                continue
            eps = self._rdp_spent[i] + log_delta / (1 - alpha) + math.log(
                (alpha - 1) / alpha
            )
            # simpler (looser) bound:
            eps_simple = self._rdp_spent[i] - math.log(d) / (alpha - 1)
            best_eps = min(best_eps, eps_simple)
        return max(best_eps, 0.0)

    def budget_remaining(self, total_epsilon: float | None = None) -> float:
        """Return remaining ε budget."""
        total = total_epsilon or self.target_epsilon
        return max(total - self.get_epsilon(), 0.0)

    @property
    def is_budget_exhausted(self) -> bool:
        return self.get_epsilon() >= self.target_epsilon

    @property
    def num_steps(self) -> int:
        return self._num_steps


# ---------------------------------------------------------------------------
# Secure aggregation (masking-based)
# ---------------------------------------------------------------------------

class SecureAggregation:
    """Masking-based secure aggregation protocol.

    Each client adds a random mask to their update before sending.
    The masks are pair-wise cancelling so the server only sees the
    aggregate.  Dropout-resilient via seed-based mask regeneration.

    Parameters
    ----------
    seed:
        Base seed for deterministic mask generation.
    """

    def __init__(self, seed: int = 42) -> None:
        self._base_seed = seed
        logger.info("secure_aggregation_init")

    def _pair_seed(self, id_a: str, id_b: str) -> int:
        """Deterministic seed for a pair of clients (order-invariant)."""
        pair = "".join(sorted([id_a, id_b]))
        h = hashlib.sha256(
            f"{self._base_seed}:{pair}".encode()
        ).hexdigest()
        return int(h[:16], 16)

    def generate_masks(
        self,
        client_ids: list[str],
        param_shapes: dict[str, tuple[int, ...]],
    ) -> dict[str, dict[str, torch.Tensor]]:
        """Generate pair-wise cancelling masks for each client.

        For every unordered pair (i, j) of clients, a shared random
        tensor is generated.  Client *i* adds it and client *j*
        subtracts it (or vice-versa, depending on lexicographic order).
        The sum of all masks across clients is zero.

        Parameters
        ----------
        client_ids:
            Participating client identifiers.
        param_shapes:
            Shape dict (same keys as model state dict).

        Returns
        -------
        ``{client_id: {param_name: mask_tensor}}``.
        """
        masks: dict[str, dict[str, torch.Tensor]] = {
            cid: {k: torch.zeros(s) for k, s in param_shapes.items()}
            for cid in client_ids
        }

        for i, id_a in enumerate(client_ids):
            for j in range(i + 1, len(client_ids)):
                id_b = client_ids[j]
                seed = self._pair_seed(id_a, id_b)
                rng = torch.Generator().manual_seed(seed)
                for k, shape in param_shapes.items():
                    r = torch.randn(shape, generator=rng)
                    # first in sorted order gets +r, second gets -r
                    if id_a < id_b:
                        masks[id_a][k] += r
                        masks[id_b][k] -= r
                    else:
                        masks[id_a][k] -= r
                        masks[id_b][k] += r

        return masks

    def apply_mask(
        self,
        params: dict[str, torch.Tensor],
        mask: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Add mask to a client's parameters before sending."""
        return {k: params[k] + mask.get(k, torch.zeros_like(params[k])) for k in params}

    def aggregate_with_masks(
        self,
        masked_updates: dict[str, dict[str, torch.Tensor]],
        num_samples: dict[str, int] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Aggregate masked updates — masks cancel out in the sum.

        Parameters
        ----------
        masked_updates:
            ``{client_id: {param_name: masked_tensor}}``.
        num_samples:
            ``{client_id: n}`` for weighted averaging.  If ``None``,
            all clients are weighted equally.

        Returns
        -------
        Unmasked aggregate parameters.
        """
        client_ids = list(masked_updates.keys())
        n_clients = len(client_ids)
        if n_clients == 0:
            raise ValueError("No client updates provided.")

        ref_keys = list(masked_updates[client_ids[0]].keys())

        if num_samples is not None:
            total = sum(num_samples.get(c, 1) for c in client_ids)
        else:
            total = n_clients

        agg: dict[str, torch.Tensor] = {
            k: torch.zeros_like(masked_updates[client_ids[0]][k])
            for k in ref_keys
        }

        for cid in client_ids:
            w = (num_samples.get(cid, 1) if num_samples else 1) / total
            for k in ref_keys:
                agg[k] += w * masked_updates[cid][k]

        return agg

    def aggregate_dropout_resilient(
        self,
        masked_updates: dict[str, dict[str, torch.Tensor]],
        all_client_ids: list[str],
        surviving_ids: list[str],
        param_shapes: dict[str, tuple[int, ...]],
    ) -> dict[str, torch.Tensor]:
        """Aggregate even when some clients drop out.

        Reconstructs the masks of dropped clients from their pair-wise
        seeds so the surviving masks can be properly cancelled.

        Parameters
        ----------
        masked_updates:
            Updates from surviving clients (already masked).
        all_client_ids:
            Full list of clients that were assigned masks.
        surviving_ids:
            IDs of clients that actually sent updates.
        param_shapes:
            Shape dict for mask regeneration.

        Returns
        -------
        Unmasked aggregate.
        """
        dropped = set(all_client_ids) - set(surviving_ids)
        if not dropped:
            return self.aggregate_with_masks(masked_updates)

        # for each dropped client, compute the mask contribution
        # from pairs with surviving clients and subtract it
        correction: dict[str, torch.Tensor] = {
            k: torch.zeros(s) for k, s in param_shapes.items()
        }
        for d_id in dropped:
            for s_id in surviving_ids:
                seed = self._pair_seed(d_id, s_id)
                rng = torch.Generator().manual_seed(seed)
                for k, shape in param_shapes.items():
                    r = torch.randn(shape, generator=rng)
                    # the dropped client's mask sign towards s_id
                    if d_id < s_id:
                        # dropped added +r, so surviving has -r; we add +r to cancel
                        correction[k] += r
                    else:
                        correction[k] -= r

        # first aggregate normally
        agg = self.aggregate_with_masks(masked_updates)
        # apply correction (these are the un-cancelled mask portions)
        n = len(surviving_ids)
        for k in agg:
            agg[k] += correction[k] / n

        return agg
