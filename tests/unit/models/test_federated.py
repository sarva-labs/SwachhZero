"""Tests for federated learning components.

Validates FederatedClient, FedAvg, FedProx, GaussianMechanism,
PrivacyAccountant, and SecureAggregation.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset

from swachhzero.models.federated.client import ClientConfig, FederatedClient
from swachhzero.models.federated.strategies import (
    ClientUpdate,
    FedAvg,
    FedProx,
    _make_update,
)
from swachhzero.models.federated.privacy import (
    GaussianMechanism,
    LaplaceMechanism,
    PrivacyAccountant,
    SecureAggregation,
)


# ---------------------------------------------------------------------------
# Simple model for testing
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    def __init__(self, in_dim: int = 4, out_dim: int = 3) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def _make_dataset(n: int = 50, in_dim: int = 4, num_classes: int = 3):
    x = torch.randn(n, in_dim)
    y = torch.randint(0, num_classes, (n,))
    return TensorDataset(x, y)


# ---------------------------------------------------------------------------
# FederatedClient
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFederatedClient:
    def test_train_local_produces_parameters(self) -> None:
        model = _TinyModel()
        dataset = _make_dataset(n=30)
        config = ClientConfig(client_id="c1", local_epochs=1, local_batch_size=10)
        client = FederatedClient(config, model, dataset)

        global_params = {k: v.clone() for k, v in model.state_dict().items()}
        local_params, num_samples, metrics = client.train_local(global_params)

        assert isinstance(local_params, dict)
        assert num_samples == 30
        assert "loss" in metrics
        assert "accuracy" in metrics
        assert metrics["loss"] >= 0.0

    def test_client_id(self) -> None:
        config = ClientConfig(client_id="test_node")
        client = FederatedClient(config, _TinyModel())
        assert client.client_id == "test_node"

    def test_no_data_raises(self) -> None:
        config = ClientConfig(client_id="empty")
        client = FederatedClient(config, _TinyModel())
        with pytest.raises(RuntimeError, match="no local data"):
            client.train_local({k: v for k, v in _TinyModel().state_dict().items()})


# ---------------------------------------------------------------------------
# FedAvg
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFedAvg:
    def test_weighted_averaging(self) -> None:
        strategy = FedAvg()
        params_a = {"w": torch.tensor([1.0, 2.0])}
        params_b = {"w": torch.tensor([3.0, 4.0])}

        update_a = _make_update("a", params_a, num_samples=10)
        update_b = _make_update("b", params_b, num_samples=30)

        result = strategy.aggregate([update_a, update_b])
        # Expected: (10/40)*[1,2] + (30/40)*[3,4] = [0.25+2.25, 0.5+3.0] = [2.5, 3.5]
        expected = torch.tensor([2.5, 3.5])
        torch.testing.assert_close(result["w"], expected)

    def test_equal_weights(self) -> None:
        strategy = FedAvg()
        params_a = {"w": torch.tensor([2.0])}
        params_b = {"w": torch.tensor([4.0])}

        update_a = _make_update("a", params_a, num_samples=10)
        update_b = _make_update("b", params_b, num_samples=10)

        result = strategy.aggregate([update_a, update_b])
        assert result["w"].item() == pytest.approx(3.0)

    def test_empty_raises(self) -> None:
        strategy = FedAvg()
        with pytest.raises(ValueError, match="at least one"):
            strategy.aggregate([])


# ---------------------------------------------------------------------------
# FedProx
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFedProx:
    def test_aggregation_same_as_fedavg(self) -> None:
        strategy = FedProx(mu=0.01)
        params = {"w": torch.tensor([5.0])}
        update = _make_update("a", params, num_samples=10)
        result = strategy.aggregate([update])
        torch.testing.assert_close(result["w"], torch.tensor([5.0]))

    def test_mu_stored(self) -> None:
        strategy = FedProx(mu=0.05)
        assert strategy.mu == 0.05


# ---------------------------------------------------------------------------
# GaussianMechanism
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestGaussianMechanism:
    def test_noise_scale(self) -> None:
        mech = GaussianMechanism()
        sigma = mech.get_noise_scale(sensitivity=1.0, epsilon=1.0, delta=1e-5)
        assert sigma > 0.0
        # sigma = sqrt(2*ln(1.25/1e-5)) / 1.0 ≈ 4.74
        assert 4.0 < sigma < 5.5

    def test_add_noise_changes_tensor(self) -> None:
        mech = GaussianMechanism()
        t = torch.zeros(100)
        noised = mech.add_noise(t, sensitivity=1.0, epsilon=1.0, delta=1e-5)
        # Noise should make it non-zero
        assert noised.abs().mean().item() > 0.1

    def test_higher_epsilon_less_noise(self) -> None:
        mech = GaussianMechanism()
        sigma_low_eps = mech.get_noise_scale(1.0, epsilon=0.1, delta=1e-5)
        sigma_high_eps = mech.get_noise_scale(1.0, epsilon=10.0, delta=1e-5)
        assert sigma_low_eps > sigma_high_eps

    def test_invalid_epsilon_raises(self) -> None:
        mech = GaussianMechanism()
        with pytest.raises(ValueError, match="epsilon"):
            mech.get_noise_scale(1.0, epsilon=0.0)


# ---------------------------------------------------------------------------
# PrivacyAccountant
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPrivacyAccountant:
    def test_budget_tracking(self) -> None:
        accountant = PrivacyAccountant(target_epsilon=10.0, target_delta=1e-5)
        eps_after = accountant.step(noise_multiplier=1.0, sample_rate=1.0)
        assert eps_after > 0.0
        assert accountant.num_steps == 1

    def test_budget_increases_with_steps(self) -> None:
        accountant = PrivacyAccountant(target_epsilon=10.0, target_delta=1e-5)
        eps1 = accountant.step(noise_multiplier=1.0, sample_rate=1.0)
        eps2 = accountant.step(noise_multiplier=1.0, sample_rate=1.0)
        assert eps2 > eps1

    def test_budget_remaining(self) -> None:
        accountant = PrivacyAccountant(target_epsilon=10.0, target_delta=1e-5)
        remaining = accountant.budget_remaining()
        assert remaining > 0.0
        assert remaining <= 10.0

    def test_exhaustion_detection(self) -> None:
        accountant = PrivacyAccountant(target_epsilon=0.01, target_delta=1e-5)
        for _ in range(100):
            accountant.step(noise_multiplier=0.1, sample_rate=1.0)
        assert accountant.is_budget_exhausted is True


# ---------------------------------------------------------------------------
# SecureAggregation
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSecureAggregation:
    def test_mask_generation_cancellation(self) -> None:
        """Sum of all masks for each parameter should be approximately zero."""
        sa = SecureAggregation(seed=42)
        client_ids = ["alice", "bob", "carol"]
        shapes = {"w": (4,), "b": (2,)}

        masks = sa.generate_masks(client_ids, shapes)

        for param_key in shapes:
            mask_sum = sum(masks[cid][param_key] for cid in client_ids)
            assert torch.allclose(mask_sum, torch.zeros(shapes[param_key]), atol=1e-5)

    def test_apply_and_aggregate_recovers_params(self) -> None:
        sa = SecureAggregation(seed=42)
        client_ids = ["alice", "bob"]
        shapes = {"w": (3,)}

        masks = sa.generate_masks(client_ids, shapes)
        params_a = {"w": torch.tensor([1.0, 2.0, 3.0])}
        params_b = {"w": torch.tensor([5.0, 6.0, 7.0])}

        masked_a = sa.apply_mask(params_a, masks["alice"])
        masked_b = sa.apply_mask(params_b, masks["bob"])

        result = sa.aggregate_with_masks(
            {"alice": masked_a, "bob": masked_b},
        )
        # Equal weight average: (1+5)/2=3, (2+6)/2=4, (3+7)/2=5
        expected = torch.tensor([3.0, 4.0, 5.0])
        torch.testing.assert_close(result["w"], expected, atol=1e-4, rtol=1e-4)

    def test_pair_seed_order_invariant(self) -> None:
        sa = SecureAggregation(seed=123)
        s1 = sa._pair_seed("alice", "bob")
        s2 = sa._pair_seed("bob", "alice")
        assert s1 == s2
