"""Tests for RL components.

Validates ClimateEnvironment, PolicyNetwork, ValueNetwork,
ReplayBuffer, SACAgent, MultiObjectiveReward, and SafetyConstrainedReward.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from swachhzero.models.rl.environment import ClimateEnvironment, ClimateScenario
from swachhzero.models.rl.policy import (
    PolicyNetwork,
    QNetwork,
    ReplayBuffer,
    SACAgent,
    SACConfig,
    ValueNetwork,
)
from swachhzero.models.rl.rewards import (
    BiodiversityReward,
    ClimateReward,
    EconomicReward,
    MultiObjectiveReward,
    SafetyConstrainedReward,
)


# ---------------------------------------------------------------------------
# ClimateEnvironment
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestClimateEnvironment:
    def test_reset_returns_observation(self) -> None:
        env = ClimateEnvironment(max_steps=10, seed=42)
        obs, info = env.reset()
        assert obs.shape == (ClimateEnvironment.STATE_DIM,)
        assert isinstance(info, dict)
        assert "step" in info

    def test_step_returns_correct_tuple(self) -> None:
        env = ClimateEnvironment(max_steps=10, seed=42)
        env.reset()
        action = np.zeros(ClimateEnvironment.ACTION_DIM, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.shape == (ClimateEnvironment.STATE_DIM,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)

    def test_episode_truncates_at_max_steps(self) -> None:
        env = ClimateEnvironment(max_steps=5, seed=42)
        env.reset()
        for _ in range(5):
            action = env.action_space.sample(env._rng)
            obs, reward, terminated, truncated, info = env.step(action)
        assert truncated is True

    def test_step_after_done_raises(self) -> None:
        env = ClimateEnvironment(max_steps=1, seed=42)
        env.reset()
        env.step(np.zeros(5, dtype=np.float32))
        with pytest.raises(RuntimeError, match="reset"):
            env.step(np.zeros(5, dtype=np.float32))

    def test_observation_space_contains_reset_obs(self) -> None:
        env = ClimateEnvironment(seed=42)
        obs, _ = env.reset()
        assert env.observation_space.contains(obs)


# ---------------------------------------------------------------------------
# PolicyNetwork
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPolicyNetwork:
    def test_sample_produces_valid_actions(self) -> None:
        policy = PolicyNetwork(state_dim=8, action_dim=5, hidden_dims=[32, 32])
        state = torch.randn(4, 8)
        action, log_prob = policy.sample(state)
        assert action.shape == (4, 5)
        assert log_prob.shape == (4, 1)
        # Tanh-squashed: actions should be in (-1, 1)
        assert action.abs().max().item() < 1.0 + 1e-5

    def test_forward_returns_mean_logstd(self) -> None:
        policy = PolicyNetwork(state_dim=8, action_dim=5, hidden_dims=[16])
        state = torch.randn(2, 8)
        mean, log_std = policy(state)
        assert mean.shape == (2, 5)
        assert log_std.shape == (2, 5)


# ---------------------------------------------------------------------------
# ValueNetwork
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestValueNetwork:
    def test_forward_pass(self) -> None:
        vn = ValueNetwork(state_dim=8, hidden_dims=[32, 32])
        state = torch.randn(3, 8)
        value = vn(state)
        assert value.shape == (3, 1)


# ---------------------------------------------------------------------------
# ReplayBuffer
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestReplayBuffer:
    def test_add_and_sample(self) -> None:
        buf = ReplayBuffer(capacity=100, state_dim=4, action_dim=2)
        for i in range(50):
            buf.add(
                state=np.ones(4) * i,
                action=np.ones(2) * i,
                reward=float(i),
                next_state=np.ones(4) * (i + 1),
                done=(i == 49),
            )
        assert len(buf) == 50
        batch = buf.sample(16)
        assert batch["states"].shape == (16, 4)
        assert batch["actions"].shape == (16, 2)
        assert batch["rewards"].shape == (16, 1)

    def test_circular_overwrite(self) -> None:
        buf = ReplayBuffer(capacity=10, state_dim=2, action_dim=1)
        for i in range(20):
            buf.add(np.ones(2), np.ones(1), 0.0, np.ones(2), False)
        assert len(buf) == 10  # capacity, not 20


# ---------------------------------------------------------------------------
# SACAgent
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSACAgent:
    def test_select_action_shape(self) -> None:
        agent = SACAgent(
            state_dim=8, action_dim=5,
            config=SACConfig(hidden_dims=[16, 16], warmup_steps=0),
        )
        state = np.random.randn(8).astype(np.float32)
        action = agent.select_action(state)
        assert action.shape == (5,)

    def test_warmup_random_actions(self) -> None:
        agent = SACAgent(
            state_dim=8, action_dim=5,
            config=SACConfig(hidden_dims=[16], warmup_steps=100),
        )
        state = np.zeros(8, dtype=np.float32)
        action = agent.select_action(state)
        assert action.shape == (5,)
        # During warmup, actions are random uniform in [-1, 1]
        assert np.all(action >= -1.0) and np.all(action <= 1.0)

    def test_deterministic_action(self) -> None:
        agent = SACAgent(
            state_dim=4, action_dim=2,
            config=SACConfig(hidden_dims=[16], warmup_steps=0),
        )
        state = np.random.randn(4).astype(np.float32)
        a1 = agent.select_action(state, deterministic=True)
        a2 = agent.select_action(state, deterministic=True)
        np.testing.assert_array_equal(a1, a2)


# ---------------------------------------------------------------------------
# MultiObjectiveReward
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestMultiObjectiveReward:
    def test_computation(self) -> None:
        mo = MultiObjectiveReward([
            ClimateReward(weight=1.0),
            EconomicReward(weight=0.5),
        ])
        state = np.array([1.2, 420, 0.15, 12000, 0.31, 8.07, 8.0, 580], dtype=np.float32)
        action = np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32)
        next_state = np.array([1.3, 419, 0.17, 12200, 0.32, 8.06, 8.01, 582], dtype=np.float32)

        total, breakdown = mo.compute(state, action, next_state)
        assert isinstance(total, float)
        assert "climate" in breakdown
        assert "economic" in breakdown
        assert "total" in breakdown

    def test_set_weights(self) -> None:
        mo = MultiObjectiveReward([
            ClimateReward(weight=1.0),
            EconomicReward(weight=1.0),
        ])
        mo.set_weights({"climate": 2.0, "economic": 0.1})
        assert mo.components[0].weight == 2.0
        assert mo.components[1].weight == 0.1

    def test_add_component(self) -> None:
        mo = MultiObjectiveReward()
        ret = mo.add_component(ClimateReward())
        assert ret is mo
        assert len(mo.components) == 1


# ---------------------------------------------------------------------------
# SafetyConstrainedReward
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSafetyConstrainedReward:
    def test_lagrangian_penalty(self) -> None:
        mo = MultiObjectiveReward([ClimateReward(weight=1.0)])
        scr = SafetyConstrainedReward(mo, initial_lambda=1.0, lambda_lr=0.01)
        scr.add_constraint(
            "max_temp",
            fn=lambda s, a, ns, i: float(ns[0]),
            threshold=1.5,
            direction="max",
        )
        state = np.array([1.2, 420, 0.15, 12000, 0.31, 8.07, 8.0, 580], dtype=np.float32)
        action = np.zeros(5, dtype=np.float32)
        # next_state with temp=2.0 > threshold 1.5 → violation
        next_state = np.array([2.0, 418, 0.16, 12100, 0.31, 8.06, 8.01, 581], dtype=np.float32)

        total, breakdown = scr.compute(state, action, next_state)
        assert breakdown["constraint_max_temp_violation"] > 0.0
        assert breakdown["constraint_max_temp_penalty"] > 0.0

    def test_no_violation(self) -> None:
        mo = MultiObjectiveReward([ClimateReward(weight=1.0)])
        scr = SafetyConstrainedReward(mo, initial_lambda=1.0)
        scr.add_constraint(
            "max_temp",
            fn=lambda s, a, ns, i: float(ns[0]),
            threshold=5.0,
            direction="max",
        )
        state = np.array([1.0, 420, 0.15, 12000, 0.31, 8.07, 8.0, 580], dtype=np.float32)
        action = np.zeros(5, dtype=np.float32)
        next_state = np.array([1.1, 419, 0.16, 12100, 0.31, 8.06, 8.01, 581], dtype=np.float32)

        _, breakdown = scr.compute(state, action, next_state)
        assert breakdown["constraint_max_temp_violation"] == 0.0

    def test_lambda_updates(self) -> None:
        mo = MultiObjectiveReward([ClimateReward(weight=1.0)])
        scr = SafetyConstrainedReward(mo, initial_lambda=1.0, lambda_lr=0.1)
        scr.add_constraint(
            "max_temp",
            fn=lambda s, a, ns, i: float(ns[0]),
            threshold=1.5,
            direction="max",
        )
        state = np.array([1.2, 420, 0.15, 12000, 0.31, 8.07, 8.0, 580], dtype=np.float32)
        action = np.zeros(5, dtype=np.float32)
        next_state = np.array([3.0, 418, 0.16, 12100, 0.31, 8.06, 8.01, 581], dtype=np.float32)

        lambda_before = scr.lambdas["max_temp"]
        scr.compute(state, action, next_state)
        lambda_after = scr.lambdas["max_temp"]
        assert lambda_after > lambda_before
