"""Multi-objective reward functions for environmental RL.

Provides configurable, composable reward shaping that balances
ecological, economic, social, and safety objectives for policy
optimisation in planetary simulation environments.

Classes
-------
* :class:`RewardComponent` — abstract base for a single reward term
* :class:`ClimateReward` — penalises warming, rewards CO₂ reduction
* :class:`EconomicReward` — rewards GDP growth, penalises inequality
* :class:`BiodiversityReward` — rewards forest cover & biodiversity
* :class:`EquityReward` — penalises disproportionate impact
* :class:`MultiObjectiveReward` — weighted-sum combiner with Pareto tracking
* :class:`SafetyConstrainedReward` — Lagrangian-relaxation safety wrapper
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import torch

from swachhzero.core.logging import get_logger

__all__ = [
    "RewardComponent",
    "ClimateReward",
    "EconomicReward",
    "BiodiversityReward",
    "EquityReward",
    "MultiObjectiveReward",
    "SafetyConstrainedReward",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class RewardComponent(ABC):
    """A single component of the multi-objective reward.

    Sub-classes must implement :pymeth:`compute` and expose a
    human-readable :pyattr:`name`.
    """

    def __init__(self, weight: float = 1.0) -> None:
        self.weight = weight

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier."""

    @abstractmethod
    def compute(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> float:
        """Return a scalar reward value for the latest transition."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}(weight={self.weight})"


# ---------------------------------------------------------------------------
# Climate reward
# ---------------------------------------------------------------------------

class ClimateReward(RewardComponent):
    """Penalises warming above a target, rewards CO₂ reduction.

    Expected state layout (from :class:`ClimateEnvironment`):
    ``[temp_anomaly, co2, renewable, gdp, forest, ph, pop, energy]``

    Parameters
    ----------
    target_temp:
        Temperature anomaly target (°C). Default 1.5.
    temp_penalty_scale:
        Quadratic penalty multiplier for exceeding *target_temp*.
    co2_reward_scale:
        Scale for year-over-year CO₂ change reward.
    smoothness_penalty:
        Penalty for abrupt action changes (L2 on action).
    """

    def __init__(
        self,
        target_temp: float = 1.5,
        temp_penalty_scale: float = 2.0,
        co2_reward_scale: float = 0.01,
        smoothness_penalty: float = 0.1,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.target_temp = target_temp
        self.temp_penalty_scale = temp_penalty_scale
        self.co2_reward_scale = co2_reward_scale
        self.smoothness_penalty = smoothness_penalty
        self._prev_action: np.ndarray | None = None

    @property
    def name(self) -> str:
        return "climate"

    def compute(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> float:
        temp = float(next_state[0])
        co2_prev = float(state[1])
        co2_now = float(next_state[1])

        # quadratic penalty for exceeding target
        overshoot = max(temp - self.target_temp, 0.0)
        temp_pen = -self.temp_penalty_scale * overshoot ** 2

        # reward for CO₂ reduction
        co2_delta = self.co2_reward_scale * (co2_prev - co2_now)

        # smoothness
        smooth = 0.0
        if self._prev_action is not None:
            smooth = -self.smoothness_penalty * float(
                np.sum((action - self._prev_action) ** 2)
            )
        self._prev_action = action.copy()

        return float(temp_pen + co2_delta + smooth)


# ---------------------------------------------------------------------------
# Economic reward
# ---------------------------------------------------------------------------

class EconomicReward(RewardComponent):
    """Rewards GDP growth and penalises inequality proxy.

    Expected state layout:
    ``[temp_anomaly, co2, renewable, gdp, forest, ph, pop, energy]``

    The Gini-coefficient proxy is computed as the variance of the
    action vector (how unevenly policy effort is distributed).
    """

    def __init__(
        self,
        gdp_reward_scale: float = 0.1,
        inequality_penalty: float = 0.5,
        policy_cost_penalty: float = 0.2,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.gdp_reward_scale = gdp_reward_scale
        self.inequality_penalty = inequality_penalty
        self.policy_cost_penalty = policy_cost_penalty

    @property
    def name(self) -> str:
        return "economic"

    def compute(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> float:
        gdp_prev = float(state[3])
        gdp_now = float(next_state[3])
        carbon_tax = float(action[0]) if len(action) > 0 else 0.0

        # GDP growth reward
        growth = (gdp_now - gdp_prev) / max(abs(gdp_prev), 1.0)
        gdp_r = self.gdp_reward_scale * growth

        # inequality proxy (action-distribution variance → prefer balanced effort)
        gini_proxy = float(np.var(action))
        ineq_pen = -self.inequality_penalty * gini_proxy

        # policy cost of carbon tax
        cost_pen = -self.policy_cost_penalty * carbon_tax ** 2

        return float(gdp_r + ineq_pen + cost_pen)


# ---------------------------------------------------------------------------
# Biodiversity reward
# ---------------------------------------------------------------------------

class BiodiversityReward(RewardComponent):
    """Rewards forest-cover increase and biodiversity indicators.

    Expected state layout:
    ``[temp_anomaly, co2, renewable, gdp, forest, ph, pop, energy]``
    """

    def __init__(
        self,
        forest_reward_scale: float = 5.0,
        biodiversity_loss_penalty: float = 2.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.forest_reward_scale = forest_reward_scale
        self.biodiversity_loss_penalty = biodiversity_loss_penalty

    @property
    def name(self) -> str:
        return "biodiversity"

    def compute(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> float:
        forest_prev = float(state[4])
        forest_now = float(next_state[4])
        temp = float(next_state[0])
        ocean_ph = float(next_state[5])

        # reward for forest increase
        forest_r = self.forest_reward_scale * (forest_now - forest_prev)

        # biodiversity loss indicator: high temp + low pH → loss
        biodiv_stress = max(temp - 2.0, 0.0) * 0.5 + max(8.1 - ocean_ph, 0.0) * 3.0
        biodiv_pen = -self.biodiversity_loss_penalty * biodiv_stress

        # reforestation action bonus (action[2])
        reforest_bonus = 0.5 * float(action[2]) if len(action) > 2 else 0.0

        return float(forest_r + biodiv_pen + reforest_bonus)


# ---------------------------------------------------------------------------
# Equity reward
# ---------------------------------------------------------------------------

class EquityReward(RewardComponent):
    """Penalises disproportionate impact on vulnerable populations.

    Uses GDP per-capita as a proxy for vulnerability and penalises
    when warming impacts are borne by lower-GDP states.
    """

    def __init__(
        self,
        vulnerability_scale: float = 1.0,
        equitable_distribution_bonus: float = 0.5,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight)
        self.vulnerability_scale = vulnerability_scale
        self.equitable_distribution_bonus = equitable_distribution_bonus

    @property
    def name(self) -> str:
        return "equity"

    def compute(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> float:
        temp = float(next_state[0])
        gdp = float(next_state[3])
        adaptation = float(action[4]) if len(action) > 4 else 0.0

        # vulnerability index: damage increases inversely with GDP
        vulnerability = max(temp - 1.5, 0.0) / max(gdp / 10_000.0, 0.1)
        vuln_pen = -self.vulnerability_scale * vulnerability

        # equitable distribution: reward balanced resource allocation
        action_std = float(np.std(action))
        equity_bonus = self.equitable_distribution_bonus * (1.0 - action_std)

        # adaptation targeting bonus
        adapt_bonus = 0.3 * adaptation * max(temp - 1.5, 0.0)

        return float(vuln_pen + equity_bonus + adapt_bonus)


# ---------------------------------------------------------------------------
# Multi-objective combiner
# ---------------------------------------------------------------------------

class MultiObjectiveReward:
    """Combines multiple :class:`RewardComponent` instances via weighted sum.

    Tracks Pareto-optimal points across evaluations for analysis.

    Parameters
    ----------
    components:
        Reward components to combine.
    """

    def __init__(self, components: list[RewardComponent] | None = None) -> None:
        self.components: list[RewardComponent] = components or []
        self._pareto_archive: list[dict[str, float]] = []
        logger.info(
            "multi_objective_reward_init",
            num_components=len(self.components),
        )

    def add_component(self, component: RewardComponent) -> MultiObjectiveReward:
        """Append a reward component (returns self for chaining)."""
        self.components.append(component)
        return self

    def set_weights(self, weights: dict[str, float]) -> None:
        """Dynamically adjust component weights by name.

        Parameters
        ----------
        weights:
            Mapping of component name → new weight.
        """
        name_map = {c.name: c for c in self.components}
        for name, w in weights.items():
            if name in name_map:
                name_map[name].weight = w

    def compute(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Compute the composite reward.

        Returns
        -------
        total : float
            Weighted sum of all components.
        breakdown : dict
            Per-component (unweighted) and per-component (weighted) values.
        """
        breakdown: dict[str, float] = {}
        total = 0.0
        for comp in self.components:
            raw = comp.compute(state, action, next_state, info)
            weighted = raw * comp.weight
            breakdown[comp.name] = raw
            breakdown[f"{comp.name}_weighted"] = weighted
            total += weighted
        breakdown["total"] = total

        # archive for Pareto analysis
        self._pareto_archive.append(
            {c.name: breakdown[c.name] for c in self.components}
        )
        return total, breakdown

    # -- Pareto analysis -----------------------------------------------------

    @staticmethod
    def _dominates(a: dict[str, float], b: dict[str, float]) -> bool:
        """Return True if *a* Pareto-dominates *b* (all ≥, at least one >)."""
        keys = a.keys()
        at_least_one_better = False
        for k in keys:
            if a[k] < b[k]:
                return False
            if a[k] > b[k]:
                at_least_one_better = True
        return at_least_one_better

    def pareto_front(
        self, reward_history: list[dict[str, float]] | None = None
    ) -> list[dict[str, float]]:
        """Compute the Pareto front from the internal archive or supplied history.

        Parameters
        ----------
        reward_history:
            External history; uses internal archive if ``None``.

        Returns
        -------
        front : list[dict]
            Non-dominated reward configurations.
        """
        archive = reward_history if reward_history is not None else self._pareto_archive
        if not archive:
            return []
        front: list[dict[str, float]] = []
        for candidate in archive:
            dominated = False
            for other in archive:
                if other is candidate:
                    continue
                if self._dominates(other, candidate):
                    dominated = True
                    break
            if not dominated:
                front.append(candidate)
        return front


# ---------------------------------------------------------------------------
# Safety-constrained reward (Lagrangian relaxation)
# ---------------------------------------------------------------------------

class SafetyConstrainedReward:
    """Wraps a :class:`MultiObjectiveReward` with hard safety constraints.

    Uses **Lagrangian relaxation** — learnable multipliers penalise
    constraint violations so the agent learns to respect hard limits
    (e.g., temperature must not exceed 3 °C).

    Parameters
    ----------
    base_reward:
        The underlying multi-objective reward.
    constraints:
        Mapping of constraint name → ``(fn, threshold, direction)``
        where *fn* takes ``(state, action, next_state, info)`` → float,
        *threshold* is the limit, and *direction* is ``"max"`` or ``"min"``.
    initial_lambda:
        Starting value for Lagrange multipliers.
    lambda_lr:
        Learning rate for multiplier updates.
    """

    def __init__(
        self,
        base_reward: MultiObjectiveReward,
        constraints: dict[str, tuple[Any, float, str]] | None = None,
        initial_lambda: float = 1.0,
        lambda_lr: float = 0.01,
    ) -> None:
        self.base_reward = base_reward
        self.constraints: dict[str, tuple[Any, float, str]] = constraints or {}
        self.lambda_lr = lambda_lr
        # learnable Lagrange multipliers (one per constraint)
        self.lambdas: dict[str, float] = {
            name: initial_lambda for name in self.constraints
        }
        logger.info(
            "safety_constrained_reward_init",
            num_constraints=len(self.constraints),
        )

    def add_constraint(
        self,
        name: str,
        fn: Any,
        threshold: float,
        direction: str = "max",
    ) -> None:
        """Register a new safety constraint.

        Parameters
        ----------
        name:
            Constraint identifier.
        fn:
            Callable ``(state, action, next_state, info) → float``.
        threshold:
            Constraint limit.
        direction:
            ``"max"`` means ``fn(…) ≤ threshold``; ``"min"`` means
            ``fn(…) ≥ threshold``.
        """
        self.constraints[name] = (fn, threshold, direction)
        self.lambdas[name] = self.lambdas.get(name, 1.0)

    def compute(
        self,
        state: np.ndarray,
        action: np.ndarray,
        next_state: np.ndarray,
        info: dict[str, Any] | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Compute reward with Lagrangian penalty for constraint violations.

        Returns
        -------
        total : float
        breakdown : dict
            Includes base breakdown plus ``constraint_<name>`` entries.
        """
        total, breakdown = self.base_reward.compute(state, action, next_state, info)

        for name, (fn, threshold, direction) in self.constraints.items():
            value = fn(state, action, next_state, info)
            if direction == "max":
                violation = max(value - threshold, 0.0)
            else:
                violation = max(threshold - value, 0.0)

            lam = self.lambdas[name]
            penalty = lam * violation
            total -= penalty

            breakdown[f"constraint_{name}_value"] = value
            breakdown[f"constraint_{name}_violation"] = violation
            breakdown[f"constraint_{name}_penalty"] = penalty

            # dual ascent update for Lagrange multiplier
            self.lambdas[name] = max(lam + self.lambda_lr * violation, 0.0)

        breakdown["total"] = total
        breakdown["constraints_satisfied"] = all(
            breakdown.get(f"constraint_{n}_violation", 0.0) <= 0.0
            for n in self.constraints
        )
        return total, breakdown


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def build_climate_reward(
    weights: dict[str, float] | None = None,
    temp_limit: float = 3.0,
    gdp_floor: float = 5_000.0,
) -> SafetyConstrainedReward:
    """Build a default climate-policy reward with safety constraints.

    Parameters
    ----------
    weights:
        Optional overrides for component weights.
    temp_limit:
        Hard upper bound on temperature anomaly (°C).
    gdp_floor:
        Minimum acceptable GDP per capita.

    Returns
    -------
    SafetyConstrainedReward
    """
    defaults = {"climate": 1.0, "economic": 0.5, "biodiversity": 0.8, "equity": 0.6}
    if weights:
        defaults.update(weights)

    mo = MultiObjectiveReward([
        ClimateReward(weight=defaults["climate"]),
        EconomicReward(weight=defaults["economic"]),
        BiodiversityReward(weight=defaults["biodiversity"]),
        EquityReward(weight=defaults["equity"]),
    ])

    scr = SafetyConstrainedReward(mo)
    scr.add_constraint(
        "max_temperature",
        fn=lambda s, a, ns, i: float(ns[0]),
        threshold=temp_limit,
        direction="max",
    )
    scr.add_constraint(
        "min_gdp",
        fn=lambda s, a, ns, i: float(ns[3]),
        threshold=gdp_floor,
        direction="min",
    )
    return scr
