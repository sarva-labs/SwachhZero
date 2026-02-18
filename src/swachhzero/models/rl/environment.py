"""Simulation environments for RL-based policy optimization.

Provides Gym-like (no gym dependency) environment wrappers for
climate, water-management, and urban-planning scenario simulation.
Each environment follows the standard ``reset`` / ``step`` API and
carries its own simplified dynamics so agents can train end-to-end.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from swachhzero.core.logging import get_logger

__all__ = [
    "PlanetaryEnvironment",
    "ClimateEnvironment",
    "WaterManagementEnvironment",
    "UrbanPlanningEnvironment",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Space descriptors (lightweight, no gym dependency)
# ---------------------------------------------------------------------------

@dataclass
class SpaceDescriptor:
    """Describes an observation or action space without gym dependency."""

    shape: tuple[int, ...]
    low: np.ndarray | None = None
    high: np.ndarray | None = None
    dtype: str = "float32"

    def sample(self, rng: np.random.Generator | None = None) -> np.ndarray:
        """Draw a uniform random sample within bounds."""
        _rng = rng or np.random.default_rng()
        lo = self.low if self.low is not None else np.zeros(self.shape, dtype=self.dtype)
        hi = self.high if self.high is not None else np.ones(self.shape, dtype=self.dtype)
        return _rng.uniform(lo, hi).astype(self.dtype)

    def contains(self, x: np.ndarray) -> bool:
        """Check whether *x* lies within bounds."""
        if x.shape != self.shape:
            return False
        if self.low is not None and np.any(x < self.low):
            return False
        if self.high is not None and np.any(x > self.high):
            return False
        return True


# ---------------------------------------------------------------------------
# Base environment
# ---------------------------------------------------------------------------

class PlanetaryEnvironment(ABC):
    """Abstract base environment (Gym-like interface, no gym dependency).

    Sub-classes must override :pymeth:`_get_obs`, :pymeth:`_compute_reward`,
    and :pymeth:`_transition` to define domain-specific dynamics.
    """

    def __init__(
        self,
        max_steps: int = 100,
        config: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        self.max_steps = max_steps
        self.config = config or {}
        self._step_count: int = 0
        self._done: bool = False
        self._rng = np.random.default_rng(seed)
        self.observation_space: SpaceDescriptor | None = None
        self.action_space: SpaceDescriptor | None = None
        logger.info("planetary_env_init", cls=type(self).__name__, max_steps=max_steps)

    # -- public API ----------------------------------------------------------

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the environment and return ``(observation, info)``."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._done = False
        self._reset_state()
        obs = self._get_obs()
        return obs, self._info()

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute *action* and return ``(obs, reward, terminated, truncated, info)``."""
        if self._done:
            raise RuntimeError("Episode finished — call reset() first.")
        action = np.asarray(action, dtype=np.float32)
        prev_obs = self._get_obs()
        self._transition(action)
        self._step_count += 1
        obs = self._get_obs()
        reward = self._compute_reward(prev_obs, action, obs)
        terminated = self._is_terminated()
        truncated = self._step_count >= self.max_steps
        self._done = terminated or truncated
        info = self._info()
        info["reward_components"] = getattr(self, "_last_reward_breakdown", {})
        return obs, float(reward), terminated, truncated, info

    def render(self) -> dict[str, Any]:
        """Return a JSON-serialisable snapshot of the current state."""
        return {"step": self._step_count, "state": self._get_obs().tolist()}

    # -- hooks for sub-classes -----------------------------------------------

    @abstractmethod
    def _reset_state(self) -> None:
        """Reset internal state variables."""

    @abstractmethod
    def _get_obs(self) -> np.ndarray:
        """Return current observation vector."""

    @abstractmethod
    def _transition(self, action: np.ndarray) -> None:
        """Apply action and advance internal state by one step."""

    @abstractmethod
    def _compute_reward(
        self, prev_obs: np.ndarray, action: np.ndarray, obs: np.ndarray
    ) -> float:
        """Compute scalar reward for the latest transition."""

    def _is_terminated(self) -> bool:  # noqa: PLR6301
        """Override to add early-termination logic."""
        return False

    def _info(self) -> dict[str, Any]:
        """Extra info dict (override to enrich)."""
        return {"step": self._step_count}


# ---------------------------------------------------------------------------
# Climate-economy environment (DICE-inspired)
# ---------------------------------------------------------------------------

@dataclass
class ClimateScenario:
    """Initial conditions and scenario parameters for :class:`ClimateEnvironment`."""

    # initial state (year 2025 baseline)
    temperature_anomaly: float = 1.2        # °C above pre-industrial
    co2_concentration: float = 420.0        # ppm
    renewable_fraction: float = 0.15        # 0-1
    gdp_per_capita: float = 12_000.0        # USD (global avg)
    forest_cover: float = 0.31              # fraction of land area
    ocean_ph: float = 8.07
    population: float = 8.0                 # billions
    energy_demand: float = 580.0            # EJ / yr

    # physical constants / tunable knobs
    climate_sensitivity: float = 3.0        # °C per doubling of CO2
    co2_half_life: float = 100.0            # years (simplified)
    baseline_emissions: float = 40.0        # GtCO2 / yr at step 0
    gdp_growth_base: float = 0.02           # 2 % / yr baseline
    damage_coeff: float = 0.0023            # Nordhaus quadratic damage
    policy_cost_coeff: float = 0.05
    population_growth_rate: float = 0.008   # per year, declining


class ClimateEnvironment(PlanetaryEnvironment):
    """Climate-economy policy simulation (DICE-inspired).

    **State** (8-d): temperature anomaly, CO₂ concentration,
    renewable fraction, GDP per capita, forest cover, ocean pH,
    population, energy demand.

    **Action** (5-d, continuous 0-1): carbon tax rate, renewable
    investment, reforestation rate, efficiency policy, adaptation budget.

    **Episode**: 100 steps × 1 year = 2025-2125.
    """

    STATE_DIM = 8
    ACTION_DIM = 5
    STATE_NAMES = [
        "temperature_anomaly", "co2_concentration", "renewable_fraction",
        "gdp_per_capita", "forest_cover", "ocean_ph", "population",
        "energy_demand",
    ]
    ACTION_NAMES = [
        "carbon_tax_rate", "renewable_investment", "reforestation_rate",
        "efficiency_policy", "adaptation_budget",
    ]

    def __init__(
        self,
        scenario: ClimateScenario | None = None,
        max_steps: int = 100,
        config: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(max_steps=max_steps, config=config, seed=seed)
        self.scenario = scenario or ClimateScenario()
        self._state = np.zeros(self.STATE_DIM, dtype=np.float32)
        self._prev_action: np.ndarray | None = None

        self.observation_space = SpaceDescriptor(
            shape=(self.STATE_DIM,),
            low=np.array([0, 200, 0, 0, 0, 7.5, 0, 0], dtype=np.float32),
            high=np.array([10, 1200, 1, 100_000, 1, 8.5, 15, 2000], dtype=np.float32),
        )
        self.action_space = SpaceDescriptor(
            shape=(self.ACTION_DIM,),
            low=np.zeros(self.ACTION_DIM, dtype=np.float32),
            high=np.ones(self.ACTION_DIM, dtype=np.float32),
        )
        logger.info("climate_env_initialized", max_steps=max_steps)

    # -- internal hooks ------------------------------------------------------

    def _reset_state(self) -> None:
        s = self.scenario
        self._state = np.array([
            s.temperature_anomaly, s.co2_concentration, s.renewable_fraction,
            s.gdp_per_capita, s.forest_cover, s.ocean_ph,
            s.population, s.energy_demand,
        ], dtype=np.float32)
        self._prev_action = None

    def _get_obs(self) -> np.ndarray:
        return self._state.copy()

    def _transition(self, action: np.ndarray) -> None:
        """Simplified one-year climate-economy transition."""
        a = np.clip(action, 0.0, 1.0)
        s = self.scenario
        (
            temp, co2, ren, gdp, forest, ph, pop, energy
        ) = self._state

        carbon_tax = a[0]
        ren_invest = a[1]
        reforest = a[2]
        efficiency = a[3]
        adaptation = a[4]

        # --- emissions pathway ---
        emission_reduction = 0.5 * carbon_tax + 0.3 * ren + 0.2 * efficiency
        emissions = s.baseline_emissions * (1.0 - emission_reduction) * (energy / 580.0)
        # natural sink (forest + ocean)
        natural_sink = 12.0 + 5.0 * forest
        net_emissions = max(emissions - natural_sink, -5.0)  # can go negative

        # --- CO2 dynamics ---
        co2_new = co2 + net_emissions * 0.47  # ~0.47 ppm per GtC
        co2_new = max(co2_new, 280.0)

        # --- temperature (radiative forcing) ---
        forcing = 5.35 * math.log(max(co2_new / 280.0, 1e-6))
        lambda_param = s.climate_sensitivity / 3.7  # sensitivity per W/m²
        temp_new = temp + lambda_param * (forcing - temp / lambda_param) * 0.03
        temp_new = max(temp_new, 0.0)

        # --- renewables ---
        ren_new = min(ren + 0.03 * ren_invest + 0.005, 1.0)

        # --- GDP (damages + policy cost) ---
        damage = s.damage_coeff * temp_new ** 2  # fraction of GDP lost
        policy_cost = s.policy_cost_coeff * (carbon_tax ** 2 + 0.3 * ren_invest)
        gdp_growth = s.gdp_growth_base - damage - policy_cost + 0.01 * adaptation
        gdp_new = gdp * (1.0 + gdp_growth)
        gdp_new = max(gdp_new, 100.0)

        # --- forest cover ---
        deforestation = 0.002 * (1.0 - reforest)
        forest_new = np.clip(forest + 0.01 * reforest - deforestation, 0.0, 0.8)

        # --- ocean pH ---
        ph_new = 8.35 - 0.0006 * co2_new  # simplified linear
        ph_new = np.clip(ph_new, 7.5, 8.35)

        # --- population ---
        growth_rate = s.population_growth_rate * max(1.0 - self._step_count / 200.0, 0.0)
        pop_new = pop * (1.0 + growth_rate)

        # --- energy demand ---
        energy_new = energy * (1.0 + 0.01 * (pop_new / pop) - 0.02 * efficiency)
        energy_new = max(energy_new, 100.0)

        self._state = np.array([
            temp_new, co2_new, ren_new, gdp_new,
            forest_new, ph_new, pop_new, energy_new,
        ], dtype=np.float32)
        self._prev_action = a.copy()

    def _compute_reward(
        self, prev_obs: np.ndarray, action: np.ndarray, obs: np.ndarray
    ) -> float:
        temp = obs[0]
        co2_prev, co2_now = prev_obs[1], obs[1]
        gdp_prev, gdp_now = prev_obs[3], obs[3]
        forest = obs[4]

        # multi-objective components
        climate_pen = -max(temp - 1.5, 0.0) ** 2
        co2_delta = -(co2_now - co2_prev)  # reward CO2 decrease
        gdp_reward = 0.1 * (gdp_now - gdp_prev) / max(gdp_prev, 1.0)
        forest_reward = 2.0 * forest

        # smoothness bonus
        smooth = 0.0
        if self._prev_action is not None:
            smooth = -0.1 * float(np.sum((action - self._prev_action) ** 2))

        breakdown = {
            "climate": climate_pen,
            "co2_reduction": co2_delta,
            "gdp": gdp_reward,
            "forest": forest_reward,
            "smoothness": smooth,
        }
        self._last_reward_breakdown = breakdown
        return float(sum(breakdown.values()))

    def _is_terminated(self) -> bool:
        temp = self._state[0]
        return bool(temp > 6.0)  # catastrophic warming

    def _info(self) -> dict[str, Any]:
        info = super()._info()
        info["year"] = 2025 + self._step_count
        info["state_names"] = self.STATE_NAMES
        return info


# ---------------------------------------------------------------------------
# Water management environment
# ---------------------------------------------------------------------------

class WaterManagementEnvironment(PlanetaryEnvironment):
    """Water resource management environment.

    **State** (5-d): reservoir level, demand forecast, rainfall forecast,
    groundwater level, pollution index.

    **Action** (5-d, 0-1): urban allocation, agriculture allocation,
    industrial allocation, treatment level, conservation policy.
    """

    STATE_DIM = 5
    ACTION_DIM = 5
    STATE_NAMES = [
        "reservoir_level", "demand_forecast", "rainfall_forecast",
        "groundwater_level", "pollution_index",
    ]
    ACTION_NAMES = [
        "allocation_urban", "allocation_agriculture",
        "allocation_industrial", "treatment_level", "conservation_policy",
    ]

    def __init__(
        self,
        max_steps: int = 100,
        config: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(max_steps=max_steps, config=config, seed=seed)
        self._state = np.zeros(self.STATE_DIM, dtype=np.float32)

        self.observation_space = SpaceDescriptor(
            shape=(self.STATE_DIM,),
            low=np.zeros(self.STATE_DIM, dtype=np.float32),
            high=np.ones(self.STATE_DIM, dtype=np.float32),
        )
        self.action_space = SpaceDescriptor(
            shape=(self.ACTION_DIM,),
            low=np.zeros(self.ACTION_DIM, dtype=np.float32),
            high=np.ones(self.ACTION_DIM, dtype=np.float32),
        )
        logger.info("water_env_initialized")

    def _reset_state(self) -> None:
        self._state = np.array([0.7, 0.5, 0.5, 0.6, 0.3], dtype=np.float32)

    def _get_obs(self) -> np.ndarray:
        return self._state.copy()

    def _transition(self, action: np.ndarray) -> None:
        a = np.clip(action, 0.0, 1.0)
        res, demand, rain, gw, poll = self._state

        alloc_total = a[0] + a[1] + a[2]
        alloc_total = max(alloc_total, 1e-6)
        urban_frac = a[0] / alloc_total
        agri_frac = a[1] / alloc_total
        treatment = a[3]
        conservation = a[4]

        # seasonal rainfall (sinusoidal pattern)
        season = 0.5 + 0.3 * math.sin(2 * math.pi * self._step_count / 12.0)
        rain_new = np.clip(season + 0.1 * self._rng.standard_normal(), 0.0, 1.0)

        # water balance: inflow − usage
        inflow = rain_new * 0.4 + gw * 0.1
        usage = demand * alloc_total * 0.3
        res_new = np.clip(res + inflow - usage, 0.0, 1.0)

        # groundwater recharge
        gw_recharge = 0.05 * rain_new + 0.02 * conservation
        gw_usage = 0.03 * (1.0 - conservation) * demand
        gw_new = np.clip(gw + gw_recharge - gw_usage, 0.0, 1.0)

        # demand evolves
        demand_new = np.clip(
            demand + 0.01 * self._rng.standard_normal() - 0.02 * conservation, 0.1, 1.0
        )

        # pollution dynamics
        agri_runoff = 0.05 * agri_frac * (1.0 - treatment)
        industrial_discharge = 0.03 * (1.0 - treatment)
        natural_decay = 0.02
        poll_new = np.clip(poll + agri_runoff + industrial_discharge - natural_decay - 0.05 * treatment, 0.0, 1.0)

        self._state = np.array(
            [res_new, demand_new, rain_new, gw_new, poll_new], dtype=np.float32
        )

    def _compute_reward(
        self, prev_obs: np.ndarray, action: np.ndarray, obs: np.ndarray
    ) -> float:
        res, demand, _rain, gw, poll = obs
        alloc_total = action[0] + action[1] + action[2]

        supply_demand = -2.0 * max(demand - res, 0.0) ** 2  # shortage penalty
        pollution_pen = -1.5 * poll
        groundwater_pen = -1.0 * max(0.3 - gw, 0.0)  # below safe level
        overuse_pen = -0.5 * max(alloc_total - 1.0, 0.0)  # over-allocation

        breakdown = {
            "supply_demand": supply_demand,
            "pollution": pollution_pen,
            "groundwater": groundwater_pen,
            "overuse": overuse_pen,
        }
        self._last_reward_breakdown = breakdown
        return float(sum(breakdown.values()))

    def _is_terminated(self) -> bool:
        return bool(self._state[0] < 0.05)  # reservoir dry


# ---------------------------------------------------------------------------
# Urban planning environment
# ---------------------------------------------------------------------------

class UrbanPlanningEnvironment(PlanetaryEnvironment):
    """Urban sustainability environment.

    **State** (6-d): green space ratio, building efficiency,
    transport emissions, air quality index, population density,
    energy mix (renewable fraction).

    **Action** (5-d, 0-1): zoning decision, transit investment,
    green building mandate, EV incentive, tree planting.
    """

    STATE_DIM = 6
    ACTION_DIM = 5
    STATE_NAMES = [
        "green_space_ratio", "building_efficiency", "transport_emissions",
        "air_quality", "population_density", "energy_mix",
    ]
    ACTION_NAMES = [
        "zoning_decision", "transit_investment",
        "green_building_mandate", "ev_incentive", "tree_planting",
    ]

    def __init__(
        self,
        max_steps: int = 100,
        config: dict[str, Any] | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(max_steps=max_steps, config=config, seed=seed)
        self._state = np.zeros(self.STATE_DIM, dtype=np.float32)

        self.observation_space = SpaceDescriptor(
            shape=(self.STATE_DIM,),
            low=np.zeros(self.STATE_DIM, dtype=np.float32),
            high=np.ones(self.STATE_DIM, dtype=np.float32),
        )
        self.action_space = SpaceDescriptor(
            shape=(self.ACTION_DIM,),
            low=np.zeros(self.ACTION_DIM, dtype=np.float32),
            high=np.ones(self.ACTION_DIM, dtype=np.float32),
        )
        logger.info("urban_env_initialized")

    def _reset_state(self) -> None:
        self._state = np.array(
            [0.15, 0.4, 0.6, 0.5, 0.5, 0.2], dtype=np.float32
        )

    def _get_obs(self) -> np.ndarray:
        return self._state.copy()

    def _transition(self, action: np.ndarray) -> None:
        a = np.clip(action, 0.0, 1.0)
        green, beff, trans_em, aq, pop_d, emix = self._state

        zoning = a[0]
        transit = a[1]
        green_bld = a[2]
        ev_inc = a[3]
        trees = a[4]

        # green space: zoning can add or reduce, trees always add
        green_new = np.clip(green + 0.02 * trees + 0.01 * zoning - 0.005 * pop_d, 0.0, 0.6)

        # building efficiency improves with green building mandate
        beff_new = np.clip(beff + 0.015 * green_bld + 0.005, 0.0, 1.0)

        # transport emissions decrease with transit + EV
        trans_reduction = 0.02 * transit + 0.015 * ev_inc
        trans_em_new = np.clip(trans_em - trans_reduction + 0.005 * pop_d, 0.0, 1.0)

        # air quality depends on transport emissions, green space, energy mix
        aq_new = np.clip(
            1.0 - 0.4 * trans_em_new - 0.3 * (1.0 - emix) + 0.3 * green_new,
            0.0, 1.0,
        )

        # population density slowly increases
        pop_d_new = np.clip(pop_d + 0.003 + 0.002 * self._rng.standard_normal(), 0.1, 1.0)

        # energy mix shifts towards renewables
        emix_new = np.clip(emix + 0.01 * beff_new + 0.005 * green_bld, 0.0, 1.0)

        self._state = np.array(
            [green_new, beff_new, trans_em_new, aq_new, pop_d_new, emix_new],
            dtype=np.float32,
        )

    def _compute_reward(
        self, prev_obs: np.ndarray, action: np.ndarray, obs: np.ndarray
    ) -> float:
        green, beff, trans_em, aq, _pop_d, emix = obs

        sustainability = 1.0 * aq + 0.5 * green + 0.5 * emix
        emission_pen = -1.0 * trans_em
        efficiency_bonus = 0.3 * beff

        # cost penalty (budgets are finite)
        action_cost = -0.1 * float(np.sum(action ** 2))

        breakdown = {
            "sustainability": sustainability,
            "emission_penalty": emission_pen,
            "efficiency": efficiency_bonus,
            "action_cost": action_cost,
        }
        self._last_reward_breakdown = breakdown
        return float(sum(breakdown.values()))

    def _is_terminated(self) -> bool:
        return bool(self._state[3] < 0.1)  # air quality crisis
