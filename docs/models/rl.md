# Reinforcement Learning

SwachhZero uses Reinforcement Learning (RL) to discover optimal policies for climate action, water management, and urban sustainability — domains where sequential decision-making under uncertainty is critical.

**Source:** [`src/swachhzero/models/rl/`](../../src/swachhzero/models/rl/)

---

## Architecture Overview

```mermaid
graph LR
    A[Agent<br/>SAC Policy] -->|action| E[Environment<br/>Planetary Simulator]
    E -->|observation, reward| A
    E --> D[Dynamics<br/>Climate / Water / Urban]
    A --> R[Reward<br/>Multi-objective]
    R --> SC[Safety<br/>Constraints]
```

All environments follow a Gym-compatible `reset()` / `step()` API without requiring the `gymnasium` package.

---

## Climate Environment

The [`ClimateEnvironment`](../../src/swachhzero/models/rl/environment.py:179) is a DICE-inspired climate-economy simulator spanning 2025–2125.

### State Space (8-dimensional)

| Index | Variable | Range | Unit |
|-------|----------|-------|------|
| 0 | Temperature anomaly | 0–10 | °C above pre-industrial |
| 1 | CO₂ concentration | 200–1200 | ppm |
| 2 | Renewable fraction | 0–1 | fraction |
| 3 | GDP per capita | 0–100,000 | USD |
| 4 | Forest cover | 0–1 | fraction of land |
| 5 | Ocean pH | 7.5–8.5 | pH units |
| 6 | Population | 0–15 | billions |
| 7 | Energy demand | 0–2000 | EJ/yr |

### Action Space (5-dimensional, continuous 0–1)

| Index | Action | Description |
|-------|--------|-------------|
| 0 | Carbon tax rate | Stringency of carbon pricing |
| 1 | Renewable investment | Clean energy R&D and deployment |
| 2 | Reforestation rate | Forest restoration effort |
| 3 | Efficiency policy | Energy efficiency mandates |
| 4 | Adaptation budget | Climate adaptation spending |

### Dynamics

Each step simulates one year with simplified but physically grounded transitions:

- **Emissions** decrease with carbon tax, renewable share, and efficiency
- **CO₂** evolves via net emissions minus natural sinks
- **Temperature** follows radiative forcing with climate sensitivity
- **GDP** grows at baseline rate minus climate damages and policy costs
- **Forest cover** responds to reforestation minus deforestation pressure

### Termination

Episodes terminate early if temperature anomaly exceeds **6.0°C** (catastrophic warming).

```python
from swachhzero.models.rl.environment import ClimateEnvironment, ClimateScenario

env = ClimateEnvironment(
    scenario=ClimateScenario(
        temperature_anomaly=1.2,
        co2_concentration=420.0,
        climate_sensitivity=3.0,
    ),
    max_steps=100,
    seed=42,
)

obs, info = env.reset()
for step in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(f"Year {info['year']}: temp={obs[0]:.2f}°C, CO₂={obs[1]:.0f}ppm, reward={reward:.3f}")
    if terminated or truncated:
        break
```

---

## Water Management Environment

The [`WaterManagementEnvironment`](../../src/swachhzero/models/rl/environment.py:349) simulates reservoir-based water resource allocation.

### State Space (5-dimensional)

| Variable | Range | Description |
|----------|-------|-------------|
| Reservoir level | 0–1 | Normalised water level |
| Demand forecast | 0–1 | Predicted water demand |
| Rainfall forecast | 0–1 | Seasonal precipitation |
| Groundwater level | 0–1 | Aquifer status |
| Pollution index | 0–1 | Water contamination level |

### Action Space (5-dimensional, continuous 0–1)

| Action | Description |
|--------|-------------|
| Urban allocation | Water share for urban use |
| Agriculture allocation | Water share for farming |
| Industrial allocation | Water share for industry |
| Treatment level | Wastewater treatment intensity |
| Conservation policy | Demand reduction measures |

### Dynamics

- Seasonal rainfall follows a sinusoidal pattern with stochastic noise
- Groundwater recharges from rain and conservation, depletes from extraction
- Pollution increases from agricultural runoff and industrial discharge, reduced by treatment

**Termination:** Reservoir drops below 5% capacity.

---

## Urban Planning Environment

The [`UrbanPlanningEnvironment`](../../src/swachhzero/models/rl/environment.py:465) models city-level sustainability decisions.

### State Space (6-dimensional)

| Variable | Description |
|----------|-------------|
| Green space ratio | Fraction of urban green areas |
| Building efficiency | Energy efficiency of building stock |
| Transport emissions | Normalised transport-sector emissions |
| Air quality | Composite air quality index (higher = better) |
| Population density | Normalised density |
| Energy mix | Renewable fraction in energy supply |

### Action Space (5-dimensional, continuous 0–1)

| Action | Description |
|--------|-------------|
| Zoning decision | Land-use zoning policy |
| Transit investment | Public transport spending |
| Green building mandate | Building code stringency |
| EV incentive | Electric vehicle adoption support |
| Tree planting | Urban forestry programme |

**Termination:** Air quality drops below 0.1 (public health crisis).

---

## SAC Agent Configuration

SwachhZero uses **Soft Actor-Critic (SAC)** as the default RL algorithm, implemented in [`policy.py`](../../src/swachhzero/models/rl/policy.py).

```python
from swachhzero.models.rl.policy import SACAgent

agent = SACAgent(
    state_dim=8,
    action_dim=5,
    hidden_dims=[256, 256],
    learning_rate=3e-4,
    gamma=0.99,          # discount factor
    tau=0.005,           # soft target update rate
    alpha=0.2,           # entropy coefficient (auto-tuned)
    auto_alpha=True,     # automatic entropy tuning
    buffer_size=1_000_000,
    batch_size=256,
)
```

SAC is preferred because it:
- Handles **continuous action spaces** naturally
- Encourages **exploration** via entropy maximisation
- Provides **stable training** with dual Q-networks and soft updates

---

## Multi-Objective Reward Design

Each environment uses a decomposed reward with named components, defined in [`rewards.py`](../../src/swachhzero/models/rl/rewards.py).

### Climate Environment Reward

```python
reward = (
    climate_penalty    # -(temp - 1.5)² if temp > 1.5°C
    + co2_reduction    # reward for decreasing CO₂
    + gdp_growth       # economic growth component
    + forest_reward    # 2.0 × forest_cover
    + smoothness       # -0.1 × ||action - prev_action||²
)
```

| Component | Weight | Purpose |
|-----------|--------|---------|
| Climate penalty | Quadratic | Stay below 1.5°C target |
| CO₂ reduction | Linear | Reduce atmospheric carbon |
| GDP growth | 0.1× | Maintain economic wellbeing |
| Forest reward | 2.0× | Preserve and restore forests |
| Smoothness | -0.1× | Avoid policy whiplash |

### Water Management Reward

| Component | Description |
|-----------|-------------|
| Supply-demand gap | Quadratic penalty for shortages |
| Pollution | Linear penalty for contamination |
| Groundwater | Penalty for dropping below safe level |
| Over-allocation | Penalty for exceeding available supply |

---

## Safety Constraints (Lagrangian)

Hard safety constraints are enforced via **Lagrangian relaxation**:

```python
from swachhzero.models.rl.policy import SafeSACAgent

agent = SafeSACAgent(
    state_dim=8,
    action_dim=5,
    constraints=[
        {"name": "temperature", "threshold": 2.0, "index": 0},   # temp < 2°C
        {"name": "gdp_floor", "threshold": 5000, "index": 3},    # GDP > 5000
        {"name": "forest_min", "threshold": 0.2, "index": 4},    # forest > 20%
    ],
    lagrange_lr=1e-3,
)
```

The Lagrangian multipliers are updated online to balance reward maximisation with constraint satisfaction.

---

## Training and Evaluation

### Training Loop

```python
from swachhzero.models.rl.environment import ClimateEnvironment
from swachhzero.models.rl.policy import SACAgent

env = ClimateEnvironment(max_steps=100, seed=42)
agent = SACAgent(state_dim=8, action_dim=5)

for episode in range(10000):
    obs, info = env.reset()
    episode_reward = 0.0

    for step in range(100):
        action = agent.select_action(obs)
        next_obs, reward, terminated, truncated, info = env.step(action)
        agent.store_transition(obs, action, reward, next_obs, terminated)
        agent.update()
        obs = next_obs
        episode_reward += reward
        if terminated or truncated:
            break

    if episode % 100 == 0:
        print(f"Episode {episode}: reward={episode_reward:.2f}, year={info['year']}")
```

### Evaluation

```python
# Evaluate trained policy
obs, info = env.reset()
trajectory = []

for step in range(100):
    action = agent.select_action(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    trajectory.append({
        "year": info["year"],
        "state": dict(zip(env.STATE_NAMES, obs)),
        "action": dict(zip(env.ACTION_NAMES, action)),
        "reward_components": info.get("reward_components", {}),
    })
    if terminated or truncated:
        break
```

---

## Related Documentation

- [Earth Foundation Model](foundation.md) — feature extraction for RL state encoding
- [Physics-Informed Models](physics.md) — physics-aware environment dynamics
- [Scenario API](../api/rest.md#scenario-endpoints) — run scenarios via the API
