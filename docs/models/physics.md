# Physics-Informed Models

Physics-Informed Neural Networks (PINNs) embed physical laws as soft constraints in the loss function, ensuring predictions respect fundamental conservation principles even with sparse observational data.

**Source:** [`src/swachhzero/models/physics/`](../../src/swachhzero/models/physics/)

---

## Architecture Overview

```mermaid
graph LR
    subgraph Inputs
        C[Coordinates<br/>x, y, z, t]
        O[Observations<br/>y_data]
        B[Boundary<br/>Conditions]
    end

    C --> PINN[Physics-Informed<br/>Neural Network<br/>MLP + Skip Connections]
    PINN --> F[Predicted Fields<br/>u, v, p, C, T]

    F --> DL[Data Loss<br/>MSE vs. observations]
    F --> PL[Physics Loss<br/>PDE residual]
    F --> BL[Boundary Loss<br/>BC residual]
    O --> DL
    B --> BL

    DL & PL & BL --> TL[Total Loss<br/>λ_d L_d + λ_p L_p + λ_b L_b]
```

---

## PINN Backbone

The core [`PhysicsInformedNet`](../../src/swachhzero/models/physics/pinns.py:130) is a configurable MLP with optional skip connections and Xavier initialisation.

### Configuration

```python
from swachhzero.models.physics.pinns import PINNConfig, PhysicsInformedNet

config = PINNConfig(
    input_dim=4,            # (x, y, z, t)
    output_dim=1,           # predicted field
    hidden_dims=[128, 128, 128, 128],
    activation="tanh",      # tanh, silu, gelu, relu
    skip_connections=True,
    dropout=0.0,
)

model = PhysicsInformedNet(config)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `input_dim` | 4 | Spatiotemporal coordinates dimensionality |
| `output_dim` | 1 | Number of predicted physical fields |
| `hidden_dims` | `[128, 128, 128, 128]` | Width of each hidden layer |
| `activation` | `tanh` | Nonlinearity (`tanh` recommended for PINNs) |
| `skip_connections` | `True` | Residual connections between layers |
| `dropout` | `0.0` | Dropout rate (usually 0 for PINNs) |

---

## Atmospheric Transport Model

[`AtmosphericTransportPINN`](../../src/swachhzero/models/physics/pinns.py:236) solves the advection-diffusion equation for pollutant concentration:

$$\frac{\partial C}{\partial t} + \mathbf{u} \cdot \nabla C = D \nabla^2 C + S$$

where **C** is concentration, **u** is velocity, **D** is diffusivity, and **S** is a source term.

```python
from swachhzero.models.physics.pinns import AtmosphericTransportPINN

model = AtmosphericTransportPINN(
    velocity=(1.0, 0.0, 0.0),  # advection velocity (u_x, u_y, u_z)
    diffusivity=0.01,           # diffusion coefficient D
)

# Physics loss on collocation points
coords = torch.randn(1024, 4, requires_grad=True)  # (x, y, z, t)
loss_pde = model.physics_loss(coords, source=None)
```

**Applications:** Air pollution dispersion, greenhouse gas transport, volcanic ash tracking.

---

## Ocean Circulation Model

[`OceanCirculationPINN`](../../src/swachhzero/models/physics/pinns.py:316) implements 2D Navier-Stokes with Coriolis forcing and buoyancy:

$$\frac{\partial \mathbf{u}}{\partial t} + \mathbf{u} \cdot \nabla \mathbf{u} = -\frac{\nabla p}{\rho} + \nu \nabla^2 \mathbf{u} + f \times \mathbf{u} + g \alpha \Delta T$$

Predicts velocity *(u, v)* and pressure *p* from coordinates *(x, y, t)*.

```python
from swachhzero.models.physics.pinns import OceanCirculationPINN

model = OceanCirculationPINN(
    viscosity=1e-3,          # kinematic viscosity ν
    coriolis=1e-4,           # Coriolis parameter f
    density=1025.0,          # reference density ρ₀
    gravity=9.81,            # gravitational acceleration g
    thermal_expansion=2e-4,  # thermal expansion coefficient α
)

coords = torch.randn(512, 3, requires_grad=True)  # (x, y, t)
loss_pde = model.physics_loss(coords, delta_T=None)
```

**Enforced constraints:** momentum conservation (x and y), mass continuity (∂u/∂x + ∂v/∂y = 0).

---

## Carbon Cycle Model

[`CarbonCyclePINN`](../../src/swachhzero/models/physics/pinns.py:429) models coupled reservoir dynamics between atmosphere, ocean, and land biosphere:

```
dC_a/dt = -k_ao(C_a - C_o) - k_al(C_a - C_l) + E(t)
dC_o/dt =  k_ao(C_a - C_o) - k_ol·C_o
dC_l/dt =  k_al(C_a - C_l) + k_ol·C_o - k_resp·C_l
```

```python
from swachhzero.models.physics.pinns import CarbonCyclePINN

model = CarbonCyclePINN(
    k_ao=0.1,    # atmosphere-ocean exchange
    k_al=0.05,   # atmosphere-land exchange
    k_ol=0.02,   # ocean-land exchange
    k_resp=0.03, # respiration rate
)

t = torch.linspace(0, 100, 500).unsqueeze(1).requires_grad_(True)
emissions = torch.ones_like(t) * 10.0  # GtC/yr
loss_pde = model.physics_loss(t, emissions=emissions)
```

---

## Neural Operators

For higher-dimensional PDE solutions, SwachhZero implements neural operators in [`operators.py`](../../src/swachhzero/models/physics/operators.py):

### Fourier Neural Operator (FNO)

Learns mappings between function spaces in the frequency domain. Ideal for weather prediction and fluid dynamics.

### DeepONet

Branch-trunk architecture for operator learning — the branch network processes input functions while the trunk evaluates at query coordinates.

---

## Physical Constraints

The [`constraints.py`](../../src/swachhzero/models/physics/constraints.py) module provides reusable constraint functions:

| Constraint | Description |
|------------|-------------|
| Mass conservation | ∇ · (ρu) = 0 |
| Energy conservation | dE/dt = Q_in - Q_out |
| Momentum conservation | Navier-Stokes residual |
| Positivity | Concentrations ≥ 0 |
| Bounds | Physical variable ranges |

---

## PINN Trainer

The [`PINNTrainer`](../../src/swachhzero/models/physics/pinns.py:501) orchestrates the multi-objective training loop:

```python
from swachhzero.models.physics.pinns import PINNTrainer, AtmosphericTransportPINN

model = AtmosphericTransportPINN()

trainer = PINNTrainer(
    model=model,
    lambda_data=1.0,        # observation fit weight
    lambda_physics=1.0,     # PDE residual weight
    lambda_boundary=1.0,    # boundary condition weight
    adaptive_weights=True,  # learn weights via uncertainty
    device="cuda",
)

# Train with collocation-point resampling
history = trainer.fit(
    x_data=obs_coords,          # observation locations
    y_data=obs_values,          # observed values
    physics_loss_fn=model.physics_loss,
    domain_bounds=bounds,       # (D, 2) tensor [lo, hi]
    n_collocation=2048,         # collocation points per epoch
    epochs=5000,
    log_every=500,
)
```

### Adaptive Loss Weighting

When `adaptive_weights=True`, the trainer learns per-component loss weights using the homoscedastic uncertainty approach:

$$\mathcal{L} = \frac{1}{2\sigma_d^2} \mathcal{L}_{data} + \frac{1}{2\sigma_p^2} \mathcal{L}_{physics} + \frac{1}{2\sigma_b^2} \mathcal{L}_{boundary} + \log(\sigma_d \sigma_p \sigma_b)$$

---

## Training Tips

| Tip | Rationale |
|-----|-----------|
| Use `tanh` activation | Smooth derivatives needed for PDE differentiation |
| Start with `lambda_physics < lambda_data` | Stabilise initial learning on observations |
| Resample collocation points every epoch | Avoid overfitting to specific spatial locations |
| Use Xavier initialisation | Prevents vanishing gradients in deep networks |
| Enable skip connections | Improves gradient flow for deeper architectures |
| Train on normalised coordinates | Map domain to [-1, 1] for numerical stability |

### Recommended Hyperparameters

```yaml
# Atmospheric transport
learning_rate: 1e-3
epochs: 10000
hidden_dims: [128, 128, 128, 128]
n_collocation: 4096
lambda_data: 1.0
lambda_physics: 0.1  # increase to 1.0 after 2000 epochs

# Ocean circulation
learning_rate: 5e-4
epochs: 20000
hidden_dims: [256, 256, 256, 256]
n_collocation: 8192
adaptive_weights: true
```

---

## Related Documentation

- [Earth Foundation Model](foundation.md) — multi-modal transformer backbone
- [Graph Neural Networks](graphs.md) — ecosystem modelling
- [Data Processing](../data/processing.md) — geospatial transforms
