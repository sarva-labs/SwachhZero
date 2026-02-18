"""Physics-Informed Neural Network implementations.

Provides PINNs that embed physical laws (PDEs) as soft constraints
in the loss function for climate and environmental modeling.

Supported PDE systems:
- Advection-diffusion (atmospheric transport)
- Navier-Stokes + Coriolis (ocean circulation)
- Coupled carbon-cycle ODEs (carbon dynamics)
"""

from __future__ import annotations

import math
from dataclasses import field
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from pydantic import BaseModel, Field

from swachhzero.core.logging import get_logger

__all__ = [
    "PINNConfig",
    "PhysicsInformedNet",
    "AtmosphericTransportPINN",
    "OceanCirculationPINN",
    "CarbonCyclePINN",
    "PINNTrainer",
]

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Activation helpers
# ---------------------------------------------------------------------------

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
}


def _get_activation(name: str) -> nn.Module:
    """Return an activation module by name.

    Args:
        name: One of ``'tanh'``, ``'silu'``, ``'gelu'``, ``'relu'``.

    Returns:
        An instantiated :class:`torch.nn.Module` activation.

    Raises:
        ValueError: If *name* is not a recognised activation.
    """
    cls = _ACTIVATIONS.get(name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown activation '{name}'. Choose from {list(_ACTIVATIONS)}"
        )
    return cls()


# ---------------------------------------------------------------------------
# Autograd derivative helpers
# ---------------------------------------------------------------------------


def _grad(
    outputs: torch.Tensor,
    inputs: torch.Tensor,
    *,
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute ∂outputs/∂inputs via :func:`torch.autograd.grad`.

    Args:
        outputs: Scalar-per-sample tensor of shape ``(B, 1)`` or ``(B,)``.
        inputs: The tensor w.r.t. which we differentiate ``(B, D)``.
        create_graph: Whether to build a graph for higher-order derivatives.

    Returns:
        Gradient tensor of same shape as *inputs* ``(B, D)``.
    """
    grad_outputs = torch.ones_like(outputs)
    (grads,) = torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=grad_outputs,
        create_graph=create_graph,
        retain_graph=True,
    )
    return grads


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class PINNConfig(BaseModel):
    """Pydantic configuration for :class:`PhysicsInformedNet`.

    Attributes:
        input_dim: Dimensionality of spatiotemporal coordinates (e.g. 4 for x,y,z,t).
        output_dim: Number of predicted physical fields.
        hidden_dims: Width of each hidden layer.
        activation: Nonlinearity name (``'tanh'`` | ``'silu'`` | ``'gelu'``).
        skip_connections: Whether to add residual skip connections.
        dropout: Dropout probability applied after each hidden layer.
    """

    input_dim: int = 4
    output_dim: int = 1
    hidden_dims: list[int] = Field(default_factory=lambda: [128, 128, 128, 128])
    activation: str = "tanh"
    skip_connections: bool = True
    dropout: float = 0.0


# ---------------------------------------------------------------------------
# Core PINN backbone
# ---------------------------------------------------------------------------


class PhysicsInformedNet(nn.Module):
    """Physics-Informed Neural Network backbone.

    An MLP with optional skip connections, configurable activation, and
    Xavier-uniform initialisation.  Accepts spatiotemporal coordinates
    ``(x, y, z, t)`` and outputs physical fields (temperature, pressure,
    velocity, concentration …).

    Args:
        config: A :class:`PINNConfig` instance (or individual keyword args).

    Shapes:
        - Input:  ``(B, input_dim)``
        - Output: ``(B, output_dim)``
    """

    def __init__(self, config: PINNConfig | None = None, **kwargs: Any) -> None:
        super().__init__()
        if config is None:
            config = PINNConfig(**kwargs)
        self.config = config

        layers: list[nn.Module] = []
        prev_dim = config.input_dim
        for hdim in config.hidden_dims:
            layers.append(nn.Linear(prev_dim, hdim))
            layers.append(_get_activation(config.activation))
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            prev_dim = hdim

        self.backbone = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(
                        config.input_dim if i == 0 else config.hidden_dims[i - 1],
                        config.hidden_dims[i],
                    ),
                    _get_activation(config.activation),
                    *(
                        [nn.Dropout(config.dropout)]
                        if config.dropout > 0
                        else []
                    ),
                )
                for i in range(len(config.hidden_dims))
            ]
        )

        # Skip-connection projection when dimensions mismatch
        if config.skip_connections:
            self.skip_projs = nn.ModuleList()
            dims_in = [config.input_dim] + list(config.hidden_dims[:-1])
            for d_in, d_out in zip(dims_in, config.hidden_dims):
                if d_in != d_out:
                    self.skip_projs.append(nn.Linear(d_in, d_out, bias=False))
                else:
                    self.skip_projs.append(nn.Identity())
        else:
            self.skip_projs = None

        self.output_layer = nn.Linear(config.hidden_dims[-1], config.output_dim)
        self._init_weights()

        logger.info(
            "pinn_initialized",
            input_dim=config.input_dim,
            output_dim=config.output_dim,
            hidden_dims=config.hidden_dims,
            activation=config.activation,
            skip=config.skip_connections,
        )

    # ------------------------------------------------------------------ init
    def _init_weights(self) -> None:
        """Xavier-uniform initialisation for all linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # --------------------------------------------------------------- forward
    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """Forward pass through the PINN.

        Args:
            coords: Spatiotemporal coordinates ``(B, input_dim)``.

        Returns:
            Predicted physical fields ``(B, output_dim)``.
        """
        h = coords
        for i, block in enumerate(self.backbone):
            h_new = block(h)
            if self.skip_projs is not None:
                h_new = h_new + self.skip_projs[i](h)
            h = h_new
        return self.output_layer(h)


# ---------------------------------------------------------------------------
# Atmospheric Transport PINN  (advection-diffusion)
# ---------------------------------------------------------------------------


class AtmosphericTransportPINN(PhysicsInformedNet):
    """PINN for the advection-diffusion equation.

    Predicts concentration field *C(x, y, z, t)* and enforces::

        ∂C/∂t + u·∇C = D ∇²C + S

    where *u* is the velocity field, *D* the diffusion coefficient, and
    *S* a source term.

    Args:
        config: Network configuration (default ``input_dim=4, output_dim=1``).
        velocity: Constant advection velocity ``(u_x, u_y, u_z)``.
        diffusivity: Scalar diffusion coefficient *D*.
    """

    def __init__(
        self,
        config: PINNConfig | None = None,
        velocity: tuple[float, float, float] = (1.0, 0.0, 0.0),
        diffusivity: float = 0.01,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = PINNConfig(input_dim=4, output_dim=1, **kwargs)
        super().__init__(config)
        self.register_buffer(
            "velocity",
            torch.tensor(velocity, dtype=torch.float32),
        )
        self.diffusivity = diffusivity

    def physics_loss(
        self,
        coords: torch.Tensor,
        source: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute advection-diffusion PDE residual loss.

        Args:
            coords: Collocation points ``(B, 4)`` with ``requires_grad=True``.
            source: Optional source term ``(B, 1)``; defaults to zero.

        Returns:
            Mean squared PDE residual (scalar).
        """
        coords = coords.requires_grad_(True)
        C = self.forward(coords)  # (B, 1)

        # First derivatives  ∂C/∂(x,y,z,t)
        dC = _grad(C, coords)  # (B, 4)
        dC_dx, dC_dy, dC_dz, dC_dt = (
            dC[:, 0:1],
            dC[:, 1:2],
            dC[:, 2:3],
            dC[:, 3:4],
        )

        # Second derivatives  ∂²C/∂x², ∂²C/∂y², ∂²C/∂z²
        d2C_dx2 = _grad(dC_dx, coords)[:, 0:1]
        d2C_dy2 = _grad(dC_dy, coords)[:, 1:2]
        d2C_dz2 = _grad(dC_dz, coords)[:, 2:3]
        laplacian = d2C_dx2 + d2C_dy2 + d2C_dz2

        # Advection:  u · ∇C
        u = self.velocity  # (3,)
        advection = u[0] * dC_dx + u[1] * dC_dy + u[2] * dC_dz

        S = source if source is not None else torch.zeros_like(C)

        # Residual:  ∂C/∂t + u·∇C - D∇²C - S = 0
        residual = dC_dt + advection - self.diffusivity * laplacian - S
        return torch.mean(residual ** 2)


# ---------------------------------------------------------------------------
# Ocean Circulation PINN  (Navier-Stokes + Coriolis)
# ---------------------------------------------------------------------------


class OceanCirculationPINN(PhysicsInformedNet):
    """PINN for 2-D ocean dynamics (Navier-Stokes with Coriolis).

    Predicts velocity components *(u, v)* and pressure *p* and enforces::

        ∂u/∂t + u·∇u = -∇p/ρ + ν∇²u + f×u + g·α·ΔT

    Args:
        config: Network configuration (default ``input_dim=3, output_dim=3``
            for *(x, y, t) → (u, v, p)*).
        viscosity: Kinematic viscosity *ν*.
        coriolis: Coriolis parameter *f*.
        density: Reference density *ρ₀*.
        gravity: Gravitational acceleration *g*.
        thermal_expansion: Thermal expansion coefficient *α*.
    """

    def __init__(
        self,
        config: PINNConfig | None = None,
        viscosity: float = 1e-3,
        coriolis: float = 1e-4,
        density: float = 1025.0,
        gravity: float = 9.81,
        thermal_expansion: float = 2e-4,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = PINNConfig(input_dim=3, output_dim=3, **kwargs)
        super().__init__(config)
        self.viscosity = viscosity
        self.coriolis = coriolis
        self.density = density
        self.gravity = gravity
        self.thermal_expansion = thermal_expansion

    def physics_loss(
        self,
        coords: torch.Tensor,
        delta_T: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Navier-Stokes + Coriolis + buoyancy PDE residual loss.

        Args:
            coords: Collocation points ``(B, 3)`` — *(x, y, t)* with
                ``requires_grad=True``.
            delta_T: Temperature anomaly ``(B, 1)``; defaults to zero.

        Returns:
            Mean squared PDE residual (scalar).
        """
        coords = coords.requires_grad_(True)
        out = self.forward(coords)  # (B, 3) → u, v, p
        u, v, p = out[:, 0:1], out[:, 1:2], out[:, 2:3]

        # --- Gradients of u ------------------------------------------------
        du = _grad(u, coords)  # (B, 3)
        du_dx, du_dy, du_dt = du[:, 0:1], du[:, 1:2], du[:, 2:3]
        d2u_dx2 = _grad(du_dx, coords)[:, 0:1]
        d2u_dy2 = _grad(du_dy, coords)[:, 1:2]

        # --- Gradients of v ------------------------------------------------
        dv = _grad(v, coords)
        dv_dx, dv_dy, dv_dt = dv[:, 0:1], dv[:, 1:2], dv[:, 2:3]
        d2v_dx2 = _grad(dv_dx, coords)[:, 0:1]
        d2v_dy2 = _grad(dv_dy, coords)[:, 1:2]

        # --- Pressure gradients --------------------------------------------
        dp = _grad(p, coords)
        dp_dx, dp_dy = dp[:, 0:1], dp[:, 1:2]

        # Buoyancy
        dT = delta_T if delta_T is not None else torch.zeros_like(u)
        buoyancy_x = torch.zeros_like(u)
        buoyancy_y = self.gravity * self.thermal_expansion * dT

        ν = self.viscosity
        f = self.coriolis
        ρ = self.density

        # Momentum-x:  ∂u/∂t + u∂u/∂x + v∂u/∂y = -1/ρ ∂p/∂x + ν(∂²u/∂x²+∂²u/∂y²) + fv
        res_u = (
            du_dt
            + u * du_dx
            + v * du_dy
            + dp_dx / ρ
            - ν * (d2u_dx2 + d2u_dy2)
            - f * v
            - buoyancy_x
        )

        # Momentum-y:  ∂v/∂t + u∂v/∂x + v∂v/∂y = -1/ρ ∂p/∂y + ν(∂²v/∂x²+∂²v/∂y²) - fu
        res_v = (
            dv_dt
            + u * dv_dx
            + v * dv_dy
            + dp_dy / ρ
            - ν * (d2v_dx2 + d2v_dy2)
            + f * u
            - buoyancy_y
        )

        # Continuity:  ∂u/∂x + ∂v/∂y = 0
        res_cont = du_dx + dv_dy

        return torch.mean(res_u ** 2 + res_v ** 2 + res_cont ** 2)


# ---------------------------------------------------------------------------
# Carbon Cycle PINN  (coupled ODE reservoirs)
# ---------------------------------------------------------------------------


class CarbonCyclePINN(PhysicsInformedNet):
    """PINN for coupled carbon-cycle reservoir dynamics.

    Predicts CO₂ concentration in three reservoirs — atmosphere (*C_a*),
    ocean (*C_o*), land biosphere (*C_l*) — and enforces the coupled ODE
    system::

        dC_a/dt = -k_ao (C_a - C_o) - k_al (C_a - C_l) + E(t)
        dC_o/dt =  k_ao (C_a - C_o) - k_ol C_o
        dC_l/dt =  k_al (C_a - C_l) + k_ol C_o - k_resp C_l

    Args:
        config: Network configuration (default ``input_dim=1, output_dim=3``).
        k_ao: Atmosphere–ocean exchange rate.
        k_al: Atmosphere–land exchange rate.
        k_ol: Ocean–land exchange rate.
        k_resp: Respiration rate from land.
    """

    def __init__(
        self,
        config: PINNConfig | None = None,
        k_ao: float = 0.1,
        k_al: float = 0.05,
        k_ol: float = 0.02,
        k_resp: float = 0.03,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = PINNConfig(input_dim=1, output_dim=3, **kwargs)
        super().__init__(config)
        self.k_ao = k_ao
        self.k_al = k_al
        self.k_ol = k_ol
        self.k_resp = k_resp

    def physics_loss(
        self,
        t: torch.Tensor,
        emissions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Coupled carbon-cycle ODE residual loss.

        Args:
            t: Time coordinate ``(B, 1)`` with ``requires_grad=True``.
            emissions: Anthropogenic emissions ``(B, 1)``; defaults to zero.

        Returns:
            Mean squared ODE residual (scalar).
        """
        t = t.requires_grad_(True)
        C = self.forward(t)  # (B, 3) → C_a, C_o, C_l
        C_a, C_o, C_l = C[:, 0:1], C[:, 1:2], C[:, 2:3]

        dC_a_dt = _grad(C_a, t)
        dC_o_dt = _grad(C_o, t)
        dC_l_dt = _grad(C_l, t)

        E = emissions if emissions is not None else torch.zeros_like(C_a)

        res_a = dC_a_dt + self.k_ao * (C_a - C_o) + self.k_al * (C_a - C_l) - E
        res_o = dC_o_dt - self.k_ao * (C_a - C_o) + self.k_ol * C_o
        res_l = dC_l_dt - self.k_al * (C_a - C_l) - self.k_ol * C_o + self.k_resp * C_l

        return torch.mean(res_a ** 2 + res_o ** 2 + res_l ** 2)


# ---------------------------------------------------------------------------
# PINN Trainer
# ---------------------------------------------------------------------------


class PINNTrainer:
    """Training loop for Physics-Informed Neural Networks.

    Combines data loss (MSE on observations), physics loss (PDE residual),
    and optional boundary-condition loss.  Supports adaptive loss weighting
    via learnable log-variance parameters.

    Args:
        model: A :class:`PhysicsInformedNet` (or subclass) instance.
        optimizer: A PyTorch optimiser (default: Adam with lr=1e-3).
        lambda_data: Initial weight for the data-fit loss.
        lambda_physics: Initial weight for the PDE residual loss.
        lambda_boundary: Initial weight for the boundary-condition loss.
        adaptive_weights: If ``True``, learn *λ* values via gradient descent
            on trainable log-variance parameters.
        device: Target device (``'cpu'`` or ``'cuda'``).
    """

    def __init__(
        self,
        model: PhysicsInformedNet,
        optimizer: torch.optim.Optimizer | None = None,
        lambda_data: float = 1.0,
        lambda_physics: float = 1.0,
        lambda_boundary: float = 1.0,
        adaptive_weights: bool = False,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device)
        self.device = torch.device(device)
        self.optimizer = optimizer or torch.optim.Adam(model.parameters(), lr=1e-3)

        self.adaptive_weights = adaptive_weights
        if adaptive_weights:
            # Learnable log-variance parameters (uncertainty weighting)
            self.log_var_data = nn.Parameter(torch.zeros(1, device=self.device))
            self.log_var_physics = nn.Parameter(torch.zeros(1, device=self.device))
            self.log_var_boundary = nn.Parameter(torch.zeros(1, device=self.device))
            self.optimizer.add_param_group(
                {
                    "params": [
                        self.log_var_data,
                        self.log_var_physics,
                        self.log_var_boundary,
                    ],
                    "lr": 1e-2,
                }
            )
        else:
            self.lambda_data = lambda_data
            self.lambda_physics = lambda_physics
            self.lambda_boundary = lambda_boundary

        logger.info(
            "pinn_trainer_initialized",
            adaptive_weights=adaptive_weights,
            device=str(device),
        )

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _sample_collocation(
        domain_bounds: torch.Tensor,
        n_points: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Sample uniformly-distributed collocation points.

        Args:
            domain_bounds: ``(D, 2)`` tensor with ``[lo, hi]`` per dimension.
            n_points: Number of collocation points to sample.
            device: Target device.

        Returns:
            Collocation points ``(n_points, D)`` with ``requires_grad=True``.
        """
        lo = domain_bounds[:, 0]
        hi = domain_bounds[:, 1]
        pts = lo + (hi - lo) * torch.rand(n_points, domain_bounds.shape[0], device=device)
        pts.requires_grad_(True)
        return pts

    # ---------------------------------------------------------- train step
    def train_step(
        self,
        x_data: torch.Tensor,
        y_data: torch.Tensor,
        physics_loss_fn: Callable[..., torch.Tensor],
        physics_inputs: tuple[torch.Tensor, ...],
        x_boundary: torch.Tensor | None = None,
        y_boundary: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Execute one training step.

        Args:
            x_data: Observation input coordinates ``(B_d, input_dim)``.
            y_data: Observation target values ``(B_d, output_dim)``.
            physics_loss_fn: Callable returning a scalar physics loss (e.g.
                ``model.physics_loss``).
            physics_inputs: Positional arguments forwarded to *physics_loss_fn*.
            x_boundary: Optional boundary-condition coordinates.
            y_boundary: Optional boundary-condition values.

        Returns:
            Dictionary of scalar loss components (``total``, ``data``,
            ``physics``, ``boundary``).
        """
        self.model.train()
        self.optimizer.zero_grad()

        # Data loss  (MSE)
        y_pred = self.model(x_data.to(self.device))
        loss_data = F.mse_loss(y_pred, y_data.to(self.device))

        # Physics loss  (PDE residual)
        loss_physics = physics_loss_fn(*physics_inputs)

        # Boundary loss
        if x_boundary is not None and y_boundary is not None:
            y_bc_pred = self.model(x_boundary.to(self.device))
            loss_boundary = F.mse_loss(y_bc_pred, y_boundary.to(self.device))
        else:
            loss_boundary = torch.tensor(0.0, device=self.device)

        # Weighted combination
        if self.adaptive_weights:
            precision_d = torch.exp(-self.log_var_data)
            precision_p = torch.exp(-self.log_var_physics)
            precision_b = torch.exp(-self.log_var_boundary)
            total = (
                precision_d * loss_data + self.log_var_data
                + precision_p * loss_physics + self.log_var_physics
                + precision_b * loss_boundary + self.log_var_boundary
            )
        else:
            total = (
                self.lambda_data * loss_data
                + self.lambda_physics * loss_physics
                + self.lambda_boundary * loss_boundary
            )

        total.backward()
        self.optimizer.step()

        return {
            "total": total.item(),
            "data": loss_data.item(),
            "physics": loss_physics.item(),
            "boundary": loss_boundary.item(),
        }

    # ---------------------------------------------------------- train loop
    def fit(
        self,
        x_data: torch.Tensor,
        y_data: torch.Tensor,
        physics_loss_fn: Callable[..., torch.Tensor],
        domain_bounds: torch.Tensor,
        n_collocation: int = 2048,
        epochs: int = 1000,
        x_boundary: torch.Tensor | None = None,
        y_boundary: torch.Tensor | None = None,
        log_every: int = 100,
    ) -> list[dict[str, float]]:
        """Full training loop with collocation-point resampling.

        Args:
            x_data: Observation coordinates.
            y_data: Observation values.
            physics_loss_fn: Physics-loss callable on collocation points.
            domain_bounds: ``(D, 2)`` bounds for collocation sampling.
            n_collocation: Number of collocation points per epoch.
            epochs: Total training epochs.
            x_boundary: Boundary-condition coordinates (optional).
            y_boundary: Boundary-condition values (optional).
            log_every: Logging frequency.

        Returns:
            List of loss-dict history (one per epoch).
        """
        history: list[dict[str, float]] = []
        domain_bounds = domain_bounds.to(self.device)

        for epoch in range(1, epochs + 1):
            # Resample collocation points each epoch
            x_coll = self._sample_collocation(
                domain_bounds, n_collocation, self.device,
            )

            losses = self.train_step(
                x_data=x_data,
                y_data=y_data,
                physics_loss_fn=physics_loss_fn,
                physics_inputs=(x_coll,),
                x_boundary=x_boundary,
                y_boundary=y_boundary,
            )
            history.append(losses)

            if epoch % log_every == 0 or epoch == 1:
                logger.info(
                    "pinn_train_epoch",
                    epoch=epoch,
                    **{k: f"{v:.6f}" for k, v in losses.items()},
                )

        return history
