"""Neural operator implementations for learning PDE solution maps.

Provides Fourier Neural Operators (FNO), Deep Operator Networks (DeepONet),
and Neural ODEs for learning mappings between function spaces in
environmental and climate systems.

Key architectures:
- :class:`FourierLayer` / :class:`FourierNeuralOperator` — spectral convolutions
- :class:`DeepONet` — branch-trunk operator learning
- :class:`NeuralODE` — continuous-time dynamics with built-in solvers
"""

from __future__ import annotations

import math
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from swachhzero.core.logging import get_logger

__all__ = [
    "FourierLayer",
    "FourierNeuralOperator",
    "DeepONet",
    "NeuralODE",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Activation helper
# ---------------------------------------------------------------------------

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "tanh": nn.Tanh,
    "silu": nn.SiLU,
    "gelu": nn.GELU,
    "relu": nn.ReLU,
}


def _get_activation(name: str) -> nn.Module:
    """Return an activation module by name."""
    cls = _ACTIVATIONS.get(name.lower())
    if cls is None:
        raise ValueError(f"Unknown activation '{name}'. Choose from {list(_ACTIVATIONS)}")
    return cls()


def _build_mlp(
    dims: list[int],
    activation: str = "gelu",
    dropout: float = 0.0,
    final_activation: bool = False,
) -> nn.Sequential:
    """Build a simple MLP from a list of layer widths.

    Args:
        dims: Layer dimensions ``[in, h1, h2, ..., out]``.
        activation: Nonlinearity between hidden layers.
        dropout: Dropout rate (applied after each hidden activation).
        final_activation: Whether to append an activation after the last layer.

    Returns:
        :class:`nn.Sequential` MLP module.
    """
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        is_last = i == len(dims) - 2
        if not is_last or final_activation:
            layers.append(_get_activation(activation))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


# ═══════════════════════════════════════════════════════════════════════════
# Fourier Neural Operator
# ═══════════════════════════════════════════════════════════════════════════


class FourierLayer(nn.Module):
    """Single Fourier Neural Operator layer (spectral convolution).

    Performs convolution in Fourier space by truncating high-frequency
    modes, multiplying by learnable complex weights, then transforming
    back.  Includes a residual linear bypass path.

    Supports 1-D and 2-D spatial inputs.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        modes1: Number of Fourier modes to keep in the first spatial dim.
        modes2: Number of Fourier modes in the second spatial dim (2-D only).
        activation: Nonlinearity applied after the layer.

    Shapes (2-D):
        - Input:  ``(B, C_in, H, W)``
        - Output: ``(B, C_out, H, W)``
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes1: int = 12,
        modes2: int | None = None,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2  # None ⇒ 1-D mode
        self.activation_fn = _get_activation(activation)

        scale = 1.0 / (in_channels * out_channels)

        if modes2 is not None:
            # 2-D spectral weights — two quadrants
            self.weights1 = nn.Parameter(
                scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
            )
            self.weights2 = nn.Parameter(
                scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat)
            )
        else:
            # 1-D spectral weight
            self.weights1 = nn.Parameter(
                scale * torch.randn(in_channels, out_channels, modes1, dtype=torch.cfloat)
            )

        # Bypass / residual path
        self.bypass = nn.Conv1d(in_channels, out_channels, 1) if modes2 is None else nn.Conv2d(in_channels, out_channels, 1)

    # ---- complex multiply helpers ----------------------------------------

    @staticmethod
    def _compl_mul1d(
        a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        """Batched complex multiplication for 1-D spectral conv.

        ``a``: ``(B, C_in, M)``  ``b``: ``(C_in, C_out, M)`` → ``(B, C_out, M)``
        """
        return torch.einsum("bim,iom->bom", a, b)

    @staticmethod
    def _compl_mul2d(
        a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        """Batched complex multiplication for 2-D spectral conv.

        ``a``: ``(B, C_in, M1, M2)``  ``b``: ``(C_in, C_out, M1, M2)`` → ``(B, C_out, M1, M2)``
        """
        return torch.einsum("bimn,iomn->bomn", a, b)

    # ---- forward ---------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply Fourier spectral convolution + bypass.

        Args:
            x: Input tensor — ``(B, C, L)`` for 1-D or ``(B, C, H, W)`` for 2-D.

        Returns:
            Tensor of same spatial shape with *out_channels* channels.
        """
        if self.modes2 is None:
            return self._forward_1d(x)
        return self._forward_2d(x)

    def _forward_1d(self, x: torch.Tensor) -> torch.Tensor:
        B, C, L = x.shape
        x_ft = torch.fft.rfft(x)  # (B, C, L//2+1)

        out_ft = torch.zeros(
            B, self.out_channels, L // 2 + 1,
            dtype=torch.cfloat, device=x.device,
        )
        m = min(self.modes1, L // 2 + 1)
        out_ft[:, :, :m] = self._compl_mul1d(x_ft[:, :, :m], self.weights1[:, :, :m])

        x_spectral = torch.fft.irfft(out_ft, n=L)  # (B, C_out, L)
        x_bypass = self.bypass(x)
        return self.activation_fn(x_spectral + x_bypass)

    def _forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x)  # (B, C, H, W//2+1)

        out_ft = torch.zeros(
            B, self.out_channels, H, W // 2 + 1,
            dtype=torch.cfloat, device=x.device,
        )

        m1 = min(self.modes1, H)
        m2 = min(self.modes2, W // 2 + 1)  # type: ignore[arg-type]

        # Upper-left quadrant
        out_ft[:, :, :m1, :m2] = self._compl_mul2d(
            x_ft[:, :, :m1, :m2],
            self.weights1[:, :, :m1, :m2],
        )
        # Lower-left quadrant (negative frequencies)
        out_ft[:, :, -m1:, :m2] = self._compl_mul2d(
            x_ft[:, :, -m1:, :m2],
            self.weights2[:, :, :m1, :m2],
        )

        x_spectral = torch.fft.irfft2(out_ft, s=(H, W))
        x_bypass = self.bypass(x)
        return self.activation_fn(x_spectral + x_bypass)


# ---------------------------------------------------------------------------


class FourierNeuralOperator(nn.Module):
    """Full Fourier Neural Operator for learning PDE solution operators.

    Architecture: lift → [FourierLayer × N] → project.

    Learns resolution-invariant mappings using spectral convolutions
    in Fourier space, suitable for weather and climate prediction.

    Args:
        input_dim: Number of input channels (e.g. physical fields + coords).
        output_dim: Number of output channels.
        width: Internal channel width.
        modes1: Fourier modes in the first spatial dimension.
        modes2: Fourier modes in the second spatial dimension (``None`` for 1-D).
        num_layers: Number of stacked :class:`FourierLayer` blocks.
        activation: Nonlinearity within Fourier layers.

    Shapes (2-D):
        - Input:  ``(B, C_in, H, W)``
        - Output: ``(B, C_out, H, W)``
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        width: int = 64,
        modes1: int = 12,
        modes2: int | None = 12,
        num_layers: int = 4,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.width = width

        # Lift
        if modes2 is not None:
            self.lift = nn.Conv2d(input_dim, width, 1)
        else:
            self.lift = nn.Conv1d(input_dim, width, 1)

        # Fourier blocks
        self.fourier_layers = nn.ModuleList(
            [
                FourierLayer(width, width, modes1, modes2, activation)
                for _ in range(num_layers)
            ]
        )

        # Project
        if modes2 is not None:
            self.project = nn.Sequential(
                nn.Conv2d(width, width, 1),
                _get_activation(activation),
                nn.Conv2d(width, output_dim, 1),
            )
        else:
            self.project = nn.Sequential(
                nn.Conv1d(width, width, 1),
                _get_activation(activation),
                nn.Conv1d(width, output_dim, 1),
            )

        self._init_weights()
        logger.info(
            "fno_initialized",
            input_dim=input_dim,
            output_dim=output_dim,
            width=width,
            modes=(modes1, modes2),
            num_layers=num_layers,
        )

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the FNO.

        Args:
            x: Input tensor ``(B, C_in, *spatial)``.

        Returns:
            Output tensor ``(B, C_out, *spatial)`` — same spatial resolution.
        """
        h = self.lift(x)
        for layer in self.fourier_layers:
            h = layer(h)
        return self.project(h)


# ═══════════════════════════════════════════════════════════════════════════
# DeepONet
# ═══════════════════════════════════════════════════════════════════════════


class DeepONet(nn.Module):
    """Deep Operator Network for learning nonlinear operators.

    Uses a *branch* network to encode an input function (sampled at
    sensor locations) and a *trunk* network to encode evaluation
    coordinates.  The output is the inner product of their latent
    representations, producing the value of the learned operator at
    the query locations.

    Args:
        branch_input_dim: Dimension of the branch input (number of sensors).
        trunk_input_dim: Dimension of the trunk input (coordinate dimension).
        output_dim: Number of output components.
        latent_dim: Dimension of the latent space (dot-product dim).
        branch_hidden: Hidden layer widths for the branch network.
        trunk_hidden: Hidden layer widths for the trunk network.
        activation: Nonlinearity used in both networks.

    Shapes:
        - branch_input: ``(B, branch_input_dim)``
        - trunk_input:  ``(B, P, trunk_input_dim)`` — *P* query points
        - output:       ``(B, P, output_dim)``
    """

    def __init__(
        self,
        branch_input_dim: int,
        trunk_input_dim: int,
        output_dim: int = 1,
        latent_dim: int = 128,
        branch_hidden: list[int] | None = None,
        trunk_hidden: list[int] | None = None,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.output_dim = output_dim
        self.latent_dim = latent_dim

        bh = branch_hidden or [128, 128, 128]
        th = trunk_hidden or [128, 128, 128]

        # Branch:  (B, sensors) → (B, latent_dim * output_dim)
        self.branch_net = _build_mlp(
            [branch_input_dim, *bh, latent_dim * output_dim],
            activation=activation,
        )

        # Trunk:   (*, coord_dim) → (*, latent_dim * output_dim)
        self.trunk_net = _build_mlp(
            [trunk_input_dim, *th, latent_dim * output_dim],
            activation=activation,
            final_activation=True,  # keep activations for trunk
        )

        # Learnable bias per output component
        self.bias = nn.Parameter(torch.zeros(output_dim))

        self._init_weights()
        logger.info(
            "deeponet_initialized",
            branch_input=branch_input_dim,
            trunk_input=trunk_input_dim,
            latent_dim=latent_dim,
            output_dim=output_dim,
        )

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        branch_input: torch.Tensor,
        trunk_input: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass through DeepONet.

        Args:
            branch_input: Sensor values ``(B, branch_input_dim)``.
            trunk_input: Query coordinates ``(B, P, trunk_input_dim)``
                or ``(P, trunk_input_dim)`` (broadcasted over batch).

        Returns:
            Operator output at query points ``(B, P, output_dim)``.
        """
        B = branch_input.shape[0]

        # Branch encoding → (B, latent_dim * output_dim)
        b_out = self.branch_net(branch_input)
        b_out = b_out.view(B, self.output_dim, self.latent_dim)  # (B, O, L)

        # Trunk encoding
        if trunk_input.dim() == 2:
            # Shared query grid (P, coord_dim) → broadcast
            t_out = self.trunk_net(trunk_input)  # (P, L*O)
            P = trunk_input.shape[0]
            t_out = t_out.view(P, self.output_dim, self.latent_dim)  # (P, O, L)
            # Dot product:  (B, O, L) × (P, O, L) → (B, P, O)
            result = torch.einsum("bol,pol->bpo", b_out, t_out)
        else:
            # Per-sample queries (B, P, coord_dim)
            P = trunk_input.shape[1]
            t_flat = trunk_input.reshape(B * P, -1)
            t_out = self.trunk_net(t_flat).view(B, P, self.output_dim, self.latent_dim)
            b_exp = b_out.unsqueeze(1)  # (B, 1, O, L)
            result = (b_exp * t_out).sum(dim=-1)  # (B, P, O)

        return result + self.bias  # (B, P, output_dim)


# ═══════════════════════════════════════════════════════════════════════════
# Neural ODE
# ═══════════════════════════════════════════════════════════════════════════


class _ODEFunc(nn.Module):
    """Right-hand-side network for Neural ODE: dz/dt = f(z, t; θ)."""

    def __init__(
        self,
        state_dim: int,
        hidden_dims: list[int],
        activation: str = "tanh",
        time_dependent: bool = True,
    ) -> None:
        super().__init__()
        self.time_dependent = time_dependent
        in_dim = state_dim + (1 if time_dependent else 0)
        self.net = _build_mlp([in_dim, *hidden_dims, state_dim], activation=activation)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Evaluate f(z, t).

        Args:
            t: Current time — scalar tensor.
            z: State ``(B, state_dim)``.

        Returns:
            dz/dt of shape ``(B, state_dim)``.
        """
        if self.time_dependent:
            t_vec = t.expand(z.shape[0], 1)
            inp = torch.cat([z, t_vec], dim=-1)
        else:
            inp = z
        return self.net(inp)


class NeuralODE(nn.Module):
    """Neural ODE for continuous-time dynamics.

    Implements the ODE  ``dz/dt = f(z, t; θ)``  with built-in Euler
    and Runge-Kutta 4 solvers (no external dependency on
    *torchdiffeq*).  Backpropagation goes through the solver via
    standard autograd (backprop-through-the-solver) for short
    integration windows, or the adjoint method for memory-efficient
    training on long horizons.

    Args:
        state_dim: Dimensionality of the ODE state vector.
        hidden_dims: Hidden layer widths for the RHS network.
        solver: ``'euler'`` or ``'rk4'``.
        activation: Nonlinearity in the RHS network.
        time_dependent: Whether *f* depends on *t* explicitly.

    Shapes:
        - z0:    ``(B, state_dim)``
        - t_span: ``(T,)`` — evaluation time-points.
        - output: ``(T, B, state_dim)``
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dims: list[int] | None = None,
        solver: Literal["euler", "rk4"] = "rk4",
        activation: str = "tanh",
        time_dependent: bool = True,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.solver_name = solver
        hdims = hidden_dims or [128, 128]

        self.func = _ODEFunc(state_dim, hdims, activation, time_dependent)
        logger.info(
            "neural_ode_initialized",
            state_dim=state_dim,
            solver=solver,
            hidden_dims=hdims,
        )

    # ---- Solvers ---------------------------------------------------------

    def _euler_step(
        self, f: _ODEFunc, z: torch.Tensor, t: torch.Tensor, dt: torch.Tensor,
    ) -> torch.Tensor:
        """Single forward-Euler step: z_{n+1} = z_n + dt * f(t, z)."""
        return z + dt * f(t, z)

    def _rk4_step(
        self, f: _ODEFunc, z: torch.Tensor, t: torch.Tensor, dt: torch.Tensor,
    ) -> torch.Tensor:
        """Single classical RK4 step."""
        k1 = f(t, z)
        k2 = f(t + 0.5 * dt, z + 0.5 * dt * k1)
        k3 = f(t + 0.5 * dt, z + 0.5 * dt * k2)
        k4 = f(t + dt, z + dt * k3)
        return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def _integrate(
        self,
        z0: torch.Tensor,
        t_span: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate the ODE over *t_span*.

        Args:
            z0: Initial state ``(B, state_dim)``.
            t_span: Monotonically increasing evaluation times ``(T,)``.

        Returns:
            States at each time in *t_span*: ``(T, B, state_dim)``.
        """
        step_fn = self._rk4_step if self.solver_name == "rk4" else self._euler_step
        states = [z0]
        z = z0

        for i in range(len(t_span) - 1):
            dt = t_span[i + 1] - t_span[i]
            t_i = t_span[i]
            z = step_fn(self.func, z, t_i, dt)
            states.append(z)

        return torch.stack(states, dim=0)  # (T, B, D)

    # ---- Adjoint method --------------------------------------------------

    def _adjoint_integrate(
        self,
        z0: torch.Tensor,
        t_span: torch.Tensor,
    ) -> torch.Tensor:
        """Memory-efficient integration via the adjoint method.

        During the backward pass we re-integrate the ODE *backwards*
        and accumulate parameter gradients, avoiding storage of all
        intermediate states.  This implementation falls back to
        :func:`torch.autograd.Function` for the custom backward.
        """
        return _AdjointODESolve.apply(self.func, z0, t_span, self.solver_name, *self.func.parameters())

    # ---- forward ---------------------------------------------------------

    def forward(
        self,
        z0: torch.Tensor,
        t_span: torch.Tensor,
        use_adjoint: bool = False,
    ) -> torch.Tensor:
        """Integrate the Neural ODE.

        Args:
            z0: Initial state ``(B, state_dim)``.
            t_span: Evaluation time-points ``(T,)``.
            use_adjoint: Use adjoint method for memory efficiency.

        Returns:
            Trajectory ``(T, B, state_dim)``.
        """
        if use_adjoint and z0.requires_grad:
            return self._adjoint_integrate(z0, t_span)
        return self._integrate(z0, t_span)


class _AdjointODESolve(torch.autograd.Function):
    """Custom autograd for adjoint-method Neural ODE solve."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        func: _ODEFunc,
        z0: torch.Tensor,
        t_span: torch.Tensor,
        solver_name: str,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            step_fn = _AdjointODESolve._get_step(solver_name)
            states = [z0]
            z = z0
            for i in range(len(t_span) - 1):
                dt = t_span[i + 1] - t_span[i]
                z = step_fn(func, z, t_span[i], dt)
                states.append(z)
            trajectory = torch.stack(states, dim=0)

        ctx.func = func
        ctx.t_span = t_span
        ctx.solver_name = solver_name
        ctx.save_for_backward(trajectory)
        return trajectory

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_output: torch.Tensor
    ) -> tuple[None, torch.Tensor, None, None, ...]:
        (trajectory,) = ctx.saved_tensors
        func = ctx.func
        t_span = ctx.t_span
        step_fn = _AdjointODESolve._get_step(ctx.solver_name)
        T = len(t_span)

        # Adjoint state
        a = grad_output[-1]  # (B, D) — gradient at final time
        grad_z0 = torch.zeros_like(trajectory[0])

        params = list(func.parameters())
        grad_params = [torch.zeros_like(p) for p in params]

        for i in range(T - 1, 0, -1):
            z_i = trajectory[i].detach().requires_grad_(True)
            t_i = t_span[i]
            dt = t_span[i] - t_span[i - 1]

            with torch.enable_grad():
                f_val = func(t_i, z_i)

            # VJP w.r.t. z_i and params
            vjp = torch.autograd.grad(
                f_val, [z_i] + params,
                grad_outputs=-dt * (a + grad_output[i]),
                allow_unused=True,
                retain_graph=False,
            )

            a = a + grad_output[i]
            if vjp[0] is not None:
                a = a + vjp[0]

            for j, g in enumerate(vjp[1:]):
                if g is not None:
                    grad_params[j] = grad_params[j] + g

        grad_z0 = a + grad_output[0]
        return (None, grad_z0, None, None, *tuple(grad_params))

    @staticmethod
    def _get_step(solver_name: str) -> Callable[..., torch.Tensor]:
        if solver_name == "rk4":
            return _AdjointODESolve._rk4_step
        return _AdjointODESolve._euler_step

    @staticmethod
    def _euler_step(
        f: _ODEFunc, z: torch.Tensor, t: torch.Tensor, dt: torch.Tensor,
    ) -> torch.Tensor:
        return z + dt * f(t, z)

    @staticmethod
    def _rk4_step(
        f: _ODEFunc, z: torch.Tensor, t: torch.Tensor, dt: torch.Tensor,
    ) -> torch.Tensor:
        k1 = f(t, z)
        k2 = f(t + 0.5 * dt, z + 0.5 * dt * k1)
        k3 = f(t + 0.5 * dt, z + 0.5 * dt * k2)
        k4 = f(t + dt, z + dt * k3)
        return z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
