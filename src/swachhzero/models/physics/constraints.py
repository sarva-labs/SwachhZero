"""Physical constraint layers for neural network architectures.

Provides differentiable constraint layers that enforce conservation
laws, boundary conditions, positivity, symmetry, and other physical
invariants in model outputs via soft-penalty or hard-projection.

All constraints share a common interface through :class:`PhysicsConstraint`
and can be combined into a weighted :class:`PhysicsLoss`.
"""

from __future__ import annotations

import abc
import math
from typing import Any, Callable, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from swachhzero.core.logging import get_logger

__all__ = [
    "PhysicsConstraint",
    "ConservationConstraint",
    "BoundaryCondition",
    "PositivityConstraint",
    "SymmetryConstraint",
    "PhysicsLoss",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Autograd helper
# ---------------------------------------------------------------------------


def _grad(
    outputs: torch.Tensor,
    inputs: torch.Tensor,
    *,
    create_graph: bool = True,
) -> torch.Tensor:
    """Compute ∂outputs/∂inputs via :func:`torch.autograd.grad`.

    Args:
        outputs: Tensor of shape ``(B, 1)`` or ``(B,)``.
        inputs: Tensor w.r.t. which we differentiate ``(B, D)``.
        create_graph: Retain graph for higher-order derivatives.

    Returns:
        Gradient tensor of same shape as *inputs*.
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


# ═══════════════════════════════════════════════════════════════════════════
# Abstract base
# ═══════════════════════════════════════════════════════════════════════════


class PhysicsConstraint(abc.ABC):
    """Abstract base class for physics constraints.

    Every constraint must implement two methods:

    * :meth:`compute_residual` — returns a residual tensor whose norm
      should be driven to zero.
    * :meth:`compute_loss` — returns a scalar loss term.
    """

    def __init__(self, weight: float = 1.0, name: str = "") -> None:
        self.weight = weight
        self.name = name or self.__class__.__name__

    @abc.abstractmethod
    def compute_residual(
        self, model: nn.Module, inputs: torch.Tensor
    ) -> torch.Tensor:
        """Compute raw constraint residual.

        Args:
            model: The neural network whose outputs we constrain.
            inputs: Input coordinates ``(B, D)`` (must allow ``requires_grad``).

        Returns:
            Residual tensor — any shape; will be squared & meaned in
            :meth:`compute_loss`.
        """
        ...

    def compute_loss(
        self, model: nn.Module, inputs: torch.Tensor
    ) -> torch.Tensor:
        """Compute scalar constraint loss (default: mean squared residual).

        Args:
            model: Neural network.
            inputs: Collocation / evaluation points.

        Returns:
            Weighted scalar loss.
        """
        residual = self.compute_residual(model, inputs)
        return self.weight * torch.mean(residual ** 2)


# ═══════════════════════════════════════════════════════════════════════════
# Conservation: ∇·F = 0  or  ∫ρ dV = const
# ═══════════════════════════════════════════════════════════════════════════


class ConservationConstraint(PhysicsConstraint):
    """Enforce conservation (divergence-free) via automatic differentiation.

    Computes the divergence of the model output vector field and penalises
    non-zero values::

        ∇·F = ∂F₁/∂x₁ + ∂F₂/∂x₂ + … = 0

    The model must output a vector field whose spatial dimension matches
    the number of coordinate columns selected by *spatial_dims*.

    Args:
        spatial_dims: Indices of the spatial coordinate columns in the
            input tensor (e.g. ``[0, 1, 2]`` for x, y, z).
        field_dims: Indices of the output columns that form the vector
            field (e.g. ``[0, 1, 2]`` for u, v, w).
        weight: Multiplier for the loss term.
    """

    def __init__(
        self,
        spatial_dims: list[int] | None = None,
        field_dims: list[int] | None = None,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight, name="conservation")
        self.spatial_dims = spatial_dims or [0, 1, 2]
        self.field_dims = field_dims or [0, 1, 2]
        if len(self.spatial_dims) != len(self.field_dims):
            raise ValueError(
                "spatial_dims and field_dims must have the same length "
                f"(got {len(self.spatial_dims)} vs {len(self.field_dims)})"
            )
        logger.info(
            "conservation_constraint_created",
            spatial_dims=self.spatial_dims,
            field_dims=self.field_dims,
        )

    def compute_residual(
        self, model: nn.Module, inputs: torch.Tensor
    ) -> torch.Tensor:
        """Compute divergence ∇·F of the model's vector field.

        Args:
            model: Network returning ``(B, ≥ max(field_dims)+1)`` outputs.
            inputs: Coordinates ``(B, D)`` with ``requires_grad=True``.

        Returns:
            Divergence residual ``(B, 1)``.
        """
        inputs = inputs.requires_grad_(True)
        outputs = model(inputs)

        divergence = torch.zeros(inputs.shape[0], 1, device=inputs.device)
        for s_dim, f_dim in zip(self.spatial_dims, self.field_dims):
            field_component = outputs[:, f_dim : f_dim + 1]  # (B, 1)
            grads = _grad(field_component, inputs)  # (B, D)
            divergence = divergence + grads[:, s_dim : s_dim + 1]

        return divergence


# ═══════════════════════════════════════════════════════════════════════════
# Boundary conditions  (Dirichlet / Neumann / Periodic)
# ═══════════════════════════════════════════════════════════════════════════


class BoundaryCondition(PhysicsConstraint):
    """Boundary-condition enforcement for PINNs.

    Supports three types:

    * **Dirichlet** — fixed value on the boundary:  ``u(x_b) = g(x_b)``
    * **Neumann** — fixed normal gradient:  ``∂u/∂n|_{x_b} = h(x_b)``
    * **Periodic** — matching values at opposite boundaries:
      ``u(x_lo) = u(x_hi)``

    Args:
        bc_type: ``'dirichlet'``, ``'neumann'``, or ``'periodic'``.
        normal_dim: For Neumann BCs, the coordinate index of the outward
            normal direction.
        weight: Loss weight multiplier.
    """

    def __init__(
        self,
        bc_type: Literal["dirichlet", "neumann", "periodic"] = "dirichlet",
        normal_dim: int = 0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight, name=f"bc_{bc_type}")
        self.bc_type = bc_type
        self.normal_dim = normal_dim

    # The generic `compute_residual` from the base class is not the main
    # entry-point for BCs; instead callers use `compute_bc_loss` which
    # accepts boundary data.  We provide a thin adapter.

    def compute_residual(
        self, model: nn.Module, inputs: torch.Tensor
    ) -> torch.Tensor:
        """Not used directly — see :meth:`compute_bc_loss`."""
        raise NotImplementedError(
            "Use compute_bc_loss(model, boundary_points, values) instead."
        )

    def compute_bc_loss(
        self,
        model: nn.Module,
        boundary_points: torch.Tensor,
        values: torch.Tensor | None = None,
        paired_points: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute boundary-condition loss.

        Args:
            model: Neural network.
            boundary_points: Coordinates on the boundary ``(B_b, D)``.
            values: Target values for Dirichlet / Neumann ``(B_b, O)``.
            paired_points: For periodic BCs, the matching boundary coords.

        Returns:
            Scalar loss.
        """
        if self.bc_type == "dirichlet":
            return self._dirichlet_loss(model, boundary_points, values)
        if self.bc_type == "neumann":
            return self._neumann_loss(model, boundary_points, values)
        if self.bc_type == "periodic":
            return self._periodic_loss(model, boundary_points, paired_points)
        raise ValueError(f"Unknown BC type: {self.bc_type}")

    # ---- Dirichlet -------------------------------------------------------

    def _dirichlet_loss(
        self,
        model: nn.Module,
        pts: torch.Tensor,
        values: torch.Tensor | None,
    ) -> torch.Tensor:
        """MSE between model output and prescribed boundary values."""
        if values is None:
            raise ValueError("Dirichlet BC requires `values`.")
        pred = model(pts)
        return self.weight * F.mse_loss(pred, values)

    # ---- Neumann ---------------------------------------------------------

    def _neumann_loss(
        self,
        model: nn.Module,
        pts: torch.Tensor,
        values: torch.Tensor | None,
    ) -> torch.Tensor:
        """MSE between normal gradient and prescribed values."""
        if values is None:
            raise ValueError("Neumann BC requires `values`.")
        pts = pts.requires_grad_(True)
        pred = model(pts)  # (B, O)

        loss = torch.tensor(0.0, device=pts.device)
        for o in range(pred.shape[1]):
            g = _grad(pred[:, o : o + 1], pts)  # (B, D)
            normal_grad = g[:, self.normal_dim : self.normal_dim + 1]
            loss = loss + F.mse_loss(normal_grad, values[:, o : o + 1])

        return self.weight * loss

    # ---- Periodic --------------------------------------------------------

    def _periodic_loss(
        self,
        model: nn.Module,
        pts: torch.Tensor,
        paired: torch.Tensor | None,
    ) -> torch.Tensor:
        """MSE between predictions at paired boundary locations."""
        if paired is None:
            raise ValueError("Periodic BC requires `paired_points`.")
        pred_lo = model(pts)
        pred_hi = model(paired)
        return self.weight * F.mse_loss(pred_lo, pred_hi)


# ═══════════════════════════════════════════════════════════════════════════
# Positivity (non-negativity)
# ═══════════════════════════════════════════════════════════════════════════


class PositivityConstraint(PhysicsConstraint):
    """Penalise negative predictions for inherently non-negative quantities.

    Uses a softplus-based penalty so that the gradient is smooth::

        penalty = mean(softplus(-y)²)

    This is appropriate for concentration, temperature (Kelvin), pressure,
    density, etc.

    Args:
        output_dims: Which output columns to constrain (default: all).
        beta: Softplus sharpness — higher values approximate ReLU.
        weight: Loss weight multiplier.
    """

    def __init__(
        self,
        output_dims: list[int] | None = None,
        beta: float = 5.0,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight, name="positivity")
        self.output_dims = output_dims
        self.beta = beta

    def compute_residual(
        self, model: nn.Module, inputs: torch.Tensor
    ) -> torch.Tensor:
        """Return softplus(-y) for selected output dimensions.

        Args:
            model: Neural network.
            inputs: Input points ``(B, D)``.

        Returns:
            Penalty values ``(B, K)`` where *K* is the number of
            constrained output dimensions.
        """
        pred = model(inputs)
        if self.output_dims is not None:
            pred = pred[:, self.output_dims]
        return F.softplus(-pred, beta=self.beta)


# ═══════════════════════════════════════════════════════════════════════════
# Symmetry
# ═══════════════════════════════════════════════════════════════════════════


class SymmetryConstraint(PhysicsConstraint):
    """Enforce physical symmetry (rotational, translational, reflective).

    Augments the loss with a penalty measuring how much the model's
    output changes under a specified symmetry transformation of the input.

    Supported transformations:

    * **reflection** — negate one coordinate axis.
    * **translation** — shift a coordinate by *δ*.
    * **rotation_2d** — rotate two coordinate axes by angle *θ*.

    Args:
        sym_type: ``'reflection'``, ``'translation'``, or ``'rotation_2d'``.
        axis: Coordinate axis index for reflection / translation.
        axis2: Second axis for 2-D rotation.
        angle: Rotation angle in radians (for ``rotation_2d``).
        shift: Translation magnitude (for ``translation``).
        weight: Loss weight multiplier.
    """

    def __init__(
        self,
        sym_type: Literal["reflection", "translation", "rotation_2d"] = "reflection",
        axis: int = 0,
        axis2: int = 1,
        angle: float = math.pi / 4,
        shift: float = 0.1,
        weight: float = 1.0,
    ) -> None:
        super().__init__(weight=weight, name=f"symmetry_{sym_type}")
        self.sym_type = sym_type
        self.axis = axis
        self.axis2 = axis2
        self.angle = angle
        self.shift = shift

    def _transform(self, inputs: torch.Tensor) -> torch.Tensor:
        """Apply the symmetry transformation to input coordinates.

        Args:
            inputs: ``(B, D)`` coordinate tensor.

        Returns:
            Transformed coordinates ``(B, D)``.
        """
        x = inputs.clone()
        if self.sym_type == "reflection":
            x[:, self.axis] = -x[:, self.axis]
        elif self.sym_type == "translation":
            x[:, self.axis] = x[:, self.axis] + self.shift
        elif self.sym_type == "rotation_2d":
            cos_a = math.cos(self.angle)
            sin_a = math.sin(self.angle)
            x1 = inputs[:, self.axis]
            x2 = inputs[:, self.axis2]
            x[:, self.axis] = cos_a * x1 - sin_a * x2
            x[:, self.axis2] = sin_a * x1 + cos_a * x2
        else:
            raise ValueError(f"Unknown symmetry type: {self.sym_type}")
        return x

    def compute_residual(
        self, model: nn.Module, inputs: torch.Tensor
    ) -> torch.Tensor:
        """Compute output difference under symmetry transformation.

        Args:
            model: Neural network.
            inputs: Collocation points ``(B, D)``.

        Returns:
            Difference tensor ``(B, O)`` between original and
            transformed predictions.
        """
        pred_orig = model(inputs)
        x_sym = self._transform(inputs)
        pred_sym = model(x_sym)
        return pred_orig - pred_sym


# ═══════════════════════════════════════════════════════════════════════════
# Combined physics loss
# ═══════════════════════════════════════════════════════════════════════════


class PhysicsLoss(nn.Module):
    """Combine data loss, PDE residuals, BCs, and soft constraints.

    Supports fixed or adaptive weighting.  When *adaptive=True* each
    loss component's weight is adjusted via gradient-norm balancing
    (GradNorm-lite) so that no single term dominates.

    Args:
        data_weight: Weight for the data-fit (MSE) term.
        pde_weight: Weight for the PDE residual term.
        bc_weight: Weight for the boundary-condition term.
        constraints: Optional list of :class:`PhysicsConstraint` instances.
        adaptive: Enable gradient-norm adaptive weighting.

    Example::

        physics_loss = PhysicsLoss(
            data_weight=1.0,
            pde_weight=1.0,
            constraints=[PositivityConstraint(), ConservationConstraint()],
        )
        losses = physics_loss(
            model=pinn,
            x_data=x_obs, y_data=y_obs,
            x_collocation=x_coll,
        )
    """

    def __init__(
        self,
        data_weight: float = 1.0,
        pde_weight: float = 1.0,
        bc_weight: float = 1.0,
        constraints: list[PhysicsConstraint] | None = None,
        adaptive: bool = False,
    ) -> None:
        super().__init__()
        self.constraints = constraints or []
        self.adaptive = adaptive

        if adaptive:
            # Learnable log-weights  (uncertainty-based weighting)
            self.log_w_data = nn.Parameter(torch.tensor(math.log(data_weight)))
            self.log_w_pde = nn.Parameter(torch.tensor(math.log(pde_weight)))
            self.log_w_bc = nn.Parameter(torch.tensor(math.log(bc_weight)))
            self.log_w_constraints = nn.ParameterList(
                [
                    nn.Parameter(torch.tensor(math.log(c.weight)))
                    for c in self.constraints
                ]
            )
        else:
            self.w_data = data_weight
            self.w_pde = pde_weight
            self.w_bc = bc_weight

        logger.info(
            "physics_loss_created",
            n_constraints=len(self.constraints),
            adaptive=adaptive,
        )

    # ---- weight accessors ------------------------------------------------

    def _get_weights(self) -> dict[str, float | torch.Tensor]:
        """Return current effective weights for each loss component."""
        if self.adaptive:
            return {
                "data": torch.exp(self.log_w_data),
                "pde": torch.exp(self.log_w_pde),
                "bc": torch.exp(self.log_w_bc),
            }
        return {
            "data": self.w_data,
            "pde": self.w_pde,
            "bc": self.w_bc,
        }

    # ---- forward ---------------------------------------------------------

    def forward(
        self,
        model: nn.Module,
        x_data: torch.Tensor,
        y_data: torch.Tensor,
        pde_residual: torch.Tensor | None = None,
        x_collocation: torch.Tensor | None = None,
        x_boundary: torch.Tensor | None = None,
        y_boundary: torch.Tensor | None = None,
        boundary_conditions: list[BoundaryCondition] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute the combined physics-informed loss.

        Args:
            model: Neural network (a PINN or similar).
            x_data: Observation coordinates ``(B_d, D)``.
            y_data: Observation targets ``(B_d, O)``.
            pde_residual: Pre-computed PDE residual ``(B_c,)``; if *None*
                the PDE term is skipped.
            x_collocation: Collocation points for constraint evaluation.
            x_boundary: Boundary points (used by *boundary_conditions*).
            y_boundary: Boundary target values.
            boundary_conditions: List of :class:`BoundaryCondition` instances.

        Returns:
            Dictionary mapping component names to scalar loss tensors,
            including ``'total'``.
        """
        w = self._get_weights()
        losses: dict[str, torch.Tensor] = {}
        device = x_data.device

        # 1) Data loss
        y_pred = model(x_data)
        loss_data = F.mse_loss(y_pred, y_data)
        losses["data"] = loss_data

        # 2) PDE residual
        if pde_residual is not None:
            loss_pde = torch.mean(pde_residual ** 2)
        else:
            loss_pde = torch.tensor(0.0, device=device)
        losses["pde"] = loss_pde

        # 3) Boundary conditions
        loss_bc = torch.tensor(0.0, device=device)
        if boundary_conditions and x_boundary is not None:
            for bc in boundary_conditions:
                loss_bc = loss_bc + bc.compute_bc_loss(
                    model, x_boundary, y_boundary
                )
        losses["boundary"] = loss_bc

        # 4) Soft physics constraints
        loss_constr = torch.tensor(0.0, device=device)
        if self.constraints and x_collocation is not None:
            for i, c in enumerate(self.constraints):
                c_loss = c.compute_loss(model, x_collocation)
                losses[f"constraint_{c.name}"] = c_loss
                if self.adaptive:
                    c_w = torch.exp(self.log_w_constraints[i])
                    loss_constr = loss_constr + c_w * c_loss
                else:
                    loss_constr = loss_constr + c_loss  # weight inside compute_loss
        losses["constraints"] = loss_constr

        # 5) Weighted total
        if self.adaptive:
            # Uncertainty-based:  w_i * L_i + log(1/w_i)
            total = (
                w["data"] * loss_data + self.log_w_data
                + w["pde"] * loss_pde + self.log_w_pde
                + w["bc"] * loss_bc + self.log_w_bc
                + loss_constr
            )
        else:
            total = (
                w["data"] * loss_data
                + w["pde"] * loss_pde
                + w["bc"] * loss_bc
                + loss_constr
            )
        losses["total"] = total
        return losses
