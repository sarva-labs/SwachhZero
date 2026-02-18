"""Tests for physics-informed neural network components.

Validates PhysicsInformedNet, AtmosphericTransportPINN, FourierLayer,
DeepONet, BoundaryCondition, and PositivityConstraint.
"""

from __future__ import annotations

import pytest
import torch

from swachhzero.models.physics.pinns import (
    AtmosphericTransportPINN,
    PINNConfig,
    PhysicsInformedNet,
)
from swachhzero.models.physics.operators import (
    DeepONet,
    FourierLayer,
    FourierNeuralOperator,
)
from swachhzero.models.physics.constraints import (
    BoundaryCondition,
    PositivityConstraint,
)


# ---------------------------------------------------------------------------
# PhysicsInformedNet
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPhysicsInformedNet:
    def test_forward_pass_shape(self) -> None:
        config = PINNConfig(input_dim=4, output_dim=1, hidden_dims=[32, 32])
        net = PhysicsInformedNet(config)
        x = torch.randn(10, 4)
        out = net(x)
        assert out.shape == (10, 1)

    def test_multi_output(self) -> None:
        config = PINNConfig(input_dim=3, output_dim=3, hidden_dims=[16, 16])
        net = PhysicsInformedNet(config)
        x = torch.randn(5, 3)
        out = net(x)
        assert out.shape == (5, 3)

    def test_skip_connections(self) -> None:
        config = PINNConfig(
            input_dim=4, output_dim=1, hidden_dims=[32, 32],
            skip_connections=True,
        )
        net = PhysicsInformedNet(config)
        x = torch.randn(5, 4)
        out = net(x)
        assert out.shape == (5, 1)

    def test_no_skip_connections(self) -> None:
        config = PINNConfig(
            input_dim=4, output_dim=1, hidden_dims=[32, 32],
            skip_connections=False,
        )
        net = PhysicsInformedNet(config)
        x = torch.randn(5, 4)
        out = net(x)
        assert out.shape == (5, 1)

    def test_different_activations(self) -> None:
        for act in ["tanh", "silu", "gelu", "relu"]:
            config = PINNConfig(
                input_dim=2, output_dim=1, hidden_dims=[16],
                activation=act,
            )
            net = PhysicsInformedNet(config)
            out = net(torch.randn(3, 2))
            assert out.shape == (3, 1)


# ---------------------------------------------------------------------------
# AtmosphericTransportPINN
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestAtmosphericTransportPINN:
    def test_physics_residual_computation(self) -> None:
        """physics_loss returns a scalar residual."""
        pinn = AtmosphericTransportPINN(
            config=PINNConfig(input_dim=4, output_dim=1, hidden_dims=[16, 16]),
            velocity=(1.0, 0.0, 0.0),
            diffusivity=0.01,
        )
        coords = torch.randn(10, 4, requires_grad=True)
        loss = pinn.physics_loss(coords)
        assert loss.dim() == 0  # scalar
        assert loss.item() >= 0.0  # MSE is non-negative

    def test_forward_shape(self) -> None:
        pinn = AtmosphericTransportPINN(
            config=PINNConfig(input_dim=4, output_dim=1, hidden_dims=[16]),
        )
        out = pinn(torch.randn(5, 4))
        assert out.shape == (5, 1)

    def test_with_source_term(self) -> None:
        pinn = AtmosphericTransportPINN(
            config=PINNConfig(input_dim=4, output_dim=1, hidden_dims=[16]),
        )
        coords = torch.randn(5, 4, requires_grad=True)
        source = torch.ones(5, 1) * 0.5
        loss = pinn.physics_loss(coords, source=source)
        assert loss.dim() == 0


# ---------------------------------------------------------------------------
# FourierLayer
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestFourierLayer:
    def test_preserves_spatial_dimensions_2d(self) -> None:
        layer = FourierLayer(in_channels=8, out_channels=8, modes1=4, modes2=4)
        x = torch.randn(2, 8, 16, 16)
        out = layer(x)
        assert out.shape == (2, 8, 16, 16)

    def test_preserves_spatial_dimensions_1d(self) -> None:
        layer = FourierLayer(in_channels=8, out_channels=8, modes1=4, modes2=None)
        x = torch.randn(2, 8, 32)
        out = layer(x)
        assert out.shape == (2, 8, 32)

    def test_channel_change(self) -> None:
        layer = FourierLayer(in_channels=4, out_channels=16, modes1=3, modes2=3)
        x = torch.randn(1, 4, 8, 8)
        out = layer(x)
        assert out.shape == (1, 16, 8, 8)


# ---------------------------------------------------------------------------
# DeepONet
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDeepONet:
    def test_branch_trunk_shape(self) -> None:
        """DeepONet produces correct output shape with per-sample queries."""
        net = DeepONet(
            branch_input_dim=10, trunk_input_dim=2, output_dim=1,
            latent_dim=16, branch_hidden=[16], trunk_hidden=[16],
        )
        branch = torch.randn(4, 10)  # 4 samples, 10 sensors
        trunk = torch.randn(4, 5, 2)  # 4 samples, 5 query points, 2-D coords
        out = net(branch, trunk)
        assert out.shape == (4, 5, 1)

    def test_shared_query_grid(self) -> None:
        """DeepONet handles shared query grid (2D trunk)."""
        net = DeepONet(
            branch_input_dim=8, trunk_input_dim=3, output_dim=2,
            latent_dim=16, branch_hidden=[16], trunk_hidden=[16],
        )
        branch = torch.randn(3, 8)
        trunk = torch.randn(7, 3)  # shared grid of 7 points
        out = net(branch, trunk)
        assert out.shape == (3, 7, 2)

    def test_multi_output(self) -> None:
        net = DeepONet(
            branch_input_dim=5, trunk_input_dim=2, output_dim=3,
            latent_dim=8, branch_hidden=[8], trunk_hidden=[8],
        )
        out = net(torch.randn(2, 5), torch.randn(2, 4, 2))
        assert out.shape == (2, 4, 3)


# ---------------------------------------------------------------------------
# BoundaryCondition
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBoundaryCondition:
    def test_dirichlet_loss(self) -> None:
        bc = BoundaryCondition(bc_type="dirichlet", weight=1.0)
        model = PhysicsInformedNet(
            PINNConfig(input_dim=2, output_dim=1, hidden_dims=[8])
        )
        pts = torch.randn(5, 2)
        values = torch.zeros(5, 1)
        loss = bc.compute_bc_loss(model, pts, values=values)
        assert loss.dim() == 0
        assert loss.item() >= 0.0

    def test_periodic_loss(self) -> None:
        bc = BoundaryCondition(bc_type="periodic", weight=1.0)
        model = PhysicsInformedNet(
            PINNConfig(input_dim=2, output_dim=1, hidden_dims=[8])
        )
        pts_lo = torch.randn(5, 2)
        pts_hi = torch.randn(5, 2)
        loss = bc.compute_bc_loss(model, pts_lo, paired_points=pts_hi)
        assert loss.dim() == 0

    def test_dirichlet_requires_values(self) -> None:
        bc = BoundaryCondition(bc_type="dirichlet")
        model = PhysicsInformedNet(
            PINNConfig(input_dim=2, output_dim=1, hidden_dims=[8])
        )
        with pytest.raises(ValueError, match="values"):
            bc.compute_bc_loss(model, torch.randn(3, 2), values=None)


# ---------------------------------------------------------------------------
# PositivityConstraint
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPositivityConstraint:
    def test_penalizes_negative_values(self) -> None:
        """PositivityConstraint loss should be higher when model predicts negatives."""
        constraint = PositivityConstraint(weight=1.0, beta=5.0)

        # Model that outputs mostly negative
        model_neg = PhysicsInformedNet(
            PINNConfig(input_dim=2, output_dim=1, hidden_dims=[8])
        )
        # Force negative output by biasing
        with torch.no_grad():
            model_neg.output_layer.bias.fill_(-10.0)

        inputs = torch.randn(20, 2)
        loss_neg = constraint.compute_loss(model_neg, inputs)

        # Model that outputs mostly positive
        model_pos = PhysicsInformedNet(
            PINNConfig(input_dim=2, output_dim=1, hidden_dims=[8])
        )
        with torch.no_grad():
            model_pos.output_layer.bias.fill_(10.0)

        loss_pos = constraint.compute_loss(model_pos, inputs)
        assert loss_neg.item() > loss_pos.item()

    def test_zero_loss_for_positive_outputs(self) -> None:
        constraint = PositivityConstraint(weight=1.0, beta=5.0)
        model = PhysicsInformedNet(
            PINNConfig(input_dim=2, output_dim=1, hidden_dims=[8])
        )
        with torch.no_grad():
            model.output_layer.bias.fill_(100.0)
        inputs = torch.randn(10, 2)
        loss = constraint.compute_loss(model, inputs)
        assert loss.item() < 0.01
