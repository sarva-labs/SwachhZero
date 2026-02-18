"""Physics-Informed Neural Networks.

Provides PINNs, neural operators, and physical constraint
layers for physically consistent environmental predictions.
"""

from __future__ import annotations

from swachhzero.models.physics.constraints import (
    BoundaryCondition,
    ConservationConstraint,
    PhysicsConstraint,
    PhysicsLoss,
    PositivityConstraint,
    SymmetryConstraint,
)
from swachhzero.models.physics.operators import (
    DeepONet,
    FourierLayer,
    FourierNeuralOperator,
    NeuralODE,
)
from swachhzero.models.physics.pinns import (
    AtmosphericTransportPINN,
    CarbonCyclePINN,
    OceanCirculationPINN,
    PhysicsInformedNet,
    PINNConfig,
    PINNTrainer,
)

__all__ = [
    # pinns
    "PINNConfig",
    "PhysicsInformedNet",
    "AtmosphericTransportPINN",
    "OceanCirculationPINN",
    "CarbonCyclePINN",
    "PINNTrainer",
    # operators
    "FourierLayer",
    "FourierNeuralOperator",
    "DeepONet",
    "NeuralODE",
    # constraints
    "PhysicsConstraint",
    "ConservationConstraint",
    "BoundaryCondition",
    "PositivityConstraint",
    "SymmetryConstraint",
    "PhysicsLoss",
]
