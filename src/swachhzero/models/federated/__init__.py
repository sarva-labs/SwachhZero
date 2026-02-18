"""Federated Learning infrastructure.

Provides privacy-preserving distributed training with
differential privacy, secure aggregation, and
heterogeneous client management.
"""

from __future__ import annotations

__all__ = [
    # client.py
    "ClientConfig",
    "FederatedClient",
    # server.py
    "ServerConfig",
    "FLRoundMetrics",
    "FederatedServer",
    # privacy.py
    "DPMechanism",
    "GaussianMechanism",
    "LaplaceMechanism",
    "DPGradientClipper",
    "PrivacyAccountant",
    "SecureAggregation",
    # strategies.py
    "ClientUpdate",
    "AggregationStrategy",
    "FedAvg",
    "FedProx",
    "FedAdam",
    "WeightedMedian",
]
