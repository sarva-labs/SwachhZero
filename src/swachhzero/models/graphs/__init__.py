"""Graph Neural Networks for ecosystem modeling.

Provides GNN architectures for ecological networks,
species interactions, and environmental knowledge graphs.
"""

from __future__ import annotations

from swachhzero.models.graphs.ecosystem import (
    BiodiversityPredictor,
    EcosystemGNN,
    EcosystemGraphBuilder,
)
from swachhzero.models.graphs.knowledge import (
    KnowledgeGraphEmbedder,
    RotatE,
    TransE,
)
from swachhzero.models.graphs.layers import (
    EdgeUpdateLayer,
    GraphAttentionLayer,
    GraphTransformerLayer,
    HeterogeneousGraphLayer,
    MessagePassingLayer,
)

__all__ = [
    # layers
    "MessagePassingLayer",
    "GraphAttentionLayer",
    "HeterogeneousGraphLayer",
    "GraphTransformerLayer",
    "EdgeUpdateLayer",
    # ecosystem
    "EcosystemGNN",
    "EcosystemGraphBuilder",
    "BiodiversityPredictor",
    # knowledge
    "TransE",
    "RotatE",
    "KnowledgeGraphEmbedder",
]
