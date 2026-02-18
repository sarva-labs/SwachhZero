"""Ecosystem and biodiversity GNN models.

Provides graph neural network models for modeling species interactions,
food webs, habitat connectivity, and ecosystem health dynamics using
heterogeneous graphs.

Key components:
- :class:`EcosystemGNN` — heterogeneous GNN with task-specific heads
- :class:`EcosystemGraphBuilder` — constructs ecosystem graphs from raw data
- :class:`BiodiversityPredictor` — predicts biodiversity indices from GNN embeddings
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from swachhzero.core.logging import get_logger
from swachhzero.models.graphs.layers import (
    HeterogeneousGraphLayer,
    _build_mlp,
    _scatter,
)

__all__ = [
    "EcosystemGNN",
    "EcosystemGraphBuilder",
    "BiodiversityPredictor",
]

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default ecosystem schema
# ---------------------------------------------------------------------------

DEFAULT_NODE_TYPES: list[str] = ["species", "habitat", "region", "sensor"]
DEFAULT_EDGE_TYPES: list[tuple[str, str, str]] = [
    ("species", "inhabits", "habitat"),
    ("species", "preys_on", "species"),
    ("species", "competes_with", "species"),
    ("sensor", "monitors", "habitat"),
    ("habitat", "adjacent_to", "habitat"),
    ("region", "contains", "habitat"),
    ("habitat", "in_region", "region"),
]


# ═══════════════════════════════════════════════════════════════════════════
# Ecosystem GNN
# ═══════════════════════════════════════════════════════════════════════════


class EcosystemGNN(nn.Module):
    """Heterogeneous GNN for ecosystem modelling.

    Node types: *Species*, *Habitat*, *Region*, *Sensor*.
    Edge types: *inhabits*, *preys_on*, *competes_with*, *monitors*,
    *adjacent_to*, *contains*, *in_region*.

    Task heads (selectable via ``tasks``):

    * **species_risk** — per-species conservation-risk classification.
    * **biodiversity_index** — per-region regression of a diversity score.
    * **connectivity** — link-prediction score for habitat connectivity.

    Args:
        node_dims: Feature dimension per node type (dict or shared int).
        hidden_dim: Internal representation width.
        num_layers: Number of :class:`HeterogeneousGraphLayer` blocks.
        num_risk_classes: Categories for species risk (e.g. IUCN classes).
        tasks: Which task heads to build.
        dropout: Dropout rate in task heads.
        node_types: Override default node types.
        edge_types: Override default edge types.

    Shapes:
        - x_dict:          ``{node_type: (N_t, node_dims[t])}``
        - edge_index_dict: ``{(src, rel, tgt): (2, E_r)}``
        - output:          dict of per-task predictions
    """

    def __init__(
        self,
        node_dims: int | dict[str, int] = 64,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_risk_classes: int = 5,
        tasks: list[str] | None = None,
        dropout: float = 0.1,
        node_types: list[str] | None = None,
        edge_types: list[tuple[str, str, str]] | None = None,
    ) -> None:
        super().__init__()
        self.node_types = node_types or DEFAULT_NODE_TYPES
        self.edge_types = edge_types or DEFAULT_EDGE_TYPES
        self.hidden_dim = hidden_dim
        self.tasks = tasks or ["species_risk", "biodiversity_index", "connectivity"]

        # Per-type input projections
        _nd: dict[str, int] = (
            node_dims if isinstance(node_dims, dict)
            else {nt: node_dims for nt in self.node_types}
        )
        self.input_projs = nn.ModuleDict(
            {nt: nn.Linear(_nd[nt], hidden_dim) for nt in self.node_types}
        )

        # Stack of heterogeneous message-passing layers
        self.layers = nn.ModuleList(
            [
                HeterogeneousGraphLayer(
                    node_types=self.node_types,
                    edge_types=self.edge_types,
                    in_dim=hidden_dim,
                    out_dim=hidden_dim,
                )
                for _ in range(num_layers)
            ]
        )

        # ---- Task heads ---------------------------------------------------
        if "species_risk" in self.tasks:
            self.risk_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_risk_classes),
            )

        if "biodiversity_index" in self.tasks:
            self.bio_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        if "connectivity" in self.tasks:
            self.conn_head = nn.Sequential(
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
            )

        self._init_weights()
        logger.info(
            "ecosystem_gnn_initialized",
            num_layers=num_layers,
            hidden_dim=hidden_dim,
            tasks=self.tasks,
        )

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    # ---- forward ---------------------------------------------------------

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
        connectivity_pairs: torch.Tensor | None = None,
        region_assignment: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass through the ecosystem GNN.

        Args:
            x_dict: Node features per type.
            edge_index_dict: Edge indices per relation triple.
            connectivity_pairs: ``(2, P)`` pairs of habitat indices for
                link-prediction (connectivity task).
            region_assignment: ``(N_habitat,)`` mapping habitats to
                region indices (used for pooling in biodiversity task).

        Returns:
            Dictionary of predictions per task:

            * ``'species_risk'``: ``(N_species, num_risk_classes)``
            * ``'biodiversity_index'``: ``(N_region, 1)``
            * ``'connectivity'``: ``(P, 1)``
            * ``'embeddings'``: ``{type: (N_t, hidden_dim)}``
        """
        # Input projection
        h_dict: dict[str, torch.Tensor] = {
            nt: self.input_projs[nt](x_dict[nt]) for nt in x_dict
        }

        # Message-passing layers
        for layer in self.layers:
            h_dict = layer(h_dict, edge_index_dict)

        results: dict[str, torch.Tensor] = {"embeddings": h_dict}  # type: ignore[dict-item]

        # Species risk classification
        if "species_risk" in self.tasks and "species" in h_dict:
            results["species_risk"] = self.risk_head(h_dict["species"])

        # Biodiversity index (region-level)
        if "biodiversity_index" in self.tasks and "habitat" in h_dict:
            if region_assignment is not None:
                n_regions = int(region_assignment.max().item()) + 1
                # Mean-pool habitat embeddings per region
                region_emb = _scatter(
                    h_dict["habitat"], region_assignment, n_regions, reduce="mean",
                )
                results["biodiversity_index"] = self.bio_head(region_emb)
            elif "region" in h_dict:
                results["biodiversity_index"] = self.bio_head(h_dict["region"])

        # Connectivity (link prediction between habitats)
        if "connectivity" in self.tasks and connectivity_pairs is not None:
            if "habitat" in h_dict:
                src_emb = h_dict["habitat"][connectivity_pairs[0]]
                tgt_emb = h_dict["habitat"][connectivity_pairs[1]]
                results["connectivity"] = self.conn_head(
                    torch.cat([src_emb, tgt_emb], dim=-1)
                )

        return results


# ═══════════════════════════════════════════════════════════════════════════
# Graph builder
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class _GraphData:
    """Lightweight container for a heterogeneous graph."""

    x_dict: dict[str, torch.Tensor]
    edge_index_dict: dict[tuple[str, str, str], torch.Tensor]
    metadata: dict[str, Any] = field(default_factory=dict)


class EcosystemGraphBuilder:
    """Constructs ecosystem graphs from raw ecological data.

    Provides factory methods to assemble heterogeneous graph structures
    from species inventories, habitat maps, and sensor networks.
    """

    def __init__(
        self,
        proximity_threshold: float = 50.0,
        coordinate_scale: float = 1.0,
    ) -> None:
        self.proximity_threshold = proximity_threshold
        self.coordinate_scale = coordinate_scale

    # ---- from species data -----------------------------------------------

    def from_species_data(
        self,
        species_features: torch.Tensor,
        habitat_features: torch.Tensor,
        inhabits_edges: torch.Tensor,
        predation_edges: torch.Tensor | None = None,
        competition_edges: torch.Tensor | None = None,
    ) -> _GraphData:
        """Build an ecosystem graph from species/habitat data.

        Args:
            species_features: ``(N_species, D_s)`` feature matrix.
            habitat_features: ``(N_habitat, D_h)`` feature matrix.
            inhabits_edges: ``(2, E)`` species→habitat edges.
            predation_edges: ``(2, E)`` species→species (preys_on).
            competition_edges: ``(2, E)`` species→species (competes_with).

        Returns:
            :class:`_GraphData` with populated ``x_dict`` and
            ``edge_index_dict``.
        """
        x_dict: dict[str, torch.Tensor] = {
            "species": species_features,
            "habitat": habitat_features,
        }
        ei: dict[tuple[str, str, str], torch.Tensor] = {
            ("species", "inhabits", "habitat"): inhabits_edges,
        }
        if predation_edges is not None:
            ei[("species", "preys_on", "species")] = predation_edges
        if competition_edges is not None:
            ei[("species", "competes_with", "species")] = competition_edges

        return _GraphData(x_dict=x_dict, edge_index_dict=ei)

    # ---- from sensor network ---------------------------------------------

    def from_sensor_network(
        self,
        sensor_features: torch.Tensor,
        habitat_features: torch.Tensor,
        region_features: torch.Tensor,
        monitors_edges: torch.Tensor,
        habitat_positions: torch.Tensor | None = None,
        region_assignment: torch.Tensor | None = None,
    ) -> _GraphData:
        """Build a graph from a sensor monitoring network.

        Args:
            sensor_features: ``(N_sensor, D)``.
            habitat_features: ``(N_habitat, D)``.
            region_features: ``(N_region, D)``.
            monitors_edges: ``(2, E)`` sensor→habitat.
            habitat_positions: ``(N_habitat, 2)`` lat/lon — used to add
                spatial adjacency edges.
            region_assignment: ``(N_habitat,)`` habitat→region mapping.

        Returns:
            :class:`_GraphData` instance.
        """
        x_dict: dict[str, torch.Tensor] = {
            "sensor": sensor_features,
            "habitat": habitat_features,
            "region": region_features,
        }
        ei: dict[tuple[str, str, str], torch.Tensor] = {
            ("sensor", "monitors", "habitat"): monitors_edges,
        }

        # Spatial adjacency between habitats
        if habitat_positions is not None:
            adj_edges = self._spatial_edges(habitat_positions)
            if adj_edges.shape[1] > 0:
                ei[("habitat", "adjacent_to", "habitat")] = adj_edges

        # Habitat ↔ Region
        if region_assignment is not None:
            h_idx = torch.arange(habitat_features.shape[0])
            ei[("region", "contains", "habitat")] = torch.stack(
                [region_assignment, h_idx], dim=0,
            )
            ei[("habitat", "in_region", "region")] = torch.stack(
                [h_idx, region_assignment], dim=0,
            )

        return _GraphData(x_dict=x_dict, edge_index_dict=ei)

    # ---- spatial edge helper ---------------------------------------------

    def _spatial_edges(
        self, positions: torch.Tensor,
    ) -> torch.Tensor:
        """Create adjacency edges for habitats within proximity threshold.

        Args:
            positions: ``(N, 2)`` coordinates.

        Returns:
            ``(2, E)`` edge indices for spatially adjacent habitats.
        """
        positions = positions * self.coordinate_scale
        # Pairwise Euclidean distances
        diff = positions.unsqueeze(0) - positions.unsqueeze(1)  # (N, N, 2)
        dist = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-12)  # (N, N)

        # Mask: within threshold and not self-loop
        mask = (dist < self.proximity_threshold) & (dist > 0)
        src, tgt = torch.where(mask)
        return torch.stack([src, tgt], dim=0)


# ═══════════════════════════════════════════════════════════════════════════
# Biodiversity predictor
# ═══════════════════════════════════════════════════════════════════════════


class BiodiversityPredictor(nn.Module):
    """Predict biodiversity metrics from GNN embeddings.

    Computes Shannon diversity, Simpson index, and species richness
    from region-level embeddings produced by :class:`EcosystemGNN`.
    Optionally includes a temporal GRU component for trend prediction.

    Args:
        embedding_dim: Dimension of input region embeddings.
        hidden_dim: Width of internal layers.
        num_metrics: Number of predicted diversity metrics (default 3:
            Shannon, Simpson, richness).
        temporal: Whether to include a GRU for multi-step trend modelling.
        temporal_steps: Number of historical time-steps the GRU processes.

    Shapes:
        - embeddings:  ``(N_regions, embedding_dim)``  or
          ``(N_regions, T, embedding_dim)`` for temporal mode
        - output:      ``(N_regions, num_metrics)``
    """

    def __init__(
        self,
        embedding_dim: int = 128,
        hidden_dim: int = 64,
        num_metrics: int = 3,
        temporal: bool = False,
        temporal_steps: int = 12,
    ) -> None:
        super().__init__()
        self.temporal = temporal
        self.num_metrics = num_metrics

        if temporal:
            self.gru = nn.GRU(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            head_in = hidden_dim
        else:
            self.gru = None
            head_in = embedding_dim

        self.head = nn.Sequential(
            nn.Linear(head_in, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_metrics),
            nn.Softplus(),  # diversity indices are non-negative
        )
        self._init_weights()
        logger.info(
            "biodiversity_predictor_initialized",
            temporal=temporal,
            num_metrics=num_metrics,
        )

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            if isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if "weight" in name:
                        nn.init.xavier_uniform_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Predict biodiversity metrics.

        Args:
            embeddings: Region embeddings.
                - Static: ``(N, D)``
                - Temporal: ``(N, T, D)``

        Returns:
            Predicted metrics ``(N, num_metrics)``.  Columns correspond to
            Shannon index, Simpson index, species richness (by default).
        """
        if self.temporal and self.gru is not None:
            if embeddings.dim() == 2:
                embeddings = embeddings.unsqueeze(1)
            _, h_n = self.gru(embeddings)  # h_n: (1, N, H)
            h = h_n.squeeze(0)  # (N, H)
        else:
            if embeddings.dim() == 3:
                h = embeddings[:, -1, :]  # take last step
            else:
                h = embeddings
        return self.head(h)

    # ---- analytic diversity indices (non-learned) ------------------------

    @staticmethod
    def shannon_index(abundances: torch.Tensor) -> torch.Tensor:
        """Compute Shannon diversity index H' from species abundances.

        Args:
            abundances: ``(N_regions, S)`` — counts or proportions per species.

        Returns:
            ``(N_regions,)`` Shannon index values.
        """
        # Normalise to proportions
        p = abundances / (abundances.sum(dim=-1, keepdim=True) + 1e-12)
        p = p.clamp(min=1e-12)
        return -(p * p.log()).sum(dim=-1)

    @staticmethod
    def simpson_index(abundances: torch.Tensor) -> torch.Tensor:
        """Compute Simpson diversity index 1 − D from species abundances.

        Args:
            abundances: ``(N_regions, S)``.

        Returns:
            ``(N_regions,)`` Simpson index values (higher = more diverse).
        """
        p = abundances / (abundances.sum(dim=-1, keepdim=True) + 1e-12)
        return 1.0 - (p ** 2).sum(dim=-1)

    @staticmethod
    def species_richness(abundances: torch.Tensor, threshold: float = 0.0) -> torch.Tensor:
        """Count species present above *threshold*.

        Args:
            abundances: ``(N_regions, S)``.
            threshold: Minimum abundance to count a species as present.

        Returns:
            ``(N_regions,)`` richness counts (float for gradient compat).
        """
        return (abundances > threshold).float().sum(dim=-1)
