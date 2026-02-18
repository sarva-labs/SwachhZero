"""Custom GNN layers for environmental graph modeling.

Provides pure-PyTorch message-passing, graph-attention, heterogeneous-graph,
graph-transformer, and edge-update layers — no external GNN library required.

All layers operate on COO-format ``edge_index`` tensors of shape ``(2, E)``.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from swachhzero.core.logging import get_logger

__all__ = [
    "MessagePassingLayer",
    "GraphAttentionLayer",
    "HeterogeneousGraphLayer",
    "GraphTransformerLayer",
    "EdgeUpdateLayer",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Scatter helpers (pure-PyTorch, no torch_scatter dependency)
# ---------------------------------------------------------------------------


def _scatter(
    src: torch.Tensor,
    index: torch.Tensor,
    dim_size: int,
    reduce: Literal["sum", "mean", "max"] = "sum",
) -> torch.Tensor:
    """Scatter *src* into a tensor of *dim_size* rows along dim-0.

    Args:
        src: Source values ``(E, D)``.
        index: Target row indices ``(E,)`` with values in ``[0, dim_size)``.
        dim_size: Number of output rows (typically ``num_nodes``).
        reduce: Aggregation mode.

    Returns:
        Aggregated tensor ``(dim_size, D)``.
    """
    D = src.shape[1]
    idx = index.unsqueeze(1).expand(-1, D)  # (E, D)

    if reduce == "sum":
        out = torch.zeros(dim_size, D, device=src.device, dtype=src.dtype)
        out.scatter_add_(0, idx, src)
        return out

    if reduce == "mean":
        out = torch.zeros(dim_size, D, device=src.device, dtype=src.dtype)
        out.scatter_add_(0, idx, src)
        count = torch.zeros(dim_size, 1, device=src.device, dtype=src.dtype)
        count.scatter_add_(0, index.unsqueeze(1), torch.ones_like(index, dtype=src.dtype).unsqueeze(1))
        count = count.clamp(min=1)
        return out / count

    if reduce == "max":
        out = torch.full(
            (dim_size, D), fill_value=-1e38, device=src.device, dtype=src.dtype,
        )
        out.scatter_reduce_(0, idx, src, reduce="amax", include_self=False)
        # Replace untouched rows with zeros
        mask = (out < -1e37)
        out = out.masked_fill(mask, 0.0)
        return out

    raise ValueError(f"Unknown reduce '{reduce}'")


def _build_mlp(
    dims: list[int],
    activation: str = "gelu",
    dropout: float = 0.0,
    final_activation: bool = False,
) -> nn.Sequential:
    """Build a small MLP from a list of layer widths."""
    _ACT = {"gelu": nn.GELU, "relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        is_last = i == len(dims) - 2
        if not is_last or final_activation:
            layers.append(_ACT.get(activation, nn.GELU)())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


# ═══════════════════════════════════════════════════════════════════════════
# Base message-passing layer
# ═══════════════════════════════════════════════════════════════════════════


class MessagePassingLayer(nn.Module):
    """Generic message-passing layer with message → aggregate → update.

    Args:
        in_dim: Input node-feature dimension.
        out_dim: Output node-feature dimension.
        edge_dim: Edge-feature dimension (``0`` if unused).
        aggr: Aggregation type (``'sum'``, ``'mean'``, ``'max'``).
        activation: Nonlinearity after the update MLP.
        dropout: Dropout rate.

    Shapes:
        - x:           ``(N, in_dim)``
        - edge_index:  ``(2, E)``
        - edge_attr:   ``(E, edge_dim)`` or ``None``
        - output:      ``(N, out_dim)``
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_dim: int = 0,
        aggr: Literal["sum", "mean", "max"] = "sum",
        activation: str = "gelu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.edge_dim = edge_dim
        self.aggr = aggr

        msg_in = 2 * in_dim + edge_dim
        self.message_mlp = _build_mlp(
            [msg_in, out_dim, out_dim], activation=activation, dropout=dropout,
        )
        self.update_mlp = _build_mlp(
            [in_dim + out_dim, out_dim, out_dim], activation=activation, dropout=dropout,
        )

    def message(
        self,
        x_i: torch.Tensor,
        x_j: torch.Tensor,
        edge_attr: torch.Tensor | None,
    ) -> torch.Tensor:
        """Compute messages from source *j* to target *i*.

        Args:
            x_i: Target node features ``(E, in_dim)``.
            x_j: Source node features ``(E, in_dim)``.
            edge_attr: Edge features ``(E, edge_dim)`` or ``None``.

        Returns:
            Messages ``(E, out_dim)``.
        """
        if edge_attr is not None:
            inp = torch.cat([x_i, x_j, edge_attr], dim=-1)
        else:
            inp = torch.cat([x_i, x_j], dim=-1)
        return self.message_mlp(inp)

    def aggregate(
        self, messages: torch.Tensor, index: torch.Tensor, num_nodes: int,
    ) -> torch.Tensor:
        """Aggregate messages per target node.

        Args:
            messages: ``(E, out_dim)``.
            index: Target node index ``(E,)``.
            num_nodes: Total number of nodes.

        Returns:
            Aggregated features ``(N, out_dim)``.
        """
        return _scatter(messages, index, num_nodes, reduce=self.aggr)

    def update(
        self, aggregated: torch.Tensor, x_i: torch.Tensor,
    ) -> torch.Tensor:
        """Update node features from aggregated messages.

        Args:
            aggregated: Aggregated messages ``(N, out_dim)``.
            x_i: Original node features ``(N, in_dim)``.

        Returns:
            Updated features ``(N, out_dim)``.
        """
        return self.update_mlp(torch.cat([x_i, aggregated], dim=-1))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Full message-passing forward.

        Args:
            x: Node features ``(N, in_dim)``.
            edge_index: ``(2, E)`` COO edge indices.
            edge_attr: Optional edge features ``(E, edge_dim)``.

        Returns:
            Updated node features ``(N, out_dim)``.
        """
        src, tgt = edge_index[0], edge_index[1]
        x_j = x[src]  # source features  (E, in_dim)
        x_i = x[tgt]  # target features  (E, in_dim)

        msgs = self.message(x_i, x_j, edge_attr)
        agg = self.aggregate(msgs, tgt, x.shape[0])
        return self.update(agg, x)


# ═══════════════════════════════════════════════════════════════════════════
# Graph Attention Layer (GAT-style)
# ═══════════════════════════════════════════════════════════════════════════


class GraphAttentionLayer(nn.Module):
    """Multi-head graph attention layer (GAT).

    Learnable attention coefficients weight messages from each
    neighbour before aggregation.

    Args:
        in_dim: Input feature dimension.
        out_dim: Output feature dimension (**per head** if *concat=True*,
            else total).
        heads: Number of attention heads.
        edge_dim: Edge-feature dimension (``0`` to ignore).
        concat: Concatenate heads (``True``) or average them (``False``).
        dropout: Dropout on attention coefficients.
        negative_slope: LeakyReLU slope for attention computation.

    Shapes:
        - x:      ``(N, in_dim)``
        - output: ``(N, out_dim * heads)`` if *concat* else ``(N, out_dim)``
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 4,
        edge_dim: int = 0,
        concat: bool = True,
        dropout: float = 0.1,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        self.negative_slope = negative_slope

        # Linear projections per head
        self.W = nn.Linear(in_dim, heads * out_dim, bias=False)

        # Attention vectors  a = [a_l || a_r]  per head
        self.a_l = nn.Parameter(torch.empty(heads, out_dim))
        self.a_r = nn.Parameter(torch.empty(heads, out_dim))

        # Optional edge feature projection
        if edge_dim > 0:
            self.edge_proj = nn.Linear(edge_dim, heads * out_dim, bias=False)
            self.a_e = nn.Parameter(torch.empty(heads, out_dim))
        else:
            self.edge_proj = None
            self.a_e = None

        self.bias = nn.Parameter(torch.zeros(heads * out_dim if concat else out_dim))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_l.unsqueeze(0))
        nn.init.xavier_uniform_(self.a_r.unsqueeze(0))
        if self.a_e is not None:
            nn.init.xavier_uniform_(self.a_e.unsqueeze(0))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Multi-head graph attention forward.

        Args:
            x: Node features ``(N, in_dim)``.
            edge_index: ``(2, E)`` COO edges.
            edge_attr: Optional edge features ``(E, edge_dim)``.

        Returns:
            Updated features ``(N, heads*out_dim)`` or ``(N, out_dim)``.
        """
        N = x.shape[0]
        H, D = self.heads, self.out_dim
        src, tgt = edge_index[0], edge_index[1]

        # Project node features → (N, H, D)
        Wx = self.W(x).view(N, H, D)

        # Attention logits
        alpha_l = (Wx * self.a_l).sum(dim=-1)  # (N, H)
        alpha_r = (Wx * self.a_r).sum(dim=-1)  # (N, H)

        e = alpha_l[src] + alpha_r[tgt]  # (E, H)

        # Edge feature contribution
        if self.edge_proj is not None and edge_attr is not None and self.a_e is not None:
            e_feat = self.edge_proj(edge_attr).view(-1, H, D)  # (E, H, D)
            e = e + (e_feat * self.a_e).sum(dim=-1)

        e = F.leaky_relu(e, self.negative_slope)

        # Softmax per target node  (sparse-friendly)
        e_max = _scatter(e, tgt, N, reduce="max")  # (N, H)
        e = e - e_max[tgt]
        alpha = torch.exp(e)  # (E, H)
        alpha_sum = _scatter(alpha, tgt, N, reduce="sum")  # (N, H)
        alpha = alpha / (alpha_sum[tgt] + 1e-8)
        alpha = F.dropout(alpha, p=self.dropout, training=self.training)

        # Weighted message aggregation
        msgs = Wx[src] * alpha.unsqueeze(-1)  # (E, H, D)
        out = _scatter(
            msgs.view(-1, H * D), tgt, N, reduce="sum",
        ).view(N, H, D)

        if self.concat:
            out = out.view(N, H * D)
        else:
            out = out.mean(dim=1)  # (N, D)

        return out + self.bias


# ═══════════════════════════════════════════════════════════════════════════
# Heterogeneous Graph Layer
# ═══════════════════════════════════════════════════════════════════════════


class HeterogeneousGraphLayer(nn.Module):
    """Message-passing layer for heterogeneous graphs.

    Maintains separate weight matrices per **node type** and **edge type**
    so that different semantic relationships (``inhabits``, ``preys_on``,
    ``adjacent_to``, …) are modelled independently.

    Args:
        node_types: List of node-type names.
        edge_types: List of ``(src_type, relation, tgt_type)`` triples.
        in_dim: Input feature dimension (shared or per-type dict).
        out_dim: Output feature dimension.
        activation: Nonlinearity after aggregation.

    Shapes:
        - x_dict:          ``{node_type: (N_t, in_dim)}``
        - edge_index_dict: ``{(src, rel, tgt): (2, E_r)}``
        - output:          ``{node_type: (N_t, out_dim)}``
    """

    def __init__(
        self,
        node_types: list[str],
        edge_types: list[tuple[str, str, str]],
        in_dim: int | dict[str, int] = 128,
        out_dim: int = 128,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.node_types = node_types
        self.edge_types = edge_types
        self.out_dim = out_dim

        in_dims: dict[str, int] = (
            in_dim if isinstance(in_dim, dict) else {nt: in_dim for nt in node_types}
        )

        # Per-edge-type message MLPs
        self.msg_mlps = nn.ModuleDict()
        for src_t, rel, tgt_t in edge_types:
            key = f"{src_t}__{rel}__{tgt_t}"
            self.msg_mlps[key] = _build_mlp(
                [in_dims[src_t] + in_dims[tgt_t], out_dim, out_dim],
                activation=activation,
            )

        # Per-node-type update projection + layer norm
        self.update_projs = nn.ModuleDict()
        self.norms = nn.ModuleDict()
        for nt in node_types:
            self.update_projs[nt] = nn.Linear(in_dims[nt] + out_dim, out_dim)
            self.norms[nt] = nn.LayerNorm(out_dim)

        self.act = {"gelu": nn.GELU(), "relu": nn.ReLU(), "silu": nn.SiLU()}.get(
            activation, nn.GELU()
        )

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[tuple[str, str, str], torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Heterogeneous message passing.

        Args:
            x_dict: Node features per type.
            edge_index_dict: Edge indices per ``(src, rel, tgt)`` triple.

        Returns:
            Updated node features per type ``{type: (N_t, out_dim)}``.
        """
        # Collect messages per target node type
        agg_dict: dict[str, list[torch.Tensor]] = {nt: [] for nt in self.node_types}

        for (src_t, rel, tgt_t), ei in edge_index_dict.items():
            key = f"{src_t}__{rel}__{tgt_t}"
            src_idx, tgt_idx = ei[0], ei[1]

            x_src = x_dict[src_t][src_idx]  # (E, D_src)
            x_tgt = x_dict[tgt_t][tgt_idx]  # (E, D_tgt)

            msgs = self.msg_mlps[key](torch.cat([x_src, x_tgt], dim=-1))  # (E, out)

            N_tgt = x_dict[tgt_t].shape[0]
            agg = _scatter(msgs, tgt_idx, N_tgt, reduce="mean")  # (N_tgt, out)
            agg_dict[tgt_t].append(agg)

        # Update each node type
        out_dict: dict[str, torch.Tensor] = {}
        for nt in self.node_types:
            if agg_dict[nt]:
                agg = torch.stack(agg_dict[nt], dim=0).sum(dim=0)  # (N, out)
            else:
                N = x_dict[nt].shape[0]
                agg = torch.zeros(N, self.out_dim, device=x_dict[nt].device)
            h = self.update_projs[nt](torch.cat([x_dict[nt], agg], dim=-1))
            h = self.norms[nt](self.act(h))
            out_dict[nt] = h

        return out_dict


# ═══════════════════════════════════════════════════════════════════════════
# Graph Transformer Layer
# ═══════════════════════════════════════════════════════════════════════════


class GraphTransformerLayer(nn.Module):
    """Transformer-style self-attention on graphs.

    Attention is masked by the graph adjacency (only neighbours attend
    to each other).  Optional Laplacian positional encoding can be
    supplied externally.

    Args:
        in_dim: Input feature dimension.
        out_dim: Output feature dimension.
        heads: Number of attention heads.
        edge_dim: Edge-feature dimension (``0`` to ignore).
        dropout: Dropout on attention and FFN.
        ffn_mult: FFN hidden-dim multiplier.

    Shapes:
        - x:      ``(N, in_dim)``
        - output: ``(N, out_dim)``
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 4,
        edge_dim: int = 0,
        dropout: float = 0.1,
        ffn_mult: int = 4,
    ) -> None:
        super().__init__()
        assert out_dim % heads == 0, "out_dim must be divisible by heads"
        self.heads = heads
        self.head_dim = out_dim // heads
        self.out_dim = out_dim
        self.scale = math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(in_dim, out_dim)
        self.k_proj = nn.Linear(in_dim, out_dim)
        self.v_proj = nn.Linear(in_dim, out_dim)
        self.o_proj = nn.Linear(out_dim, out_dim)

        if edge_dim > 0:
            self.edge_bias = nn.Linear(edge_dim, heads)
        else:
            self.edge_bias = None

        self.norm1 = nn.LayerNorm(out_dim)
        self.norm2 = nn.LayerNorm(out_dim)

        self.ffn = nn.Sequential(
            nn.Linear(out_dim, out_dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim * ffn_mult, out_dim),
            nn.Dropout(dropout),
        )

        # Input projection if in_dim != out_dim (for residual)
        self.residual_proj = (
            nn.Linear(in_dim, out_dim, bias=False) if in_dim != out_dim else nn.Identity()
        )
        self.attn_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        pos_enc: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Graph Transformer forward.

        Args:
            x: Node features ``(N, in_dim)``.
            edge_index: ``(2, E)`` COO edges defining the attention mask.
            edge_attr: Optional edge features ``(E, edge_dim)``.
            pos_enc: Optional positional encoding ``(N, in_dim)`` (e.g.
                from graph Laplacian eigenvectors) — added to *x*.

        Returns:
            Updated features ``(N, out_dim)``.
        """
        N = x.shape[0]
        H, D = self.heads, self.head_dim
        src, tgt = edge_index[0], edge_index[1]

        if pos_enc is not None:
            x = x + pos_enc

        residual = self.residual_proj(x)

        # Q, K, V
        Q = self.q_proj(x).view(N, H, D)
        K = self.k_proj(x).view(N, H, D)
        V = self.v_proj(x).view(N, H, D)

        # Sparse attention on graph edges only
        q_i = Q[tgt]  # (E, H, D)
        k_j = K[src]  # (E, H, D)
        v_j = V[src]  # (E, H, D)

        attn_logits = (q_i * k_j).sum(dim=-1) / self.scale  # (E, H)

        # Optional edge-feature bias
        if self.edge_bias is not None and edge_attr is not None:
            attn_logits = attn_logits + self.edge_bias(edge_attr)  # (E, H)

        # Softmax per target node
        attn_max = _scatter(attn_logits, tgt, N, reduce="max")
        attn_logits = attn_logits - attn_max[tgt]
        attn_weights = torch.exp(attn_logits)
        attn_sum = _scatter(attn_weights, tgt, N, reduce="sum")
        attn_weights = attn_weights / (attn_sum[tgt] + 1e-8)
        attn_weights = self.attn_drop(attn_weights)

        # Weighted values
        weighted_v = v_j * attn_weights.unsqueeze(-1)  # (E, H, D)
        out = _scatter(weighted_v.reshape(-1, H * D), tgt, N, reduce="sum")  # (N, H*D)

        out = self.o_proj(out)

        # Residual + LayerNorm
        out = self.norm1(out + residual)

        # FFN + residual
        out = self.norm2(out + self.ffn(out))
        return out


# ═══════════════════════════════════════════════════════════════════════════
# Edge Update Layer
# ═══════════════════════════════════════════════════════════════════════════


class EdgeUpdateLayer(nn.Module):
    """Update edge features using source/target node features.

    Concatenates source and target node embeddings with the current
    edge features and passes them through an MLP to produce updated
    edge representations.

    Args:
        node_dim: Node feature dimension.
        edge_dim: Current edge feature dimension.
        out_dim: Output edge feature dimension.
        activation: Nonlinearity.
        dropout: Dropout rate.

    Shapes:
        - x:           ``(N, node_dim)``
        - edge_index:  ``(2, E)``
        - edge_attr:   ``(E, edge_dim)``
        - output:      ``(E, out_dim)``
    """

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        out_dim: int | None = None,
        activation: str = "gelu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        out_dim = out_dim or edge_dim
        self.mlp = _build_mlp(
            [2 * node_dim + edge_dim, out_dim * 2, out_dim],
            activation=activation,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.residual_proj = (
            nn.Linear(edge_dim, out_dim, bias=False)
            if edge_dim != out_dim
            else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        """Compute updated edge features.

        Args:
            x: Node features ``(N, node_dim)``.
            edge_index: ``(2, E)`` COO edges.
            edge_attr: Current edge features ``(E, edge_dim)``.

        Returns:
            Updated edge features ``(E, out_dim)``.
        """
        src, tgt = edge_index[0], edge_index[1]
        inp = torch.cat([x[src], x[tgt], edge_attr], dim=-1)
        h = self.mlp(inp)
        return self.norm(h + self.residual_proj(edge_attr))
