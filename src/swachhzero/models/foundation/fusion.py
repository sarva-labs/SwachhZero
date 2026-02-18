"""Cross-modal fusion layers for multi-modal Earth understanding.

Implements attention-based fusion strategies that combine embeddings
from different modalities into a unified representation.

Strategies:
- **CrossModalAttention**: Pairwise cross-attention between modality pairs.
- **GatedFusion**: Learnable sigmoid gates per modality.
- **PerceiverFusion**: Perceiver IO-style latent bottleneck fusion.
- **ModalityDropout**: Training regularisation that randomly zeros entire modalities.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

if TYPE_CHECKING:
    from torch import Tensor

__all__ = [
    "CrossModalAttention",
    "GatedFusion",
    "PerceiverFusion",
    "ModalityDropout",
]


# ---------------------------------------------------------------------------
# CrossModalAttention
# ---------------------------------------------------------------------------

class CrossModalAttention(nn.Module):
    """Cross-attention between two modality embeddings.

    The *query* comes from one modality and the *key/value* come from
    another.  Includes multi-head attention, residual connection, and
    LayerNorm (pre-norm style).

    Args:
        embed_dim: Dimension of input embeddings.
        num_heads: Number of attention heads.
        dropout: Dropout probability for attention weights.
        qkv_bias: Whether to use bias in Q/K/V projections.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 12,
        dropout: float = 0.1,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        # Pre-norm layers
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)

        # Linear projections
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        # FFN after cross-attention (pre-norm)
        self.norm_ffn = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        query: Tensor,
        context: Tensor,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Apply cross-modal attention.

        Args:
            query: Query tensor from modality A — ``(B, S_q, D)``.
            context: Key/Value tensor from modality B — ``(B, S_kv, D)``.
            mask: Optional boolean mask ``(B, S_kv)`` where ``True``
                indicates a position to ignore.

        Returns:
            Fused tensor of shape ``(B, S_q, D)``.
        """
        # Pre-norm
        q = self.norm_q(query)
        kv = self.norm_kv(context)

        B, S_q, _ = q.shape
        S_kv = kv.shape[1]

        # Project and reshape to multi-head
        q = rearrange(self.q_proj(q), "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(self.k_proj(kv), "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(self.v_proj(kv), "b s (h d) -> b h s d", h=self.num_heads)

        # Scaled dot-product attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, S_q, S_kv)

        if mask is not None:
            # Expand mask: (B, S_kv) → (B, 1, 1, S_kv)
            attn_mask = mask.unsqueeze(1).unsqueeze(2)
            attn = attn.masked_fill(attn_mask, float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)  # (B, H, S_q, D_h)
        out = rearrange(out, "b h s d -> b s (h d)")
        out = self.proj_drop(self.out_proj(out))

        # Residual
        x = query + out

        # FFN with residual
        x = x + self.ffn(self.norm_ffn(x))
        return x


# ---------------------------------------------------------------------------
# GatedFusion
# ---------------------------------------------------------------------------

class GatedFusion(nn.Module):
    """Learnable gating mechanism for multi-modal fusion.

    Each modality's contribution is scaled by an input-dependent sigmoid
    gate before being summed into a single fused representation.

    The gate for modality *i* is computed as:
        ``g_i = σ(W_i · mean_pool(h_i) + b_i)``

    Args:
        embed_dim: Dimension of each modality's embeddings.
        num_modalities: Maximum number of modalities expected.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_modalities: int = 5,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_modalities = num_modalities

        # One gate projection per modality slot
        self.gate_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.Sigmoid(),
            )
            for _ in range(num_modalities)
        ])

        # Projection to align fused output
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, modality_embeddings: list[Tensor]) -> Tensor:
        """Fuse a list of modality embeddings via learned gating.

        Args:
            modality_embeddings: List of tensors, each ``(B, S_i, D)``.
                The number of items must not exceed ``num_modalities``.

        Returns:
            Fused tensor of shape ``(B, D)`` (mean-pooled gated sum).
        """
        assert len(modality_embeddings) <= self.num_modalities, (
            f"Got {len(modality_embeddings)} modalities but max is {self.num_modalities}"
        )

        gated_sum = torch.zeros(
            modality_embeddings[0].shape[0],
            self.embed_dim,
            device=modality_embeddings[0].device,
            dtype=modality_embeddings[0].dtype,
        )

        for i, emb in enumerate(modality_embeddings):
            # Mean pool over sequence dimension → (B, D)
            pooled = emb.mean(dim=1)
            gate = self.gate_projections[i](pooled)  # (B, D) element-wise gate
            gated_sum = gated_sum + gate * pooled

        fused = self.out_proj(gated_sum)
        fused = self.norm(fused)
        return fused


# ---------------------------------------------------------------------------
# PerceiverFusion
# ---------------------------------------------------------------------------

class _PerceiverCrossAttention(nn.Module):
    """Single cross-attention layer used inside Perceiver blocks."""

    def __init__(self, latent_dim: int, context_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        assert latent_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = latent_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm_latent = nn.LayerNorm(latent_dim)
        self.norm_context = nn.LayerNorm(context_dim)

        self.q_proj = nn.Linear(latent_dim, latent_dim)
        self.k_proj = nn.Linear(context_dim, latent_dim)
        self.v_proj = nn.Linear(context_dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, latent_dim)
        self.attn_drop = nn.Dropout(dropout)

    def forward(self, latent: Tensor, context: Tensor, mask: Tensor | None = None) -> Tensor:
        """Cross-attend from latent queries to context keys/values.

        Args:
            latent: ``(B, N, D_latent)``.
            context: ``(B, S, D_context)``.
            mask: Optional ``(B, S)`` boolean mask (True = ignore).

        Returns:
            Updated latent tensor ``(B, N, D_latent)``.
        """
        q = self.norm_latent(latent)
        kv = self.norm_context(context)

        q = rearrange(self.q_proj(q), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.k_proj(kv), "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(self.v_proj(kv), "b s (h d) -> b h s d", h=self.num_heads)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1).unsqueeze(2), float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)
        out = rearrange(out, "b h n d -> b n (h d)")
        return latent + self.out_proj(out)


class _PerceiverSelfAttention(nn.Module):
    """Self-attention block over the latent array."""

    def __init__(self, latent_dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(latent_dim)
        self.attn = nn.MultiheadAttention(
            embed_dim=latent_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(latent_dim)
        hidden = int(latent_dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, latent_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Self-attend over latent array.

        Args:
            x: Latent tensor ``(B, N, D)``.

        Returns:
            Tensor of shape ``(B, N, D)``.
        """
        h = self.norm1(x)
        h, _ = self.attn(h, h, h)
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x


class PerceiverFusion(nn.Module):
    """Perceiver IO-style fusion with a fixed-size latent bottleneck.

    Learned latent queries attend to concatenated modality tokens through
    alternating cross-attention and self-attention layers.  This
    produces a fixed-size representation regardless of the total
    number of input tokens.

    Architecture per depth iteration:
        cross-attend(latent, concat_inputs) → self-attend(latent)

    Args:
        embed_dim: Dimension of modality embeddings.
        latent_dim: Dimension of the latent array (can differ from embed_dim).
        num_latents: Number of latent query vectors.
        num_heads: Attention heads.
        depth: Number of cross-attend → self-attend iterations.
        mlp_ratio: FFN expansion ratio.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        latent_dim: int = 768,
        num_latents: int = 256,
        num_heads: int = 12,
        depth: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_latents = num_latents
        self.latent_dim = latent_dim
        self.depth = depth

        # Learned latent queries
        self.latent_queries = nn.Parameter(torch.randn(1, num_latents, latent_dim) * 0.02)

        # Optional projection if embed_dim != latent_dim
        self.input_proj = (
            nn.Linear(embed_dim, latent_dim) if embed_dim != latent_dim else nn.Identity()
        )

        # Build cross-attend / self-attend blocks for each depth
        self.cross_attn_layers = nn.ModuleList()
        self.self_attn_layers = nn.ModuleList()
        for _ in range(depth):
            self.cross_attn_layers.append(
                _PerceiverCrossAttention(latent_dim, latent_dim, num_heads, dropout)
            )
            self.self_attn_layers.append(
                _PerceiverSelfAttention(latent_dim, num_heads, mlp_ratio, dropout)
            )

        self.norm = nn.LayerNorm(latent_dim)

    def forward(
        self,
        modality_embeddings: dict[str, Tensor],
        masks: dict[str, Tensor] | None = None,
    ) -> Tensor:
        """Fuse multi-modal tokens through the Perceiver bottleneck.

        Args:
            modality_embeddings: Mapping from modality name to embedding
                tensor of shape ``(B, S_i, embed_dim)``.
            masks: Optional mapping from modality name to boolean padding
                mask ``(B, S_i)`` where ``True`` = padded (ignore).

        Returns:
            Latent representation of shape ``(B, num_latents, latent_dim)``.
        """
        # Concatenate all modality tokens
        all_tokens: list[Tensor] = []
        all_masks: list[Tensor] = []
        B = None

        for name, emb in modality_embeddings.items():
            if B is None:
                B = emb.shape[0]
            projected = self.input_proj(emb)
            all_tokens.append(projected)

            if masks is not None and name in masks:
                all_masks.append(masks[name])
            else:
                # No mask → all valid
                all_masks.append(
                    torch.zeros(emb.shape[0], emb.shape[1], dtype=torch.bool, device=emb.device)
                )

        context = torch.cat(all_tokens, dim=1)  # (B, S_total, latent_dim)
        context_mask = torch.cat(all_masks, dim=1)  # (B, S_total)

        # Expand latent queries to batch
        latent = repeat(self.latent_queries, "1 n d -> b n d", b=B)

        # Iterative cross-attend → self-attend
        for cross_attn, self_attn in zip(self.cross_attn_layers, self.self_attn_layers):
            latent = cross_attn(latent, context, mask=context_mask)
            latent = self_attn(latent)

        latent = self.norm(latent)
        return latent


# ---------------------------------------------------------------------------
# ModalityDropout
# ---------------------------------------------------------------------------

class ModalityDropout(nn.Module):
    """Training regularisation that randomly drops entire modalities.

    During training, each modality is independently zeroed out with
    probability ``drop_rate``.  At least one modality is always kept.
    During evaluation this module is a no-op.

    Args:
        drop_rate: Probability of dropping each modality (default 0.1).
    """

    def __init__(self, drop_rate: float = 0.1) -> None:
        super().__init__()
        assert 0.0 <= drop_rate < 1.0, "drop_rate must be in [0, 1)"
        self.drop_rate = drop_rate

    def forward(self, modality_embeddings: dict[str, Tensor]) -> dict[str, Tensor]:
        """Randomly zero-out entire modality embeddings during training.

        Args:
            modality_embeddings: Mapping from modality name to embedding
                tensor of shape ``(B, S_i, D)``.

        Returns:
            Same dict structure with some modalities zeroed.  At least
            one modality is always preserved.
        """
        if not self.training or self.drop_rate == 0.0:
            return modality_embeddings

        names = list(modality_embeddings.keys())
        num_modalities = len(names)

        if num_modalities <= 1:
            return modality_embeddings

        # Sample a binary mask for each modality
        keep_mask = torch.rand(num_modalities) >= self.drop_rate

        # Guarantee at least one modality survives
        if not keep_mask.any():
            keep_mask[torch.randint(num_modalities, (1,)).item()] = True

        result: dict[str, Tensor] = {}
        for i, name in enumerate(names):
            if keep_mask[i]:
                result[name] = modality_embeddings[name]
            else:
                result[name] = torch.zeros_like(modality_embeddings[name])

        return result
