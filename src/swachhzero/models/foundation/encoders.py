"""Modality-specific encoders for the Earth Foundation Model.

Each encoder transforms raw input from one data modality into a
fixed-dimensional embedding that can be fused across modalities.
Inspired by: Prithvi (IBM/NASA), ClimaX (Microsoft), ImageBind (Meta).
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
    "PatchEmbedding",
    "SatelliteEncoder",
    "ClimateEncoder",
    "TimeSeriesEncoder",
    "SpectrogramEncoder",
    "TabularEncoder",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sinusoidal_encoding(length: int, dim: int, base: float = 10_000.0) -> Tensor:
    """Generate sinusoidal positional encoding table.

    Args:
        length: Maximum sequence length.
        dim: Embedding dimension (must be even).
        base: Frequency base for the sinusoidal functions.

    Returns:
        Tensor of shape ``(length, dim)`` with alternating sin/cos values.
    """
    assert dim % 2 == 0, "Embedding dimension must be even for sinusoidal encoding"
    positions = torch.arange(length, dtype=torch.float32).unsqueeze(1)  # (L, 1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(base) / dim)
    )  # (dim/2,)
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term)
    return pe


def _timestamp_encoding(timestamps: Tensor, dim: int) -> Tensor:
    """Encode absolute timestamps (seconds since epoch) into sinusoidal vectors.

    Args:
        timestamps: Tensor of shape ``(B,)`` or ``(B, T)`` with unix timestamps.
        dim: Target embedding dimension.

    Returns:
        Tensor of shape ``(*timestamps.shape, dim)``.
    """
    if timestamps.dim() == 1:
        timestamps = timestamps.unsqueeze(-1)  # (B, 1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32, device=timestamps.device)
        * (-math.log(10_000.0) / dim)
    )
    # Normalise timestamps to a reasonable range (days since epoch)
    t = timestamps.float() / 86_400.0  # seconds → days
    t = t.unsqueeze(-1)  # (..., 1)
    enc = torch.zeros(*timestamps.shape, dim, device=timestamps.device)
    enc[..., 0::2] = torch.sin(t * div_term)
    enc[..., 1::2] = torch.cos(t * div_term)
    return enc


# ---------------------------------------------------------------------------
# PatchEmbedding
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """Convert an image into a sequence of patch tokens (ViT-style).

    Uses a single ``Conv2d`` with ``kernel_size == stride == patch_size`` to
    project each non-overlapping patch into ``embed_dim``.  A learnable
    ``[CLS]`` token is prepended and learnable position embeddings are added.

    Args:
        in_channels: Number of input channels (default 12 for Sentinel-2).
        embed_dim: Dimension of each patch embedding.
        patch_size: Height/width of each square patch.
        image_size: Expected spatial size of the input image.
        dropout: Dropout probability applied after position embedding addition.
    """

    def __init__(
        self,
        in_channels: int = 12,
        embed_dim: int = 768,
        patch_size: int = 16,
        image_size: int = 224,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"
        self.patch_size = patch_size
        self.num_patches = (image_size // patch_size) ** 2
        self.embed_dim = embed_dim

        # Conv2d projection: each patch_size×patch_size region → embed_dim
        self.proj = nn.Conv2d(
            in_channels, embed_dim, kernel_size=patch_size, stride=patch_size,
        )

        # Learnable CLS token and position embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.proj.weight.view(self.proj.weight.size(0), -1))
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor) -> Tensor:
        """Project image to patch tokens with CLS token and positional encoding.

        Args:
            x: Input image tensor of shape ``(B, C, H, W)``.

        Returns:
            Patch token sequence of shape ``(B, num_patches + 1, embed_dim)``.
        """
        B = x.shape[0]
        # (B, C, H, W) → (B, embed_dim, H', W') → (B, embed_dim, num_patches)
        x = self.proj(x)
        x = rearrange(x, "b e h w -> b (h w) e")  # (B, num_patches, embed_dim)

        # Prepend CLS token
        cls_tokens = repeat(self.cls_token, "1 1 e -> b 1 e", b=B)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, num_patches+1, embed_dim)

        # Add position embeddings
        x = x + self.pos_embed[:, : x.size(1), :]
        x = self.dropout(x)
        return x


# ---------------------------------------------------------------------------
# SatelliteEncoder
# ---------------------------------------------------------------------------

class SatelliteEncoder(nn.Module):
    """Encoder for multi-spectral satellite imagery.

    Wraps :class:`PatchEmbedding` and adds temporal encoding (sinusoidal)
    for multi-temporal image stacks plus optional spectral band grouping for
    processing bands at different native resolutions.

    Args:
        in_channels: Number of spectral bands (default 12 for Sentinel-2).
        embed_dim: Embedding dimension.
        patch_size: Patch size for ViT-style embedding.
        image_size: Spatial size of each image.
        num_heads: Number of attention heads in the temporal transformer.
        depth: Number of transformer layers for temporal reasoning.
        dropout: Dropout probability.
        spectral_groups: Optional list of band index groups for multi-scale
            processing, e.g. ``[[0,1,2,3], [4,5,6], [7,8,9,10,11]]``.
    """

    def __init__(
        self,
        in_channels: int = 12,
        embed_dim: int = 768,
        patch_size: int = 16,
        image_size: int = 224,
        num_heads: int = 12,
        depth: int = 4,
        dropout: float = 0.1,
        spectral_groups: list[list[int]] | None = None,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.spectral_groups = spectral_groups

        if spectral_groups is not None:
            # Build separate patch embeddings per spectral group
            self.group_embeddings = nn.ModuleList([
                PatchEmbedding(
                    in_channels=len(group),
                    embed_dim=embed_dim,
                    patch_size=patch_size,
                    image_size=image_size,
                    dropout=dropout,
                )
                for group in spectral_groups
            ])
            self.group_proj = nn.Linear(embed_dim * len(spectral_groups), embed_dim)
        else:
            self.patch_embed = PatchEmbedding(
                in_channels=in_channels,
                embed_dim=embed_dim,
                patch_size=patch_size,
                image_size=image_size,
                dropout=dropout,
            )

        # Temporal transformer for multi-temporal stacks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.temporal_norm = nn.LayerNorm(embed_dim)

    def forward(self, x: Tensor, timestamps: Tensor | None = None) -> Tensor:
        """Encode satellite image(s) into patch embeddings.

        Args:
            x: Satellite image(s) of shape ``(B, C, H, W)`` for single
                temporal frame or ``(B, T, C, H, W)`` for multi-temporal.
            timestamps: Optional unix timestamps of shape ``(B,)`` or
                ``(B, T)`` for temporal encoding.

        Returns:
            Embeddings of shape ``(B, seq_len, embed_dim)``.
        """
        multi_temporal = x.dim() == 5
        if multi_temporal:
            B, T, C, H, W = x.shape
            x = rearrange(x, "b t c h w -> (b t) c h w")
        else:
            B = x.shape[0]
            T = 1

        # Patch embed (optionally per spectral group)
        if self.spectral_groups is not None:
            group_tokens = []
            for group_idxs, group_embed in zip(
                self.spectral_groups, self.group_embeddings
            ):
                x_group = x[:, group_idxs, :, :]
                group_tokens.append(group_embed(x_group))
            # Concatenate embeddings from all groups along feature dim
            x = torch.cat(group_tokens, dim=-1)  # (B*T, seq, embed_dim*G)
            x = self.group_proj(x)  # (B*T, seq, embed_dim)
        else:
            x = self.patch_embed(x)  # (B*T, num_patches+1, embed_dim)

        if multi_temporal:
            seq_len = x.shape[1]
            x = rearrange(x, "(b t) s e -> b (t s) e", b=B, t=T)

            # Add temporal encoding
            if timestamps is not None:
                temp_enc = _timestamp_encoding(timestamps, self.embed_dim)  # (B, T, embed_dim)
                temp_enc = repeat(temp_enc, "b t e -> b (t s) e", s=seq_len)
                x = x + temp_enc

            x = self.temporal_encoder(x)
            x = self.temporal_norm(x)
        else:
            if timestamps is not None:
                temp_enc = _timestamp_encoding(timestamps, self.embed_dim)  # (B, 1, embed_dim)
                if temp_enc.dim() == 2:
                    temp_enc = temp_enc.unsqueeze(1)
                x = x + temp_enc

        return x


# ---------------------------------------------------------------------------
# ClimateEncoder
# ---------------------------------------------------------------------------

class ClimateEncoder(nn.Module):
    """Encoder for gridded climate and atmospheric data volumes.

    Uses 3D convolutions over (time, lat, lon) volumes followed by
    learnable positional encoding and variable-wise tokenisation where
    each climate variable becomes a separate token.

    Args:
        num_variables: Number of climate variables (e.g. temperature, humidity).
        time_steps: Expected temporal depth of the input volume.
        grid_h: Latitude grid size.
        grid_w: Longitude grid size.
        embed_dim: Output embedding dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        num_variables: int = 6,
        time_steps: int = 12,
        grid_h: int = 32,
        grid_w: int = 64,
        embed_dim: int = 768,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_variables = num_variables

        # 3D convolution over (T, H, W) — one feature map per variable
        self.conv3d = nn.Sequential(
            nn.Conv3d(num_variables, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.GELU(),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.GELU(),
            nn.AdaptiveAvgPool3d((time_steps, 4, 4)),  # Fixed spatial tokens
        )
        # Project pooled features to embed_dim
        self.proj = nn.Linear(128 * 4 * 4, embed_dim)

        # Variable-level tokenisation: each variable gets its own learned token
        self.variable_embed = nn.Embedding(num_variables, embed_dim)

        # Spatial positional encoding
        self.spatial_pos = nn.Parameter(torch.zeros(1, time_steps, embed_dim))
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: Tensor, variables: list[str] | None = None,
    ) -> Tensor:
        """Encode gridded climate data.

        Args:
            x: Climate volume of shape ``(B, V, T, H, W)`` where V is the
                number of variables.
            variables: Optional list of variable names (for logging /
                downstream use; does not affect computation).

        Returns:
            Embeddings of shape ``(B, seq_len, embed_dim)`` where
            ``seq_len = time_steps + num_variables``.
        """
        B, V, T, H, W = x.shape

        # 3D conv path → spatial tokens
        conv_out = self.conv3d(x)  # (B, 128, T, 4, 4)
        conv_out = rearrange(conv_out, "b c t h w -> b t (c h w)")  # (B, T, 128*4*4)
        spatial_tokens = self.proj(conv_out)  # (B, T, embed_dim)
        spatial_tokens = spatial_tokens + self.spatial_pos[:, :T, :]

        # Variable tokens
        var_ids = torch.arange(V, device=x.device)
        var_tokens = self.variable_embed(var_ids)  # (V, embed_dim)
        var_tokens = repeat(var_tokens, "v e -> b v e", b=B)

        # Combine spatial and variable tokens
        tokens = torch.cat([spatial_tokens, var_tokens], dim=1)
        tokens = self.norm(tokens)
        tokens = self.dropout(tokens)
        return tokens


# ---------------------------------------------------------------------------
# TimeSeriesEncoder
# ---------------------------------------------------------------------------

class TimeSeriesEncoder(nn.Module):
    """Encoder for irregular sensor time-series data.

    Combines 1-D temporal convolutions with a transformer encoder to
    capture both local patterns and long-range dependencies.  Supports
    irregular timestamps through time-aware positional encoding and
    variable-length sequences via padding masks.

    Args:
        input_dim: Number of sensor channels / features per time step.
        embed_dim: Embedding dimension.
        num_heads: Attention heads in the transformer layers.
        depth: Number of transformer encoder layers.
        conv_kernel: Kernel size for the 1D causal convolution.
        max_seq_len: Maximum sequence length for positional encoding.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        input_dim: int = 16,
        embed_dim: int = 768,
        num_heads: int = 12,
        depth: int = 4,
        conv_kernel: int = 5,
        max_seq_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim

        # 1-D temporal convolution front-end
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, embed_dim // 2, kernel_size=conv_kernel, padding=conv_kernel // 2),
            nn.GELU(),
            nn.Conv1d(embed_dim // 2, embed_dim, kernel_size=conv_kernel, padding=conv_kernel // 2),
            nn.GELU(),
        )

        # Default sinusoidal positional encoding (used when timestamps absent)
        self.register_buffer(
            "default_pos_enc",
            _sinusoidal_encoding(max_seq_len, embed_dim),
        )

        # Linear projection for time-aware positional encoding
        self.time_proj = nn.Linear(embed_dim, embed_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: Tensor,
        timestamps: Tensor | None = None,
        mask: Tensor | None = None,
    ) -> Tensor:
        """Encode sensor time-series data.

        Args:
            x: Sensor readings of shape ``(B, T, D)`` where D is ``input_dim``.
            timestamps: Optional timestamps of shape ``(B, T)`` (seconds since
                epoch) for time-aware positional encoding.
            mask: Optional boolean mask of shape ``(B, T)`` where ``True``
                indicates a padded (invalid) position.

        Returns:
            Embeddings of shape ``(B, T, embed_dim)``.
        """
        B, T, D = x.shape

        # 1-D convolution expects (B, D, T)
        x = rearrange(x, "b t d -> b d t")
        x = self.conv(x)  # (B, embed_dim, T)
        x = rearrange(x, "b e t -> b t e")  # (B, T, embed_dim)

        # Positional encoding
        if timestamps is not None:
            pos = _timestamp_encoding(timestamps, self.embed_dim)  # (B, T, embed_dim)
            pos = self.time_proj(pos)
        else:
            pos = self.default_pos_enc[:T, :].unsqueeze(0).expand(B, -1, -1)

        x = x + pos

        # Transformer with optional padding mask
        src_key_padding_mask = mask  # True = ignore
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)
        x = self.norm(x)
        return x


# ---------------------------------------------------------------------------
# SpectrogramEncoder
# ---------------------------------------------------------------------------

class SpectrogramEncoder(nn.Module):
    """Encoder for acoustic / bioacoustic spectrogram data.

    A 2-D CNN operating on time-frequency representations (mel
    spectrograms) followed by patch-based tokenisation similar to
    audio transformers (AST / Audio-MAE).

    Args:
        in_channels: Number of input channels (1 for mono spectrogram).
        embed_dim: Embedding dimension.
        patch_size: Patch size for the spectrogram grid.
        freq_bins: Number of frequency bins in the spectrogram.
        time_frames: Number of time frames in the spectrogram.
        num_heads: Attention heads for the self-attention layers.
        depth: Number of transformer encoder layers.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        in_channels: int = 1,
        embed_dim: int = 768,
        patch_size: int = 16,
        freq_bins: int = 128,
        time_frames: int = 256,
        num_heads: int = 12,
        depth: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size

        # 2-D CNN front-end
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
        )
        # After stride-2 twice: spatial dims / 4
        reduced_freq = freq_bins // 4
        reduced_time = time_frames // 4

        # Patch embedding on CNN output
        assert reduced_freq % patch_size == 0 and reduced_time % patch_size == 0, (
            f"Reduced dims ({reduced_freq}, {reduced_time}) must be divisible by patch_size"
        )
        self.num_patches = (reduced_freq // patch_size) * (reduced_time // patch_size)
        self.patch_proj = nn.Conv2d(
            128, embed_dim, kernel_size=patch_size, stride=patch_size,
        )

        # CLS token + position embedding
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """Encode a mel-spectrogram.

        Args:
            x: Spectrogram of shape ``(B, C, F, T)`` where C=in_channels,
                F=freq_bins, T=time_frames.

        Returns:
            Embeddings of shape ``(B, num_patches + 1, embed_dim)``.
        """
        B = x.shape[0]
        x = self.cnn(x)  # (B, 128, F/4, T/4)
        x = self.patch_proj(x)  # (B, embed_dim, pH, pW)
        x = rearrange(x, "b e h w -> b (h w) e")  # (B, num_patches, embed_dim)

        cls_tokens = repeat(self.cls_token, "1 1 e -> b 1 e", b=B)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed[:, : x.size(1), :]
        x = self.dropout(x)

        x = self.transformer(x)
        x = self.norm(x)
        return x


# ---------------------------------------------------------------------------
# TabularEncoder
# ---------------------------------------------------------------------------

class TabularEncoder(nn.Module):
    """Encoder for tabular socioeconomic / indicator data.

    Applies feature-wise embedding:
    - **Continuous features** are projected via a shared linear layer.
    - **Categorical features** use learned embedding tables.

    Each feature becomes its own token so that the downstream fusion
    module can attend over individual indicators.

    Args:
        num_continuous: Number of continuous features.
        categorical_sizes: List of vocabulary sizes for each categorical
            feature.  ``len(categorical_sizes)`` gives the number of
            categorical features.
        embed_dim: Embedding dimension.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        num_continuous: int = 32,
        categorical_sizes: list[int] | None = None,
        embed_dim: int = 768,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_continuous = num_continuous
        self.categorical_sizes = categorical_sizes or []

        # Continuous features: per-feature projection
        self.cont_proj = nn.Linear(1, embed_dim)
        self.cont_norm = nn.LayerNorm(embed_dim)

        # Categorical features: learned embeddings per feature
        self.cat_embeddings = nn.ModuleList([
            nn.Embedding(vocab_size, embed_dim)
            for vocab_size in self.categorical_sizes
        ])

        # Feature type tokens (continuous vs categorical)
        total_features = num_continuous + len(self.categorical_sizes)
        self.feature_pos = nn.Parameter(torch.zeros(1, total_features, embed_dim))
        nn.init.trunc_normal_(self.feature_pos, std=0.02)

        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x_continuous: Tensor,
        x_categorical: Tensor | None = None,
    ) -> Tensor:
        """Encode tabular features.

        Args:
            x_continuous: Continuous features of shape ``(B, num_continuous)``.
            x_categorical: Optional categorical feature indices of shape
                ``(B, num_categorical)`` with integer dtype.

        Returns:
            Token embeddings of shape ``(B, total_features, embed_dim)``.
        """
        B = x_continuous.shape[0]
        tokens: list[Tensor] = []

        # Continuous tokens — each feature independently projected
        for i in range(self.num_continuous):
            feat = x_continuous[:, i : i + 1]  # (B, 1)
            tok = self.cont_proj(feat)  # (B, embed_dim)
            tokens.append(tok)

        # Categorical tokens
        if x_categorical is not None:
            for i, emb_layer in enumerate(self.cat_embeddings):
                cat_idx = x_categorical[:, i]  # (B,)
                tok = emb_layer(cat_idx)  # (B, embed_dim)
                tokens.append(tok)

        x = torch.stack(tokens, dim=1)  # (B, total_features, embed_dim)
        x = self.cont_norm(x)
        x = x + self.feature_pos[:, : x.size(1), :]
        x = self.norm(x)
        x = self.dropout(x)
        return x
