"""SwachhZero Earth Foundation Model.

A multi-modal transformer architecture for planetary-scale understanding.
Fuses satellite imagery, climate data, sensor readings, acoustic monitoring,
and socioeconomic indicators into unified Earth representations.

Architecture inspired by:
- Prithvi (IBM/NASA): Geospatial foundation model
- ClimaX (Microsoft): Weather/climate foundation model
- ImageBind (Meta): Multi-modal embedding alignment
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce
from pydantic import BaseModel, Field

from swachhzero.models.foundation.encoders import (
    ClimateEncoder,
    SatelliteEncoder,
    SpectrogramEncoder,
    TabularEncoder,
    TimeSeriesEncoder,
)
from swachhzero.models.foundation.fusion import (
    GatedFusion,
    ModalityDropout,
    PerceiverFusion,
)

__all__ = [
    "EarthModelConfig",
    "EarthFoundationModel",
    "ClassificationHead",
    "RegressionHead",
    "SegmentationHead",
    "EmbeddingHead",
]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VALID_MODALITIES = frozenset(
    {"satellite", "climate", "timeseries", "acoustic", "tabular"}
)
VALID_TASKS = frozenset(
    {"embed", "classify", "regress", "segment"}
)


class EarthModelConfig(BaseModel):
    """Configuration for the Earth Foundation Model.

    All hyper-parameters for encoder, fusion, and task-head modules are
    centralised here so the model can be fully reconstructed from a
    single serialised config.
    """

    # Core transformer dimensions
    embed_dim: int = Field(default=768, description="Shared embedding dimension across modalities")
    num_heads: int = Field(default=12, description="Number of attention heads")
    depth: int = Field(default=12, description="Depth of the Perceiver fusion")
    mlp_ratio: float = Field(default=4.0, description="FFN expansion ratio")
    dropout: float = Field(default=0.1, description="Global dropout probability")

    # Perceiver fusion
    num_latents: int = Field(default=256, description="Number of Perceiver latent vectors")

    # Modality selection
    modalities: list[str] = Field(
        default=["satellite", "climate", "timeseries", "acoustic", "tabular"],
        description="Active modalities",
    )

    # Image / satellite settings
    patch_size: int = Field(default=16, description="ViT patch size")
    image_size: int = Field(default=224, description="Expected image spatial size")
    in_channels: int = Field(default=12, description="Satellite image channels (Sentinel-2)")

    # Climate settings
    climate_variables: int = Field(default=6, description="Number of climate variables")
    climate_time_steps: int = Field(default=12, description="Temporal depth of climate volumes")
    climate_grid_h: int = Field(default=32, description="Climate grid latitude size")
    climate_grid_w: int = Field(default=64, description="Climate grid longitude size")

    # Time-series settings
    ts_input_dim: int = Field(default=16, description="Sensor channels per time step")
    max_seq_len: int = Field(default=512, description="Maximum time-series sequence length")

    # Acoustic settings
    freq_bins: int = Field(default=128, description="Spectrogram frequency bins")
    time_frames: int = Field(default=256, description="Spectrogram time frames")

    # Tabular settings
    num_continuous: int = Field(default=32, description="Number of continuous tabular features")
    categorical_sizes: list[int] = Field(
        default_factory=list, description="Vocabulary sizes for categorical features",
    )

    # Task head settings
    num_classes: int = Field(default=10, description="Number of classes for classification / segmentation")
    regression_targets: int = Field(default=1, description="Number of regression outputs")

    # Modality dropout during training
    modality_drop_rate: float = Field(default=0.1, description="Rate of dropping entire modalities")

    # Encoder depth (shared across non-satellite encoders)
    encoder_depth: int = Field(default=4, description="Transformer depth in individual encoders")


# ---------------------------------------------------------------------------
# Task Heads
# ---------------------------------------------------------------------------

class ClassificationHead(nn.Module):
    """Classification head for land-use or categorical prediction.

    Operates on either the pooled latent representation or CLS tokens.

    Args:
        embed_dim: Input feature dimension.
        num_classes: Number of output classes.
        dropout: Dropout before the final linear layer.
    """

    def __init__(self, embed_dim: int = 768, num_classes: int = 10, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map fused representation to class logits.

        Args:
            x: Fused tensor ``(B, D)`` or ``(B, N, D)`` — pooled if 3-D.

        Returns:
            Logits of shape ``(B, num_classes)``.
        """
        if x.dim() == 3:
            x = x.mean(dim=1)
        return self.head(x)


class RegressionHead(nn.Module):
    """Regression head for continuous value prediction (temperature, AQI, etc.).

    Args:
        embed_dim: Input feature dimension.
        num_targets: Number of continuous output variables.
        dropout: Dropout rate.
    """

    def __init__(self, embed_dim: int = 768, num_targets: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_targets),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map fused representation to continuous predictions.

        Args:
            x: Fused tensor ``(B, D)`` or ``(B, N, D)``.

        Returns:
            Predictions of shape ``(B, num_targets)``.
        """
        if x.dim() == 3:
            x = x.mean(dim=1)
        return self.head(x)


class SegmentationHead(nn.Module):
    """Segmentation head for pixel-wise prediction (deforestation mapping).

    Up-projects from the latent array back to spatial resolution via
    transposed convolutions.

    Args:
        embed_dim: Latent embedding dimension.
        num_classes: Number of segmentation classes.
        image_size: Target spatial resolution.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 10,
        image_size: int = 224,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.embed_dim = embed_dim

        # Project latent tokens → spatial feature map
        # We'll reshape latents to a sqrt(N) × sqrt(N) grid, then upsample
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map latent representation to pixel-wise class predictions.

        Args:
            x: Latent tensor ``(B, N, D)`` where N is the number of
                latent vectors (e.g. 256 → 16×16 grid).

        Returns:
            Segmentation logits of shape ``(B, num_classes, H, W)``.
        """
        B, N, D = x.shape
        x = self.norm(self.proj(x))
        x = self.dropout(x)

        # Reshape to spatial grid
        grid_size = int(N ** 0.5)
        if grid_size * grid_size != N:
            # Pad or truncate to nearest perfect square
            target_n = grid_size * grid_size
            if target_n < N:
                x = x[:, :target_n, :]
            else:
                pad = torch.zeros(B, target_n - N, D, device=x.device, dtype=x.dtype)
                x = torch.cat([x, pad], dim=1)
            N = target_n

        grid_size = int(N ** 0.5)
        x = rearrange(x, "b (h w) d -> b d h w", h=grid_size, w=grid_size)

        x = self.decoder(x)  # (B, num_classes, H', W')

        # Interpolate to target image size
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return x


class EmbeddingHead(nn.Module):
    """Embedding head for representation / contrastive learning.

    Projects the fused representation to a normalised embedding space
    suitable for cosine similarity-based retrieval or alignment losses.

    Args:
        embed_dim: Input dimension.
        proj_dim: Output projection dimension.
    """

    def __init__(self, embed_dim: int = 768, proj_dim: int = 256) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project and L2-normalise fused features.

        Args:
            x: Fused tensor ``(B, D)`` or ``(B, N, D)``.

        Returns:
            L2-normalised embedding ``(B, proj_dim)``.
        """
        if x.dim() == 3:
            x = x.mean(dim=1)
        x = self.proj(x)
        return F.normalize(x, p=2, dim=-1)


# ---------------------------------------------------------------------------
# Earth Foundation Model
# ---------------------------------------------------------------------------

class EarthFoundationModel(nn.Module):
    """Multi-modal Earth Foundation Model.

    Fuses satellite imagery, climate data, sensor time-series, acoustic
    monitoring, and socioeconomic indicators into unified Earth
    representations.  The model operates in three stages:

    1. **Encode** — each modality is independently tokenised and embedded.
    2. **Fuse** — all tokens are combined via Perceiver IO-style fusion.
    3. **Predict** — task-specific heads map the fused latent to outputs.

    The model gracefully handles missing modalities: only the modalities
    present in the input dict are encoded and fused.

    Args:
        config: :class:`EarthModelConfig` with all hyper-parameters.
    """

    def __init__(self, config: EarthModelConfig) -> None:
        super().__init__()
        self.config = config
        c = config  # shorthand

        # ----- Modality Encoders -----
        self.encoders: nn.ModuleDict = nn.ModuleDict()

        if "satellite" in c.modalities:
            self.encoders["satellite"] = SatelliteEncoder(
                in_channels=c.in_channels,
                embed_dim=c.embed_dim,
                patch_size=c.patch_size,
                image_size=c.image_size,
                num_heads=c.num_heads,
                depth=c.encoder_depth,
                dropout=c.dropout,
            )

        if "climate" in c.modalities:
            self.encoders["climate"] = ClimateEncoder(
                num_variables=c.climate_variables,
                time_steps=c.climate_time_steps,
                grid_h=c.climate_grid_h,
                grid_w=c.climate_grid_w,
                embed_dim=c.embed_dim,
                dropout=c.dropout,
            )

        if "timeseries" in c.modalities:
            self.encoders["timeseries"] = TimeSeriesEncoder(
                input_dim=c.ts_input_dim,
                embed_dim=c.embed_dim,
                num_heads=c.num_heads,
                depth=c.encoder_depth,
                max_seq_len=c.max_seq_len,
                dropout=c.dropout,
            )

        if "acoustic" in c.modalities:
            self.encoders["acoustic"] = SpectrogramEncoder(
                in_channels=1,
                embed_dim=c.embed_dim,
                patch_size=c.patch_size,
                freq_bins=c.freq_bins,
                time_frames=c.time_frames,
                num_heads=c.num_heads,
                depth=c.encoder_depth,
                dropout=c.dropout,
            )

        if "tabular" in c.modalities:
            self.encoders["tabular"] = TabularEncoder(
                num_continuous=c.num_continuous,
                categorical_sizes=c.categorical_sizes,
                embed_dim=c.embed_dim,
                dropout=c.dropout,
            )

        # ----- Modality Dropout -----
        self.modality_dropout = ModalityDropout(drop_rate=c.modality_drop_rate)

        # ----- Fusion -----
        self.fusion = PerceiverFusion(
            embed_dim=c.embed_dim,
            latent_dim=c.embed_dim,
            num_latents=c.num_latents,
            num_heads=c.num_heads,
            depth=c.depth,
            mlp_ratio=c.mlp_ratio,
            dropout=c.dropout,
        )

        # ----- Gated Fusion (auxiliary — useful for quick pooled output) -----
        self.gated_fusion = GatedFusion(
            embed_dim=c.embed_dim,
            num_modalities=len(c.modalities),
        )

        # ----- Task Heads -----
        self.task_heads = nn.ModuleDict({
            "classify": ClassificationHead(
                embed_dim=c.embed_dim,
                num_classes=c.num_classes,
                dropout=c.dropout,
            ),
            "regress": RegressionHead(
                embed_dim=c.embed_dim,
                num_targets=c.regression_targets,
                dropout=c.dropout,
            ),
            "segment": SegmentationHead(
                embed_dim=c.embed_dim,
                num_classes=c.num_classes,
                image_size=c.image_size,
                dropout=c.dropout,
            ),
            "embed": EmbeddingHead(
                embed_dim=c.embed_dim,
                proj_dim=c.embed_dim // 3,
            ),
        })

        # Log parameter count
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(
            "EarthFoundationModel initialised: %.2fM params (%.2fM trainable), "
            "modalities=%s, latents=%d, depth=%d",
            total_params / 1e6,
            trainable_params / 1e6,
            c.modalities,
            c.num_latents,
            c.depth,
        )

    # ------------------------------------------------------------------
    # Core methods
    # ------------------------------------------------------------------

    def encode(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Independently encode each modality present in *inputs*.

        Args:
            inputs: Mapping from modality name to raw input tensors.
                Expected keys and shapes:

                - ``"satellite"``: ``(B, C, H, W)`` or ``(B, T, C, H, W)``
                - ``"climate"``:   ``(B, V, T, H, W)``
                - ``"timeseries"``: ``(B, T, D)``
                - ``"acoustic"``:  ``(B, 1, F, T_f)``
                - ``"tabular"``:   ``(B, num_continuous)`` or dict with
                  ``"continuous"`` and ``"categorical"`` keys.

                Additional modality-specific kwargs (e.g. ``timestamps``,
                ``mask``) can be passed as a tuple
                ``(tensor, {kwargs_dict})``.

        Returns:
            Dict mapping modality name → embedding ``(B, S_i, embed_dim)``.
        """
        embeddings: dict[str, torch.Tensor] = {}

        for modality_name, encoder in self.encoders.items():
            if modality_name not in inputs:
                continue

            raw = inputs[modality_name]

            # Support (tensor, kwargs_dict) tuples for extra args
            kwargs: dict[str, Any] = {}
            if isinstance(raw, (tuple, list)) and len(raw) == 2 and isinstance(raw[1], dict):
                raw, kwargs = raw

            if modality_name == "tabular":
                if isinstance(raw, dict):
                    emb = encoder(
                        x_continuous=raw["continuous"],
                        x_categorical=raw.get("categorical"),
                    )
                else:
                    emb = encoder(x_continuous=raw, **kwargs)
            else:
                emb = encoder(raw, **kwargs)

            embeddings[modality_name] = emb

        return embeddings

    def fuse(self, embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
        """Fuse per-modality embeddings into a unified representation.

        Applies modality dropout during training, then runs Perceiver
        fusion over all surviving tokens.

        Args:
            embeddings: Dict from :meth:`encode`.

        Returns:
            Latent tensor of shape ``(B, num_latents, embed_dim)``.
        """
        # Modality dropout (training only)
        embeddings = self.modality_dropout(embeddings)

        # Perceiver IO fusion
        fused = self.fusion(embeddings)
        return fused

    def predict(self, fused: torch.Tensor, task: str = "embed") -> torch.Tensor:
        """Apply a task-specific head to the fused representation.

        Args:
            fused: Fused latent from :meth:`fuse`, shape
                ``(B, num_latents, embed_dim)``.
            task: One of ``"embed"``, ``"classify"``, ``"regress"``,
                ``"segment"``.

        Returns:
            Task-dependent output tensor.
        """
        if task not in self.task_heads:
            msg = f"Unknown task '{task}'. Available: {list(self.task_heads.keys())}"
            raise ValueError(msg)
        return self.task_heads[task](fused)

    # ------------------------------------------------------------------
    # Main forward
    # ------------------------------------------------------------------

    def forward(
        self,
        inputs: dict[str, Any],
        task: str = "embed",
    ) -> torch.Tensor:
        """Full forward pass: encode → fuse → predict.

        Args:
            inputs: Raw modality inputs (see :meth:`encode`).
            task: Target task name (see :meth:`predict`).

        Returns:
            Task-specific output tensor.  Shape depends on *task*:
            - ``"embed"``:    ``(B, proj_dim)``
            - ``"classify"``: ``(B, num_classes)``
            - ``"regress"``:  ``(B, num_targets)``
            - ``"segment"``:  ``(B, num_classes, H, W)``
        """
        embeddings = self.encode(inputs)
        if not embeddings:
            msg = (
                "No modality data found in inputs. "
                f"Expected at least one of: {list(self.encoders.keys())}"
            )
            raise ValueError(msg)
        fused = self.fuse(embeddings)
        return self.predict(fused, task=task)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_encoder(self, modality: str) -> nn.Module:
        """Retrieve a specific modality encoder.

        Args:
            modality: Name of the modality.

        Returns:
            The encoder ``nn.Module``.

        Raises:
            KeyError: If the modality encoder is not present.
        """
        if modality not in self.encoders:
            msg = f"No encoder for modality '{modality}'. Available: {list(self.encoders.keys())}"
            raise KeyError(msg)
        return self.encoders[modality]

    def freeze_encoders(self) -> None:
        """Freeze all modality encoder parameters (for fine-tuning fusion/heads only)."""
        for encoder in self.encoders.values():
            for param in encoder.parameters():
                param.requires_grad = False
        logger.info("All modality encoders frozen.")

    def unfreeze_encoders(self) -> None:
        """Unfreeze all modality encoder parameters."""
        for encoder in self.encoders.values():
            for param in encoder.parameters():
                param.requires_grad = True
        logger.info("All modality encoders unfrozen.")

    @property
    def num_parameters(self) -> dict[str, int]:
        """Return parameter counts per component."""
        counts: dict[str, int] = {}
        for name, encoder in self.encoders.items():
            counts[f"encoder_{name}"] = sum(p.numel() for p in encoder.parameters())
        counts["fusion"] = sum(p.numel() for p in self.fusion.parameters())
        for name, head in self.task_heads.items():
            counts[f"head_{name}"] = sum(p.numel() for p in head.parameters())
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts
