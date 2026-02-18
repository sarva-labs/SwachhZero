"""Pre-training pipelines for the Earth Foundation Model.

Implements self-supervised and multi-task pre-training strategies
for learning general-purpose Earth representations.

Strategies:
- **MaskedAutoencoderPretrainer**: MAE-style reconstruction of masked patches.
- **ContrastivePretrainer**: CLIP-style multi-modal contrastive alignment.
- **PretrainPipeline**: Orchestrates training loop, checkpointing, and logging.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
from pydantic import BaseModel, Field
from torch.utils.data import DataLoader

from swachhzero.models.foundation.earth_model import EarthFoundationModel

__all__ = [
    "PretrainingConfig",
    "MaskedAutoencoderPretrainer",
    "ContrastivePretrainer",
    "PretrainPipeline",
]

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class PretrainingConfig(BaseModel):
    """Configuration for the pre-training pipeline.

    Covers optimiser hyper-parameters, scheduler, precision, and
    checkpointing settings.
    """

    strategy: Literal["mae", "contrastive", "multitask"] = Field(
        default="mae", description="Pre-training strategy",
    )

    # Optimiser
    learning_rate: float = Field(default=1.5e-4, description="Peak learning rate")
    weight_decay: float = Field(default=0.05, description="AdamW weight decay")
    beta1: float = Field(default=0.9, description="Adam beta1")
    beta2: float = Field(default=0.95, description="Adam beta2")
    max_grad_norm: float = Field(default=1.0, description="Gradient clipping norm")

    # Scheduler
    warmup_steps: int = Field(default=2000, description="Linear warmup steps")
    max_steps: int = Field(default=100_000, description="Total training steps")

    # Batch
    batch_size: int = Field(default=32, description="Per-device batch size")
    accumulation_steps: int = Field(default=1, description="Gradient accumulation steps")

    # Precision
    mixed_precision: bool = Field(default=True, description="Enable AMP mixed precision")

    # Checkpointing
    checkpoint_dir: str = Field(default="checkpoints", description="Directory for checkpoints")
    checkpoint_interval: int = Field(default=5000, description="Steps between checkpoints")

    # Logging
    log_interval: int = Field(default=100, description="Steps between log messages")

    # MAE-specific
    mask_ratio: float = Field(default=0.75, description="Fraction of patches to mask (MAE)")

    # Contrastive-specific
    temperature: float = Field(default=0.07, description="InfoNCE temperature")
    hard_negative_ratio: float = Field(default=0.5, description="Fraction of hard negatives")


# ---------------------------------------------------------------------------
# MAE Decoder (lightweight)
# ---------------------------------------------------------------------------

class _MAEDecoder(nn.Module):
    """Lightweight transformer decoder for masked patch reconstruction.

    Much smaller than the encoder — typically 1-2 layers with reduced
    width, following the MAE design principle.

    Args:
        embed_dim: Encoder embedding dimension.
        decoder_dim: Decoder hidden dimension.
        decoder_depth: Number of decoder transformer layers.
        decoder_heads: Number of decoder attention heads.
        patch_dim: Dimension of a single flattened patch for reconstruction.
        num_patches: Total number of patches.
        dropout: Dropout rate.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        decoder_dim: int = 256,
        decoder_depth: int = 2,
        decoder_heads: int = 8,
        patch_dim: int = 768,
        num_patches: int = 196,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_patches = num_patches

        self.proj = nn.Linear(embed_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, decoder_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim,
            nhead=decoder_heads,
            dim_feedforward=decoder_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=decoder_depth)
        self.norm = nn.LayerNorm(decoder_dim)
        self.head = nn.Linear(decoder_dim, patch_dim)

    def forward(
        self,
        visible_tokens: torch.Tensor,
        visible_indices: torch.Tensor,
        mask_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Reconstruct masked patches from visible tokens.

        Args:
            visible_tokens: Encoder output for visible patches
                ``(B, N_vis, embed_dim)``.
            visible_indices: Indices of visible patches ``(B, N_vis)``.
            mask_indices: Indices of masked patches ``(B, N_mask)``.

        Returns:
            Reconstructed patches at masked positions ``(B, N_mask, patch_dim)``.
        """
        B = visible_tokens.shape[0]
        N_vis = visible_tokens.shape[1]
        N_mask = mask_indices.shape[1]

        # Project visible tokens to decoder dim
        vis = self.proj(visible_tokens)  # (B, N_vis, decoder_dim)

        # Create mask tokens
        mask_tokens = repeat(self.mask_token, "1 1 d -> b n d", b=B, n=N_mask)

        # Combine and reorder to original positions
        all_tokens = torch.zeros(
            B, self.num_patches, vis.shape[-1],
            device=vis.device, dtype=vis.dtype,
        )
        # Scatter visible and mask tokens
        all_tokens.scatter_(
            1,
            visible_indices.unsqueeze(-1).expand(-1, -1, vis.shape[-1]),
            vis,
        )
        all_tokens.scatter_(
            1,
            mask_indices.unsqueeze(-1).expand(-1, -1, mask_tokens.shape[-1]),
            mask_tokens,
        )

        # Add positional embedding
        all_tokens = all_tokens + self.pos_embed[:, : self.num_patches, :]

        # Transformer decode
        decoded = self.transformer(all_tokens)
        decoded = self.norm(decoded)

        # Extract only masked positions
        mask_expanded = mask_indices.unsqueeze(-1).expand(-1, -1, decoded.shape[-1])
        masked_decoded = decoded.gather(1, mask_expanded)  # (B, N_mask, decoder_dim)

        # Project to patch pixel space
        return self.head(masked_decoded)


# ---------------------------------------------------------------------------
# MaskedAutoencoderPretrainer
# ---------------------------------------------------------------------------

class MaskedAutoencoderPretrainer(nn.Module):
    """MAE-style pre-training for the Earth Foundation Model.

    Randomly masks a fraction of input patches from satellite or climate
    data, encodes only the visible patches, and uses a lightweight
    decoder to reconstruct the masked patches.  The loss is MSE
    computed **only** on masked patches.

    Args:
        model: The :class:`EarthFoundationModel` to pre-train.
        mask_ratio: Fraction of patches to mask (default 0.75).
        decoder_dim: Hidden dimension of the MAE decoder.
        decoder_depth: Number of transformer layers in the decoder.
        decoder_heads: Number of attention heads in the decoder.
    """

    def __init__(
        self,
        model: EarthFoundationModel,
        mask_ratio: float = 0.75,
        decoder_dim: int = 256,
        decoder_depth: int = 2,
        decoder_heads: int = 8,
    ) -> None:
        super().__init__()
        self.model = model
        self.mask_ratio = mask_ratio

        c = model.config
        # Patch dimension = patch_size^2 * in_channels
        self.patch_dim = c.patch_size * c.patch_size * c.in_channels
        self.num_patches = (c.image_size // c.patch_size) ** 2

        self.decoder = _MAEDecoder(
            embed_dim=c.embed_dim,
            decoder_dim=decoder_dim,
            decoder_depth=decoder_depth,
            decoder_heads=decoder_heads,
            patch_dim=self.patch_dim,
            num_patches=self.num_patches,
        )

    def _patchify(self, images: torch.Tensor) -> torch.Tensor:
        """Convert images to flat patch vectors.

        Args:
            images: ``(B, C, H, W)``.

        Returns:
            Patches ``(B, num_patches, patch_dim)``.
        """
        p = self.model.config.patch_size
        patches = rearrange(
            images, "b c (h p1) (w p2) -> b (h w) (p1 p2 c)", p1=p, p2=p,
        )
        return patches

    def _random_masking(
        self, batch_size: int, device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate random mask / visible index sets.

        Args:
            batch_size: Current batch size.
            device: Target device.

        Returns:
            Tuple of (visible_indices, mask_indices), each ``(B, N_*)``.
        """
        N = self.num_patches
        N_mask = int(N * self.mask_ratio)
        N_vis = N - N_mask

        # Per-sample random permutation
        noise = torch.rand(batch_size, N, device=device)
        ids_shuffle = noise.argsort(dim=1)

        visible_indices = ids_shuffle[:, :N_vis]
        mask_indices = ids_shuffle[:, N_vis:]

        return visible_indices, mask_indices

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Run MAE pre-training step.

        Args:
            images: Satellite images ``(B, C, H, W)``.

        Returns:
            Dict with keys ``"loss"`` (scalar), ``"pred"`` (reconstructed
            masked patches), ``"target"`` (ground-truth masked patches).
        """
        B = images.shape[0]
        device = images.device

        # Patchify for target
        target_patches = self._patchify(images)  # (B, N, patch_dim)

        # Generate mask
        visible_indices, mask_indices = self._random_masking(B, device)

        # Encode the full image through the satellite encoder
        sat_encoder = self.model.get_encoder("satellite")
        all_tokens = sat_encoder(images)  # (B, N+1, embed_dim) — includes CLS

        # Remove CLS token for masking purposes
        cls_token = all_tokens[:, :1, :]
        patch_tokens = all_tokens[:, 1:, :]  # (B, N, embed_dim)

        # Select visible tokens
        vis_expanded = visible_indices.unsqueeze(-1).expand(-1, -1, patch_tokens.shape[-1])
        visible_tokens = patch_tokens.gather(1, vis_expanded)  # (B, N_vis, embed_dim)

        # Decode masked patches
        pred = self.decoder(visible_tokens, visible_indices, mask_indices)

        # Extract target patches at masked positions
        mask_expanded = mask_indices.unsqueeze(-1).expand(-1, -1, target_patches.shape[-1])
        target = target_patches.gather(1, mask_expanded)  # (B, N_mask, patch_dim)

        # MSE loss on masked patches only
        loss = F.mse_loss(pred, target)

        return {"loss": loss, "pred": pred, "target": target}


# ---------------------------------------------------------------------------
# ContrastivePretrainer
# ---------------------------------------------------------------------------

class ContrastivePretrainer(nn.Module):
    """Multi-modal contrastive pre-training (CLIP-style).

    Aligns embeddings from different modalities so that representations
    of the same location / time across modalities are pulled together
    while different locations are pushed apart.  Uses symmetric InfoNCE
    loss with learnable temperature.

    Args:
        model: The :class:`EarthFoundationModel` to pre-train.
        temperature: Initial temperature for InfoNCE.
        proj_dim: Dimension of the contrastive projection head.
        hard_negative_ratio: Fraction of hard negatives to mine.
    """

    def __init__(
        self,
        model: EarthFoundationModel,
        temperature: float = 0.07,
        proj_dim: int = 256,
        hard_negative_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.model = model
        self.hard_negative_ratio = hard_negative_ratio

        # Learnable temperature (log-parameterised for stability)
        self.log_temperature = nn.Parameter(torch.tensor(math.log(1.0 / temperature)))

        embed_dim = model.config.embed_dim

        # Per-modality projection heads
        self.proj_heads = nn.ModuleDict()
        for modality in model.config.modalities:
            self.proj_heads[modality] = nn.Sequential(
                nn.LayerNorm(embed_dim),
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, proj_dim),
            )

    @property
    def temperature(self) -> torch.Tensor:
        """Current temperature (clamped for stability)."""
        return self.log_temperature.exp().clamp(min=0.01, max=100.0)

    def _project(self, embeddings: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Pool and project each modality embedding to contrastive space.

        Args:
            embeddings: Per-modality embeddings ``{name: (B, S, D)}``.

        Returns:
            L2-normalised projections ``{name: (B, proj_dim)}``.
        """
        projected: dict[str, torch.Tensor] = {}
        for name, emb in embeddings.items():
            pooled = emb.mean(dim=1)  # (B, D)
            proj = self.proj_heads[name](pooled)  # (B, proj_dim)
            projected[name] = F.normalize(proj, p=2, dim=-1)
        return projected

    def _info_nce_loss(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Symmetric InfoNCE loss between two sets of embeddings.

        Args:
            z_a: Normalised embeddings ``(B, D)``.
            z_b: Normalised embeddings ``(B, D)``.

        Returns:
            Scalar loss.
        """
        B = z_a.shape[0]
        logits = torch.matmul(z_a, z_b.T) / self.temperature  # (B, B)

        # Hard negative mining: upweight hardest negatives
        if self.hard_negative_ratio > 0 and B > 1:
            with torch.no_grad():
                # For each anchor, find top-k hardest negatives (highest sim)
                k = max(1, int(B * self.hard_negative_ratio))
                # Mask out positives (diagonal)
                neg_mask = ~torch.eye(B, dtype=torch.bool, device=logits.device)
                neg_logits = logits.masked_fill(~neg_mask, float("-inf"))
                _, hard_idx = neg_logits.topk(k, dim=1)  # (B, k)

                # Create weight matrix: hard negatives get extra weight
                weights = torch.ones_like(logits)
                weights.scatter_(1, hard_idx, 2.0)
                weights.fill_diagonal_(1.0)

            logits = logits * weights

        labels = torch.arange(B, device=logits.device)
        loss_a2b = F.cross_entropy(logits, labels)
        loss_b2a = F.cross_entropy(logits.T, labels)
        return (loss_a2b + loss_b2a) / 2.0

    def forward(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Run contrastive pre-training step.

        Args:
            inputs: Raw modality inputs (passed to the model's encoders).
                Must contain at least two modalities.

        Returns:
            Dict with ``"loss"`` (scalar) and ``"losses"`` (per-pair losses).
        """
        # Encode each modality
        embeddings = self.model.encode(inputs)
        available = list(embeddings.keys())

        if len(available) < 2:
            msg = f"Contrastive learning needs ≥2 modalities, got {available}"
            raise ValueError(msg)

        # Project to contrastive space
        projected = self._project(embeddings)

        # Compute InfoNCE for all pairs
        total_loss = torch.tensor(0.0, device=next(iter(projected.values())).device)
        pair_losses: dict[str, torch.Tensor] = {}
        num_pairs = 0

        for i, name_a in enumerate(available):
            for name_b in available[i + 1 :]:
                pair_key = f"{name_a}-{name_b}"
                pair_loss = self._info_nce_loss(projected[name_a], projected[name_b])
                pair_losses[pair_key] = pair_loss
                total_loss = total_loss + pair_loss
                num_pairs += 1

        if num_pairs > 0:
            total_loss = total_loss / num_pairs

        return {"loss": total_loss, "losses": pair_losses}


# ---------------------------------------------------------------------------
# PretrainPipeline
# ---------------------------------------------------------------------------

@dataclass
class _TrainingState:
    """Mutable training state for the pipeline."""

    step: int = 0
    epoch: int = 0
    best_loss: float = float("inf")
    loss_history: list[float] = field(default_factory=list)
    lr_history: list[float] = field(default_factory=list)


class PretrainPipeline:
    """Orchestrates Earth Foundation Model pre-training.

    Sets up the optimiser (AdamW with cosine annealing + warmup),
    runs the training loop with gradient accumulation and mixed
    precision, and handles checkpoint saving / loading.

    Usage::

        pipeline = PretrainPipeline(model, config)
        pipeline.run(dataloader)

    Args:
        model: The :class:`EarthFoundationModel` (or wrapped pretrainer).
        config: :class:`PretrainingConfig` with all training hyper-parameters.
        device: Target device (default ``"cuda"`` if available).
    """

    def __init__(
        self,
        model: EarthFoundationModel,
        config: PretrainingConfig,
        device: str | torch.device | None = None,
    ) -> None:
        self.config = config
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        # Build the pretrainer wrapper
        if config.strategy == "mae":
            self.pretrainer: nn.Module = MaskedAutoencoderPretrainer(
                model,
                mask_ratio=config.mask_ratio,
            )
        elif config.strategy == "contrastive":
            self.pretrainer = ContrastivePretrainer(
                model,
                temperature=config.temperature,
                hard_negative_ratio=config.hard_negative_ratio,
            )
        elif config.strategy == "multitask":
            # Multitask = alternate MAE and contrastive
            self.mae = MaskedAutoencoderPretrainer(model, mask_ratio=config.mask_ratio)
            self.contrastive = ContrastivePretrainer(
                model,
                temperature=config.temperature,
                hard_negative_ratio=config.hard_negative_ratio,
            )
            self.pretrainer = model  # placeholder — forward handled manually
        else:
            msg = f"Unknown strategy: {config.strategy}"
            raise ValueError(msg)

        self.model = model
        self.model.to(self.device)
        if hasattr(self, "mae"):
            self.mae.to(self.device)
            self.contrastive.to(self.device)
        else:
            self.pretrainer.to(self.device)

        # Optimiser
        self.optimizer = torch.optim.AdamW(
            self._get_param_groups(),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay,
        )

        # LR scheduler: linear warmup + cosine decay
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=self._lr_lambda,
        )

        # Mixed precision scaler
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.mixed_precision and self.device.type == "cuda")

        # Training state
        self.state = _TrainingState()

        # Ensure checkpoint directory exists
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "PretrainPipeline ready: strategy=%s, device=%s, mixed_precision=%s, "
            "lr=%.2e, warmup=%d, max_steps=%d",
            config.strategy,
            self.device,
            config.mixed_precision,
            config.learning_rate,
            config.warmup_steps,
            config.max_steps,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_param_groups(self) -> list[dict[str, Any]]:
        """Separate parameters into decay / no-decay groups.

        Bias and LayerNorm parameters are excluded from weight decay
        following best practice from ViT / MAE training.
        """
        decay_params: list[torch.nn.Parameter] = []
        no_decay_params: list[torch.nn.Parameter] = []

        all_modules = (
            list(self.model.named_parameters())
            + (list(self.pretrainer.named_parameters())
               if self.pretrainer is not self.model else [])
        )
        # Deduplicate by data_ptr
        seen: set[int] = set()
        for name, param in all_modules:
            if param.data_ptr() in seen:
                continue
            seen.add(param.data_ptr())
            if not param.requires_grad:
                continue
            if param.dim() <= 1 or "bias" in name or "norm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        return [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def _lr_lambda(self, step: int) -> float:
        """Linear warmup + cosine decay schedule."""
        cfg = self.config
        if step < cfg.warmup_steps:
            return step / max(cfg.warmup_steps, 1)
        progress = (step - cfg.warmup_steps) / max(cfg.max_steps - cfg.warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, tag: str = "latest") -> Path:
        """Save model, optimiser, scheduler, and training state.

        Args:
            tag: Filename tag (e.g. ``"latest"``, ``"step-10000"``).

        Returns:
            Path to the saved checkpoint file.
        """
        path = self.checkpoint_dir / f"checkpoint-{tag}.pt"
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "step": self.state.step,
            "epoch": self.state.epoch,
            "best_loss": self.state.best_loss,
            "config": self.config.model_dump(),
        }
        # Include pretrainer-specific state (decoder, proj heads)
        if self.pretrainer is not self.model:
            checkpoint["pretrainer_state_dict"] = self.pretrainer.state_dict()
        if hasattr(self, "mae"):
            checkpoint["mae_state_dict"] = self.mae.state_dict()
            checkpoint["contrastive_state_dict"] = self.contrastive.state_dict()

        torch.save(checkpoint, path)
        logger.info("Checkpoint saved to %s (step %d)", path, self.state.step)
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore training state from a checkpoint.

        Args:
            path: Path to the checkpoint file.
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.state.step = checkpoint["step"]
        self.state.epoch = checkpoint["epoch"]
        self.state.best_loss = checkpoint["best_loss"]

        if "pretrainer_state_dict" in checkpoint and self.pretrainer is not self.model:
            self.pretrainer.load_state_dict(checkpoint["pretrainer_state_dict"])
        if "mae_state_dict" in checkpoint and hasattr(self, "mae"):
            self.mae.load_state_dict(checkpoint["mae_state_dict"])
            self.contrastive.load_state_dict(checkpoint["contrastive_state_dict"])

        logger.info("Checkpoint loaded from %s (resuming from step %d)", path, self.state.step)

    # ------------------------------------------------------------------
    # Training Loop
    # ------------------------------------------------------------------

    def _train_step_mae(self, batch: dict[str, Any]) -> torch.Tensor:
        """Single MAE training step."""
        images = batch["satellite"].to(self.device)
        with torch.amp.autocast("cuda", enabled=self.config.mixed_precision and self.device.type == "cuda"):
            output = self.mae(images) if hasattr(self, "mae") else self.pretrainer(images)
        return output["loss"]

    def _train_step_contrastive(self, batch: dict[str, Any]) -> torch.Tensor:
        """Single contrastive training step."""
        inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        with torch.amp.autocast("cuda", enabled=self.config.mixed_precision and self.device.type == "cuda"):
            module = self.contrastive if hasattr(self, "contrastive") else self.pretrainer
            output = module(inputs)
        return output["loss"]

    def _train_step(self, batch: dict[str, Any]) -> torch.Tensor:
        """Dispatch to the appropriate training step based on strategy."""
        strategy = self.config.strategy
        if strategy == "mae":
            return self._train_step_mae(batch)
        elif strategy == "contrastive":
            return self._train_step_contrastive(batch)
        elif strategy == "multitask":
            # Alternate between MAE and contrastive
            if self.state.step % 2 == 0 and "satellite" in batch:
                return self._train_step_mae(batch)
            else:
                return self._train_step_contrastive(batch)
        msg = f"Unknown strategy: {strategy}"
        raise ValueError(msg)

    def run(
        self,
        dataloader: DataLoader[Any],
        val_dataloader: DataLoader[Any] | None = None,
    ) -> dict[str, list[float]]:
        """Execute the pre-training loop.

        Args:
            dataloader: Training data loader yielding dicts of tensors
                keyed by modality name.
            val_dataloader: Optional validation data loader.

        Returns:
            Dict with ``"loss"`` and ``"lr"`` history lists.
        """
        cfg = self.config
        self.model.train()
        if self.pretrainer is not self.model:
            self.pretrainer.train()
        if hasattr(self, "mae"):
            self.mae.train()
            self.contrastive.train()

        self.optimizer.zero_grad()
        running_loss = 0.0
        step_start = time.monotonic()

        logger.info("Starting pre-training (strategy=%s, max_steps=%d)", cfg.strategy, cfg.max_steps)

        while self.state.step < cfg.max_steps:
            self.state.epoch += 1
            for batch in dataloader:
                if self.state.step >= cfg.max_steps:
                    break

                loss = self._train_step(batch)
                loss = loss / cfg.accumulation_steps

                self.scaler.scale(loss).backward()

                if (self.state.step + 1) % cfg.accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    # Collect all params for clipping
                    all_params = list(self.model.parameters())
                    if self.pretrainer is not self.model:
                        all_params += list(self.pretrainer.parameters())
                    if hasattr(self, "mae"):
                        all_params += list(self.mae.parameters())
                        all_params += list(self.contrastive.parameters())
                    nn.utils.clip_grad_norm_(all_params, cfg.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.scheduler.step()

                self.state.step += 1
                step_loss = loss.item() * cfg.accumulation_steps
                running_loss += step_loss
                self.state.loss_history.append(step_loss)
                self.state.lr_history.append(self.scheduler.get_last_lr()[0])

                # Logging
                if self.state.step % cfg.log_interval == 0:
                    elapsed = time.monotonic() - step_start
                    avg_loss = running_loss / cfg.log_interval
                    lr = self.scheduler.get_last_lr()[0]
                    logger.info(
                        "Step %d/%d | loss=%.4f | lr=%.2e | %.1f steps/s",
                        self.state.step,
                        cfg.max_steps,
                        avg_loss,
                        lr,
                        cfg.log_interval / elapsed,
                    )
                    running_loss = 0.0
                    step_start = time.monotonic()

                # Checkpointing
                if self.state.step % cfg.checkpoint_interval == 0:
                    self.save_checkpoint(tag=f"step-{self.state.step}")
                    self.save_checkpoint(tag="latest")

                    # Track best loss
                    recent_loss = (
                        sum(self.state.loss_history[-cfg.log_interval :])
                        / min(len(self.state.loss_history), cfg.log_interval)
                    )
                    if recent_loss < self.state.best_loss:
                        self.state.best_loss = recent_loss
                        self.save_checkpoint(tag="best")

        # Final checkpoint
        self.save_checkpoint(tag="final")
        logger.info(
            "Pre-training complete: %d steps, best_loss=%.4f",
            self.state.step,
            self.state.best_loss,
        )

        return {
            "loss": self.state.loss_history,
            "lr": self.state.lr_history,
        }
