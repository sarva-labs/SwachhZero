"""Tests for Earth Foundation Model components on CPU with tiny configs.

Validates PatchEmbedding, SatelliteEncoder, TimeSeriesEncoder,
PerceiverFusion, EarthFoundationModel, and EarthModelConfig.
Uses small configs: embed_dim=32, depth=1, num_heads=2, image_size=32, patch_size=8.
"""

from __future__ import annotations

import pytest
import torch

from swachhzero.models.foundation.earth_model import (
    ClassificationHead,
    EarthFoundationModel,
    EarthModelConfig,
    EmbeddingHead,
    RegressionHead,
)
from swachhzero.models.foundation.encoders import (
    PatchEmbedding,
    SatelliteEncoder,
    TimeSeriesEncoder,
)
from swachhzero.models.foundation.fusion import PerceiverFusion


# ---------------------------------------------------------------------------
# Tiny test config
# ---------------------------------------------------------------------------

def _tiny_config(**overrides) -> EarthModelConfig:
    defaults = dict(
        embed_dim=32,
        num_heads=2,
        depth=1,
        mlp_ratio=2.0,
        dropout=0.0,
        num_latents=8,
        modalities=["satellite"],
        patch_size=8,
        image_size=32,
        in_channels=3,
        climate_variables=2,
        climate_time_steps=4,
        climate_grid_h=8,
        climate_grid_w=8,
        ts_input_dim=4,
        max_seq_len=16,
        freq_bins=32,
        time_frames=32,
        num_continuous=4,
        categorical_sizes=[],
        num_classes=3,
        regression_targets=1,
        modality_drop_rate=0.0,
        encoder_depth=1,
    )
    defaults.update(overrides)
    return EarthModelConfig(**defaults)


# ---------------------------------------------------------------------------
# PatchEmbedding
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPatchEmbedding:
    def test_output_shape(self) -> None:
        """PatchEmbedding produces (B, num_patches+1, embed_dim)."""
        pe = PatchEmbedding(
            in_channels=3, embed_dim=32, patch_size=8, image_size=32
        )
        x = torch.randn(2, 3, 32, 32)
        out = pe(x)
        num_patches = (32 // 8) ** 2
        assert out.shape == (2, num_patches + 1, 32)

    def test_cls_token_present(self) -> None:
        """First token in output should be the CLS token."""
        pe = PatchEmbedding(
            in_channels=3, embed_dim=32, patch_size=8, image_size=32
        )
        x = torch.randn(1, 3, 32, 32)
        out = pe(x)
        # CLS is first token
        assert out.shape[1] > 1


# ---------------------------------------------------------------------------
# SatelliteEncoder
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSatelliteEncoder:
    def test_forward_pass_shape(self) -> None:
        """SatelliteEncoder produces (B, seq_len, embed_dim) for single frame."""
        enc = SatelliteEncoder(
            in_channels=3, embed_dim=32, patch_size=8, image_size=32,
            num_heads=2, depth=1, dropout=0.0,
        )
        x = torch.randn(2, 3, 32, 32)
        out = enc(x)
        num_patches = (32 // 8) ** 2
        assert out.shape == (2, num_patches + 1, 32)

    def test_multi_temporal_shape(self) -> None:
        """SatelliteEncoder handles (B, T, C, H, W) multi-temporal input."""
        enc = SatelliteEncoder(
            in_channels=3, embed_dim=32, patch_size=8, image_size=32,
            num_heads=2, depth=1, dropout=0.0,
        )
        B, T = 2, 3
        x = torch.randn(B, T, 3, 32, 32)
        out = enc(x)
        num_patches = (32 // 8) ** 2
        expected_seq = T * (num_patches + 1)
        assert out.shape == (B, expected_seq, 32)


# ---------------------------------------------------------------------------
# TimeSeriesEncoder
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTimeSeriesEncoder:
    def test_forward_pass_shape(self) -> None:
        enc = TimeSeriesEncoder(
            input_dim=4, embed_dim=32, num_heads=2, depth=1,
            max_seq_len=16, dropout=0.0,
        )
        x = torch.randn(2, 10, 4)  # (B, T, D)
        out = enc(x)
        assert out.shape == (2, 10, 32)

    def test_with_padding_mask(self) -> None:
        """TimeSeriesEncoder accepts padding mask without error."""
        enc = TimeSeriesEncoder(
            input_dim=4, embed_dim=32, num_heads=2, depth=1,
            max_seq_len=16, dropout=0.0,
        )
        x = torch.randn(2, 10, 4)
        mask = torch.zeros(2, 10, dtype=torch.bool)
        mask[0, 8:] = True  # last 2 timesteps padded for sample 0
        out = enc(x, mask=mask)
        assert out.shape == (2, 10, 32)


# ---------------------------------------------------------------------------
# PerceiverFusion
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPerceiverFusion:
    def test_single_modality(self) -> None:
        fusion = PerceiverFusion(
            embed_dim=32, latent_dim=32, num_latents=8,
            num_heads=2, depth=1, mlp_ratio=2.0, dropout=0.0,
        )
        embeddings = {"satellite": torch.randn(2, 10, 32)}
        out = fusion(embeddings)
        assert out.shape == (2, 8, 32)

    def test_multiple_modalities(self) -> None:
        fusion = PerceiverFusion(
            embed_dim=32, latent_dim=32, num_latents=8,
            num_heads=2, depth=1, mlp_ratio=2.0, dropout=0.0,
        )
        embeddings = {
            "satellite": torch.randn(2, 10, 32),
            "timeseries": torch.randn(2, 5, 32),
        }
        out = fusion(embeddings)
        assert out.shape == (2, 8, 32)


# ---------------------------------------------------------------------------
# EarthFoundationModel
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEarthFoundationModel:
    def test_forward_embed_task(self) -> None:
        """Model forward with satellite input and embed task."""
        config = _tiny_config()
        model = EarthFoundationModel(config)
        model.eval()
        inputs = {"satellite": torch.randn(2, 3, 32, 32)}
        with torch.no_grad():
            out = model(inputs, task="embed")
        assert out.shape[0] == 2
        assert out.dim() == 2  # (B, proj_dim)

    def test_forward_classify_task(self) -> None:
        config = _tiny_config(num_classes=5)
        model = EarthFoundationModel(config)
        model.eval()
        inputs = {"satellite": torch.randn(1, 3, 32, 32)}
        with torch.no_grad():
            out = model(inputs, task="classify")
        assert out.shape == (1, 5)

    def test_forward_regress_task(self) -> None:
        config = _tiny_config(regression_targets=2)
        model = EarthFoundationModel(config)
        model.eval()
        inputs = {"satellite": torch.randn(1, 3, 32, 32)}
        with torch.no_grad():
            out = model(inputs, task="regress")
        assert out.shape == (1, 2)

    def test_no_input_raises(self) -> None:
        config = _tiny_config()
        model = EarthFoundationModel(config)
        with pytest.raises(ValueError, match="No modality"):
            model({})


# ---------------------------------------------------------------------------
# EarthModelConfig
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestEarthModelConfig:
    def test_default_config_valid(self) -> None:
        config = EarthModelConfig()
        assert config.embed_dim == 768
        assert config.depth == 12

    def test_tiny_config_valid(self) -> None:
        config = _tiny_config()
        assert config.embed_dim == 32
        assert config.depth == 1

    def test_serialization_roundtrip(self) -> None:
        config = _tiny_config()
        data = config.model_dump()
        restored = EarthModelConfig(**data)
        assert restored.embed_dim == config.embed_dim
        assert restored.modalities == config.modalities
