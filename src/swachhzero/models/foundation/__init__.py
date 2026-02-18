"""Earth Foundation Model — multi-modal transformer.

Provides a large-scale pre-trained model for environmental
understanding across satellite, sensor, climate, acoustic, and
tabular modalities.
"""

from __future__ import annotations

from swachhzero.models.foundation.earth_model import (
    ClassificationHead,
    EarthFoundationModel,
    EarthModelConfig,
    EmbeddingHead,
    RegressionHead,
    SegmentationHead,
)
from swachhzero.models.foundation.encoders import (
    ClimateEncoder,
    PatchEmbedding,
    SatelliteEncoder,
    SpectrogramEncoder,
    TabularEncoder,
    TimeSeriesEncoder,
)
from swachhzero.models.foundation.fusion import (
    CrossModalAttention,
    GatedFusion,
    ModalityDropout,
    PerceiverFusion,
)
from swachhzero.models.foundation.pretrain import (
    ContrastivePretrainer,
    MaskedAutoencoderPretrainer,
    PretrainPipeline,
    PretrainingConfig,
)

__all__ = [
    # Model
    "EarthFoundationModel",
    "EarthModelConfig",
    # Encoders
    "PatchEmbedding",
    "SatelliteEncoder",
    "ClimateEncoder",
    "TimeSeriesEncoder",
    "SpectrogramEncoder",
    "TabularEncoder",
    # Fusion
    "CrossModalAttention",
    "GatedFusion",
    "PerceiverFusion",
    "ModalityDropout",
    # Task Heads
    "ClassificationHead",
    "RegressionHead",
    "SegmentationHead",
    "EmbeddingHead",
    # Pre-training
    "MaskedAutoencoderPretrainer",
    "ContrastivePretrainer",
    "PretrainingConfig",
    "PretrainPipeline",
]
