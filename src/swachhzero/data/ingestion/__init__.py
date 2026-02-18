"""Multi-modal data ingestion from external sources.

Supports satellite imagery, IoT sensors, ocean data,
atmospheric data, acoustic monitoring, and socioeconomic datasets.
"""

from __future__ import annotations

from swachhzero.data.ingestion.acoustic import AcousticIngestor
from swachhzero.data.ingestion.atmosphere import AtmosphereIngestor
from swachhzero.data.ingestion.ocean import OceanDataIngestor
from swachhzero.data.ingestion.satellite import SatelliteIngestor
from swachhzero.data.ingestion.sensors import SensorIngestor
from swachhzero.data.ingestion.socioeconomic import SocioeconomicIngestor

__all__ = [
    "AcousticIngestor",
    "AtmosphereIngestor",
    "OceanDataIngestor",
    "SatelliteIngestor",
    "SensorIngestor",
    "SocioeconomicIngestor",
]
