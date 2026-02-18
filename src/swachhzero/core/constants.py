"""Global constants for SwachhZero."""

from __future__ import annotations

# --- System ---
APP_NAME = "SwachhZero"
APP_VERSION = "0.1.0"
API_V1_PREFIX = "/api/v1"
GRAPHQL_PATH = "/graphql"

# --- Geospatial ---
EPSG_WGS84 = 4326
EPSG_WEB_MERCATOR = 3857
DEFAULT_TILE_SIZE = 256
MAX_ZOOM_LEVEL = 18

# --- Satellite Imagery ---
SENTINEL2_BANDS = [
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B11", "B12",
]
SENTINEL2_RESOLUTION_M = 10
LANDSAT8_BANDS = [
    "B1", "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B9", "B10", "B11",
]
MODIS_RESOLUTION_M = 250

# --- Data Pipeline ---
KAFKA_TOPICS: dict[str, str] = {
    "satellite_raw": "swachhzero.satellite.raw",
    "sensor_raw": "swachhzero.sensor.raw",
    "ocean_raw": "swachhzero.ocean.raw",
    "atmosphere_raw": "swachhzero.atmosphere.raw",
    "acoustic_raw": "swachhzero.acoustic.raw",
    "predictions": "swachhzero.predictions",
    "alerts": "swachhzero.alerts",
}

# --- ML Models ---
FOUNDATION_MODEL_NAME = "swachhzero-earth-v1"
DEFAULT_IMAGE_SIZE = (224, 224)
MAX_SEQUENCE_LENGTH = 512
SUPPORTED_ACCELERATORS = ("cpu", "cuda", "tpu")

# --- Federated Learning ---
FL_MIN_CLIENTS = 3
FL_DEFAULT_ROUNDS = 100
FL_DEFAULT_EPSILON = 1.0
