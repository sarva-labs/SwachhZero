"""Satellite imagery ingestion pipeline.

Supports ingestion from Sentinel-2, Landsat-8/9, and MODIS via
STAC-compliant catalogs (Microsoft Planetary Computer, Element 84 Earth Search).

Uses the SpatioTemporal Asset Catalog (STAC) specification to discover,
search, and download satellite imagery scenes and individual bands.
"""

from __future__ import annotations

import hashlib
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import httpx
from pydantic import BaseModel, Field

from swachhzero.core.constants import (
    LANDSAT8_BANDS,
    MODIS_RESOLUTION_M,
    SENTINEL2_BANDS,
    SENTINEL2_RESOLUTION_M,
)
from swachhzero.core.exceptions import DataIngestionError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import (
    BoundingBox,
    DataModality,
    DataRecord,
    DataTier,
    GeoPoint,
    SpatioTemporalExtent,
)

__all__ = [
    "SatelliteIngestor",
    "SatelliteSearchParams",
    "SatelliteScene",
    "STACCatalog",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Constants & enumerations
# ---------------------------------------------------------------------------

class STACCatalog(str, Enum):
    """Well-known STAC catalog endpoints."""

    PLANETARY_COMPUTER = "https://planetarycomputer.microsoft.com/api/stac/v1"
    EARTH_SEARCH = "https://earth-search.aws.element84.com/v1"


_COLLECTION_DEFAULTS: dict[str, dict[str, Any]] = {
    "sentinel-2-l2a": {
        "bands": SENTINEL2_BANDS,
        "resolution_m": SENTINEL2_RESOLUTION_M,
        "cloud_cover_property": "eo:cloud_cover",
    },
    "landsat-c2-l2": {
        "bands": LANDSAT8_BANDS,
        "resolution_m": 30,
        "cloud_cover_property": "eo:cloud_cover",
    },
    "modis-09GQ-061": {
        "bands": ["sur_refl_b01", "sur_refl_b02"],
        "resolution_m": MODIS_RESOLUTION_M,
        "cloud_cover_property": "eo:cloud_cover",
    },
}

_DEFAULT_TIMEOUT = httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0)
_MAX_ITEMS_PER_PAGE = 100


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class SatelliteSearchParams(BaseModel):
    """Parameters for a STAC catalog search."""

    bbox: BoundingBox = Field(description="Geographic bounding box (WGS-84)")
    start_date: datetime = Field(description="Start of temporal search window")
    end_date: datetime = Field(description="End of temporal search window")
    collection: str = Field(
        default="sentinel-2-l2a",
        description="STAC collection identifier (e.g. sentinel-2-l2a, landsat-c2-l2)",
    )
    max_cloud_cover: float = Field(
        default=20.0,
        ge=0.0,
        le=100.0,
        description="Maximum acceptable cloud cover percentage (0–100)",
    )
    bands: list[str] | None = Field(
        default=None,
        description="Specific bands to download; None means all default bands",
    )
    max_items: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum number of scenes to return",
    )
    output_dir: str = Field(
        default="data/satellite",
        description="Local directory for downloaded assets",
    )


class SatelliteScene(BaseModel):
    """Metadata for a single satellite scene returned by a STAC search."""

    scene_id: str = Field(description="Unique STAC item identifier")
    collection: str = Field(description="STAC collection the scene belongs to")
    datetime: datetime = Field(description="Scene acquisition datetime")
    bbox: list[float] = Field(description="Scene bounding box [W, S, E, N]")
    cloud_cover: float | None = Field(
        default=None,
        description="Cloud cover percentage (0–100)",
    )
    thumbnail_url: str | None = Field(
        default=None,
        description="URL of the scene thumbnail",
    )
    asset_urls: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of band/asset key → download URL",
    )
    properties: dict[str, Any] = Field(
        default_factory=dict,
        description="Full STAC item properties",
    )


# ---------------------------------------------------------------------------
# Ingestor
# ---------------------------------------------------------------------------

class SatelliteIngestor:
    """Ingests satellite imagery from STAC-compliant catalogs.

    Supports Sentinel-2 L2A, Landsat-8/9 Collection 2, and MODIS
    products with configurable band selection, cloud-cover filtering,
    and automatic asset downloading.

    Example::

        ingestor = SatelliteIngestor(catalog_url=STACCatalog.PLANETARY_COMPUTER)
        records = await ingestor.ingest(SatelliteSearchParams(
            bbox=BoundingBox(min_lon=72.8, min_lat=18.9, max_lon=72.9, max_lat=19.1),
            start_date=datetime(2024, 1, 1),
            end_date=datetime(2024, 1, 31),
        ))
        await ingestor.close()
    """

    def __init__(
        self,
        catalog_url: str = STACCatalog.PLANETARY_COMPUTER.value,
        *,
        timeout: httpx.Timeout | None = None,
        source_id: UUID | None = None,
    ) -> None:
        """Initialise the satellite ingestor.

        Args:
            catalog_url: Base URL for the STAC catalog API.
            timeout: Custom ``httpx.Timeout``; defaults to generous read timeout.
            source_id: Optional UUID to stamp on all produced ``DataRecord`` objects.
        """
        self.catalog_url = catalog_url.rstrip("/")
        self.source_id = source_id or uuid4()
        self._client = httpx.AsyncClient(
            base_url=self.catalog_url,
            timeout=timeout or _DEFAULT_TIMEOUT,
            headers={"Accept": "application/geo+json"},
            follow_redirects=True,
        )
        logger.info(
            "satellite_ingestor_initialized",
            catalog_url=self.catalog_url,
            source_id=str(self.source_id),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def search(self, params: SatelliteSearchParams) -> list[SatelliteScene]:
        """Search the STAC catalog for scenes matching *params*.

        Performs a ``POST /search`` request against the configured STAC API
        and paginates through results up to ``params.max_items``.

        Args:
            params: Search parameters including bbox, date range, collection.

        Returns:
            List of :class:`SatelliteScene` objects.

        Raises:
            DataIngestionError: On HTTP or parsing failures.
        """
        logger.info(
            "satellite_search_start",
            collection=params.collection,
            bbox=params.bbox.as_tuple,
            start_date=params.start_date.isoformat(),
            end_date=params.end_date.isoformat(),
            max_cloud_cover=params.max_cloud_cover,
        )

        cloud_property = _COLLECTION_DEFAULTS.get(
            params.collection, {}
        ).get("cloud_cover_property", "eo:cloud_cover")

        body: dict[str, Any] = {
            "collections": [params.collection],
            "bbox": list(params.bbox.as_tuple),
            "datetime": f"{params.start_date.isoformat()}Z/{params.end_date.isoformat()}Z",
            "limit": min(params.max_items, _MAX_ITEMS_PER_PAGE),
            "query": {
                cloud_property: {"lte": params.max_cloud_cover},
            },
        }

        scenes: list[SatelliteScene] = []
        next_url: str | None = "/search"

        try:
            while next_url and len(scenes) < params.max_items:
                if next_url.startswith("http"):
                    # Absolute URL from pagination link
                    resp = await self._client.post(next_url, json=body)
                else:
                    resp = await self._client.post(next_url, json=body)

                resp.raise_for_status()
                data = resp.json()

                for feature in data.get("features", []):
                    scene = self._parse_scene(feature, params.collection)
                    scenes.append(scene)
                    if len(scenes) >= params.max_items:
                        break

                # STAC pagination via links
                next_url = None
                for link in data.get("links", []):
                    if link.get("rel") == "next":
                        next_url = link.get("href")
                        # Some catalogs embed body into the link
                        if "body" in link:
                            body = link["body"]
                        break

        except httpx.HTTPStatusError as exc:
            logger.error(
                "satellite_search_http_error",
                status_code=exc.response.status_code,
                url=str(exc.request.url),
            )
            raise DataIngestionError(
                f"STAC search failed with HTTP {exc.response.status_code}",
                details={"url": str(exc.request.url), "status": exc.response.status_code},
            ) from exc
        except httpx.RequestError as exc:
            logger.error("satellite_search_request_error", error=str(exc))
            raise DataIngestionError(
                f"STAC search request error: {exc}",
                details={"url": str(exc.request.url)},
            ) from exc

        logger.info("satellite_search_complete", scenes_found=len(scenes))
        return scenes

    async def ingest(self, params: SatelliteSearchParams) -> list[DataRecord]:
        """Search for and download satellite scenes, producing DataRecords.

        This is the high-level entry point that combines :meth:`search` and
        :meth:`_ingest_scene` into a single pipeline.

        Args:
            params: Full search + download parameters.

        Returns:
            List of :class:`DataRecord` objects (one per scene).

        Raises:
            DataIngestionError: On any failure during search or download.
        """
        scenes = await self.search(params)
        if not scenes:
            logger.warning("satellite_ingest_no_scenes", collection=params.collection)
            return []

        bands = params.bands or _COLLECTION_DEFAULTS.get(
            params.collection, {}
        ).get("bands", [])

        records: list[DataRecord] = []
        for scene in scenes:
            try:
                record = await self._ingest_scene(scene, bands, params.output_dir)
                records.append(record)
            except DataIngestionError:
                logger.warning(
                    "satellite_scene_ingest_failed",
                    scene_id=scene.scene_id,
                    exc_info=True,
                )
                continue

        logger.info(
            "satellite_ingest_complete",
            total_scenes=len(scenes),
            ingested=len(records),
        )
        return records

    async def _ingest_scene(
        self,
        scene: SatelliteScene,
        bands: list[str],
        output_dir: str,
    ) -> DataRecord:
        """Download band assets for a single scene and create a DataRecord.

        Args:
            scene: The scene whose assets should be downloaded.
            bands: Band keys to download from the scene's asset URLs.
            output_dir: Local directory to write files to.

        Returns:
            A :class:`DataRecord` pointing at the downloaded files.

        Raises:
            DataIngestionError: If any band download fails.
        """
        logger.info(
            "satellite_scene_download_start",
            scene_id=scene.scene_id,
            bands=bands,
        )

        scene_dir = Path(output_dir) / scene.collection / scene.scene_id
        scene_dir.mkdir(parents=True, exist_ok=True)

        downloaded_paths: dict[str, str] = {}
        total_bytes = 0

        for band in bands:
            url = scene.asset_urls.get(band)
            if url is None:
                logger.debug(
                    "satellite_band_not_available",
                    scene_id=scene.scene_id,
                    band=band,
                )
                continue

            dest = scene_dir / f"{band}.tif"
            try:
                size = await self._download_asset(url, dest)
                downloaded_paths[band] = str(dest)
                total_bytes += size
            except DataIngestionError:
                logger.warning(
                    "satellite_band_download_failed",
                    scene_id=scene.scene_id,
                    band=band,
                    exc_info=True,
                )

        if not downloaded_paths:
            raise DataIngestionError(
                f"No bands downloaded for scene {scene.scene_id}",
                details={"scene_id": scene.scene_id},
            )

        checksum = hashlib.sha256(
            "|".join(sorted(downloaded_paths.values())).encode()
        ).hexdigest()

        resolution = _COLLECTION_DEFAULTS.get(
            scene.collection, {}
        ).get("resolution_m")

        record = DataRecord(
            source_id=self.source_id,
            modality=DataModality.SATELLITE,
            tier=DataTier.BRONZE,
            extent=SpatioTemporalExtent(
                bbox=BoundingBox(
                    min_lon=scene.bbox[0],
                    min_lat=scene.bbox[1],
                    max_lon=scene.bbox[2],
                    max_lat=scene.bbox[3],
                ),
                start_time=scene.datetime,
                end_time=scene.datetime,
                spatial_resolution=resolution,
            ),
            storage_path=str(scene_dir),
            size_bytes=total_bytes,
            checksum=checksum,
            metadata={
                "scene_id": scene.scene_id,
                "collection": scene.collection,
                "cloud_cover": scene.cloud_cover,
                "bands_downloaded": list(downloaded_paths.keys()),
                "band_paths": downloaded_paths,
            },
        )

        logger.info(
            "satellite_scene_download_complete",
            scene_id=scene.scene_id,
            record_id=str(record.id),
            total_bytes=total_bytes,
        )
        return record

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _download_asset(self, url: str, dest: Path) -> int:
        """Stream-download a remote asset to a local file.

        Args:
            url: Remote URL of the asset.
            dest: Destination file path.

        Returns:
            Number of bytes written.

        Raises:
            DataIngestionError: On HTTP or I/O error.
        """
        try:
            async with self._client.stream("GET", url) as resp:
                resp.raise_for_status()
                total = 0
                with dest.open("wb") as fh:
                    async for chunk in resp.aiter_bytes(chunk_size=65_536):
                        fh.write(chunk)
                        total += len(chunk)
                return total
        except httpx.HTTPStatusError as exc:
            raise DataIngestionError(
                f"Asset download failed (HTTP {exc.response.status_code})",
                details={"url": url, "status": exc.response.status_code},
            ) from exc
        except (httpx.RequestError, OSError) as exc:
            raise DataIngestionError(
                f"Asset download error: {exc}",
                details={"url": url},
            ) from exc

    @staticmethod
    def _parse_scene(feature: dict[str, Any], collection: str) -> SatelliteScene:
        """Parse a GeoJSON Feature into a :class:`SatelliteScene`.

        Args:
            feature: A STAC Item represented as a GeoJSON Feature dict.
            collection: The collection this feature belongs to.

        Returns:
            A validated :class:`SatelliteScene`.
        """
        props = feature.get("properties", {})
        assets = feature.get("assets", {})

        asset_urls: dict[str, str] = {}
        for key, asset_info in assets.items():
            href = asset_info.get("href")
            if href:
                asset_urls[key] = href

        dt_str = props.get("datetime") or feature.get("properties", {}).get("datetime")
        try:
            dt = datetime.fromisoformat(dt_str.replace("Z", "+00:00")) if dt_str else datetime.utcnow()
        except (ValueError, AttributeError):
            dt = datetime.utcnow()

        cloud_property = _COLLECTION_DEFAULTS.get(
            collection, {}
        ).get("cloud_cover_property", "eo:cloud_cover")

        thumbnail_url: str | None = None
        if "thumbnail" in assets:
            thumbnail_url = assets["thumbnail"].get("href")

        return SatelliteScene(
            scene_id=feature.get("id", ""),
            collection=collection,
            datetime=dt,
            bbox=feature.get("bbox", [0, 0, 0, 0]),
            cloud_cover=props.get(cloud_property),
            thumbnail_url=thumbnail_url,
            asset_urls=asset_urls,
            properties=props,
        )

    async def close(self) -> None:
        """Close the underlying HTTP client and release resources."""
        await self._client.aclose()
        logger.info("satellite_ingestor_closed")
