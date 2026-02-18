"""Object storage interface for the data lake (S3 / MinIO compatible).

Provides an async client for upload, download, listing, deletion,
pre-signed URL generation, and medallion-tier–aware storage of
:class:`DataRecord` payloads.  Communication uses ``httpx`` with
AWS Signature V4 style authentication.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from datetime import datetime, timezone
from typing import Any, AsyncIterator
from urllib.parse import quote, urlencode

import httpx
from pydantic import BaseModel, Field

from swachhzero.core.config import StorageSettings, get_settings
from swachhzero.core.exceptions import DataNotFoundError, DataStorageError
from swachhzero.core.logging import get_logger
from swachhzero.core.types import DataRecord, DataTier

__all__ = [
    "DataLakeClient",
    "ObjectInfo",
]

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ObjectInfo(BaseModel):
    """Metadata for an object stored in the data lake.

    Attributes:
        bucket: Bucket name.
        key: Object key / path.
        size_bytes: Object size in bytes.
        etag: Entity tag (MD5 hash).
        last_modified: Last modification time.
        metadata: User-defined metadata headers.
    """

    bucket: str
    key: str
    size_bytes: int = 0
    etag: str = ""
    last_modified: datetime | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Medallion tier path helpers
# ---------------------------------------------------------------------------

_TIER_PREFIXES: dict[DataTier, str] = {
    DataTier.BRONZE: "bronze",
    DataTier.SILVER: "silver",
    DataTier.GOLD: "gold",
}


def _tier_key(record: DataRecord) -> str:
    """Build an object key following medallion tier conventions.

    Format: ``<tier>/<modality>/<YYYY>/<MM>/<DD>/<record_id>``
    """
    prefix = _TIER_PREFIXES.get(record.tier, "bronze")
    ts = record.created_at
    return (
        f"{prefix}/{record.modality.value}"
        f"/{ts.year:04d}/{ts.month:02d}/{ts.day:02d}"
        f"/{record.id}"
    )


# ---------------------------------------------------------------------------
# AWS Sig-V4-lite helpers (sufficient for MinIO)
# ---------------------------------------------------------------------------

def _sign(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _aws_sig_v4_headers(
    method: str,
    url: str,
    *,
    access_key: str,
    secret_key: str,
    region: str = "us-east-1",
    service: str = "s3",
    payload_hash: str = "UNSIGNED-PAYLOAD",
    extra_headers: dict[str, str] | None = None,
) -> dict[str, str]:
    """Generate minimal AWS Signature V4 authorization headers."""
    now = datetime.now(timezone.utc)
    date_stamp = now.strftime("%Y%m%d")
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")

    headers: dict[str, str] = {
        "x-amz-date": amz_date,
        "x-amz-content-sha256": payload_hash,
    }
    if extra_headers:
        headers.update(extra_headers)

    # Parse path from URL
    from urllib.parse import urlparse

    parsed = urlparse(url)
    canonical_uri = quote(parsed.path or "/", safe="/")
    canonical_querystring = parsed.query

    signed_header_keys = sorted(headers.keys())
    signed_headers_str = ";".join(signed_header_keys)
    canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in signed_header_keys)

    canonical_request = (
        f"{method}\n{canonical_uri}\n{canonical_querystring}\n"
        f"{canonical_headers}\n{signed_headers_str}\n{payload_hash}"
    )
    cr_hash = hashlib.sha256(canonical_request.encode("utf-8")).hexdigest()

    scope = f"{date_stamp}/{region}/{service}/aws4_request"
    string_to_sign = f"AWS4-HMAC-SHA256\n{amz_date}\n{scope}\n{cr_hash}"

    k_date = _sign(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _sign(k_date, region)
    k_service = _sign(k_region, service)
    k_signing = _sign(k_service, "aws4_request")
    signature = hmac.new(
        k_signing, string_to_sign.encode("utf-8"), hashlib.sha256,
    ).hexdigest()

    headers["Authorization"] = (
        f"AWS4-HMAC-SHA256 Credential={access_key}/{scope}, "
        f"SignedHeaders={signed_headers_str}, Signature={signature}"
    )
    return headers


# ---------------------------------------------------------------------------
# DataLake Client
# ---------------------------------------------------------------------------

class DataLakeClient:
    """Async S3-compatible object storage client.

    Uses ``httpx.AsyncClient`` for HTTP transport and generates
    AWS Signature V4 authorization headers for each request.

    Args:
        settings: Storage connection settings.  If ``None``, loaded
            from the application configuration.
    """

    def __init__(self, settings: StorageSettings | None = None) -> None:
        self._settings = settings or get_settings().storage
        self._endpoint = self._settings.endpoint.rstrip("/")
        self._access_key = self._settings.access_key
        self._secret_key = self._settings.secret_key
        self._client: httpx.AsyncClient | None = None
        logger.info("datalake_client_initialized", endpoint=self._endpoint)

    # -- lifecycle -----------------------------------------------------------

    async def connect(self) -> None:
        """Create the underlying HTTP client."""
        self._client = httpx.AsyncClient(
            base_url=self._endpoint,
            timeout=httpx.Timeout(30.0, connect=10.0),
            verify=self._settings.use_ssl,
        )
        logger.info("datalake_client_connected", endpoint=self._endpoint)

    async def disconnect(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None
            logger.info("datalake_client_disconnected")

    async def __aenter__(self) -> DataLakeClient:
        await self.connect()
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.disconnect()

    def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            raise DataStorageError("DataLakeClient is not connected; call connect() first")
        return self._client

    def _auth_headers(
        self,
        method: str,
        path: str,
        payload_hash: str = "UNSIGNED-PAYLOAD",
        extra_headers: dict[str, str] | None = None,
    ) -> dict[str, str]:
        url = f"{self._endpoint}{path}"
        return _aws_sig_v4_headers(
            method,
            url,
            access_key=self._access_key,
            secret_key=self._secret_key,
            payload_hash=payload_hash,
            extra_headers=extra_headers,
        )

    # -- core operations -----------------------------------------------------

    async def upload(
        self,
        bucket: str,
        key: str,
        data: bytes,
        metadata: dict[str, str] | None = None,
    ) -> ObjectInfo:
        """Upload bytes to the object store.

        Args:
            bucket: Target bucket.
            key: Object key / path.
            data: Raw bytes to store.
            metadata: Optional user-defined metadata.

        Returns:
            :class:`ObjectInfo` for the uploaded object.

        Raises:
            DataStorageError: On upload failure.
        """
        client = self._ensure_client()
        path = f"/{bucket}/{quote(key, safe='/')}"
        payload_hash = hashlib.sha256(data).hexdigest()

        extra: dict[str, str] = {}
        if metadata:
            for mk, mv in metadata.items():
                extra[f"x-amz-meta-{mk}"] = mv

        headers = self._auth_headers("PUT", path, payload_hash=payload_hash, extra_headers=extra)
        headers["Content-Length"] = str(len(data))

        try:
            resp = await client.put(path, content=data, headers=headers)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise DataStorageError(
                f"Failed to upload {bucket}/{key}",
                details={"error": str(exc)},
            ) from exc

        logger.info("object_uploaded", bucket=bucket, key=key, size=len(data))
        return ObjectInfo(
            bucket=bucket,
            key=key,
            size_bytes=len(data),
            etag=resp.headers.get("ETag", ""),
            last_modified=datetime.now(timezone.utc),
            metadata=metadata or {},
        )

    async def download(self, bucket: str, key: str) -> bytes:
        """Download an object's bytes.

        Raises:
            DataNotFoundError: If the object does not exist.
            DataStorageError: On other failures.
        """
        client = self._ensure_client()
        path = f"/{bucket}/{quote(key, safe='/')}"
        headers = self._auth_headers("GET", path)

        try:
            resp = await client.get(path, headers=headers)
            if resp.status_code == 404:
                raise DataNotFoundError(
                    f"Object not found: {bucket}/{key}",
                    details={"bucket": bucket, "key": key},
                )
            resp.raise_for_status()
        except DataNotFoundError:
            raise
        except httpx.HTTPError as exc:
            raise DataStorageError(
                f"Failed to download {bucket}/{key}",
                details={"error": str(exc)},
            ) from exc

        logger.debug("object_downloaded", bucket=bucket, key=key, size=len(resp.content))
        return resp.content

    async def list_objects(
        self,
        bucket: str,
        prefix: str = "",
        *,
        max_keys: int = 1000,
    ) -> list[ObjectInfo]:
        """List objects in a bucket matching *prefix*.

        Args:
            bucket: Bucket name.
            prefix: Key prefix filter.
            max_keys: Maximum number of keys to return per page.

        Returns:
            List of :class:`ObjectInfo` entries.
        """
        client = self._ensure_client()
        params: dict[str, str] = {"list-type": "2", "max-keys": str(max_keys)}
        if prefix:
            params["prefix"] = prefix

        path = f"/{bucket}?{urlencode(params)}"
        headers = self._auth_headers("GET", path)

        try:
            resp = await client.get(path, headers=headers)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise DataStorageError(
                f"Failed to list objects in {bucket}",
                details={"error": str(exc)},
            ) from exc

        # Minimal XML parse – production would use defusedxml
        import re

        objects: list[ObjectInfo] = []
        for match in re.finditer(
            r"<Key>(.+?)</Key>.*?<Size>(\d+)</Size>",
            resp.text,
            re.DOTALL,
        ):
            objects.append(
                ObjectInfo(
                    bucket=bucket,
                    key=match.group(1),
                    size_bytes=int(match.group(2)),
                )
            )

        logger.debug("objects_listed", bucket=bucket, prefix=prefix, count=len(objects))
        return objects

    async def delete(self, bucket: str, key: str) -> None:
        """Delete an object.

        Raises:
            DataStorageError: On failure.
        """
        client = self._ensure_client()
        path = f"/{bucket}/{quote(key, safe='/')}"
        headers = self._auth_headers("DELETE", path)

        try:
            resp = await client.delete(path, headers=headers)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise DataStorageError(
                f"Failed to delete {bucket}/{key}",
                details={"error": str(exc)},
            ) from exc

        logger.info("object_deleted", bucket=bucket, key=key)

    async def exists(self, bucket: str, key: str) -> bool:
        """Check whether an object exists (HEAD request)."""
        client = self._ensure_client()
        path = f"/{bucket}/{quote(key, safe='/')}"
        headers = self._auth_headers("HEAD", path)

        try:
            resp = await client.head(path, headers=headers)
            return resp.status_code == 200
        except httpx.HTTPError:
            return False

    def get_presigned_url(
        self,
        bucket: str,
        key: str,
        *,
        expiry_seconds: int = 3600,
    ) -> str:
        """Generate a pre-signed download URL.

        Args:
            bucket: Bucket name.
            key: Object key.
            expiry_seconds: URL validity duration in seconds (default 1 h).

        Returns:
            A URL string that can be used for unauthenticated GET.
        """
        expires = int(time.time()) + expiry_seconds
        path = f"/{bucket}/{quote(key, safe='/')}"
        string_to_sign = f"GET\n\n\n{expires}\n{path}"
        signature = hmac.new(
            self._secret_key.encode("utf-8"),
            string_to_sign.encode("utf-8"),
            hashlib.sha1,
        ).hexdigest()
        params = urlencode({
            "AWSAccessKeyId": self._access_key,
            "Signature": signature,
            "Expires": str(expires),
        })
        url = f"{self._endpoint}{path}?{params}"
        logger.debug("presigned_url_generated", bucket=bucket, key=key, expiry=expiry_seconds)
        return url

    # -- Medallion-tier helpers ----------------------------------------------

    async def upload_datarecord(
        self,
        record: DataRecord,
        data: bytes,
    ) -> ObjectInfo:
        """Upload a :class:`DataRecord` using the medallion tier path convention.

        The object key is automatically constructed as
        ``<tier>/<modality>/YYYY/MM/DD/<record_id>``.

        Args:
            record: The record metadata.
            data: Raw bytes of the record payload.

        Returns:
            :class:`ObjectInfo` for the stored object.
        """
        bucket = self._bucket_for_tier(record.tier)
        key = _tier_key(record)
        metadata = {
            "source-id": str(record.source_id),
            "modality": record.modality.value,
            "tier": record.tier.value,
            "record-id": str(record.id),
        }
        info = await self.upload(bucket, key, data, metadata=metadata)

        logger.info(
            "datarecord_uploaded",
            record_id=str(record.id),
            tier=record.tier.value,
            key=key,
        )
        return info

    def _bucket_for_tier(self, tier: DataTier) -> str:
        """Map a data tier to the configured bucket name."""
        if tier == DataTier.BRONZE:
            return self._settings.bucket_raw
        if tier == DataTier.SILVER:
            return self._settings.bucket_processed
        # GOLD
        return self._settings.bucket_models
