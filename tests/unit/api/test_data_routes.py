"""Tests for data API endpoints.

Validates GET /data/sources, GET /data/records, POST /data/ingest,
GET /data/catalog/search, and GET /data/catalog/statistics.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from swachhzero.api.app import create_app
from swachhzero.core.constants import API_V1_PREFIX


@pytest.fixture(scope="module")
def client() -> TestClient:
    app = create_app()
    return TestClient(app)


PREFIX = API_V1_PREFIX


# ---------------------------------------------------------------------------
# GET /data/sources
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestListDataSources:
    def test_returns_list(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/data/sources")
        assert resp.status_code == 200
        body = resp.json()
        assert "items" in body
        assert "total" in body
        assert isinstance(body["items"], list)

    def test_pagination_params(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/data/sources?page=1&size=2")
        assert resp.status_code == 200
        body = resp.json()
        assert body["size"] == 2


# ---------------------------------------------------------------------------
# GET /data/records
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestQueryRecords:
    def test_returns_paginated(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/data/records")
        assert resp.status_code == 200
        body = resp.json()
        assert "items" in body
        assert body["total"] >= 0

    def test_filter_by_modality(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/data/records?modality=satellite")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# POST /data/ingest
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestTriggerIngestion:
    def test_returns_job_id(self, client: TestClient) -> None:
        payload = {
            "source_name": "test_source",
            "modality": "sensor",
            "start_date": "2024-01-01T00:00:00Z",
            "end_date": "2024-01-31T00:00:00Z",
        }
        resp = client.post(f"{PREFIX}/data/ingest", json=payload)
        assert resp.status_code == 202
        body = resp.json()
        assert "job_id" in body
        assert body["status"] == "queued"

    def test_missing_required_fields(self, client: TestClient) -> None:
        resp = client.post(f"{PREFIX}/data/ingest", json={})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# GET /data/catalog/search
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCatalogSearch:
    def test_returns_results(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/data/catalog/search?q=satellite")
        assert resp.status_code == 200
        body = resp.json()
        assert "items" in body

    def test_empty_query(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/data/catalog/search")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# GET /data/catalog/statistics
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCatalogStatistics:
    def test_returns_stats(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/data/catalog/statistics")
        assert resp.status_code == 200
        body = resp.json()
        assert "total_sources" in body
        assert "total_records" in body
        assert "records_by_modality" in body
