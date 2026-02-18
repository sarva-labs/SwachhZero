"""Tests for prediction API endpoints.

Validates POST /predictions/predict, GET /predictions/models,
POST /predictions/batch, and GET /predictions/history.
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
# POST /predictions/predict
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSubmitPrediction:
    def test_returns_prediction_result(self, client: TestClient) -> None:
        payload = {
            "model_name": "swachhzero-earth-v1",
            "prediction_type": "climate",
            "inputs": {"temperature": 25.0, "humidity": 60.0},
        }
        resp = client.post(f"{PREFIX}/predictions/predict", json=payload)
        assert resp.status_code == 202
        body = resp.json()
        assert "prediction_id" in body
        assert body["status"] == "completed"
        assert "values" in body
        assert body["confidence"] > 0.0

    def test_unknown_model_returns_404(self, client: TestClient) -> None:
        payload = {
            "model_name": "nonexistent_model",
            "prediction_type": "climate",
            "inputs": {},
        }
        resp = client.post(f"{PREFIX}/predictions/predict", json=payload)
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /predictions/models
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestListModels:
    def test_returns_model_list(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/predictions/models")
        assert resp.status_code == 200
        models = resp.json()
        assert isinstance(models, list)
        assert len(models) > 0
        assert "name" in models[0]
        assert "version" in models[0]

    def test_filter_by_family(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/predictions/models?family=foundation")
        assert resp.status_code == 200
        models = resp.json()
        assert all(m["family"] == "foundation" for m in models)


# ---------------------------------------------------------------------------
# POST /predictions/batch
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestBatchPredict:
    def test_returns_batch_response(self, client: TestClient) -> None:
        payload = {
            "model_name": "swachhzero-earth-v1",
            "prediction_type": "climate",
            "items": [
                {"temperature": 25.0},
                {"temperature": 30.0},
            ],
        }
        resp = client.post(f"{PREFIX}/predictions/batch", json=payload)
        assert resp.status_code == 202
        body = resp.json()
        assert "batch_id" in body
        assert body["total_items"] == 2
        assert len(body["prediction_ids"]) == 2

    def test_unknown_model_batch(self, client: TestClient) -> None:
        payload = {
            "model_name": "bad_model",
            "prediction_type": "climate",
            "items": [{"x": 1}],
        }
        resp = client.post(f"{PREFIX}/predictions/batch", json=payload)
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# GET /predictions/history
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestPredictionHistory:
    def test_returns_paginated(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/predictions/history")
        assert resp.status_code == 200
        body = resp.json()
        assert "items" in body
        assert "total" in body
