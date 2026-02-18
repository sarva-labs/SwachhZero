"""Tests for health check endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from swachhzero.api.app import create_app


class TestHealthEndpoints:
    def setup_method(self) -> None:
        app = create_app()
        self.client = TestClient(app)

    def test_health_check(self) -> None:
        response = self.client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data

    def test_readiness_check(self) -> None:
        response = self.client.get("/api/v1/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"
