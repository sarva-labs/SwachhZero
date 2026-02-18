"""Tests for custom API middleware.

Validates RequestIdMiddleware, SecurityHeadersMiddleware,
and CORS headers.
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
# RequestIdMiddleware
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRequestIdMiddleware:
    def test_adds_request_id_header(self, client: TestClient) -> None:
        """Every response should have an X-Request-ID header."""
        resp = client.get(f"{PREFIX}/health")
        assert "X-Request-ID" in resp.headers
        assert len(resp.headers["X-Request-ID"]) > 0

    def test_propagates_existing_request_id(self, client: TestClient) -> None:
        """If caller provides X-Request-ID, it should be propagated."""
        custom_id = "test-request-12345"
        resp = client.get(
            f"{PREFIX}/health",
            headers={"X-Request-ID": custom_id},
        )
        assert resp.headers["X-Request-ID"] == custom_id


# ---------------------------------------------------------------------------
# SecurityHeadersMiddleware
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSecurityHeadersMiddleware:
    def test_adds_content_type_options(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/health")
        assert resp.headers.get("X-Content-Type-Options") == "nosniff"

    def test_adds_frame_options(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/health")
        assert resp.headers.get("X-Frame-Options") == "DENY"

    def test_adds_xss_protection(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/health")
        assert "X-XSS-Protection" in resp.headers

    def test_adds_referrer_policy(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/health")
        assert "Referrer-Policy" in resp.headers


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCORSHeaders:
    def test_cors_preflight(self, client: TestClient) -> None:
        resp = client.options(
            f"{PREFIX}/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        # Should respond to preflight
        assert resp.status_code == 200
