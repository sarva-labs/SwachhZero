"""Tests for scenario simulation API endpoints.

Validates POST /scenarios/simulate, GET /scenarios/templates,
and POST /scenarios/compare.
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
# POST /scenarios/simulate
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestSimulateScenario:
    def test_returns_scenario_result(self, client: TestClient) -> None:
        payload = {
            "name": "Test Net Zero",
            "template": "net_zero_2050",
            "time_horizon_years": 10,
            "parameters": [
                {"name": "carbon_tax_usd", "value": 100.0, "unit": "USD/tCO2"},
            ],
        }
        resp = client.post(f"{PREFIX}/scenarios/simulate", json=payload)
        assert resp.status_code == 202
        body = resp.json()
        assert "scenario_id" in body
        assert body["status"] == "completed"
        assert len(body["outcomes"]) > 0
        assert body["time_horizon_years"] == 10

    def test_simulation_without_template(self, client: TestClient) -> None:
        payload = {
            "name": "Custom Scenario",
            "time_horizon_years": 5,
            "parameters": [],
        }
        resp = client.post(f"{PREFIX}/scenarios/simulate", json=payload)
        assert resp.status_code == 202
        assert resp.json()["scenario_id"]


# ---------------------------------------------------------------------------
# GET /scenarios/templates
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestListTemplates:
    def test_returns_templates(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/scenarios/templates")
        assert resp.status_code == 200
        templates = resp.json()
        assert isinstance(templates, list)
        assert len(templates) > 0
        assert "id" in templates[0]
        assert "name" in templates[0]

    def test_filter_by_category(self, client: TestClient) -> None:
        resp = client.get(f"{PREFIX}/scenarios/templates?category=climate")
        assert resp.status_code == 200
        templates = resp.json()
        assert all(t["category"] == "climate" for t in templates)


# ---------------------------------------------------------------------------
# POST /scenarios/compare
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCompareScenarios:
    def test_compare_two_scenarios(self, client: TestClient) -> None:
        # First, create two scenarios
        s1 = client.post(f"{PREFIX}/scenarios/simulate", json={
            "name": "S1", "time_horizon_years": 5, "parameters": [],
        }).json()
        s2 = client.post(f"{PREFIX}/scenarios/simulate", json={
            "name": "S2", "time_horizon_years": 5, "parameters": [],
        }).json()

        resp = client.post(f"{PREFIX}/scenarios/compare", json={
            "scenario_ids": [s1["scenario_id"], s2["scenario_id"]],
        })
        assert resp.status_code == 200
        body = resp.json()
        assert "scenarios" in body
        assert len(body["scenarios"]) == 2
        assert "rankings" in body

    def test_missing_scenario_returns_404(self, client: TestClient) -> None:
        resp = client.post(f"{PREFIX}/scenarios/compare", json={
            "scenario_ids": ["nonexistent1", "nonexistent2"],
        })
        assert resp.status_code == 404
