"""API security and observability tests."""

import os
from fastapi.testclient import TestClient


def setup_module(module):
    # Configure API security and metrics before importing app
    os.environ["API_REQUIRE_API_KEY"] = "true"
    os.environ["API_API_KEY"] = "test-secret"
    os.environ["API_ENABLE_METRICS"] = "true"
    os.environ["API_RATE_LIMIT_PER_MINUTE"] = "2"


def test_health_open_endpoint():
    from openthermaloptimizer.api.app import app

    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_metrics_endpoint_enabled():
    from openthermaloptimizer.api.app import app

    client = TestClient(app)
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "oto_requests_total" in resp.text


def test_auth_required_on_results():
    from openthermaloptimizer.api.app import app

    client = TestClient(app)
    # Missing API key
    resp = client.get("/thermal/results/abc")
    assert resp.status_code == 401
    # With API key
    resp2 = client.get("/thermal/results/abc", headers={"X-API-Key": "test-secret"})
    assert resp2.status_code == 200
    assert resp2.json()["job_id"] == "abc"


def test_rate_limit_applies():
    from openthermaloptimizer.api.app import app

    client = TestClient(app)
    headers = {"X-API-Key": "test-secret"}
    # Rate limit 2 per minute configured above; third should 429
    r1 = client.get("/thermal/results/x", headers=headers)
    r2 = client.get("/thermal/results/y", headers=headers)
    r3 = client.get("/thermal/results/z", headers=headers)
    assert r1.status_code == 200
    assert r2.status_code == 200
    assert r3.status_code == 429

