from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
sys.path.insert(0, str(APP_DIR))

from api_server import app  # noqa: E402


client = TestClient(app)


def test_health_is_public() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_count"] == 8


def test_prediction_works_when_auth_is_disabled(monkeypatch) -> None:
    monkeypatch.delenv("API_BEARER_TOKEN", raising=False)
    features = json.loads((APP_DIR / "examples" / "gpa_prediction.json").read_text())
    response = client.post(
        "/predict",
        json={"model": "gpa_prediction", "features": features},
    )
    assert response.status_code == 200
    assert response.json()["prediction"] == 6.25


def test_bearer_placeholder_can_be_enabled(monkeypatch) -> None:
    monkeypatch.setenv("API_BEARER_TOKEN", "test-secret")

    rejected = client.get("/models")
    assert rejected.status_code == 401
    assert rejected.headers["www-authenticate"] == "Bearer"

    accepted = client.get(
        "/models",
        headers={"Authorization": "Bearer test-secret"},
    )
    assert accepted.status_code == 200
    assert len(accepted.json()["models"]) == 8


def test_unknown_model_returns_not_found(monkeypatch) -> None:
    monkeypatch.delenv("API_BEARER_TOKEN", raising=False)
    response = client.post(
        "/predict",
        json={"model": "not_a_model", "features": {}},
    )
    assert response.status_code == 404


def test_missing_model_features_return_bad_request(monkeypatch) -> None:
    monkeypatch.delenv("API_BEARER_TOKEN", raising=False)
    response = client.post(
        "/predict",
        json={"model": "gpa_prediction", "features": {}},
    )
    assert response.status_code == 400
    assert "Missing required features" in response.json()["detail"]
