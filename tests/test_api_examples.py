"""API example / end-to-end tests using the sample applicant records in
`examples/sample_applicants/`.

This supersedes an earlier `tests/test_frontend_integration.py`, written
when the project briefly included a Streamlit demo frontend (since removed
-- see `reports/final/SCOPE_UPDATE.md`). The Streamlit-specific client-logic
tests were removed along with that code; the API-level end-to-end tests
that don't depend on it are kept here, now loading the example JSON files
directly instead of through the removed `finrisk_client` module.

Covers: synthetic low/medium/high-risk applicants, an invalid applicant,
forbidden `target`, forbidden `is_train`, a malformed request, degraded-model
("API unavailable") behavior, explain=True/False, and batch order
preservation -- run against `src.api.app`'s FastAPI `TestClient`.

Run with: python -m pytest tests/test_api_examples.py -v
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.app import app

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples" / "sample_applicants"


def load_example(name: str) -> dict:
    with open(EXAMPLES_DIR / f"{name}.json") as f:
        return json.load(f)


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_example_files_exist_and_are_well_formed():
    for name in ("low_risk", "medium_risk", "high_risk"):
        profile = load_example(name)
        assert len(profile) == 123  # 122 features + sk_id_curr
        assert isinstance(profile["sk_id_curr"], str)
        assert profile["sk_id_curr"].startswith("DEMO-")


def test_synthetic_low_risk_applicant_scores_in_low_band(client):
    applicant = load_example("low_risk")
    r = client.post("/predict", json=applicant, params={"explain": "false"})
    assert r.status_code == 200
    body = r.json()
    assert body["risk_band"] == "Low model-risk band"
    assert body["risk_score"] < 0.30


def test_synthetic_medium_risk_applicant_scores_in_medium_band(client):
    applicant = load_example("medium_risk")
    r = client.post("/predict", json=applicant, params={"explain": "false"})
    assert r.status_code == 200
    body = r.json()
    assert body["risk_band"] == "Medium model-risk band"
    assert 0.30 <= body["risk_score"] < 0.65


def test_synthetic_high_risk_applicant_scores_in_high_band(client):
    applicant = load_example("high_risk")
    r = client.post("/predict", json=applicant, params={"explain": "false"})
    assert r.status_code == 200
    body = r.json()
    assert body["risk_band"] == "High model-risk band"
    assert body["risk_score"] >= 0.65


def test_invalid_applicant_missing_features_rejected(client):
    r = client.post("/predict", json={"sk_id_curr": "DEMO-INVALID"})
    assert r.status_code == 422
    assert "Missing required feature" in r.json()["detail"]


def test_forbidden_target_field_rejected(client):
    applicant = dict(load_example("low_risk"), target=1)
    r = client.post("/predict", json=applicant)
    assert r.status_code == 422
    assert "target" in r.json()["detail"].lower()


def test_forbidden_is_train_field_rejected(client):
    applicant = dict(load_example("low_risk"), is_train=1)
    r = client.post("/predict", json=applicant)
    assert r.status_code == 422
    assert "is_train" in r.json()["detail"]


def test_malformed_request_non_dict_body_rejected(client):
    r = client.post("/predict", json=["not", "a", "dict"])
    assert r.status_code == 422


def test_malformed_request_invalid_json_rejected(client):
    r = client.post(
        "/predict",
        content=b"{not valid json",
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422


def test_api_unavailable_behavior_degrades_to_503(client):
    """If the locked model becomes unavailable, callers must receive a
    clean, non-crashing 503, never a fabricated prediction."""
    client.app.state.locked_model = None
    r = client.post("/predict", json=load_example("low_risk"))
    assert r.status_code == 503
    assert r.json()["detail"] == "locked model unavailable"
    r = client.get("/health")
    assert r.status_code == 503


def test_explain_enabled_returns_shap_fields(client):
    applicant = load_example("medium_risk")
    r = client.post("/predict", json=applicant, params={"explain": "true"})
    assert r.status_code == 200
    body = r.json()
    assert body["explanation_metadata"] is not None
    assert isinstance(body["top_risk_increasing_features"], list)
    assert isinstance(body["top_risk_decreasing_features"], list)


def test_explain_disabled_returns_null_shap_fields(client):
    applicant = load_example("medium_risk")
    r = client.post("/predict", json=applicant, params={"explain": "false"})
    assert r.status_code == 200
    body = r.json()
    assert body["explanation_metadata"] is None
    assert body["top_risk_increasing_features"] is None
    assert body["top_risk_decreasing_features"] is None


def test_batch_of_all_three_examples_preserves_order(client):
    applicants = [load_example(n) for n in ("low_risk", "medium_risk", "high_risk")]
    r = client.post("/predict/batch", json=applicants, params={"explain": "false"})
    assert r.status_code == 200
    results = r.json()
    assert [res["risk_band"] for res in results] == [
        "Low model-risk band", "Medium model-risk band", "High model-risk band",
    ]
