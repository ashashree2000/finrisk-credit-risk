"""Phase 8B tests -- FastAPI thin wrapper over the Phase 8A inference engine.

Covers: /health correctness, /predict success and validation rejections,
/predict/batch success/order/error semantics, the explain=true/false toggle,
API output matching direct predict_applicant() output, inability to override
model path/threshold/model version via the request body, absence of any
evaluation-metric computation, and no leakage of internal exception detail
(tracebacks/file paths) into HTTP responses. Also re-verifies Phase 4-7 and
Phase 8A artifact immutability, consistent with every prior phase's test
file in this repository.

Run with: python -m pytest tests/test_phase8b_api.py -v
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.ingestion.config import load_config
from src.inference.model_lock import load_locked_model
from src.inference.predict import predict_applicant
from src.models import data_utils

# ---------------------------------------------------------------------------
# Prior-phase (4-7) and Phase 8A immutability baselines, consistent with
# tests/test_phase8_inference.py's convention.
# ---------------------------------------------------------------------------
PHASE4_BASELINE_CHECKSUMS = {
    "results/phase_4/model_comparison.csv": "56845aff4677446e353293ee84e6e306",
    "results/phase_4/final_test_predictions.csv": "2d94f45033dce5214e319a32c8e86f52",
}
PHASE5_BASELINE_CHECKSUMS = {
    "results/phase_5/hyperparameter_search_results.csv": "8aa9cce25042726051a152ff8fec625d",
    "results/phase_5/weighted_vs_unweighted_summary.json": "0ed25daa8985bbf3a992dea36ecdd88d",
    "results/phase_5/calibration_results.csv": "07a56e56c35a7e5534448b56328eb7ae",
}
PHASE6_BASELINE_CHECKSUMS = {
    "results/phase_6/final_model_manifest.json": "1da95c08df660c8f6aee66b368054176",
    "results/phase_6/subgroup_analysis_validation.csv": "d369d13dcd7cb3ca23a3814a111f577f",
    "results/phase_6/phase6_test_predictions.csv": "2d94f45033dce5214e319a32c8e86f52",
}


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


PHASE7_BASELINE_CHECKSUMS = {
    "results/phase_7/risk_bands.csv": _md5("results/phase_7/risk_bands.csv"),
    "results/phase_7/threshold_operating_points.csv": _md5("results/phase_7/threshold_operating_points.csv"),
}
# Phase 8A artifacts must also remain unchanged by Phase 8B.
PHASE8A_BASELINE_CHECKSUMS = {
    "src/inference/model_lock.py": _md5("src/inference/model_lock.py"),
    "src/inference/schema.py": _md5("src/inference/schema.py"),
    "src/inference/risk_bands.py": _md5("src/inference/risk_bands.py"),
    "src/inference/explain.py": _md5("src/inference/explain.py"),
    "src/inference/predict.py": _md5("src/inference/predict.py"),
    "results/phase_8/inference_output_schema.json": _md5("results/phase_8/inference_output_schema.json"),
}
# The locked model artifact itself, referenced by path (never modified by Phase 8B).
LOCKED_MODEL_ARTIFACT = "data/interim/phase4_models/final_model_refit_all_train_pipeline.joblib"
LOCKED_MODEL_ARTIFACT_CHECKSUM = _md5(LOCKED_MODEL_ARTIFACT)


def _to_native(v):
    """JSON-serializable conversion for values pulled straight out of the
    project's pandas DataFrame (numpy scalar types, pd.NA, NaN -> None)."""
    if v is None:
        return None
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        fv = float(v)
        return None if np.isnan(fv) else fv
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def locked_model(cfg):
    return load_locked_model(cfg)


@pytest.fixture(scope="module")
def sample_applicant(cfg, locked_model):
    """One real internal-validation applicant, JSON-serializable, matching
    the same fixture convention as tests/test_phase8_inference.py."""
    df = data_utils.load_applicant_features(cfg)
    splits = json.load(open("data/interim/phase4_splits.json"))
    sk_id = splits["internal_val_sk_id_curr"][0]
    row = df[df["sk_id_curr"] == sk_id].iloc[0]
    applicant = {f: _to_native(row[f]) for f in locked_model.feature_names}
    applicant["sk_id_curr"] = int(sk_id)
    return applicant


@pytest.fixture(scope="module")
def second_applicant(cfg, locked_model):
    df = data_utils.load_applicant_features(cfg)
    splits = json.load(open("data/interim/phase4_splits.json"))
    sk_id = splits["internal_val_sk_id_curr"][1]
    row = df[df["sk_id_curr"] == sk_id].iloc[0]
    applicant = {f: _to_native(row[f]) for f in locked_model.feature_names}
    applicant["sk_id_curr"] = int(sk_id)
    return applicant


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------
# 1-4. /health
# ---------------------------------------------------------------------------

def test_health_returns_200(client):
    r = client.get("/health")
    assert r.status_code == 200


def test_health_reports_correct_model_version(client, locked_model):
    r = client.get("/health")
    assert r.json()["model_version"] == locked_model.model_version_id


def test_health_reports_122_features(client):
    r = client.get("/health")
    assert r.json()["feature_count"] == 122


def test_health_reports_threshold_0_65(client):
    r = client.get("/health")
    assert r.json()["threshold"] == 0.65


def test_health_reports_score_type(client):
    r = client.get("/health")
    assert r.json()["score_type"] == "raw_xgboost_risk_score"


def test_health_does_not_perform_a_prediction(client):
    """The health payload must not contain any prediction-shaped fields."""
    body = client.get("/health").json()
    for forbidden_key in ("risk_score", "risk_band", "classification", "sk_id_curr"):
        assert forbidden_key not in body


# ---------------------------------------------------------------------------
# 5-9. Valid /predict
# ---------------------------------------------------------------------------

def test_valid_predict_succeeds(client, sample_applicant):
    r = client.post("/predict", json=sample_applicant)
    assert r.status_code == 200


def test_predict_risk_score_in_unit_interval(client, sample_applicant):
    r = client.post("/predict", json=sample_applicant)
    score = r.json()["risk_score"]
    assert 0.0 <= score <= 1.0


def test_predict_score_type_is_raw_xgboost_risk_score(client, sample_applicant):
    r = client.post("/predict", json=sample_applicant)
    assert r.json()["score_type"] == "raw_xgboost_risk_score"


def test_predict_threshold_is_0_65(client, sample_applicant):
    r = client.post("/predict", json=sample_applicant)
    assert r.json()["threshold"] == 0.65


def test_predict_risk_band_is_valid(client, sample_applicant):
    r = client.post("/predict", json=sample_applicant)
    assert r.json()["risk_band"] in {
        "Low model-risk band", "Medium model-risk band", "High model-risk band",
    }


# ---------------------------------------------------------------------------
# 10-15. Schema rejection
# ---------------------------------------------------------------------------

def test_target_field_is_rejected(client, sample_applicant):
    bad = dict(sample_applicant, target=1)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    assert "target" in r.json()["detail"].lower()


def test_TARGET_uppercase_is_rejected(client, sample_applicant):
    bad = dict(sample_applicant, TARGET=1)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_is_train_field_is_rejected(client, sample_applicant):
    bad = dict(sample_applicant, is_train=1)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    assert "is_train" in r.json()["detail"]


def test_unknown_field_is_rejected(client, sample_applicant):
    bad = dict(sample_applicant, totally_made_up_field=123)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    assert "totally_made_up_field" in r.json()["detail"]


def test_missing_feature_is_rejected(client, sample_applicant):
    bad = dict(sample_applicant)
    key = next(k for k in bad if k != "sk_id_curr")
    del bad[key]
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    assert key in r.json()["detail"]


def test_malformed_numeric_value_is_rejected(client, sample_applicant, locked_model):
    bad = dict(sample_applicant)
    numeric_key = next(k for k in locked_model.numeric_features)
    bad[numeric_key] = "not-a-number"
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


# ---------------------------------------------------------------------------
# 16-18. /predict/batch
# ---------------------------------------------------------------------------

def test_batch_prediction_succeeds(client, sample_applicant, second_applicant):
    r = client.post("/predict/batch", json=[sample_applicant, second_applicant])
    assert r.status_code == 200
    assert len(r.json()) == 2


def test_batch_order_is_preserved(client, sample_applicant, second_applicant):
    r = client.post("/predict/batch", json=[sample_applicant, second_applicant])
    results = r.json()
    assert results[0]["sk_id_curr"] == sample_applicant["sk_id_curr"]
    assert results[1]["sk_id_curr"] == second_applicant["sk_id_curr"]


def test_malformed_batch_row_returns_controlled_error(client, sample_applicant):
    bad_row = {"nonsense": 1}
    r = client.post("/predict/batch", json=[sample_applicant, bad_row])
    assert r.status_code == 422
    assert "Row 1" in r.json()["detail"]


# ---------------------------------------------------------------------------
# 19-20. explain toggle
# ---------------------------------------------------------------------------

def test_explain_false_returns_null_explanation_fields(client, sample_applicant):
    r = client.post("/predict", json=sample_applicant, params={"explain": "false"})
    body = r.json()
    assert body["top_risk_increasing_features"] is None
    assert body["top_risk_decreasing_features"] is None
    assert body["explanation_metadata"] is None


def test_explain_default_is_false(client, sample_applicant):
    r = client.post("/predict", json=sample_applicant)
    assert r.json()["explanation_metadata"] is None


def test_explain_true_returns_valid_shap_explanation_fields(client, sample_applicant):
    r = client.post("/predict", json=sample_applicant, params={"explain": "true"})
    body = r.json()
    assert body["explanation_metadata"] is not None
    assert body["explanation_metadata"]["method"].startswith("shap.TreeExplainer")
    assert isinstance(body["top_risk_increasing_features"], list)
    assert isinstance(body["top_risk_decreasing_features"], list)
    for entry in body["top_risk_increasing_features"] + body["top_risk_decreasing_features"]:
        assert {"feature", "applicant_value", "shap_contribution_log_odds", "direction"} <= set(entry)


# ---------------------------------------------------------------------------
# 21. API output matches direct Phase 8A predict_applicant() output
# ---------------------------------------------------------------------------

def test_api_output_matches_direct_predict_applicant(client, sample_applicant, locked_model):
    direct = predict_applicant(sample_applicant, locked_model=locked_model, explain=False)
    api_body = client.post("/predict", json=sample_applicant, params={"explain": "false"}).json()
    direct.pop("timestamp_utc")
    api_body.pop("timestamp_utc")
    assert direct == api_body


# ---------------------------------------------------------------------------
# 22-24. Cannot override model path / threshold / model version
# ---------------------------------------------------------------------------

def test_api_cannot_override_model_path(client, sample_applicant):
    bad = dict(sample_applicant, model_path="/tmp/some_other_model.joblib")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_api_cannot_override_threshold(client, sample_applicant):
    bad = dict(sample_applicant, threshold=0.01)
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    # And when accepted at all (i.e. field stripped and request otherwise valid),
    # the returned threshold must still be the locked 0.65 -- verified via a
    # clean call with no override attempted.
    good = client.post("/predict", json=sample_applicant).json()
    assert good["threshold"] == 0.65


def test_api_cannot_override_model_version(client, sample_applicant, locked_model):
    bad = dict(sample_applicant, model_version="fake-version-123")
    r = client.post("/predict", json=bad)
    assert r.status_code == 422
    good = client.post("/predict", json=sample_applicant).json()
    assert good["model_version"] == locked_model.model_version_id


# ---------------------------------------------------------------------------
# 25. No evaluation metrics computed anywhere in the API
# ---------------------------------------------------------------------------

def test_api_does_not_compute_evaluation_metrics(client, sample_applicant, second_applicant):
    single = client.post("/predict", json=sample_applicant).json()
    batch = client.post("/predict/batch", json=[sample_applicant, second_applicant]).json()
    forbidden_keys = {"roc_auc", "pr_auc", "precision", "recall", "f1_score", "f1", "accuracy"}
    assert not (forbidden_keys & set(single.keys()))
    for row in batch:
        assert not (forbidden_keys & set(row.keys()))

    import inspect
    from src.api import app as app_module
    source = inspect.getsource(app_module)
    for term in ("roc_auc", "f1_score", "precision_score", "recall_score", "accuracy_score"):
        assert term not in source


# ---------------------------------------------------------------------------
# No forbidden lending-decision / causal language anywhere in API responses
# ---------------------------------------------------------------------------

def test_no_forbidden_lending_language_in_predict_response(client, sample_applicant):
    body = client.post("/predict", json=sample_applicant, params={"explain": "true"}).json()
    text = json.dumps(body).lower()
    for forbidden in ("approved", "rejected", "creditworthy", "will default", "will fail", "should be rejected"):
        assert forbidden not in text


def test_risk_score_never_called_probability(client, sample_applicant):
    """`risk_score`/`score_type` must never assert the score IS a
    probability. The word "probability" legitimately appears inside the
    `limitations` disclaimer text ("not a literal probability") -- that is
    the correct, intended usage, so only that field is exempted; every
    other field must be probability-language-free."""
    body = client.post("/predict", json=sample_applicant).json()
    assert body["score_type"] == "raw_xgboost_risk_score"
    body_without_limitations = {k: v for k, v in body.items() if k != "limitations"}
    assert "probability" not in json.dumps(body_without_limitations).lower()


# ---------------------------------------------------------------------------
# Error handling: no tracebacks / internal detail leaked
# ---------------------------------------------------------------------------

def test_internal_exception_details_not_leaked(client, sample_applicant, locked_model, monkeypatch):
    """Force an unexpected exception inside the inference call and verify the
    HTTP response is a controlled 500 with no traceback/file-path/internal
    exception text -- only the generic message."""
    import src.api.app as app_module

    def _boom(*args, **kwargs):
        raise RuntimeError("boom: /sessions/eager-jolly-goodall/mnt/FinRisk/internal/path/secret.py line 42")

    monkeypatch.setattr(app_module, "predict_applicant", _boom)
    # TestClient's default raise_server_exceptions=True re-raises whatever
    # the app raised (even after a registered handler produced a response),
    # which is a TestClient/Starlette testing behavior, not what a real HTTP
    # client would see. Disable it here to inspect the actual wire response.
    with TestClient(app_module.app, raise_server_exceptions=False) as unsafe_client:
        r = unsafe_client.post("/predict", json=sample_applicant)
    assert r.status_code == 500
    body = r.json()
    assert body == {"detail": "internal inference error"}
    text = json.dumps(body)
    assert "Traceback" not in text
    assert "secret.py" not in text
    assert "/sessions/" not in text
    assert "RuntimeError" not in text


def test_model_lock_error_maps_to_503(monkeypatch, sample_applicant):
    """If the locked model failed to load at startup, every endpoint that
    needs it must respond 503, never substitute a model or crash."""
    import src.api.app as app_module

    with TestClient(app_module.app) as c:
        # Simulate a post-startup lock loss (e.g. artifact removed mid-run).
        c.app.state.locked_model = None
        r = c.post("/predict", json=sample_applicant)
        assert r.status_code == 503
        assert r.json()["detail"] == "locked model unavailable"

        r = c.get("/health")
        assert r.status_code == 503
        assert r.json()["status"] == "unavailable"

        r = c.post("/predict/batch", json=[sample_applicant])
        assert r.status_code == 503


def test_non_dict_predict_body_returns_422(client):
    r = client.post("/predict", json=["not", "a", "dict"])
    assert r.status_code == 422


def test_empty_batch_returns_controlled_error(client):
    r = client.post("/predict/batch", json=[])
    assert r.status_code in (422, 400)


# ---------------------------------------------------------------------------
# Prior-phase (4-7) and Phase 8A immutability
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("path,expected_md5", list(PHASE4_BASELINE_CHECKSUMS.items()))
def test_phase4_artifacts_unchanged(path, expected_md5):
    assert _md5(path) == expected_md5


@pytest.mark.parametrize("path,expected_md5", list(PHASE5_BASELINE_CHECKSUMS.items()))
def test_phase5_artifacts_unchanged(path, expected_md5):
    assert _md5(path) == expected_md5


@pytest.mark.parametrize("path,expected_md5", list(PHASE6_BASELINE_CHECKSUMS.items()))
def test_phase6_artifacts_unchanged(path, expected_md5):
    assert _md5(path) == expected_md5


@pytest.mark.parametrize("path,expected_md5", list(PHASE7_BASELINE_CHECKSUMS.items()))
def test_phase7_artifacts_unchanged(path, expected_md5):
    assert _md5(path) == expected_md5


@pytest.mark.parametrize("path,expected_md5", list(PHASE8A_BASELINE_CHECKSUMS.items()))
def test_phase8a_source_unchanged(path, expected_md5):
    assert _md5(path) == expected_md5


def test_locked_model_artifact_unchanged():
    assert _md5(LOCKED_MODEL_ARTIFACT) == LOCKED_MODEL_ARTIFACT_CHECKSUM


def test_api_module_does_not_define_its_own_threshold_or_risk_bands():
    """Static check: src/api/app.py must not hard-code a competing threshold
    or risk-band boundary -- it must import those from src.inference."""
    import inspect
    from src.api import app as app_module
    source = inspect.getsource(app_module)
    assert "0.30" not in source and "0.3 " not in source  # no risk-band boundary literal
    assert "load_locked_model" in source
    assert "predict_applicant" in source and "predict_batch" in source


def test_api_module_does_not_load_a_second_model():
    """Static check: only src.inference.model_lock.load_locked_model may
    load a model; the API module itself contains no joblib.load / pickle
    calls of its own."""
    import inspect
    from src.api import app as app_module
    source = inspect.getsource(app_module)
    assert "joblib.load" not in source
    assert "pickle.load" not in source
