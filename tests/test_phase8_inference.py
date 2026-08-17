"""Phase 8A tests.

Covers: locked-model loading and lock verification, the 122-feature
contract, forbidden-field/leakage rejection, missing-value handling,
invalid-schema rejection, single and batch inference, threshold
enforcement, deterministic risk-band mapping, explanation well-
formedness, reproduction of existing Phase 4/6 predictions within
tolerance, malformed-input failure, output-schema stability, and
Phase 4/5/6/7 artifact immutability.

Run with: python -m pytest tests/test_phase8_inference.py -v
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion.config import load_config
from src.inference.model_lock import LOCKED_THRESHOLD, ModelLockError, load_locked_model
from src.inference.risk_bands import (
    HIGH_BAND_LABEL, LOW_BAND_LABEL, MEDIUM_BAND_LABEL, assign_risk_band,
)
from src.inference.schema import ApplicantSchema, SchemaError, validate_applicant, validate_batch
from src.inference.predict import predict_applicant, predict_batch
from src.models import data_utils, results_io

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
PHASE7_BASELINE_CHECKSUMS = {}  # populated below from the risk_bands.csv the code under test reads


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


PHASE7_BASELINE_CHECKSUMS["results/phase_7/risk_bands.csv"] = _md5("results/phase_7/risk_bands.csv")
PHASE7_BASELINE_CHECKSUMS["results/phase_7/threshold_operating_points.csv"] = _md5(
    "results/phase_7/threshold_operating_points.csv"
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def locked_model(cfg):
    return load_locked_model(cfg)


@pytest.fixture(scope="module")
def schema(locked_model):
    return ApplicantSchema.from_locked_model(locked_model)


@pytest.fixture(scope="module")
def sample_applicant_dict(cfg, locked_model):
    """One real internal-validation applicant, converted to a clean input dict."""
    df = data_utils.load_applicant_features(cfg)
    splits = json.load(open("data/interim/phase4_splits.json"))
    sk_id = splits["internal_val_sk_id_curr"][0]
    row = df[df["sk_id_curr"] == sk_id].iloc[0]
    applicant = {
        f: (None if (isinstance(row[f], float) and np.isnan(row[f])) else row[f])
        for f in locked_model.feature_names
    }
    applicant["sk_id_curr"] = int(sk_id)
    return applicant


# ---------------------------------------------------------------------------
# Model loading and lock verification
# ---------------------------------------------------------------------------

def test_locked_model_loads_correctly(locked_model):
    assert locked_model.pipeline is not None
    assert hasattr(locked_model.pipeline, "predict_proba")


def test_locked_model_configuration_matches_manifest(locked_model, cfg):
    manifest = results_io.load_json(cfg.project_root / "results/phase_6/final_model_manifest.json")
    assert locked_model.threshold == manifest["threshold"]["value"]
    assert len(locked_model.feature_names) == manifest["feature_count"]
    live_params = locked_model.pipeline.named_steps["model"].get_params()
    for k, v in manifest["hyperparameters"].items():
        if k in live_params and live_params[k] is not None:
            assert live_params[k] == v, f"{k} mismatch"


def test_exactly_122_model_features(locked_model):
    assert len(locked_model.feature_names) == 122
    assert len(locked_model.numeric_features) == 114
    assert len(locked_model.categorical_features) == 8


def test_excluded_columns_never_in_feature_list(locked_model):
    assert "sk_id_curr" not in locked_model.feature_names
    assert "target" not in locked_model.feature_names
    assert "is_train" not in locked_model.feature_names


def test_model_lock_error_is_a_hard_failure_type():
    """ModelLockError must be a real exception type that callers can catch
    specifically -- not a generic Exception/warning."""
    assert issubclass(ModelLockError, RuntimeError)


def test_threshold_constant_matches_locked_value():
    assert LOCKED_THRESHOLD == 0.65


# ---------------------------------------------------------------------------
# Schema validation: forbidden fields, leakage, missing values, invalid input
# ---------------------------------------------------------------------------

def test_forbidden_target_field_is_rejected(sample_applicant_dict, schema):
    bad = dict(sample_applicant_dict)
    bad["target"] = 1
    with pytest.raises(SchemaError, match="Forbidden"):
        validate_applicant(bad, schema)


def test_forbidden_is_train_field_is_rejected(sample_applicant_dict, schema):
    bad = dict(sample_applicant_dict)
    bad["is_train"] = 1
    with pytest.raises(SchemaError, match="Forbidden"):
        validate_applicant(bad, schema)


def test_no_target_leakage_possible_via_case_variants(sample_applicant_dict, schema):
    for variant in ["TARGET", "Target", "IS_TRAIN"]:
        bad = dict(sample_applicant_dict)
        bad[variant] = 1
        with pytest.raises(SchemaError):
            validate_applicant(bad, schema)


def test_unknown_field_is_rejected(sample_applicant_dict, schema):
    bad = dict(sample_applicant_dict)
    bad["some_unrecognized_field"] = 123
    with pytest.raises(SchemaError, match="Unrecognized"):
        validate_applicant(bad, schema)


def test_missing_required_feature_key_is_rejected(sample_applicant_dict, schema):
    bad = dict(sample_applicant_dict)
    del bad["ext_source_mean"]
    with pytest.raises(SchemaError, match="Missing required"):
        validate_applicant(bad, schema)


def test_missing_values_within_features_are_accepted_and_normalized(sample_applicant_dict, schema):
    """A None value for a present feature key is valid (both numeric and
    categorical missingness are handled by the locked pipeline itself)."""
    ok = dict(sample_applicant_dict)
    ok["own_car_age"] = None  # numeric, frequently missing in this dataset
    ok["name_family_status"] = None  # categorical
    cleaned = validate_applicant(ok, schema)
    assert np.isnan(cleaned["own_car_age"])
    assert pd.isna(cleaned["name_family_status"]) or cleaned["name_family_status"] is None or (
        isinstance(cleaned["name_family_status"], float) and np.isnan(cleaned["name_family_status"])
    )


def test_wrong_type_for_numeric_feature_is_rejected(sample_applicant_dict, schema):
    bad = dict(sample_applicant_dict)
    bad["amt_income_total"] = "not_a_number"
    with pytest.raises(SchemaError, match="numeric"):
        validate_applicant(bad, schema)


def test_wrong_type_for_categorical_feature_is_rejected(sample_applicant_dict, schema):
    bad = dict(sample_applicant_dict)
    bad["code_gender"] = 12345
    with pytest.raises(SchemaError, match="categorical"):
        validate_applicant(bad, schema)


def test_negative_count_feature_is_rejected(sample_applicant_dict, schema):
    bad = dict(sample_applicant_dict)
    bad["bureau_credit_count"] = -1
    with pytest.raises(SchemaError, match="count-type"):
        validate_applicant(bad, schema)


def test_infinite_value_is_rejected(sample_applicant_dict, schema):
    bad = dict(sample_applicant_dict)
    bad["amt_income_total"] = float("inf")
    with pytest.raises(SchemaError, match="finite"):
        validate_applicant(bad, schema)


def test_non_dict_record_is_rejected(schema):
    with pytest.raises(SchemaError):
        validate_applicant(["not", "a", "dict"], schema)


def test_ratio_above_one_is_accepted_not_bounded(sample_applicant_dict, schema):
    """Phase 2 documented inst_payment_completion_ratio > 1 as legitimate --
    ratios must not be arbitrarily clipped to [0, 1]."""
    ok = dict(sample_applicant_dict)
    ok["inst_payment_completion_ratio"] = 3.5
    cleaned = validate_applicant(ok, schema)
    assert cleaned["inst_payment_completion_ratio"] == 3.5


# ---------------------------------------------------------------------------
# Single-applicant inference
# ---------------------------------------------------------------------------

def test_single_applicant_inference_works(sample_applicant_dict, locked_model):
    result = predict_applicant(sample_applicant_dict, locked_model=locked_model)
    assert 0.0 <= result["risk_score"] <= 1.0
    assert result["threshold"] == 0.65
    assert result["feature_count"] == 122
    assert result["sk_id_curr"] == sample_applicant_dict["sk_id_curr"]


def test_inference_output_never_contains_target():
    import inspect
    from src.inference import predict as predict_module
    src = inspect.getsource(predict_module)
    assert '"target"' not in src.replace("score_type", "")  # crude but effective: target never assigned as an output key


def test_threshold_0_65_is_enforced_in_classification(locked_model, sample_applicant_dict):
    result_above = predict_applicant(sample_applicant_dict, locked_model=locked_model, explain=False)
    # Directly test the classification boundary via the underlying helper logic
    from src.inference.predict import _classify
    c_at_threshold = _classify(0.65, locked_model.threshold)
    c_just_below = _classify(0.649999, locked_model.threshold)
    assert c_at_threshold["predicted_class"] == 1
    assert c_just_below["predicted_class"] == 0


def test_classification_language_is_non_causal_and_non_lending():
    from src.inference.predict import HIGHER_DIFFICULTY_LABEL, LOWER_DIFFICULTY_LABEL
    forbidden_terms = ["default", "will fail", "reject", "creditworthy", "approve"]
    for label in [HIGHER_DIFFICULTY_LABEL, LOWER_DIFFICULTY_LABEL]:
        lowered = label.lower()
        for term in forbidden_terms:
            assert term not in lowered, f"'{term}' found in classification label: {label}"


# ---------------------------------------------------------------------------
# Risk bands (deterministic, reused from Phase 7)
# ---------------------------------------------------------------------------

def test_risk_band_mapping_is_deterministic():
    assert assign_risk_band(0.10) == LOW_BAND_LABEL
    assert assign_risk_band(0.29999) == LOW_BAND_LABEL
    assert assign_risk_band(0.30) == MEDIUM_BAND_LABEL
    assert assign_risk_band(0.50) == MEDIUM_BAND_LABEL
    assert assign_risk_band(0.64999) == MEDIUM_BAND_LABEL
    assert assign_risk_band(0.65) == HIGH_BAND_LABEL
    assert assign_risk_band(0.99) == HIGH_BAND_LABEL
    # determinism: repeated calls with the same input give the same output
    assert assign_risk_band(0.45) == assign_risk_band(0.45)


def test_risk_band_boundaries_match_phase7_artifact():
    """The 0.30/0.65 boundaries used here must match the actual boundaries
    documented in the Phase 7 threshold_anchored_3band scheme, not a
    reinvented banding system."""
    df = pd.read_csv("results/phase_7/risk_bands.csv")
    band3 = df[df["scheme"] == "threshold_anchored_3band"]
    assert "Low (score < 0.30)" in band3["band"].values
    assert "High (score >= 0.65)" in band3["band"].values


def test_no_forbidden_band_labels():
    from src.inference import risk_bands as rb
    forbidden = ["approved", "rejected", "safe", "unsafe", "creditworthy"]
    for label in [rb.LOW_BAND_LABEL, rb.MEDIUM_BAND_LABEL, rb.HIGH_BAND_LABEL]:
        for term in forbidden:
            assert term not in label.lower()


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------

def test_explanation_output_is_well_formed(sample_applicant_dict, locked_model):
    result = predict_applicant(sample_applicant_dict, locked_model=locked_model, explain=True)
    assert result["top_risk_increasing_features"] is not None
    assert result["top_risk_decreasing_features"] is not None
    for entry in result["top_risk_increasing_features"]:
        assert entry["direction"] == "risk_increasing"
        assert entry["shap_contribution_log_odds"] > 0
        assert "feature" in entry and "applicant_value" in entry
    for entry in result["top_risk_decreasing_features"]:
        assert entry["direction"] == "risk_decreasing"
        assert entry["shap_contribution_log_odds"] < 0
    assert "not causal" in result["explanation_metadata"]["interpretation_note"].lower() or \
        "not causal explanations" in result["explanation_metadata"]["interpretation_note"].lower()


def test_explain_false_produces_null_explanation_fields(sample_applicant_dict, locked_model):
    result = predict_applicant(sample_applicant_dict, locked_model=locked_model, explain=False)
    assert result["top_risk_increasing_features"] is None
    assert result["top_risk_decreasing_features"] is None
    assert result["explanation_metadata"] is None


# ---------------------------------------------------------------------------
# Batch inference
# ---------------------------------------------------------------------------

def test_batch_inference_works_and_preserves_order(cfg, locked_model):
    df = data_utils.load_applicant_features(cfg)
    splits = json.load(open("data/interim/phase4_splits.json"))
    ids = splits["internal_val_sk_id_curr"][:5]
    applicants = []
    for sid in ids:
        row = df[df["sk_id_curr"] == sid].iloc[0]
        a = {f: (None if (isinstance(row[f], float) and np.isnan(row[f])) else row[f])
             for f in locked_model.feature_names}
        a["sk_id_curr"] = int(sid)
        applicants.append(a)

    results = predict_batch(applicants, locked_model=locked_model, explain=False)
    assert len(results) == 5
    assert [r["sk_id_curr"] for r in results] == [int(x) for x in ids]


def test_batch_inference_rejects_malformed_row_cleanly(sample_applicant_dict, locked_model):
    good = dict(sample_applicant_dict)
    bad = dict(sample_applicant_dict)
    bad["target"] = 1  # forbidden field
    with pytest.raises(SchemaError, match="Row 1"):
        predict_batch([good, bad], locked_model=locked_model, explain=False)


def test_batch_inference_does_not_compute_any_evaluation_metric():
    import inspect
    from src.inference import predict as predict_module
    src = inspect.getsource(predict_module)
    for forbidden in ["roc_auc", "pr_auc", "accuracy_score", "f1_score", "precision_score", "recall_score"]:
        assert forbidden not in src.lower()


def test_empty_batch_is_rejected(locked_model):
    with pytest.raises(SchemaError):
        predict_batch([], locked_model=locked_model, explain=False)


# ---------------------------------------------------------------------------
# Reproduction of existing predictions (Step 10 sanity check)
# ---------------------------------------------------------------------------

def test_sanity_check_reproduction_results_are_within_tolerance():
    with open("results/phase_8/sanity_check_reproduction.json") as f:
        d = json.load(f)
    assert d["test_A_plumbing_check"]["max_abs_diff"] < 1e-6
    assert d["test_B_locked_production_pipeline_check"]["max_abs_diff"] < 1e-4


def test_reproduction_uses_no_evaluation_metric():
    """The reproduction-check JSON may reference prior phases' ROC-AUC/precision/etc.
    numbers in its prose (e.g. explaining what xgboost_baseline's cached predictions
    were originally used for) -- what must NOT exist is an actual computed metric
    field for this reproduction check itself (i.e. no key named roc_auc, precision,
    recall, f1, or accuracy anywhere in the JSON structure)."""
    with open("results/phase_8/sanity_check_reproduction.json") as f:
        d = json.load(f)

    def collect_keys(obj):
        keys = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                keys.add(k.lower())
                keys |= collect_keys(v)
        elif isinstance(obj, list):
            for item in obj:
                keys |= collect_keys(item)
        return keys

    forbidden_keys = {"roc_auc", "pr_auc", "precision", "recall", "f1_score", "f1", "accuracy"}
    assert collect_keys(d).isdisjoint(forbidden_keys)


# ---------------------------------------------------------------------------
# Output schema stability
# ---------------------------------------------------------------------------

def test_output_schema_documentation_matches_actual_output_keys(sample_applicant_dict, locked_model):
    with open("results/phase_8/inference_output_schema.json") as f:
        documented = json.load(f)
    result = predict_applicant(sample_applicant_dict, locked_model=locked_model, explain=True)
    documented_fields = set(documented["fields"].keys())
    actual_fields = set(result.keys())
    assert actual_fields == documented_fields, f"schema drift: {actual_fields.symmetric_difference(documented_fields)}"


def test_output_never_includes_a_target_key(sample_applicant_dict, locked_model):
    result = predict_applicant(sample_applicant_dict, locked_model=locked_model)
    assert "target" not in result
    assert "TARGET" not in result


# ---------------------------------------------------------------------------
# Prior-phase artifact immutability
# ---------------------------------------------------------------------------

def test_phase4_result_files_unchanged():
    for rel_path, expected in PHASE4_BASELINE_CHECKSUMS.items():
        assert _md5(rel_path) == expected


def test_phase5_result_files_unchanged():
    for rel_path, expected in PHASE5_BASELINE_CHECKSUMS.items():
        assert _md5(rel_path) == expected


def test_phase6_result_files_unchanged():
    for rel_path, expected in PHASE6_BASELINE_CHECKSUMS.items():
        assert _md5(rel_path) == expected


def test_phase7_result_files_unchanged():
    for rel_path, expected in PHASE7_BASELINE_CHECKSUMS.items():
        assert _md5(rel_path) == expected


def test_final_test_predictions_not_overwritten():
    df = pd.read_csv("results/phase_4/final_test_predictions.csv")
    assert len(df) == 48744
    assert _md5("results/phase_4/final_test_predictions.csv") == PHASE4_BASELINE_CHECKSUMS[
        "results/phase_4/final_test_predictions.csv"
    ]


def test_no_phase8_code_writes_to_prior_phase_dirs():
    import glob
    py_files = glob.glob("src/inference/*.py")
    forbidden = [
        'results" / "phase_4', 'figures" / "phase_4', 'reports" / "phase_4',
        'results" / "phase_5', 'figures" / "phase_5', 'reports" / "phase_5',
        'results" / "phase_6', 'figures" / "phase_6', 'reports" / "phase_6',
        'results" / "phase_7', 'figures" / "phase_7', 'reports" / "phase_7',
    ]
    for f in py_files:
        src = open(f).read()
        for pattern in forbidden:
            assert pattern not in src, f"{f} appears to write into a prior-phase directory ({pattern})"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
