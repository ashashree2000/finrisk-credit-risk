"""Phase 8A Steps 4, 5, 8, 9 — inference function, classification, structured
output, and batch inference.

This module never retrains, refits, recalibrates, or changes the locked
threshold. It only loads the already-locked pipeline (`model_lock.py`),
validates applicant input (`schema.py`), scores it, classifies at the
locked 0.65 threshold, assigns a Phase 7 risk band (`risk_bands.py`), and
optionally attaches a SHAP explanation (`explain.py`).

Score semantics (per Phase 7's own finding, preserved here without
exception): the raw XGBoost output is a RISK SCORE, not a literal
probability. `score_type` in every output is explicitly labeled
"raw_xgboost_risk_score" -- calibration was investigated in Phase 5/7 and
NOT adopted, so no calibrated-probability code path exists here.
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.inference import risk_bands
from src.inference.explain import explain_applicant
from src.inference.model_lock import LockedModel, load_locked_model
from src.inference.schema import ApplicantSchema, validate_applicant, validate_batch

SCORE_TYPE = "raw_xgboost_risk_score"

HIGHER_DIFFICULTY_LABEL = "model predicts higher likelihood of repayment difficulty"
LOWER_DIFFICULTY_LABEL = "model predicts lower likelihood of repayment difficulty"

STANDARD_LIMITATIONS = [
    "This is a risk-ranking score, not a literal probability of repayment difficulty "
    "(the locked model's scale_pos_weight shifts raw scores well above the true base rate; "
    "see reports/phase_7/CALIBRATION_DECISION.md).",
    "The 0.65 classification threshold is specific to this model's raw score scale and does "
    "not transfer to any calibrated or reweighted variant.",
    "This output is a model prediction only. It is not a lending decision, not a statement of "
    "creditworthiness, and not a causal explanation of any applicant's financial behavior.",
    "The locked model's held-out test-set performance cannot be validated (the Home Credit test "
    "population has no populated TARGET labels) -- only internal-validation performance evidence exists.",
    "Feature-importance and SHAP-based explanations describe what the model relies on, not what "
    "causes repayment difficulty.",
]


def _classify(score: float, threshold: float) -> dict:
    is_higher_difficulty = score >= threshold
    return {
        "predicted_class": int(is_higher_difficulty),
        "classification": HIGHER_DIFFICULTY_LABEL if is_higher_difficulty else LOWER_DIFFICULTY_LABEL,
    }


def predict_applicant(applicant: dict, locked_model: LockedModel | None = None,
                       schema: ApplicantSchema | None = None, explain: bool = True) -> dict:
    """Score a single applicant record. Deterministic given the same locked
    model and input (no randomness anywhere in this path -- the model is
    already fitted; only inference, not training, happens here).

    Returns the Phase 8A structured output (see
    results/phase_8/inference_output_schema.json for the documented schema).
    """
    if locked_model is None:
        locked_model = load_locked_model()
    if schema is None:
        schema = ApplicantSchema.from_locked_model(locked_model)

    cleaned = validate_applicant(applicant, schema)

    row = {name: cleaned.get(name, np.nan) for name in locked_model.feature_names}
    X_row = pd.DataFrame([row], columns=list(locked_model.feature_names))

    score = float(locked_model.pipeline.predict_proba(X_row)[:, 1][0])
    classification = _classify(score, locked_model.threshold)
    band = risk_bands.assign_risk_band(score)

    result = {
        "model": "FinRisk locked XGBoost credit-risk model",
        "model_version": locked_model.model_version_id,
        "sk_id_curr": cleaned.get("sk_id_curr"),
        "score_type": SCORE_TYPE,
        "risk_score": round(score, 6),
        "threshold": locked_model.threshold,
        "classification": classification["classification"],
        "predicted_class": classification["predicted_class"],
        "risk_band": band,
        "feature_count": len(locked_model.feature_names),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": list(STANDARD_LIMITATIONS),
    }

    if explain:
        explanation = explain_applicant(locked_model, cleaned)
        result["top_risk_increasing_features"] = explanation["top_risk_increasing_features"]
        result["top_risk_decreasing_features"] = explanation["top_risk_decreasing_features"]
        result["explanation_metadata"] = {
            "method": explanation["method"],
            "base_value_log_odds": explanation["base_value_log_odds"],
            "interpretation_note": explanation["interpretation_note"],
        }
    else:
        result["top_risk_increasing_features"] = None
        result["top_risk_decreasing_features"] = None
        result["explanation_metadata"] = None

    return result


def predict_batch(applicants: list[dict], locked_model: LockedModel | None = None,
                   explain: bool = True) -> list[dict]:
    """Score a batch of applicant records.

    - Preserves input order and each record's `sk_id_curr` (if provided).
    - Validates the ENTIRE batch up front (fail-fast): a malformed record
      anywhere in the batch raises SchemaError identifying the row index,
      rather than silently skipping it or returning a partial result.
    - Produces exactly one result per input record.
    - No evaluation metric is computed anywhere in this function -- batch
      inference inputs are assumed unlabeled (or, if a `target`-bearing
      record were ever passed, it would be rejected outright by schema
      validation, since `target` is a forbidden field).
    """
    if locked_model is None:
        locked_model = load_locked_model()
    schema = ApplicantSchema.from_locked_model(locked_model)

    cleaned_batch = validate_batch(applicants, schema)  # raises SchemaError with row index on failure

    results = []
    for cleaned in cleaned_batch:
        row = {name: cleaned.get(name, np.nan) for name in locked_model.feature_names}
        X_row = pd.DataFrame([row], columns=list(locked_model.feature_names))
        score = float(locked_model.pipeline.predict_proba(X_row)[:, 1][0])
        classification = _classify(score, locked_model.threshold)
        band = risk_bands.assign_risk_band(score)

        result = {
            "model": "FinRisk locked XGBoost credit-risk model",
            "model_version": locked_model.model_version_id,
            "sk_id_curr": cleaned.get("sk_id_curr"),
            "score_type": SCORE_TYPE,
            "risk_score": round(score, 6),
            "threshold": locked_model.threshold,
            "classification": classification["classification"],
            "predicted_class": classification["predicted_class"],
            "risk_band": band,
            "feature_count": len(locked_model.feature_names),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "limitations": list(STANDARD_LIMITATIONS),
        }
        if explain:
            explanation = explain_applicant(locked_model, cleaned)
            result["top_risk_increasing_features"] = explanation["top_risk_increasing_features"]
            result["top_risk_decreasing_features"] = explanation["top_risk_decreasing_features"]
            result["explanation_metadata"] = {
                "method": explanation["method"],
                "base_value_log_odds": explanation["base_value_log_odds"],
                "interpretation_note": explanation["interpretation_note"],
            }
        else:
            result["top_risk_increasing_features"] = None
            result["top_risk_decreasing_features"] = None
            result["explanation_metadata"] = None
        results.append(result)

    assert len(results) == len(applicants), "batch output count must equal input count"
    return results
