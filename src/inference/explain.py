"""Phase 8A Step 7 — per-applicant explanations.

Reuses the exact Phase 6 SHAP methodology: `shap.TreeExplainer` on the
locked pipeline's fitted XGBoost model (exact, additive decomposition for
tree ensembles -- verified in Phase 6 to reconstruct the model's margin
output to within 4.5e-6), applied to the preprocessed feature array.

These are MODEL explanations, not causal explanations. Every value
returned here describes how much a feature moved *this model's* score,
not why the applicant's real-world outcome will or did occur. Calling
code must not translate these into causal language (e.g. "risky because
X") -- report only "X contributed positively/negatively to the model's
risk score."
"""
from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import shap
except ImportError as exc:  # pragma: no cover -- shap is an installed project dependency since Phase 6
    raise ImportError(
        "shap is required for Phase 8A explanations (installed in Phase 6 for the same purpose). "
        "Install with: pip install shap"
    ) from exc

TOP_K_DEFAULT = 5


def explain_applicant(locked_model, cleaned_features: dict, top_k: int = TOP_K_DEFAULT) -> dict:
    """Return top risk-increasing and risk-decreasing SHAP contributors for
    one applicant's already-validated, cleaned feature dict.

    Returned structure per contributor: feature name, the applicant's raw
    (pre-preprocessing) feature value, and the feature's SHAP contribution
    in log-odds (margin) units -- consistent with Phase 6's units and
    verified additivity property.
    """
    pipeline = locked_model.pipeline
    preprocess = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    row = {name: cleaned_features.get(name, np.nan) for name in locked_model.feature_names}
    X_row = pd.DataFrame([row], columns=list(locked_model.feature_names))

    X_t = preprocess.transform(X_row)
    try:
        feat_names_out = list(preprocess.get_feature_names_out())
    except Exception:
        feat_names_out = list(locked_model.feature_names)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_t)
    if isinstance(shap_values, list):  # some SHAP/model combinations return a list per class
        shap_values = shap_values[-1]
    sv = np.asarray(shap_values)[0]

    order = np.argsort(-np.abs(sv))
    top_positive, top_negative = [], []
    for idx in order:
        name = feat_names_out[idx]
        contribution = float(sv[idx])
        raw_value = cleaned_features.get(name, None)
        entry = {
            "feature": name,
            "applicant_value": None if raw_value is None or (isinstance(raw_value, float) and np.isnan(raw_value)) else raw_value,
            "shap_contribution_log_odds": round(contribution, 6),
            "direction": "risk_increasing" if contribution > 0 else "risk_decreasing",
        }
        if contribution > 0 and len(top_positive) < top_k:
            top_positive.append(entry)
        elif contribution < 0 and len(top_negative) < top_k:
            top_negative.append(entry)
        if len(top_positive) >= top_k and len(top_negative) >= top_k:
            break

    return {
        "method": "shap.TreeExplainer (exact, additive decomposition; log-odds/margin units)",
        "base_value_log_odds": round(float(explainer.expected_value), 6),
        "top_risk_increasing_features": top_positive,
        "top_risk_decreasing_features": top_negative,
        "interpretation_note": (
            "These are MODEL explanations, not causal explanations. Each entry describes how much "
            "that feature moved this model's risk score, not why any real-world outcome occurred."
        ),
    }
