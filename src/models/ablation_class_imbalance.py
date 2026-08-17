"""Phase 4 Experiment 9 — class-imbalance strategy comparison.

Logistic Regression: class_weight=None vs. class_weight='balanced'.
XGBoost: scale_pos_weight=1 (unweighted) vs. scale_pos_weight = actual
    negative_count / positive_count computed from the internal training
    split (not hard-coded).

Compared at threshold=0.5 on PR-AUC/ROC-AUC/precision/recall/F1. Per
project rule, class weighting and threshold tuning are NOT conflated here
-- this experiment isolates the imbalance-handling mechanism itself, all
at the same reference threshold used throughout Experiment 1.
"""
from __future__ import annotations

from src.models.train_models import run_single_model

if __name__ == "__main__":
    # Logistic Regression: unweighted vs balanced
    run_single_model(
        "logistic_regression", "logistic_regression_imbalance_none",
        feature_set_name="full_122", preprocessing_variant="standard",
        imbalance_strategy="none",
        notes="Experiment 9: class_weight=None (unweighted)",
    )
    # "logistic_regression_baseline" already used imbalance_strategy='balanced' -- reused, not
    # retrained, in the ablation report table.

    # XGBoost: scale_pos_weight=1 vs computed ratio
    run_single_model(
        "xgboost", "xgboost_imbalance_unweighted",
        feature_set_name="full_122", preprocessing_variant="standard",
        imbalance_strategy="none",
        notes="Experiment 9: scale_pos_weight=1 (unweighted)",
    )
    # "xgboost_baseline" already used imbalance_strategy='scale_pos_weight' -- reused, not
    # retrained, in the ablation report table.
