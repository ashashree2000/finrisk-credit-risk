"""Phase 4 Experiment 1 — train all four baseline models, full 122-feature set.

Each model uses its spec-mandated default imbalance strategy:
    logistic_regression -> class_weight='balanced'
    decision_tree        -> class_weight='balanced'
    random_forest         -> class_weight='balanced_subsample'
    xgboost                -> scale_pos_weight = negative_count / positive_count (computed from the internal training split, not hard-coded)

Run one model per invocation to respect the environment's per-command time
budget: `python -m src.models.run_baselines <model_name>`, or with no
argument to run whichever haven't been trained yet in this process (not
recommended in this sandbox -- prefer one model per call).
"""
from __future__ import annotations

import sys

from src.models.train_models import run_single_model

BASELINE_CONFIGS = {
    "logistic_regression": dict(imbalance_strategy="balanced"),
    "decision_tree": dict(imbalance_strategy="balanced"),
    "random_forest": dict(imbalance_strategy="balanced_subsample"),
    "xgboost": dict(imbalance_strategy="scale_pos_weight"),
}

if __name__ == "__main__":
    models = sys.argv[1:] if len(sys.argv) > 1 else list(BASELINE_CONFIGS.keys())
    for m in models:
        cfg = BASELINE_CONFIGS[m]
        run_single_model(m, f"{m}_baseline", feature_set_name="full_122",
                          preprocessing_variant="standard", notes="Experiment 1 baseline",
                          **cfg)
