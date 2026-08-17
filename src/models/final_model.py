"""Phase 4 — final model selection record, refit, and held-out test prediction.

Final model selection (from results/phase_4/model_comparison.csv,
threshold_metrics.csv, feature_importance.csv, calibration_results.json,
and the ablation results -- decided using validation data only, documented
in reports/phase_4/PHASE_4_REPORT.md §16-17):

    Model family: XGBoost
    Feature set: full 122-feature baseline (the count-family ablation,
        Experiment 7, showed the reduced 117-feature set performs
        statistically indistinguishably -- PR-AUC 0.2779 vs. 0.2774,
        ROC-AUC 0.7810 vs. 0.7808 -- so there is no performance
        justification to drop features Phase 3 explicitly said not to
        drop without one; the full set is kept as the more conservative,
        maximally-informative choice)
    Preprocessing: "standard" (no numeric imputation -- native XGBoost
        missing-value handling; ordinal-encoded categoricals)
    Imbalance strategy: scale_pos_weight = negative_count / positive_count,
        computed from the internal training split (Experiment 9 showed the
        unweighted variant has marginally higher PR-AUC/ROC-AUC but is
        operationally unusable at any reasonable threshold -- recall 0.049
        at threshold 0.5 -- so the weighted variant is selected)
    Hyperparameters: n_estimators=300, max_depth=5, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        reg_lambda=1.0, gamma=0.0 (unchanged from the Experiment 1 baseline
        -- no separate hyperparameter search was run, per the project's
        "no massive grid search" constraint)
    Threshold: 0.65, selected by the maximum-F1 criterion on the validation
        threshold sweep (results/phase_4/threshold_metrics.csv):
        F1=0.3306 at threshold=0.65 (precision=0.257, recall=0.463), the
        highest F1 among all 19 swept thresholds for this model. This is a
        statistical criterion, not a business/cost-based one -- no
        monetary false-positive/false-negative costs were assumed or
        invented, per project rule.

This module performs the refit-on-all-labeled-data step ONLY -- it must
not be run until model/threshold selection above is finalized (it is, as
of this file).
"""
from __future__ import annotations

import time

from sklearn.pipeline import Pipeline

from src.ingestion.config import load_config
from src.models import data_utils, preprocessing, results_io
from src.models.train_models import get_classifier

FINAL_MODEL_NAME = "xgboost"
FINAL_FEATURE_SET = "full_122"
FINAL_PREPROCESSING_VARIANT = "standard"
FINAL_IMBALANCE_STRATEGY = "scale_pos_weight"
FINAL_THRESHOLD = 0.65
FINAL_THRESHOLD_CRITERION = "maximum F1 on validation threshold sweep"
RANDOM_SEED = 42


def refit_and_predict():
    cfg = load_config()
    dirs = results_io.phase4_dirs(cfg)

    df = data_utils.load_applicant_features(cfg)
    feature_lists = data_utils.get_baseline_feature_lists(cfg)
    feature_cols = feature_lists["all_features"]

    df_train_all = df[df["is_train"] == 1]
    df_test = df[df["is_train"] == 0]
    assert len(df_train_all) == 307511, len(df_train_all)
    assert len(df_test) == 48744, len(df_test)
    assert df_test["target"].isna().all(), "held-out test rows must have null target"

    X_train_all, y_train_all = data_utils.get_xy(df_train_all, feature_cols)
    X_test = df_test[feature_cols].copy()

    scale_pos_weight = float((y_train_all == 0).sum() / max((y_train_all == 1).sum(), 1))

    preprocessor = preprocessing.build_xgboost_preprocessor(
        feature_lists["numeric_features"], feature_lists["categorical_features"]
    )
    classifier = get_classifier(FINAL_MODEL_NAME, FINAL_IMBALANCE_STRATEGY, RANDOM_SEED,
                                 scale_pos_weight=scale_pos_weight)
    pipe = Pipeline([("preprocess", preprocessor), ("model", classifier)])

    t0 = time.time()
    pipe.fit(X_train_all, y_train_all)
    fit_time_s = round(time.time() - t0, 2)
    print(f"Final model refit on {len(X_train_all)} rows in {fit_time_s}s "
          f"(scale_pos_weight={scale_pos_weight:.4f})")

    test_prob = pipe.predict_proba(X_test)[:, 1]
    test_pred_class = (test_prob >= FINAL_THRESHOLD).astype(int)

    out = df_test[["sk_id_curr"]].copy()
    out["predicted_probability"] = test_prob
    out["predicted_class"] = test_pred_class
    out_path = dirs["results"] / "final_test_predictions.csv"
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} predictions to {out_path}")
    print(f"Predicted-positive rate on held-out test set: {test_pred_class.mean():.4%} "
          f"(for reference only -- NOT a validated metric, true labels unavailable)")

    results_io.save_pipeline(dirs["models"], "final_model_refit_all_train", pipe)

    selection_record = {
        "model": FINAL_MODEL_NAME,
        "feature_set": FINAL_FEATURE_SET,
        "feature_count": len(feature_cols),
        "preprocessing_variant": FINAL_PREPROCESSING_VARIANT,
        "imbalance_strategy": FINAL_IMBALANCE_STRATEGY,
        "scale_pos_weight_used": scale_pos_weight,
        "threshold": FINAL_THRESHOLD,
        "threshold_criterion": FINAL_THRESHOLD_CRITERION,
        "random_seed": RANDOM_SEED,
        "refit_train_rows": int(len(X_train_all)),
        "refit_time_s": fit_time_s,
        "held_out_test_rows": int(len(X_test)),
        "predicted_positive_rate_on_test": float(test_pred_class.mean()),
        "test_metrics_computed": False,
        "test_metrics_note": ("Held-out test set has no TARGET column populated (verified null "
                               "for all 48,744 rows) -- no accuracy/precision/recall/F1/ROC-AUC/"
                               "PR-AUC was or could be computed against it, per project rule."),
    }
    results_io.save_json(dirs["results"] / "final_model_selection.json", selection_record)
    return selection_record


if __name__ == "__main__":
    refit_and_predict()
