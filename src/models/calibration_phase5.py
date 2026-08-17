"""Phase 5 Experiment 13 — leakage-safe calibration of the strongest XGBoost candidates.

Calibration protocol (documented explicitly, per the Phase 5 authorization):

1. Candidates calibrated: the Phase 4 baseline (`candidate_0` hyperparameters,
   an exact reproduction of `xgboost_baseline`) and `candidate_15`
   (Experiment 11's top point-estimate candidate -- included for
   completeness/transparency even though Experiment 11's bootstrap test
   found only marginal, non-robust evidence of improvement; NOT treated as
   a confirmed replacement, see `HYPERPARAMETER_SEARCH.md`).
2. For each candidate, `sklearn.calibration.CalibratedClassifierCV` wraps
   the full `Pipeline` (preprocessing + XGBoost) as its base estimator,
   with `cv=5` (an *integer*, not `"prefit"` and not the validation set).
   This means: `CalibratedClassifierCV.fit(X_train, y_train)` internally
   splits the **246,008-row internal training set only** into 5 folds,
   fits the full pipeline (preprocessing refit fresh each fold, exactly as
   every other Phase 4/5 script requires) on 4/5 of the training folds,
   and fits the calibrator (sigmoid or isotonic) on the held-out 1/5
   training fold's predictions -- repeated 5 times and averaged. **The
   61,503-row internal validation set is never seen by any part of this
   fitting process.**
3. Evaluation (Brier score, calibration curve, ROC-AUC, PR-AUC) is then
   computed by calling `.predict_proba()` on the untouched internal
   validation set -- the first and only time validation rows are used in
   this experiment, and strictly for scoring, never for fitting anything.
4. This directly satisfies the explicit constraint: a calibrator is never
   fit on validation predictions and then evaluated against those same
   validation predictions -- the calibrator only ever sees training-fold
   data, and validation is scored exactly once, after all fitting is done.
5. Both `method='sigmoid'` (Platt scaling -- assumes a roughly logistic
   miscalibration shape, appropriate for any base classifier) and
   `method='isotonic'` (a free-form monotonic fit -- more flexible but
   needs more data per bin to avoid overfitting) are run and compared;
   both are methodologically valid choices here given the training fold
   sizes involved (~196,806 rows per fold), so both are reported rather
   than pre-selecting one.

Run one (candidate, method) pair per invocation to respect this
environment's time budget:
    python -m src.models.calibration_phase5 <candidate_id> <method>
e.g. `python -m src.models.calibration_phase5 0 sigmoid`

Writes (idempotent per row key):
    results/phase_5/calibration_results.csv
    data/interim/phase5_models/calibrated_<candidate_id>_<method>_val_predictions.npz

Never writes to anything under results/phase_4/, figures/phase_4/,
reports/phase_4/, logs/PHASE_4*, or data/interim/phase4_models/.
"""
from __future__ import annotations

import sys
import time

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import Pipeline

from src.ingestion.config import load_config
from src.models import data_utils, evaluate, results_io
from src.models.hyperparameter_search import generate_candidates
from src.models.phase5_utils import phase5_dirs
from src.models.train_models import get_classifier, get_preprocessor

RANDOM_SEED = 42
CV_FOLDS = 5


def run_one(candidate_id: int, method: str):
    assert method in ("sigmoid", "isotonic")
    cfg = load_config()
    dirs5 = phase5_dirs(cfg)

    candidates = generate_candidates()
    cand = next(c for c in candidates if c["candidate_id"] == candidate_id)
    params = {k: cand[k] for k in ["max_depth", "learning_rate", "n_estimators", "subsample",
                                    "colsample_bytree", "min_child_weight", "reg_lambda", "gamma"]}

    df = data_utils.load_applicant_features(cfg)
    feature_lists = data_utils.get_baseline_feature_lists(cfg)
    splits = data_utils.load_saved_splits(cfg)
    feature_cols = feature_lists["all_features"]

    train_ids = set(splits["internal_train_sk_id_curr"])
    val_ids = set(splits["internal_val_sk_id_curr"])
    df_train = df[df["sk_id_curr"].isin(train_ids)]
    df_val = df[df["sk_id_curr"].isin(val_ids)]
    X_train, y_train = data_utils.get_xy(df_train, feature_cols)
    X_val, y_val = data_utils.get_xy(df_val, feature_cols)

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    preprocessor = get_preprocessor("xgboost", feature_lists)
    classifier = get_classifier("xgboost", "scale_pos_weight", RANDOM_SEED,
                                 scale_pos_weight=scale_pos_weight, **params)
    base_pipe = Pipeline([("preprocess", preprocessor), ("model", classifier)])

    t0 = time.time()
    calibrated = CalibratedClassifierCV(base_pipe, method=method, cv=CV_FOLDS)
    calibrated.fit(X_train, y_train)  # internal-training rows ONLY -- validation never touched here
    fit_time_s = round(time.time() - t0, 2)

    # --- Uncalibrated reference: same hyperparameters, single fit on the same
    # training rows, no CV/calibration -- lets us isolate calibration's effect
    # from any fold-averaging effect of CalibratedClassifierCV itself. ---
    t1 = time.time()
    uncal_preprocessor = get_preprocessor("xgboost", feature_lists)
    uncal_classifier = get_classifier("xgboost", "scale_pos_weight", RANDOM_SEED,
                                       scale_pos_weight=scale_pos_weight, **params)
    uncal_pipe = Pipeline([("preprocess", uncal_preprocessor), ("model", uncal_classifier)])
    uncal_pipe.fit(X_train, y_train)
    uncal_fit_time_s = round(time.time() - t1, 2)

    y_prob_cal = calibrated.predict_proba(X_val)[:, 1]
    y_prob_uncal = uncal_pipe.predict_proba(X_val)[:, 1]

    metrics_cal = evaluate.threshold_independent_metrics(y_val, y_prob_cal)
    metrics_uncal = evaluate.threshold_independent_metrics(y_val, y_prob_uncal)
    brier_cal = brier_score_loss(y_val, y_prob_cal)
    brier_uncal = brier_score_loss(y_val, y_prob_uncal)

    experiment_id = f"calibrated_{candidate_id}_{method}"
    results_io.save_val_probs(dirs5["models"], experiment_id, y_val, y_prob_cal,
                               sk_id_curr=df_val["sk_id_curr"].to_numpy())
    if method == "sigmoid":  # save the uncalibrated reference once per candidate, not twice
        results_io.save_val_probs(dirs5["models"], f"uncalibrated_{candidate_id}", y_val, y_prob_uncal,
                                   sk_id_curr=df_val["sk_id_curr"].to_numpy())

    row = {
        "experiment_id": experiment_id,
        "candidate_id": candidate_id,
        "is_baseline": bool(cand["is_baseline"]),
        "method": method,
        "cv_folds": CV_FOLDS,
        "random_seed": RANDOM_SEED,
        "train_rows_used_for_fitting": int(len(X_train)),
        "validation_rows_used_for_scoring_only": int(len(X_val)),
        "fit_time_s_calibrated": fit_time_s,
        "fit_time_s_uncalibrated_reference": uncal_fit_time_s,
        "brier_score_uncalibrated": round(brier_uncal, 6),
        "brier_score_calibrated": round(brier_cal, 6),
        "brier_improvement": round(brier_uncal - brier_cal, 6),
        "roc_auc_uncalibrated": round(metrics_uncal["roc_auc"], 6),
        "roc_auc_calibrated": round(metrics_cal["roc_auc"], 6),
        "pr_auc_uncalibrated": round(metrics_uncal["pr_auc"], 6),
        "pr_auc_calibrated": round(metrics_cal["pr_auc"], 6),
        "status": "completed",
    }
    results_io.append_rows(dirs5["results"] / "calibration_results.csv", [row], key_col="experiment_id")
    return row


if __name__ == "__main__":
    candidate_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    method = sys.argv[2] if len(sys.argv) > 2 else "sigmoid"
    r = run_one(candidate_id, method)
    print(f"[calibrated_{candidate_id}_{method}] fit={r['fit_time_s_calibrated']}s | "
          f"Brier uncal={r['brier_score_uncalibrated']:.5f} cal={r['brier_score_calibrated']:.5f} "
          f"(improvement={r['brier_improvement']:+.5f}) | "
          f"ROC-AUC uncal={r['roc_auc_uncalibrated']:.4f} cal={r['roc_auc_calibrated']:.4f} | "
          f"PR-AUC uncal={r['pr_auc_uncalibrated']:.4f} cal={r['pr_auc_calibrated']:.4f}")
