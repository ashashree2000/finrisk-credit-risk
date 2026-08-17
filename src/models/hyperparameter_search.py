"""Phase 5 Experiment 11 — controlled XGBoost hyperparameter search.

Reuses `src.models.train_models.get_classifier`/`get_preprocessor` (Phase 4
code, imported not copied) so the search space is defined relative to the
exact Phase 4 baseline configuration. 16 total candidates: candidate 0 is
the exact Phase 4 baseline (n_estimators=300, max_depth=5,
learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
min_child_weight=5, reg_lambda=1.0, gamma=0.0), candidates 1-15 are a
fixed-size random sample (numpy.random.RandomState(42), deterministic
given that seed and the sampling order below -- not a grid search).

Held fixed across all 16 candidates, per the Phase 5 authorization:
    - 122-feature baseline (full_122, unchanged from Phase 4)
    - scale_pos_weight = the value computed from the internal training
      split (same value Phase 4's xgboost_baseline used, 11.3872) -- so
      this experiment isolates hyperparameter effects from imbalance-
      strategy effects, which Experiment 12 covers separately
    - same internal train/validation split as Phase 4
      (data/interim/phase4_splits.json, unchanged, read-only)
    - same preprocessing (native XGBoost NaN handling, ordinal-encoded
      categoricals)
    - random_state=42 passed to every XGBClassifier fit

Run one batch of candidates at a time to respect this environment's
per-command time budget:
    python -m src.models.hyperparameter_search <start_idx> <end_idx>
e.g. `python -m src.models.hyperparameter_search 0 6` runs candidates 0-5.

Writes (idempotent per candidate_id, safe to re-run a batch):
    results/phase_5/hyperparameter_search_results.csv
    results/phase_5/experiment_registry.csv
    data/interim/phase5_models/candidate_<i>_pipeline.joblib
    data/interim/phase5_models/candidate_<i>_val_predictions.npz

Never writes to anything under results/phase_4/, figures/phase_4/,
reports/phase_4/, logs/PHASE_4*, or data/interim/phase4_models/.
"""
from __future__ import annotations

import sys
import time

import numpy as np
from sklearn.pipeline import Pipeline

from src.ingestion.config import load_config
from src.models import data_utils, evaluate, results_io
from src.models.phase5_utils import phase5_dirs
from src.models.train_models import get_classifier, get_preprocessor

RANDOM_SEED = 42
BASELINE_PARAMS = dict(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, gamma=0.0)

SEARCH_SPACE = {
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.03, 0.05, 0.08, 0.1, 0.15],
    "n_estimators": [200, 300, 400, 500],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 5, 10],
    "reg_lambda": [0.5, 1, 2, 5],
    "gamma": [0, 0.1, 0.5],
}
# Fixed order of sampling calls -- this order + RandomState(42) is what
# makes candidate generation deterministic and reproducible.
SAMPLING_ORDER = ["max_depth", "learning_rate", "n_estimators", "subsample",
                   "colsample_bytree", "min_child_weight", "reg_lambda", "gamma"]

N_RANDOM_CANDIDATES = 15

# Phase 4 baseline, re-verified from the live cached prediction file at
# generate_candidates() call time (not hard-coded from memory) -- see
# verify_phase4_baseline().
PHASE4_BASELINE_ROC_AUC = 0.780800
PHASE4_BASELINE_PR_AUC = 0.277417
GENUINE_IMPROVEMENT_DELTA_PR_AUC = 0.003


def generate_candidates() -> list[dict]:
    """Candidate 0 = exact Phase 4 baseline. Candidates 1-15 = deterministic
    random sample from SEARCH_SPACE using RandomState(42)."""
    candidates = [dict(candidate_id=0, is_baseline=True, **BASELINE_PARAMS)]
    rng = np.random.RandomState(RANDOM_SEED)
    for i in range(1, N_RANDOM_CANDIDATES + 1):
        params = {}
        for key in SAMPLING_ORDER:
            choices = SEARCH_SPACE[key]
            idx = rng.randint(0, len(choices))
            params[key] = choices[idx]
        candidates.append(dict(candidate_id=i, is_baseline=False, **params))
    return candidates


def verify_phase4_baseline(cfg) -> dict:
    """Re-derive Phase 4's xgboost_baseline ROC-AUC/PR-AUC from its own cached
    validation predictions -- never trust a hard-coded number for the
    comparison target."""
    from src.models.results_io import phase4_dirs, load_val_probs
    dirs4 = phase4_dirs(cfg)
    data = load_val_probs(dirs4["models"], "xgboost_baseline")
    y_true, y_prob = data["y_true"], data["y_prob"]
    m = evaluate.threshold_independent_metrics(y_true, y_prob)
    return {"roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"]}


def run_batch(start_idx: int, end_idx: int):
    cfg = load_config()
    dirs5 = phase5_dirs(cfg)

    phase4_actual = verify_phase4_baseline(cfg)
    assert abs(phase4_actual["roc_auc"] - PHASE4_BASELINE_ROC_AUC) < 1e-4, phase4_actual
    assert abs(phase4_actual["pr_auc"] - PHASE4_BASELINE_PR_AUC) < 1e-4, phase4_actual
    print(f"Verified Phase 4 baseline from its own cached predictions: "
          f"ROC-AUC={phase4_actual['roc_auc']:.6f} PR-AUC={phase4_actual['pr_auc']:.6f}")

    candidates = generate_candidates()
    batch = candidates[start_idx:end_idx]
    print(f"Running candidates {start_idx}-{end_idx - 1} of {len(candidates)} total: "
          f"{[c['candidate_id'] for c in batch]}")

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
    print(f"scale_pos_weight (computed from internal training split): {scale_pos_weight:.6f} "
          f"({(y_train == 0).sum()} negative / {(y_train == 1).sum()} positive)")

    results_rows = []
    for cand in batch:
        cid = cand["candidate_id"]
        experiment_id = f"candidate_{cid}"
        params = {k: cand[k] for k in SAMPLING_ORDER}

        t0 = time.time()
        preprocessor = get_preprocessor("xgboost", feature_lists)
        classifier = get_classifier("xgboost", "scale_pos_weight", RANDOM_SEED,
                                     scale_pos_weight=scale_pos_weight, **params)
        pipe = Pipeline([("preprocess", preprocessor), ("model", classifier)])
        pipe.fit(X_train, y_train)
        train_time_s = round(time.time() - t0, 2)

        y_prob = pipe.predict_proba(X_val)[:, 1]
        metrics = evaluate.full_metrics_at_threshold(y_val, y_prob, threshold=0.5)

        results_io.save_pipeline(dirs5["models"], experiment_id, pipe)
        results_io.save_val_probs(dirs5["models"], experiment_id, y_val, y_prob,
                                   sk_id_curr=df_val["sk_id_curr"].to_numpy())

        delta_pr_auc = round(metrics["pr_auc"] - phase4_actual["pr_auc"], 6)
        delta_roc_auc = round(metrics["roc_auc"] - phase4_actual["roc_auc"], 6)
        genuine_improvement = bool(delta_pr_auc >= GENUINE_IMPROVEMENT_DELTA_PR_AUC)

        row = {
            "candidate_id": cid,
            "experiment_id": experiment_id,
            "is_baseline": cand["is_baseline"],
            "feature_set": "full_122",
            "imbalance_strategy": "scale_pos_weight",
            "scale_pos_weight_used": round(scale_pos_weight, 6),
            "random_seed": RANDOM_SEED,
            "train_rows": int(len(X_train)),
            "validation_rows": int(len(X_val)),
            "feature_count": int(len(feature_cols)),
            **params,
            "train_time_s": train_time_s,
            "threshold": 0.5,
            "roc_auc": round(metrics["roc_auc"], 6),
            "pr_auc": round(metrics["pr_auc"], 6),
            "precision": round(metrics["precision"], 6),
            "recall": round(metrics["recall"], 6),
            "f1": round(metrics["f1"], 6),
            "accuracy": round(metrics["accuracy"], 6),
            "tp": metrics["tp"], "tn": metrics["tn"], "fp": metrics["fp"], "fn": metrics["fn"],
            "delta_pr_auc_vs_phase4_baseline": delta_pr_auc,
            "delta_roc_auc_vs_phase4_baseline": delta_roc_auc,
            "genuine_improvement_ge_0.003_pr_auc": genuine_improvement,
            "status": "completed",
        }
        results_rows.append(row)
        print(f"[candidate_{cid}] {train_time_s}s | params={params} | "
              f"ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
              f"(delta PR-AUC={delta_pr_auc:+.4f}) genuine_improvement={genuine_improvement}")

    results_io.append_rows(dirs5["results"] / "hyperparameter_search_results.csv",
                            results_rows, key_col="candidate_id")
    registry_rows = [{"experiment_id": r["experiment_id"], "model": "xgboost",
                       "feature_set": r["feature_set"], "preprocessing_variant": "standard",
                       "imbalance_strategy": r["imbalance_strategy"], "random_seed": r["random_seed"],
                       "train_rows": r["train_rows"], "validation_rows": r["validation_rows"],
                       "feature_count": r["feature_count"], "threshold": r["threshold"],
                       "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"], "precision": r["precision"],
                       "recall": r["recall"], "f1": r["f1"], "accuracy": r["accuracy"],
                       "tp": r["tp"], "tn": r["tn"], "fp": r["fp"], "fn": r["fn"],
                       "status": r["status"], "notes": f"Experiment 11 candidate {r['candidate_id']}"}
                      for r in results_rows]
    results_io.append_rows(dirs5["results"] / "experiment_registry.csv",
                            registry_rows, key_col="experiment_id")
    return results_rows


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    end = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    run_batch(start, end)
