"""Phase 4 — build and train the four baseline model pipelines.

Each model gets its own leakage-safe sklearn Pipeline (preprocessor +
classifier), fit ONLY on the internal-training split produced by
`src.models.data_utils.make_splits`. Run one model at a time from the
command line (`python -m src.models.train_models <model_name> [variant]`)
to stay within this environment's per-command time budget; artifacts
(fitted pipeline, validation predictions) are written to
`data/interim/phase4_models/` and a row is appended to
`results/phase_4/model_comparison.csv` and
`results/phase_4/experiment_registry.csv` so downstream scripts (run as
separate processes) can pick up the results without retraining.
"""
from __future__ import annotations

import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.ingestion.config import load_config
from src.models import data_utils, preprocessing, evaluate, results_io

RANDOM_SEED = 42


def get_classifier(model_name: str, imbalance_strategy: str, seed: int = RANDOM_SEED,
                    scale_pos_weight: float | None = None, **overrides):
    if model_name == "logistic_regression":
        class_weight = "balanced" if imbalance_strategy == "balanced" else None
        params = dict(max_iter=500, solver="lbfgs", C=0.5, class_weight=class_weight, random_state=seed)
        params.update(overrides)
        return LogisticRegression(**params)

    if model_name == "decision_tree":
        class_weight = "balanced" if imbalance_strategy == "balanced" else None
        params = dict(max_depth=8, min_samples_leaf=200, min_samples_split=400,
                       class_weight=class_weight, random_state=seed)
        params.update(overrides)
        return DecisionTreeClassifier(**params)

    if model_name == "random_forest":
        class_weight = "balanced_subsample" if imbalance_strategy == "balanced_subsample" else None
        params = dict(n_estimators=200, max_depth=12, min_samples_leaf=25, max_features="sqrt",
                       class_weight=class_weight, random_state=seed, n_jobs=4)
        params.update(overrides)
        return RandomForestClassifier(**params)

    if model_name == "xgboost":
        import xgboost as xgb
        spw = scale_pos_weight if imbalance_strategy == "scale_pos_weight" else 1.0
        params = dict(n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
                       colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, gamma=0.0,
                       scale_pos_weight=spw, random_state=seed, n_jobs=4, tree_method="hist",
                       eval_metric="aucpr")
        params.update(overrides)
        return xgb.XGBClassifier(**params)

    raise ValueError(f"unknown model_name {model_name}")


def get_preprocessor(model_name: str, feature_lists: dict, preprocessing_variant: str = "standard",
                      winsorize_features=None):
    numeric = feature_lists["numeric_features"]
    categorical = feature_lists["categorical_features"]
    skewed = feature_lists["transformation_flagged"]

    if model_name == "logistic_regression":
        if preprocessing_variant == "no_log_no_cap":
            skewed_use = []
        else:
            skewed_use = skewed
        return preprocessing.build_logreg_preprocessor(
            numeric, categorical, skewed_use, winsorize_features=winsorize_features
        )
    if model_name in ("decision_tree", "random_forest"):
        return preprocessing.build_tree_preprocessor(numeric, categorical)
    if model_name == "xgboost":
        return preprocessing.build_xgboost_preprocessor(numeric, categorical)
    raise ValueError(f"unknown model_name {model_name}")


def run_single_model(model_name: str, experiment_id: str, feature_set_name: str = "full_122",
                      preprocessing_variant: str = "standard", imbalance_strategy: str = "balanced",
                      feature_cols_override=None, winsorize_features=None, seed: int = RANDOM_SEED,
                      classifier_overrides: dict | None = None, notes: str = "") -> dict:
    cfg = load_config()
    dirs = results_io.phase4_dirs(cfg)
    classifier_overrides = classifier_overrides or {}

    t0 = time.time()
    df = data_utils.load_applicant_features(cfg)
    feature_lists = data_utils.get_baseline_feature_lists(cfg)
    splits = data_utils.load_saved_splits(cfg)

    feature_cols = feature_cols_override if feature_cols_override is not None else feature_lists["all_features"]
    # feature_lists for preprocessing must reflect the actual columns being used
    active_lists = {
        "numeric_features": [c for c in feature_lists["numeric_features"] if c in feature_cols],
        "categorical_features": [c for c in feature_lists["categorical_features"] if c in feature_cols],
        "transformation_flagged": [c for c in feature_lists["transformation_flagged"] if c in feature_cols],
    }

    train_ids = set(splits["internal_train_sk_id_curr"])
    val_ids = set(splits["internal_val_sk_id_curr"])
    df_train = df[df["sk_id_curr"].isin(train_ids)]
    df_val = df[df["sk_id_curr"].isin(val_ids)]

    X_train, y_train = data_utils.get_xy(df_train, feature_cols)
    X_val, y_val = data_utils.get_xy(df_val, feature_cols)

    scale_pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    preprocessor = get_preprocessor(model_name, active_lists, preprocessing_variant, winsorize_features)
    classifier = get_classifier(model_name, imbalance_strategy, seed, scale_pos_weight, **classifier_overrides)
    pipe = Pipeline([("preprocess", preprocessor), ("model", classifier)])

    pipe.fit(X_train, y_train)
    train_time_s = round(time.time() - t0, 2)

    y_prob = pipe.predict_proba(X_val)[:, 1]
    metrics = evaluate.full_metrics_at_threshold(y_val, y_prob, threshold=0.5)

    results_io.save_pipeline(dirs["models"], experiment_id, pipe)
    results_io.save_val_probs(dirs["models"], experiment_id, y_val, y_prob,
                               sk_id_curr=df_val["sk_id_curr"].to_numpy())

    row = {
        "experiment_id": experiment_id,
        "model": model_name,
        "feature_set": feature_set_name,
        "preprocessing_variant": preprocessing_variant,
        "imbalance_strategy": imbalance_strategy,
        "random_seed": seed,
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "feature_count": int(len(feature_cols)),
        "train_time_s": train_time_s,
        "threshold": 0.5,
        "roc_auc": round(metrics["roc_auc"], 6),
        "pr_auc": round(metrics["pr_auc"], 6),
        "precision": round(metrics["precision"], 6),
        "recall": round(metrics["recall"], 6),
        "f1": round(metrics["f1"], 6),
        "accuracy": round(metrics["accuracy"], 6),
        "tp": metrics["tp"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
        "status": "completed",
        "notes": notes,
    }

    results_io.append_rows(dirs["results"] / "model_comparison.csv", [row], key_col="experiment_id")
    registry_row = dict(row)
    results_io.append_rows(dirs["results"] / "experiment_registry.csv", [registry_row], key_col="experiment_id")

    print(f"[{experiment_id}] trained in {train_time_s}s | "
          f"ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
          f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
          f"Acc={metrics['accuracy']:.4f}")
    return row


if __name__ == "__main__":
    model_name = sys.argv[1] if len(sys.argv) > 1 else "logistic_regression"
    experiment_id = sys.argv[2] if len(sys.argv) > 2 else f"{model_name}_baseline"
    run_single_model(model_name, experiment_id)
