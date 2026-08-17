"""Phase 4 Experiment 8 — outlier-treatment ablation for Logistic Regression.

Focus feature: amt_income_total (Phase 3's strongest data-quality-anomaly
candidate: max = 117,000,000 vs. p99.9 = 900,000, skewness 403.6 -- see
reports/phase_3/OUTLIER_ANALYSIS.md).

Two variants, both Logistic Regression, both trained/evaluated identically
otherwise (same 122 features, same class_weight='balanced', same seed):

    A "raw": amt_income_total gets median imputation + RobustScaler only --
        no log1p, no capping. All other 17 Phase-3-flagged skewed features
        keep their standard log1p+scale treatment (unchanged from the
        Experiment 1 baseline) so this isolates amt_income_total
        specifically rather than changing every skewed feature at once.

    B "capped": amt_income_total gets a train-fitted [1,99] percentile
        winsorization (learned only from the internal training split, via
        `src.models.preprocessing.Winsorizer`) followed by log1p and
        RobustScaler -- the treatment reports/phase_3/PREPROCESSING_PLAN.md
        recommended for this specific feature.

Neither variant touches the stored applicant_features table -- both
transforms are fit-then-applied entirely inside the sklearn Pipeline on
the internal training split only.
"""
from __future__ import annotations

import time

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.ingestion.config import load_config
from src.models import data_utils, evaluate, preprocessing, results_io

RANDOM_SEED = 42
FOCUS_FEATURE = "amt_income_total"


def build_variant_pipeline(feature_lists, variant: str, seed: int = RANDOM_SEED):
    numeric = feature_lists["numeric_features"]
    categorical = feature_lists["categorical_features"]
    skewed = feature_lists["transformation_flagged"]

    if variant == "raw":
        skewed_use = [c for c in skewed if c != FOCUS_FEATURE]
        winsorize_features = None
    elif variant == "capped":
        skewed_use = skewed  # amt_income_total stays in the log1p set
        winsorize_features = [FOCUS_FEATURE]
    else:
        raise ValueError(variant)

    preproc = preprocessing.build_logreg_preprocessor(
        numeric, categorical, skewed_use, winsorize_features=winsorize_features
    )
    clf = LogisticRegression(max_iter=500, solver="lbfgs", C=0.5, class_weight="balanced",
                              random_state=seed)
    return Pipeline([("preprocess", preproc), ("model", clf)])


def run_variant(variant: str):
    cfg = load_config()
    dirs = results_io.phase4_dirs(cfg)

    t0 = time.time()
    df = data_utils.load_applicant_features(cfg)
    feature_lists = data_utils.get_baseline_feature_lists(cfg)
    splits = data_utils.load_saved_splits(cfg)

    train_ids = set(splits["internal_train_sk_id_curr"])
    val_ids = set(splits["internal_val_sk_id_curr"])
    df_train = df[df["sk_id_curr"].isin(train_ids)]
    df_val = df[df["sk_id_curr"].isin(val_ids)]

    X_train, y_train = data_utils.get_xy(df_train, feature_lists["all_features"])
    X_val, y_val = data_utils.get_xy(df_val, feature_lists["all_features"])

    pipe = build_variant_pipeline(feature_lists, variant)
    pipe.fit(X_train, y_train)
    train_time_s = round(time.time() - t0, 2)

    y_prob = pipe.predict_proba(X_val)[:, 1]
    metrics = evaluate.full_metrics_at_threshold(y_val, y_prob, threshold=0.5)

    experiment_id = f"logistic_regression_outlier_{variant}"
    results_io.save_pipeline(dirs["models"], experiment_id, pipe)
    results_io.save_val_probs(dirs["models"], experiment_id, y_val, y_prob,
                               sk_id_curr=df_val["sk_id_curr"].to_numpy())

    row = {
        "experiment_id": experiment_id,
        "model": "logistic_regression",
        "feature_set": "full_122",
        "preprocessing_variant": f"outlier_{variant}_amt_income_total",
        "imbalance_strategy": "balanced",
        "random_seed": RANDOM_SEED,
        "train_rows": int(len(X_train)),
        "validation_rows": int(len(X_val)),
        "feature_count": int(len(feature_lists["all_features"])),
        "train_time_s": train_time_s,
        "threshold": 0.5,
        "roc_auc": round(metrics["roc_auc"], 6),
        "pr_auc": round(metrics["pr_auc"], 6),
        "precision": round(metrics["precision"], 6),
        "recall": round(metrics["recall"], 6),
        "f1": round(metrics["f1"], 6),
        "accuracy": round(metrics["accuracy"], 6),
        "tp": metrics["tp"], "tn": metrics["tn"], "fp": metrics["fp"], "fn": metrics["fn"],
        "status": "completed",
        "notes": f"Experiment 8: outlier-treatment ablation, amt_income_total, variant={variant}",
    }
    results_io.append_rows(dirs["results"] / "model_comparison.csv", [row], key_col="experiment_id")
    results_io.append_rows(dirs["results"] / "experiment_registry.csv", [row], key_col="experiment_id")
    print(f"[{experiment_id}] ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
          f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}")
    return row


if __name__ == "__main__":
    run_variant("raw")
    run_variant("capped")
