"""Phase 4 Experiment 5 — feature importance across all four baseline models.

Loads the already-fitted pipelines (no retraining). Extracts a
model-appropriate importance measure for each:
    - Logistic Regression: |coefficient| on standardized inputs (the
      pipeline's RobustScaler means coefficient magnitude is comparable
      across numeric features; sign is reported separately as direction,
      not folded into the importance/rank).
    - Decision Tree / Random Forest: impurity-based feature_importances_.
    - Random Forest: also permutation importance (PR-AUC scoring), computed
      on the fitted classifier over the already-preprocessed validation
      matrix (not re-run through the full pipeline per permutation, and
      restricted to a random sample of validation rows) for tractability.
    - XGBoost: gain-based importance from the underlying booster.

Writes results/phase_4/feature_importance.csv (model, feature, importance,
rank [, direction for logistic_regression]).

This is model-derived, multivariate importance -- explicitly a different
quantity from Phase 3's univariate point-biserial correlation / mutual
information (reports/phase_3/PHASE_3_REPORT.md §8). No causal language is
used anywhere in the output; see reports/phase_4/FEATURE_IMPORTANCE.md for
the comparison against Phase 3.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from src.ingestion.config import load_config
from src.models import data_utils, results_io

EXPERIMENT_IDS = {
    "logistic_regression": "logistic_regression_baseline",
    "decision_tree": "decision_tree_baseline",
    "random_forest": "random_forest_baseline",
    "xgboost": "xgboost_baseline",
}

PERMUTATION_SAMPLE_SIZE = 10000
PERMUTATION_N_REPEATS = 5
RANDOM_SEED = 42


def _rank_and_format(model_name, feature_names, importances, extra=None):
    df = pd.DataFrame({"model": model_name, "feature": feature_names, "importance": importances})
    if extra is not None:
        for k, v in extra.items():
            df[k] = v
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def logistic_regression_importance(pipe):
    preproc = pipe.named_steps["preprocess"]
    clf = pipe.named_steps["model"]
    feature_names = preproc.get_feature_names_out()
    coefs = clf.coef_.ravel()
    direction = np.where(coefs >= 0, "positive (higher value -> higher predicted risk)",
                          "negative (higher value -> lower predicted risk)")
    df = _rank_and_format("logistic_regression", feature_names, np.abs(coefs),
                           extra={"direction": direction, "raw_coefficient": coefs})
    return df


def tree_importance(model_name, pipe):
    preproc = pipe.named_steps["preprocess"]
    clf = pipe.named_steps["model"]
    feature_names = preproc.get_feature_names_out()
    return _rank_and_format(model_name, feature_names, clf.feature_importances_)


def xgboost_importance(pipe):
    preproc = pipe.named_steps["preprocess"]
    clf = pipe.named_steps["model"]
    feature_names = list(preproc.get_feature_names_out())
    booster = clf.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    # booster feature names are f0, f1, ... in column order
    importances = np.array([gain_scores.get(f"f{i}", 0.0) for i in range(len(feature_names))])
    return _rank_and_format("xgboost", feature_names, importances)


def random_forest_permutation_importance(pipe, X_val, y_val, seed=RANDOM_SEED):
    preproc = pipe.named_steps["preprocess"]
    clf = pipe.named_steps["model"]
    rng = np.random.RandomState(seed)
    n = len(X_val)
    sample_idx = rng.choice(n, size=min(PERMUTATION_SAMPLE_SIZE, n), replace=False)
    X_sample = X_val.iloc[sample_idx]
    y_sample = y_val[sample_idx]
    X_trans = preproc.transform(X_sample)
    feature_names = preproc.get_feature_names_out()
    result = permutation_importance(
        clf, X_trans, y_sample, scoring="average_precision",
        n_repeats=PERMUTATION_N_REPEATS, random_state=seed, n_jobs=2,
    )
    df = pd.DataFrame({
        "model": "random_forest_permutation",
        "feature": feature_names,
        "importance": result.importances_mean,
        "importance_std": result.importances_std,
    })
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    return df


def run():
    cfg = load_config()
    dirs = results_io.phase4_dirs(cfg)

    df = data_utils.load_applicant_features(cfg)
    feature_lists = data_utils.get_baseline_feature_lists(cfg)
    splits = data_utils.load_saved_splits(cfg)
    val_ids = set(splits["internal_val_sk_id_curr"])
    df_val = df[df["sk_id_curr"].isin(val_ids)]
    X_val, y_val = data_utils.get_xy(df_val, feature_lists["all_features"])

    all_dfs = []

    pipe_lr = results_io.load_pipeline(dirs["models"], EXPERIMENT_IDS["logistic_regression"])
    all_dfs.append(logistic_regression_importance(pipe_lr))
    print("Logistic regression importance extracted:", len(all_dfs[-1]), "features")

    pipe_dt = results_io.load_pipeline(dirs["models"], EXPERIMENT_IDS["decision_tree"])
    all_dfs.append(tree_importance("decision_tree", pipe_dt))
    print("Decision tree importance extracted:", len(all_dfs[-1]), "features")

    pipe_rf = results_io.load_pipeline(dirs["models"], EXPERIMENT_IDS["random_forest"])
    all_dfs.append(tree_importance("random_forest", pipe_rf))
    print("Random forest impurity importance extracted:", len(all_dfs[-1]), "features")

    perm_df = random_forest_permutation_importance(pipe_rf, X_val, y_val)
    all_dfs.append(perm_df)
    print("Random forest permutation importance extracted:", len(perm_df), "features")

    pipe_xgb = results_io.load_pipeline(dirs["models"], EXPERIMENT_IDS["xgboost"])
    all_dfs.append(xgboost_importance(pipe_xgb))
    print("XGBoost importance extracted:", len(all_dfs[-1]), "features")

    combined = pd.concat(all_dfs, ignore_index=True, sort=False)
    out_cols = ["model", "feature", "importance", "rank", "direction", "raw_coefficient", "importance_std"]
    for c in out_cols:
        if c not in combined.columns:
            combined[c] = np.nan
    combined = combined[out_cols]
    combined.to_csv(dirs["results"] / "feature_importance.csv", index=False)
    print(f"Wrote {len(combined)} rows to feature_importance.csv")
    return combined


if __name__ == "__main__":
    run()
