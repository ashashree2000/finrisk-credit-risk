"""Phase 4 Experiment / Section 32 — error analysis on the best validation model.

Best-performing validation model per results/phase_4/model_comparison.csv
(ranked by PR-AUC among properly imbalance-handled configurations):
xgboost_baseline. Uses its cached validation predictions (no retraining)
at the selected final operating threshold (0.65, see
src/models/final_model.py for the selection criterion) to split validation
rows into TP/TN/FP/FN, then compares group characteristics across age,
income, ext_source scores, previous-application/bureau/credit-card/
installment history, categorical variables, and missingness level.

All comparisons are descriptive group differences, not causal claims --
consistent with reports/phase_3/PHASE_3_REPORT.md's interpretation rule,
carried forward into Phase 4.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.ingestion.config import load_config
from src.models import data_utils, results_io

EXPERIMENT_ID = "xgboost_baseline"
SELECTED_THRESHOLD = 0.65

PROFILE_NUMERIC_COLS = [
    "age_years", "amt_income_total", "amt_credit", "ext_source_mean",
    "ext_source_1", "ext_source_2", "ext_source_3",
    "bureau_credit_count", "bureau_total_overdue", "bureau_debt_to_credit_ratio",
    "prev_app_count", "prev_refusal_rate",
    "cc_account_count", "cc_avg_utilization",
    "inst_count", "inst_late_payment_ratio", "inst_payment_completion_ratio",
    "days_employed_clean",
]

PROFILE_CATEGORICAL_COLS = [
    "name_contract_type", "code_gender", "flag_own_car", "flag_own_realty",
    "name_income_type", "name_education_type", "name_family_status", "name_housing_type",
]


def outcome_label(y_true, y_pred):
    labels = np.empty(len(y_true), dtype=object)
    labels[(y_true == 1) & (y_pred == 1)] = "TP"
    labels[(y_true == 0) & (y_pred == 0)] = "TN"
    labels[(y_true == 0) & (y_pred == 1)] = "FP"
    labels[(y_true == 1) & (y_pred == 0)] = "FN"
    return labels


def run():
    cfg = load_config()
    dirs = results_io.phase4_dirs(cfg)

    data = results_io.load_val_probs(dirs["models"], EXPERIMENT_ID)
    y_true, y_prob, sk_id_curr = data["y_true"], data["y_prob"], data["sk_id_curr"]
    y_pred = (y_prob >= SELECTED_THRESHOLD).astype(int)
    outcome = outcome_label(y_true, y_pred)

    df_full = data_utils.load_applicant_features(cfg)
    val_df = df_full[df_full["sk_id_curr"].isin(set(sk_id_curr))].copy()
    pred_df = pd.DataFrame({"sk_id_curr": sk_id_curr, "y_true": y_true, "y_prob": y_prob,
                             "y_pred": y_pred, "outcome": outcome})
    merged = val_df.merge(pred_df, on="sk_id_curr", how="inner")
    assert len(merged) == len(pred_df)

    feature_cols = data_utils.get_baseline_feature_lists(cfg)["all_features"]
    merged["n_missing_features"] = merged[feature_cols].isna().sum(axis=1)

    outcome_counts = merged["outcome"].value_counts().to_dict()
    print("Outcome counts at threshold", SELECTED_THRESHOLD, ":", outcome_counts)

    # --- Numeric profile by outcome group ---
    numeric_summary = (
        merged.groupby("outcome")[PROFILE_NUMERIC_COLS + ["n_missing_features"]]
        .mean()
        .T
    )
    numeric_summary = numeric_summary[["TP", "FN", "TN", "FP"]] if all(
        c in numeric_summary.columns for c in ["TP", "FN", "TN", "FP"]
    ) else numeric_summary
    numeric_summary.to_csv(dirs["results"] / "error_analysis_numeric_profile.csv")

    # --- Categorical profile by outcome group (share within each outcome) ---
    cat_rows = []
    for col in PROFILE_CATEGORICAL_COLS:
        ct = pd.crosstab(merged["outcome"], merged[col], normalize="index") * 100
        for outcome_val in ct.index:
            for cat_val in ct.columns:
                cat_rows.append({
                    "feature": col, "category": cat_val, "outcome": outcome_val,
                    "pct_within_outcome": round(ct.loc[outcome_val, cat_val], 3),
                })
    cat_df = pd.DataFrame(cat_rows)
    cat_df.to_csv(dirs["results"] / "error_analysis_categorical_profile.csv", index=False)

    # --- Missingness-level comparison ---
    missingness_summary = merged.groupby("outcome")["n_missing_features"].agg(
        ["mean", "median", "std"]
    )
    missingness_summary.to_csv(dirs["results"] / "error_analysis_missingness_profile.csv")

    # --- No / rare history flags ---
    merged["no_bureau_history"] = merged["bureau_credit_count"] == 0
    merged["no_prev_app_history"] = merged["prev_app_count"] == 0
    merged["no_cc_history"] = merged["cc_account_count"] == 0
    merged["no_inst_history"] = merged["inst_count"] == 0
    history_flags = merged.groupby("outcome")[
        ["no_bureau_history", "no_prev_app_history", "no_cc_history", "no_inst_history"]
    ].mean() * 100
    history_flags.to_csv(dirs["results"] / "error_analysis_history_flags.csv")

    results_io.save_json(
        dirs["results"] / "error_analysis_summary.json",
        {
            "experiment_id": EXPERIMENT_ID,
            "threshold_used": SELECTED_THRESHOLD,
            "outcome_counts": {k: int(v) for k, v in outcome_counts.items()},
            "validation_rows": int(len(merged)),
        },
    )

    print("Numeric profile by outcome:\n", numeric_summary.round(2))
    print("\nHistory-flag prevalence by outcome (%):\n", history_flags.round(2))
    print("\nMissingness by outcome:\n", missingness_summary.round(2))
    return merged


if __name__ == "__main__":
    run()
