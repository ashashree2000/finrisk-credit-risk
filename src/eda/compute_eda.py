"""Phase 3 — EDA & statistical diagnostics on applicant_features.

Loads the Phase-2 analytical table (356,255 rows x 125 columns) once into
pandas and runs every numerical analysis required by the Phase 3 spec:
sanity checks, target analysis, univariate statistics, missingness
analysis, target-vs-feature comparison, correlation/redundancy, outlier
analysis, univariate association-with-target proxies, and the
bureau_balance SAFE-vs-ABLATION comparison. Nothing here trains a
predictive model (no LogReg/Tree/RF/XGBoost) — sklearn's
`mutual_info_classif` is used only as a standard univariate-association
diagnostic, explicitly labeled as such, not as model feature importance.

Writes:
    data/interim/phase3_eda_summary.json
    data/interim/feature_statistics.csv
    data/interim/correlation_matrix.csv
    data/interim/missingness_summary.csv

Run with: python -m src.eda.compute_eda   (from the project root)
"""
from __future__ import annotations

import json
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

from src.ingestion.config import load_config
from src.ingestion.db_utils import get_duckdb_connection
from src.ingestion.logging_utils import get_logger

warnings.filterwarnings("ignore", category=RuntimeWarning)

KEY_COLUMN = "sk_id_curr"
LABEL_COLUMN = "target"
SPLIT_COLUMN = "is_train"
CATEGORICAL_COLUMNS = [
    "name_contract_type", "code_gender", "flag_own_car", "flag_own_realty",
    "name_income_type", "name_education_type", "name_family_status", "name_housing_type",
]

# Columns that can legitimately be negative (day-offsets, deltas). Everything
# not in this list is expected to be >= 0 for the "negative %" diagnostic.
CAN_BE_NEGATIVE = {
    "days_employed_clean", "days_registration", "days_id_publish", "days_last_phone_change",
    "bureau_most_recent_credit_days", "bureau_oldest_credit_days",
    "prev_most_recent_days", "inst_avg_payment_delay", "inst_max_payment_delay",
    "inst_most_recent_delay", "bureau_avg_credit_duration_days",
}

BUREAU_BALANCE_PAIRS = [
    ("bb_months_observed_safe", "bb_months_observed_ablation"),
    ("bb_dpd_months_count_safe", "bb_dpd_months_count_ablation"),
    ("bb_severe_dpd_months_count_safe", "bb_severe_dpd_months_count_ablation"),
    ("bb_dpd_ratio_safe", "bb_dpd_ratio_ablation"),
    ("bb_max_status_severity_safe", "bb_max_status_severity_ablation"),
]

PHASE2_FLAGGED_REDUNDANT_GROUPS = [
    ["ext_source_1", "ext_source_2", "ext_source_3", "ext_source_mean"],
    ["credit_to_income_ratio", "annuity_to_income_ratio"],
    ["inst_late_payment_count", "inst_late_payment_ratio", "inst_underpayment_count", "inst_underpayment_ratio"],
]


def load_dataframe(cfg) -> pd.DataFrame:
    con = get_duckdb_connection(cfg)
    df = con.execute("SELECT * FROM applicant_features").df()
    con.close()
    return df


def get_numeric_columns(df: pd.DataFrame) -> list[str]:
    exclude = {KEY_COLUMN, LABEL_COLUMN, SPLIT_COLUMN, *CATEGORICAL_COLUMNS}
    return [c for c in df.columns if c not in exclude]


# -----------------------------------------------------------------------------
# PART 1 — Dataset sanity check
# -----------------------------------------------------------------------------
def sanity_checks(df: pd.DataFrame, numeric_cols: list[str]) -> dict:
    row_count = len(df)
    unique_ids = df[KEY_COLUMN].nunique()
    train_count = int((df[SPLIT_COLUMN] == True).sum())  # noqa: E712
    test_count = int((df[SPLIT_COLUMN] == False).sum())  # noqa: E712
    target_counts = df.loc[df[SPLIT_COLUMN] == True, LABEL_COLUMN].value_counts(dropna=False).to_dict()

    numeric_df = df[numeric_cols]
    n_infinite = int(np.isinf(numeric_df.select_dtypes(include=[np.number])).sum().sum())

    n_missing_total = int(df.isna().sum().sum())
    cols_with_missing = int((df.isna().sum() > 0).sum())

    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    near_constant_cols = []
    for c in numeric_cols + CATEGORICAL_COLUMNS:
        vc = df[c].value_counts(normalize=True, dropna=True)
        if len(vc) > 1 and vc.iloc[0] >= 0.99:
            near_constant_cols.append({"column": c, "dominant_value_share": round(float(vc.iloc[0]), 4)})

    # duplicate feature columns: identical values (NaN-aware) across two columns
    dup_feature_pairs = []
    numeric_only = df[numeric_cols].select_dtypes(include=[np.number])
    # hash each column (values as bytes, NaN normalized) to find candidates cheaply first
    col_hashes = {}
    for c in numeric_only.columns:
        h = pd.util.hash_pandas_object(numeric_only[c].fillna(np.float64("nan")), index=False).sum()
        col_hashes.setdefault(h, []).append(c)
    for h, cols in col_hashes.items():
        if len(cols) > 1:
            # confirm exact equality (hash collisions are possible but rare)
            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    a, b = cols[i], cols[j]
                    if numeric_only[a].equals(numeric_only[b]):
                        dup_feature_pairs.append([a, b])

    duplicate_rows = int(df.drop(columns=[KEY_COLUMN]).duplicated().sum())

    return {
        "row_count": row_count,
        "unique_sk_id_curr": int(unique_ids),
        "grain_ok": row_count == unique_ids,
        "train_count": train_count,
        "test_count": test_count,
        "train_plus_test_ok": (train_count + test_count) == row_count,
        "target_distribution_train": {str(k): int(v) for k, v in target_counts.items()},
        "numeric_feature_count": len(numeric_cols),
        "categorical_feature_count": len(CATEGORICAL_COLUMNS),
        "total_columns": len(df.columns),
        "infinite_value_count": n_infinite,
        "total_missing_cells": n_missing_total,
        "columns_with_any_missing": cols_with_missing,
        "constant_columns": constant_cols,
        "near_constant_columns": near_constant_cols,
        "duplicate_feature_column_pairs": dup_feature_pairs,
        "duplicate_rows_excluding_id": duplicate_rows,
    }


# -----------------------------------------------------------------------------
# PART 2 — Target analysis
# -----------------------------------------------------------------------------
def target_analysis(df: pd.DataFrame) -> dict:
    train = df[df[SPLIT_COLUMN] == True]  # noqa: E712
    counts = train[LABEL_COLUMN].value_counts().sort_index()
    total = int(counts.sum())
    p0, p1 = counts.get(0, 0) / total, counts.get(1, 0) / total
    imbalance_ratio = counts.get(0, 0) / counts.get(1, 1)
    entropy = float(stats.entropy([p0, p1], base=2))
    return {
        "train_rows": total,
        "class_0_count": int(counts.get(0, 0)),
        "class_1_count": int(counts.get(1, 0)),
        "class_0_pct": round(p0 * 100, 4),
        "class_1_pct": round(p1 * 100, 4),
        "imbalance_ratio_0_to_1": round(float(imbalance_ratio), 3),
        "binary_entropy_bits": round(entropy, 4),
        "max_possible_entropy_bits": 1.0,
    }


# -----------------------------------------------------------------------------
# PART 3 — Univariate feature EDA
# -----------------------------------------------------------------------------
def classify_shape(row: dict) -> str:
    if row["n_unique"] <= 1:
        return "near-constant"
    if row["n_unique"] == 2:
        return "categorical/binary"
    if row["column"] == KEY_COLUMN:
        return "identifier-like"
    if pd.notna(row["zero_pct"]) and row["zero_pct"] >= 50:
        return "zero-inflated"
    skew = row["skewness"]
    if pd.isna(skew):
        return "undetermined"
    if abs(skew) < 0.5:
        return "approximately symmetric"
    if skew >= 1:
        return "heavily right-skewed"
    if skew <= -1:
        return "heavily left-skewed"
    return "moderately skewed"


def univariate_stats(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    n = len(df)
    percentiles = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 0.999]
    for col in numeric_cols:
        s = df[col]
        s_num = pd.to_numeric(s, errors="coerce")
        missing = int(s_num.isna().sum())
        non_null = s_num.dropna()
        row = {
            "column": col,
            "count": int(non_null.shape[0]),
            "missing_count": missing,
            "missing_pct": round(missing / n * 100, 4),
            "mean": float(non_null.mean()) if len(non_null) else None,
            "median": float(non_null.median()) if len(non_null) else None,
            "std": float(non_null.std()) if len(non_null) else None,
            "min": float(non_null.min()) if len(non_null) else None,
            "max": float(non_null.max()) if len(non_null) else None,
            "n_unique": int(non_null.nunique()),
            "zero_pct": round(float((non_null == 0).mean() * 100), 4) if len(non_null) else None,
            "negative_pct": round(float((non_null < 0).mean() * 100), 4) if len(non_null) else None,
            "skewness": float(stats.skew(non_null)) if len(non_null) > 2 and non_null.std() > 0 else None,
        }
        for p in percentiles:
            row[f"p{p*100:g}"] = float(non_null.quantile(p)) if len(non_null) else None
        row["shape_category"] = classify_shape(row)
        rows.append(row)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# PART 4 — Missingness analysis
# -----------------------------------------------------------------------------
# Phase-2-documented semantics (DATA_CLEANING_DECISIONS.md / FEATURE_CATALOG.md)
# -- not invented here, quoted for cross-reference.
MISSINGNESS_SEMANTICS = {
    "ext_source_1": "genuine-unknown (external score not returned by bureau)",
    "ext_source_2": "genuine-unknown (rare, 0.21% in Phase 1)",
    "ext_source_3": "genuine-unknown (external score not returned by bureau)",
    "ext_source_mean": "genuine-unknown (NULL only if all 3 source scores are NULL)",
    "own_car_age": "structural (NULL when flag_own_car='N', verified Phase 2 100.0%)",
    "days_employed_clean": "structural (NULL exactly where raw DAYS_EMPLOYED=365243 sentinel)",
}
for _c in ["prev_avg_amt_application", "prev_avg_amt_credit", "prev_avg_credit_to_application_ratio",
           "prev_avg_down_payment", "prev_avg_annuity", "prev_avg_cnt_payment", "prev_most_recent_days",
           "prev_approval_rate", "prev_refusal_rate"]:
    MISSINGNESS_SEMANTICS[_c] = "no-history (NULL iff applicant has zero previous_application rows)"
for _c in ["bureau_active_ratio", "bureau_total_credit_sum", "bureau_total_debt",
           "bureau_debt_to_credit_ratio", "bureau_total_overdue", "bureau_max_overdue_ever",
           "bureau_avg_credit_duration_days", "bureau_most_recent_credit_days", "bureau_oldest_credit_days"]:
    MISSINGNESS_SEMANTICS[_c] = "no-history (NULL iff applicant has zero bureau rows)"
for _c in ["pos_avg_dpd", "pos_max_dpd", "pos_dpd_incidence", "pos_severe_dpd_incidence",
           "pos_active_ratio", "pos_completed_ratio", "pos_avg_instalments_remaining", "pos_max_instalments_remaining"]:
    MISSINGNESS_SEMANTICS[_c] = "no-history (NULL iff applicant has zero pos_cash_balance rows)"
for _c in ["cc_avg_balance", "cc_max_balance", "cc_avg_credit_limit", "cc_avg_utilization",
           "cc_max_utilization", "cc_avg_payment", "cc_avg_drawings_atm", "cc_dpd_incidence",
           "cc_max_dpd", "cc_active_ratio"]:
    MISSINGNESS_SEMANTICS[_c] = "no-history (NULL iff applicant has zero credit_card_balance rows, ~71% of applicants)"
for _c in ["inst_payment_completion_ratio", "inst_avg_payment_delay", "inst_max_payment_delay",
           "inst_late_payment_ratio", "inst_underpayment_ratio", "inst_avg_instalment_amt",
           "inst_most_recent_delay", "inst_total_prescribed", "inst_total_paid"]:
    MISSINGNESS_SEMANTICS[_c] = "no-history (NULL iff applicant has zero installments_payments rows)"
for _safe, _abl in BUREAU_BALANCE_PAIRS:
    MISSINGNESS_SEMANTICS[_safe] = "no-history-or-unlinkable (NULL iff applicant has no bureau_balance rows reachable via bureau)"
    MISSINGNESS_SEMANTICS[_abl] = MISSINGNESS_SEMANTICS[_safe]


def missingness_analysis(df: pd.DataFrame, numeric_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    n = len(df)
    rows = []
    for col in numeric_cols + CATEGORICAL_COLUMNS:
        missing = int(df[col].isna().sum())
        rows.append({
            "column": col,
            "missing_count": missing,
            "missing_pct": round(missing / n * 100, 4),
            "documented_semantics": MISSINGNESS_SEMANTICS.get(col, "structural-zero (count/flag-type; 0% missing by COALESCE design)" if missing == 0 else "unclassified -- review"),
        })
    missingness_df = pd.DataFrame(rows).sort_values("missing_pct", ascending=False).reset_index(drop=True)

    # applicant-level missingness (how many of the 122 feature columns are null per row)
    feature_cols = numeric_cols + CATEGORICAL_COLUMNS
    per_row_missing = df[feature_cols].isna().sum(axis=1)
    applicant_level = {
        "mean_missing_features_per_applicant": round(float(per_row_missing.mean()), 2),
        "median_missing_features_per_applicant": float(per_row_missing.median()),
        "max_missing_features_per_applicant": int(per_row_missing.max()),
        "applicants_with_zero_missing": int((per_row_missing == 0).sum()),
        "applicants_with_50pct_plus_missing": int((per_row_missing >= len(feature_cols) * 0.5).sum()),
    }

    # missingness vs TARGET for the top-10 missing columns (train rows only)
    train = df[df[SPLIT_COLUMN] == True]  # noqa: E712
    top_missing_cols = missingness_df.head(10)["column"].tolist()
    missing_vs_target = {}
    for col in top_missing_cols:
        is_missing = train[col].isna()
        if is_missing.sum() == 0 or is_missing.sum() == len(train):
            continue
        rate_missing = train.loc[is_missing, LABEL_COLUMN].mean()
        rate_present = train.loc[~is_missing, LABEL_COLUMN].mean()
        missing_vs_target[col] = {
            "default_rate_when_missing": round(float(rate_missing) * 100, 3),
            "default_rate_when_present": round(float(rate_present) * 100, 3),
            "difference_pp": round(float(rate_missing - rate_present) * 100, 3),
        }

    return missingness_df, {"applicant_level": applicant_level, "missingness_vs_target_top10": missing_vs_target}


# -----------------------------------------------------------------------------
# PART 5 — Target vs feature analysis
# -----------------------------------------------------------------------------
def target_vs_feature(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    train = df[df[SPLIT_COLUMN] == True]  # noqa: E712
    t0 = train[train[LABEL_COLUMN] == 0]
    t1 = train[train[LABEL_COLUMN] == 1]
    rows = []
    for col in numeric_cols:
        m0, m1 = t0[col].mean(), t1[col].mean()
        med0, med1 = t0[col].median(), t1[col].median()
        pct_diff = None
        if m0 not in (0, None) and pd.notna(m0) and m0 != 0:
            pct_diff = round(float((m1 - m0) / abs(m0) * 100), 2)
        rows.append({
            "column": col,
            "mean_target_0": float(m0) if pd.notna(m0) else None,
            "mean_target_1": float(m1) if pd.notna(m1) else None,
            "median_target_0": float(med0) if pd.notna(med0) else None,
            "median_target_1": float(med1) if pd.notna(med1) else None,
            "mean_pct_difference": pct_diff,
        })
    result = pd.DataFrame(rows)
    result["abs_mean_pct_difference"] = result["mean_pct_difference"].abs()
    return result.sort_values("abs_mean_pct_difference", ascending=False)


def categorical_target_rates(df: pd.DataFrame) -> dict:
    train = df[df[SPLIT_COLUMN] == True]  # noqa: E712
    overall_rate = train[LABEL_COLUMN].mean()
    result = {}
    for col in CATEGORICAL_COLUMNS:
        grp = train.groupby(col, dropna=False)[LABEL_COLUMN].agg(["count", "mean"])
        grp = grp[grp["count"] >= 30]  # ignore near-empty categories
        result[col] = {
            str(idx): {"count": int(r["count"]), "default_rate_pct": round(float(r["mean"]) * 100, 3),
                       "diff_from_overall_pp": round((float(r["mean"]) - overall_rate) * 100, 3)}
            for idx, r in grp.iterrows()
        }
    return {"overall_default_rate_pct": round(float(overall_rate) * 100, 3), "by_category": result}


# -----------------------------------------------------------------------------
# PART 6 — Correlation and redundancy
# -----------------------------------------------------------------------------
def correlation_analysis(df: pd.DataFrame, numeric_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    pearson = df[numeric_cols].corr(method="pearson", numeric_only=True)

    high_corr_pairs = []
    cols = pearson.columns.tolist()
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = pearson.iloc[i, j]
            if pd.notna(v) and abs(v) >= 0.8:
                high_corr_pairs.append({"feature_a": cols[i], "feature_b": cols[j], "pearson_r": round(float(v), 4)})
    high_corr_pairs.sort(key=lambda x: -abs(x["pearson_r"]))

    flagged_group_correlations = {}
    for group in PHASE2_FLAGGED_REDUNDANT_GROUPS:
        present = [c for c in group if c in numeric_cols]
        if len(present) >= 2:
            sub = df[present].corr(method="pearson")
            flagged_group_correlations["|".join(present)] = sub.round(4).to_dict()

    # Spearman for a smaller, targeted set (full 114x114 Spearman is expensive
    # at 356K rows; compute it for the high-Pearson-correlation pairs plus
    # flagged groups only). Vectorized via pandas' rank-based corr() on just
    # the involved columns, computed once, rather than one scipy.spearmanr
    # call per pair (which was measured to take >2 minutes for ~100+ pairs).
    pairs_to_check = {(p["feature_a"], p["feature_b"]) for p in high_corr_pairs}
    for group in PHASE2_FLAGGED_REDUNDANT_GROUPS:
        present = [c for c in group if c in numeric_cols]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                pairs_to_check.add((present[i], present[j]))
    involved_cols = sorted({c for pair in pairs_to_check for c in pair})
    spearman_targeted = {}
    if involved_cols:
        spearman_sub = df[involved_cols].corr(method="spearman")
        for a, b in pairs_to_check:
            r = spearman_sub.loc[a, b]
            spearman_targeted[f"{a}|{b}"] = round(float(r), 4) if pd.notna(r) else None

    return pearson, {
        "high_pearson_pairs_abs_ge_0.8": high_corr_pairs,
        "flagged_group_pearson_correlations": flagged_group_correlations,
        "spearman_for_high_corr_and_flagged_pairs": spearman_targeted,
    }


# -----------------------------------------------------------------------------
# PART 7 — Outlier analysis
# -----------------------------------------------------------------------------
OUTLIER_FOCUS_COLUMNS = [
    "inst_payment_completion_ratio", "cc_max_utilization", "bureau_total_credit_sum",
    "bureau_total_debt", "bureau_total_overdue", "prev_avg_amt_credit", "prev_total_amt_credit",
    "inst_avg_instalment_amt", "inst_max_payment_delay", "age_years", "days_employed_clean",
    "amt_income_total", "amt_credit", "amt_annuity",
]


def outlier_analysis(df: pd.DataFrame) -> dict:
    result = {}
    for col in OUTLIER_FOCUS_COLUMNS:
        if col not in df.columns:
            continue
        s = df[col].dropna()
        if len(s) == 0:
            continue
        p01, p50, p99, p999 = s.quantile([0.01, 0.5, 0.99, 0.999])
        max_v, min_v = s.max(), s.min()
        winsorized = s.clip(lower=s.quantile(0.01), upper=s.quantile(0.99))
        log1p_candidate = None
        if (s >= 0).all():
            log1p_candidate = {
                "mean": float(np.log1p(s).mean()), "std": float(np.log1p(s).std()),
                "skew_after": float(stats.skew(np.log1p(s))) if s.std() > 0 else None,
            }
        result[col] = {
            "min": float(min_v), "p1": float(p01), "median": float(p50),
            "p99": float(p99), "p99_9": float(p999), "max": float(max_v),
            "skew_raw": float(stats.skew(s)) if s.std() > 0 else None,
            "winsorized_1_99_mean": float(winsorized.mean()), "winsorized_1_99_std": float(winsorized.std()),
            "log1p_candidate": log1p_candidate,
            "extreme_high_count_beyond_p99_9": int((s > p999).sum()),
        }
    return result


# -----------------------------------------------------------------------------
# PART 8 — Univariate association-with-target proxies (NOT model importance)
# -----------------------------------------------------------------------------
def association_analysis(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    train = df[df[SPLIT_COLUMN] == True]  # noqa: E712
    y = train[LABEL_COLUMN].astype(int)
    rows = []
    for col in numeric_cols:
        x = train[col]
        valid = x.notna()
        if valid.sum() < 100:
            continue
        # point-biserial correlation == Pearson correlation of a continuous
        # variable with a binary variable; a standard univariate association
        # measure, not a model fit.
        r, p = stats.pointbiserialr(y[valid], x[valid])
        rows.append({"column": col, "pointbiserial_r_with_target": round(float(r), 4),
                     "p_value": float(p), "n_used": int(valid.sum())})
    result = pd.DataFrame(rows)
    result["abs_r"] = result["pointbiserial_r_with_target"].abs()
    return result.sort_values("abs_r", ascending=False)


def mutual_information_analysis(df: pd.DataFrame, numeric_cols: list[str], sample_size: int = 50000) -> dict:
    """Univariate mutual information between each feature and TARGET, using
    sklearn's mutual_info_classif purely as a statistical association
    diagnostic (median-imputed for this calculation ONLY -- the feature
    table itself is never modified). This is explicitly NOT a trained
    predictive model and is not used as such anywhere in this project; no
    LogReg/Tree/RF/XGBoost model is fit in Phase 3.

    Computed on a random sample of `sample_size` train rows (stratified by
    TARGET) rather than the full 307,511 -- mutual_info_classif's k-NN-based
    estimator does not scale to that many rows in reasonable time for an
    exploratory diagnostic; 50,000 stratified rows is more than sufficient
    to estimate univariate MI reliably. This sampling is disclosed here and
    in the Phase 3 report, not hidden.
    """
    from sklearn.feature_selection import mutual_info_classif
    from sklearn.model_selection import train_test_split

    train = df[df[SPLIT_COLUMN] == True]  # noqa: E712
    if len(train) > sample_size:
        train, _ = train_test_split(
            train, train_size=sample_size, stratify=train[LABEL_COLUMN], random_state=42
        )
    y = train[LABEL_COLUMN].astype(int).values
    X = train[numeric_cols].copy()
    X = X.fillna(X.median(numeric_only=True))
    X = X.fillna(0)  # any all-null column safety net
    mi = mutual_info_classif(X, y, discrete_features=False, random_state=42, n_neighbors=3)
    return dict(sorted(zip(numeric_cols, [round(float(v), 5) for v in mi]), key=lambda kv: -kv[1]))


# -----------------------------------------------------------------------------
# PART 9 — SAFE vs ABLATION bureau_balance comparison
# -----------------------------------------------------------------------------
def safe_vs_ablation(df: pd.DataFrame) -> dict:
    result = {}
    for safe_col, abl_col in BUREAU_BALANCE_PAIRS:
        both_present = df[[safe_col, abl_col]].dropna()
        if len(both_present) == 0:
            result[safe_col] = {"note": "no applicants with non-null values in both variants"}
            continue
        r, _ = stats.pearsonr(both_present[safe_col], both_present[abl_col])
        changed = (both_present[safe_col] != both_present[abl_col])
        pct_changed = float(changed.mean() * 100)
        magnitude = (both_present.loc[changed, abl_col] - both_present.loc[changed, safe_col])
        result[f"{safe_col}__vs__{abl_col}"] = {
            "n_both_non_null": int(len(both_present)),
            "pearson_r": round(float(r), 5),
            "mean_safe": float(df[safe_col].mean()), "mean_ablation": float(df[abl_col].mean()),
            "median_safe": float(df[safe_col].median()), "median_ablation": float(df[abl_col].median()),
            "std_safe": float(df[safe_col].std()), "std_ablation": float(df[abl_col].std()),
            "missing_pct_safe": round(float(df[safe_col].isna().mean() * 100), 3),
            "missing_pct_ablation": round(float(df[abl_col].isna().mean() * 100), 3),
            "pct_applicants_value_changed": round(pct_changed, 3),
            "mean_magnitude_of_change_when_changed": round(float(magnitude.mean()), 4) if changed.sum() else 0.0,
            "max_magnitude_of_change": round(float(magnitude.max()), 4) if changed.sum() else 0.0,
        }
    return result


# -----------------------------------------------------------------------------
# PART 10 — Identifier / leakage sanity check -> feature eligibility table
# -----------------------------------------------------------------------------
def feature_eligibility_table(df: pd.DataFrame, numeric_cols: list[str]) -> list[dict]:
    rows = []
    rows.append({"feature": KEY_COLUMN, "use_as_model_feature": False,
                  "reason": "identifier, not a predictive signal; would let a model memorize row identity"})
    rows.append({"feature": LABEL_COLUMN, "use_as_model_feature": False,
                  "reason": "this IS the label; using it as a feature is definitional leakage"})
    rows.append({"feature": SPLIT_COLUMN, "use_as_model_feature": False,
                  "reason": "train/test split indicator, not an applicant attribute; would leak the split itself"})
    for c in numeric_cols + CATEGORICAL_COLUMNS:
        rows.append({"feature": c, "use_as_model_feature": True,
                     "reason": "verified SAFE (or documented SAFE/AMBIGUOUS split) in Phase 2 LEAKAGE_DECISIONS.md; "
                               "built only from fields confirmed <= 0 relative to current application, or "
                               "contractual terms known at origination"})
    return rows


# -----------------------------------------------------------------------------
# Orchestration
# -----------------------------------------------------------------------------
def run() -> dict:
    cfg = load_config()
    logger = get_logger(__name__, cfg.logs_dir)
    summary: dict = {"run_started_at": datetime.now(timezone.utc).isoformat(), "status": "not_executed"}

    try:
        logger.info("Loading applicant_features into pandas...")
        df = load_dataframe(cfg)
        numeric_cols = get_numeric_columns(df)
        logger.info("Loaded %d rows, %d columns (%d numeric, %d categorical)",
                    len(df), len(df.columns), len(numeric_cols), len(CATEGORICAL_COLUMNS))

        logger.info("Part 1: sanity checks")
        summary["sanity_checks"] = sanity_checks(df, numeric_cols)

        logger.info("Part 2: target analysis")
        summary["target_analysis"] = target_analysis(df)

        logger.info("Part 3: univariate stats")
        uni_df = univariate_stats(df, numeric_cols)
        uni_df.to_csv(cfg.data_interim / "feature_statistics.csv", index=False)
        summary["univariate_shape_category_counts"] = uni_df["shape_category"].value_counts().to_dict()

        logger.info("Part 4: missingness analysis")
        missing_df, missing_extra = missingness_analysis(df, numeric_cols)
        missing_df.to_csv(cfg.data_interim / "missingness_summary.csv", index=False)
        summary["missingness"] = missing_extra
        summary["missingness_top10"] = missing_df.head(10).to_dict(orient="records")

        logger.info("Part 5: target vs feature")
        tvf_df = target_vs_feature(df, numeric_cols)
        summary["target_vs_feature_top15_by_diff"] = tvf_df.head(15).to_dict(orient="records")
        summary["categorical_target_rates"] = categorical_target_rates(df)

        logger.info("Part 6: correlation analysis")
        pearson_matrix, corr_extra = correlation_analysis(df, numeric_cols)
        pearson_matrix.to_csv(cfg.data_interim / "correlation_matrix.csv")
        summary["correlation"] = corr_extra

        logger.info("Part 7: outlier analysis")
        summary["outliers"] = outlier_analysis(df)

        logger.info("Part 8: association analysis (point-biserial + mutual information)")
        assoc_df = association_analysis(df, numeric_cols)
        summary["association_top20_pointbiserial"] = assoc_df.head(20).to_dict(orient="records")
        mi_full = mutual_information_analysis(df, numeric_cols, sample_size=50000)
        summary["mutual_information_note"] = "Computed on a random TARGET-stratified sample of 50,000 train rows (of 307,511) for computational tractability; see src/eda/compute_eda.py docstring."
        summary["mutual_information_top20"] = dict(list(mi_full.items())[:20])

        logger.info("Part 9: safe vs ablation")
        summary["safe_vs_ablation"] = safe_vs_ablation(df)

        logger.info("Part 10: feature eligibility table")
        summary["feature_eligibility"] = feature_eligibility_table(df, numeric_cols)

        summary["status"] = "completed"
    except Exception as exc:  # noqa: BLE001
        logger.exception("EDA computation failed")
        summary["status"] = "failed"
        summary["error"] = str(exc)
        raise
    finally:
        summary["run_finished_at"] = datetime.now(timezone.utc).isoformat()
        out_path = cfg.data_interim / "phase3_eda_summary.json"
        out_path.write_text(json.dumps(summary, indent=2, default=str))
        logger.info("EDA summary written to %s (status=%s)", out_path, summary["status"])

    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"]}, indent=2))
