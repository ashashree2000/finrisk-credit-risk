"""Phase 2 validation: automated checks on `applicant_features`, per project
Phase 2 rules §21/§22. Every check here queries the real materialized
table -- nothing is estimated. Results are written to
data/interim/phase2_feature_validation.json and printed as a summary.

Run with: python -m src.features.validate_features
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from src.ingestion.config import load_config
from src.ingestion.db_utils import get_duckdb_connection
from src.ingestion.logging_utils import get_logger

# Columns where a negative value is structurally impossible (counts, ratios,
# incidences that are defined as a share of non-negative things).
NON_NEGATIVE_COLUMNS = [
    "bureau_credit_count", "bureau_active_count", "bureau_closed_count", "bureau_bad_debt_count",
    "bureau_active_ratio", "bureau_overdue_credit_count",
    "bb_months_observed_safe", "bb_dpd_months_count_safe", "bb_severe_dpd_months_count_safe", "bb_dpd_ratio_safe",
    "bb_months_observed_ablation", "bb_dpd_months_count_ablation", "bb_severe_dpd_months_count_ablation", "bb_dpd_ratio_ablation",
    "prev_app_count", "prev_approved_count", "prev_refused_count", "prev_canceled_count", "prev_unused_offer_count",
    "prev_approval_rate", "prev_refusal_rate",
    "pos_loan_count", "pos_record_count", "pos_dpd_incidence", "pos_severe_dpd_incidence",
    "pos_active_ratio", "pos_completed_ratio",
    "cc_account_count", "cc_record_count", "cc_dpd_incidence", "cc_active_ratio",
    "inst_count", "inst_late_payment_count", "inst_late_payment_ratio", "inst_severe_late_count",
    "inst_underpayment_count", "inst_underpayment_ratio", "inst_unpaid_record_count",
    "document_count",
]

# Ratio-type columns that are conceptually bounded in [0, 1] (share of a whole).
UNIT_RATIO_COLUMNS = [
    "bureau_active_ratio", "bb_dpd_ratio_safe", "bb_dpd_ratio_ablation",
    "prev_approval_rate", "prev_refusal_rate", "pos_dpd_incidence", "pos_severe_dpd_incidence",
    "pos_active_ratio", "pos_completed_ratio", "cc_dpd_incidence", "cc_active_ratio",
    "inst_late_payment_ratio", "inst_underpayment_ratio", "inst_payment_completion_ratio",
]


def run() -> dict:
    cfg = load_config()
    logger = get_logger(__name__, cfg.logs_dir)
    con = get_duckdb_connection(cfg)
    results: dict = {"run_at": datetime.now(timezone.utc).isoformat(), "checks": {}}

    # 1. Grain check
    row_count, distinct_ids = con.execute(
        "SELECT COUNT(*), COUNT(DISTINCT sk_id_curr) FROM applicant_features"
    ).fetchone()
    results["checks"]["grain"] = {
        "row_count": row_count, "distinct_sk_id_curr": distinct_ids,
        "pass": row_count == distinct_ids,
    }

    # 2. Row preservation vs raw application tables
    raw_count = con.execute(
        "SELECT (SELECT COUNT(*) FROM application_train) + (SELECT COUNT(*) FROM application_test)"
    ).fetchone()[0]
    results["checks"]["row_preservation"] = {
        "raw_application_train_plus_test": raw_count,
        "applicant_features_row_count": row_count,
        "pass": raw_count == row_count,
    }

    # 3. Target preservation
    raw_target = dict(con.execute(
        "SELECT target, COUNT(*) FROM application_train GROUP BY target ORDER BY target"
    ).fetchall())
    feat_target = dict(con.execute(
        "SELECT target, COUNT(*) FROM applicant_features WHERE is_train = TRUE GROUP BY target ORDER BY target"
    ).fetchall())
    feat_test_null_target = con.execute(
        "SELECT COUNT(*) FROM applicant_features WHERE is_train = FALSE AND target IS NOT NULL"
    ).fetchone()[0]
    results["checks"]["target_preservation"] = {
        "raw_target_distribution": raw_target,
        "feature_table_target_distribution_train_only": feat_target,
        "test_rows_with_non_null_target": feat_test_null_target,
        "pass": raw_target == feat_target and feat_test_null_target == 0,
    }

    # 4. No duplicate SK_ID_CURR
    dup_count = con.execute(
        "SELECT COUNT(*) FROM (SELECT sk_id_curr, COUNT(*) c FROM applicant_features GROUP BY sk_id_curr HAVING COUNT(*) > 1)"
    ).fetchone()[0]
    results["checks"]["no_duplicate_sk_id_curr"] = {"duplicate_id_count": dup_count, "pass": dup_count == 0}

    # 5. Null-rate profile for every column
    columns = [r[0] for r in con.execute("DESCRIBE applicant_features").fetchall()]
    null_exprs = ", ".join(f'SUM(CASE WHEN "{c}" IS NULL THEN 1 ELSE 0 END) AS "{c}"' for c in columns)
    null_row = con.execute(f"SELECT {null_exprs} FROM applicant_features").fetchone()
    null_rates = {c: round(n / row_count, 4) for c, n in zip(columns, null_row)}
    fully_null_columns = [c for c, r in null_rates.items() if r == 1.0]
    results["checks"]["null_profile"] = {
        "column_count": len(columns),
        "fully_null_columns": fully_null_columns,
        "pass": len(fully_null_columns) == 0,
        "null_rates": null_rates,
    }

    # 6. Range validation -- impossible negative values
    range_violations = {}
    for col in NON_NEGATIVE_COLUMNS:
        if col not in columns:
            continue
        neg_count = con.execute(f'SELECT COUNT(*) FROM applicant_features WHERE "{col}" < 0').fetchone()[0]
        if neg_count > 0:
            range_violations[col] = {"negative_count": neg_count}
    results["checks"]["non_negative_range"] = {
        "columns_checked": len(NON_NEGATIVE_COLUMNS),
        "violations": range_violations,
        "pass": len(range_violations) == 0,
    }

    # 6b. Unit-ratio columns outside [0,1] -- reported, not auto-corrected
    unit_violations = {}
    for col in UNIT_RATIO_COLUMNS:
        if col not in columns:
            continue
        out_of_range = con.execute(
            f'SELECT COUNT(*) FROM applicant_features WHERE "{col}" < 0 OR "{col}" > 1'
        ).fetchone()[0]
        if out_of_range > 0:
            unit_violations[col] = {"out_of_range_count": out_of_range}
    results["checks"]["unit_ratio_range"] = {
        "columns_checked": len(UNIT_RATIO_COLUMNS),
        "violations_reported_not_corrected": unit_violations,
    }

    # 6c. No infinite values (possible from division even with NULLIF if a
    # non-zero-but-tiny denominator produces an extreme, non-infinite value --
    # true inf could only appear if NULLIF didn't catch a zero denominator).
    ratio_like_cols = [c for c in columns if c.endswith("_ratio") or c.endswith("_incidence") or c.endswith("utilization")]
    inf_report = {}
    for col in ratio_like_cols:
        inf_count = con.execute(f'SELECT COUNT(*) FROM applicant_features WHERE isinf("{col}")').fetchone()[0]
        if inf_count > 0:
            inf_report[col] = inf_count
    results["checks"]["no_infinite_values"] = {"violations": inf_report, "pass": len(inf_report) == 0}

    # 7. Manual aggregation spot-check: pick a real applicant with previous-app
    #    AND installment history, recompute a handful of features independently
    #    from raw tables, compare to the feature table's value.
    sample_id = con.execute("""
        SELECT sk_id_curr FROM installments_payments
        GROUP BY sk_id_curr HAVING COUNT(*) >= 20
        ORDER BY sk_id_curr LIMIT 1
    """).fetchone()[0]

    expected_inst_count = con.execute(
        f"SELECT COUNT(*) FROM installments_payments WHERE sk_id_curr = {sample_id}"
    ).fetchone()[0]
    expected_total_paid = con.execute(
        f"SELECT SUM(amt_payment) FROM installments_payments WHERE sk_id_curr = {sample_id}"
    ).fetchone()[0]
    expected_bureau_count = con.execute(
        f"SELECT COUNT(*) FROM bureau WHERE sk_id_curr = {sample_id}"
    ).fetchone()[0]
    expected_prev_count = con.execute(
        f"SELECT COUNT(*) FROM previous_application WHERE sk_id_curr = {sample_id}"
    ).fetchone()[0]

    actual_row = con.execute(f"""
        SELECT inst_count, inst_total_paid, bureau_credit_count, prev_app_count
        FROM applicant_features WHERE sk_id_curr = {sample_id}
    """).fetchone()

    spot_check = {
        "sample_sk_id_curr": sample_id,
        "inst_count": {"expected": expected_inst_count, "actual": actual_row[0], "match": expected_inst_count == actual_row[0]},
        "inst_total_paid": {"expected": expected_total_paid, "actual": actual_row[1],
                             "match": abs((expected_total_paid or 0) - (actual_row[1] or 0)) < 0.01},
        "bureau_credit_count": {"expected": expected_bureau_count, "actual": actual_row[2], "match": expected_bureau_count == actual_row[2]},
        "prev_app_count": {"expected": expected_prev_count, "actual": actual_row[3], "match": expected_prev_count == actual_row[3]},
    }
    spot_check["pass"] = all(v["match"] for v in spot_check.values() if isinstance(v, dict))
    results["checks"]["manual_aggregation_spot_check"] = spot_check

    # 8. A second spot-check: an applicant with NO bureau/previous history at
    #    all, to confirm structural-zero vs NULL semantics are correct.
    no_history_id = con.execute("""
        SELECT ab.sk_id_curr FROM application_base ab
        LEFT JOIN bureau b ON b.sk_id_curr = ab.sk_id_curr
        LEFT JOIN previous_application pa ON pa.sk_id_curr = ab.sk_id_curr
        WHERE b.sk_id_curr IS NULL AND pa.sk_id_curr IS NULL
        LIMIT 1
    """).fetchone()
    if no_history_id:
        no_history_id = no_history_id[0]
        row = con.execute(f"""
            SELECT bureau_credit_count, bureau_total_debt, prev_app_count, prev_avg_annuity
            FROM applicant_features WHERE sk_id_curr = {no_history_id}
        """).fetchone()
        results["checks"]["structural_zero_vs_null_spot_check"] = {
            "sample_sk_id_curr": no_history_id,
            "bureau_credit_count_should_be_0": row[0],
            "bureau_total_debt_should_be_null": row[1],
            "prev_app_count_should_be_0": row[2],
            "prev_avg_annuity_should_be_null": row[3],
            "pass": row[0] == 0 and row[1] is None and row[2] == 0 and row[3] is None,
        }

    con.close()

    overall_pass = all(
        c.get("pass", True) for c in results["checks"].values() if isinstance(c, dict)
    )
    results["overall_pass"] = overall_pass

    out_path = cfg.data_interim / "phase2_feature_validation.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    logger.info("Validation written to %s (overall_pass=%s)", out_path, overall_pass)

    # Console summary (without the full null_rates dump, which is verbose)
    printable = {k: {kk: vv for kk, vv in v.items() if kk != "null_rates"} if isinstance(v, dict) else v
                 for k, v in results["checks"].items()}
    print(json.dumps({"overall_pass": overall_pass, "checks": printable}, indent=2, default=str))
    return results


if __name__ == "__main__":
    run()
