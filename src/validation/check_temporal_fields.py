"""Phase 1 step 17 support: empirically check the value ranges of the key
temporal/relative-day fields that the leakage assessment depends on, instead
of assuming their semantics from documentation alone.

Run with: python -m src.validation.check_temporal_fields
"""
from __future__ import annotations

import json

from src.ingestion.config import load_config
from src.ingestion.db_utils import get_duckdb_connection


CHECKS = [
    ("bureau", "days_credit", "days before current application that the bureau credit was applied for"),
    ("bureau", "days_credit_enddate", "days until the bureau credit's (scheduled) end date"),
    ("bureau", "days_enddate_fact", "days until the bureau credit's actual close date"),
    ("bureau_balance", "months_balance", "months relative to current application"),
    ("previous_application", "days_decision", "days before current application that the decision on the previous application was made"),
    ("pos_cash_balance", "months_balance", "months relative to current application"),
    ("credit_card_balance", "months_balance", "months relative to current application"),
    ("installments_payments", "days_instalment", "days (relative to current application) the installment was scheduled"),
    ("installments_payments", "days_entry_payment", "days (relative to current application) the installment was actually paid"),
]


def run() -> dict:
    cfg = load_config()
    con = get_duckdb_connection(cfg)
    results = {}
    for table, col, meaning in CHECKS:
        row = con.execute(
            f'SELECT MIN("{col}"), MAX("{col}"), '
            f'SUM(CASE WHEN "{col}" > 0 THEN 1 ELSE 0 END), '
            f'SUM(CASE WHEN "{col}" = 0 THEN 1 ELSE 0 END), COUNT(*) '
            f'FROM {table}'
        ).fetchone()
        min_v, max_v, positive_count, zero_count, total = row
        results[f"{table}.{col}"] = {
            "meaning": meaning,
            "min": min_v,
            "max": max_v,
            "positive_count": positive_count,
            "positive_rate": round(positive_count / total, 6) if total else None,
            "zero_count": zero_count,
            "zero_rate": round(zero_count / total, 6) if total else None,
            "total": total,
        }
    con.close()
    print(json.dumps(results, indent=2, default=str))
    return results


if __name__ == "__main__":
    run()
