"""Phase 1 steps 3-16: profile every raw table using DuckDB directly against
the CSVs (no full pandas load needed — memory-safe even for the larger
tables like installments_payments).

For each present file this computes: row count, column count, per-column
dtype (as inferred by DuckDB's CSV sniffer), per-column null rate, duplicate
row count, and primary-key uniqueness (when a candidate key is declared in
TABLE_SPECS). Nothing here is fabricated — a table that isn't present is
reported as `"status": "not_executed"`, never silently skipped and never
assigned invented numbers (project Rule 27).
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .config import FinRiskConfig, load_config
from .db_utils import get_duckdb_connection
from .logging_utils import get_logger

# Candidate primary keys per raw table, drafted from published Home Credit
# documentation (see database/schema.sql header) — verified here against
# real data, not assumed.
TABLE_SPECS: dict[str, dict] = {
    "application_train.csv": {"table": "application_train", "pk": ["SK_ID_CURR"]},
    "application_test.csv": {"table": "application_test", "pk": ["SK_ID_CURR"]},
    "bureau.csv": {"table": "bureau", "pk": ["SK_ID_BUREAU"]},
    "bureau_balance.csv": {"table": "bureau_balance", "pk": ["SK_ID_BUREAU", "MONTHS_BALANCE"]},
    "previous_application.csv": {"table": "previous_application", "pk": ["SK_ID_PREV"]},
    "POS_CASH_balance.csv": {"table": "pos_cash_balance", "pk": ["SK_ID_PREV", "MONTHS_BALANCE"]},
    "credit_card_balance.csv": {"table": "credit_card_balance", "pk": ["SK_ID_PREV", "MONTHS_BALANCE"]},
    "installments_payments.csv": {"table": "installments_payments", "pk": None},
}


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    null_count: int
    null_rate: float


@dataclass
class TableProfile:
    filename: str
    status: str  # "profiled" | "not_executed" | "error"
    table_name: Optional[str] = None
    row_count: Optional[int] = None
    column_count: Optional[int] = None
    duplicate_row_count: Optional[int] = None
    primary_key_candidate: Optional[list[str]] = None
    primary_key_unique: Optional[bool] = None
    columns: list[ColumnProfile] = field(default_factory=list)
    error: Optional[str] = None


def profile_table(con, cfg: FinRiskConfig, filename: str, spec: dict) -> TableProfile:
    logger = get_logger(__name__, cfg.logs_dir)
    csv_path = cfg.data_raw / filename

    if not csv_path.exists():
        return TableProfile(filename=filename, status="not_executed", table_name=spec["table"])

    try:
        # rel_name is a real materialized table (not a view over read_csv_auto)
        # so every subsequent query hits DuckDB's columnar storage instead of
        # re-parsing the CSV from disk on every query — this was the original
        # implementation's performance bug (see logs/PHASE_1_ERRORS.md).
        rel_name = spec["table"]
        escaped_path = str(csv_path).replace("'", "''")
        t0 = time.time()
        con.execute(
            f"CREATE OR REPLACE TABLE {rel_name} AS "
            f"SELECT * FROM read_csv_auto('{escaped_path}', sample_size=200000)"
        )
        logger.info("Materialized %s in %.1fs", rel_name, time.time() - t0)

        row_count = con.execute(f"SELECT COUNT(*) FROM {rel_name}").fetchone()[0]
        schema_rows = con.execute(f"DESCRIBE {rel_name}").fetchall()  # (col, type, null, key, default, extra)
        column_names = [r[0] for r in schema_rows]
        column_count = len(column_names)

        # Single pass over the table for all column null counts, instead of
        # one query per column.
        null_exprs = ", ".join(
            f'SUM(CASE WHEN "{col}" IS NULL THEN 1 ELSE 0 END) AS "{col}"' for col in column_names
        )
        null_row = con.execute(f"SELECT {null_exprs} FROM {rel_name}").fetchone()
        null_counts = dict(zip(column_names, null_row))

        columns: list[ColumnProfile] = []
        for col, dtype, *_ in schema_rows:
            null_count = null_counts[col]
            columns.append(
                ColumnProfile(
                    name=col,
                    dtype=dtype,
                    null_count=null_count,
                    null_rate=round(null_count / row_count, 6) if row_count else 0.0,
                )
            )

        distinct_count = con.execute(
            f"SELECT COUNT(*) FROM (SELECT DISTINCT * FROM {rel_name})"
        ).fetchone()[0]
        duplicate_row_count = row_count - distinct_count

        pk = spec.get("pk")
        pk_unique = None
        if pk:
            quoted_pk = ", ".join(f'"{c}"' for c in pk)
            distinct_pk = con.execute(
                f"SELECT COUNT(*) FROM (SELECT DISTINCT {quoted_pk} FROM {rel_name})"
            ).fetchone()[0]
            pk_unique = distinct_pk == row_count

        logger.info(
            "Profiled %s: %s rows, %s columns, %s duplicate rows, pk_unique=%s",
            filename, row_count, column_count, duplicate_row_count, pk_unique,
        )

        return TableProfile(
            filename=filename,
            status="profiled",
            table_name=spec["table"],
            row_count=row_count,
            column_count=column_count,
            duplicate_row_count=duplicate_row_count,
            primary_key_candidate=pk,
            primary_key_unique=pk_unique,
            columns=columns,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to profile %s: %s", filename, exc)
        return TableProfile(filename=filename, status="error", table_name=spec["table"], error=str(exc))


def profile_all(cfg: FinRiskConfig, only: Optional[list[str]] = None) -> dict[str, TableProfile]:
    """Profile every configured table, or only the given filenames if `only`
    is provided (used to process one large file per process invocation on
    memory/time-constrained environments — see logs/PHASE_1_EXECUTION_LOG.md)."""
    con = get_duckdb_connection(cfg)
    results = {}
    for filename, spec in TABLE_SPECS.items():
        if only and filename not in only:
            continue
        results[filename] = profile_table(con, cfg, filename, spec)
    con.close()
    return results


def profiles_to_json(profiles: dict[str, TableProfile]) -> str:
    return json.dumps({k: asdict(v) for k, v in profiles.items()}, indent=2, default=str)


if __name__ == "__main__":
    import sys

    cfg = load_config()
    only = sys.argv[1:] or None
    profiles = profile_all(cfg, only=only)

    out_path = cfg.data_interim / "schema_inspection.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing: dict = {}
    if out_path.exists():
        existing = json.loads(out_path.read_text())
    existing.update({k: asdict(v) for k, v in profiles.items()})
    out_path.write_text(json.dumps(existing, indent=2, default=str))

    print(f"Wrote {out_path}")
    for filename, prof in profiles.items():
        print(f"  {filename}: {prof.status}" + (f" ({prof.row_count} rows)" if prof.row_count else ""))
