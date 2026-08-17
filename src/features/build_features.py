"""Phase 2 orchestrator: execute database/feature_queries.sql against the
working database and materialize `applicant_features`, then run validation
and write a summary. Mirrors the Phase 1 `src/ingestion/load_data.py`
pattern: DuckDB is the working database in this environment; Postgres is
attempted too (and used if reachable) but its absence never blocks the
pipeline (project Rule: "Do not allow database-environment limitations to
stop the feature-engineering work").

Run with: python -m src.features.build_features   (from the project root)
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from src.ingestion.config import load_config
from src.ingestion.db_utils import get_duckdb_connection, get_postgres_engine
from src.ingestion.logging_utils import get_logger

FEATURE_SQL_PATH = Path(__file__).resolve().parents[2] / "database" / "feature_queries.sql"


def _split_statements(sql_text: str) -> list[str]:
    """Strip full-line SQL comments, then split into individual statements on
    ';'. Safe for this file because no comment lines are needed *inside* a
    statement and no string literal in this file contains a semicolon."""
    lines = [ln for ln in sql_text.splitlines() if ln.strip() and not ln.strip().startswith("--")]
    cleaned = "\n".join(lines)
    statements = [s.strip() for s in cleaned.split(";")]
    return [s for s in statements if s]


def run() -> dict:
    cfg = load_config()
    logger = get_logger(__name__, cfg.logs_dir)
    summary: dict = {
        "run_started_at": datetime.now(timezone.utc).isoformat(),
        "status": "not_executed",
        "engine": "duckdb",
    }

    try:
        sql_text = FEATURE_SQL_PATH.read_text()
        statements = _split_statements(sql_text)
        logger.info("Loaded %d SQL statements from %s", len(statements), FEATURE_SQL_PATH)

        con = get_duckdb_connection(cfg)
        step_timings = {}
        for i, stmt in enumerate(statements):
            # crude label for logging: first identifier after CREATE OR REPLACE (VIEW|TABLE)
            m = re.search(r"CREATE OR REPLACE (?:VIEW|TABLE)\s+(\w+)", stmt, re.IGNORECASE)
            label = m.group(1) if m else f"statement_{i}"
            t0 = time.time()
            con.execute(stmt)
            elapsed = round(time.time() - t0, 2)
            step_timings[label] = elapsed
            logger.info("Executed %s in %.2fs", label, elapsed)

        row_count = con.execute("SELECT COUNT(*) FROM applicant_features").fetchone()[0]
        distinct_ids = con.execute("SELECT COUNT(DISTINCT sk_id_curr) FROM applicant_features").fetchone()[0]
        col_count = len(con.execute("DESCRIBE applicant_features").fetchall())
        con.close()

        summary["step_timings_seconds"] = step_timings
        summary["applicant_features_row_count"] = row_count
        summary["applicant_features_distinct_sk_id_curr"] = distinct_ids
        summary["applicant_features_column_count"] = col_count
        summary["grain_ok"] = (row_count == distinct_ids)

        pg_engine = get_postgres_engine(cfg)
        summary["postgres_available"] = pg_engine is not None
        if pg_engine is not None:
            logger.info("Postgres reachable -- executing feature SQL against Postgres too.")
            with pg_engine.begin() as conn:
                from sqlalchemy import text
                for stmt in statements:
                    conn.execute(text(stmt))
            summary["postgres_executed"] = True
        else:
            summary["postgres_executed"] = False
            summary["postgres_note"] = (
                "Postgres not reachable in this environment; feature SQL executed "
                "against DuckDB only. Run `docker compose up -d` and re-run this "
                "script to also build applicant_features in Postgres."
            )

        summary["status"] = "completed"
    except Exception as exc:  # noqa: BLE001
        logger.exception("Feature build failed")
        summary["status"] = "failed"
        summary["error"] = str(exc)

    summary["run_finished_at"] = datetime.now(timezone.utc).isoformat()
    out_path = cfg.data_interim / "phase2_build_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str))
    logger.info("Build summary written to %s (status=%s)", out_path, summary["status"])
    return summary


if __name__ == "__main__":
    result = run()
    print(json.dumps({"status": result["status"]}, indent=2))
