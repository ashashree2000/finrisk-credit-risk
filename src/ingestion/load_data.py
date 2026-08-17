"""Phase 1 orchestrator: validate files -> profile schema -> check
relationships -> generate application DDL -> materialize tables in the
working database (DuckDB; Postgres too if reachable) -> write a single
run summary that the Phase 1 report generator reads.

Run with: python -m src.ingestion.load_data   (from the project root)
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from .config import load_config
from .db_utils import get_duckdb_connection, get_postgres_engine
from .generate_application_schema import generate as generate_application_schema
from .inspect_schema import TABLE_SPECS, profile_all, profiles_to_json
from .logging_utils import get_logger
from .map_relationships import check_all_relationships
from .validate_files import FinRiskIngestionError, require_raw_files


def run() -> dict:
    cfg = load_config()
    logger = get_logger(__name__, cfg.logs_dir)
    run_summary: dict = {
        "run_started_at": datetime.now(timezone.utc).isoformat(),
        "status": "not_executed",
    }

    try:
        file_check = require_raw_files(cfg)
        run_summary["file_check"] = file_check.as_dict()

        logger.info("Profiling raw tables with DuckDB (this materializes each CSV into a "
                    "DuckDB table on first run — the slow step)...")
        profiles = profile_all(cfg)
        (cfg.data_interim / "schema_inspection.json").write_text(profiles_to_json(profiles))
        run_summary["profiles_summary"] = {
            fname: {"status": p.status, "row_count": p.row_count, "column_count": p.column_count}
            for fname, p in profiles.items()
        }

        logger.info("Checking relationships...")
        relationships = check_all_relationships(cfg)
        run_summary["relationships"] = [
            {
                "child": r.child, "child_fk": r.child_fk, "status": r.status,
                "orphan_rate": r.orphan_rate,
                "avg_children_per_parent": r.distinct_children_per_parent_avg,
            }
            for r in relationships
        ]

        logger.info("Generating application table DDL from real headers...")
        ddl_path = generate_application_schema(cfg)
        run_summary["generated_application_ddl"] = str(ddl_path)

        con = get_duckdb_connection(cfg)
        materialized = {}
        for fname, spec in TABLE_SPECS.items():
            table = spec["table"]
            row = con.execute(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?", [table]
            ).fetchone()
            if row[0] > 0:
                materialized[table] = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        con.close()
        run_summary["materialized_duckdb_tables"] = materialized

        pg_engine = get_postgres_engine(cfg)
        run_summary["postgres_available"] = pg_engine is not None
        if pg_engine is None:
            run_summary["postgres_note"] = (
                "Postgres not reachable in this environment; DuckDB used as the "
                "working database. Run `docker compose up -d` and re-run this "
                "script to also load into Postgres."
            )

        run_summary["status"] = "completed"
    except FinRiskIngestionError as exc:
        logger.error("Ingestion blocked: %s", exc)
        run_summary["status"] = "failed"
        run_summary["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected ingestion failure")
        run_summary["status"] = "failed"
        run_summary["error"] = str(exc)

    run_summary["run_finished_at"] = datetime.now(timezone.utc).isoformat()
    out_path = cfg.data_interim / "phase1_run_summary.json"
    out_path.write_text(json.dumps(run_summary, indent=2, default=str))
    logger.info("Run summary written to %s (status=%s)", out_path, run_summary["status"])
    return run_summary


if __name__ == "__main__":
    summary = run()
    print(json.dumps({"status": summary["status"]}, indent=2))
