"""Phase 1 step 18 (application table only): generate the Postgres DDL for
`application_train` / `application_test` from the REAL CSV header + DuckDB's
inferred types, instead of hand-typing ~122 columns from memory (see
database/schema.sql header for why).

TARGET is only present in application_train.csv. Both files share every
other column, so a single `application` table is generated with TARGET
nullable (NULL for the application_test rows, which is the correct
semantics: those applicants' outcomes are simply unknown, not "no default").
An `is_train` boolean flags provenance.
"""
from __future__ import annotations

from pathlib import Path

from .config import FinRiskConfig, load_config
from .db_utils import get_duckdb_connection
from .logging_utils import get_logger

DUCKDB_TO_PG = {
    "BIGINT": "BIGINT",
    "HUGEINT": "NUMERIC",
    "INTEGER": "INTEGER",
    "SMALLINT": "SMALLINT",
    "DOUBLE": "NUMERIC",
    "FLOAT": "NUMERIC",
    "VARCHAR": "TEXT",
    "BOOLEAN": "BOOLEAN",
    "DATE": "DATE",
    "TIMESTAMP": "TIMESTAMP",
}


def generate(cfg: FinRiskConfig) -> Path:
    logger = get_logger(__name__, cfg.logs_dir)
    train_path = cfg.data_raw / "application_train.csv"
    test_path = cfg.data_raw / "application_test.csv"

    if not train_path.exists():
        raise FileNotFoundError(f"{train_path} not found — cannot generate application schema.")

    con = get_duckdb_connection(cfg)
    # Reuse the tables materialized by inspect_schema.profile_all() if
    # already present (avoids re-parsing the ~185MB of CSV a second time);
    # create them if this module is run standalone.
    escaped_train = str(train_path).replace("'", "''")
    con.execute(
        "CREATE TABLE IF NOT EXISTS application_train AS "
        f"SELECT * FROM read_csv_auto('{escaped_train}', sample_size=200000)"
    )
    schema_rows = con.execute("DESCRIBE application_train").fetchall()

    train_cols = {r[0] for r in schema_rows}
    if test_path.exists():
        escaped_test = str(test_path).replace("'", "''")
        con.execute(
            "CREATE TABLE IF NOT EXISTS application_test AS "
            f"SELECT * FROM read_csv_auto('{escaped_test}', sample_size=200000)"
        )
        test_schema = con.execute("DESCRIBE application_test").fetchall()
        test_cols = {r[0] for r in test_schema}
        only_in_train = train_cols - test_cols
        only_in_test = test_cols - train_cols
        if only_in_train != {"TARGET"}:
            logger.warning(
                "application_train has columns not in application_test beyond "
                "TARGET (unexpected): %s", only_in_train - {"TARGET"},
            )
        if only_in_test:
            logger.warning("application_test has columns not in application_train: %s", only_in_test)

    lines = ["CREATE TABLE IF NOT EXISTS application (", "    is_train BOOLEAN NOT NULL,"]
    for col, dtype, *_ in schema_rows:
        pg_type = DUCKDB_TO_PG.get(dtype, "TEXT")
        col_lower = col.lower()
        if col_lower == "sk_id_curr":
            lines.append(f"    {col_lower} BIGINT NOT NULL,")
        else:
            lines.append(f"    {col_lower} {pg_type},")
    lines.append("    PRIMARY KEY (sk_id_curr, is_train)")
    lines.append(");")
    ddl = "\n".join(lines)

    out_path = cfg.project_root / "database" / "schema_application_generated.sql"
    header = (
        "-- AUTO-GENERATED from the real application_train.csv / "
        "application_test.csv headers via\n"
        "-- src/ingestion/generate_application_schema.py — do not hand-edit; "
        "regenerate instead.\n"
        "-- PRIMARY KEY is (sk_id_curr, is_train) rather than sk_id_curr alone "
        "because the raw train and test splits are loaded into the same table "
        "and, in principle, could share an id space; this has been verified "
        "empirically in PHASE_1_VALIDATION.md.\n\n"
    )
    con.close()

    out_path.write_text(header + "SET search_path TO finrisk, public;\n\n" + ddl + "\n")
    logger.info("Wrote generated application schema to %s (%d columns)", out_path, len(schema_rows) + 1)
    return out_path


if __name__ == "__main__":
    cfg = load_config()
    path = generate(cfg)
    print(f"Wrote {path}")
