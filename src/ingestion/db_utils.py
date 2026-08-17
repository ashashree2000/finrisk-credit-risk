"""Database connection helpers.

Two backends are supported:

- DuckDB: always available, no server needed. This is the working database
  used for Phase 1 inspection/validation in any environment without a
  running Postgres server (e.g. the sandbox this project was originally
  scaffolded in). It reads standard SQL and can query CSVs directly and
  efficiently without loading everything into pandas.

  The DuckDB file itself lives OUTSIDE the project folder by default
  (system temp dir, override with the FINRISK_DUCKDB_PATH env var) rather
  than under data/interim/. DuckDB needs to delete/replace its own
  write-ahead-log file on connect, and the project folder on the sandbox
  this was built in is mounted read-write-but-no-delete (files can be
  overwritten but not unlinked) — writing the DuckDB file there causes a
  hard IOException. This is purely a workspace-mount quirk of the assistant
  sandbox, not a property of the data pipeline itself; on a normal
  filesystem (i.e. when you run this yourself), set FINRISK_DUCKDB_PATH to
  wherever you'd like the working database to live.

- PostgreSQL (via docker-compose.yml + .env): the canonical target database
  for this project (project Rule 7). If the environment variables in
  config/config.yaml's `database` section resolve to a reachable Postgres
  instance, get_postgres_engine() returns a working SQLAlchemy engine;
  otherwise it returns None and logs why, rather than failing the whole
  pipeline. This decision is recorded in logs/PROJECT_STATE.json.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Optional

import duckdb

from .config import FinRiskConfig
from .logging_utils import get_logger


def get_duckdb_path(cfg: FinRiskConfig) -> Path:
    override = os.environ.get("FINRISK_DUCKDB_PATH")
    if override:
        return Path(override)
    return Path(tempfile.gettempdir()) / "finrisk_working" / "finrisk.duckdb"


def get_duckdb_connection(cfg: FinRiskConfig) -> duckdb.DuckDBPyConnection:
    db_path = get_duckdb_path(cfg)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(db_path))


def get_postgres_engine(cfg: FinRiskConfig):
    """Return a SQLAlchemy engine for Postgres, or None if unreachable.

    Never raises — Postgres is optional in environments where it can't be
    run (see db_utils module docstring). Callers should check for None.
    """
    logger = get_logger(__name__, cfg.logs_dir)
    env = cfg.db_env()
    if not all([env["host"], env["port"], env["dbname"], env["user"], env["password"]]):
        logger.warning(
            "Postgres environment variables not fully set (see .env.example); "
            "skipping Postgres connection, using DuckDB only."
        )
        return None

    try:
        from sqlalchemy import create_engine, text

        url = (
            f"postgresql+psycopg2://{env['user']}:{env['password']}"
            f"@{env['host']}:{env['port']}/{env['dbname']}"
        )
        engine = create_engine(url, connect_args={"connect_timeout": 5})
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        logger.info("Connected to Postgres at %s:%s/%s", env["host"], env["port"], env["dbname"])
        return engine
    except Exception as exc:  # noqa: BLE001 - we deliberately want to degrade gracefully
        logger.warning("Postgres unreachable (%s); falling back to DuckDB only.", exc)
        return None
