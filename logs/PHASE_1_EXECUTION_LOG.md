# Phase 1 Execution Log

## Environment

- OS: Ubuntu 22.04.5 LTS (aarch64), inside the assistant's sandboxed dev
  environment (not the user's own machine).
- Python: 3.10.12
- Key library versions: duckdb 1.5.5, pandas 2.3.3, pyyaml 6.0.3,
  psycopg2-binary 2.9.12, SQLAlchemy (pinned in requirements.txt, not
  exercised this session — no live Postgres server available, see below).
- Database: PostgreSQL 16 is the canonical target (`docker-compose.yml`),
  but **no live Postgres instance was available or run during this
  session** — the sandbox has no root access and no Docker
  (`which docker` returns nothing, `apt-get` fails with a permissions
  error, `sudo` is blocked by the container's no-new-privileges flag).
  DuckDB 1.5.5 was used as the working database instead, an explicit,
  documented substitution (see `database/README.md` and
  `logs/PROJECT_STATE.json` → `decisions`). Postgres schema/constraints/
  indexes were written and are ready to run via `docker compose up`, but
  have not themselves been executed against a real Postgres server.
- Network: the sandbox's outbound network is allowlisted to a small set of
  domains (pypi.org, files.pythonhosted.org, github.com confirmed
  reachable; kaggle.com, api.kaggle.com, huggingface.co, storage.googleapis.com,
  and generic internet (google.com) confirmed **blocked** with a 403 from
  the environment's proxy). This is why the dataset could not be
  auto-downloaded — see `data/README.md`.

## What happened, in order

1. Probed the environment: confirmed no Postgres/Docker/root, confirmed
   Kaggle unreachable, confirmed PyPI/GitHub reachable, confirmed DuckDB
   installable and usable as a local working database.
2. Asked the user how they wanted to source the dataset (network-restricted
   automated download was not possible). User chose to download it
   themselves via the Kaggle website.
3. Built the full project scaffold (directory structure, `.gitignore`,
   `requirements.txt`, `pyproject.toml`, `docker-compose.yml`, `.env.example`,
   `config/config.yaml`, `data/README.md` with exact download instructions)
   while waiting for the download.
4. Drafted `database/schema.sql`, `indexes.sql`, `constraints.sql` for the 6
   smaller tables from published Home Credit documentation, explicitly
   marked PROVISIONAL pending verification. Deliberately did **not**
   hand-draft the 122-column `application` table (see schema.sql header) —
   built `src/ingestion/generate_application_schema.py` to generate it from
   the real header instead.
5. Built the ingestion/validation codebase: `src/ingestion/config.py`,
   `logging_utils.py`, `validate_files.py`, `db_utils.py`, `inspect_schema.py`,
   `map_relationships.py`, `generate_application_schema.py`, `load_data.py`.
6. User confirmed the dataset was downloaded and placed at
   `data/raw/home-credit-default-risk/*.csv`; moved the 10 files up to
   `data/raw/*.csv` to match the configured layout.
7. Ran `python -m src.ingestion.validate_files` — all 8 required files plus
   2 optional files present, 0 missing, 0 unexpected.
8. First full-pipeline run hit two real bugs (DuckDB parameterized-DDL
   error, then a stall from re-scanning large CSVs once per column) — both
   diagnosed, fixed, and documented in `logs/PHASE_1_ERRORS.md` rather than
   worked around silently. A third issue (DuckDB's `.wal` file needing
   delete permission the project mount doesn't grant) was hit and fixed by
   relocating the DuckDB working file outside the project folder.
9. Re-ran schema profiling one table at a time (to fit this environment's
   per-command time limit), then the full orchestrated
   `python -m src.ingestion.load_data`, which completed end-to-end in 49.3s
   with `"status": "completed"`.
10. Ran `src/validation/check_target_and_known_anomalies.py` and
    `check_temporal_fields.py` for the target-distribution and leakage
    evidence used in the reports.
11. Generated `reports/phase_1/PHASE_1_DATA_DICTIONARY.md` programmatically
    from the verified column profiles joined with Home Credit's own
    `HomeCredit_columns_description.csv` (not hand-typed).
12. Wrote `PHASE_1_REPORT.md`, `PHASE_1_SCHEMA.md`, `PHASE_1_VALIDATION.md`
    from the actual measured results.
13. Updated `database/schema.sql` and `database/README.md` status from
    PROVISIONAL to CONFIRMED (all 6 hand-drafted tables matched the real
    data exactly; zero corrections needed).

Full command sequence: `logs/PHASE_1_COMMANDS.txt`.

## Validation performed

See `reports/phase_1/PHASE_1_VALIDATION.md` for the full results. Summary:
file presence ✓, row/column counts measured and cross-checked against the
hand-drafted schema (exact match, 6/6 tables) ✓, duplicate rows measured
(zero everywhere) ✓, primary-key uniqueness measured (holds for 7/8 tables;
the 8th, `installments_payments`, has no natural key by design, confirmed
against official documentation) ✓, foreign-key orphan rates measured (2 of 6
relationships have material orphan rates — 11.4% and 28.2% — documented, not
hidden or assumed away) ✓, target distribution measured (8.07% positive
class, severe imbalance) ✓, known anomalies found and documented
(`DAYS_EMPLOYED` sentinel value in 18.01% of rows, 4 `CODE_GENDER = 'XNA'`
rows, long-tailed `DAYS_CREDIT_ENDDATE`) ✓, temporal/leakage field ranges
measured empirically rather than assumed from documentation ✓.

## Errors

See `logs/PHASE_1_ERRORS.md` for full detail on all 3 real errors hit and
how each was diagnosed and fixed.

## Decisions

- Use DuckDB as the working database in this environment (Postgres
  unreachable/uninstallable here); Postgres via `docker-compose.yml` remains
  the canonical target for the user to run themselves.
- Store the DuckDB working file outside the project folder
  (`FINRISK_DUCKDB_PATH`, defaults to system temp dir) due to a delete
  restriction on the mounted project folder.
- Do not hand-draft the 122-column `application` table DDL; generate it
  from the verified real CSV header instead, to eliminate transcription
  risk on a table too large to safely type from memory.
- Load `application_train` and `application_test` into a single `application`
  table with an `is_train` flag and nullable `TARGET`, rather than two
  separate tables, since they share 121 of 122 columns (verified empirically:
  the only difference is `TARGET`, and the two files' `SK_ID_CURR` sets have
  zero overlap).
- Declare foreign keys as `NOT VALID` in `constraints.sql` rather than fully
  enforced, given the measured non-zero orphan rates — enforcing them would
  reject real, legitimate rows from the official dataset.
- Profile large tables one file per process invocation rather than one
  combined run, to fit this environment's per-command wall-clock limit; the
  final consolidated `load_data.py` run (which re-profiles everything in one
  process) was still verified to complete in well under that limit (49.3s)
  once the underlying performance bug was fixed.

## Assumptions (explicitly distinguished from verified facts)

- `bureau_balance.MONTHS_BALANCE = 0` rows are assumed *not* automatically
  safe for Phase 2 features (treated as ambiguous, not verified either way)
  — see `PHASE_1_REPORT.md` §6.
- The cause of the non-zero foreign-key orphan rates (§8 of
  `PHASE_1_VALIDATION.md`) is inferred from the pattern of the data and
  general knowledge of how this Kaggle dataset was constructed/released; it
  was not independently confirmed against a Home Credit or Kaggle
  changelog, since no such changelog is known to exist. The *orphan rates
  themselves* are measured facts; their *explanation* is a reasoned
  assumption, flagged as such.

## Files created (Phase 1)

Project scaffold: `README.md` (root, pending — see next steps),
`.gitignore`, `.env.example`, `requirements.txt`, `pyproject.toml`,
`docker-compose.yml`, `config/config.yaml`; `data/README.md`;
`database/schema.sql`, `indexes.sql`, `constraints.sql`,
`schema_application_generated.sql`, `README.md`; `src/ingestion/` (8
modules), `src/validation/` (2 modules); `reports/phase_1/` (4 reports);
`logs/PHASE_1_ERRORS.md`, `PHASE_1_COMMANDS.txt`, `PHASE_1_EXECUTION_LOG.md`
(this file), `PROJECT_STATE.json`.

## Files modified

`database/schema.sql`, `database/README.md` (status PROVISIONAL -> CONFIRMED,
after verification).

## Next recommended step

Phase 2 — Data Engineering + SQL: write the applicant/application-level
feature-aggregation SQL against the now-verified raw tables, respecting the
documented FK orphan rates (aggregate per-table, join back on `SK_ID_CURR`,
never chain inner joins) and the leakage boundaries established in
`PHASE_1_REPORT.md` §6 (in particular, decide and justify how to treat
`bureau_balance.MONTHS_BALANCE = 0`). Do not begin API/UI/deployment work
(project Rule 1).
