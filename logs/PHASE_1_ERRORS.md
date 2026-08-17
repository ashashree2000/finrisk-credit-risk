# Phase 1 Errors

Every error hit during Phase 1 development, what caused it, and how it was
resolved. Nothing below was hidden, silently worked around by weakening a
requirement, or left unexplained (project Rule 25).

## 1. DuckDB `BinderException: Unexpected prepared parameter`

**When**: first run of `src/ingestion/inspect_schema.py` and
`src/ingestion/generate_application_schema.py`.

**Symptom**: every table failed to profile with
`_duckdb.BinderException: Binder Error: Unexpected prepared parameter. This
type of statement can't be prepared!`

**Cause**: the code used `con.execute("CREATE OR REPLACE VIEW v AS SELECT *
FROM read_csv_auto(?, sample_size=-1)", [path])` — DuckDB does not support
parameter binding (`?`) inside DDL statements like `CREATE VIEW`, only in
`SELECT`/`INSERT`/etc.

**Fix**: inline the (single-quote-escaped) file path directly into the SQL
string instead of using a bound parameter. Applied in both
`inspect_schema.py` and `generate_application_schema.py`.

## 2. Ingestion run silently stalled past the tool time budget

**When**: second full-pipeline run, after fixing error #1.

**Symptom**: the process ran for minutes with no further log output past
"Profiling raw tables with DuckDB..." and was eventually killed by the
calling environment's time limit; no traceback, no summary written.

**Diagnosis**: the original `profile_table()` implementation created a
DuckDB *view* over `read_csv_auto(...)` (lazy — not materialized), then
queried it once per column to get a null count. For a table with N columns,
that's N full re-scans of a CSV that can be several hundred MB, on top of a
duplicate-row check and a primary-key-uniqueness check that also each
re-scan the full file. For `previous_application.csv` (37 columns, 387MB)
this is roughly 40 full file scans in one call.

**Fix**: changed `profile_table()` to materialize a real DuckDB *table*
(`CREATE OR REPLACE TABLE ... AS SELECT * FROM read_csv_auto(...)`) once,
then run every subsequent query (row count, null counts, duplicate check,
PK check) against the materialized table. Null counts for all columns are
now computed in a single query (`SELECT SUM(CASE WHEN col IS NULL ...), ...`)
instead of one query per column. Result: each table now profiles in
1-16 seconds instead of stalling indefinitely.

Also discovered in the same debugging pass: this environment's per-command
execution has a hard wall-clock cap of roughly 180 seconds regardless of the
timeout requested, and background/`nohup`'d processes do **not** survive
between separate shell invocations here (each invocation runs in its own
process namespace) — so the full 8-table pipeline could not be run as one
long-lived background job. Worked around by adding a `profile_all(cfg,
only=[...])` parameter so each large table could be profiled in its own
short-lived process call, then running the full `load_data.py` orchestrator
once all tables were already fast to (re-)process.

## 3. `IOException: Could not remove file ...finrisk.duckdb.wal`

**When**: after error #2's fix, re-running `inspect_schema.py`.

**Symptom**: `_duckdb.IOException: IO Error: Could not remove file
".../data/interim/finrisk.duckdb.wal": Operation not permitted`.

**Cause**: the project folder (the user's selected Desktop folder, mounted
into this environment) allows creating and overwriting files but not
deleting or renaming them — confirmed directly (`rm` on an existing file in
that folder returns `Operation not permitted`; overwriting the same file's
contents in place succeeds). DuckDB needs to delete/replace its
write-ahead-log file as part of normal connection handling, which is
incompatible with that restriction.

**Fix**: moved the DuckDB working-database file out of the project folder
entirely, to a system temp directory (`$TMPDIR/finrisk_working/finrisk.duckdb`
by default), configurable via the `FINRISK_DUCKDB_PATH` environment variable
for anyone running this outside the restricted mount. See
`src/ingestion/db_utils.py` docstring and `database/README.md`.

**Side effect left in place, not hidden**: one ad-hoc diagnostic script
(`check_target_tmp.py`) was created directly in the project root by mistake
before this restriction was fully understood, and cannot be deleted for the
same reason. Its logic was superseded by the permanent, documented
`src/validation/check_target_and_known_anomalies.py`; the stray file is
harmless (not imported or referenced by anything) but is called out here
rather than silently left unexplained.
