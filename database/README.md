# Database — FinRisk

## Engine

PostgreSQL 16, run via `docker-compose.yml` in the project root:

```bash
cp .env.example .env   # edit password if you like
docker compose up -d
```

This mounts `schema.sql`, `constraints.sql`, and `indexes.sql` into
Postgres's `docker-entrypoint-initdb.d/`, so a fresh container initializes
the schema automatically on first start.

**Why Postgres, and why it isn't running inside the assistant's sandbox:**
the sandbox this project was scaffolded in has no root access and no Docker,
so a live Postgres server can't be started there. The canonical, real
database layer is the Postgres container above, run on your machine. For
in-sandbox development and validation (computing real row counts, null
rates, key uniqueness, etc. before you have Docker running), the ingestion
code in `src/ingestion/` uses DuckDB as a local stand-in — DuckDB accepts
the same schema DDL family (ANSI SQL) and requires no server process. This
is documented as an explicit engineering decision in
`logs/PROJECT_STATE.json` → `decisions`, not a silent substitution.

The DuckDB working file itself lives outside the project folder by default
(`$TMPDIR/finrisk_working/finrisk.duckdb`, override with the
`FINRISK_DUCKDB_PATH` env var) — see the docstring in `src/ingestion/db_utils.py`
for why (the sandboxed project mount disallows deleting/replacing files,
which DuckDB needs to do for its write-ahead log). If you're running this
yourself outside that sandbox, feel free to point `FINRISK_DUCKDB_PATH`
at `data/interim/finrisk.duckdb` instead.

## Identifier semantics

| Identifier | Meaning | Primary key of | Foreign key in |
|---|---|---|---|
| `SK_ID_CURR` | One CURRENT loan application (the applicant/application being scored) | `application` | `bureau`, `previous_application`, `pos_cash_balance`, `credit_card_balance`, `installments_payments` |
| `SK_ID_BUREAU` | One credit reported to the external Credit Bureau (not a Home Credit product) | `bureau` | `bureau_balance` |
| `SK_ID_PREV` | One PREVIOUS application at Home Credit itself | `previous_application` | `pos_cash_balance`, `credit_card_balance`, `installments_payments` |

Original source column names are preserved (lower-cased for Postgres
convention) rather than renamed, per project convention — e.g.
`sk_id_curr`, not `applicant_id`.

## Schema status

**CONFIRMED.** All DDL in this directory was drafted from published Home
Credit Default Risk documentation, then verified against the real CSV
headers and row counts on 2026-08-16 (`src/ingestion/inspect_schema.py`) —
zero corrections were required. See `reports/phase_1/PHASE_1_SCHEMA.md` and
`PHASE_1_VALIDATION.md` for the evidence.

The `application` table (from `application_train.csv` / `application_test.csv`,
122 columns) was intentionally not hand-drafted — it's generated directly
from the real header into `database/schema_application_generated.sql` by
`src/ingestion/generate_application_schema.py`. See the note at the bottom
of `schema.sql`.
