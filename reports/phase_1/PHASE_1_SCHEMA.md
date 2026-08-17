# Phase 1 Schema Report

## Status: CONFIRMED (verified against real data on 2026-08-16)

`database/schema.sql`, `database/indexes.sql`, and `database/constraints.sql`
were originally drafted from published Home Credit Default Risk
documentation before this project had the actual dataset. Every drafted
table has since been checked column-by-column and row-count-by-row-count
against the real CSVs (`src/ingestion/inspect_schema.py`,
`reports/phase_1/PHASE_1_VALIDATION.md` §2) and required zero corrections.
`application` (122 columns) was never hand-drafted — it is generated
directly from the verified real header by
`src/ingestion/generate_application_schema.py` into
`database/schema_application_generated.sql`.

## Engine

PostgreSQL 16 (`docker-compose.yml`). See `database/README.md` for why the
working database used *during this assistant session* is DuckDB rather than
a live Postgres server, and how to bring up the real Postgres instance
yourself.

## Tables

| Table | Grain (one row per...) | Primary key |
|---|---|---|
| `application` | current loan application | (`sk_id_curr`, `is_train`) — see note below |
| `bureau` | one credit reported to the external Credit Bureau | `sk_id_bureau` |
| `bureau_balance` | one month of one bureau credit's status | (`sk_id_bureau`, `months_balance`) |
| `previous_application` | one previous Home Credit application | `sk_id_prev` |
| `pos_cash_balance` | one month of one previous POS/cash loan | (`sk_id_prev`, `months_balance`) |
| `credit_card_balance` | one month of one previous credit card | (`sk_id_prev`, `months_balance`) |
| `installments_payments` | one (attempted) installment payment event | none — see PHASE_1_VALIDATION.md §4 |

**`application` primary key note**: `application_train` and
`application_test` were verified to have zero overlapping `SK_ID_CURR`
values, so `sk_id_curr` alone would be a sufficient key for the union. The
composite `(sk_id_curr, is_train)` key is kept anyway as a defensive choice
that costs nothing and would still be correct even if a future data refresh
introduced overlapping ids.

## Identifier semantics

See `database/README.md` for the full `SK_ID_CURR` / `SK_ID_BUREAU` /
`SK_ID_PREV` explanation. Original source column names are preserved
(lower-cased) rather than renamed.

## Relationship map (verified, corrected from the spec's assumed diagram)

```
application (sk_id_curr)
   |
   +--> bureau (sk_id_curr)                       orphan rate: 0.0%
   |       |
   |       +--> bureau_balance (sk_id_bureau)      orphan rate: 11.4%  <-- NOT fully clean
   |
   +--> previous_application (sk_id_curr)          orphan rate: 0.0%
           |
           +--> pos_cash_balance (sk_id_prev)       orphan rate: 3.4%
           +--> credit_card_balance (sk_id_prev)    orphan rate: 28.2% <-- NOT fully clean
           +--> installments_payments (sk_id_prev)  orphan rate: 9.2%
```

The project spec's architecture diagram assumes clean one-to-many
referential integrity throughout. Verification shows two of the six
child->parent relationships have materially non-zero orphan rates — see
`PHASE_1_VALIDATION.md` §8 for the evidence and explanation. This is why
`database/constraints.sql` adds all foreign keys as `NOT VALID` rather than
fully enforced: enforcing them would reject real rows that exist in the
official dataset.

## Cardinality (verified)

| Relationship | Avg children per parent |
|---|---|
| bureau per application | 5.61 |
| bureau_balance per bureau credit | 33.40 |
| previous_application per application | 4.93 |
| pos_cash_balance per previous_application | 10.68 |
| credit_card_balance per previous_application | 36.82 |
| installments_payments per previous_application | 13.64 |

All confirmed one-to-many (never one-to-one, never many-to-many at the
declared grain).

## Design decisions

1. **Raw/staging layer only in Phase 1.** These 7 tables mirror the source
   CSVs structurally (renamed to lowercase, typed, keyed, indexed) — no
   business logic or aggregation. Phase 2 builds the analytical
   applicant-level feature table on top of this layer via SQL.
2. **`NOT VALID` foreign keys.** Given the measured orphan rates, enforcing
   FKs at load time would fail on legitimate rows. Constraints are declared
   for documentation/intent and can be selectively `VALIDATE`d per-table
   once Phase 2 decides how to handle orphaned children (drop vs. keep with
   NULL join).
3. **DuckDB as the working database in this environment; Postgres as the
   canonical target.** See `database/README.md`.
