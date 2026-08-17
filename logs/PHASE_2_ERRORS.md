# Phase 2 Errors

Unlike Phase 1, Phase 2's SQL pipeline ran successfully on its **first
execution** against real data (`python -m src.features.build_features`,
`data/interim/phase2_build_summary.json` → `"status": "completed"` on the
first attempt, 29.0s total). One real defect was found and fixed before
that run, during self-review of the SQL rather than via a runtime failure —
documented below per project Rule 25 ("do not hide errors") even though it
never actually threw an exception, because it would have silently produced
wrong data if it had shipped.

## 1. `UNION ALL` column misalignment in `application_base` (caught before execution)

**What would have happened**: the first draft of `application_base` used

```sql
SELECT *, TRUE AS is_train_flag FROM application_train
UNION ALL
SELECT *, NULL AS target, FALSE AS is_train_flag FROM application_test
```

Standard SQL `UNION ALL` aligns columns **positionally**, not by name.
`application_train` has 122 columns with `TARGET` in its natural position
(2nd column); `application_test` has 121 columns with no `TARGET` at all.
The two `SELECT *` lists therefore would not have lined up column-for-column
— every column from `TARGET` onward in the `application_test` branch would
have been silently assigned to the wrong output column name, corrupting the
entire application-derived feature set without necessarily raising any
error (a `VARCHAR` column landing in a `NUMERIC` column's position would
error; many others would just be silently wrong, e.g. `NAME_CONTRACT_TYPE`
values landing under `CODE_GENDER`).

**How it was caught**: identified during self-review of the SQL before ever
running it, by reasoning through what `UNION ALL` actually does with
mismatched schemas — not caught by DuckDB throwing an error, since a
name/type mismatch of this kind does not reliably error, it silently
misaligns.

**Fix**: rewrote both branches of the `UNION ALL` with **explicit, identical
column lists** in the same order (`sk_id_curr, target, amt_income_total,
...`), with the test branch supplying `NULL AS target` in the matching
position. This is also what makes the query portable to PostgreSQL, which
has the same positional-`UNION` behavior. See `database/feature_queries.sql`,
`application_base` view definition and its inline comment.

**Verification that the fix is correct**: `data/interim/phase2_feature_validation.json`
→ `checks.target_preservation` — the train-row `TARGET` distribution in the
built feature table (`0`: 282,686, `1`: 24,825) exactly matches Phase 1's
independently-measured raw distribution, and 0 test rows have a non-null
`target`. If the misalignment bug had shipped, this check would almost
certainly have failed (either a type error during table creation, or a
`target` distribution that doesn't match Phase 1's numbers).

## No other errors this phase

`src/features/build_features.py` and `src/features/validate_features.py`
both ran cleanly on first execution after the fix above. No SQL syntax
errors, no timeouts (full build: 29.0s; full validation: 1.9s — well within
this environment's per-command time limit that caused problems in Phase 1),
no memory issues.
