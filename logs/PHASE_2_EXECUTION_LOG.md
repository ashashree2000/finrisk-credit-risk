# Phase 2 Execution Log

## Environment

Same as Phase 1 (`logs/PHASE_1_EXECUTION_LOG.md` → Environment): Ubuntu
22.04.5 (aarch64) assistant sandbox, Python 3.10.12, DuckDB 1.5.5 as the
working database (Postgres 16 remains the canonical, unexecuted target —
`data/interim/phase2_build_summary.json` → `"engine": "duckdb"`,
`"postgres_executed": false`). No environment changes since Phase 1.

## What happened, in order

1. Re-read `reports/phase_1/*.md`, `database/schema*.sql`,
   `logs/PROJECT_STATE.json`, and `logs/PHASE_1_EXECUTION_LOG.md` (already in
   context from authoring them in this same session; re-confirmed the exact
   verified numbers before using any of them, per instruction not to
   substitute assumptions for measured facts).
2. Ran a set of additional empirical pre-investigation queries not covered
   in Phase 1 but needed to design real (not assumed) features: category
   distributions for `bureau.CREDIT_ACTIVE`/`CREDIT_TYPE`/`CREDIT_CURRENCY`,
   `bureau_balance.STATUS`, `previous_application.NAME_CONTRACT_STATUS`/
   `NAME_CONTRACT_TYPE`, `pos_cash_balance`/`credit_card_balance.NAME_CONTRACT_STATUS`;
   the `FLAG_OWN_CAR`/`OWN_CAR_AGE` null cross-tab; the installments
   payment-delay sign convention; zero-value/null edge cases for planned
   ratio denominators (`AMT_CREDIT_LIMIT_ACTUAL=0` in credit_card_balance,
   `AMT_INSTALMENT=0` in installments_payments). All results are quoted with
   exact numbers in `reports/phase_2/FEATURE_PROPOSAL.md`.
3. Wrote `reports/phase_2/FEATURE_PROPOSAL.md` (~110-120 proposed features
   across 7 families), reviewed it internally for leakage, redundancy,
   orphan-key handling, and business relevance before writing any
   implementation SQL (§8 of that document).
4. Implemented `database/feature_queries.sql`: 8 modular
   `CREATE OR REPLACE VIEW`/`TABLE` statements (`application_base`,
   `bureau_features`, `bureau_balance_by_bureau`, `bureau_balance_features`,
   `previous_application_features`, `pos_features`, `credit_card_features`,
   `installment_features`, `applicant_features`), aggregate-then-LEFT-JOIN
   architecture throughout, safe division (`NULLIF`) on every ratio.
5. During self-review (before ever executing the SQL), found and fixed a
   `UNION ALL` column-misalignment defect in `application_base` — see
   `logs/PHASE_2_ERRORS.md` #1 for full detail.
6. Built `src/features/build_features.py` (orchestrator: splits and executes
   `feature_queries.sql`'s statements against DuckDB, attempts Postgres too
   if reachable, writes `data/interim/phase2_build_summary.json`) and
   `src/features/validate_features.py` (grain/row-preservation/target-
   preservation/duplicate/null-profile/range/infinite-value/manual-spot-check
   validation, writes `data/interim/phase2_feature_validation.json`).
7. Ran `python -m src.features.build_features`: completed successfully on
   the first execution in 29.0s (`applicant_features`: 356,255 rows, 125
   columns, grain check passed inline).
8. Ran `python -m src.features.validate_features`: completed in 1.9s, all
   automated checks passed, including a manual spot-check of a real
   applicant (`SK_ID_CURR 100003`) against independently-recomputed raw
   aggregates, and a structural-zero-vs-NULL spot-check
   (`SK_ID_CURR 378485`, an applicant with no bureau/previous-application
   history at all).
9. Investigated the one reported-but-not-corrected validation finding
   (`inst_payment_completion_ratio > 1` for 40,027 applicants) to confirm it
   reflects legitimate overpayment behavior rather than a SQL defect (0
   applicants below 0; 86.4% of violations are mild, <1.5).
10. Wrote `reports/phase_2/FEATURE_CATALOG.md` (as-built, per-family tables
    with source/aggregation/meaning/leakage/validation-rule for all 122
    feature columns), `LEAKAGE_DECISIONS.md`, `DATA_CLEANING_DECISIONS.md`,
    and `PHASE_2_REPORT.md`.

## Validation performed

See `reports/phase_2/PHASE_2_REPORT.md` §9 for the full results table.
Summary: grain ✓, row preservation ✓ (356,255 = 356,255, zero applicants
lost or gained), target preservation ✓ (exact match to Phase 1's measured
distribution), no duplicate keys ✓, no fully-null columns ✓, no negative
values in 39 non-negative-constrained columns ✓, no infinite values in any
ratio/utilization/incidence column ✓, manual aggregation spot-check against
raw tables for a real applicant ✓ (exact match, floating-point rounding
only), structural-zero-vs-NULL semantics spot-check ✓. One finding reported
and investigated but deliberately not auto-corrected
(`inst_payment_completion_ratio` outlier tail).

## Errors

See `logs/PHASE_2_ERRORS.md`. One real defect (SQL `UNION ALL` column
misalignment) was caught during self-review before execution and fixed; the
pipeline then ran cleanly on its first actual execution.

## Decisions

- Aggregate `pos_cash_balance`, `credit_card_balance`, and
  `installments_payments` directly by `SK_ID_CURR` rather than via
  `previous_application`/`SK_ID_PREV`, to avoid losing the 3.41%/28.20%/9.19%
  of rows Phase 1 measured as orphaned against `previous_application`.
- Build both SAFE and ABLATION variants of every `bureau_balance` feature
  rather than choosing one, given the ambiguous month-0 snapshot (Phase 1 §6).
- No global imputation in Phase 2; only two structural cleaning decisions
  (`DAYS_EMPLOYED` sentinel, `OWN_CAR_AGE` left as-is after confirming
  structural nullity) applied in the analytical layer only, raw tables
  untouched.
- Exclude `bureau.CREDIT_CURRENCY` (99.92% single value) and the ~40
  building/apartment `_AVG`/`_MODE`/`_MEDI` application columns as a block,
  for redundancy/interpretability, not leakage, reasons.
- Consolidate the 20 individual `FLAG_DOCUMENT_*` flags into one
  `document_count` feature rather than keeping all 20.
- Report the `inst_payment_completion_ratio > 1` outlier tail rather than
  clipping it, per the "report outliers, don't auto-remove" validation rule.

## Assumptions

- `DAYS_EMPLOYED = 365243` is assumed to mean "not currently employed";
  inferred from the value's obvious invalidity, not confirmed by Home
  Credit's own column documentation (see `DATA_CLEANING_DECISIONS.md` §1).
- The "30 days" severity threshold used in `pos_severe_dpd_incidence` and
  `inst_severe_late_count` is a judgment call for interpretability, not
  derived from an official definition (see `LEAKAGE_DECISIONS.md`).

## Files created

`database/feature_queries.sql`; `src/features/build_features.py`,
`src/features/validate_features.py`; `reports/phase_2/FEATURE_PROPOSAL.md`,
`FEATURE_CATALOG.md`, `DATA_CLEANING_DECISIONS.md`, `LEAKAGE_DECISIONS.md`,
`PHASE_2_REPORT.md`; `logs/PHASE_2_ERRORS.md`, `PHASE_2_COMMANDS.txt`,
`PHASE_2_EXECUTION_LOG.md` (this file), updated `logs/PROJECT_STATE.json`.

## Files modified

None outside `logs/` (Phase 1 artifacts were not changed).

## Next recommended step

External/self review of Phase 2 outputs before starting Phase 3. Phase 3
(EDA) should focus on: feature distributions (especially the ~122 new
engineered features, not just the 122 raw application columns already
profiled in Phase 1), missingness patterns across the historical-feature
families (particularly the ~71% structural-null credit-card family and the
56% null `ext_source_1`), outlier characterization (the
`inst_payment_completion_ratio` tail and any others EDA surfaces),
correlation analysis targeting the redundancy pairs flagged in
`FEATURE_CATALOG.md` §11, class-imbalance-aware visualization (8.07%
positive rate), and a preprocessing-strategy recommendation for Phase 4.
Do not begin model training, hyperparameter tuning, or any API/UI/deployment
work until Phase 3 is complete and reviewed (project rule).
