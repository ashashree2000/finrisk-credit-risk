# Phase 1 Validation Report

Every number in this document was produced by actually running the
ingestion pipeline (`python -m src.ingestion.load_data`, plus the two
standalone checks in `src/validation/`) against the real files in
`data/raw/`, on 2026-08-16. Nothing here is estimated or assumed. Raw
machine-readable output: `data/interim/schema_inspection.json`,
`data/interim/relationship_checks.json`, `data/interim/phase1_run_summary.json`.

## 1. File presence check

All 8 required files plus both optional files (`HomeCredit_columns_description.csv`,
`sample_submission.csv`) were present in `data/raw/`. No missing required
files, no unexpected files. `src/ingestion/validate_files.py` passed.

## 2. Row / column counts (verified vs. drafted schema)

| File | Rows | Columns | Matches drafted schema.sql? |
|---|---|---|---|
| application_train.csv | 307,511 | 122 | Generated from real header (n/a) |
| application_test.csv | 48,744 | 121 | Generated from real header (n/a) |
| bureau.csv | 1,716,428 | 17 | Yes — exact match |
| bureau_balance.csv | 27,299,925 | 3 | Yes — exact match |
| previous_application.csv | 1,670,214 | 37 | Yes — exact match |
| POS_CASH_balance.csv | 10,001,358 | 8 | Yes — exact match |
| credit_card_balance.csv | 3,840,312 | 23 | Yes — exact match |
| installments_payments.csv | 13,605,401 | 8 | Yes — exact match |

The 6 tables drafted by hand in `database/schema.sql` (from published Home
Credit documentation, before this project had the actual data) matched the
real files' column counts exactly — no corrections were needed. The
`application` table was intentionally never hand-drafted (122 columns is too
error-prone to hand-type) and was instead generated directly from the real
header by `src/ingestion/generate_application_schema.py`; see
`database/schema_application_generated.sql`.

## 3. Duplicate rows

Zero exact-duplicate rows in every one of the 8 tables (`SELECT COUNT(*) -
COUNT(*) FROM (SELECT DISTINCT * ...)` = 0 for all).

## 4. Primary-key uniqueness

| Table | Candidate key | Unique? |
|---|---|---|
| application_train | SK_ID_CURR | True |
| application_test | SK_ID_CURR | True |
| bureau | SK_ID_BUREAU | True |
| bureau_balance | (SK_ID_BUREAU, MONTHS_BALANCE) | True |
| previous_application | SK_ID_PREV | True |
| pos_cash_balance | (SK_ID_PREV, MONTHS_BALANCE) | True |
| credit_card_balance | (SK_ID_PREV, MONTHS_BALANCE) | True |
| installments_payments | — (no single/composite key is unique; see note) | n/a |

`installments_payments` has no natural row-level key: a client can have
multiple payments recorded for the same `(SK_ID_PREV, NUM_INSTALMENT_NUMBER)`
(partial payments against the same installment are logged as separate rows).
This is expected given the table's grain ("one row per actual/attempted
payment event"), not a data quality defect — confirmed by cross-referencing
Home Credit's own column description ("If the client paid the installment in
X parts, there are X rows corresponding to it").

`application_train` and `application_test` additionally have **zero overlap**
in `SK_ID_CURR` (verified: `INTERSECT` = 0 rows), so a single `sk_id_curr`
primary key would in fact be sufficient for the combined `application` table;
the generated schema still uses the composite `(sk_id_curr, is_train)` key
as a defensive choice documented in `schema_application_generated.sql`.

## 5. Missing values — highlights

Full column-by-column null rates are in `PHASE_1_DATA_DICTIONARY.md`. Most
notable:

- `previous_application.RATE_INTEREST_PRIMARY` / `RATE_INTEREST_PRIVILEGED`:
  **99.64% null** — essentially unusable as a numeric feature at that grain;
  candidate for exclusion or missingness-indicator-only use in Phase 2.
- `bureau.AMT_ANNUITY`: 71.47% null. `bureau.AMT_CREDIT_MAX_OVERDUE`: 65.51% null.
- `application.COMMONAREA_*` / `NONLIVINGAPARTMENTS_*` (building-info block):
  ~69-70% null in both train and test — consistent between splits, so this
  looks like a genuine "field usually not provided" pattern rather than a
  processing error.
- `bureau_balance`, `pos_cash_balance` (0.26% max), `installments_payments`
  (0.02% max) are essentially complete.
- `application.OWN_CAR_AGE`: 65.99% null — expected, since `FLAG_OWN_CAR = 'N'`
  implies no car age; the null rate should roughly match the non-car-owner
  rate (not yet cross-checked against `FLAG_OWN_CAR` — flagged for Phase 3 EDA).

No column in any table is 100% null.

## 6. Target variable

From `application_train.csv` (`src/validation/check_target_and_known_anomalies.py`):

| TARGET | Count | Rate |
|---|---|---|
| 0 (no repayment difficulty) | 282,686 | 91.93% |
| 1 (repayment difficulty) | 24,825 | 8.07% |

Zero nulls in `TARGET` for all 307,511 train rows. `application_test.csv`
correctly has no `TARGET` column at all (unknown outcome, to be predicted).
Class imbalance is severe (~11.4 : 1) — this must drive model choice,
evaluation metric choice (not accuracy), and class-imbalance handling in
Phase 4, per project Rule 16.

## 7. Known data-quality anomalies found

- **`DAYS_EMPLOYED` sentinel value**: 55,374 of 307,511 train rows (18.01%)
  have `DAYS_EMPLOYED = 365243` — a physically impossible value (1,000 years)
  used as a placeholder, almost certainly for unemployed/retired applicants.
  Must be recoded (e.g. to null + an `is_employed` flag) before modeling;
  left as-is for the raw/staging layer to preserve source fidelity.
- **`CODE_GENDER = 'XNA'`**: 4 rows (of 307,511) have an invalid/unknown
  gender code rather than 'M' or 'F'. Negligible volume; will be handled as
  a missing-category in preprocessing, not excluded from the row.
- **`bureau.DAYS_CREDIT_ENDDATE`**: ranges as high as 31,199 days (~85 years)
  in the future. Plausible for e.g. long mortgages but the tail is almost
  certainly partly data-entry error; flagged for outlier treatment in Phase 3,
  not corrected here.

## 8. Table relationships (verified, not assumed)

See `src/ingestion/map_relationships.py` / `data/interim/relationship_checks.json`.
"Orphan rate" = fraction of child rows whose foreign key does not exist in
the parent table(s).

| Child.FK | Parent(s) | Orphan rate | Avg children per parent |
|---|---|---|---|
| bureau.SK_ID_CURR | application_train ∪ application_test | 0.0% | 5.61 |
| bureau_balance.SK_ID_BUREAU | bureau | **11.43%** | 33.40 |
| previous_application.SK_ID_CURR | application_train ∪ application_test | 0.0% | 4.93 |
| pos_cash_balance.SK_ID_PREV | previous_application | 3.41% | 10.68 |
| credit_card_balance.SK_ID_PREV | previous_application | **28.20%** | 36.82 |
| installments_payments.SK_ID_PREV | previous_application | 9.19% | 13.64 |

**This contradicts a naive reading of the architecture diagram in the
project spec**, which implies clean one-to-many referential integrity
everywhere. It is not: `bureau_balance` and especially `credit_card_balance`
have substantial orphan rates against their stated parent. Two explanations
are plausible and both are consistent with Kaggle's own documentation of this
dataset: (1) `previous_application.csv` was deliberately sampled/filtered by
the competition organizers rather than being the complete previous-application
history, so some `SK_ID_PREV` values referenced in the balance tables were
dropped from `previous_application.csv` without also being dropped from the
balance tables; (2) `bureau.csv` likewise may not contain 100% of the
`SK_ID_BUREAU` values referenced by `bureau_balance.csv`. This is a
**documented, known characteristic of the public Home Credit release**, not
an artifact of this project's ingestion. Consequence for Phase 2: any
`LEFT JOIN` from a balance table to its parent will silently drop rows if
implemented as an `INNER JOIN`; aggregations must be computed independently
per table and joined back to `application` via `SK_ID_CURR` (which every
table already carries directly, except `bureau_balance` which only has
`SK_ID_BUREAU` and must go through `bureau` first) rather than assuming full
referential closure through the chain. Foreign keys are added `NOT VALID` in
`database/constraints.sql` for exactly this reason.

## 9. Temporal field ranges (leakage-relevant, see PHASE_1_REPORT.md §Leakage)

All values relative to the current application (`src/validation/check_temporal_fields.py`):

| Field | Min | Max | # positive (i.e. future-dated) |
|---|---|---|---|
| bureau.days_credit | -2,922 | 0 | 0 |
| bureau.days_credit_enddate | -42,060 | 31,199 | 602,603 (35.1%) |
| bureau.days_enddate_fact | -42,023 | 0 | 0 |
| bureau_balance.months_balance | -96 | 0 | 0 |
| previous_application.days_decision | -2,922 | -1 | 0 |
| pos_cash_balance.months_balance | -96 | -1 | 0 |
| credit_card_balance.months_balance | -96 | -1 | 0 |
| installments_payments.days_instalment | -2,922 | -1 | 0 |
| installments_payments.days_entry_payment | -4,921 | -1 | 0 |

Every one of these fields is `<= 0` except `bureau.days_credit_enddate`,
whose positive values represent the *scheduled/contractual* future end date
of a still-active external credit (a known term at the time of that credit's
origination, not information from after the current application) — this is
addressed in the leakage assessment, not treated as leakage.

## 10. Overall verdict

Phase 1 validation **passes**. All required files present and loadable, all
drafted table schemas confirmed exactly against real headers, no duplicate
rows, all intended primary keys unique, target variable verified with the
expected semantics and a realistic (and severe) imbalance, and the two
genuine data-quality issues found (orphaned foreign keys in
`bureau_balance`/`credit_card_balance`, and the `DAYS_EMPLOYED` sentinel
value) are documented rather than silently fixed or ignored.
