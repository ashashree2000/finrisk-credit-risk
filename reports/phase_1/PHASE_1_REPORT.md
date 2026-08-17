# FinRisk — Phase 1 Report: Dataset Acquisition and Schema Audit

Status: **COMPLETE**. Date: 2026-08-16.

## 1. Dataset provenance

Source: [Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data),
a public Kaggle competition. The dataset was downloaded by the project owner
directly from Kaggle (manual download — the environment this project was
built in cannot reach kaggle.com, see `data/README.md` for why and for the
reproducible download procedure) and placed in `data/raw/`. No synthetic
data, no unrelated datasets, no third-party mirrors — this is the original
release, including the official `HomeCredit_columns_description.csv` data
dictionary.

## 2. Dataset inventory

All figures below are measured, not estimated (`src/ingestion/inspect_schema.py`,
run 2026-08-16). Full detail in `PHASE_1_VALIDATION.md` and
`PHASE_1_DATA_DICTIONARY.md`.

| File | Purpose | Rows | Columns | Primary key |
|---|---|---|---|---|
| `application_train.csv` | Current loan applications with known outcome | 307,511 | 122 | `SK_ID_CURR` |
| `application_test.csv` | Current loan applications to be scored | 48,744 | 121 | `SK_ID_CURR` |
| `bureau.csv` | Applicant's credits reported to the external Credit Bureau | 1,716,428 | 17 | `SK_ID_BUREAU` |
| `bureau_balance.csv` | Monthly status history of bureau credits | 27,299,925 | 3 | (`SK_ID_BUREAU`, `MONTHS_BALANCE`) |
| `previous_application.csv` | Applicant's previous applications at Home Credit | 1,670,214 | 37 | `SK_ID_PREV` |
| `POS_CASH_balance.csv` | Monthly snapshots of previous POS/cash loans | 10,001,358 | 8 | (`SK_ID_PREV`, `MONTHS_BALANCE`) |
| `credit_card_balance.csv` | Monthly snapshots of previous credit cards | 3,840,312 | 23 | (`SK_ID_PREV`, `MONTHS_BALANCE`) |
| `installments_payments.csv` | Repayment history for previous Home Credit loans | 13,605,401 | 8 | none (see below) |

Total: ~58.5M rows across 8 tables, ~2.6 GB raw CSV.

Important fields per table are documented in full in
`PHASE_1_DATA_DICTIONARY.md`; the highlights are: `application` carries the
target (`TARGET`), demographics, income/credit amounts, three external
credit-bureau scores (`EXT_SOURCE_1/2/3`), and ~60 building/apartment
descriptor columns; `bureau`/`bureau_balance` carry external (non-Home-Credit)
credit history; `previous_application` and its three children
(`POS_CASH_balance`, `credit_card_balance`, `installments_payments`) carry
the applicant's history *with Home Credit itself*.

## 3. Relationship map (verified against real data, not assumed)

```
application (SK_ID_CURR)
   |
   +--> bureau (SK_ID_CURR)                       orphan rate: 0.0%    avg 5.61 bureau rows / application
   |       |
   |       +--> bureau_balance (SK_ID_BUREAU)      orphan rate: 11.4%   avg 33.40 balance rows / bureau credit
   |
   +--> previous_application (SK_ID_CURR)          orphan rate: 0.0%    avg 4.93 previous apps / application
           |
           +--> pos_cash_balance (SK_ID_PREV)       orphan rate: 3.4%    avg 10.68 rows / previous app
           +--> credit_card_balance (SK_ID_PREV)    orphan rate: 28.2%   avg 36.82 rows / previous app
           +--> installments_payments (SK_ID_PREV)  orphan rate: 9.2%    avg 13.64 rows / previous app
```

The spec's initial architecture diagram assumes fully clean one-to-many
referential integrity. Verification (`src/ingestion/map_relationships.py`)
shows this is **not entirely true**: `bureau_balance` (11.4% orphaned) and
especially `credit_card_balance` (28.2% orphaned) reference parent keys not
present in `bureau.csv` / `previous_application.csv` respectively. This is a
known characteristic of the public Kaggle release, not an ingestion defect —
see `PHASE_1_VALIDATION.md` §8 for the full explanation and its consequence
for Phase 2 SQL (aggregations must be computed per-table and joined back to
`application` on `SK_ID_CURR`, never assumed to reach `application` through
an unbroken inner-join chain).

## 4. Data quality summary

- **Duplicates**: zero exact-duplicate rows in all 8 tables.
- **Primary keys**: every declared key is unique except `installments_payments`,
  which has no single-row key by design (multi-part payments produce
  multiple rows per installment — confirmed against Home Credit's own
  column description, not a defect).
- **Missing values**: ranges from 0% (`bureau_balance`, most of
  `pos_cash_balance`/`installments_payments`) up to 99.64%
  (`previous_application.RATE_INTEREST_PRIMARY`/`RATE_INTEREST_PRIVILEGED`,
  functionally unusable). Full table in `PHASE_1_DATA_DICTIONARY.md`.
- **Suspicious/invalid values found**:
  - `application.DAYS_EMPLOYED = 365243` in 18.01% of train rows — an
    impossible value (1,000 years) used as a placeholder, almost certainly
    for unemployed/retired applicants.
  - `application.CODE_GENDER = 'XNA'` in 4 rows — invalid category, negligible volume.
  - `bureau.DAYS_CREDIT_ENDDATE` has a long positive tail up to ~85 years —
    plausible for some loan types but likely partly data error; flagged for
    Phase 3 outlier treatment.
- **Cardinality**: all six historical tables confirmed one-to-many against
  their parent (never one-to-one or many-to-many at the declared grain).

## 5. Target variable

`TARGET` in `application_train.csv`: `0` = no repayment difficulty
(282,686 rows, 91.93%), `1` = repayment difficulty/default (24,825 rows,
8.07%). No nulls. Confirmed against Home Credit's own documentation:
"1 - client with payment difficulties: he/she had late payment more than X
days on at least one of the first Y installments of the loan." Class
imbalance is severe (~11.4:1) and must shape metric choice (not accuracy),
class-weighting/threshold strategy, and evaluation design in Phase 4.

## 6. Leakage assessment

Every table in this dataset carries a value that is, by construction,
relative to the current application's date (`DAYS_*` = days before the
current application; `MONTHS_BALANCE` = months before the current
application, both confirmed empirically to be `<= 0` almost everywhere — see
`PHASE_1_VALIDATION.md` §9). This is the load-bearing assumption behind the
whole project: it is *supposed* to be possible to build features purely
from information the lender would have had at or before the current
application's decision point. Phase 1's job is to confirm that assumption
empirically rather than trust it, and to flag every place it's ambiguous.

### Available before prediction (safe to use as-is)

- **`application` demographic/financial/process fields**
  (`AMT_INCOME_TOTAL`, `NAME_*`, `FLAG_*`, `DAYS_BIRTH`, `DAYS_ID_PUBLISH`,
  `WEEKDAY_APPR_PROCESS_START`, `HOUR_APPR_PROCESS_START`,
  `FLAG_DOCUMENT_2`-`21`, building/apartment descriptors): all describe the
  applicant or the application process itself, captured at application time.
- **`application.EXT_SOURCE_1/2/3`**: external credit-bureau scores.
  Available at application time by construction (that's their purpose), and
  the single most predictive features in this dataset per the wider Kaggle
  community's published analysis. Null rates measured: `EXT_SOURCE_1`
  56.38%, `EXT_SOURCE_2` 0.21%, `EXT_SOURCE_3` 19.83%.
- **`application.AMT_REQ_CREDIT_BUREAU_*`**: counts of credit-bureau
  enquiries in fixed lookback windows (hour/day/week/month/quarter/year)
  *before* the application — safe by construction. 13.50% null (measured).
- **`application.OBS_30/60_CNT_SOCIAL_CIRCLE`, `DEF_30/60_CNT_SOCIAL_CIRCLE`**:
  counts of the applicant's social circle with observed 30/60-day defaults,
  computed as of application time per Home Credit's documentation. 0.33% null.
- **`bureau.DAYS_CREDIT`, `bureau.DAYS_ENDDATE_FACT`**: verified empirically
  to be always `<= 0` (max 0, max 0 respectively) — always before or at the
  current application.
- **`previous_application.DAYS_DECISION`**: verified always in
  `[-2922, -1]`, strictly before the current application (never same-day).
- **`pos_cash_balance.MONTHS_BALANCE`, `credit_card_balance.MONTHS_BALANCE`,
  `installments_payments.DAYS_INSTALMENT`, `DAYS_ENTRY_PAYMENT`**: all
  verified strictly negative (never 0), i.e. every recorded event in these
  three tables is strictly before the current application — the strongest
  possible empirical evidence against temporal leakage for Home Credit's own
  loan history.

### Potentially available at prediction time (ambiguous — flagged for Phase 2 decision)

- **`bureau_balance.MONTHS_BALANCE = 0`** (2.24% of rows, 610,965 rows):
  represents the bureau credit's status in the *same calendar month* as the
  current application. Whether that snapshot was actually known at the
  moment of the application decision (vs. updated later in the same month)
  can't be determined from the data alone. Recommendation for Phase 2:
  exclude `MONTHS_BALANCE = 0` from "safe" aggregates by default, and
  build a separate ablation feature set that includes it, so its effect on
  model performance and on public-leaderboard-style validation can be
  measured directly rather than assumed away.
- **`bureau.DAYS_CREDIT_ENDDATE` (positive values, 35.1% of rows)**: future
  scheduled end date of a still-active external credit. This describes a
  *known contractual term* (like knowing your own mortgage's maturity date),
  not future repayment behavior, so it is treated as available — but it is
  called out explicitly because "positive day offset" is exactly the pattern
  that would indicate leakage if it existed anywhere else in this dataset,
  and it's worth a reader's scrutiny.

### Available only after prediction (must never be used as a feature)

- **`TARGET` itself.** Obviously excluded from the feature set; it is only
  ever the label.
- **Nothing else was found that is unambiguously post-outcome.** No table in
  this dataset carries information about the *current* application's own
  future repayment performance — that's exactly what `TARGET` encodes and
  it lives only in `application_train`, never joined into any feature table
  as an input.

### Unknown / ambiguous, deferred to Phase 2/3

- `application.OWN_CAR_AGE` null rate (65.99%) needs to be cross-checked
  against `FLAG_OWN_CAR` to confirm nulls mean "no car" rather than missing
  data on car owners — deferred to Phase 3 EDA, not a leakage question but a
  data-quality one worth resolving before feature engineering.

## 7. Proposed analytical dataset (Phase 2 preview, not built yet)

The Phase 2 modelling table will be **one row per `SK_ID_CURR`** (matching
`application`'s grain, since that's the prediction target's grain), built by:

1. Start from `application` (all 122/121 columns, `TARGET` for train rows).
2. Left-join aggregates from `bureau` (+ `bureau_balance` rolled up through
   `bureau` first) grouped by `SK_ID_CURR`: counts of active/closed credits,
   totals and max of credit/debt/overdue amounts, days-overdue statistics.
3. Left-join aggregates from `previous_application` grouped by `SK_ID_CURR`:
   application counts, approval/refusal counts and ratio, average previous
   loan amount.
4. Left-join aggregates from `pos_cash_balance`, `credit_card_balance`, and
   `installments_payments`, each first grouped by `SK_ID_PREV` (their native
   grain) and then re-grouped by `SK_ID_CURR` via `previous_application`, or
   grouped directly by `SK_ID_CURR` where that column is already present in
   the child table (it is, in all three — confirmed in
   `PHASE_1_DATA_DICTIONARY.md`).
5. Given the confirmed non-zero orphan rates (§3), aggregates are computed
   independently per source table and joined to `application` via
   `LEFT JOIN ... ON SK_ID_CURR`, never chained through intermediate
   `INNER JOIN`s that could silently drop rows.

Every specific feature (which aggregation function, which lookback window,
whether to include `bureau_balance.MONTHS_BALANCE = 0`) is a Phase 2
decision, made and justified with SQL in `database/feature_queries.sql` —
not decided here.

## 8. What Phase 1 did NOT do (by design, per project rules)

No feature engineering, no EDA beyond what's needed to validate schema/
target/leakage, no model training, no API/UI work. The working database in
this environment is DuckDB, not a live Postgres instance (see
`database/README.md`); the Postgres schema/constraints/indexes are written
and ready for `docker compose up`, but have not been executed against a
real Postgres server during this session — that is an explicit, documented
limitation, not a fabricated "loaded into Postgres" claim.
