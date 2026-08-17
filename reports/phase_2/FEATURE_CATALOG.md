# Phase 2 — Feature Catalog (as-built)

`applicant_features`: 356,255 rows, 125 columns, one row per `SK_ID_CURR`
(grain verified: `COUNT(*) = COUNT(DISTINCT sk_id_curr)`, see
`PHASE_2_VALIDATION` results in `data/interim/phase2_feature_validation.json`).
Built by `database/feature_queries.sql`, orchestrated by
`src/features/build_features.py`.

Every feature's **final grain** is `SK_ID_CURR`. Every feature's **lineage**
is: raw source column(s) → (optional transformation) → aggregation function
→ final column. Leakage status for every SAFE feature rests on the Phase 1
empirical finding (§9 of `PHASE_1_VALIDATION.md`) that the relevant
`DAYS_*`/`MONTHS_BALANCE` field is `<= 0` for that source table; see
`LEAKAGE_DECISIONS.md` for the full per-family reasoning.

Validation-rule shorthand used below: **NN** = must be non-negative
(enforced check, 0 violations found — see validation JSON); **UNIT** = should
conceptually fall in [0,1] (checked and *reported*, not auto-corrected — see
§7 "Known out-of-range findings"); **STRUCT-0** = NULL-vs-zero semantics are
structural (no history ⇒ 0 for counts, NULL for everything else) and were
spot-checked against a real no-history applicant (`SK_ID_CURR 378485`,
passed); **FREE** = no constraint (e.g. a `DAYS_*` field, `MAX`/`MIN`/`AVG`
of an unbounded quantity).

## 1. Keys and label

| Column | Source | Meaning | Validation |
|---|---|---|---|
| `sk_id_curr` | application_train/test.SK_ID_CURR | applicant/application id | PK, unique (verified) |
| `target` | application_train.TARGET, NULL for test | label (0=no difficulty, 1=difficulty) | NULL iff `is_train=FALSE` (verified 0 violations) |
| `is_train` | derived (`TRUE` for train rows, `FALSE` for test rows) | split indicator | boolean |

## 2. Application-derived features (35 columns)

Source table: `application_train` UNION ALL `application_test` (explicit
column list, not `SELECT *`, to avoid positional misalignment from the
missing `TARGET` column in test — see `feature_queries.sql` comment).
Native grain = final grain (no aggregation).

| Feature | Source column(s) | Transformation | Meaning | Leakage | Validation |
|---|---|---|---|---|---|
| `amt_income_total`, `amt_credit`, `amt_annuity`, `amt_goods_price` | same-named raw columns | none | core loan-economics fields | SAFE | FREE (income/credit inherently >=0 in source; not re-enforced here) |
| `name_contract_type`, `code_gender`, `flag_own_car`, `flag_own_realty`, `name_income_type`, `name_education_type`, `name_family_status`, `name_housing_type` | same-named raw columns | none | categorical demographics | SAFE | categorical, no numeric constraint |
| `cnt_children`, `cnt_fam_members` | same-named raw columns | none | household size | SAFE | NN |
| `region_population_relative`, `region_rating_client` | same-named raw columns | none | region descriptors | SAFE | FREE |
| `age_years` | `DAYS_BIRTH` | `-DAYS_BIRTH/365.25` | applicant age | SAFE | should be >0; not yet range-checked in v1 validation (flagged for Phase 3) |
| `days_employed_clean` | `DAYS_EMPLOYED` | `NULL` if `=365243` (sentinel) else unchanged | days employed before application, sentinel removed | SAFE | should be <=0 when non-null |
| `is_employed` | `DAYS_EMPLOYED` | `0` if sentinel else `1` | currently-employed flag | SAFE | boolean (0/1) |
| `own_car_age` | `OWN_CAR_AGE` (raw, unmodified) | none | car age | SAFE | 65.99% null overall, ~100% null when `flag_own_car='N'` (structural, verified) |
| `days_registration`, `days_id_publish`, `days_last_phone_change` | same-named raw columns | none | days-before-application administrative events | SAFE | FREE |
| `ext_source_1`, `ext_source_2`, `ext_source_3` | same-named raw columns | none | external bureau scores | SAFE | FREE (source-documented [0,1] range, not re-enforced) |
| `ext_source_mean` | ext_source_1/2/3 | mean of non-null values | combined external score | SAFE | NULL iff all 3 source values NULL |
| `document_count` | `FLAG_DOCUMENT_2`..`FLAG_DOCUMENT_21` (20 cols) | SUM of the 20 flags | # extra documents submitted | SAFE | NN, max possible 20 |
| `obs_30_cnt_social_circle`, `def_30_cnt_social_circle` | same-named raw columns | none | social-circle size / 30-day default count | SAFE | NN |
| `social_circle_default_ratio` | above two | `def/NULLIF(obs,0)` | share of social circle in default | SAFE | UNIT |
| `amt_req_credit_bureau_year` | same-named raw column | none | # bureau enquiries, prior year | SAFE | NN |
| `hour_appr_process_start` | same-named raw column | none | hour application was processed | SAFE | 0-23 |
| `credit_to_income_ratio`, `annuity_to_income_ratio`, `credit_to_goods_ratio`, `income_per_family_member`, `annuity_to_credit_ratio` | derived, see `FEATURE_PROPOSAL.md` §1 | safe division (`NULLIF`) | leverage/affordability ratios | SAFE | NN (all inputs non-negative); not UNIT-bounded (ratios can exceed 1 legitimately) |

## 3. Bureau features (16 columns)

Source: `bureau` (1,716,428 rows). Native grain: one external credit
(`SK_ID_BUREAU`). `GROUP BY sk_id_curr` directly (0.0% orphan rate vs.
`application`, Phase 1 §3).

| Feature | Source column(s) | Aggregation | Meaning | Leakage | Validation |
|---|---|---|---|---|---|
| `bureau_credit_count` | COUNT(*) | count | # external credits on file | SAFE | NN, STRUCT-0 |
| `bureau_active_count`, `bureau_closed_count`, `bureau_bad_debt_count` | CREDIT_ACTIVE | conditional SUM | credit-status counts | SAFE | NN, STRUCT-0 |
| `bureau_active_ratio` | derived | active/NULLIF(count,0) | share of credit still open | SAFE | UNIT |
| `bureau_consumer_credit_count`, `bureau_credit_card_count`, `bureau_car_loan_count`, `bureau_mortgage_count` | CREDIT_TYPE (top 4 by frequency) | conditional SUM | credit-type mix | SAFE | NN, STRUCT-0 |
| `bureau_total_credit_sum` | AMT_CREDIT_SUM | SUM | total external exposure | SAFE | FREE (NULL if all source null) |
| `bureau_total_debt` | AMT_CREDIT_SUM_DEBT | SUM | total current external debt | SAFE | FREE |
| `bureau_debt_to_credit_ratio` | derived | debt/NULLIF(credit_sum,0) | external leverage | SAFE | NN expected (both non-negative in source) |
| `bureau_total_overdue` | AMT_CREDIT_SUM_OVERDUE | SUM | total overdue amount | SAFE | FREE |
| `bureau_max_overdue_ever` | AMT_CREDIT_MAX_OVERDUE | MAX | worst historical overdue | SAFE | FREE (65.51% source null, Phase 1) |
| `bureau_overdue_credit_count` | derived | conditional SUM | # credits currently overdue | SAFE | NN, STRUCT-0 |
| `bureau_prolonged_count` | CNT_CREDIT_PROLONG | SUM | # credit extensions | SAFE | FREE |
| `bureau_most_recent_credit_days`, `bureau_oldest_credit_days` | DAYS_CREDIT | MAX / MIN | recency/age of external credit | SAFE (verified always <=0, Phase 1 §9) | should be <=0 |
| `bureau_avg_credit_duration_days` | DAYS_CREDIT, DAYS_CREDIT_ENDDATE | AVG(enddate - credit) | average planned credit duration | SAFE (enddate is a contractual term, Phase 1 §6) | FREE |

**Excluded, documented**: `CREDIT_CURRENCY` (99.92% single value, non-informative).

## 4. Bureau-balance features (10 columns: 5 metrics × SAFE/ABLATION)

Source: `bureau_balance` (27,299,925 rows) → rolled up to `SK_ID_BUREAU`,
joined to `bureau` (many-to-one) → re-aggregated to `SK_ID_CURR`.
**11.43% of bureau_balance rows are excluded** (orphaned `SK_ID_BUREAU`, not
present in `bureau` — cannot be attributed to any applicant; Phase 1 §8).

| Feature (`_safe` / `_ablation`) | Source column(s) | Aggregation | Meaning | Leakage | Validation |
|---|---|---|---|---|---|
| `bb_months_observed_*` | COUNT under MONTHS_BALANCE filter | count | # bureau-credit-months observed | SAFE / AMBIGUOUS | NN, STRUCT-0 |
| `bb_dpd_months_count_*` | STATUS in ('1'..'5') | conditional SUM | # months with any delinquency | SAFE / AMBIGUOUS | NN, STRUCT-0 |
| `bb_severe_dpd_months_count_*` | STATUS in ('3','4','5') | conditional SUM | # months 61+ day delinquent | SAFE / AMBIGUOUS | NN, STRUCT-0 |
| `bb_dpd_ratio_*` | derived | dpd_months/NULLIF(months_observed,0) | share of months delinquent | SAFE / AMBIGUOUS | UNIT |
| `bb_max_status_severity_*` | STATUS mapped to ordinal 0-5 | MAX | worst delinquency severity observed | SAFE / AMBIGUOUS | 0-5 |

`_safe` = `MONTHS_BALANCE < 0` only. `_ablation` = `MONTHS_BALANCE <= 0`
(includes the ambiguous month-0 snapshot, 2.24% of bureau_balance rows).
See `LEAKAGE_DECISIONS.md`.

## 5. Previous-application features (16 columns)

Source: `previous_application` (1,670,214 rows). Native grain: one previous
application (`SK_ID_PREV`). `GROUP BY sk_id_curr` directly (0.0% orphan
rate vs. `application`, Phase 1 §3).

| Feature | Source column(s) | Aggregation | Meaning | Leakage | Validation |
|---|---|---|---|---|---|
| `prev_app_count` | COUNT(*) | count | # previous applications | SAFE | NN, STRUCT-0 |
| `prev_approved_count`, `prev_refused_count`, `prev_canceled_count`, `prev_unused_offer_count` | NAME_CONTRACT_STATUS | conditional SUM | outcome counts | SAFE | NN, STRUCT-0 |
| `prev_approval_rate`, `prev_refusal_rate` | derived | count/NULLIF(prev_app_count,0) | historical approval/refusal rate | SAFE | UNIT |
| `prev_cash_loan_count`, `prev_consumer_loan_count`, `prev_revolving_loan_count` | NAME_CONTRACT_TYPE | conditional SUM | previous loan-type mix | SAFE | NN, STRUCT-0 |
| `prev_avg_amt_application`, `prev_avg_amt_credit`, `prev_total_amt_credit` | AMT_APPLICATION, AMT_CREDIT | AVG / SUM | requested/credited amounts | SAFE | FREE |
| `prev_avg_credit_to_application_ratio` | derived | AVG(credit/NULLIF(application,0)) | got-more/less-than-requested | SAFE | FREE (can exceed 1) |
| `prev_avg_down_payment` | AMT_DOWN_PAYMENT | AVG | average down payment | SAFE | FREE (53.64% source null, Phase 1 — average over non-null only) |
| `prev_avg_annuity` | AMT_ANNUITY | AVG | average previous annuity | SAFE | FREE |
| `prev_avg_cnt_payment` | CNT_PAYMENT | AVG | average previous loan term | SAFE | FREE |
| `prev_most_recent_days` | DAYS_DECISION | MAX | recency of last previous application | SAFE (verified always in [-2922,-1], Phase 1 §9) | should be <0 |

## 6. POS/Cash features (10 columns)

Source: `pos_cash_balance` (10,001,358 rows). Aggregated **directly** by
`SK_ID_CURR` (not via `previous_application` — see file-header rationale in
`feature_queries.sql`; 3.41% orphan rate would otherwise be lost).

| Feature | Source column(s) | Aggregation | Meaning | Leakage | Validation |
|---|---|---|---|---|---|
| `pos_loan_count` | COUNT(DISTINCT SK_ID_PREV) | count | # distinct previous POS/cash loans | SAFE | NN, STRUCT-0 |
| `pos_record_count` | COUNT(*) | count | # monthly snapshots | SAFE | NN, STRUCT-0 |
| `pos_avg_dpd`, `pos_max_dpd` | SK_DPD | AVG / MAX | days-past-due statistics | SAFE (MONTHS_BALANCE verified always <0, Phase 1 §9) | NN |
| `pos_dpd_incidence`, `pos_severe_dpd_incidence` | derived | conditional SUM/NULLIF(count,0) | share of months delinquent (any / 30+ day) | SAFE | UNIT |
| `pos_active_ratio`, `pos_completed_ratio` | NAME_CONTRACT_STATUS | conditional SUM/NULLIF(count,0) | status mix | SAFE | UNIT |
| `pos_avg_instalments_remaining`, `pos_max_instalments_remaining` | CNT_INSTALMENT_FUTURE | AVG / MAX | remaining-installments statistics | SAFE | NN |

## 7. Credit-card features (12 columns)

Source: `credit_card_balance` (3,840,312 rows). Aggregated **directly** by
`SK_ID_CURR` (28.20% orphan rate vs. `previous_application` — the largest in
the dataset — would otherwise be lost; see `feature_queries.sql` header).

| Feature | Source column(s) | Aggregation | Meaning | Leakage | Validation |
|---|---|---|---|---|---|
| `cc_account_count` | COUNT(DISTINCT SK_ID_PREV) | count | # distinct previous credit-card accounts | SAFE | NN, STRUCT-0 |
| `cc_record_count` | COUNT(*) | count | # monthly snapshots | SAFE | NN, STRUCT-0 |
| `cc_avg_balance`, `cc_max_balance` | AMT_BALANCE | AVG / MAX | balance statistics | SAFE | FREE |
| `cc_avg_credit_limit` | AMT_CREDIT_LIMIT_ACTUAL | AVG | average credit limit | SAFE | FREE |
| `cc_avg_utilization`, `cc_max_utilization` | derived | AVG/MAX(balance/NULLIF(limit,0)) | utilization statistics | SAFE | NN expected; **not UNIT-bounded** — utilization >1 is a real, meaningful over-limit condition, not an error |
| `cc_avg_payment` | AMT_PAYMENT_TOTAL_CURRENT | AVG | average monthly payment | SAFE | FREE |
| `cc_avg_drawings_atm` | AMT_DRAWINGS_ATM_CURRENT | AVG | average ATM cash withdrawal | SAFE | FREE |
| `cc_dpd_incidence`, `cc_max_dpd` | SK_DPD | conditional SUM/NULLIF, MAX | delinquency | SAFE | UNIT / NN |
| `cc_active_ratio` | NAME_CONTRACT_STATUS | conditional SUM/NULLIF | share currently active | SAFE | UNIT |

**Missingness meaning**: ~71% of all applicants (252,697 of 356,255,
measured) have NULL for this entire family — verified structural ("never
had a Home Credit credit card"), not "unknown".

## 8. Installment/payment features (15 columns) — highest-priority family

Source: `installments_payments` (13,605,401 rows). Aggregated **directly**
by `SK_ID_CURR` (9.19% orphan rate vs. `previous_application`).

| Feature | Source column(s) | Aggregation | Meaning | Leakage | Validation |
|---|---|---|---|---|---|
| `inst_count` | COUNT(*) | count | # payment events | SAFE | NN, STRUCT-0 |
| `inst_total_prescribed`, `inst_total_paid` | AMT_INSTALMENT, AMT_PAYMENT | SUM | total due / total actually paid | SAFE | NN (spot-checked exactly against raw data for SK_ID_CURR 100003, see §9) |
| `inst_payment_completion_ratio` | derived | SUM(payment)/NULLIF(SUM(instalment),0) | overall fraction of dues paid | SAFE | **NOT strictly UNIT** — 40,027 applicants (11.2%) have ratio > 1 (overpayment/early payoff); 0 have ratio < 0. Reported, not corrected — see §10. |
| `inst_total_shortfall` | derived | SUM(instalment) - SUM(COALESCE(payment,0)) | total amount never paid | SAFE | can be 0 or positive by construction |
| `inst_avg_payment_delay`, `inst_max_payment_delay` | DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT | AVG / MAX over non-null pairs | early(-)/late(+) days, sign verified empirically this session | SAFE | FREE |
| `inst_late_payment_count`, `inst_late_payment_ratio` | derived (delay > 0) | conditional SUM / ratio | late-payment incidence | SAFE | NN / UNIT |
| `inst_severe_late_count` | derived (delay > 30) | conditional SUM | # payments >30 days late (documented assumption: threshold mirrors `TARGET`'s framing, not from official docs) | SAFE | NN |
| `inst_underpayment_count`, `inst_underpayment_ratio` | AMT_PAYMENT < AMT_INSTALMENT | conditional SUM / ratio | partial-payment incidence | SAFE | NN / UNIT |
| `inst_unpaid_record_count` | AMT_PAYMENT IS NULL | conditional SUM | # installments with no payment record (meaningful null, not random — 2,905 such rows dataset-wide, Phase 1-adjacent finding) | SAFE | NN |
| `inst_avg_instalment_amt` | AMT_INSTALMENT | AVG | average prescribed installment size | SAFE | FREE |
| `inst_most_recent_delay` | derived (window function on most recent `DAYS_INSTALMENT` per applicant) | payment_delay of most recent row | recency-weighted delay signal | SAFE | FREE |

## 9. Manual aggregation spot-check (evidence, not just a claim)

Per project rule §21, a real applicant was independently recomputed from
raw tables and compared to the feature table:

`SK_ID_CURR = 100003`: raw `installments_payments` has 25 rows summing to
`AMT_PAYMENT` = 1,618,864.65 → `applicant_features.inst_total_paid` =
1,618,864.6500000008 (floating-point rounding only, matches). Raw `bureau`
has 4 rows → `bureau_credit_count` = 4 (exact). Raw `previous_application`
has 3 rows → `prev_app_count` = 3 (exact). Full check script:
`src/features/validate_features.py`, results:
`data/interim/phase2_feature_validation.json`.

A second applicant with **zero** `bureau` and **zero** `previous_application`
rows (`SK_ID_CURR = 378485`) was checked to confirm structural-zero-vs-NULL
semantics: `bureau_credit_count = 0`, `bureau_total_debt = NULL`,
`prev_app_count = 0`, `prev_avg_annuity = NULL` — all as designed.

## 10. Known out-of-range findings (reported, not corrected)

`inst_payment_completion_ratio > 1` in 40,027 of 356,255 applicants
(11.24%); range [0.1335, 5.4851], 34,570 of those (86.4%) are only mildly
above 1 (<1.5). Zero applicants have a ratio below 0. This is consistent
with legitimate overpayment / early full payoff behavior, not a data or SQL
defect — confirmed by checking that `amt_payment > amt_instalment` on
individual rows is common in the raw table. No clipping or correction was
applied in Phase 2 per the "report first, don't auto-remove outliers" rule;
Phase 3/4 should decide whether to cap this ratio for modeling.

## 11. Redundancy notes (flagged, not resolved)

See `FEATURE_PROPOSAL.md` §8 for the full list. Most notable: `ext_source_1/2/3`
vs. `ext_source_mean` (mean is a linear combination of the three); `credit_to_income_ratio`
vs. `annuity_to_income_ratio` (shared denominator); `inst_late_payment_*` vs.
`inst_underpayment_*` (likely correlated but economically distinct).
Feature selection/reduction is explicitly deferred to Phase 3/4.
