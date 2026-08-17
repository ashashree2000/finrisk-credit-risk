# Phase 2 — Feature Proposal

Status: proposal, reviewed internally before implementation (see §8). Grounded
in Phase 1's verified facts (`reports/phase_1/`) plus a set of additional
empirical checks run specifically for this proposal (category distributions,
the `FLAG_OWN_CAR`/`OWN_CAR_AGE` relationship, the payment-delay sign
convention, `bureau_balance.STATUS` value meanings) — every number below was
measured against the real loaded data, not assumed from documentation alone.
Raw evidence: see the `Empirical basis` note at the end of each section.

Target: **~110 features**, one row per `SK_ID_CURR`, in 7 families. This sits
inside the requested 50-120 range and is justified per-family below rather
than maximized.

## Guiding rule for every family

Aggregate each historical source independently to `SK_ID_CURR` grain, then
`LEFT JOIN` every aggregate back onto `application`. Never chain historical
tables together with `INNER JOIN` before aggregating (Phase 1 measured
non-trivial FK orphan rates — chaining would silently drop rows). All ratio
features use safe division (`NULLIF(denominator, 0)`, yielding `NULL` rather
than `inf`/error on a zero or missing denominator).

---

## 1. Application-derived features (~30)

Source: `application` (from `application_train`/`application_test`, verified
122/121 columns). Native grain = final grain (`SK_ID_CURR`), so no
aggregation is needed — these are selections and derivations, not rollups.

**Selection principle**: do not copy all 122 columns. Keep columns that are
(a) financially interpretable on their own, (b) not near-duplicates of a
kept column (e.g. the ~40 `_AVG`/`_MODE`/`_MEDI` building-quality columns are
excluded as a block — they measure the same underlying apartment/building
characteristics three ways each, are 60-70% null, and are one step removed
from credit risk; if Phase 3 EDA shows a strong univariate signal from one,
it can be added back with justification then), (c) not one of the 20
individual `FLAG_DOCUMENT_*` flags (kept as one aggregate count instead, see
below — 20 near-binary indicators each >99% "0" is exactly the kind of
arbitrary-column-count inflation the project rules warn against).

| Feature | Source column(s) | Meaning | Leakage | Missingness meaning |
|---|---|---|---|---|
| `sk_id_curr`, `target`, `is_train` | as-is | keys / label | n/a (label excluded from features) | `target` NULL = test row (expected) |
| `amt_income_total` | AMT_INCOME_TOTAL | applicant income | SAFE | none (0% null, Phase 1) |
| `amt_credit` | AMT_CREDIT | requested credit amount | SAFE | none |
| `amt_annuity` | AMT_ANNUITY | loan annuity (payment size) | SAFE | 0.00-0.02% null |
| `amt_goods_price` | AMT_GOODS_PRICE | price of goods financed | SAFE | 0.09% null |
| `name_contract_type` | NAME_CONTRACT_TYPE | cash vs. revolving loan | SAFE | none |
| `code_gender` | CODE_GENDER | gender (incl. rare 'XNA', 4 rows, Phase 1) | SAFE | none |
| `flag_own_car` | FLAG_OWN_CAR | owns a car (Y/N) | SAFE | none |
| `flag_own_realty` | FLAG_OWN_REALTY | owns realty (Y/N) | SAFE | none |
| `cnt_children` | CNT_CHILDREN | number of children | SAFE | none |
| `cnt_fam_members` | CNT_FAM_MEMBERS | family size | SAFE | ~0% null |
| `name_income_type` | NAME_INCOME_TYPE | employment/income category | SAFE | none |
| `name_education_type` | NAME_EDUCATION_TYPE | education level | SAFE | none |
| `name_family_status` | NAME_FAMILY_STATUS | marital status | SAFE | none |
| `name_housing_type` | NAME_HOUSING_TYPE | housing situation | SAFE | none |
| `region_population_relative` | REGION_POPULATION_RELATIVE | normalized region population density | SAFE | none |
| `region_rating_client` | REGION_RATING_CLIENT | Home Credit's own region risk rating | SAFE | none |
| `age_years` | `-DAYS_BIRTH / 365.25` | applicant age in years | SAFE | none |
| `days_employed_clean` | DAYS_EMPLOYED, sentinel-cleaned | see §DATA_CLEANING_DECISIONS | SAFE | NULL where sentinel (=18.01% of train, Phase 1) |
| `is_employed` | derived from DAYS_EMPLOYED sentinel | 0/1 currently-employed flag | SAFE | none (always derivable) |
| `own_car_age` | OWN_CAR_AGE (raw, unmodified) | car age in years | SAFE | 65.99% null overall; **verified structural**: null in 100% of `FLAG_OWN_CAR='N'` rows (202,924/202,924) and only 5/104,587 `='Y'` rows — see §DATA_CLEANING_DECISIONS |
| `days_registration` | DAYS_REGISTRATION | days before application since registration change | SAFE | ~0% null |
| `days_id_publish` | DAYS_ID_PUBLISH | days before application since ID document change | SAFE | none |
| `days_last_phone_change` | DAYS_LAST_PHONE_CHANGE | days before application since phone change | SAFE | ~0% null |
| `ext_source_1/2/3` | EXT_SOURCE_1/2/3 | external bureau risk scores | SAFE (available-at-application by construction, Phase 1 §6) | 56.38% / 0.21% / 19.83% null (Phase 1) — meaningful, not imputed here |
| `ext_source_mean` | AVG of non-null EXT_SOURCE_1/2/3 | combined external score | SAFE | NULL only if all three are null |
| `document_count` | `SUM` of the 20 `FLAG_DOCUMENT_2..21` flags | how many extra documents were submitted | SAFE | none |
| `obs_30_cnt_social_circle`, `def_30_cnt_social_circle` | as-is | applicant's social circle size / default count (30-day) observed at application | SAFE (per Home Credit documentation, computed as of application) | 0.33% null |
| `social_circle_default_ratio` | `DEF_30_CNT_SOCIAL_CIRCLE / NULLIF(OBS_30_CNT_SOCIAL_CIRCLE,0)` | share of observed social circle with a default | SAFE | NULL if `OBS_30=0` or either source is null |
| `amt_req_credit_bureau_year` | AMT_REQ_CREDIT_BUREAU_YEAR | # bureau enquiries in prior year | SAFE (backward-looking window, Phase 1) | 13.50% null |
| `hour_appr_process_start` | HOUR_APPR_PROCESS_START | hour of day application was processed | SAFE | none |
| `credit_to_income_ratio` | `AMT_CREDIT / NULLIF(AMT_INCOME_TOTAL,0)` | leverage relative to income | SAFE | NULL if income is 0 (rare; income is 0% null but check for 0 values in Phase 2 validation) |
| `annuity_to_income_ratio` | `AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL,0)` | debt-service burden relative to income | SAFE | NULL if income=0 or annuity null |
| `credit_to_goods_ratio` | `AMT_CREDIT / NULLIF(AMT_GOODS_PRICE,0)` | financed amount vs. goods price (>1 implies financing fees/extras) | SAFE | NULL if goods price null/0 |
| `income_per_family_member` | `AMT_INCOME_TOTAL / NULLIF(CNT_FAM_MEMBERS,0)` | income adjusted for household size | SAFE | NULL if family size 0/null |
| `annuity_to_credit_ratio` | `AMT_ANNUITY / NULLIF(AMT_CREDIT,0)` | proxy for implied loan term/rate | SAFE | NULL if credit 0 |

**Redundancy flagged, not resolved here**: `credit_to_income_ratio` and
`annuity_to_income_ratio` are likely correlated (both driven by income in
the denominator); `ext_source_1/2/3` and `ext_source_mean` are by
definition redundant with each other (mean is a linear combination) — kept
because tree models can exploit the individual scores' missingness patterns
differently than the mean; to be evaluated for reduction in Phase 3/4, not now.

**Empirical basis**: `FLAG_OWN_CAR`/`OWN_CAR_AGE` cross-tab, `NAME_CONTRACT_TYPE`
distribution, and `FLAG_DOCUMENT_*` column enumeration were run live against
`application_train` this session (see `logs/PHASE_2_COMMANDS.txt`).

---

## 2. Bureau features (~16)

Source: `bureau` (17 cols, 1,716,428 rows, verified Phase 1). Native grain:
one row per external credit (`SK_ID_BUREAU`). Aggregated by `SK_ID_CURR`
(FK present directly on `bureau`, 0.0% orphan rate against `application`,
Phase 1 §3 — no intermediate join needed).

Category distributions measured this session:
`CREDIT_ACTIVE` = Closed 1,079,273 / Active 630,607 / Sold 6,527 / Bad debt 21.
`CREDIT_TYPE` top 5 = Consumer credit 1,251,615 / Credit card 402,195 / Car
loan 27,690 / Mortgage 18,391 / Microloan 12,413 (long tail of 5 more rare
types, not individually featured). `CREDIT_CURRENCY` is 99.92% a single
value (`currency 1`) — **excluded as non-informative**, documented as a
deliberate redundancy exclusion, not an oversight.

| Feature | Aggregation | Meaning | Leakage |
|---|---|---|---|
| `bureau_credit_count` | `COUNT(*)` | how many external credits on file | SAFE |
| `bureau_active_count` | `SUM(credit_active='Active')` | currently active external credits | SAFE |
| `bureau_closed_count` | `SUM(credit_active='Closed')` | closed external credits | SAFE |
| `bureau_bad_debt_count` | `SUM(credit_active='Bad debt')` | credits marked bad debt (rare, 21 rows total — strong red flag when present) | SAFE |
| `bureau_active_ratio` | `active_count / NULLIF(credit_count,0)` | share of external credit still open | SAFE |
| `bureau_consumer_credit_count`, `bureau_credit_card_count`, `bureau_car_loan_count`, `bureau_mortgage_count` | `SUM(credit_type = <top type>)` | mix of external credit types (top 4 by frequency; rest not individually counted) | SAFE |
| `bureau_total_credit_sum` | `SUM(amt_credit_sum)` | total external credit exposure | SAFE |
| `bureau_total_debt` | `SUM(amt_credit_sum_debt)` | total current external debt | SAFE |
| `bureau_debt_to_credit_ratio` | `total_debt / NULLIF(total_credit_sum,0)` | overall external leverage | SAFE |
| `bureau_total_overdue` | `SUM(amt_credit_sum_overdue)` | total currently overdue amount | SAFE |
| `bureau_max_overdue_ever` | `MAX(amt_credit_max_overdue)` | worst historical overdue amount on any single credit | SAFE |
| `bureau_overdue_credit_count` | `SUM(amt_credit_sum_overdue > 0)` | # credits currently overdue | SAFE |
| `bureau_prolonged_count` | `SUM(cnt_credit_prolong)` | # times any credit was extended/prolonged | SAFE |
| `bureau_most_recent_credit_days` | `MAX(days_credit)` | days before application of the most recent bureau credit (closest to 0) | SAFE (verified `days_credit` always <= 0, Phase 1 §9) |
| `bureau_oldest_credit_days` | `MIN(days_credit)` | days before application of the oldest bureau credit on file | SAFE |
| `bureau_avg_credit_duration_days` | `AVG(days_credit_enddate - days_credit)` where enddate present | average planned duration of external credits | SAFE (both are contractual-term fields, not outcome fields) |

**Missingness meaning**: an applicant with **no** `bureau` rows gets `NULL`
for every aggregate above except the counts, which should be `0` (structural
absence — "no external credit on file" is informative and different from
"unknown"). This distinction is enforced in the SQL (`COALESCE` only on
count/sum-type aggregates, never on ratios or MAX/MIN/AVG).

---

## 3. Bureau-balance features (~10: 5 metrics × SAFE/ABLATION variant)

Source: `bureau_balance` (3 cols, 27,299,925 rows). Native grain: one row
per bureau-credit-month. First rolled up to `SK_ID_BUREAU`, then joined to
`bureau` (many-to-one, no row multiplication) to obtain `SK_ID_CURR`, then
re-aggregated to `SK_ID_CURR`.

**Data loss, documented not hidden**: 11.43% of `bureau_balance` rows
reference a `SK_ID_BUREAU` absent from `bureau` (Phase 1 §8) and therefore
cannot be attributed to any applicant — those rows are necessarily excluded
from this entire feature family. This is the single largest known data-loss
point in Phase 2 and is called out again in `PHASE_2_REPORT.md`.

`STATUS` values (official Home Credit documentation + measured distribution
this session): `C`=closed (13,646,993 rows, 50.0%), `X`=status unknown
(5,810,482, 21.3%), `0`=no DPD (7,499,507, 27.5%), `1`=DPD 1-30 (242,347),
`2`=DPD 31-60 (23,419), `3`=DPD 61-90 (8,924, inferred midpoint of the
documented scale), `4`=DPD 91-120 (5,847, inferred), `5`=DPD 120+ or
sold/written off (62,406). Values `1`-`5` are treated as delinquency-severity
tiers (higher = worse); `C`/`X`/`0` are treated as "no delinquency this month".

Per project instruction (§11), every metric below is built as **two
variants**: SAFE (`MONTHS_BALANCE < 0` only, i.e. strictly before the
current application) and ABLATION (`MONTHS_BALANCE <= 0`, i.e. including the
ambiguous current-application-month snapshot, 2.24% of rows, Phase 1 §6/§9).

| Feature (×2: `_safe` / `_ablation`) | Aggregation | Meaning | Leakage |
|---|---|---|---|
| `bb_months_observed` | `COUNT(*)` per SK_ID_CURR after rollup | how many bureau-credit-months of history exist | SAFE / AMBIGUOUS |
| `bb_dpd_months_count` | `SUM(status IN ('1','2','3','4','5'))` | # months with any recorded delinquency | SAFE / AMBIGUOUS |
| `bb_severe_dpd_months_count` | `SUM(status IN ('3','4','5'))` | # months with 61+ day delinquency or worse | SAFE / AMBIGUOUS |
| `bb_dpd_ratio` | `dpd_months_count / NULLIF(months_observed,0)` | share of observed months with delinquency | SAFE / AMBIGUOUS |
| `bb_max_status_severity` | `MAX` of status mapped to an ordinal 0-5 (`C`/`X`/`0`→0, `1`→1, ..., `5`→5) | worst delinquency severity ever observed | SAFE / AMBIGUOUS |

Phase 4 should compare model performance with the `_safe` vs. `_ablation`
variants to measure whether the ambiguous month-0 data provides a
meaningful (and legitimate) signal boost or not — this is exactly the
comparison the project rules ask for, not resolved by this project phase.

---

## 4. Previous-application features (~16)

Source: `previous_application` (37 cols, 1,670,214 rows). Native grain: one
previous application (`SK_ID_PREV`). Aggregated directly by `SK_ID_CURR`
(present on the table, 0.0% orphan rate against `application`, Phase 1 §3).

Category distributions measured this session: `NAME_CONTRACT_STATUS` =
Approved 1,036,781 / Canceled 316,319 / Refused 290,678 / Unused offer
26,436. `NAME_CONTRACT_TYPE` = Cash loans 747,553 / Consumer loans 729,151 /
Revolving loans 193,164 / XNA 346 (XNA not separately featured, folded into
"other" implicitly by omission).

| Feature | Aggregation | Meaning | Leakage |
|---|---|---|---|
| `prev_app_count` | `COUNT(*)` | # previous applications at Home Credit | SAFE |
| `prev_approved_count` | `SUM(name_contract_status='Approved')` | # approved | SAFE |
| `prev_refused_count` | `SUM(name_contract_status='Refused')` | # refused | SAFE |
| `prev_canceled_count` | `SUM(name_contract_status='Canceled')` | # canceled by client | SAFE |
| `prev_unused_offer_count` | `SUM(name_contract_status='Unused offer')` | # approved-but-unused | SAFE |
| `prev_approval_rate` | `approved_count / NULLIF(prev_app_count,0)` | historical approval rate | SAFE |
| `prev_refusal_rate` | `refused_count / NULLIF(prev_app_count,0)` | historical refusal rate | SAFE |
| `prev_cash_loan_count`, `prev_consumer_loan_count`, `prev_revolving_loan_count` | `SUM(name_contract_type = <type>)` | mix of previous loan types | SAFE |
| `prev_avg_amt_application` | `AVG(amt_application)` | average amount requested historically | SAFE |
| `prev_avg_amt_credit` | `AVG(amt_credit)` | average amount actually credited historically | SAFE |
| `prev_total_amt_credit` | `SUM(amt_credit)` | total historical credit volume | SAFE |
| `prev_avg_credit_to_application_ratio` | `AVG(amt_credit / NULLIF(amt_application,0))` | did the applicant typically get more/less than requested | SAFE |
| `prev_avg_down_payment` | `AVG(amt_down_payment)` | average down payment offered | SAFE (53.64% null in source, Phase 1 — average is over non-null only, see missingness note) |
| `prev_avg_annuity` | `AVG(amt_annuity)` | average previous loan annuity | SAFE |
| `prev_avg_cnt_payment` | `AVG(cnt_payment)` | average previous loan term (# installments) | SAFE |
| `prev_most_recent_days` | `MAX(days_decision)` | days before current application of the most recent previous application | SAFE (verified always in [-2922,-1], Phase 1 §9) |

**Missingness meaning**: no previous applications → count features = `0`
(structural), all other aggregates = `NULL` (genuinely unknown, not zero —
e.g. `prev_avg_annuity = 0` would falsely imply a free previous loan).

---

## 5. POS/Cash features (~10)

Source: `pos_cash_balance` (8 cols, 10,001,358 rows). Native grain: one
previous-POS/cash-loan-month. Table carries `SK_ID_CURR` directly.
**Decision**: aggregate directly by `SK_ID_CURR` (not via `SK_ID_PREV` ->
`previous_application`), for the same reason as credit_card_balance (§6) —
the 3.41% orphan rate against `previous_application` (Phase 1 §3) would
otherwise silently drop those rows' contribution to a real applicant's
history.

`NAME_CONTRACT_STATUS` distribution measured: Active 9,151,119 (91.5%) /
Completed 744,883 / Signed 87,260 / Demand 7,065 / Returned to the store
5,461 / Approved 4,917 / Amortized debt 636 / Canceled 15 / XNA 2 — dominated
by Active/Completed, rest treated as "other" implicitly.

| Feature | Aggregation | Meaning | Leakage |
|---|---|---|---|
| `pos_loan_count` | `COUNT(DISTINCT sk_id_prev)` | # distinct previous POS/cash loans | SAFE |
| `pos_record_count` | `COUNT(*)` | # monthly snapshots on file | SAFE |
| `pos_avg_dpd` | `AVG(sk_dpd)` | average days-past-due across all monthly snapshots | SAFE (verified `months_balance` always < 0, Phase 1 §9) |
| `pos_max_dpd` | `MAX(sk_dpd)` | worst days-past-due ever observed | SAFE |
| `pos_dpd_incidence` | `SUM(sk_dpd > 0) / NULLIF(record_count,0)` | share of months with any delinquency | SAFE |
| `pos_severe_dpd_incidence` | `SUM(sk_dpd >= 30) / NULLIF(record_count,0)` | share of months with 30+ day delinquency (threshold chosen to mirror the `TARGET` definition's "late >X days" framing; documented assumption, not from official docs) | SAFE |
| `pos_active_ratio` | `SUM(name_contract_status='Active') / NULLIF(record_count,0)` | share of history currently active | SAFE |
| `pos_completed_ratio` | `SUM(name_contract_status='Completed') / NULLIF(record_count,0)` | share of history completed | SAFE |
| `pos_avg_instalments_remaining` | `AVG(cnt_instalment_future)` | average remaining installments across snapshots | SAFE |
| `pos_max_instalments_remaining` | `MAX(cnt_instalment_future)` | largest remaining-installments figure seen | SAFE |

**Row-multiplication check**: `pos_cash_balance` joins directly to
`application` on `SK_ID_CURR` — a single-table many-to-one aggregation, no
intermediate join, so no multiplication risk. Verified: pre-aggregation row
count (10,001,358) vs. post-aggregation distinct-applicant count
(337,252, measured this session) confirms the many-to-one collapse behaves
as expected.

---

## 6. Credit-card features (~13)

Source: `credit_card_balance` (23 cols, 3,840,312 rows). Native grain: one
previous-credit-card-month.

**Decision, per project instruction §14**: `credit_card_balance` carries
`SK_ID_CURR` directly. Given the measured 28.20% orphan rate against
`previous_application.SK_ID_PREV` (Phase 1 §3 — the largest orphan rate of
any relationship in this dataset), aggregating via `SK_ID_PREV` join would
silently discard over a quarter of this table's rows for applicants who do
still exist. **Aggregation is therefore done directly `GROUP BY sk_id_curr`
on the raw table**, bypassing `previous_application` entirely for this
feature family. This preserves all 3,840,312 rows' contribution.
`AMT_CREDIT_LIMIT_ACTUAL = 0` in 19.63% of rows (753,823/3,840,312, measured)
— utilization ratios use `NULLIF` and will be `NULL` for those rows'
contribution rather than `inf`.

| Feature | Aggregation | Meaning | Leakage |
|---|---|---|---|
| `cc_account_count` | `COUNT(DISTINCT sk_id_prev)` | # distinct previous credit-card accounts | SAFE |
| `cc_record_count` | `COUNT(*)` | # monthly snapshots on file | SAFE |
| `cc_avg_balance` | `AVG(amt_balance)` | average carried balance | SAFE |
| `cc_max_balance` | `MAX(amt_balance)` | peak balance ever carried | SAFE |
| `cc_avg_credit_limit` | `AVG(amt_credit_limit_actual)` | average credit limit granted | SAFE |
| `cc_avg_utilization` | `AVG(amt_balance / NULLIF(amt_credit_limit_actual,0))` | average utilization (balance/limit) | SAFE |
| `cc_max_utilization` | `MAX(amt_balance / NULLIF(amt_credit_limit_actual,0))` | peak utilization | SAFE (capped at whatever the raw ratio is; not clipped — extreme values reported, not removed, per validation rules) |
| `cc_avg_payment` | `AVG(amt_payment_total_current)` | average monthly payment made | SAFE |
| `cc_avg_drawings_atm` | `AVG(amt_drawings_atm_current)` | average ATM cash withdrawal | SAFE |
| `cc_dpd_incidence` | `SUM(sk_dpd > 0) / NULLIF(record_count,0)` | share of months with any delinquency | SAFE |
| `cc_max_dpd` | `MAX(sk_dpd)` | worst days-past-due ever observed | SAFE |
| `cc_active_ratio` | `SUM(name_contract_status='Active') / NULLIF(record_count,0)` | share of history currently active | SAFE |

**Missingness meaning**: ~71% of applicants (measured: only 103,558 of
356,255 total applicants have any `credit_card_balance` rows) will have
`NULL` for this entire family — meaning "never had a Home Credit credit
card", not "unknown". Counts default to `0` for such applicants; ratios/
averages remain `NULL`.

---

## 7. Installment/payment features (~15) — highest-priority family

Source: `installments_payments` (8 cols, 13,605,401 rows). Native grain: one
(attempted) payment event — confirmed in Phase 1 to have **no** row-level
key (multi-part payments legitimately produce multiple rows per
installment). No `SK_ID_PREV`/`previous_application` join needed for this
family either — `installments_payments` carries `SK_ID_CURR` directly and
its 9.19% orphan rate against `previous_application` (Phase 1 §3) means the
same reasoning as §5/§6 applies: aggregate directly by `SK_ID_CURR`.

**Payment-delay sign convention, verified empirically this session** (not
assumed): `payment_delay = DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT`. Measured
range: -3,189 (paid over 8 years early — likely a lump-sum/restructured
payment) to +2,884 (paid ~8 years late), mean -8.79 (slightly early on
average). 1,146,669 rows (8.43%) have `payment_delay > 0` (late). This
confirms the intuitive sign: **positive = late, negative = early**, matching
the instruction's expected interpretation.

`AMT_INSTALMENT = 0` in 290 rows (rare, handled via `NULLIF`).
`DAYS_ENTRY_PAYMENT`/`AMT_PAYMENT` are `NULL` together in 2,905 rows — this
is a **meaningful** null (installment not yet paid / no record of payment),
not a random missing value, and is preserved as `NULL` rather than imputed.

| Feature | Aggregation | Meaning | Leakage |
|---|---|---|---|
| `inst_count` | `COUNT(*)` | # (attempted) installment payment events | SAFE |
| `inst_total_prescribed` | `SUM(amt_instalment)` | total amount that was ever due | SAFE |
| `inst_total_paid` | `SUM(amt_payment)` | total amount actually paid (NULLs skipped by SUM, correct behavior) | SAFE |
| `inst_payment_completion_ratio` | `SUM(amt_payment) / NULLIF(SUM(amt_instalment),0)` | overall fraction of dues paid | SAFE |
| `inst_total_shortfall` | `SUM(amt_instalment) - SUM(COALESCE(amt_payment,0))` | total amount never paid (treats the 2,905 null-payment rows as \$0 paid so far — documented assumption) | SAFE |
| `inst_avg_payment_delay` | `AVG(days_entry_payment - days_instalment)` over non-null pairs | average days early(-)/late(+) | SAFE |
| `inst_max_payment_delay` | `MAX(delay)` | worst single late payment | SAFE |
| `inst_late_payment_count` | `SUM(delay > 0)` | # late payments | SAFE |
| `inst_late_payment_ratio` | `late_count / NULLIF(COUNT(non-null delay),0)` | share of payments made late | SAFE |
| `inst_severe_late_count` | `SUM(delay > 30)` | # payments >30 days late (mirrors `TARGET`'s ">X days" framing; threshold is a documented assumption) | SAFE |
| `inst_underpayment_count` | `SUM(amt_payment < amt_instalment)` over non-null | # installments paid less than prescribed | SAFE |
| `inst_underpayment_ratio` | `underpayment_count / NULLIF(COUNT(non-null),0)` | share of installments underpaid | SAFE |
| `inst_unpaid_record_count` | `SUM(amt_payment IS NULL)` | # installments with no payment record at all | SAFE |
| `inst_avg_instalment_amt` | `AVG(amt_instalment)` | average prescribed installment size | SAFE |
| `inst_most_recent_delay` | `payment_delay` on the row with `MAX(days_instalment)` per applicant | delay on the most recent installment (recency-weighted signal) | SAFE |

**Redundancy flagged**: `inst_late_payment_count`/`ratio` and
`inst_underpayment_count`/`ratio` will likely correlate strongly (late and
underpaid often co-occur) — kept as distinct because "late but full amount
eventually paid" and "on-time but partial amount" are economically different
behaviors; to be evaluated for correlation in Phase 3.

---

## 8. Internal review notes (before implementation)

- **Leakage**: every SAFE-tagged feature above rests on the Phase 1
  empirical finding that the relevant `DAYS_*`/`MONTHS_BALANCE` field is
  `<= 0` (or, for `bureau.DAYS_CREDIT_ENDDATE`, a contractual term rather
  than an outcome). The one AMBIGUOUS family (`bureau_balance`, month 0) is
  handled with the required SAFE/ABLATION split rather than a unilateral
  choice. No feature reads `TARGET`.
- **Orphan-key handling**: `credit_card_balance` and `pos_cash_balance` are
  aggregated directly by `SK_ID_CURR` rather than via `previous_application`,
  specifically to avoid losing the 28.2%/3.4% of rows that would otherwise
  be dropped by an inner join through `previous_application`. `bureau_balance`
  has no `SK_ID_CURR` of its own and must route through `bureau`
  (many-to-one, safe), which means its 11.4% orphan rate is an unavoidable,
  documented data loss for that one family only.
- **Redundancy**: flagged inline per family above; no features have been
  removed for redundancy at this stage (full feature-selection is a Phase
  3/4 activity per project rules).
- **Count vs. target**: ~110 features across 7 families, within the
  requested 50-120 band, each with a stated business reason — no family was
  padded with mechanical `SUM`/`AVG`/`MAX`/`MIN` sweeps over every numeric
  column (e.g. `credit_card_balance` has 23 raw columns; only the ~12 judged
  financially meaningful are featured, not all of them times 4 statistics).

Proceeding to implementation (`database/feature_queries.sql`,
`src/features/build_features.py`).
