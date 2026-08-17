# Phase 3 — Final Feature Recommendations

**Principle** (per project brief): the goal is a defensible feature set, not
the smallest feature set. Nothing is dropped in this document for being
redundant or hard to explain — DROP is reserved for the three columns that
are structurally not model features at all. Every retained feature is
classified by what needs to happen to it *before* it is fed to a model, not
by whether it "looks" useful.

Full machine-readable version: `data/interim/feature_selection_decisions.csv`
(125 rows: feature, category, missing_pct, shape, eligibility_reason).

## Classification rule

Applied in this order, using only quantities already measured and reported
elsewhere in Phase 3 (no new computation):

1. **DROP** — `use_as_model_feature = False` in the Part 10 eligibility
   table (`PHASE_3_REPORT.md` §10 / `data/interim/phase3_eda_summary.json:feature_eligibility`).
   Applies to exactly 3 columns: `sk_id_curr`, `target`, `is_train`.
2. **KEEP WITH TRANSFORMATION** — the feature has 0% missingness (no
   imputation decision required) but either (a) its univariate shape is
   heavily right-skewed, heavily left-skewed, or moderately skewed
   (`FEATURE_DISTRIBUTIONS.md`), or (b) it was individually flagged in
   `OUTLIER_ANALYSIS.md` as a data-quality-anomaly or extreme-tail concern
   (`amt_income_total`, `cc_max_utilization`, `bureau_total_debt`,
   `bureau_total_overdue`, `inst_max_payment_delay`) — the outlier flag
   overrides the missingness-based bucket below when both apply, since a
   feature that is both missing *and* pathologically skewed needs the
   skew called out explicitly rather than being silently subsumed by a
   generic missingness note.
3. **KEEP BUT HANDLE MISSINGNESS** — missing % > 0 (`MISSINGNESS_ANALYSIS.md`
   / `data/interim/missingness_summary.csv`), and not already caught by
   rule 2's outlier override. This is the largest category by construction,
   since most of the 122 features are no-history nulls from the
   bureau/previous-application/POS/credit-card/installment aggregation
   families (Phase 2 design).
4. **KEEP** — everything else: 0% missing, and univariate shape is
   approximately symmetric, categorical/binary, or a low-missingness count
   feature that is zero-inflated but not classified "heavily skewed" by the
   shape rule (e.g. rare structural counts like `bureau_bad_debt_count`).

This rule is mechanical and auditable (re-derivable from the three CSVs
already produced), which is why it is stated explicitly rather than argued
feature-by-feature — but every category is still grounded in, and
cross-referenced to, the narrative reports for the specific findings
described in prose there (particularly `CORRELATION_ANALYSIS.md` for
features noted as redundant but explicitly **not** dropped).

## DROP (3 features)

| Feature | Reason |
|---|---|
| `sk_id_curr` | identifier; a model could memorize row identity instead of learning generalizable signal |
| `target` | this is the label — using it as an input feature is definitional leakage |
| `is_train` | train/test split indicator, not an applicant attribute; would leak the split itself |

## KEEP WITH TRANSFORMATION (18 features)

Zero missingness, but shape or a specific outlier finding warrants a
transform for scale-sensitive models (Logistic Regression primarily — see
`PREPROCESSING_PLAN.md` §A for the specific recommended transform per
feature; tree models need no transform regardless).

| Feature | Shape / flag | Note |
|---|---|---|
| `amt_income_total` | heavily right-skewed; outlier-flagged | max 117M vs p99.9 900K — likely data-quality anomaly, see `OUTLIER_ANALYSIS.md`; winsorize or log1p for LogReg |
| `amt_credit` | heavily right-skewed | skew 1.28, unremarkable; log1p optional for LogReg |
| `region_population_relative` | heavily right-skewed | application-time field, no missingness |
| `days_registration` | heavily right-skewed | application-time field |
| `document_count` | heavily right-skewed | count of submitted documents, structurally skewed |
| `credit_to_income_ratio` | heavily right-skewed | derived ratio; log1p candidate |
| `bureau_credit_count` | heavily right-skewed | part of the count-family redundancy cluster (`CORRELATION_ANALYSIS.md`); kept, not dropped |
| `bureau_active_count` | heavily right-skewed | — |
| `bureau_closed_count` | heavily right-skewed | count-family cluster member |
| `bureau_consumer_credit_count` | heavily right-skewed | count-family cluster member |
| `bureau_credit_card_count` | heavily right-skewed | — |
| `prev_app_count` | heavily right-skewed | count-family cluster member |
| `prev_approved_count` | heavily right-skewed | count-family cluster member |
| `prev_cash_loan_count` | heavily right-skewed | — |
| `prev_consumer_loan_count` | heavily right-skewed | — |
| `pos_loan_count` | heavily right-skewed | count-family cluster member |
| `pos_record_count` | heavily right-skewed | count-family cluster member |
| `inst_count` | heavily right-skewed | total installment record count |

Note: `cc_max_utilization`, `bureau_total_debt`, `bureau_total_overdue`, and
`inst_max_payment_delay` are **not** in this table — despite being
individually flagged in `OUTLIER_ANALYSIS.md`, they also carry nonzero
missingness (no-history nulls), so per the classification rule they are
listed under KEEP BUT HANDLE MISSINGNESS below, with their outlier
treatment noted there and detailed in `OUTLIER_ANALYSIS.md`.

## KEEP BUT HANDLE MISSINGNESS (74 features)

By far the largest group — dominated by the no-history null pattern
documented in full in `MISSINGNESS_ANALYSIS.md`. Grouped by family below
rather than listing all 74 with individual reasons, since the missingness
mechanism is identical within each family (see `MISSINGNESS_ANALYSIS.md`
§"four missingness categories" for the underlying justification of each
group).

**Credit-card family (11)** — no-history missing 70.9-79.7% (no Home Credit
card ever held): `cc_avg_balance`, `cc_max_balance`, `cc_avg_credit_limit`,
`cc_avg_utilization`, `cc_max_utilization` (also outlier-flagged, see
`OUTLIER_ANALYSIS.md`), `cc_avg_payment`, `cc_avg_drawings_atm`,
`cc_dpd_incidence`, `cc_max_dpd`, `cc_active_ratio`.

**Bureau aggregate family (16)** — no-history missing for applicants with
zero bureau records, plus `bureau_total_debt` and `bureau_total_overdue`
additionally outlier-flagged: `bureau_active_ratio`, `bureau_total_credit_sum`,
`bureau_total_debt`, `bureau_debt_to_credit_ratio`, `bureau_total_overdue`,
`bureau_max_overdue_ever`, `bureau_prolonged_count`,
`bureau_most_recent_credit_days`, `bureau_oldest_credit_days`,
`bureau_avg_credit_duration_days`.

**Bureau-balance SAFE/ABLATION ratio & severity pairs (4)** —
`bb_dpd_ratio_safe`, `bb_max_status_severity_safe`, `bb_dpd_ratio_ablation`,
`bb_max_status_severity_ablation`: missing only for applicants with zero
`bureau_balance` history; see `PHASE_3_REPORT.md` §9 for the full
SAFE-vs-ABLATION distributional comparison (a separate axis from the
missingness handling noted here).

**Previous-application family (11)** — no-history missing for applicants
with zero prior Home Credit applications: `prev_approval_rate`,
`prev_refusal_rate`, `prev_avg_amt_application`, `prev_avg_amt_credit`,
`prev_total_amt_credit`, `prev_avg_credit_to_application_ratio`,
`prev_avg_down_payment`, `prev_avg_annuity`, `prev_avg_cnt_payment`,
`prev_most_recent_days`.

**POS-cash family (8)** — `pos_avg_dpd`, `pos_max_dpd`, `pos_dpd_incidence`,
`pos_severe_dpd_incidence`, `pos_active_ratio`, `pos_completed_ratio`,
`pos_avg_instalments_remaining`, `pos_max_instalments_remaining`.

**Installments family (14)** — `inst_total_prescribed`, `inst_total_paid`,
`inst_payment_completion_ratio` (already investigated in Phase 2 for its
>1 values — confirmed valid, see `OUTLIER_ANALYSIS.md`), `inst_total_shortfall`,
`inst_avg_payment_delay`, `inst_max_payment_delay` (also outlier-flagged),
`inst_late_payment_count`, `inst_late_payment_ratio`, `inst_severe_late_count`,
`inst_underpayment_count`, `inst_underpayment_ratio`, `inst_unpaid_record_count`,
`inst_avg_instalment_amt`, `inst_most_recent_delay`.

**Application-time genuine-unknown / structural-by-proxy fields (10)** —
`ext_source_1` (56.4% missing, genuine-unknown), `ext_source_2` (0.2%),
`ext_source_3` (19.8%), `ext_source_mean` (derived, missing exactly when
all three inputs are missing), `own_car_age` (66.0%, structural: null
whenever `flag_own_car='N'`), `amt_annuity`, `amt_goods_price`,
`cnt_fam_members`, `days_employed_clean`, `days_last_phone_change`.

**Social-circle and bureau-inquiry fields (4)** — `obs_30_cnt_social_circle`,
`def_30_cnt_social_circle`, `social_circle_default_ratio`,
`amt_req_credit_bureau_year`: sparse genuine missingness in the raw
application table (a small fraction of applicants), not no-history in the
aggregation sense.

**Derived ratios inheriting missingness from their inputs (4)** —
`annuity_to_income_ratio`, `credit_to_goods_ratio`,
`income_per_family_member`, `annuity_to_credit_ratio`: null whenever their
underlying `amt_annuity`/`amt_goods_price`/`cnt_fam_members` input is null,
not from any independent missingness mechanism.

For all 74: no new missingness-indicator column is recommended beyond the
single case justified in `MISSINGNESS_ANALYSIS.md` (`cc_account_count > 0`
already captures the one measured missingness-vs-target association);
imputation strategy differs by model family per `PREPROCESSING_PLAN.md`.

## KEEP (30 features)

Zero missingness and a well-behaved (symmetric, categorical/binary, or
non-heavily-skewed) shape — usable close to as-is, modulo the general
class-imbalance and encoding handling described in `PREPROCESSING_PLAN.md`.

| Feature | Note |
|---|---|
| `cnt_children` | |
| `region_rating_client` | ordinal-coded application field |
| `age_years` | skew 0.12, approximately symmetric |
| `is_employed` | binary |
| `days_id_publish` | |
| `hour_appr_process_start` | |
| `bureau_bad_debt_count` | 99.99% zero (near-constant); kept deliberately — rare severe-event indicator, see `FEATURE_DISTRIBUTIONS.md` |
| `bureau_car_loan_count` | |
| `bureau_mortgage_count` | |
| `bureau_overdue_credit_count` | |
| `bb_months_observed_safe` / `bb_dpd_months_count_safe` / `bb_severe_dpd_months_count_safe` | count-type, COALESCE-to-0 by Phase 2 design, zero missingness |
| `bb_months_observed_ablation` / `bb_dpd_months_count_ablation` / `bb_severe_dpd_months_count_ablation` | ablation-variant counterparts of the above |
| `prev_refused_count` / `prev_canceled_count` / `prev_unused_offer_count` / `prev_revolving_loan_count` | count-type, COALESCE-to-0 |
| `cc_account_count` / `cc_record_count` | count-type, COALESCE-to-0 — doubles as the recommended `has_credit_card_history` proxy |
| `name_contract_type`, `code_gender`, `flag_own_car`, `flag_own_realty`, `name_income_type`, `name_education_type`, `name_family_status`, `name_housing_type` | 8 categorical columns, low cardinality, 0% missing, encoding strategy in `PREPROCESSING_PLAN.md` §A/B |

## Summary counts

| Category | Count |
|---|---|
| DROP | 3 |
| KEEP WITH TRANSFORMATION | 18 |
| KEEP BUT HANDLE MISSINGNESS | 74 |
| KEEP | 30 |
| **Total** | **125** |

122 of 125 columns (all except the 3 DROP) are recommended for Phase 4
modeling. No feature was removed for being correlated with another feature
— the count-family redundancy cluster and every other high-correlation pair
identified in `CORRELATION_ANALYSIS.md` is retained here, with
dimensionality reduction (if any) explicitly deferred to Phase 4's
model-driven regularization/feature-importance process rather than decided
unilaterally on a univariate correlation threshold in Phase 3.
