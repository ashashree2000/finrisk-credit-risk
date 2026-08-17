# Phase 2 — Data Cleaning Decisions

Every decision below is applied **only in the analytical layer**
(`application_base` view / `applicant_features` table). Raw tables
(`application_train`, `application_test`, `bureau`, etc.) are never modified
— `DAYS_EMPLOYED = 365243` and every other raw value remains exactly as
loaded in Phase 1, preserved for source fidelity per project rule §4.

## 1. `DAYS_EMPLOYED` sentinel value (365243)

**Finding (Phase 1, re-confirmed here)**: 55,374 of 307,511 train rows
(18.01%) have `DAYS_EMPLOYED = 365243` — 1,000 years, a physically
impossible value used as a placeholder.

**Decision**: in `application_base`, two derived columns are created,
`DAYS_EMPLOYED` itself is left untouched:

```sql
CASE WHEN days_employed = 365243 THEN NULL ELSE days_employed END AS days_employed_clean,
CASE WHEN days_employed = 365243 THEN 0 ELSE 1 END                AS is_employed
```

`days_employed_clean` is `NULL` for sentinel rows (genuinely unknown/not
applicable duration) rather than a guessed value; `is_employed` is a clean
0/1 flag usable directly by any model without it having to learn that
365243 is not a real number of days. **Not silently replaced** — both the
sentinel's existence and its handling are documented here and in
`FEATURE_CATALOG.md`.

**Assumption, stated explicitly**: `DAYS_EMPLOYED = 365243` is assumed to
mean "not currently employed" (retired/unemployed/etc.), based on the
sentinel's obviously-invalid magnitude and its known status as a
widely-discussed data-quality artifact of this specific Kaggle dataset. This
is an inference, not a fact confirmed by Home Credit's own documentation
(the column description only says "how many days before the application the
person started current employment" with no mention of the sentinel).

## 2. `OWN_CAR_AGE` missingness vs. `FLAG_OWN_CAR`

**Finding (Phase 1 flagged this for verification; verified here)**:
cross-tabulating `application_train.FLAG_OWN_CAR` against `OWN_CAR_AGE`
nullity:

| FLAG_OWN_CAR | Total rows | OWN_CAR_AGE null |
|---|---|---|
| N | 202,924 | 202,924 (100.0%) |
| Y | 104,587 | 5 (0.005%) |

**Conclusion**: `OWN_CAR_AGE` missingness is (almost perfectly) structural —
it is null because the applicant does not own a car, not because the value
is unknown for a car owner. The 5 exceptions (car owners with null car age)
are treated as genuine missing data, not investigated further at this
volume (0.005% of car owners).

**Decision**: `own_car_age` is carried into `applicant_features` **unmodified**
(raw value, including its nulls) rather than imputed. No `HAS_CAR_AGE_INFO`
indicator was added as a separate column because it would be redundant with
the already-present `flag_own_car` — a downstream model can use
`flag_own_car` directly as the "is this null structural" signal. This is a
documented redundancy-avoidance decision, not an oversight (see project rule
against creating overlapping features without justification).

## 3. `credit_currency` (bureau) excluded

99.92% of `bureau` rows have `CREDIT_CURRENCY = 'currency 1'` (1,715,020 /
1,716,428, measured). A column with almost no variance carries almost no
information for a classifier. **Decision**: excluded entirely from
`bureau_features`, documented here rather than silently omitted without
explanation.

## 4. `bureau_balance.STATUS = 0` vs. no history at all

**Distinction preserved, not conflated**: an applicant with bureau credit
that has always been in good standing (`STATUS = '0'` every month) gets
`bb_dpd_months_count_safe = 0` (a real, informative zero — "observed and
never delinquent"). An applicant with **no** linkable `bureau_balance`
history at all (either no bureau credit, or a bureau credit whose balance
history was never reported / was entirely composed of orphaned
`SK_ID_BUREAU` rows excluded per Phase 1 §8) also gets `0` for the count
columns via `COALESCE`, but this is a **different kind of zero** — "no
information" rather than "confirmed clean". This ambiguity is inherent to
the count-based feature design and is called out here rather than hidden;
a future refinement could add an explicit `bb_has_history` flag if Phase 3/4
analysis shows the distinction matters for model performance.

## 5. Structural-zero vs. NULL, general policy

Applied consistently across every historical feature family
(`bureau_features`, `bureau_balance_features`, `previous_application_features`,
`pos_features`, `credit_card_features`, `installment_features`):

- **Count-type aggregates** (`COUNT`, or a conditional `SUM` of an indicator)
  default to `0` via `COALESCE` when an applicant has no rows in that source
  table at all — "no previous applications" legitimately means
  `prev_app_count = 0`.
- **Everything else** (`AVG`, `MAX`, `MIN`, ratios, and plain `SUM` of a
  dollar amount) is left as `NULL` when an applicant has no rows in that
  source table — an "average previous annuity" cannot be zero for someone
  with no previous loans; zero would falsely claim "a previous loan that
  cost nothing" rather than "no previous loan exists".

Verified with a real spot-check (`SK_ID_CURR = 378485`, zero `bureau` and
zero `previous_application` rows): `bureau_credit_count = 0`,
`bureau_total_debt = NULL`, `prev_app_count = 0`, `prev_avg_annuity = NULL`
— see `FEATURE_CATALOG.md` §9 and `data/interim/phase2_feature_validation.json`.

## 6. No global imputation performed

Per project rule §18, Phase 2 does not impute missing values beyond the
two structural decisions above (`DAYS_EMPLOYED` sentinel → NULL,
count-vs-NULL semantics). Every remaining NULL in `applicant_features`
represents either "genuinely unknown" (e.g. `ext_source_1` missing for
56.38% of applicants) or "no historical record of this type exists" and is
left as NULL for Phase 3/4 to handle deliberately, per model.
