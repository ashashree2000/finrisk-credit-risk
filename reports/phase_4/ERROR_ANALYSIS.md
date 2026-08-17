# Phase 4 — Error Analysis (Section 32)

Model analyzed: **xgboost_baseline** (the best-performing validation model
by PR-AUC among properly imbalance-handled configurations, per
`MODEL_COMPARISON.md`), at the **selected final operating threshold, 0.65**
(see `THRESHOLD_ANALYSIS.md`), using the cached validation predictions — no
retraining.

Full machine-readable outputs: `results/phase_4/error_analysis_numeric_profile.csv`,
`error_analysis_categorical_profile.csv`, `error_analysis_missingness_profile.csv`,
`error_analysis_history_flags.csv`, `error_analysis_summary.json`.

## Outcome counts (61,503 validation rows, threshold = 0.65)

| Outcome | Count | Share of validation set |
|---|---|---|
| TN (correctly predicted no difficulty) | 49,904 | 81.14% |
| FP (incorrectly flagged) | 6,634 | 10.79% |
| FN (missed difficulty case) | 2,668 | 4.34% |
| TP (correctly flagged) | 2,297 | 3.73% |

All interpretations below are descriptive group comparisons only — no
causal claims (per the interpretation rule carried forward from Phase 3
and applied throughout this phase).

## Numeric feature profile by outcome group (mean values)

| Feature | TP | FN | TN | FP |
|---|---|---|---|---|
| age_years | 38.01 | 42.98 | 44.93 | 38.31 |
| amt_income_total | 154,397 | 164,181 | 170,179 | 157,200 |
| amt_credit | 515,153 | 592,610 | 613,618 | 522,576 |
| ext_source_mean | 0.297 | 0.487 | 0.545 | 0.325 |
| ext_source_1 | 0.286 | 0.465 | 0.535 | 0.305 |
| ext_source_2 | 0.317 | 0.495 | 0.548 | 0.350 |
| ext_source_3 | 0.286 | 0.482 | 0.547 | 0.309 |
| bureau_debt_to_credit_ratio | 0.470 | 0.307 | 0.264 | 0.446 |
| prev_refusal_rate | 0.204 | 0.117 | 0.097 | 0.181 |
| cc_avg_utilization | 0.601 | 0.344 | 0.278 | 0.549 |
| inst_late_payment_ratio | 0.125 | 0.081 | 0.067 | 0.118 |
| days_employed_clean | -1,427 | -2,113 | -2,566 | -1,554 |

**The model's two "predicted positive" groups (TP and FP) look similar to
each other on nearly every feature**, and clearly distinct from the two
"predicted negative" groups (FN and TN): both TP and FP applicants are
younger (~38 vs. ~43-45), have lower `ext_source_mean` (~0.30-0.33 vs.
~0.49-0.55), higher credit-card utilization (~0.55-0.60 vs. ~0.28-0.34),
higher `bureau_debt_to_credit_ratio`, and higher `prev_refusal_rate` than
the two "predicted negative" groups. In other words, the model is
consistently flagging applicants who "look risky" on the features it
weights most heavily (see `FEATURE_IMPORTANCE.md` — `ext_source_mean`,
utilization, and refusal-rate all rank highly for XGBoost) — and its
**errors are concentrated among applicants who look risky by these signals
but didn't go on to experience repayment difficulty (FP)**, or who looked
comparatively safe but did (FN), rather than among some separate,
unrelated population. This is a reassuring pattern: the model's mistakes
are "close calls" on its own risk signal, not arbitrary or disconnected
from what it's supposed to be measuring — but it also means these
features alone cannot fully separate the two outcomes, which is expected
given the model's PR-AUC (0.277, far from 1.0).

One reversal worth flagging rather than smoothing over:
`bureau_total_overdue`'s mean was higher for TP (1,917) than for the other
three groups (98-451) in the raw group-mean comparison (not shown in the
table above due to its extreme skew making the mean comparison
unreliable — see `reports/phase_3/OUTLIER_ANALYSIS.md` for why this
feature's distribution is dominated by a small number of very large
values). This single-feature mean comparison should not be over-read: with
a feature this skewed, one or two extreme values in a group of ~2,300-6,600
rows can dominate the mean without reflecting the typical applicant in
that group.

## History-flag prevalence by outcome (% of group)

| Outcome | No bureau history | No previous-app history | No credit-card history | No installment history |
|---|---|---|---|---|
| TP | 21.85% | 3.18% | 68.96% | 3.09% |
| FN | 15.55% | 4.87% | 71.03% | 4.91% |
| TN | 13.18% | 5.60% | 72.09% | 5.41% |
| FP | 20.33% | 3.09% | 70.24% | 2.89% |

No credit-card history is common across all four groups (69-72%),
consistent with Phase 3's finding that ~71% of the full population has no
credit-card history at all (`reports/phase_3/MISSINGNESS_ANALYSIS.md`) —
this is not concentrated in errors specifically. "No bureau history" is
somewhat more common in the two predicted-positive groups (TP 21.85%, FP
20.33%) than the two predicted-negative groups (TN 13.18%, FN 15.55%) — a
modest pattern worth noting: applicants with no external bureau history at
all appear to get flagged as higher-risk by this model somewhat more often
than applicants with bureau history, both correctly (TP) and incorrectly
(FP), which is plausibly related to how the model handles missingness in
the bureau-derived features (XGBoost's native missing-value handling
learns a default split direction for these nulls, and that direction may
lean toward the "risk" side more often than not for this feature family).

## Missingness level by outcome

| Outcome | Mean missing features | Median | Std |
|---|---|---|---|
| TP | 15.93 | 16.0 | 9.54 |
| FN | 15.79 | 15.0 | 10.22 |
| TN | 15.88 | 15.0 | 10.28 |
| FP | 15.63 | 15.0 | 9.39 |

Overall applicant-level missingness (mean ~15.3 missing features per
applicant across the full dataset, per Phase 3) does **not** differ
meaningfully by outcome group here (range: 15.63-15.93, well within normal
variation) — errors are not concentrated among unusually-high-missingness
applicants as a general pattern. This is a useful negative finding: it
means the model's mistakes are not simply "the cases where we didn't have
enough data," they are cases with a typical amount of data that
nonetheless didn't separate cleanly on the features available.

## Categorical variables

Full category-level breakdown (all 8 categorical features x 4 outcome
groups): `results/phase_4/error_analysis_categorical_profile.csv`. No
single rare category was found to dominate any error group in a way that
would suggest a data-quality-specific failure mode (e.g. no category
present in <1% of the training population accounts for a disproportionate
share of FN or FP) — errors are distributed across the common categories
roughly in proportion to their overall prevalence, consistent with the
numeric-feature finding above that errors track the model's general risk
signal rather than a specific subgroup failure.

## Summary

The model's false positives and false negatives are concentrated among
applicants whose profile sits near the model's own decision boundary on
the features it weights most heavily (`ext_source_mean`, utilization,
refusal rate, employment duration) — these are "hard cases" by the model's
own risk signal, not failures tied to missing data, rare categories, or an
unrelated population segment. The one modest exception is a mild
association between having no bureau history at all and being more likely
to be predicted positive (both correctly and incorrectly) — flagged as
worth further investigation in Phase 5 if bureau-history missingness
handling is revisited, but not large enough here to be called a systematic
failure mode.
