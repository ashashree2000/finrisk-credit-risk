# Phase 4 — Ablation & Auxiliary Experiments (7, 8, 9, 10)

## Experiment 7 — count-family redundancy ablation

**Question**: does removing Phase 3's flagged count-family redundancy
cluster harm predictive performance? Phase 3 explicitly declined to
prescribe which features to drop (`reports/phase_3/CORRELATION_ANALYSIS.md`)
and explicitly warned against dropping features on correlation alone.

**Drop rule** (documented in full, with reasoning, in
`src/models/ablation_redundancy.py`): within each of 3 within-family
correlated clusters, keep the total/general-purpose count plus one
behaviorally-distinct count, drop the near-duplicate subset counts:

- bureau cluster: keep `bureau_credit_count` (total), `bureau_active_count`
  (current exposure); drop `bureau_closed_count` (r=0.934 with the total),
  `bureau_consumer_credit_count` (r=0.943 with the total)
- previous-application cluster: keep `prev_app_count` (total),
  `prev_approved_count` (approval outcome); drop `prev_cash_loan_count`,
  `prev_consumer_loan_count` (loan-type subsets of the total)
- POS cluster: keep `pos_loan_count`; drop `pos_record_count` (r=0.861)

Net: 122 -> 117 features. All 4 models retrained on the reduced set,
identical hyperparameters/imbalance strategy/seed to their Experiment 1
baseline.

**Result** (full table in `MODEL_COMPARISON.md` §"Experiment 7"):

| Model | ΔROC-AUC (reduced - full) | ΔPR-AUC (reduced - full) |
|---|---|---|
| xgboost | +0.0002 | +0.0005 |
| random_forest | +0.0008 | -0.0016 |
| decision_tree | -0.0012 | -0.0005 |
| logistic_regression | -0.0006 | -0.0001 |

**Finding**: every delta is within noise (< 0.002 in magnitude) — **the
identified redundancy does not measurably harm predictive performance
when removed, and does not measurably help either.** Per the project rule
("if performance is unchanged or improves after reduction, document that;
if it worsens, document that; do not automatically remove correlated
features"), this is reported as a wash. The 5 dropped features are
confirmed **safe to remove without cost** if a future phase needs a
smaller feature set (e.g. for latency or interpretability reasons), but
there is **no performance-based justification to remove them** either —
consistent with Phase 3's principle that a defensible feature set, not the
smallest one, is the goal. The final model (see `PHASE_4_REPORT.md` §16)
retains the full 122-feature set on this basis.

## Experiment 8 — outlier-treatment ablation (`amt_income_total`, Logistic Regression)

**Question**: does Phase 3's recommended treatment for `amt_income_total`
(train-fitted [1,99] percentile winsorization + log1p, ahead of scaling)
measurably improve Logistic Regression performance versus leaving it
untransformed (median impute + scale only, alongside the other 17
Phase-3-flagged skewed features which keep their standard log1p
treatment either way)?

**Result**:

| Variant | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| A: raw (no log1p, no cap) | 0.6398 | 0.1262 | 0.1109 | 0.7617 | 0.1937 |
| B: capped (winsorized + log1p) | 0.6399 | 0.1254 | 0.1112 | 0.7607 | 0.1941 |

**Finding**: the difference is negligible in both directions (ROC-AUC
+0.0001 for capped, PR-AUC -0.0008 for capped — i.e. capping very
marginally *hurt* PR-AUC and very marginally *helped* ROC-AUC, both well
within what could be sampling noise from a single train/validation split).
Explicitly reported as negligible, per project rule ("do not assume the
Phase 3 recommendation must improve model performance" — it did not,
measurably, in this single-feature, single-model test). A plausible
explanation: `RobustScaler` (used in both variants for every numeric
feature) is itself resistant to a small number of extreme values since it
scales by IQR rather than mean/std, so most of the practical benefit
winsorization would provide is already captured before the winsorization
step even runs. This does not mean winsorization is "wrong" — only that
its incremental effect on top of RobustScaler, for this one feature, in
this one model, was not measurable here.

## Experiment 9 — class-imbalance strategy comparison

**Question**: how much does the imbalance-handling mechanism itself
(independent of threshold choice) matter?

**Logistic Regression**: `class_weight=None` vs. `class_weight='balanced'`

| Variant | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| None | 0.5138 | 0.0840 | 0.1146 | 0.0022 | 0.0043 |
| balanced | 0.6395 | 0.1252 | 0.1109 | 0.7605 | 0.1936 |

`class_weight='balanced'` improves **every** metric, including the
threshold-independent ones (ROC-AUC +0.1257, PR-AUC +0.0412) — a large,
unambiguous effect for this model. Unweighted Logistic Regression at
threshold 0.5 essentially never predicts positive (recall 0.0022) because
the optimizer, minimizing unweighted log-loss on an 11.4:1-imbalanced
target, settles on decision-boundary placement that almost always favors
the majority class.

**XGBoost**: `scale_pos_weight=1` vs. `scale_pos_weight=11.3871` (computed
from the actual internal training split: 226,148 negative / 19,860
positive = 11.3871 — the ratio is computed fresh from the 246,008-row
internal training split each time, not hard-coded; it happens to round to
the same 11.39 Phase 3 measured on the full 307,511-row training
population, which is expected since the internal split is a stratified
subsample of it)

| Variant | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| scale_pos_weight=1 | 0.7845 | 0.2827 | 0.5755 | 0.0491 | 0.0906 |
| scale_pos_weight=11.39 | 0.7808 | 0.2774 | 0.1906 | 0.6663 | 0.2964 |

Here the pattern is different: the unweighted variant has **marginally
higher** ROC-AUC (+0.0037) and PR-AUC (+0.0053) — both threshold-independent
ranking measures barely move — but recall collapses to 0.049 at threshold
0.5 (misses 95% of difficulty cases) versus 0.666 for the weighted variant.
**This is the key empirical lesson of Experiment 9, stated explicitly per
project rule: class weighting and threshold tuning solve different
problems.** For XGBoost, `scale_pos_weight` did not meaningfully change
the model's underlying *ranking* ability (a threshold-independent
property) — it changed where the probability mass falls relative to a
fixed threshold, which is a *usability* property at any single operating
point. An unweighted XGBoost model, if paired with a sufficiently low
custom threshold instead of 0.5, could plausibly reach comparable recall
to the weighted model — Phase 4 did not test this specific combination,
and it is noted here as an open question rather than resolved.

## Experiment 10 — calibration

Reads cached validation predictions only, no retraining. Brier score (lower
is better; a well-calibrated model predicting the true 8.07% base rate for
every row would score ≈ 0.0807 x 0.9193 ≈ 0.0742) and 10-bin quantile
calibration curves for the three strongest baseline configurations:

| Model | Brier score |
|---|---|
| random_forest_baseline | 0.0680 |
| xgboost_baseline | 0.1726 |
| logistic_regression_baseline | 0.2544 |

Figure: `figures/phase_4/calibration_curves.png`.

**Important caveat, stated explicitly rather than left implicit**: Random
Forest's low Brier score here is not straightforwardly evidence of good
calibration — Experiment 1 already established that this model's
`balanced_subsample`-weighted probabilities are compressed low enough that
zero validation rows cross 0.50. A model that predicts values clustered
near the ~8% base rate for nearly everyone will mechanically achieve a low
Brier score close to the base-rate-only value (≈0.074) simply by never
being confidently wrong in either direction, independent of whether its
*relative ranking* of applicants (which is what ROC-AUC/PR-AUC measure) is
actually good — and Random Forest's ranking quality (PR-AUC 0.252) is in
fact below XGBoost's (0.277) despite the better Brier score. Both
Logistic Regression and XGBoost's higher Brier scores are consistent with
their `class_weight`/`scale_pos_weight` settings deliberately distorting
the loss function to shift the decision boundary — which, by construction,
also distorts probability calibration; this is an expected, not
surprising, side effect of imbalance correction, not a defect.

**No recalibration** (e.g. Platt scaling, isotonic regression) was
performed in Phase 4 — this is explicitly out of scope, documented rather
than silently skipped. If a downstream use case needs well-calibrated
probabilities (as opposed to well-ranked ones, which is what this Phase 4
selection process optimized for), that recalibration step would need to
happen in Phase 5 or later, on top of the selected model.
