# Phase 3 — Preprocessing Design for Phase 4

This is a design document only — **no preprocessing pipeline is implemented
in Phase 3**, and no model is trained. Recommendations are derived directly
from the measured findings in `FEATURE_DISTRIBUTIONS.md`,
`MISSINGNESS_ANALYSIS.md`, `OUTLIER_ANALYSIS.md`, and
`CORRELATION_ANALYSIS.md`.

## Why preprocessing needs differ by model family

Logistic Regression is a linear model operating on a weighted sum of raw
feature values: unscaled features with very different magnitudes (e.g.
`age_years` in [20,69] vs. `bureau_total_credit_sum` in [0, 1 billion])
distort the effective learning rate/regularization penalty per feature, and
heavy skew/outliers exert outsized leverage on the fitted coefficients — so
scaling, outlier handling, and encoding all materially affect it. Decision
Trees, Random Forest, and XGBoost split on threshold comparisons within a
single feature at a time; they are invariant to monotonic transformations
(scaling, log-transform) and are naturally robust to outliers and skew
(a split just moves to a different threshold), so most of the numeric
preprocessing that Logistic Regression needs is unnecessary busywork for
tree models — applying it anyway (e.g. blanket `StandardScaler` on every
feature for every model) is explicitly the wrong default per project rule.

## A. Logistic Regression

- **Numerical imputation**: required (Logistic Regression cannot handle
  NaN). For no-history nulls (bureau/prev/pos/cc/inst families), impute with
  a value that preserves the "no history" signal distinctly from "had
  history with a low value" — e.g. median imputation *plus* retaining the
  existing count column (`bureau_credit_count` etc., already 0 for
  no-history rows) as a separate feature so the model can still recover the
  distinction. For genuine-unknown (`ext_source_1/2/3`), median or a
  learned imputation; do not use 0 (0 is a plausible real score value on
  some `ext_source` scales and would conflate "unknown" with "measured
  low").
- **Categorical encoding**: required. One-hot encoding for the 8 categorical
  columns is appropriate given their low cardinality (2-6 categories each,
  per `PHASE_3_REPORT.md` §5); avoid target encoding for Logistic Regression
  specifically, since it can leak target information through the encoding
  itself if not done with careful cross-validation folds — safer to reserve
  target encoding (if used at all) for the tree models below with strict
  fold discipline.
- **Scaling**: required — `StandardScaler` or `RobustScaler`. Given the
  heavy skew found in 52 of 114 numeric features (`FEATURE_DISTRIBUTIONS.md`),
  `RobustScaler` (median/IQR-based) is preferable to `StandardScaler`
  (mean/std-based) for the most skewed features, since it is less distorted
  by the outlier tails documented in `OUTLIER_ANALYSIS.md`.
- **Skewed features**: transform. `log1p` is a reasonable default for the
  non-negative heavily-right-skewed monetary features
  (`bureau_total_credit_sum`, `prev_avg_amt_credit`, `inst_avg_instalment_amt`,
  etc. — see per-feature log1p results in `OUTLIER_ANALYSIS.md`, several
  reduce skew substantially). Do not apply log1p mechanically to every
  skewed feature — `bureau_total_overdue`'s log1p result was measured to be
  *worse* by one interpretation (skew after transform 11.3, still extreme)
  because of its extreme zero-inflation; a "has-overdue" binary plus a
  separately-transformed nonzero-amount feature is a better fit for that
  one specifically.
- **Outliers**: winsorize (cap at p1/p99 or similar) the features flagged in
  `OUTLIER_ANALYSIS.md`, especially `amt_income_total` (the strongest
  data-quality-anomaly candidate) and `cc_max_utilization`'s extreme tail —
  uncapped, a single 117-million-income row could dominate a linear model's
  fitted coefficient for that feature.
- **Missingness indicators**: per `MISSINGNESS_ANALYSIS.md`, no new
  indicator columns are needed beyond what the existing `*_count` features
  already encode, with the possible exception of testing whether an
  explicit `ext_source_1_is_missing` flag adds value (Phase 4 experiment,
  not decided here).
- **Class imbalance**: `class_weight='balanced'` (or manually tuned weights)
  is the natural Logistic-Regression-native approach; complements rather
  than replaces threshold tuning at evaluation time.
- **Feature selection**: given the count-family redundancy cluster
  identified in `CORRELATION_ANALYSIS.md` (7 pairs at r=0.82-0.95),
  Logistic Regression is the model family most sensitive to this
  (multicollinearity inflates coefficient variance); L2 (Ridge) or L1
  (Lasso) regularization is recommended as the primary mitigation rather
  than manual pre-removal, so the model itself down-weights redundant
  features using the training data.

## B. Decision Tree

- **Numerical imputation**: scikit-learn's `DecisionTreeClassifier` does
  not natively support NaN (unlike some other tree implementations) — some
  imputation is still required, but the specific *value* chosen matters far
  less than for Logistic Regression, since the tree can carve out a split
  that isolates the imputed constant if it's predictive of missingness.
  Simple median/mode imputation is sufficient; the elaborate treatment
  needed for linear models is not necessary here.
- **Categorical encoding**: ordinal or target encoding both work reasonably
  well for trees (trees don't assume an ordering is meaningful — they'll
  just find whatever splits reduce impurity); one-hot is also fine at this
  low cardinality. No strong preference; consistency with the other tree
  models (Random Forest, XGBoost) below is more valuable than optimizing
  this choice for the Decision Tree alone.
- **Scaling**: **not required.** Trees split on `feature <= threshold`,
  which is invariant to monotonic rescaling.
- **Skewed features / outliers**: **no transformation required.** A single
  extreme `amt_income_total` outlier can only ever affect the placement of
  one split threshold, not distort a fitted weight — trees are naturally
  robust to exactly the kind of anomaly found in `OUTLIER_ANALYSIS.md`.
- **Missingness indicators**: generally unnecessary for the same reason as
  imputation — the tree can learn to split on the underlying `*_count`
  columns directly.
- **Class imbalance**: `class_weight='balanced'`, or explicit
  cost-sensitive splitting criteria.
- **Feature selection**: a single decision tree benefits from *some*
  pruning/`max_depth` control regardless of redundancy, since it will
  otherwise overfit on this feature count; redundant features are not
  individually harmful the way they are for Logistic Regression (the tree
  simply picks whichever correlated feature reduces impurity marginally
  more at a given split and ignores the other), so the count-family
  redundancy cluster is a lower-priority concern here than for Logistic
  Regression.

## C. Random Forest

Same as Decision Tree for scaling/skew/outliers (not required — ensemble of
trees, same invariances). Differences from a single Decision Tree:

- **Imputation**: same requirement as Decision Tree (median/mode
  sufficient).
- **Class imbalance**: `class_weight='balanced'` or
  `class_weight='balanced_subsample'` (the latter is Random-Forest-specific
  and often preferable since it rebalances per bootstrap sample).
- **Feature redundancy**: actively **beneficial** rather than harmful for
  Random Forest specifically — correlated/redundant features increase the
  chance that at least one "good" version of a signal is available at any
  given random feature subset per split, which is part of how Random Forest
  reduces variance. The count-family redundancy cluster does not need to be
  reduced for this model family.
- **Feature importance**: Random Forest's native (impurity-based or
  permutation) importance will be usable in Phase 4 to cross-check the
  univariate association findings in this report (`ext_source_mean`,
  `cc_avg_utilization`, `age_years`, etc.) against multivariate importance —
  explicitly a Phase 4 activity, not performed here (see
  `PHASE_3_REPORT.md` §8 for why the distinction matters).

## D. XGBoost

- **Numerical imputation**: **not required.** XGBoost natively handles
  missing values by learning a default split direction for NaN at each
  tree node during training — this is a meaningful advantage over the other
  three model families given how much genuine missingness this dataset has
  (mean 15.31 missing features per applicant, `MISSINGNESS_ANALYSIS.md`),
  and is worth calling out explicitly as a reason XGBoost may have an edge
  on this specific dataset in Phase 4, independent of its typical accuracy
  advantages.
- **Categorical encoding**: modern XGBoost (with `enable_categorical=True`)
  can handle categorical columns natively; alternatively, ordinal or target
  encoding both work well. A Phase 4 implementation decision, not resolved
  here.
- **Scaling / skew / outliers**: **not required**, same reasoning as the
  other tree-based models.
- **Class imbalance**: `scale_pos_weight` (ratio of negative to positive
  class counts — the measured 11.39 imbalance ratio from `TARGET_ANALYSIS.md`
  is the direct input to this parameter) is XGBoost's native mechanism;
  complements threshold tuning at evaluation time.
- **Feature redundancy**: like Random Forest, not harmful; XGBoost's
  column subsampling (`colsample_bytree`/`colsample_bynode`) benefits from
  redundant features for the same variance-reduction reason.

## Cross-cutting: train/validation split and threshold selection

- **Stratified split** on `TARGET` is required for all four models, given
  the 11.39:1 imbalance (`TARGET_ANALYSIS.md`) — an unstratified split risks
  validation folds with a meaningfully different positive rate purely by
  chance at this rarity.
- **`is_train`** must be the only source of the train/test partition
  boundary for final scoring; the **train**-side rows still need their own
  internal train/validation split (or k-fold CV) for model selection and
  threshold tuning, since `application_test` has no `TARGET` and cannot be
  used for either.
- **Threshold selection** is explicitly out of scope for Phase 3 (no model
  exists yet to threshold) but the groundwork is here: given the 8.07% base
  rate, the default 0.5 threshold on a well-calibrated model would classify
  almost nothing as positive — Phase 4's threshold analysis (per the
  original project brief) is not optional, it is close to mandatory given
  what Phase 3 measured.

## What Phase 3 explicitly does NOT decide

Per project rule, this document recommends *approaches*, not final
hyperparameters, specific imputation constants, or a chosen encoding
library/implementation — those are Phase 4 implementation decisions, made
and justified when the actual pipeline is built and can be validated
end-to-end.
