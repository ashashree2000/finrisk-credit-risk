# Phase 4 — Modeling, Experimentation & Evaluation: Master Report

**Project**: FinRisk — Credit Risk Prediction & Financial Behaviour
Analytics (Home Credit Default Risk). This document is the entry point for
the 6-report Phase 4 deliverable set; sections reference the dedicated
reports (`MODEL_COMPARISON.md`, `THRESHOLD_ANALYSIS.md`,
`FEATURE_IMPORTANCE.md`, `ABLATION_ANALYSIS.md`, `ERROR_ANALYSIS.md`) for
full detail rather than duplicating every table here.

## 1. Experimental setup

Repository identity was verified as FinRisk (Home Credit Default Risk
dataset, `applicant_features` table, TARGET semantics, Phase 1-3
documentation all present) before any Phase 4 code was written — no
FinGuide references exist anywhere in this repository. Environment: same
sandbox as Phase 1-3 (Ubuntu 22.04.5 aarch64, Python 3.10.12, 4 CPUs,
~3.8GB RAM), DuckDB as the working database (unchanged since Phase 2/3).
`xgboost==2.0.3` and `pytest` were installed this phase (both listed in
`requirements.txt` but not previously installed in this sandbox). Fixed
random seed 42 (matching `config/config.yaml`'s `project.random_seed`)
used everywhere a stochastic algorithm or split is involved.

## 2. Dataset and split

Source: `applicant_features` (356,255 rows, 125 columns), unchanged since
the Phase 3 column-casing fix — verified again this phase, not re-derived.

| Population | Rows | Source |
|---|---|---|
| Total | 356,255 | `applicant_features` |
| Modeling population (`is_train == 1`) | 307,511 | existing `is_train` column |
| Held-out test (`is_train == 0`) | 48,744 | existing `is_train` column |
| Internal training split | 246,008 | stratified 80% of the modeling population |
| Internal validation split | 61,503 | stratified 20% of the modeling population |

Internal split: `sklearn.model_selection.train_test_split(test_size=0.2,
stratify=TARGET, random_state=42)` on the 307,511 modeling-population rows
only — actual resulting counts computed and recorded (not hard-coded) in
`data/interim/phase4_splits.json`, together with the exact `sk_id_curr`
membership of each split, so every downstream script (each run as an
independent process in this environment) uses an identical split without
re-deriving it. Verified positive rate: internal training 8.0729%,
internal validation 8.0728% — both within 0.001pp of the Phase 3-measured
8.07% training population rate.

## 3. Leakage prevention

Every preprocessing statistic (median for imputation, RobustScaler
center/scale, one-hot/ordinal category lists, Winsorizer percentiles) is
fit exclusively inside an `sklearn.pipeline.Pipeline` /
`sklearn.compose.ColumnTransformer`, called via `.fit()` only on the
246,008-row internal training split, for every experiment except the
single final refit (§17, which uses all 307,511 labeled rows by design,
after all decisions were already locked in). The held-out 48,744-row test
population was not touched by any model-selection, preprocessing-fitting,
feature-selection, hyperparameter-selection, threshold-selection, or
ablation-decision code path — it is loaded for the first time in
`src/models/final_model.py`, after §16-17's decisions were finalized, and
used only to generate `results/phase_4/final_test_predictions.csv`.
`tests/test_phase4_models.py` includes automated leakage checks
(`test_saved_splits_no_leakage`, train/val/test `sk_id_curr` set
disjointness) — see §19 for the full test results.

## 4. Feature set

122 features, taken directly from Phase 3's mechanical classification
(`data/interim/feature_selection_decisions.csv`, everything with category
!= DROP) — not re-decided in Phase 4. Excluded: `sk_id_curr`, `target`,
`is_train` (exactly 3, matching the Phase 3 baseline spec). Verified
programmatically at load time
(`src/models/data_utils.get_baseline_feature_lists`, asserts 122/114/8/3)
and by `tests/test_phase4_models.py::test_baseline_feature_counts` and
`test_excluded_columns_never_in_feature_set`.

## 5. Preprocessing by model

Full design in `reports/phase_3/PREPROCESSING_PLAN.md`, implemented as
fittable transformers in `src/models/preprocessing.py`:

- **Logistic Regression**: median imputation -> log1p (on the 18 Phase-3
  "KEEP WITH TRANSFORMATION" skewed features only) -> `RobustScaler`;
  categorical -> most-frequent imputation -> `OneHotEncoder(handle_unknown
  ='ignore')`.
- **Decision Tree / Random Forest**: median imputation (sklearn trees
  require finite input); categorical -> most-frequent imputation ->
  `OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)`;
  no scaling, no log transform, no capping (trees are invariant to
  monotonic transforms).
- **XGBoost**: no numeric imputation at all — NaN passed through for
  native missing-value handling (a dtype coercion to float64 only, to fix
  a real bug where DuckDB's pandas nullable-Int64 output was incompatible
  with XGBoost's numpy input — see §11); categorical -> most-frequent
  imputation -> `OrdinalEncoder`.

A separate `Winsorizer` transformer (percentile bounds learned via
`.fit()` on training data only) exists specifically for the Experiment 8
outlier-treatment ablation, not the default Logistic Regression pipeline.

## 6. Baseline model results (Experiment 1)

Full table: `MODEL_COMPARISON.md` §"Experiment 1". At threshold 0.50
(reference point only):

| Model | ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|---|---|
| **XGBoost** | **0.7808** | **0.2774** | 0.1906 | 0.6663 | 0.2964 | 0.7447 |
| Random Forest | 0.7604 | 0.2519 | 0.0000 | 0.0000 | 0.0000 | 0.9193 |
| Decision Tree | 0.7197 | 0.1985 | 0.1569 | 0.6207 | 0.2504 | 0.7000 |
| Logistic Regression | 0.6395 | 0.1252 | 0.1109 | 0.7605 | 0.1936 | 0.4887 |

Random Forest's 91.93% accuracy alongside 0.0000 precision/recall is the
clearest illustration in this project of why accuracy is not used for
model selection (project rule) — it is achieved by predicting the
majority class for every single validation row.

## 7. PR-AUC comparison

XGBoost > Random Forest > Decision Tree > Logistic Regression (0.2774 >
0.2519 > 0.1985 > 0.1252). Figure: `figures/phase_4/pr_curves.png`. PR-AUC
was the primary ranking criterion per project rule, given the 8.07%
positive rate — this ranking is stable across the full 122-feature and
reduced 117-feature runs (Experiment 7).

## 8. ROC-AUC comparison

Same ordering: 0.7808 > 0.7604 > 0.7197 > 0.6395. Figure:
`figures/phase_4/roc_curves.png`. PR-AUC and ROC-AUC agree on model
ordering here, which is not guaranteed in general for imbalanced problems
— both are reported per project rule, with PR-AUC given the primary
weight.

## 9. Threshold analysis

Full detail: `THRESHOLD_ANALYSIS.md`. 19-threshold sweep (0.05-0.95) for
all 4 baseline models; confirmed each model's F1-maximizing threshold
differs (XGBoost/Decision Tree: 0.65, Random Forest: 0.15, Logistic
Regression: near the low end of the sweep) — direct evidence 0.50 is not
uniformly appropriate. Figure: `figures/phase_4/threshold_sensitivity.png`.

## 10. Feature importance

Full detail: `FEATURE_IMPORTANCE.md`. `ext_source_mean` — Phase 3's
strongest univariate finding (point-biserial r=-0.2221) — is confirmed as
the #1-ranked feature by 4 of 5 Phase 4 importance measures (Decision Tree
and Random Forest impurity, Random Forest permutation, XGBoost gain); it
ranks 3rd for Logistic Regression, a genuine (not forced) divergence.
`results/phase_4/feature_importance.csv` (636 rows).

## 11. Error analysis

Full detail: `ERROR_ANALYSIS.md`. Best validation model (XGBoost baseline)
analyzed at the selected threshold (0.65): false positives and false
negatives concentrate among applicants near the model's own decision
boundary on its most-weighted features (`ext_source_mean`, credit-card
utilization, refusal rate) rather than among high-missingness or
rare-category applicants specifically — a modest exception noted for
no-bureau-history applicants being somewhat more likely to be predicted
positive (both correctly and incorrectly).

## 12. Class imbalance experiments

Full detail: `ABLATION_ANALYSIS.md` §"Experiment 9". Logistic Regression:
`class_weight='balanced'` improves every metric over `None`, including
threshold-independent ROC-AUC/PR-AUC (large, unambiguous effect). XGBoost:
`scale_pos_weight` (computed 11.3871) trades a small amount of ranking
quality (ROC-AUC -0.0037, PR-AUC -0.0053 vs. unweighted) for a much more
usable recall at threshold 0.5 (0.666 vs. 0.049) — direct evidence that
class weighting and threshold tuning are different levers, per project
rule.

## 13. Feature ablation (redundancy)

Full detail: `ABLATION_ANALYSIS.md` §"Experiment 7". Removing the 5
count-family features Phase 3 flagged as the top redundancy candidate
changes ROC-AUC/PR-AUC by less than 0.002 in either direction for every
model — confirmed safe to remove if ever needed, but not performance-
justified to remove. Final model retains the full 122-feature set on this
basis (see §16).

## 14. Outlier-treatment ablation

Full detail: `ABLATION_ANALYSIS.md` §"Experiment 8". Phase 3's recommended
`amt_income_total` treatment (train-fitted winsorization + log1p) changed
Logistic Regression's PR-AUC by -0.0008 and ROC-AUC by +0.0001 relative to
no treatment — negligible in both directions, reported honestly rather
than assumed to help.

## 15. Calibration

Full detail: `ABLATION_ANALYSIS.md` §"Experiment 10". Brier scores:
Random Forest 0.0680, XGBoost 0.1726, Logistic Regression 0.2544. Random
Forest's low score is explicitly caveated as likely reflecting its
probability compression toward the base rate (a consequence of the
threshold-0.5 degeneracy already found in Experiment 1) rather than
genuinely superior calibration, since its ranking quality (PR-AUC) is
lower than XGBoost's. No recalibration (Platt/isotonic) was performed —
explicitly out of scope for Phase 4, documented rather than silently
skipped.

## 16. Final model selection rationale

**Selected: XGBoost, full 122-feature set, `scale_pos_weight` (computed),
standard preprocessing, unchanged Experiment-1 hyperparameters**
(`n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, gamma=0.0`).

Considered against the documented criteria (project rule — PR-AUC given
particular weight, no single criterion decisive on its own):

- **PR-AUC / ROC-AUC**: XGBoost highest among all properly imbalance-
  handled configurations tested (0.2774 / 0.7808), ahead of Random Forest,
  Decision Tree, and Logistic Regression by clear margins (§6-8).
- **Precision/recall/F1 at a usable threshold**: at its own selected
  threshold (0.65, §17), XGBoost reaches F1=0.331, the highest
  max-F1 of any model (Random Forest 0.309, Decision Tree 0.272, Logistic
  Regression 0.194 — see `THRESHOLD_ANALYSIS.md`).
  Random Forest, despite competitive ROC-AUC/PR-AUC, was **not** selected
  because its default `balanced_subsample` configuration produces zero
  positive predictions at threshold 0.5, a usability concern that would
  need its own threshold-tuning story functionally identical to what
  XGBoost already provides at lower computational cost.
- **Calibration**: not decisive (XGBoost's Brier score is worse than
  Random Forest's but the latter's is confounded by probability
  compression, §15) — not used to break the tie either way.
- **Computational cost**: XGBoost trains in ~9-15 seconds vs. 21-57
  seconds for the other three models on this hardware (4 CPUs, ~3.8GB RAM)
  — a real advantage for iteration speed and for the final refit step.
- **Interpretability**: gain-based feature importance available and
  produced consistent, sensible rankings (§10); comparable interpretability
  to Random Forest, better than a black-box ensemble would be, though
  less directly interpretable than Logistic Regression's coefficients.
- **Stability**: PR-AUC/ROC-AUC changed by <0.001 between the full and
  reduced (count-family-ablated) feature sets (§13) — stable to the
  documented redundancy.
- **Feature importance and error patterns**: `ext_source_mean` dominance
  cross-validated against Phase 3's univariate finding (§10); errors
  concentrate in defensible "hard case" territory rather than a specific
  failure mode (§11).

**Feature set decision**: full 122 features retained, not the ablated 117,
because Experiment 7 showed no performance benefit to removing the
count-family cluster — per project rule, features are not dropped without
a performance justification, and none was found.

**Logistic Regression, Decision Tree were not selected**: both
underperformed XGBoost on every ranking metric with no compensating
advantage large enough to outweigh it (Logistic Regression's only
theoretical advantage, direct coefficient interpretability, does not
offset a PR-AUC gap of 0.152; Decision Tree's simplicity does not offset
a PR-AUC gap of 0.079, and Random Forest already offers comparable
ensemble robustness at higher PR-AUC).

## 17. Final threshold selection rationale

**Selected: 0.65**, chosen by the maximum-F1 criterion on the validation
threshold sweep for the selected model (F1=0.3306, precision=0.257,
recall=0.463 — full sweep in `THRESHOLD_ANALYSIS.md`). This is a
statistical tie-breaker, explicitly not a business/cost-based decision —
no monetary cost was assumed for false positives or false negatives, per
project rule. Two alternative operating points (threshold 0.50: higher
recall/lower precision; threshold 0.30: much higher recall/much lower
precision) are documented in `THRESHOLD_ANALYSIS.md` as equally legitimate
choices depending on deployment priorities not determined in this phase.

## 18. Final test prediction generation

The final model was refit on **all 307,511 labeled training rows**
(`is_train == 1`), with preprocessing fit fresh on those rows only, after
every decision above (model family, feature set, preprocessing,
hyperparameters, imbalance strategy, threshold) was already finalized
using validation data alone — the held-out test set was not loaded into
any script until this step. Computed `scale_pos_weight` on the full
307,511-row training population: 282,686 negative / 24,825 positive =
11.3872 (matches `results/phase_4/final_model_selection.json`). Refit
completed in 8.89s. Predictions generated for all
48,744 held-out test rows: `results/phase_4/final_test_predictions.csv`
(columns: `sk_id_curr`, `predicted_probability`, `predicted_class` at
threshold 0.65). Predicted-positive rate on the test set: 13.16% (reported
for reference only, not a validated metric — see §19).

## 19. No test-set leakage / no fabricated test metrics

Verified programmatically before prediction generation
(`src/models/final_model.py`): all 48,744 held-out rows have a null
`target` value (asserted, not assumed). Consequently **no accuracy,
precision, recall, F1, ROC-AUC, or PR-AUC was computed or could be
computed against the held-out test set** — `final_test_predictions.csv`
contains only `sk_id_curr`, `predicted_probability`, `predicted_class`, no
label column, and no test-set performance claim appears anywhere in Phase
4's reports. `tests/test_phase4_models.py::test_final_predictions_no_target_column`
and `test_final_predictions_schema_if_present` assert this programmatically.

## 20. Limitations

- No hyperparameter search was performed for any model (project
  constraint: "no massive grid search") — all 4 baseline configurations
  use a single, reasonable, manually-chosen parameter set. A modest
  randomized or Bayesian search in Phase 5 could plausibly improve on
  these results, particularly for XGBoost.
- Calibration was measured but not corrected — the selected model's
  probabilities should not be used as literal risk percentages without
  recalibration if that matters for a downstream use case.
- The threshold (0.65) was selected by a statistical criterion (max F1)
  with no cost model — a real deployment decision would need input on the
  relative cost of false positives vs. false negatives, which was
  explicitly out of scope.
- Random Forest's permutation importance and the error analysis were both
  computed on validation-row samples (10,000 and the full 61,503 rows
  respectively) for compute-time reasons; permutation importance in
  particular carries sampling variance not fully quantified here beyond
  the reported `importance_std`.
- The count-family redundancy ablation (Experiment 7) tested exactly one
  reduction rule (documented, reproducible) — other reduction choices
  within the same cluster were not tested and might behave differently.
- No SHAP analysis was performed (permitted but not required by project
  spec; gain/impurity/permutation importance were judged sufficient and
  cheaper).
- The final model was refit once on all labeled data with no internal
  validation of that specific refit run (by construction — there is no
  more held-out labeled data left at that point); its behavior is assumed,
  not verified, to match the validation-set behavior of the
  otherwise-identical Experiment 1 XGBoost configuration.

## Recommendations for Phase 5

1. Consider a modest, budgeted hyperparameter search for XGBoost specifically
   (the selected model family), given its computational cheapness (~9s per
   fit) makes even a small randomized search tractable within similar time
   constraints.
2. If deployment requires literal probability estimates (not just ranking/
   thresholded classification), add a calibration step (Platt scaling or
   isotonic regression, fit on a held-out calibration fold) on top of the
   selected XGBoost configuration.
3. Establish the actual relative cost of false positives vs. false
   negatives with the relevant business stakeholders before finalizing a
   production threshold — Phase 4 deliberately did not assume one, and the
   0.65 selection should be revisited once that input exists.
4. If model simplicity/interpretability becomes a hard requirement, the
   Experiment 7 reduced 117-feature set is a validated, performance-neutral
   starting point (not required by current findings, but available).
5. Consider testing whether an unweighted XGBoost model paired with a very
   low custom threshold can match or exceed the `scale_pos_weight`-weighted
   model's usable recall while retaining its slightly higher raw ranking
   quality (an open question raised but not resolved in Experiment 9).
6. Any model training, API, UI, or deployment work beyond what is
   documented here belongs to a later phase, per project rule — Phase 4
   stops here.
