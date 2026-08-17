# Phase 6 — Held-Out Test Evaluation

## Test set verification

`data/interim/phase4_splits.json` designates 48,744 `sk_id_curr` values as
the held-out test population. Re-verified independently in Phase 6:
zero overlap with the 246,008 internal-training or 61,503
internal-validation `sk_id_curr` sets; all 48,744 rows have
`is_train == False`.

## Critical finding: test labels are genuinely unavailable

Checking the `target` column for all 48,744 held-out rows: **48,744 of
48,744 rows have a null target (100%)**. Zero rows have a populated
label. This matches a hard assertion already present in Phase 4's own
code (`src/models/final_model.py`: `assert df_test["target"].isna().all()`)
and is not a Phase 6 finding — it reflects the actual structure of the
Home Credit Default Risk Kaggle competition: `application_test.csv` (the
source of this population) never included `TARGET`. Ground-truth labels
for these applicants were retained by Kaggle for private leaderboard
scoring and have never been released in the public dataset.

**Per the Phase 6 stop condition, this is reported rather than worked
around: no test-set ROC-AUC, PR-AUC, precision, recall, F1, accuracy,
specificity, FPR, FNR, confusion matrix, or any other outcome-based
metric can be computed anywhere in this project, in any phase, for this
population.** No such metric appears anywhere in this report or in any
Phase 6 artifact. Full detail: `results/phase_6/test_label_availability.json`.

## What Phase 6 *can* and did verify: locked-model reproducibility on the test set

Although test metrics are impossible, generating test-set *predictions*
from the locked model is not — Phase 4 already did this
(`results/phase_4/final_test_predictions.csv`) and Phase 6 re-verified it
independently, in two ways, using the exact locked configuration recorded
in `results/phase_6/MODEL_LOCK.json` (full 122-feature set, computed
`scale_pos_weight`, hyperparameters unchanged from Phase 4, seed 42,
refit on all 307,511 labeled training rows):

1. **Reloaded Phase 4's cached fitted pipeline** (`final_model_refit_all_train_pipeline.joblib`, originally fit under xgboost 2.0.3) under the environment's current xgboost 2.1.4 and re-ran `predict_proba` on the 48,744 test rows. Maximum absolute difference vs. Phase 4's published `final_test_predictions.csv`: **2.98 × 10⁻⁸** (floating-point noise).
2. **Performed an entirely fresh refit** — same code path (`src.models.train_models.get_classifier`, `src.models.preprocessing.build_xgboost_preprocessor`), same 307,511 training rows, same seed, run today under xgboost 2.1.4 — and generated new predictions. Maximum absolute difference vs. Phase 4's published predictions: **2.98 × 10⁻⁸**, identical to check 1.

Both checks confirm the locked model is fully reproducible and that the
xgboost 2.0.3→2.1.4 upgrade performed during Phase 5 did not alter this
model in any measurable way. Full detail:
`results/phase_6/reproducibility_check.json`.

Phase 6's canonical test predictions (identical in substance to Phase 4's,
regenerated here as part of the Phase 6 lock-and-verify procedure, saved
as a new file rather than overwriting Phase 4's) are in
`results/phase_6/phase6_test_predictions.csv` — 48,744 rows, columns
`sk_id_curr`, `predicted_probability`, `predicted_class` (at the locked
threshold 0.65). Predicted-positive count: 6,417 / 48,744 (13.16%),
identical to Phase 4's. Verified zero NaN/Inf values in the probability
column.

**The threshold used to derive `predicted_class` is 0.65, the value
locked in Phase 4/5 — it was not tuned, adjusted, or re-derived using any
test-set information, because no test-set information (labels) exists to
tune against.**

## Validation-vs-test generalization: what can honestly be said

The originally-requested comparison (validation vs. test ROC-AUC, PR-AUC,
precision, recall, F1, specificity, FPR, FNR, confidence intervals on the
deltas) **cannot be performed** — it requires test-set ground truth that
does not exist. Presenting internal-validation numbers alone and calling
that "validation-vs-test generalization" would be misleading, so this
report does not do that.

What Phase 6 can honestly state: the internal-validation metrics remain
the project's only genuine empirical performance evidence for this model
(ROC-AUC 0.7808, PR-AUC 0.2774, and at threshold 0.65: precision 0.257,
recall 0.463, F1 0.331, from `results/phase_4/threshold_metrics.csv`).
These numbers describe performance on 61,503 rows that were never used
for any training or selection decision — but they are *not* held-out-test
numbers, and the gap between "unbiased internal validation" and "the
model's true out-of-population performance" (which the true Kaggle test
labels would measure) remains genuinely unknown and unmeasurable from
inside this project. This is stated as a limitation, not resolved.

## What would change this

If genuine test labels ever became available (e.g., a labeled
Home Credit Default Risk dataset release, or a project decision to
re-partition `application_train` into a smaller train/validation/test
split so that all three partitions have labels), a real validation-vs-
test comparison could be performed at that point. That would be a data
architecture change, not a Phase 6 activity, and is noted as a future
limitation rather than attempted here.
