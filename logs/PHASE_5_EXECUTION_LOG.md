# Phase 5 Execution Log

## 1. Authorization and inspection

Phase 5 was explicitly authorized by the user after Phase 4 completion
(15/15 tests passed, XGBoost + full 122 features + computed
`scale_pos_weight` selected, validation ROC-AUC=0.7808, PR-AUC=0.2774,
threshold=0.65, held-out test set untouched, `final_test_predictions.csv`
already generated with no test metrics fabricated).

Before writing any Phase 5 code: read `logs/PROJECT_STATE.json` and
`logs/PHASE_4_CHECKPOINT.json` in full; re-read all 7 Phase 4 reports;
inspected `src/models/*.py` (all 15 Phase 4 modules) and
`results/phase_4/experiment_registry.csv` (13 prior experiment
configurations); recorded MD5 checksums of `results/phase_4/model_comparison.csv`
and `results/phase_4/final_test_predictions.csv` as an immutability
baseline. Wrote `reports/phase_5/PHASE_5_PLAN.md` and stopped for
approval, per instruction.

## 2. Methodological clarifications

The user supplied 12 explicit clarifications before authorizing
execution (verbatim reference: `reports/phase_5/PHASE_5_PLAN.md` and the
conversation record). Key operational consequences: Experiment 12 reused
Phase 4's cached weighted/unweighted predictions with zero retraining;
calibration (Experiment 13) was fit strictly on the internal training
split only, validation used strictly for scoring; the 0.003 ΔPR-AUC
figure was treated as a decision aid only, backed by an actual paired
bootstrap significance test rather than asserted as sufficient on its
own; nothing under `results/phase_4/`, `figures/phase_4/`,
`reports/phase_4/`, `logs/PHASE_4*`, or `data/interim/phase4_models/` was
written to at any point; no final refit or new held-out test predictions
were produced.

## 3. Experiment 11 — Hyperparameter search

Built `src/models/hyperparameter_search.py`. Generated 16 deterministic
candidates (candidate 0 = exact Phase 4 baseline; candidates 1-15 sampled
from a fixed discrete grid via `numpy.random.RandomState(42)`). Ran in 3
batches (`0-4`, `5-10`, `11-15`) to respect the environment's per-command
wall-clock budget. candidate_0 exactly reproduced the Phase 4 checkpoint
(ROC-AUC 0.780800, PR-AUC 0.277417), confirming the harness introduces no
discrepancy. Best point-estimate candidate: candidate_15 (PR-AUC
0.280542, Δ+0.003125). Ran a paired stratified bootstrap test (2000
resamples, `RandomState(42)`) comparing candidate_15 vs. candidate_0 on
the same validation rows: PR-AUC 95% CI [-0.0001, +0.0063] (barely
excludes zero, P(delta≤0)=2.7%), ROC-AUC 95% CI spans zero
(P(delta≤0)=19.1%, not significant). Decision: candidate_15 NOT promoted
as a confirmed improvement; Phase 4 baseline retained as reference;
candidate_15 carried forward for Experiments 13-14 as a documented
alternative. Wrote `results/phase_5/hyperparameter_search_results.csv`,
`best_hyperparameters.json`, `candidate15_vs_baseline_bootstrap_test.json`,
`figures/phase_5/hyperparameter_search_pr_auc.png`,
`reports/phase_5/HYPERPARAMETER_SEARCH.md`.

## 4. Experiment 12 — Weighted vs. unweighted (fair comparison)

Built `src/models/weighted_vs_unweighted.py`. Reused
`xgboost_baseline` (weighted) and `xgboost_imbalance_unweighted`
predictions cached from Phase 4 — no retraining performed. Verified both
sets of cached predictions cover the identical, identically-ordered
validation rows before comparing. Ran the full 19-threshold sweep for
both. Finding: once each variant is scored at its own best-F1 threshold
(weighted: 0.65, F1=0.3306; unweighted: 0.20, F1=0.3331), the unweighted
variant's F1 is marginally higher — `scale_pos_weight` does not provide a
genuine ranking benefit; it mainly relocates the probability distribution
relative to a fixed threshold. This resolves the open question flagged in
Phase 4's own Experiment 9. Precision/recall tradeoff shape still differs
meaningfully at each variant's best threshold (weighted: higher recall,
lower precision). Wrote `results/phase_5/weighted_vs_unweighted_comparison.csv`,
`weighted_vs_unweighted_summary.json`,
`figures/phase_5/weighted_vs_unweighted_threshold_sweep.png`,
`reports/phase_5/WEIGHTED_VS_UNWEIGHTED.md`.

## 5. Dependency issue and fix (between Experiments 12 and 13)

Encountered and fixed the xgboost 2.0.3 / scikit-learn 1.7.2
`CalibratedClassifierCV` incompatibility described in full in
`logs/PHASE_5_ERRORS.md` (#1). Upgraded to xgboost 2.1.4, verified the
upgrade changes no previously-computed prediction (exact match on
re-predicted Phase 4 cached pipeline output) and that all 28 combined
Phase 4 + Phase 5 tests still pass. `logs/PROJECT_STATE.json`'s recorded
xgboost version updated from 2.0.3 to 2.1.4 with this note attached.

## 6. Experiment 13 — Calibration

Built `src/models/calibration_phase5.py` implementing the leakage-safe
protocol documented in the module's own docstring and reproduced in
`reports/phase_5/CALIBRATION_ANALYSIS.md`: `CalibratedClassifierCV(...,
cv=5)` fit only on the 246,008-row internal training split (5-fold CV
entirely within that split); the 61,503-row validation split used
strictly once, for scoring, never for fitting. Ran for
{candidate_0, candidate_15} x {sigmoid, isotonic} = 4 configurations. An
uncalibrated single-fit reference model (same hyperparameters, same
training rows, no CV-ensembling) was trained alongside each to isolate
calibration's effect from `CalibratedClassifierCV`'s internal
fold-averaging effect. Result: both methods produced large, genuine Brier
score improvements (~0.17 → ~0.066, below the base-rate-only floor of
~0.074) for both candidates; isotonic marginally better than sigmoid on
Brier for both. Small ROC-AUC/PR-AUC increases were observed
post-calibration but flagged explicitly as not cleanly attributable to
calibration alone (confounded with the CV-ensembling effect) — documented
as an open caveat, not claimed as a clean calibration benefit. Wrote
`results/phase_5/calibration_results.csv`,
`figures/phase_5/calibration_curves_phase5.png`,
`reports/phase_5/CALIBRATION_ANALYSIS.md`.

## 7. Experiment 14 — Operating-point analysis

Built `src/models/operating_point_analysis.py`. Reused cached predictions
only (no retraining) for 4 candidates: `xgboost_baseline` (Phase 4
reference/weighted), `xgboost_imbalance_unweighted`, `candidate_15`
(uncalibrated), `calibrated_0_isotonic`. Ran the full 19-threshold sweep
for each. Key finding: threshold 0.65 (the Phase 4 reference) is
catastrophic for the unweighted and calibrated variants (recall collapses
to 0.0115 and 0.0054 respectively) because it was tuned to the weighted
model's probability scale — 0.65 is not transferable across models with
different probability-scaling properties without re-derivation. Wrote
`results/phase_5/operating_point_analysis.csv`,
`figures/phase_5/operating_point_analysis.png`,
`reports/phase_5/OPERATING_POINT_ANALYSIS.md`.

## 8. Testing and verification

Wrote `tests/test_phase5_models.py` (13 tests) covering: hyperparameter
candidate-generation determinism, candidate_0's exact reproduction of the
Phase 4 baseline, Experiment 12's reliance on cached (not retrained)
predictions, Experiment 13's leakage-safety (exact row counts used for
fitting vs. scoring), a regression check that Experiment 14's sweep
reproduces Phase 4's own published threshold=0.65 numbers exactly, output
schema checks for all 3 experiment result files, and — directly
implementing the "do not modify Phase 4 artifacts" constraint — an MD5
checksum comparison of `results/phase_4/model_comparison.csv` and
`results/phase_4/final_test_predictions.csv` against their pre-Phase-5
recorded checksums, plus a static source-code check that no Phase 5
module constructs a `phase_4`-namespaced write path. Ran the combined
suite (`tests/test_phase4_models.py` + `tests/test_phase5_models.py`):
**28/28 passed, 0 failed, 0 skipped.**

## 9. Reports and closeout

Wrote `reports/phase_5/{HYPERPARAMETER_SEARCH,WEIGHTED_VS_UNWEIGHTED,
CALIBRATION_ANALYSIS,OPERATING_POINT_ANALYSIS,PHASE_5_REPORT,
PHASE_5_VALIDATION}.md`, `logs/PHASE_5_{ERRORS,COMMANDS,EXECUTION_LOG}`,
`logs/PHASE_5_CHECKPOINT.json`, and updated `logs/PROJECT_STATE.json`
with a `phase_5` section following the same structure as `phase_4`. No
new final refit or held-out test predictions were produced — per
explicit instruction, Phase 5 findings are evidence for review, not an
automatic promotion of any new model or threshold.
