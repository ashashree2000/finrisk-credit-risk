# Phase 7 Plan — Decision Readiness, Calibration & Risk Reporting

## Pre-execution inspection performed

1. **Project identity**: repository-wide case-insensitive search for
   "finguide" — all hits are self-referential (existing Phase 4/6
   documentation stating "no FinGuide references found"/"not to be
   confused with the unrelated FinGuide project"). Confirmed
   `config/config.yaml` declares `project.name: FinRisk`; `TARGET`,
   `applicant_features`, `sk_id_curr` used throughout. **Confirmed: this
   is PROJECT 1 — FinRisk.** No contradiction found.
2. **`logs/PROJECT_STATE.json`**: `current_phase: 6`, `status: completed`.
   `phase_4_final_model` and `phase_6` sections confirm the locked model
   exactly as this prompt describes (XGBoost, 122 features, hyperparameters,
   computed `scale_pos_weight`, seed 42, threshold 0.65, validation
   ROC-AUC 0.7808 / PR-AUC 0.2774).
3. **Phase 4/5/6 checkpoints and reports**: read `PHASE_4_CHECKPOINT.json`,
   `PHASE_5_CHECKPOINT.json`, `PHASE_6_CHECKPOINT.json` in full. Phase 6's
   `critical_finding` confirms the held-out test set (48,744 rows) has
   zero populated `target` values — matches this prompt's stated
   "CRITICAL TEST-SET FACT" exactly. No contradiction found.
4. **Calibration artifacts**: `results/phase_5/calibration_results.csv`
   contains 4 rows — candidate 0 (locked model's hyperparameters) and
   candidate 15 (an unpromoted alternative), each with sigmoid and
   isotonic methods. Cached validation predictions exist at
   `data/interim/phase5_models/{calibrated_0_sigmoid,calibrated_0_isotonic,
   uncalibrated_0}_val_predictions.npz`. Per this prompt's scope
   ("locked uncalibrated XGBoost" vs. candidate-0 calibrated variants),
   Experiment 15 uses the **candidate 0** rows only (the locked model's
   own hyperparameters) — candidate 15 is out of scope here since it was
   never promoted and reopening it would relitigate a Phase 5 decision.
5. **Locked model manifest**: `results/phase_6/final_model_manifest.json`
   confirms feature list, threshold, `scale_pos_weight`,
   `calibration_status.adopted: false`. This is the authoritative
   reference for "locked" throughout Phase 7.
6. **Existing test structure**: `tests/test_phase4_models.py` (15),
   `tests/test_phase5_models.py` (13), `tests/test_phase6_models.py` (19)
   — 47 tests total, all currently passing. Phase 7 adds
   `tests/test_phase7_models.py` without modifying any existing test.
7. **Git**: `git status` returns "fatal: not a git repository" — there is
   no git repository anywhere on the accessible filesystem path. No
   commit will be produced in Phase 7; this will be reported factually
   in the final summary rather than fabricated.

**No contradiction between the repository and this prompt was found.**
Proceeding to execute Phase 7.

## Reuse-first approach (explicit, per "do not blindly retrain")

- **Experiment 15** reuses `results/phase_5/calibration_results.csv` and
  the cached `.npz` prediction files directly — no retraining, no new
  `CalibratedClassifierCV.fit()` calls.
- **Experiment 17** reuses `results/phase_4/threshold_metrics.csv` (the
  xgboost rows, which already include the exact thresholds 0.30, 0.50,
  0.65, 0.70, 0.80 from the original 19-point 0.05-step sweep) — no
  recomputation of threshold metrics.
- **Experiment 18** reuses `results/phase_6/subgroup_analysis_validation.csv`
  directly, adding confidence intervals and a risk-band cross-tabulation
  (new) on top of it.
- **Experiments 16 and 19** require new computation (risk-band
  construction did not exist before Phase 7; the consolidated
  interpretation framework is new synthesis) — both are computed from
  already-cached validation predictions (`data/interim/phase4_models/xgboost_baseline_val_predictions.npz`
  and the Phase 5 calibrated equivalents), not from any retraining.
- **Experiment 20** is a synthesis document; no new computation.

All Phase 7 empirical work uses the **61,503-row internal validation
set** exclusively. The held-out test set's `sk_id_curr` values are never
loaded by any Phase 7 script for any tuning, calibration, threshold
selection, or subgroup purpose — Phase 7 may reference the *existence* of
the already-generated `results/phase_6/phase6_test_predictions.csv` file
path in documentation only, never its content for any decision.

## Planned files

**results/phase_7/**: `calibration_decision.json`, `risk_bands.csv`,
`threshold_operating_points.csv`, `subgroup_analysis.csv`,
`decision_readiness.json`.

**figures/phase_7/**: `calibration_comparison.png`,
`risk_band_event_rates.png`, `threshold_tradeoffs.png`,
`subgroup_operating_characteristics.png`.

**reports/phase_7/**: `PHASE_7_PLAN.md` (this file), `PHASE_7_REPORT.md`,
`CALIBRATION_DECISION.md`, `RISK_BANDS.md`, `THRESHOLD_ANALYSIS.md`,
`SUBGROUP_REVIEW.md`, `DECISION_READINESS.md`.

**logs/**: `PHASE_7_EXECUTION_LOG.md`, `PHASE_7_ERRORS.md`,
`PHASE_7_CHECKPOINT.json`.

**tests/**: `test_phase7_models.py`.

**Modified**: `logs/PROJECT_STATE.json` only, and only after Phase 7 is
genuinely complete. No Phase 4/5/6 report or result file will be modified
unless an objectively verified factual error is discovered (none has
been, as of this plan).

## Execution order

Experiment 15 (calibration decision) → Experiment 16 (risk bands, may
depend on the calibration decision for which score to band) → Experiment
17 (threshold/operating-point analysis) → Experiment 18 (subgroup
stability review) → Experiment 19 (interpretation framework, synthesizes
15+16+17+18) → Experiment 20 (decision-readiness report, synthesizes
everything) → tests → integrity check → PROJECT_STATE.json update → final
summary. STOP after Experiment 20 — no Phase 8, no API/UI/deployment.
