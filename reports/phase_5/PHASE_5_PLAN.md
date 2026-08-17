# Phase 5 Plan — Model Optimization, Calibration & Operating-Point Validation

**Status: PLAN ONLY. No experiments have been run yet.** Written per the
explicit instruction to plan and identify files before writing code, then
stop for review.

## 0. Inspection performed before writing this plan

- `logs/PROJECT_STATE.json`: confirmed `current_phase: 4`, `status:
  completed`, `phase_4_final_model` block (XGBoost, full_122,
  scale_pos_weight, threshold 0.65, validation PR-AUC 0.277417, ROC-AUC
  0.780800) matches what the user stated.
- `logs/PHASE_4_CHECKPOINT.json`: full read — confirms 246,008 internal
  train / 61,503 internal validation / 48,744 held-out test rows, seed 42,
  all 4 baseline models' metrics, ablation/class-imbalance/calibration/
  error-analysis results, and that `final_test_predictions.csv` (48,744
  rows) was generated with no test-set metrics computed.
- `reports/phase_4/*.md` (all 7 reports, written earlier this session):
  confirms the documented rationale for the XGBoost selection, the 0.65
  threshold (max-F1 criterion, explicitly not cost-based), the
  class-imbalance finding that `scale_pos_weight` trades ranking quality
  for usable recall, and the Phase 4 recommendation list that Experiments
  11-14 directly follow.
- `src/models/train_models.py`, `preprocessing.py`, `evaluate.py`,
  `results_io.py`, `data_utils.py`: inspected in full. Key facts that
  shape this plan:
  - `data_utils.load_saved_splits()` reads `data/interim/phase4_splits.json`
    — the exact same internal train/val/test `sk_id_curr` membership Phase
    4 used. **Phase 5 will reuse this file unchanged**, per the
    instruction to use the existing split/seed absent a documented reason
    to change it (none exists).
  - `evaluate.threshold_metrics`/`threshold_sweep` already compute
    precision/recall/F1/specificity/FPR/FNR/confusion counts — reusable
    as-is for Experiment 14, no new metric code needed.
  - `results_io.append_rows(csv_path, rows, key_col)` is idempotent on a
    key column and is what every Phase 4 script used to build
    `results/phase_4/model_comparison.csv` /
    `experiment_registry.csv` — **Phase 5 will use the same pattern but
    write to new `results/phase_5/` files**, never appending to or
    touching the Phase 4 CSVs, so Phase 4 artifacts cannot be silently
    modified by construction.
  - `train_models.get_classifier("xgboost", ...)` is the exact function
    that produced the Phase 4 baseline XGBoost
    (`n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
    colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, gamma=0.0`).
    Phase 5's hyperparameter search will **reuse this function** (imported,
    not copy-pasted) so the search space is defined relative to the exact
    baseline configuration, not a re-guessed one.
- `results/phase_4/experiment_registry.csv` (13 rows) and
  `data/interim/phase4_models/` (24 cached fitted-pipeline + validation-
  prediction files): inspected. **Critically, `xgboost_baseline` (weighted,
  the Phase 4 final model's exact config) and `xgboost_imbalance_unweighted`
  (identical hyperparameters, `scale_pos_weight=1`) are both already
  fitted and cached** (`data/interim/phase4_models/xgboost_baseline_val_predictions.npz`,
  `xgboost_imbalance_unweighted_val_predictions.npz`). Experiment 12 can
  therefore be answered **without retraining anything**, by re-analyzing
  these two already-cached validation-prediction arrays with a fuller
  threshold sweep than Phase 4 ran for them individually — this is both
  more reproducible (zero new stochastic fitting) and directly comparable
  to Phase 4's published numbers.
- Recorded baseline checksums of 3 representative Phase 4 artifacts
  (`results/phase_4/model_comparison.csv`,
  `results/phase_4/final_test_predictions.csv`, `logs/PROJECT_STATE.json`
  as of before Phase 5 starts) so a Phase 5 test can assert they are
  byte-identical after Phase 5 runs (except `PROJECT_STATE.json`, which is
  expected to gain a `phase_5` section at the very end, same pattern as
  every prior phase).

## 1. Scope confirmation / one open question before executing

Experiments 11-14 as specified do not ask for a new final refit-on-all-data
step or a new `final_test_predictions.csv`. My plan therefore does **not**
touch the held-out test set or regenerate test predictions at all during
Experiments 11-14 — consistent with "preserve the held-out test set" and
"no test-set tuning." If Phase 5's evidence ends up favoring a different
model/threshold than Phase 4's selection, I will document that finding and
**stop to ask before regenerating `final_test_predictions.csv`**, since
overwriting it is a consequential, one-way action on a file the user
explicitly called out as already correct. This mirrors Phase 4's own rule
that the held-out test set is touched only once, at the very end, after
every decision is locked in.

## 2. Experiment designs

### Experiment 11 — Controlled XGBoost hyperparameter search

- **Search space** (small, fixed, documented — not a grid search):
  `max_depth ∈ {3,4,5,6,7}`, `learning_rate ∈ {0.03,0.05,0.08,0.1,0.15}`,
  `n_estimators ∈ {200,300,400,500}`, `subsample ∈ {0.6,0.8,1.0}`,
  `colsample_bytree ∈ {0.6,0.8,1.0}`, `min_child_weight ∈ {1,5,10}`,
  `reg_lambda ∈ {0.5,1,2,5}`, `gamma ∈ {0,0.1,0.5}`.
- **Method**: a fixed-size random sample of **15 candidate configurations**
  drawn with `numpy.random.RandomState(42)` from that space (not an
  exhaustive grid, which would be 5x5x4x3x3x3x4x3 = 32,400 combinations —
  explicitly out of budget on this hardware), **plus** the exact Phase 4
  baseline configuration included as candidate #0 for direct comparison in
  the same table. 16 total fits.
- **Held fixed**: 122-feature baseline (per instruction), `scale_pos_weight`
  = the same computed value Phase 4 used (11.3872) for every candidate —
  isolates hyperparameter effects from imbalance-strategy effects, which
  Experiment 12 covers separately. Preprocessing identical to Phase 4's
  `build_xgboost_preprocessor` (native NaN handling, ordinal-encoded
  categoricals). Same internal train/val split and seed 42.
- **Ranking**: primarily PR-AUC, ROC-AUC secondary, per instruction.
  Compared explicitly against the stated Phase 4 baseline (ROC-AUC 0.7808,
  PR-AUC 0.2774) — re-verified from the live cached prediction file, not
  retyped from memory.
- **Execution note**: at ~9-15s per XGBoost fit (Phase 4 measurement), 16
  fits is 150-240s — likely over this environment's ~170-180s
  per-command budget. Will run in 2-3 batches (e.g. candidates 1-8, then
  9-16), each batch a separate script invocation, writing incrementally to
  `results/phase_5/hyperparameter_search_results.csv` via the same
  idempotent-append pattern Phase 4 used — so a partial run never loses
  completed work.

### Experiment 12 — Fair weighted vs. unweighted XGBoost comparison

- Reuses the two already-cached, already-fitted Phase 4 validation
  prediction arrays (`xgboost_baseline` = weighted,
  `xgboost_imbalance_unweighted` = unweighted) — **no retraining**.
- For both: full ROC-AUC/PR-AUC (already known from Phase 4, re-verified
  here), full 19-point threshold sweep (reusing
  `evaluate.threshold_sweep`, same thresholds Phase 4 used for
  consistency), maximum-F1 threshold and value for each, and a
  precision/recall tradeoff comparison at matched threshold values (not
  just at 0.50).
- **Explicit question to answer with evidence, not assumption**: does
  `scale_pos_weight` change the model's actual ranking ability
  (ROC-AUC/PR-AUC, threshold-independent) or does it mainly relocate the
  predicted-probability distribution relative to a fixed threshold? Phase
  4's single-threshold (0.50) comparison already hinted at the latter
  (ROC-AUC/PR-AUC nearly identical, recall very different at 0.50) — this
  experiment checks whether that holds at the *best* threshold for each
  variant too, which is the fairer test the user is asking for.

### Experiment 13 — Calibration of the strongest XGBoost candidate(s)

- **Candidates**: the Phase 4 baseline (`xgboost_baseline`) and the
  Experiment-11 winner (if it differs and is a genuine improvement, not
  noise — see §3 below on what counts as genuine).
- **Method**: `sklearn.calibration.CalibratedClassifierCV` wrapping the
  full preprocessing+model `Pipeline` as the base estimator, `cv=5`
  (internal cross-validation performed entirely within the internal
  training split — `X_train`/`y_train` only — so both the base estimator
  and the calibrator are fit without ever touching validation or test
  rows), compared for both `method='sigmoid'` (Platt) and
  `method='isotonic'`.
- **Evaluation**: Brier score and a 10-bin quantile calibration curve
  (same construction as Phase 4's `calibration_analysis.py`, reused) on
  the untouched internal validation set, for uncalibrated vs.
  sigmoid-calibrated vs. isotonic-calibrated versions of each candidate.
  ROC-AUC/PR-AUC also re-checked post-calibration (calibration should not
  change ranking for sigmoid, but isotonic's non-parametric monotonic
  transform can occasionally alter ties — checked, not assumed).
- **Explicit constraints from the instruction, honored directly**: will
  not claim a calibration improvement unless the Brier score is actually
  lower after calibration (both directions reported); will not swap the
  selected predictive model based on Brier score alone (calibration
  candidates are evaluated as *optional post-processing* on top of the
  chosen predictive model, not as a reason to pick a different model).

### Experiment 14 — Operating-point analysis

- Reuses `evaluate.threshold_sweep` (already computes precision, recall,
  F1, specificity, FPR, FNR, TP/TN/FP/FN — no new metric code required)
  across the same 0.05-0.95 threshold range Phase 4 used, for the final
  Phase-5 candidate(s) identified in Experiments 11-13.
- Explicitly keeps **0.65** as the stated reference point from Phase 4,
  and only recommends a different threshold if Experiment 14's evidence
  (on the *actual selected Phase 5 model*, which may differ from the exact
  Phase 4 baseline if Experiment 11 finds a genuine improvement) supports
  it — not as an automatic re-optimization.
- No monetary costs invented, per instruction — same statistical framing
  as Phase 4's `THRESHOLD_ANALYSIS.md`.

## 3. What "genuine improvement" means here (stated up front to avoid post-hoc rationalization)

A Phase 5 configuration will only be described as better than the Phase 4
baseline if its validation PR-AUC improvement exceeds a small, stated
margin (0.003 absolute, roughly the size of the smallest genuine
differences already observed between Phase 4 configurations, e.g. the
full-vs-reduced feature set deltas of ~0.0005-0.002 that were reported as
"noise") — differences smaller than that will be reported as
statistically indistinguishable from the baseline, exactly as Phase 4 did
for its own ablations, rather than selected as "the winner" on a
coin-flip-sized margin.

## 4. Exact files to be created

**Code** (`src/models/`):
- `hyperparameter_search.py` — Experiment 11 (imports `get_classifier`/
  `get_preprocessor` from `train_models.py`, does not redefine them)
- `weighted_vs_unweighted.py` — Experiment 12 (reads cached `.npz` files
  only, no training)
- `calibration_phase5.py` — Experiment 13
- `operating_point_analysis.py` — Experiment 14

**Data / machine-readable results** (`results/phase_5/`, new directory —
never writes into `results/phase_4/`):
- `hyperparameter_search_results.csv` (16 rows: candidate params + metrics)
- `best_hyperparameters.json`
- `weighted_vs_unweighted_comparison.csv` (threshold-sweep rows for both variants)
- `weighted_vs_unweighted_summary.json`
- `calibration_results.csv` (candidate x method x Brier score/ROC-AUC/PR-AUC)
- `operating_point_analysis.csv`
- `experiment_registry.csv` (Phase 5's own registry, same schema pattern as Phase 4's, physically separate file)

**Figures** (`figures/phase_5/`, new directory):
- `hyperparameter_search_pr_auc.png`
- `weighted_vs_unweighted_threshold_sweep.png`
- `calibration_curves_phase5.png`
- `operating_point_analysis.png`

**Reports** (`reports/phase_5/`):
- `PHASE_5_PLAN.md` (this file)
- `HYPERPARAMETER_SEARCH.md`
- `WEIGHTED_VS_UNWEIGHTED.md`
- `CALIBRATION_ANALYSIS.md`
- `OPERATING_POINT_ANALYSIS.md`
- `PHASE_5_REPORT.md` (master synthesis, same role as Phase 4's master report)
- `PHASE_5_VALIDATION.md` (checklist)

**Tests**:
- `tests/test_phase5_models.py` — covers: hyperparameter-search
  reproducibility (same seed -> same 15 sampled candidates), that
  Experiment 12 loads the correct cached `.npz` files and never re-fits
  anything, that `CalibratedClassifierCV` in Experiment 13 is only ever
  `.fit()` on internal-training rows, that the operating-point sweep
  reproduces Phase 4's own 0.65-threshold numbers exactly when re-run on
  `xgboost_baseline`'s cached predictions (a regression check against
  Phase 4), and — directly implementing the "do not silently modify Phase
  4 artifacts" rule — a checksum comparison confirming
  `results/phase_4/model_comparison.csv` and
  `results/phase_4/final_test_predictions.csv` are byte-identical before
  and after the Phase 5 test run.

**Logs** (`logs/`):
- `PHASE_5_COMMANDS.txt`
- `PHASE_5_EXECUTION_LOG.md`
- `PHASE_5_ERRORS.md`
- `PHASE_5_CHECKPOINT.json`

**Modified**:
- `logs/PROJECT_STATE.json` — gains a `phase_5` section and updated
  top-level `current_phase`/`status`/arrays, exactly the same pattern used
  for every prior phase transition. No other existing file is modified.
  `applicant_features`, `data/interim/phase4_splits.json`, every file
  under `results/phase_4/`, `figures/phase_4/`, `reports/phase_4/`, and
  `data/interim/phase4_models/` are read-only inputs to Phase 5, never
  written to.

## 5. Order of execution (once authorized to proceed past this plan)

1. Experiment 12 first (zero retraining, fastest, lowest risk, directly
   answers one of the four questions immediately).
2. Experiment 11 (the only training-heavy step, run in 2-3 time-budgeted
   batches).
3. Experiment 13, calibrating the Phase 4 baseline and (if Experiment 11
   found a genuine improvement) the Experiment 11 winner.
4. Experiment 14 on whichever candidate(s) Experiments 11-13 identify as
   worth an operating-point table.
5. Tests, then the 6 experiment-specific reports + master report +
   validation checklist, then logs/checkpoint/`PROJECT_STATE.json`.

**Stopping here per instruction — awaiting confirmation to proceed with
execution.**
