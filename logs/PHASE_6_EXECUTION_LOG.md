# Phase 6 Execution Log

## 1. Authorization and identity verification

Phase 6 was explicitly authorized following a Phase 5 methodological
audit that found no ERROR-level issues. Before any modification: searched
the entire repository case-insensitively for "finguide" — all hits were
self-referential statements confirming its absence (e.g., "0 FinGuide
references found" in existing Phase 4 documentation), not actual
contamination. Confirmed project identity as FinRisk via
`config/config.yaml`, `data/interim/phase4_splits.json`, and
`results/phase_4/final_model_selection.json`.

## 2. Step 1 — Locked model audit

Read `results/phase_4/final_model_selection.json`, `src/models/final_model.py`,
`src/models/train_models.py`, and `data/interim/phase4_splits.json`
directly. Programmatically re-derived the 122-feature list via
`data_utils.get_baseline_feature_lists()` and confirmed it excludes
exactly `{sk_id_curr, target, is_train}`. Confirmed hyperparameters
(`n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, gamma=0.0`),
`scale_pos_weight` (computed, not hard-coded), seed 42, threshold 0.65,
and split membership (246,008 / 61,503 / 48,744 rows) all match the
existing Phase 4/5 record exactly. No discrepancy found; nothing altered.

## 3. Step 2 — Model lock

Wrote `results/phase_6/MODEL_LOCK.json`, freezing the model architecture,
hyperparameters, feature set, preprocessing, imbalance strategy, and
threshold before any test-set prediction code ran.

## 4. Step 3 — Held-out test set verification (critical finding)

Re-verified 48,744 held-out rows, zero overlap with train/validation.
**Checked whether `target` is populated for these rows: 0 of 48,744 rows
have a non-null target.** This matches a pre-existing hard assertion in
Phase 4's `final_model.py`. Documented in
`results/phase_6/test_label_availability.json`. Per the Phase 6
specification's own stop condition for this exact scenario, this was
reported rather than worked around, and shaped every subsequent step that
depends on ground-truth labels.

## 5. Step 4 — Test predictions and reproducibility

Loaded Phase 4's cached, all-data-refit pipeline
(`final_model_refit_all_train_pipeline.joblib`) and re-ran `predict_proba`
on the 48,744 held-out test rows under the current environment's xgboost
2.1.4 (originally fit under 2.0.3). Also performed a completely fresh
refit using the identical code path, data, and seed. Both matched Phase
4's published `final_test_predictions.csv` to within 2.98×10⁻⁸ (floating-
point noise). Wrote `results/phase_6/phase6_test_predictions.csv` (48,744
rows, threshold 0.65, zero NaN/Inf) and `reproducibility_check.json`.
**No test-set metric was computed** — none is possible without labels.

## 6. Step 5 — Validation-vs-test comparison

Determined this comparison cannot be honestly performed (no test labels).
Documented this explicitly in `reports/phase_6/TEST_EVALUATION.md` rather
than substituting validation numbers under a misleading "test"
label.

## 7. Step 6 — Probability interpretation

Synthesized (did not re-fit) Phase 5's already-audited calibration
evidence into an explicit ranking-vs-probability recommendation.
Concluded the raw model output should be treated as a risk-ranking score;
documented the Phase 5 isotonic-calibrated variant as an available,
evidenced, but not-adopted option for literal probability use cases.
Wrote `reports/phase_6/PROBABILITY_INTERPRETATION.md`.

## 8. Step 7 — Global feature interpretation (SHAP)

Installed `shap` (not previously in the environment). Loaded the locked
`xgboost_baseline` pipeline, computed exact `TreeExplainer` SHAP values on
a deterministic, class-stratified 5,000-row sample of the internal
validation set (seed 42). Verified additivity: `base_value + sum(shap
values)` reconstructs the model's raw margin output to within 4.5×10⁻⁶,
and `sigmoid()` of that reconstructs `predict_proba` to within 3.8×10⁻⁷
— confirming the SHAP decomposition is exact, not approximated. Computed
mean |SHAP| global importance (top: `ext_source_mean`, confirming Phase
3/4's finding a third time via an independent method) and a
feature-value-vs-SHAP-value Pearson correlation as a direction indicator,
explicitly caveated as not meaningful for ordinal-encoded categorical
features. Wrote `results/phase_6/shap_global_importance.csv`,
`figures/phase_6/shap_global_importance_top20.png`,
`reports/phase_6/GLOBAL_FEATURE_INTERPRETATION.md`.

## 9. Step 8 — Local explanations

Selected one applicant per confusion-matrix category (TP, FP, FN, TN)
deterministically (lowest `sk_id_curr` within each category) from the
same labeled SHAP sample used in Step 7 — the held-out test set could not
be used here either, for the same reason as Step 5. Extracted top
risk-increasing and risk-decreasing SHAP contributors per applicant.
Wrote `results/phase_6/local_explanations.json`,
`reports/phase_6/LOCAL_EXPLANATIONS.md`, framed explicitly as model
explanations, not causal or financial-advice statements.

## 10. Steps 9-10 — Error analysis and subgroup analysis

Reproduced Phase 4's exact confusion counts (TP=2,297, TN=49,904,
FP=6,634, FN=2,668) on the full 61,503-row validation set, confirming
consistency with the locked model, then computed group means for
SHAP-important features by TP/FP/FN/TN category as a targeted addition
(not a full duplication of Phase 4's already-published error analysis).
Performed a new subgroup analysis (gender, age band, education, income
band) at threshold 0.65 — not previously done in any phase. Flagged the
"Academic degree" education subgroup (n=33, 0 positives) as statistically
unreliable rather than silently including it. Wrote
`results/phase_6/subgroup_analysis_validation.csv`,
`reports/phase_6/ERROR_ANALYSIS_AND_SUBGROUPS.md`.

## 11. Steps 11-12 — Artifacts and final model manifest

Confirmed all new files under `results/phase_6/`, `figures/phase_6/`,
`reports/phase_6/`, `logs/`. Wrote `results/phase_6/final_model_manifest.json`
and `final_model_feature_list.json`, capturing model type, feature
count/names, excluded columns, hyperparameters, `scale_pos_weight`,
seed, preprocessing, threshold, row counts, calibration status, software
versions, and artifact paths.

## 12. Step 13 — Tests

Wrote `tests/test_phase6_models.py` (19 tests): model-lock/feature-count/
excluded-column checks, held-out test set size/disjointness, the critical
label-unavailability assertion, test-prediction row count/ID membership/
NaN-Inf/threshold checks, a Phase 6-vs-Phase 4 prediction agreement check,
reproducibility-check validation, Phase 4 and Phase 5 checksum
immutability checks, a static source-code check against Phase 6 code
writing to Phase 4/5 paths, and SHAP/local-explanation well-formedness
checks. Ran the full suite: `pytest tests/ -q` → **47 passed** (15 Phase
4 + 13 Phase 5 + 19 Phase 6), 0 failed, 0 skipped.

## 13. Step 14 — Integrity check

Re-verified MD5 checksums of `results/phase_4/model_comparison.csv`,
`results/phase_4/final_test_predictions.csv`,
`results/phase_5/hyperparameter_search_results.csv`,
`results/phase_5/weighted_vs_unweighted_summary.json`, and
`results/phase_5/calibration_results.csv` — all unchanged. Confirmed no
FinGuide references, no test-set tuning (no test label ever loaded by any
fitting/tuning code), no threshold optimization on test data (0.65 was
applied, never derived, from test data), no fabricated metrics (every
number traces to a machine-readable artifact), and no causal language in
any interpretability report (verified by direct text review).

## 14. Closeout

Wrote `reports/phase_6/PHASE_6_REPORT.md` (master synthesis, 17 required
sections), `logs/PHASE_6_CHECKPOINT.json`, and updated
`logs/PROJECT_STATE.json`. No API, UI, deployment, dashboard, chatbot, or
Phase 7 work was started, per explicit instruction.
