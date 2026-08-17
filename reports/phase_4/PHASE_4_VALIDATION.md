# Phase 4 — Validation Checklist

Every item below reflects an actually-executed check, not an assumption.
Source file/command noted for each.

- [x] Project identity confirmed as FinRisk — inspected `README.md`,
      `logs/PROJECT_STATE.json`, `reports/phase_1-3/`, confirmed Home Credit
      Default Risk dataset, `applicant_features` table, TARGET semantics; no
      FinGuide references found anywhere in the repository.
- [x] Exactly 122 eligible model features in baseline — asserted in
      `src/models/data_utils.get_baseline_feature_lists` (raises if not),
      confirmed by `tests/test_phase4_models.py::test_baseline_feature_counts`.
- [x] Exactly 3 excluded columns — same assertion, confirmed
      `{sk_id_curr, target, is_train}` exactly.
- [x] `sk_id_curr` excluded — asserted programmatically and by
      `test_excluded_columns_never_in_feature_set`.
- [x] `target` excluded from features — same.
- [x] `is_train` excluded from features — same.
- [x] Target distribution verified — internal train 8.0729% positive,
      internal val 8.0728% positive (`data/interim/phase4_splits.json`),
      both within 0.001pp of Phase 3's measured 8.07%.
- [x] Stratified train/validation split — `sklearn.model_selection.train_test_split(...,
      stratify=y, random_state=42)`, `src/models/data_utils.make_splits`.
- [x] Held-out test set untouched — not loaded by any script until
      `src/models/final_model.py`, after all decisions were finalized;
      verified disjoint from train/val via
      `test_saved_splits_no_leakage`.
- [x] Preprocessing fitted only on training split — every `Pipeline.fit()`
      call in `src/models/train_models.py`, `ablation_*.py` uses
      `X_train`/`y_train` from the internal training split only (except
      the single final refit, which by design uses all 307,511 labeled
      rows after selection was finalized); verified by
      `test_logreg_preprocessor_imputes_using_train_statistics_only`,
      `test_winsorizer_fits_only_on_provided_data`.
- [x] Logistic Regression trained — `logistic_regression_baseline`,
      `results/phase_4/model_comparison.csv`.
- [x] Decision Tree trained — `decision_tree_baseline`, same file.
- [x] Random Forest trained — `random_forest_baseline`, same file.
- [x] XGBoost trained or failure documented — trained successfully after
      installing `xgboost==2.0.3` (missing from the environment initially)
      and fixing a real dtype-coercion bug (pandas nullable Int64 -> NaN
      incompatible with XGBoost/numpy) — see `logs/PHASE_4_ERRORS.md`.
      `xgboost_baseline`, same file. Not fabricated.
- [x] PR-AUC calculated — for all 13 trained configurations,
      `results/phase_4/model_comparison.csv` `pr_auc` column.
- [x] ROC-AUC calculated — same file, `roc_auc` column.
- [x] Precision calculated — same file.
- [x] Recall calculated — same file.
- [x] F1 calculated — same file.
- [x] Confusion matrices generated —
      `figures/phase_4/confusion_matrices_threshold_0.5.png` (all 4
      baseline models); TP/TN/FP/FN also in every `model_comparison.csv`
      and `threshold_metrics.csv` row.
- [x] Threshold analysis completed — 19-threshold sweep (0.05-0.95),
      `results/phase_4/threshold_metrics.csv` (76 rows), 4 models.
- [x] PR curves generated — `figures/phase_4/pr_curves.png`.
- [x] ROC curves generated — `figures/phase_4/roc_curves.png`.
- [x] Feature importance generated — `results/phase_4/feature_importance.csv`
      (636 rows, 5 importance measures across 4 models).
- [x] Class imbalance experiment completed — Experiment 9,
      `reports/phase_4/ABLATION_ANALYSIS.md`, 2 Logistic Regression + 2
      XGBoost configurations compared.
- [x] Redundancy/feature ablation completed where feasible — Experiment 7,
      all 4 models retrained on a documented, reproducible 117-feature
      reduced set.
- [x] Outlier-treatment ablation completed where feasible — Experiment 8,
      2 Logistic Regression variants (`amt_income_total` raw vs. capped).
- [x] Error analysis completed — `reports/phase_4/ERROR_ANALYSIS.md`, best
      validation model (XGBoost baseline) at the selected threshold.
- [x] Calibration evaluated or explicitly documented as skipped —
      evaluated (Brier score + calibration curves) for the 3 strongest
      baseline configurations; recalibration itself explicitly not
      performed, documented as out of scope.
- [x] Final model selected — XGBoost, full 122 features, `scale_pos_weight`
      (computed), standard preprocessing —
      `results/phase_4/final_model_selection.json`,
      `reports/phase_4/PHASE_4_REPORT.md` §16.
- [x] Final threshold selected — 0.65, max-F1 criterion, same files, §17.
- [x] Final model retrained on all training rows — 307,511 rows,
      `src/models/final_model.py`, verified row count via assertion.
- [x] Final test predictions generated only after model selection —
      `final_model.py` was written and run after `MODEL_COMPARISON.md`,
      `THRESHOLD_ANALYSIS.md`, `ABLATION_ANALYSIS.md` were already
      complete; the selection record
      (`results/phase_4/final_model_selection.json`) documents the
      decision that was locked in before this step ran.
- [x] No test metrics fabricated — verified programmatically that all
      48,744 held-out rows have null `target` before generating
      predictions (`assert df_test["target"].isna().all()` in
      `final_model.py`); no accuracy/precision/recall/F1/ROC-AUC/PR-AUC
      appears anywhere for the test set in any Phase 4 report; enforced by
      `test_final_predictions_no_target_column`.
- [x] Machine-readable results generated — `results/phase_4/`:
      `model_comparison.csv`, `experiment_registry.csv`,
      `threshold_metrics.csv`, `feature_importance.csv`,
      `calibration_results.json`, `error_analysis_*.csv` (4 files),
      `error_analysis_summary.json`, `final_model_selection.json`,
      `final_test_predictions.csv`.
- [x] Reproducibility information recorded — random seed (42) recorded in
      every row of `model_comparison.csv`/`experiment_registry.csv`; exact
      train/val/test `sk_id_curr` membership in `phase4_splits.json`;
      model parameters documented in `src/models/train_models.py` and
      `final_model.py` docstrings/code, not just prose.
- [x] Tests executed — `tests/test_phase4_models.py`, 15 tests, **15
      passed, 0 failed** (2 of the 15 include a `pytest.skip` guard for
      artifacts that exist by the time the full suite runs — both
      exercised, neither skipped in the final run; see
      `logs/PHASE_4_EXECUTION_LOG.md` for the exact test-run output).
- [x] Execution logs created — `logs/PHASE_4_EXECUTION_LOG.md`,
      `PHASE_4_COMMANDS.txt`, `PHASE_4_ERRORS.md`.
- [x] Checkpoint created — `logs/PHASE_4_CHECKPOINT.json`.

## Notes on honesty of this checklist

Two items warrant explicit qualification rather than a bare checkmark:

- **Random Forest baseline predicts 0 positives at threshold 0.5.** This
  is documented as a genuine finding (`MODEL_COMPARISON.md`,
  `THRESHOLD_ANALYSIS.md`), not hidden or smoothed over — it is exactly
  the kind of result the threshold-analysis experiment exists to surface.
- **Calibration was evaluated but not "passed" in any pass/fail sense** —
  Brier scores were measured and reported with an explicit caveat that the
  lowest score (Random Forest) likely reflects probability compression
  rather than genuine calibration quality, and no recalibration step was
  performed. This is consistent with the project rule "if calibration is
  skipped, document why" — recalibration specifically was skipped, and
  that is documented, while the measurement itself was not skipped.
