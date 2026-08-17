# Phase 5 Validation Checklist

| Check | Result | Detail |
|---|---|---|
| Project identity re-confirmed before starting | pass | Read `PROJECT_STATE.json`, `PHASE_4_CHECKPOINT.json`, all 7 Phase 4 reports, and Phase 4 model code before writing any Phase 5 code |
| Phase 5 plan written and approved before execution | pass | `reports/phase_5/PHASE_5_PLAN.md`, approved by user before any experiment ran |
| Execution order (11 → 12 → 13 → 14) followed | pass | Confirmed via `logs/PHASE_5_EXECUTION_LOG.md` |
| Existing split/seed reused unchanged | pass | `data/interim/phase4_splits.json` (246,008/61,503/48,744 rows), `random_state=42`, reused by all 4 experiments without modification |
| No test-set access or tuning | pass | Held-out 48,744-row test set never loaded by any Phase 5 script; verified by code inspection and by the absence of any test-set reference in `src/models/hyperparameter_search.py`, `weighted_vs_unweighted.py`, `calibration_phase5.py`, `operating_point_analysis.py` |
| Leakage-safe preprocessing/calibration | pass | Hyperparameter search reuses Phase 4's leakage-safe `get_preprocessor`; calibration fits `CalibratedClassifierCV` on internal-training rows only (246,008), scores validation (61,503) exactly once, verified by `test_calibration_fit_uses_only_internal_training_row_count` |
| No fabricated metrics | pass | Every reported number traces to a results CSV/JSON produced by an executed script; `brier_improvement` verified to equal the measured delta, not asserted, by `test_calibration_never_reports_improvement_without_measurement` |
| Ranking by PR-AUC (primary), never accuracy | pass | All 4 experiments rank/report PR-AUC and ROC-AUC; accuracy not used as a ranking criterion anywhere in Phase 5 |
| 0.003 ΔPR-AUC used as decision aid only, not a significance test | pass | Candidate 15 crosses 0.003 but was NOT promoted, because a proper paired bootstrap test found the improvement marginal (95% CI barely excludes zero) — see `HYPERPARAMETER_SEARCH.md` |
| Experiment 12 reused cached predictions, no retraining | pass | Verified by `test_weighted_unweighted_comparison_uses_cached_phase4_predictions_only` (asserts identical `y_true`/`sk_id_curr` arrays from Phase 4's own cache) |
| Experiment 13 calibration protocol leakage-safe and documented | pass | Protocol documented in `calibration_phase5.py` docstring and `CALIBRATION_ANALYSIS.md`; row counts verified by test, not just claimed |
| Experiment 13 does not claim improvement without measurement | pass | Brier improvement computed and verified equal to `uncalibrated - calibrated` for every row; ROC-AUC/PR-AUC confound explicitly caveated, not hidden |
| Experiment 14 uses no invented monetary costs | pass | `operating_point_analysis.py` docstring and `OPERATING_POINT_ANALYSIS.md` both state explicitly no costs are assumed |
| Experiment 14 keeps 0.65 as an explicit reference point | pass | Threshold 0.65 plotted and tabulated for every candidate, not silently dropped |
| No Phase 4 artifact modified, overwritten, or regenerated | pass | `test_phase4_result_files_unchanged` — MD5 checksums of `results/phase_4/model_comparison.csv` and `results/phase_4/final_test_predictions.csv` byte-identical to pre-Phase-5 state |
| No Phase 5 code writes under `results/phase_4/`, `figures/phase_4/`, `reports/phase_4/`, `logs/PHASE_4*` | pass | Static source-code check `test_no_phase5_code_imports_write_paths_under_phase4_dirs` |
| All Phase 5 artifacts under `results/phase_5/`, `figures/phase_5/`, `reports/phase_5/`, `logs/PHASE_5*` | pass | Verified by directory listing; `src/models/phase5_utils.py` created specifically to avoid touching `results_io.py`'s Phase-4-only path logic |
| `final_test_predictions.csv` not modified; no new final refit; no new test predictions generated | pass | No script in Phase 5 calls a refit-on-all-labeled-rows routine or writes to any test-prediction file; explicitly confirmed in `PHASE_5_CHECKPOINT.json.final_model_decision` |
| If no meaningful improvement found, no new model forced | pass | Candidate 15 NOT promoted despite crossing the mechanical threshold; Phase 4 XGBoost retained as reference |
| If a potentially better configuration is found, not auto-promoted | pass | Candidate 15 and isotonic-calibrated candidate 0 both documented as evidence for review, explicitly not adopted, per `PHASE_5_REPORT.md` Section 10 |
| Every experiment reproducible (seeds, exact configs recorded) | pass | `random_seed=42` recorded in every results row; exact hyperparameters recorded per candidate; `cv=5`/method recorded per calibration run |
| Failures documented | pass | `logs/PHASE_5_ERRORS.md` documents the xgboost/scikit-learn incompatibility, diagnosis, fix, and verification in full, plus one caught-before-execution code bug |
| Automated tests added and passing | pass | `tests/test_phase5_models.py`, 13/13 passed; combined with Phase 4's 15 tests, 28/28 passed, 0 failed, 0 skipped |
| No API/UI/deployment work started | pass | No such code, endpoint, or interface exists anywhere in the repository after Phase 5 |
| Did not proceed to Phase 6 | pass | This report and the final synthesis conclude Phase 5; no Phase 6 planning or code was written |

## Summary

All Phase 5 checks pass. The phase concludes with the Phase 4 XGBoost
model and threshold 0.65 retained as the project's reference model,
supported by four experiments' worth of new evidence rather than by
default — the evidence base is stronger, even though the model itself
did not change. Two well-documented alternatives (candidate_15,
isotonic-calibrated candidate_0) are available for future review but were
not adopted.
