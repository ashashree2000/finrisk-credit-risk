# Phase 4 Execution Log

## Environment

Same sandbox as Phase 1-3: Ubuntu 22.04.5 (aarch64), Python 3.10.12,
4 CPUs, ~3.8GB RAM (the user's actual development machine is described as
an Apple M2 with 8GB RAM in the Phase 4 brief; this sandbox is smaller, so
"modest configuration" constraints were applied conservatively). DuckDB
1.5.5 as the working database (unchanged, `applicant_features` table
untouched since the Phase 3 column-casing fix). Added this phase:
`xgboost==2.0.3` and `pytest` (both listed in `requirements.txt` but never
previously installed in this sandbox — see `logs/PHASE_4_ERRORS.md` #1).

## What happened, in order

1. Verified project identity: inspected `README.md`, `logs/PROJECT_STATE.json`
   (`current_phase: 3, status: completed`), grepped for `applicant_features`
   and "Home Credit" across the repo, confirmed no FinGuide references
   anywhere. Confirmed FinRisk identity before writing any code.
2. Re-read `reports/phase_3/{PHASE_3_REPORT,PREPROCESSING_PLAN,
   FEATURE_SELECTION_DECISIONS,TARGET_ANALYSIS,MISSINGNESS_ANALYSIS,
   CORRELATION_ANALYSIS,OUTLIER_ANALYSIS}.md` and inspected `src/`,
   `database/`, `requirements.txt`, `data/interim/`. Found existing empty
   `src/models/`, `src/preprocessing/`, `src/evaluation/` package
   directories from Phase 1 scaffolding — built Phase 4 code inside
   `src/models/` (did not create a duplicate structure).
3. Installed `xgboost==2.0.3` (missing) and confirmed import.
4. Built `src/models/data_utils.py`: loads `applicant_features`, derives
   the 122-feature baseline from Phase 3's
   `data/interim/feature_selection_decisions.csv` (asserted, not
   hard-coded, to resolve to exactly 122/114/8/3), and produces the
   stratified internal train/validation split.
5. Ran `python -m src.models.data_utils`: confirmed actual counts —
   246,008 internal train rows, 61,503 internal validation rows, 307,511
   modeling-population rows, 48,744 held-out test rows, positive rates
   8.0729%/8.0728%/8.0729% respectively (all computed, not assumed). Saved
   to `data/interim/phase4_splits.json` (including exact `sk_id_curr`
   membership) so every subsequent script (each run as an independent
   process in this environment) uses an identical split.
6. Built `src/models/preprocessing.py` (4 model-family-specific
   ColumnTransformer builders + a train-fitted `Winsorizer`),
   `src/models/evaluate.py` (metric helpers), `src/models/results_io.py`
   (shared artifact I/O), `src/models/train_models.py` (pipeline assembly
   + single-model training entry point).
7. Trained Logistic Regression: 41.4s, ROC-AUC 0.6395, PR-AUC 0.1252.
8. Trained Decision Tree: 20.9s, ROC-AUC 0.7197, PR-AUC 0.1985.
9. Trained Random Forest: 56.7s, ROC-AUC 0.7604, PR-AUC 0.2519 (0
   positive predictions at threshold 0.5 -- investigated and confirmed
   genuine, not a bug; see `logs/PHASE_4_ERRORS.md`).
10. Trained XGBoost: first attempt failed with a `ValueError` on pandas
    nullable-Int64 dtype incompatible with `ColumnTransformer`'s numpy
    output requirement. Diagnosed root cause (DuckDB's `.df()` yields
    `Int64`/`pandas.NA` for some integer columns with nulls), fixed
    `build_xgboost_preprocessor` to coerce to `float64` (dtype coercion
    only, NaN pattern preserved) via a `FunctionTransformer`. Re-ran:
    8.9s, ROC-AUC 0.7845/PR-AUC 0.2827 with the default (unweighted)
    imbalance handling; re-ran again with the spec-mandated
    `scale_pos_weight` strategy (`xgboost_baseline`, the config used
    throughout the rest of Phase 4): 8.88s, ROC-AUC 0.7808, PR-AUC 0.2774.
11. Wrote `src/models/run_baselines.py` documenting the correct per-model
    default imbalance strategy for reproducibility.
12. Built and ran `src/models/threshold_analysis.py`: 19-threshold sweep
    (0.05-0.95) for all 4 baseline models, 76 rows written to
    `results/phase_4/threshold_metrics.csv`, 4-panel sensitivity plot.
13. Built and ran `src/models/curves_and_confusion.py`: PR curves, ROC
    curves, confusion matrices at threshold 0.5 for all 4 models.
14. Built and ran `src/models/feature_importance.py`: Logistic Regression
    (standardized \|coefficient\|), Decision Tree and Random Forest
    (impurity), Random Forest (permutation, PR-AUC scoring, 10,000-row
    sample, 5 repeats), XGBoost (gain) -- 636 rows written to
    `results/phase_4/feature_importance.csv`. Confirmed `ext_source_mean`
    ranks #1 for 4 of 5 measures, matching Phase 3's strongest univariate
    finding.
15. Built and ran `src/models/ablation_redundancy.py` (Experiment 7):
    documented a specific, reproducible drop rule for the count-family
    cluster (5 features: `bureau_closed_count`,
    `bureau_consumer_credit_count`, `prev_cash_loan_count`,
    `prev_consumer_loan_count`, `pos_record_count`), retrained all 4
    models on the resulting 117-feature set. Result: all deltas < 0.002
    on ROC-AUC/PR-AUC -- no harm, no meaningful benefit.
16. Built and ran `src/models/ablation_outlier.py` (Experiment 8): 2
    Logistic Regression variants isolating `amt_income_total`'s treatment
    (raw vs. train-fitted winsorize+log1p). Result: negligible difference
    (< 0.001 on both ROC-AUC and PR-AUC).
17. Built and ran `src/models/ablation_class_imbalance.py` (Experiment 9):
    Logistic Regression `class_weight` None vs. balanced (large,
    unambiguous improvement from weighting); XGBoost `scale_pos_weight`
    1 vs. 11.3871-computed (ranking metrics barely move, but recall goes
    from 0.049 to 0.666 at threshold 0.5 -- the key illustration that
    weighting and thresholding solve different problems).
18. Built and ran `src/models/calibration_analysis.py` (Experiment 10):
    Brier scores for the 3 strongest baseline configs (Random Forest
    0.0680, XGBoost 0.1726, Logistic Regression 0.2544) plus a 10-bin
    quantile calibration curve figure. Random Forest's low score
    explicitly caveated as likely reflecting probability compression, not
    genuine calibration superiority, given its lower PR-AUC than XGBoost.
19. Selected the final model configuration and threshold (documented in
    `src/models/final_model.py`'s module docstring and
    `reports/phase_4/PHASE_4_REPORT.md` §16-17) using validation-only
    evidence gathered in steps 7-18: XGBoost, full 122 features,
    `scale_pos_weight` (computed), standard preprocessing, threshold 0.65
    (maximum-F1 criterion on the validation sweep).
20. Built and ran `src/models/error_analysis.py`: analyzed the best
    validation model (XGBoost baseline) at the selected threshold (0.65)
    across numeric/categorical/missingness/history-flag group comparisons
    for TP/TN/FP/FN. Found errors concentrate among applicants near the
    model's own decision boundary on its most-weighted features, not
    among high-missingness or rare-category applicants specifically.
21. Ran `src/models/final_model.py`: verified `is_train==0` gives exactly
    48,744 rows with 100% null `target` (assertion, not assumption);
    refit the selected XGBoost configuration on all 307,511 labeled rows
    (8.89s); generated `results/phase_4/final_test_predictions.csv`
    (`sk_id_curr`, `predicted_probability`, `predicted_class` at
    threshold 0.65) for all 48,744 held-out rows. No test-set metric was
    computed (verified: no TARGET available).
22. Wrote `tests/test_phase4_models.py` (15 tests covering feature-set
    definition, split determinism/stratification/no-leakage, preprocessing
    fit-on-train-only behavior including a synthetic NaN-preservation
    check for the XGBoost preprocessor, metric-calculation correctness,
    threshold-sweep monotonicity, and final-prediction output schema).
    Installed `pytest` (missing). Ran: 15 passed, 0 failed, 0 skipped.
23. Wrote `reports/phase_4/{MODEL_COMPARISON,THRESHOLD_ANALYSIS,
    FEATURE_IMPORTANCE,ABLATION_ANALYSIS,ERROR_ANALYSIS,PHASE_4_REPORT,
    PHASE_4_VALIDATION}.md`, cross-referencing the machine-readable
    results directly (every number re-verified against
    `results/phase_4/*.csv`/`.json` at write time, not transcribed from
    memory).
24. Wrote `logs/PHASE_4_ERRORS.md`, `PHASE_4_COMMANDS.txt`, this file,
    `PHASE_4_CHECKPOINT.json`, and updated `logs/PROJECT_STATE.json`.

## Validation performed

`tests/test_phase4_models.py`: 15/15 passed, including automated leakage
checks (train/val/test `sk_id_curr` disjointness against the actual saved
split), a synthetic-data check that the XGBoost preprocessor preserves NaN
rather than imputing it, and a schema check on the actual
`final_test_predictions.csv`. Beyond the test suite: `assert` statements
inside `data_utils.get_baseline_feature_lists` (122/114/8/3 feature
counts) and `final_model.py` (exact 307,511/48,744 row counts, 100% null
TARGET on the held-out set) run on every execution, not just at test time.
Every number quoted in the 7 Phase 4 markdown reports was re-read from the
underlying CSV/JSON at write time.

## Errors

See `logs/PHASE_4_ERRORS.md`. Two real issues (missing XGBoost dependency;
a pandas-nullable-dtype incompatibility in the XGBoost preprocessing
branch), both diagnosed, fixed, and re-verified. One notable *finding*
(Random Forest's threshold-0.5 degeneracy) explicitly distinguished from
an error -- it is a genuine, investigated, and reported model behavior,
not a bug.

## Decisions

- Ranked models primarily by PR-AUC, per project rule, given the 8.07%
  positive rate.
- Selected XGBoost (full 122 features, `scale_pos_weight`, standard
  preprocessing) as the final model -- highest PR-AUC/ROC-AUC among
  properly imbalance-handled configurations, cheapest to train, stable
  under the redundancy ablation.
- Selected threshold 0.65 by the maximum-F1 criterion -- an explicit
  statistical tie-breaker, not a cost-based business decision (no
  monetary costs were assumed, per project rule).
- Kept the full 122-feature set for the final model rather than the
  ablated 117-feature set, since Experiment 7 found no performance
  justification to drop the count-family cluster.
- Documented a specific, reproducible count-family drop rule for
  Experiment 7 rather than leaving the reduction ad hoc, since Phase 3
  explicitly declined to prescribe which features within the cluster to
  remove.
- Did not perform any hyperparameter search beyond the single
  manually-chosen configuration per model, per the "no massive grid
  search" project constraint.
- Did not perform probability recalibration, documented explicitly as
  out of scope for Phase 4 rather than silently omitted.

## Assumptions

- The count-family drop rule in Experiment 7 (keep totals plus one
  behaviorally-distinct sub-count per cluster, drop the rest) is one
  reasonable, defensible choice among several possible reductions Phase 3
  could have supported -- not asserted as the uniquely correct one.
- The maximum-F1 threshold-selection criterion treats false positives and
  false negatives as equally costly, which is an assumption this report
  states explicitly rather than defends, since no business cost data was
  available or invented.

## Files created

`src/models/{data_utils,preprocessing,evaluate,results_io,train_models,
run_baselines,threshold_analysis,curves_and_confusion,feature_importance,
ablation_redundancy,ablation_outlier,ablation_class_imbalance,
calibration_analysis,error_analysis,final_model}.py`;
`data/interim/phase4_splits.json`, `data/interim/phase4_models/*`
(25 files: 13 fitted pipelines + 12 cached validation-prediction arrays,
including the final all-data refit);
`results/phase_4/{model_comparison,experiment_registry,threshold_metrics,
feature_importance,error_analysis_numeric_profile,
error_analysis_categorical_profile,error_analysis_missingness_profile,
error_analysis_history_flags,final_test_predictions}.csv`,
`results/phase_4/{calibration_results,error_analysis_summary,
final_model_selection}.json`;
`figures/phase_4/{pr_curves,roc_curves,confusion_matrices_threshold_0.5,
threshold_sensitivity,calibration_curves}.png`;
`reports/phase_4/{PHASE_4_REPORT,MODEL_COMPARISON,THRESHOLD_ANALYSIS,
FEATURE_IMPORTANCE,ABLATION_ANALYSIS,ERROR_ANALYSIS,PHASE_4_VALIDATION}.md`;
`tests/test_phase4_models.py`; `logs/PHASE_4_ERRORS.md`,
`PHASE_4_COMMANDS.txt`, `PHASE_4_EXECUTION_LOG.md` (this file),
`PHASE_4_CHECKPOINT.json`, updated `logs/PROJECT_STATE.json`.

## Files modified

`src/models/preprocessing.py` (fixed after its first XGBoost run failed --
see `logs/PHASE_4_ERRORS.md` #2). No Phase 1-3 files were modified.
`applicant_features` itself was never modified this phase (verified --
Phase 4 only reads it).

## Next recommended step

External/self review of Phase 4 outputs. Per project rule, do not begin
Phase 5 (or any API/UI/deployment work) until this review has happened.
See `reports/phase_4/PHASE_4_REPORT.md` §"Recommendations for Phase 5" for
the specific starting points identified.
