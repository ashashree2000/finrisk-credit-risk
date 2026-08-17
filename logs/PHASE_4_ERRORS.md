# Phase 4 Errors

Two real issues this phase, both diagnosed and fixed with verification;
no results were fabricated to work around either.

## 1. XGBoost missing from the environment

**Problem**: `import xgboost` failed (`ModuleNotFoundError`) despite being
listed in `requirements.txt` (`xgboost==2.0.3`) — it had never actually
been installed in this sandbox in any prior phase (Phase 1-3 never needed
it).

**Fix**: `pip install xgboost==2.0.3 --break-system-packages`. Installed
cleanly, no dependency conflicts (numpy/scipy already satisfied the
requirement). Verified with `python3 -c "import xgboost; print(xgboost.__version__)"`
-> `2.0.3`.

**Impact**: none beyond the one-time install — no results were fabricated
while this was unresolved; XGBoost training was not attempted until the
import succeeded.

## 2. XGBoost preprocessor crashed on pandas nullable Int64 columns

**Problem**: the first XGBoost training run raised

```
ValueError: The output of the 'num' transformer for column
'days_employed_clean' has dtype Int64 and uses pandas.NA to represent
null values. Storing this output in a numpy array can cause errors...
```

**Evidence**: `applicant_features`, loaded via DuckDB's `.df()`, yields
pandas nullable `Int64` dtype (not plain `float64`) for some integer-typed
columns that contain nulls — a pandas/DuckDB interaction, not a data
defect. The XGBoost preprocessor's numeric branch was originally
`"passthrough"` (deliberately no imputation, so XGBoost's native
missing-value handling would see the real NaN pattern) — but
`ColumnTransformer` refuses to pass a pandas-nullable-dtype block through
to a plain numpy array output, since `pandas.NA` and numpy `NaN` are not
interchangeable at that boundary.

**Fix**: replaced the `"passthrough"` numeric transformer in
`src/models/preprocessing.py::build_xgboost_preprocessor` with a
`FunctionTransformer(_to_float64, ...)` that coerces to plain `float64`
(pandas `NA` -> numpy `NaN`) before the array leaves the `ColumnTransformer`.
This is a **dtype coercion only** — no value is imputed, no missingness
pattern is altered; every cell that was null (`pandas.NA`) before is still
null (`np.nan`) after, confirmed by
`tests/test_phase4_models.py::test_xgboost_preprocessor_preserves_nan_for_native_handling`
(asserts the NaN count is unchanged pre/post transform on a small
synthetic example).

**Impact**: after the fix, `xgboost_baseline` trained successfully in 8.9s
with 0 further errors, and every subsequent XGBoost run (ablations, final
refit) used the same fixed preprocessor with no recurrence.

## Design choices documented here rather than treated as "errors" (no fix needed, working as designed)

- **`random_forest_baseline` predicts 0 positives at threshold 0.5**
  (`results/phase_4/model_comparison.csv`: precision=recall=F1=0.0,
  accuracy=0.9193). This was investigated and confirmed to be a genuine
  property of the `class_weight='balanced_subsample'` configuration
  compressing predicted probabilities below 0.5 for every validation row,
  not a bug in the training or evaluation code — the same model's ROC-AUC
  (0.7604) and PR-AUC (0.2519) show it is learning real signal, just at a
  probability scale that the fixed 0.50 reference threshold does not
  suit. This is exactly the kind of finding Experiment 2 (threshold
  analysis) exists to surface, and is documented as a substantive result
  in `reports/phase_4/MODEL_COMPARISON.md` and `THRESHOLD_ANALYSIS.md`,
  not silently patched around by changing the reference threshold.
- **`pytest` missing from the environment** (like XGBoost, listed in
  `requirements.txt` but never previously installed in this sandbox) —
  installed via `pip install pytest --break-system-packages`, no version
  pinned in the install command (latest, 9.1.1, installed); this is a
  looser pin than `requirements.txt` implies for other packages, noted as
  a minor environment-reproducibility gap rather than a code defect.

## No other errors this phase

Every other script (`data_utils.py`, `train_models.py`,
`threshold_analysis.py`, `curves_and_confusion.py`,
`feature_importance.py`, `ablation_redundancy.py`, `ablation_outlier.py`,
`ablation_class_imbalance.py`, `calibration_analysis.py`,
`error_analysis.py`, `final_model.py`) ran successfully on its first or
second attempt with no unresolved errors, and all 15 tests in
`tests/test_phase4_models.py` passed on first run after `pytest` was
installed.
