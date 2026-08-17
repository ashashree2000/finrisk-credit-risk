# Phase 5 Errors

## Error 1: xgboost 2.0.3 / scikit-learn 1.7.2 incompatibility with CalibratedClassifierCV

**Where encountered**: Experiment 13 (`src/models/calibration_phase5.py`), first
run of `CalibratedClassifierCV(base_pipe, method="sigmoid", cv=5).fit(X_train, y_train)`
where `base_pipe` is a `Pipeline` wrapping the Phase 4/5 XGBoost preprocessor
and an `XGBClassifier`.

**Symptom**:
```
ValueError: Pipeline should either be a classifier to be used with
response_method=['decision_function', 'predict_proba'] or the
response_method should be 'predict'. Got a regressor with
response_method=['decision_function', 'predict_proba'] instead.
```

**Diagnosis**:
1. Checked `sklearn.base.is_classifier(XGBClassifier())` directly — returned
   `False`, despite `XGBClassifier()._estimator_type == 'classifier'` being
   `True`.
2. Inspected `sklearn.base.is_classifier`'s source in the installed
   scikit-learn 1.7.2: it now resolves via
   `get_tags(estimator).estimator_type == "classifier"` (the newer
   tag-based system introduced around sklearn 1.6/1.7), not the older
   `_estimator_type` attribute.
3. Called `get_tags()` directly on a bare, untouched `xgb.XGBClassifier()`
   instance — confirmed `estimator_type=None` and `classifier_tags=None`.
   xgboost 2.0.3's sklearn-compatible wrapper predates scikit-learn's
   `__sklearn_tags__` protocol and does not implement it, so scikit-learn's
   new tag resolution silently falls back to treating it as an
   unclassified (effectively non-classifier) estimator.

**First attempted workaround (did not work)**: wrapped the pipeline in a
custom `ClassifierWrapper(BaseEstimator, ClassifierMixin)` subclass, on the
theory that explicitly inheriting `ClassifierMixin` would supply a correct
tag. Tested against a small synthetic XGBoost example first, independent
of the real pipeline. `get_tags()` on the wrapper still returned
`estimator_type=None` — the tag-resolution walk inspects the wrapped
estimator's own `__sklearn_tags__` (or lack thereof) regardless of outer
wrapping, so this did not fix anything and was discarded before being
applied to real data.

**Actual fix**: upgraded `xgboost` from 2.0.3 to 2.1.4.
`pip install "xgboost==2.1.4" --break-system-packages --dry-run` was used
first to confirm this version has no additional GPU dependency (unlike
the newest release, 3.2.0, which pulls in `nvidia-nccl-cu12` — undesirable
in this CPU-only sandbox). Installed with
`pip install "xgboost==2.1.4" --break-system-packages`, which
uninstalled 2.0.3 automatically. `CalibratedClassifierCV` worked correctly
afterward.

**Regression verification performed before proceeding with any Phase 5
experiment work**:
1. Loaded Phase 4's cached `xgboost_baseline_pipeline.joblib` (originally
   pickled under xgboost 2.0.3) under the newly-installed xgboost 2.1.4
   and re-ran `.predict_proba()` on the identical validation rows used to
   produce `xgboost_baseline_val_predictions.npz`.
   Result: max absolute difference between the re-predicted probabilities
   and the originally-cached probabilities was exactly `0.0`
   (`Identical (exact): True`). Only a harmless `UserWarning` about
   pickle-based model persistence across library versions was raised — no
   numerical difference.
2. Re-ran the full combined test suite
   (`pytest tests/test_phase4_models.py tests/test_phase5_models.py -v`)
   after the upgrade — **all 28 tests passed**, including
   `test_phase5_models.py::test_phase4_result_files_unchanged`, which
   independently confirmed `results/phase_4/model_comparison.csv` and
   `results/phase_4/final_test_predictions.csv` remained byte-identical
   (MD5 checksum match) to their pre-Phase-5 state.

**Conclusion**: the upgrade was necessary to complete Experiment 13 and is
verified safe — it did not change any previously-computed Phase 4 result,
and every Phase 5 result computed with xgboost 2.1.4 that overlaps with a
Phase 4-computed quantity (e.g., candidate_0's reproduction of the Phase 4
baseline metrics) matches exactly. `logs/PROJECT_STATE.json`'s recorded
`xgboost` version is updated from `2.0.3` to `2.1.4` accordingly, with this
note preserved.

## Minor issue caught during self-review (never actually executed, no runtime error)

While drafting `calibration_phase5.py`, an early version of `run_one()`
called `results_io.append_rows(..., key_col="experiment_id_placeholder")`
without ever setting that key on the row dictionary, and contained a dead,
unused `_append_row` helper function left over from an earlier draft.
Caught via self-review of the script before its first execution; fixed by
setting `row["experiment_id"] = experiment_id` explicitly in the row
dict and removing the unused helper. Recorded here for completeness per
the "document all failures and fixes" instruction, though this never
produced a runtime error since it was fixed pre-execution.

## No other errors

No other script failures, dependency issues, or data problems were
encountered during Phase 5. Experiments 11, 12, and 14 all ran
successfully on the first attempt using the already-verified Phase 4
infrastructure (`data_utils`, `preprocessing`, `evaluate`, `results_io`,
`train_models`), reused without modification.
