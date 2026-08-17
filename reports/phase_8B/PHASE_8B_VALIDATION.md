# Phase 8B Validation

Validation evidence supporting the completion criteria in the Phase 8B
specification. Each check below is either backed by an automated test in
`tests/test_phase8b_api.py` or a manually-run, logged command.

## API exists and is a thin wrapper

- `src/api/app.py` imports `load_locked_model`, `predict_applicant`, and
  `predict_batch` from `src.inference.*` and calls them directly; it defines
  no model, threshold, or risk-band logic of its own.
- `test_api_module_does_not_define_its_own_threshold_or_risk_bands` (static
  source check: no `0.30` literal in `src/api/app.py`, imports `load_locked_model`).
- `test_api_module_does_not_load_a_second_model` (static source check: no
  `joblib.load`/`pickle.load` call in `src/api/app.py`).

## /health works

`test_health_returns_200`, `test_health_reports_correct_model_version`,
`test_health_reports_122_features`, `test_health_reports_threshold_0_65`,
`test_health_reports_score_type`, `test_health_does_not_perform_a_prediction`
— all pass. Also confirmed against a real `uvicorn` process
(`results/phase_8B/api_smoke_test_results.json`).

## /predict works

`test_valid_predict_succeeds`, `test_predict_risk_score_in_unit_interval`,
`test_predict_score_type_is_raw_xgboost_risk_score`,
`test_predict_threshold_is_0_65`, `test_predict_risk_band_is_valid` — all
pass. Also confirmed against a real `uvicorn` process.

## /predict/batch works

`test_batch_prediction_succeeds`, `test_batch_order_is_preserved`,
`test_malformed_batch_row_returns_controlled_error` — all pass. Also
confirmed against a real `uvicorn` process.

## Schema validation preserved (not reimplemented or relaxed)

`test_target_field_is_rejected`, `test_TARGET_uppercase_is_rejected`,
`test_is_train_field_is_rejected`, `test_unknown_field_is_rejected`,
`test_missing_feature_is_rejected`, `test_malformed_numeric_value_is_rejected`,
`test_non_dict_predict_body_returns_422`,
`test_empty_batch_returns_controlled_error` — all pass, all routed through
`src.inference.schema.SchemaError`, never a parallel API-layer validator.

## Model lock preserved

`test_model_lock_error_maps_to_503` — forces `app.state.locked_model = None`
mid-run and confirms `/health`, `/predict`, and `/predict/batch` all degrade
to `503` with `"locked model unavailable"`, never substituting a model.

## Threshold / risk bands preserved

`test_predict_threshold_is_0_65`, `test_api_cannot_override_threshold`,
`test_predict_risk_band_is_valid` all pass; risk-band boundaries are imported
from `src.inference.risk_bands`, never redefined.

## Explanations delegated to Phase 8A

`test_explain_true_returns_valid_shap_explanation_fields` confirms the
`explanation_metadata.method` string starts with `"shap.TreeExplainer"` (the
exact Phase 6/8A method string), i.e. no second explanation implementation
exists.

## Error handling controlled

`test_internal_exception_details_not_leaked` (forces a `RuntimeError`
containing a fake file path via monkeypatch; confirms the HTTP response is
exactly `{"detail": "internal inference error"}` with no traceback, class
name, or path substring present).

## API tests pass; full suite passes

`python -m pytest tests/test_phase8b_api.py -v` → 53 passed.
`python -m pytest tests/ -q` → **165 passed, 0 failed, 0 skipped**
(112 prior + 53 new).

## Prior-phase artifacts unchanged

`test_phase4_artifacts_unchanged`, `test_phase5_artifacts_unchanged`,
`test_phase6_artifacts_unchanged`, `test_phase7_artifacts_unchanged`,
`test_phase8a_source_unchanged`, `test_locked_model_artifact_unchanged` —
all pass (MD5 checksum comparison against baselines recorded at the start of
Phase 8B).

## Documentation complete

`reports/phase_8B/{PHASE_8B_PLAN,PHASE_8B_REPORT,PHASE_8B_VALIDATION}.md`,
`logs/PHASE_8B_{CHECKPOINT.json,EXECUTION_LOG.md,ERRORS.md,COMMANDS.txt}`,
and `logs/PROJECT_STATE.json` (updated) all exist.

## Overall result

**All Phase 8B completion criteria are met.** Phase 8B is COMPLETE.
