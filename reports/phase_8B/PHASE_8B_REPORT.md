# Phase 8B Report — Inference API (Thin Wrapper)

## 1. Project identity

FinRisk — Credit Risk Prediction & Financial Behaviour Analytics, Home Credit
Default Risk dataset. Unrelated to any other project ("FinGuide"); confirmed
via repository-wide case-insensitive search before and after implementation.
Phases 1–8A were complete and untouched prior to this phase.

## 2. API architecture

`src/api/app.py` is a FastAPI application (`fastapi==0.111.0`,
`uvicorn==0.29.0`, both already anticipated as commented-out placeholders in
`requirements.txt`) that contains **no model logic of its own**. It loads
the Phase 8A locked model exactly once at startup via
`src.inference.model_lock.load_locked_model()`, stores it on `app.state`,
and every endpoint delegates directly to `src.inference.predict.predict_applicant`
/ `predict_batch`. No threshold, no risk-band boundary, and no score
transformation is defined in this module — those live only in
`src/inference/{model_lock,risk_bands,predict}.py` and are imported, never
duplicated (verified by a static test asserting the API module contains no
`0.30` literal and no independent `joblib.load`/`pickle.load` call).

## 3. Endpoints

- `GET /health` — service/model status only; never runs inference.
- `POST /predict?explain={true|false}` — single applicant, body = one
  applicant record (dict).
- `POST /predict/batch?explain={true|false}` — body = a JSON list of
  applicant records.

## 4. Input schema

Identical to Phase 8A's `ApplicantSchema`, enforced by calling
`predict_applicant`/`predict_batch`, which internally call
`validate_applicant`/`validate_batch`: exactly the 122 locked model feature
keys required, optional `sk_id_curr`, `target`/`is_train` (and case
variants) rejected outright, any other unrecognized field rejected outright
— including any attempt to supply `model_path`, `threshold`, or
`model_version` in the request body, since none of those are part of the
applicant schema. Nothing was reimplemented or relaxed at the API layer.

## 5. Output schema

Unchanged from Phase 8A's documented schema
(`results/phase_8/inference_output_schema.json`): `risk_score`, `score_type`,
`threshold`, `classification`, `predicted_class`, `risk_band`,
`model_version`, `feature_count`, `limitations`, and (when `explain=true`)
`top_risk_increasing_features`/`top_risk_decreasing_features`/
`explanation_metadata` are returned with identical field names and
semantics — no renaming, no wrapping envelope. Verified by a dedicated test
that API output (minus the per-call `timestamp_utc`) is byte-identical to a
direct `predict_applicant()` call for the same input.

## 6. Error handling

| Condition | Status | Body |
|---|---|---|
| Forbidden/unknown/missing/malformed applicant field | 422 | `{"detail": "<specific SchemaError message>"}` |
| Non-dict `/predict` body or malformed request JSON | 422 | FastAPI/Pydantic default validation error |
| Locked model unavailable (startup failure or lost mid-run) | 503 | `{"detail": "locked model unavailable"}` |
| Any other unexpected exception during inference | 500 | `{"detail": "internal inference error"}` |

No response body ever contains a Python traceback, file path, or exception
class name — verified by a test that monkeypatches `predict_applicant` to
raise a `RuntimeError` containing a fake file path and confirms none of that
text reaches the HTTP response, while the real detail is still logged
server-side via the standard `logging` module.

## 7. Model-lock behavior

The model is loaded once at FastAPI startup. If `ModelLockError` is raised
(e.g. the manifest or pipeline artifact is missing, or a hyperparameter/
threshold mismatch is detected), the app does not crash and does not
substitute an alternate model — `app.state.locked_model` stays `None`, and
`/health`, `/predict`, and `/predict/batch` all respond `503` until the
process is restarted with a working lock. This was verified by a test that
forces `app.state.locked_model = None` mid-run and confirms all three
endpoints degrade to `503` rather than silently proceeding.

## 8. Explanation behavior

`explain=true` delegates to `src.inference.explain.explain_applicant` — the
exact Phase 6 SHAP `TreeExplainer` methodology, no second explanation
mechanism was written. The API's own default for the `explain` query
parameter is `false` (a documented Phase 8B decision — see
`reports/phase_8B/PHASE_8B_PLAN.md` section 6 — distinct from Phase 8A's
own function-level default of `True` for direct/programmatic callers).

## 9. Tests

`tests/test_phase8b_api.py` (53 tests) covers all 25 items listed in the
Phase 8B specification plus: no forbidden lending/causal language in
responses, `risk_score` never asserted to be a probability outside the
`limitations` disclaimer, traceback/internal-detail non-leakage, model-lock
degradation to 503 on all three endpoints, and static checks that the API
module defines no competing threshold/risk-band literal and loads no second
model. It also re-verifies Phase 4–7 artifact and Phase 8A source/artifact
immutability via MD5 checksums, plus the locked model `.joblib` artifact's
own checksum. One test-authoring correction was needed during development
(see `logs/PHASE_8B_ERRORS.md`).

Final combined run: `python -m pytest tests/ -q` →
**165 passed, 0 failed, 0 skipped** (112 from Phases 4–8A + 53 new).

## 10. Smoke-test result

A real `uvicorn` server process was started (`python3 -m uvicorn
src.api.app:app --host 127.0.0.1 --port 8124`) and exercised with `curl`:
`GET /health` → 200 with correct model_version/threshold/score_type;
`POST /predict` with a real internal-validation applicant (identifier only,
no label used) → 200 with a valid `risk_score`/`risk_band`; `POST /predict`
with a forbidden `target` field → 422 with the expected message;
`POST /predict/batch` with two applicants → 200 with two results. Full
detail in `results/phase_8B/api_smoke_test_results.json`. Note: this
sandboxed shell isolates each tool call in its own process namespace, so a
background server does not persist across separate shell invocations; the
full sequence above was therefore run within one shell invocation, which is
sufficient to exercise the real HTTP path end-to-end (not merely
`TestClient`).

## 11. Prior-phase integrity

Re-verified via MD5 checksum: all previously-tracked Phase 4/5/6/7 files
unchanged, all Phase 8A `src/inference/*.py` files and
`results/phase_8/inference_output_schema.json` unchanged, and the locked
model artifact itself
(`data/interim/phase4_models/final_model_refit_all_train_pipeline.joblib`)
unchanged. `final_test_predictions.csv` was not touched. No file under
`results/phase_4/`–`results/phase_7/` or `results/phase_8/` was modified by
Phase 8B.

## 12. Files created

`src/api/{__init__,app}.py`; `reports/phase_8B/{PHASE_8B_PLAN,PHASE_8B_REPORT,
PHASE_8B_VALIDATION}.md`; `results/phase_8B/api_smoke_test_results.json`;
`tests/test_phase8b_api.py`; `logs/PHASE_8B_{CHECKPOINT.json,
EXECUTION_LOG.md, ERRORS.md, COMMANDS.txt}`.

## 13. Files modified

`logs/PROJECT_STATE.json` only (Phase 8B entries appended). `requirements.txt`
was NOT modified — `fastapi`/`uvicorn` were installed into the running
environment via pip per the pre-existing commented placeholder, but the
placeholder comment lines were left as-is since editing dependency
manifests was not requested and is outside this phase's stated scope
(documented as a limitation below).

## 14. Limitations

Same score-semantics and threshold/risk-band limitations as Phase 8A apply
unchanged (raw score is a ranking score, not a calibrated probability;
threshold/bands tuned on internal validation only; held-out test labels do
not exist). Additionally, specific to Phase 8B: this API has no
authentication, rate limiting, or transport encryption configured (explicitly
out of scope per Step 9); it is a local/development-grade service, not
production infrastructure; `requirements.txt`'s FastAPI/uvicorn lines remain
commented rather than being formally uncommented/pinned in the repository's
dependency manifest; and the sandboxed environment could not demonstrate a
long-lived background server persisting across multiple tool calls (see
Section 10) — a real deployment target would not have this constraint.

## 15. What remains for a future API/UI phase

Not built in Phase 8B, requiring explicit future authorization: authentication/
authorization, rate limiting, HTTPS/TLS termination, Docker/Kubernetes
packaging, CI/CD, monitoring/observability, a frontend/dashboard/chatbot, and
the still-separate raw-data-to-122-feature engineering pipeline (Phase 8A's
scope boundary, unchanged).
