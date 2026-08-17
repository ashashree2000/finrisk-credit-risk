# Phase 8B Plan — Inference API (Thin Wrapper)

## 1. Identity and scope confirmation

Project confirmed as FinRisk. Repository-wide case-insensitive search for
"finguide" returned no hits outside this confirmation sentence itself. Phase
8A (`src/inference/`) is complete, locked, and untouched as of this plan
(112/112 tests passing, verified below). Phase 8B builds a thin HTTP
interface over Phase 8A only — no new model logic, no retraining, no
threshold/risk-band/score-semantics changes.

## 2. Pre-implementation inspection performed

Read `logs/PROJECT_STATE.json` (`current_phase: "8A"`, `status: "completed"`),
`reports/phase_8/PHASE_8_REPORT.md`, `results/phase_8/inference_output_schema.json`,
`results/phase_8/model_lock_verification.json` (`result: "PASS"`),
`results/phase_8/sanity_check_reproduction.json` (both reproduction checks
within tolerance). Inspected all of `src/inference/{__init__,model_lock,
schema,risk_bands,explain,predict}.py` in full and `tests/test_phase8_inference.py`
in full (41 tests, using a `sample_applicant_dict` fixture built from a real
internal-validation applicant via `data_utils.load_applicant_features` +
`data/interim/phase4_splits.json`'s `internal_val_sk_id_curr` list — reused
for Phase 8B API tests below).

Confirmed via `python -m pytest tests/ -q`: **112 passed, 0 failed, 0
skipped** before any Phase 8B code was written.

Confirmed via `find`/`grep`: no `api/`, `app/`, FastAPI, or Streamlit code
exists anywhere in the repository prior to this phase.

## 3. Framework decision — no ambiguity found

`requirements.txt` already contains a commented placeholder:
```
# --- API (Phase 5+, not used before external review checkpoint) ---
# fastapi==0.111.0
# uvicorn==0.29.0
```
This is a pre-existing, repository-native signal that FastAPI (0.111.0) +
uvicorn (0.29.0) was always the anticipated framework for this checkpoint.
Installed `fastapi==0.111.0`, `uvicorn[standard]==0.29.0`, and `httpx`
(required by FastAPI's `TestClient`) via pip. No architectural ambiguity to
report — proceeding with FastAPI as originally anticipated by the project.

## 4. Module layout

```
src/api/
    __init__.py      -- package docstring, scope statement
    app.py            -- FastAPI app, endpoints, startup model-lock, error handlers
```
Kept to two files because the endpoints are thin pass-throughs; no separate
"routers" package is warranted for three endpoints. Request/response bodies
are validated by Phase 8A's own `schema.py` (via `predict.py`), not
reimplemented as parallel Pydantic models — the applicant record shape is
accepted as `dict[str, Any]` at the FastAPI layer and handed directly to
`predict_applicant`/`predict_batch`, so there is exactly one source of truth
for what a valid applicant record looks like.

## 5. Model loading strategy

The locked model is loaded exactly once, at FastAPI startup (`lifespan`
handler), via `src.inference.model_lock.load_locked_model()` — never
per-request (that would be wasteful and does not change the outcome, since
the model is already fitted and static). If loading/verification raises
`ModelLockError`, the app does **not** crash and does **not** substitute a
different model: `app.state.model_error` is recorded, `app.state.locked_model`
stays `None`, and every endpoint (`/health` included) responds `503` with
`"locked model unavailable"` until the process is restarted with a working
lock. This matches Step 10's "fail safely rather than substitute" requirement
literally, extended to the health endpoint on the reasoning that a health
check reporting `200 OK` while the core dependency is broken would be
misleading.

## 6. Endpoint design

- `GET /health` — returns service status, model name, `model_version`,
  `feature_count`, `threshold`, `score_type`. Never calls `predict_*`.
- `POST /predict?explain={true|false}` — body: one applicant record (dict).
  Delegates to `predict_applicant()`. `explain` defaults to **false**.
- `POST /predict/batch?explain={true|false}` — body: a JSON list of applicant
  records. Delegates to `predict_batch()`. `explain` defaults to **false**.

### `explain` default — documented decision, not a silent one

`src/inference/predict.py`'s own function signatures default `explain=True`
(Phase 8A's default for direct/programmatic use, e.g. scripted analysis).
Phase 8B's instructions ask for `explain` to default to `false` "unless the
existing Phase 8A design specifies otherwise." Read literally, Phase 8A's
function default is `True`; read in the context of an API surface, defaulting
every `/predict` and `/predict/batch` call to computing a `TreeExplainer`
pass (comparatively expensive, especially per-row in a batch) is exactly the
kind of API-appropriate reason the instruction anticipates for choosing
`false`. Decision: **the API's own request parameter defaults to `false`**;
this does not change Phase 8A's library-level default for direct callers —
only the HTTP layer's default request behavior. Documented here rather than
decided silently.

## 7. Error mapping

- `schema.SchemaError` (forbidden field, unknown field, missing feature,
  wrong type, non-finite, negative count, non-dict/malformed batch row) → `422`
  with the exact validation message (no traceback).
- `model_lock.ModelLockError` or model not loaded at startup → `503`,
  `"locked model unavailable"`.
- Any other exception during inference → `500`, a generic message
  (`"internal inference error"`); the real exception is logged server-side
  via the standard `logging` module, never returned to the client.
- FastAPI's own request-body-not-JSON / wrong-top-level-type cases → `422`
  (FastAPI/Pydantic default), which is within the suggested 400/422 mapping.

## 8. What is explicitly not built

Per Steps 9 and 14: no auth, no rate limiting, no encryption-at-rest/in-transit
config, no Docker/K8s/CI-CD, no monitoring/observability stack, no frontend,
no chatbot, no lending-decision workflow, no feature-engineering-from-raw-data
layer. `/predict` and `/predict/batch` never accept a model path, model
version, or threshold from the request body — those fields are not part of
the applicant schema, so any attempt to supply them is rejected outright as
an unrecognized field (`422`), which is the existing Phase 8A mechanism, not
a new one built for this purpose.

## 9. Testing plan

`tests/test_phase8b_api.py`, using FastAPI's `TestClient`, covering the 25
listed cases plus a traceback-leakage check. Reuses the same
`sample_applicant_dict`-style fixture pattern as `test_phase8_inference.py`
(one real internal-validation applicant via `data_utils.load_applicant_features`
+ `internal_val_sk_id_curr`), so API-level tests exercise a real, valid
122-feature record rather than synthetic data.

## 10. Execution order

1. Implement `src/api/app.py`.
2. Manual smoke test via `TestClient` in a scratch script (not a server
   process — see PHASE_8B_REPORT.md Step 17 for why).
3. Write `tests/test_phase8b_api.py`; run it standalone, then the full suite.
4. Immutability re-check (Phase 4–7 + Phase 8A checksums, model artifact
   unchanged).
5. Write `reports/phase_8B/{PHASE_8B_REPORT,PHASE_8B_VALIDATION}.md` and
   `logs/PHASE_8B_{CHECKPOINT.json,EXECUTION_LOG.md,ERRORS.md,COMMANDS.txt}`.
6. Update `logs/PROJECT_STATE.json`.
7. Final report to the user. Stop — no Phase 9.
