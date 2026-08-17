# Phase 8B Execution Log

## 1. Pre-implementation inspection

Verified FinRisk identity (repo-wide "finguide" search, no real hits).
Read `logs/PROJECT_STATE.json` (`current_phase: "8A"`, `status: "completed"`),
`reports/phase_8/PHASE_8_REPORT.md`, `results/phase_8/inference_output_schema.json`,
`results/phase_8/model_lock_verification.json` (PASS), and
`results/phase_8/sanity_check_reproduction.json` (both reproduction checks
within tolerance). Read all of `src/inference/{__init__,model_lock,schema,
risk_bands,explain,predict}.py` in full and `tests/test_phase8_inference.py`
in full (41 tests, `sample_applicant_dict` fixture pattern reused). Confirmed
via `python -m pytest tests/ -q` that the pre-Phase-8B baseline was
**112 passed, 0 failed**. Confirmed via `find`/`grep` that no `api/`, `app/`,
FastAPI, or Streamlit code existed anywhere in the repository. Wrote
`reports/phase_8B/PHASE_8B_PLAN.md` before any implementation.

## 2. Framework decision

Found `requirements.txt` already contained a commented FastAPI/uvicorn
placeholder ("API (Phase 5+, not used before external review checkpoint)"),
a pre-existing repository-native signal for the framework choice — no
architectural ambiguity to report. Installed `fastapi==0.111.0`,
`uvicorn[standard]==0.29.0`, `httpx` via `pip install --break-system-packages`.

## 3. Implementation (`src/api/app.py`)

Implemented a FastAPI `lifespan` handler that loads the locked model exactly
once via `src.inference.model_lock.load_locked_model()` at startup, storing
it on `app.state.locked_model` (or `None` + `app.state.model_error` on
`ModelLockError`, never substituting an alternate model). Implemented three
endpoints: `GET /health` (status/model metadata only, no inference call),
`POST /predict` (delegates to `predict_applicant`), `POST /predict/batch`
(delegates to `predict_batch`). Registered exception handlers mapping
`SchemaError` → 422, `ModelLockError`/missing model → 503, and any other
`Exception` → 500 with a generic message (`"internal inference error"`),
logging the real exception server-side only via the standard `logging`
module. Chose the API's own `explain` query-parameter default to be `false`
(distinct from Phase 8A's own function-level default of `True` for
direct/programmatic callers) — documented as a deliberate decision in
`PHASE_8B_PLAN.md`, not a silent choice.

## 4. Interactive verification before writing tests

Ran a scratch script using `fastapi.testclient.TestClient` with a real
internal-validation applicant (built the same way as Phase 8A's own test
fixture: `data_utils.load_applicant_features` + `internal_val_sk_id_curr[0]`,
numpy/pandas scalar types converted to native JSON-serializable Python
types). Confirmed by hand: `/health` returns correct metadata; `/predict`
returns a valid result matching a direct `predict_applicant()` call;
`target`/missing-feature/unrecognized-field requests are rejected with 422
and the expected message; `/predict/batch` works and rejects a malformed
row with the correct row index; `explain=true` returns populated SHAP
fields, `explain=false`/default returns `null`; attempting to smuggle a
`threshold`/`model_version`/`model_path` field into the request body is
rejected as an unrecognized field (422) — there is no code path by which the
API could ever honor such an override, since those are not part of the
applicant schema.

## 5. Tests (`tests/test_phase8b_api.py`)

Wrote 53 tests covering the 25 items enumerated in the Phase 8B
specification plus additional coverage (forbidden-language check,
"probability" language check, traceback/internal-detail non-leakage,
model-lock-unavailable degradation on all three endpoints, static
no-competing-threshold / no-second-model-load checks) and Phase 4-7 +
Phase 8A + locked-model-artifact immutability checksums. Two test-authoring
bugs were found and fixed during this step (see `logs/PHASE_8B_ERRORS.md`).
`python -m pytest tests/test_phase8b_api.py -v` → **53 passed**.
`python -m pytest tests/ -q` (full suite) → **165 passed, 0 failed, 0 skipped**.

## 6. Manual smoke test (Step 17)

Started a real `uvicorn` server process (`python3 -m uvicorn src.api.app:app
--host 127.0.0.1 --port 8124`) and exercised it with `curl`: `GET /health`
(200, correct metadata), `POST /predict` with a real applicant (200, valid
risk_score/risk_band, no label used), `POST /predict` with a forbidden
`target` field (422, expected message), `POST /predict/batch` with two
applicants (200, two results). Discovered and documented an environment
constraint: background processes do not persist across separate shell tool
invocations in this sandbox, so the full sequence was run within one
invocation (see `logs/PHASE_8B_ERRORS.md`). Result recorded in
`results/phase_8B/api_smoke_test_results.json`.

## 7. Integrity check

Re-verified MD5 checksums for all previously-tracked Phase 4/5/6/7 files,
all Phase 8A `src/inference/*.py` files, `results/phase_8/inference_output_schema.json`,
and the locked model `.joblib` artifact itself — all unchanged. Confirmed no
FinGuide references were introduced (the one grep hit found is the
self-referential confirmation sentence in `PHASE_8B_PLAN.md` itself).
Confirmed no frontend/Docker/CI-CD/auth code exists anywhere in the
repository. Confirmed `git status` still reports no git repository exists.

## 8. Closeout

Wrote `reports/phase_8B/{PHASE_8B_REPORT,PHASE_8B_VALIDATION}.md`,
`logs/PHASE_8B_CHECKPOINT.json`, and updated `logs/PROJECT_STATE.json`. No
Phase 9, authentication, deployment, dashboard, or chatbot work was started.
