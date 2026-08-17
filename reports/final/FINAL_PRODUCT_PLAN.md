# FinRisk Final Product Plan

> **Superseded in part.** This document describes the frontend + cloud
> deployment plan as it was designed and built. That work was later
> deliberately removed from the project's final published scope — see
> `reports/final/SCOPE_UPDATE.md` for what changed and why. This file is
> kept as an honest historical record, not edited to pretend the frontend
> work never happened.

## 0. Audit summary (Step 1)

Confirmed project identity (FinRisk; repo-wide "finguide" search returns only
self-referential confirmation sentences in prior reports/logs, no real
contamination). Read `logs/PROJECT_STATE.json` (`current_phase: "8B"`,
`status: "completed"`), `reports/phase_8/PHASE_8_REPORT.md`,
`reports/phase_8B/{PHASE_8B_REPORT,PHASE_8B_VALIDATION}.md`,
`results/phase_8/inference_output_schema.json`,
`results/phase_8/model_lock_verification.json`, all of `src/inference/*.py`
and `src/api/app.py`, all of `tests/*.py`, `README.md` (currently stale,
written at the end of Phase 1 — needs a full rewrite), `requirements.txt`
(FastAPI/uvicorn present but commented out — needs uncommenting, since
Phase 8B installed them into the environment but never updated the
manifest), `pyproject.toml`, and the existing `.gitignore`/`.env.example`/
`LICENSE` (MIT, already present and correctly attributed).

Key findings that shape this plan:

- **`load_locked_model()` + `predict_applicant()` do not require the raw
  Kaggle dataset at all.** Traced the dependency chain:
  `get_baseline_feature_lists()` reads only `data/interim/feature_selection_decisions.csv`
  (33 KB); `load_locked_model()` reads only `results/phase_6/final_model_manifest.json`
  and `data/interim/phase4_models/final_model_refit_all_train_pipeline.joblib`
  (788 KB). Neither touches `data/raw/` (2.7 GB, Kaggle-licensed, already
  correctly excluded from git). This means the backend can be deployed with
  a minimal repository footprint — no dataset redistribution problem.
- The existing `.gitignore` blanket-excludes `data/interim/*` and `*.joblib`,
  which would currently also exclude the two small files above. This plan
  adds narrowly-scoped exceptions for exactly those two files (verified
  working in an isolated `/tmp` git-pattern test before touching the real
  `.gitignore`) — nothing else under `data/interim/` becomes trackable.
- Verified validation-set metrics to cite (never test-set — test labels do
  not exist, per every prior phase): ROC-AUC 0.7808, PR-AUC 0.2774
  (`results/phase_4/model_comparison.csv`, `xgboost_baseline`); at the
  locked threshold 0.65: precision 0.257, recall 0.463, F1 0.331, accuracy
  0.849 (`results/phase_7/threshold_operating_points.csv`).
- The 122 features have a clean, already-documented naming convention tied
  to their Phase 2 SQL source table (`bureau_*`/`bb_*` = credit bureau,
  `prev_*` = previous Home Credit applications, `pos_*` = POS/cash loans,
  `cc_*` = credit card balance, `inst_*` = installment payments, everything
  else = the application-time record itself). This grouping is used for the
  frontend's "advanced" view — it is read directly from the feature names,
  not invented.
- `LICENSE` (MIT) already exists and is already correctly attributed. No
  change needed.

## 1. Frontend architecture — decision and rationale

**Chosen: Streamlit**, calling the existing FastAPI backend over plain HTTP
(`requests`), not by importing backend Python code directly. This preserves
the real client/server separation shown in the target architecture diagram
(frontend and API are independently deployable services) while keeping
build effort proportional to a portfolio project:

- Professional appearance: Streamlit's built-in theming (custom `theme`
  block in `.streamlit/config.toml`, columns, metrics, colored badges) is
  sufficient for a clean, modern-looking demo without hand-rolling CSS/JS.
- Ease of deployment: Streamlit Community Cloud deploys directly from a
  GitHub repo with zero infrastructure config, free tier, one `requirements.txt`.
- Maintainability: single Python file, same language as the rest of the
  project, no separate build toolchain (no npm/webpack/bundler to maintain).
- Compatibility: talks to FastAPI purely over HTTP — the frontend has no
  knowledge of model internals, matching the intended architecture diagram.
- Low unnecessary effort: a React/Next.js app would require components,
  routing, a design system, and its own deploy pipeline for marginal
  visual gain over Streamlit for this use case — not justified for a
  read-mostly, form-plus-results interface.

**Rejected: React/Next.js on Vercel for the whole stack.** Vercel does not
run a long-lived Python/XGBoost/SHAP process well (serverless size/cold-start
constraints), and the instructions explicitly say not to force Vercel to
host Python if inappropriate. Splitting a Next.js frontend + separately
hosted FastAPI backend was considered and rejected only for effort reasons
(more moving parts, two frameworks, no material improvement in what can be
demonstrated for this project's scope).

## 2. Backend architecture (unchanged core, incremental hardening)

`src/api/app.py` remains the single FastAPI entrypoint and remains a thin
wrapper over `src/inference/` — nothing about the prediction contract
changes. Planned additions, all additive/configuration-only:

- CORS middleware, allowed origins read from an environment variable
  (`FINRISK_ALLOWED_ORIGINS`, comma-separated), defaulting to `*` only in
  local development — documented, not silently permissive in the deployment
  guide.
- `FINRISK_LOG_LEVEL` environment variable for logging verbosity (defaults
  to INFO), so applicant feature dictionaries are never logged by default —
  already true in Phase 8B, kept unchanged.
- API metadata already present (`title`, `description`, `version` on the
  FastAPI app) — auto-generates `/docs` and `/openapi.json` for free, no new
  code needed, just confirmed working.
- No change to `/health`, `/predict`, `/predict/batch` request/response
  contracts. No change to threshold, risk bands, score semantics, or the
  locked model.

## 3. Local development flow

```
Terminal 1: uvicorn src.api.app:app --reload --port 8000
Terminal 2: streamlit run frontend/streamlit_app.py
```

The frontend reads the backend base URL from `FINRISK_API_BASE_URL`
(defaults to `http://localhost:8000` for local dev).

## 4. Production/deployment architecture

```
Streamlit Community Cloud  --HTTP-->  FastAPI backend (Render, free tier)  -->  locked XGBoost model (bundled in repo, 788 KB)
```

Render (not Vercel) is chosen for the backend specifically because it runs
a persistent Python process naturally (unlike Vercel's serverless Python,
which is a poor fit for a multi-hundred-KB XGBoost + SHAP dependency stack
with real inference latency). This is a direct, documented application of
the instruction "do not force Vercel to host Python if it is technically
inappropriate." A `Dockerfile` (backend) and Render's native Python runtime
are both viable; this plan prepares a `Dockerfile` plus a `render.yaml`
blueprint so deployment is a small number of manual clicks/commands, not a
manual environment reconstruction.

## 5. Files to create

```
frontend/streamlit_app.py            -- the entire frontend (single file)
frontend/demo_profiles/{low,medium,high}.json   -- 3 demo applicant records
frontend/requirements.txt            -- streamlit + requests only (lightweight)
frontend/.streamlit/config.toml      -- theme
.env.example                         -- extended with new API/CORS variables
Dockerfile                           -- backend container build
render.yaml                          -- Render blueprint (backend)
Procfile                             -- fallback for platforms that read Procfile
reports/final/FINAL_PRODUCT_PLAN.md  -- this file
reports/final/FINRISK_FINAL_REPORT.md
reports/final/RESUME_READY.md
tests/test_frontend_integration.py   -- integration tests (frontend helper functions + live API contract)
```

## 6. Files to modify

```
src/api/app.py           -- add CORS middleware, env-based origin config (no contract change)
requirements.txt          -- uncomment fastapi/uvicorn, pin versions actually installed
.gitignore                -- narrow exceptions for the 2 files needed to deploy the locked model
README.md                 -- full rewrite (current version reflects Phase 1 only)
logs/PROJECT_STATE.json   -- append a final-productization entry once this work is verified
```

Nothing under `results/phase_4/` through `results/phase_8B/`,
`data/interim/phase4_models/*.joblib` (other than being *included* in git,
never *edited*), or `src/inference/*.py` is modified.

## 7. Security considerations

- `.env` stays gitignored (already true); `.env.example` documents variable
  names only, no real secrets.
- CORS restricted via env var in the deployment guide (not left as `*` in
  the documented production config).
- No API keys/tokens are needed anywhere in this project (no third-party
  paid services used) — nothing to leak on that front.
- Applicant data entered in the demo UI is never persisted or logged beyond
  the single request/response cycle already implemented in Phase 8B.
- `data/raw/` (the licensed Kaggle dataset) is confirmed excluded from git
  and will not be published, consistent with Kaggle's terms.
- Docker image built from `python:3.10-slim`, no root-owned secrets baked
  in, model artifact copied in at build time.

## 8. Testing strategy

- Full existing suite (165 tests) must keep passing unmodified.
- New `tests/test_frontend_integration.py`: tests the frontend's pure-Python
  helper functions (payload construction from a demo profile, response
  formatting) without requiring a running Streamlit process (Streamlit apps
  are not natively unit-testable as HTTP services without extra tooling,
  which is disproportionate for this project) — and a live end-to-end check
  that walks demo low/medium/high profiles plus the required negative cases
  (forbidden `target`, forbidden `is_train`, malformed request, explain
  on/off) through the real FastAPI `TestClient`, i.e. the same integration
  path the frontend uses.
- Manual end-to-end walkthrough against a live `uvicorn` process (as in
  Phase 8B) covering all cases listed in the master prompt's Section 15.

## 9. GitHub strategy

Prepare `.gitignore`, rewritten `README.md`, and confirm `LICENSE` (already
present) locally; do not run `git init`/`git remote`/`git push` myself,
consistent with this project's standing rule that git operations requiring
the user's own authentication are the user's to run. Once everything is
verified, give the user the exact, minimal command sequence, one step at a
time, waiting for pasted output before proceeding to the next step.

## 10. Deployment strategy

Prepare `Dockerfile`, `render.yaml`, `Procfile`, and
`frontend/.streamlit/config.toml` so both platforms need only "connect this
GitHub repo" plus one environment variable each
(`FINRISK_ALLOWED_ORIGINS` on the backend, `FINRISK_API_BASE_URL` on the
frontend). No attempt will be made to log into Render, Streamlit Cloud, or
any dashboard on the user's behalf — those are explicitly manual,
credentialed steps handed off with exact instructions per the master
prompt's credit-saving rule.

## 11. Non-goals (explicitly not building)

Authentication/authorization, rate limiting beyond what the hosting
platform provides by default, a database-backed prediction history, CI/CD
pipelines, a custom domain, monitoring/alerting infrastructure, a chatbot,
or any change whatsoever to the locked model, threshold, risk bands, SHAP
methodology, or historical Phase 4–8B artifacts.
