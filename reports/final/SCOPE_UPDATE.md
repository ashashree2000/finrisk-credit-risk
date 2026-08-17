# FinRisk — Final Scope Update

## What happened

A prior phase ("final productization") built a Streamlit demo frontend
(`frontend/streamlit_app.py`, calling the FastAPI backend over HTTP) plus
deployment preparation for hosting it publicly (a `Dockerfile` for the
backend on Render, a `render.yaml` blueprint, a `Procfile`, and Streamlit
Community Cloud configuration for the frontend). All of it worked and was
verified end-to-end (demo profiles scored correctly through a live
`uvicorn` process, minimal dependency/file sets were verified sufficient
for a lean deployment image).

A follow-up decision explicitly narrowed the project's final scope back
down to: the locked model, the inference engine, the FastAPI service, and
example applicant payloads — published as a GitHub portfolio repository,
not a hosted web application. This document records that decision so the
removal isn't mistaken for an oversight.

## What was removed

- `frontend/` (the entire Streamlit application and its client module)
- `Dockerfile`, `.dockerignore`, `render.yaml`, `Procfile` (deployment
  infrastructure for the now-removed hosting plan)

## What was kept or repurposed

- The three demo applicant records the frontend used (`frontend/demo_profiles/`)
  were moved, unchanged, to `examples/sample_applicants/` — they remain
  useful as ready-to-use example payloads for the API, independent of any
  UI.
- The frontend's end-to-end integration tests were repurposed into
  `tests/test_api_examples.py`, which exercises the same request/response
  paths (synthetic low/medium/high-risk applicants, forbidden fields,
  malformed requests, explain on/off) directly against the API, without any
  dependency on the removed frontend code.
- `requirements-api.txt` (a minimal, verified-sufficient dependency set for
  running just the API) was kept — it documents a real, useful fact about
  the project (the API does not need the database/EDA/notebook
  dependencies) independent of any deployment plan.
- The FastAPI backend's CORS middleware (`src/api/app.py`) was left in
  place as a harmless, generically-useful piece of configuration (it
  doesn't reference the removed frontend and doesn't change the prediction
  contract), with its documentation adjusted to no longer describe a
  specific deployed frontend origin.

## Why

The project's purpose is a technically credible, easy-to-review GitHub
portfolio artifact: a complete, leakage-aware ML pipeline, a locked and
explainable model, and a working inference API — not a publicly hosted
product requiring ongoing hosting-account maintenance. Keeping a partially
deployed website would have added surface area (accounts, hosting costs,
a URL that could go stale) without adding to what the project actually
demonstrates technically. The API is fully runnable locally and is the
right level of "usable, not just a notebook" for this project's goals.

## Where the removed work is still documented

`reports/final/FINAL_PRODUCT_PLAN.md` and the deployment-specific sections
of the earlier `reports/final/FINRISK_FINAL_REPORT.md` describe the
frontend/deployment work as it existed at the time it was built. They are
kept as an honest historical record rather than silently rewritten; this
file is the record of what changed afterward and why.
