"""Phase 8B — thin FastAPI wrapper over the Phase 8A inference engine.

This module contains NO model logic, NO threshold, and NO risk-band
boundaries of its own. Every prediction is produced by
`src.inference.predict.predict_applicant` / `predict_batch`, which in turn
use the LOCKED model loaded and verified by `src.inference.model_lock`. This
file only: (1) loads the locked model once at startup, (2) validates HTTP
request shapes are at least JSON objects/arrays, (3) calls the Phase 8A
functions, and (4) maps their exceptions to controlled HTTP responses.

Endpoints:
    GET  /health          -- service/model status, no prediction performed
    POST /predict          -- score one applicant record
    POST /predict/batch     -- score a list of applicant records

The request body for /predict and /predict/batch is validated entirely by
Phase 8A's `src.inference.schema` (forbidden fields, unknown fields, missing
features, type/value checks) -- this module does not reimplement or relax
any of those rules. A client cannot supply a model path, model version, or
threshold: those are not part of the applicant schema, so including them is
rejected outright as an unrecognized field.
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.inference.model_lock import ModelLockError, load_locked_model
from src.inference.predict import predict_applicant, predict_batch
from src.inference.schema import SchemaError

logger = logging.getLogger("finrisk.api")

MODEL_UNAVAILABLE_DETAIL = "locked model unavailable"

# Phase 8B's own default for the API's `explain` query parameter. Phase 8A's
# predict_applicant()/predict_batch() default explain=True for direct,
# programmatic callers; the API defaults to False so a plain /predict or
# /predict/batch call does not implicitly pay for a SHAP TreeExplainer pass
# unless the caller opts in. See reports/phase_8B/PHASE_8B_PLAN.md section 6.
API_EXPLAIN_DEFAULT = False


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load and verify the locked model exactly once, at process startup.

    If loading/verification fails, the app does NOT crash and does NOT
    substitute a different model -- it starts in a degraded state where
    every endpoint (including /health) responds 503 until the process is
    restarted with a working lock. This is a deliberate "fail safely, never
    silently substitute" choice (Phase 8B Step 10).
    """
    try:
        locked_model = load_locked_model()
        app.state.locked_model = locked_model
        app.state.model_error = None
        logger.info("FinRisk locked model loaded: %s", locked_model.model_version_id)
    except ModelLockError as exc:
        app.state.locked_model = None
        app.state.model_error = str(exc)
        logger.error("FinRisk locked model failed to load at startup: %s", exc)
    yield
    # No teardown needed: the fitted pipeline holds no external resources
    # (no open file handles, sockets, or DB connections) beyond process memory.


app = FastAPI(
    title="FinRisk Inference API",
    description=(
        "Thin scoring/inference service around the LOCKED FinRisk XGBoost "
        "credit-risk model (Phase 8A). This is a model-scoring service, not "
        "a lending-decision service: it never approves, rejects, or "
        "evaluates creditworthiness. See reports/phase_8B/PHASE_8B_REPORT.md."
    ),
    version="8B",
    lifespan=lifespan,
)

# CORS: allowed origins are read from an environment variable so a browser-
# based client could call this API without a code change, if one is ever
# added. Configuration only -- no change to the prediction contract.
_allowed_origins_raw = os.environ.get("FINRISK_ALLOWED_ORIGINS", "*")
_allowed_origins = [o.strip() for o in _allowed_origins_raw.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _require_model(request: Request):
    locked_model = getattr(request.app.state, "locked_model", None)
    if locked_model is None:
        raise HTTPException(status_code=503, detail=MODEL_UNAVAILABLE_DETAIL)
    return locked_model


# ---------------------------------------------------------------------------
# Controlled error mapping -- no Python tracebacks, file paths, or internal
# exception details are ever included in an HTTP response body. Diagnostic
# detail is logged server-side only.
# ---------------------------------------------------------------------------

@app.exception_handler(SchemaError)
async def _schema_error_handler(request: Request, exc: SchemaError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": str(exc)})


@app.exception_handler(ModelLockError)
async def _model_lock_error_handler(request: Request, exc: ModelLockError) -> JSONResponse:
    logger.error("ModelLockError during request %s %s: %s", request.method, request.url.path, exc)
    return JSONResponse(status_code=503, content={"detail": MODEL_UNAVAILABLE_DETAIL})


@app.exception_handler(Exception)
async def _unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unexpected error handling %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "internal inference error"})


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """Service/model status only. Never runs inference, never logs or
    returns applicant data."""
    locked_model = getattr(request.app.state, "locked_model", None)
    if locked_model is None:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "detail": MODEL_UNAVAILABLE_DETAIL},
        )
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "model": "FinRisk locked XGBoost credit-risk model",
            "model_version": locked_model.model_version_id,
            "feature_count": len(locked_model.feature_names),
            "threshold": locked_model.threshold,
            "score_type": "raw_xgboost_risk_score",
        },
    )


@app.post("/predict")
async def predict(
    applicant: dict[str, Any], request: Request, explain: bool = API_EXPLAIN_DEFAULT
) -> dict:
    """Score one applicant record. Delegates entirely to
    src.inference.predict.predict_applicant -- no model logic here."""
    locked_model = _require_model(request)
    result = predict_applicant(applicant, locked_model=locked_model, explain=explain)
    return result


@app.post("/predict/batch")
async def predict_batch_endpoint(
    applicants: list[dict[str, Any]], request: Request, explain: bool = API_EXPLAIN_DEFAULT
) -> list[dict]:
    """Score a list of applicant records. Delegates entirely to
    src.inference.predict.predict_batch -- preserves input order and
    identifiers, fails fast on the first malformed record, computes no
    evaluation metric (batch input is treated as unlabeled by construction;
    `target`/`is_train` remain forbidden fields at the schema layer)."""
    locked_model = _require_model(request)
    results = predict_batch(applicants, locked_model=locked_model, explain=explain)
    return results
