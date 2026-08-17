# Phase 8A Plan — Inference & Risk Scoring Engine

## Pre-implementation inspection performed

1. **Identity**: repository-wide "finguide" search returns only
   self-referential mentions in existing Phase 4/6/7 docs confirming its
   absence. **Confirmed: FinRisk.**
2. **`logs/PROJECT_STATE.json`**: `current_phase: 7`, `status: completed`.
   Locked model section matches this prompt's stated configuration
   exactly.
3. **`results/phase_6/final_model_manifest.json`** (the model-lock
   reference): confirms model type, 122 features, excluded columns
   `{sk_id_curr, target, is_train}`, hyperparameters, `scale_pos_weight`
   (computed per training population), seed 42, threshold 0.65,
   preprocessing variant, and — critically — the exact artifact path of
   the locked, production-ready fitted pipeline:
   `data/interim/phase4_models/final_model_refit_all_train_pipeline.joblib`
   (the model refit on all 307,511 labeled rows, used to produce
   `results/phase_4/final_test_predictions.csv`). This is the pipeline
   Phase 8A's inference layer will load — it is a single serialized
   object containing **both** the fitted `ColumnTransformer` preprocessor
   and the fitted `XGBClassifier`, so no preprocessing logic needs to be
   reconstructed.
4. **`results/phase_7/risk_bands.csv`** (the risk-band artifact): three
   schemes exist (`quintile_equal_population`, `decile_equal_population`,
   `threshold_anchored_3band`). Only `threshold_anchored_3band` uses
   fixed, population-independent score cutpoints (0.30, 0.65) — the
   quintile/decile schemes are defined by percentiles of one specific
   historical validation population and are not meaningfully applicable
   to a single new applicant's score in isolation. Per
   `reports/phase_7/RISK_BANDS.md`'s own recommendation ("for a small
   number of interpretable categories tied to already-adopted operating
   points, the threshold-anchored 3-band scheme is most defensible"),
   **Phase 8A reuses `threshold_anchored_3band`**: Low (score < 0.30),
   Medium (0.30 ≤ score < 0.65), High (score ≥ 0.65) — band boundary
   values only, not the historical `n`/event-rate figures, which describe
   the Phase 7 validation population and are not applicant-specific.
5. **Phase 4 model/preprocessing code**: `src/models/data_utils.py`
   (`get_baseline_feature_lists` — the single source of truth for the
   122-feature list, categorical vs. numeric split, programmatically
   derived from `data/interim/feature_selection_decisions.csv`, never
   hard-coded), `src/models/preprocessing.py`
   (`build_xgboost_preprocessor` — already embedded inside the locked
   pipeline, not re-invoked directly), `src/models/train_models.py`,
   `src/models/results_io.py` (`load_pipeline`/`load_json` — reused
   as-is for loading the locked artifact).
6. **Phase 6 SHAP methodology**: `results/phase_6/shap_global_importance.csv`
   and the Phase 6 execution log confirm the pattern used —
   `pipeline.named_steps["preprocess"].transform(X)` to get the
   model-ready numeric array plus `pipeline.named_steps["preprocess"].get_feature_names_out()`
   for column names, then `shap.TreeExplainer(pipeline.named_steps["model"])`.
   Phase 8A reuses this exact pattern for per-applicant local
   explanations, rather than inventing a new method.
7. **Existing tests**: 71 tests currently pass across
   `tests/test_phase{4,5,6,7}_models.py`. Phase 8A adds
   `tests/test_phase8_inference.py` without modifying any of these.

## Gap identified

**There is no existing single-applicant inference function anywhere in
the repository.** Every prior phase operated on the full
`applicant_features` DuckDB table (batch, DataFrame-in/DataFrame-out).
Phase 8A's gap to fill: a schema-validated, single-record-capable,
deterministic inference entry point wrapping the already-locked pipeline
artifact. This is implemented as new code under `src/inference/` — no
existing module provides this, so nothing pre-existing is being
duplicated or bypassed.

## Applicant input scope (explicit)

Per Step 3's schema categories (required/optional model features,
identifiers, non-model metadata) and the existing project structure,
**applicant input to the Phase 8A inference layer is a record of the 122
already-engineered model features** (i.e., a row shaped like
`applicant_features` restricted to the 122-column baseline), plus an
optional `sk_id_curr` identifier. Constructing those 122 engineered
features from raw multi-table application/bureau/POS/credit-card/
installment data (the Phase 2 SQL feature-engineering pipeline,
`database/feature_queries.sql`) is **out of scope for Phase 8A** — that
pipeline operates on the whole raw dataset via SQL joins and aggregates,
is not designed for single-new-applicant, real-time invocation, and
building a real-time equivalent would be a substantial, separate
undertaking. This scope boundary is stated explicitly here rather than
silently assumed.

## Planned module structure

```
src/inference/
    __init__.py
    model_lock.py        # loads + verifies the locked pipeline against
                          # results/phase_6/final_model_manifest.json
    schema.py             # applicant input schema definition + validation
    risk_bands.py          # reuses the Phase 7 threshold-anchored scheme
    explain.py             # per-applicant SHAP explanation (Phase 6 pattern)
    predict.py             # predict_applicant() / predict_batch()
```

## Planned artifacts

- `results/phase_8/inference_output_schema.json` — documented structured
  output schema.
- `results/phase_8/sanity_check_reproduction.json` — Step 10 reproduction
  check results (validation rows only, internal consistency check, not
  evaluation).
- `results/phase_8/model_lock_verification.json` — confirms the loaded
  pipeline matches the Phase 6 manifest.
- `reports/phase_8/PHASE_8_REPORT.md` — the 15-section required report.
- `tests/test_phase8_inference.py`.
- `logs/PHASE_8_ERRORS.md`, `logs/PHASE_8_EXECUTION_LOG.md`,
  `logs/PHASE_8_CHECKPOINT.json`.

## Explicit non-goals (per strict scope boundary)

No FastAPI/Flask/REST endpoint, no Streamlit/React/dashboard/frontend, no
authentication, no Docker/cloud deployment, no monitoring/CI-CD, no
chatbot or financial-advisory logic. No retraining, no hyperparameter
change, no threshold change, no calibration adoption. `results/phase_4/`,
`results/phase_5/`, `results/phase_6/`, `results/phase_7/`, and
`results/phase_4/final_test_predictions.csv` are read-only inputs,
never written to.

## Execution order

Step 2 (model loading + lock verification) → Step 3 (input schema) →
Step 4-5 (inference function + classification) → Step 6 (risk bands) →
Step 7 (explanations) → Step 8 (structured output, finalized schema) →
Step 9 (batch inference) → Step 10 (sanity-check reproduction against
Phase 4/6 cached validation predictions) → Step 11 (tests) → integrity
check → `reports/phase_8/PHASE_8_REPORT.md` → final summary. STOP after
Phase 8A — no Phase 8B, API, UI, or deployment work.
