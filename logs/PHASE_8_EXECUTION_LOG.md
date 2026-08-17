# Phase 8A Execution Log

## 1. Pre-implementation inspection

Verified FinRisk identity (repo-wide "finguide" search, all hits
self-referential). Read `logs/PROJECT_STATE.json` (`current_phase: 7`,
`status: completed`). Inspected `results/phase_6/final_model_manifest.json`
(model-lock reference, including the exact locked pipeline artifact path
`data/interim/phase4_models/final_model_refit_all_train_pipeline.joblib`),
`results/phase_7/risk_bands.csv` and `reports/phase_7/RISK_BANDS.md`
(identifying `threshold_anchored_3band` as the only Phase 7 scheme with
fixed, population-independent cutpoints, hence the only one reusable for
scoring a single new applicant), `src/models/data_utils.py`
(`get_baseline_feature_lists` -- the live, non-hard-coded source of the
122-feature list), `src/models/preprocessing.py`
(`build_xgboost_preprocessor`, already embedded in the locked pipeline
object), `src/models/results_io.py` (`load_pipeline`/`load_json`,
reused as-is), and the existing 71-test suite. Identified the gap: no
existing single-applicant inference function anywhere in the repository
(every prior phase operated on the full DataFrame in batch). Wrote
`reports/phase_8/PHASE_8_PLAN.md` before writing any implementation code.

## 2. Step 2 — Locked model loading (`src/inference/model_lock.py`)

Implemented `load_locked_model()`: loads the exact
`final_model_refit_all_train_pipeline.joblib` artifact and verifies it
against `results/phase_6/final_model_manifest.json` on model type,
feature count (122, cross-checked live via `data_utils.get_baseline_feature_lists`),
excluded columns, hyperparameters (compared against the live fitted
object's own `get_params()`), and threshold (0.65, hard-coded as
`LOCKED_THRESHOLD` and cross-checked against the manifest). Any mismatch
raises `ModelLockError` -- verified this is a real, catchable exception
type, not a warning or silent fallback. A deterministic
`model_version_id` (a short SHA-256 fingerprint of hyperparameters +
threshold + the exact ordered feature list) is computed so any future
drift in the locked configuration is immediately visible as a changed
version string.

## 3. Step 3 — Applicant input schema (`src/inference/schema.py`)

Implemented `ApplicantSchema` (required features = the live 122-feature
list; identifier = `sk_id_curr`; forbidden = `target`/`is_train` and case
variants) and `validate_applicant()`/`validate_batch()`. Rejects forbidden
fields, unrecognized fields, and missing required feature keys (a
present-but-null value is accepted -- both the categorical imputer and
XGBoost's native NaN handling inside the locked pipeline already handle
that safely). Added narrowly-scoped "impossible value" checks with a
direct textual basis in existing project documentation only: count-type
features (`*_count` naming convention) must be non-negative (Phase 2's
own validation rule), and non-finite (inf) values are rejected. Ratio
features are explicitly NOT bounded to [0, 1], since Phase 2 documented
`inst_payment_completion_ratio > 1` as legitimate, not a defect.

## 4. Steps 4-5 — Inference function and classification (`src/inference/predict.py`)

Implemented `predict_applicant()`. Score type is always labeled
`"raw_xgboost_risk_score"`, never "probability". Classification uses the
locked 0.65 threshold via a small `_classify()` helper with
non-causal, non-lending language ("model predicts higher/lower
likelihood of repayment difficulty") -- verified no forbidden terms
("default", "reject", "creditworthy", "approve", "will fail") appear in
either classification label.

## 5. Step 6 — Risk bands (`src/inference/risk_bands.py`)

Reused Phase 7's `threshold_anchored_3band` scheme exactly: Low (score <
0.30) / Medium (0.30-0.65) / High (score >= 0.65), labeled "Low/Medium/
High model-risk band" per this phase's suggested terminology. Verified
the 0.30/0.65 boundaries match the actual `results/phase_7/risk_bands.csv`
artifact, not reinvented values. No forbidden band labels
("approved"/"rejected"/"safe"/"creditworthy") anywhere.

## 6. Step 7 — Explanations (`src/inference/explain.py`)

Reused the exact Phase 6 SHAP pattern: `pipeline.named_steps["preprocess"].transform()`
then `shap.TreeExplainer(pipeline.named_steps["model"])`. Returns top-5
risk-increasing and top-5 risk-decreasing contributors with feature name,
applicant value, and SHAP contribution in log-odds units, plus an
explicit "these are model explanations, not causal explanations"
interpretation note attached to every result.

## 7. Step 8 — Structured output

Finalized and documented the output schema in
`results/phase_8/inference_output_schema.json` before treating it as
final. Confirmed via test that actual `predict_applicant()` output keys
exactly match the documented schema (no undocumented drift). `target` is
never a key in any output.

## 8. Step 9 — Batch inference

Implemented `predict_batch()`: validates the entire batch up front
(fail-fast on the first malformed record, reporting its row index),
preserves input order and `sk_id_curr`, produces exactly one result per
valid input record, and computes no evaluation metric anywhere (verified
by a static source-code check for `roc_auc`/`f1_score`/etc.).

## 9. Step 10 — Sanity-check reproduction

Identified and explicitly documented that two different fitted pipeline
objects exist in the repository sharing identical hyperparameters
(`xgboost_baseline`, fit on 246,008 internal-training rows, vs.
`final_model_refit_all_train`, fit on all 307,511 rows and the one this
inference layer actually loads) -- comparing against each requires its
own correct reference artifact. Ran two checks: **Test A** (25 internal-
validation applicants through the Phase 8A schema-validation +
DataFrame-construction path, scored with `xgboost_baseline`, compared
against its cached validation predictions -- max abs diff **0.0**, exact
match) and **Test B** (25 held-out-test applicants, unlabeled, scored via
`predict_batch()` using the actual locked production pipeline, compared
against the already-published `results/phase_4/final_test_predictions.csv`
-- max abs diff **~5e-7**, consistent with 6-decimal CSV rounding).
Neither check computes or could compute an evaluation metric. No model
change was made based on these results (none was needed). Wrote
`results/phase_8/sanity_check_reproduction.json`,
`results/phase_8/model_lock_verification.json`.

## 10. Step 11 — Tests

Wrote `tests/test_phase8_inference.py` (41 tests). One test-authoring
bug was caught and fixed (documented in `logs/PHASE_8_ERRORS.md`) before
the final run. `pytest tests/ -q` → **112 passed** (71 from Phases 4-7 +
41 new Phase 8 tests), 0 failed, 0 skipped.

## 11. Integrity check

Re-verified MD5 checksums for all previously-tracked Phase 4/5/6 files
plus two Phase 7 files (`risk_bands.csv`, `threshold_operating_points.csv`,
captured at Phase 8 test-collection time and cross-verified via file-
modification-timestamp ordering -- both predate the earliest Phase 8 file
by several hours) -- all unchanged. Confirmed no FinGuide references
introduced. Confirmed no API/UI/deployment file exists anywhere in the
repository. Confirmed `git status` reports no git repository exists.

## 12. Closeout

Wrote `reports/phase_8/PHASE_8_REPORT.md`, `logs/PHASE_8_CHECKPOINT.json`,
and updated `logs/PROJECT_STATE.json`. No Phase 8B, API, UI, dashboard,
chatbot, or deployment work was started.
