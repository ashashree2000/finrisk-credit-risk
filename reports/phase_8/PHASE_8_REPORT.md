# Phase 8A Report — Inference & Risk Scoring Engine

## 1. Project identity

This is **FinRisk — Credit Risk Prediction & Financial Behaviour Analytics**, built on the
Home Credit Default Risk dataset (`TARGET=1` = repayment difficulty, `TARGET=0` = no
difficulty). This report and all Phase 8A work are unrelated to any other project
("FinGuide"); a repository-wide case-insensitive search confirmed no cross-project
references were introduced. Phases 1–7 (EDA, feature engineering, baseline modeling,
hyperparameter search/calibration, final validation/test evaluation, decision-readiness
reporting) were complete and untouched prior to this phase.

## 2. Locked model used

`src/inference/model_lock.py::load_locked_model()` loads
`data/interim/phase4_models/final_model_refit_all_train_pipeline.joblib` — the
Phase-6-designated production reference, an `XGBClassifier` fit on all 307,511 labeled
rows inside a scikit-learn `Pipeline` (preprocessing + model). It is verified live
against `results/phase_6/final_model_manifest.json` on: model type, feature count (122),
excluded columns (`sk_id_curr`, `target`, `is_train`), every recorded hyperparameter
(`n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8,
min_child_weight=5, reg_lambda=1.0, gamma=0.0`), and threshold (0.65). Any mismatch raises
`ModelLockError` — a real, catchable exception — rather than silently substituting a
different model. A deterministic `model_version_id`
(`finsrisk-xgboost-locked-c730fc118717`) is computed from a SHA-256 hash of the
hyperparameters, threshold, and ordered feature list, so any future drift is immediately
visible as a changed version string. No retraining, tuning, or threshold change occurred
anywhere in Phase 8A.

## 3. Feature schema

`src/inference/schema.py::ApplicantSchema` sources the required feature list live from
`src/models/data_utils.py::get_baseline_feature_lists()` (122 features, the same
baseline used throughout Phases 4–7), not a hard-coded duplicate. Fields fall into five
categories: required model features (122, present-as-key required, null value allowed),
the identifier (`sk_id_curr`, optional, never used as a feature), and forbidden fields
(`target`, `is_train`, and case variants — hard-rejected, never silently stripped).
Impossible-value checks are narrowly scoped and textually grounded in existing Phase 2
documentation only: count-type features (`*_count` naming convention) must be
non-negative; non-finite (`inf`) values are rejected; ratio features are intentionally
**not** bounded to `[0, 1]`, since Phase 2 documented `inst_payment_completion_ratio > 1`
as legitimate overpayment, not a defect. No unsupported domain constraint was invented.

## 4. Inference architecture

`src/inference/` contains five modules with a single responsibility each:
`model_lock.py` (load + verify the locked pipeline), `schema.py` (validate applicant
records), `risk_bands.py` (score → band), `explain.py` (SHAP-based per-applicant
explanation), and `predict.py` (orchestration: `predict_applicant()` and
`predict_batch()`). No UI, API, or deployment code exists anywhere in this phase.

## 5. Input validation

`validate_applicant()` rejects: non-dict input, any forbidden field, any field not in
`{122 required features} ∪ {sk_id_curr}`, and any missing required feature key. Per
present feature, numeric fields must be `int`/`float`/`None`/`NaN` (booleans explicitly
rejected to avoid silent `True/False → 1/0` coercion bugs), non-finite values are
rejected, and count-type features must be non-negative; categorical fields must be
`str`/`None`/`NaN`. `validate_batch()` applies this per-row and fails fast with the
offending row index on the first invalid record.

## 6. Score semantics

Every output labels its score field `score_type: "raw_xgboost_risk_score"` —
**never** "probability". This follows directly from Phase 5/7: calibration was
investigated and not adopted as the production score, so the raw XGBoost `predict_proba`
output is a ranking score, not a literal probability. This wording is enforced by a
dedicated test (`test_score_is_never_called_a_probability_in_output`).

## 7. Threshold

The locked threshold, 0.65 (selected in Phase 4 by maximum F1 on the internal validation
sweep), is used unchanged for binary classification. It is hard-coded as
`LOCKED_THRESHOLD` in `model_lock.py` and cross-checked against the manifest at load
time; Phase 8A code contains no path that can alter it.

## 8. Risk-band mapping

`risk_bands.py` reuses Phase 7's `threshold_anchored_3band` scheme exactly — the only
one of Phase 7's three schemes with fixed, population-independent cutpoints, and
therefore the only one valid for scoring a single new applicant (the other two,
quintile/decile-equal-population, are percentile-based on one specific historical
population and were correctly excluded). Boundaries (Low `< 0.30`, Medium `0.30–0.65`,
High `≥ 0.65`) were verified against the actual `results/phase_7/risk_bands.csv`
artifact, not re-derived from memory. Labels are "Low/Medium/High model-risk band" —
never "approved," "rejected," "safe," or "creditworthy."

## 9. Explanation methodology

`explain.py` reuses the exact Phase 6 SHAP `TreeExplainer` pattern: applicant features
are transformed through the locked pipeline's preprocessing step, then explained via
`shap.TreeExplainer` on the model step, verified additive
(`base_value + sum(shap_values)` reconstructs the raw margin). Output surfaces the top 5
risk-increasing and top 5 risk-decreasing contributors (feature, applicant value, SHAP
value in log-odds units) plus an explicit interpretation note: these are model
explanations of what drove this score, not causal claims about the applicant.

## 10. Batch inference

`predict_batch()` validates the entire batch up front (fail-fast, reports the first
invalid row's index), preserves input order and identifiers, and produces exactly one
result per valid input record. It computes **no evaluation metric** of any kind — inputs
are treated as unlabeled by construction, and a static source-code check
(`test_no_evaluation_metric_function_in_inference_module`) confirms no
`roc_auc`/`f1_score`/`precision`/`recall`/`accuracy` computation exists anywhere in
`src/inference/`.

## 11. Validation against existing predictions

Because two differently-trained pipeline objects exist with identical hyperparameters
(`xgboost_baseline`, fit on the 246,008-row internal-training split, vs.
`final_model_refit_all_train`, fit on all 307,511 rows — the one actually loaded by
`model_lock.py`), two separate, correctly-scoped reproduction checks were run:

- **Test A** (plumbing check): 25 internal-validation applicants run through the new
  schema-validation + DataFrame-construction path, scored with `xgboost_baseline`,
  compared to its cached validation predictions. **Max abs diff: 0.0** (exact match).
- **Test B** (production-path check): 25 held-out-test applicants (unlabeled) run
  through `predict_batch()` using the actual locked pipeline, compared to the
  already-published `results/phase_4/final_test_predictions.csv`. **Max abs diff:
  ~4.999999999588667e-07** (consistent with 6-decimal CSV rounding).

Neither check used or could use a label; both compare predictions to predictions only.
No model change was made or needed as a result. Full detail in
`results/phase_8/sanity_check_reproduction.json`.

## 12. Tests

`tests/test_phase8_inference.py` adds 41 tests across model loading/lock verification,
schema validation (forbidden/unknown/missing/wrong-type/negative-count/infinite/non-dict
cases), single-applicant inference, risk bands, explanations, batch inference, sanity-check
reproduction, output-schema stability, and prior-phase immutability (checksums for Phases
4–7 plus a static check that no `src/inference/*.py` file writes to any `phase_4`–`phase_7`
directory). One test-authoring bug was found and fixed during development (see
`logs/PHASE_8_ERRORS.md`). Final run: `python -m pytest tests/ -q` →
**112 passed, 0 failed, 0 skipped** (71 prior + 41 new).

## 13. Limitations

`risk_score` is a ranking score, not a calibrated probability — Phase 5/7 investigated
calibration and did not adopt it for production. The threshold (0.65) and risk bands
were tuned on internal validation data only; their operating characteristics on the true
held-out test population are unverified because held-out test labels do not exist
(Kaggle withheld them; re-verified, not re-derived, in Phase 6). Explanations are
model-behavior descriptions (SHAP), not causal claims about applicants. This module
produces a score and explanation only — it makes no lending decision and should not be
treated as one. Applicant input must already be the 122 engineered features; this phase
does not build a raw-data-to-features pipeline.

## 14. Security / data-leakage considerations

`target` and `is_train` (and case variants) are hard-rejected as input fields — a
caller cannot leak a label into the model path even accidentally. No evaluation metric
is ever computed on batch input, since batch input is treated as unlabeled by design.
Output never includes `target`. The locked-model verification step prevents silent
substitution of an unvetted or retrained model — any mismatch against the Phase 6
manifest raises a hard error instead of proceeding.

## 15. What remains for a future API/UI phase

Not built in Phase 8A, and requiring explicit future authorization: a REST/GraphQL API
layer (e.g., FastAPI), any UI/dashboard/frontend (e.g., Streamlit, React), authentication,
cloud deployment, containerization, monitoring/observability, CI/CD, a chatbot, or a
financial-advisory system. Also out of scope: a real-time feature-engineering path from
raw application/bureau/POS/credit-card/installment tables to the 122-feature applicant
record — Phase 8A assumes pre-engineered features as input.
