# FinRisk — Final Report

> This report describes FinRisk's final, published scope: the locked
> model, the inference engine, and the FastAPI service. A browser-based
> demo frontend and cloud deployment were prototyped during development and
> deliberately removed before publication — see
> `reports/final/SCOPE_UPDATE.md`.

## What problem does FinRisk solve?

FinRisk predicts, at loan-application time, whether an applicant is likely
to experience significant repayment difficulty. This is the Home Credit
Default Risk Kaggle competition's core task: a binary classification
problem (`TARGET = 1` = repayment difficulty, `TARGET = 0` = no difficulty)
on a heavily imbalanced target (8.07% positive rate). The project treats
this as a decision-support / risk-ranking problem, not an automated
lending-approval system.

## What data was used?

The public Home Credit Default Risk dataset: 8 relational tables (~58.5M
rows total) covering application-time data, credit bureau history (other
lenders), the applicant's previous applications with this lender, POS/cash
loan history, credit card balance history, and installment payment history.
307,511 labeled applicants were used for training/validation; 48,744
held-out applicants have never had their `TARGET` released by Kaggle.

## What modeling approach was used?

A SQL feature-engineering pipeline (Phase 2) produced 122 features (114
numeric, 8 categorical) per applicant from the raw relational tables, with
explicit leakage screening. Four model families were trained and compared
on identical data splits (logistic regression, decision tree, random
forest, XGBoost), followed by ablations (feature redundancy, outlier
treatment, class-imbalance strategy, calibration) and a documented
hyperparameter search (Phase 5).

## What was the final model?

XGBoost (`n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8,
colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, gamma=0.0`) inside
a scikit-learn preprocessing pipeline, with `scale_pos_weight≈11.39` to
handle class imbalance, `random_seed=42`. Selected over the other three
families on internal-validation ROC-AUC/PR-AUC and confirmed via a paired
bootstrap significance check in Phase 5. Refit on all 307,511 labeled rows
for the production/locked artifact (`final_model_refit_all_train`).

## What performance was measured?

Internal validation (61,503 rows, never used for any tuning decision after
being held out): **ROC-AUC 0.781, PR-AUC 0.277**. At the locked
classification threshold (0.65): **precision 0.257, recall 0.463, F1
0.331, accuracy 0.849**. Held-out test-set performance **cannot be
measured** — Kaggle never released `TARGET` for those 48,744 rows. This
was verified directly against the raw test file (`assert
df_test["TARGET"].isna().all()`) in Phase 4 and re-verified in Phase 6.
Every phase from 4 onward explicitly refuses to fabricate or estimate test
performance.

## Why was the threshold selected?

0.65 was selected by maximizing F1 across a 19-point sweep of candidate
thresholds on internal-validation predictions only (Phase 4), and was
re-confirmed (not re-tuned) as the production threshold through Phases 5–8.
It is specific to this model's raw (uncalibrated) score scale and does not
transfer to a calibrated or reweighted variant of the model.

## What does the risk score mean?

The API's `risk_score` is the locked model's raw `predict_proba` output,
explicitly labeled `"raw_xgboost_risk_score"`. Calibration (Platt scaling
and isotonic regression) was investigated in Phase 5 and Phase 7 and
**not adopted** for production — the score is a ranking signal (higher
scores correspond to applicants the model associates with a higher
likelihood of repayment difficulty relative to others), not a calibrated
probability. This distinction is enforced in code (never labeled
"probability") and in every layer of documentation.

## How does explainability work?

`shap.TreeExplainer`, an exact, additive SHAP method for tree ensembles.
Verified in Phase 6 that `base_value + sum(shap_values)` reconstructs the
model's raw margin output to within 4.5e-6. Every explanation surfaces the
top 5 risk-increasing and top 5 risk-decreasing features for a given
applicant, in log-odds units, with an explicit non-causal framing attached
to every response: these describe model behavior, not real-world causation.

## How does the inference engine work?

`src/inference/` (Phase 8A): `model_lock.py` loads the exact locked
pipeline artifact and verifies it against the Phase 6 manifest on model
type, feature count, excluded columns, hyperparameters, and threshold,
raising a hard error rather than silently substituting a model on any
mismatch. `schema.py` validates applicant records (122 required feature
keys, forbidden `target`/`is_train`, type/value checks grounded in Phase
2's own documented validation rules). `risk_bands.py` reuses Phase 7's
`threshold_anchored_3band` scheme exactly. `explain.py` reuses the Phase 6
SHAP methodology. `predict.py` orchestrates single and batch scoring.

## How does the API work?

`src/api/app.py` (Phase 8B): a FastAPI application that loads the locked
model once at startup and exposes `GET /health`, `POST /predict`, and
`POST /predict/batch` as thin wrappers over `src/inference/`. No model
logic, threshold, or risk-band boundary is defined in the API layer.
Errors map to controlled HTTP responses (422 schema errors, 503 model
unavailable, 500 generic internal error) with no traceback or internal path
ever returned to a client. CORS is configured via an environment variable
for generality, though the project ships no bundled client that needs it.

There is no bundled UI. The API is exercised through the example applicant
payloads in `examples/sample_applicants/` (see the README's "Example
usage" section) — any HTTP client (`curl`, a script, `requests`, Postman,
etc.) can call it the same way.

## Is the application deployed anywhere?

No. FinRisk is published as source code plus a locally runnable API, not as
a hosted service. A Streamlit demo frontend and a Render/Docker deployment
path were built and verified during development, then deliberately removed
before publication so the project stays a focused, reviewable portfolio
repository rather than something requiring ongoing hosting-account
maintenance — see `reports/final/SCOPE_UPDATE.md` for the full rationale.
The backend genuinely only needs 3 small files beyond the source code to
serve predictions (`results/phase_6/final_model_manifest.json`,
`data/interim/feature_selection_decisions.csv`,
`data/interim/phase4_models/final_model_refit_all_train_pipeline.joblib`,
totaling under 1 MB) — the 2.7 GB raw dataset is never needed to run the
API locally, which is what makes `pip install -r requirements.txt` +
`uvicorn src.api.app:app` sufficient with no further setup.

## What are the limitations?

- Raw score is a ranking score, not a calibrated probability.
- Threshold/risk bands were tuned on internal validation only; true
  held-out test operating characteristics are unmeasured and unmeasurable.
- SHAP explanations are non-causal.
- Subgroup stability was reviewed without any fairness/legal/regulatory
  certification — none is claimed.
- The system assumes pre-engineered 122-feature input; it does not build
  features from raw multi-table data in real time.
- No authentication, rate limiting, or production-grade security hardening
  beyond CORS configuration.
- Not deployed anywhere — runs locally only, by design (see
  `reports/final/SCOPE_UPDATE.md`).

## What can and cannot be claimed from this project?

**Can claim:** a complete, leakage-aware ML pipeline from raw relational
data to a served, explainable model; documented internal-validation
performance (ROC-AUC 0.781, PR-AUC 0.277); a locked, reproducible model
artifact with automated drift detection; SHAP-based explainability; a
working, locally runnable FastAPI service with 178 passing tests.

**Cannot claim:** held-out test-set performance (unmeasurable, never
attempted); calibrated probability estimates; a production banking
deployment; a publicly hosted/deployed application; regulatory or fairness
certification; that the model makes or should make real lending decisions;
that any example applicant payload represents a verified real-world
outcome.
