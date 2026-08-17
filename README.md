# FinRisk — Credit Risk Prediction & Financial Behaviour Analytics

An end-to-end, interview-oriented machine learning project: a relational
data pipeline, SQL feature engineering, rigorous leakage-aware modeling, a
locked and explainable XGBoost model, and a FastAPI inference service —
built in validated, auditable phases on the public
[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)
Kaggle dataset.

## 1. Overview

FinRisk predicts loan-repayment difficulty from application-time data plus
engineered features summarizing an applicant's credit bureau history, prior
loans with the lender, POS/cash loan history, credit card behavior, and
installment payment history. It ships as a small, coherent system: a
PostgreSQL-ready SQL feature pipeline, a locked XGBoost model with SHAP
explanations, and a REST API that serves risk scores, classifications,
risk bands, and explanations for a given applicant record.

A browser-based demo/dashboard was prototyped early in the project and was
deliberately **not** carried into the final scope — see
`reports/final/SCOPE_UPDATE.md` for why. The finished, published project is
the model, the inference engine, and the API, exercised through example
applicant payloads (`examples/sample_applicants/`) rather than a UI.

> **Disclaimer:** FinRisk provides a model-based risk assessment intended
> for analytical and decision-support purposes. It does not make or
> recommend lending decisions, does not assess creditworthiness, and its
> risk score is not a calibrated probability of default.

## 2. Problem statement

Given an applicant's data at loan-application time plus their historical
credit and repayment behavior, predict the likelihood that the applicant
will experience significant repayment difficulty (`TARGET = 1`) versus not
(`TARGET = 0`). The target is heavily imbalanced: **8.07%** of labeled
applicants have `TARGET = 1`.

## 3. Dataset

Home Credit Default Risk (Kaggle), 8 relational tables (~58.5M rows total):
application-level data, `bureau`/`bureau_balance` (other lenders' credit
history), `previous_application` (this lender's prior applications),
`POS_CASH_balance`, `credit_card_balance`, and `installments_payments`.
307,511 labeled applicants (used for training/validation) and 48,744
held-out applicants whose `TARGET` was never released by Kaggle. The raw
dataset is **not included in this repository** (large, and redistribution
is governed by Kaggle's competition terms) — see `data/README.md` for how
to download it yourself.

## 4. Methodology

Built in validated phases, each with a written report and a
machine-readable checkpoint (`logs/PROJECT_STATE.json`):

1. **Data audit** — schema verification, table relationships, leakage
   screening (`reports/phase_1/`).
2. **SQL feature engineering** — a modular, leakage-aware SQL pipeline
   producing the 122-feature modeling table (`reports/phase_2/`).
3. **EDA** — univariate/bivariate analysis, missingness, target relationships
   (`reports/phase_3/`).
4. **Modeling** — 4 baseline model families, threshold analysis, feature
   importance, redundancy/outlier/imbalance ablations, calibration, error
   analysis, final model selection and refit (`reports/phase_4/`).
5. **Hyperparameter search + weighted-vs-unweighted + calibration audit**
   (`reports/phase_5/`).
6. **Final validation, held-out test evaluation, SHAP interpretation, error
   & subgroup analysis, model manifest/lock** (`reports/phase_6/`).
7. **Decision-readiness** — calibration decision, risk-band design,
   threshold/operating-point analysis, subgroup stability review
   (`reports/phase_7/`).
8. **8A: locked inference engine** (`src/inference/`) — schema-validated,
   deterministic applicant scoring around the locked model
   (`reports/phase_8/`).
   **8B: FastAPI serving layer** (`src/api/`) — a thin HTTP wrapper over
   Phase 8A (`reports/phase_8B/`).
9. **Final scope decision** — a demo frontend and cloud deployment were
   prototyped, then deliberately removed to keep the published project
   focused on the model + API (`reports/final/`).

## 5. Model

- **Algorithm:** XGBoost binary classifier inside a scikit-learn
  preprocessing `Pipeline` (imputation, scaling, categorical encoding).
- **Features:** 122 engineered features (114 numeric, 8 categorical).
- **Hyperparameters:** `n_estimators=300, max_depth=5, learning_rate=0.08,
  subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
  gamma=0.0`, class imbalance handled via `scale_pos_weight≈11.39`,
  `random_seed=42`.
- **Selection:** chosen from 4 model families (logistic regression, decision
  tree, random forest, XGBoost) and multiple ablations on 246,008
  internal-training rows / 61,503 internal-validation rows, then refit on
  all 307,511 labeled rows for production use (`final_model_refit_all_train`).
- **Classification threshold:** **0.65**, selected by maximum F1 on a
  19-point internal-validation threshold sweep.
- The model, its hyperparameters, feature list, preprocessing, and threshold
  are **locked** as of Phase 4/6 — nothing downstream (Phase 7, 8A, or 8B)
  retrains, tunes, recalibrates, or modifies them.

## 6. Key results (internal validation only — see Limitations)

| Metric | Value |
|---|---|
| ROC-AUC | 0.781 |
| PR-AUC | 0.277 |
| Precision @ threshold 0.65 | 0.257 |
| Recall @ threshold 0.65 | 0.463 |
| F1 @ threshold 0.65 | 0.331 |
| Accuracy @ threshold 0.65 | 0.849 |

Source: `results/phase_4/model_comparison.csv`,
`results/phase_7/threshold_operating_points.csv`. **These are internal
validation-set metrics.** The Home Credit competition never released
`TARGET` for the 48,744-row held-out test set, so held-out test performance
**cannot be measured and is not claimed anywhere in this project** —
verified and re-verified in every phase from 4 through 8B.

Calibration was investigated (Phase 5, Phase 7) and **not adopted**: the raw
XGBoost output is reported as a **risk-ranking score**, never as a
calibrated probability.

## 7. Explainability

Global and per-applicant explanations use `shap.TreeExplainer` (exact,
additive decomposition for tree ensembles — verified in Phase 6 to
reconstruct the model's raw margin output to within 4.5e-6). Every
explanation is presented as a description of *model behavior* — "this
feature contributed positively/negatively to the model's risk score" —
never as a causal claim about the applicant.

## 8. Risk scoring

- `risk_score`: the locked model's raw `predict_proba` output, explicitly
  typed `score_type = "raw_xgboost_risk_score"` — never called a
  probability.
- `threshold = 0.65`: the locked classification boundary (see Model above).
- Risk bands (Phase 7's `threshold_anchored_3band` scheme, reused unchanged
  by the API):

  | Band | Score range |
  |---|---|
  | Low model-risk band | `< 0.30` |
  | Medium model-risk band | `0.30 – < 0.65` |
  | High model-risk band | `>= 0.65` |

  Never labeled "approved," "rejected," "safe," or "creditworthy."

## 9. Architecture

```
Client (curl / script / any HTTP caller)
   |
   v
FastAPI  (src/api/app.py)
   |
   v
Locked inference layer  (src/inference/)
   |
   v
Preprocessing + XGBoost pipeline  (locked, Phase 4/6)
   |
   v
risk score / classification / risk band / SHAP explanation
```

`src/inference/` (Phase 8A) is the single source of truth for model
loading, input validation, scoring, classification, risk bands, and
explanations. `src/api/app.py` (Phase 8B) is a thin FastAPI wrapper around
it — no model logic lives in the API layer. The project exposes this as a
**REST API only**; there is no bundled UI. `examples/sample_applicants/`
contains ready-to-use example payloads for trying the API immediately.

## 10. API

FastAPI backend (`src/api/app.py`), interactive docs at `/docs` once
running.

| Endpoint | Description |
|---|---|
| `GET /health` | Service/model status (name, version, feature count, threshold, score type). Never runs inference. |
| `POST /predict?explain=true\|false` | Score one applicant (122 required feature keys + optional `sk_id_curr`). |
| `POST /predict/batch?explain=true\|false` | Score a list of applicants; preserves order, fails fast on the first malformed record. |

`target`/`is_train` (and case variants) are rejected outright as forbidden
input fields — they can never reach the model. Full response schema:
`results/phase_8/inference_output_schema.json`.

## 11. Local setup

```bash
git clone <your-repo-url>
cd FinRisk
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # defaults work for local dev as-is
```

The backend only needs `results/phase_6/final_model_manifest.json`,
`data/interim/feature_selection_decisions.csv`, and
`data/interim/phase4_models/final_model_refit_all_train_pipeline.joblib` —
all three are included in this repository, so **the API works without
downloading the raw dataset.** The raw dataset is only needed to reproduce
Phases 1–7 from scratch (see `data/README.md`). A smaller,
API-only dependency set is available in `requirements-api.txt`.

## 12. Running the API

```bash
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
# then: curl http://localhost:8000/health
```

## 13. Example usage

```bash
curl -X POST "http://localhost:8000/predict?explain=false" \
  -H "Content-Type: application/json" \
  -d @examples/sample_applicants/medium_risk.json
```

```json
{
  "model": "FinRisk locked XGBoost credit-risk model",
  "model_version": "finrisk-xgboost-locked-c730fc118717",
  "sk_id_curr": "DEMO-MED-001",
  "score_type": "raw_xgboost_risk_score",
  "risk_score": 0.446914,
  "threshold": 0.65,
  "classification": "model predicts lower likelihood of repayment difficulty",
  "risk_band": "Medium model-risk band",
  "...": "..."
}
```

Two more example payloads (`low_risk.json`, `high_risk.json`) are in
`examples/sample_applicants/` — see that folder's `README.md` for what they
are and how they were selected.

## 14. Testing

```bash
python -m pytest tests/ -q
```

178 tests passing across model/inference/API correctness, prior-phase
artifact immutability, and end-to-end example-payload scoring.

## 15. Limitations

- The raw score is a **ranking score, not a calibrated probability**
  (investigated and explicitly not adopted — Phase 5/7).
- The 0.65 threshold and risk-band boundaries were tuned on internal
  validation data only; **held-out test performance cannot be measured**
  (Kaggle never released those labels).
- SHAP explanations describe model behavior, not causal reality.
- Subgroup stability was reviewed (Phase 7) without making any fairness,
  legal, or regulatory claim — none is made here either.
- The API's applicant input assumes the 122 features are already
  engineered; it does not implement a raw-data-to-features pipeline.
- No authentication, rate limiting, or production security hardening beyond
  basic CORS configuration — this is a portfolio project, not a production
  banking system, and it is not deployed to any public host.

## 16. Disclaimer

FinRisk provides a model-based risk assessment intended for analytical and
decision-support purposes. It does not make or recommend lending decisions.
It is not a certified, audited, or regulated credit-scoring system, and
nothing in this repository should be interpreted as investment, credit, or
legal advice.

## 17. Future work

A browser-based demo UI and cloud deployment were prototyped and
deliberately excluded from the final published scope (see
`reports/final/SCOPE_UPDATE.md`); either could be revisited later.
Authentication/authorization, rate limiting, HTTPS/TLS at the application
layer, CI/CD, monitoring, and a raw-data-to-122-feature real-time
engineering pipeline are all out of scope for this project as it stands.

## 18. Project structure

```
data/                raw (gitignored) / interim (mostly gitignored) / processed data
database/            PostgreSQL schema, indexes, constraints, feature SQL
src/                 ingestion, validation, preprocessing, features, models, inference, api
examples/            sample applicant payloads for trying the API
notebooks/           exploration and analysis
tests/               unit + integration tests (178 passing)
reports/             phase-by-phase written reports, including reports/final/
logs/                execution logs and machine-readable project state
config/              configuration (config.yaml)
```

## License

MIT — see `LICENSE`.
