# FinRisk — Resume Readiness

## One-line project description

FinRisk: an end-to-end credit-risk ML system (SQL feature engineering →
XGBoost model → SHAP explainability → FastAPI inference service) built on
the Home Credit Default Risk dataset, with a locked, auditable model and a
working REST API.

## Resume bullets (2–3)

- Built FinRisk, an end-to-end credit-risk prediction system on the Home
  Credit Default Risk dataset (307K+ applicants, 122 engineered features
  from 8 relational tables), reaching 0.781 ROC-AUC / 0.277 PR-AUC on
  internal validation with a locked, reproducible XGBoost pipeline.
- Designed a leakage-aware SQL feature-engineering pipeline and a
  checkpoint-verified modeling workflow (baseline comparison,
  hyperparameter search, calibration analysis, SHAP-based global/local
  explainability, subgroup stability review) with 178 automated tests.
- Shipped a FastAPI inference service with schema-validated input,
  model-lock verification (hard-fails rather than silently substituting an
  unverified model), risk-band classification, and SHAP-based explanations
  — a genuinely thin API layer with no model logic duplicated in it.

## Technical skills demonstrated

Python, pandas, scikit-learn, XGBoost, SHAP, SQL (PostgreSQL schema design
and feature SQL), FastAPI, Pydantic-based validation, pytest (unit +
integration testing), REST API design, model governance (artifact
locking/versioning, drift detection), data leakage analysis,
class-imbalance handling, threshold/calibration analysis, technical
writing/documentation discipline.

## Architecture description

A relational Kaggle dataset is transformed by a modular SQL feature
pipeline into a 122-feature modeling table. A locked XGBoost model
(scikit-learn `Pipeline`) is loaded by a verification layer that hard-fails
rather than silently substituting an unverified model. A FastAPI service
wraps that inference layer with schema validation, risk-band assignment,
and SHAP explanations, exposed as `GET /health`, `POST /predict`, and
`POST /predict/batch`. Any HTTP client can call it directly — the project
ships example applicant payloads rather than a bundled UI, and is not
deployed to a public host.

## Interview explanation

### 30-second explanation

"FinRisk predicts credit-repayment risk from the Home Credit Kaggle
dataset. I built the full pipeline — SQL feature engineering from 8
relational tables, model selection and tuning, SHAP explainability — then
locked the final model and wrapped it in a FastAPI service, so it's
actually usable through a real API, not just a notebook."

### 2-minute explanation

"The dataset has application data plus four other tables of historical
credit and payment behavior — I engineered 122 features from those with a
SQL pipeline, explicitly screening for label leakage. I compared four model
families and picked XGBoost based on validation ROC-AUC and PR-AUC, then
ran a documented hyperparameter search and looked at calibration — but
decided *not* to calibrate the output, because it would've broken the
model's ranking behavior for a marginal, unverified benefit, so I report it
honestly as a raw risk score rather than a probability. I picked a
classification threshold by maximizing F1 on validation data, then locked
the whole model: hyperparameters, feature list, preprocessing, threshold,
all frozen and version-fingerprinted. On top of that I built an inference
layer with strict input validation and SHAP explanations, wrapped in a
FastAPI service you can call with a single curl command against one of the
example applicant payloads I included. The whole thing has 178 passing
tests, including tests that verify earlier phases' artifacts never
silently changed."

### 5-minute deep-dive explanation

"The core challenge with this dataset is heavy class imbalance — about 8%
positive rate — and a real risk of accidentally leaking the label through
engineered features (e.g., anything derived from post-application
behavior). I handled leakage by being disciplined about which raw columns
and derived features are allowed into the model, and documented that
reasoning in the SQL feature-engineering phase.

For modeling, I didn't jump straight to XGBoost — I ran four model families
side by side under identical splits, and XGBoost won on both ROC-AUC (0.78)
and PR-AUC (0.28, versus a queue-rate-adjacent baseline). I did a
hyperparameter search and, separately, investigated whether to calibrate
the output. Calibration looked appealing on paper, but a paired comparison
showed it didn't reliably improve ranking quality and would've required
re-deriving the operating threshold — so I made the deliberate call to keep
the raw XGBoost score and clearly label it as a ranking score, not a
probability. That's a call I can defend in an interview: I'd rather ship an
honestly-labeled ranking score than a falsely-precise 'probability.'

I picked the classification threshold (0.65) by maximizing F1 on held-out
internal validation data — never on the true Kaggle test set, because
Kaggle never released those labels. That's a hard constraint I respected
throughout: I never fabricated test-set metrics, and every report in this
project says explicitly 'this is validation performance, not test
performance.'

Once the model was locked, I built an inference layer that treats the model
as an immutable artifact: it loads the pipeline, cross-checks it against a
recorded manifest (hyperparameters, feature list, threshold), and refuses
to proceed — loudly, not silently — if anything doesn't match. On top of
that sits a FastAPI service that's a genuinely thin wrapper: no model logic
lives in the API layer, so it's easy to reason about and easy to test in
isolation. I explain individual predictions using SHAP's exact tree
explainer, always with non-causal language, because a SHAP contribution
tells you what the model relied on, not why something would happen in
reality.

I actually prototyped a Streamlit demo and a cloud deployment for this
project at one point, and then deliberately pulled both back out before
publishing — I decided the strongest version of this portfolio piece was a
clean, focused API and codebase someone could clone and run in two
commands, not a hosted app I'd have to keep maintaining. That's a decision
I can also explain and defend, not something I'd hide. Everything is
covered by 178 automated tests, and I re-verify at every phase boundary
that earlier artifacts — the model file, the validation metrics, the
risk-band definitions — haven't silently drifted."

## What NOT to claim (guardrails)

Do not claim: production banking deployment, a publicly hosted/deployed
application, regulatory compliance, fairness certification, calibrated
probabilities, that the model makes real lending decisions, or any
test-set performance number (it does not exist and was never computed).
