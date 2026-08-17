# Phase 7 Experiment 20 — Decision-Readiness Report

Full machine-readable version: `results/phase_7/decision_readiness.json`.

### What is the model good at?

Ranking applicants by relative repayment-difficulty risk across 122
features spanning application data, bureau history, previous
applications, POS/CASH history, credit-card history, and installment
behavior. Validation ROC-AUC 0.7808, PR-AUC 0.2774. Risk-band analysis
(Experiment 16) shows a monotonic, roughly 31× observed-event-rate
gradient from the lowest to the highest score decile.

### What evidence supports the model?

A 4-model comparison (Phase 4) where XGBoost outperformed Logistic
Regression, Decision Tree, and Random Forest; a 16-candidate budgeted
hyperparameter search (Phase 5) that found no statistically robust
improvement over the current configuration; a weighted-vs-unweighted
comparison (Phase 5) resolving that `scale_pos_weight` mainly relocates
the probability distribution rather than improving ranking; two
independent reproducibility checks (Phase 6) confirming the locked
model's held-out test predictions are stable across an xgboost version
upgrade; global SHAP interpretation (Phase 6) confirming predictions are
driven by domain-plausible features; and 47/47 automated tests passing
as of Phase 6, extended further in Phase 7.

### What does the model actually predict?

A raw score between 0 and 1 — **not a literal probability** — estimating
an applicant's relative likelihood of `TARGET=1` (repayment difficulty)
given their 122-feature profile. Full four-layer breakdown (raw score,
calibrated probability, binary classification, risk band):
`reports/phase_7/MODEL_INTERPRETATION_FRAMEWORK.md`.

### What does the 0.65 threshold mean?

The score value that maximizes F1 on the locked model's own internal-
validation threshold sweep — precision 25.7%, recall 46.3%, 14.5% of the
population classified positive at this point. It is a statistical
balance point, not a business-cost-optimized boundary; no monetary cost
of a false positive vs. a false negative has been established anywhere
in this project (Experiment 17).

### Should probabilities be interpreted literally?

**Not the locked model's raw output.** Its mean predicted probability
(0.371) is roughly 4.6× the true validation base rate (0.0807), a direct
effect of `scale_pos_weight`. It should be read as a ranking score. The
Phase 5 isotonic-calibrated variant produces genuinely well-calibrated
probabilities (mean 0.081 vs. true base rate 0.0807, Brier 0.0660 below
the base-rate floor of 0.0742) but is not part of the locked model's
current output.

### Should calibrated probabilities be adopted?

**Not adopted in Phase 7.** Calibration is a separate, optional,
evidenced post-processing layer, distinct from model selection (which is
not reopened). Adoption is recommended only for a future use case that
genuinely requires literal probability interpretation, gated on explicit
review — not automatic. Full detail:
`reports/phase_7/CALIBRATION_DECISION.md`.

### What do the risk bands mean?

Score-based groupings with monotonically increasing observed `TARGET=1`
rates (e.g., threshold-anchored scheme: 2.27% Low, 8.26% Medium, 25.72%
High). They are **descriptive modeling constructs only** — not
approval/rejection categories, not a creditworthiness determination, and
not a legal/regulatory compliance classification. Full detail:
`reports/phase_7/RISK_BANDS.md`.

### What are the major model limitations?

Held-out test-set performance cannot be computed anywhere in this project
(genuinely missing labels — a structural dataset property, re-confirmed,
not re-derived, in Phase 7). All performance figures anywhere in this
project are internal-validation figures. PR-AUC (0.2774) is modest in
absolute terms, reflecting genuine task difficulty at an 8.07% base rate.
Threshold 0.65 does not transfer across differently-scaled model variants.
No monetary cost model exists to validate the threshold against business
outcomes. Statistically stable subgroup differences exist in recall and
false-positive rate, unevaluated against any fairness standard.

### What is known about subgroup behavior?

Stable, statistically well-supported patterns (non-overlapping 95%
confidence intervals) exist across gender, age band, and — to a lesser
extent — education and income band. One subgroup (education: "Academic
degree," n=33, 0 positive cases) is statistically unreliable and excluded
from all conclusions. **No fairness, discrimination, or legal-compliance
conclusion is reached** — this is a statistical stability finding only.
Full detail: `reports/phase_7/SUBGROUP_REVIEW.md`.

### What cannot currently be validated?

True held-out test-set performance; whether validation performance is
optimistic relative to true generalization; whether subgroup differences
constitute unfair or unlawful treatment in any jurisdiction; model
stability under population drift over time (no temporal validation has
been performed in any phase); a business-cost-optimal threshold; and
whether the calibrated variant's small ranking-metric improvement is
genuine or a CV-ensembling artifact.

### What would be required before production use?

A genuinely labeled evaluation population; a monetary/business cost
framework for threshold selection; formal fairness/bias assessment by
qualified domain and legal expertise; an explicit reviewer decision on
calibration adoption; monitoring/drift-detection design; and API/UI/
deployment engineering — none of which are in scope for Phase 7.

## Phase 6 vs. production readiness

**Phase 6 established that the model is reproducible, interpretable, and
internally validated. It did not establish production readiness.** Phase
7 adds calibration guidance, risk-band design, threshold-tradeoff
documentation, and statistically-grounded subgroup findings — it
likewise does **not** establish production readiness. Reaching the end of
Phase 7 is not, by itself, grounds for a deployment decision, and this
report does not recommend one.
