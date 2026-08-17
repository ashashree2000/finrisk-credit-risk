# Phase 7 Experiment 19 — Model Interpretation & Risk Score Semantics

This report defines exactly what each layer of the locked FinRisk
model's output means, and — just as importantly — what it does not mean.
No new computation was performed; this synthesizes Phase 6's SHAP
findings and Experiments 15–17's results into a single reference.

## The four output layers

### 1. XGBoost raw score (`predict_proba` output of the locked, weighted model)

**What it is**: a number between 0 and 1 produced by the locked XGBoost
model (122 features, `scale_pos_weight`≈11.39, hyperparameters as in
`results/phase_6/MODEL_LOCK.json`).

**What it means**: a **risk-ranking score**. Applicants with a higher raw
score are, on average, more likely to experience repayment difficulty
than applicants with a lower raw score (validation ROC-AUC 0.7808 — the
model correctly orders a randomly chosen difficulty/no-difficulty pair
78.08% of the time). The monotonic event-rate gradient found in
Experiment 16 (0.96% in the lowest decile to 29.74% in the highest) is
direct evidence this ordering carries real information.

**What it does NOT mean**: a literal probability. The mean raw score on
the validation set (0.371) is roughly 4.6× the true observed event rate
(0.0807) — `scale_pos_weight`, which was needed to make the model usable
at a sensible classification threshold, inflates the raw score well above
its literal-probability meaning. **A raw score of 0.37 does not mean "a
37% chance of repayment difficulty."**

### 2. Calibrated probability (isotonic-calibrated variant, Phase 5, NOT adopted for the locked model)

**What it is**: the same underlying model's scores, post-processed by an
isotonic regression fit on internal training folds only
(`results/phase_5/calibration_results.csv`, `candidate_0`, `isotonic`).

**What it means, if adopted**: a probability estimate whose mean (0.081)
closely matches the true observed base rate (0.0807), with a Brier score
(0.0660) below the constant-base-rate floor (0.0742) — evidence of
genuine calibration quality, not mere compression toward the mean.

**What it does NOT mean, even if adopted**: it does not mean the
calibrated model ranks applicants any better than the raw model — the
small ROC-AUC/PR-AUC differences observed are confounded with
`CalibratedClassifierCV`'s internal ensemble-averaging (Experiment 15,
preserving the Phase 5 finding) and are not attributed to calibration.

**Current status**: **not adopted**. This layer exists as documented,
evidenced, available infrastructure — not as part of the locked model's
current output.

### 3. Binary classification at threshold 0.65

**What it is**: `predicted_class = 1 if raw_score >= 0.65 else 0`.

**What it means**: this specific threshold was chosen because it
maximizes F1 (the harmonic mean of precision and recall) on the raw
score's distribution, evaluated on the internal validation set
(Phase 4). At this threshold: precision 25.7% (of applicants flagged,
about 1 in 4 genuinely experience difficulty), recall 46.3% (about
46% of applicants who genuinely experience difficulty are caught), and
14.5% of the population is flagged.

**What it does NOT mean**: it is not a threshold discovered to be
optimal in any business-cost sense (no monetary cost of a false positive
vs. false negative has been established — Experiment 17), and it is
**not portable to any other probability scale** — applying 0.65 to the
sigmoid-calibrated variant produces literally zero positive
classifications anywhere in the validation set (Experiment 15), and to
the isotonic-calibrated variant it produces a 0.5% recall. **0.65 is
meaningful only for the raw, weighted XGBoost score it was derived from.**

### 4. Risk band (Experiment 16, descriptive construct, not adopted as an operational label)

**What it is**: a grouping of applicants by raw score into bands
(quintile, decile, or the threshold-anchored Low/Medium/High scheme),
each with a distinct, monotonically increasing observed event rate.

**What it means**: applicants in a higher band have a measurably higher
observed rate of repayment difficulty in the validation population than
applicants in a lower band (e.g., High band: 25.7% observed rate vs. Low
band: 2.3%). This is a genuine, measured, monotonic stratification.

**What it does NOT mean**: risk bands are **not** approval/rejection
categories, not a creditworthiness determination, not a statement of
financial safety, and not a legal or regulatory compliance
classification. No band name used in this project ("Low," "Medium,"
"High," decile labels) should be read as anything beyond a relative
model-score grouping with an associated observed historical event rate in
this specific validation population.

## Global feature-reliance summary (from Phase 6 SHAP, not recomputed here)

The model relies most heavily on: **`ext_source_mean`** (by a wide
margin — the single most consistent finding across this entire project,
confirmed by three independent methods: Phase 3 univariate analysis,
Phase 4 multivariate importance, and Phase 6 SHAP), followed by the
individual external credit-bureau scores (`ext_source_1/2/3`),
loan-structuring ratios (`credit_to_goods_ratio`, `annuity_to_credit_ratio`),
installment repayment history (`inst_late_payment_ratio`,
`inst_total_paid`), bureau debt ratios (`bureau_debt_to_credit_ratio`),
and previous-application refusal behavior (`prev_refusal_rate`).

**Framing discipline, stated explicitly and applied consistently**: these
findings are described as **"the model relies strongly on
`ext_source_mean`,"** never as **"`ext_source_mean` causes repayment
difficulty."** SHAP values decompose *this model's* predictions; they
are not evidence of real-world causation, and no statement in this report
or any other Phase 7 report asserts one.

## One-page summary table

| Layer | Range/scale | Literal probability? | Ranking-valid? | Adopted? |
|---|---|---|---|---|
| Raw XGBoost score | 0–0.97, mean 0.371 | No (inflated ~4.6x) | Yes (ROC-AUC 0.781) | **Yes — current locked output** |
| Isotonic-calibrated probability | 0–0.99, mean 0.081 | Yes (evidenced) | Not independently re-verified (confound) | No |
| Sigmoid-calibrated probability | 0–0.50, mean 0.081 | Yes (evidenced) | Not independently re-verified (confound) | No |
| Binary classification @ 0.65 | {0,1} | N/A | N/A (derived from raw score only) | **Yes — current locked decision rule** |
| Risk band (Low/Medium/High or quintile/decile) | categorical | No (descriptive grouping) | Yes (monotonic event rate) | No — descriptive only, not operationalized |
