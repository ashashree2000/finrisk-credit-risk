# Phase 6 — Probability Interpretation: Ranking Scores vs. Literal Risk Probabilities

## Question

Should the locked final model's output (`predicted_probability`) be
interpreted as (A) a risk-*ranking* score, useful for ordering applicants
by relative risk, or (B) a literal estimated probability of repayment
difficulty?

## Evidence, reused from Phase 5 (not re-fit here — no new calibration
fitting was performed in Phase 6; this section synthesizes the already-
audited Phase 5 results rather than duplicating them)

Phase 5's Experiment 13 fit `CalibratedClassifierCV` (sigmoid and
isotonic, `cv=5`) strictly on the 246,008-row internal training split,
scored strictly once on the 61,503-row internal validation split, and
was independently re-verified during the Phase 5 audit (recomputed Brier
scores from the cached prediction files matched the reported values
exactly; the calibrator never touched validation rows during fitting).
Results (candidate 0 = the locked final model's hyperparameters):

| | Mean predicted probability | Brier score |
|---|---|---|
| Raw weighted XGBoost (uncalibrated) | 0.371 | 0.172588 |
| Sigmoid-calibrated | ~0.081 | 0.066229 |
| Isotonic-calibrated | ~0.081 | 0.065993 |
| Actual validation base rate | 0.0807 | — |
| Constant base-rate predictor | 0.0807 | 0.074211 (= p·(1−p)) |

## Interpretation

**A — the locked model's raw probability output should be treated as a
risk-ranking score, not a literal probability.** The raw model's mean
predicted probability (0.371) is roughly 4.6× the true base rate
(0.0807) — a direct, mechanical consequence of `scale_pos_weight`
(11.3872) reweighting the training loss, which shifts the fitted
probability distribution upward without necessarily preserving literal
probability meaning. This is not a defect in the model's ranking ability
(ROC-AUC 0.7808 is unaffected by this shift, since ROC-AUC depends only
on rank order) — it is a byproduct of the imbalance-handling strategy
chosen specifically because it produces a usable operating threshold
(Phase 4 Experiment 9, reconfirmed by Phase 5 Experiment 12).

**Calibration (isotonic, from Phase 5) does successfully produce
probabilities that are genuinely usable as literal risk estimates** — the
calibrated mean (0.081) closely tracks the true base rate, and calibrated
Brier score (0.065993) sits below the constant-base-rate floor (0.074211),
indicating retained discriminative value alongside improved calibration.
However, per the Phase 5 audit, the accompanying small ROC-AUC/PR-AUC
increases after calibration are confounded with `CalibratedClassifierCV`'s
internal 5-fold ensemble-averaging and cannot be cleanly attributed to
calibration alone — meaning the calibrated variant is not a drop-in
replacement verified to be at least as good at ranking; it is a
differently-constructed model (an averaged ensemble) whose ranking
quality was not independently re-verified outside that confound.

## Decision for Phase 6

**No calibrator is fit or adopted in Phase 6.** This is consistent with
Phase 5's original scope decision and the explicit Phase 6 instruction
not to reopen model-selection decisions or fit a calibrator using held-out
test data (which in any case has no labels to calibrate against or
validate calibration quality on). The locked final model's output should
be documented and used as **a risk-ranking score (interpretation A)** for
any purpose that depends on relative ordering (e.g., threshold-based
classification, as already implemented at 0.65) — it should **not** be
read as "applicant X has an N% chance of repayment difficulty" without
first applying the isotonic calibration documented in Phase 5, which
remains an available, evidenced, but unadopted option.

## Recommendation carried forward

If a future phase requires literal probability estimates (e.g., for
expected-loss calculations that multiply probability × exposure), the
isotonic-calibrated variant from Phase 5 (`calibrated_0_isotonic`) is the
best-evidenced starting point, with the caveat above documented alongside
it — not a new experiment, but adoption of an already-produced, already-
audited artifact after explicit review. This is stated as a limitation,
not resolved in Phase 6.
