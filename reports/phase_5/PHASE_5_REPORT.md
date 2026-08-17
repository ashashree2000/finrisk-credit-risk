# FinRisk — Phase 5 Report: Model Optimization, Calibration & Operating-Point Validation

## 1. Objective and scope

Phase 5 investigated whether the Phase 4 XGBoost baseline (full 122
features, computed `scale_pos_weight`, validation ROC-AUC=0.7808,
PR-AUC=0.2774, threshold=0.65) could be genuinely improved, whether class
weighting is actually earning its keep, whether predicted probabilities
can be made more trustworthy through calibration, and how the model
behaves across the full range of decision thresholds — without touching
the held-out test set, without leakage, and without silently promoting
any new model or threshold. Four experiments were run, in the required
order: 11 (hyperparameter search), 12 (weighted vs. unweighted), 13
(calibration), 14 (operating-point analysis).

Full detail for each experiment: `HYPERPARAMETER_SEARCH.md`,
`WEIGHTED_VS_UNWEIGHTED.md`, `CALIBRATION_ANALYSIS.md`,
`OPERATING_POINT_ANALYSIS.md`. This report synthesizes the findings.

## 2. Best XGBoost configuration found

A 16-candidate budgeted random search (candidate 0 = exact Phase 4
baseline; candidates 1-15 sampled from a fixed discrete grid,
`RandomState(42)`) found one candidate — **candidate 15**
(`max_depth=6, learning_rate=0.03, n_estimators=500, subsample=0.8,
colsample_bytree=0.6, min_child_weight=10, reg_lambda=2.0, gamma=0.1`) —
whose point-estimate PR-AUC (0.280542) exceeds the baseline (0.277417) by
+0.003125, crossing the project's 0.003 mechanical decision-aid
threshold. A proper paired stratified bootstrap significance test (2000
resamples) found this improvement is **marginal, not robust**: the 95%
confidence interval for the PR-AUC delta barely excludes zero at its
lower edge ([-0.0001, +0.0063]), and the companion ROC-AUC delta is not
statistically distinguishable from zero at all. Because candidate 15 was
selected as the best of 15 randomly sampled candidates — a setting that
mechanically inflates the observed best value even if no configuration is
truly better — this result does not meet the bar for a confirmed
improvement.

## 3. Baseline vs. tuned performance

| | ROC-AUC | PR-AUC |
|---|---|---|
| Phase 4 baseline (candidate 0) | 0.780800 | 0.277417 |
| Best tuned candidate (candidate 15) | 0.781498 | 0.280542 |
| Delta | +0.000698 (not significant) | +0.003125 (marginal, CI barely excludes 0) |

**No hyperparameter configuration tested produced a confirmed
improvement over the Phase 4 baseline.** Per the explicit Phase 5
authorization, no new model was forced into adoption on this basis.

## 4. Weighted vs. unweighted comparison after threshold optimization

Once each variant is scored at its own best-F1 threshold rather than a
shared or borrowed one:

| Variant | Best threshold | Max F1 | Precision | Recall |
|---|---|---|---|---|
| Weighted (`scale_pos_weight`=11.3872) | 0.65 | 0.3306 | 0.257 | 0.463 |
| Unweighted (`scale_pos_weight`=1) | 0.20 | 0.3331 | 0.310 | 0.360 |

The unweighted variant's max F1 is marginally *higher*, and its
threshold-independent ranking metrics (ROC-AUC 0.7845 vs. 0.7808; PR-AUC
0.2827 vs. 0.2774) are also slightly better. **`scale_pos_weight` does
not provide a genuine ranking benefit** — it mainly relocates the
predicted-probability distribution relative to a fixed threshold. This
resolves the open question raised in Phase 4's own class-imbalance
experiment. It does, however, produce a real precision/recall tradeoff
difference at each model's respective best operating point: the weighted
model trades precision for meaningfully higher recall (0.463 vs. 0.360),
which may still be the operationally preferable choice depending on
whether catching more difficulty cases is valued over fewer false alarms.

## 5. Calibration results

Both sigmoid (Platt) and isotonic calibration were applied to candidate 0
and candidate 15 using a verified leakage-safe protocol
(`CalibratedClassifierCV(cv=5)` fit only on the 246,008-row internal
training split; validation used strictly for scoring). Results:

| Candidate | Method | Brier (uncal.) | Brier (cal.) | Improvement |
|---|---|---|---|---|
| 0 | sigmoid | 0.172588 | 0.066229 | 0.106359 |
| 0 | isotonic | 0.172588 | 0.065993 | 0.106595 |
| 15 | sigmoid | 0.169851 | 0.066232 | 0.103619 |
| 15 | isotonic | 0.169851 | 0.066009 | 0.103842 |

This is a **genuine, substantial improvement** — calibrated Brier scores
fall below the base-rate-only floor (~0.0741), meaning calibration
retains discriminative information while meaningfully improving
probability accuracy. Isotonic is marginally better than sigmoid for both
candidates. A caveat: the small accompanying ROC-AUC/PR-AUC increases
observed post-calibration are confounded with `CalibratedClassifierCV`'s
internal 5-fold ensemble-averaging effect and should not be read as
evidence that calibration itself improves ranking quality — only the
Brier score improvement is cleanly attributable to calibration.
Recalibration was **not adopted** in this phase; Experiment 13 was
measurement only, per the authorization.

## 6. Recommended operating threshold

**0.65 should be retained as the operating threshold only if the current
weighted XGBoost baseline (or the similarly-scaled candidate 15) remains
the deployed model.** Experiment 14 found threshold 0.65 is
model-probability-scale-specific: applying it to the unweighted or
isotonic-calibrated variants collapses recall to near zero (0.0115 and
0.0054 respectively), because those models' probabilities are not shifted
upward by `scale_pos_weight` and sit on a much lower, more genuinely
calibrated scale. If any variant other than the current weighted baseline
is ever adopted, its operating threshold must be re-derived from that
variant's own threshold sweep — 0.65 does not transfer.

## 7. Whether 0.65 should be retained

**Yes, conditionally** — retained for the current reference model
(weighted XGBoost baseline), as no Phase 5 evidence justified changing
either the model or its threshold. It is not a universal constant; it is
tied to this specific model's probability distribution.

## 8. Whether the final model should remain the Phase 4 model

**Yes.** No experiment in Phase 5 produced evidence strong enough, under
the project's own pre-specified bar (a statistically robust improvement,
not merely crossing the 0.003 mechanical PR-AUC delta), to justify
replacing the Phase 4 XGBoost baseline. The Phase 4 model (full 122
features, computed `scale_pos_weight`, threshold 0.65) remains the
reference model. No final refit was performed and no new held-out test
predictions were generated in Phase 5 — `results/phase_4/final_test_predictions.csv`
is unchanged (byte-identical, checksum-verified).

## 9. Unresolved limitations

- Experiment 11 was a budgeted 16-candidate random search, not an
  exhaustive grid (full grid: 32,400 combinations) — the marginal
  candidate_15 result should not be read as "the best possible XGBoost
  configuration," only as "the best found within this budget."
- Candidate 15's selection is subject to a multiple-comparisons /
  selection-bias effect (best of 15 random draws); the bootstrap test
  partially addresses this but a fully rigorous treatment would use
  nested cross-validation.
- Experiment 13's ROC-AUC/PR-AUC changes post-calibration are confounded
  with `CalibratedClassifierCV`'s internal ensembling and cannot be
  cleanly attributed to calibration alone.
- No monetary cost model exists for false positives vs. false negatives;
  threshold selection throughout Phase 4 and Phase 5 remains a statistical
  (max-F1), not business-validated, choice.
- The weighted-vs-unweighted precision/recall tradeoff (Section 4) is a
  genuine business decision that Phase 5 surfaces but does not resolve —
  it depends on stakeholder priorities not available to this analysis.

## 10. Recommendation for the next phase

No further model changes are recommended based on Phase 5 evidence alone.
If a future phase proceeds, two well-evidenced, non-adopted findings are
available for explicit stakeholder review: (a) isotonic calibration of
the Phase 4 baseline, which produces a substantial, genuine Brier score
improvement and may be valuable if literal risk probabilities (not just
rank-ordering) are needed downstream; and (b) candidate_15's marginal
hyperparameter improvement, which is not strong enough alone to adopt but
could be revisited with a more rigorous search (cross-validated, larger
budget) if development resources are available. Per the explicit
instruction, this report stops here — no API, UI, deployment, or Phase 6
work is initiated.
