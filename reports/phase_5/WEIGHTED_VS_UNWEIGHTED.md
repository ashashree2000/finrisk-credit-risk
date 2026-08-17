# Phase 5 Experiment 12 — Fair Weighted vs. Unweighted XGBoost Comparison

Full machine-readable results: `results/phase_5/weighted_vs_unweighted_comparison.csv`
(38 rows: 19 thresholds x 2 variants), `results/phase_5/weighted_vs_unweighted_summary.json`.
Figure: `figures/phase_5/weighted_vs_unweighted_threshold_sweep.png`. Generated
by `src/models/weighted_vs_unweighted.py`, which performed **zero
retraining** — both variants' validation predictions were already cached
from Phase 4 (`xgboost_baseline` = weighted, `xgboost_imbalance_unweighted`
= unweighted, both `data/interim/phase4_models/`, read-only), confirmed
identical in row count, row order, and labels before comparison
(`tests/test_phase5_models.py::test_weighted_unweighted_comparison_uses_cached_phase4_predictions_only`).

## The question

Phase 4's own report flagged this as an open question: does
`scale_pos_weight` provide a genuine ranking/predictive benefit, or does it
mainly relocate the predicted-probability distribution relative to a fixed
threshold? Phase 4 only compared the two variants at threshold=0.50. This
experiment compares them fairly — across the full threshold range, and
each at its own best operating point.

## Threshold-independent ranking metrics (identical to Phase 4, re-verified here)

| Variant | ROC-AUC | PR-AUC |
|---|---|---|
| Weighted (`scale_pos_weight`=11.3872) | 0.780800 | 0.277417 |
| Unweighted (`scale_pos_weight`=1) | 0.784500 | 0.282713 |
| **Δ (weighted − unweighted)** | **-0.0037** | **-0.0053** |

The unweighted variant has slightly *better* ranking quality on both
threshold-independent measures — a small but consistent gap in favor of
unweighted, confirming Phase 4's own class-imbalance-experiment finding.

## Full threshold sweep — each variant at its own best F1

| Variant | Max-F1 threshold | F1 | Precision | Recall |
|---|---|---|---|---|
| Weighted | 0.65 | 0.3306 | 0.257 | 0.463 |
| Unweighted | **0.20** | **0.3331** | 0.310 | 0.360 |

**This directly answers the question posed by Experiment 12 and by Phase
4's own open question.** Once each variant is allowed its own optimal
threshold (rather than being forced to share 0.50, or the weighted
variant's 0.65), the unweighted model's max F1 (0.3331) is *not worse*
than the weighted model's (0.3306) — in fact marginally higher, by 0.0025,
well within the kind of margin that should be treated as a wash rather
than a confirmed advantage either way (consistent with the ranking-metric
deltas above, which are of a similar small magnitude).

**Conclusion: `scale_pos_weight` does not provide a genuine predictive
(ranking) benefit here — it mainly relocates where the predicted
probability mass sits relative to a fixed threshold.** The unweighted
model, given a properly-chosen low threshold (~0.20, matching its lower,
more calibration-like probability scale), reaches essentially the same
best-case F1 as the weighted model at *its* threshold (0.65) — and does so
from a probability distribution that (per Experiment 13) is much closer to
genuinely calibrated to begin with. This resolves the open question Phase
4 raised but did not test: **yes**, an unweighted XGBoost model with a
custom low threshold matches the weighted model's usable operating
performance while retaining its slightly higher raw ranking quality.

## But the two operating points are not interchangeable

Precision/recall balance differs meaningfully between the two "best F1"
points:

- Weighted @ 0.65: recall 0.463, precision 0.257 — catches more actual
  difficulty cases, at the cost of more false alarms per true positive.
- Unweighted @ 0.20: recall 0.360, precision 0.310 — catches fewer actual
  difficulty cases, but is more often right when it does flag someone.

If a deployment context values **recall** (catching more difficulty
cases) more than precision, the weighted model's best operating point
remains preferable even though overall F1 is statistically indistinguishable
between the two variants — this is a precision/recall tradeoff choice, not
a model-quality difference, and echoes the Phase 4 finding (retained here)
that weighting and threshold selection solve related but distinct
problems. No monetary cost is assumed for either choice.

## Threshold-0.50 behavior (Phase 4's original, narrower comparison — reproduced for continuity)

| Variant | Precision @ 0.50 | Recall @ 0.50 |
|---|---|---|
| Weighted | 0.191 | 0.666 |
| Unweighted | 0.575 | 0.049 |

This is the comparison Phase 4 originally reported and is reproduced here
unchanged — it is what originally suggested weighting "mainly shifts the
distribution" rather than improving ranking, a hypothesis this experiment
has now tested properly across the full threshold range and confirmed.
