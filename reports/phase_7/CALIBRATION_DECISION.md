# Phase 7 Experiment 15 — Calibration Decision

Full machine-readable output: `results/phase_7/calibration_decision.json`,
`results/phase_7/calibration_comparison_metrics.csv`. Figure:
`figures/phase_7/calibration_comparison.png`. **No retraining was
performed** — this experiment reused Phase 5's cached validation
predictions exclusively (`data/interim/phase4_models/xgboost_baseline_val_predictions.npz`
for the locked model, `data/interim/phase5_models/calibrated_0_{sigmoid,isotonic}_val_predictions.npz`
for the calibrated variants). All figures come from the 61,503-row
internal validation set only.

## Variants compared

| | A: Locked (uncalibrated) | B: Isotonic-calibrated | C: Sigmoid-calibrated |
|---|---|---|---|
| Mean predicted probability | 0.3709 | 0.0810 | 0.0810 |
| Observed event rate | 0.0807 | 0.0807 | 0.0807 |
| Brier score | 0.1726 | **0.0660** | 0.0662 |
| ROC-AUC | 0.7808 | 0.7839 | 0.7841 |
| PR-AUC | 0.2774 | 0.2817 | 0.2826 |
| Max predicted probability | 0.972 | 0.986 | **0.496** |
| Precision/Recall @ 0.65 | 0.257 / 0.463 | 0.750 / 0.005 | 0.000 / 0.000 |

(Constant base-rate predictor Brier for reference: 0.0742.)

## Calibration behavior

Both calibrated variants bring mean predicted probability (0.081) into
close alignment with the true validation base rate (0.0807); the raw
locked model over-predicts by roughly 4.6× (0.371), a direct consequence
of `scale_pos_weight` reweighting the training loss. Both calibrated
Brier scores sit **below** the constant-base-rate floor (0.0742),
indicating genuine retained discrimination alongside genuinely improved
calibration — not mere probability compression toward the mean. This
reconfirms, rather than newly discovers, the Phase 5 finding.

## The ranking-vs-calibration confound is preserved, not resolved

Both calibrated variants show marginally higher ROC-AUC/PR-AUC than the
raw locked model. **This experiment does not attribute that difference to
calibration.** As established in Phase 5 and re-stated here without
exception: `CalibratedClassifierCV`'s `cv=5` internally produces a
5-fold ensemble-averaged model, and that ensembling effect — not
calibration per se — plausibly explains some or all of the ranking-metric
difference. Re-isolating the two effects would require retraining a
non-calibrated 5-fold ensemble for direct comparison, which is out of
scope for Phase 7 (no retraining). **Calibration quality (Brier score)
and ranking quality (ROC-AUC/PR-AUC) are reported as distinct findings;
neither is used to justify a claim about the other.**

## Critical finding: neither calibrated variant works at threshold 0.65

- **Isotonic**: recall collapses to 0.5% at threshold 0.65 (reconfirms
  Phase 5/6).
- **Sigmoid**: the maximum predicted probability across all 61,503
  validation rows is **0.4957** — strictly less than both 0.5 and 0.65.
  **It is mathematically impossible for any applicant to be classified
  positive at threshold 0.65 (or even 0.50) under sigmoid calibration.**
  Precision and recall are both exactly 0 at these thresholds, not
  approximately zero.

This is the single most important practical finding of this experiment:
**calibration and thresholding are coupled decisions.** A threshold
locked for one probability scale is not merely suboptimal but can be
entirely non-functional on another.

## Model selection vs. probability calibration — kept explicitly distinct

**Model selection** (which fitted model/hyperparameters to use) is **not
reopened** by this experiment. The locked XGBoost model (`candidate_0`
hyperparameters from Phase 4/5) remains the selected model, unchanged.

**Probability calibration** (how to post-process that same model's
output) is a separate question. Adopting isotonic calibration would mean
applying a documented, evidenced post-processing transform to the *same*
locked model's raw scores for probability-interpretation purposes — it
would not mean selecting a different model.

## Recommendation

**Retain the raw XGBoost output as the ranking/classification score for
the locked threshold-0.65 operating point. Do not adopt calibrated
probabilities as a blanket replacement in Phase 7.**

If a future downstream use case genuinely requires literal probability
interpretation (e.g., expected-loss calculations that multiply
probability × exposure), the **isotonic-calibrated variant** is the
best-evidenced starting point — genuine Brier improvement, not mere
compression, same underlying model — but it would require its own
re-derived operating threshold (see `THRESHOLD_ANALYSIS.md` and
`RISK_BANDS.md`) and explicit future review before adoption, not
automatic adoption here. The **sigmoid-calibrated variant is not
recommended** for any classification/thresholding use case in its
current form, given its severely compressed probability range.

The locked model and the locked threshold (0.65) are **unchanged** by
this experiment.
