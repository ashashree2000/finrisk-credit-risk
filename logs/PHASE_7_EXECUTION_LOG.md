# Phase 7 Execution Log

## 1. Pre-execution inspection

Verified FinRisk project identity (repository-wide "finguide" search,
all hits self-referential). Read `logs/PROJECT_STATE.json` (`current_phase:
6`, `status: completed`), `logs/PHASE_4_CHECKPOINT.json`,
`logs/PHASE_5_CHECKPOINT.json`, `logs/PHASE_6_CHECKPOINT.json` in full.
Confirmed the locked model configuration and the critical test-label-
unavailability finding both match this prompt's stated facts exactly —
no contradiction found. Inspected `results/phase_5/calibration_results.csv`,
the cached `.npz` calibration prediction files, `results/phase_6/final_model_manifest.json`,
and the existing `tests/` directory (47 passing tests across 3 files)
before writing any Phase 7 code. Confirmed no git repository exists on
the accessible filesystem. Wrote `reports/phase_7/PHASE_7_PLAN.md` before
executing any experiment.

## 2. Experiment 15 — Calibration decision

Reused Phase 5's cached validation predictions exclusively — no
retraining, no new `CalibratedClassifierCV.fit()` call. Compared the
locked uncalibrated model against `candidate_0`'s sigmoid- and isotonic-
calibrated variants. Computed Brier score, mean predicted probability,
observed event rate, ROC-AUC, PR-AUC, and precision/recall at 0.5/0.65
directly from the cached `.npz` files. Generated a 10-bin quantile
reliability diagram. Discovered and documented that the sigmoid-
calibrated variant's maximum predicted probability (0.4957) is below both
0.5 and 0.65, making the locked threshold literally unusable for it —
zero positive classifications possible. Preserved the Phase 5
ranking/calibration-confound caveat verbatim rather than re-deriving or
softening it. Recommendation: retain raw XGBoost output; do not adopt
calibration; explicitly distinguished model selection (not reopened)
from probability calibration (evaluated, not adopted). Wrote
`results/phase_7/calibration_decision.json`,
`results/phase_7/calibration_comparison_metrics.csv`,
`figures/phase_7/calibration_comparison.png`,
`reports/phase_7/CALIBRATION_DECISION.md`.

## 3. Experiment 16 — Risk-band design

Computed three risk-band schemes (quintile, decile, threshold-anchored
Low/Medium/High at 0.30/0.65) directly from the locked model's cached
validation predictions — no retraining. Verified monotonic observed-
event-rate gradients in all three schemes (e.g., decile: 0.96% to
29.74%). Cross-checked the threshold-anchored High band's precision
against Phase 4's published threshold-0.65 precision — matched exactly
(0.2572), confirming a direct mathematical identity and validating the
computation. Explicitly avoided labeling any band "approved," "rejected,"
"creditworthy," or similar. Wrote `results/phase_7/risk_bands.csv`,
`figures/phase_7/risk_band_event_rates.png`,
`reports/phase_7/RISK_BANDS.md`.

## 4. Experiment 17 — Threshold/operating-point analysis

Reused `results/phase_4/threshold_metrics.csv` directly (its xgboost rows
already include thresholds 0.30, 0.50, 0.65, 0.70, 0.80 from the original
19-point sweep) — no recomputation. Added a `pct_classified_positive`
column (derived arithmetically from existing tp/fp/tn/fn counts, not a
new sweep). Described each operating point's practical tradeoff without
inventing any monetary cost figure. Confirmed 0.65 remains the reference
point; did not change it. Wrote `results/phase_7/threshold_operating_points.csv`,
`figures/phase_7/threshold_tradeoffs.png`,
`reports/phase_7/THRESHOLD_ANALYSIS.md`.

## 5. Experiment 18 — Subgroup stability review

Reused `results/phase_6/subgroup_analysis_validation.csv` directly, added
95% Wilson score confidence intervals (implemented directly, no new
dependency) for positive rate, recall, precision, and FPR per subgroup.
Cross-tabulated each subgroup's distribution across the Experiment 16
threshold-anchored risk bands. Classified findings into stable/robust
(gender, age, most education categories, income) versus statistically
unreliable (education: "Academic degree," n=33, 0 positive cases).
Explicitly declined to make any fairness, discrimination, or legal-
compliance claim. Wrote `results/phase_7/subgroup_analysis.csv`,
`results/phase_7/subgroup_risk_band_distribution.csv`,
`figures/phase_7/subgroup_operating_characteristics.png`,
`reports/phase_7/SUBGROUP_REVIEW.md`.

## 6. Experiment 19 — Model interpretation & risk score semantics

Synthesized (no new computation) a 4-layer interpretation framework (raw
score / calibrated probability / binary classification / risk band)
distinguishing what each does and does not mean, drawing on Experiments
15-16-17 and Phase 6's SHAP findings. Maintained "the model relies on X"
phrasing throughout, never causal language. Wrote
`reports/phase_7/MODEL_INTERPRETATION_FRAMEWORK.md`.

## 7. Experiment 20 — Decision-readiness report

Synthesized all prior Phase 7 experiments plus Phase 4-6 findings into a
structured decision-readiness document answering all 11 required
questions, explicitly distinguishing Phase 6's reproducibility/
interpretability/internal-validation findings from production readiness
(not established by any phase to date). Explicitly stated this report
does not recommend deployment. Wrote `results/phase_7/decision_readiness.json`,
`reports/phase_7/DECISION_READINESS.md`.

## 8. Tests

Wrote `tests/test_phase7_models.py` (24 tests): Phase 4/5/6 artifact
immutability (checksums + static source-code check), no test-set
sk_id_curr/target leakage into any Phase 7 artifact, calibration
provenance (Phase 7 numbers match Phase 5's source exactly, confirming
reuse not re-derivation), deterministic and monotonic risk-band
construction, a mathematical-identity cross-check against Phase 4's
threshold metrics, unchanged locked threshold, correct subgroup
denominators (cross-checked against Phase 6's source), valid confidence-
interval bounds, the small-subgroup unreliability flag, a best-effort
static causal-language scan across all Phase 7 markdown reports, and
schema/existence validity for every machine-readable output and figure.
One test-authoring bug (case-sensitivity in a substring check) was
caught and fixed — not a content or methodology error, documented in
`logs/PHASE_7_ERRORS.md`. Final run: `pytest tests/ -q` → **71 passed**
(47 from Phases 4-6 + 24 Phase 7), 0 failed, 0 skipped.

## 9. Integrity check

Re-verified MD5 checksums for all previously-tracked Phase 4/5 files plus
three newly-tracked Phase 6 files — all unchanged. Confirmed no
FinGuide references introduced (self-referential mentions only, same
pattern as every prior phase). Confirmed no API/UI/deployment file exists
anywhere in the repository. Confirmed `git status` reports no git
repository exists — reported factually, not worked around.

## 10. Closeout

Wrote `reports/phase_7/PHASE_7_REPORT.md` (master synthesis),
`logs/PHASE_7_CHECKPOINT.json`, and updated `logs/PROJECT_STATE.json`.
No Phase 8, API, UI, dashboard, chatbot, or deployment work was started.
