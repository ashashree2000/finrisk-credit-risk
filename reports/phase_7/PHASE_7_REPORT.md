# FinRisk — Phase 7 Report: Decision Readiness, Calibration & Risk Reporting

## 1. Project identity

Confirmed **PROJECT 1 — FinRisk** (Home Credit-style credit-risk
prediction: `TARGET`, `applicant_features`, XGBoost). A repository-wide
case-insensitive search for "finguide" returned only self-referential
statements confirming its absence in existing documentation — no
FinGuide content exists anywhere in this repository.

## 2. Phase 7 objective

Determine how the locked FinRisk model should be interpreted and
reported as a credit-risk model — calibration guidance, risk-band design,
threshold-tradeoff documentation, subgroup stability review, and a
decision-readiness synthesis — **not** a deployment decision.

## 3. Pre-execution inspection (per the required execution protocol)

Read `logs/PROJECT_STATE.json` (`current_phase: 6`, `status: completed`),
the full Phase 4/5/6 checkpoints and reports, `results/phase_5/calibration_results.csv`
and its cached `.npz` prediction files, `results/phase_6/final_model_manifest.json`,
and the existing 47-test suite. **No contradiction was found** between
the repository's actual state and this phase's stated facts — the locked
model configuration and the critical held-out-test-label-unavailability
finding both matched exactly. Wrote `reports/phase_7/PHASE_7_PLAN.md`
before executing any experiment.

## 4. Experiments completed

### Experiment 15 — Calibration decision

Reused Phase 5's cached predictions exclusively (no retraining). Compared
the locked uncalibrated XGBoost against candidate_0's sigmoid- and
isotonic-calibrated variants: Brier score (0.1726 raw vs. 0.0660/0.0662
calibrated, both below the 0.0742 base-rate floor), mean predicted
probability (0.371 raw vs. 0.081 calibrated, matching the true 0.0807
base rate), and ROC-AUC/PR-AUC. **Key new finding**: the sigmoid-
calibrated variant's maximum predicted probability (0.4957) is below both
0.50 and 0.65 — the locked threshold cannot classify a single applicant
positive under that variant. The Phase 5 ranking/calibration-ensembling
confound was preserved, not re-litigated. **Recommendation: retain raw
XGBoost output; do not adopt calibration.** Model selection and
probability calibration were kept explicitly distinct throughout. Full
detail: `reports/phase_7/CALIBRATION_DECISION.md`.

### Experiment 16 — Risk-band design

Compared quintile, decile, and threshold-anchored (0.30/0.65) band
schemes on the locked model's validation scores. All three show a
monotonically increasing observed event rate (decile: 0.96% → 29.74%, a
~31× spread). The threshold-anchored High band's precision (25.72%)
exactly matches Phase 4's published precision at threshold 0.65 — a
direct mathematical identity confirming correctness. No band is labeled
"approved," "rejected," "creditworthy," or similar. Full detail:
`reports/phase_7/RISK_BANDS.md`.

### Experiment 17 — Threshold & operating-point analysis

Reused Phase 4's own threshold sweep for 0.30, 0.50, 0.65, 0.70, 0.80 —
no recomputation. Described what each point prioritizes (0.30: recall-
maximizing, flags 54.6% of the population; 0.65: current max-F1 balance
point; 0.80: precision-maximizing, flags only 4.6%) without inventing any
monetary cost figure. **0.65 remains the reference threshold** — no
compelling reason to change it was found. Full detail:
`reports/phase_7/THRESHOLD_ANALYSIS.md`.

### Experiment 18 — Subgroup stability review

Added 95% Wilson score confidence intervals to Phase 6's subgroup
metrics and cross-tabulated subgroups against the Experiment 16 risk
bands. Statistically stable (non-overlapping-CI) differences found by
gender (recall 39.9% F vs. 54.5% M), age (monotonic recall gradient,
58.2% under-30 to 21.3% 60+), and, to a lesser extent, education and
income. The "Academic degree" education subgroup (n=33, 0 positive
cases) is statistically unreliable and excluded from conclusions. **No
fairness, discrimination, bias-certification, or legal-compliance claim
is made** — this is a statistical stability finding only. Full detail:
`reports/phase_7/SUBGROUP_REVIEW.md`.

### Experiment 19 — Model interpretation & risk score semantics

Defined four output layers — raw score, calibrated probability (not
adopted), binary classification at 0.65, and risk band — and what each
does and does not mean. Preserved Phase 6's SHAP-based, non-causal
framing ("the model relies strongly on `ext_source_mean`," never "causes
repayment difficulty"). Full detail:
`reports/phase_7/MODEL_INTERPRETATION_FRAMEWORK.md`.

### Experiment 20 — Decision-readiness report

Synthesized all of the above into structured answers to the 11 required
questions. Explicitly distinguished Phase 6's reproducibility/
interpretability/internal-validation findings from production readiness
(not established by any phase). **Explicitly does not recommend
deployment.** Full detail: `reports/phase_7/DECISION_READINESS.md`.

## 5. Calibration recommendation

**Retain raw XGBoost output as the ranking/classification score. Do not
adopt calibrated probabilities for the locked model.** If a future use
case genuinely requires literal probability interpretation, the
isotonic-calibrated variant is the best-evidenced option, gated on
explicit future review and a re-derived operating threshold — not
automatic. The sigmoid-calibrated variant is not recommended for any
classification use case given its severely compressed probability range.

## 6. Proposed risk-band methodology

No single scheme is asserted as uniquely correct. Deciles offer the
finest resolution and widest observed-rate spread for use cases needing
granular stratification; the threshold-anchored 3-band scheme
(Low/Medium/High) ties directly to already-adopted operating points
(0.30, 0.65) for use cases needing a small number of interpretable
categories. All bands are descriptive constructs, explicitly not
approval/eligibility categories.

## 7. Threshold recommendation

**0.65 is retained, unchanged.** It remains the maximum-F1 point on the
locked model's own validation sweep; 0.70 achieves a nearly identical F1
with a different precision/recall balance, but choosing between them
requires business cost information this project does not have and was
instructed not to invent.

## 8. Subgroup findings

Statistically real (not noise) differences in recall and false-positive
rate exist across gender and age, and to a smaller degree education and
income — established via non-overlapping 95% confidence intervals, not
merely point estimates. Whether these differences are acceptable in any
business, ethical, or legal sense is explicitly outside this project's
scope and was not assessed.

## 9. Major limitations

Held-out test-set performance remains uncomputable (structural dataset
property, unchanged from Phase 6). PR-AUC (0.2774) reflects genuine task
difficulty at an 8.07% base rate. Threshold 0.65 does not transfer across
differently-scaled model variants (newly and concretely demonstrated by
the sigmoid-calibration finding in Experiment 15). No monetary cost model
exists for threshold selection. Subgroup differences are statistically
established but not evaluated against any fairness or legal standard.

## 10. Files created

23 new files: 8 reports (`reports/phase_7/`), 7 machine-readable results
(`results/phase_7/`), 4 figures (`figures/phase_7/`), 1 test file
(`tests/test_phase7_models.py`), 3 logs (`logs/PHASE_7_*`). Full list in
`logs/PHASE_7_CHECKPOINT.json`.

## 11. Files modified

`logs/PROJECT_STATE.json` only (updated for Phase 7 completion, after
Phase 7 was genuinely complete). No Phase 4, Phase 5, or Phase 6 report
or result file was modified — no factual error was found in any of them
during Phase 7.

## 12. Tests passed

`pytest tests/ -q` → **71 passed**, 0 failed, 0 skipped (47 from Phases
4-6 + 24 new Phase 7 tests). One test-authoring bug (case-sensitivity in
a string match, not a content/methodology error) was caught and fixed
before the final run — documented in `logs/PHASE_7_ERRORS.md`.

## 13. Whether any prior-phase artifacts changed

**No.** MD5 checksums for `results/phase_4/model_comparison.csv`,
`results/phase_4/final_test_predictions.csv`,
`results/phase_5/hyperparameter_search_results.csv`,
`results/phase_5/weighted_vs_unweighted_summary.json`,
`results/phase_5/calibration_results.csv`,
`results/phase_6/final_model_manifest.json`,
`results/phase_6/subgroup_analysis_validation.csv`, and
`results/phase_6/phase6_test_predictions.csv` were all re-verified
identical to their pre-Phase-7 recorded values, both via automated test
and a final manual re-check.

## 14. Git status

No git repository exists anywhere on this project's accessible
filesystem path. `git status` returns: `fatal: not a git repository (or
any parent up to mount point)`. **No commit was made** — there is no
repository to commit to, and none was initialized, since doing so was
not requested and would not reflect genuine project history.

---

**STOP.** Phase 7 is complete. No Phase 8, API, FastAPI, Streamlit,
dashboard, frontend, deployment, cloud infrastructure, monitoring,
chatbot, or financial-advisory-system work has been started or is
recommended by this report.
