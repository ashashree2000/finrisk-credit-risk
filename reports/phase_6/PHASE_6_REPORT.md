# FinRisk — Phase 6 Report: Final Model Validation, Risk Interpretation & Held-Out Test Evaluation

## 1. Project identity

Confirmed this repository is **PROJECT 1 — FinRisk** (Home Credit Default
Risk credit-risk prediction; `TARGET`, `applicant_features`, XGBoost
model). A repository-wide case-insensitive search for "finguide" returned
only self-referential statements confirming its *absence* in existing
Phase 4 documentation — no FinGuide content exists anywhere in this
repository.

## 2. Phase 6 objective

Final validation and interpretation of the locked Phase 4/5 model before
any future deployment work: held-out test evaluation, generalization
assessment, probability-interpretation guidance, global/local
interpretability, error and subgroup analysis, and a reproducible final
model package — without reopening any model-selection decision.

## 3. Locked final model

| | |
|---|---|
| Model | XGBoost |
| Feature set | full 122 features |
| Excluded columns | `sk_id_curr`, `target`, `is_train` |
| Hyperparameters | n_estimators=300, max_depth=5, learning_rate=0.08, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, gamma=0.0 |
| Imbalance strategy | computed `scale_pos_weight` (11.3872 on the 246,008-row internal-train fit; 11.387150 on the 307,511-row full refit) |
| Threshold | 0.65 (validation max-F1 criterion) |
| Random seed | 42 |

Re-audited against the live repository (`results/phase_4/final_model_selection.json`,
`src/models/final_model.py`, `src/models/train_models.py`,
`data/interim/phase4_splits.json`) and confirmed to match exactly — no
discrepancy found, nothing altered. Locked in `results/phase_6/MODEL_LOCK.json`
before any test-set code ran.

## 4. Test-set size

48,744 held-out rows, zero overlap with the 246,008 internal-training or
61,503 internal-validation rows (re-verified independently in Phase 6).

## 5. Test metrics

**Not computable.** All 48,744 held-out test rows have a null `target`
value (0 populated labels). This is a genuine, pre-existing structural
property of the Home Credit Default Risk Kaggle dataset —
`application_test.csv` never included `TARGET`; those labels were
retained by Kaggle for private competition scoring and were never
publicly released. This was already asserted in Phase 4's own code
(`final_model.py`: `assert df_test["target"].isna().all()`) and
independently re-verified here. No ROC-AUC, PR-AUC, precision, recall,
F1, accuracy, specificity, FPR, FNR, or confusion matrix exists for the
held-out test set anywhere in this project, in any phase.

What Phase 6 *did* produce: held-out test **predictions** (probabilities
and threshold-0.65 classifications, no metrics), verified reproducible
two independent ways — reloading Phase 4's cached all-data-refit pipeline
under the environment's current xgboost 2.1.4, and performing a fully
fresh refit under the identical code path — both matching Phase 4's
originally-published `final_test_predictions.csv` to within 2.98×10⁻⁸
(floating-point noise). 6,417 of 48,744 rows (13.16%) are classified
positive at threshold 0.65, identical to Phase 4's original result. Zero
NaN/Inf values. Full detail: `reports/phase_6/TEST_EVALUATION.md`.

## 6. Validation-vs-test comparison

**Not performed.** It requires test-set ground truth, which does not
exist. Presenting validation numbers as if they were a validation-vs-test
comparison would be misleading, so this was not attempted. The only
genuine empirical performance evidence for this model remains the
internal-validation numbers: ROC-AUC 0.7808, PR-AUC 0.2774, and at
threshold 0.65 — precision 0.257, recall 0.463, F1 0.331. The gap between
these numbers and the model's true performance on the actual Kaggle test
population is unmeasurable from inside this project and is stated as an
open limitation, not resolved.

## 7. Calibration findings

No calibrator was fit in Phase 6 (fitting one against test data is
impossible — no labels — and refitting against validation data would
reopen a Phase 5 scope decision without new justification). Phase 6
instead synthesized Phase 5's already-audited calibration evidence:

- The raw locked model's mean predicted probability on the validation set
  is **0.371**, roughly 4.6× the true base rate (**0.0807**) — a direct
  consequence of `scale_pos_weight` reweighting the training loss.
- Isotonic calibration (Phase 5, `candidate_0`) brings the mean predicted
  probability to ~0.081, closely tracking the true base rate, with Brier
  score falling from 0.172588 (uncalibrated) to 0.065993 (isotonic) —
  below the constant-base-rate floor of 0.074211, indicating genuine
  retained discrimination alongside real calibration improvement.
- The small ROC-AUC/PR-AUC increases accompanying calibration remain
  confounded with `CalibratedClassifierCV`'s internal 5-fold
  ensemble-averaging (Phase 5 finding, unresolved).

**Recommendation: the locked model's raw probability output should be
treated as a risk-ranking score, not a literal probability of repayment
difficulty.** The Phase 5 isotonic-calibrated variant remains the
best-evidenced option if literal probabilities are ever required, but is
not adopted automatically. Full detail: `reports/phase_6/PROBABILITY_INTERPRETATION.md`.

## 8. Global feature interpretation

Computed exact `shap.TreeExplainer` values on a deterministic,
class-stratified 5,000-row sample of the internal validation set (seed
42). Verified the decomposition is exact (additivity confirmed to
4.5×10⁻⁶). Top feature: **`ext_source_mean`** (mean |SHAP| = 0.395,
more than 3× the second-ranked feature) — this is the **third**
independent method across this entire project (Phase 3 univariate
point-biserial correlation, Phase 4 multivariate importance across 4 of 5
measures, and now Phase 6 SHAP) to rank this feature #1, the single most
consistent finding in the project. The three individual external scores
(`ext_source_1/2/3`), current-loan structuring ratios
(`credit_to_goods_ratio`, `annuity_to_credit_ratio`), and historical
repayment/refusal behavior (installment lateness, bureau debt ratios,
previous-application refusal rate) round out the top 20, all with
directions consistent with domain expectations. **The model relies on
these features; no causal claim is made about what causes repayment
difficulty.** Full detail: `reports/phase_6/GLOBAL_FEATURE_INTERPRETATION.md`.

## 9. Local explanations

Four applicants selected deterministically (lowest `sk_id_curr` per
confusion-matrix category, from the same labeled validation sample —
the held-out test set has no labels to form these categories with): one
true positive, one false positive, one false negative, one true
negative. Each includes predicted probability, classification at 0.65,
and top risk-increasing/decreasing SHAP contributors. These are **model
explanations, not financial advice and not causal claims**. Full detail:
`reports/phase_6/LOCAL_EXPLANATIONS.md`.

## 10. Test error analysis

**Not possible on the test set** (no labels). Performed instead on the
internal validation set, reproducing Phase 4's exact confusion counts
(TP=2,297, TN=49,904, FP=6,634, FN=2,668 — confirming this is genuinely
the same locked model and threshold) and adding a targeted cross-check
against the features Phase 6's SHAP analysis found globally important:
both true and false positives cluster at low `ext_source_mean`
(0.297–0.325), while false negatives have a notably higher
`ext_source_mean` (0.487) — applicants whose external scores looked
comparatively favorable but who nonetheless experienced difficulty. Full
detail: `reports/phase_6/ERROR_ANALYSIS_AND_SUBGROUPS.md`.

## 11. Subgroup analysis

Performed on the internal validation set (test labels unavailable) across
gender, age band, education, and income band, all at threshold 0.65.
Adequately-sized subgroups (n≥751 in every case except one) show a
gender difference (male applicants: recall 0.545, FPR 0.167; female
applicants: recall 0.399, FPR 0.093) and a clear age gradient (recall
falls from 0.582 for under-30 to 0.213 for 60+, mirrored by a falling
FPR). The "Academic degree" education subgroup (n=33, 0 positive cases)
is flagged as statistically unreliable and excluded from conclusions.
**No legal, regulatory, or fairness-compliance claim is made** — these
are reported as measured operating-characteristic differences only. Full
detail: `reports/phase_6/ERROR_ANALYSIS_AND_SUBGROUPS.md`.

## 12. Final model artifact manifest

`results/phase_6/final_model_manifest.json` records: project name, model
type, feature count (122) and full feature list, excluded columns,
hyperparameters, `scale_pos_weight`, seed, preprocessing, threshold, row
counts (train/validation/test), model-selection phase, calibration
status, software/library versions (Python 3.10.12, scikit-learn 1.7.2,
xgboost 2.1.4, pandas 2.3.3, numpy 2.2.6, shap 0.49.1), artifact paths,
and creation timestamp.

## 13. Limitations

- **Held-out test metrics do not exist and cannot be produced** — this is
  the project's most consequential limitation, not fixable without a
  different data source with genuine test labels.
- Validation-to-test generalization is unmeasured; validation numbers,
  while unbiased for the validation population, are not a substitute for
  true test performance.
- Interpretability (SHAP) and subgroup/error analyses were computed on a
  sample (5,000 rows for SHAP) or the validation population (61,503 rows,
  substituting for the label-less test set) rather than the true target
  population.
- Direction-of-association correlations are not meaningful for
  ordinal-encoded categorical features.
- No calibration is adopted; raw probabilities should not be read
  literally.
- Subgroup findings are descriptive only, not evaluated against any
  fairness or regulatory standard, and one subgroup (Academic degree,
  n=33) is too small to draw any conclusion from.

## 14. Reproducibility information

Random seed 42 used throughout. Exact hyperparameters, feature list, and
threshold recorded in `results/phase_6/MODEL_LOCK.json` and
`final_model_manifest.json`. The locked model's test predictions were
independently reproduced twice (cached-pipeline reload and fresh refit),
both matching Phase 4's original predictions to within floating-point
noise (2.98×10⁻⁸), confirming the xgboost 2.0.3→2.1.4 upgrade performed
in Phase 5 introduces no measurable change. SHAP computation seed (42)
and sample selection are deterministic and documented.

## 15. Tests executed

`tests/test_phase6_models.py` — 19 tests covering model-lock/feature-count/
excluded-column verification, held-out test set integrity, the critical
label-unavailability assertion, test-prediction row count/ID membership/
NaN-Inf/threshold checks, Phase 6-vs-Phase 4 prediction agreement,
reproducibility-check validation, Phase 4 and Phase 5 checksum
immutability, a static check against Phase 6 code writing to Phase 4/5
paths, and SHAP/local-explanation well-formedness. Combined run:
`pytest tests/ -q` → **47 passed** (15 Phase 4 + 13 Phase 5 + 19 Phase 6),
0 failed, 0 skipped.

## 16. Phase 6 validation checklist

| Check | Result |
|---|---|
| Project identity verified, no FinGuide contamination | PASS |
| Locked model configuration matches Phase 4/5 exactly | PASS |
| Model-lock record written before any test-set code ran | PASS |
| Held-out test set size/disjointness verified | PASS |
| Test label availability honestly assessed (found unavailable) | PASS (with finding) |
| Test predictions generated, reproducible, no NaN/Inf | PASS |
| Threshold not optimized on test data | PASS |
| No test labels used for fitting/tuning anywhere | PASS |
| Global feature interpretation (SHAP) computed and verified exact | PASS |
| Local explanations produced, framed as non-causal | PASS |
| Error analysis reproduces Phase 4's exact confusion counts | PASS |
| Subgroup analysis performed, unreliable subgroup flagged, no fairness claim made | PASS |
| No causal language anywhere in interpretability reports | PASS |
| Phase 4 artifacts unchanged (checksum-verified) | PASS |
| Phase 5 artifacts unchanged (checksum-verified) | PASS |
| Tests: 47/47 passed | PASS |
| No API/UI/deployment/Phase 7 work started | PASS |

## 17. Recommendation for what should happen next

**Empirically established**: the locked model is fully reproducible; its
internal-validation performance (ROC-AUC 0.7808, PR-AUC 0.2774, F1 0.331
at threshold 0.65) is the strongest genuine evidence available; its
predictions rely most heavily on external credit-bureau scores and
loan-structuring/repayment-history ratios, consistent across three
independent measurement methods; raw probabilities are not literal risk
estimates but isotonic calibration (Phase 5, not yet adopted) can produce
usable ones; measurable operating-characteristic differences exist across
gender, age, and education subgroups at the current threshold.

**What remains uncertain**: true held-out test performance (cannot be
measured with this dataset), whether validation performance is optimistic
relative to true generalization, and whether the subgroup differences
found are acceptable from a fairness/business perspective (outside this
project's expertise to judge).

**What would require a future phase**: adopting calibration (a review-
gated decision, not automatic), any deployment/API/UI/monitoring work,
acquiring or architecting a genuinely labeled test population if
true-generalization measurement becomes a hard requirement, and any
formal fairness/bias assessment involving domain and legal expertise.

**This report does not recommend deployment.** Passing Phase 6 confirms
the model is well-understood, reproducible, and interpretable — it does
not, by itself, establish production readiness, which would require
infrastructure, monitoring, and business-validation work explicitly out
of scope here.

---

**STOP.** Phase 6 is complete. No Phase 7, API, UI, dashboard, chatbot,
or deployment work has been started or is recommended by this report.
