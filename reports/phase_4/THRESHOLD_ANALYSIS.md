# Phase 4 — Threshold Analysis (Experiment 2)

Full sweep (19 thresholds, 0.05-0.95 in steps of 0.05, all 4 baseline
models): `results/phase_4/threshold_metrics.csv` (76 rows). Figures:
`figures/phase_4/threshold_sensitivity.png` (precision/recall/F1/
specificity vs. threshold, all 4 models overlaid).

Threshold = 0.50 is a reference point only, per project rule — it is not
assumed to be appropriate given the 8.07% positive rate. This experiment
computes the full precision/recall/specificity/FPR/FNR tradeoff curve for
every model rather than relying on a single point.

## Per-model maximum-F1 threshold (a statistical reference point, not the final decision by itself)

| Model | Threshold at max F1 | F1 | Precision | Recall |
|---|---|---|---|---|
| xgboost | 0.65 | 0.3306 | 0.2572 | 0.4626 |
| random_forest | 0.15 | 0.3090 | 0.2534 | 0.3958 |
| decision_tree | 0.65 | 0.2719 | 0.2034 | 0.4101 |
| logistic_regression | 0.50 (sweep floor-adjacent) | 0.1936 | 0.1109 | 0.7605 |

Each model's F1-maximizing threshold is different and none is 0.50 for the
tree-based models — direct confirmation that 0.50 should not be assumed
appropriate. Random Forest's F1-maximizing threshold (0.15) is far below
0.50, consistent with Experiment 1's finding that its `balanced_subsample`
strategy compresses predicted probabilities toward low values across the
board (0 positives at 0.50 for the full-feature-set variant). Logistic
Regression's F1 is highest at the low end of the swept range (its `class_
weight='balanced'` setting already pushes many predictions above 0.5, so
raising the threshold further trades away recall faster than it gains
precision for this particular model).

## Full threshold behavior for the selected model family (XGBoost, baseline config)

| Threshold | Precision | Recall | F1 | Specificity | FPR | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|
| 0.05 | 0.082 | 0.999 | 0.152 | 0.021 | 0.979 | 4962 | 1176 | 55362 | 3 |
| 0.10 | 0.088 | 0.990 | 0.161 | 0.095 | 0.905 | 4917 | 5394 | 51144 | 48 |
| 0.20 | 0.106 | 0.948 | 0.191 | 0.298 | 0.702 | 4706 | 16857 | 39681 | 259 |
| 0.30 | 0.129 | 0.873 | 0.225 | 0.483 | 0.517 | 4332 | 27313 | 29225 | 633 |
| 0.40 | 0.157 | 0.778 | 0.262 | 0.634 | 0.366 | 3861 | 35873 | 20665 | 1104 |
| 0.50 | 0.191 | 0.666 | 0.296 | 0.752 | 0.248 | 3308 | 42493 | 14045 | 1657 |
| **0.65** | **0.257** | **0.463** | **0.331** | **0.883** | **0.117** | **2297** | **49904** | **6634** | **2668** |
| 0.70 | 0.286 | 0.383 | 0.328 | 0.916 | 0.084 | 1903 | 51798 | 4740 | 3062 |
| 0.80 | 0.378 | 0.215 | 0.274 | 0.969 | 0.031 | 1066 | 54786 | 1752 | 3899 |
| 0.90 | 0.585 | 0.051 | 0.093 | 0.997 | 0.003 | 251 | 56360 | 178 | 4714 |

(Full 19-row sweep for this model, and all 4 models, in
`results/phase_4/threshold_metrics.csv`.)

The precision/recall tradeoff for this model is smooth and continuous
across the full range: at 0.05, the model flags nearly everyone (recall
0.999, precision 0.082 — barely above the 0.081 base rate, i.e. almost no
better than flagging everyone); at 0.90, it flags almost no one (recall
0.051) but with high precision (0.585) among the few it does flag. There
is no cliff or discontinuity — every threshold in between represents a
legitimate, defensible operating point depending on what the deployment
context values more.

## Selected threshold: 0.65 for the final XGBoost model

**Criterion**: maximum F1 on the validation threshold sweep. This is a
purely statistical criterion — it treats precision and recall as equally
important, with no assumption about the relative cost of a false positive
(incorrectly flagging a would-repay applicant) vs. a false negative
(missing an applicant who will experience repayment difficulty). Per
project rule, no monetary cost was assumed or invented for either error
type, so F1-maximization is used as the explicit, stated, defensible
default rather than an implied "objectively correct" answer.

**At threshold 0.65**: precision 0.257, recall 0.463, F1 0.331,
specificity 0.883 (TP=2297, TN=49904, FP=6634, FN=2668 on the 61,503-row
validation set). Compared to the threshold=0.50 reference point (precision
0.191, recall 0.666, F1 0.296), moving to 0.65 trades away roughly 30
percentage points of recall to gain about 7 points of precision — the
model catches fewer of the applicants who go on to experience repayment
difficulty, but the applicants it does flag are notably more likely to be
correct.

**This is not the only reasonable choice.** Two explicit alternatives, for
transparency:

- **Threshold 0.50** (the Experiment 1 reference point): recall 0.666 vs.
  0.463 at 0.65 — meaningfully higher recall, at the cost of precision
  dropping from 0.257 to 0.191 (more false positives per true positive
  caught). A deployment context that weights catching difficulty cases
  above avoiding false alarms would reasonably prefer this point over the
  max-F1 point.
- **Threshold 0.30**: recall 0.873, precision 0.129 — a
  high-recall/low-precision operating point, appropriate only if missing a
  difficulty case is considered far more costly than a false alarm (a
  judgment this report does not make).

The choice of 0.65 (max F1) is the default carried into Phase 4's final
model, documented as a statistical tie-breaker rather than a business
decision — Phase 5 (or whoever owns the deployment decision) should revisit
this threshold against the actual operational tolerance for false
positives vs. false negatives, which was explicitly out of scope here (no
monetary costs were assumed, per project rule).
