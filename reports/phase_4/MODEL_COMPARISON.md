# Phase 4 — Model Comparison

Full machine-readable results: `results/phase_4/model_comparison.csv` (13
rows: 4 baselines + 4 redundancy-ablation + 2 outlier-ablation + 2
class-imbalance-ablation configurations) and
`results/phase_4/experiment_registry.csv` (identical rows, kept as a
separate reproducibility-focused file per project spec). All rows are
evaluated on the same 61,503-row internal validation split, at
threshold = 0.50 (the Experiment 1 reference point only — see
`THRESHOLD_ANALYSIS.md` for the operating-point decision).

Ranked primarily by PR-AUC, then ROC-AUC, per project rule (accuracy is
reported but never used to rank — the 91.93%/8.07% class imbalance makes
it misleading, e.g. `random_forest_baseline` reaches 91.9% accuracy while
predicting the positive class **zero** times).

## Experiment 1 — four baseline models, full 122-feature set

| Model | Preprocessing | Imbalance strategy | ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy | TP | TN | FP | FN |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **xgboost** | standard (native NaN handling) | scale_pos_weight (computed) | **0.7808** | **0.2774** | 0.1906 | 0.6663 | 0.2964 | 0.7447 | 3308 | 42493 | 14045 | 1657 |
| random_forest | standard (median impute) | balanced_subsample | 0.7604 | 0.2519 | 0.0000 | 0.0000 | 0.0000 | 0.9193 | 0 | 56538 | 0 | 4965 |
| decision_tree | standard (median impute) | balanced | 0.7197 | 0.1985 | 0.1569 | 0.6207 | 0.2504 | 0.7000 | 3082 | 39971 | 16567 | 1883 |
| logistic_regression | standard (impute+log1p+RobustScaler+OHE) | balanced | 0.6395 | 0.1252 | 0.1109 | 0.7605 | 0.1936 | 0.4887 | 3776 | 26279 | 30259 | 1189 |

**Ranking by PR-AUC**: XGBoost > Random Forest > Decision Tree > Logistic
Regression. This ordering also holds for ROC-AUC. XGBoost wins by a clear
margin on both threshold-independent metrics, is the cheapest to train
(8.9s vs. 20.9-56.7s for the others), and — unlike Random Forest — produces
usable classifications at the reference threshold of 0.50 (Random Forest's
`balanced_subsample` strategy shifts its predicted-probability distribution
low enough that **no** validation row crosses 0.50; this is a genuine,
measured finding, not a bug — see `THRESHOLD_ANALYSIS.md` for why 0.50 is
not treated as automatically appropriate for any of these models, Random
Forest most of all).

Logistic Regression trails all three tree-based models by a wide margin on
both ROC-AUC (0.640 vs. 0.72-0.78) and PR-AUC (0.125 vs. 0.20-0.28) — a
linear decision boundary over these 122 features (even with log1p/
RobustScaler treatment of skewed features) captures materially less of the
signal than any of the tree ensembles. This matches the general
expectation that credit-risk features with the kind of non-linear,
interaction-heavy structure documented in Phase 3 (zero-inflation,
skew, count-family co-occurrence) are easier for tree-splitting models to
exploit.

## Experiment 7 — count-family redundancy ablation (full 122 vs. reduced 117 features)

| Model | Feature set | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| xgboost | full_122 | 0.7808 | 0.2774 | 0.1906 | 0.6663 | 0.2964 |
| xgboost | reduced_117 | 0.7810 | 0.2779 | 0.1910 | 0.6701 | 0.2972 |
| random_forest | full_122 | 0.7604 | 0.2519 | 0.0000 | 0.0000 | 0.0000 |
| random_forest | reduced_117 | 0.7612 | 0.2503 | 0.1970 | 0.5595 | 0.2914 |
| decision_tree | full_122 | 0.7197 | 0.1985 | 0.1569 | 0.6207 | 0.2504 |
| decision_tree | reduced_117 | 0.7185 | 0.1981 | 0.1567 | 0.6199 | 0.2501 |
| logistic_regression | full_122 | 0.6395 | 0.1252 | 0.1109 | 0.7605 | 0.1936 |
| logistic_regression | reduced_117 | 0.6389 | 0.1251 | 0.1113 | 0.7565 | 0.1941 |

Full detail and the exact drop rule: `ABLATION_ANALYSIS.md`. Summary:
removing the 5 near-duplicate count-family features changes ROC-AUC/PR-AUC
by less than 0.002 for every model (within noise) — no model is harmed,
none is meaningfully helped either. Random Forest's threshold=0.5
degeneracy (0 positives) resolves in the reduced set purely as a
probability-calibration side effect of retraining with fewer features, not
because the reduced set is more predictive — its ROC-AUC/PR-AUC barely
move.

## Experiment 8 — outlier-treatment ablation (Logistic Regression, `amt_income_total`)

| Variant | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| raw (no log1p/no cap) | 0.6398 | 0.1262 | 0.1109 | 0.7617 | 0.1937 |
| capped (winsorized + log1p) | 0.6399 | 0.1254 | 0.1112 | 0.7607 | 0.1941 |

Negligible difference (ROC-AUC +0.0001, PR-AUC -0.0008) — see
`ABLATION_ANALYSIS.md` for full discussion.

## Experiment 9 — class-imbalance strategy comparison

| Model | Imbalance strategy | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| logistic_regression | class_weight=None | 0.5138 | 0.0840 | 0.1146 | 0.0022 | 0.0043 |
| logistic_regression | class_weight='balanced' | 0.6395 | 0.1252 | 0.1109 | 0.7605 | 0.1936 |
| xgboost | scale_pos_weight=1 | 0.7845 | 0.2827 | 0.5755 | 0.0491 | 0.0906 |
| xgboost | scale_pos_weight=11.39 (computed) | 0.7808 | 0.2774 | 0.1906 | 0.6663 | 0.2964 |

Full discussion: `ABLATION_ANALYSIS.md`. Headline finding: for Logistic
Regression, `class_weight='balanced'` improves **both** ranking metrics
(ROC-AUC +0.126, PR-AUC +0.041) and recall (0.002 -> 0.761) — a large,
unambiguous improvement. For XGBoost, `scale_pos_weight` **trades**
ranking quality for usability: the unweighted model has marginally higher
ROC-AUC/PR-AUC but recall of only 0.049 (misses 95% of actual difficulty
cases at threshold 0.5), while the weighted model gives up a small amount
of ranking quality for a recall of 0.666. This is the direct empirical
illustration of the project rule that class weighting and threshold tuning
solve different problems — weighting mainly relocates where the
probability mass sits relative to a fixed threshold, not (much) the
underlying ranking.

## Selected final model

XGBoost, full 122-feature set, `scale_pos_weight` (computed), standard
preprocessing — see `PHASE_4_REPORT.md` §16 for the full selection
rationale and `THRESHOLD_ANALYSIS.md` for the threshold decision.
