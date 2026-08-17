# Phase 6 — Global Feature Interpretation (SHAP)

Full machine-readable results: `results/phase_6/shap_global_importance.csv`
(122 rows, one per feature). Figure:
`figures/phase_6/shap_global_importance_top20.png`. SHAP cache:
`data/interim/phase6_models/shap_values_sample.npz`.

## Method

Used `shap.TreeExplainer` (exact, additive Shapley-value decomposition
for tree ensembles — no approximation, no new modeling) on the **locked**
`xgboost_baseline` pipeline (the exact model whose validation metrics are
Phase 4/5's reference numbers — fit on the 246,008-row internal training
split). Computed on a deterministic, class-stratified sample of 5,000
internal-validation rows (`RandomState(42)`, stratified to preserve the
8.06% validation positive rate) rather than the full 61,503-row validation
set, for computational tractability — following the same sampling
precedent Phase 4 used for Random Forest permutation importance.

Verified the SHAP decomposition is exact before interpreting anything:
`base_value + sum(shap_values per row)` reconstructs the model's raw
margin (log-odds) output to within 4.5×10⁻⁶, and `sigmoid()` of that
reconstructs `predict_proba` to within 3.8×10⁻⁷ — confirming SHAP values
are computed in log-odds (margin) units and are additive and exact, not
an approximation artifact.

## Top 20 features by mean |SHAP value|

| Rank | Feature | Mean \|SHAP\| (log-odds) | Direction (Pearson r, feature value vs. SHAP value) |
|---|---|---|---|
| 1 | `ext_source_mean` | 0.395 | -0.98 (higher score → lower risk) |
| 2 | `days_employed_clean` | 0.124 | +0.94 (longer unemployment-coded value → higher risk) |
| 3 | `code_gender` | 0.123 | +0.96 (categorical — see caveat below) |
| 4 | `annuity_to_credit_ratio` | 0.121 | -0.24 (weak) |
| 5 | `credit_to_goods_ratio` | 0.115 | +0.89 (higher ratio → higher risk) |
| 6 | `ext_source_2` | 0.111 | -0.89 (higher score → lower risk) |
| 7 | `ext_source_3` | 0.110 | -0.89 (higher score → lower risk) |
| 8 | `inst_total_paid` | 0.102 | -0.62 (more historically paid → lower risk) |
| 9 | `amt_annuity` | 0.100 | +0.79 |
| 10 | `name_education_type` | 0.097 | +0.97 (categorical — see caveat below) |
| 11 | `ext_source_1` | 0.095 | -0.85 (higher score → lower risk) |
| 12 | `bureau_debt_to_credit_ratio` | 0.095 | +0.92 (higher bureau debt ratio → higher risk) |
| 13 | `inst_late_payment_ratio` | 0.092 | +0.89 (more late payments historically → higher risk) |
| 14 | `prev_avg_credit_to_application_ratio` | 0.091 | +0.86 |
| 15 | `own_car_age` | 0.078 | +0.67 |
| 16 | `age_years` | 0.070 | +0.04 (very weak) |
| 17 | `pos_avg_instalments_remaining` | 0.068 | +0.92 |
| 18 | `pos_max_instalments_remaining` | 0.068 | +0.88 |
| 19 | `pos_record_count` | 0.056 | -0.87 (more POS history → lower risk) |
| 20 | `prev_refusal_rate` | 0.052 | +0.93 (higher historical refusal rate → higher risk) |

Full 122-row table in `shap_global_importance.csv` includes an
`n_non_missing_in_sample` column (direction correlations were computed
only on non-missing rows for each feature, since this model uses
XGBoost's native missing-value handling and never imputes).

**Important caveat on "direction"**: the Pearson correlation between a
feature's raw value and its own SHAP contribution is a reasonable
direction indicator for genuinely numeric/ordinal features, but is
**not** meaningful for ordinal-*encoded* categorical features
(`code_gender`, `name_education_type`, `name_family_status`, etc.) where
the numeric encoding has no inherent order — a high correlation there
reflects the arbitrary encoding order, not a real "higher value → higher
risk" relationship. This is flagged explicitly (`is_categorical_ordinal_encoded`
column in the CSV) rather than silently reported as if it were a genuine
monotonic direction.

## Comparison against Phase 3/4 findings

- **`ext_source_mean` is confirmed #1** by SHAP mean |value|, consistent
  with Phase 3's strongest univariate finding (point-biserial r=-0.2221)
  and Phase 4's multivariate finding (top feature for 4 of 5 importance
  measures). This is the third independent method (univariate, Phase 4
  multivariate, Phase 6 SHAP) to rank it first — the strongest, most
  consistent single-feature signal found anywhere in this project.
- **`ext_source_1`, `ext_source_2`, `ext_source_3`** all appear in the top
  11, each with the expected negative direction (higher external credit
  bureau score → lower predicted risk) — consistent with their known
  meaning as external credit scores.
- **`credit_to_goods_ratio`** appears at rank 5, with the expected
  positive direction (financing a larger fraction above the goods'
  price → higher risk) — matches the feature list this audit was asked to
  check against.
- **Installment behavior** (`inst_total_paid`, `inst_late_payment_ratio`)
  both appear in the top 13, with the expected directions (more
  historically paid → lower risk; more late payments → higher risk).
- **Bureau debt features** (`bureau_debt_to_credit_ratio`) appears at
  rank 12 with the expected positive direction.
- **Refusal-rate features** (`prev_refusal_rate`) appears at rank 20 with
  the expected positive direction.
- **Utilization features** (e.g., `cc_max_utilization`,
  `cc_avg_drawings_atm`) do not appear in the top 20 by this measure but
  are present further down `shap_global_importance.csv`; their Phase 3
  outlier flags do not translate to top-20 global SHAP importance for
  this specific model.

## Summary interpretation

The locked model relies most heavily on the three external credit bureau
scores (combined into `ext_source_mean`, and individually), current-loan
structuring ratios (`credit_to_goods_ratio`, `annuity_to_credit_ratio`),
and historical repayment/refusal behavior (installment lateness, bureau
debt ratios, previous-application refusal rate) — a combination of
external creditworthiness signals, loan-structuring signals, and
behavioral-history signals. **This describes what the model relies on to
produce its predictions; it is not a causal claim about what causes
repayment difficulty.** No feature listed here is asserted to cause
default — only that the model's predictions are most sensitive to it,
which may reflect genuine causal structure, confounding, or simply
correlation captured by these engineered features.
