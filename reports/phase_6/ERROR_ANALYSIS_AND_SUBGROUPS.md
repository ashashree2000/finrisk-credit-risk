# Phase 6 — Error Analysis and Subgroup Analysis

## Why this is on the validation set, not the held-out test set

Step 9 of the Phase 6 specification calls for error analysis "on the
held-out test set" — this is not possible. As established in
`TEST_EVALUATION.md`, the 48,744-row held-out test population has no
populated `target` values anywhere (0 of 48,744 rows), so true
positive/false positive/false negative/true negative categories cannot be
formed for it at all. This is reported explicitly rather than invented.
Both analyses below use the 61,503-row internal validation set instead —
the only population in this project with both genuine labels and
predictions from the locked model — with this substitution stated
plainly rather than silently.

## Error analysis (validation set, locked model, threshold 0.65)

Reproduced the exact confusion counts Phase 4 already published
(TP=2,297, TN=49,904, FP=6,634, FN=2,668 — matches
`results/phase_4/threshold_metrics.csv` exactly, confirming this is the
same locked model and threshold). Full Phase 4 error-analysis writeup
already exists and is not duplicated here
(`reports/phase_4/ERROR_ANALYSIS.md`); this section adds one additional,
directly-computed cross-check using features surfaced as globally
important by Phase 6's SHAP analysis:

| Category | n | mean `ext_source_mean` | mean `inst_late_payment_ratio` | mean `bureau_debt_to_credit_ratio` | mean `prev_refusal_rate` |
|---|---|---|---|---|---|
| TP | 2,297 | 0.297 | 0.125 | 0.470 | 0.204 |
| FP | 6,634 | 0.325 | 0.118 | 0.446 | 0.181 |
| FN | 2,668 | 0.487 | 0.081 | 0.307 | 0.117 |
| TN | 49,904 | 0.545 | 0.067 | 0.265 | 0.097 |

**Measured pattern**: both correctly-flagged (TP) and incorrectly-flagged
(FP) applicants share similarly low `ext_source_mean` (0.297 / 0.325) and
similarly elevated `bureau_debt_to_credit_ratio` and `prev_refusal_rate`
— consistent with the model relying heavily on these signals (confirmed
globally-important by SHAP) regardless of whether the true outcome
matches. False negatives have a notably higher mean `ext_source_mean`
(0.487, close to the TN mean of 0.545) — these are applicants whose
external credit scores looked comparatively favorable but who
nonetheless experienced repayment difficulty; the model's heavy reliance
on this feature (Section 1 of `GLOBAL_FEATURE_INTERPRETATION.md`)
plausibly contributes to these misses, though this is a correlational
observation, not a proven causal account of individual errors.

Missingness rates for these same features are low and roughly comparable
across all four categories (<23% even for the highest, `bureau_debt_to_credit_ratio`
in TP/FP rows) — errors do not appear concentrated among high-missingness
applicants for these specific features, consistent with Phase 4's
original finding.

## Subgroup analysis (validation set, locked model, threshold 0.65)

Full machine-readable results: `results/phase_6/subgroup_analysis_validation.csv`.
Performed on the validation set for the same reason as the error
analysis above (test labels unavailable). This is a genuinely new
analysis — Phase 4 did not perform subgroup breakdowns.

### Gender (`code_gender`)

| Subgroup | n | Positive rate | Recall | Precision | FPR | FNR |
|---|---|---|---|---|---|---|
| F | 40,392 | 6.96% | 0.399 | 0.244 | 0.093 | 0.601 |
| M | 21,111 | 10.20% | 0.545 | 0.271 | 0.167 | 0.455 |

Male applicants have a higher true positive rate in this validation
population (10.2% vs. 7.0%), and the model shows higher recall (0.545 vs.
0.399) and higher false-positive rate (0.167 vs. 0.093) for male
applicants at this threshold. This is a measured difference in operating
characteristics between subgroups present in the data — it is **not**
evaluated here against any legal or regulatory fairness standard, and no
claim is made about whether this difference is acceptable, discriminatory,
or actionable; that determination is outside this project's scope and
would require domain/legal expertise this analysis does not have.

### Age band (`age_years`, quantile-informed bins)

| Subgroup | n | Positive rate | Recall | Precision | FPR | FNR |
|---|---|---|---|---|---|---|
| <30 | 9,100 | 11.57% | 0.582 | 0.255 | 0.222 | 0.418 |
| 30-40 | 16,529 | 9.64% | 0.518 | 0.268 | 0.151 | 0.482 |
| 40-50 | 15,309 | 7.48% | 0.444 | 0.256 | 0.104 | 0.556 |
| 50-60 | 13,442 | 5.90% | 0.339 | 0.236 | 0.069 | 0.661 |
| 60+ | 7,123 | 5.33% | 0.213 | 0.258 | 0.035 | 0.787 |

A clear monotonic pattern: both the true positive rate and the model's
recall decrease with age, while false-positive rate also decreases with
age. Younger applicants are both genuinely more likely to experience
repayment difficulty in this data and more likely to be correctly flagged
by the model; older applicants are missed more often (FNR rises to 0.787
for 60+) but also flagged incorrectly less often. All age bands have
sufficient sample size (≥7,000 rows) for this comparison to be considered
statistically reliable at this resolution.

### Education (`name_education_type`)

| Subgroup | n | Positive rate | Recall | Precision | FPR | FNR |
|---|---|---|---|---|---|---|
| Academic degree | 33 | 0.00% | — (0 positives) | 0.000 | 0.242 | — |
| Higher education | 15,076 | 5.47% | 0.302 | 0.228 | 0.059 | 0.698 |
| Incomplete higher | 2,084 | 8.73% | 0.423 | 0.227 | 0.138 | 0.577 |
| Lower secondary | 751 | 10.52% | 0.532 | 0.302 | 0.144 | 0.468 |
| Secondary / secondary special | 43,559 | 8.91% | 0.497 | 0.262 | 0.137 | 0.503 |

**"Academic degree" (n=33) is explicitly flagged as statistically
unreliable** — zero positive cases in this validation subsample means
recall and FNR cannot be computed at all for this subgroup, and no
conclusion should be drawn from its precision/FPR figures either. Among
the four remaining, adequately-sized education categories, lower
educational attainment is associated with both higher true positive rates
and higher model recall, mirroring the age pattern.

### Income band (`amt_income_total`, validation-set quartiles)

| Subgroup | n | Positive rate | Recall | Precision | FPR | FNR |
|---|---|---|---|---|---|---|
| Q1 (low) | 20,195 | 8.49% | 0.484 | 0.268 | 0.123 | 0.516 |
| Q2 | 10,602 | 8.72% | 0.473 | 0.253 | 0.133 | 0.527 |
| Q3 | 16,574 | 8.23% | 0.468 | 0.256 | 0.122 | 0.532 |
| Q4 (high) | 14,132 | 6.81% | 0.408 | 0.243 | 0.093 | 0.592 |
| all quartiles | — | — | reliable (all n ≥ 10,000) | — | — | — |

Income shows a weaker, less monotonic relationship than age or education
— the lowest three quartiles are fairly similar to each other, with only
the highest-income quartile showing a clearly lower positive rate and
recall.

## Scope limits, stated explicitly

No claim is made that any of these subgroup differences reflect unlawful
discrimination, unfair treatment, or a violation of any regulatory
standard — this analysis reports measured operating-characteristic
differences across subgroups already present in the dataset, nothing
more. Protected-status inference beyond what the dataset explicitly
encodes (gender, a coarse education category, and derived age/income
bands) was not attempted. The "Academic degree" education subgroup is
unreliable due to small sample size and is reported as such rather than
silently included in any summary conclusion.
