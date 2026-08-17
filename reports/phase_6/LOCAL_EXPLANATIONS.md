# Phase 6 — Local (Applicant-Level) Explanations

Full machine-readable data: `results/phase_6/local_explanations.json`,
`results/phase_6/local_explanation_selected_ids.json`.

## Selection method

Test-set true labels do not exist (see `TEST_EVALUATION.md`), so
applicants for this exercise were selected from the same deterministic,
class-stratified 5,000-row internal-validation SHAP sample used for
global interpretation (`RandomState(42)`) — the only population with both
genuine ground-truth labels and computed SHAP values. Within that sample,
four confusion-matrix categories were formed at the locked threshold
(0.65): True Positive (n=203 in sample), False Positive (n=529), False
Negative (n=200), True Negative (n=4,068). **One applicant was selected
deterministically from each category — the lowest `sk_id_curr` in that
category** — to avoid any cherry-picking or narrative-driven selection.

`sk_id_curr` is used only as an internal identifier; no other personally
identifying information is exposed below.

## Applicant 102768 — True Positive (correctly flagged as high risk)

Predicted probability: **0.784** (classified positive at threshold 0.65;
true label = repayment difficulty).

Top risk-*increasing* contributors: `ext_source_mean` (value 0.234, a
relatively low combined external-source score), `annuity_to_credit_ratio`
(0.079), `ext_source_3` (0.159), `inst_total_paid`, `ext_source_2`
(0.124).

Top risk-*decreasing* contributors: `ext_source_1` (0.420, a
comparatively higher individual bureau score, pulling risk down even
while the combined mean was low), `inst_max_payment_delay` (-16, i.e. no
history of late payment by this measure), `inst_late_payment_ratio` (0.0,
no late-payment history), `bureau_avg_credit_duration_days`,
`bureau_debt_to_credit_ratio`.

The model relies most heavily on this applicant's below-average combined
external credit score to drive the prediction upward, despite a clean
installment-payment history pulling in the opposite direction — the
external-score signal dominates.

## Applicant 100259 — False Positive (incorrectly flagged as high risk)

Predicted probability: **0.688** (classified positive; true label = no
repayment difficulty).

Top risk-*increasing* contributors: `ext_source_mean` (0.379, below
average), `pos_avg_instalments_remaining` (18.3, relatively many
remaining installments), `code_gender`, `prev_avg_credit_to_application_ratio`
(1.17), `cc_avg_drawings_atm` (a large average ATM drawing amount on
revolving credit).

Top risk-*decreasing* contributors: `age_years` (56.6, an older
applicant), `credit_to_goods_ratio` (1.0, a conservatively-structured
loan), `days_employed_clean`, `inst_total_paid` (a large historical
repayment total), `inst_most_recent_delay` (-3, no meaningful recent
delay).

For this applicant, the model relied heavily on a moderate external-score
value and heavier active revolving-credit usage, but the true outcome was
no repayment difficulty — the model's risk-increasing signals
(particularly ATM drawing behavior and outstanding installment count)
were not, in this case, predictive of the actual outcome. This is
presented as a measured pattern, not an explanation of *why* this
specific applicant did not default.

## Applicant 101073 — False Negative (incorrectly cleared, true difficulty)

Predicted probability: **0.518** (classified negative at threshold 0.65,
just below it; true label = repayment difficulty).

Top risk-*increasing* contributors: `inst_total_paid` (a large historical
repayment amount, unusually contributing toward risk for this applicant),
`amt_annuity` (44,671.5, a large annuity), `bureau_debt_to_credit_ratio`
(0.698, high bureau debt relative to credit), `ext_source_3` (0.234, low),
`bureau_max_overdue_ever`.

Top risk-*decreasing* contributors: `ext_source_1` (0.796, a high
individual bureau score, strongly pulling risk down), `prev_avg_credit_to_application_ratio`
(0.605, conservative prior loans), `credit_to_goods_ratio` (1.08),
`inst_max_payment_delay` (-20, no late-payment history),
`prev_avg_amt_credit`.

This applicant's high `ext_source_1` score dominated the prediction
toward "low risk" despite several offsetting signals (high bureau debt
ratio, low `ext_source_3`), and the true outcome was repayment
difficulty. The predicted probability (0.518) was close to, but below,
the 0.65 threshold — this is a borderline case, not a confident miss.

## Applicant 100086 — True Negative (correctly cleared)

Predicted probability: **0.550** (classified negative at threshold 0.65;
true label = no repayment difficulty).

Top risk-*increasing* contributors: `ext_source_mean` (0.384, below
average), `ext_source_3` (0.199, low), `bureau_max_overdue_ever`,
`inst_late_payment_ratio` (0.217), `age_years` (39.1).

Top risk-*decreasing* contributors: `name_education_type` (higher
education level, pulling risk down), `pos_avg_instalments_remaining`
(2.5, few remaining installments), `code_gender`,
`prev_avg_credit_to_application_ratio` (0.952), `annuity_to_credit_ratio`
(0.032, a low ratio).

For this applicant, several risk-increasing signals were present
(below-average external scores, some late-payment history) but were
outweighed by education level, a nearly-completed prior installment
schedule, and a conservative annuity-to-credit ratio — resulting in a
predicted probability just above the midpoint but below the 0.65
threshold, correctly matching the true outcome.

## Important framing

These are **model explanations describing which inputs most influenced
this specific prediction** — they are not financial advice, not a
statement about the applicant's actual creditworthiness, and not a causal
account of why any individual applicant did or did not experience
repayment difficulty. SHAP values decompose *this model's* prediction;
they do not establish real-world causation.
