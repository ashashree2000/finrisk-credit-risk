# Phase 7 Experiment 18 — Subgroup Stability Review

Full machine-readable output: `results/phase_7/subgroup_analysis.csv`
(Phase 6's subgroup metrics with 95% Wilson score confidence intervals
added), `results/phase_7/subgroup_risk_band_distribution.csv` (each
subgroup's distribution across the Experiment 16 threshold-anchored
Low/Medium/High risk bands). Figure:
`figures/phase_7/subgroup_operating_characteristics.png`. All computed on
the internal validation set — the held-out test set has no labels and was
not used.

**This is not a formal fairness, discrimination, bias, or legal/regulatory
compliance assessment.** No such claim is made anywhere in this report.
This is a statistical stability review: which subgroup differences are
well-supported by the data (narrow, non-overlapping confidence intervals)
versus which are noise from small samples.

## Method

Added 95% Wilson score confidence intervals (a standard, appropriately
conservative method for proportions, chosen over the normal approximation
because several subgroup positive-case counts are in the low hundreds) to
Phase 6's existing recall, precision, and FPR estimates. A subgroup is
additionally flagged unreliable if it has fewer than 30 positive cases
(the recall denominator), on top of Phase 6's existing n≥500 threshold.

## Stable, well-supported patterns

**Gender.** Recall: F 39.9% (95% CI [38.1%, 41.7%]), M 54.5% (95% CI
[52.4%, 56.6%]) — **the confidence intervals do not overlap**, meaning
this recall gap (male applicants who genuinely experience difficulty are
substantially more likely to be caught by the model) is statistically
robust, not sampling noise. FPR shows the same pattern in reverse
direction and magnitude (F 9.3% vs. M 16.6%, non-overlapping CIs).

**Age.** A clear, monotonic recall gradient across all 5 bands, from 58.2%
(under-30, CI [55.2%, 61.2%]) down to 21.3% (60+, CI [17.5%, 25.7%]) —
adjacent bands' CIs are narrow and the overall trend spans a much wider
range than any single band's CI width, indicating a genuine, stable
age-related pattern rather than noise. The risk-band distribution
confirms this independently: 26.4% of under-30 applicants fall in the
High risk band vs. 4.4% of 60+ applicants.

**Education.** Among the four adequately-sized categories, recall ranges
from 30.2% (Higher education, CI [27.2%, 33.4%]) to 53.2% (Lower
secondary, CI [42.3%, 63.8%]) — the extremes have non-overlapping CIs,
though "Lower secondary" (n=751, 79 positive cases) has a visibly wider
interval than the larger categories and should be read with correspondingly
less precision.

## Potentially important, but less certain

**Income band** shows a smaller, more gradual recall decline (48.4% for
Q1/low income down to 40.8% for Q4/high income) — the extreme bands' CIs
([46.0%,50.7%] vs. [37.8%,43.9%]) do not overlap, so this is likely a
real, if modest, pattern, but the effect size is smaller than gender or
age and the middle two quartiles are statistically indistinguishable from
each other.

## Statistically unreliable

**"Academic degree" education subgroup (n=33)**: zero positive cases in
this validation subsample. Recall and FNR are undefined (division by
zero); the positive-rate 95% CI is extremely wide ([0%, 10.4%]).
**No conclusion of any kind should be drawn from this subgroup** — it is
excluded from every pattern statement above and should be excluded from
any future summary.

## Areas that would require domain/legal review before any deployment decision

The gender and age recall/FPR gaps identified above are statistically
stable, not statistical noise — but **whether these gaps are acceptable,
problematic, or actionable in a lending context is a question this
project has no basis to answer.** That determination requires domain
expertise in fair-lending regulation (which varies by jurisdiction), a
formal fairness methodology (e.g., specific parity criteria appropriate
to the deployment context), and legal review — none of which this
analysis performed or is qualified to perform. This report's contribution
is limited to establishing which differences are statistically real
(gender, age, and to a lesser extent education/income) versus which are
sampling noise (the Academic degree subgroup) — a necessary but far from
sufficient input to any such future review.

## Summary table: reliability classification

| Dimension | Statistically stable pattern found | Effect size | Reliable for conclusions |
|---|---|---|---|
| Gender | Yes (recall, FPR) | Large (non-overlapping CIs) | Yes (n=40,392 / 21,111) |
| Age band | Yes (recall, monotonic) | Large (58%→21% recall) | Yes (all bands n≥7,123) |
| Education (4 of 5 categories) | Yes (recall) | Moderate-large | Yes, except Academic degree |
| Education (Academic degree) | Cannot assess | N/A | **No — n=33, 0 positive cases** |
| Income band | Yes (recall, modest) | Small-moderate | Yes (all bands n≥10,602) |
