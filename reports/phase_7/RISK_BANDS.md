# Phase 7 Experiment 16 — Risk-Band Design

Full machine-readable output: `results/phase_7/risk_bands.csv`. Figure:
`figures/phase_7/risk_band_event_rates.png`. All computed on the
**61,503-row internal validation set** using the **locked model's raw
score** (per Experiment 15's recommendation to retain raw output as the
ranking score — calibrated probability bands were not built, since
calibration was not adopted).

## Three schemes compared

**Quintile (5 equal-population bands)** and **decile (10 equal-population
bands)** bin applicants by raw-score rank, guaranteeing equal group sizes
regardless of score distribution shape. **Threshold-anchored 3-band**
uses the two thresholds already given interpretable meaning elsewhere in
this project (0.30 and 0.65, both members of the original Phase 4
19-point sweep) as band boundaries, producing unequal group sizes but
boundaries tied to already-documented operating points rather than
arbitrary percentiles.

## Results

### Quintiles

| Band | n | % of population | Observed TARGET=1 rate | Mean score |
|---|---|---|---|---|
| Q1 (lowest score) | 12,301 | 20.00% | 1.20% | 0.103 |
| Q2 | 12,300 | 20.00% | 2.86% | 0.212 |
| Q3 | 12,301 | 20.00% | 4.86% | 0.330 |
| Q4 | 12,300 | 20.00% | 9.23% | 0.486 |
| Q5 (highest score) | 12,301 | 20.00% | 22.22% | 0.723 |

### Deciles

| Band | n | % | Observed rate | Mean score |
|---|---|---|---|---|
| D1 | 6,151 | 10.00% | 0.96% | 0.073 |
| D2 | 6,150 | 10.00% | 1.43% | 0.133 |
| D3 | 6,150 | 10.00% | 2.49% | 0.185 |
| D4 | 6,150 | 10.00% | 3.24% | 0.239 |
| D5 | 6,151 | 10.00% | 4.24% | 0.297 |
| D6 | 6,150 | 10.00% | 5.48% | 0.363 |
| D7 | 6,150 | 10.00% | 7.45% | 0.441 |
| D8 | 6,150 | 10.00% | 11.01% | 0.532 |
| D9 | 6,150 | 10.00% | 14.70% | 0.645 |
| D10 | 6,151 | 10.00% | 29.74% | 0.800 |

### Threshold-anchored 3-band (boundaries at 0.30 and 0.65)

| Band | n | % of population | Observed TARGET=1 rate | Mean score | Precision if band = positive flag |
|---|---|---|---|---|---|
| Low (score < 0.30) | 27,946 | 45.44% | 2.27% | 0.173 | 0.0227 |
| Medium (0.30–0.65) | 24,626 | 40.04% | 8.26% | 0.454 | 0.0826 |
| High (score ≥ 0.65) | 8,931 | 14.52% | 25.72% | 0.763 | 0.2572 |

**Consistency check**: the High band's observed rate (25.72%, which is
identical to its precision when the whole band is treated as a positive
flag) exactly matches the locked model's published precision at threshold
0.65 (0.2572, from `results/phase_4/threshold_metrics.csv`) — this is a
direct mathematical identity (precision at a threshold *is* the observed
event rate among everyone scored above it), confirming the risk-band
computation is correct and consistent with all prior phases.

## Comparison of schemes

All three schemes show a **monotonically increasing observed event rate**
from lowest to highest band — from 0.96% (decile D1) to 29.74% (decile
D10), a roughly 31× spread. This monotonicity, checked directly rather
than assumed, is the core evidence that the raw score meaningfully
stratifies risk even though (per Experiment 15) it should not be read as
a literal probability. Deciles offer the finest resolution and the widest
observed spread; quintiles are coarser but easier to communicate;
the threshold-anchored 3-band scheme ties directly to already-adopted
operating points (0.30, 0.65) and gives unequal group sizes that
reflect the actual score distribution's shape (nearly half the validation
population scores below 0.30).

## Recommendation

**No single scheme is asserted as uniquely correct.** For a use case
needing fine-grained risk stratification (e.g., a range of possible
review priorities), deciles are most defensible — they are the most
finely resolved. For a use case needing a small number of interpretable
categories tied to already-adopted operating points, the threshold-
anchored 3-band scheme is most defensible, since its boundaries already
have documented meaning elsewhere in this project (0.30 and 0.65 both
appear in `results/phase_4/threshold_metrics.csv` and
`results/phase_7/threshold_operating_points.csv`). **Neither the quintile
nor decile bands are anchored to the locked classification threshold at
all** — they are purely descriptive rank groupings, independent of the
0.65 classification decision.

## Naming discipline (explicit)

These bands are **descriptive/modeling constructs only**. None of them
are labeled, and none of them should be interpreted as, "approved,"
"rejected," "creditworthy," "financially safe," or "legally compliant."
The model predicts repayment difficulty; it does not determine lending
eligibility. Band names used throughout this report ("Low," "Medium,"
"High," "Q1"–"Q5," "D1"–"D10") describe relative model score only.
