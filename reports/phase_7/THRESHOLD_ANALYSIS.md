# Phase 7 Experiment 17 — Threshold & Operating-Point Analysis

Full machine-readable output: `results/phase_7/threshold_operating_points.csv`.
Figure: `figures/phase_7/threshold_tradeoffs.png`. **Reused directly from
`results/phase_4/threshold_metrics.csv`** (the locked model's own
original 19-point 0.05-step validation sweep, which already includes
0.30, 0.50, 0.65, 0.70, and 0.80 exactly) — no recomputation, no
retraining, no new threshold sweep performed.

## Operating points

| Threshold | Precision | Recall | F1 | Specificity | FPR | FNR | TP | TN | FP | FN | % classified positive |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.30 | 0.129 | 0.873 | 0.225 | 0.483 | 0.517 | 0.127 | 4,332 | 27,313 | 29,225 | 633 | 54.56% |
| 0.50 | 0.191 | 0.666 | 0.296 | 0.752 | 0.248 | 0.334 | 3,308 | 42,493 | 14,045 | 1,657 | 28.21% |
| **0.65 (locked)** | **0.257** | **0.463** | **0.331** | **0.883** | **0.117** | **0.537** | **2,297** | **49,904** | **6,634** | **2,668** | **14.52%** |
| 0.70 | 0.286 | 0.383 | 0.328 | 0.916 | 0.084 | 0.617 | 1,903 | 51,798 | 4,740 | 3,062 | 10.80% |
| 0.80 | 0.378 | 0.215 | 0.274 | 0.969 | 0.031 | 0.785 | 1,066 | 54,786 | 1,752 | 3,899 | 4.58% |

## What each operating point prioritizes

**0.30** prioritizes **recall above all else**: it catches 87.3% of
applicants who genuinely experience repayment difficulty, at the cost of
flagging 54.6% of the entire validation population as high-risk and a
precision of only 12.9% (roughly 7 false alarms for every true positive
among flagged applicants). This point is appropriate only if missing a
genuinely at-risk applicant is considered far more costly than
over-flagging low-risk applicants, and if a downstream process can absorb
a majority of the population being flagged for review.

**0.50** is a moderate middle ground: recall 66.6%, precision 19.1%,
28.2% of the population flagged. This is the "default" naive threshold
(the midpoint of the [0,1] probability range) rather than one chosen for
any particular property.

**0.65 (locked)** is the current operating point, chosen in Phase 4 by
maximum F1 — the single point where the harmonic mean of precision and
recall is highest across the full sweep (F1 = 0.331, the maximum value
anywhere in the 19-point sweep). It flags 14.5% of the population, catches
46.3% of genuinely at-risk applicants, and achieves 25.7% precision. This
represents a genuine, principled statistical balance point between
catching risk and avoiding excessive false alarms — F1 does not
correspond to any business-cost tradeoff, since none has been validated
or assumed.

**0.70** prioritizes **precision and specificity more than 0.65**: fewer
false alarms (4,740 vs. 6,634) and much higher specificity (0.916 vs.
0.883), at the cost of missing more genuinely at-risk applicants (recall
drops from 46.3% to 38.3%). F1 (0.328) is nearly identical to 0.65's
(0.331) — these two points are close to statistically interchangeable on
F1 alone, differing mainly in *which* error type they favor.

**0.80** prioritizes **precision and minimizing false alarms above all
else**: only 4.6% of the population flagged, specificity 96.9%, but
recall collapses to 21.5% — the large majority of genuinely at-risk
applicants (78.5%) would be missed. This point is appropriate only if
false positives are considered far more costly than false negatives.

## No cost model, by design

**No monetary or business cost matrix is assumed or invented anywhere in
this analysis.** There is currently no validated cost figure for a false
positive (incorrectly flagging a low-risk applicant) versus a false
negative (missing a genuinely at-risk applicant) available to this
project. Each operating point above is described purely in terms of its
measured statistical tradeoff — which error type it favors and by how
much — not in terms of which one is "better" in a business sense, which
cannot be determined without that missing cost information.

## Recommendation

**The locked threshold, 0.65, remains the reference operating point.**
This analysis did not surface a compelling, explicitly justified reason
to change it: 0.65 is the maximum-F1 point on the model's own validation
sweep, and while 0.70 achieves a very similar F1 with a different
precision/recall balance, choosing between them requires exactly the kind
of cost information this project does not have and is instructed not to
invent. **The threshold is not changed by this experiment.** If a future
phase obtains genuine business cost information for false positives vs.
false negatives, this table (and the full 19-point sweep in
`results/phase_4/threshold_metrics.csv`) provides the empirical basis for
a cost-informed re-selection — that re-selection is not performed here.
