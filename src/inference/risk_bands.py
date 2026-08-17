"""Phase 8A Step 6 — risk-band assignment.

Reuses the Phase 7 `threshold_anchored_3band` scheme
(`results/phase_7/risk_bands.csv`) -- the only one of the three Phase 7
schemes defined by fixed, population-independent score cutpoints (0.30
and 0.65), and the one `reports/phase_7/RISK_BANDS.md` itself recommends
for "a small number of interpretable categories tied to already-adopted
operating points." The quintile/decile schemes are defined by percentiles
of one specific historical validation population and are not
meaningfully reusable for scoring a single new applicant in isolation, so
they are intentionally not reused here.

Bands are descriptive constructs only -- never "approved," "rejected,"
"safe," or "creditworthy" (per Phase 7's own explicit naming discipline,
carried forward unchanged here).
"""
from __future__ import annotations

LOW_MEDIUM_BOUNDARY = 0.30
MEDIUM_HIGH_BOUNDARY = 0.65  # identical to the locked classification threshold

LOW_BAND_LABEL = "Low model-risk band"
MEDIUM_BAND_LABEL = "Medium model-risk band"
HIGH_BAND_LABEL = "High model-risk band"


def assign_risk_band(score: float) -> str:
    """Map a raw model score to one of the Phase 7 threshold-anchored bands.

    score < 0.30            -> Low model-risk band
    0.30 <= score < 0.65     -> Medium model-risk band
    score >= 0.65            -> High model-risk band  (matches the locked
                                classification threshold exactly)
    """
    if score < LOW_MEDIUM_BOUNDARY:
        return LOW_BAND_LABEL
    if score < MEDIUM_HIGH_BOUNDARY:
        return MEDIUM_BAND_LABEL
    return HIGH_BAND_LABEL
