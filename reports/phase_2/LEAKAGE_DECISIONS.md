# Phase 2 — Leakage Decisions

Every feature family in `applicant_features`, classified SAFE / AMBIGUOUS /
EXCLUDED, per project rule §16. This extends Phase 1's leakage assessment
(`reports/phase_1/PHASE_1_REPORT.md` §6) from "is the raw field safe" to
"is the engineered feature built from it safe".

## SAFE

### Application-derived features
Every column in `application_base` is either a raw application-time field
(income, demographics, external scores — all available at the moment of
application by construction) or a derived ratio of two such fields. None
depend on any information from after the current application. `TARGET`
itself is carried through as the label column and is **never used as an
input to any other feature's calculation** (verified by inspection of
`feature_queries.sql` — `target` appears only in `application_base`'s own
SELECT list, never in a `WHERE`/aggregation expression elsewhere).

### Bureau features
All aggregates over `bureau`, keyed by `DAYS_CREDIT` (verified empirically
in Phase 1 to be always `<= 0` — every bureau credit was opened before or
at the current application). `bureau_avg_credit_duration_days` uses
`DAYS_CREDIT_ENDDATE`, which can be positive (a still-active external
credit's *scheduled* future maturity date) — this is a contractual term
known at the time the external credit was originated, not information about
what actually happened after the current application, so it is SAFE by the
same reasoning as Phase 1 §6.

### Previous-application features
All aggregates over `previous_application`, keyed by `DAYS_DECISION`,
verified empirically (Phase 1 §9) to be always in `[-2922, -1]` — every
previous application's decision was made strictly before the current
application, with zero same-day cases.

### POS/Cash, credit-card, and installment features
All three source tables' `MONTHS_BALANCE` / `DAYS_INSTALMENT` /
`DAYS_ENTRY_PAYMENT` fields were verified empirically in Phase 1 (§9) to be
always strictly negative — every recorded event in these three tables
happened strictly before the current application, with zero same-month/
same-day cases. This is the strongest evidence available in this dataset
against temporal leakage.

## AMBIGUOUS

### `bureau_balance` features (both variants)
`bureau_balance.MONTHS_BALANCE = 0` (2.24% of rows, 610,965 rows,
Phase 1 §6/§9) represents the bureau credit's status in the *same calendar
month* as the current application. Whether that specific monthly snapshot
was actually known to the lender at the moment of the application decision,
or was recorded/updated later in that same month (i.e., partially
after-the-fact), cannot be determined from the data. **Decision, per project
instruction §11**: build both variants rather than choosing one — `_safe`
(`MONTHS_BALANCE < 0` only) and `_ablation` (`MONTHS_BALANCE <= 0`,
includes month 0). Phase 4 should train comparable models with each variant
and measure whether including the ambiguous month materially changes
performance; if it doesn't, prefer `_safe` for the production feature set on
conservative-leakage grounds even without a measurable difference.

## EXCLUDED

Nothing in Phase 2 was excluded purely for leakage reasons (the two tables
with the most temporal ambiguity, `bureau_balance`, was handled via the
SAFE/ABLATION split above rather than exclusion). `credit_currency` was
excluded from `bureau_features`, but for a **redundancy** reason (99.92%
single value), not a leakage reason — see `DATA_CLEANING_DECISIONS.md` §3.
The ~40 building/apartment `_AVG`/`_MODE`/`_MEDI` columns and the 20
individual `FLAG_DOCUMENT_*` flags were excluded/consolidated from
`application_base` for **redundancy/interpretability** reasons (see
`FEATURE_PROPOSAL.md` §1), not leakage — all are application-time fields and
would be SAFE if included.

## Explicit non-findings

No feature anywhere in `applicant_features` was found to depend on
information only available after the current application's outcome is
known. This mirrors Phase 1's conclusion (§6): the only post-outcome field
in the entire dataset is `TARGET` itself, and it is never read by any
feature-construction expression in `feature_queries.sql`.

## Threshold assumptions flagged as assumptions, not facts

Two features use a "30 days" (or "31-60/61-90" bucket) severity threshold
that is **not** independently derived from Home Credit's own documentation
of what counts as "payment difficulty" — it mirrors the informal framing
used when introducing `TARGET` ("late payment more than X days"), chosen
for interpretability, not copied from an official definition:
`pos_severe_dpd_incidence` (`SK_DPD >= 30`) and `inst_severe_late_count`
(`payment_delay > 30`). These are documented assumptions, and are
**not** leakage — the underlying `SK_DPD`/`payment_delay` values themselves
are confirmed SAFE (backward-looking); only the specific numeric threshold
used to bucket them is a judgment call, not derived from the label.
