# Phase 3 Errors

Three issues this phase: one genuine Phase 2 SQL defect (required under
project rule to document with problem/evidence/correction/impact since it
meant editing frozen Phase 2 SQL), and two Phase 3-internal performance/
correctness bugs in newly-written EDA/visualization code.

## 1. Cross-engine column-casing bug in `database/feature_queries.sql` (genuine Phase 2 SQL defect, fixed in Phase 3)

**Problem**: Loading `applicant_features` into pandas via DuckDB's `.df()`
(`SELECT * FROM applicant_features`) raised `KeyError: 'sk_id_curr'` inside
`src/eda/compute_eda.py::load_dataframe`, even though Phase 2's own
`validate_features.py` had passed cleanly referencing the same column by
that exact lowercase name.

**Evidence**: `DESCRIBE applicant_features` showed 29 columns retaining
their original uppercase source-CSV casing (`SK_ID_CURR`, `TARGET`,
`AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `AMT_GOODS_PRICE`,
`CNT_CHILDREN`, and 22 others) mixed in with lowercase engineered columns
(`bureau_credit_count`, `prev_app_count`, etc.). Root cause: DuckDB
preserves the source catalog's original case for any `SELECT` column that
is not given an explicit alias; Phase 1's `read_csv_auto` had preserved the
original uppercase CSV headers when materializing the raw tables, and
`application_base`'s outer `SELECT` in `feature_queries.sql` passed 29
columns through unaliased (e.g. `sk_id_curr,` referencing the underlying
`SK_ID_CURR` column, rendered as `SK_ID_CURR` in the output because no `AS`
clause was present). The same applied to the `SK_ID_CURR`/`SK_ID_BUREAU`
GROUP BY pass-through columns in 6 of the other 7 views/CTEs
(`bureau_features`, `bureau_balance_by_bureau`, `bureau_balance_features`,
`previous_application_features`, `pos_features`, `credit_card_features`,
`installment_features`). This is a genuine bug, not a cosmetic one, for two
reasons: (a) it directly contradicts the project's documented lowercase
snake_case naming convention (`database/README.md`), and (b) it meant the
SQL was **not actually cross-engine portable** as its own file header
claimed — PostgreSQL folds unaliased identifiers to lowercase by default,
so the exact same query text would silently produce differently-cased
output columns on Postgres vs. DuckDB, which is precisely the kind of
portability gap the project's dual-engine design was meant to avoid.

**Correction**: added explicit `AS <lowercase_name>` aliases to all 29
affected pass-through columns in `application_base`'s outer `SELECT`, plus
the `sk_id_curr`/`sk_id_bureau` pass-through references in the GROUP BY/
SELECT lists of the 6 other affected views (e.g. `b.sk_id_curr AS sk_id_curr`).
No aggregation logic, join logic, or filtering logic was changed —
only explicit aliasing was added to already-correct column references.

**Impact / verification**: rebuilt `applicant_features` from the corrected
SQL (`python -m src.features.build_features`); `DESCRIBE applicant_features`
confirmed 0 non-lowercase columns remaining (down from 29). Re-ran Phase
2's own `python -m src.features.validate_features` against the rebuilt
table as a regression check: `overall_pass: True`, 356,255 rows (unchanged),
grain still one row per `SK_ID_CURR`, target distribution still exactly
282,686/24,825 — confirming the fix changed only column naming, not any
data value, row count, or aggregation result. This required editing Phase
2 SQL, which is only permitted under project rule when a genuine bug is
discovered; the reasoning above (naming-convention violation + portability
claim contradiction, not just an aesthetic preference) is the justification
for treating this as a genuine bug rather than a stylistic Phase 3 opinion
about Phase 2 work.

## 2. `compute_eda.py` timeout risk from unvectorized Spearman correlation and full-scale mutual information (fixed before final run)

**Problem**: an early version of Part 6 (correlation/redundancy analysis)
computed Spearman correlation for each of the ~100+ high-Pearson-correlation
pairs via a per-pair `scipy.stats.spearmanr` call over all 356,255 rows,
which took roughly 2 minutes on its own — combined with the rest of the
script, this risked exceeding this environment's ~170-180s hard wall-clock
cap per shell command. Part 8 (mutual information) had the same risk:
`sklearn.feature_selection.mutual_info_classif`'s k-NN-based estimator does
not scale well to 307,511 rows across 114 numeric features.

**Fix**: Part 6 was rewritten to compute Spearman with a single vectorized
call, `df[involved_cols].corr(method='spearman')`, over just the union of
columns actually involved in a high-Pearson pair, rather than looping
`scipy.stats.spearmanr` once per pair. Part 8 was changed to compute mutual
information on a random `TARGET`-stratified sample of 50,000 train rows
(via `sklearn.model_selection.train_test_split(..., stratify=...)`) instead
of the full 307,511, with median imputation applied only for this one
calculation (not written back to the stored table) since
`mutual_info_classif` cannot handle NaN. Both the sampling choice and the
reason for it are documented in the script's docstring and surfaced
explicitly in `data/interim/phase3_eda_summary.json` (`mutual_information_note`)
and in `PHASE_3_REPORT.md` §8, so the result is never presented as if it
came from the full dataset.

**Impact / verification**: after both fixes, the full `compute_eda.py` run
completed in 61 seconds end-to-end (Part 6 correlation remained the single
slowest part at ~35s, well within budget). No numerical results from Parts
1-5, 7, 9, or 10 were affected by either fix (only Parts 6 and 8's internal
computation method changed, not their inputs).

## 3. `make_figures.py` — seaborn boxplot `palette` dict KeyError, and title/subplot overlap (both fixed)

**Problem A**: `fig_target_vs_feature` (figure 05) called
`sns.boxplot(..., palette={0: "#4C72B0", 1: "#C44E52"})`, which raised
`ValueError: The palette dictionary is missing keys: {'0', '1'}` — seaborn
treated the boxplot's x-axis categories as strings internally even though
the underlying `TARGET` column is integer 0/1, so the integer-keyed dict
didn't match.

**Fix A**: cast the label column to `int` explicitly before plotting, and
replaced the dict-based `palette` with a plain list, `palette=["#4C72B0", "#C44E52"]`,
combined with `hue=LABEL_COLUMN, legend=False` — sidesteps the
key-matching issue entirely by not relying on dict-key/category-label
correspondence.

**Problem B**: several figures' `fig.suptitle(...)` overlapped visually
with individual subplot titles (most visibly in figure 01).

**Fix B**: added `fig.tight_layout()` immediately before every `save(fig, out_dir, name)`
call across all 9 figure functions.

**Impact / verification**: all 9 figures regenerated successfully after
both fixes; figures 01 and 05 were visually spot-checked (opened and
reviewed) and confirmed to render correctly with no overlapping text and
correctly-colored/labeled boxplots.

## No other errors this phase

`src/eda/compute_eda.py` and `src/eda/make_figures.py` otherwise ran
cleanly after the fixes above — no further exceptions, no further timeouts,
no data-quality surprises that required additional correction.
