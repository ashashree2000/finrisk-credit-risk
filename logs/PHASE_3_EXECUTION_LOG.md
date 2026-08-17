# Phase 3 Execution Log

## Environment

Same as Phase 1/2 (`logs/PHASE_1_EXECUTION_LOG.md` → Environment): Ubuntu
22.04.5 (aarch64) assistant sandbox, Python 3.10.12, DuckDB 1.5.5 as the
working database (Postgres 16 remains the canonical, unexecuted target — no
change from Phase 1/2). Added this phase: `matplotlib`/`seaborn` with the
`Agg` backend for headless figure generation, `scipy.stats` for
skewness/entropy/point-biserial correlation, `sklearn.feature_selection.mutual_info_classif`
and `sklearn.model_selection.train_test_split` for the mutual-information
diagnostic.

## What happened, in order

1. Re-read `logs/PROJECT_STATE.json`, all Phase 1/2 reports,
   `database/feature_queries.sql`, `src/features/build_features.py`, and
   `src/features/validate_features.py` per the Phase 3 brief's required
   reading, confirming the exact `applicant_features` numbers (356,255
   rows, 125 columns) before using them anywhere.
2. Attempted to load `applicant_features` into pandas via DuckDB's `.df()`
   as the first EDA step — hit `KeyError: 'sk_id_curr'`. Investigated with
   `DESCRIBE applicant_features`, found 29 columns had retained uppercase
   source-CSV casing. Diagnosed the root cause (DuckDB's unaliased-column
   case-preservation behavior interacting with Phase 1's uppercase CSV
   headers) and confirmed it was a genuine bug, not a cosmetic issue,
   because it also broke the file's own cross-engine-portability claim.
   Full problem/evidence/correction/impact write-up: `logs/PHASE_3_ERRORS.md` #1.
3. Fixed `database/feature_queries.sql` by adding explicit `AS <lowercase_name>`
   aliases to all 29 affected pass-through columns (via a targeted
   string-replace script for the six smaller views, and manual `Edit` tool
   calls for the larger `application_base` block).
4. Rebuilt `applicant_features` (`python -m src.features.build_features`)
   and re-ran Phase 2's own validation suite
   (`python -m src.features.validate_features`) as a regression check —
   `overall_pass: True`, 356,255 rows unchanged, grain intact, target
   distribution unchanged. Verified `DESCRIBE applicant_features` now shows
   0 non-lowercase columns.
5. Built `src/eda/__init__.py` and `src/eda/compute_eda.py`, covering Parts
   1 (sanity), 2 (target), 3 (univariate), 4 (missingness), 5
   (target-vs-feature), 6 (correlation), 7 (outliers), 8 (association +
   mutual information), 9 (SAFE vs. ABLATION), and 10 (feature eligibility)
   of the Phase 3 brief.
6. First run of `python -m src.eda.compute_eda` risked exceeding this
   environment's ~170-180s per-command wall-clock cap: Part 6's
   per-pair `scipy.stats.spearmanr` loop took ~2 minutes on its own, and
   Part 8's `mutual_info_classif` over the full 307,511-row train set was
   identified as a second likely bottleneck before it could even run to
   completion. Fixed both (vectorized Spearman on the involved-column
   subset; 50,000-row `TARGET`-stratified sample for mutual information,
   documented explicitly as a sampling choice) — see
   `logs/PHASE_3_ERRORS.md` #2.
7. Re-ran `python -m src.eda.compute_eda`: completed successfully end-to-end
   in 61 seconds. Verified `data/interim/phase3_eda_summary.json` (~74KB),
   `feature_statistics.csv` (114 numeric features), `missingness_summary.csv`
   (122 features), `correlation_matrix.csv` (114x114) all written with real
   computed values.
8. Built `src/eda/make_figures.py` (9 figure functions per the Phase 3
   brief's required visualization categories). First run hit a seaborn
   `ValueError` on the boxplot's `palette` dict argument; fixed by casting
   the label column to `int` and using a list-based palette with
   `hue`/`legend=False` instead. Also fixed a title/subplot-overlap issue
   across all 9 figures by adding `fig.tight_layout()` before each save
   call. Full detail: `logs/PHASE_3_ERRORS.md` #3.
9. Re-ran `python -m src.eda.make_figures`: all 9 figures generated
   successfully to `reports/phase_3/figures/`. Visually spot-checked
   figures 01 (`target_distribution`) and 05 (`target_vs_feature_boxplots`)
   via the Read tool — both rendered correctly, no overlapping text,
   correctly colored/labeled.
10. Queried `data/interim/phase3_eda_summary.json` and the three CSV
    outputs directly (via inline Python) for every number needed in the 8
    markdown reports below — no report content was written from memory or
    estimation; every statistic quoted traces to a specific key in the
    JSON/CSV outputs.
11. Wrote `reports/phase_3/TARGET_ANALYSIS.md`, `FEATURE_DISTRIBUTIONS.md`,
    `MISSINGNESS_ANALYSIS.md`, `CORRELATION_ANALYSIS.md`,
    `OUTLIER_ANALYSIS.md`, `PREPROCESSING_PLAN.md` (model-specific design
    for Logistic Regression / Decision Tree / Random Forest / XGBoost, no
    pipeline implemented), `FEATURE_SELECTION_DECISIONS.md` (mechanical,
    auditable KEEP/KEEP WITH TRANSFORMATION/KEEP BUT HANDLE
    MISSINGNESS/DROP classification for all 125 columns, derived and saved
    to `data/interim/feature_selection_decisions.csv` for traceability),
    and `PHASE_3_REPORT.md` (master synthesis document covering the parts
    not given a standalone file: sanity check, full target-vs-feature
    results including all 8 categorical features, association/
    mutual-information findings, SAFE-vs-ABLATION write-up, and the
    feature eligibility table).
12. Wrote `logs/PHASE_3_ERRORS.md`, `logs/PHASE_3_COMMANDS.txt`, this file,
    and updated `logs/PROJECT_STATE.json` for Phase 3 completion.

## Validation performed

`src/eda/compute_eda.py`'s Part 1 sanity check is itself the primary
validation layer for this phase: row count (356,255) and unique-ID count
(356,255) match, train+test row counts (307,511 + 48,744) match, 0 infinite
values, 0 constant columns, 0 duplicate feature-column pairs (hash-screened
then `.equals()`-confirmed), 0 duplicate rows. Beyond that, every number
appearing in the 8 markdown reports was independently re-queried from the
underlying JSON/CSV files at the point of writing each report section (not
transcribed from an earlier summary), and the pre-EDA SQL fix was verified
by re-running Phase 2's own validation suite as a regression check (see
step 4 above) rather than assuming the fix was correct from code review
alone.

## Errors

See `logs/PHASE_3_ERRORS.md` for full detail on all three: (1) the genuine
Phase 2 SQL column-casing bug, found and fixed with regression verification;
(2) two EDA-script performance bottlenecks (Spearman loop, full-scale
mutual information), fixed via vectorization and documented sampling; (3) a
seaborn palette bug and a figure-layout overlap bug, both fixed with visual
re-verification.

## Decisions

- Fixed the Phase 2 SQL casing bug rather than working around it in Phase 3
  Python code, since the bug violated the project's own documented naming
  convention and portability claim — judged to meet the "genuine bug" bar
  required to touch frozen Phase 2 SQL.
- Computed mutual information on a 50,000-row `TARGET`-stratified sample
  rather than the full train set, explicitly documented as a tractability
  choice, not a modeling decision, and not applied to any output other than
  the one exploratory diagnostic table.
- Used a mechanical, re-derivable rule (DROP for non-features; KEEP WITH
  TRANSFORMATION for 0%-missing + skewed/outlier-flagged; KEEP BUT HANDLE
  MISSINGNESS for any missing%>0; KEEP otherwise) to produce the final
  125-row feature classification, rather than deciding case-by-case, so the
  result is auditable and reproducible from the already-saved CSVs.
- Did not drop, cap, or transform any feature in `applicant_features`
  itself — every outlier/skew/redundancy finding is documented as a Phase 4
  recommendation only, per project rule.
- Did not resolve the bureau_balance SAFE-vs-ABLATION choice; documented the
  distributional comparison (all 5 pairs r >= 0.99) and left the final
  choice to Phase 4's model-driven comparison.

## Assumptions

- The negative minimum found in `bureau_total_debt` (-6,981,558) is
  tentatively attributed to legitimate negative values in the raw
  `bureau.AMT_CREDIT_SUM_DEBT` source field (per general knowledge of Home
  Credit's documentation of this field); this was **not** independently
  re-verified against `bureau.csv` in Phase 3 and is flagged as an
  assumption in `OUTLIER_ANALYSIS.md`, not a confirmed fact.
- `amt_income_total`'s maximum value (117,000,000) is classified as a
  likely data-quality anomaly based on its statistical discontinuity from
  the rest of its own distribution (skew 403.6, a >130x jump from p99.9 to
  max), not from any external confirmation of a specific data-entry error.

## Files created

`src/eda/__init__.py`, `src/eda/compute_eda.py`, `src/eda/make_figures.py`;
`data/interim/phase3_eda_summary.json`, `feature_statistics.csv`,
`missingness_summary.csv`, `correlation_matrix.csv`,
`feature_selection_decisions.csv`; 9 files under `reports/phase_3/figures/`;
`reports/phase_3/PHASE_3_REPORT.md`, `TARGET_ANALYSIS.md`,
`FEATURE_DISTRIBUTIONS.md`, `MISSINGNESS_ANALYSIS.md`,
`CORRELATION_ANALYSIS.md`, `OUTLIER_ANALYSIS.md`, `PREPROCESSING_PLAN.md`,
`FEATURE_SELECTION_DECISIONS.md`; `logs/PHASE_3_ERRORS.md`,
`PHASE_3_COMMANDS.txt`, `PHASE_3_EXECUTION_LOG.md` (this file), updated
`logs/PROJECT_STATE.json`.

## Files modified

`database/feature_queries.sql` (the casing fix described in
`logs/PHASE_3_ERRORS.md` #1 — the only Phase 1/2 file touched this phase,
touched only because a genuine bug was found, per project rule).

## Next recommended step

External/self review of Phase 3 outputs before starting Phase 4. Per
project rule, do not begin ML model training, hyperparameter tuning, or any
API/UI/deployment work until this review has happened. See the final
execution summary (delivered to the user directly, not a file) for the
recommended Phase 4 plan.
