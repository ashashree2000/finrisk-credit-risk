# Phase 6 Errors

## No errors encountered

Phase 6 ran without any script failures, dependency conflicts, or data
defects. The one dependency addition (`shap==0.49.1`, installed via
`pip install shap --break-system-packages` for Step 7's global/local
interpretability analysis) installed cleanly on the first attempt with no
conflicts against the existing environment (scikit-learn 1.7.2, xgboost
2.1.4, numpy 2.2.6).

## Not an error, but the single most consequential finding of Phase 6

The held-out test set's `target` column is null for all 48,744 rows (0
populated labels). This was not a bug introduced anywhere in this
project — it was already asserted by Phase 4's own code
(`src/models/final_model.py`: `assert df_test["target"].isna().all()`)
and independently re-verified in Phase 6 Step 3. It reflects the genuine
structure of the Home Credit Default Risk Kaggle dataset: `application_test.csv`
never included `TARGET`; those labels were retained by Kaggle for private
competition scoring and have never been publicly released.

This finding determined the shape of the rest of Phase 6: Steps 4, 5, and
the labeled portions of Steps 9-10 as originally specified (which assume
test labels exist) could not be executed as written. Rather than invent
metrics or silently substitute validation numbers as if they were test
numbers, this was reported explicitly (see
`reports/phase_6/TEST_EVALUATION.md`, `results/phase_6/test_label_availability.json`)
and the label-dependent analyses (calibration evaluation, error analysis,
subgroup analysis, local explanations) were performed on the internal
validation set instead, with that substitution stated plainly at each
point rather than presented as if it were the requested test-set
analysis.

## Reproducibility verification (not an error, a check that passed)

As part of Step 4, both a reload of Phase 4's originally-cached fitted
pipeline (fit under xgboost 2.0.3, reloaded under 2.1.4) and a completely
fresh refit (performed today under xgboost 2.1.4, identical code path and
data) were checked against Phase 4's published `final_test_predictions.csv`.
Both matched to within 2.98×10⁻⁸ — floating-point noise, not a
meaningful difference. This confirms the xgboost version upgrade
performed in Phase 5 did not alter this specific model in any way that
matters, extending the verification already done in Phase 5 (which
checked the validation-fitted pipeline) to the all-data-refit pipeline
used for test predictions.
