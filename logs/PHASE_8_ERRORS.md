# Phase 8A Errors

## No blocking errors

Phase 8A ran without script failures, dependency issues, or data
defects. `shap` (installed in Phase 6) was reused as-is.

## One self-caught test bug (not a data/methodology error)

`tests/test_phase8_inference.py::test_reproduction_uses_no_evaluation_metric`
initially failed because it searched `results/phase_8/sanity_check_reproduction.json`
for the substrings "roc_auc", "precision", etc. anywhere in the JSON --
including inside prose that legitimately *mentions* Phase 4's ROC-AUC/
PR-AUC reference numbers while explaining what a comparison artifact was
originally used for, and inside the file's own explicit disclaimer
sentence ("...not an evaluation (no labels are used or could be
used)... accuracy/precision/recall/ROC-AUC/PR-AUC)"). This was a
test-authoring bug -- searching prose text for banned words is too blunt
an instrument here. Fixed by checking only for forbidden *keys* in the
JSON's actual structure (i.e., no field literally named `roc_auc`,
`precision`, etc.), which is what the test is actually meant to guard
against: that the reproduction check never computes an evaluation metric,
not that it never mentions one in passing prose. Re-ran the full suite
after the fix: **112/112 passed**.

## Note on two distinct "locked" fitted objects (design decision, not an error)

The repository contains two different fitted pipeline objects sharing
identical hyperparameters: `xgboost_baseline` (fit on the 246,008-row
internal-training split -- the source of the Phase 4 validation
ROC-AUC=0.7808/PR-AUC=0.2774 reference numbers) and
`final_model_refit_all_train` (fit on all 307,511 labeled rows -- the
artifact `results/phase_6/final_model_manifest.json` identifies as the
production reference, and the one `src/inference/model_lock.py` loads).
Because the internal-validation rows are part of the second model's
training data, comparing the inference layer's output for a validation
applicant against `xgboost_baseline`'s cached predictions and against
`final_model_refit_all_train`'s output are two different, non-
interchangeable checks. This was identified during Step 10 design (not a
runtime error) and handled by running two separate, clearly-labeled
reproduction checks against the correct respective reference artifact for
each -- see `results/phase_8/sanity_check_reproduction.json`.

## No git repository

Consistent with Phase 7's finding, `git status` still returns `fatal:
not a git repository`. No commit was made.
