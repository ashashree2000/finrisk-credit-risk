# Phase 3 — Target Analysis

All numbers measured by `src/eda/compute_eda.py` (`target_analysis` function)
against `applicant_features`, train rows only (307,511). Figure:
`figures/01_target_distribution.png`.

## Class counts and imbalance

| | Count | % |
|---|---|---|
| TARGET = 0 (no repayment difficulty) | 282,686 | 91.93% |
| TARGET = 1 (repayment difficulty) | 24,825 | 8.07% |

Imbalance ratio (0:1) = **11.39 : 1**. Binary Shannon entropy of the observed
distribution = **0.4047 bits** (out of a maximum possible 1.0 bit at a
perfectly balanced 50/50 split) — the target carries well under half of the
information a balanced binary label would, which is itself a quantitative
way of stating how imbalanced this problem is.

## Why accuracy is not an appropriate primary metric for Phase 4

A classifier that predicts `TARGET = 0` for every single applicant, with no
information whatsoever, would already score **91.93% accuracy** — higher
than most reasonable models will achieve on this problem, while providing
zero business value (it never identifies a single at-risk applicant).
Accuracy is dominated by performance on the majority class and is
insensitive to how well the minority class (the class of actual business
interest: repayment difficulty) is identified. Phase 4 must instead lead
with metrics that are sensitive to minority-class performance under
imbalance: precision, recall, F1, ROC-AUC, and especially PR-AUC (which,
unlike ROC-AUC, is itself sensitive to class imbalance and gives a more
honest picture when the positive class is rare) — this was specified in the
original project brief and Phase 3's findings reinforce why.

## TP / TN / FP / FN in the loan-default context

- **True Positive (TP)**: an applicant who will experience repayment
  difficulty is correctly flagged as high-risk. Business value: avoided or
  mitigated loss.
- **True Negative (TN)**: an applicant who will repay normally is correctly
  approved. Business value: normal revenue-generating business proceeds.
- **False Positive (FP)**: a creditworthy applicant is incorrectly flagged
  as high-risk. Cost: a good customer is unnecessarily rejected, delayed, or
  subjected to friction — lost revenue and potential reputational/financial-
  inclusion harm, but no direct credit loss.
- **False Negative (FN)**: an applicant who will experience repayment
  difficulty is incorrectly approved as low-risk. Cost: potential direct
  financial loss to the lender (the scenario the entire model exists to
  prevent).

No monetary values are assigned to these outcomes in Phase 3 (per project
rule — that is explicit, hypothesis-labeled Phase 4 work). The qualitative
point that matters for Phase 4 design: because the classes are this
imbalanced, a model optimized naively will tend to minimize FN at the
expense of many FP (or vice versa depending on the objective), and the
right operating point is a business decision, not a purely statistical one
— this is why Phase 4's plan (per the original project brief) includes
explicit threshold analysis across multiple operating points rather than
defaulting to 0.5.

## Implication for Phase 4 experimental design

- Stratified train/validation splitting is required (preserve the 8.07%
  positive rate in every fold) — an unstratified split risks folds with
  materially different positive rates given how rare the positive class is.
- Class-imbalance handling (class weights, `scale_pos_weight` for XGBoost,
  or threshold tuning) should be planned for, not assumed away; Phase 3 does
  not implement or choose between these (per project rule — no ML training
  in Phase 3), but the severity measured here (11.39:1) is the quantitative
  basis Phase 4 needs to justify its choice.
