"""Phase 4 Experiment 7 — count-family redundancy ablation.

Phase 3 (reports/phase_3/CORRELATION_ANALYSIS.md, "Count-family internal
redundancy") identified 7 pairs of bureau/POS/previous-application count
features at Pearson r = 0.82-0.95, flagged as the top Phase 4
dimensionality-reduction candidate, but explicitly did NOT prescribe which
member of each pair/cluster to drop.

This script makes that choice explicit and reproducible, documented here
rather than picked ad hoc at experiment time:

    bureau cluster (bureau_credit_count, bureau_active_count,
    bureau_closed_count, bureau_consumer_credit_count): keep
    bureau_credit_count (the total) and bureau_active_count (current
    open-credit exposure -- a distinct behavioral signal from the total);
    drop bureau_closed_count (r=0.934 with bureau_credit_count) and
    bureau_consumer_credit_count (r=0.943 with bureau_credit_count) as
    near-duplicates of the total.

    previous-application cluster (prev_app_count, prev_approved_count,
    prev_cash_loan_count, prev_consumer_loan_count): keep prev_app_count
    (the total) and prev_approved_count (approval outcome -- a distinct
    behavioral signal, not just a loan-type split of the total); drop
    prev_cash_loan_count and prev_consumer_loan_count (loan-type subsets
    highly correlated with the total, r=0.864 for the cash-loan pair).

    POS cluster (pos_loan_count, pos_record_count): keep pos_loan_count;
    drop pos_record_count (r=0.861 with pos_loan_count -- record count is
    mechanically close to loan count x average records per loan).

Cross-family pairs (e.g. prev_approved_count vs. pos_loan_count, r=0.951)
are NOT touched here -- they reflect two different tables describing
related but distinct events, not the within-family duplication this
ablation targets.

Net effect: 122 -> 117 features (5 dropped). Runs the same 4 models as
Experiment 1 on this reduced set and compares against the full-122
baseline already in results/phase_4/model_comparison.csv.
"""
from __future__ import annotations

import sys

from src.models.data_utils import get_baseline_feature_lists
from src.models.train_models import run_single_model
from src.ingestion.config import load_config

DROPPED_COUNT_FAMILY_FEATURES = [
    "bureau_closed_count",
    "bureau_consumer_credit_count",
    "prev_cash_loan_count",
    "prev_consumer_loan_count",
    "pos_record_count",
]

BASELINE_CONFIGS = {
    "logistic_regression": dict(imbalance_strategy="balanced"),
    "decision_tree": dict(imbalance_strategy="balanced"),
    "random_forest": dict(imbalance_strategy="balanced_subsample"),
    "xgboost": dict(imbalance_strategy="scale_pos_weight"),
}


def get_reduced_feature_set():
    cfg = load_config()
    all_features = get_baseline_feature_lists(cfg)["all_features"]
    reduced = [c for c in all_features if c not in DROPPED_COUNT_FAMILY_FEATURES]
    assert len(reduced) == len(all_features) - len(DROPPED_COUNT_FAMILY_FEATURES)
    return reduced


if __name__ == "__main__":
    models = sys.argv[1:] if len(sys.argv) > 1 else list(BASELINE_CONFIGS.keys())
    reduced_features = get_reduced_feature_set()
    print(f"Reduced feature set: {len(reduced_features)} features "
          f"(dropped {DROPPED_COUNT_FAMILY_FEATURES})")
    for m in models:
        cfg = BASELINE_CONFIGS[m]
        run_single_model(
            m, f"{m}_reduced_count_family", feature_set_name="reduced_count_family_117",
            preprocessing_variant="standard", feature_cols_override=reduced_features,
            notes="Experiment 7: count-family redundancy ablation, see docstring for drop rule",
            **cfg,
        )
