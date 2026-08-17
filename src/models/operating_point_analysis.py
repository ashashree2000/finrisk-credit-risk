"""Phase 5 Experiment 14 — operating-point analysis.

Reuses cached validation predictions ONLY -- no retraining. Full
0.05-0.95 threshold sweep (precision, recall, F1, specificity, FPR, FNR,
confusion counts -- via `evaluate.threshold_sweep`, unmodified from Phase
4) for the candidates the Phase 5 authorization specifies:

    - Phase 4 baseline XGBoost (`xgboost_baseline`, read from
      data/interim/phase4_models/, read-only)
    - candidate_15 (Experiment 11's top point-estimate candidate --
      included for evidence/completeness; Experiment 11's bootstrap test
      found this is NOT a statistically robust improvement, so it is
      labeled accordingly here, not treated as "the new best model")
    - the weighted/unweighted configurations from Experiment 12
      (`xgboost_baseline` again = weighted, and
      `xgboost_imbalance_unweighted`, both read-only from Phase 4 cache)
    - candidate_0's isotonic-calibrated variant, included as a bonus
      (cheap re-analysis of an already-fit Experiment 13 result) since
      calibration can shift which threshold is operationally sensible

No monetary costs are invented anywhere in this analysis. 0.65 (the Phase
4 reference threshold) is explicitly retained as a comparison point in
every table and figure, not silently dropped.

Writes:
    results/phase_5/operating_point_analysis.csv
    figures/phase_5/operating_point_analysis.png

Never writes to anything under results/phase_4/, figures/phase_4/,
reports/phase_4/, logs/PHASE_4*, or existing Phase 4 model artifacts.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ingestion.config import load_config
from src.models import evaluate
from src.models.phase5_utils import phase5_dirs
from src.models.results_io import phase4_dirs, load_val_probs

THRESHOLDS = np.round(np.arange(0.05, 1.00, 0.05), 2)
PHASE4_REFERENCE_THRESHOLD = 0.65

CANDIDATES = [
    ("xgboost_baseline (Phase 4 reference, weighted)", "phase4", "xgboost_baseline"),
    ("xgboost_imbalance_unweighted (Experiment 12)", "phase4", "xgboost_imbalance_unweighted"),
    ("candidate_15 (Experiment 11 top candidate, NOT confirmed genuine)", "phase5", "candidate_15"),
    ("candidate_0 isotonic-calibrated (Experiment 13)", "phase5", "calibrated_0_isotonic"),
]


def run():
    cfg = load_config()
    dirs4 = phase4_dirs(cfg)  # read-only
    dirs5 = phase5_dirs(cfg)

    all_rows = []
    curves = {}
    for label, source, exp_id in CANDIDATES:
        models_dir = dirs4["models"] if source == "phase4" else dirs5["models"]
        data = load_val_probs(models_dir, exp_id)
        y_true, y_prob = data["y_true"], data["y_prob"]
        ti = evaluate.threshold_independent_metrics(y_true, y_prob)
        sweep = evaluate.threshold_sweep(y_true, y_prob, THRESHOLDS)
        for r in sweep:
            row = dict(r)
            row["candidate"] = label
            row["source"] = source
            row["experiment_id"] = exp_id
            row["roc_auc"] = ti["roc_auc"]
            row["pr_auc"] = ti["pr_auc"]
            all_rows.append(row)
        curves[label] = pd.DataFrame(sweep)

    df = pd.DataFrame(all_rows)
    cols = ["candidate", "source", "experiment_id", "threshold", "roc_auc", "pr_auc", "precision",
            "recall", "f1", "accuracy", "specificity", "false_positive_rate",
            "false_negative_rate", "tp", "tn", "fp", "fn"]
    df = df[cols]
    df.to_csv(dirs5["results"] / "operating_point_analysis.csv", index=False)
    print(f"Wrote {len(df)} rows to operating_point_analysis.csv")

    # --- Print a summary at threshold=0.65 (Phase 4 reference) for every candidate ---
    print(f"\nMetrics at the Phase 4 reference threshold ({PHASE4_REFERENCE_THRESHOLD}):")
    ref = df[df["threshold"] == PHASE4_REFERENCE_THRESHOLD]
    print(ref[["candidate", "roc_auc", "pr_auc", "precision", "recall", "f1"]].to_string(index=False))

    print("\nMax-F1 threshold per candidate:")
    for label in curves:
        sub = df[df["candidate"] == label]
        best = sub.loc[sub["f1"].idxmax()]
        print(f"  {label}: threshold={best['threshold']:.2f} F1={best['f1']:.4f} "
              f"P={best['precision']:.4f} R={best['recall']:.4f}")

    # --- Figure ---
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metric_titles = [("precision", "Precision vs. Threshold"), ("recall", "Recall vs. Threshold"),
                      ("f1", "F1 vs. Threshold"), ("specificity", "Specificity vs. Threshold")]
    for ax, (metric, title) in zip(axes.flat, metric_titles):
        for label in curves:
            sub = df[df["candidate"] == label]
            ax.plot(sub["threshold"], sub[metric], marker="o", markersize=3, label=label)
        ax.axvline(PHASE4_REFERENCE_THRESHOLD, color="black", linestyle=":", linewidth=1,
                   label="Phase 4 reference (0.65)" if metric == "precision" else None)
        ax.set_xlabel("Threshold")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=7, loc="best")
    fig.suptitle("Phase 5 Experiment 14 -- Operating-Point Analysis, Validation Set")
    fig.tight_layout()
    out = dirs5["figures"] / "operating_point_analysis.png"
    fig.savefig(out, dpi=120)
    print(f"\nWrote {out}")

    return df


if __name__ == "__main__":
    run()
