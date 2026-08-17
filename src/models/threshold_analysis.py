"""Phase 4 Experiment 2 — threshold sweep for every trained model.

Reads the cached validation predictions saved by train_models.py (no
retraining), sweeps thresholds 0.05-0.95 in steps of 0.05, and writes
results/phase_4/threshold_metrics.csv plus four plots (precision, recall,
F1, specificity vs. threshold) to figures/phase_4/.

This does not select a final threshold -- it only produces the data needed
to make that decision later (Phase 4 report / final model selection step).
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ingestion.config import load_config
from src.models import evaluate, results_io

EXPERIMENT_IDS = [
    "logistic_regression_baseline",
    "decision_tree_baseline",
    "random_forest_baseline",
    "xgboost_baseline",
]

THRESHOLDS = np.round(np.arange(0.05, 1.00, 0.05), 2)


def run():
    cfg = load_config()
    dirs = results_io.phase4_dirs(cfg)

    all_rows = []
    curves = {}
    for exp_id in EXPERIMENT_IDS:
        data = results_io.load_val_probs(dirs["models"], exp_id)
        y_true, y_prob = data["y_true"], data["y_prob"]
        sweep = evaluate.threshold_sweep(y_true, y_prob, THRESHOLDS)
        for row in sweep:
            row = dict(row)
            row["experiment_id"] = exp_id
            row["model"] = exp_id.replace("_baseline", "")
            all_rows.append(row)
        curves[exp_id] = pd.DataFrame(sweep)

    df = pd.DataFrame(all_rows)
    cols = ["experiment_id", "model", "threshold", "precision", "recall", "f1", "accuracy",
            "specificity", "false_positive_rate", "false_negative_rate", "tp", "tn", "fp", "fn"]
    df = df[cols]
    df.to_csv(dirs["results"] / "threshold_metrics.csv", index=False)
    print(f"Wrote {len(df)} rows to threshold_metrics.csv")

    metric_plots = [
        ("precision", "Precision vs. Threshold"),
        ("recall", "Recall vs. Threshold"),
        ("f1", "F1 vs. Threshold"),
        ("specificity", "Specificity vs. Threshold"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (metric, title) in zip(axes.flat, metric_plots):
        for exp_id, curve_df in curves.items():
            ax.plot(curve_df["threshold"], curve_df[metric], marker="o", markersize=3,
                    label=exp_id.replace("_baseline", ""))
        ax.set_xlabel("Threshold")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8, loc="best")
    fig.suptitle("Phase 4 — Threshold Sensitivity, Validation Set (4 Baseline Models)")
    fig.tight_layout()
    out_path = dirs["figures"] / "threshold_sensitivity.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {out_path}")

    return df


if __name__ == "__main__":
    run()
