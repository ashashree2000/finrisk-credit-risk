"""Phase 4 Experiments 3 & 4 — PR curves, ROC curves, and confusion matrices.

Reads cached validation predictions (no retraining). Produces:
    figures/phase_4/pr_curves.png
    figures/phase_4/roc_curves.png
    figures/phase_4/confusion_matrices_threshold_0.5.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.ingestion.config import load_config
from src.models import results_io

EXPERIMENT_IDS = [
    "logistic_regression_baseline",
    "decision_tree_baseline",
    "random_forest_baseline",
    "xgboost_baseline",
]

BASE_RATE = 0.08073  # Phase 3-measured overall training positive rate


def run():
    cfg = load_config()
    dirs = results_io.phase4_dirs(cfg)

    preds = {}
    for exp_id in EXPERIMENT_IDS:
        data = results_io.load_val_probs(dirs["models"], exp_id)
        preds[exp_id] = (data["y_true"], data["y_prob"])

    # --- PR curves ---
    fig, ax = plt.subplots(figsize=(7, 6))
    for exp_id, (y_true, y_prob) in preds.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(recall, precision, label=f"{exp_id.replace('_baseline', '')} (AP={ap:.3f})")
    ax.axhline(BASE_RATE, color="gray", linestyle="--", linewidth=1,
               label=f"no-skill baseline (positive rate={BASE_RATE:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves — Validation Set")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "pr_curves.png", dpi=120)
    plt.close(fig)

    # --- ROC curves ---
    fig, ax = plt.subplots(figsize=(7, 6))
    for exp_id, (y_true, y_prob) in preds.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"{exp_id.replace('_baseline', '')} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="random (AUC=0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Validation Set")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "roc_curves.png", dpi=120)
    plt.close(fig)

    # --- Confusion matrices at threshold 0.5 ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for ax, exp_id in zip(axes.flat, EXPERIMENT_IDS):
        y_true, y_prob = preds[exp_id]
        y_pred = (y_prob >= 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        disp = ConfusionMatrixDisplay(cm, display_labels=["No difficulty (0)", "Difficulty (1)"])
        disp.plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(exp_id.replace("_baseline", "") + " (threshold=0.5)")
    fig.suptitle("Confusion Matrices — Validation Set, Threshold = 0.50")
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "confusion_matrices_threshold_0.5.png", dpi=120)
    plt.close(fig)

    print("Wrote pr_curves.png, roc_curves.png, confusion_matrices_threshold_0.5.png")


if __name__ == "__main__":
    run()
