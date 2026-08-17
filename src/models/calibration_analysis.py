"""Phase 4 Experiment 10 — calibration analysis for the strongest models.

Reads cached validation predictions (no retraining). Computes Brier score
and a reliability curve for the two models with the highest validation
PR-AUC among properly imbalance-handled baseline configurations
(xgboost_baseline, random_forest_baseline), plus logistic_regression_baseline
for contrast (its probabilities come from a class-weighted linear model,
which is a materially different situation for calibration than the
unweighted-probability case).

Class-weighted / imbalance-corrected models are generally NOT expected to
be well-calibrated -- class weighting and scale_pos_weight distort the
loss function specifically so that the decision boundary shifts, which
typically pushes predicted probabilities away from true empirical
frequencies. This is measured and reported here, not assumed either way.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

from src.ingestion.config import load_config
from src.models import results_io

EXPERIMENT_IDS = [
    "xgboost_baseline",
    "random_forest_baseline",
    "logistic_regression_baseline",
]


def run():
    cfg = load_config()
    dirs = results_io.phase4_dirs(cfg)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfectly calibrated")

    brier_scores = {}
    for exp_id in EXPERIMENT_IDS:
        data = results_io.load_val_probs(dirs["models"], exp_id)
        y_true, y_prob = data["y_true"], data["y_prob"]
        brier = brier_score_loss(y_true, y_prob)
        brier_scores[exp_id] = brier
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=f"{exp_id.replace('_baseline', '')} (Brier={brier:.4f})")
        print(f"{exp_id}: Brier score = {brier:.5f}")

    ax.set_xlabel("Mean predicted probability (per quantile bin)")
    ax.set_ylabel("Observed fraction positive")
    ax.set_title("Calibration Curves — Validation Set (10 quantile bins)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = dirs["figures"] / "calibration_curves.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"Wrote {out_path}")

    results_io.save_json(
        dirs["results"] / "calibration_results.json",
        {"brier_scores": brier_scores, "note": ("Class-weighted / imbalance-corrected models are "
         "not expected to be well-calibrated by construction; Brier scores reported for "
         "comparison, not as evidence either model 'should' be used for probability-sensitive "
         "downstream decisions without further recalibration (e.g. Platt scaling/isotonic "
         "regression), which was not performed in Phase 4.")},
    )
    return brier_scores


if __name__ == "__main__":
    run()
