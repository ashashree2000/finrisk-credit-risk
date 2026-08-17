"""Phase 5 Experiment 12 — fair comparison of weighted vs. unweighted XGBoost.

Reuses the Phase 4 baseline's own cached validation predictions --
`xgboost_baseline` (scale_pos_weight = computed 11.3872) and
`xgboost_imbalance_unweighted` (scale_pos_weight = 1) -- read-only from
`data/interim/phase4_models/`. NO retraining. Both configurations share
identical hyperparameters and the identical internal train/validation
split; the only difference between them is the imbalance-handling
mechanism, which is exactly what this experiment needs to isolate.

Per the Phase 5 authorization: does NOT compare only at threshold=0.50.
Runs a full 19-point threshold sweep for each, compares maximum F1, and
reports precision/recall at matched thresholds -- to test whether
scale_pos_weight provides a genuine predictive (ranking) benefit or mainly
relocates the probability distribution relative to a fixed threshold.

Writes:
    results/phase_5/weighted_vs_unweighted_comparison.csv
    results/phase_5/weighted_vs_unweighted_summary.json
    figures/phase_5/weighted_vs_unweighted_threshold_sweep.png

Reads only from results/phase_4/ (via src.models.results_io.phase4_dirs,
read-only) -- writes nothing there.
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
from src.models.results_io import phase4_dirs, load_val_probs, save_json

WEIGHTED_EXP_ID = "xgboost_baseline"
UNWEIGHTED_EXP_ID = "xgboost_imbalance_unweighted"
THRESHOLDS = np.round(np.arange(0.05, 1.00, 0.05), 2)


def run():
    cfg = load_config()
    dirs4 = phase4_dirs(cfg)  # read-only
    dirs5 = phase5_dirs(cfg)

    weighted = load_val_probs(dirs4["models"], WEIGHTED_EXP_ID)
    unweighted = load_val_probs(dirs4["models"], UNWEIGHTED_EXP_ID)

    assert np.array_equal(weighted["y_true"], unweighted["y_true"]), \
        "weighted/unweighted must share the same validation rows for a fair paired comparison"
    assert np.array_equal(weighted["sk_id_curr"], unweighted["sk_id_curr"]), \
        "row order must match between the two cached prediction files"
    print(f"Loaded cached predictions for both variants, {len(weighted['y_true'])} validation rows "
          f"(no retraining performed).")

    rows = []
    variants = {"weighted (scale_pos_weight=11.3872)": weighted,
                "unweighted (scale_pos_weight=1)": unweighted}
    for variant_name, data in variants.items():
        y_true, y_prob = data["y_true"], data["y_prob"]
        ti = evaluate.threshold_independent_metrics(y_true, y_prob)
        sweep = evaluate.threshold_sweep(y_true, y_prob, THRESHOLDS)
        for r in sweep:
            row = dict(r)
            row["variant"] = variant_name
            row["roc_auc"] = ti["roc_auc"]
            row["pr_auc"] = ti["pr_auc"]
            rows.append(row)

    df = pd.DataFrame(rows)
    cols = ["variant", "threshold", "roc_auc", "pr_auc", "precision", "recall", "f1", "accuracy",
            "specificity", "false_positive_rate", "false_negative_rate", "tp", "tn", "fp", "fn"]
    df = df[cols]
    df.to_csv(dirs5["results"] / "weighted_vs_unweighted_comparison.csv", index=False)
    print(f"Wrote {len(df)} rows to weighted_vs_unweighted_comparison.csv")

    # --- Summary: max-F1 per variant, and matched-threshold precision/recall ---
    summary = {}
    for variant_name, data in variants.items():
        sub = df[df["variant"] == variant_name]
        best_row = sub.loc[sub["f1"].idxmax()]
        ti = evaluate.threshold_independent_metrics(data["y_true"], data["y_prob"])
        summary[variant_name] = {
            "roc_auc": ti["roc_auc"],
            "pr_auc": ti["pr_auc"],
            "max_f1_threshold": float(best_row["threshold"]),
            "max_f1": float(best_row["f1"]),
            "precision_at_max_f1": float(best_row["precision"]),
            "recall_at_max_f1": float(best_row["recall"]),
            "precision_recall_at_threshold_0.5": {
                "precision": float(sub[sub["threshold"] == 0.5]["precision"].iloc[0]),
                "recall": float(sub[sub["threshold"] == 0.5]["recall"].iloc[0]),
            },
        }

    w = summary["weighted (scale_pos_weight=11.3872)"]
    u = summary["unweighted (scale_pos_weight=1)"]
    summary["comparison"] = {
        "delta_roc_auc_weighted_minus_unweighted": round(w["roc_auc"] - u["roc_auc"], 6),
        "delta_pr_auc_weighted_minus_unweighted": round(w["pr_auc"] - u["pr_auc"], 6),
        "delta_max_f1_weighted_minus_unweighted": round(w["max_f1"] - u["max_f1"], 6),
        "note": ("ROC-AUC and PR-AUC are threshold-independent ranking measures computed from "
                 "the identical fitted models regardless of scale_pos_weight's effect on the loss "
                 "function during training -- any difference here reflects a genuine ranking-"
                 "quality effect of the weighting, not a threshold artifact. Max-F1 comparison "
                 "shows whether, once EACH variant is allowed its own best threshold (not forced "
                 "to share 0.50), the weighted variant still has a usable-recall advantage or "
                 "whether the unweighted variant catches up once its own optimal threshold is used."),
    }
    save_json(dirs5["results"] / "weighted_vs_unweighted_summary.json", summary)
    print("Summary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # --- Figure: precision/recall/F1 vs threshold, both variants overlaid ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    metric_titles = [("precision", "Precision vs. Threshold"), ("recall", "Recall vs. Threshold"),
                      ("f1", "F1 vs. Threshold")]
    colors = {"weighted (scale_pos_weight=11.3872)": "#C44E52", "unweighted (scale_pos_weight=1)": "#4C72B0"}
    for ax, (metric, title) in zip(axes, metric_titles):
        for variant_name in variants:
            sub = df[df["variant"] == variant_name]
            ax.plot(sub["threshold"], sub[metric], marker="o", markersize=3,
                    label=variant_name, color=colors[variant_name])
        ax.set_xlabel("Threshold")
        ax.set_ylabel(metric)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Phase 5 Experiment 12 -- Weighted vs. Unweighted XGBoost, Full Threshold Sweep")
    fig.tight_layout()
    out = dirs5["figures"] / "weighted_vs_unweighted_threshold_sweep.png"
    fig.savefig(out, dpi=120)
    print(f"Wrote {out}")

    return df, summary


if __name__ == "__main__":
    run()
