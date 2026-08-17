"""Phase 4 — metric computation helpers, shared by every experiment script.

Centralizes metric definitions so every experiment (baseline comparison,
threshold sweep, ablations, class-imbalance comparison) computes precision/
recall/F1/ROC-AUC/PR-AUC/confusion-matrix counts identically. Accuracy is
always computed for completeness but never used to rank models (project
rule -- 8.07% positive rate makes accuracy misleading, see
reports/phase_3/TARGET_ANALYSIS.md).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def threshold_metrics(y_true, y_prob, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "specificity": specificity,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def threshold_independent_metrics(y_true, y_prob) -> dict:
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
    }


def full_metrics_at_threshold(y_true, y_prob, threshold: float = 0.5) -> dict:
    out = threshold_independent_metrics(y_true, y_prob)
    out.update(threshold_metrics(y_true, y_prob, threshold))
    return out


def threshold_sweep(y_true, y_prob, thresholds=None) -> list[dict]:
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 1.00, 0.05), 2)
    return [threshold_metrics(y_true, y_prob, float(t)) for t in thresholds]
