"""Phase 4 — small helpers for writing machine-readable results incrementally.

Each experiment script in Phase 4 runs as an independent process (this
environment does not persist background jobs across separate shell calls),
so results are appended to shared CSVs rather than held in memory across
scripts. `append_rows` is idempotent with respect to a key column so
re-running a script (e.g. after fixing a bug) overwrites that script's own
prior rows instead of duplicating them.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.ingestion.config import load_config


def phase4_dirs(cfg=None) -> dict:
    if cfg is None:
        cfg = load_config()
    d = {
        "results": cfg.project_root / "results" / "phase_4",
        "figures": cfg.project_root / "figures" / "phase_4",
        "reports": cfg.project_root / "reports" / "phase_4",
        "models": cfg.data_interim / "phase4_models",
        "interim": cfg.data_interim,
    }
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d


def append_rows(csv_path: Path, rows: list[dict], key_col: str) -> None:
    """Append rows to csv_path, replacing any existing rows with the same key_col value."""
    new_df = pd.DataFrame(rows)
    if csv_path.exists():
        old_df = pd.read_csv(csv_path)
        if key_col in old_df.columns:
            old_df = old_df[~old_df[key_col].isin(new_df[key_col])]
        combined = pd.concat([old_df, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(csv_path, index=False)


def save_val_probs(models_dir: Path, experiment_id: str, y_true: np.ndarray, y_prob: np.ndarray,
                    sk_id_curr: np.ndarray | None = None) -> Path:
    out = {"y_true": y_true, "y_prob": y_prob}
    if sk_id_curr is not None:
        out["sk_id_curr"] = sk_id_curr
    path = models_dir / f"{experiment_id}_val_predictions.npz"
    np.savez(path, **out)
    return path


def load_val_probs(models_dir: Path, experiment_id: str) -> dict:
    path = models_dir / f"{experiment_id}_val_predictions.npz"
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def save_pipeline(models_dir: Path, experiment_id: str, pipeline) -> Path:
    path = models_dir / f"{experiment_id}_pipeline.joblib"
    joblib.dump(pipeline, path)
    return path


def load_pipeline(models_dir: Path, experiment_id: str):
    path = models_dir / f"{experiment_id}_pipeline.joblib"
    return joblib.load(path)


def save_json(path: Path, obj: dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)
