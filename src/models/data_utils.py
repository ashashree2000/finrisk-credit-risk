"""Phase 4 — data loading, feature-set definition, and leakage-safe splitting.

Loads the Phase 2 `applicant_features` table (356,255 rows x 125 columns,
unchanged since Phase 2/3 except the Phase 3 column-casing fix) and derives:

- the modeling population (`is_train == 1`, 307,511 rows) vs. the held-out
  test population (`is_train == 0`, 48,744 rows), per the existing
  `is_train` column -- never re-derived or guessed;
- the 122-feature baseline set, taken directly from Phase 3's
  `data/interim/feature_selection_decisions.csv` (everything with
  category != 'DROP'), not re-decided here;
- a stratified internal train/validation split of the 307,511 training
  rows, with the actual resulting row counts always computed and recorded,
  never hard-coded.

Nothing in this module fits any preprocessing statistic -- it only loads
data and produces index arrays / row keys. Preprocessing fitting happens
downstream, inside sklearn Pipelines, using only the internal-training
rows this module marks out.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.ingestion.config import load_config
from src.ingestion.db_utils import get_duckdb_connection

KEY_COLUMN = "sk_id_curr"
LABEL_COLUMN = "target"
SPLIT_COLUMN = "is_train"

CATEGORICAL_COLUMNS = [
    "name_contract_type", "code_gender", "flag_own_car", "flag_own_realty",
    "name_income_type", "name_education_type", "name_family_status", "name_housing_type",
]

RANDOM_SEED = 42
INTERNAL_VAL_FRACTION = 0.20


def load_applicant_features(cfg=None) -> pd.DataFrame:
    """Load the full applicant_features table, exactly as Phase 2/3 left it."""
    if cfg is None:
        cfg = load_config()
    con = get_duckdb_connection(cfg)
    df = con.execute("SELECT * FROM applicant_features").df()
    con.close()
    return df


def load_feature_selection_decisions(cfg=None) -> pd.DataFrame:
    """Load Phase 3's mechanical KEEP/.../DROP classification (125 rows)."""
    if cfg is None:
        cfg = load_config()
    path = cfg.data_interim / "feature_selection_decisions.csv"
    return pd.read_csv(path)


def get_baseline_feature_lists(cfg=None) -> dict:
    """Return the Phase 3-derived 122-feature baseline, split into numeric vs categorical.

    Source of truth: data/interim/feature_selection_decisions.csv (written in
    Phase 3). A column is part of the modeling feature set iff its category
    is not DROP. This must resolve to exactly 122 features (114 numeric + 8
    categorical), matching the Phase 3 baseline spec exactly -- asserted
    below rather than assumed.
    """
    fsd = load_feature_selection_decisions(cfg)
    eligible = fsd.loc[fsd["category"] != "DROP", "feature"].tolist()
    categorical = [c for c in eligible if c in CATEGORICAL_COLUMNS]
    numeric = [c for c in eligible if c not in CATEGORICAL_COLUMNS]
    assert len(eligible) == 122, f"expected 122 eligible features, got {len(eligible)}"
    assert len(categorical) == 8, f"expected 8 categorical features, got {len(categorical)}"
    assert len(numeric) == 114, f"expected 114 numeric features, got {len(numeric)}"
    dropped = fsd.loc[fsd["category"] == "DROP", "feature"].tolist()
    assert set(dropped) == {KEY_COLUMN, LABEL_COLUMN, SPLIT_COLUMN}, dropped
    return {
        "all_features": eligible,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "transformation_flagged": fsd.loc[fsd["category"] == "KEEP WITH TRANSFORMATION", "feature"].tolist(),
        "missingness_flagged": fsd.loc[fsd["category"] == "KEEP BUT HANDLE MISSINGNESS", "feature"].tolist(),
    }


def make_splits(df: pd.DataFrame, cfg=None, val_fraction: float = INTERNAL_VAL_FRACTION,
                 seed: int = RANDOM_SEED, save: bool = True) -> dict:
    """Split into modeling-train / internal-val / held-out-test populations.

    - Held-out test: is_train == 0 (48,744 rows expected) -- untouched by
      anything downstream except the final refit + prediction step.
    - Modeling population: is_train == 1 (307,511 rows expected).
    - Internal train/val: a stratified split of the modeling population
      only, by TARGET, with a fixed seed. Actual resulting counts are
      computed here, never hard-coded, and saved to
      data/interim/phase4_splits.json so every downstream script (each run
      as an independent process) uses the identical split without
      re-deriving it non-deterministically.
    """
    if cfg is None:
        cfg = load_config()

    test_mask = df[SPLIT_COLUMN] == 0
    train_mask = df[SPLIT_COLUMN] == 1
    df_test = df.loc[test_mask]
    df_train_pool = df.loc[train_mask]

    train_idx, val_idx = train_test_split(
        df_train_pool.index.to_numpy(),
        test_size=val_fraction,
        random_state=seed,
        stratify=df_train_pool[LABEL_COLUMN].to_numpy(),
    )

    summary = {
        "random_seed": seed,
        "val_fraction_requested": val_fraction,
        "total_rows": int(len(df)),
        "modeling_train_pool_rows": int(len(df_train_pool)),
        "held_out_test_rows": int(len(df_test)),
        "internal_train_rows": int(len(train_idx)),
        "internal_val_rows": int(len(val_idx)),
        "internal_train_positive_rate_pct": round(
            float(df_train_pool.loc[train_idx, LABEL_COLUMN].mean() * 100), 4
        ),
        "internal_val_positive_rate_pct": round(
            float(df_train_pool.loc[val_idx, LABEL_COLUMN].mean() * 100), 4
        ),
        "modeling_train_pool_positive_rate_pct": round(
            float(df_train_pool[LABEL_COLUMN].mean() * 100), 4
        ),
        "internal_train_sk_id_curr": df_train_pool.loc[train_idx, KEY_COLUMN].tolist(),
        "internal_val_sk_id_curr": df_train_pool.loc[val_idx, KEY_COLUMN].tolist(),
        "held_out_test_sk_id_curr": df_test[KEY_COLUMN].tolist(),
    }

    if save:
        out_path = cfg.data_interim / "phase4_splits.json"
        with open(out_path, "w") as f:
            json.dump(summary, f)

    return {
        "train_idx": train_idx,
        "val_idx": val_idx,
        "df_train_pool": df_train_pool,
        "df_test": df_test,
        "summary": summary,
    }


def load_saved_splits(cfg=None) -> dict:
    """Reload a previously-saved split definition (for reuse across processes)."""
    if cfg is None:
        cfg = load_config()
    path = cfg.data_interim / "phase4_splits.json"
    with open(path) as f:
        return json.load(f)


def get_xy(df: pd.DataFrame, feature_cols: list[str]):
    X = df[feature_cols].copy()
    y = df[LABEL_COLUMN].astype(int).to_numpy()
    return X, y


if __name__ == "__main__":
    cfg = load_config()
    df = load_applicant_features(cfg)
    feats = get_baseline_feature_lists(cfg)
    splits = make_splits(df, cfg)
    print("Feature counts:", {k: len(v) if isinstance(v, list) else v for k, v in feats.items()})
    print("Split summary:", {k: v for k, v in splits["summary"].items() if not k.endswith("sk_id_curr")})
