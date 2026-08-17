"""Phase 4 tests.

Covers: feature-set definition, split determinism/stratification, no
train/val/test leakage, preprocessing fit-on-train-only behavior,
categorical encoding of unseen categories, metric calculation correctness,
threshold-sweep monotonicity, and final-prediction output schema.

Fast tests use small synthetic data; a handful of tests read the
already-computed Phase 4 artifacts (data/interim/phase4_splits.json,
results/phase_4/*.csv) rather than retraining, to stay within this
environment's time budget while still validating real project state.

Run with: python -m pytest tests/test_phase4_models.py -v
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion.config import load_config
from src.models import data_utils, evaluate, preprocessing


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# ---------------------------------------------------------------------------
# Feature-set definition
# ---------------------------------------------------------------------------

def test_baseline_feature_counts(cfg):
    feats = data_utils.get_baseline_feature_lists(cfg)
    assert len(feats["all_features"]) == 122
    assert len(feats["numeric_features"]) == 114
    assert len(feats["categorical_features"]) == 8


def test_excluded_columns_never_in_feature_set(cfg):
    feats = data_utils.get_baseline_feature_lists(cfg)
    for excluded in ("sk_id_curr", "target", "is_train"):
        assert excluded not in feats["all_features"], f"{excluded} leaked into feature set"


# ---------------------------------------------------------------------------
# Splitting: determinism, stratification, no leakage
# ---------------------------------------------------------------------------

def test_split_is_deterministic():
    df = pd.DataFrame({
        "sk_id_curr": np.arange(1000),
        "target": np.random.RandomState(0).binomial(1, 0.08, size=1000),
        "is_train": 1,
    })
    s1 = data_utils.make_splits(df, cfg=load_config(), seed=42, save=False)
    s2 = data_utils.make_splits(df, cfg=load_config(), seed=42, save=False)
    assert np.array_equal(s1["train_idx"], s2["train_idx"])
    assert np.array_equal(s1["val_idx"], s2["val_idx"])


def test_split_row_counts_match_expected_population():
    df = pd.DataFrame({
        "sk_id_curr": np.arange(2000),
        "target": np.concatenate([np.zeros(1840, dtype=int), np.ones(160, dtype=int)]),
        "is_train": np.concatenate([np.ones(1500, dtype=int), np.zeros(500, dtype=int)]),
    })
    result = data_utils.make_splits(df, cfg=load_config(), val_fraction=0.2, seed=42, save=False)
    summary = result["summary"]
    assert summary["modeling_train_pool_rows"] == 1500
    assert summary["held_out_test_rows"] == 500
    assert summary["internal_train_rows"] + summary["internal_val_rows"] == 1500
    # stratification: positive rate should be close between train/val (small sample tolerance)
    assert abs(summary["internal_train_positive_rate_pct"] - summary["internal_val_positive_rate_pct"]) < 3.0


def test_saved_splits_no_leakage(cfg):
    """Validates the actual Phase 4 split used for training (real project artifact)."""
    path = cfg.data_interim / "phase4_splits.json"
    if not path.exists():
        pytest.skip("phase4_splits.json not yet generated")
    with open(path) as f:
        splits = json.load(f)
    train_ids = set(splits["internal_train_sk_id_curr"])
    val_ids = set(splits["internal_val_sk_id_curr"])
    test_ids = set(splits["held_out_test_sk_id_curr"])
    assert train_ids.isdisjoint(val_ids), "internal train/val overlap -- leakage"
    assert train_ids.isdisjoint(test_ids), "internal train/held-out-test overlap -- leakage"
    assert val_ids.isdisjoint(test_ids), "internal val/held-out-test overlap -- leakage"
    assert len(train_ids) == splits["internal_train_rows"]
    assert len(val_ids) == splits["internal_val_rows"]
    assert len(test_ids) == splits["held_out_test_rows"] == 48744
    assert splits["modeling_train_pool_rows"] == 307511


def test_saved_split_positive_rate_close_to_phase3_measurement(cfg):
    path = cfg.data_interim / "phase4_splits.json"
    if not path.exists():
        pytest.skip("phase4_splits.json not yet generated")
    with open(path) as f:
        splits = json.load(f)
    # Phase 3 measured 8.07% overall training positive rate
    assert abs(splits["internal_train_positive_rate_pct"] - 8.07) < 0.1
    assert abs(splits["internal_val_positive_rate_pct"] - 8.07) < 0.1


# ---------------------------------------------------------------------------
# Preprocessing: fit-on-train-only, no leakage of val/test statistics
# ---------------------------------------------------------------------------

def test_winsorizer_fits_only_on_provided_data():
    train = np.array([[1], [2], [3], [4], [100]])  # p99 dominated by the 100 outlier
    w = preprocessing.Winsorizer(lower_pct=1, upper_pct=99)
    w.fit(train)
    unseen = np.array([[1000]])  # a held-out value far outside the training range
    transformed = w.transform(unseen)
    # must be clipped to the TRAIN-fitted upper bound, not influenced by the unseen value
    assert transformed[0, 0] == w.upper_[0]
    assert transformed[0, 0] < 1000


def test_logreg_preprocessor_imputes_using_train_statistics_only():
    numeric = ["a", "b"]
    categorical = ["c"]
    skewed = []
    preproc = preprocessing.build_logreg_preprocessor(numeric, categorical, skewed)
    df_train = pd.DataFrame({"a": [1.0, 2.0, 3.0, np.nan], "b": [10.0, 20.0, 30.0, 40.0],
                              "c": ["x", "y", "x", "y"]})
    preproc.fit(df_train)
    df_new = pd.DataFrame({"a": [np.nan], "b": [15.0], "c": ["x"]})
    out = preproc.transform(df_new)
    assert not np.isnan(out).any(), "imputation should fill NaN using train-fitted median"


def test_tree_preprocessor_handles_unseen_category_without_error():
    numeric = ["a"]
    categorical = ["c"]
    preproc = preprocessing.build_tree_preprocessor(numeric, categorical)
    df_train = pd.DataFrame({"a": [1.0, 2.0, 3.0], "c": ["x", "y", "x"]})
    preproc.fit(df_train)
    df_new = pd.DataFrame({"a": [4.0], "c": ["never_seen_category"]})
    out = preproc.transform(df_new)  # must not raise
    assert out.shape == (1, 2)


def test_xgboost_preprocessor_preserves_nan_for_native_handling():
    numeric = ["a"]
    categorical = ["c"]
    preproc = preprocessing.build_xgboost_preprocessor(numeric, categorical)
    df_train = pd.DataFrame({"a": [1.0, 2.0, np.nan], "c": ["x", "y", "x"]})
    preproc.fit(df_train)
    out = preproc.transform(df_train)
    assert np.isnan(out[:, 0]).sum() == 1, "XGBoost preprocessor must NOT impute numeric NaN"


# ---------------------------------------------------------------------------
# Metric calculation correctness
# ---------------------------------------------------------------------------

def test_threshold_metrics_known_example():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.9, 0.4, 0.8, 0.1, 0.6, 0.3])
    m = evaluate.threshold_metrics(y_true, y_prob, threshold=0.5)
    # predicted positive: indices 0(0.9),2(0.8),4(0.6) -> y_pred = [1,0,1,0,1,0]
    # y_true =                                            [1,1,0,0,1,0]
    # TP: idx0(1,1) idx4(1,1) = 2 ; FP: idx2(0,1) = 1 ; FN: idx1(1,0) = 1 ; TN: idx3,idx5 = 2
    assert m["tp"] == 2
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["tn"] == 2
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)


def test_threshold_independent_metrics_perfect_separation():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    m = evaluate.threshold_independent_metrics(y_true, y_prob)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)


def test_threshold_sweep_recall_is_monotonic_non_increasing():
    rng = np.random.RandomState(0)
    y_true = rng.binomial(1, 0.2, size=2000)
    y_prob = np.clip(y_true * 0.5 + rng.normal(0.3, 0.2, size=2000), 0, 1)
    sweep = evaluate.threshold_sweep(y_true, y_prob)
    recalls = [row["recall"] for row in sweep]
    assert all(recalls[i] >= recalls[i + 1] - 1e-9 for i in range(len(recalls) - 1))


# ---------------------------------------------------------------------------
# Output schema: final test predictions
# ---------------------------------------------------------------------------

def test_final_predictions_schema_if_present(cfg):
    path = cfg.project_root / "results" / "phase_4" / "final_test_predictions.csv"
    if not path.exists():
        pytest.skip("final_test_predictions.csv not yet generated")
    df = pd.read_csv(path)
    assert list(df.columns) == ["sk_id_curr", "predicted_probability", "predicted_class"]
    assert len(df) == 48744
    assert df["sk_id_curr"].nunique() == 48744
    assert df["predicted_probability"].between(0, 1).all()
    assert set(df["predicted_class"].unique()).issubset({0, 1})
    assert df.isna().sum().sum() == 0


def test_final_predictions_no_target_column(cfg):
    """The held-out test predictions file must never contain a TARGET/label column
    (the test set has no labels -- including one would either be fabricated or leaked)."""
    path = cfg.project_root / "results" / "phase_4" / "final_test_predictions.csv"
    if not path.exists():
        pytest.skip("final_test_predictions.csv not yet generated")
    df = pd.read_csv(path)
    assert "target" not in [c.lower() for c in df.columns]


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
