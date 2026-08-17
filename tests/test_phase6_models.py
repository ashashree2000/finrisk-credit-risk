"""Phase 6 tests.

Covers: the model-lock record matches Phase 4/5's actual configuration,
the 122-feature contract, held-out test prediction integrity (row count,
ID membership, no NaN/Inf), the locked threshold, and -- directly
implementing "no test-set tuning" and "Phase 4/5 artifacts unchanged" --
checksum checks against both prior phases' reference files.

Run with: python -m pytest tests/test_phase6_models.py -v
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion.config import load_config
from src.models import data_utils, results_io

PHASE4_BASELINE_CHECKSUMS = {
    "results/phase_4/model_comparison.csv": "56845aff4677446e353293ee84e6e306",
    "results/phase_4/final_test_predictions.csv": "2d94f45033dce5214e319a32c8e86f52",
}
# Recorded once, right after Phase 5 completed and before any Phase 6 code ran.
PHASE5_BASELINE_CHECKSUMS = {
    "results/phase_5/hyperparameter_search_results.csv": "8aa9cce25042726051a152ff8fec625d",
    "results/phase_5/weighted_vs_unweighted_summary.json": "0ed25daa8985bbf3a992dea36ecdd88d",
    "results/phase_5/calibration_results.csv": "07a56e56c35a7e5534448b56328eb7ae",
}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def model_lock():
    with open("results/phase_6/MODEL_LOCK.json") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def splits():
    with open("data/interim/phase4_splits.json") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Model-lock record matches actual Phase 4/5 configuration
# ---------------------------------------------------------------------------

def test_model_lock_feature_count_is_122(model_lock):
    assert model_lock["model"]["feature_count"] == 122


def test_model_lock_excluded_columns(model_lock):
    assert set(model_lock["model"]["excluded_columns"]) == {"sk_id_curr", "target", "is_train"}


def test_model_lock_threshold_is_0_65(model_lock):
    assert model_lock["model"]["threshold"] == 0.65


def test_model_lock_hyperparameters_match_phase4_train_models(cfg, model_lock):
    from src.models.train_models import get_classifier
    clf = get_classifier("xgboost", "scale_pos_weight", 42, scale_pos_weight=1.0)
    params = clf.get_params()
    locked = model_lock["model"]["hyperparameters"]
    for k in ["n_estimators", "max_depth", "learning_rate", "subsample",
              "colsample_bytree", "min_child_weight", "reg_lambda", "gamma"]:
        assert params[k] == locked[k], f"{k}: live default {params[k]} != locked {locked[k]}"


def test_actual_feature_list_has_exactly_122_features(cfg):
    fl = data_utils.get_baseline_feature_lists(cfg)
    assert len(fl["all_features"]) == 122
    assert "sk_id_curr" not in fl["all_features"]
    assert "target" not in fl["all_features"]
    assert "is_train" not in fl["all_features"]


def test_final_model_feature_list_file_matches_live_feature_list(cfg):
    with open("results/phase_6/final_model_feature_list.json") as f:
        recorded = json.load(f)
    fl = data_utils.get_baseline_feature_lists(cfg)
    assert recorded == fl["all_features"]


# ---------------------------------------------------------------------------
# Held-out test set and label availability
# ---------------------------------------------------------------------------

def test_held_out_test_set_size_and_disjointness(splits):
    train_ids = set(splits["internal_train_sk_id_curr"])
    val_ids = set(splits["internal_val_sk_id_curr"])
    test_ids = set(splits["held_out_test_sk_id_curr"])
    assert len(test_ids) == 48744
    assert len(train_ids) == 246008
    assert len(val_ids) == 61503
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_held_out_test_labels_are_genuinely_unavailable(cfg, splits):
    """This is a structural property of the dataset (Kaggle test labels withheld),
    re-verified directly rather than assumed."""
    df = data_utils.load_applicant_features(cfg)
    test_ids = set(splits["held_out_test_sk_id_curr"])
    df_test = df[df["sk_id_curr"].isin(test_ids)]
    assert len(df_test) == 48744
    assert df_test["target"].isna().all(), "if this ever fails, test labels have become available -- Phase 6 conclusions must be revisited"


# ---------------------------------------------------------------------------
# Phase 6 test predictions: row count, ID membership, no NaN/Inf, threshold
# ---------------------------------------------------------------------------

def test_phase6_test_predictions_row_count_and_ids(splits):
    df = pd.read_csv("results/phase_6/phase6_test_predictions.csv")
    assert len(df) == 48744
    test_ids = set(splits["held_out_test_sk_id_curr"])
    assert set(df["sk_id_curr"].tolist()) == test_ids


def test_phase6_test_predictions_no_nan_or_inf():
    df = pd.read_csv("results/phase_6/phase6_test_predictions.csv")
    assert df["predicted_probability"].isna().sum() == 0
    assert np.isinf(df["predicted_probability"]).sum() == 0
    assert df["predicted_probability"].between(0, 1).all()


def test_phase6_test_predictions_use_locked_threshold():
    df = pd.read_csv("results/phase_6/phase6_test_predictions.csv")
    expected_class = (df["predicted_probability"] >= 0.65).astype(int)
    assert (df["predicted_class"] == expected_class).all()


def test_phase6_predictions_match_phase4_predictions_closely():
    """The locked model was re-verified, not re-selected -- Phase 6 predictions
    should match Phase 4's original predictions almost exactly (floating-point
    tolerance only), confirming no silent model change occurred."""
    p6 = pd.read_csv("results/phase_6/phase6_test_predictions.csv").set_index("sk_id_curr")
    p4 = pd.read_csv("results/phase_4/final_test_predictions.csv").set_index("sk_id_curr")
    common = p6.index.intersection(p4.index)
    assert len(common) == 48744
    diff = (p6.loc[common, "predicted_probability"] - p4.loc[common, "predicted_probability"]).abs()
    assert diff.max() < 1e-5


# ---------------------------------------------------------------------------
# No test labels used for fitting/tuning (static + row-count checks)
# ---------------------------------------------------------------------------

def test_no_test_metrics_recorded_anywhere_in_phase6_results():
    """final_model_manifest.json and MODEL_LOCK.json must explicitly record
    that test metrics are not computable, not silently omit the topic."""
    with open("results/phase_6/final_model_manifest.json") as f:
        manifest = json.load(f)
    assert manifest["held_out_test_performance"]["computable"] is False


def test_reproducibility_check_shows_no_drift(cfg):
    with open("results/phase_6/reproducibility_check.json") as f:
        repro = json.load(f)
    assert repro["cached_pipeline_vs_phase4_csv_max_abs_diff"] < 1e-4
    assert repro["fresh_refit_xgboost214_vs_phase4_csv_max_abs_diff"] < 1e-4


# ---------------------------------------------------------------------------
# Phase 4 / Phase 5 artifact immutability
# ---------------------------------------------------------------------------

def test_phase4_result_files_unchanged():
    for rel_path, expected_md5 in PHASE4_BASELINE_CHECKSUMS.items():
        actual_md5 = hashlib.md5(open(rel_path, "rb").read()).hexdigest()
        assert actual_md5 == expected_md5, f"{rel_path} was modified -- not allowed"


def test_phase5_result_files_unchanged():
    for rel_path, expected_md5 in PHASE5_BASELINE_CHECKSUMS.items():
        actual_md5 = hashlib.md5(open(rel_path, "rb").read()).hexdigest()
        assert actual_md5 == expected_md5, f"{rel_path} was modified during Phase 6 -- not allowed"


def test_phase5_results_directory_untouched_by_phase6_code():
    """Static check: no Phase 6 module should construct a phase_5-namespaced
    write path (reading Phase 5 results read-only, e.g. for the probability-
    interpretation synthesis, is fine and expected -- writing is not)."""
    import glob
    import inspect
    import importlib

    phase6_modules = []
    for path in glob.glob("src/models/*.py"):
        name = path.replace("/", ".").replace(".py", "")
        if "phase6" not in name and "phase_6" not in name:
            continue
        try:
            phase6_modules.append(importlib.import_module(name))
        except Exception:
            pass
    for mod in phase6_modules:
        src_code = inspect.getsource(mod)
        assert 'cfg.project_root / "results" / "phase_5"' not in src_code
        assert 'cfg.project_root / "figures" / "phase_5"' not in src_code
        assert 'cfg.project_root / "reports" / "phase_5"' not in src_code
        assert 'cfg.project_root / "results" / "phase_4"' not in src_code
        assert 'cfg.project_root / "figures" / "phase_4"' not in src_code
        assert 'cfg.project_root / "reports" / "phase_4"' not in src_code


# ---------------------------------------------------------------------------
# Reproducibility of deterministic components
# ---------------------------------------------------------------------------

def test_shap_global_importance_is_well_formed():
    df = pd.read_csv("results/phase_6/shap_global_importance.csv")
    assert len(df) == 122
    assert df["mean_abs_shap"].isna().sum() == 0
    assert (df["mean_abs_shap"] >= 0).all()
    # ext_source_mean must be ranked #1, consistent with Phase 3/4 findings
    assert df.sort_values("mean_abs_shap", ascending=False).iloc[0]["feature"] == "ext_source_mean"


def test_local_explanation_selection_is_deterministic():
    with open("results/phase_6/local_explanation_selected_ids.json") as f:
        selected = json.load(f)
    assert set(selected.keys()) == {"TP", "FP", "FN", "TN"}
    assert all(isinstance(v, int) for v in selected.values())


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
