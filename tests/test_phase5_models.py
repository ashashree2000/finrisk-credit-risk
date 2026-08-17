"""Phase 5 tests.

Covers: hyperparameter-search determinism, Experiment 12's use of cached
(not retrained) predictions, calibration leakage-safety (fit only on the
internal training row count, validation used strictly for scoring),
operating-point-sweep regression against Phase 4's own published numbers,
and -- directly implementing the "do not modify Phase 4 artifacts" rule
-- a checksum check that key Phase 4 result files are byte-identical to
their pre-Phase-5 state.

Run with: python -m pytest tests/test_phase5_models.py -v
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src.ingestion.config import load_config
from src.models import evaluate
from src.models.hyperparameter_search import generate_candidates, BASELINE_PARAMS
from src.models.phase5_utils import phase5_dirs
from src.models.results_io import phase4_dirs, load_val_probs

# Checksums recorded at the start of the Phase 5 session, before any Phase 5
# code ran (via `md5sum` on the actual files) -- see logs/PHASE_5_EXECUTION_LOG.md.
PHASE4_BASELINE_CHECKSUMS = {
    "results/phase_4/model_comparison.csv": "56845aff4677446e353293ee84e6e306",
    "results/phase_4/final_test_predictions.csv": "2d94f45033dce5214e319a32c8e86f52",
}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


# ---------------------------------------------------------------------------
# Experiment 11: hyperparameter search determinism
# ---------------------------------------------------------------------------

def test_candidate_generation_is_deterministic():
    c1 = generate_candidates()
    c2 = generate_candidates()
    assert c1 == c2, "same seed must produce identical candidates every time"


def test_candidate_zero_is_exact_phase4_baseline():
    candidates = generate_candidates()
    cand0 = candidates[0]
    assert cand0["is_baseline"] is True
    for k, v in BASELINE_PARAMS.items():
        assert cand0[k] == v, f"candidate 0 must exactly match the Phase 4 baseline param {k}"


def test_sixteen_total_candidates():
    candidates = generate_candidates()
    assert len(candidates) == 16
    assert [c["candidate_id"] for c in candidates] == list(range(16))


def test_candidate_zero_reproduces_phase4_baseline_metrics_exactly(cfg):
    """candidate_0 was actually trained (not just parameter-matched) -- confirm its
    cached validation predictions give the exact Phase 4 checkpoint numbers."""
    dirs5 = phase5_dirs(cfg)
    path = dirs5["models"] / "candidate_0_val_predictions.npz"
    if not path.exists():
        pytest.skip("candidate_0 not yet trained")
    data = load_val_probs(dirs5["models"], "candidate_0")
    m = evaluate.threshold_independent_metrics(data["y_true"], data["y_prob"])
    assert m["roc_auc"] == pytest.approx(0.780800, abs=1e-5)
    assert m["pr_auc"] == pytest.approx(0.277417, abs=1e-5)


# ---------------------------------------------------------------------------
# Experiment 12: must reuse cached predictions, never retrain
# ---------------------------------------------------------------------------

def test_weighted_unweighted_comparison_uses_cached_phase4_predictions_only(cfg):
    """The comparison must be over the exact same validation rows for both
    variants (a fair, paired comparison) -- and those files must already
    have existed before Phase 5 (i.e., this test does not need to invoke
    any training code to pass)."""
    dirs4 = phase4_dirs(cfg)
    weighted = load_val_probs(dirs4["models"], "xgboost_baseline")
    unweighted = load_val_probs(dirs4["models"], "xgboost_imbalance_unweighted")
    assert np.array_equal(weighted["y_true"], unweighted["y_true"])
    assert np.array_equal(weighted["sk_id_curr"], unweighted["sk_id_curr"])
    assert len(weighted["y_true"]) == 61503


def test_weighted_unweighted_comparison_output_schema(cfg):
    dirs5 = phase5_dirs(cfg)
    path = dirs5["results"] / "weighted_vs_unweighted_comparison.csv"
    if not path.exists():
        pytest.skip("Experiment 12 not yet run")
    df = pd.read_csv(path)
    assert set(df["variant"].unique()) == {
        "weighted (scale_pos_weight=11.3872)", "unweighted (scale_pos_weight=1)"
    }
    assert len(df) == 2 * 19  # 19 thresholds x 2 variants
    # recall must be monotonic non-increasing in threshold within each variant
    for variant, sub in df.groupby("variant"):
        sub = sub.sort_values("threshold")
        recalls = sub["recall"].to_numpy()
        assert all(recalls[i] >= recalls[i + 1] - 1e-9 for i in range(len(recalls) - 1))


# ---------------------------------------------------------------------------
# Experiment 13: calibration leakage safety
# ---------------------------------------------------------------------------

def test_calibration_fit_uses_only_internal_training_row_count(cfg):
    """The calibration protocol document (calibration_phase5.py docstring)
    claims CalibratedClassifierCV.fit() is called on X_train only (246,008
    rows), never on validation rows. Verify this against the recorded
    row counts in the actual results, not just the docstring's claim."""
    dirs5 = phase5_dirs(cfg)
    path = dirs5["results"] / "calibration_results.csv"
    if not path.exists():
        pytest.skip("Experiment 13 not yet run")
    df = pd.read_csv(path)
    assert (df["train_rows_used_for_fitting"] == 246008).all()
    assert (df["validation_rows_used_for_scoring_only"] == 61503).all()


def test_calibrated_and_uncalibrated_predictions_are_on_the_same_validation_rows(cfg):
    """Confirms the calibrator's evaluation set and the uncalibrated reference's
    evaluation set are identical (paired comparison, not different samples)."""
    dirs5 = phase5_dirs(cfg)
    path_cal = dirs5["models"] / "calibrated_0_sigmoid_val_predictions.npz"
    path_uncal = dirs5["models"] / "uncalibrated_0_val_predictions.npz"
    if not (path_cal.exists() and path_uncal.exists()):
        pytest.skip("Experiment 13 candidate 0 not yet run")
    cal = load_val_probs(dirs5["models"], "calibrated_0_sigmoid")
    uncal = load_val_probs(dirs5["models"], "uncalibrated_0")
    assert np.array_equal(cal["sk_id_curr"], uncal["sk_id_curr"])
    assert np.array_equal(cal["y_true"], uncal["y_true"])


def test_calibration_never_reports_improvement_without_measurement(cfg):
    """brier_improvement must equal brier_uncalibrated - brier_calibrated exactly
    (i.e. it is a measured delta, not an assumed/hard-coded claim)."""
    dirs5 = phase5_dirs(cfg)
    path = dirs5["results"] / "calibration_results.csv"
    if not path.exists():
        pytest.skip("Experiment 13 not yet run")
    df = pd.read_csv(path)
    computed = (df["brier_score_uncalibrated"] - df["brier_score_calibrated"]).round(6)
    assert (computed == df["brier_improvement"].round(6)).all()


# ---------------------------------------------------------------------------
# Experiment 14: operating-point sweep regression against Phase 4
# ---------------------------------------------------------------------------

def test_operating_point_sweep_reproduces_phase4_threshold_0_65(cfg):
    """Re-running evaluate.threshold_sweep on xgboost_baseline's cached
    predictions must reproduce Phase 4's own published threshold=0.65
    metrics (precision=0.2572, recall=0.4626, f1=0.3306) exactly -- this
    is a direct regression check that Phase 5 code didn't silently change
    Phase 4's own evaluation logic."""
    dirs4 = phase4_dirs(cfg)
    data = load_val_probs(dirs4["models"], "xgboost_baseline")
    m = evaluate.threshold_metrics(data["y_true"], data["y_prob"], threshold=0.65)
    assert m["precision"] == pytest.approx(0.2572, abs=1e-3)
    assert m["recall"] == pytest.approx(0.4626, abs=1e-3)
    assert m["f1"] == pytest.approx(0.3306, abs=1e-3)
    assert m["tp"] == 2297 and m["tn"] == 49904 and m["fp"] == 6634 and m["fn"] == 2668


def test_operating_point_analysis_output_schema(cfg):
    dirs5 = phase5_dirs(cfg)
    path = dirs5["results"] / "operating_point_analysis.csv"
    if not path.exists():
        pytest.skip("Experiment 14 not yet run")
    df = pd.read_csv(path)
    assert len(df["candidate"].unique()) == 4
    assert len(df) == 4 * 19
    assert 0.65 in df["threshold"].unique()


# ---------------------------------------------------------------------------
# Cross-cutting: no modification of Phase 4 artifacts
# ---------------------------------------------------------------------------

def test_phase4_result_files_unchanged(cfg):
    """Directly implements the 'do not modify, overwrite, or regenerate
    anything under results/phase_4/' rule -- byte-for-byte checksum
    comparison against the state recorded before Phase 5 began."""
    for rel_path, expected_md5 in PHASE4_BASELINE_CHECKSUMS.items():
        full_path = cfg.project_root / rel_path
        actual_md5 = hashlib.md5(full_path.read_bytes()).hexdigest()
        assert actual_md5 == expected_md5, f"{rel_path} was modified during Phase 5 -- not allowed"


def test_no_phase5_code_imports_write_paths_under_phase4_dirs():
    """Static check: none of the Phase 5 modules should construct a path
    string containing 'phase_4' for writing (reading via phase4_dirs()
    read-only helper is fine and expected)."""
    import src.models.hyperparameter_search as m1
    import src.models.weighted_vs_unweighted as m2
    import src.models.calibration_phase5 as m3
    import src.models.operating_point_analysis as m4
    import inspect
    for mod in (m1, m2, m3, m4):
        src_code = inspect.getsource(mod)
        # phase4_dirs() (read-only helper) is allowed; direct "results" / "phase_4"
        # path construction for writing is not expected anywhere in these modules.
        assert 'cfg.project_root / "results" / "phase_4"' not in src_code
        assert 'cfg.project_root / "figures" / "phase_4"' not in src_code
        assert 'cfg.project_root / "reports" / "phase_4"' not in src_code


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
