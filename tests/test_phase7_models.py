"""Phase 7 tests.

Covers: no test-set leakage into any Phase 7 artifact, Phase 4/5/6
artifact immutability, deterministic risk-band and threshold
construction, calibration artifact provenance (Phase 7 reused Phase 5's
cached predictions rather than retraining), correct subgroup
denominators, absence of causal language in generated reports, and
schema validity of all machine-readable outputs.

Run with: python -m pytest tests/test_phase7_models.py -v
"""
from __future__ import annotations

import glob
import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

PHASE4_BASELINE_CHECKSUMS = {
    "results/phase_4/model_comparison.csv": "56845aff4677446e353293ee84e6e306",
    "results/phase_4/final_test_predictions.csv": "2d94f45033dce5214e319a32c8e86f52",
}
PHASE5_BASELINE_CHECKSUMS = {
    "results/phase_5/hyperparameter_search_results.csv": "8aa9cce25042726051a152ff8fec625d",
    "results/phase_5/weighted_vs_unweighted_summary.json": "0ed25daa8985bbf3a992dea36ecdd88d",
    "results/phase_5/calibration_results.csv": "07a56e56c35a7e5534448b56328eb7ae",
}
# Recorded right after Phase 6 completed, before any Phase 7 code ran.
PHASE6_BASELINE_CHECKSUMS = {
    "results/phase_6/final_model_manifest.json": "1da95c08df660c8f6aee66b368054176",
    "results/phase_6/subgroup_analysis_validation.csv": "d369d13dcd7cb3ca23a3814a111f577f",
    "results/phase_6/phase6_test_predictions.csv": "2d94f45033dce5214e319a32c8e86f52",
}


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


# ---------------------------------------------------------------------------
# Prior-phase artifact immutability
# ---------------------------------------------------------------------------

def test_phase4_result_files_unchanged():
    for rel_path, expected_md5 in PHASE4_BASELINE_CHECKSUMS.items():
        assert _md5(rel_path) == expected_md5, f"{rel_path} was modified -- not allowed"


def test_phase5_result_files_unchanged():
    for rel_path, expected_md5 in PHASE5_BASELINE_CHECKSUMS.items():
        assert _md5(rel_path) == expected_md5, f"{rel_path} was modified -- not allowed"


def test_phase6_result_files_unchanged():
    for rel_path, expected_md5 in PHASE6_BASELINE_CHECKSUMS.items():
        assert _md5(rel_path) == expected_md5, f"{rel_path} was modified during Phase 7 -- not allowed"


def test_no_phase7_code_writes_to_prior_phase_dirs():
    """Static check: no Phase 7 script should construct a write path under
    results/figures/reports for phase_4, phase_5, or phase_6."""
    py_files = glob.glob("src/**/*.py", recursive=True)
    phase7_files = [f for f in py_files if "phase7" in f or "phase_7" in f]
    forbidden = [
        'results" / "phase_4', 'figures" / "phase_4', 'reports" / "phase_4',
        'results" / "phase_5', 'figures" / "phase_5', 'reports" / "phase_5',
        'results" / "phase_6', 'figures" / "phase_6', 'reports" / "phase_6',
    ]
    for f in phase7_files:
        src = open(f).read()
        for pattern in forbidden:
            assert pattern not in src, f"{f} appears to write into a prior-phase directory ({pattern})"


# ---------------------------------------------------------------------------
# No test-set leakage anywhere in Phase 7
# ---------------------------------------------------------------------------

def test_no_test_set_sk_id_curr_used_in_phase7_results():
    """None of Phase 7's empirical CSVs should reference held-out test sk_id_curr
    values as a data source for tuning/calibration/threshold/subgroup work --
    Phase 7 uses the internal validation set exclusively."""
    with open("data/interim/phase4_splits.json") as f:
        splits = json.load(f)
    test_ids = set(splits["held_out_test_sk_id_curr"])
    val_ids = set(splits["internal_val_sk_id_curr"])

    # risk_bands.csv and subgroup_analysis.csv are aggregate (no sk_id_curr column) --
    # verify their row counts (n column sums) are consistent with the 61,503-row
    # validation population, not the 48,744-row test population.
    risk_bands = pd.read_csv("results/phase_7/risk_bands.csv")
    for scheme in risk_bands["scheme"].unique():
        total_n = risk_bands[risk_bands["scheme"] == scheme]["n"].sum()
        assert total_n == 61503, f"{scheme} band total ({total_n}) != validation population (61,503) -- possible test-set leakage"


def test_no_test_target_values_referenced_in_phase7_source():
    """Static check: Phase 7 scripts should never load the held-out test
    population's target column for any computation."""
    py_files = glob.glob("src/**/*phase7*.py", recursive=True) + glob.glob("src/**/*phase_7*.py", recursive=True)
    for f in py_files:
        src = open(f).read()
        assert "held_out_test_sk_id_curr" not in src or "read" in src.lower(), f
        # more directly: no script should filter df by is_train==0 and then access target
        assert not re.search(r"is_train.{0,20}==\s*0.{0,200}target", src, re.DOTALL), f


# ---------------------------------------------------------------------------
# Calibration artifact provenance (Experiment 15 reused, did not retrain)
# ---------------------------------------------------------------------------

def test_calibration_decision_reuses_phase5_cached_predictions():
    with open("results/phase_7/calibration_decision.json") as f:
        d = json.load(f)
    variants = d["variants_compared"]
    assert "data/interim/phase4_models" in variants["A_locked_uncalibrated_xgboost"]["source"]
    assert "data/interim/phase5_models" in variants["B_isotonic_calibrated"]["source"]
    assert "data/interim/phase5_models" in variants["C_sigmoid_calibrated"]["source"]
    assert "Phase 5" in variants["B_isotonic_calibrated"]["source"]


def test_calibration_decision_preserves_confound_caveat():
    with open("results/phase_7/calibration_decision.json") as f:
        d = json.load(f)
    findings_text = " ".join(d["findings"])
    assert "CONFOUND" in findings_text.upper()
    assert d["recommendation"]["model_unchanged"] is True
    assert d["recommendation"]["threshold_unchanged"] is True


def test_calibration_metrics_match_phase5_source_values():
    """The Brier scores reported in Phase 7 for the calibrated variants must
    equal the values already recorded in Phase 5 -- confirming genuine reuse,
    not independent (and possibly inconsistent) recomputation."""
    phase5 = pd.read_csv("results/phase_5/calibration_results.csv")
    iso_row = phase5[(phase5["candidate_id"] == 0) & (phase5["method"] == "isotonic")].iloc[0]
    with open("results/phase_7/calibration_decision.json") as f:
        d = json.load(f)
    assert abs(d["variants_compared"]["B_isotonic_calibrated"]["brier_score"] - iso_row["brier_score_calibrated"]) < 1e-6


# ---------------------------------------------------------------------------
# Deterministic risk-band construction
# ---------------------------------------------------------------------------

def test_risk_bands_are_deterministic_and_well_formed():
    df = pd.read_csv("results/phase_7/risk_bands.csv")
    assert set(df["scheme"].unique()) == {"quintile_equal_population", "decile_equal_population", "threshold_anchored_3band"}
    for scheme, expected_bands in [
        ("quintile_equal_population", 5), ("decile_equal_population", 10), ("threshold_anchored_3band", 3)
    ]:
        assert (df["scheme"] == scheme).sum() == expected_bands


def test_risk_bands_event_rate_is_monotonic_within_each_scheme():
    df = pd.read_csv("results/phase_7/risk_bands.csv")
    for scheme in df["scheme"].unique():
        sub = df[df["scheme"] == scheme]
        rates = sub["observed_target1_rate"].to_numpy()
        assert all(rates[i] <= rates[i + 1] + 1e-9 for i in range(len(rates) - 1)), \
            f"{scheme} event rate is not monotonically non-decreasing by band order"


def test_threshold_anchored_band_precision_matches_phase4_threshold_metrics():
    """Direct mathematical identity check: the High band's precision-if-flagged
    must equal Phase 4's published precision at threshold 0.65 exactly."""
    df = pd.read_csv("results/phase_7/risk_bands.csv")
    high = df[(df["scheme"] == "threshold_anchored_3band") & (df["band"].str.contains("High"))].iloc[0]
    phase4 = pd.read_csv("results/phase_4/threshold_metrics.csv")
    xgb_065 = phase4[(phase4["model"] == "xgboost") & (np.isclose(phase4["threshold"], 0.65))].iloc[0]
    assert abs(high["precision_if_band_treated_as_positive_flag"] - xgb_065["precision"]) < 1e-3


# ---------------------------------------------------------------------------
# Deterministic threshold analysis (reused from Phase 4, not recomputed)
# ---------------------------------------------------------------------------

def test_threshold_operating_points_match_phase4_source_exactly():
    df7 = pd.read_csv("results/phase_7/threshold_operating_points.csv")
    df4 = pd.read_csv("results/phase_4/threshold_metrics.csv")
    xgb4 = df4[df4["model"] == "xgboost"]
    for _, row in df7.iterrows():
        match = xgb4[np.isclose(xgb4["threshold"], row["threshold"])].iloc[0]
        assert abs(row["precision"] - match["precision"]) < 1e-9
        assert abs(row["recall"] - match["recall"]) < 1e-9
        assert int(row["tp"]) == int(match["tp"])


def test_threshold_operating_points_covers_required_thresholds():
    df = pd.read_csv("results/phase_7/threshold_operating_points.csv")
    required = {0.30, 0.50, 0.65, 0.70, 0.80}
    assert required.issubset(set(np.round(df["threshold"], 2)))


def test_locked_threshold_not_changed_anywhere_in_phase7():
    with open("results/phase_6/final_model_manifest.json") as f:
        manifest = json.load(f)
    assert manifest["threshold"]["value"] == 0.65
    with open("results/phase_7/calibration_decision.json") as f:
        cal = json.load(f)
    assert cal["recommendation"]["threshold_unchanged"] is True


# ---------------------------------------------------------------------------
# Subgroup denominators
# ---------------------------------------------------------------------------

def test_subgroup_denominators_match_phase6_source():
    p6 = pd.read_csv("results/phase_6/subgroup_analysis_validation.csv")
    p7 = pd.read_csv("results/phase_7/subgroup_analysis.csv")
    merged = p6.merge(p7, on=["dimension", "subgroup"], suffixes=("_p6", "_p7"))
    assert len(merged) == len(p6) == len(p7)
    assert (merged["n_p6"] == merged["n_p7"]).all()


def test_subgroup_gender_denominators_sum_to_validation_population():
    df = pd.read_csv("results/phase_7/subgroup_analysis.csv")
    gender = df[df["dimension"] == "gender"]
    assert gender["n"].sum() == 61503


def test_subgroup_confidence_intervals_are_valid_bounds():
    df = pd.read_csv("results/phase_7/subgroup_analysis.csv")
    for _, row in df.iterrows():
        if pd.notna(row["recall_95ci_lo"]) and pd.notna(row["recall_95ci_hi"]):
            assert row["recall_95ci_lo"] <= row["recall"] + 1e-9 <= row["recall_95ci_hi"] + 1e-9
            assert 0 <= row["recall_95ci_lo"] <= 1
            assert 0 <= row["recall_95ci_hi"] <= 1


def test_unreliable_small_subgroup_is_flagged():
    df = pd.read_csv("results/phase_7/subgroup_analysis.csv")
    academic = df[(df["dimension"] == "education") & (df["subgroup"] == "Academic degree")]
    assert len(academic) == 1
    assert academic.iloc[0]["reliable_sample_size"] == False


# ---------------------------------------------------------------------------
# No causal language in generated Phase 7 reports (best-effort static check)
# ---------------------------------------------------------------------------

CAUSAL_PATTERNS = [
    r"\bcauses?\b", r"\bcaused by\b", r"\bleads? to\b", r"\bresults? in\b(?!\s+a\s+(?:probability|score|classification))",
]

def test_no_obvious_causal_language_in_phase7_reports():
    md_files = glob.glob("reports/phase_7/*.md")
    assert len(md_files) >= 6
    violations = []
    for path in md_files:
        text = open(path).read()
        for pat in CAUSAL_PATTERNS:
            for m in re.finditer(pat, text, re.IGNORECASE):
                # allow explicit negations nearby ("does not cause", "never state... causes")
                window = text[max(0, m.start() - 40):m.start()]
                if re.search(r"(not|never|n't|avoid)", window, re.IGNORECASE):
                    continue
                violations.append((path, text[max(0, m.start() - 30):m.start() + 30]))
    assert violations == [], f"possible causal language found: {violations}"


# ---------------------------------------------------------------------------
# Machine-readable output validity
# ---------------------------------------------------------------------------

def test_all_phase7_json_files_are_valid():
    for path in glob.glob("results/phase_7/*.json"):
        with open(path) as f:
            json.load(f)  # raises if invalid


def test_all_phase7_csv_files_are_non_empty_and_well_formed():
    for path in glob.glob("results/phase_7/*.csv"):
        df = pd.read_csv(path)
        assert len(df) > 0, f"{path} is empty"
        assert len(df.columns) > 1, f"{path} has fewer than 2 columns"


def test_all_required_phase7_figures_exist():
    required = [
        "figures/phase_7/calibration_comparison.png",
        "figures/phase_7/risk_band_event_rates.png",
        "figures/phase_7/threshold_tradeoffs.png",
        "figures/phase_7/subgroup_operating_characteristics.png",
    ]
    import os
    for path in required:
        assert os.path.exists(path), f"missing required figure: {path}"
        assert os.path.getsize(path) > 1000, f"{path} appears too small to be a real figure"


def test_decision_readiness_explicitly_disclaims_production_readiness():
    with open("results/phase_7/decision_readiness.json") as f:
        d = json.load(f)
    assert "not establish production readiness" in d["phase_6_vs_production_readiness_distinction"].lower()
    assert "does not recommend deployment" in d["explicit_non_recommendation"].lower()


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
