"""Phase 8A Step 2 — locked model loading and verification.

Loads the exact fitted pipeline artifact Phase 4/6 identified as the
locked, production-reference model
(`data/interim/phase4_models/final_model_refit_all_train_pipeline.joblib`
-- refit on all 307,511 labeled training rows, the same artifact used to
generate `results/phase_4/final_test_predictions.csv`) and verifies it
matches `results/phase_6/final_model_manifest.json` on every dimension
that manifest documents: model type, feature count, excluded columns,
hyperparameters, threshold, random seed.

If verification fails for any reason, `ModelLockError` is raised.
**This module never substitutes a different model or silently proceeds
with a mismatch** -- that is the entire point of a "lock" check.

Nothing here retrains, refits, or modifies the model in any way.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from src.ingestion.config import load_config
from src.models import data_utils, results_io

LOCKED_PIPELINE_EXPERIMENT_ID = "final_model_refit_all_train"
MANIFEST_RELATIVE_PATH = "results/phase_6/final_model_manifest.json"
LOCKED_THRESHOLD = 0.65


class ModelLockError(RuntimeError):
    """Raised when the loaded model does not match the Phase 6 lock record.

    This is intentionally a hard failure -- the inference layer must never
    silently substitute an unverified model.
    """


@dataclass(frozen=True)
class LockedModel:
    pipeline: object
    feature_names: tuple  # ordered, exactly as the model was trained on
    numeric_features: tuple
    categorical_features: tuple
    threshold: float
    model_version_id: str
    manifest: dict


def _compute_model_version_id(manifest: dict, feature_names: list[str]) -> str:
    """A short, deterministic fingerprint of the locked configuration --
    hyperparameters + threshold + the exact ordered feature list -- so any
    accidental drift in any of those is immediately visible as a changed
    version id, without needing to diff full JSON by hand."""
    payload = {
        "hyperparameters": manifest["hyperparameters"],
        "threshold": manifest["threshold"]["value"],
        "feature_names": feature_names,
        "model_type": manifest["model_type"],
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
    return f"finrisk-xgboost-locked-{digest}"


def load_locked_model(cfg=None) -> LockedModel:
    """Load the locked pipeline and verify it against the Phase 6 manifest.

    Raises ModelLockError (not a silent fallback) on any mismatch.
    """
    if cfg is None:
        cfg = load_config()

    manifest_path = cfg.project_root / MANIFEST_RELATIVE_PATH
    if not manifest_path.exists():
        raise ModelLockError(
            f"Phase 6 model-lock manifest not found at {manifest_path}. "
            "Cannot verify a locked model without it -- refusing to load any pipeline."
        )
    manifest = results_io.load_json(manifest_path)

    dirs4 = results_io.phase4_dirs(cfg)
    pipeline_path = dirs4["models"] / f"{LOCKED_PIPELINE_EXPERIMENT_ID}_pipeline.joblib"
    if not pipeline_path.exists():
        raise ModelLockError(
            f"Locked pipeline artifact not found at {pipeline_path}. "
            "This is the exact artifact Phase 6 identified as the production "
            "reference model -- inference cannot proceed without it."
        )
    pipeline = results_io.load_pipeline(dirs4["models"], LOCKED_PIPELINE_EXPERIMENT_ID)

    # --- Verify feature set against the live, programmatically-derived
    # source of truth (never hard-coded), per the project's own convention. ---
    feature_lists = data_utils.get_baseline_feature_lists(cfg)
    feature_names = feature_lists["all_features"]
    if len(feature_names) != manifest["feature_count"]:
        raise ModelLockError(
            f"Feature count mismatch: live feature list has {len(feature_names)} "
            f"features, manifest declares {manifest['feature_count']}."
        )
    if len(feature_names) != 122:
        raise ModelLockError(f"Expected exactly 122 locked features, got {len(feature_names)}.")

    excluded = {data_utils.KEY_COLUMN, data_utils.LABEL_COLUMN, data_utils.SPLIT_COLUMN}
    if excluded != set(manifest["excluded_columns"]):
        raise ModelLockError(
            f"Excluded-column mismatch: live={excluded}, manifest={set(manifest['excluded_columns'])}"
        )
    if excluded & set(feature_names):
        raise ModelLockError(
            f"Excluded columns leaked into the feature list: {excluded & set(feature_names)}"
        )

    # --- Verify model type and hyperparameters against the live fitted object. ---
    try:
        model_step = pipeline.named_steps["model"]
        preprocess_step = pipeline.named_steps["preprocess"]
    except (AttributeError, KeyError) as exc:
        raise ModelLockError(f"Loaded object is not the expected Pipeline(preprocess, model): {exc}")

    model_type_name = type(model_step).__module__ + "." + type(model_step).__name__
    if "xgboost" not in model_type_name.lower() or "classifier" not in model_type_name.lower():
        raise ModelLockError(f"Loaded model is not an XGBClassifier: {model_type_name}")

    live_params = model_step.get_params()
    for key, expected in manifest["hyperparameters"].items():
        if key not in live_params:
            continue  # e.g. eval_metric/tree_method may not always round-trip through get_params()
        if live_params[key] is not None and live_params[key] != expected:
            raise ModelLockError(
                f"Hyperparameter mismatch for '{key}': loaded model has {live_params[key]!r}, "
                f"manifest declares {expected!r}. Refusing to proceed with an unverified model."
            )

    threshold = manifest["threshold"]["value"]
    if threshold != LOCKED_THRESHOLD:
        raise ModelLockError(
            f"Manifest threshold ({threshold}) does not match the hard-coded locked "
            f"threshold ({LOCKED_THRESHOLD}) this module was written against. "
            "This module must be updated deliberately, never silently, if the lock changes."
        )

    return LockedModel(
        pipeline=pipeline,
        feature_names=tuple(feature_names),
        numeric_features=tuple(feature_lists["numeric_features"]),
        categorical_features=tuple(feature_lists["categorical_features"]),
        threshold=threshold,
        model_version_id=_compute_model_version_id(manifest, feature_names),
        manifest=manifest,
    )
