"""Phase 8A Step 3 — applicant input schema and validation.

Defines exactly what an applicant record may and may not contain before
it reaches the locked model, and validates it accordingly. Nothing here
invents a feature list -- the required feature set is always read live
from `src.models.data_utils.get_baseline_feature_lists()`, the same
programmatically-derived source of truth every prior phase used.

Field categories:
  1. Required model features -- exactly the 122 features the locked model
     was trained on. Each must be PRESENT as a key (value may be missing/
     NaN/None -- both XGBoost's native numeric handling and the
     preprocessor's categorical imputer already handle that safely).
  2. Optional metadata -- `sk_id_curr` (an identifier, never fed to the
     model).
  3. Forbidden fields -- `target`, `is_train` (and case-insensitive
     variants), and any other key that is neither a required feature nor
     `sk_id_curr`. Forbidden fields are REJECTED, not silently dropped,
     so a caller who mistakenly includes TARGET finds out immediately.

Scope note on "impossible values": per the instruction not to invent
domain constraints unsupported by the repository, only checks with a
direct textual basis in the existing project are implemented here:
Phase 2's validation suite explicitly checked that count-type columns
(named `*_count`) are non-negative ("39 count/ratio columns checked, 0
violations", `reports/phase_2/PHASE_2_REPORT.md`) -- the same rule is
applied here, by the same naming convention, to new applicant input.
Ratio columns are intentionally NOT bounded to [0, 1]: Phase 2 explicitly
documented `inst_payment_completion_ratio > 1` for 11.24% of applicants
as legitimate overpayment behavior, not a defect, so ratios above 1 are
accepted here too.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.ingestion.config import load_config
from src.models import data_utils

IDENTIFIER_FIELD = "sk_id_curr"
FORBIDDEN_FIELD_NAMES = {"target", "is_train", "TARGET", "IS_TRAIN", "Target", "Is_Train"}


class SchemaError(ValueError):
    """Raised when an applicant record fails input-schema validation.

    Always raised with a specific, actionable message identifying exactly
    which field(s) and which rule failed -- never a generic "invalid input."
    """


@dataclass(frozen=True)
class ApplicantSchema:
    required_features: tuple
    numeric_features: tuple
    categorical_features: tuple
    identifier_field: str = IDENTIFIER_FIELD
    forbidden_fields: frozenset = field(default_factory=lambda: frozenset(FORBIDDEN_FIELD_NAMES))

    @classmethod
    def from_locked_model(cls, locked_model) -> "ApplicantSchema":
        return cls(
            required_features=locked_model.feature_names,
            numeric_features=locked_model.numeric_features,
            categorical_features=locked_model.categorical_features,
        )

    @classmethod
    def load(cls, cfg=None) -> "ApplicantSchema":
        if cfg is None:
            cfg = load_config()
        fl = data_utils.get_baseline_feature_lists(cfg)
        return cls(
            required_features=tuple(fl["all_features"]),
            numeric_features=tuple(fl["numeric_features"]),
            categorical_features=tuple(fl["categorical_features"]),
        )


def _is_count_feature(name: str) -> bool:
    return name.endswith("_count") or name.endswith("count")


def validate_applicant(record: dict, schema: ApplicantSchema) -> dict:
    """Validate a single applicant record against `schema`.

    Returns a cleaned dict containing exactly the identifier (if present)
    and the required feature values, in no particular order (ordering for
    the model is applied downstream by `predict.py`, which always selects
    columns by name via `schema.required_features`, never by position).

    Raises SchemaError on any violation. Does not mutate `record`.
    """
    if not isinstance(record, dict):
        raise SchemaError(f"Applicant record must be a dict, got {type(record).__name__}")

    keys = set(record.keys())

    # --- Forbidden fields: rejected outright, never silently dropped. ---
    forbidden_present = keys & schema.forbidden_fields
    if forbidden_present:
        raise SchemaError(
            f"Forbidden field(s) present in applicant record: {sorted(forbidden_present)}. "
            "TARGET, is_train, and similar leakage-risk fields must never be supplied to inference."
        )

    # --- Unknown fields: anything that isn't a required feature or the identifier. ---
    allowed = set(schema.required_features) | {schema.identifier_field}
    unknown = keys - allowed
    if unknown:
        raise SchemaError(
            f"Unrecognized field(s) in applicant record: {sorted(unknown)}. "
            f"Only the {len(schema.required_features)} locked model features and "
            f"'{schema.identifier_field}' are accepted."
        )

    # --- Required features: every one must be present as a key. ---
    missing_keys = set(schema.required_features) - keys
    if missing_keys:
        raise SchemaError(
            f"Missing required feature key(s): {sorted(missing_keys)}. "
            f"All {len(schema.required_features)} model features must be present as keys "
            "(a value of None/NaN is allowed and handled by the model's native missing-value logic; "
            "an absent key is not)."
        )

    if len(record) - (1 if schema.identifier_field in record else 0) != len(schema.required_features):
        # Defensive -- keys is a set so duplicates can't literally happen from a dict,
        # but this guards against a caller passing a non-dict mapping with surprising semantics.
        raise SchemaError("Applicant record does not contain exactly the expected feature set.")

    cleaned = {}
    if schema.identifier_field in record:
        cleaned[schema.identifier_field] = record[schema.identifier_field]

    numeric_set = set(schema.numeric_features)
    categorical_set = set(schema.categorical_features)

    for name in schema.required_features:
        value = record[name]
        is_missing = value is None or (isinstance(value, float) and np.isnan(value)) or \
            (isinstance(value, str) and value.strip() == "") or (value is pd.NA)

        if name in numeric_set:
            if is_missing:
                cleaned[name] = np.nan
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise SchemaError(
                    f"Feature '{name}' must be numeric (or None/NaN for missing), got "
                    f"{type(value).__name__}: {value!r}"
                )
            fvalue = float(value)
            if not np.isfinite(fvalue):
                raise SchemaError(f"Feature '{name}' must be finite, got {value!r} (infinite values are not valid).")
            if _is_count_feature(name) and fvalue < 0:
                raise SchemaError(
                    f"Feature '{name}' is a count-type feature and must be >= 0 "
                    f"(Phase 2 validation established count/ratio non-negativity), got {fvalue}."
                )
            cleaned[name] = fvalue

        elif name in categorical_set:
            if is_missing:
                cleaned[name] = np.nan
                continue
            if not isinstance(value, str):
                raise SchemaError(
                    f"Feature '{name}' is categorical and must be a string (or None/NaN for missing), "
                    f"got {type(value).__name__}: {value!r}"
                )
            cleaned[name] = value
        else:  # pragma: no cover -- schema.required_features is exactly numeric ∪ categorical
            raise SchemaError(f"Feature '{name}' is not classified as numeric or categorical in the schema.")

    return cleaned


def validate_batch(records: list[dict], schema: ApplicantSchema) -> list[dict]:
    """Validate every record in a batch up front (fail-fast, not silent-skip).

    Raises SchemaError identifying the exact 0-based row index and reason
    on the first invalid record found, so a caller never receives a
    partially-processed, silently-truncated batch.
    """
    if not isinstance(records, list) or len(records) == 0:
        raise SchemaError("Batch input must be a non-empty list of applicant record dicts.")
    cleaned = []
    for i, record in enumerate(records):
        try:
            cleaned.append(validate_applicant(record, schema))
        except SchemaError as exc:
            raise SchemaError(f"Row {i}: {exc}") from exc
    return cleaned
