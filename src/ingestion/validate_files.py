"""Phase 1 step 1: verify the expected raw files exist before doing anything else.

Per project Rule 25 ("do not silently continue when critical validation
fails"), a missing `required: true` file raises FinRiskIngestionError rather
than letting the pipeline continue with partial data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .config import FinRiskConfig, load_config
from .logging_utils import get_logger


class FinRiskIngestionError(Exception):
    """Raised when a critical Phase 1 validation check fails."""


@dataclass
class FileCheckResult:
    present: list[str] = field(default_factory=list)
    missing_required: list[str] = field(default_factory=list)
    missing_optional: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.missing_required) == 0

    def as_dict(self) -> dict:
        return {
            "present": self.present,
            "missing_required": self.missing_required,
            "missing_optional": self.missing_optional,
            "unexpected": self.unexpected,
            "ok": self.ok,
        }


def check_raw_files(cfg: FinRiskConfig) -> FileCheckResult:
    logger = get_logger(__name__, cfg.logs_dir)
    result = FileCheckResult()

    cfg.data_raw.mkdir(parents=True, exist_ok=True)
    actual_files = {p.name for p in cfg.data_raw.iterdir() if p.is_file() and not p.name.startswith(".")}

    for filename, spec in cfg.expected_files.items():
        if filename in actual_files:
            result.present.append(filename)
        elif spec.get("required", False):
            result.missing_required.append(filename)
        else:
            result.missing_optional.append(filename)

    known = set(cfg.expected_files.keys())
    result.unexpected = sorted(actual_files - known)

    if result.missing_required:
        logger.error(
            "Missing required raw files: %s. See data/README.md for the "
            "download procedure.",
            result.missing_required,
        )
    else:
        logger.info("All required raw files present: %s", result.present)

    if result.missing_optional:
        logger.warning("Missing optional raw files: %s", result.missing_optional)

    if result.unexpected:
        logger.warning("Unexpected files in data/raw/ not in config: %s", result.unexpected)

    return result


def require_raw_files(cfg: FinRiskConfig) -> FileCheckResult:
    """Same as check_raw_files but raises if any required file is missing."""
    result = check_raw_files(cfg)
    if not result.ok:
        raise FinRiskIngestionError(
            f"Cannot proceed: missing required raw files {result.missing_required}. "
            f"Follow data/README.md to download the Home Credit Default Risk "
            f"dataset and place the CSVs in data/raw/."
        )
    return result


if __name__ == "__main__":
    cfg = load_config()
    res = check_raw_files(cfg)
    print(res.as_dict())
