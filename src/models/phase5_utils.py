"""Phase 5 — shared directory helper, kept separate from Phase 4's
`results_io.phase4_dirs` so no Phase 4 file is ever touched by Phase 5 code.

Everything else Phase 5 needs (`append_rows`, `save_val_probs`,
`load_val_probs`, `save_pipeline`, `load_pipeline`, `save_json`,
`load_json`) is imported directly from `src.models.results_io` -- those
functions are generic (parameterized by path), not Phase-4-specific, and
are reused unmodified.
"""
from __future__ import annotations

from pathlib import Path

from src.ingestion.config import load_config


def phase5_dirs(cfg=None) -> dict:
    if cfg is None:
        cfg = load_config()
    d = {
        "results": cfg.project_root / "results" / "phase_5",
        "figures": cfg.project_root / "figures" / "phase_5",
        "reports": cfg.project_root / "reports" / "phase_5",
        "models": cfg.data_interim / "phase5_models",
        "interim": cfg.data_interim,
    }
    for p in d.values():
        p.mkdir(parents=True, exist_ok=True)
    return d
