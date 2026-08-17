"""FinRisk Phase 8A — inference and risk-scoring engine.

This package wraps the LOCKED Phase 4/5/6/7 XGBoost model in a
schema-validated, deterministic, applicant-level inference layer. It
does not retrain, tune, recalibrate, or otherwise modify the model in
any way -- it only loads the existing locked pipeline artifact and
scores new applicant records with it.

No API, UI, or deployment code lives here (out of scope for Phase 8A).
"""
