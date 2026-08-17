"""FinRisk Phase 8B — thin HTTP interface over the Phase 8A inference engine.

This package contains no model logic, no threshold, no risk-band boundaries,
and no independent model loading. It only exposes `src.inference.predict`
over HTTP via FastAPI. See `reports/phase_8B/PHASE_8B_REPORT.md`.

No frontend, dashboard, chatbot, authentication, or deployment infrastructure
lives here (out of scope for Phase 8B).
"""
