# Phase 8B Errors

## No blocking errors

Phase 8B ran without dependency conflicts, data defects, or unresolved
implementation issues. `fastapi==0.111.0`, `uvicorn[standard]==0.29.0`, and
`httpx` (required by FastAPI's `TestClient`) installed cleanly via pip.

## Two self-caught test-authoring bugs, fixed before the final run

1. **`test_risk_score_never_called_probability`** initially banned the
   substring "probability" anywhere in the `/predict` JSON response — but
   Phase 8A's own `limitations` disclaimer legitimately says "not a literal
   probability," which is the correct, intended use of that word (the same
   class of bug documented in Phase 8A's own `PHASE_8_ERRORS.md` for a
   similar over-broad substring check). Fixed by excluding only the
   `limitations` field from the check, since that is the one field allowed
   to discuss the concept of "probability" in order to disclaim it.

2. **`test_internal_exception_details_not_leaked`** initially failed because
   `TestClient`'s default `raise_server_exceptions=True` re-raises the
   original exception after a registered exception handler has already
   produced a response — this is a Starlette `ServerErrorMiddleware` testing
   behavior (it always re-raises after invoking a custom `Exception`
   handler, primarily so pytest can surface unexpected 500s loudly during
   development), not a defect in the API's actual error handling. A real
   HTTP client never sees this re-raise; it only sees the JSON response the
   handler produced. Fixed by constructing a second `TestClient` with
   `raise_server_exceptions=False` specifically for this one test, so the
   assertion inspects the actual wire response rather than the internal
   test-harness exception propagation. Confirmed independently against a
   real `uvicorn` process (Step 17 smoke test) that the server does return a
   clean `500 {"detail": "internal inference error"}` in practice.

Re-ran the full suite after both fixes: **165/165 passed** (112 prior +
53 new).

## Environment constraint discovered during Step 17 (not a code error)

Background server processes started with `... &` inside one
`mcp__workspace__bash` shell invocation do not persist into a subsequent,
separate shell invocation in this sandboxed environment (each tool call
appears to run in its own isolated process namespace). The first attempt to
start a server in one call and `curl`/`pkill` it in a later call found no
running process and got connection failures. Resolved by running the entire
start-server / curl-checks / stop-server sequence within a single shell
invocation, which succeeded end-to-end (see
`results/phase_8B/api_smoke_test_results.json`). This is documented as an
environment characteristic, not worked around by weakening the smoke test's
intent (a real HTTP server was still exercised, just within one call).

## No git repository

Consistent with every prior phase's finding, `git status` still returns
`fatal: not a git repository`. No commit was made, and none was initialized.
