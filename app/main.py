"""
Night Watch — FastAPI application (Person 1: Infra, Networking & Validation).

Endpoints (spec.md §1):

* ``GET  /health`` -> ``200`` ``{"status": "ok"}``
* ``POST /decide`` -> ``200`` decision JSON, or ``400`` ``{"error": "<CODE>"}``

``POST /decide`` accepts a **raw** JSON body (not a typed FastAPI body model)
so that the validation pipeline can produce the exact spec error codes
instead of FastAPI's default ``422`` envelope.

Deployment note: the service must run with a **single worker**
(``uvicorn app.main:app --workers 1``) so that the in-memory session state
stays consistent across concurrent requests.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from .session_manager import SessionManager, session_manager
from .validators import (
    SessionContext,
    check_accounts_known,
    check_session_known,
    parse_request_body,
    validate_event_payload,
)

__all__ = ["app", "create_app", "session_manager"]


def _error(code: str) -> JSONResponse:
    """Build the exact error body required by the spec: ``{"error": "<CODE>"}``."""
    return JSONResponse(status_code=400, content={"error": code})


def create_app(manager: SessionManager | None = None) -> FastAPI:
    """Build the FastAPI application.

    Args:
        manager: Session manager to use. Defaults to the process-wide
            ``session_manager`` singleton. Tests inject an isolated manager.
    """
    active_manager = manager if manager is not None else session_manager

    application = FastAPI(
        title="Night Watch",
        version="0.1.0",
        description="Real-time fraud decisioning for night-shift banking traffic.",
    )

    # -- health ------------------------------------------------------------

    @application.get("/health")
    async def health() -> dict[str, str]:
        """Liveness probe. Must respond in well under one second."""
        return {"status": "ok"}

    # -- decide ------------------------------------------------------------

    @application.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        """Validate an event and return its decision."""
        body = await request.body()

        # Step 1 — MALFORMED_JSON.
        payload, malformed = parse_request_body(body)
        if malformed is not None or payload is None:
            return _error(malformed or "MALFORMED_JSON")

        # Steps 2-4 — MISSING_FIELD / INVALID_FIELD / UNKNOWN_TYPE.
        outcome = validate_event_payload(payload)
        if outcome.event is None:
            return _error(outcome.error_code or "INVALID_FIELD")

        event = outcome.event

        # Step 5 — UNKNOWN_SESSION.
        session_outcome = check_session_known(
            event,
            SessionContext(
                session_id=event.session_id,
                started=active_manager.is_started(event.session_id),
                account_ids=active_manager.account_ids(event.session_id),
            ),
        )
        if session_outcome.event is None:
            return _error(session_outcome.error_code or "UNKNOWN_SESSION")

        # Step 6 — UNKNOWN_ACCOUNT.
        account_outcome = check_accounts_known(
            event,
            SessionContext(
                session_id=event.session_id,
                started=True,
                account_ids=active_manager.account_ids(event.session_id),
            ),
        )
        if account_outcome.event is None:
            return _error(account_outcome.error_code or "UNKNOWN_ACCOUNT")

        # Step 7 — SESSION_START must open a session at seq == 1.
        # A SESSION_START for a new session at any other seq can never be
        # satisfied (there is no earlier event to wait for), so it is
        # rejected here rather than burning the whole gap timeout and
        # creating a phantom stale seq 1. A SESSION_START at seq == 1 for
        # an already-started session falls through to the idempotency path.
        if (
            event.type == "SESSION_START"
            and event.seq != 1
            and not active_manager.is_started(event.session_id)
        ):
            return _error("INVALID_FIELD")

        # Validation passed: hand the event to the session manager.
        status, response_body = await active_manager.process_event(payload)
        return JSONResponse(status_code=status, content=response_body)

    return application


#: The ASGI application. Run with: ``uvicorn app.main:app --workers 1``.
app = create_app()
