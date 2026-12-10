"""
Night Watch — request validation pipeline (Person 1: Infra, Networking & Validation).

This module turns a raw request body into either a validated
``NightWatchEvent`` or an exact spec error response.

Validation order (spec.md §2) — **the order is load-bearing**:

1. ``400 MALFORMED_JSON``   — body is not valid JSON, or the root is not an object.
2. ``400 MISSING_FIELD``   — a required field for ``event.type`` is absent or null.
3. ``400 INVALID_FIELD``   — wrong JSON type, bad enum value, malformed timestamp, ...
4. ``400 UNKNOWN_TYPE``    — ``type`` missing or not one of the 15 valid event types.
5. ``400 UNKNOWN_SESSION`` — no valid ``SESSION_START`` for this ``session_id``.
6. ``400 UNKNOWN_ACCOUNT`` — money event account / INTERNAL counterparty not in
   ``config.accounts``.

None of these errors consume ``seq`` or mutate session state.

Pydantic's own error taxonomy does not match the spec taxonomy, so the
translation happens here:

* A ``missing`` error on a required field -> ``MISSING_FIELD``.
* A ``literal_error``/``value_error`` on the ``type`` field -> ``UNKNOWN_TYPE``.
* Everything else (``int_type``, ``string_type``, ``float_parsing``, ...) ->
  ``INVALID_FIELD``.

The ``MISSING_FIELD`` vs ``INVALID_FIELD`` split is decided *per field* using
the raw payload: if the key is absent from the JSON, or present with a ``null``
value, the error is ``MISSING_FIELD``; if the key is present with a value of
the wrong type, the error is ``INVALID_FIELD``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Mapping

from pydantic import ValidationError

from .models import (
    EVENT_MODELS,
    EVENT_TYPES,
    MONEY_IN_EVENT_TYPES,
    MONEY_OUT_EVENT_TYPES,
    NightWatchEvent,
)

__all__ = [
    "ValidationOutcome",
    "SessionContext",
    "parse_request_body",
    "validate_event_payload",
    "check_session_known",
    "check_accounts_known",
    "MALFORMED_JSON",
    "UNKNOWN_TYPE",
    "MISSING_FIELD",
    "INVALID_FIELD",
    "UNKNOWN_SESSION",
    "UNKNOWN_ACCOUNT",
]

# --- Error codes -----------------------------------------------------------

MALFORMED_JSON = "MALFORMED_JSON"
UNKNOWN_TYPE = "UNKNOWN_TYPE"
MISSING_FIELD = "MISSING_FIELD"
INVALID_FIELD = "INVALID_FIELD"
UNKNOWN_SESSION = "UNKNOWN_SESSION"
UNKNOWN_ACCOUNT = "UNKNOWN_ACCOUNT"


# ---------------------------------------------------------------------------
# Outcome type
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ValidationOutcome:
    """Result of validating one request body.

    Exactly one of ``event`` / ``error_code`` is meaningful:

    * ``event is not None`` -> the payload is valid.
    * ``error_code is not None`` -> the payload is invalid; ``status_code`` is
      always ``400`` for the Phase 1 taxonomy.
    """

    event: NightWatchEvent | None = None
    error_code: str | None = None
    status_code: int = 400
    detail: str | None = None
    raw_payload: Mapping[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.event is not None and self.error_code is None


@dataclass(frozen=True, slots=True)
class SessionContext:
    """Read-only view of session state needed by the session/account checks.

    Person 2 (session manager) supplies this. The hooks below are pure
    functions of the context, so the API layer never reaches into session
    internals.
    """

    session_id: str
    started: bool = False
    """True once a valid ``SESSION_START`` has been accepted for ``session_id``."""
    account_ids: frozenset[str] = frozenset()
    """The ``config.accounts[].account_id`` set of the active session."""


# ---------------------------------------------------------------------------
# Step 1 — MALFORMED_JSON
# ---------------------------------------------------------------------------


def parse_request_body(body: bytes | str) -> tuple[dict[str, Any] | None, str | None]:
    """Decode a raw request body into a JSON object.

    Returns ``(payload, None)`` on success and ``(None, MALFORMED_JSON)`` when
    the body is not valid JSON or the root value is not a JSON object.
    """
    if isinstance(body, bytes):
        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            return None, MALFORMED_JSON
    else:
        text = body

    if not text.strip():
        return None, MALFORMED_JSON

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None, MALFORMED_JSON

    if not isinstance(payload, dict):
        # Root must be a JSON object: a list, string, number or null is malformed.
        return None, MALFORMED_JSON

    return payload, None


# ---------------------------------------------------------------------------
# Steps 2-4 — MISSING_FIELD / INVALID_FIELD / UNKNOWN_TYPE
# ---------------------------------------------------------------------------


def _field_is_absent_or_null(payload: Mapping[str, Any], path: tuple[str, ...]) -> bool:
    """True when the dotted path is missing from the payload or explicitly null.

    A dotted path such as ``("counterparty", "first_seen")`` navigates nested
    objects; a missing intermediate object also counts as absent.
    """
    current: Any = payload
    for part in path:
        if not isinstance(current, Mapping) or part not in current:
            return True
        current = current[part]
    return current is None


def _error_location(err: Mapping[str, Any]) -> tuple[str, ...]:
    """Extract the dotted field path from a Pydantic error entry."""
    location = err.get("loc", ())
    parts: list[str] = []
    for item in location:
        if isinstance(item, int):
            # Index into a list — collapse to the container name.
            continue
        parts.append(str(item))
    return tuple(parts)


#: Pydantic error types that mean "the key was not supplied at all".
_MISSING_ERROR_TYPES = frozenset(
    {"missing", "missing_argument", "missing_keyword", "missing_keyword_only"}
)


def _classify_pydantic_error(
    err: Mapping[str, Any], payload: Mapping[str, Any]
) -> str:
    """Map one Pydantic error entry to a spec error code.

    * The event ``type`` field -> ``UNKNOWN_TYPE``.
    * A key that is absent from the payload, or present but ``null`` ->
      ``MISSING_FIELD``.
    * Anything else (wrong JSON type, bad enum, malformed timestamp) ->
      ``INVALID_FIELD``.
    """
    location = _error_location(err)
    field = location[-1] if location else ""
    error_type = str(err.get("type", ""))

    if field == "type":
        # Either the key is absent/null (-> UNKNOWN_TYPE per spec §2 step 4) or
        # the value is not a known event type.
        return UNKNOWN_TYPE

    if error_type in _MISSING_ERROR_TYPES:
        return MISSING_FIELD

    # A field that is present but null, or absent, is a MISSING_FIELD rather
    # than an INVALID_FIELD.
    if _field_is_absent_or_null(payload, location):
        return MISSING_FIELD

    return INVALID_FIELD


def validate_event_payload(payload: Mapping[str, Any]) -> ValidationOutcome:
    """Validate a decoded JSON object against the event schemas.

    Applies steps 2-4 of spec.md §2:

    * ``UNKNOWN_TYPE`` when ``type`` is absent/null/not one of the 15 types.
    * ``MISSING_FIELD`` when a required field is absent or null.
    * ``INVALID_FIELD`` for wrong types, bad enums, malformed timestamps and
      non-positive/non-integer amounts.

    Unknown/extra keys are ignored (the models are configured with
    ``extra="ignore"``).
    """
    raw_type = payload.get("type")
    if raw_type is None or raw_type not in EVENT_TYPES:
        # Step 4 — UNKNOWN_TYPE. Checked before schema validation so that a
        # payload with both an unknown type and other problems reports the
        # type error first.
        return ValidationOutcome(
            error_code=UNKNOWN_TYPE,
            status_code=400,
            detail=f"unknown or missing event type: {raw_type!r}",
            raw_payload=payload,
        )

    # ``counterparty.first_seen`` is a required KEY whose value may be null.
    # Pydantic cannot express "key must be present but may hold null" on an
    # ``Optional`` field, so it is checked here — before schema validation,
    # and independently of whether the rest of the payload is valid.
    if raw_type in ("TRANSFER", "MFS_CASHOUT"):
        counterparty = payload.get("counterparty")
        if isinstance(counterparty, Mapping) and "first_seen" not in counterparty:
            return ValidationOutcome(
                error_code=MISSING_FIELD,
                status_code=400,
                detail="counterparty.first_seen is required",
                raw_payload=payload,
            )

    model = EVENT_MODELS[raw_type]
    try:
        event = model.model_validate(dict(payload))
    except ValidationError as exc:
        errors = exc.errors()
        if not errors:  # pragma: no cover - pydantic always reports errors
            return ValidationOutcome(
                error_code=INVALID_FIELD,
                status_code=400,
                detail="payload failed validation",
                raw_payload=payload,
            )

        code = MISSING_FIELD
        for err in errors:
            code = _classify_pydantic_error(err, payload)
            if code == INVALID_FIELD:
                break

        return ValidationOutcome(
            error_code=code,
            status_code=400,
            detail=errors[0].get("msg", ""),
            raw_payload=payload,
        )

    # Pydantic coerces int-like strings in non-strict mode. The spec requires
    # strict JSON typing, so re-check the raw values that must be real ints.
    strict_problem = _strict_int_problems(payload, raw_type)
    if strict_problem is not None:
        return ValidationOutcome(
            error_code=INVALID_FIELD,
            status_code=400,
            detail=strict_problem,
            raw_payload=payload,
        )

    return ValidationOutcome(event=event, raw_payload=payload)


def _strict_int_problems(payload: Mapping[str, Any], event_type: str) -> str | None:
    """Reject values that Pydantic silently coerced into integers.

    Pydantic's default (lax) mode accepts ``"15000"`` for an ``int`` field.
    The spec demands a wrong JSON type be an ``INVALID_FIELD``.
    """
    if event_type in ("ANALYST_VERDICT",):
        raw = payload.get("ref_seq")
        if raw is not None and not isinstance(raw, int):
            return "ref_seq must be an integer"
        return None

    if event_type in MONEY_OUT_EVENT_TYPES or event_type in MONEY_IN_EVENT_TYPES:
        raw = payload.get("amount")
        if raw is not None and (isinstance(raw, bool) or not isinstance(raw, int)):
            return "amount must be an integer"

    raw_seq = payload.get("seq")
    if raw_seq is not None and (isinstance(raw_seq, bool) or not isinstance(raw_seq, int)):
        return "seq must be an integer"

    return None


# ---------------------------------------------------------------------------
# Step 5 — UNKNOWN_SESSION
# ---------------------------------------------------------------------------


def check_session_known(event: NightWatchEvent, context: SessionContext) -> ValidationOutcome:
    """Step 5 — reject events for sessions that never had a valid SESSION_START.

    ``SESSION_START`` itself is always allowed through: it is what *creates*
    the session.
    """
    if event.type == "SESSION_START":
        return ValidationOutcome(event=event)

    if not context.started:
        return ValidationOutcome(
            error_code=UNKNOWN_SESSION,
            status_code=400,
            detail=(
                f"session {event.session_id!r} has no valid SESSION_START"
            ),
        )

    return ValidationOutcome(event=event)


# ---------------------------------------------------------------------------
# Step 6 — UNKNOWN_ACCOUNT
# ---------------------------------------------------------------------------


def check_accounts_known(
    event: NightWatchEvent, context: SessionContext
) -> ValidationOutcome:
    """Step 6 — reject money events that reference unknown accounts.

    * Money events: ``account_id`` must be in ``config.accounts``.
    * ``INTERNAL`` transfers: ``counterparty.account_id`` must also be in
      ``config.accounts``.
    """
    if event.type not in MONEY_OUT_EVENT_TYPES and event.type not in MONEY_IN_EVENT_TYPES:
        return ValidationOutcome(event=event)

    known = context.account_ids
    account_id = getattr(event, "account_id", None)
    if account_id is not None and account_id not in known:
        return ValidationOutcome(
            error_code=UNKNOWN_ACCOUNT,
            status_code=400,
            detail=f"account_id {account_id!r} is not in config.accounts",
        )

    if event.type == "TRANSFER":
        rail = getattr(event, "rail", None)
        counterparty = getattr(event, "counterparty", None)
        if rail == "INTERNAL" and counterparty is not None:
            if counterparty.account_id not in known:
                return ValidationOutcome(
                    error_code=UNKNOWN_ACCOUNT,
                    status_code=400,
                    detail=(
                        "counterparty.account_id "
                        f"{counterparty.account_id!r} is not in config.accounts"
                    ),
                )

    return ValidationOutcome(event=event)
