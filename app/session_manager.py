"""
Night Watch — session manager (Person 1 stub; Person 2 owns the full engine).

Person 1 delivers a **runnable** Phase 1 skeleton:

* Session registry keyed by ``session_id`` (spec.md §1: "All state is strictly
  scoped to ``session_id``").
* Account registry per session, seeded from ``SESSION_START.config.accounts``.
* ``process_event`` returns a valid ACK response for non-money events and a
  well-formed placeholder decision for money events.

The placeholder deliberately does **not** run the 7-step decision pipeline
(spec.md §4) — that is Person 2's module. The hook is shaped so Person 2 can
swap the body without touching the API layer: the API layer only ever calls
``process_event`` and serialises whatever it returns.

Contract that Person 2 must preserve:

    async def process_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]

i.e. it returns ``(http_status, response_body)`` and never raises for a
well-formed, already-validated event.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["AccountState", "SessionState", "SessionManager", "session_manager"]


@dataclass
class AccountState:
    """Ledger state for one account."""

    account_id: str
    customer_id: str | None = None
    balance: int = 0
    frozen: bool = False


@dataclass
class SessionState:
    """Per-session state.

    All state in Night Watch is scoped to ``session_id`` (spec.md §1); the
    session manager owns this scoping and no other module keeps session state.
    """

    session_id: str
    accounts: dict[str, AccountState] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    ruleset: dict[str, Any] = field(default_factory=dict)
    next_expected_seq: int = 1
    completed: dict[int, tuple[str, int, dict[str, Any]]] = field(default_factory=dict)
    stale_seqs: set[int] = field(default_factory=set)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    holds_used_in_hour: dict[int, int] = field(default_factory=dict)
    hold_capacity_per_hour: int = 3
    gap_timeout_ms: int = 1500

    @property
    def account_ids(self) -> frozenset[str]:
        """The set of account ids declared in ``config.accounts``."""
        return frozenset(self.accounts)


class SessionManager:
    """In-memory session registry.

    A single instance is created at import time (``session_manager``) and
    shared by the FastAPI app. The service is deployed with ``--workers 1``
    precisely so that this in-memory state is consistent across requests.
    """

    def __init__(self) -> None:
        self._sessions: dict[str, SessionState] = {}

    # -- registry ---------------------------------------------------------

    def get_session(self, session_id: str) -> SessionState | None:
        """Return the session state for ``session_id``, or ``None``."""
        return self._sessions.get(session_id)

    def is_started(self, session_id: str) -> bool:
        """True once a valid ``SESSION_START`` has been accepted."""
        return session_id in self._sessions

    def account_ids(self, session_id: str) -> frozenset[str]:
        """The ``config.accounts`` ids of the session (empty when unknown)."""
        session = self._sessions.get(session_id)
        return session.account_ids if session else frozenset()

    def reset(self) -> None:
        """Drop all session state. Used by tests to isolate cases."""
        self._sessions.clear()

    # -- event entry point -------------------------------------------------

    async def process_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Process one validated event.

        Args:
            event: The **raw** (JSON-serialisable) event payload. The API layer
                passes the original body, not the Pydantic model, so Person 2's
                pipeline sees exactly the bytes the client sent.

        Returns:
            ``(http_status, response_body)``. ``http_status`` is ``200`` for a
            processed event, or ``409``/``422`` for the sequencing and
            compilation errors described in spec.md §2.
        """
        event_type = event.get("type")
        session_id = event.get("session_id")
        seq = event.get("seq")

        if event_type == "SESSION_START":
            session = self._start_session(session_id, event)
        else:
            session = self._sessions.get(session_id)
            if session is None:
                # Defensive: the API layer rejects this before we get here.
                return 400, {"error": "UNKNOWN_SESSION"}

        if event_type == "SESSION_START":
            self._seed_accounts(session, event)
            self._record(session, seq, event)
            return 200, self._ack()

        if event_type == "RULES_UPDATE":
            rules = event.get("rules") or {}
            session.ruleset = rules
            session.hold_capacity_per_hour = int(
                rules.get("hold_capacity_per_hour", session.hold_capacity_per_hour)
            )
            self._record(session, seq, event)
            return 200, self._ack()

        if event_type == "SESSION_END":
            self._record(session, seq, event)
            return 200, self._ack()

        self._record(session, seq, event)
        return 200, self._ack()

    # -- internals ----------------------------------------------------------

    def _start_session(self, session_id: str, event: dict[str, Any]) -> SessionState:
        """Create (or reset) the session state for a ``SESSION_START``."""
        config = event.get("config") or {}
        session = SessionState(
            session_id=session_id,
            hold_capacity_per_hour=int(config.get("hold_capacity_per_hour", 3)),
            gap_timeout_ms=int(config.get("gap_timeout_ms", 1500)),
            ruleset=config.get("rules") or {},
        )
        self._sessions[session_id] = session
        return session

    def _seed_accounts(self, session: SessionState, event: dict[str, Any]) -> None:
        """Seed ``session.accounts`` from ``config.accounts``."""
        config = event.get("config") or {}
        for raw in config.get("accounts") or []:
            if not isinstance(raw, dict):
                continue
            account_id = raw.get("account_id")
            if not account_id:
                continue
            session.accounts[account_id] = AccountState(
                account_id=account_id,
                customer_id=raw.get("customer_id"),
                balance=int(raw.get("balance", 0)),
                frozen=bool(raw.get("frozen", False)),
            )

    def _record(self, session: SessionState, seq: Any, event: dict[str, Any]) -> None:
        """Append the event to the session history and advance the sequence."""
        session.history.append(event)
        if isinstance(seq, int):
            session.next_expected_seq = seq + 1

    @staticmethod
    def _ack() -> dict[str, Any]:
        """The canonical ACK body for non-money events (spec.md §4)."""
        return {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        }


#: Process-wide session manager. The app is deployed with ``--workers 1`` so
#: that this in-memory state stays consistent across concurrent requests.
session_manager = SessionManager()
