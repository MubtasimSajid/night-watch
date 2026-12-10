"""
Night Watch — session manager, sequencing engine and decision pipeline.

This module implements the two engines described in ``spec.md``:

* **§3 — Sequencing, concurrency & out-of-order handling.** Per-session
  ``next_expected_seq``, an idempotent ``completed`` cache, stale-seq
  rejection, and out-of-order buffering with a bounded gap timeout.
* **§4 — The 7-step money-event pipeline.** Money-in, freeze check, funds
  check, rule engine, hold capacity, freeze action, ledger & history commit.
* **§5 — Analyst verdict mechanics.** ``FRAUD`` refunds an open hold and
  marks the payee as confirmed fraud; ``LEGIT`` settles an ``INTERNAL``
  transfer.

Person 1 owns this module; Person 2 owns ``app/core/feature_extractor.py``
and ``app/core/rule_engine.py``, whose public functions are called here
unchanged.

Design rules
------------
1. **Session isolation.** Every piece of mutable state lives on a
   :class:`SessionState` keyed by ``session_id`` (spec.md §1). No module-level
   mutable state is shared between sessions.
2. **The state lock is never held while waiting.** ``state_lock`` guards
   mutations of the ledger, history, active ruleset, ``completed`` map and
   ``next_expected_seq``. It is *released* before any ``await`` that waits
   for a missing ``seq``, otherwise a gap would deadlock the whole session.
3. **The lock is loop-affine.** An ``asyncio.Lock`` created in one event loop
   cannot be used in another (it raises ``RuntimeError``). Because the
   module-level ``session_manager`` singleton is constructed at import time,
   locks are created **lazily inside the running loop** and remember which
   loop they belong to; a cross-loop misuse raises a clear error instead of
   failing mysteriously.
4. **Validation errors never reach here.** ``app/main.py`` enforces steps 1-6
   of spec.md §2 before calling :meth:`SessionManager.process_event`, so this
   module only ever sees well-formed payloads. A ``400`` therefore never
   consumes a ``seq`` and never touches session state.
5. **A ``422`` does consume the sequence.** ``COMPILATION_FAILED`` is cached
   in ``completed`` so a duplicate retry gets the identical ``422`` back
   (spec.md §2).

Public API (stable — do not break):
    async def process_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping

from .core.contracts import (
    CompiledRuleset,
    Decision,
    ExtractionContext,
    SessionHistoryItem,
)
from .core.feature_extractor import compute_facts
from .core.rule_engine import evaluate_ruleset
from .ledger import (
    DEFAULT_HOLD_CAPACITY_PER_HOUR,
    AccountState,
    HoldRecord,
    Ledger,
)
from .models import MONEY_IN_EVENT_TYPES, MONEY_OUT_EVENT_TYPES

__all__ = [
    "AccountState",
    "HoldRecord",
    "CachedResponse",
    "SessionState",
    "SessionManager",
    "session_manager",
    "canonical_payload_hash",
    "format_explanation",
    "parse_timestamp",
    "PAYLOAD_MISMATCH",
    "STALE_SEQ",
    "COMPILATION_FAILED",
    "CompilationFailedError",
    "DEFAULT_GAP_TIMEOUT_MS",
    "DEFAULT_HOLD_CAPACITY_PER_HOUR",
]

# ---------------------------------------------------------------------------
# Error codes (spec.md §2 — the sequencing / compilation taxonomy)
# ---------------------------------------------------------------------------

PAYLOAD_MISMATCH = "PAYLOAD_MISMATCH"
STALE_SEQ = "STALE_SEQ"
COMPILATION_FAILED = "COMPILATION_FAILED"

#: Default maximum wait for a missing ``seq`` (spec.md §1).
DEFAULT_GAP_TIMEOUT_MS = 1500


class CompilationFailedError(RuntimeError):
    """Raised when a ruleset cannot be compiled (spec.md §2).

    Person 2/3's own ``CompilationError`` does not exist yet, so every error
    the compiler raises is wrapped in this type. The original exception is
    preserved as the ``__cause__``.
    """



# ---------------------------------------------------------------------------
# Compiler hook
# ---------------------------------------------------------------------------
#
# ``app/core/compiler.py`` is owned by Person 2/3 and is not merged yet. The
# session manager resolves it **at import time** and falls back to a local
# stub so the service runs standalone. When the real compiler lands it is
# picked up automatically, with no change to this module.
#
# The checklist declares ``async def compile_ruleset(...)`` but every other
# Person 2 module is synchronous, so the call site supports BOTH: an
# awaitable result is awaited, a plain result is used as-is.

try:  # pragma: no cover - depends on a teammate's merge
    from app.core.compiler import compile_ruleset as _compile_ruleset  # type: ignore

    _COMPILER_AVAILABLE = True
except ImportError:  # pragma: no cover - the expected state today
    _compile_ruleset = None
    _COMPILER_AVAILABLE = False


def _stub_compile_ruleset(raw_ruleset: Mapping[str, Any] | None) -> CompiledRuleset:
    """Compile a ruleset into an empty, default-only :class:`CompiledRuleset`.

    Used when ``app/core/compiler.py`` is not available. The ruleset's
    ``default`` decision and reason are honoured — so a ``RULES_UPDATE`` can
    still change the fallback behaviour — but no English rule is evaluated.
    Every money event therefore takes the default path until the real
    compiler is merged.
    """
    raw = raw_ruleset if isinstance(raw_ruleset, Mapping) else {}
    default = raw.get("default")
    default = default if isinstance(default, Mapping) else {}

    decision = default.get("decision", "APPROVE")
    if decision not in ("APPROVE", "HOLD", "DECLINE"):
        decision = "APPROVE"
    reason = default.get("reason")
    reason = reason if isinstance(reason, str) and reason else "NONE"

    return CompiledRuleset(
        rules=(),
        default_decision=Decision(decision),
        default_reason=reason,
        required_facts=frozenset(),
    )


async def _compile_with(raw_ruleset: Mapping[str, Any] | None) -> CompiledRuleset:
    """Compile ``raw_ruleset``, supporting both sync and async compilers.

    Raises:
        Exception: whatever the compiler raises. The caller turns this into
            ``422 COMPILATION_FAILED``; the exception type is not pinned
            because Person 2/3's ``CompilationError`` does not exist yet.
    """
    if _compile_ruleset is None:
        return _stub_compile_ruleset(raw_ruleset)

    result = _compile_ruleset(raw_ruleset)
    if inspect.isawaitable(result):
        result = await result
    return result


# ---------------------------------------------------------------------------
# Canonical hashing (idempotency keys)
# ---------------------------------------------------------------------------


def canonical_payload_hash(payload: Mapping[str, Any]) -> str:
    """Return a deterministic SHA-256 hash of ``payload``.

    The canonical form is ``json.dumps`` with sorted keys, no whitespace and
    no ASCII escaping. Two payloads that differ only in key order hash
    identically; payloads that differ in value — or in JSON type (``1`` vs
    ``1.0`` vs ``true``) — do not.

    The **raw** payload is hashed, not the validated model. A retry that
    differs only in fields the schema ignores therefore counts as a
    different payload and is rejected with ``409 PAYLOAD_MISMATCH`` — the
    literal reading of spec.md §2 ("canonical JSON payload differs").
    """
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Timestamps
# ---------------------------------------------------------------------------


def parse_timestamp(value: Any) -> datetime:
    """Parse an ISO-8601 timestamp into a timezone-aware ``datetime``.

    The raw payload carries ``ts`` as a *string*, but Person 2's
    ``ExtractionContext`` requires a ``datetime`` (``event_ts`` raises
    ``ValueError`` otherwise). Every timestamp is parsed before it reaches
    the rule engine.
    """
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str):
        raise ValueError(f"timestamp must be an ISO-8601 string, got {type(value).__name__}")
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"timestamp must carry a UTC offset: {value!r}")
    return parsed


# ---------------------------------------------------------------------------
# Explanation formatting
# ---------------------------------------------------------------------------


def _render_fact_value(value: Any) -> str:
    """Render a fact value for the explanation string.

    Booleans render **lowercase** (``true`` / ``false``) to match the
    golden reference file.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    return str(value)


def format_explanation(
    decision: str,
    matched_rules: list[str] | tuple[str, ...],
    reason_codes: list[str] | tuple[str, ...],
    facts: Mapping[str, Any] | None,
) -> str:
    """Build the human-readable explanation for a decision.

    The format matches the golden reference file::

        HOLD by R-ATO-03 (ACCOUNT_TAKEOVER); facts: f.mins_since_sim_swap=15, ...

    * The **controlling rule** is the last matched rule — which is the
      ``stop: true`` rule whenever one matched, because evaluation halts
      there.
    * The reason is the **first** reason code.
    * The facts are rendered in **first-consultation order** (the insertion
      order of ``RuleEvaluationResult.evaluated_facts``), NOT sorted. The
      extractor returns sorted keys, so the engine's ``consulted`` mapping is
      the only source that preserves the order the rules actually read the
      facts in.
    """
    reason = reason_codes[0] if reason_codes else "NONE"

    if not matched_rules:
        return f"{decision} by default (reason: {reason})."

    controlling = matched_rules[-1]
    if not facts:
        return f"{decision} by {controlling} ({reason})."

    rendered = ", ".join(
        f"{key}={_render_fact_value(value)}" for key, value in facts.items()
    )
    return f"{decision} by {controlling} ({reason}); facts: {rendered}."


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CachedResponse:
    """A completed event's response, cached for idempotent retries.

    ``body`` is deep-copied on write and on read so that neither the cache
    nor a caller can mutate the other's copy.
    """

    seq: int
    payload_hash: str
    status_code: int
    body: Mapping[str, Any]


@dataclass
class SessionState:
    """All state for one ``session_id`` (spec.md §1).

    The sequencing fields implement spec.md §3:

    * ``next_expected_seq`` — the ``seq`` the session is waiting for.
    * ``completed`` — ``seq -> CachedResponse``, for idempotent retries.
    * ``stale_seqs`` — ``seq`` values skipped by a gap timeout.
    * ``waiters`` — ``seq -> asyncio.Event``, for out-of-order buffering.

    The lock is created lazily inside the running event loop (see the module
    docstring, rule 3).
    """

    session_id: str

    # -- ledger ------------------------------------------------------------
    accounts: dict[str, AccountState] = field(default_factory=dict)
    ledger: Ledger = field(default_factory=Ledger)

    # -- history -----------------------------------------------------------
    history: list[SessionHistoryItem] = field(default_factory=list)
    """Committed events in ascending ``seq`` order. Gaps are allowed."""

    # -- rules -------------------------------------------------------------
    ruleset: CompiledRuleset = field(default_factory=CompiledRuleset)

    # -- sequencing (spec.md §3) -------------------------------------------
    next_expected_seq: int = 1
    completed: dict[int, CachedResponse] = field(default_factory=dict)
    stale_seqs: set[int] = field(default_factory=set)
    waiters: dict[int, asyncio.Event] = field(default_factory=dict)

    # -- config ------------------------------------------------------------
    hold_capacity_per_hour: int = DEFAULT_HOLD_CAPACITY_PER_HOUR
    gap_timeout_ms: int = DEFAULT_GAP_TIMEOUT_MS
    night_start: datetime | None = None
    night_end: datetime | None = None

    # -- lock --------------------------------------------------------------
    _lock: asyncio.Lock | None = None
    _lock_loop: int | None = None

    @property
    def account_ids(self) -> frozenset[str]:
        """The set of account ids declared in ``config.accounts``."""
        return frozenset(self.accounts)

    @property
    def confirmed_fraud_payees(self) -> frozenset[str]:
        """Counterparty ids an analyst has confirmed as fraudulent."""
        return frozenset(self.ledger.confirmed_fraud_payees)

    @property
    def holds_used_in_hour(self) -> dict[int, int]:
        """Holds granted per Dhaka clock hour."""
        return dict(self.ledger.holds_used_per_hour)

    def state_lock(self) -> asyncio.Lock:
        """Return the per-session state lock.

        The lock is created on first use, inside the running event loop. An
        ``asyncio.Lock`` is bound to the loop it was first contended in, so
        reusing one across loops raises ``RuntimeError``. Rather than let
        that surface as an obscure failure, a cross-loop use raises an
        explicit error here.
        """
        loop_id = id(asyncio.get_running_loop())
        if self._lock is None:
            self._lock = asyncio.Lock()
            self._lock_loop = loop_id
        elif self._lock_loop != loop_id:
            raise RuntimeError(
                f"session {self.session_id!r} state lock belongs to a different "
                "event loop; create a fresh SessionManager per event loop"
            )
        return self._lock


# ---------------------------------------------------------------------------
# Session manager
# ---------------------------------------------------------------------------


class SessionManager:
    """In-memory session registry and sequencing engine.

    A single instance is created at import time (``session_manager``) and
    shared by the FastAPI app. The service is deployed with ``--workers 1``
    precisely so that this in-memory state stays consistent across requests.

    Args:
        compiler: Optional ruleset compiler. Defaults to
            ``app.core.compiler.compile_ruleset`` when it is available, and
            to a local stub otherwise. Tests inject a fake compiler to
            exercise the rule-driven paths without the real compiler.
    """

    def __init__(self, compiler: Callable[[Mapping[str, Any] | None], Any] | None = None) -> None:
        self._sessions: dict[str, SessionState] = {}
        self._compiler = compiler
        self._creation_lock: asyncio.Lock | None = None
        self._creation_lock_loop: int | None = None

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

    def _creation_guard(self) -> asyncio.Lock:
        """Return the global session-creation lock.

        Same loop-affinity rule as :meth:`SessionState.state_lock`.
        """
        loop_id = id(asyncio.get_running_loop())
        if self._creation_lock is None:
            self._creation_lock = asyncio.Lock()
            self._creation_lock_loop = loop_id
        elif self._creation_lock_loop != loop_id:
            raise RuntimeError(
                "session creation lock belongs to a different event loop; "
                "create a fresh SessionManager per event loop"
            )
        return self._creation_lock

    async def _compile(self, raw_ruleset: Mapping[str, Any] | None) -> CompiledRuleset:
        """Compile a ruleset with the manager's compiler.

        Uses the injected ``compiler`` when one was supplied (tests inject a
        fake to exercise the rule-driven paths), and otherwise the module
        level compiler resolved at import time — or the local stub when
        ``app/core/compiler.py`` has not been merged yet.
        """
        if self._compiler is not None:
            result = self._compiler(raw_ruleset)
            if inspect.isawaitable(result):
                result = await result
            return result
        return await _compile_with(raw_ruleset)

    async def _compile_or_fail(
        self, raw_ruleset: Mapping[str, Any] | None
    ) -> CompiledRuleset:
        """Compile a ruleset, translating any compiler error into a failure.

        Person 2/3's ``CompilationError`` does not exist yet, so every
        exception the compiler raises is treated as a compilation failure
        and surfaced as ``422 COMPILATION_FAILED``. The original error is
        re-raised as the cause so it is never silently lost.
        """
        try:
            return await self._compile(raw_ruleset)
        except Exception as exc:  # noqa: BLE001 - the compiler is a teammate's module
            raise CompilationFailedError(str(exc)) from exc

    # -- event entry point -------------------------------------------------

    async def process_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Process one validated event.

        Args:
            event: The **raw** (JSON-serialisable) event payload. The API
                layer passes the original body, not the Pydantic model, so
                the pipeline sees exactly the bytes the client sent.

        Returns:
            ``(http_status, response_body)``. ``http_status`` is ``200`` for a
            processed event, ``409`` for the sequencing errors
            (``PAYLOAD_MISMATCH`` / ``STALE_SEQ``) and ``422`` for
            ``COMPILATION_FAILED``.
        """
        session_id = event["session_id"]
        seq = event["seq"]
        event_type = event["type"]
        payload_hash = canonical_payload_hash(event)

        # -- Phase A: make sure the session exists -------------------------
        if event_type == "SESSION_START":
            session = await self._ensure_session(session_id, event)
        else:
            session = self._sessions.get(session_id)
            if session is None:
                # Defensive: the API layer rejects this with 400
                # UNKNOWN_SESSION before we get here.
                return 400, {"error": "UNKNOWN_SESSION"}

        # -- Phase B: the sequencing gate ----------------------------------
        # The deadline is computed ONCE so that a request can never wait
        # longer than `gap_timeout_ms` in total, no matter how often it is
        # woken and re-queued.
        deadline = time.monotonic() + (session.gap_timeout_ms / 1000.0)

        while True:
            async with session.state_lock():
                cached = session.completed.get(seq)
                if cached is not None:
                    if cached.payload_hash == payload_hash:
                        return cached.status_code, copy.deepcopy(dict(cached.body))
                    return 409, {"error": PAYLOAD_MISMATCH}

                if seq in session.stale_seqs or seq < session.next_expected_seq:
                    return 409, {"error": STALE_SEQ}

                if seq == session.next_expected_seq:
                    break

                # Ahead of the expected sequence: register a waiter and
                # release the lock before waiting.
                waiter = session.waiters.setdefault(seq, asyncio.Event())

            # --- outside the lock: never sleep holding `state_lock` ------
            remaining = deadline - time.monotonic()
            if remaining < 0:
                remaining = 0.0

            try:
                await asyncio.wait_for(waiter.wait(), timeout=remaining)
            except TimeoutError:
                # The gap timeout expired. Re-acquire the lock and RE-CHECK:
                # the missing seq may have arrived in the race window, in
                # which case this event is not stale at all.
                async with session.state_lock():
                    if seq in session.completed:
                        continue
                    if seq == session.next_expected_seq:
                        continue
                    if seq in session.stale_seqs or seq < session.next_expected_seq:
                        return 409, {"error": STALE_SEQ}
                    self._skip_gap(session, seq)
                continue

            # Woken up: loop round and re-evaluate every condition. An
            # `asyncio.Event` is level-triggered, so being woken does not
            # mean it is our turn.

        # -- Phase C: execute ----------------------------------------------
        async with session.state_lock():
            # MANDATORY re-check. Two concurrent requests for the same seq
            # can both pass the gate above before either executes; this is
            # what serialises them into a single execution.
            cached = session.completed.get(seq)
            if cached is not None:
                if cached.payload_hash == payload_hash:
                    return cached.status_code, copy.deepcopy(dict(cached.body))
                return 409, {"error": PAYLOAD_MISMATCH}

            if seq in session.stale_seqs or seq < session.next_expected_seq:
                return 409, {"error": STALE_SEQ}

            if seq != session.next_expected_seq:
                # The gap moved under us (another waiter skipped it). Go back
                # round the gate.
                return await self._process_after_gate_move(session, event, payload_hash, deadline)

            status, body = await self._execute(session, event, payload_hash)

            session.completed[seq] = CachedResponse(
                seq=seq,
                payload_hash=payload_hash,
                status_code=status,
                body=copy.deepcopy(body),
            )
            session.next_expected_seq = seq + 1
            self._wake(session, session.next_expected_seq)
            self._prune_waiters(session)
            return status, body

    async def _process_after_gate_move(
        self,
        session: SessionState,
        event: dict[str, Any],
        payload_hash: str,
        deadline: float,
    ) -> tuple[int, dict[str, Any]]:
        """Re-enter the gate when the expected sequence moved underneath us.

        The gap was skipped by another waiter between the gate check and the
        execution check, so this event's ``seq`` is now behind
        ``next_expected_seq`` and must be rejected as stale.
        """
        seq = event["seq"]
        if seq in session.completed:
            cached = session.completed[seq]
            if cached.payload_hash == payload_hash:
                return cached.status_code, copy.deepcopy(dict(cached.body))
            return 409, {"error": PAYLOAD_MISMATCH}
        if seq in session.stale_seqs or seq < session.next_expected_seq:
            return 409, {"error": STALE_SEQ}
        # Should be unreachable: the sequence moved forward but our seq is
        # still ahead of it, so it is simply not our turn yet.
        remaining = deadline - time.monotonic()
        if remaining < 0:
            remaining = 0.0
        waiter = session.waiters.setdefault(seq, asyncio.Event())
        try:
            await asyncio.wait_for(waiter.wait(), timeout=remaining)
        except TimeoutError:
            async with session.state_lock():
                if seq in session.completed:
                    cached = session.completed[seq]
                    if cached.payload_hash == payload_hash:
                        return cached.status_code, copy.deepcopy(dict(cached.body))
                    return 409, {"error": PAYLOAD_MISMATCH}
                if seq in session.stale_seqs or seq < session.next_expected_seq:
                    return 409, {"error": STALE_SEQ}
                self._skip_gap(session, seq)
            return await self._process_after_gate_move(session, event, payload_hash, deadline)
        return await self._process_after_gate_move(session, event, payload_hash, deadline)

    # -- gate helpers -----------------------------------------------------

    def _skip_gap(self, session: SessionState, target_seq: int) -> None:
        """Advance past missing sequence numbers and mark them stale.

        Called under ``state_lock`` when the gap timeout expires. Every
        skipped ``seq`` is recorded in ``stale_seqs`` so a late copy is
        rejected with ``409 STALE_SEQ`` (spec.md §3 step 3).

        The waiter events are ``set()`` but **not** popped: an
        ``asyncio.Event`` is level-triggered, so every request waiting on
        that sequence wakes up and re-checks its own conditions.
        """
        skipped: list[int] = []
        while session.next_expected_seq < target_seq:
            missing = session.next_expected_seq
            session.stale_seqs.add(missing)
            skipped.append(missing)
            session.next_expected_seq = missing + 1

        for seq in skipped:
            self._wake(session, seq)
        self._wake(session, target_seq)

    def _wake(self, session: SessionState, seq: int) -> None:
        """Wake the requests waiting for ``seq``. Called under the lock."""
        event = session.waiters.get(seq)
        if event is not None:
            event.set()

    def _prune_waiters(self, session: SessionState) -> None:
        """Drop waiter events for sequences that are now behind the cursor.

        A waiter whose event is pruned still holds a reference to it, so a
        pending ``wait()`` keeps working — it simply will not be woken, and
        will fall through to the timeout path, which re-checks under the lock
        and reaches the right answer anyway.
        """
        stale = [
            seq
            for seq in session.waiters
            if seq < session.next_expected_seq
        ]
        for seq in stale:
            session.waiters.pop(seq, None)

    # -- session lifecycle -------------------------------------------------

    async def _ensure_session(
        self, session_id: str, event: dict[str, Any]
    ) -> SessionState:
        """Create the session for a ``SESSION_START`` if it does not exist.

        The creation lock guarantees that two concurrent ``SESSION_START``
        events for the same ``session_id`` cannot both create a session.
        """
        async with self._creation_guard():
            existing = self._sessions.get(session_id)
            if existing is not None:
                return existing

            config = event.get("config")
            config = config if isinstance(config, Mapping) else {}

            session = SessionState(
                session_id=session_id,
                hold_capacity_per_hour=self._as_int(
                    config.get("hold_capacity_per_hour"), DEFAULT_HOLD_CAPACITY_PER_HOUR
                ),
                gap_timeout_ms=self._as_int(
                    config.get("gap_timeout_ms"), DEFAULT_GAP_TIMEOUT_MS
                ),
            )
            self._seed_accounts(session, config)
            session.ledger.hold_capacity_per_hour = session.hold_capacity_per_hour

            night_start = config.get("night_start")
            night_end = config.get("night_end")
            if isinstance(night_start, str):
                session.night_start = parse_timestamp(night_start)
            if isinstance(night_end, str):
                session.night_end = parse_timestamp(night_end)

            self._sessions[session_id] = session
            return session

    @staticmethod
    def _as_int(value: Any, default: int) -> int:
        """Coerce a config value to ``int``, falling back to ``default``."""
        if isinstance(value, bool) or not isinstance(value, int):
            return default
        return value

    def _seed_accounts(self, session: SessionState, config: Mapping[str, Any]) -> None:
        """Seed the session's accounts from ``config.accounts``."""
        for raw in config.get("accounts") or []:
            if not isinstance(raw, Mapping):
                continue
            account_id = raw.get("account_id")
            if not isinstance(account_id, str) or not account_id:
                continue
            balance = raw.get("balance")
            account = AccountState(
                account_id=account_id,
                customer_id=raw.get("customer_id"),
                balance=balance if isinstance(balance, int) and not isinstance(balance, bool) else 0,
                frozen=bool(raw.get("frozen", False)),
            )
            session.accounts[account_id] = account
            session.ledger.accounts[account_id] = account

    # -- execution ---------------------------------------------------------

    async def _execute(
        self, session: SessionState, event: dict[str, Any], payload_hash: str
    ) -> tuple[int, dict[str, Any]]:
        """Run the pipeline for one event. Called under ``state_lock``."""
        event_type = event["type"]
        seq = event["seq"]

        if event_type == "SESSION_START":
            return await self._apply_session_start(session, event)
        if event_type == "RULES_UPDATE":
            return await self._apply_rules_update(session, event)
        if event_type == "ANALYST_VERDICT":
            return self._apply_analyst_verdict(session, event)
        if event_type in MONEY_IN_EVENT_TYPES or event_type in MONEY_OUT_EVENT_TYPES:
            return self._apply_money_event(session, event, seq)
        return self._apply_non_money_event(session, event, seq)

    # -- non-money events --------------------------------------------------

    async def _apply_session_start(
        self, session: SessionState, event: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """Compile the initial ruleset and activate it.

        On a compilation failure the spec (spec.md §2) requires the session
        to be **kept** with an empty ruleset, the ``seq`` to be consumed and
        the ``422`` to be cached for duplicate retries.
        """
        config = event.get("config")
        config = config if isinstance(config, Mapping) else {}
        raw_rules = config.get("rules")

        try:
            compiled = await self._compile_or_fail(raw_rules)
        except CompilationFailedError:
            session.ruleset = _stub_compile_ruleset(None)
            return 422, {"error": COMPILATION_FAILED}

        session.ruleset = compiled
        self._append_history(session, event["seq"], event)
        return 200, self._ack()

    async def _apply_rules_update(
        self, session: SessionState, event: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """Compile and swap the active ruleset.

        On a compilation failure the **previous ruleset stays active** and the
        event is rejected with ``422 COMPILATION_FAILED`` (spec.md §2).
        """
        raw_rules = event.get("rules")

        try:
            compiled = await self._compile_or_fail(raw_rules)
        except CompilationFailedError:
            return 422, {"error": COMPILATION_FAILED}

        session.ruleset = compiled
        return 200, self._ack()

    def _apply_analyst_verdict(
        self, session: SessionState, event: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        """Apply an analyst verdict to a referenced event (spec.md §5).

        * A ``FRAUD`` verdict on a referenced ``TRANSFER`` marks the
          counterparty as a confirmed fraudulent payee — **regardless** of
          whether that transfer was approved, held or declined.
        * A referenced event with an open ``HOLD`` is settled: ``FRAUD``
          refunds the sender, ``LEGIT`` keeps the sender debited and credits
          the counterparty on the ``INTERNAL`` rail.
        """
        ref_seq = event.get("ref_seq")
        verdict = event.get("verdict")

        if isinstance(ref_seq, int) and not isinstance(ref_seq, bool):
            referenced = self._history_item(session, ref_seq)

            if referenced is not None and referenced.type == "TRANSFER":
                if verdict == "FRAUD":
                    session.ledger.mark_fraud_payee(referenced.counterparty_account_id)

            hold = session.ledger.hold_for(ref_seq)
            if hold is not None:
                session.ledger.resolve_hold(hold, verdict if verdict == "FRAUD" else "LEGIT")

        return 200, self._ack()

    @staticmethod
    def _history_item(session: SessionState, seq: int) -> SessionHistoryItem | None:
        """Find the committed history item for ``seq``, or ``None``."""
        for item in session.history:
            if item.seq == seq:
                return item
        return None

    def _apply_non_money_event(
        self, session: SessionState, event: dict[str, Any], seq: int
    ) -> tuple[int, dict[str, Any]]:
        """Record a non-money event in the history and ACK it."""
        self._append_history(session, seq, event)
        return 200, self._ack()

    # -- money events ------------------------------------------------------

    def _apply_money_event(
        self, session: SessionState, event: dict[str, Any], seq: int
    ) -> tuple[int, dict[str, Any]]:
        """Run the 7-step money-event pipeline (spec.md §4)."""
        amount = event["amount"]
        event_type = event["type"]
        ts = parse_timestamp(event["ts"])

        account = session.ledger.account(event["account_id"])
        if account is None:
            # Defensive: the API layer rejects unknown accounts with
            # 400 UNKNOWN_ACCOUNT before we get here.
            return 400, {"error": "UNKNOWN_ACCOUNT"}

        # ---- Step 1: money-in -------------------------------------------
        if event_type in MONEY_IN_EVENT_TYPES:
            balance_after = session.ledger.credit_money_in(account, amount)
            self._append_history(session, seq, event)
            return 200, self._decision_body(
                decision="APPROVE",
                reason_codes=["NONE"],
                matched_rules=[],
                actions=[],
                balance_after=balance_after,
                explanation=(
                    f"APPROVE: {event_type} credited {amount} to "
                    f"{account.account_id}; balance {balance_after}."
                ),
            )

        # ---- Step 2: freeze check ---------------------------------------
        if session.ledger.is_frozen(account):
            self._append_history(session, seq, event)
            return 200, self._decision_body(
                decision="DECLINE",
                reason_codes=["ACCOUNT_FROZEN"],
                matched_rules=[],
                actions=[],
                balance_after=account.balance,
                explanation=(
                    f"DECLINE: account {account.account_id} is frozen."
                ),
            )

        # ---- Step 3: funds check ----------------------------------------
        if not session.ledger.has_funds(account, amount):
            self._append_history(session, seq, event)
            return 200, self._decision_body(
                decision="DECLINE",
                reason_codes=["INSUFFICIENT_FUNDS"],
                matched_rules=[],
                actions=[],
                balance_after=account.balance,
                explanation=(
                    f"DECLINE: balance {account.balance} is less than "
                    f"amount {amount}."
                ),
            )

        # ---- Step 4: rule engine ----------------------------------------
        result, facts = self._evaluate_rules(session, event, account, ts)
        decision = result.decision
        reason_codes = list(result.reason_codes)
        matched_rules = list(result.matched_rules)

        # ---- Step 5: hold capacity --------------------------------------
        if decision == Decision.HOLD:
            granted, _bucket = session.ledger.reserve_hold_slot(ts)
            if not granted:
                # Capacity exhausted: downgrade to APPROVE. `matched_rules`
                # is deliberately preserved (spec.md §4 step 5).
                decision = Decision.APPROVE
                reason_codes = ["HOLD_CAPACITY_EXCEEDED"]

        # ---- Step 6: freeze action --------------------------------------
        actions: list[dict[str, Any]] = []
        if decision == Decision.DECLINE and result.freeze:
            actions = session.ledger.apply_freeze(account)

        # ---- Step 7: ledger & history commit ----------------------------
        balance_after = session.ledger.commit(
            event=event,
            account=account,
            decision=decision.value,
            amount=amount,
            seq=seq,
            ts=ts,
        )
        self._append_history(session, seq, event)

        return 200, self._decision_body(
            decision=decision.value,
            reason_codes=reason_codes,
            matched_rules=matched_rules,
            actions=actions,
            balance_after=balance_after,
            facts=facts,
            explanation=format_explanation(
                decision.value, matched_rules, reason_codes, facts
            ),
        )

    def _evaluate_rules(
        self,
        session: SessionState,
        event: dict[str, Any],
        account: AccountState,
        ts: datetime,
    ):
        """Run Person 2's feature extractor and rule engine (step 4).

        Returns:
            ``(RuleEvaluationResult, facts)`` where ``facts`` holds only the
            keywords read by the enabled rules.

        The extractor and the engine are Person 2's public API and are used
        unchanged. ``app/core/session_manager_integration.py`` is a *reference
        snippet* written against its own state classes; this implementation
        uses the same two public functions directly, because this module owns
        ``int``-typed balances and its own session history.
        """
        payload = self._with_datetimes(event)

        customer = payload.get("customer")
        monthly_avg = None
        if isinstance(customer, Mapping):
            candidate = customer.get("avg_monthly_out")
            if isinstance(candidate, int) and not isinstance(candidate, bool):
                monthly_avg = float(candidate)

        context = ExtractionContext(
            event=payload,
            history=tuple(session.history),
            balance=float(account.balance),
            confirmed_fraud_payees=frozenset(session.ledger.confirmed_fraud_payees),
            monthly_avg_amount=monthly_avg,
            now=ts,
        )

        facts = compute_facts(context, session.ruleset)
        result = evaluate_ruleset(
            session.ruleset,
            event=payload,
            facts=facts,
            context=context,
        )
        return result, dict(result.evaluated_facts)

    @staticmethod
    def _with_datetimes(event: Mapping[str, Any]) -> dict[str, Any]:
        """Return a copy of ``event`` with its timestamps parsed.

        The raw payload carries ``ts`` as a string; Person 2's
        ``ExtractionContext`` requires a ``datetime``. Only the fields the
        extractor reads are converted.
        """
        payload = dict(event)

        for key in ("ts", "received_at"):
            value = payload.get(key)
            if isinstance(value, str):
                payload[key] = parse_timestamp(value)

        counterparty = payload.get("counterparty")
        if isinstance(counterparty, Mapping) and "first_seen" in counterparty:
            first_seen = counterparty.get("first_seen")
            if isinstance(first_seen, str):
                updated = dict(counterparty)
                updated["first_seen"] = parse_timestamp(first_seen)
                payload["counterparty"] = updated

        merchant = payload.get("merchant")
        if isinstance(merchant, Mapping) and "first_seen" in merchant:
            first_seen = merchant.get("first_seen")
            if isinstance(first_seen, str):
                updated = dict(merchant)
                updated["first_seen"] = parse_timestamp(first_seen)
                payload["merchant"] = updated

        return payload

    # -- history -----------------------------------------------------------

    def _append_history(
        self, session: SessionState, seq: int, event: Mapping[str, Any]
    ) -> None:
        """Append a committed event to the session history.

        The history holds only valid, non-duplicate, already-processed events
        in ascending ``seq`` order (spec.md §6). Events that short-circuit
        at steps 1-3 **are** recorded: the transaction was attempted, and the
        extractor's window features count attempts.
        """
        payload = self._with_datetimes(event)
        counterparty = payload.get("counterparty")
        counterparty = counterparty if isinstance(counterparty, Mapping) else {}
        customer = payload.get("customer")
        customer = customer if isinstance(customer, Mapping) else {}

        amount = payload.get("amount")
        ts = payload.get("ts")
        if not isinstance(ts, datetime):
            ts = parse_timestamp(event["ts"])

        item = SessionHistoryItem(
            seq=seq,
            type=str(payload.get("type", "")),
            ts=ts,
            amount=(
                amount
                if isinstance(amount, (int, float)) and not isinstance(amount, bool)
                else None
            ),
            account_id=payload.get("account_id"),
            counterparty_account_id=counterparty.get("account_id"),
            rail=payload.get("rail"),
            entry_mode=payload.get("entry_mode"),
            segment=customer.get("segment"),
            device_id=payload.get("device_id"),
            counterparty_first_seen=(
                counterparty.get("first_seen")
                if isinstance(counterparty.get("first_seen"), datetime)
                else None
            ),
            raw=copy.deepcopy(dict(event)),
        )
        session.history.append(item)

    # -- response assembly -------------------------------------------------

    @staticmethod
    def _ack() -> dict[str, Any]:
        """The canonical ACK body for non-money events (spec.md §4)."""
        return {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        }

    @staticmethod
    def _decision_body(
        *,
        decision: str,
        reason_codes: list[str],
        matched_rules: list[str],
        actions: list[dict[str, Any]],
        balance_after: int | None = None,
        facts: Mapping[str, Any] | None = None,
        explanation: str | None = None,
    ) -> dict[str, Any]:
        """Assemble a decision response.

        The key order matches ``DecisionResponse`` and the golden reference
        file. ``balance_after``, ``facts`` and ``explanation`` are omitted
        when they do not apply — a ``facts`` key is only present for events
        that reached step 4 of the pipeline.
        """
        body: dict[str, Any] = {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
        }
        if balance_after is not None:
            body["balance_after"] = balance_after
        if facts is not None:
            body["facts"] = dict(facts)
        if explanation is not None:
            body["explanation"] = explanation
        return body


#: Process-wide session manager. The app is deployed with ``--workers 1`` so
#: that this in-memory state stays consistent across concurrent requests.
session_manager = SessionManager()
