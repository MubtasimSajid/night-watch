"""
Night Watch — Shared Data Contracts.

Single source of truth for every type that crosses a module boundary between
`session_manager.py`, `feature_extractor.py`, `rule_engine.py` and `compiler.py`.

Import direction (acyclic by construction):
    keywords      <-  contracts
    keywords      <-  ast_nodes
    keywords      <-  feature_extractor
    contracts     <-  ast_nodes
    contracts     <-  feature_extractor
    contracts     <-  rule_engine
    contracts     <-  compiler
    ast_nodes     <-  rule_engine
    operators     <-  rule_engine
    feature_extractor  <-  session_manager
    rule_engine        <-  session_manager

`contracts.py` MUST NOT import any Night Watch module except `keywords`, the
leaf keyword catalog. Everything else it depends on is the Python standard
library (and optionally Pydantic for validation helpers), which is what
guarantees zero circular imports. `app/core/check_imports.py` enforces this
layering, and `app/core/test_architecture.py` runs that check under pytest.

Concrete event payloads are plain `dict[str, Any]` (already validated by
`session_manager` against the §2 validation order). They are intentionally NOT
re-modelled here: the wire schema is owned by the API layer, and duplicating it
in a second dataclass would create a translation layer that can drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Mapping, Sequence

from . import keywords as _keywords

__all__ = [
    "Decision",
    "CompiledCondition",
    "CompiledRule",
    "CompiledRuleset",
    "SessionHistoryItem",
    "ExtractionContext",
    "RuleEvaluationResult",
    "MONEY_OUT_EVENT_TYPES",
    "MONEY_IN_EVENT_TYPES",
    "NON_MONEY_EVENT_TYPES",
    "CURRENT_EVENT_SEQ",
    "BUILTIN_FACT_KEYS",
    "FEATURE_KEY_PREFIX",
    "FEATURE_KEYS",
    "WINDOW_FEATURES_INCLUDING_CURRENT",
    "WINDOW_FEATURES_EXCLUDING_CURRENT",
]


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class Decision(str, Enum):
    """Terminal decision produced by the rule engine."""

    APPROVE = "APPROVE"
    HOLD = "HOLD"
    DECLINE = "DECLINE"

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.value


# ---------------------------------------------------------------------------
# Event taxonomy (mirrors spec.md §4)
# ---------------------------------------------------------------------------

#: Sentinel ``seq`` used by the transient projection of the current event.
#: The current event is not yet part of session history, so it has no real
#: sequence number.
CURRENT_EVENT_SEQ = -1

MONEY_OUT_EVENT_TYPES: frozenset[str] = frozenset(
    {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
)
MONEY_IN_EVENT_TYPES: frozenset[str] = frozenset(
    {"SALARY_CREDIT", "REMITTANCE_IN"}
)
NON_MONEY_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "SESSION_START",
        "SESSION_END",
        "RULES_UPDATE",
        "LOGIN",
        "DEVICE_CHANGE",
        "SIM_SWAP",
        "PASSWORD_RESET",
        "BENEFICIARY_ADD",
        "ANALYST_VERDICT",
    }
)


# ---------------------------------------------------------------------------
# Compiled rule AST
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CompiledCondition:
    """One node of the compiled rule AST.

    The AST is a discriminated union encoded on a single dataclass so that
    it can be constructed, hashed and compared cheaply.

    Node kinds:
      * ``{"all": [node, ...]}``  -> ``all_of``
      * ``{"any": [node, ...]}``  -> ``any_of``
      * ``{"not": node}``         -> ``not_of``
      * ``{"fact": s, "op": s, "value": v}`` -> ``leaf``

    A leaf node is identified by ``fact is not None``. Group nodes always carry
    their child list; a group with an empty child list is a compile-time error
    and is rejected by `compiler.py` before a ruleset ever reaches this module.
    """

    all_of: tuple["CompiledCondition", ...] | None = None
    any_of: tuple["CompiledCondition", ...] | None = None
    not_of: "CompiledCondition | None" = None
    fact: str | None = None
    op: str | None = None
    value: Any = None

    # -- construction helpers -------------------------------------------

    @classmethod
    def all(cls, children: Sequence["CompiledCondition"]) -> "CompiledCondition":
        """Build an ``all`` node. Caller must guarantee a non-empty sequence."""
        return cls(all_of=tuple(children))

    @classmethod
    def any(cls, children: Sequence["CompiledCondition"]) -> "CompiledCondition":
        """Build an ``any`` node. Caller must guarantee a non-empty sequence."""
        return cls(any_of=tuple(children))

    @classmethod
    def negate(cls, child: "CompiledCondition") -> "CompiledCondition":
        """Build a ``not`` node."""
        return cls(not_of=child)

    @classmethod
    def leaf(
        cls, fact: str, op: str, value: Any = None
    ) -> "CompiledCondition":
        """Build a leaf comparison node."""
        return cls(fact=fact, op=op, value=value)

    # -- introspection ---------------------------------------------------

    @property
    def is_leaf(self) -> bool:
        """True when this node is a ``fact``/``op``/``value`` comparison."""
        return self.fact is not None

    def collect_facts(self) -> set[str]:
        """Return every fact keyword referenced anywhere in this subtree.

        Used by `compiler.py` to compute a ruleset's `required_facts`. `event.*`
        keywords are included: they must be resolvable during evaluation even
        though they are stripped from the HTTP response `facts` payload.
        """
        if self.is_leaf:
            return {self.fact}  # type: ignore[arg-type]
        found: set[str] = set()
        if self.all_of:
            for child in self.all_of:
                found |= child.collect_facts()
        if self.any_of:
            for child in self.any_of:
                found |= child.collect_facts()
        if self.not_of is not None:
            found |= self.not_of.collect_facts()
        return found


@dataclass(frozen=True, slots=True)
class CompiledRule:
    """A single compiled rule.

    ``id`` is the stable rule identifier (e.g. ``"R-003"``). It is the
    secondary sort key: rules are evaluated by ``(priority ASC, id ASC)`` where
    ``id`` comparison is plain ASCII code-point ordering (Python's default
    ``str`` comparison), NOT a natural/numeric ordering.
    """

    id: str
    priority: int
    decision: Decision
    reason: str
    condition: CompiledCondition
    enabled: bool = True
    stop: bool = False
    freeze: bool = False
    description: str = ""
    # Keywords this rule reads, precomputed at compile time.
    required_facts: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("CompiledRule.id must be a non-empty string")
        if not self.reason:
            raise ValueError(f"CompiledRule {self.id!r} must declare a reason code")
        if not isinstance(self.priority, int) or isinstance(self.priority, bool):
            raise TypeError(f"CompiledRule {self.id!r} priority must be an int")
        if self.decision not in (
            Decision.APPROVE,
            Decision.HOLD,
            Decision.DECLINE,
        ):
            raise ValueError(f"CompiledRule {self.id!r} has invalid decision")

    @property
    def sort_key(self) -> tuple[int, str]:
        """Evaluation order key: priority ascending, then id ascending."""
        return (self.priority, self.id)


@dataclass(frozen=True, slots=True)
class CompiledRuleset:
    """The active, compiled rule set for a session.

    A session always has a ruleset, even before the first `RULES_UPDATE`: the
    compiler produces an empty ruleset whose `default` drives the fallback
    path.
    """

    rules: tuple[CompiledRule, ...] = ()
    default_decision: Decision = Decision.APPROVE
    default_reason: str = "NONE"
    # Union of every fact keyword referenced by ENABLED rules.
    required_facts: frozenset[str] = field(default_factory=frozenset)
    version: int = 0

    def enabled_rules(self) -> tuple[CompiledRule, ...]:
        """Enabled rules in evaluation order ``(priority ASC, id ASC)``."""
        return tuple(
            sorted(
                (rule for rule in self.rules if rule.enabled),
                key=lambda rule: rule.sort_key,
            )
        )

    def required_facts_for_enabled(self) -> frozenset[str]:
        """Fact keywords referenced by enabled rules only.

        This is the single authority for what `feature_extractor` may compute
        and what may appear in the HTTP response `facts` payload.

        The `required_facts` field on the ruleset is treated as a *cache hint*
        only: it is intersected with the enabled set so that a stale or
        over-broad cache can never leak a disabled rule's keyword into the
        response.
        """
        union: set[str] = set()
        for rule in self.rules:
            if not rule.enabled:
                continue
            union |= rule.required_facts or rule.condition.collect_facts()
        if not union:
            return frozenset()
        cached = self.required_facts
        if not cached:
            return frozenset(union)
        # Keep only keywords that an enabled rule actually references.
        return frozenset(union & cached) if (union & cached) else frozenset(union)


# ---------------------------------------------------------------------------
# Session history
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SessionHistoryItem:
    """One already-processed, valid, non-duplicate event.

    History is append-only and immutable: an item is created when an event is
    accepted into the session ledger and is never mutated afterwards. Sliding
    window features read from this list in ``seq`` order.
    """

    seq: int
    type: str
    ts: datetime
    """Event timestamp (Asia/Dhaka / UTC+6), already parsed and normalised."""
    amount: float | None = None
    account_id: str | None = None
    counterparty_account_id: str | None = None
    """``counterparty.account_id`` for transfer-like events; None otherwise."""
    rail: str | None = None
    entry_mode: str | None = None
    segment: str | None = None
    device_id: str | None = None
    counterparty_first_seen: datetime | None = None
    """``counterparty.first_seen`` — may legitimately be None (it is a required
    key whose value may be null)."""
    raw: Mapping[str, Any] = field(default_factory=dict)
    """Frozen shallow copy of the original event payload, used for keyword
    resolution that has no dedicated field above."""

    def __post_init__(self) -> None:
        if self.ts.tzinfo is None:
            raise ValueError("SessionHistoryItem.ts must be timezone-aware")
        # `seq` must be a real sequence number (>= 1) for committed history.
        # The sentinel value -1 is reserved for the transient projection of
        # the CURRENT event, which is not yet committed to session history.
        if self.seq < 1 and self.seq != CURRENT_EVENT_SEQ:
            raise ValueError("SessionHistoryItem.seq must be >= 1")

    @property
    def is_money_out(self) -> bool:
        """True for money-out event types."""
        return self.type in MONEY_OUT_EVENT_TYPES


# ---------------------------------------------------------------------------
# Extraction context
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExtractionContext:
    """Everything `feature_extractor` is allowed to read.

    The context is a frozen value object: it is built once per money event in
    `session_manager` Step 4 and handed to the extractor. Because it is frozen
    and contains only immutable references, the extractor cannot mutate session
    state, which keeps the extractor pure and trivially testable.

    `event` is the CURRENT event. It is *not* yet part of `history`; the
    extractor decides per-feature whether the current event participates in the
    window (see `WINDOW_FEATURES_INCLUDING_CURRENT`).
    """

    event: Mapping[str, Any]
    """The current event payload (already validated)."""
    history: tuple[SessionHistoryItem, ...] = ()
    """Immutable event history: valid, non-duplicate, already-processed events
    in ascending `seq` order. The current event is excluded."""
    balance: float = 0.0
    """Current account balance BEFORE the current event is applied."""
    confirmed_fraud_payees: frozenset[str] = field(default_factory=frozenset)
    """Counterparty account ids confirmed fraudulent by an analyst."""
    monthly_avg_amount: float | None = None
    """Baseline monthly average used by ``txn.amount_pct_of_monthly_avg``.
    ``None`` makes that fact missing rather than zero."""
    monthly_avg_window_days: int = 30
    """Lookback used to compute `monthly_avg_amount` when it is not supplied
    directly by the caller."""
    home_country: str | None = None
    """Home country code used by ``txn.geo_is_home``."""
    home_geo_codes: frozenset[str] = field(default_factory=frozenset)
    """Full set of home geo codes; ``home_country`` is merged into this set."""
    geo_country: str | None = None
    """Geo country code of the current event."""
    now: datetime | None = None
    """Evaluation timestamp. Defaults to the current event's timestamp."""

    def __post_init__(self) -> None:
        if self.balance < 0:
            raise ValueError("ExtractionContext.balance must be non-negative")
        for item in self.history:
            if not isinstance(item, SessionHistoryItem):
                raise TypeError("ExtractionContext.history must contain "
                                "SessionHistoryItem values")
        seqs = [item.seq for item in self.history]
        if seqs != sorted(seqs):
            raise ValueError("ExtractionContext.history must be in ascending seq order")

    @property
    def effective_now(self) -> datetime:
        """The timestamp treated as "now" for window computation."""
        if self.now is not None:
            return self.now
        return self.event_ts

    @property
    def event_ts(self) -> datetime:
        """The current event's timestamp.

        Read from the validated payload key ``ts``. The session manager
        guarantees this key exists and is a parsed, timezone-aware datetime
        before the extractor is invoked.
        """
        raw_ts = self.event.get("ts")
        if not isinstance(raw_ts, datetime):
            raise ValueError("ExtractionContext.event must carry a datetime 'ts'")
        return raw_ts


# ---------------------------------------------------------------------------
# Rule evaluation result
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RuleEvaluationResult:
    """Structured outcome of evaluating a compiled ruleset against one event.

    ``reason_codes`` is ordered and de-duplicated (first occurrence wins).
    When no rule matches, it is ``["NONE"]`` — never an empty list — so the
    HTTP response shape is stable.

    ``freeze`` is True only when the FINAL decision is ``DECLINE`` AND at least
    one matched rule had decision ``DECLINE`` and ``freeze=True``. A matched
    ``DECLINE`` rule that does not set ``freeze`` never freezes the account,
    and a ``HOLD`` rule with ``freeze=True`` never freezes it either.
    """

    decision: Decision
    reason_codes: tuple[str, ...] = ("NONE",)
    matched_rules: tuple[str, ...] = ()
    freeze: bool = False
    evaluated_facts: Mapping[str, Any] = field(default_factory=dict)
    """Facts actually consulted during evaluation, restricted to keywords read
    by enabled rules. ``event.*`` keys are excluded here — they are resolved
    during evaluation but never echoed to the client."""
    response_facts: Mapping[str, Any] = field(default_factory=dict)
    """The `facts` payload of the HTTP response (Problem Statement §8.2).

    Every keyword an enabled rule reads appears here, with ``None`` for a
    missing or inapplicable fact. ``event.*`` keys never appear."""
    explanation: str = ""
    """Human-readable one-line rationale for the decision."""

    def __post_init__(self) -> None:
        if not self.reason_codes:
            raise ValueError("RuleEvaluationResult.reason_codes must not be empty")
        if self.decision not in (
            Decision.APPROVE,
            Decision.HOLD,
            Decision.DECLINE,
        ):
            raise ValueError("RuleEvaluationResult.decision is invalid")

    def to_response_payload(self) -> dict[str, Any]:
        """Serialise to the JSON shape returned under ``facts`` + decision."""
        return {
            "decision": self.decision.value,
            "reason_codes": list(self.reason_codes),
            "matched_rules": list(self.matched_rules),
            "facts": dict(self.response_facts or self.evaluated_facts),
            "explanation": self.explanation,
        }


# ---------------------------------------------------------------------------
# Keyword tables
# ---------------------------------------------------------------------------

#: Built-in fact keywords (non-``f.*``) that the extractor may produce.
#: The response `facts` payload may only contain keywords from this table or
#: from the ``f.*`` namespace.
#:
#: This is the Rule Language §2 "Built-in facts" table, transcribed in
#: `keywords.py`. It is re-exported here (rather than redefined) so that
#: `keywords` remains the single source of truth and the two tables cannot
#: drift apart.
BUILTIN_FACT_KEYS: frozenset[str] = frozenset(_keywords.BUILTIN_FACTS)

#: Prefix identifying sliding-window features.
FEATURE_KEY_PREFIX = "f."

#: Every feature keyword of Rule Language §2, including the concrete
#: expansions of the parameterized ``{N}`` windows.
FEATURE_KEYS: frozenset[str] = frozenset(
    set(_keywords.FEATURES)
    | {
        expanded
        for template, windows in _keywords.PARAMETERIZED_FEATURES.items()
        for window in windows
        for expanded in (template.replace("{N}", str(window)),)
    }
)

#: Features whose window INCLUDES the current event (inclusive current-event
#: semantics). Mirrors spec.md §6 "Include vs. Exclude Current Event".
#:
#: Rule Language §2 says of each of these: "The current event also counts if
#: it qualifies."
WINDOW_FEATURES_INCLUDING_CURRENT: frozenset[str] = frozenset(
    {
        "f.agents_90m",
        "f.card_max_120m",
        "f.cp_senders_30m",
        "f.out_sum_30m_inc",
        "f.senders_15m",
        "f.senders_to_cp_60m",
    }
)

#: Every other ``f.*`` feature EXCLUDES the current event.
WINDOW_FEATURES_EXCLUDING_CURRENT: frozenset[str] = (
    FEATURE_KEYS - WINDOW_FEATURES_INCLUDING_CURRENT
)
