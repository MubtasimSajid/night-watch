"""
Night Watch — Session Manager integration reference.

This module documents the exact call sites for Steps 4-6 of the 7-step
decision pipeline, and the two compilation call sites (`SESSION_START` and
`RULES_UPDATE`). It is a REFERENCE SNIPPET for the team to lift into
`session_manager.py`; the state types it references (`SessionState`,
`AccountState`) are owned by the session manager and are shown here only as
protocol stubs so this file remains importable and testable in isolation.

Pipeline placement (spec.md §4):
    Step 1  money-in check
    Step 2  freeze check
    Step 3  funds check
    Step 4  RULE ENGINE      <-- this module
    Step 5  hold capacity check
    Step 6  freeze action
    Step 7  ledger & history commit

Compilation placement (Rule Language §1.8):
    SESSION_START   compile config.rules; on failure the night exists with
                    its config and accounts but NO rules, so every later
                    event gets the ruleset's default.
    RULES_UPDATE    compile the replacement ruleset; on failure the
                    PREVIOUS ruleset stays in force.

A 422 is unlike a 400: it DOES consume the event's seq turn, and a
duplicate of that seq gets the same 422 (spec.md §2, Rule Language §1.8).
The session manager owns the completed-seq ledger that makes that work;
this module owns the ruleset side of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping

from .compiler import (
    CompilationOutcome,
    compile_rules_update,
    compile_session_start,
)
from .contracts import (
    CompiledRuleset,
    Decision,
    ExtractionContext,
    RuleEvaluationResult,
    SessionHistoryItem,
)
from .feature_extractor import compute_facts
from .rule_engine import build_response_facts, evaluate_ruleset

__all__ = [
    "AccountState",
    "SessionState",
    "run_steps_4_to_6",
    "apply_session_start_ruleset",
    "apply_rules_update_ruleset",
    "COMPILATION_FAILED_STATUS",
    "COMPILATION_FAILED_BODY",
]

#: The HTTP status of a failed compilation (Problem Statement §8.4).
COMPILATION_FAILED_STATUS = 422

#: The HTTP body of a failed compilation (Problem Statement §8.4).
COMPILATION_FAILED_BODY: dict[str, str] = {"error": "COMPILATION_FAILED"}


@dataclass
class AccountState:
    """Account ledger state owned by the session manager."""

    account_id: str
    balance: float = 0.0
    frozen: bool = False


@dataclass
class SessionState:
    """Session-scoped state owned by the session manager.

    `history` holds ONLY valid, non-duplicate, already-processed events in
    ascending `seq` order. The current event is NOT in this list when the
    pipeline runs.
    """

    session_id: str
    accounts: dict[str, AccountState] = field(default_factory=dict)
    history: list[SessionHistoryItem] = field(default_factory=list)
    ruleset: CompiledRuleset = field(default_factory=CompiledRuleset)
    confirmed_fraud_payees: set[str] = field(default_factory=set)
    holds_used_in_hour: dict[int, int] = field(default_factory=dict)
    hold_capacity_per_hour: int = 3

    def dhaka_hour(self, ts: datetime) -> int:
        """Dhaka local hour (UTC+6) used as the hold-capacity bucket key.

        Uses ``astimezone`` rather than adding a fixed offset: the event
        timestamp may already be expressed in Dhaka time, in which case adding
        6 hours would shift the bucket into the wrong hour.
        """
        from datetime import timedelta, timezone

        dhaka = timezone(timedelta(hours=6))
        return ts.astimezone(dhaka).hour


def run_steps_4_to_6(
    *,
    event: Mapping[str, Any],
    session: SessionState,
    account: AccountState,
    event_ts: datetime,
) -> tuple[RuleEvaluationResult, list[dict[str, Any]], dict[str, Any]]:
    """Run Steps 4, 5 and 6 of the money-event pipeline.

    Args:
        event: The validated current event payload.
        session: The session state (history, ruleset, fraud payees, holds).
        account: The originating account state.
        event_ts: The parsed event timestamp.

    Returns:
        A tuple of (evaluation result, actions list, response facts payload).
        The caller (Step 7) then commits the ledger and history.
    """
    # ---- Step 4: RULE ENGINE ------------------------------------------
    # 4a. Build the immutable extraction context. The context carries the
    #     current event, the immutable history, the CURRENT balance (before
    #     this event is applied), the analyst-confirmed fraud payees, and the
    #     active compiled ruleset.
    context = ExtractionContext(
        event=event,
        history=tuple(session.history),
        balance=account.balance,
        confirmed_fraud_payees=frozenset(session.confirmed_fraud_payees),
        now=event_ts,
    )

    # 4b. Extract only the facts referenced by ENABLED rules. The extractor
    #     reads `required_facts` from the ruleset itself.
    facts = compute_facts(context, session.ruleset)

    # 4c. Evaluate the compiled AST. `event.*` keywords are resolved by the
    #     engine from the raw payload and are never echoed into `facts`.
    result = evaluate_ruleset(
        session.ruleset,
        event=event,
        facts=facts,
        context=context,
    )
    decision = result.decision

    # ---- Step 5: HOLD CAPACITY CHECK -----------------------------------
    if decision == Decision.HOLD:
        bucket = session.dhaka_hour(event_ts)
        used = session.holds_used_in_hour.get(bucket, 0)
        if used >= session.hold_capacity_per_hour:
            # Capacity exhausted -> downgrade to APPROVE. `matched_rules` is
            # deliberately preserved; only the decision and reason change.
            decision = Decision.APPROVE
            reason_codes = ("HOLD_CAPACITY_EXCEEDED",)
            result = RuleEvaluationResult(
                decision=decision,
                reason_codes=reason_codes,
                matched_rules=result.matched_rules,
                freeze=False,
                evaluated_facts=result.evaluated_facts,
                response_facts=result.response_facts,
                explanation=(
                    f"Decision APPROVE: hold capacity for hour {bucket} exhausted "
                    f"({used}/{session.hold_capacity_per_hour}); "
                    f"{result.explanation}"
                ),
            )
        else:
            session.holds_used_in_hour[bucket] = used + 1

    # ---- Step 6: FREEZE ACTION -----------------------------------------
    # The account is frozen only when the FINAL decision is DECLINE and at
    # least one matched DECLINE rule carried `freeze: true`.
    actions: list[dict[str, Any]] = []
    if decision == Decision.DECLINE and result.freeze:
        account.frozen = True
        actions.append({"type": "FREEZE", "account_id": account.account_id})

    # Response `facts` = every keyword read by an enabled rule, with null
    # for the missing ones (Problem Statement §8.2). `event.*` keys are
    # excluded by construction.
    response_facts = build_response_facts(session.ruleset, facts)

    return result, actions, response_facts


# ---------------------------------------------------------------------------
# Compilation call sites (Rule Language §1.8)
# ---------------------------------------------------------------------------


def apply_session_start_ruleset(
    session: "SessionState",
    raw_ruleset: Mapping[str, Any] | None,
) -> tuple[int, dict[str, Any], CompiledRuleset]:
    """Compile the ruleset a `SESSION_START` carries and install it.

    Rule Language §1.8: "After a failed SESSION_START the night exists
    with its config and accounts but no rules: every event that reaches
    the rule engine gets the ruleset's default."

    So on failure the session is still created — with its config and its
    accounts — but it has NO compiled rules. The empty ruleset's default
    then decides every event of the night.

    Args:
        session: The session being created. Its accounts and config are
            already set; this function only decides the ruleset.
        raw_ruleset: The `config.rules` of the `SESSION_START`.

    Returns:
        A tuple of (http status, response body, the active ruleset).
        On success the status is 200 and the body is the plain ACK. On
        failure the status is 422 and the body is
        `{"error": "COMPILATION_FAILED"}`.
    """
    outcome = compile_session_start(raw_ruleset)
    if outcome.ok:
        session.ruleset = outcome.ruleset  # type: ignore[assignment]
        return 200, _ack_body(), session.ruleset

    # The night exists, but with no rules. An empty ruleset answers every
    # event with its default.
    session.ruleset = CompiledRuleset()
    return COMPILATION_FAILED_STATUS, dict(COMPILATION_FAILED_BODY), session.ruleset


def apply_rules_update_ruleset(
    session: "SessionState",
    raw_ruleset: Mapping[str, Any] | None,
) -> tuple[int, dict[str, Any], CompiledRuleset]:
    """Compile the ruleset a `RULES_UPDATE` carries and install it.

    Rule Language §1.8: "After a failed RULES_UPDATE the previous ruleset
    stays in force."

    On success the new ruleset replaces the old one wholesale — a
    `RULES_UPDATE` is a COMPLETE new ruleset, not a patch (Rule Language
    §1.8's Night 0 example).

    Args:
        session: The session whose ruleset is being replaced.
        raw_ruleset: The `rules` of the `RULES_UPDATE`.

    Returns:
        A tuple of (http status, response body, the active ruleset).
        On failure the status is 422 and the session keeps the ruleset it
        already had.
    """
    outcome = compile_rules_update(raw_ruleset)
    if outcome.ok:
        session.ruleset = outcome.ruleset  # type: ignore[assignment]
        return 200, _ack_body(), session.ruleset

    # The previous ruleset stays in force.
    return COMPILATION_FAILED_STATUS, dict(COMPILATION_FAILED_BODY), session.ruleset


def _ack_body() -> dict[str, Any]:
    """The plain ACK of a non-money event (Problem Statement §8.2)."""
    return {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }
