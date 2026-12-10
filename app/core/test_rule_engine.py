"""Tests for the Phase 2 rule engine semantics.

Covers the parts of *Night Watch Rule Language* §1.2-§1.6 and Problem
Statement §8.2 that the evaluation must get exactly right:

  * skipping a disabled rule;
  * ordering by `priority` ascending, then by `id` in code-point order;
  * `stop` halting the evaluation;
  * the `default` fallback;
  * how several matching rules combine;
  * the `facts` payload of the response.

Run: python -m pytest app/core/test_rule_engine.py -q
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.compiler import RuleCompiler  # noqa: E402
from app.core.contracts import (  # noqa: E402
    CompiledCondition,
    CompiledRule,
    CompiledRuleset,
    Decision,
    ExtractionContext,
    SessionHistoryItem,
)
from app.core.rule_engine import (  # noqa: E402
    build_response_facts,
    evaluate_ruleset,
    required_facts_for_response,
)

ROOT = Path(__file__).resolve().parents[2]
NIGHT_0 = ROOT / "Night_Watch_Night_0.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_rule(
    rule_id: str,
    *,
    priority: int = 0,
    decision: Decision = Decision.APPROVE,
    reason: str = "NONE",
    freeze: bool = False,
    stop: bool = False,
    enabled: bool = True,
    fact: str = "txn.hour",
    op: str = "eq",
    value=1,
) -> CompiledRule:
    """Build a one-leaf rule for the ordering tests."""
    return CompiledRule(
        id=rule_id,
        priority=priority,
        decision=decision,
        reason=reason,
        condition=CompiledCondition.leaf(fact, op, value),
        enabled=enabled,
        stop=stop,
        freeze=freeze,
        required_facts=frozenset({fact}),
    )


def make_ruleset(*rules: CompiledRule, **kwargs) -> CompiledRuleset:
    """Build a ruleset from rules."""
    default_decision = kwargs.pop("default_decision", Decision.APPROVE)
    default_reason = kwargs.pop("default_reason", "NONE")
    return CompiledRuleset(
        rules=tuple(rules),
        default_decision=default_decision,
        default_reason=default_reason,
        required_facts=frozenset(
            fact for rule in rules if rule.enabled for fact in rule.required_facts
        ),
        **kwargs,
    )


def make_context(event: dict | None = None) -> ExtractionContext:
    """Build an extraction context for a simple event."""
    payload = event if event is not None else {"type": "TRANSFER", "ts": "2026-12-10T23:20:00+06:00"}
    payload = dict(payload)
    payload.setdefault(
        "ts", datetime.fromisoformat("2026-12-10T23:20:00+06:00")
    )
    if isinstance(payload["ts"], str):
        payload["ts"] = datetime.fromisoformat(payload["ts"])
    return ExtractionContext(event=payload, balance=100_000.0)


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def test_rules_are_ordered_by_priority_ascending() -> None:
    """Lower priority number is evaluated first."""
    ruleset = make_ruleset(
        make_rule("R-LATE", priority=20),
        make_rule("R-EARLY", priority=10),
        make_rule("R-MID", priority=15),
    )
    assert [rule.id for rule in ruleset.enabled_rules()] == [
        "R-EARLY",
        "R-MID",
        "R-LATE",
    ]


def test_priority_ties_are_broken_by_id_in_code_point_order() -> None:
    """§1.2: ties are broken by id in ascending code-point order."""
    ruleset = make_ruleset(
        make_rule("R-100", priority=10),
        make_rule("R-2", priority=10),
        make_rule("R-10", priority=10),
    )
    assert [rule.id for rule in ruleset.enabled_rules()] == ["R-10", "R-100", "R-2"]


def test_the_id_tie_break_is_not_natural_numeric_order() -> None:
    """Plain ASCII code-point ordering, not R-2 before R-10."""
    ruleset = make_ruleset(make_rule("R-2", priority=1), make_rule("R-10", priority=1))
    assert [rule.id for rule in ruleset.enabled_rules()] == ["R-10", "R-2"]


def test_a_disabled_rule_is_skipped_entirely() -> None:
    """§1.2: `enabled: false` skips the rule completely."""
    ruleset = make_ruleset(
        make_rule("R-OFF", priority=1, enabled=False),
        make_rule("R-ON", priority=2),
    )
    assert [rule.id for rule in ruleset.enabled_rules()] == ["R-ON"]


def test_a_disabled_rule_is_never_evaluated_or_matched() -> None:
    """A disabled rule that would match does not appear in the result."""
    ruleset = make_ruleset(
        make_rule(
            "R-OFF",
            priority=1,
            enabled=False,
            decision=Decision.DECLINE,
            reason="MULE_ACTIVITY",
        ),
        # R-ON deliberately does not match, so the only possible match is
        # the disabled rule.
        make_rule("R-ON", priority=2, value=99),
    )
    facts = {"txn.hour": 1}
    result = evaluate_ruleset(ruleset, event={}, facts=facts)
    assert result.matched_rules == ()
    assert result.decision is Decision.APPROVE
    assert result.reason_codes == ("NONE",)


def test_a_disabled_rules_keyword_is_not_in_the_response_facts() -> None:
    """§8.2: do not echo disabled rules' facts."""
    ruleset = make_ruleset(
        make_rule("R-OFF", priority=1, enabled=False, fact="f.out_count_10m"),
        make_rule("R-ON", priority=2, fact="txn.hour"),
    )
    payload = build_response_facts(ruleset, {"txn.hour": 5, "f.out_count_10m": 3})
    assert "f.out_count_10m" not in payload
    assert payload["txn.hour"] == 5


# ---------------------------------------------------------------------------
# stop
# ---------------------------------------------------------------------------


def test_a_stop_rule_halts_the_evaluation() -> None:
    """§1.2: no later rule is evaluated."""
    ruleset = make_ruleset(
        make_rule("R-1", priority=1, decision=Decision.DECLINE, reason="MULE_ACTIVITY", stop=True),
        make_rule("R-2", priority=2, decision=Decision.HOLD, reason="CARD_TESTING"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.matched_rules == ("R-1",)
    assert result.decision is Decision.DECLINE


def test_a_rule_without_stop_lets_the_evaluation_continue() -> None:
    """A non-stop rule does not halt the evaluation."""
    ruleset = make_ruleset(
        make_rule("R-1", priority=1, decision=Decision.HOLD, reason="CARD_TESTING"),
        make_rule("R-2", priority=2, decision=Decision.DECLINE, reason="MULE_ACTIVITY"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.matched_rules == ("R-1", "R-2")


def test_a_stop_rule_that_does_not_match_has_no_effect() -> None:
    """§1.2: a stop rule that does not match has no effect."""
    ruleset = make_ruleset(
        make_rule(
            "R-STOP",
            priority=1,
            stop=True,
            decision=Decision.DECLINE,
            reason="MULE_ACTIVITY",
            fact="txn.hour",
            op="eq",
            value=999,
        ),
        make_rule("R-NEXT", priority=2, decision=Decision.HOLD, reason="CARD_TESTING"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.matched_rules == ("R-NEXT",)
    assert result.decision is Decision.HOLD


def test_a_stop_rules_decision_is_final() -> None:
    """A stop rule's decision wins over a later, more severe one."""
    ruleset = make_ruleset(
        make_rule("R-STOP", priority=1, stop=True, decision=Decision.HOLD, reason="CARD_TESTING"),
        make_rule("R-NEXT", priority=2, decision=Decision.DECLINE, reason="MULE_ACTIVITY"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.decision is Decision.HOLD
    assert result.matched_rules == ("R-STOP",)


# ---------------------------------------------------------------------------
# The default fallback
# ---------------------------------------------------------------------------


def test_no_matching_rule_uses_the_default_decision_and_reason() -> None:
    """§1.2: the default is used when no rule matches."""
    ruleset = make_ruleset(
        make_rule("R-NO", fact="txn.hour", op="eq", value=999),
        default_decision=Decision.HOLD,
        default_reason="DORMANT_REACTIVATION",
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.decision is Decision.HOLD
    assert result.reason_codes == ("DORMANT_REACTIVATION",)
    assert result.matched_rules == ()


def test_an_empty_ruleset_uses_the_default() -> None:
    """A ruleset with no rules still decides."""
    ruleset = make_ruleset(default_decision=Decision.DECLINE, default_reason="NONE")
    result = evaluate_ruleset(ruleset, event={}, facts={})
    assert result.decision is Decision.DECLINE
    assert result.reason_codes == ("NONE",)
    assert result.matched_rules == ()


def test_the_default_reason_is_never_empty() -> None:
    """The reason list is stable: it is never an empty list."""
    ruleset = make_ruleset(default_decision=Decision.APPROVE, default_reason="NONE")
    result = evaluate_ruleset(ruleset, event={}, facts={})
    assert result.reason_codes == ("NONE",)


# ---------------------------------------------------------------------------
# How several matching rules combine
# ---------------------------------------------------------------------------


def test_every_matched_rule_is_listed_in_evaluation_order() -> None:
    """§8.2: rule ids in evaluation order."""
    ruleset = make_ruleset(
        make_rule("R-A", priority=1, reason="CARD_TESTING"),
        make_rule("R-B", priority=2, reason="MULE_ACTIVITY"),
        make_rule("R-C", priority=3, reason="ACCOUNT_TAKEOVER"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.matched_rules == ("R-A", "R-B", "R-C")


def test_the_reason_codes_are_ordered_and_deduplicated() -> None:
    """The first occurrence of a code wins."""
    ruleset = make_ruleset(
        make_rule("R-A", priority=1, reason="CARD_TESTING"),
        make_rule("R-B", priority=2, reason="CARD_TESTING"),
        make_rule("R-C", priority=3, reason="MULE_ACTIVITY"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.reason_codes == ("CARD_TESTING", "MULE_ACTIVITY")


def test_the_most_severe_decision_wins_when_no_rule_stops() -> None:
    """Without a stop rule, DECLINE beats HOLD beats APPROVE."""
    ruleset = make_ruleset(
        make_rule("R-HOLD", priority=1, decision=Decision.HOLD, reason="CARD_TESTING"),
        make_rule("R-APPROVE", priority=2, decision=Decision.APPROVE, reason="NONE"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.decision is Decision.HOLD

    ruleset = make_ruleset(
        make_rule("R-APPROVE", priority=1, decision=Decision.APPROVE, reason="NONE"),
        make_rule("R-DECLINE", priority=2, decision=Decision.DECLINE, reason="MULE_ACTIVITY"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.decision is Decision.DECLINE


def test_a_single_decline_among_matched_rules_decides_the_event() -> None:
    """The bank acts on the most severe matched decision."""
    ruleset = make_ruleset(
        make_rule("R-APPROVE", priority=1, decision=Decision.APPROVE, reason="NONE"),
        make_rule("R-DECLINE", priority=2, decision=Decision.DECLINE, reason="MULE_ACTIVITY"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.decision is Decision.DECLINE
    assert result.matched_rules == ("R-APPROVE", "R-DECLINE")


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------


def test_a_decline_rule_that_freezes_freezes_the_account() -> None:
    """A matched DECLINE rule with freeze: true freezes."""
    ruleset = make_ruleset(
        make_rule(
            "R-DECLINE",
            decision=Decision.DECLINE,
            reason="MULE_ACTIVITY",
            freeze=True,
        )
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.freeze is True


def test_a_decline_rule_without_freeze_does_not_freeze() -> None:
    """Not saying "freeze the account" means false."""
    ruleset = make_ruleset(
        make_rule("R-DECLINE", decision=Decision.DECLINE, reason="MULE_ACTIVITY")
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.freeze is False


def test_a_hold_rule_with_freeze_does_not_freeze() -> None:
    """Only a DECLINE decision freezes."""
    ruleset = make_ruleset(
        make_rule(
            "R-HOLD",
            decision=Decision.HOLD,
            reason="CARD_TESTING",
            freeze=True,
        )
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    assert result.decision is Decision.HOLD
    assert result.freeze is False


def test_the_final_decision_must_be_decline_for_the_account_to_freeze() -> None:
    """A HOLD that outranks a declining rule does not freeze."""
    ruleset = make_ruleset(
        make_rule("R-DECLINE", priority=1, decision=Decision.DECLINE, reason="MULE_ACTIVITY", freeze=True),
        make_rule("R-HOLD", priority=2, decision=Decision.HOLD, reason="CARD_TESTING"),
    )
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 1})
    # DECLINE is more severe than HOLD, so the decision is DECLINE and the
    # account freezes.
    assert result.decision is Decision.DECLINE
    assert result.freeze is True


# ---------------------------------------------------------------------------
# The facts payload (Problem Statement §8.2)
# ---------------------------------------------------------------------------


def test_the_facts_payload_carries_every_enabled_rules_keyword() -> None:
    """§8.2: every keyword an enabled rule reads is present."""
    ruleset = make_ruleset(
        make_rule("R-A", priority=1, fact="txn.hour"),
        make_rule("R-B", priority=2, fact="f.out_count_10m"),
    )
    payload = build_response_facts(ruleset, {"txn.hour": 5, "f.out_count_10m": 0})
    assert payload == {"txn.hour": 5, "f.out_count_10m": 0}


def test_a_missing_fact_is_present_as_null() -> None:
    """§8.2: "with null for a missing value"."""
    ruleset = make_ruleset(make_rule("R-A", fact="f.card_max_30m"))
    payload = build_response_facts(ruleset, {})
    assert payload == {"f.card_max_30m": None}


def test_a_fact_that_is_genuinely_zero_is_present_as_zero() -> None:
    """A zero is a value, not a missing fact."""
    ruleset = make_ruleset(make_rule("R-A", fact="f.out_count_10m"))
    payload = build_response_facts(ruleset, {"f.out_count_10m": 0})
    assert payload == {"f.out_count_10m": 0}


def test_a_fact_that_is_false_is_present_as_false() -> None:
    """A false boolean is a value, not a missing fact."""
    ruleset = make_ruleset(make_rule("R-A", fact="counterparty.is_new"))
    payload = build_response_facts(ruleset, {"counterparty.is_new": False})
    assert payload == {"counterparty.is_new": False}


def test_event_fields_are_never_echoed() -> None:
    """§8.2: do not echo event.* fields."""
    ruleset = make_ruleset(make_rule("R-A", fact="event.amount"))
    assert required_facts_for_response(ruleset) == frozenset()
    assert build_response_facts(ruleset, {"event.amount": 500}) == {}


def test_a_keyword_no_rule_reads_is_absent() -> None:
    """§8.2: features no rule reads are not carried."""
    ruleset = make_ruleset(make_rule("R-A", fact="txn.hour"))
    payload = build_response_facts(ruleset, {"txn.hour": 5, "f.card_max_30m": 99})
    assert "f.card_max_30m" not in payload


def test_the_evaluation_result_carries_the_response_facts() -> None:
    """The result's response facts are the §8.2 payload."""
    ruleset = make_ruleset(make_rule("R-A", fact="txn.hour"), make_rule("R-B", fact="f.mins_since_out"))
    result = evaluate_ruleset(
        ruleset, event={}, facts={"txn.hour": 5, "f.mins_since_out": None}
    )
    assert result.response_facts == {"txn.hour": 5, "f.mins_since_out": None}


def test_the_response_payload_serialises_the_facts() -> None:
    """`to_response_payload` uses the §8.2 facts."""
    ruleset = make_ruleset(make_rule("R-A", fact="txn.hour"))
    result = evaluate_ruleset(ruleset, event={}, facts={"txn.hour": 5})
    payload = result.to_response_payload()
    assert payload["facts"] == {"txn.hour": 5}
    assert payload["decision"] == "APPROVE"


# ---------------------------------------------------------------------------
# The published Night 0 night, end to end
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def night_0() -> dict:
    return json.loads(NIGHT_0.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def night_0_deliveries(night_0: dict) -> dict[int, dict]:
    return {item["event"]["seq"]: item["event"] for item in night_0["deliveries"]}


@pytest.fixture(scope="module")
def compiled_r2(night_0_deliveries: dict[int, dict]) -> CompiledRuleset:
    """The compiled R-2 ruleset of the RULES_UPDATE at seq 5."""
    return RuleCompiler().compile_ruleset_sync(night_0_deliveries[5]["rules"])


def build_night_0_context(
    deliveries: dict[int, dict], upto_seq: int
) -> ExtractionContext:
    """Build the extraction context for a Night 0 event.

    The history holds every event already processed before `upto_seq`,
    in seq order — exactly what §1.6 defines as "earlier".
    """
    event = deliveries[upto_seq]
    history = []
    for seq in sorted(deliveries):
        if seq >= upto_seq:
            continue
        item = deliveries[seq]
        amount = item.get("amount")
        counterparty = item.get("counterparty") or {}
        history.append(
            SessionHistoryItem(
                seq=seq,
                type=item["type"],
                ts=datetime.fromisoformat(item["ts"]),
                amount=float(amount) if isinstance(amount, (int, float)) else None,
                account_id=item.get("account_id"),
                counterparty_account_id=counterparty.get("account_id"),
                device_id=item.get("device_id"),
                raw=item,
            )
        )
    payload = dict(event)
    payload["ts"] = datetime.fromisoformat(payload["ts"])
    return ExtractionContext(
        event=payload,
        history=tuple(history),
        balance=80_000.0,
        now=payload["ts"],
    )


def test_the_night_0_transfer_holds_with_account_takeover(
    night_0_deliveries: dict[int, dict], compiled_r2: CompiledRuleset
) -> None:
    """The seq 6 TRANSFER is the published answer."""
    context = build_night_0_context(night_0_deliveries, 6)
    from app.core.feature_extractor import compute_facts

    facts = compute_facts(context, compiled_r2)
    result = evaluate_ruleset(
        compiled_r2, event=context.event, facts=facts, context=context
    )
    assert result.decision is Decision.HOLD
    assert result.reason_codes == ("ACCOUNT_TAKEOVER",)
    assert result.matched_rules == ("R-ATO-03",)


def test_the_night_0_transfer_reports_the_published_facts(
    night_0_deliveries: dict[int, dict], compiled_r2: CompiledRuleset
) -> None:
    """The exact facts of the published answer."""
    context = build_night_0_context(night_0_deliveries, 6)
    from app.core.feature_extractor import compute_facts

    facts = compute_facts(context, compiled_r2)
    payload = build_response_facts(compiled_r2, facts)
    assert payload == {
        "f.mins_since_sim_swap": 15,
        "counterparty.is_new": True,
        "f.out_count_10m": 0,
        "f.failed_logins_45m": 2,
    }


def test_the_night_0_transfer_does_not_freeze(
    night_0_deliveries: dict[int, dict], compiled_r2: CompiledRuleset
) -> None:
    """R-ATO-03 holds for the analysts; it does not freeze."""
    context = build_night_0_context(night_0_deliveries, 6)
    from app.core.feature_extractor import compute_facts

    facts = compute_facts(context, compiled_r2)
    result = evaluate_ruleset(
        compiled_r2, event=context.event, facts=facts, context=context
    )
    assert result.freeze is False


def test_the_night_0_transfer_does_not_match_r_ato_02(
    night_0_deliveries: dict[int, dict], compiled_r2: CompiledRuleset
) -> None:
    """15000 Taka with no recent outgoing payment: R-ATO-02 does not match."""
    context = build_night_0_context(night_0_deliveries, 6)
    from app.core.feature_extractor import compute_facts

    facts = compute_facts(context, compiled_r2)
    result = evaluate_ruleset(
        compiled_r2, event=context.event, facts=facts, context=context
    )
    assert "R-ATO-02" not in result.matched_rules


def test_r_ato_02_would_match_a_large_transfer(
    night_0_deliveries: dict[int, dict], compiled_r2: CompiledRuleset
) -> None:
    """The same night, but the transfer is 60000 Taka: it declines."""
    context = build_night_0_context(night_0_deliveries, 6)
    event = dict(context.event)
    event["amount"] = 60_000
    context = ExtractionContext(
        event=event,
        history=context.history,
        balance=context.balance,
        now=context.now,
    )
    from app.core.feature_extractor import compute_facts

    facts = compute_facts(context, compiled_r2)
    result = evaluate_ruleset(
        compiled_r2, event=context.event, facts=facts, context=context
    )
    assert result.decision is Decision.DECLINE
    assert result.matched_rules == ("R-ATO-02",)
    assert result.freeze is True


def test_r_ato_02_stops_before_r_ato_03(
    night_0_deliveries: dict[int, dict], compiled_r2: CompiledRuleset
) -> None:
    """R-ATO-02 stops, so R-ATO-03 is never evaluated."""
    context = build_night_0_context(night_0_deliveries, 6)
    event = dict(context.event)
    event["amount"] = 60_000
    context = ExtractionContext(
        event=event,
        history=context.history,
        balance=context.balance,
        now=context.now,
    )
    from app.core.feature_extractor import compute_facts

    facts = compute_facts(context, compiled_r2)
    result = evaluate_ruleset(
        compiled_r2, event=context.event, facts=facts, context=context
    )
    # R-ATO-03 would also match (2 failed logins, recent SIM swap), but
    # R-ATO-02 stopped the evaluation first.
    assert result.matched_rules == ("R-ATO-02",)
    assert "R-ATO-03" not in result.matched_rules


def test_the_r1_ruleset_alone_holds_nothing(
    night_0_deliveries: dict[int, dict]
) -> None:
    """The R-1 ruleset has only R-ATO-02, which does not match."""
    r1 = RuleCompiler().compile_ruleset_sync(night_0_deliveries[1]["config"]["rules"])
    context = build_night_0_context(night_0_deliveries, 6)
    from app.core.feature_extractor import compute_facts

    facts = compute_facts(context, r1)
    result = evaluate_ruleset(r1, event=context.event, facts=facts, context=context)
    assert result.matched_rules == ()
    assert result.decision is Decision.APPROVE
    assert result.reason_codes == ("NONE",)
