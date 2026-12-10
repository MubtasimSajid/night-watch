"""
Behavioural verification for the Night Watch core contracts.

Run: python -m pytest app/core/test_contracts.py -q
      (or: python app/core/test_contracts.py)
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.contracts import (  # noqa: E402
    CompiledCondition,
    CompiledRule,
    CompiledRuleset,
    Decision,
    ExtractionContext,
    RuleEvaluationResult,
    SessionHistoryItem,
)
from app.core.feature_extractor import (  # noqa: E402
    collect_required_facts,
    compute_facts,
    resolve_event_fact,
)
from app.core.rule_engine import apply_operator, evaluate_ruleset  # noqa: E402

DHAKA = timezone(timedelta(hours=6))
NOW = datetime(2027, 3, 14, 21, 30, 0, tzinfo=DHAKA)


def _rule(rule_id, priority, decision, reason, condition, **kw):
    return CompiledRule(
        id=rule_id,
        priority=priority,
        decision=decision,
        reason=reason,
        condition=condition,
        **kw,
    )


def _ruleset(rules, default_decision=Decision.APPROVE, default_reason="NONE"):
    return CompiledRuleset(
        rules=tuple(rules),
        default_decision=default_decision,
        default_reason=default_reason,
        required_facts=frozenset().union(*(r.condition.collect_facts() for r in rules))
        if rules
        else frozenset(),
    )


def _history_item(seq, ts, amount=100.0, cp="CP1", etype="TRANSFER", device="D1"):
    return SessionHistoryItem(
        seq=seq,
        type=etype,
        ts=ts,
        amount=amount,
        account_id="ACC1",
        counterparty_account_id=cp,
        device_id=device,
    )


# ---------------------------------------------------------------------------
# contracts: ordering and required_facts
# ---------------------------------------------------------------------------


def test_enabled_rules_sorted_by_priority_then_id_ascending():
    ruleset = _ruleset([
        _rule("R-010", 10, Decision.HOLD, "H", CompiledCondition.leaf("account.balance", "gt", 0)),
        _rule("R-002", 5, Decision.HOLD, "H", CompiledCondition.leaf("account.balance", "gt", 0)),
        _rule("R-100", 10, Decision.HOLD, "H", CompiledCondition.leaf("account.balance", "gt", 0)),
        _rule("R-020", 20, Decision.HOLD, "H", CompiledCondition.leaf("account.balance", "gt", 0)),
    ])
    assert [r.id for r in ruleset.enabled_rules()] == ["R-002", "R-010", "R-100", "R-020"]


def test_disabled_rule_contributes_no_required_facts():
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("counterparty.confirmed_fraud", "eq", True),
              enabled=False),
        _rule("R-2", 2, Decision.DECLINE, "D",
              CompiledCondition.leaf("account.balance", "lt", 100)),
    ])
    required = collect_required_facts(ruleset)
    assert required == frozenset({"account.balance"})
    assert "counterparty.confirmed_fraud" not in required


def test_nested_condition_collects_all_facts():
    cond = CompiledCondition.any([
        CompiledCondition.all([
            CompiledCondition.leaf("txn.hour", "lt", 6),
            CompiledCondition.leaf("f.out_count_10m", "gte", 3),
        ]),
        CompiledCondition.negate(CompiledCondition.leaf("txn.geo_is_home", "eq", True)),
    ])
    assert cond.collect_facts() == {"txn.hour", "f.out_count_10m", "txn.geo_is_home"}


# ---------------------------------------------------------------------------
# feature_extractor: missing vs 0/False
# ---------------------------------------------------------------------------


def _ctx(history=(), balance=1000.0, confirmed_fraud_payees=(), **event_overrides):
    """Build an ExtractionContext with sensible defaults.

    Keyword arguments override the EVENT payload (e.g. `ts=...`, `amount=...`,
    `rail=...`); `history`, `balance` and `confirmed_fraud_payees` are context
    parameters.
    """
    base_event = {
        "type": "TRANSFER",
        "amount": 500.0,
        "account_id": "ACC1",
        "ts": NOW,
        "counterparty": {"account_id": "CP1"},
    }
    base_event.update(event_overrides)
    return ExtractionContext(
        event=base_event,
        history=tuple(history),
        balance=balance,
        confirmed_fraud_payees=frozenset(confirmed_fraud_payees),
    )


def test_missing_fact_is_absent_from_result_not_none():
    # No monthly average available -> the pct fact is missing.
    ctx = _ctx()
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("txn.amount_pct_of_monthly_avg", "gt", 1)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert "txn.amount_pct_of_monthly_avg" not in facts


def test_zero_valued_fact_is_present_with_value_zero():
    # The history item sits outside the 10-minute window, so the count is 0
    # and must still be present in the facts dict.
    ctx = _ctx(history=[_history_item(1, NOW - timedelta(minutes=20))])
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("f.out_count_10m", "eq", 0)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert "f.out_count_10m" in facts
    assert facts["f.out_count_10m"] == 0


def test_false_valued_fact_is_present_with_value_false():
    # Rule Language §2: "Whether geo is exactly customer.home_geo. Money-out
    # events that carry a geo; missing on the others."
    ctx = _ctx(geo="Dhaka", customer={"id": "C1", "home_geo": "Rajshahi"})
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("txn.geo_is_home", "eq", False)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert "txn.geo_is_home" in facts
    assert facts["txn.geo_is_home"] is False


def test_geo_is_home_is_true_only_on_an_exact_match():
    ctx = _ctx(geo="Rajshahi", customer={"id": "C1", "home_geo": "Rajshahi"})
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("txn.geo_is_home", "eq", True)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert facts["txn.geo_is_home"] is True


def test_geo_is_home_is_missing_without_a_geo():
    # A money-out event with no geo: the fact is MISSING, not False.
    ctx = _ctx(customer={"id": "C1", "home_geo": "Rajshahi"})
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("txn.geo_is_home", "eq", False)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert "txn.geo_is_home" not in facts


def test_event_facts_resolvable_but_excluded_from_response_facts():
    ctx = _ctx(rail="INTERNAL")
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("event.rail", "eq", "INTERNAL")),
    ])
    facts = compute_facts(ctx, ruleset)
    assert "event.rail" not in facts
    assert facts == {}
    assert resolve_event_fact("event.rail", ctx) == "INTERNAL"


def test_only_required_facts_returned():
    ctx = _ctx()
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("txn.hour", "eq", 21)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert set(facts) == {"txn.hour"}


def test_txn_hour_uses_dhaka_utc_plus_6():
    utc_ts = datetime(2027, 3, 14, 18, 0, 0, tzinfo=timezone.utc)  # 00:00 Dhaka next day
    ctx = _ctx(ts=utc_ts)
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("txn.hour", "eq", 0)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert facts["txn.hour"] == 0


def test_txn_hour_does_not_double_shift_dhaka_local_timestamps():
    """A timestamp already expressed in Dhaka time must not be shifted again.

    Regression guard: adding a fixed +6h offset to an already-Dhaka timestamp
    would move 21:30 Dhaka to hour 3.
    """
    dhaka_ts = datetime(2027, 3, 14, 21, 30, 0, tzinfo=DHAKA)
    ctx = _ctx(ts=dhaka_ts)
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("txn.hour", "eq", 21)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert facts["txn.hour"] == 21


def test_keyword_outside_the_table_is_never_computed():
    # `txn.day_of_week` is NOT a Rule Language §2 keyword. Rule Language §1.6
    # item 5: a rule that mentions something the table does not define reads a
    # MISSING fact — the engine must never compute it itself.
    utc_ts = datetime(2027, 3, 14, 20, 0, 0, tzinfo=timezone.utc)
    ctx = _ctx(ts=utc_ts)
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("txn.day_of_week", "eq", 0)),
    ])
    with pytest.raises(Exception) as excinfo:
        compute_facts(ctx, ruleset)
    assert "txn.day_of_week" in str(excinfo.value)


def test_window_is_inclusive_on_both_ends():
    # An event exactly `now - 30m` is inside the [t-W, t] window.
    history = [_history_item(1, NOW - timedelta(minutes=30))]
    ctx = _ctx(history=history)
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("f.out_sum_30m", "gte", 100)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert facts["f.out_sum_30m"] == 100.0


def test_window_excludes_event_outside_window():
    history = [_history_item(1, NOW - timedelta(minutes=31))]
    ctx = _ctx(history=history)
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("f.out_sum_30m", "eq", 0)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert facts["f.out_sum_30m"] == 0.0


def test_inclusive_current_event_features_count_current_event():
    ctx = _ctx(history=(), amount=700.0)
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("f.out_sum_30m_inc", "eq", 700)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert facts["f.out_sum_30m_inc"] == 700.0


def test_exclusive_current_event_features_exclude_current_event():
    ctx = _ctx(history=(), amount=700.0)
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("f.out_sum_30m", "eq", 0)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert facts["f.out_sum_30m"] == 0.0


def test_confirmed_fraud_payee_detected():
    ctx = _ctx(confirmed_fraud_payees=frozenset({"CP1"}))
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D",
              CompiledCondition.leaf("counterparty.confirmed_fraud", "eq", True)),
    ])
    facts = compute_facts(ctx, ruleset)
    assert facts["counterparty.confirmed_fraud"] is True


# ---------------------------------------------------------------------------
# rule_engine: operators, typing, missing semantics
# ---------------------------------------------------------------------------


def test_bool_is_not_int_for_eq():
    assert apply_operator("eq", True, 1) is False
    assert apply_operator("eq", False, 0) is False
    assert apply_operator("eq", True, True) is True


def test_missing_value_returns_false_for_all_ops_except_is_missing():
    for op in ("eq", "neq", "gt", "gte", "lt", "lte", "in", "not_in", "contains_any"):
        assert apply_operator(op, None, 1) is False, op
        assert apply_operator(op, None, "x") is False, op
    assert apply_operator("is_missing", None, None) is True


def test_neq_requires_a_type_match_but_not_in_is_membership():
    """`neq` is typed equality; `not_in` is set membership.

    Rule Language §1.4 defines `neq` as "the fact is **not equal to** the
    value" with "the same JSON type as the fact" — a string fact is not
    comparable with the number 5, so `neq` is False.

    The same section defines `in`/`not_in` as "the fact equals one / none of
    the elements" and adds: "In `in` and `not_in`, an element of a different
    type never equals the fact." A string fact therefore matches none of
    `[1, 2]`, which makes `not_in` True: it is genuinely "not one of these".
    """
    # `neq`: strict typing, a type mismatch is not "not equal".
    assert apply_operator("neq", None, 5) is False
    assert apply_operator("neq", "abc", 5) is False
    assert apply_operator("neq", 7, 5) is True
    assert apply_operator("neq", "abc", "abd") is True

    # `not_in`: membership semantics.
    assert apply_operator("not_in", None, [1, 2]) is False  # missing fact
    assert apply_operator("not_in", "abc", [1, 2]) is True  # no element matches
    assert apply_operator("not_in", "abc", ["abc", "xyz"]) is False
    assert apply_operator("not_in", "abc", []) is True  # empty list


def test_is_missing_distinguishes_zero_from_absent():
    assert apply_operator("is_missing", 0, None) is False
    assert apply_operator("is_missing", False, None) is False
    assert apply_operator("is_missing", "", None) is False


def test_contains_any_normalises_unicode_nfc_and_lowercase():
    composed = "Café"  # é as a single code point (NFC)
    decomposed = "Café"  # é as e + combining acute (NFD)
    # NFC/NFD variants of the same word must match each other.
    assert apply_operator("contains_any", composed, [decomposed]) is True
    assert apply_operator("contains_any", decomposed, [composed]) is True
    # Case is ignored on both sides.
    assert apply_operator("contains_any", composed, [composed.upper()]) is True
    # A different accent is a different substring.
    assert apply_operator("contains_any", composed, ["cafe"]) is False
    assert apply_operator("contains_any", composed, ["banana"]) is False
    # Non-string fact -> False.
    assert apply_operator("contains_any", 5, ["5"]) is False


def test_comparison_operators_reject_bool():
    assert apply_operator("gt", True, 0) is False
    assert apply_operator("gte", 1, False) is False


# ---------------------------------------------------------------------------
# rule_engine: evaluation flow
# ---------------------------------------------------------------------------


def test_stop_rule_halts_evaluation_and_wins():
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.HOLD, "H1", CompiledCondition.leaf("account.balance", "gt", 0)),
        _rule("R-2", 2, Decision.DECLINE, "D1", CompiledCondition.leaf("account.balance", "gt", 0),
              stop=True),
        _rule("R-3", 3, Decision.DECLINE, "D2", CompiledCondition.leaf("account.balance", "gt", 0)),
    ])
    result = evaluate_ruleset(ruleset, {"type": "TRANSFER"}, {"account.balance": 100.0})
    assert result.decision == Decision.DECLINE
    assert result.matched_rules == ("R-1", "R-2")
    assert result.reason_codes == ("H1", "D1")


def test_no_match_falls_back_to_ruleset_default():
    ruleset = _ruleset(
        [_rule("R-1", 1, Decision.DECLINE, "D1", CompiledCondition.leaf("account.balance", "gt", 1e12))],
        default_decision=Decision.HOLD,
        default_reason="MANUAL_REVIEW",
    )
    result = evaluate_ruleset(ruleset, {"type": "TRANSFER"}, {"account.balance": 100.0})
    assert result.decision == Decision.HOLD
    assert result.reason_codes == ("MANUAL_REVIEW",)
    assert result.matched_rules == ()


def test_freeze_only_when_decline_and_matched_decline_rule_freezes():
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D1",
              CompiledCondition.leaf("account.balance", "gt", 0), freeze=True),
    ])
    result = evaluate_ruleset(ruleset, {"type": "TRANSFER"}, {"account.balance": 100.0})
    assert result.decision == Decision.DECLINE
    assert result.freeze is True


def test_freeze_false_when_decline_rule_does_not_set_freeze():
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D1",
              CompiledCondition.leaf("account.balance", "gt", 0), freeze=False),
    ])
    result = evaluate_ruleset(ruleset, {"type": "TRANSFER"}, {"account.balance": 100.0})
    assert result.decision == Decision.DECLINE
    assert result.freeze is False


def test_freeze_false_when_a_hold_rule_sets_freeze():
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.HOLD, "H1",
              CompiledCondition.leaf("account.balance", "gt", 0), freeze=True),
    ])
    result = evaluate_ruleset(ruleset, {"type": "TRANSFER"}, {"account.balance": 100.0})
    assert result.decision == Decision.HOLD
    assert result.freeze is False


def test_disabled_rules_are_never_evaluated():
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D1",
              CompiledCondition.leaf("account.balance", "gt", 0), enabled=False),
    ])
    result = evaluate_ruleset(ruleset, {"type": "TRANSFER"}, {"account.balance": 100.0})
    assert result.matched_rules == ()
    assert result.decision == Decision.APPROVE


def test_nested_all_any_not_evaluation():
    cond = CompiledCondition.all([
        CompiledCondition.any([
            CompiledCondition.leaf("txn.hour", "eq", 3),
            CompiledCondition.leaf("txn.hour", "eq", 21),
        ]),
        CompiledCondition.negate(CompiledCondition.leaf("txn.geo_is_home", "eq", True)),
    ])
    ruleset = _ruleset([_rule("R-1", 1, Decision.HOLD, "H1", cond)])
    result = evaluate_ruleset(
        ruleset,
        {"type": "TRANSFER"},
        {"txn.hour": 21, "txn.geo_is_home": False},
    )
    assert result.decision == Decision.HOLD
    assert result.matched_rules == ("R-1",)


def test_evaluated_facts_excludes_event_namespace():
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D1",
              CompiledCondition.leaf("event.rail", "eq", "INTERNAL")),
    ])
    result = evaluate_ruleset(ruleset, {"type": "TRANSFER", "rail": "INTERNAL"}, {})
    assert result.decision == Decision.DECLINE
    assert "event.rail" not in result.evaluated_facts
    assert result.evaluated_facts == {}


def test_evaluated_facts_records_consulted_values():
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.DECLINE, "D1",
              CompiledCondition.leaf("txn.hour", "eq", 21)),
    ])
    result = evaluate_ruleset(ruleset, {"type": "TRANSFER"}, {"txn.hour": 21})
    assert result.evaluated_facts == {"txn.hour": 21}


def test_reason_codes_are_ordered_and_deduplicated():
    ruleset = _ruleset([
        _rule("R-1", 1, Decision.HOLD, "SAME", CompiledCondition.leaf("account.balance", "gt", 0)),
        _rule("R-2", 2, Decision.DECLINE, "SAME", CompiledCondition.leaf("account.balance", "gt", 0)),
        _rule("R-3", 3, Decision.DECLINE, "OTHER", CompiledCondition.leaf("account.balance", "gt", 0),
              stop=True),
    ])
    result = evaluate_ruleset(ruleset, {"type": "TRANSFER"}, {"account.balance": 100.0})
    assert result.reason_codes == ("SAME", "OTHER")


def test_rule_evaluation_result_requires_non_empty_reason_codes():
    try:
        RuleEvaluationResult(decision=Decision.APPROVE, reason_codes=())
    except ValueError:
        return
    raise AssertionError("expected ValueError for empty reason_codes")


def test_end_to_end_fraud_scenario():
    """A confirmed-fraud payee transfer must decline and freeze."""
    event = {
        "type": "TRANSFER",
        "amount": 5000.0,
        "account_id": "ACC1",
        "ts": NOW,
        "counterparty": {"account_id": "CP_FRAUD"},
    }
    ctx = ExtractionContext(
        event=event,
        history=(),
        balance=90000.0,
        confirmed_fraud_payees=frozenset({"CP_FRAUD"}),
    )
    ruleset = _ruleset([
        _rule(
            "R-FRAUD-01",
            10,
            Decision.DECLINE,
            "CONFIRMED_FRAUD_PAYEE",
            CompiledCondition.leaf("counterparty.confirmed_fraud", "eq", True),
            stop=True,
            freeze=True,
        ),
        _rule(
            "R-VEL-01",
            5,
            Decision.HOLD,
            "VELOCITY_SUSPICIOUS",
            CompiledCondition.leaf("f.out_count_30m", "gte", 5),
        ),
    ])
    facts = compute_facts(ctx, ruleset)
    result = evaluate_ruleset(ruleset, event, facts, context=ctx)
    assert result.decision == Decision.DECLINE
    assert result.reason_codes == ("CONFIRMED_FRAUD_PAYEE",)
    assert result.matched_rules == ("R-FRAUD-01",)
    assert result.freeze is True
    # `evaluated_facts` records every fact consulted during evaluation, not
    # just the winning rule's facts: the lower-priority rule R-VEL-01 ran
    # before the stop rule halted evaluation.
    assert result.evaluated_facts == {
        "counterparty.confirmed_fraud": True,
        "f.out_count_30m": 0,
    }
    # The response payload excludes the `event.*` namespace entirely.
    assert not any(k.startswith("event.") for k in result.evaluated_facts)
    assert "CONFIRMED_FRAUD_PAYEE" in result.explanation


if __name__ == "__main__":
    failures = 0
    tests = [
        (name, obj)
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
