"""Verification for the Steps 4-6 session manager integration reference."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.contracts import (  # noqa: E402
    CompiledCondition,
    CompiledRule,
    CompiledRuleset,
    Decision,
    SessionHistoryItem,
)
from app.core.session_manager_integration import (  # noqa: E402
    AccountState,
    SessionState,
    run_steps_4_to_6,
)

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


def _event(**overrides):
    event = {
        "type": "TRANSFER",
        "amount": 5000.0,
        "account_id": "ACC1",
        "ts": NOW,
        "counterparty": {"account_id": "CP_FRAUD"},
    }
    event.update(overrides)
    return event


def _session(rules, hold_capacity=3, holds=None):
    ruleset = CompiledRuleset(
        rules=tuple(rules),
        default_decision=Decision.APPROVE,
        default_reason="NONE",
        required_facts=frozenset().union(*(r.condition.collect_facts() for r in rules))
        if rules
        else frozenset(),
    )
    session = SessionState(
        session_id="S1",
        accounts={"ACC1": AccountState("ACC1", balance=90000.0)},
        ruleset=ruleset,
        hold_capacity_per_hour=hold_capacity,
    )
    if holds:
        session.holds_used_in_hour.update(holds)
    return session


def test_step4_declines_and_freezes_on_confirmed_fraud_payee():
    rules = [
        _rule(
            "R-FRAUD-01", 10, Decision.DECLINE, "CONFIRMED_FRAUD_PAYEE",
            CompiledCondition.leaf("counterparty.confirmed_fraud", "eq", True),
            stop=True, freeze=True,
        ),
    ]
    session = _session(rules)
    session.confirmed_fraud_payees.add("CP_FRAUD")
    account = session.accounts["ACC1"]

    result, actions, facts = run_steps_4_to_6(
        event=_event(), session=session, account=account, event_ts=NOW
    )

    assert result.decision == Decision.DECLINE
    assert result.reason_codes == ("CONFIRMED_FRAUD_PAYEE",)
    assert result.freeze is True
    assert actions == [{"type": "FREEZE", "account_id": "ACC1"}]
    assert account.frozen is True
    assert facts == {"counterparty.confirmed_fraud": True}
    assert "event." not in "".join(facts)


def _seed_history(session, count=3):
    """Seed `count` prior money-out events inside the last hour."""
    for i in range(count):
        session.history.append(
            SessionHistoryItem(
                seq=i + 1,
                type="TRANSFER",
                ts=NOW - timedelta(minutes=10 * (i + 1)),
                amount=100.0,
                account_id="ACC1",
                counterparty_account_id="CP1",
            )
        )


def test_step5_downgrades_hold_to_approve_when_capacity_exhausted():
    rules = [
        _rule(
            "R-VEL-01", 5, Decision.HOLD, "VELOCITY_SUSPICIOUS",
            CompiledCondition.leaf("f.out_count_30m", "gte", 3),
        ),
    ]
    session = _session(rules, hold_capacity=2, holds={session_dhaka_hour(): 2})
    _seed_history(session, 3)
    account = session.accounts["ACC1"]

    result, actions, facts = run_steps_4_to_6(
        event=_event(), session=session, account=account, event_ts=NOW
    )

    assert result.decision == Decision.APPROVE
    assert result.reason_codes == ("HOLD_CAPACITY_EXCEEDED",)
    # matched_rules must be preserved across the downgrade.
    assert result.matched_rules == ("R-VEL-01",)
    assert actions == []
    assert account.frozen is False


def test_step5_increments_hold_counter_when_capacity_available():
    rules = [
        _rule(
            "R-VEL-01", 5, Decision.HOLD, "VELOCITY_SUSPICIOUS",
            CompiledCondition.leaf("f.out_count_30m", "gte", 3),
        ),
    ]
    session = _session(rules, hold_capacity=2)
    _seed_history(session, 3)
    account = session.accounts["ACC1"]

    result, actions, _ = run_steps_4_to_6(
        event=_event(), session=session, account=account, event_ts=NOW
    )

    assert result.decision == Decision.HOLD
    assert result.reason_codes == ("VELOCITY_SUSPICIOUS",)
    assert actions == []
    assert session.holds_used_in_hour[session_dhaka_hour()] == 1


def test_step6_no_freeze_when_decline_rule_did_not_request_it():
    rules = [
        _rule(
            "R-SOFT-01", 5, Decision.DECLINE, "SOFT_DECLINE",
            CompiledCondition.leaf("f.out_count_30m", "gte", 3),
            freeze=False,
        ),
    ]
    session = _session(rules)
    _seed_history(session, 3)
    account = session.accounts["ACC1"]

    result, actions, _ = run_steps_4_to_6(
        event=_event(), session=session, account=account, event_ts=NOW
    )

    assert result.decision == Decision.DECLINE
    assert result.freeze is False
    assert actions == []
    assert account.frozen is False


def test_no_matching_rule_uses_ruleset_default():
    rules = [
        _rule(
            "R-NEVER", 5, Decision.DECLINE, "NEVER",
            CompiledCondition.leaf("f.out_count_30m", "gte", 9999),
        ),
    ]
    session = _session(rules)
    account = session.accounts["ACC1"]

    result, actions, _ = run_steps_4_to_6(
        event=_event(), session=session, account=account, event_ts=NOW
    )

    assert result.decision == Decision.APPROVE
    assert result.reason_codes == ("NONE",)
    assert result.matched_rules == ()
    assert actions == []


def test_history_is_passed_immutably_and_excludes_current_event():
    rules = [
        _rule(
            "R-VEL-01", 5, Decision.HOLD, "VELOCITY_SUSPICIOUS",
            CompiledCondition.leaf("f.out_count_30m", "gte", 2),
        ),
    ]
    session = _session(rules)
    session.history.append(
        SessionHistoryItem(
            seq=1, type="TRANSFER", ts=NOW - timedelta(minutes=10),
            amount=100.0, account_id="ACC1", counterparty_account_id="CP1",
        )
    )
    account = session.accounts["ACC1"]

    result, _, facts = run_steps_4_to_6(
        event=_event(), session=session, account=account, event_ts=NOW
    )

    # One prior event in the last hour; the current event is excluded from
    # f.out_count_30m (it is not an "including current" feature).
    assert facts["f.out_count_30m"] == 1
    assert result.decision == Decision.APPROVE


def session_dhaka_hour() -> int:
    """The Dhaka-local hour bucket used by the hold-capacity counter."""
    return NOW.hour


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
