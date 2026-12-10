"""
Ground-truth verification against `Night_Watch_Night_0.json`.

The published Night 0 file is the grader's own expected output for one
practice night. This module replays the two rules it contains (R-ATO-02 and
R-ATO-03) through the Phase-1 evaluator and asserts the responses match the
file, field by field, for the one event that reaches the rule engine.

Rule Language §1.7 publishes the exact AST for both rules, so the ASTs in
this file are not reconstructed from the English text — they are the
document's own.

Run: python -m pytest app/core/test_night_0.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from app.core.ast_nodes import (  # noqa: E402
    AllCondition,
    AnyCondition,
    FactCondition,
    OutcomeAction,
)
from app.core.contracts import (  # noqa: E402
    CompiledRule,
    CompiledRuleset,
    Decision,
)
from app.core.rule_engine import evaluate_ruleset  # noqa: E402

NIGHT_0_PATH = REPO_ROOT / "Night_Watch_Night_0.json"


@pytest.fixture(scope="module")
def night_0() -> dict:
    """The parsed Night 0 file."""
    if not NIGHT_0_PATH.exists():
        pytest.skip(f"{NIGHT_0_PATH.name} is not present")
    return json.loads(NIGHT_0_PATH.read_text())


def _delivery(night_0: dict, seq: int) -> dict:
    """Return the delivery with the given `seq`."""
    for delivery in night_0["deliveries"]:
        if delivery["event"]["seq"] == seq:
            return delivery
    raise AssertionError(f"No delivery with seq={seq}")


# ---------------------------------------------------------------------------
# The rules, exactly as published in Rule Language §1.7
# ---------------------------------------------------------------------------

R_ATO_02_WHEN = AllCondition(
    (
        FactCondition("f.mins_since_sim_swap", "lte", 60),
        FactCondition("counterparty.is_new", "eq", True),
        AnyCondition(
            (
                FactCondition("event.amount", "gte", 50000),
                FactCondition("f.out_count_10m", "gte", 1),
            )
        ),
    )
)

R_ATO_02_THEN = OutcomeAction(
    decision=Decision.DECLINE,
    reason="ACCOUNT_TAKEOVER",
    freeze=True,
)

R_ATO_03_WHEN = AllCondition(
    (
        FactCondition("f.failed_logins_45m", "gte", 2),
        FactCondition("f.mins_since_sim_swap", "lte", 60),
    )
)

R_ATO_03_THEN = OutcomeAction(
    decision=Decision.HOLD,
    reason="ACCOUNT_TAKEOVER",
    freeze=False,
)


def _r1_ruleset() -> CompiledRuleset:
    """The R-1 ruleset of the Night 0 SESSION_START (seq 1)."""
    return CompiledRuleset(
        rules=(
            CompiledRule(
                id="R-ATO-02",
                priority=10,
                decision=R_ATO_02_THEN.decision,
                reason=R_ATO_02_THEN.reason,
                condition=R_ATO_02_WHEN,
                stop=True,
                freeze=R_ATO_02_THEN.freeze,
            ),
        ),
        default_decision=Decision.APPROVE,
        default_reason="NONE",
    )


def _r2_ruleset() -> CompiledRuleset:
    """The R-2 ruleset of the Night 0 RULES_UPDATE (seq 5)."""
    return CompiledRuleset(
        rules=(
            CompiledRule(
                id="R-ATO-02",
                priority=10,
                decision=R_ATO_02_THEN.decision,
                reason=R_ATO_02_THEN.reason,
                condition=R_ATO_02_WHEN,
                stop=True,
                freeze=R_ATO_02_THEN.freeze,
            ),
            CompiledRule(
                id="R-ATO-03",
                priority=20,
                decision=R_ATO_03_THEN.decision,
                reason=R_ATO_03_THEN.reason,
                condition=R_ATO_03_WHEN,
                stop=False,
                freeze=R_ATO_03_THEN.freeze,
            ),
        ),
        default_decision=Decision.APPROVE,
        default_reason="NONE",
    )


# ---------------------------------------------------------------------------
# The file's own contents
# ---------------------------------------------------------------------------


def test_night_0_file_is_the_expected_practice_night(night_0):
    assert night_0["night"] == "P-03"
    assert night_0["path"] == "main"
    assert len(night_0["deliveries"]) == 7


def test_night_0_event_types_are_in_the_keyword_table(night_0):
    from app.core.keywords import ENVELOPE_EVENT_TYPES, EVENT_TYPES

    valid = EVENT_TYPES | ENVELOPE_EVENT_TYPES
    for delivery in night_0["deliveries"]:
        assert delivery["event"]["type"] in valid


def test_night_0_declares_exactly_the_rules_we_implemented(night_0):
    start = _delivery(night_0, 1)
    r1 = start["event"]["config"]["rules"]
    assert r1["version"] == "R-1"
    assert [rule["id"] for rule in r1["rules"]] == ["R-ATO-02"]

    update = _delivery(night_0, 5)
    r2 = update["event"]["rules"]
    assert r2["version"] == "R-2"
    assert [rule["id"] for rule in r2["rules"]] == ["R-ATO-02", "R-ATO-03"]
    assert [rule["priority"] for rule in r2["rules"]] == [10, 20]
    assert all(rule["enabled"] for rule in r2["rules"])


def test_night_0_default_decision_is_approve_with_no_reason(night_0):
    for seq in (1, 5):
        rules = (
            _delivery(night_0, 1)["event"]["config"]["rules"]
            if seq == 1
            else _delivery(night_0, 5)["event"]["rules"]
        )
        assert rules["default"] == {"decision": "APPROVE", "reason": "NONE"}


# ---------------------------------------------------------------------------
# The one event that reaches the rule engine
# ---------------------------------------------------------------------------


def test_night_0_transfer_is_the_only_money_event(night_0):
    money = [
        d["event"]["type"]
        for d in night_0["deliveries"]
        if d["event"]["type"]
        in ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY")
    ]
    assert money == ["TRANSFER"]


def test_night_0_transfer_reports_the_expected_facts(night_0):
    body = _delivery(night_0, 6)["body"]
    assert body["facts"] == {
        "f.mins_since_sim_swap": 15,
        "counterparty.is_new": True,
        "f.out_count_10m": 0,
        "f.failed_logins_45m": 2,
    }


def test_night_0_transfer_matches_only_r_ato_03(night_0):
    """The R-2 ruleset must match R-ATO-03 and nothing else.

    R-ATO-02 does not match: the transfer is 15000 Taka (below 50000) and
    there was no outgoing payment in the last 10 minutes, so its
    "either/or" clause fails.
    """
    delivery = _delivery(night_0, 6)
    result = evaluate_ruleset(
        _r2_ruleset(),
        event=delivery["event"],
        facts=delivery["body"]["facts"],
    )
    assert result.matched_rules == ("R-ATO-03",)


def test_night_0_transfer_holds_with_account_takeover(night_0):
    delivery = _delivery(night_0, 6)
    body = delivery["body"]
    result = evaluate_ruleset(
        _r2_ruleset(),
        event=delivery["event"],
        facts=body["facts"],
    )
    assert result.decision is Decision.HOLD
    assert result.decision.value == body["decision"]
    assert list(result.reason_codes) == body["reason_codes"]
    assert list(result.matched_rules) == body["matched_rules"]
    assert result.freeze is False


def test_night_0_hold_does_not_freeze_the_account(night_0):
    """A HOLD rule never freezes, even with `freeze: true` on another rule."""
    delivery = _delivery(night_0, 6)
    body = delivery["body"]
    result = evaluate_ruleset(
        _r2_ruleset(), event=delivery["event"], facts=body["facts"]
    )
    assert body["actions"] == []
    assert result.freeze is False


def test_night_0_consulted_facts_are_exactly_the_reported_ones(night_0):
    """Only the keywords read by enabled rules appear in the response."""
    delivery = _delivery(night_0, 6)
    body = delivery["body"]
    result = evaluate_ruleset(
        _r2_ruleset(), event=delivery["event"], facts=body["facts"]
    )
    assert result.evaluated_facts == body["facts"]


def test_night_0_event_amount_is_not_echoed_in_the_facts(night_0):
    """`event.*` keywords are readable by rules but never echoed."""
    delivery = _delivery(night_0, 6)
    body = delivery["body"]
    result = evaluate_ruleset(
        _r2_ruleset(), event=delivery["event"], facts=body["facts"]
    )
    assert "event.amount" not in result.evaluated_facts
    assert not any(key.startswith("event.") for key in result.evaluated_facts)


# ---------------------------------------------------------------------------
# R-ATO-02 under the R-1 ruleset
# ---------------------------------------------------------------------------


def test_night_0_r1_ruleset_holds_only_r_ato_02(night_0):
    """Under R-1 the seq=6 transfer still does not match R-ATO-02."""
    delivery = _delivery(night_0, 6)
    result = evaluate_ruleset(
        _r1_ruleset(),
        event=delivery["event"],
        facts=delivery["body"]["facts"],
    )
    assert result.matched_rules == ()
    assert result.decision is Decision.APPROVE
    assert result.reason_codes == ("NONE",)


def test_r_ato_02_declines_and_freezes_a_large_transfer_to_a_new_payee(night_0):
    """R-ATO-02 is the same rule with a bigger amount and an R-1 ruleset.

    60000 Taka clears the 50000 threshold, so the rule matches: DECLINE,
    ACCOUNT_TAKEOVER, and the account is frozen.
    """
    delivery = _delivery(night_0, 6)
    event = dict(delivery["event"], amount=60000)
    facts = dict(delivery["body"]["facts"], **{"f.out_count_10m": 0})
    result = evaluate_ruleset(_r1_ruleset(), event=event, facts=facts)
    assert result.decision is Decision.DECLINE
    assert result.reason_codes == ("ACCOUNT_TAKEOVER",)
    assert result.matched_rules == ("R-ATO-02",)
    assert result.freeze is True


def test_r_ato_02_matches_on_a_recent_outgoing_payment_alone(night_0):
    """The amount clause is an OR: one outgoing payment in 10 minutes is enough."""
    delivery = _delivery(night_0, 6)
    facts = dict(delivery["body"]["facts"], **{"f.out_count_10m": 1})
    result = evaluate_ruleset(_r1_ruleset(), event=delivery["event"], facts=facts)
    assert result.decision is Decision.DECLINE
    assert result.matched_rules == ("R-ATO-02",)
    assert result.freeze is True


def test_r_ato_02_does_not_match_a_payee_that_is_not_new(night_0):
    delivery = _delivery(night_0, 6)
    event = dict(delivery["event"], amount=60000)
    facts = dict(
        delivery["body"]["facts"],
        **{"counterparty.is_new": False, "f.out_count_10m": 0},
    )
    result = evaluate_ruleset(_r1_ruleset(), event=event, facts=facts)
    assert result.matched_rules == ()


def test_r_ato_02_does_not_match_when_the_sim_swap_is_stale(night_0):
    delivery = _delivery(night_0, 6)
    event = dict(delivery["event"], amount=60000)
    facts = dict(
        delivery["body"]["facts"],
        **{"f.mins_since_sim_swap": 61, "f.out_count_10m": 0},
    )
    result = evaluate_ruleset(_r1_ruleset(), event=event, facts=facts)
    assert result.matched_rules == ()


def test_r_ato_03_needs_two_failed_logins_and_a_recent_sim_swap(night_0):
    delivery = _delivery(night_0, 6)
    facts = delivery["body"]["facts"]

    one_login = dict(facts, **{"f.failed_logins_45m": 1})
    assert (
        evaluate_ruleset(
            _r2_ruleset(), event=delivery["event"], facts=one_login
        ).matched_rules
        == ()
    )

    stale_swap = dict(facts, **{"f.mins_since_sim_swap": 61})
    assert (
        evaluate_ruleset(
            _r2_ruleset(), event=delivery["event"], facts=stale_swap
        ).matched_rules
        == ()
    )

    assert (
        evaluate_ruleset(
            _r2_ruleset(), event=delivery["event"], facts=facts
        ).matched_rules
        == ("R-ATO-03",)
    )
