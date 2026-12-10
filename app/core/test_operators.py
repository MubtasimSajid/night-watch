"""
Behavioural verification for the Night Watch operator evaluator and the
compiled-rule AST evaluation.

Covers `operators.py` (the Rule Language §1.4 semantics) and the evaluation
of the two published Night 0 rules, R-ATO-02 and R-ATO-03.

Run: python -m pytest app/core/test_operators.py -q
"""

from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.ast_nodes import (  # noqa: E402
    AllCondition,
    AnyCondition,
    FactCondition,
    NotCondition,
    OutcomeAction,
)
from app.core.contracts import Decision  # noqa: E402
from app.core.operators import (  # noqa: E402
    SUPPORTED_OPERATORS,
    apply_operator,
    is_bool,
    is_number,
    normalize_text,
    strict_eq,
)

# ---------------------------------------------------------------------------
# Type helpers
# ---------------------------------------------------------------------------


def test_bool_is_never_a_number():
    # Python's bool is a subclass of int — the classic trap.
    assert isinstance(True, int)
    assert is_bool(True) is True
    assert is_number(True) is False
    assert is_bool(0) is False
    assert is_number(0) is True
    assert is_number(1.5) is True
    assert is_number("5") is False


# ---------------------------------------------------------------------------
# eq / neq
# ---------------------------------------------------------------------------


def test_eq_compares_exactly():
    assert apply_operator("eq", 5, 5) is True
    assert apply_operator("eq", 5, 6) is False
    assert apply_operator("eq", "abc", "abc") is True
    assert apply_operator("eq", "abc", "abd") is False


def test_eq_is_case_sensitive_and_does_not_trim():
    assert apply_operator("eq", "ABC", "abc") is False
    assert apply_operator("eq", " abc", "abc") is False
    assert apply_operator("eq", "abc ", "abc") is False


def test_eq_never_matches_a_bool_against_a_number():
    # Rule Language §1.4: "booleans are not numbers ... a rule that says
    # 'whether the payee is new equals the number 1' never matches, even when
    # the payee is new."
    assert apply_operator("eq", True, 1) is False
    assert apply_operator("eq", False, 0) is False
    assert apply_operator("eq", True, True) is True
    assert apply_operator("eq", False, False) is True
    assert apply_operator("eq", True, False) is False


def test_eq_never_matches_a_number_against_a_string():
    assert apply_operator("eq", 1, "1") is False
    assert apply_operator("eq", "1", 1) is False


def test_neq_requires_a_type_match():
    assert apply_operator("neq", 7, 5) is True
    assert apply_operator("neq", 5, 5) is False
    assert apply_operator("neq", "abc", "abd") is True
    # A type mismatch is not "not equal" — it is a comparison the operator
    # cannot perform.
    assert apply_operator("neq", "abc", 5) is False
    assert apply_operator("neq", True, 1) is False
    assert apply_operator("neq", 1, True) is False


def test_eq_and_neq_support_arbitrary_precision_integers():
    big = 2**70
    assert apply_operator("eq", big, big) is True
    assert apply_operator("eq", big, big + 1) is False
    assert apply_operator("neq", big, big + 1) is True
    assert apply_operator("gt", big + 1, big) is True


# ---------------------------------------------------------------------------
# gt / gte / lt / lte
# ---------------------------------------------------------------------------


def test_numeric_comparisons():
    assert apply_operator("gt", 10, 5) is True
    assert apply_operator("gt", 5, 5) is False
    assert apply_operator("gte", 5, 5) is True
    assert apply_operator("lt", 4, 5) is True
    assert apply_operator("lt", 5, 5) is False
    assert apply_operator("lte", 5, 5) is True


def test_numeric_comparisons_need_numbers_on_both_sides():
    assert apply_operator("gt", "10", 5) is False
    assert apply_operator("gt", 10, "5") is False
    assert apply_operator("gte", None, 5) is False
    assert apply_operator("lt", [1], 5) is False


def test_numeric_comparisons_never_accept_booleans():
    assert apply_operator("gt", True, 0) is False
    assert apply_operator("gt", 1, False) is False
    assert apply_operator("gte", True, True) is False
    assert apply_operator("lte", False, False) is False


def test_numeric_comparisons_accept_int_and_float():
    assert apply_operator("gt", 5.5, 5) is True
    assert apply_operator("gte", 5, 5.0) is True


# ---------------------------------------------------------------------------
# in / not_in
# ---------------------------------------------------------------------------


def test_in_matches_any_element():
    assert apply_operator("in", "b", ["a", "b", "c"]) is True
    assert apply_operator("in", "z", ["a", "b", "c"]) is False
    assert apply_operator("in", 2, [1, 2, 3]) is True


def test_in_respects_strict_typing():
    assert apply_operator("in", True, [1, 2]) is False
    assert apply_operator("in", 1, [True, False]) is False
    assert apply_operator("in", "1", [1, 2]) is False


def test_in_on_an_empty_list_is_false():
    assert apply_operator("in", "a", []) is False
    assert apply_operator("in", 1, []) is False


def test_not_in_is_the_complement_of_in():
    assert apply_operator("not_in", "z", ["a", "b"]) is True
    assert apply_operator("not_in", "a", ["a", "b"]) is False
    assert apply_operator("not_in", 2, [1, 2, 3]) is False


def test_not_in_uses_membership_not_typed_equality():
    # An element of a different type never equals the fact, so a fact that
    # matches no element is "not in" the list.
    assert apply_operator("not_in", "abc", [1, 2]) is True
    assert apply_operator("not_in", True, [1, 0]) is True
    assert apply_operator("not_in", "1", [1, 2]) is True


def test_not_in_on_an_empty_list_is_true():
    assert apply_operator("not_in", "a", []) is True
    assert apply_operator("not_in", 1, []) is True


def test_in_and_not_in_need_a_list_value():
    assert apply_operator("in", "a", "abc") is False
    assert apply_operator("not_in", "a", "abc") is False
    assert apply_operator("in", "a", 5) is False
    assert apply_operator("not_in", "a", None) is False


# ---------------------------------------------------------------------------
# contains_any
# ---------------------------------------------------------------------------


def test_contains_any_matches_a_substring():
    assert apply_operator("contains_any", "investment bonus", ["bonus"]) is True
    assert apply_operator("contains_any", "investment bonus", ["nvest"]) is True
    assert apply_operator("contains_any", "investment bonus", ["fee"]) is False


def test_contains_any_ignores_case_on_both_sides():
    assert apply_operator("contains_any", "Invest Bonus", ["bonus"]) is True
    assert apply_operator("contains_any", "invest bonus", ["BONUS"]) is True
    assert apply_operator("contains_any", "INVEST BONUS", ["bonus"]) is True


def test_contains_any_normalises_unicode_to_nfc():
    composed = "Caf\u00e9"  # e-acute as a single code point (NFC)
    decomposed = "Cafe\u0301"  # e + combining acute (NFD)
    assert composed != decomposed
    assert unicodedata.normalize("NFC", decomposed) == composed
    # The two forms must match each other.
    assert apply_operator("contains_any", composed, [decomposed]) is True
    assert apply_operator("contains_any", decomposed, [composed]) is True


def test_contains_any_normalises_before_lowercasing():
    # A decomposed capital "E" + combining acute lowercases to a sequence
    # that only matches after NFC. Order matters.
    decomposed_capital = "CAFE\u0301"
    assert apply_operator(
        "contains_any", "cafe\u0301 latte", [decomposed_capital.lower()]
    ) is True
    # NFC composes the combining acute into the single code point "\u00e9".
    assert normalize_text(decomposed_capital) == "caf\u00e9"


def test_contains_any_does_not_match_a_different_accent():
    assert apply_operator("contains_any", "Caf\u00e9", ["cafe"]) is False
    # A different accent is a different substring.
    assert apply_operator("contains_any", "Caf\u00e9", ["cafe\u0300"]) is False


def test_contains_any_on_an_empty_list_is_false():
    assert apply_operator("contains_any", "abc", []) is False


def test_contains_any_with_an_empty_string_element_matches_any_present_string():
    # Rule Language §1.4: "an empty-string element matches any present
    # string."
    assert apply_operator("contains_any", "abc", [""]) is True
    assert apply_operator("contains_any", "", [""]) is True


def test_contains_any_needs_a_string_fact():
    assert apply_operator("contains_any", 5, ["5"]) is False
    assert apply_operator("contains_any", True, ["true"]) is False
    assert apply_operator("contains_any", None, ["a"]) is False
    assert apply_operator("contains_any", ["a"], ["a"]) is False


def test_contains_any_needs_a_list_of_strings():
    assert apply_operator("contains_any", "abc", "abc") is False
    assert apply_operator("contains_any", "abc", [1, 2]) is False
    assert apply_operator("contains_any", "abc", None) is False


def test_contains_any_skips_non_string_elements():
    assert apply_operator("contains_any", "abc", [1, "b", None]) is True
    assert apply_operator("contains_any", "abc", [1, 2, None]) is False


# ---------------------------------------------------------------------------
# is_missing and missing-value semantics
# ---------------------------------------------------------------------------


def test_is_missing_is_true_only_for_absent_or_null():
    assert apply_operator("is_missing", None, None) is True
    assert apply_operator("is_missing", None, 5) is True


def test_is_missing_distinguishes_zero_false_and_empty_string_from_absent():
    assert apply_operator("is_missing", 0, None) is False
    assert apply_operator("is_missing", 0.0, None) is False
    assert apply_operator("is_missing", False, None) is False
    assert apply_operator("is_missing", "", None) is False


def test_every_other_operator_is_false_for_a_missing_fact():
    for op in SUPPORTED_OPERATORS - {"is_missing"}:
        assert apply_operator(op, None, 1) is False, op
        assert apply_operator(op, None, "x") is False, op
        assert apply_operator(op, None, [1, 2]) is False, op


def test_a_missing_fact_makes_not_true():
    # Rule Language §1.4: "A surrounding not then turns that false into
    # true, which is intended."
    assert apply_operator("neq", None, 1) is False
    assert not apply_operator("neq", None, 1) is True


def test_an_unknown_operator_is_rejected():
    with pytest.raises(ValueError):
        apply_operator("matches", 1, 1)


def test_strict_eq_helper_matches_the_operator():
    assert strict_eq(True, 1) is False
    assert strict_eq(1, 1) is True
    assert strict_eq("a", "a") is True


# ---------------------------------------------------------------------------
# Condition evaluation — all / any / not
# ---------------------------------------------------------------------------


def _evaluate(condition, facts, event=None):
    """Evaluate a typed AST node against a fact map."""
    from app.core.rule_engine import evaluate_condition

    return evaluate_condition(condition, facts, event=event)


def test_empty_all_is_true_and_empty_any_is_false():
    # Rule Language §1.3: "An empty all is true." / "An empty any is false."
    assert _evaluate(AllCondition(()), {}) is True
    assert _evaluate(AnyCondition(()), {}) is False


def test_all_requires_every_child():
    cond = AllCondition(
        (
            FactCondition("a", "eq", 1),
            FactCondition("b", "eq", 2),
        )
    )
    assert _evaluate(cond, {"a": 1, "b": 2}) is True
    assert _evaluate(cond, {"a": 1, "b": 3}) is False


def test_any_requires_one_child():
    cond = AnyCondition(
        (
            FactCondition("a", "eq", 1),
            FactCondition("b", "eq", 2),
        )
    )
    assert _evaluate(cond, {"a": 1, "b": 3}) is True
    assert _evaluate(cond, {"a": 9, "b": 3}) is False


def test_not_negates_the_child_boolean():
    cond = NotCondition(FactCondition("a", "eq", 1))
    assert _evaluate(cond, {"a": 1}) is False
    assert _evaluate(cond, {"a": 2}) is True


def test_not_of_a_missing_fact_is_true():
    # The child evaluates to False (missing fact), so `not` makes it True.
    cond = NotCondition(FactCondition("missing.fact", "eq", 1))
    assert _evaluate(cond, {}) is True


def test_not_of_a_type_mismatch_is_true():
    cond = NotCondition(FactCondition("a", "eq", 1))
    assert _evaluate(cond, {"a": "not a number"}) is True


def test_nested_groups_evaluate_correctly():
    cond = AllCondition(
        (
            AnyCondition(
                (
                    FactCondition("a", "eq", 1),
                    FactCondition("b", "eq", 2),
                )
            ),
            NotCondition(FactCondition("c", "eq", 3)),
        )
    )
    assert _evaluate(cond, {"a": 1, "b": 9, "c": 4}) is True
    assert _evaluate(cond, {"a": 1, "b": 9, "c": 3}) is False
    assert _evaluate(cond, {"a": 9, "b": 9, "c": 4}) is False


# ---------------------------------------------------------------------------
# Night 0 — R-ATO-02 and R-ATO-03
# ---------------------------------------------------------------------------

# The ASTs published in Rule Language §1.7 for the two rules of R-2.
R_ATO_02 = AllCondition(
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

R_ATO_03 = AllCondition(
    (
        FactCondition("f.failed_logins_45m", "gte", 2),
        FactCondition("f.mins_since_sim_swap", "lte", 60),
    )
)

# The facts Night 0 reports for the seq=6 transfer.
NIGHT_0_FACTS = {
    "f.mins_since_sim_swap": 15,
    "counterparty.is_new": True,
    "f.out_count_10m": 0,
    "f.failed_logins_45m": 2,
}

NIGHT_0_EVENT = {
    "type": "TRANSFER",
    "amount": 15000,
    "account_id": "A-113",
    "rail": "NPSB",
    "device_id": "D-ff02",
    "geo": "Dhaka",
    "counterparty": {
        "account_id": "X-771",
        "bank": "Eastern Bank",
        "name": "Rakib Traders",
        "first_seen": None,
    },
    "memo": "invest bonus",
}


def test_r_ato_02_does_not_match_the_night_0_transfer():
    """The Night 0 transfer must NOT match R-ATO-02.

    It is 15000 Taka (below the 50000 threshold) and there was no outgoing
    payment in the last 10 minutes, so the "either/or" clause fails. This is
    exactly why Night 0 reports R-ATO-03 as the matched rule.
    """
    assert _evaluate(R_ATO_02, NIGHT_0_FACTS, event=NIGHT_0_EVENT) is False


def test_r_ato_02_matches_when_the_amount_reaches_fifty_thousand():
    big_transfer = dict(NIGHT_0_EVENT, amount=50000)
    assert _evaluate(R_ATO_02, NIGHT_0_FACTS, event=big_transfer) is True


def test_r_ato_02_matches_when_there_was_a_recent_outgoing_payment():
    facts = {**NIGHT_0_FACTS, "f.out_count_10m": 1}
    assert _evaluate(R_ATO_02, facts, event=NIGHT_0_EVENT) is True


def test_r_ato_02_fails_when_the_sim_swap_was_long_ago():
    facts = {**NIGHT_0_FACTS, "f.mins_since_sim_swap": 61}
    big_transfer = dict(NIGHT_0_EVENT, amount=50000)
    assert _evaluate(R_ATO_02, facts, event=big_transfer) is False


def test_r_ato_02_fails_when_the_payee_is_not_new():
    facts = {**NIGHT_0_FACTS, "counterparty.is_new": False}
    big_transfer = dict(NIGHT_0_EVENT, amount=50000)
    assert _evaluate(R_ATO_02, facts, event=big_transfer) is False


def test_r_ato_02_fails_when_the_amount_fact_is_missing():
    # A missing amount makes `gte` False, and `f.out_count_10m` is 0, so the
    # `any` clause fails and the whole rule fails.
    event_without_amount = {k: v for k, v in NIGHT_0_EVENT.items() if k != "amount"}
    assert _evaluate(R_ATO_02, NIGHT_0_FACTS, event=event_without_amount) is False


def test_r_ato_03_matches_the_night_0_transfer():
    assert _evaluate(R_ATO_03, NIGHT_0_FACTS) is True


def test_r_ato_03_fails_with_only_one_failed_login():
    facts = {**NIGHT_0_FACTS, "f.failed_logins_45m": 1}
    assert _evaluate(R_ATO_03, facts) is False


def test_r_ato_03_fails_when_the_sim_swap_was_long_ago():
    facts = {**NIGHT_0_FACTS, "f.mins_since_sim_swap": 61}
    assert _evaluate(R_ATO_03, facts) is False


def test_r_ato_03_fails_when_the_failed_login_feature_is_missing():
    facts = {
        k: v for k, v in NIGHT_0_FACTS.items() if k != "f.failed_logins_45m"
    }
    assert _evaluate(R_ATO_03, facts) is False


# ---------------------------------------------------------------------------
# Night 0 — the R-2 ruleset end to end
# ---------------------------------------------------------------------------


def _night_0_ruleset():
    """The R-2 ruleset from Night 0, as typed ASTs."""
    from app.core.contracts import CompiledRule, CompiledRuleset

    return CompiledRuleset(
        rules=(
            CompiledRule(
                id="R-ATO-02",
                priority=10,
                decision=Decision.DECLINE,
                reason="ACCOUNT_TAKEOVER",
                condition=R_ATO_02,
                stop=True,
                freeze=True,
            ),
            CompiledRule(
                id="R-ATO-03",
                priority=20,
                decision=Decision.HOLD,
                reason="ACCOUNT_TAKEOVER",
                condition=R_ATO_03,
                stop=False,
            ),
        ),
        default_decision=Decision.APPROVE,
        default_reason="NONE",
        required_facts=frozenset(
            {
                "f.mins_since_sim_swap",
                "counterparty.is_new",
                "f.out_count_10m",
                "f.failed_logins_45m",
            }
        ),
    )


def test_night_0_r2_ruleset_holds_on_r_ato_03():
    """Night 0 seq=6 expects HOLD / ACCOUNT_TAKEOVER / matched R-ATO-03."""
    from app.core.rule_engine import evaluate_ruleset

    result = evaluate_ruleset(
        _night_0_ruleset(), event=NIGHT_0_EVENT, facts=NIGHT_0_FACTS
    )
    assert result.decision is Decision.HOLD
    assert result.reason_codes == ("ACCOUNT_TAKEOVER",)
    assert result.matched_rules == ("R-ATO-03",)
    assert result.freeze is False


def test_night_0_r1_ruleset_declines_and_freezes_on_r_ato_02():
    """Night 0's SESSION_START ruleset (R-1) holds only R-ATO-02.

    The same facts therefore DECLINE and freeze the account.
    """
    from app.core.contracts import CompiledRule, CompiledRuleset
    from app.core.rule_engine import evaluate_ruleset

    ruleset = CompiledRuleset(
        rules=(
            CompiledRule(
                id="R-ATO-02",
                priority=10,
                decision=Decision.DECLINE,
                reason="ACCOUNT_TAKEOVER",
                condition=R_ATO_02,
                stop=True,
                freeze=True,
            ),
        ),
        default_decision=Decision.APPROVE,
        default_reason="NONE",
    )
    # A transfer of 60000 Taka to a new payee after a recent SIM swap.
    event = dict(NIGHT_0_EVENT, amount=60000)
    facts = {**NIGHT_0_FACTS, "f.out_count_10m": 0}
    result = evaluate_ruleset(ruleset, event=event, facts=facts)
    assert result.decision is Decision.DECLINE
    assert result.reason_codes == ("ACCOUNT_TAKEOVER",)
    assert result.matched_rules == ("R-ATO-02",)
    assert result.freeze is True


def test_night_0_default_applies_when_nothing_matches():
    from app.core.rule_engine import evaluate_ruleset

    result = evaluate_ruleset(
        _night_0_ruleset(),
        event=NIGHT_0_EVENT,
        facts={"f.mins_since_sim_swap": 15},
    )
    assert result.decision is Decision.APPROVE
    assert result.reason_codes == ("NONE",)
    assert result.matched_rules == ()
    assert result.freeze is False


def test_night_0_consulted_facts_exclude_event_keywords():
    from app.core.rule_engine import evaluate_ruleset

    result = evaluate_ruleset(
        _night_0_ruleset(), event=NIGHT_0_EVENT, facts=NIGHT_0_FACTS
    )
    # `event.amount` is read by R-ATO-02 but never echoed to the client.
    assert "event.amount" not in result.evaluated_facts
    assert set(result.evaluated_facts) <= {
        "f.mins_since_sim_swap",
        "counterparty.is_new",
        "f.out_count_10m",
        "f.failed_logins_45m",
    }
