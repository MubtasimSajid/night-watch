"""
Behavioural verification for the Night Watch keyword catalog and rule AST.

Covers `keywords.py` (the §2 Keyword Table) and `ast_nodes.py` (the typed
compiled-rule AST).

Run: python -m pytest app/core/test_keywords.py -q
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.ast_nodes import (  # noqa: E402
    MAX_NESTING_DEPTH,
    AllCondition,
    AnyCondition,
    AstValidationError,
    CompiledRule,
    FactCondition,
    NotCondition,
    OutcomeAction,
    condition_from_dict,
    depth,
    rule_from_dict,
    validate_nesting,
)
from app.core.contracts import Decision  # noqa: E402
from app.core.keywords import (  # noqa: E402
    ALL_KEYWORDS,
    BUILTIN_FACTS,
    DECISIONS,
    ENVELOPE_EVENT_TYPES,
    EVENT_FIELDS,
    EVENT_TYPES,
    FEATURES,
    OUTCOME_WORDS,
    PARAMETERIZED_FEATURES,
    REASON_CODES,
    event_field_path,
    expand_parameterized_feature,
    is_builtin_fact,
    is_event_field,
    is_feature,
    is_known_keyword,
    resolve_event_field,
)

# ---------------------------------------------------------------------------
# Keyword catalog — Event types
# ---------------------------------------------------------------------------


def test_the_twelve_rule_visible_event_types_are_present():
    assert EVENT_TYPES == {
        "LOGIN",
        "DEVICE_CHANGE",
        "SIM_SWAP",
        "PASSWORD_RESET",
        "BENEFICIARY_ADD",
        "TRANSFER",
        "MFS_CASHOUT",
        "CARD_TXN",
        "BILL_PAY",
        "SALARY_CREDIT",
        "REMITTANCE_IN",
        "ANALYST_VERDICT",
    }


def test_the_three_envelope_event_types_are_present():
    assert ENVELOPE_EVENT_TYPES == {"SESSION_START", "RULES_UPDATE", "SESSION_END"}


def test_event_types_and_envelope_types_are_disjoint():
    assert not (EVENT_TYPES & ENVELOPE_EVENT_TYPES)


# ---------------------------------------------------------------------------
# Keyword catalog — Event fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "event.type",
        "event.amount",
        "event.account_id",
        "event.customer.id",
        "event.customer.segment",
        "event.customer.age_band",
        "event.customer.account_age_days",
        "event.customer.last_active_days",
        "event.customer.avg_monthly_out",
        "event.customer.home_geo",
        "event.geo",
        "event.device_id",
        "event.rail",
        "event.memo",
        "event.counterparty.account_id",
        "event.counterparty.bank",
        "event.counterparty.name",
        "event.counterparty.first_seen",
        "event.agent_id",
        "event.card_id",
        "event.merchant.id",
        "event.merchant.category",
        "event.merchant.country",
        "event.entry_mode",
        "event.biller_category",
        "event.source",
        "event.source_country",
        "event.success",
        "event.old_device_id",
        "event.new_device_id",
        "event.method",
        "event.beneficiary.account_id",
        "event.beneficiary.bank",
        "event.beneficiary.name",
        "event.ref_seq",
        "event.verdict",
    ],
)
def test_every_listed_event_field_path_is_defined(path):
    assert path in EVENT_FIELDS, f"{path} is missing from the keyword table"


def test_event_fields_are_exactly_the_thirty_six_table_entries():
    assert len(EVENT_FIELDS) == 36


def test_no_event_field_is_also_a_builtin_fact():
    assert not (set(EVENT_FIELDS) & set(BUILTIN_FACTS))


# ---------------------------------------------------------------------------
# Keyword catalog — Built-in facts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fact",
    [
        "account.balance",
        "txn.hour",
        "txn.geo_is_home",
        "txn.amount_pct_of_monthly_avg",
        "counterparty.is_new",
        "counterparty.first_seen_days",
        "counterparty.confirmed_fraud",
        "counterparty.mins_since_beneficiary_add",
    ],
)
def test_every_built_in_fact_is_defined(fact):
    assert fact in BUILTIN_FACTS


def test_builtin_facts_are_exactly_the_eight_table_entries():
    assert len(BUILTIN_FACTS) == 8


# ---------------------------------------------------------------------------
# Keyword catalog — Features
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "feature",
    [
        "f.agents_90m",
        "f.bills_20m",
        "f.card_30m",
        "f.card_cnt_5m",
        "f.card_count_10m",
        "f.card_max_120m",
        "f.card_max_30m",
        "f.card_txn_15m",
        "f.cash_count_60m",
        "f.cash_max_45m",
        "f.cashouts_10m",
        "f.cp_senders_30m",
        "f.cust_amt_60m",
        "f.dev_big_60m",
        "f.dev_fail_30m",
        "f.dev_people_60m",
        "f.devices_60m",
        "f.failed_25m",
        "f.last_memo",
        "f.last_out_memo",
        "f.last_reset_method",
        "f.mins_since_device_change",
        "f.mins_since_fail",
        "f.mins_since_login",
        "f.mins_since_out",
        "f.mins_since_reset",
        "f.mins_since_sim_swap",
        "f.new_device",
        "f.out_cnt_60m",
        "f.out_new_sum_90m",
        "f.out_sum_30m_inc",
        "f.payers_60m",
        "f.senders_15m",
        "f.senders_to_cp_60m",
        "f.small_card_10m",
        "f.tr_max_60m",
    ],
)
def test_every_fixed_window_feature_is_defined(feature):
    assert feature in FEATURES


@pytest.mark.parametrize(
    ("keyword", "template"),
    [
        ("f.failed_logins_20m", "f.failed_logins_{N}m"),
        ("f.failed_logins_30m", "f.failed_logins_{N}m"),
        ("f.failed_logins_45m", "f.failed_logins_{N}m"),
        ("f.failed_logins_60m", "f.failed_logins_{N}m"),
        ("f.out_count_10m", "f.out_count_{N}m"),
        ("f.out_count_15m", "f.out_count_{N}m"),
        ("f.out_count_20m", "f.out_count_{N}m"),
        ("f.out_count_25m", "f.out_count_{N}m"),
        ("f.out_count_30m", "f.out_count_{N}m"),
        ("f.out_sum_15m", "f.out_sum_{N}m"),
        ("f.out_sum_30m", "f.out_sum_{N}m"),
        ("f.out_sum_60m", "f.out_sum_{N}m"),
        ("f.out_sum_90m", "f.out_sum_{N}m"),
    ],
)
def test_parameterized_feature_windows_are_defined(keyword, template):
    assert keyword in ALL_KEYWORDS
    assert expand_parameterized_feature(keyword) == keyword
    assert template in PARAMETERIZED_FEATURES


@pytest.mark.parametrize(
    "keyword",
    [
        "f.failed_logins_35m",  # not a defined window
        "f.out_count_35m",
        "f.out_sum_45m",
        "f.failed_logins_m",
        "f.failed_logins_045m",
    ],
)
def test_undefined_feature_windows_are_not_keywords(keyword):
    assert keyword not in ALL_KEYWORDS
    assert expand_parameterized_feature(keyword) is None


def test_the_two_extra_counting_features_are_present():
    # The table lists `f.out_cnt_60m` and `f.out_sum_30m_inc` alongside the
    # parameterized families; both must exist verbatim.
    assert "f.out_cnt_60m" in FEATURES
    assert "f.out_sum_30m_inc" in FEATURES


# ---------------------------------------------------------------------------
# Keyword catalog — Outcome words
# ---------------------------------------------------------------------------


def test_decisions_and_reason_codes_match_the_table():
    assert DECISIONS == {"APPROVE", "HOLD", "DECLINE"}
    assert REASON_CODES == {
        "ACCOUNT_TAKEOVER",
        "MULE_ACTIVITY",
        "SOCIAL_ENGINEERING_SCAM",
        "CARD_TESTING",
        "DORMANT_REACTIVATION",
        "NONE",
    }


@pytest.mark.parametrize(
    ("keyword", "phrase"),
    [
        ("APPROVE", "approve"),
        ("HOLD", "hold"),
        ("DECLINE", "decline"),
        ("ACCOUNT_TAKEOVER", "account takeover"),
        ("MULE_ACTIVITY", "mule activity"),
        ("SOCIAL_ENGINEERING_SCAM", "social engineering scam"),
        ("CARD_TESTING", "card testing"),
        ("DORMANT_REACTIVATION", "dormant reactivation"),
        ("NONE", "no fraud reason"),
        ("freeze", "freeze the account"),
        ("stop", "don't check any further rules"),
        ("continue", "keep checking the rest"),
    ],
)
def test_outcome_words_are_transcribed_verbatim(keyword, phrase):
    assert OUTCOME_WORDS[keyword] == phrase


# ---------------------------------------------------------------------------
# Keyword catalog — Lookups
# ---------------------------------------------------------------------------


def test_is_known_keyword_classifies_each_namespace():
    assert is_known_keyword("event.amount")
    assert is_known_keyword("txn.hour")
    assert is_known_keyword("f.out_count_10m")
    assert not is_known_keyword("event.nonexistent")
    assert not is_known_keyword("f.nonexistent")
    assert not is_known_keyword("txn.day_of_week")


def test_namespace_predicates_are_mutually_exclusive():
    assert is_event_field("event.amount")
    assert not is_builtin_fact("event.amount")
    assert is_builtin_fact("txn.hour")
    assert not is_feature("txn.hour")
    assert is_feature("f.out_count_10m")
    assert not is_event_field("f.out_count_10m")


def test_unknown_keywords_are_never_invented():
    # Rule Language §1.6 item 5: anything the table does not define is a
    # missing fact. The catalog must not silently grow extra entries.
    assert "f.txn_count_10m" not in ALL_KEYWORDS
    assert "account.frozen" not in ALL_KEYWORDS
    assert "txn.day_of_week" not in ALL_KEYWORDS
    assert "counterparty.is_confirmed_fraud" not in ALL_KEYWORDS


def test_all_keywords_has_no_duplicates():
    assert len(ALL_KEYWORDS) == len(set(ALL_KEYWORDS))
    # 36 event fields + 8 built-in facts + 49 features.
    assert len(ALL_KEYWORDS) == 93


# ---------------------------------------------------------------------------
# Keyword catalog — Event field resolution
# ---------------------------------------------------------------------------


def test_event_field_path_splits_the_dotted_path():
    assert event_field_path("event.counterparty.account_id") == (
        "counterparty",
        "account_id",
    )
    assert event_field_path("event.amount") == ("amount",)
    assert event_field_path("txn.hour") is None


def test_resolve_event_field_reads_a_nested_path():
    event = {"counterparty": {"account_id": "X-771", "bank": "Eastern Bank"}}
    assert resolve_event_field("event.counterparty.account_id", event) == "X-771"
    assert resolve_event_field("event.counterparty.bank", event) == "Eastern Bank"


def test_resolve_event_field_treats_absent_and_null_as_missing():
    event = {"counterparty": {"account_id": None}}
    assert resolve_event_field("event.counterparty.account_id", event) is None
    assert resolve_event_field("event.counterparty.bank", event) is None
    assert resolve_event_field("event.amount", event) is None


def test_resolve_event_field_treats_empty_string_as_present():
    # Rule Language §1.5: "An empty string '' is present."
    event = {"memo": ""}
    assert resolve_event_field("event.memo", event) == ""


def test_resolve_event_field_cannot_address_array_elements():
    # "Array elements cannot be addressed." A path that tries to descend INTO
    # a list resolves to nothing, and there is no index syntax.
    event = {"merchant": {"id": "M1", "category": ["GROCERY", "RETAIL"]}}
    assert resolve_event_field("event.merchant.category", event) == [
        "GROCERY",
        "RETAIL",
    ]
    # Descending into a list element is not a valid path.
    assert resolve_event_field("event.merchant.category.0", event) is None
    assert resolve_event_field("event.merchant.category.0", event) is None


def test_resolve_event_field_returns_none_for_a_non_event_keyword():
    assert resolve_event_field("txn.hour", {"txn": {"hour": 1}}) is None


# ---------------------------------------------------------------------------
# AST — Construction and serialisation
# ---------------------------------------------------------------------------


def _r_ato_02_ast() -> AllCondition:
    """The R-ATO-02 AST published in Rule Language §1.7."""
    return AllCondition(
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


def test_fact_condition_serialises_to_the_rule_language_leaf_shape():
    leaf = FactCondition("txn.hour", "lt", 6)
    assert leaf.to_dict() == {"fact": "txn.hour", "op": "lt", "value": 6}


def test_group_conditions_serialise_to_the_rule_language_group_shapes():
    assert AllCondition((FactCondition("a", "eq", 1),)).to_dict() == {
        "all": [{"fact": "a", "op": "eq", "value": 1}]
    }
    assert AnyCondition((FactCondition("a", "eq", 1),)).to_dict() == {
        "any": [{"fact": "a", "op": "eq", "value": 1}]
    }
    assert NotCondition(FactCondition("a", "eq", 1)).to_dict() == {
        "not": {"fact": "a", "op": "eq", "value": 1}
    }


def test_a_condition_round_trips_through_its_dict_form():
    original = _r_ato_02_ast()
    rebuilt = condition_from_dict(original.to_dict())
    assert rebuilt == original


def test_a_compiled_rule_round_trips_through_its_dict_form():
    rule = CompiledRule(
        id="R-ATO-02",
        when=_r_ato_02_ast(),
        then=OutcomeAction(Decision.DECLINE, "ACCOUNT_TAKEOVER", freeze=True),
        stop=True,
        priority=10,
    )
    rebuilt = rule_from_dict(rule.to_dict())
    assert rebuilt == rule
    assert rebuilt.then.decision is Decision.DECLINE
    assert rebuilt.then.freeze is True
    assert rebuilt.stop is True


def test_collect_facts_gathers_every_keyword_in_a_subtree():
    facts = _r_ato_02_ast().collect_facts()
    assert facts == {
        "f.mins_since_sim_swap",
        "counterparty.is_new",
        "event.amount",
        "f.out_count_10m",
    }


# ---------------------------------------------------------------------------
# AST — Depth
# ---------------------------------------------------------------------------


def test_depth_counts_levels():
    assert depth(FactCondition("a", "eq", 1)) == 1
    assert depth(AllCondition((FactCondition("a", "eq", 1),))) == 2
    assert depth(NotCondition(FactCondition("a", "eq", 1))) == 2
    assert depth(AllCondition((NotCondition(FactCondition("a", "eq", 1)),))) == 3


def test_depth_of_an_empty_group_is_one():
    assert depth(AllCondition(())) == 1
    assert depth(AnyCondition(())) == 1


def test_validate_nesting_accepts_the_documented_maximum():
    # Build a tree exactly MAX_NESTING_DEPTH levels deep.
    node = FactCondition("a", "eq", 1)
    for _ in range(MAX_NESTING_DEPTH - 1):
        node = AllCondition((node,))
    assert validate_nesting(node) == MAX_NESTING_DEPTH


def test_validate_nesting_rejects_a_deeper_tree():
    node = FactCondition("a", "eq", 1)
    for _ in range(MAX_NESTING_DEPTH):
        node = AllCondition((node,))
    with pytest.raises(AstValidationError):
        validate_nesting(node)


# ---------------------------------------------------------------------------
# AST — Validation
# ---------------------------------------------------------------------------


def test_outcome_action_rejects_an_unknown_decision():
    with pytest.raises(AstValidationError):
        OutcomeAction("MAYBE", "NONE")  # type: ignore[arg-type]


def test_outcome_action_rejects_an_unknown_reason_code():
    with pytest.raises(AstValidationError):
        OutcomeAction(Decision.DECLINE, "SOMETHING_ELSE")


def test_only_a_decline_rule_may_freeze():
    with pytest.raises(AstValidationError):
        OutcomeAction(Decision.HOLD, "ACCOUNT_TAKEOVER", freeze=True)
    with pytest.raises(AstValidationError):
        OutcomeAction(Decision.APPROVE, "NONE", freeze=True)
    # A DECLINE rule may freeze.
    assert OutcomeAction(Decision.DECLINE, "ACCOUNT_TAKEOVER", freeze=True).freeze


def test_compiled_rule_requires_an_id_and_an_integer_priority():
    with pytest.raises(AstValidationError):
        CompiledRule(id="", when=FactCondition("a", "eq", 1), then=OutcomeAction(Decision.HOLD, "NONE"))
    with pytest.raises(AstValidationError):
        CompiledRule(
            id="R-1",
            when=FactCondition("a", "eq", 1),
            then=OutcomeAction(Decision.HOLD, "NONE"),
            priority=True,
        )


def test_condition_from_dict_rejects_an_unrecognised_shape():
    with pytest.raises(AstValidationError):
        condition_from_dict({"maybe": []})


def test_condition_from_dict_rejects_a_leaf_without_an_operator():
    with pytest.raises(AstValidationError):
        condition_from_dict({"fact": "a", "value": 1})


def test_rule_from_dict_requires_the_core_keys():
    with pytest.raises(AstValidationError):
        rule_from_dict({"when": {"fact": "a", "op": "eq", "value": 1}})


# ---------------------------------------------------------------------------
# AST — Sort order
# ---------------------------------------------------------------------------


def test_rules_sort_by_priority_then_id_in_code_point_order():
    rule = lambda rid, pri: CompiledRule(  # noqa: E731
        id=rid,
        when=FactCondition("a", "eq", 1),
        then=OutcomeAction(Decision.HOLD, "NONE"),
        priority=pri,
    )
    rules = [rule("R-100", 10), rule("R-2", 10), rule("R-10", 5)]
    ordered = sorted(rules, key=lambda r: r.sort_key)
    # Plain str comparison: "R-100" < "R-2" because '1' < '2'.
    assert [r.id for r in ordered] == ["R-10", "R-100", "R-2"]
