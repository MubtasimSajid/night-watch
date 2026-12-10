"""
Night Watch — Keyword Catalog.

The single source of truth for every keyword a rule may use. Transcribed
verbatim from *Night Watch Rule Language* §2 "Keyword Table" (pages 9-15).

Rules of the catalog (Rule Language §1.5-§1.7)
----------------------------------------------
1. A leaf's fact is a keyword of this table, or one of three kinds. Anything
   else counts as MISSING (Rule Language §1.5).
2. A rule may only use what this table defines. A rule that mentions something
   the table does not define (a risk score, a count over a window the table
   does not have) reads a MISSING fact. Never compute it yourself
   (Rule Language §1.6, item 5).
3. "There are no other features, and a ruleset cannot declare its own"
   (Rule Language §1.6). This module is therefore closed: if a keyword is not
   listed here, it does not exist.

Keyword kinds
-------------
* **Event fields** — ``event.<path>`` — read from the CURRENT event by dotted
  path. A path absent from the event, or whose value is null, is MISSING. An
  empty string ``""`` is PRESENT. Array elements cannot be addressed.
* **Built-in facts** — ``account.balance``, ``txn.hour``, ... — computed by
  `feature_extractor` from session state.
* **Features** — ``f.<name>`` — computed by `feature_extractor` from the
  night's history.

Dependency direction: `keywords` imports nothing from Night Watch.
"""

from __future__ import annotations

from typing import Mapping

__all__ = [
    "EVENT_TYPES",
    "ENVELOPE_EVENT_TYPES",
    "EVENT_FIELDS",
    "BUILTIN_FACTS",
    "FEATURES",
    "PARAMETERIZED_FEATURES",
    "DECISIONS",
    "REASON_CODES",
    "OUTCOME_WORDS",
    "ALL_KEYWORDS",
    "EVENT_FIELD_PATHS",
    "is_known_keyword",
    "is_event_field",
    "is_builtin_fact",
    "is_feature",
    "event_field_path",
    "resolve_event_field",
    "expand_parameterized_feature",
]


# ---------------------------------------------------------------------------
# Event types (Rule Language §2, "Event types")
# ---------------------------------------------------------------------------

#: The event types a rule may name. These are NOT `event.*` paths: the rule
#: language never exposes an event type as a keyword, only through
#: ``event.type`` and the plain-name vocabulary the compiler matches.
EVENT_TYPES: frozenset[str] = frozenset(
    {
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
)

#: Session/envelope event types. They carry the ruleset or close the night
#: and are never evaluated against the rule engine's money-out pipeline, but
#: they are valid `type` values on the wire.
ENVELOPE_EVENT_TYPES: frozenset[str] = frozenset(
    {"SESSION_START", "RULES_UPDATE", "SESSION_END"}
)


# ---------------------------------------------------------------------------
# Event fields (Rule Language §2, "Event fields")
# ---------------------------------------------------------------------------

#: Every ``event.<path>`` keyword, with the plain name the desk uses for it.
#: The path is the dotted path into the current event payload.
EVENT_FIELDS: Mapping[str, str] = {
    "event.type": "event type",
    "event.amount": "the amount in whole Taka (money events)",
    "event.account_id": "the customer's own account at the bank (money events)",
    "event.customer.id": "the customer",
    "event.customer.segment": "the customer segment",
    "event.customer.age_band": "the customer's age band",
    "event.customer.account_age_days": "days since the account was opened",
    "event.customer.last_active_days": "days since the customer was last active",
    "event.customer.avg_monthly_out": "the customer's average monthly outgoing amount",
    "event.customer.home_geo": "the customer's usual city or district",
    "event.geo": "where this event was made",
    "event.device_id": "the device used",
    "event.rail": "the transfer rail",
    "event.memo": "free text written on a transfer or MFS cash-out",
    "event.counterparty.account_id": "the payee's account (transfer)",
    "event.counterparty.bank": "the payee's bank (transfer)",
    "event.counterparty.name": "the payee's name (transfer)",
    "event.counterparty.first_seen": "the date this customer first paid this payee",
    "event.agent_id": "the MFS agent who paid the cash out",
    "event.card_id": "the card used (card payment)",
    "event.merchant.id": "the merchant (card payment)",
    "event.merchant.category": "what the merchant sells",
    "event.merchant.country": "the merchant's country",
    "event.entry_mode": "how the card was used",
    "event.biller_category": "what kind of bill",
    "event.source": "who paid the salary (salary credit)",
    "event.source_country": "where the remittance came from",
    "event.success": "whether the login worked (login)",
    "event.old_device_id": "the device before the change (device change)",
    "event.new_device_id": "the device after the change (device change)",
    "event.method": "how the password was reset",
    "event.beneficiary.account_id": "the account saved as a payee",
    "event.beneficiary.bank": "the saved payee's bank",
    "event.beneficiary.name": "the saved payee's name",
    "event.ref_seq": "the seq of the earlier event the verdict is about",
    "event.verdict": "FRAUD or LEGIT (analyst verdict)",
}


# ---------------------------------------------------------------------------
# Built-in facts (Rule Language §2, "Built-in facts")
# ---------------------------------------------------------------------------

#: The built-in facts, with the type each one holds. Applicability is
#: documented in the comment: a fact that does not apply to the current event
#: is MISSING, never zero.
BUILTIN_FACTS: Mapping[str, str] = {
    "account.balance": (
        "integer — what the customer could still spend from account_id just "
        "before this event. Money-out events only."
    ),
    "txn.hour": (
        "integer — the hour a clock in Dhaka showed when the event happened, "
        "0-23. Money-out events only."
    ),
    "txn.geo_is_home": (
        "boolean — whether geo is exactly customer.home_geo. Money-out events "
        "that carry a geo; missing on the others."
    ),
    "txn.amount_pct_of_monthly_avg": (
        "integer — floor(amount x 100 / max(1, avg_monthly_out)). "
        "Money-out events only."
    ),
    "counterparty.is_new": (
        "boolean — whether this is a transfer to a payee this customer has "
        "never paid before: first_seen is null. Transfers only; missing on "
        "every other event."
    ),
    "counterparty.first_seen_days": (
        "integer — how many days ago, counted on a calendar in Dhaka, the "
        "customer first paid this payee. Missing if first_seen is null. "
        "Transfers only."
    ),
    "counterparty.confirmed_fraud": (
        "boolean — whether the bank's analysts have confirmed this payee as "
        "a fraudster (a FRAUD verdict on an earlier transfer to it). "
        "Transfers only."
    ),
    "counterparty.mins_since_beneficiary_add": (
        "integer — full minutes that had passed when this event happened, "
        "since this customer last added this payee as a beneficiary "
        "(beneficiary.account_id equal to counterparty.account_id). Missing "
        "if never. Transfers only."
    ),
}


# ---------------------------------------------------------------------------
# Features (Rule Language §2, "Features")
# ---------------------------------------------------------------------------

#: The fixed-window features. Each value documents what is counted, the
#: window, and whether the current event counts.
FEATURES: Mapping[str, str] = {
    "f.agents_90m": (
        "Number of different values of event.agent_id among the earlier MFS "
        "cash-outs of the same account, in the 90 minutes before this event. "
        "The current event also counts if it qualifies. 0 if none."
    ),
    "f.bills_20m": (
        "Number of earlier bill payments of the same account, in the 20 "
        "minutes before this event. The current event does not count. "
        "0 if none."
    ),
    "f.card_30m": (
        "Number of earlier card payments of the same card, in the 30 minutes "
        "before this event. The current event does not count. 0 if none."
    ),
    "f.card_cnt_5m": (
        "Number of earlier card payments of the same card, in the 5 minutes "
        "before this event. The current event does not count. 0 if none."
    ),
    "f.card_count_10m": (
        "Number of earlier card payments of the same card, in the 10 minutes "
        "before this event. The current event does not count. 0 if none."
    ),
    "f.card_max_120m": (
        "Largest event.amount among the earlier card payments of the same "
        "card, in the 120 minutes before this event. The current event also "
        "counts if it qualifies. Missing if none."
    ),
    "f.card_max_30m": (
        "Largest event.amount among the earlier card payments of the same "
        "card, in the 30 minutes before this event. The current event does "
        "not count. Missing if none."
    ),
    "f.card_txn_15m": (
        "Number of earlier card payments of the same card, in the 15 minutes "
        "before this event. The current event does not count. 0 if none."
    ),
    "f.cash_count_60m": (
        "Number of earlier MFS cash-outs of the same customer, in the 60 "
        "minutes before this event. The current event does not count. "
        "0 if none."
    ),
    "f.cash_max_45m": (
        "Largest event.amount among the earlier MFS cash-outs of the same "
        "account, in the 45 minutes before this event. The current event "
        "does not count. Missing if none."
    ),
    "f.cashouts_10m": (
        "Number of earlier MFS cash-outs of the same account, in the 10 "
        "minutes before this event. The current event does not count. "
        "0 if none."
    ),
    "f.cp_senders_30m": (
        "Number of different values of event.account_id among the earlier "
        "transfers of the same payee account, in the 30 minutes before this "
        "event. The current event also counts if it qualifies. 0 if none."
    ),
    "f.cust_amt_60m": (
        "Sum of event.amount over the earlier transfers or logins of the "
        "same customer, in the 60 minutes before this event; events without "
        "event.amount are skipped. The current event does not count. "
        "0 if none."
    ),
    "f.dev_big_60m": (
        "Number of earlier transfers or MFS cash-outs of the same device "
        "whose event.amount is at least 10000, in the 60 minutes before this "
        "event. The current event does not count. 0 if none."
    ),
    "f.dev_fail_30m": (
        "Number of earlier logins on the same device whose event.success "
        "equals false, in the 30 minutes before this event. The current "
        "event does not count. 0 if none."
    ),
    "f.dev_people_60m": (
        "Number of different values of event.customer.id among the earlier "
        "logins or transfers on the same device, in the 60 minutes before "
        "this event. The current event does not count. 0 if none."
    ),
    "f.devices_60m": (
        "Number of different values of event.device_id among the earlier "
        "logins of the same customer, in the 60 minutes before this event. "
        "The current event does not count. 0 if none."
    ),
    "f.failed_25m": (
        "Number of earlier logins of the same customer whose event.success "
        "equals false, in the 25 minutes before this event. The current "
        "event does not count. 0 if none."
    ),
    "f.last_memo": (
        "The event.memo of the latest earlier transfer of the same account. "
        "Missing if there is none, or if that event has no event.memo."
    ),
    "f.last_out_memo": (
        "The event.memo of the latest earlier transfer or MFS cash-out of "
        "the same account. Missing if there is none, or if that event has "
        "no event.memo."
    ),
    "f.last_reset_method": (
        "The event.method of the latest earlier password reset of the same "
        "customer. Missing if there is none, or if that event has no "
        "event.method."
    ),
    "f.mins_since_device_change": (
        "Whole minutes, rounded down, from the latest earlier device change "
        "of the same customer to this event. Missing if there is none."
    ),
    "f.mins_since_fail": (
        "Whole minutes, rounded down, from the latest earlier login of the "
        "same customer whose event.success equals false to this event. "
        "Missing if there is none."
    ),
    "f.mins_since_login": (
        "Whole minutes, rounded down, from the latest earlier login of the "
        "same customer to this event. Missing if there is none."
    ),
    "f.mins_since_out": (
        "Whole minutes, rounded down, from the latest earlier transfer, MFS "
        "cash-out, card payment or bill payment of the same account to this "
        "event. Missing if there is none."
    ),
    "f.mins_since_reset": (
        "Whole minutes, rounded down, from the latest earlier password reset "
        "of the same customer to this event. Missing if there is none."
    ),
    "f.mins_since_sim_swap": (
        "Whole minutes, rounded down, from the latest earlier SIM swap of "
        "the same customer to this event. Missing if there is none."
    ),
    "f.new_device": (
        "The event.new_device_id of the latest earlier device change of the "
        "same customer. Missing if there is none, or if that event has no "
        "event.new_device_id."
    ),
    "f.out_cnt_60m": (
        "Number of earlier transfers, MFS cash-outs, card payments or bill "
        "payments of the same account, in the 60 minutes before this event. "
        "The current event does not count. 0 if none."
    ),
    "f.out_new_sum_90m": (
        "Sum of event.amount over the earlier transfers of the same account "
        "whose event.counterparty.first_seen is missing or null, in the 90 "
        "minutes before this event; events without event.amount are skipped. "
        "The current event does not count. 0 if none."
    ),
    "f.out_sum_30m_inc": (
        "Sum of event.amount over the earlier transfers, MFS cash-outs, "
        "card payments or bill payments of the same account, in the 30 "
        "minutes before this event; events without event.amount are "
        "skipped. The current event also counts if it qualifies. 0 if none."
    ),
    "f.payers_60m": (
        "Number of different values of event.account_id among the earlier "
        "transfers of the same payee account, in the 60 minutes before this "
        "event. The current event does not count. 0 if none."
    ),
    "f.senders_15m": (
        "Number of different values of event.account_id among the earlier "
        "transfers of the same payee account, in the 15 minutes before this "
        "event. The current event also counts if it qualifies. 0 if none."
    ),
    "f.senders_to_cp_60m": (
        "Number of different values of event.account_id among the earlier "
        "transfers of the same payee account, in the 60 minutes before this "
        "event. The current event also counts if it qualifies. 0 if none."
    ),
    "f.small_card_10m": (
        "Number of earlier card payments of the same card whose event.amount "
        "is at most 100, in the 10 minutes before this event. The current "
        "event does not count. 0 if none."
    ),
    "f.tr_max_60m": (
        "Largest event.amount among the earlier transfers of the same "
        "account, in the 60 minutes before this event. The current event "
        "does not count. Missing if none."
    ),
}


# ---------------------------------------------------------------------------
# Parameterized features (Rule Language §2, "Features")
# ---------------------------------------------------------------------------

#: Features whose name carries a ``{N}`` minute window. Each key maps to the
#: tuple of window lengths the table defines; "no other window is defined".
PARAMETERIZED_FEATURES: Mapping[str, tuple[int, ...]] = {
    "f.failed_logins_{N}m": (20, 30, 45, 60),
    "f.out_count_{N}m": (10, 15, 20, 25, 30),
    "f.out_sum_{N}m": (15, 30, 60, 90),
}


def expand_parameterized_feature(name: str) -> str | None:
    """Expand a parameterized feature keyword into its concrete form.

    ``expand_parameterized_feature("f.failed_logins_45m")`` returns
    ``"f.failed_logins_45m"``; an undefined window such as
    ``"f.failed_logins_35m"`` returns ``None`` (the keyword is missing).

    Args:
        name: A concrete feature keyword, e.g. ``"f.out_count_20m"``.

    Returns:
        The canonical keyword, or ``None`` when the window is not one the
        table defines.
    """
    if name in FEATURES:
        return name
    for template, windows in PARAMETERIZED_FEATURES.items():
        prefix, _, suffix = template.partition("{N}")
        if not name.startswith(prefix) or not name.endswith(suffix):
            continue
        middle = name[len(prefix) : len(name) - len(suffix) or None]
        if not middle.isdigit():
            continue
        # Reject non-canonical spellings such as "045": the window is 45,
        # not the keyword "f.failed_logins_045m".
        if middle != str(int(middle)):
            continue
        if int(middle) in windows:
            return name
    return None


# ---------------------------------------------------------------------------
# Outcome words (Rule Language §2, "Outcome words")
# ---------------------------------------------------------------------------

#: The decisions a rule may reach.
DECISIONS: frozenset[str] = frozenset({"APPROVE", "HOLD", "DECLINE"})

#: The fraud reason codes, plus NONE.
REASON_CODES: frozenset[str] = frozenset(
    {
        "ACCOUNT_TAKEOVER",
        "MULE_ACTIVITY",
        "SOCIAL_ENGINEERING_SCAM",
        "CARD_TESTING",
        "DORMANT_REACTIVATION",
        "NONE",
    }
)

#: How each outcome word is said in English (Rule Language §2, "Outcome
#: words"). The compiler matches these forms; the word itself never varies.
OUTCOME_WORDS: Mapping[str, str] = {
    "APPROVE": "approve",
    "HOLD": "hold",
    "DECLINE": "decline",
    "ACCOUNT_TAKEOVER": "account takeover",
    "MULE_ACTIVITY": "mule activity",
    "SOCIAL_ENGINEERING_SCAM": "social engineering scam",
    "CARD_TESTING": "card testing",
    "DORMANT_REACTIVATION": "dormant reactivation",
    "NONE": "no fraud reason",
    "freeze": "freeze the account",
    "stop": "don't check any further rules",
    "continue": "keep checking the rest",
}


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------

#: Every keyword a rule may use, as a flat set.
ALL_KEYWORDS: frozenset[str] = frozenset(
    set(EVENT_FIELDS)
    | set(BUILTIN_FACTS)
    | set(FEATURES)
    | {
        expanded
        for template, windows in PARAMETERIZED_FEATURES.items()
        for window in windows
        for expanded in (template.replace("{N}", str(window)),)
    }
)


def is_event_field(keyword: str) -> bool:
    """True when `keyword` is an ``event.*`` field path."""
    return keyword in EVENT_FIELDS


def is_builtin_fact(keyword: str) -> bool:
    """True when `keyword` is a built-in fact."""
    return keyword in BUILTIN_FACTS


def is_feature(keyword: str) -> bool:
    """True when `keyword` is a feature, including a parameterized one."""
    return expand_parameterized_feature(keyword) is not None


def is_known_keyword(keyword: str) -> bool:
    """True when `keyword` is defined by the keyword table.

    An undefined keyword reads a MISSING fact (Rule Language §1.6 item 5):
    every operator except ``is_missing`` evaluates it to False.
    """
    return keyword in ALL_KEYWORDS


def event_field_path(keyword: str) -> tuple[str, ...] | None:
    """Return the dotted path segments of an ``event.*`` keyword.

    ``event_field_path("event.counterparty.account_id")`` returns
    ``("counterparty", "account_id")``.

    Args:
        keyword: A candidate keyword.

    Returns:
        The path segments, or ``None`` when the keyword is not an event
        field.
    """
    if keyword not in EVENT_FIELDS:
        return None
    return tuple(keyword.split(".")[1:])


def resolve_event_field(keyword: str, event: Mapping[str, object]) -> object | None:
    """Resolve an ``event.*`` keyword against the current event payload.

    A path that is absent from the event, or whose value is null, is MISSING
    (``None``). An empty string is PRESENT. Array elements cannot be
    addressed: a path that traverses into a list resolves to ``None``.

    Args:
        keyword: The ``event.*`` keyword to resolve.
        event: The current event payload.

    Returns:
        The resolved value, or ``None`` when the fact is missing.
    """
    path = event_field_path(keyword)
    if path is None:
        return None
    node: object = event
    for part in path:
        if not isinstance(node, Mapping):
            return None
        if part not in node:
            return None
        node = node[part]
        if node is None:
            return None
    return node
