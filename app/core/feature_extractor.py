"""
Night Watch — Feature Extraction.

Pure, side-effect-free computation of facts and sliding-window features for a
single money event.

Contract summary
----------------
1. The extractor FIRST inspects the active `CompiledRuleset` to determine
   `required_facts` — the keywords referenced by ENABLED rules only. Nothing
   outside that set is computed.
2. `event.*` keywords are resolvable during evaluation (the rule engine may
   reference them) but are NEVER echoed into the response `facts` payload.
3. A fact that is missing or null is represented by the key being ABSENT from
   the returned dict. A fact whose value is legitimately `0`, `0.0`, `False`
   or `""` IS present with that value. This distinction is load-bearing:
   `is_missing` must be able to tell the two apart.
4. Window semantics: window is `[t - W, t]` with BOTH endpoints inclusive.
   Features listed in `WINDOW_FEATURES_INCLUDING_CURRENT` additionally count
   the current event; all other `f.*` features exclude it.

Dependency direction: `feature_extractor` imports only from `contracts`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping

from .contracts import (
    BUILTIN_FACT_KEYS,
    FEATURE_KEY_PREFIX,
    WINDOW_FEATURES_EXCLUDING_CURRENT,
    WINDOW_FEATURES_INCLUDING_CURRENT,
    CompiledRuleset,
    ExtractionContext,
    SessionHistoryItem,
)

__all__ = [
    "compute_facts",
    "collect_required_facts",
    "resolve_event_fact",
    "FeatureExtractionError",
]

#: Bangladesh Standard Time is a fixed UTC+6 offset with no DST.
DHAKA_TZ = timezone(timedelta(hours=6))


class FeatureExtractionError(RuntimeError):
    """Raised when the extractor cannot honour its contract.

    Raised only for programmer errors (a malformed context), never for a fact
    that is merely absent — an absent fact is a normal, expected outcome.
    """


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def collect_required_facts(ruleset: CompiledRuleset) -> frozenset[str]:
    """Return every fact keyword referenced by ENABLED rules in `ruleset`.

    Disabled rules contribute nothing: their keywords are neither computed nor
    exposed, which keeps the response `facts` payload minimal and prevents
    disabled-rule internals from leaking to clients.

    Args:
        ruleset: The active compiled ruleset.

    Returns:
        A frozen set of fact keywords. May be empty when no rule is enabled.
    """
    return ruleset.required_facts_for_enabled()


def compute_facts(
    context: ExtractionContext,
    ruleset: CompiledRuleset,
    required_facts: frozenset[str] | set[str] | None = None,
) -> dict[str, Any]:
    """Compute the facts and features required by the active ruleset.

    Args:
        context: The immutable extraction context: current event, session
            history, current balance, confirmed fraud payees, baselines.
        ruleset: The active compiled ruleset. Used to derive `required_facts`
            when `required_facts` is not supplied explicitly.
        required_facts: Optional override for the keyword set. When omitted,
            it is derived from `ruleset` (enabled rules only). Supplying it
            explicitly is useful for tests and for callers that want to pass
            the set they already computed via `collect_required_facts`.

    Returns:
        A dict mapping keyword -> value for every requested keyword that has a
        DEFINED value in the §2 Keyword Table. Keywords that are missing,
        null or inapplicable are OMITTED (not set to ``None``), so callers can
        use `"key" in facts` to distinguish "not applicable" from a genuine
        `0` / `False` / `""` value.

        The returned keys never include `event.*` keywords, even when a rule
        references them: `event.*` values are resolved on demand during rule
        evaluation by `rule_engine.resolve_event_fact`.

    Raises:
        FeatureExtractionError: If `context.event` lacks a usable timestamp,
            or if `required_facts` contains a keyword outside the §2 Keyword
            Table.
    """
    required = (
        collect_required_facts(ruleset) if required_facts is None else frozenset(required_facts)
    )
    if not required:
        return {}

    now = context.effective_now
    if now.tzinfo is None:
        raise FeatureExtractionError("ExtractionContext timestamps must be tz-aware")

    # `event.*` keywords are resolvable by the rule engine but are never
    # extracted and never returned, so they are excluded from the extraction
    # requirement set rather than treated as an error.
    extractable = {
        key
        for key in required
        if not key.startswith("event.")
    }
    unknown = {
        key
        for key in extractable
        if not key.startswith(FEATURE_KEY_PREFIX) and key not in BUILTIN_FACT_KEYS
    }
    if unknown:
        raise FeatureExtractionError(
            f"Unknown fact keywords requested: {sorted(unknown)}"
        )

    facts: dict[str, Any] = {}

    for key in sorted(extractable):
        if key.startswith(FEATURE_KEY_PREFIX):
            value = _compute_window_feature(key, context, now)
        else:
            value = _compute_builtin_fact(key, context, now)
        # `None` means "missing / inapplicable" -> omit the key entirely.
        if value is not None:
            facts[key] = value

    return facts


def resolve_event_fact(
    key: str, context: ExtractionContext
) -> Any:
    """Resolve an `event.*` keyword against the current event payload.

    Called by the rule engine during condition evaluation. `event.*` facts are
    readable by rules but are excluded from the response `facts` payload.

    Supported `event.*` keys (mirroring the validated wire schema):
        event.type, event.amount, event.rail, event.entry_mode, event.segment,
        event.account_id, event.device_id, event.geo.country,
        event.counterparty.account_id, event.counterparty.first_seen,
        event.memo, event.ts

    Args:
        key: The full keyword, e.g. ``"event.counterparty.account_id"``.
        context: The extraction context.

    Returns:
        The resolved value, or ``None`` when the path is absent or null.

    Raises:
        FeatureExtractionError: If `key` is not an `event.*` keyword.
    """
    if not key.startswith("event."):
        raise FeatureExtractionError(f"Not an event keyword: {key!r}")

    event = context.event
    parts = key.split(".")
    # `event` -> `counterparty` -> `account_id` style nested lookup.
    node: Any = event
    for part in parts[1:]:
        if not isinstance(node, Mapping):
            return None
        node = node.get(part)
        if node is None:
            return None
    return node


# ---------------------------------------------------------------------------
# Built-in facts
# ---------------------------------------------------------------------------


def _compute_builtin_fact(
    key: str, context: ExtractionContext, now: datetime
) -> Any:
    """Compute a single built-in fact. Returns ``None`` when unavailable."""
    event = context.event

    if key == "account.balance":
        return float(context.balance)

    if key == "account.frozen":
        account = event.get("account")
        if isinstance(account, Mapping) and "frozen" in account:
            return bool(account["frozen"])
        # `account.frozen` is authoritative in session state, not the payload;
        # when the event does not carry it, the fact is missing.
        return None

    if key == "account.is_new":
        # The account is "new" when it has no prior successful money event.
        return not any(
            item.type in ("TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY")
            for item in context.history
        )

    if key == "txn.hour":
        # Dhaka local hour, UTC+6, regardless of the event's own offset.
        return now.astimezone(DHAKA_TZ).hour

    if key == "txn.day_of_week":
        # 0 = Monday ... 6 = Sunday, in Dhaka local time.
        return now.astimezone(DHAKA_TZ).weekday()

    if key == "txn.amount":
        amount = event.get("amount")
        return float(amount) if isinstance(amount, (int, float)) and not isinstance(
            amount, bool
        ) else None

    if key == "txn.amount_pct_of_monthly_avg":
        amount = event.get("amount")
        if not isinstance(amount, (int, float)) or isinstance(amount, bool):
            return None
        baseline = context.monthly_avg_amount
        if baseline is None:
            baseline = _derive_monthly_average(context, now)
        if baseline is None or baseline <= 0:
            # Missing baseline -> the fact is missing, NOT 0.
            return None
        return round(float(amount) / float(baseline), 6)

    if key == "txn.geo_is_home":
        home_codes = set(context.home_geo_codes)
        if context.home_country:
            home_codes.add(context.home_country)
        if not home_codes:
            return None
        country = context.geo_country or _event_geo_country(event)
        if country is None:
            return None
        return country in home_codes

    if key == "txn.geo_country":
        country = context.geo_country or _event_geo_country(event)
        return country

    if key.startswith("counterparty."):
        return _compute_counterparty_fact(key, context, now, event)

    if key == "device.is_new":
        device_id = event.get("device_id")
        if device_id is None:
            return None
        return not any(item.device_id == device_id for item in context.history)

    if key == "device.id":
        return event.get("device_id")

    if key == "session.event_count":
        return len(context.history)

    if key == "session.amount_sum_1h":
        total = 0.0
        for item in context.history:
            if item.is_money_out and _in_window(item.ts, now, timedelta(hours=1)):
                total += float(item.amount or 0.0)
        return total

    return None


def _compute_counterparty_fact(
    key: str, context: ExtractionContext, now: datetime, event: Mapping[str, Any]
) -> Any:
    """Compute a ``counterparty.*`` fact."""
    counterparty = event.get("counterparty")
    cp_account_id = counterparty.get("account_id") if isinstance(counterparty, Mapping) else None

    if key == "counterparty.account_id":
        return cp_account_id

    if key == "counterparty.is_confirmed_fraud":
        if cp_account_id is None:
            return None
        return cp_account_id in context.confirmed_fraud_payees

    if key == "counterparty.first_seen_days_ago":
        first_seen = (
            counterparty.get("first_seen")
            if isinstance(counterparty, Mapping)
            else None
        )
        if not isinstance(first_seen, datetime):
            return None
        if first_seen.tzinfo is None:
            first_seen = first_seen.replace(tzinfo=now.tzinfo)
        delta_days = (now - first_seen).total_seconds() / 86400.0
        return max(0, int(delta_days))

    if key == "counterparty.is_new":
        if cp_account_id is None:
            return None
        return not any(
            item.counterparty_account_id == cp_account_id for item in context.history
        )

    if key == "counterparty.is_self":
        if cp_account_id is None:
            return None
        # Self-transfer means the counterparty is the originating account.
        return cp_account_id == event.get("account_id")

    if key == "counterparty.rail":
        return counterparty.get("rail") if isinstance(counterparty, Mapping) else None

    return None


# ---------------------------------------------------------------------------
# Sliding-window features
# ---------------------------------------------------------------------------


def _compute_window_feature(
    key: str, context: ExtractionContext, now: datetime
) -> Any:
    """Compute a sliding-window feature ``f.*``.

    Returns ``None`` when the feature has no defined value for this event
    (for example, a rail-specific feature on an unrelated event type).
    """
    spec = _WINDOW_FEATURES.get(key)
    if spec is None:
        return None

    window = spec.window
    include_current = key in WINDOW_FEATURES_INCLUDING_CURRENT

    items = [
        item
        for item in context.history
        if _in_window(item.ts, now, window)
    ]
    current = _current_as_history_item(context, now)
    if include_current and current is not None:
        items = items + [current]

    return spec.compute(items, context, now)


def _in_window(ts: datetime, now: datetime, window: timedelta) -> bool:
    """Inclusive window test: ``now - W <= ts <= now``."""
    return (now - window) <= ts <= now


def _current_as_history_item(
    context: ExtractionContext, now: datetime
) -> SessionHistoryItem | None:
    """Project the current event onto a `SessionHistoryItem` shape.

    The current event is not yet in `history`; this adapter lets features that
    include the current event treat it uniformly with history entries.
    """
    event = context.event
    counterparty = event.get("counterparty")
    cp_account_id = counterparty.get("account_id") if isinstance(counterparty, Mapping) else None
    first_seen = counterparty.get("first_seen") if isinstance(counterparty, Mapping) else None
    amount = event.get("amount")
    return SessionHistoryItem(
        seq=-1,
        type=str(event.get("type", "")),
        ts=now,
        amount=float(amount) if isinstance(amount, (int, float)) and not isinstance(amount, bool) else None,
        account_id=event.get("account_id"),
        counterparty_account_id=cp_account_id,
        rail=event.get("rail"),
        entry_mode=event.get("entry_mode"),
        segment=event.get("segment"),
        device_id=event.get("device_id"),
        counterparty_first_seen=first_seen if isinstance(first_seen, datetime) else None,
        raw=event,
    )


def _derive_monthly_average(context: ExtractionContext, now: datetime) -> float | None:
    """Derive a monthly baseline from history when one is not supplied.

    Returns ``None`` when there is not enough history, so the derived fact is
    missing rather than zero.
    """
    window = timedelta(days=context.monthly_avg_window_days)
    amounts = [
        float(item.amount)
        for item in context.history
        if item.is_money_out
        and item.amount is not None
        and _in_window(item.ts, now, window)
    ]
    if not amounts:
        return None
    return sum(amounts) / len(amounts)


def _event_geo_country(event: Mapping[str, Any]) -> str | None:
    """Extract the geo country code from the event payload."""
    geo = event.get("geo")
    if isinstance(geo, Mapping):
        country = geo.get("country")
        return country if isinstance(country, str) else None
    return None


# ---------------------------------------------------------------------------
# Feature implementations
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _FeatureSpec:
    """Declarative description of one window feature."""

    window: timedelta
    compute: Callable[[list[SessionHistoryItem], ExtractionContext, datetime], Any]


def _count_money_out(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> int:
    return sum(1 for item in items if item.is_money_out)


def _sum_money_out(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> float:
    return round(sum(float(item.amount or 0.0) for item in items if item.is_money_out), 6)


def _max_money_out(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> float:
    amounts = [float(item.amount or 0.0) for item in items if item.is_money_out]
    return round(max(amounts), 6) if amounts else 0.0


def _distinct_counterparties(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> int:
    return len({item.counterparty_account_id for item in items
                if item.is_money_out and item.counterparty_account_id})


def _new_counterparties(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> int:
    """Count distinct money-out counterparties first seen inside the window."""
    seen_before = {
        item.counterparty_account_id
        for item in context.history
        if item.is_money_out
        and item.counterparty_account_id
        and not _in_window(item.ts, now, _WINDOW_FEATURES["f.new_cp_count_24h"].window)
    }
    return len(
        {
            item.counterparty_account_id
            for item in items
            if item.is_money_out
            and item.counterparty_account_id
            and item.counterparty_account_id not in seen_before
        }
    )


def _counterparty_of_current(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> str | None:
    counterparty = context.event.get("counterparty")
    if isinstance(counterparty, Mapping):
        value = counterparty.get("account_id")
        return value if isinstance(value, str) else None
    return None


def _senders_to_current_counterparty(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> int:
    target = _counterparty_of_current(items, context, now)
    if target is None:
        return None  # type: ignore[return-value]
    return sum(
        1
        for item in items
        if item.is_money_out and item.counterparty_account_id == target
    )


def _distinct_senders(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> int:
    return len({item.account_id for item in items if item.is_money_out and item.account_id})


def _count_card_txns(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> int:
    return sum(1 for item in items if item.type == "CARD_TXN")


def _max_card_txn(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> float:
    amounts = [float(item.amount or 0.0) for item in items if item.type == "CARD_TXN"]
    return round(max(amounts), 6) if amounts else 0.0


def _count_type(
    event_type: str,
) -> Callable[[list[SessionHistoryItem], ExtractionContext, datetime], int]:
    def _count(
        items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
    ) -> int:
        return sum(1 for item in items if item.type == event_type)

    return _count


def _agents_count(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> int:
    """Distinct devices used by money-out events in the window."""
    return len({item.device_id for item in items if item.is_money_out and item.device_id})


def _night_ratio(
    items: list[SessionHistoryItem], context: ExtractionContext, now: datetime
) -> float:
    """Fraction of window money-out events that occurred between 00:00-05:59
    Dhaka local time."""
    money_out = [item for item in items if item.is_money_out]
    if not money_out:
        return 0.0
    night = sum(1 for item in money_out if item.ts.astimezone(DHAKA_TZ).hour < 6)
    return round(night / len(money_out), 6)


_WINDOW_FEATURES: dict[str, _FeatureSpec] = {
    "f.txn_count_10m": _FeatureSpec(timedelta(minutes=10), _count_money_out),
    "f.txn_count_1h": _FeatureSpec(timedelta(hours=1), _count_money_out),
    "f.out_sum_30m": _FeatureSpec(timedelta(minutes=30), _sum_money_out),
    "f.out_sum_30m_inc": _FeatureSpec(timedelta(minutes=30), _sum_money_out),
    "f.out_sum_24h": _FeatureSpec(timedelta(hours=24), _sum_money_out),
    "f.max_out_24h": _FeatureSpec(timedelta(hours=24), _max_money_out),
    "f.distinct_cp_1h": _FeatureSpec(timedelta(hours=1), _distinct_counterparties),
    "f.distinct_cp_24h": _FeatureSpec(timedelta(hours=24), _distinct_counterparties),
    "f.new_cp_count_24h": _FeatureSpec(timedelta(hours=24), _new_counterparties),
    "f.senders_15m": _FeatureSpec(timedelta(minutes=15), _distinct_senders),
    "f.senders_60m": _FeatureSpec(timedelta(hours=1), _distinct_senders),
    "f.senders_1h": _FeatureSpec(timedelta(hours=1), _distinct_senders),
    "f.senders_to_cp_60m": _FeatureSpec(timedelta(hours=1), _senders_to_current_counterparty),
    "f.cp_senders_30m": _FeatureSpec(timedelta(minutes=30), _distinct_senders),
    "f.card_count_24h": _FeatureSpec(timedelta(hours=24), _count_card_txns),
    "f.card_max_120m": _FeatureSpec(timedelta(minutes=120), _max_card_txn),
    "f.agents_90m": _FeatureSpec(timedelta(minutes=90), _agents_count),
    "f.failed_auth_count_15m": _FeatureSpec(
        timedelta(minutes=15), _count_type("PASSWORD_RESET")
    ),
    "f.failed_auth_count_1h": _FeatureSpec(
        timedelta(hours=1), _count_type("PASSWORD_RESET")
    ),
    "f.sim_swap_24h": _FeatureSpec(timedelta(hours=24), _count_type("SIM_SWAP")),
    "f.device_change_24h": _FeatureSpec(
        timedelta(hours=24), _count_type("DEVICE_CHANGE")
    ),
    "f.password_reset_24h": _FeatureSpec(
        timedelta(hours=24), _count_type("PASSWORD_RESET")
    ),
    "f.beneficiary_add_24h": _FeatureSpec(
        timedelta(hours=24), _count_type("BENEFICIARY_ADD")
    ),
    "f.night_ratio_24h": _FeatureSpec(timedelta(hours=24), _night_ratio),
}
