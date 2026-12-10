"""Unit tests for feature_extractor: built-in facts, windows, include/exclude."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.contracts import (  # noqa: E402
    WINDOW_FEATURES_EXCLUDING_CURRENT,
    WINDOW_FEATURES_INCLUDING_CURRENT,
    ExtractionContext,
    SessionHistoryItem,
)
from app.core.feature_extractor import compute_facts  # noqa: E402

DHAKA = timezone(timedelta(hours=6))
NOW = datetime(2027, 3, 14, 23, 30, 0, tzinfo=DHAKA)


def _hist(seq, minutes_ago, amount=100.0, type="TRANSFER", acct="A1", cp="CP1", device="D1"):
    return SessionHistoryItem(
        seq=seq, type=type, ts=NOW - timedelta(minutes=minutes_ago), amount=amount,
        account_id=acct, counterparty_account_id=cp, device_id=device,
    )


def _ctx(history=(), **event_kw):
    event = {"type": "TRANSFER", "amount": 500.0, "account_id": "A1", "ts": NOW,
             "counterparty": {"account_id": "CP1"}, "device_id": "D1"}
    event.update(event_kw)
    return ExtractionContext(event=event, history=tuple(history), balance=1000.0, now=NOW)


def test_returns_only_requested_keys():
    facts = compute_facts(_ctx(), None, {"account.balance", "txn.hour"})
    assert set(facts) == {"account.balance", "txn.hour"}


def test_txn_hour_is_dhaka_even_for_utc_timestamp():
    utc_ts = datetime(2027, 3, 14, 18, 30, tzinfo=timezone.utc)  # 00:30 Dhaka
    ctx = ExtractionContext(event={"ts": utc_ts, "type": "TRANSFER", "amount": 1}, now=utc_ts)
    assert compute_facts(ctx, None, {"txn.hour"}) == {"txn.hour": 0}


def test_event_keys_never_echoed():
    assert compute_facts(_ctx(), None, {"event.type", "account.balance"}) == {"account.balance": 1000.0}


def test_missing_baseline_omits_pct_fact_instead_of_zero():
    assert "txn.amount_pct_of_monthly_avg" not in compute_facts(
        _ctx(), None, {"txn.amount_pct_of_monthly_avg"})


def test_window_endpoints_inclusive():
    hist = [_hist(1, 10), _hist(2, 10.01)]  # exactly 10m ago is in; just beyond is out
    assert compute_facts(_ctx(hist), None, {"f.txn_count_10m"})["f.txn_count_10m"] == 1


def test_excluding_feature_ignores_current_event():
    assert compute_facts(_ctx([_hist(1, 5)]), None, {"f.out_sum_30m"})["f.out_sum_30m"] == 100.0


def test_including_feature_counts_current_event():
    assert compute_facts(_ctx([_hist(1, 5)]), None, {"f.out_sum_30m_inc"})["f.out_sum_30m_inc"] == 600.0


def test_future_history_not_counted():
    future = SessionHistoryItem(seq=1, type="TRANSFER", ts=NOW + timedelta(minutes=1), amount=999.0)
    assert compute_facts(_ctx([future]), None, {"f.out_sum_30m"})["f.out_sum_30m"] == 0.0


def test_include_exclude_sets_partition_known_features():
    from app.core.feature_extractor import _WINDOW_FEATURES
    both = WINDOW_FEATURES_INCLUDING_CURRENT | WINDOW_FEATURES_EXCLUDING_CURRENT
    assert not (WINDOW_FEATURES_INCLUDING_CURRENT & WINDOW_FEATURES_EXCLUDING_CURRENT)
    assert both == set(_WINDOW_FEATURES)
