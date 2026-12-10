"""Phase 4 end-to-end tests: Night 0 100% parity, compiler & AST rule engine edge cases."""

from __future__ import annotations

import asyncio
import json
import unicodedata
from pathlib import Path

import httpx
import pytest

from app.core.contracts import (
    CompiledCondition,
    CompiledRule,
    CompiledRuleset,
    Decision,
    ExtractionContext,
)
from app.core.feature_extractor import compute_facts
from app.core.rule_engine import apply_operator, evaluate_condition, evaluate_ruleset
from app.main import create_app
from app.session_manager import SessionManager

NIGHT_0_PATH = Path(__file__).resolve().parent.parent / "Night_Watch_Night_0.json"


# ---------------------------------------------------------------------------
# 1. Full Night_Watch_Night_0.json 100% end-to-end parity (real compiler + OOO)
# ---------------------------------------------------------------------------


async def test_night_0_full_end_to_end_100_percent_parity() -> None:
    """Replay Night_Watch_Night_0.json through FastAPI + real compiler + OOO wave [4, 3].

    Verifies 100% field-by-field parity on all 7 deliveries:
    HTTP status, decision, reason_codes, matched_rules, actions, balance_after,
    facts, and exact explanation string.
    """
    doc = json.loads(NIGHT_0_PATH.read_text(encoding="utf-8"))
    deliveries = doc["deliveries"]
    assert len(deliveries) == 7

    manager = SessionManager()
    transport = httpx.ASGITransport(app=create_app(manager))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # seq 1 (SESSION_START with R-1) and seq 2 (failed LOGIN)
        for d in deliveries[:2]:
            resp = await client.post("/decide", json=d["event"])
            assert resp.status_code == d["status"]
            assert resp.json() == d["body"]

        # Out-of-order wave [4, 3]: seq 4 (SIM_SWAP) arrives before seq 3 (failed LOGIN)
        d3, d4 = deliveries[2], deliveries[3]

        async def _send_delayed(ev: dict, delay: float) -> httpx.Response:
            if delay:
                await asyncio.sleep(delay)
            return await client.post("/decide", json=ev)

        r4, r3 = await asyncio.gather(
            _send_delayed(d4["event"], 0.0),
            _send_delayed(d3["event"], 0.05),
        )
        assert r3.status_code == d3["status"]
        assert r3.json() == d3["body"]
        assert r4.status_code == d4["status"]
        assert r4.json() == d4["body"]

        # seq 5 (RULES_UPDATE to R-2), seq 6 (TRANSFER -> HOLD by R-ATO-03), seq 7 (SESSION_END)
        for d in deliveries[4:]:
            resp = await client.post("/decide", json=d["event"])
            assert resp.status_code == d["status"]
            actual = resp.json()
            expected = d["body"]
            assert actual["decision"] == expected["decision"]
            assert actual["reason_codes"] == expected["reason_codes"]
            assert actual["matched_rules"] == expected["matched_rules"]
            assert actual["actions"] == expected["actions"]
            if "balance_after" in expected:
                assert actual["balance_after"] == expected["balance_after"]
            if "facts" in expected:
                assert actual["facts"] == expected["facts"]
            if "explanation" in expected:
                assert actual["explanation"] == expected["explanation"]


# ---------------------------------------------------------------------------
# 2. Missing facts (`None`) on `neq` and `not_in` + `not` wrapper
# ---------------------------------------------------------------------------


def test_neq_and_not_in_on_missing_facts_and_not_wrapper() -> None:
    """Missing/None facts evaluate to False on neq and not_in; `not` flips False -> True."""
    neq_cond = CompiledCondition.leaf("f.mins_since_sim_swap", "neq", 10)
    not_in_cond = CompiledCondition.leaf("event.rail", "not_in", ["NPSB", "BEFTN"])
    missing_cond = CompiledCondition.leaf("f.mins_since_sim_swap", "is_missing", None)

    assert evaluate_condition(neq_cond, facts={}, event={}) is False
    assert evaluate_condition(not_in_cond, facts={}, event={}) is False
    assert evaluate_condition(missing_cond, facts={}, event={}) is True

    # Wrapping in `not` flips False -> True
    assert evaluate_condition(CompiledCondition(not_of=neq_cond), facts={}, event={}) is True
    assert evaluate_condition(CompiledCondition(not_of=not_in_cond), facts={}, event={}) is True


# ---------------------------------------------------------------------------
# 3. Strict JSON typing: bool != int
# ---------------------------------------------------------------------------


def test_strict_type_mismatch_bool_never_equals_int() -> None:
    """counterparty.is_new == 1 must evaluate to False because bool is not int."""
    assert apply_operator("eq", True, 1) is False
    assert apply_operator("eq", False, 0) is False
    assert apply_operator("neq", True, 1) is False
    assert apply_operator("gte", True, 1) is False

    cond = CompiledCondition.leaf("counterparty.is_new", "eq", 1)
    assert evaluate_condition(cond, facts={"counterparty.is_new": True}) is False
    assert evaluate_condition(
        CompiledCondition.leaf("counterparty.is_new", "eq", True),
        facts={"counterparty.is_new": True},
    ) is True


# ---------------------------------------------------------------------------
# 4. Unicode NFC + case-insensitive `contains_any` (Bangla / Banglish / English)
# ---------------------------------------------------------------------------


def test_contains_any_unicode_nfc_and_case_insensitive_bangla_banglish_english() -> None:
    """contains_any applies NFC normalization + lowercase on Bangla, Banglish, and English memos."""
    # Bangla with NFD decomposition vs NFC needle (e.g. 'বিকাশ' / 'নগদ' / 'urgent bonus')
    bangla_nfc = "টাকা পাঠাও বিকাশ বোনাস"
    bangla_nfd = unicodedata.normalize("NFD", bangla_nfc)

    assert apply_operator("contains_any", bangla_nfd, ["বিকাশ"]) is True
    assert apply_operator("contains_any", bangla_nfc, [unicodedata.normalize("NFD", "বোনাস")]) is True

    # Banglish + English case-insensitive matching
    assert apply_operator("contains_any", "Urgent TAKA Bonus Invest", ["invest", "lottery"]) is True
    assert apply_operator("contains_any", "Bikash Agent Cashout", ["bikash"]) is True

    # Non-string fact or empty list -> False
    assert apply_operator("contains_any", 12345, ["123"]) is False
    assert apply_operator("contains_any", None, ["invest"]) is False
    assert apply_operator("contains_any", "invest bonus", []) is False


# ---------------------------------------------------------------------------
# 5. 422 COMPILATION_FAILED on RULES_UPDATE preserves prior ruleset & caches 422
# ---------------------------------------------------------------------------


async def test_rules_update_422_preserves_prior_ruleset_and_caches_retry() -> None:
    """A failing RULES_UPDATE returns 422, keeps prior ruleset active, and caches 422 on retry."""
    manager = SessionManager()
    transport = httpx.ASGITransport(app=create_app(manager))

    start_event = {
        "session_id": "S-422-TEST",
        "seq": 1,
        "ts": "2026-12-10T22:30:00+06:00",
        "received_at": "2026-12-10T22:30:00+06:00",
        "type": "SESSION_START",
        "config": {
            "night_start": "2026-12-10T22:30:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 3,
            "gap_timeout_ms": 1500,
            "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 50000}],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": [
                    {
                        "id": "R-AMT",
                        "priority": 10,
                        "enabled": True,
                        "text": "If the amount is 10000 Taka or more, hold it for the analysts as an account takeover, and don't check any further rules.",
                    }
                ],
            },
        },
    }

    bad_update = {
        "session_id": "S-422-TEST",
        "seq": 2,
        "ts": "2026-12-10T22:31:00+06:00",
        "received_at": "2026-12-10T22:31:00+06:00",
        "type": "RULES_UPDATE",
        "rules": {
            "version": "R-BAD",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [
                {
                    "id": "R-BROKEN",
                    "priority": 10,
                    "enabled": True,
                    "text": "xyzzy gibberish completely unparseable rule text without outcome",
                }
            ],
        },
    }

    transfer_event = {
        "session_id": "S-422-TEST",
        "seq": 3,
        "ts": "2026-12-10T22:32:00+06:00",
        "received_at": "2026-12-10T22:32:00+06:00",
        "type": "TRANSFER",
        "account_id": "A-1",
        "rail": "NPSB",
        "counterparty": {"account_id": "X-9", "first_seen": None},
        "amount": 15000,
    }

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post("/decide", json=start_event)
        assert r1.status_code == 200

        # Bad RULES_UPDATE -> 422 COMPILATION_FAILED
        r2 = await client.post("/decide", json=bad_update)
        assert r2.status_code == 422
        assert r2.json() == {"error": "COMPILATION_FAILED"}

        # Exact duplicate retry of seq 2 -> cached 422
        r2_dup = await client.post("/decide", json=bad_update)
        assert r2_dup.status_code == 422
        assert r2_dup.json() == {"error": "COMPILATION_FAILED"}

        # Modified payload for seq 2 -> 409 PAYLOAD_MISMATCH
        r2_mod = await client.post("/decide", json={**bad_update, "ts": "2026-12-10T22:31:05+06:00"})
        assert r2_mod.status_code == 409
        assert r2_mod.json() == {"error": "PAYLOAD_MISMATCH"}

        # seq 3 still uses the prior R-1 ruleset (HOLD on amount >= 10000)
        r3 = await client.post("/decide", json=transfer_event)
        assert r3.status_code == 200
        body3 = r3.json()
        assert body3["decision"] == "HOLD"
        assert body3["matched_rules"] == ["R-AMT"]
        assert body3["balance_after"] == 35000


# ---------------------------------------------------------------------------
# 6. Unknown/unlisted f.* keyword resolves to missing (`None`) at runtime
# ---------------------------------------------------------------------------


def test_unknown_feature_keyword_resolves_to_missing_at_runtime() -> None:
    """An unlisted f.* keyword in a rule does not crash and evaluates as missing (None)."""
    from datetime import datetime, timedelta, timezone

    now = datetime(2026, 12, 10, 23, 0, 0, tzinfo=timezone(timedelta(hours=6)))
    ruleset = CompiledRuleset(
        rules=(
            CompiledRule(
                id="R-UNK-GT",
                priority=10,
                decision=Decision.DECLINE,
                reason="ACCOUNT_TAKEOVER",
                condition=CompiledCondition.leaf("f.unlisted_risk_score", "gt", 50),
                stop=True,
                required_facts=frozenset({"f.unlisted_risk_score"}),
            ),
            CompiledRule(
                id="R-UNK-NEQ",
                priority=20,
                decision=Decision.HOLD,
                reason="ACCOUNT_TAKEOVER",
                condition=CompiledCondition.leaf("f.unlisted_risk_score", "neq", 0),
                stop=True,
                required_facts=frozenset({"f.unlisted_risk_score"}),
            ),
        ),
        default_decision=Decision.APPROVE,
        default_reason="NONE",
        required_facts=frozenset({"f.unlisted_risk_score"}),
    )

    event = {"type": "TRANSFER", "amount": 5000, "ts": now}
    ctx = ExtractionContext(event=event, history=(), balance=20000.0, now=now)
    facts = compute_facts(ctx, ruleset)
    assert "f.unlisted_risk_score" not in facts

    res = evaluate_ruleset(ruleset, event=event, facts=facts, context=ctx)
    assert res.decision == Decision.APPROVE
    assert res.matched_rules == ()
    assert res.response_facts == {"f.unlisted_risk_score": None}
