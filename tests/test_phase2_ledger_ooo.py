"""
Night Watch — Phase 2 tests: ledger, out-of-order engine and idempotency.

Covers the behaviour Person 1 (Infra, Networking & Ledger) owns:

* **Sequencing** (spec.md §3) — out-of-order buffering, the gap timeout,
  stale-sequence rejection and idempotent retries.
* **Bank mechanics** (spec.md §4) — the 7-step money-event pipeline, hold
  capacity, freeze actions and the ledger commit.
* **Analyst verdicts** (spec.md §5) — ``FRAUD`` refunds an open hold and
  marks the payee; ``LEGIT`` settles an ``INTERNAL`` transfer.

Two testing rules that this file depends on
--------------------------------------------
1. **A fresh ``SessionManager`` per test.** A session's ``asyncio.Lock`` is
   bound to the event loop that created it, so a manager must not outlive
   its loop. ``pytest.ini`` sets ``asyncio_default_fixture_loop_scope =
   function``, so every test gets its own loop.
2. **``httpx.AsyncClient`` + ``httpx.ASGITransport``, not ``TestClient``.**
   ``TestClient`` runs the ASGI app on a *different* event loop than the
   test (it uses an ``anyio`` portal thread), which would put the session
   lock in the wrong loop. ``ASGITransport`` shares the test's loop.
"""

from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
import pytest

from app.core.contracts import (
    CompiledCondition,
    CompiledRule,
    CompiledRuleset,
    Decision,
)
from app.main import create_app
from app.session_manager import (
    SessionManager,
    canonical_payload_hash,
    format_explanation,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_PATH = ROOT / "Night_Watch_Night_0.json"

DHAKA = timezone(timedelta(hours=6))
SESSION_ID = "S-TEST"


# ---------------------------------------------------------------------------
# Payload builders
# ---------------------------------------------------------------------------


def _ts(hour: int = 23, minute: int = 0, second: int = 0, day: int = 10) -> str:
    """An ISO-8601 timestamp in Dhaka time, exactly as the spec formats it."""
    return datetime(2026, 12, day, hour, minute, second, tzinfo=DHAKA).isoformat()


def _envelope(seq: int, event_type: str, ts: str | None = None, **extra: Any) -> dict[str, Any]:
    """Build the common envelope shared by every event."""
    timestamp = ts if ts is not None else _ts()
    event = {
        "session_id": SESSION_ID,
        "seq": seq,
        "received_at": timestamp,
        "ts": timestamp,
        "type": event_type,
    }
    event.update(extra)
    return event


def session_start(
    seq: int = 1,
    *,
    accounts: list[dict[str, Any]] | None = None,
    hold_capacity_per_hour: int = 3,
    gap_timeout_ms: int = 1500,
    rules: dict[str, Any] | None = None,
    session_id: str = SESSION_ID,
) -> dict[str, Any]:
    """A ``SESSION_START`` event."""
    if accounts is None:
        accounts = [{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}]
    return _envelope(
        seq,
        "SESSION_START",
        session_id=session_id,
        config={
            "night_start": _ts(22, 30),
            "night_end": _ts(4, 0, day=11),
            "hold_capacity_per_hour": hold_capacity_per_hour,
            "gap_timeout_ms": gap_timeout_ms,
            "accounts": accounts,
            "rules": rules
            if rules is not None
            else {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
        },
    )


def transfer(
    seq: int,
    *,
    amount: int = 1000,
    account_id: str = "A-1",
    counterparty_id: str = "X-1",
    rail: str = "NPSB",
    ts: str | None = None,
    session_id: str = SESSION_ID,
) -> dict[str, Any]:
    """A money-out ``TRANSFER``."""
    return _envelope(
        seq,
        "TRANSFER",
        ts,
        session_id=session_id,
        account_id=account_id,
        rail=rail,
        device_id="D-1",
        geo="Dhaka",
        counterparty={
            "account_id": counterparty_id,
            "bank": "Eastern Bank",
            "name": "Payee",
            "first_seen": None,
        },
        amount=amount,
    )


def salary_credit(
    seq: int,
    *,
    amount: int = 5000,
    account_id: str = "A-1",
    ts: str | None = None,
    session_id: str = SESSION_ID,
) -> dict[str, Any]:
    """A money-in ``SALARY_CREDIT``."""
    return _envelope(
        seq,
        "SALARY_CREDIT",
        ts,
        session_id=session_id,
        account_id=account_id,
        amount=amount,
        source="ACME",
    )


def login(seq: int, *, success: bool = False, ts: str | None = None, session_id: str = SESSION_ID) -> dict[str, Any]:
    """A non-money ``LOGIN``."""
    return _envelope(
        seq,
        "LOGIN",
        ts,
        session_id=session_id,
        customer={"id": "C-1", "segment": "SALARIED", "age_band": "26-35", "avg_monthly_out": 30000},
        device_id="D-1",
        geo="Dhaka",
        success=success,
    )


def sim_swap(seq: int, *, ts: str | None = None, session_id: str = SESSION_ID) -> dict[str, Any]:
    """A non-money ``SIM_SWAP``."""
    return _envelope(
        seq,
        "SIM_SWAP",
        ts,
        session_id=session_id,
        customer={"id": "C-1", "segment": "SALARIED"},
        device_id="D-1",
    )


def analyst_verdict(
    seq: int,
    *,
    ref_seq: int,
    verdict: str,
    ts: str | None = None,
    session_id: str = SESSION_ID,
) -> dict[str, Any]:
    """A non-money ``ANALYST_VERDICT``."""
    return _envelope(
        seq,
        "ANALYST_VERDICT",
        ts,
        session_id=session_id,
        ref_seq=ref_seq,
        verdict=verdict,
        analyst_id="AN-1",
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def manager() -> SessionManager:
    """A fresh manager per test, so its locks live in that test's loop."""
    return SessionManager()


@pytest.fixture()
async def client(manager: SessionManager) -> AsyncIterator[httpx.AsyncClient]:
    """An ASGI client that shares the test's event loop."""
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client


async def _post(client: httpx.AsyncClient, event: dict[str, Any]) -> httpx.Response:
    """POST one event and return the response."""
    return await client.post("/decide", json=event)


# ---------------------------------------------------------------------------
# Fake rulesets (the compiler is not merged yet)
# ---------------------------------------------------------------------------


def _ruleset(
    rules: list[CompiledRule],
    *,
    default_decision: Decision = Decision.APPROVE,
    default_reason: str = "NONE",
) -> CompiledRuleset:
    """Build a compiled ruleset for a test.

    ``required_facts`` is left empty so that
    ``CompiledRuleset.required_facts_for_enabled()`` derives the keyword
    union from the enabled rules — the extractor only computes real
    keywords, and an unknown ``f.*`` keyword silently yields no value.
    """
    return CompiledRuleset(
        rules=tuple(rules),
        default_decision=default_decision,
        default_reason=default_reason,
        required_facts=frozenset(),
    )


def _rule(
    rule_id: str,
    decision: Decision,
    reason: str,
    condition: CompiledCondition,
    *,
    priority: int = 10,
    stop: bool = False,
    freeze: bool = False,
) -> CompiledRule:
    """Build one compiled rule."""
    return CompiledRule(
        id=rule_id,
        priority=priority,
        decision=decision,
        reason=reason,
        condition=condition,
        stop=stop,
        freeze=freeze,
    )


def _compiler_for(ruleset: CompiledRuleset) -> Callable[[Any], CompiledRuleset]:
    """A compiler that always returns ``ruleset``."""

    def _compile(_raw: Any) -> CompiledRuleset:
        return ruleset

    return _compile


def _failing_compiler(_raw: Any) -> CompiledRuleset:
    """A compiler that always fails."""
    raise RuntimeError("cannot parse rule text")


# ---------------------------------------------------------------------------
# Out-of-order sequencing (spec.md §3)
# ---------------------------------------------------------------------------


async def test_out_of_order_pair_is_processed_in_seq_order(client: httpx.AsyncClient, manager: SessionManager) -> None:
    """``seq=4`` arriving before ``seq=3`` must still process 3 before 4."""
    assert (await _post(client, session_start())).status_code == 200
    assert (await _post(client, login(2))).status_code == 200

    # seq=4 arrives first and waits for seq=3.
    slow = asyncio.create_task(_post(client, sim_swap(4)))
    await asyncio.sleep(0.1)
    fast = await _post(client, login(3, ts=_ts(23, 3)))

    assert fast.status_code == 200
    assert fast.json()["decision"] == "ACK"

    late = await slow
    assert late.status_code == 200
    assert late.json()["decision"] == "ACK"

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert [item.seq for item in session.history] == [1, 2, 3, 4]
    assert session.next_expected_seq == 5


async def test_out_of_order_history_is_ascending(client: httpx.AsyncClient, manager: SessionManager) -> None:
    """The committed history must always be in ascending ``seq`` order."""
    await _post(client, session_start())

    tasks = [asyncio.create_task(_post(client, login(seq))) for seq in (4, 3, 2)]
    await asyncio.gather(*tasks)

    session = manager.get_session(SESSION_ID)
    assert session is not None
    seqs = [item.seq for item in session.history]
    assert seqs == sorted(seqs)
    assert seqs == [1, 2, 3, 4]


async def test_event_after_out_of_order_pair_does_not_wait(client: httpx.AsyncClient) -> None:
    """Once the sequence is caught up, later events are not delayed."""
    await _post(client, session_start())
    await _post(client, login(2))

    slow = asyncio.create_task(_post(client, sim_swap(4)))
    await asyncio.sleep(0.1)
    await _post(client, login(3, ts=_ts(23, 3)))
    await slow

    started = asyncio.get_running_loop().time()
    response = await _post(client, login(5, ts=_ts(23, 5)))
    elapsed = asyncio.get_running_loop().time() - started

    assert response.status_code == 200
    assert elapsed < 0.5


# ---------------------------------------------------------------------------
# Gap timeout and stale sequences (spec.md §3)
# ---------------------------------------------------------------------------


async def test_gap_timeout_skips_the_dropped_seq(client: httpx.AsyncClient, manager: SessionManager) -> None:
    """A dropped ``seq`` is skipped after the gap timeout."""
    await _post(client, session_start())

    started = asyncio.get_running_loop().time()
    response = await _post(client, login(3))
    elapsed = asyncio.get_running_loop().time() - started

    assert response.status_code == 200
    # The wait is the configured gap timeout (1500 ms), give or take slack.
    assert 1.0 <= elapsed <= 3.0

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert 2 in session.stale_seqs
    assert session.next_expected_seq == 4


async def test_late_copy_of_a_skipped_seq_is_rejected(client: httpx.AsyncClient, manager: SessionManager) -> None:
    """A late copy of a skipped ``seq`` returns ``409 STALE_SEQ``."""
    await _post(client, session_start())
    await _post(client, login(3))  # seq=2 is dropped and skipped

    response = await _post(client, login(2))
    assert response.status_code == 409
    assert response.json() == {"error": "STALE_SEQ"}

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert session.next_expected_seq == 4


async def test_gap_timeout_is_configurable(client: httpx.AsyncClient) -> None:
    """``config.gap_timeout_ms`` bounds the wait."""
    await _post(client, session_start(gap_timeout_ms=200))

    started = asyncio.get_running_loop().time()
    response = await _post(client, login(3))
    elapsed = asyncio.get_running_loop().time() - started

    assert response.status_code == 200
    assert elapsed < 1.0


async def test_sequence_below_the_cursor_is_stale(client: httpx.AsyncClient) -> None:
    """A ``seq`` below ``next_expected_seq`` that was never completed is stale."""
    await _post(client, session_start())
    await _post(client, login(3))  # seq=2 is dropped and skipped
    await _post(client, login(4))

    # seq=2 is below the cursor and was never completed.
    response = await _post(client, login(2))
    assert response.status_code == 409
    assert response.json() == {"error": "STALE_SEQ"}


# ---------------------------------------------------------------------------
# Idempotency (spec.md §2, §3)
# ---------------------------------------------------------------------------


async def test_identical_retry_returns_the_cached_response(client: httpx.AsyncClient, manager: SessionManager) -> None:
    """An identical retry returns the cached body and does not double-debit."""
    await _post(client, session_start())
    first = await _post(client, transfer(2, amount=15000))
    assert first.status_code == 200

    retry = await _post(client, transfer(2, amount=15000))
    assert retry.status_code == 200
    assert retry.json() == first.json()

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert session.accounts["A-1"].balance == 100000 - 15000


async def test_retry_after_a_rules_update_still_returns_the_cached_response(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """The cached response survives a later ruleset change."""
    await _post(client, session_start())
    first = await _post(client, transfer(2, amount=1000))
    assert first.status_code == 200

    await _post(client, _envelope(3, "RULES_UPDATE", rules={"version": "R-2", "default": {"decision": "DECLINE", "reason": "X"}, "rules": []}))

    retry = await _post(client, transfer(2, amount=1000))
    assert retry.status_code == 200
    assert retry.json() == first.json()


async def test_altered_payload_for_the_same_seq_is_a_mismatch(client: httpx.AsyncClient) -> None:
    """A different payload for a completed ``seq`` is ``409 PAYLOAD_MISMATCH``."""
    await _post(client, session_start())
    await _post(client, transfer(2, amount=1000))

    response = await _post(client, transfer(2, amount=2000))
    assert response.status_code == 409
    assert response.json() == {"error": "PAYLOAD_MISMATCH"}


async def test_a_400_does_not_consume_the_sequence(client: httpx.AsyncClient, manager: SessionManager) -> None:
    """A validation error leaves the sequence untouched."""
    await _post(client, session_start())

    invalid = transfer(2, amount=1000)
    invalid["amount"] = "not-an-int"
    rejected = await _post(client, invalid)
    assert rejected.status_code == 400

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert session.next_expected_seq == 2
    assert 2 not in session.completed

    # The valid seq=2 must be processed immediately, with no gap wait.
    started = asyncio.get_running_loop().time()
    accepted = await _post(client, transfer(2, amount=1000))
    elapsed = asyncio.get_running_loop().time() - started
    assert accepted.status_code == 200
    assert elapsed < 0.5


async def test_a_422_consumes_the_sequence_and_is_cached(manager: SessionManager) -> None:
    """``COMPILATION_FAILED`` consumes the seq and caches the 422."""
    manager = SessionManager(compiler=_failing_compiler)
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await _post(client, session_start())
        assert first.status_code == 422
        assert first.json() == {"error": "COMPILATION_FAILED"}

        session = manager.get_session(SESSION_ID)
        assert session is not None
        # The session is kept, with its accounts seeded and an empty ruleset.
        assert session.accounts["A-1"].balance == 100000
        assert session.next_expected_seq == 2
        assert 1 in session.completed

        retry = await _post(client, session_start())
        assert retry.status_code == 422
        assert retry.json() == {"error": "COMPILATION_FAILED"}


async def test_a_failed_rules_update_keeps_the_previous_ruleset(manager: SessionManager) -> None:
    """A failed ``RULES_UPDATE`` keeps the active ruleset."""
    ruleset = _ruleset([_rule("R-1", Decision.DECLINE, "ALWAYS", CompiledCondition.leaf("txn.amount", "gte", 1))])
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(client, session_start())

        def _boom(_raw: Any) -> CompiledRuleset:
            raise RuntimeError("cannot parse rule text")

        manager._compiler = _boom
        response = await _post(client, _envelope(2, "RULES_UPDATE", rules={"version": "R-2", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []}))
        assert response.status_code == 422
        assert response.json() == {"error": "COMPILATION_FAILED"}

        session = manager.get_session(SESSION_ID)
        assert session is not None
        assert session.ruleset is ruleset


# ---------------------------------------------------------------------------
# Concurrency (spec.md §3)
# ---------------------------------------------------------------------------


async def test_concurrent_burst_of_30_money_outs_never_overdraws(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """30 parallel transfers must never drive the balance negative."""
    await _post(client, session_start(accounts=[{"account_id": "A-1", "balance": 100000}]))

    tasks = [
        asyncio.create_task(_post(client, transfer(seq, amount=10000, counterparty_id=f"X-{seq}")))
        for seq in range(2, 32)
    ]
    responses = await asyncio.gather(*tasks)

    assert all(response.status_code == 200 for response in responses)

    bodies = [response.json() for response in responses]
    assert all("balance_after" in body for body in bodies)
    assert all(body["balance_after"] >= 0 for body in bodies)

    approvals = [body for body in bodies if body["decision"] == "APPROVE"]
    declines = [body for body in bodies if body["decision"] == "DECLINE"]
    assert len(approvals) == 10
    assert len(declines) == 20
    assert all(body["reason_codes"] == ["INSUFFICIENT_FUNDS"] for body in declines)

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert session.accounts["A-1"].balance == 0


async def test_concurrent_duplicates_of_the_same_seq_execute_once(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """Ten concurrent copies of one ``seq`` are processed exactly once."""
    await _post(client, session_start())

    payload = transfer(2, amount=15000)
    responses = await asyncio.gather(*[_post(client, payload) for _ in range(10)])

    assert all(response.status_code == 200 for response in responses)
    bodies = [response.json() for response in responses]
    assert all(body == bodies[0] for body in bodies)

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert session.accounts["A-1"].balance == 100000 - 15000
    assert len([item for item in session.history if item.seq == 2]) == 1


async def test_concurrent_mixed_sequence_burst_preserves_order(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """A shuffled burst of sequences still commits in ascending order."""
    await _post(client, session_start())

    seqs = list(range(2, 22))
    shuffled = [seqs[i] for i in (7, 0, 19, 3, 11, 2, 15, 5, 9, 1, 17, 4, 13, 6, 18, 8, 12, 16, 10, 14)]
    responses = await asyncio.gather(*[_post(client, login(seq)) for seq in shuffled])

    assert all(response.status_code == 200 for response in responses)

    session = manager.get_session(SESSION_ID)
    assert session is not None
    seqs_in_history = [item.seq for item in session.history]
    assert seqs_in_history == sorted(seqs_in_history)
    assert seqs_in_history == list(range(1, 22))
    assert session.next_expected_seq == 22


# ---------------------------------------------------------------------------
# Hold capacity (spec.md §4 step 5)
# ---------------------------------------------------------------------------


async def test_hold_capacity_exhaustion_downgrades_to_approve(manager: SessionManager) -> None:
    """When the hourly hold capacity is used up, HOLD becomes APPROVE."""
    ruleset = _ruleset(
        [_rule("R-HOLD", Decision.HOLD, "TEST_HOLD", CompiledCondition.leaf("counterparty.is_new", "eq", True))]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(client, session_start(hold_capacity_per_hour=1))

        first = await _post(client, transfer(2, amount=1000, counterparty_id="X-A"))
        assert first.status_code == 200
        assert first.json()["decision"] == "HOLD"
        assert first.json()["reason_codes"] == ["TEST_HOLD"]

        second = await _post(client, transfer(3, amount=1000, counterparty_id="X-B"))
        assert second.status_code == 200
        body = second.json()
        assert body["decision"] == "APPROVE"
        assert body["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
        # `matched_rules` is preserved across the downgrade.
        assert body["matched_rules"] == ["R-HOLD"]


async def test_hold_capacity_is_bucketed_by_dhaka_hour(manager: SessionManager) -> None:
    """Holds in different Dhaka hours do not share a capacity bucket."""
    ruleset = _ruleset(
        [_rule("R-HOLD", Decision.HOLD, "TEST_HOLD", CompiledCondition.leaf("counterparty.is_new", "eq", True))]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(client, session_start(hold_capacity_per_hour=1))

        first = await _post(client, transfer(2, amount=1000, counterparty_id="X-A", ts=_ts(23, 30)))
        assert first.json()["decision"] == "HOLD"

        # 00:30 Dhaka is the next hour: a separate bucket, so still a HOLD.
        second = await _post(client, transfer(3, amount=1000, counterparty_id="X-B", ts=_ts(0, 30, day=11)))
        assert second.json()["decision"] == "HOLD"
        assert second.json()["reason_codes"] == ["TEST_HOLD"]


async def test_a_hold_reserves_the_balance_and_records_an_open_hold(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """A HOLD debits the balance and opens a hold record at its ``seq``."""
    ruleset = _ruleset(
        [_rule("R-HOLD", Decision.HOLD, "TEST_HOLD", CompiledCondition.leaf("counterparty.is_new", "eq", True))]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(client, session_start())

        response = await _post(client, transfer(2, amount=15000))
        assert response.json()["decision"] == "HOLD"
        assert response.json()["balance_after"] == 100000 - 15000

        session = manager.get_session(SESSION_ID)
        assert session is not None
        hold = session.ledger.hold_for(2)
        assert hold is not None
        assert hold.amount == 15000
        assert hold.account_id == "A-1"
        assert hold.closed is False


# ---------------------------------------------------------------------------
# Analyst verdicts (spec.md §5)
# ---------------------------------------------------------------------------


async def test_analyst_fraud_refunds_an_open_hold(manager: SessionManager) -> None:
    """A ``FRAUD`` verdict refunds the sender and closes the hold."""
    ruleset = _ruleset(
        [_rule("R-HOLD", Decision.HOLD, "TEST_HOLD", CompiledCondition.leaf("counterparty.is_new", "eq", True))]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(client, session_start())
        await _post(client, transfer(2, amount=15000, counterparty_id="X-A"))

        session = manager.get_session(SESSION_ID)
        assert session is not None
        assert session.accounts["A-1"].balance == 100000 - 15000

        verdict = await _post(client, analyst_verdict(3, ref_seq=2, verdict="FRAUD"))
        assert verdict.status_code == 200
        assert verdict.json() == {
            "decision": "ACK",
            "reason_codes": ["NONE"],
            "matched_rules": [],
            "actions": [],
        }

        assert session.accounts["A-1"].balance == 100000
        hold = session.ledger.hold_for(2)
        assert hold is None or hold.closed is True


async def test_analyst_fraud_marks_the_payee_confirmed_fraud(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """A ``FRAUD`` verdict flags the payee, even for an approved transfer."""
    await _post(client, session_start())
    await _post(client, transfer(2, amount=1000, counterparty_id="X-FRAUD"))

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert "X-FRAUD" not in session.ledger.confirmed_fraud_payees

    await _post(client, analyst_verdict(3, ref_seq=2, verdict="FRAUD"))
    assert "X-FRAUD" in session.ledger.confirmed_fraud_payees


async def test_a_confirmed_fraud_payee_is_visible_to_the_rule_engine(manager: SessionManager) -> None:
    """The confirmed-fraud fact reaches the rule engine."""
    ruleset = _ruleset(
        [
            _rule(
                "R-FRAUD",
                Decision.DECLINE,
                "CONFIRMED_FRAUD_PAYEE",
                CompiledCondition.leaf("counterparty.is_confirmed_fraud", "eq", True),
                stop=True,
                freeze=True,
            )
        ]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(client, session_start())
        await _post(client, transfer(2, amount=1000, counterparty_id="X-FRAUD"))
        await _post(client, analyst_verdict(3, ref_seq=2, verdict="FRAUD"))

        response = await _post(client, transfer(4, amount=1000, counterparty_id="X-FRAUD"))
        body = response.json()
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["CONFIRMED_FRAUD_PAYEE"]
        assert body["matched_rules"] == ["R-FRAUD"]
        assert body["facts"]["counterparty.is_confirmed_fraud"] is True


async def test_analyst_legit_credits_an_internal_counterparty(manager: SessionManager) -> None:
    """A ``LEGIT`` verdict settles an ``INTERNAL`` hold to the counterparty."""
    ruleset = _ruleset(
        [_rule("R-HOLD", Decision.HOLD, "TEST_HOLD", CompiledCondition.leaf("counterparty.is_new", "eq", True))]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(
            client,
            session_start(
                accounts=[
                    {"account_id": "A-1", "balance": 100000},
                    {"account_id": "A-2", "balance": 500},
                ]
            ),
        )
        held = await _post(
            client, transfer(2, amount=15000, counterparty_id="A-2", rail="INTERNAL")
        )
        assert held.json()["decision"] == "HOLD"

        session = manager.get_session(SESSION_ID)
        assert session is not None
        assert session.accounts["A-1"].balance == 100000 - 15000
        assert session.accounts["A-2"].balance == 500

        await _post(client, analyst_verdict(3, ref_seq=2, verdict="LEGIT"))

        # The sender stays debited; the counterparty is credited.
        assert session.accounts["A-1"].balance == 100000 - 15000
        assert session.accounts["A-2"].balance == 500 + 15000
        assert session.ledger.hold_for(2) is None


async def test_analyst_legit_on_an_external_rail_credits_nobody(manager: SessionManager) -> None:
    """A ``LEGIT`` verdict on an external rail leaves the money with the sender."""
    ruleset = _ruleset(
        [_rule("R-HOLD", Decision.HOLD, "TEST_HOLD", CompiledCondition.leaf("counterparty.is_new", "eq", True))]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(
            client,
            session_start(
                accounts=[
                    {"account_id": "A-1", "balance": 100000},
                    {"account_id": "A-2", "balance": 500},
                ]
            ),
        )
        await _post(client, transfer(2, amount=15000, counterparty_id="X-A", rail="NPSB"))

        session = manager.get_session(SESSION_ID)
        assert session is not None
        await _post(client, analyst_verdict(3, ref_seq=2, verdict="LEGIT"))

        assert session.accounts["A-1"].balance == 100000 - 15000
        assert session.accounts["A-2"].balance == 500


async def test_analyst_verdict_for_an_unknown_ref_is_acknowledged(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """An unknown ``ref_seq`` is ACKed without side effects."""
    await _post(client, session_start())

    response = await _post(client, analyst_verdict(2, ref_seq=99, verdict="FRAUD"))
    assert response.status_code == 200
    assert response.json()["decision"] == "ACK"

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert session.ledger.confirmed_fraud_payees == set()


# ---------------------------------------------------------------------------
# Freeze (spec.md §4 steps 2 and 6)
# ---------------------------------------------------------------------------


async def test_a_decline_with_a_freeze_rule_freezes_the_account(manager: SessionManager) -> None:
    """A matched ``DECLINE`` rule with ``freeze=True`` freezes the account."""
    ruleset = _ruleset(
        [
            _rule(
                "R-FREEZE",
                Decision.DECLINE,
                "TEST_FREEZE",
                CompiledCondition.leaf("counterparty.is_new", "eq", True),
                stop=True,
                freeze=True,
            )
        ]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(client, session_start())

        response = await _post(client, transfer(2, amount=1000, counterparty_id="X-A"))
        body = response.json()
        assert body["decision"] == "DECLINE"
        assert body["reason_codes"] == ["TEST_FREEZE"]
        assert body["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
        assert body["balance_after"] == 100000

        session = manager.get_session(SESSION_ID)
        assert session is not None
        assert session.accounts["A-1"].frozen is True


async def test_a_decline_without_a_freeze_rule_does_not_freeze(manager: SessionManager) -> None:
    """A matched ``DECLINE`` rule without ``freeze=True`` leaves the account open."""
    ruleset = _ruleset(
        [
            _rule(
                "R-SOFT",
                Decision.DECLINE,
                "TEST_SOFT",
                CompiledCondition.leaf("counterparty.is_new", "eq", True),
                stop=True,
                freeze=False,
            )
        ]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(client, session_start())

        response = await _post(client, transfer(2, amount=1000, counterparty_id="X-A"))
        body = response.json()
        assert body["decision"] == "DECLINE"
        assert body["actions"] == []

        session = manager.get_session(SESSION_ID)
        assert session is not None
        assert session.accounts["A-1"].frozen is False


async def test_a_frozen_account_declines_money_out(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """A frozen account declines money-out with ``ACCOUNT_FROZEN``."""
    await _post(client, session_start())

    session = manager.get_session(SESSION_ID)
    assert session is not None
    session.accounts["A-1"].frozen = True

    response = await _post(client, transfer(2, amount=1000))
    body = response.json()
    assert response.status_code == 200
    assert body["decision"] == "DECLINE"
    assert body["reason_codes"] == ["ACCOUNT_FROZEN"]
    assert body["matched_rules"] == []
    assert body["actions"] == []
    assert body["balance_after"] == 100000
    # A decline at step 2 never reaches the rule engine, so there are no facts.
    assert "facts" not in body


async def test_a_frozen_account_still_accepts_money_in(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """Money-in is credited even when the account is frozen."""
    await _post(client, session_start())

    session = manager.get_session(SESSION_ID)
    assert session is not None
    session.accounts["A-1"].frozen = True

    response = await _post(client, salary_credit(2, amount=5000))
    body = response.json()
    assert body["decision"] == "APPROVE"
    assert body["reason_codes"] == ["NONE"]
    assert body["balance_after"] == 100000 + 5000
    assert "facts" not in body

    # The account is still frozen afterwards.
    assert session.accounts["A-1"].frozen is True
    declined = await _post(client, transfer(3, amount=1000))
    assert declined.json()["reason_codes"] == ["ACCOUNT_FROZEN"]


async def test_a_frozen_account_still_accepts_a_remittance(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """``REMITTANCE_IN`` is credited to a frozen account too."""
    await _post(client, session_start())

    session = manager.get_session(SESSION_ID)
    assert session is not None
    session.accounts["A-1"].frozen = True

    remittance = _envelope(2, "REMITTANCE_IN", account_id="A-1", amount=7000, source="Dubai")
    response = await _post(client, remittance)
    body = response.json()
    assert body["decision"] == "APPROVE"
    assert body["balance_after"] == 100000 + 7000


# ---------------------------------------------------------------------------
# Response shape (spec.md §4)
# ---------------------------------------------------------------------------


async def test_money_in_omits_facts_and_uses_the_canonical_key_order(
    client: httpx.AsyncClient,
) -> None:
    """The money-in body omits ``facts`` and orders its keys canonically."""
    await _post(client, session_start())
    response = await _post(client, salary_credit(2, amount=5000))

    body = response.json()
    assert "facts" not in body
    assert list(body.keys()) == [
        "decision",
        "reason_codes",
        "matched_rules",
        "actions",
        "balance_after",
        "explanation",
    ]


async def test_insufficient_funds_omits_facts(client: httpx.AsyncClient) -> None:
    """A step-3 decline omits ``facts``."""
    await _post(client, session_start(accounts=[{"account_id": "A-1", "balance": 100}]))

    response = await _post(client, transfer(2, amount=5000))
    body = response.json()
    assert body["decision"] == "DECLINE"
    assert body["reason_codes"] == ["INSUFFICIENT_FUNDS"]
    assert body["matched_rules"] == []
    assert body["actions"] == []
    assert body["balance_after"] == 100
    assert "facts" not in body


async def test_a_rule_driven_decision_includes_facts(manager: SessionManager) -> None:
    """A decision that reached step 4 includes the facts it read."""
    ruleset = _ruleset(
        [_rule("R-HOLD", Decision.HOLD, "TEST_HOLD", CompiledCondition.leaf("counterparty.is_new", "eq", True))]
    )
    manager = SessionManager(compiler=_compiler_for(ruleset))
    transport = httpx.ASGITransport(app=create_app(manager))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        await _post(client, session_start())
        response = await _post(client, transfer(2, amount=1000, counterparty_id="X-A"))

        body = response.json()
        assert body["decision"] == "HOLD"
        assert body["facts"] == {"counterparty.is_new": True}
        assert list(body.keys()) == [
            "decision",
            "reason_codes",
            "matched_rules",
            "actions",
            "balance_after",
            "facts",
            "explanation",
        ]


async def test_an_internal_transfer_credits_the_counterparty(
    client: httpx.AsyncClient, manager: SessionManager
) -> None:
    """An approved ``INTERNAL`` transfer credits the counterparty."""
    await _post(
        client,
        session_start(
            accounts=[
                {"account_id": "A-1", "balance": 100000},
                {"account_id": "A-2", "balance": 500},
            ]
        ),
    )
    response = await _post(client, transfer(2, amount=15000, counterparty_id="A-2", rail="INTERNAL"))
    assert response.json()["decision"] == "APPROVE"

    session = manager.get_session(SESSION_ID)
    assert session is not None
    assert session.accounts["A-1"].balance == 100000 - 15000
    assert session.accounts["A-2"].balance == 500 + 15000


async def test_the_ack_body_has_exactly_four_keys(client: httpx.AsyncClient) -> None:
    """The ACK body matches the golden reference shape."""
    await _post(client, session_start())
    response = await _post(client, login(2))

    assert response.json() == {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


async def test_a_session_start_at_a_seq_other_than_one_is_rejected(
    client: httpx.AsyncClient,
) -> None:
    """A ``SESSION_START`` must open the session at ``seq == 1``."""
    response = await _post(client, session_start(seq=2))
    assert response.status_code == 400
    assert response.json() == {"error": "INVALID_FIELD"}


# ---------------------------------------------------------------------------
# Explanation format
# ---------------------------------------------------------------------------


def test_format_explanation_matches_the_golden_shape() -> None:
    """The explanation uses the golden reference format."""
    explanation = format_explanation(
        "HOLD",
        ["R-ATO-03"],
        ["ACCOUNT_TAKEOVER"],
        {
            "f.mins_since_sim_swap": 15,
            "counterparty.is_new": True,
            "f.out_count_10m": 0,
        },
    )
    assert explanation == (
        "HOLD by R-ATO-03 (ACCOUNT_TAKEOVER); facts: "
        "f.mins_since_sim_swap=15, counterparty.is_new=true, f.out_count_10m=0."
    )


def test_format_explanation_without_a_matched_rule() -> None:
    """A default decision says so."""
    assert format_explanation("APPROVE", [], ["NONE"], {}) == "APPROVE by default (reason: NONE)."


def test_format_explanation_renders_booleans_in_lowercase() -> None:
    """Booleans render as ``true`` / ``false``."""
    explanation = format_explanation("DECLINE", ["R-1"], ["WHY"], {"f.a": False, "f.b": True})
    assert "f.a=false" in explanation
    assert "f.b=true" in explanation


# ---------------------------------------------------------------------------
# Canonical hashing
# ---------------------------------------------------------------------------


def test_canonical_hash_is_key_order_independent() -> None:
    """Key order does not change the hash."""
    assert canonical_payload_hash({"a": 1, "b": 2}) == canonical_payload_hash({"b": 2, "a": 1})


def test_canonical_hash_distinguishes_types() -> None:
    """``1``, ``1.0`` and ``true`` are different payloads."""
    assert canonical_payload_hash({"a": 1}) != canonical_payload_hash({"a": 1.0})
    assert canonical_payload_hash({"a": 1}) != canonical_payload_hash({"a": True})


def test_canonical_hash_distinguishes_values() -> None:
    """A changed amount changes the hash."""
    assert canonical_payload_hash({"amount": 1}) != canonical_payload_hash({"amount": 2})


# ---------------------------------------------------------------------------
# Golden regression (Night_Watch_Night_0.json)
# ---------------------------------------------------------------------------


async def test_golden_non_money_events_still_return_the_ack_body(
    client: httpx.AsyncClient,
) -> None:
    """The golden reference deliveries still return their golden bodies."""
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))

    for delivery in golden["deliveries"]:
        event = delivery["event"]
        expected = delivery["body"]
        response = await _post(client, event)

        assert response.status_code == delivery["status"], event["seq"]
        if expected["decision"] == "ACK":
            assert response.json() == expected, event["seq"]
