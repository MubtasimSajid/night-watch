r"""
Night Watch — Phase 1 verification (Person 1: Infra, Networking & Validation).

Run:  .venv\Scripts\python.exe -m pytest tests/test_phase1_validation.py -v

Covers:

* ``GET /health`` -> ``200`` ``{"status": "ok"}``.
* Every event in ``Night_Watch_Night_0.json`` parses through the Pydantic
  request schemas with **zero** validation errors (no false positives).
* Every HTTP 400 error code required by spec.md §2, with the exact status
  code and the exact ``{"error": "<CODE>"}`` body.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.main import create_app  # noqa: E402
from app.models import EVENT_MODELS, EVENT_TYPES, NON_MONEY_EVENT_TYPES  # noqa: E402
from app.session_manager import SessionManager  # noqa: E402
from app.validators import (  # noqa: E402
    MALFORMED_JSON,
    MISSING_FIELD,
    INVALID_FIELD,
    UNKNOWN_ACCOUNT,
    UNKNOWN_SESSION,
    UNKNOWN_TYPE,
)

GOLDEN_PATH = ROOT / "Night_Watch_Night_0.json"

SESSION_START = {
    "session_id": "S-900",
    "seq": 1,
    "type": "SESSION_START",
    "ts": "2026-12-10T22:30:00+06:00",
    "received_at": "2026-12-10T22:30:00+06:00",
    "config": {
        "night_start": "2026-12-10T22:30:00+06:00",
        "night_end": "2026-12-11T04:00:00+06:00",
        "hold_capacity_per_hour": 5,
        "gap_timeout_ms": 1500,
        "accounts": [
            {"account_id": "A-113", "customer_id": "C-113", "balance": 80000}
        ],
        "rules": {
            "version": "R-1",
            "default": {"decision": "APPROVE", "reason": "NONE"},
            "rules": [],
        },
    },
}

TRANSFER = {
    "session_id": "S-900",
    "seq": 2,
    "type": "TRANSFER",
    "ts": "2026-12-10T22:40:00+06:00",
    "received_at": "2026-12-10T22:40:00+06:00",
    "customer": {
        "id": "C-113",
        "segment": "SALARIED",
        "age_band": "26-35",
        "avg_monthly_out": 30000,
        "home_geo": "Rajshahi",
        "account_age_days": 1460,
        "last_active_days": 1,
    },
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
    "amount": 15000,
    "memo": "invest bonus",
}


@pytest.fixture()
def manager() -> SessionManager:
    """A fresh session manager per test so cases stay isolated."""
    return SessionManager()


@pytest.fixture()
def client(manager: SessionManager) -> TestClient:
    app = create_app(manager)
    with TestClient(app) as test_client:
        yield test_client


def _golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _post_raw(client: TestClient, body: str, content_type: str = "application/json"):
    return client.post("/decide", content=body, headers={"Content-Type": content_type})


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


def test_health_returns_200_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_responds_under_one_second(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.elapsed.total_seconds() < 1.0


# ---------------------------------------------------------------------------
# Golden file: zero false-positive validation errors
# ---------------------------------------------------------------------------


def test_golden_file_exists_and_has_deliveries() -> None:
    golden = _golden()
    assert golden["deliveries"], "golden file must contain at least one delivery"


def test_every_golden_event_parses_through_request_schemas() -> None:
    """Every golden event must validate with zero errors."""
    golden = _golden()
    for delivery in golden["deliveries"]:
        event = delivery["event"]
        model = EVENT_MODELS[event["type"]]
        parsed = model.model_validate(event)  # raises on any problem
        assert parsed.session_id == event["session_id"]
        assert parsed.seq == event["seq"]
        assert parsed.type == event["type"]


def test_every_golden_event_survives_the_validation_pipeline() -> None:
    """No golden event may trip MALFORMED/MISSING/INVALID/UNKNOWN_TYPE."""
    from app.validators import validate_event_payload

    golden = _golden()
    for delivery in golden["deliveries"]:
        outcome = validate_event_payload(delivery["event"])
        assert outcome.ok, (
            f"seq={delivery['event']['seq']} "
            f"type={delivery['event']['type']} -> {outcome.error_code}: {outcome.detail}"
        )


def test_every_golden_event_is_accepted_end_to_end(client: TestClient) -> None:
    """The golden sequence must be accepted by POST /decide in seq order.

    Phase 1 guarantees **acceptance and HTTP status**, not decision
    semantics: the 7-step rule pipeline (spec.md §4) belongs to Person 2's
    session manager. The golden *bodies* are asserted separately, once the
    rule engine lands.
    """
    golden = _golden()
    for delivery in golden["deliveries"]:
        event = delivery["event"]
        response = client.post("/decide", json=event)
        assert response.status_code == 200, (
            f"seq={event['seq']} -> {response.status_code} {response.text}"
        )
        body = response.json()
        assert "decision" in body
        assert "reason_codes" in body
        assert "matched_rules" in body
        assert "actions" in body


def test_every_golden_non_money_event_returns_the_ack_body(client: TestClient) -> None:
    """Non-money golden events must return exactly the golden ACK body."""
    golden = _golden()
    for delivery in golden["deliveries"]:
        event = delivery["event"]
        if event["type"] not in NON_MONEY_EVENT_TYPES:
            continue
        response = client.post("/decide", json=event)
        assert response.status_code == 200
        assert response.json() == delivery["body"], f"seq={event['seq']}"


def test_all_fifteen_event_types_have_a_request_model() -> None:
    assert len(EVENT_TYPES) == 15
    assert set(EVENT_MODELS) == set(EVENT_TYPES)


def test_extra_unknown_fields_are_ignored(client: TestClient) -> None:
    """Unknown keys must not raise a validation error."""
    event = dict(SESSION_START)
    event["totally_unknown_field"] = {"nested": [1, 2, 3]}
    event["another_one"] = "ignored"
    response = client.post("/decide", json=event)
    assert response.status_code == 200
    assert response.json()["decision"] == "ACK"


def test_extra_unknown_fields_inside_nested_blocks_are_ignored(
    client: TestClient,
) -> None:
    """Unknown keys inside nested blocks are ignored too."""
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    event["counterparty"] = dict(TRANSFER["counterparty"], unknown_nested="x")
    event["customer"] = dict(TRANSFER["customer"], unknown_customer_field=7)
    response = client.post("/decide", json=event)
    assert response.status_code == 200


# ---------------------------------------------------------------------------
# 400 MALFORMED_JSON
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        "{",
        "not json at all",
        '{"session_id": "S-1",}',
        "",
        "[1, 2, 3]",
        '"a string"',
        "42",
        "null",
        "true",
    ],
)
def test_malformed_json_returns_400(client: TestClient, body: str) -> None:
    response = _post_raw(client, body)
    assert response.status_code == 400
    assert response.json() == {"error": MALFORMED_JSON}


def test_malformed_json_for_non_json_content_type(client: TestClient) -> None:
    response = _post_raw(client, "<xml/>", content_type="application/xml")
    assert response.status_code == 400
    assert response.json() == {"error": MALFORMED_JSON}


# ---------------------------------------------------------------------------
# 400 UNKNOWN_TYPE
# ---------------------------------------------------------------------------


def test_unknown_type_returns_400(client: TestClient) -> None:
    event = dict(SESSION_START, type="NOT_A_REAL_TYPE")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_TYPE}


def test_missing_type_returns_400_unknown_type(client: TestClient) -> None:
    event = dict(SESSION_START)
    del event["type"]
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_TYPE}


def test_null_type_returns_400_unknown_type(client: TestClient) -> None:
    event = dict(SESSION_START, type=None)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_TYPE}


def test_non_string_type_returns_400_unknown_type(client: TestClient) -> None:
    event = dict(SESSION_START, type=123)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_TYPE}


# ---------------------------------------------------------------------------
# 400 MISSING_FIELD
# ---------------------------------------------------------------------------


def test_missing_envelope_field_returns_400_missing_field(client: TestClient) -> None:
    for field in ("session_id", "seq", "ts", "received_at"):
        event = dict(SESSION_START)
        del event[field]
        response = client.post("/decide", json=event)
        assert response.status_code == 400, field
        assert response.json() == {"error": MISSING_FIELD}, field


def test_null_envelope_field_returns_400_missing_field(client: TestClient) -> None:
    for field in ("session_id", "seq", "ts", "received_at"):
        event = dict(SESSION_START)
        event[field] = None
        response = client.post("/decide", json=event)
        assert response.status_code == 400, field
        assert response.json() == {"error": MISSING_FIELD}, field


def test_missing_config_on_session_start_returns_400_missing_field(
    client: TestClient,
) -> None:
    event = dict(SESSION_START)
    del event["config"]
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


def test_missing_amount_on_transfer_returns_400_missing_field(
    client: TestClient,
) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    del event["amount"]
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


def test_null_amount_on_transfer_returns_400_missing_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, amount=None)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


def test_missing_account_id_on_transfer_returns_400_missing_field(
    client: TestClient,
) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    del event["account_id"]
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


def test_missing_rail_on_transfer_returns_400_missing_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    del event["rail"]
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


def test_missing_counterparty_on_transfer_returns_400_missing_field(
    client: TestClient,
) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    del event["counterparty"]
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


def test_missing_counterparty_account_id_returns_400_missing_field(
    client: TestClient,
) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    event["counterparty"] = {
        "bank": "Eastern Bank",
        "name": "Rakib Traders",
        "first_seen": None,
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


def test_missing_counterparty_first_seen_key_returns_400_missing_field(
    client: TestClient,
) -> None:
    """``first_seen`` is a required KEY whose value may be null."""
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    event["counterparty"] = {
        "account_id": "X-771",
        "bank": "Eastern Bank",
        "name": "Rakib Traders",
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


def test_null_counterparty_first_seen_value_is_accepted(client: TestClient) -> None:
    """``first_seen: null`` is explicitly allowed."""
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    event["counterparty"] = {
        "account_id": "X-771",
        "bank": "Eastern Bank",
        "name": "Rakib Traders",
        "first_seen": None,
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 200


def test_missing_optional_memo_is_accepted(client: TestClient) -> None:
    """``memo`` is optional and may be absent."""
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    del event["memo"]
    response = client.post("/decide", json=event)
    assert response.status_code == 200


def test_null_optional_memo_is_accepted(client: TestClient) -> None:
    """``memo`` is optional and may be null."""
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, memo=None)
    response = client.post("/decide", json=event)
    assert response.status_code == 200


def test_missing_rules_on_rules_update_returns_400_missing_field(
    client: TestClient,
) -> None:
    client.post("/decide", json=SESSION_START)
    event = {
        "session_id": "S-900",
        "seq": 2,
        "type": "RULES_UPDATE",
        "ts": "2026-12-10T22:35:00+06:00",
        "received_at": "2026-12-10T22:35:00+06:00",
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


def test_missing_verdict_on_analyst_verdict_returns_400_missing_field(
    client: TestClient,
) -> None:
    client.post("/decide", json=SESSION_START)
    event = {
        "session_id": "S-900",
        "seq": 2,
        "type": "ANALYST_VERDICT",
        "ts": "2026-12-10T22:35:00+06:00",
        "received_at": "2026-12-10T22:35:00+06:00",
        "ref_seq": 2,
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": MISSING_FIELD}


# ---------------------------------------------------------------------------
# 400 INVALID_FIELD
# ---------------------------------------------------------------------------


def test_string_amount_returns_400_invalid_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, amount="15000")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_boolean_amount_returns_400_invalid_field(client: TestClient) -> None:
    """Booleans are NOT integers."""
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, amount=True)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_float_amount_returns_400_invalid_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, amount=15000.5)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


@pytest.mark.parametrize("amount", [0, -1, -500])
def test_non_positive_amount_returns_400_invalid_field(
    client: TestClient, amount: int
) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, amount=amount)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_boolean_seq_returns_400_invalid_field(client: TestClient) -> None:
    event = dict(SESSION_START, seq=True)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_zero_seq_returns_400_invalid_field(client: TestClient) -> None:
    event = dict(SESSION_START, seq=0)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_string_seq_returns_400_invalid_field(client: TestClient) -> None:
    event = dict(SESSION_START, seq="1")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


@pytest.mark.parametrize(
    "bad_ts",
    [
        "2026-12-10 22:30:00",
        "2026-12-10T22:30:00",  # no UTC offset
        "not-a-timestamp",
        "2026-13-45T99:99:99+06:00",
    ],
)
def test_malformed_ts_returns_400_invalid_field(client: TestClient, bad_ts: str) -> None:
    event = dict(SESSION_START, ts=bad_ts)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_non_string_ts_returns_400_invalid_field(client: TestClient) -> None:
    event = dict(SESSION_START, ts=1765390200)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_malformed_received_at_returns_400_invalid_field(client: TestClient) -> None:
    event = dict(SESSION_START, received_at="yesterday")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_invalid_rail_returns_400_invalid_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, rail="CARRIER_PIGEON")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_invalid_entry_mode_returns_400_invalid_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    event["type"] = "MFS_CASHOUT"
    event["entry_mode"] = "TELEPATHY"
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_invalid_verdict_returns_400_invalid_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = {
        "session_id": "S-900",
        "seq": 2,
        "type": "ANALYST_VERDICT",
        "ts": "2026-12-10T22:35:00+06:00",
        "received_at": "2026-12-10T22:35:00+06:00",
        "ref_seq": 2,
        "verdict": "MAYBE",
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_invalid_segment_returns_400_invalid_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    event["customer"] = dict(TRANSFER["customer"], segment="ASTRONAUT")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_invalid_age_band_returns_400_invalid_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER)
    event["customer"] = dict(TRANSFER["customer"], age_band="99-100")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_non_string_geo_returns_400_invalid_field(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, geo=12345)
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


def test_non_boolean_success_on_login_returns_400_invalid_field(
    client: TestClient,
) -> None:
    client.post("/decide", json=SESSION_START)
    event = {
        "session_id": "S-900",
        "seq": 2,
        "type": "LOGIN",
        "ts": "2026-12-10T22:35:00+06:00",
        "received_at": "2026-12-10T22:35:00+06:00",
        "success": "yes",
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": INVALID_FIELD}


# ---------------------------------------------------------------------------
# 400 UNKNOWN_SESSION
# ---------------------------------------------------------------------------


def test_event_without_session_start_returns_400_unknown_session(
    client: TestClient,
) -> None:
    event = {
        "session_id": "S-UNKNOWN",
        "seq": 1,
        "type": "LOGIN",
        "ts": "2026-12-10T22:35:00+06:00",
        "received_at": "2026-12-10T22:35:00+06:00",
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_SESSION}


def test_transfer_without_session_start_returns_400_unknown_session(
    client: TestClient,
) -> None:
    event = dict(TRANSFER, session_id="S-UNKNOWN")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_SESSION}


def test_session_start_is_always_allowed(client: TestClient) -> None:
    response = client.post("/decide", json=SESSION_START)
    assert response.status_code == 200
    assert response.json() == {
        "decision": "ACK",
        "reason_codes": ["NONE"],
        "matched_rules": [],
        "actions": [],
    }


def test_unknown_session_check_precedes_unknown_account(client: TestClient) -> None:
    """A bad account in an unknown session reports UNKNOWN_SESSION."""
    event = dict(TRANSFER, session_id="S-UNKNOWN", account_id="A-NOT-THERE")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_SESSION}


# ---------------------------------------------------------------------------
# 400 UNKNOWN_ACCOUNT
# ---------------------------------------------------------------------------


def test_unknown_account_id_returns_400_unknown_account(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, account_id="A-NOT-THERE")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_ACCOUNT}


def test_unknown_account_on_money_in_returns_400_unknown_account(
    client: TestClient,
) -> None:
    client.post("/decide", json=SESSION_START)
    event = {
        "session_id": "S-900",
        "seq": 2,
        "type": "SALARY_CREDIT",
        "ts": "2026-12-10T22:35:00+06:00",
        "received_at": "2026-12-10T22:35:00+06:00",
        "account_id": "A-NOT-THERE",
        "amount": 5000,
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_ACCOUNT}


def test_internal_transfer_with_unknown_counterparty_returns_400_unknown_account(
    client: TestClient,
) -> None:
    """For INTERNAL transfers the counterparty must also be a known account."""
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, rail="INTERNAL")
    response = client.post("/decide", json=event)
    assert response.status_code == 400
    assert response.json() == {"error": UNKNOWN_ACCOUNT}


def test_internal_transfer_with_known_counterparty_is_accepted(
    client: TestClient,
) -> None:
    client.post("/decide", json=SESSION_START)
    event = dict(TRANSFER, rail="INTERNAL")
    event["counterparty"] = dict(TRANSFER["counterparty"], account_id="A-113")
    response = client.post("/decide", json=event)
    assert response.status_code == 200


def test_non_internal_transfer_with_unknown_counterparty_is_accepted(
    client: TestClient,
) -> None:
    """An external (NPSB/BEFTN) counterparty is not in config.accounts."""
    client.post("/decide", json=SESSION_START)
    response = client.post("/decide", json=dict(TRANSFER, rail="NPSB"))
    assert response.status_code == 200


# ---------------------------------------------------------------------------
# ACK shape for non-money events
# ---------------------------------------------------------------------------


def test_non_money_event_returns_ack_shape(client: TestClient) -> None:
    client.post("/decide", json=SESSION_START)
    event = {
        "session_id": "S-900",
        "seq": 2,
        "type": "LOGIN",
        "ts": "2026-12-10T22:35:00+06:00",
        "received_at": "2026-12-10T22:35:00+06:00",
        "success": False,
    }
    response = client.post("/decide", json=event)
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "ACK"
    assert body["reason_codes"] == ["NONE"]
    assert body["matched_rules"] == []
    assert body["actions"] == []


def test_error_responses_carry_only_the_error_key(client: TestClient) -> None:
    """The 400 body must be exactly ``{"error": "<CODE>"}``."""
    response = client.post("/decide", json=dict(SESSION_START, type="NOPE"))
    assert response.status_code == 400
    assert set(response.json()) == {"error"}
