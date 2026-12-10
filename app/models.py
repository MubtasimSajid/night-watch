"""
Night Watch — HTTP wire schemas (Person 1: Infra, Networking & Validation).

This module owns the *wire* contract: the Pydantic models that describe the
JSON body accepted by `POST /decide` and the JSON body returned from it.

Design rules (locked by spec.md §2):

1. **Unknown fields are ignored.** Every model sets
   ``model_config = ConfigDict(extra="ignore")``. A payload carrying extra
   keys must never raise a validation error.
2. **Booleans are not integers.** ``amount``/``seq`` are validated with
   *strict* integer semantics: a JSON ``true`` is a type error, not ``1``.
3. **Required-vs-null is a MISSING_FIELD.** A required key that is present but
   ``null`` is treated exactly like an absent key, except for the documented
   exceptions (``memo`` is optional and nullable; ``counterparty.first_seen``
   is a required KEY whose value may legitimately be ``null``).
4. **Timestamps are strict ISO-8601 with an explicit UTC offset.** A naive
   timestamp, a non-ISO string or a non-string value is an INVALID_FIELD.
5. **The error taxonomy lives in `app/validators.py`.** Pydantic raises
   ``ValidationError``; the validator layer translates it into the exact
   ``{"error": "<CODE>"}`` body and HTTP status required by the spec.

Models are grouped in three layers:

* **Envelope** — ``session_id``, ``seq``, ``type``, ``ts``, ``received_at``.
* **Event models** — one model per event type (15 types total).
* **Response models** — decision responses and the error envelope.

The 15 event types (spec.md §4 + `Night_Watch_Night_0.json`):
``SESSION_START``, ``SESSION_END``, ``RULES_UPDATE``, ``TRANSFER``,
``MFS_CASHOUT``, ``CARD_TXN``, ``BILL_PAY``, ``SALARY_CREDIT``,
``REMITTANCE_IN``, ``LOGIN``, ``DEVICE_CHANGE``, ``SIM_SWAP``,
``PASSWORD_RESET``, ``BENEFICIARY_ADD``, ``ANALYST_VERDICT``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    # Envelope
    "NightWatchEvent",
    # Event types
    "SessionStartEvent",
    "SessionEndEvent",
    "RulesUpdateEvent",
    "TransferEvent",
    "MfsCashoutEvent",
    "CardTxnEvent",
    "BillPayEvent",
    "SalaryCreditEvent",
    "RemittanceInEvent",
    "LoginEvent",
    "DeviceChangeEvent",
    "SimSwapEvent",
    "PasswordResetEvent",
    "BeneficiaryAddEvent",
    "AnalystVerdictEvent",
    # Nested blocks
    "CustomerBlock",
    "CounterpartyBlock",
    "MerchantBlock",
    "BeneficiaryBlock",
    "AccountBlock",
    "ConfigBlock",
    "RulesetBlock",
    "RuleBlock",
    "DefaultDecisionBlock",
    # Responses
    "DecisionResponse",
    "ErrorResponse",
    "ActionBlock",
    # Enums / constants
    "EVENT_TYPES",
    "EVENT_MODELS",
    "MONEY_IN_EVENT_TYPES",
    "MONEY_OUT_EVENT_TYPES",
    "NON_MONEY_EVENT_TYPES",
    "RAIL_VALUES",
    "ENTRY_MODE_VALUES",
    "SEGMENT_VALUES",
    "AGE_BAND_VALUES",
    "VERDICT_VALUES",
    "DECISION_VALUES",
]


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

RAIL_VALUES: tuple[str, ...] = ("NPSB", "BEFTN", "INTERNAL")
ENTRY_MODE_VALUES: tuple[str, ...] = ("CARD", "CASH", "CHEQUE", "TRANSFER")
SEGMENT_VALUES: tuple[str, ...] = ("SALARIED", "BUSINESS", "STUDENT", "OTHER")
AGE_BAND_VALUES: tuple[str, ...] = ("18-25", "26-35", "36-45", "46-60", "60+")
VERDICT_VALUES: tuple[str, ...] = ("FRAUD", "LEGIT")
DECISION_VALUES: tuple[str, ...] = ("APPROVE", "HOLD", "DECLINE", "ACK")

#: All 15 valid event types (spec.md §2 step 4).
EVENT_TYPES: tuple[str, ...] = (
    "SESSION_START",
    "SESSION_END",
    "RULES_UPDATE",
    "TRANSFER",
    "MFS_CASHOUT",
    "CARD_TXN",
    "BILL_PAY",
    "SALARY_CREDIT",
    "REMITTANCE_IN",
    "LOGIN",
    "DEVICE_CHANGE",
    "SIM_SWAP",
    "PASSWORD_RESET",
    "BENEFICIARY_ADD",
    "ANALYST_VERDICT",
)

MONEY_IN_EVENT_TYPES: frozenset[str] = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_EVENT_TYPES: frozenset[str] = frozenset(
    {"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"}
)
NON_MONEY_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "SESSION_START",
        "SESSION_END",
        "RULES_UPDATE",
        "LOGIN",
        "DEVICE_CHANGE",
        "SIM_SWAP",
        "PASSWORD_RESET",
        "BENEFICIARY_ADD",
        "ANALYST_VERDICT",
    }
)


# ---------------------------------------------------------------------------
# Shared validators
# ---------------------------------------------------------------------------


def validate_iso_timestamp(value: Any) -> datetime:
    """Parse a strict ISO-8601 timestamp that carries a UTC offset.

    ``datetime.fromisoformat`` on Python 3.11+ accepts most ISO-8601 forms but
    silently returns a naive datetime when the offset is omitted. The spec
    mandates an explicit offset (``YYYY-MM-DDTHH:MM:SS+06:00``), so a naive
    value is rejected as INVALID_FIELD.
    """
    if not isinstance(value, str):
        raise ValueError("timestamp must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"malformed ISO-8601 timestamp: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"timestamp must carry a UTC offset: {value!r}")
    return parsed


def validate_amount(value: Any) -> int:
    """Amounts must be positive integers; booleans are explicitly rejected."""
    if isinstance(value, bool):
        raise ValueError("amount must be an integer, not a boolean")
    if not isinstance(value, int):
        raise ValueError("amount must be an integer")
    if value <= 0:
        raise ValueError("amount must be greater than zero")
    return value


def validate_seq(value: Any) -> int:
    """``seq`` is a positive integer; booleans are explicitly rejected."""
    if isinstance(value, bool):
        raise ValueError("seq must be an integer, not a boolean")
    if not isinstance(value, int):
        raise ValueError("seq must be an integer")
    if value < 1:
        raise ValueError("seq must be >= 1")
    return value


def _require_non_empty_str(value: Any, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    if not value.strip():
        raise ValueError(f"{field} must not be empty")
    return value


# ---------------------------------------------------------------------------
# Base configuration
# ---------------------------------------------------------------------------


class _WireModel(BaseModel):
    """Base for every wire model.

    Two config decisions matter:

    * ``extra="ignore"`` — unknown JSON keys are dropped, never rejected.
    * ``strict=True`` — JSON types are honoured exactly. Pydantic's default
      (lax) mode would coerce ``"15000"`` into ``15000`` and
      ``"2026-12-10T22:30:00+06:00"`` into a datetime; the spec requires a
      wrong JSON type to be an ``INVALID_FIELD``.
    """

    model_config = ConfigDict(extra="ignore", populate_by_name=True, strict=True)


# ---------------------------------------------------------------------------
# Nested blocks
# ---------------------------------------------------------------------------


class CustomerBlock(_WireModel):
    """Customer profile attached to most events."""

    id: str
    segment: str | None = None
    age_band: str | None = None
    avg_monthly_out: int | None = None
    home_geo: str | None = None
    account_age_days: int | None = None
    last_active_days: int | None = None

    @field_validator("segment")
    @classmethod
    def _check_segment(cls, value: str | None) -> str | None:
        if value is not None and value not in SEGMENT_VALUES:
            raise ValueError(f"segment must be one of {list(SEGMENT_VALUES)}")
        return value

    @field_validator("age_band")
    @classmethod
    def _check_age_band(cls, value: str | None) -> str | None:
        if value is not None and value not in AGE_BAND_VALUES:
            raise ValueError(f"age_band must be one of {list(AGE_BAND_VALUES)}")
        return value

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "customer.id")


class CounterpartyBlock(_WireModel):
    """Transfer counterparty.

    ``first_seen`` is a REQUIRED key whose value may be ``null`` (the payee may
    be brand new). Key presence is enforced by the request validator layer
    because Pydantic cannot distinguish "absent" from "null" on an
    ``Optional`` field.
    """

    account_id: str
    bank: str | None = None
    name: str | None = None
    first_seen: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def _parse_first_seen(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("first_seen"), str):
            data = dict(data)
            data["first_seen"] = validate_iso_timestamp(data["first_seen"])
        return data

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "counterparty.account_id")


class MerchantBlock(_WireModel):
    """Merchant descriptor for ``CARD_TXN``."""

    merchant_id: str | None = None
    name: str | None = None
    category: str | None = None
    city: str | None = None
    first_seen: datetime | None = None

    @model_validator(mode="before")
    @classmethod
    def _parse_first_seen(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("first_seen"), str):
            data = dict(data)
            data["first_seen"] = validate_iso_timestamp(data["first_seen"])
        return data


class BeneficiaryBlock(_WireModel):
    """Beneficiary descriptor for ``BENEFICIARY_ADD``."""

    account_id: str
    bank: str | None = None
    name: str | None = None
    added_via: str | None = None

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "beneficiary.account_id")


class AccountBlock(_WireModel):
    """One entry of ``config.accounts``."""

    account_id: str
    customer_id: str | None = None
    balance: int = 0
    frozen: bool = False

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "account_id")

    @field_validator("balance")
    @classmethod
    def _check_balance(cls, value: int) -> int:
        if isinstance(value, bool):
            raise ValueError("balance must be an integer, not a boolean")
        return value


class DefaultDecisionBlock(_WireModel):
    """Fallback decision applied when no rule matches."""

    decision: str = "APPROVE"
    reason: str = "NONE"

    @field_validator("decision")
    @classmethod
    def _check_decision(cls, value: str) -> str:
        if value not in ("APPROVE", "HOLD", "DECLINE"):
            raise ValueError("default.decision must be APPROVE, HOLD or DECLINE")
        return value


class RuleBlock(_WireModel):
    """One English-language rule inside a ruleset."""

    id: str
    priority: int = 0
    enabled: bool = True
    text: str = ""

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "rule.id")

    @field_validator("priority")
    @classmethod
    def _check_priority(cls, value: int) -> int:
        if isinstance(value, bool):
            raise ValueError("priority must be an integer, not a boolean")
        return value


class RulesetBlock(_WireModel):
    """A ruleset as carried by ``SESSION_START`` / ``RULES_UPDATE``."""

    version: str | None = None
    default: DefaultDecisionBlock = Field(default_factory=DefaultDecisionBlock)
    rules: list[RuleBlock] = Field(default_factory=list)


class ConfigBlock(_WireModel):
    """The ``config`` block of a ``SESSION_START`` event."""

    night_start: datetime | None = None
    night_end: datetime | None = None
    hold_capacity_per_hour: int = 3
    gap_timeout_ms: int = 1500
    accounts: list[AccountBlock] = Field(default_factory=list)
    rules: RulesetBlock | None = None

    @model_validator(mode="before")
    @classmethod
    def _parse_night_window(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        for key in ("night_start", "night_end"):
            if key in data and isinstance(data[key], str):
                data = dict(data)
                data[key] = validate_iso_timestamp(data[key])
        return data

    @field_validator("hold_capacity_per_hour", "gap_timeout_ms")
    @classmethod
    def _check_non_negative_int(cls, value: int) -> int:
        if isinstance(value, bool):
            raise ValueError("value must be an integer, not a boolean")
        if value < 0:
            raise ValueError("value must be non-negative")
        return value


# ---------------------------------------------------------------------------
# Envelope + events
# ---------------------------------------------------------------------------


class NightWatchEvent(_WireModel):
    """The common envelope shared by every event.

    Subclasses add the type-specific required fields. ``type`` is validated
    against the 15 known event types; an unknown value is reported as
    ``UNKNOWN_TYPE`` by the validator layer.
    """

    session_id: str
    seq: int
    type: str
    ts: datetime
    received_at: datetime

    @model_validator(mode="before")
    @classmethod
    def _parse_timestamps(cls, data: Any) -> Any:
        """Parse the envelope timestamps from strict ISO-8601 strings.

        In strict mode Pydantic accepts ``datetime`` instances only, so the
        string form is converted here — and only after
        ``validate_iso_timestamp`` has rejected naive or malformed values.
        """
        if not isinstance(data, dict):
            return data
        for key in ("ts", "received_at"):
            if key in data and isinstance(data[key], str):
                data = dict(data)
                data[key] = validate_iso_timestamp(data[key])
        return data

    @field_validator("session_id")
    @classmethod
    def _check_session_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "session_id")

    @field_validator("seq")
    @classmethod
    def _check_seq(cls, value: int) -> int:
        return validate_seq(value)

    @field_validator("type")
    @classmethod
    def _check_type(cls, value: str) -> str:
        if value not in EVENT_TYPES:
            raise ValueError(f"unknown event type: {value!r}")
        return value


class SessionStartEvent(NightWatchEvent):
    """Opens a session and seeds accounts + ruleset."""

    type: Literal["SESSION_START"]
    config: ConfigBlock


class SessionEndEvent(NightWatchEvent):
    """Closes a session."""

    type: Literal["SESSION_END"]


class RulesUpdateEvent(NightWatchEvent):
    """Swaps the active ruleset."""

    type: Literal["RULES_UPDATE"]
    rules: RulesetBlock


class TransferEvent(NightWatchEvent):
    """Money-out transfer to a counterparty."""

    type: Literal["TRANSFER"]
    customer: CustomerBlock | None = None
    account_id: str
    rail: str
    device_id: str | None = None
    geo: str | None = None
    counterparty: CounterpartyBlock
    amount: int
    memo: str | None = None

    @field_validator("rail")
    @classmethod
    def _check_rail(cls, value: str) -> str:
        if value not in RAIL_VALUES:
            raise ValueError(f"rail must be one of {list(RAIL_VALUES)}")
        return value

    @field_validator("amount")
    @classmethod
    def _check_amount(cls, value: int) -> int:
        return validate_amount(value)

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "account_id")


class MfsCashoutEvent(NightWatchEvent):
    """Money-out mobile financial service cash-out."""

    type: Literal["MFS_CASHOUT"]
    customer: CustomerBlock | None = None
    account_id: str
    amount: int
    entry_mode: str | None = None
    device_id: str | None = None
    geo: str | None = None
    counterparty: CounterpartyBlock | None = None
    memo: str | None = None

    @field_validator("amount")
    @classmethod
    def _check_amount(cls, value: int) -> int:
        return validate_amount(value)

    @field_validator("entry_mode")
    @classmethod
    def _check_entry_mode(cls, value: str | None) -> str | None:
        if value is not None and value not in ENTRY_MODE_VALUES:
            raise ValueError(f"entry_mode must be one of {list(ENTRY_MODE_VALUES)}")
        return value

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "account_id")


class CardTxnEvent(NightWatchEvent):
    """Money-out card transaction."""

    type: Literal["CARD_TXN"]
    customer: CustomerBlock | None = None
    account_id: str
    amount: int
    merchant: MerchantBlock | None = None
    device_id: str | None = None
    geo: str | None = None
    entry_mode: str | None = None
    memo: str | None = None

    @field_validator("amount")
    @classmethod
    def _check_amount(cls, value: int) -> int:
        return validate_amount(value)

    @field_validator("entry_mode")
    @classmethod
    def _check_entry_mode(cls, value: str | None) -> str | None:
        if value is not None and value not in ENTRY_MODE_VALUES:
            raise ValueError(f"entry_mode must be one of {list(ENTRY_MODE_VALUES)}")
        return value

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "account_id")


class BillPayEvent(NightWatchEvent):
    """Money-out bill payment."""

    type: Literal["BILL_PAY"]
    customer: CustomerBlock | None = None
    account_id: str
    amount: int
    biller: str | None = None
    bill_type: str | None = None
    entry_mode: str | None = None
    device_id: str | None = None
    geo: str | None = None
    memo: str | None = None

    @field_validator("amount")
    @classmethod
    def _check_amount(cls, value: int) -> int:
        return validate_amount(value)

    @field_validator("entry_mode")
    @classmethod
    def _check_entry_mode(cls, value: str | None) -> str | None:
        if value is not None and value not in ENTRY_MODE_VALUES:
            raise ValueError(f"entry_mode must be one of {list(ENTRY_MODE_VALUES)}")
        return value

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "account_id")


class SalaryCreditEvent(NightWatchEvent):
    """Money-in salary credit."""

    type: Literal["SALARY_CREDIT"]
    customer: CustomerBlock | None = None
    account_id: str
    amount: int
    source: str | None = None
    memo: str | None = None

    @field_validator("amount")
    @classmethod
    def _check_amount(cls, value: int) -> int:
        return validate_amount(value)

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "account_id")


class RemittanceInEvent(NightWatchEvent):
    """Money-in remittance."""

    type: Literal["REMITTANCE_IN"]
    customer: CustomerBlock | None = None
    account_id: str
    amount: int
    source: str | None = None
    sender_country: str | None = None
    memo: str | None = None

    @field_validator("amount")
    @classmethod
    def _check_amount(cls, value: int) -> int:
        return validate_amount(value)

    @field_validator("account_id")
    @classmethod
    def _check_account_id(cls, value: str) -> str:
        return _require_non_empty_str(value, "account_id")


class LoginEvent(NightWatchEvent):
    """Non-money authentication event."""

    type: Literal["LOGIN"]
    customer: CustomerBlock | None = None
    device_id: str | None = None
    geo: str | None = None
    success: bool = True


class DeviceChangeEvent(NightWatchEvent):
    """Non-money device change event."""

    type: Literal["DEVICE_CHANGE"]
    customer: CustomerBlock | None = None
    device_id: str | None = None
    new_device_id: str | None = None
    geo: str | None = None


class SimSwapEvent(NightWatchEvent):
    """Non-money SIM swap event."""

    type: Literal["SIM_SWAP"]
    customer: CustomerBlock | None = None
    device_id: str | None = None
    geo: str | None = None
    operator: str | None = None


class PasswordResetEvent(NightWatchEvent):
    """Non-money password reset event."""

    type: Literal["PASSWORD_RESET"]
    customer: CustomerBlock | None = None
    device_id: str | None = None
    geo: str | None = None
    channel: str | None = None


class BeneficiaryAddEvent(NightWatchEvent):
    """Non-money beneficiary registration event."""

    type: Literal["BENEFICIARY_ADD"]
    customer: CustomerBlock | None = None
    beneficiary: BeneficiaryBlock
    device_id: str | None = None
    geo: str | None = None


class AnalystVerdictEvent(NightWatchEvent):
    """Non-money analyst verdict resolving an earlier event."""

    type: Literal["ANALYST_VERDICT"]
    ref_seq: int
    verdict: str
    customer: CustomerBlock | None = None
    analyst_id: str | None = None
    note: str | None = None

    @field_validator("ref_seq")
    @classmethod
    def _check_ref_seq(cls, value: int) -> int:
        return validate_seq(value)

    @field_validator("verdict")
    @classmethod
    def _check_verdict(cls, value: str) -> str:
        if value not in VERDICT_VALUES:
            raise ValueError(f"verdict must be one of {list(VERDICT_VALUES)}")
        return value


#: Maps an event type to its request model.
EVENT_MODELS: dict[str, type[NightWatchEvent]] = {
    "SESSION_START": SessionStartEvent,
    "SESSION_END": SessionEndEvent,
    "RULES_UPDATE": RulesUpdateEvent,
    "TRANSFER": TransferEvent,
    "MFS_CASHOUT": MfsCashoutEvent,
    "CARD_TXN": CardTxnEvent,
    "BILL_PAY": BillPayEvent,
    "SALARY_CREDIT": SalaryCreditEvent,
    "REMITTANCE_IN": RemittanceInEvent,
    "LOGIN": LoginEvent,
    "DEVICE_CHANGE": DeviceChangeEvent,
    "SIM_SWAP": SimSwapEvent,
    "PASSWORD_RESET": PasswordResetEvent,
    "BENEFICIARY_ADD": BeneficiaryAddEvent,
    "ANALYST_VERDICT": AnalystVerdictEvent,
}


# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------


class ActionBlock(_WireModel):
    """One side-effect the caller must apply (e.g. freeze an account)."""

    type: str
    account_id: str | None = None


class DecisionResponse(_WireModel):
    """The successful ``POST /decide`` body.

    Field order follows spec.md §4 and `Night_Watch_Night_0.json`:
    ``decision``, ``reason_codes``, ``matched_rules``, ``actions``,
    ``balance_after``, ``facts``, ``explanation``.

    ``balance_after``, ``facts`` and ``explanation`` are omitted for non-money
    events (the spec's ACK shape carries only the first four keys).
    """

    decision: str
    reason_codes: list[str] = Field(default_factory=lambda: ["NONE"])
    matched_rules: list[str] = Field(default_factory=list)
    actions: list[ActionBlock] = Field(default_factory=list)
    balance_after: int | None = None
    facts: dict[str, Any] | None = None
    explanation: str | None = None

    @field_validator("decision")
    @classmethod
    def _check_decision(cls, value: str) -> str:
        if value not in DECISION_VALUES:
            raise ValueError(f"decision must be one of {list(DECISION_VALUES)}")
        return value


class ErrorResponse(_WireModel):
    """The error body: exactly ``{"error": "<CODE>"}``."""

    error: str
