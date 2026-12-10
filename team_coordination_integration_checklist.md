# Team Integration & Pre-Submission Checklist

## Shared Module Interfaces (Do Not Break These Signatures)

### 1. `feature_extractor.py` → `rule_engine.py`
```python
def compute_facts(
    event: dict,
    session_state: SessionState,
    required_keywords: set[str]
) -> dict[str, Any]:
    """
    Returns a dict mapping every keyword in `required_keywords` to its computed
    value (int, str, bool) or None if missing/inapplicable.
    """
```

### 2. `compiler.py` → `session_manager.py`
```python
async def compile_ruleset(raw_ruleset: dict) -> CompiledRuleset:
    """
    Compiles raw English rules into ASTs.
    Raises CompilationError if any rule cannot be parsed or maps to invalid AST.
    """
```

### 3. `rule_engine.py` → `session_manager.py`
```python
def evaluate_ruleset(
    compiled_ruleset: CompiledRuleset,
    event: dict,
    session_state: SessionState
) -> RuleEvalResult:
    """
    Returns:
      - decision: "APPROVE" | "HOLD" | "DECLINE"
      - reason_codes: list[str]
      - matched_rules: list[str]
      - freeze: bool
      - facts: dict[str, Any]  # Only facts read by enabled rules
    """
```

---

### 4. `app/models.py` → `app/validators.py` → `app/main.py` (ADDED — Person 1, Phase 1)

**File:** `app/models.py` — wire schemas (Pydantic v2, `extra="ignore"`, `strict=True`).

```python
# Envelope + one model per event type (15 total).
class NightWatchEvent(BaseModel):        # session_id, seq, type, ts, received_at
class SessionStartEvent(NightWatchEvent)      # + config: ConfigBlock
class SessionEndEvent(NightWatchEvent)        # SESSION_END
class RulesUpdateEvent(NightWatchEvent)       # + rules: RulesetBlock
class TransferEvent(NightWatchEvent)          # account_id, rail, counterparty, amount, memo?
class MfsCashoutEvent(NightWatchEvent)        # account_id, amount, entry_mode?
class CardTxnEvent(NightWatchEvent)           # account_id, amount, merchant?, entry_mode?
class BillPayEvent(NightWatchEvent)           # account_id, amount, biller?, entry_mode?
class SalaryCreditEvent(NightWatchEvent)      # account_id, amount
class RemittanceInEvent(NightWatchEvent)      # account_id, amount
class LoginEvent(NightWatchEvent)             # device_id?, geo?, success
class DeviceChangeEvent(NightWatchEvent)
class SimSwapEvent(NightWatchEvent)
class PasswordResetEvent(NightWatchEvent)
class BeneficiaryAddEvent(NightWatchEvent)    # + beneficiary: BeneficiaryBlock
class AnalystVerdictEvent(NightWatchEvent)    # ref_seq, verdict

# Nested blocks.
class CustomerBlock(BaseModel)       # id, segment?, age_band?, avg_monthly_out?, ...
class CounterpartyBlock(BaseModel)   # account_id, bank?, name?, first_seen?
class MerchantBlock(BaseModel)
class BeneficiaryBlock(BaseModel)
class AccountBlock(BaseModel)        # account_id, customer_id?, balance, frozen
class ConfigBlock(BaseModel)         # night_start?, night_end?, hold_capacity_per_hour,
                                    # gap_timeout_ms, accounts[], rules?
class RulesetBlock(BaseModel)        # version?, default, rules[]
class RuleBlock(BaseModel)           # id, priority, enabled, text
class DefaultDecisionBlock(BaseModel) # decision, reason

# Responses.
class DecisionResponse(BaseModel)   # decision, reason_codes, matched_rules, actions,
                                    # balance_after?, facts?, explanation?
class ErrorResponse(BaseModel)      # error
class ActionBlock(BaseModel)        # type, account_id?

# Lookup tables (import these; do not re-declare).
EVENT_TYPES: tuple[str, ...]            # all 15 type names
EVENT_MODELS: dict[str, type[NightWatchEvent]]  # type name -> model class
MONEY_IN_EVENT_TYPES / MONEY_OUT_EVENT_TYPES / NON_MONEY_EVENT_TYPES: frozenset[str]
RAIL_VALUES / ENTRY_MODE_VALUES / SEGMENT_VALUES / AGE_BAND_VALUES / VERDICT_VALUES
```

**File:** `app/validators.py` — the HTTP 400 validation pipeline (spec.md §2 order).

```python
# Error codes (import these, do not re-declare).
MALFORMED_JSON = "MALFORMED_JSON"
UNKNOWN_TYPE   = "UNKNOWN_TYPE"
MISSING_FIELD  = "MISSING_FIELD"
INVALID_FIELD  = "INVALID_FIELD"
UNKNOWN_SESSION = "UNKNOWN_SESSION"
UNKNOWN_ACCOUNT = "UNKNOWN_ACCOUNT"

@dataclass(frozen=True, slots=True)
class ValidationOutcome:
    event: NightWatchEvent | None = None
    error_code: str | None = None
    status_code: int = 400
    detail: str | None = None
    raw_payload: Mapping[str, Any] | None = None
    @property
    def ok(self) -> bool: ...

@dataclass(frozen=True, slots=True)
class SessionContext:
    session_id: str
    started: bool = False          # a valid SESSION_START was accepted
    account_ids: frozenset[str] = frozenset()   # config.accounts ids

def parse_request_body(body: bytes | str) -> tuple[dict[str, Any] | None, str | None]:
    """Step 1. Returns (payload, None) or (None, MALFORMED_JSON)."""

def validate_event_payload(payload: Mapping[str, Any]) -> ValidationOutcome:
    """Steps 2-4. MISSING_FIELD / INVALID_FIELD / UNKNOWN_TYPE."""

def check_session_known(event: NightWatchEvent, context: SessionContext) -> ValidationOutcome:
    """Step 5. UNKNOWN_SESSION."""

def check_accounts_known(event: NightWatchEvent, context: SessionContext) -> ValidationOutcome:
    """Step 6. UNKNOWN_ACCOUNT."""
```

**File:** `app/main.py` — the FastAPI application.

```python
app = create_app()                  # the ASGI app: `uvicorn app.main:app`
def create_app(manager: SessionManager | None = None) -> FastAPI
```

**File:** `app/session_manager.py` — Person 1 stub, **Person 2 replaces the body**.

```python
class SessionManager:
    def get_session(self, session_id: str) -> SessionState | None
    def is_started(self, session_id: str) -> bool
    def account_ids(self, session_id: str) -> frozenset[str]
    def reset(self) -> None
    async def process_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]

session_manager = SessionManager()   # process-wide singleton
```

> **Person 2 — integration note.** `app/main.py` calls
> `await session_manager.process_event(raw_payload)` and serialises
> `(status, body)` verbatim. Keep that signature and the API layer needs no
> changes. The API layer already enforces steps 1-6 of spec.md §2 before
> `process_event` is reached, so `process_event` never sees a malformed
> payload. Phase 1 returns the ACK body for every event; replace the body of
> `process_event` with the 7-step pipeline (spec.md §4) plus the sequencing
> engine (spec.md §3: `completed`, `stale_seqs`, `waiters`, `state_lock`).

---

## Person 1 — Phase 1 Deliverables (Infra, Networking & Validation)

### Application & Wiring
- [x] `app/main.py` — FastAPI app factory `create_app(manager=None)`; ASGI app `app`.
- [x] `GET /health` returns `200` `{"status": "ok"}` (verified live over HTTP).
- [x] `POST /decide` accepts a **raw** JSON body (no typed FastAPI body model), so the
      spec error codes are produced instead of FastAPI's default `422` envelope.
- [x] `POST /decide` runs the full validation pipeline **before** any state mutation.
- [x] `app/session_manager.py` — `process_event` stub is runnable end-to-end and returns
      valid ACK responses for `SESSION_START` and all non-money events.
- [x] Single-worker deployment (`--workers 1`) so in-memory session state stays
      consistent across concurrent requests.

### Strict Schemas (`app/models.py`)
- [x] Envelope model with `session_id`, `seq`, `type`, `ts`, `received_at`.
- [x] All 15 event-type models: `SESSION_START`, `SESSION_END`, `RULES_UPDATE`,
      `TRANSFER`, `MFS_CASHOUT`, `CARD_TXN`, `BILL_PAY`, `SALARY_CREDIT`,
      `REMITTANCE_IN`, `LOGIN`, `DEVICE_CHANGE`, `SIM_SWAP`, `PASSWORD_RESET`,
      `BENEFICIARY_ADD`, `ANALYST_VERDICT`.
- [x] Nested blocks: `customer`, `counterparty`, `merchant`, `beneficiary`, `config`
      (plus `account`, `ruleset`, `rule`, `default`).
- [x] Unknown/extra JSON fields are ignored cleanly (`extra="ignore"`).
- [x] Strict typing (`strict=True`): booleans are rejected where integers are
      required; no string→int or string→datetime coercion.
- [x] `memo` is optional and nullable; `counterparty.first_seen` is a **required key**
      whose value may be `null`.
- [x] Response models: `decision`, `reason_codes`, `matched_rules`, `actions`,
      `balance_after`, `facts`, `explanation`; error body `{"error": "<CODE>"}`.

### HTTP 400 Validation Pipeline (`app/validators.py`)
- [x] `400 MALFORMED_JSON` — invalid JSON or the root is not a JSON object.
- [x] `400 MISSING_FIELD` — required field absent or explicitly `null`.
- [x] `400 INVALID_FIELD` — wrong JSON type, non-positive/non-integer `amount`,
      invalid `seq`, malformed ISO-8601 `ts`/`received_at`, invalid enum values
      (`rail`, `entry_mode`, `verdict`, `segment`, `age_band`).
- [x] `400 UNKNOWN_TYPE` — `type` missing or not one of the 15 valid event types.
- [x] `400 UNKNOWN_SESSION` — no valid `SESSION_START` for the `session_id`.
- [x] `400 UNKNOWN_ACCOUNT` — money event `account_id`, or an `INTERNAL` transfer's
      `counterparty.account_id`, is not in `config.accounts`.
- [x] Validation order matches spec.md §2 exactly; 400 errors never consume `seq`
      nor mutate session state.

### Deployment & Hosting
- [x] `requirements.txt` — pinned `fastapi`, `uvicorn[standard]`, `pydantic`, `pytest`,
      `httpx` (+ `pytest-asyncio`, `httpx2` for Starlette 1.10's TestClient).
- [x] `Dockerfile` — python:3.13-slim, `--workers 1`, `EXPOSE 8000`.
- [x] `render.yaml` — Render blueprint, `healthCheckPath: /health`, `plan: free`.
- [x] `Procfile` — `web: uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`.

### Verification (`tests/test_phase1_validation.py`)
- [x] `GET /health` returns `200` `{"status": "ok"}`.
- [x] Every event in `Night_Watch_Night_0.json` parses through the Pydantic request
      schemas with **zero** false-positive validation errors (7/7 events).
- [x] Every golden event is accepted end-to-end by `POST /decide` (`200`).
- [x] Every golden **non-money** event returns exactly the golden ACK body.
- [x] All six HTTP 400 codes tested with exact status codes and exact JSON bodies.
- [x] Full suite green: `113 passed` (`pytest` from the repo root, `.venv` active).

---

## Pre-Submission Verification Checklist (Complete by 9:45 PM)
- [ ] `GET /health` returns `200` `{"status": "ok"}` in `< 1s`.
- [ ] `Night_Watch_Night_0.json` passes 100% of assertions (every status code, decision, reason_code, matched_rule, action, balance_after, and fact value).
      *Phase 1 covers acceptance (HTTP status) + non-money ACK bodies. Full decision assertions need the Person 2 rule engine.*
- [ ] Out-of-order test: sending `seq=4` then `seq=3` within 100ms processes `seq=3` first and returns both accurately.
- [ ] Dropped event test: skipping `seq=3` waits ~1500ms, processes `seq=4`, and returns `409 STALE_SEQ` if `seq=3` arrives 4s later.
- [ ] Idempotency test: resending `seq=3` with identical payload returns exact original response even after `RULES_UPDATE`; resending with modified payload returns `409 PAYLOAD_MISMATCH`.
- [ ] Freeze + Money-in test: frozen account declines `TRANSFER` with `ACCOUNT_FROZEN`, accepts `SALARY_CREDIT`, and stays frozen afterward.
- [ ] Analyst verdict test: `FRAUD` verdict on a `TRANSFER` sets `counterparty.confirmed_fraud = True` for subsequent transfers to that payee.
- [ ] Uptime monitor (UptimeRobot / Cron-Job) pinging `/health` every 5 minutes if hosted on Render Free Tier.
- [ ] Form submitted before **10:00 PM BST** with: (1) Base HTTPS URL, (2) GitHub Repo URL, (3) Explanation Video URL.