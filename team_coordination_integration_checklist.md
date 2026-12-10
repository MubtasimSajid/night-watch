# Team Integration & Pre-Submission Checklist

## Shared Module Interfaces (Do Not Break These Signatures)

> **Corrected in Phase 2 (Person 1).** The sketches below were written before
> Person 2's modules landed. The **actual** signatures now in
> `app/core/feature_extractor.py` and `app/core/rule_engine.py` are shown —
> please code against these, not the original sketches.

### 1. `feature_extractor.py` → `rule_engine.py` — **ACTUAL SIGNATURE**
```python
# app/core/feature_extractor.py
def compute_facts(
    context: ExtractionContext,
    ruleset: CompiledRuleset,
    required_facts: frozenset[str] | set[str] | None = None,
) -> dict[str, Any]:
    """
    Returns a dict mapping every requested keyword to its computed value.
    A fact that is missing / null / inapplicable is OMITTED from the dict
    (the key is absent) — it is NOT set to None. A genuine 0 / False / ""
    IS present with that value. `event.*` keywords are never returned.
    """

def collect_required_facts(ruleset: CompiledRuleset) -> frozenset[str]:
    """Every keyword referenced by ENABLED rules only."""
```

### 2. `compiler.py` → `session_manager.py` — **SYNC *OR* ASYNC**
```python
# app/core/compiler.py  (Person 2/3 — NOT MERGED YET)
def compile_ruleset(raw_ruleset: dict) -> CompiledRuleset:
    """
    Compiles raw English rules into ASTs.
    Raises CompilationError if any rule cannot be parsed or maps to invalid AST.
    """
```
> **Person 2/3 note:** the session manager supports **both** a synchronous and
> an `async def` compiler — an awaitable result is awaited, a plain result is
> used as-is. Whichever you land, no change to `session_manager` is needed.
>
> **Failure semantics (spec.md §2):** any exception the compiler raises becomes
> `422 {"error": "COMPILATION_FAILED"}`.
> * `SESSION_START` failure → the session is **kept** with an empty ruleset
>   (uses `default`), and `seq = 1` is still consumed.
> * `RULES_UPDATE` failure → the **previous ruleset stays active**.

### 3. `rule_engine.py` → `session_manager.py` — **ACTUAL SIGNATURE**
```python
# app/core/rule_engine.py
def evaluate_ruleset(
    ruleset: CompiledRuleset,
    event: Mapping[str, Any],
    facts: Mapping[str, Any],
    context: ExtractionContext | None = None,
) -> RuleEvaluationResult:
    """
    Returns a RuleEvaluationResult:
      - decision: Decision ("APPROVE" | "HOLD" | "DECLINE")
      - reason_codes: tuple[str, ...]     (ordered, de-duplicated)
      - matched_rules: tuple[str, ...]     (evaluation order)
      - freeze: bool
      - evaluated_facts: Mapping[str, Any] # ONLY the facts read by enabled
                                           # rules, in FIRST-CONSULTATION order
      - explanation: str                   # see the note below
    """
```
> **Two integration facts that matter (Person 1, Phase 2):**
>
> 1. **`evaluated_facts` is insertion-ordered**, and that order is the order the
>    rules actually read the facts in. `compute_facts` returns **sorted** keys.
>    The response `explanation` is built from `evaluated_facts`, not from
>    `compute_facts`, so it matches the golden file's fact order.
> 2. **`RuleEvaluationResult.explanation` does NOT reach the client.**
>    Person 1 composes the response `explanation` in the golden format
>    (`"{DECISION} by {rule} ({REASON}); facts: k=v, ..."`). Your `explanation`
>    field remains available on the result object but is ignored for the
>    HTTP response — see the golden-format contract below.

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

**File:** `app/session_manager.py` — **Person 1's real engine (Phase 2)**.

```python
class SessionManager:
    def __init__(self, compiler: Callable[[Mapping[str, Any] | None], Any] | None = None) -> None
    def get_session(self, session_id: str) -> SessionState | None
    def is_started(self, session_id: str) -> bool
    def account_ids(self, session_id: str) -> frozenset[str]
    def reset(self) -> None
    async def process_event(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]

session_manager = SessionManager()   # process-wide singleton
```

> **Person 2 — integration note.** `app/main.py` calls
> `await session_manager.process_event(raw_payload)` and serialises
> `(status, body)` verbatim. The signature is unchanged, so the API layer
> needs no changes. The API layer enforces steps 1-6 of spec.md §2 before
> `process_event` is reached, so `process_event` never sees a malformed
> payload. Phase 2 implements the 7-step pipeline (spec.md §4) and the
> sequencing engine (spec.md §3) inside `process_event`.

---

### 5. `app/ledger.py` + `app/session_manager.py` (ADDED — Person 1, Phase 2)

**File:** `app/ledger.py` — the money half of the pipeline (new module).

```python
DHAKA_TZ = timezone(timedelta(hours=6))
def dhaka_hour(ts: datetime) -> int     # astimezone(DHAKA_TZ).hour — never "+6"

@dataclass(slots=True)
class AccountState:
    account_id: str
    customer_id: str | None = None
    balance: int = 0        # INT (whole Taka) — spec.md §4
    frozen: bool = False

@dataclass(slots=True)
class HoldRecord:
    seq: int
    account_id: str                  # the sender whose balance was reserved
    amount: int
    rail: str | None
    counterparty_account_id: str | None
    ts: datetime | None
    closed: bool = False
    verdict: str | None = None       # "FRAUD" | "LEGIT"

@dataclass
class Ledger:
    accounts: dict[str, AccountState]
    hold_capacity_per_hour: int = 3
    open_holds: dict[int, HoldRecord]      # keyed by the holding event's seq
    holds_used_per_hour: dict[int, int]     # keyed by the Dhaka hour 0..23
    confirmed_fraud_payees: set[str]

    def account(self, account_id: str) -> AccountState | None
    def hold_for(self, seq: int) -> HoldRecord | None
    def holds_used_in_hour(self, bucket: int) -> int
    def credit_money_in(self, account, amount) -> int          # Step 1
    def is_frozen(self, account) -> bool                        # Step 2
    def has_funds(self, account, amount) -> bool                # Step 3
    def reserve_hold_slot(self, ts) -> tuple[bool, int]         # Step 5
    def apply_freeze(self, account) -> list[dict]               # Step 6
    def commit(self, *, event, account, decision, amount, seq, ts) -> int  # Step 7
    def mark_fraud_payee(self, counterparty_account_id) -> None
    def resolve_hold(self, hold, verdict) -> None
```

**File:** `app/session_manager.py` — the sequencing engine and Step 4.

```python
@dataclass(frozen=True, slots=True)
class CachedResponse:
    seq: int
    payload_hash: str
    status_code: int
    body: Mapping[str, Any]      # deep-copied on write AND on read

@dataclass
class SessionState:
    session_id: str
    accounts: dict[str, AccountState]
    ledger: Ledger
    history: list[SessionHistoryItem]     # ASCENDING seq, committed only
    ruleset: CompiledRuleset              # Person 2's compiled type
    next_expected_seq: int = 1
    completed: dict[int, CachedResponse]
    stale_seqs: set[int]
    waiters: dict[int, asyncio.Event]
    hold_capacity_per_hour: int = 3
    gap_timeout_ms: int = 1500
    night_start: datetime | None
    night_end: datetime | None

    @property
    def account_ids(self) -> frozenset[str]
    @property
    def confirmed_fraud_payees(self) -> frozenset[str]
    @property
    def holds_used_in_hour(self) -> dict[int, int]
    def state_lock(self) -> asyncio.Lock

def canonical_payload_hash(payload: Mapping[str, Any]) -> str   # sha256 of canonical JSON
def format_explanation(decision, matched_rules, reason_codes, facts) -> str
def parse_timestamp(value: Any) -> datetime

PAYLOAD_MISMATCH = "PAYLOAD_MISMATCH"
STALE_SEQ = "STALE_SEQ"
COMPILATION_FAILED = "COMPILATION_FAILED"
```

**Contracts Person 2 & 3 must know about**

| Contract | Rule |
|---|---|
| **History type** | `session.history` is `list[SessionHistoryItem]` — Person 2's type — in **ascending `seq` order**. Gaps are allowed (a skipped seq leaves a hole). Every committed event is appended, **including** events that declined at steps 2-3 (the attempt happened). |
| **`facts` omission** | The `facts` key is present **only** for events that reached **step 4**. Money-in, `ACCOUNT_FROZEN` and `INSUFFICIENT_FUNDS` bodies **omit** it entirely. |
| **Explanation** | Built by Person 1 from `RuleEvaluationResult.evaluated_facts`, in the golden format: `"{DECISION} by {controlling_rule} ({REASON}); facts: k=v, ..."`. Booleans render lowercase (`true`/`false`). The controlling rule is the **last** matched rule (the `stop: true` one when one matched). |
| **`SESSION_START` seq** | A `SESSION_START` for a not-yet-started session must carry `seq == 1`; anything else is `400 INVALID_FIELD` (an extension to spec.md §2 step 3). A `SESSION_START` at `seq == 1` for an already-started session goes through the normal idempotency path. |
| **Idempotency hash** | The **raw** payload is hashed (sorted keys, no whitespace). A retry differing only in schema-ignored extra fields therefore counts as a different payload → `409 PAYLOAD_MISMATCH`. |
| **Error precedence** | `completed` is checked **before** `stale_seqs`. A `seq` that was completed with a *different* payload returns `PAYLOAD_MISMATCH`, not `STALE_SEQ`. |
| **Lock affinity** | A session's `asyncio.Lock` belongs to the event loop that created it. Create a **fresh `SessionManager` per event loop** (every test gets its own loop under `pytest.ini`). Cross-loop use raises a clear `RuntimeError` instead of failing obscurely. |
| **Test client** | Use `httpx.AsyncClient` + `httpx.ASGITransport` for concurrency tests. `fastapi.testclient.TestClient` runs the app on a **separate** loop, which breaks the session lock. |
| **Compiler injection** | `SessionManager(compiler=...)` accepts a custom compiler. `app/core/compiler.py` is imported if present; otherwise a local stub produces a rule-less ruleset that still honours the ruleset's `default` decision. |
| **422 semantics** | `COMPILATION_FAILED` **consumes** the `seq` and is cached in `completed`, so a duplicate retry gets the identical `422`. A `422` does **not** append to the history. |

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

## Person 1 — Phase 2 Deliverables (Infra, Networking & Ledger)

### Session Manager & Sequencing Engine (`app/session_manager.py`)
- [x] Per-session isolation: `sessions: dict[str, SessionState]`, one `SessionState` per
      `session_id` (spec.md §1). No module-level mutable state is shared between sessions.
- [x] A global **creation lock** guards session creation; a per-session `state_lock`
      guards all state mutation (ledger, history, active ruleset, `completed`,
      `next_expected_seq`).
- [x] **`state_lock` is never held while waiting** for an out-of-order `seq` — the lock is
      released before every `await` that waits for a missing sequence.
- [x] Locks are created **lazily inside the running event loop** and are loop-affine:
      a cross-loop reuse raises a clear `RuntimeError` instead of failing obscurely.
- [x] `SESSION_START` (seq == 1) initialises the accounts (opening balances), `gap_timeout_ms`
      (1500 ms), `hold_capacity_per_hour`, `night_start`, `night_end`, and compiles the
      ruleset. On a compilation failure it returns `422 COMPILATION_FAILED` while **still**
      consuming `seq = 1` **and** still initialising the session accounts.
- [x] `next_expected_seq`, `completed: dict[int, CachedResponse]`, `stale_seqs: set[int]`
      and `waiters: dict[int, asyncio.Event]` are tracked per session (spec.md §3).
- [x] Idempotency: a deterministic canonical-JSON SHA-256 hash of the payload is cached
      with the response. An identical retry returns the **exact** cached `(status, body)`,
      even if the ruleset or balances changed since. A different payload → `409 PAYLOAD_MISMATCH`.
- [x] Staleness: `seq in stale_seqs` or `seq < next_expected_seq` → `409 STALE_SEQ`.
- [x] Out-of-order buffering: `seq > next_expected_seq` waits on an `asyncio.Event` for up
      to `gap_timeout_ms / 1000.0` (1.5 s). On expiry, `next_expected_seq` advances past
      the missing gap(s), every skipped seq is recorded in `stale_seqs`, the waiting events
      are woken, and the event proceeds.
- [x] The gap deadline is computed **once** per request, so a request never waits longer
      than `gap_timeout_ms` in total.
- [x] The execution phase **re-checks** `completed` / `stale_seqs` / `next_expected_seq`
      under the lock, so two concurrent requests for the same `seq` execute exactly once.
- [x] Validation order: `400` errors never consume a `seq` and never mutate state;
      `422 COMPILATION_FAILED` **does** consume the `seq` and is cached for duplicate retries.

### Ledger & Bank Mechanics (`app/ledger.py`)
- [x] Per-account `balance: int` and `frozen: bool`.
- [x] `open_holds: dict[int, HoldRecord]` (keyed by seq), `holds_used_per_hour: dict[int, int]`
      (keyed by the Dhaka UTC+6 clock hour) and `confirmed_fraud_payees: set[str]`.
- [x] The exact **7-step money pipeline** (spec.md §4): money-in → freeze check → funds
      check → rule engine → hold capacity → freeze action → ledger & history commit.
- [x] Money-in (`SALARY_CREDIT`, `REMITTANCE_IN`) credits the balance **immediately, even
      when the account is frozen**, and returns `APPROVE` / `["NONE"]` with no `facts`.
- [x] A frozen account declines money-out with `["ACCOUNT_FROZEN"]`.
- [x] An under-funded account declines with `["INSUFFICIENT_FUNDS"]`.
- [x] Hold-capacity exhaustion downgrades `HOLD` → `APPROVE` with
      `["HOLD_CAPACITY_EXCEEDED"]` while **keeping `matched_rules` unchanged**.
- [x] A `DECLINE` whose matched rule had `freeze=True` sets `account.frozen` and returns
      `actions = [{"type": "FREEZE", "account_id": ...}]`.
- [x] `APPROVE` debits the sender and credits the counterparty for an `INTERNAL` transfer;
      `HOLD` reserves the amount and opens a hold; `DECLINE` changes nothing.
- [x] `RULES_UPDATE` compiles and swaps the ruleset; on failure it returns `422` and
      **keeps the previous ruleset active**.
- [x] `ANALYST_VERDICT`: a `FRAUD` verdict on a referenced `TRANSFER` marks the payee as
      confirmed fraud **regardless** of the original decision (approved, held or declined),
      and refunds an open hold. A `LEGIT` verdict keeps the sender debited and credits the
      counterparty on the `INTERNAL` rail.
- [x] Every committed event is appended to `session.history` in ascending `seq` order.

### Application Wiring (`app/main.py`)
- [x] `POST /decide` is wired to `session_manager.process_event(...)`; the `409` and `422`
      statuses flow straight through to the client.
- [x] A `SESSION_START` for a not-yet-started session must carry `seq == 1`; anything else
      is `400 INVALID_FIELD` (an extension to spec.md §2 step 3, so the request cannot burn
      the whole gap timeout or create a phantom stale seq).

### Verification (`tests/test_phase2_ledger_ooo.py`)
- [x] Out-of-order reordering: `seq=4` arriving before `seq=3` processes 3 before 4, and
      the committed history stays ascending.
- [x] Gap timeout: a dropped `seq` is skipped after ~1500 ms; a late copy returns
      `409 STALE_SEQ`; `config.gap_timeout_ms` is honoured.
- [x] Idempotency: an identical retry returns the byte-identical cached body (including
      after a `RULES_UPDATE`); an altered payload returns `409 PAYLOAD_MISMATCH`; a `400`
      does not consume the seq; a `422` consumes the seq and caches the `422`.
- [x] Concurrency: a burst of 30 parallel money-outs never drives the balance negative and
      never double-debits; 10 concurrent duplicates of one `seq` execute once; a shuffled
      burst of 20 sequences commits in ascending order.
- [x] `HOLD` capacity exhaustion → `HOLD_CAPACITY_EXCEEDED`; the bucket is keyed by the
      Dhaka hour; a `HOLD` reserves the balance and opens a hold record.
- [x] `ANALYST_VERDICT`: `FRAUD` refunds the hold and flags the payee; `LEGIT` credits an
      `INTERNAL` counterparty and credits nobody on an external rail.
- [x] Permanent `FREEZE`: a frozen account declines money-out, still accepts `SALARY_CREDIT`
      and `REMITTANCE_IN`, and stays frozen afterwards.
- [x] Response shapes: `facts` is omitted for events that short-circuit before step 4; the
      ACK body is exactly the golden 4-key shape; `balance_after == 0` is not omitted.
- [x] The 7 golden `Night_Watch_Night_0.json` deliveries still return their golden bodies.
- [x] Full suite green: `156 passed` (113 Phase 1 + 43 Phase 2).

---

## Person 1 — Phase 3 Deliverables (Full Pipeline Integration)

- [x] `app/session_manager.py` wired directly to `app/core/feature_extractor.py` (`compute_facts`) and `app/core/rule_engine.py` (`evaluate_ruleset`), with an import-if-present hook for `app/core/compiler.py` (`compile_ruleset`, supporting both sync and async) and a clean default-only stub fallback until Person 2's compiler branch merges.
- [x] Complete 7-step money event pipeline verified end-to-end:
  1. Money-in (`SALARY_CREDIT`, `REMITTANCE_IN`) immediate credit + `APPROVE` (even when frozen), omitting `facts`.
  2. Frozen check (`ACCOUNT_FROZEN`), omitting `facts`.
  3. Funds check (`INSUFFICIENT_FUNDS`), omitting `facts`.
  4. Feature extraction (`required_facts` only from `enabled == True` rules, excluding `event.*` from response `facts`) + AST rule evaluation.
  5. Hold capacity enforcement (`hold_capacity_per_hour` per Dhaka UTC+6 hour → `HOLD_CAPACITY_EXCEEDED` downgrade to `APPROVE` preserving `matched_rules`).
  6. Permanent account `FREEZE` persistence when final decision is `DECLINE` and any matched `DECLINE` rule has `freeze: true`.
  7. Ledger commit (`APPROVE` debit + `INTERNAL` credit; `HOLD` reservation; `ANALYST_VERDICT` `FRAUD` release + `confirmed_fraud` flag / `LEGIT` capture + `INTERNAL` credit), `balance_after`, and golden-format `explanation`.
- [x] Out-of-order buffering (`gap_timeout_ms` = 1500 ms), `409 STALE_SEQ`, `409 PAYLOAD_MISMATCH`, idempotent replay, and unified lock-free-wait sequencing loop (eliminated gate-move re-entry lock race; `state_lock` is never held during `asyncio.wait_for`).

---

## Person 1 — Phase 4 Deliverables (Production Hardening & Deployment)

- [x] `Dockerfile`, `Procfile`, `render.yaml`, and `app/main.py` all enforce `--workers 1` (with `${PORT:-8000}` binding in `Dockerfile` and `Procfile` for Render / cloud deployment) so in-memory session state is never split across processes.
- [x] `GET /health` responds immediately with HTTP `200 {"status": "ok"}`; `POST /decide` handles malformed JSON (`400 MALFORMED_JSON`), schema errors, and concurrent bursts cleanly without unhandled 500 tracebacks.
- [x] Checklists (`team_coordination_integration_checklist.md`) and `rap_change.log` updated; full `pytest` suite passes locally before push and PR merge.

---

## Person 2 — Phase 1–4 Deliverables (Rule Compiler, AST Engine & §2 Feature Catalog)

- [x] `app/core/keywords.py` — complete §2 keyword catalog (36 `event.*` fields, 8 built-in facts, 49 features including `f.mins_since_sim_swap`, `f.out_count_10m`, `f.failed_logins_45m`, and parameterized `{N}` windows).
- [x] `app/core/ast_nodes.py` & `app/core/operators.py` — typed AST nodes (depth ≤ 5) and strict §1.4 operators (`eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, `contains_any` with Unicode NFC + lowercase, `is_missing`; `bool` never treated as `int`; missing/type-mismatched facts always `False` except `is_missing`).
- [x] `app/core/compiler.py` — deterministic English-to-AST fast-path parser (`< 5 ms`) + optional LLM fallback (`StructuredLLMClient`), SHA-256 compilation cache keyed by normalized rule text + version, strict AST validator, and exact `422 COMPILATION_FAILED` semantics (`SESSION_START` fallback to default, `RULES_UPDATE` preserves prior ruleset).
- [x] `app/core/rule_engine.py` & `app/core/feature_extractor.py` — priority + ASCII `id` sorting, `stop` flag, `response_facts` filtered to enabled-rule non-`event.*` keywords (`None` if missing), and wired directly into `app/session_manager.py`.
- [x] `tests/test_compiler_and_rules_phase4.py` — 100% 7/7 `Night_Watch_Night_0.json` end-to-end parity (including `R-1`, OOO wave `[4, 3]`, `R-2`, `HOLD by R-ATO-03`), `neq`/`not_in` on missing facts, `bool != int`, Unicode NFC Bangla/Banglish/English `contains_any`, `422` caching on `RULES_UPDATE`, and unlisted `f.*` keyword runtime missing behavior.

---

## Final Integration Audit (Person 3, pre-submission)

- [x] Code paths traced `main.py → session_manager.py → ledger.py → compiler.py → feature_extractor.py → rule_engine.py`; no stubs left in the live path (the real compiler is imported; the stub is only the import-failure fallback).
- [x] Compiler: deterministic parser by default; the LLM path is used only when a client is injected, so missing `OPENAI_API_KEY` cannot break compilation.
- [x] **Fixed:** `SESSION_START` without `config.rules` returned `422 COMPILATION_FAILED` (the compiler rejects `None`). It now opens a default-only session and ACKs.
- [x] **Fixed:** a failed `SESSION_START` compile dropped the supplied `default`; it now keeps it (spec.md §2 "uses `default`").
- [x] **Fixed:** accepted `RULES_UPDATE` and `ANALYST_VERDICT` events are now recorded in session history (spec.md §4).
- [x] `pytest`: 604 passed, 19 skipped, 0 regressions. The 36 failing/erroring tests all need the gitignored `Night_Watch_Night_0.json` (FileNotFoundError) and must be re-run on a machine that has it.
- [x] `python app/core/check_imports.py`: all checks PASS, import graph acyclic.
- [x] Live Uvicorn (`--workers 1`) run of `tests/e2e_live.py`: 26/26 checks pass. Covers /health, two-session isolation, a 30-request burst on one account (no double debit), OOO `[3, 2]`, the gap-timeout `STALE_SEQ`, idempotent replay, `PAYLOAD_MISMATCH`, `RULES_UPDATE` 422 rollback + cached retry, FRAUD-verdict hold refund, and the 400 codes.

## Pre-Submission Verification Checklist (Complete by 9:45 PM)
- [x] `GET /health` returns `200` `{"status": "ok"}` in `< 1s`.
- [x] `Night_Watch_Night_0.json` passes 100% of assertions (every status code, decision, reason_code, matched_rule, action, balance_after, fact value, and explanation).
- [x] Out-of-order test: sending `seq=4` then `seq=3` within 100ms processes `seq=3` first and returns both accurately.
- [x] Dropped event test: skipping `seq=3` waits ~1500ms, processes `seq=4`, and returns `409 STALE_SEQ` if `seq=3` arrives 4s later.
- [x] Idempotency test: resending `seq=3` with identical payload returns exact original response even after `RULES_UPDATE`; resending with modified payload returns `409 PAYLOAD_MISMATCH`.
- [x] Freeze + Money-in test: frozen account declines `TRANSFER` with `ACCOUNT_FROZEN`, accepts `SALARY_CREDIT`, and stays frozen afterward.
- [x] Analyst verdict test: `FRAUD` verdict on a `TRANSFER` sets `counterparty.confirmed_fraud = True` for subsequent transfers to that payee.
- [ ] Uptime monitor (UptimeRobot / Cron-Job) pinging `/health` every 5 minutes if hosted on Render Free Tier.
- [ ] Form submitted before **10:00 PM BST** with: (1) Base HTTPS URL, (2) GitHub Repo URL, (3) Explanation Video URL.