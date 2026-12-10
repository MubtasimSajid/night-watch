# Night Watch — Engineering Specification (`spec.md`)

## 1. Service Contract
* **Endpoints:**
  * `GET /health` → HTTP `200` `{"status": "ok"}`
  * `POST /decide` → HTTP `200` decision JSON or HTTP `400`/`409`/`422` `{"error": "<CODE>"}`
* **Timeouts:** `8.0s` hard limit per `/decide` request. `1500ms` (`config.gap_timeout_ms`) max wait for missing `seq`.
* **Isolation:** All state is strictly scoped to `session_id`.

---

## 2. Validation Order & Error Codes (`400` / `409` / `422`)
Validate in this exact order before touching session state (`400` errors do NOT consume `seq` or alter state):
1. `400 MALFORMED_JSON`: Invalid JSON or root is not a JSON object.
2. `400 MISSING_FIELD`: Any required field for `event.type` is absent or `null` (except `memo`, which is optional/nullable; `counterparty.first_seen` key is required but value may be `null`).
3. `400 INVALID_FIELD`: Wrong JSON type, non-positive or non-integer `amount`, invalid `rail`/`entry_mode`/`segment`/`age_band`/`verdict`, malformed timestamp (`YYYY-MM-DDTHH:MM:SS+06:00`), etc.
4. `400 UNKNOWN_TYPE`: `type` not in the 14 valid event types.
5. `400 UNKNOWN_SESSION`: `type != "SESSION_START"` and `session_id` has not had a valid `SESSION_START`. (If `SESSION_START` arrives for an already-started `session_id` with `seq=1`, handle via idempotency check).
6. `400 UNKNOWN_ACCOUNT`: For money events, `account_id` not in `config.accounts`; for `INTERNAL` `TRANSFER`, `counterparty.account_id` not in `config.accounts`.

**Sequencing & Compilation Errors:**
* `409 PAYLOAD_MISMATCH`: Received a `seq` already seen in this session, but canonical JSON payload differs.
* `409 STALE_SEQ`: Received a `seq` that was already skipped due to gap timeout.
* `422 COMPILATION_FAILED`: Failed to compile English rules in `SESSION_START` or `RULES_UPDATE`. **Note:** Unlike `400`, `422` *does* consume `seq` and caches `422` for duplicate retries. On `SESSION_START` failure, keep accounts/config with empty rules (uses `default`). On `RULES_UPDATE` failure, keep previous ruleset active.

---

## 3. Sequencing, Concurrency & Out-of-Order Engine
Each `session_id` maintains:
* `next_expected_seq = 1`
* `completed: dict[int, tuple[str, int, dict]]` → maps `seq` to `(payload_hash, http_status, response_body)`
* `stale_seqs: set[int]`
* `waiters: dict[int, asyncio.Event]` and `buffer: dict[int, dict]`
* `state_lock: asyncio.Lock` (acquired when mutating ledger/history/rules, **never** held while sleeping for missing `seq`!).

**Arrival Flow for Valid Request `(session_id, seq, payload)`:**
1. If `seq in completed`:
   * If `payload_hash == completed[seq].hash`: return cached `(status, body)`.
   * Else: return `409 PAYLOAD_MISMATCH`.
2. If `seq in stale_seqs` or `seq < next_expected_seq`:
   * Return `409 STALE_SEQ`.
3. If `seq > next_expected_seq`:
   * Register `asyncio.Event` in `waiters[seq]` and wait up to `gap_timeout_ms` (`1.5s`) until `next_expected_seq == seq`.
   * On timeout, advance `next_expected_seq` past missing gaps, adding skipped `seq`s to `stale_seqs`, and wake waiting `seq`s.
4. Once `next_expected_seq == seq`:
   * Acquire `state_lock`, execute event pipeline, store result in `completed[seq]`, increment `next_expected_seq`, wake `waiters[next_expected_seq]`, release `state_lock`, and return response.

---

## 4. Bank Mechanics & 7-Step Decision Pipeline
**Event Categories:**
* **Money-in:** `SALARY_CREDIT`, `REMITTANCE_IN`
* **Money-out:** `TRANSFER`, `MFS_CASHOUT`, `CARD_TXN`, `BILL_PAY`
* **Non-money:** `SESSION_START`, `SESSION_END`, `RULES_UPDATE`, `LOGIN`, `DEVICE_CHANGE`, `SIM_SWAP`, `PASSWORD_RESET`, `BENEFICIARY_ADD`, `ANALYST_VERDICT`

**Non-Money Events:**
* Record in session history (if `RULES_UPDATE`, compile & swap active ruleset; if `ANALYST_VERDICT`, resolve open hold and/or mark `confirmed_fraud` on transfer counterparty).
* Return HTTP `200`: `{"decision": "ACK", "reason_codes": ["NONE"], "matched_rules": [], "actions": []}`.

**Money Events (Run Steps 1–7 in exact order):**
1. **Money-in check:** If `SALARY_CREDIT` or `REMITTANCE_IN`, add `amount` to `account.balance` (even if frozen). Respond `APPROVE`, `reason_codes: ["NONE"]`, `matched_rules: []`, `actions: []`, `balance_after`, `explanation`. (Skip rule engine; omit `facts`).
2. **Freeze check:** If `account.frozen == True`: respond `DECLINE`, `reason_codes: ["ACCOUNT_FROZEN"]`, `matched_rules: []`, `actions: []`, `balance_after`, `explanation`.
3. **Funds check:** If `account.balance < amount`: respond `DECLINE`, `reason_codes: ["INSUFFICIENT_FUNDS"]`, `matched_rules: []`, `actions: []`, `balance_after`, `explanation`.
4. **Rule engine:**
   * Extract all facts/features referenced by **enabled** rules in the active ruleset.
   * Sort enabled rules by `(priority ASC, id ASC)`.
   * Evaluate each rule. Collect `matched_rules` (in evaluation order) and unique/ordered `reason_codes` from matched rules. Stop if a matched rule has `stop: true`.
   * Outcome resolution: If any rule matched, take the decision of the matched rules (note: verify rule precedence—the final/controlling matched decision or stop-rule decision; if `stop: true`, that rule's decision wins; if multiple non-stop rules match, highest-severity `DECLINE > HOLD > APPROVE` or last/first matched—verify against `Night_Watch_Night_0.json`!). If no rule matched, use `ruleset.default.decision` and `[ruleset.default.reason]`.
5. **Hold capacity check:** If decision is `HOLD`:
   * Check `holds_used_in_hour[dhaka_hour(ts)] < config.hold_capacity_per_hour`.
   * If exhausted: change `decision = "APPROVE"` and `reason_codes = ["HOLD_CAPACITY_EXCEEDED"]` (keep `matched_rules` unchanged!).
   * If available: increment `holds_used_in_hour[dhaka_hour(ts)]`.
6. **Freeze action:** If final `decision == "DECLINE"` AND any matched `DECLINE` rule had `freeze == True`:
   * Set `account.frozen = True` and `actions = [{"type": "FREEZE", "account_id": account_id}]`.
   * Otherwise `actions = []`.
7. **Ledger & History Commit:**
   * `APPROVE`: `account.balance -= amount`. If `TRANSFER` with `rail == "INTERNAL"`, `counterparty_account.balance += amount`.
   * `HOLD`: `account.balance -= amount` (reserved), store open hold `{seq, amount, rail, counterparty_account_id}`.
   * `DECLINE`: no balance change.
   * Append event to session history, set `balance_after = account.balance`, include `facts` (only keywords read by enabled rules), and generate human-readable `explanation`.

---

## 5. Analyst Verdict Mechanics (`ANALYST_VERDICT`)
* Look up event at `ref_seq`:
  * If `ref_seq` was a `TRANSFER` and `verdict == "FRAUD"`: set `confirmed_fraud_payees.add(ref_event.counterparty.account_id)` (even if the transfer was originally approved or declined!).
  * If `ref_seq` had decision `HOLD` and is still open:
    * `FRAUD`: refund `hold.amount` back to sender's `account.balance`; mark hold closed.
    * `LEGIT`: keep sender debited; if `hold.rail == "INTERNAL"`, credit `hold.amount` to `hold.counterparty_account_id`; mark hold closed.

---

## 6. Feature & Operator Semantics
* **Window `[t - W, t]`:** Both endpoints inclusive (`event_ts >= current_ts - W` and `event_ts <= current_ts`). Only valid, non-duplicate, already-processed events in `seq` order count.
* **Include vs. Exclude Current Event:**
  * **Includes current event (if it qualifies):** `f.agents_90m`, `f.card_max_120m`, `f.cp_senders_30m`, `f.out_sum_30m_inc`, `f.senders_15m`, `f.senders_to_cp_60m`.
  * **Excludes current event:** All other `f.*` features.
* **Operators:**
  * `eq`, `neq`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, `contains_any` (Unicode NFC + lowercase substring), `is_missing`.
  * **Strict Types:** Booleans are NOT integers. Missing/null or type-mismatched facts evaluate to `false` on EVERY operator except `is_missing` (including `neq` and `not_in`).