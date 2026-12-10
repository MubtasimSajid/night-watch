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

## Pre-Submission Verification Checklist (Complete by 9:45 PM)
- [ ] `GET /health` returns `200` `{"status": "ok"}` in `< 1s`.
- [ ] `Night_Watch_Night_0.json` passes 100% of assertions (every status code, decision, reason_code, matched_rule, action, balance_after, and fact value).
- [ ] Out-of-order test: sending `seq=4` then `seq=3` within 100ms processes `seq=3` first and returns both accurately.
- [ ] Dropped event test: skipping `seq=3` waits ~1500ms, processes `seq=4`, and returns `409 STALE_SEQ` if `seq=3` arrives 4s later.
- [ ] Idempotency test: resending `seq=3` with identical payload returns exact original response even after `RULES_UPDATE`; resending with modified payload returns `409 PAYLOAD_MISMATCH`.
- [ ] Freeze + Money-in test: frozen account declines `TRANSFER` with `ACCOUNT_FROZEN`, accepts `SALARY_CREDIT`, and stays frozen afterward.
- [ ] Analyst verdict test: `FRAUD` verdict on a `TRANSFER` sets `counterparty.confirmed_fraud = True` for subsequent transfers to that payee.
- [ ] Uptime monitor (UptimeRobot / Cron-Job) pinging `/health` every 5 minutes if hosted on Render Free Tier.
- [ ] Form submitted before **10:00 PM BST** with: (1) Base HTTPS URL, (2) GitHub Repo URL, (3) Explanation Video URL.