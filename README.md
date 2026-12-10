# Night Watch

Real-time transaction decision service: `GET /health`, `POST /decide`. See `spec.md` for the contract.

## Architecture

```
POST /decide ─▶ validation (400s) ─▶ session_manager
                                       ├─ seq reorder buffer (gap timeout 1500 ms → STALE_SEQ)
                                       ├─ idempotency cache (same seq + same payload → cached reply)
                                       └─ per-session asyncio.Lock
                                            ├─ ledger (balances, holds, freeze)
                                            ├─ feature_extractor  ── facts + f.* windows
                                            └─ rule_engine        ── compiled AST, priority/stop
compiler (English → AST, cached by SHA-256) feeds rule_engine on SESSION_START / RULES_UPDATE.
```

## Feature engine (`app/core/feature_extractor.py`)

* Only keywords referenced by **enabled** rules are computed; `event.*` keys are readable by rules but never echoed in `facts`.
* A missing/inapplicable fact is **absent** from the result (never `0`/`null`), so `is_missing` works and every other operator is `false`.
* `txn.hour` is the Dhaka (UTC+6) hour regardless of the timestamp's offset.
* Windows are `[t - W, t]`, both ends inclusive, over processed events in `seq` order.
  `f.agents_90m`, `f.card_max_120m`, `f.cp_senders_30m`, `f.out_sum_30m_inc`, `f.senders_15m`, `f.senders_to_cp_60m` include the current event; all other `f.*` exclude it.

## Testing

```bash
pip install -r requirements.txt
pytest                                   # unit tests (feature extractor, contracts, integration)
python tests/test_night0.py --base-url http://127.0.0.1:8000 --file Night_Watch_Night_0.json --verbose
```

`tests/test_night0.py` replays Night 0 against a live server, firing deliveries of the same `wave` concurrently in reverse order (simulating out-of-order arrival and latency), and diffs status, `decision`, `reason_codes`, `matched_rules`, `actions`, `balance_after` and every `facts` key/value. It exits non-zero on any mismatch. The Night 0 file layout is parsed tolerantly; adjust `extract_delivery` if it differs.

## Video checklist (2–3 min)

1. Architecture overview (diagram above). 2. Out-of-order buffer: send seq 4 then 3, then a dropped seq → `STALE_SEQ`. 3. Rule compiler: English → validated AST. 4. Feature engine: window inclusivity and include/exclude-current. 5. Night 0 replay passing.
