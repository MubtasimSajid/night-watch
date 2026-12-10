"""Live end-to-end HTTP checks against a running Night Watch server.

Run (server must already be up, single worker):

    uvicorn app.main:app --host 127.0.0.1 --port 8099 --workers 1
    python tests/e2e_live.py --base-url http://127.0.0.1:8099

Covers: /health, multi-session isolation, a 30-request rush-hour burst on
one account, a gap-timeout STALE_SEQ, PAYLOAD_MISMATCH, RULES_UPDATE 422
rollback with duplicate-retry caching, SESSION_START without rules, and an
analyst FRAUD verdict on a hold. The Night 0 replay is
`tests/test_night0.py` (it needs the gitignored golden file).
Stdlib only; exits non-zero on the first failed check.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

DHAKA = timezone(timedelta(hours=6))
BASE = "http://127.0.0.1:8099"
PASSED: list[str] = []

HOLD_RULE = (
    "If the amount is 10000 Taka or more, hold it for the analysts as an "
    "account takeover, and don't check any further rules."
)
BAD_RULE = "xyzzy gibberish completely unparseable rule text without outcome"


def ts(minute: int = 0, hour: int = 23) -> str:
    return datetime(2026, 12, 10, hour, minute, 0, tzinfo=DHAKA).isoformat()


def call(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        BASE + path, data=data, method=method,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def check(name: str, cond: bool, detail: object = "") -> None:
    if not cond:
        print(f"FAIL  {name}: {detail}")
        sys.exit(1)
    PASSED.append(name)
    print(f"PASS  {name}")


def ruleset(*texts: str, version: str = "R-1") -> dict:
    return {
        "version": version,
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {"id": f"R-{i}", "priority": i, "enabled": True, "text": t}
            for i, t in enumerate(texts, 1)
        ],
    }


def env(sid: str, seq: int, typ: str, minute: int = 0, **extra) -> dict:
    e = {"session_id": sid, "seq": seq, "type": typ, "ts": ts(minute), "received_at": ts(minute)}
    e.update(extra)
    return e


def start(sid: str, balance: int = 100000, rules: dict | None = None, hold_cap: int = 3,
          accounts: list | None = None, with_rules: bool = True) -> dict:
    config = {
        "hold_capacity_per_hour": hold_cap,
        "gap_timeout_ms": 1500,
        "accounts": accounts or [{"account_id": "A-1", "customer_id": "C-1", "balance": balance}],
    }
    if with_rules:
        config["rules"] = rules if rules is not None else ruleset()
    return env(sid, 1, "SESSION_START", config=config)


def transfer(sid: str, seq: int, amount: int, cp: str = "X-1", minute: int = 1,
             rail: str = "NPSB", account: str = "A-1") -> dict:
    return env(sid, seq, "TRANSFER", minute, account_id=account, rail=rail, device_id="D-1",
               geo="Dhaka", amount=amount,
               counterparty={"account_id": cp, "bank": "EBL", "name": "P", "first_seen": None})


def sid() -> str:
    return f"S-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------


def test_health() -> None:
    t0 = time.perf_counter()
    status, body = call("GET", "/health")
    check("GET /health -> 200 ok in <1s",
          status == 200 and body == {"status": "ok"} and time.perf_counter() - t0 < 1, body)


def test_isolation() -> None:
    a, b = sid(), sid()
    check("S-A start", call("POST", "/decide", start(a, 5000))[0] == 200)
    check("S-B start", call("POST", "/decide", start(b, 9000))[0] == 200)
    with ThreadPoolExecutor(2) as ex:
        ra, rb = ex.map(lambda p: call("POST", "/decide", p),
                        [transfer(a, 2, 1000), transfer(b, 2, 4000)])
    check("S-A balance independent", ra[1].get("balance_after") == 4000, ra)
    check("S-B balance independent", rb[1].get("balance_after") == 5000, rb)
    check("seq of S-A does not leak into S-B",
          call("POST", "/decide", transfer(b, 2, 4000))[1].get("balance_after") == 5000)


def test_burst() -> None:
    s = sid()
    call("POST", "/decide", start(s, 10000))
    payloads = [transfer(s, n, 1000, minute=1) for n in range(2, 32)]  # 30 requests
    with ThreadPoolExecutor(30) as ex:
        results = list(ex.map(lambda p: call("POST", "/decide", p), payloads))
    approved = [r for st, r in results if st == 200 and r.get("decision") == "APPROVE"]
    declined = [r for st, r in results if r.get("reason_codes") == ["INSUFFICIENT_FUNDS"]]
    check("burst: all 30 answered 200", all(st == 200 for st, _ in results), results[:3])
    check("burst: exactly 10 approved, 20 INSUFFICIENT_FUNDS",
          len(approved) == 10 and len(declined) == 20, (len(approved), len(declined)))
    balances = sorted(r["balance_after"] for r in approved)
    check("burst: no double debit, never negative",
          balances == list(range(0, 10000, 1000)), balances)


def test_ooo_and_idempotency() -> None:
    s = sid()
    call("POST", "/decide", start(s, 50000))
    with ThreadPoolExecutor(2) as ex:
        f4 = ex.submit(call, "POST", "/decide", transfer(s, 3, 2000, minute=2))
        time.sleep(0.05)
        f3 = ex.submit(call, "POST", "/decide", transfer(s, 2, 1000, minute=1))
        r3, r4 = f3.result(), f4.result()
    check("OOO: seq 2 processed before seq 3",
          r3[1].get("balance_after") == 49000 and r4[1].get("balance_after") == 47000, (r3, r4))
    t0 = time.perf_counter()
    r6 = call("POST", "/decide", transfer(s, 5, 500, minute=5))  # seq 4 dropped
    waited = time.perf_counter() - t0
    check("gap: seq 5 processed after ~1.5s wait", r6[0] == 200 and 1.3 < waited < 4, (r6, waited))
    check("gap: late seq 4 -> 409 STALE_SEQ",
          call("POST", "/decide", transfer(s, 4, 500, minute=4)) == (409, {"error": "STALE_SEQ"}))
    check("idempotent replay returns cached body",
          call("POST", "/decide", transfer(s, 2, 1000, minute=1)) == r3)
    check("changed payload -> 409 PAYLOAD_MISMATCH",
          call("POST", "/decide", transfer(s, 2, 1111, minute=1)) == (409, {"error": "PAYLOAD_MISMATCH"}))


def test_rules_update_rollback() -> None:
    s = sid()
    call("POST", "/decide", start(s, 100000, rules=ruleset(HOLD_RULE)))
    held = call("POST", "/decide", transfer(s, 2, 20000))
    check("compiled rule HOLDs a large transfer", held[1].get("decision") == "HOLD", held)
    bad = env(s, 3, "RULES_UPDATE", 3, rules=ruleset(BAD_RULE, version="R-2"))
    check("bad RULES_UPDATE -> 422", call("POST", "/decide", bad) == (422, {"error": "COMPILATION_FAILED"}))
    check("422 duplicate retry returns cached 422",
          call("POST", "/decide", bad) == (422, {"error": "COMPILATION_FAILED"}))
    still = call("POST", "/decide", transfer(s, 4, 20000, minute=4))
    check("previous ruleset still active after 422", still[1].get("decision") == "HOLD", still)
    verdict = env(s, 5, "ANALYST_VERDICT", 5, ref_seq=2, verdict="FRAUD")
    check("ANALYST_VERDICT ACK", call("POST", "/decide", verdict)[0] == 200)
    after = call("POST", "/decide", transfer(s, 6, 100, cp="X-2", minute=6))
    check("FRAUD verdict refunds the hold", after[1].get("balance_after") == 100000 - 20000 - 100, after)


def test_start_without_rules() -> None:
    s = sid()
    status, body = call("POST", "/decide", start(s, with_rules=False))
    check("SESSION_START without rules -> 200 ACK", status == 200 and body.get("decision") == "ACK", body)
    r = call("POST", "/decide", transfer(s, 2, 1000))
    check("no-rules session uses default APPROVE", r[1].get("decision") == "APPROVE", r)


def test_validation() -> None:
    req = urllib.request.Request(BASE + "/decide", data=b"{not json", method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5)
        status, body = 200, {}
    except urllib.error.HTTPError as e:
        status, body = e.code, json.loads(e.read())
    check("400 MALFORMED_JSON", (status, body) == (400, {"error": "MALFORMED_JSON"}), body)
    check("400 UNKNOWN_SESSION",
          call("POST", "/decide", transfer("S-never", 2, 10)) == (400, {"error": "UNKNOWN_SESSION"}))
    s = sid()
    call("POST", "/decide", start(s))
    check("400 UNKNOWN_ACCOUNT",
          call("POST", "/decide", transfer(s, 2, 10, account="NOPE")) == (400, {"error": "UNKNOWN_ACCOUNT"}))
    check("400 UNKNOWN_TYPE",
          call("POST", "/decide", env(s, 2, "TELEPORT"))[1] == {"error": "UNKNOWN_TYPE"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=BASE)
    BASE = ap.parse_args().base_url.rstrip("/")
    for fn in (test_health, test_isolation, test_burst, test_ooo_and_idempotency,
               test_rules_update_rollback, test_start_without_rules, test_validation):
        fn()
    print(f"\nALL {len(PASSED)} LIVE CHECKS PASSED")
