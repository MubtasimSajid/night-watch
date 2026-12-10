"""Night 0 replay harness (Person 3).

Replays ``Night_Watch_Night_0.json`` against a running Night Watch server and
diffs every delivery field by field: HTTP status, ``decision``,
``reason_codes``, ``matched_rules``, ``actions``, ``balance_after`` and every
key/value in ``facts``.

Usage (standalone, stdlib only)::

    python tests/test_night0.py --base-url http://127.0.0.1:8000 \
        --file Night_Watch_Night_0.json [--verbose] [--no-ooo]

Usage (pytest, skipped unless a server is reachable)::

    NW_BASE_URL=http://127.0.0.1:8000 NW_NIGHT0=Night_Watch_Night_0.json pytest tests/test_night0.py

The exact layout of Night_Watch_Night_0.json was not available when this was
written, so the loader is deliberately tolerant. A *delivery* is a dict with:

* the request body under one of ``request`` / ``payload`` / ``body`` / ``event``
  (otherwise the delivery itself is the body);
* the expectation under one of ``expected`` / ``expect`` / ``response``
  (optionally ``{"status": 200, "body": {...}}``; ``expected_status`` also works);
* optional ``delay_ms`` (sleep before sending) and ``wave`` (deliveries with the
  same wave number are fired concurrently, which simulates out-of-order /
  latency; waves run in ascending order).

Deliveries may sit in a top-level list or under ``deliveries`` / ``events`` /
``steps`` / ``requests`` / ``cases`` (also nested one level under ``sessions``).
If the real file differs, only ``extract_delivery`` needs adjusting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REQUEST_KEYS = ("request", "payload", "body", "event")
EXPECT_KEYS = ("expected", "expect", "response")
LIST_KEYS = ("deliveries", "events", "steps", "requests", "cases")
CHECKED_FIELDS = ("decision", "reason_codes", "matched_rules", "actions", "balance_after")
TIMEOUT_S = 10.0


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def _find_list(doc: Any) -> list[dict]:
    if isinstance(doc, list):
        return doc
    if isinstance(doc, dict):
        for key in LIST_KEYS:
            if isinstance(doc.get(key), list):
                return doc[key]
        if isinstance(doc.get("sessions"), list):
            merged: list[dict] = []
            for sess in doc["sessions"]:
                merged.extend(_find_list(sess))
            return merged
    raise ValueError("Could not locate the list of deliveries in the Night 0 file")


def extract_delivery(raw: dict, index: int) -> dict:
    """Normalise one raw entry into {request, status, body, delay_ms, wave}."""
    request = next((raw[k] for k in REQUEST_KEYS if isinstance(raw.get(k), dict)), None)
    expect = next((raw[k] for k in EXPECT_KEYS if isinstance(raw.get(k), dict)), None)
    if request is None:
        request = {k: v for k, v in raw.items() if k not in EXPECT_KEYS + ("delay_ms", "wave")}
    status = raw.get("expected_status")
    body = expect
    if isinstance(expect, dict) and "body" in expect and isinstance(expect["body"], dict):
        status = expect.get("status", status)
        body = expect["body"]
    elif isinstance(expect, dict) and "status" in expect and "decision" not in expect:
        status = expect["status"]
        body = {k: v for k, v in expect.items() if k != "status"}
    return {
        "index": index,
        "request": request,
        "status": status if status is not None else 200,
        "body": body or {},
        "delay_ms": int(raw.get("delay_ms", 0) or 0),
        "wave": raw.get("wave", index),
    }


def load_deliveries(path: Path) -> list[dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    return [extract_delivery(r, i) for i, r in enumerate(_find_list(doc))]


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


def post_decide(base_url: str, body: dict) -> tuple[int, Any, float]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/decide",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as err:
        status, raw = err.code, err.read()
    elapsed = time.perf_counter() - start
    try:
        return status, json.loads(raw.decode("utf-8")), elapsed
    except ValueError:
        return status, raw.decode("utf-8", "replace"), elapsed


# --------------------------------------------------------------------------
# Diffing
# --------------------------------------------------------------------------


def _num_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-6
    return a == b


def diff_response(expected_status: int, expected: dict, status: int, actual: Any) -> list[str]:
    """Return human-readable differences (empty list == pass)."""
    problems: list[str] = []
    if status != expected_status:
        problems.append(f"status: expected {expected_status}, got {status}")
    if not isinstance(actual, dict):
        problems.append(f"body is not a JSON object: {actual!r}")
        return problems
    for key in ("error",) + CHECKED_FIELDS:
        if key in expected and not _num_equal(expected[key], actual.get(key)):
            problems.append(f"{key}: expected {expected[key]!r}, got {actual.get(key)!r}")
    if "facts" in expected:
        exp_facts, got_facts = expected["facts"] or {}, actual.get("facts") or {}
        for k, v in exp_facts.items():
            if k not in got_facts:
                problems.append(f"facts.{k}: expected {v!r}, missing")
            elif not _num_equal(v, got_facts[k]):
                problems.append(f"facts.{k}: expected {v!r}, got {got_facts[k]!r}")
        for k in got_facts:
            if k not in exp_facts:
                problems.append(f"facts.{k}: unexpected extra fact {got_facts[k]!r}")
    return problems


# --------------------------------------------------------------------------
# Replay
# --------------------------------------------------------------------------


def replay(base_url: str, deliveries: list[dict], ooo: bool = True, verbose: bool = False):
    """Replay waves in order. Deliveries inside a wave run concurrently.

    With ``ooo`` the deliveries of a wave are launched in reverse order with a
    small stagger, so a wave holding several ``seq`` values exercises the
    server's reordering buffer. Returns (results, max_latency_s).
    """
    waves: dict[Any, list[dict]] = {}
    for d in deliveries:
        waves.setdefault(d["wave"], []).append(d)
    results: list[tuple[dict, list[str], float]] = []
    lock = threading.Lock()

    def fire(d: dict, stagger: float) -> None:
        time.sleep(max(stagger, d["delay_ms"] / 1000.0))
        status, body, elapsed = post_decide(base_url, d["request"])
        problems = diff_response(d["status"], d["body"], status, body)
        with lock:
            results.append((d, problems, elapsed))
        if verbose:
            print(f"  #{d['index']} seq={d['request'].get('seq')} "
                  f"{status} {elapsed*1000:.0f}ms {'OK' if not problems else 'FAIL'}")

    for wave in sorted(waves, key=lambda w: (str(type(w)), w)):
        group = waves[wave]
        order = list(reversed(group)) if (ooo and len(group) > 1) else group
        threads = [
            threading.Thread(target=fire, args=(d, 0.02 * i if ooo and len(group) > 1 else 0.0))
            for i, d in enumerate(order)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    results.sort(key=lambda r: r[0]["index"])
    return results, max((r[2] for r in results), default=0.0)


def run(base_url: str, path: Path, ooo: bool, verbose: bool) -> int:
    deliveries = load_deliveries(path)
    print(f"Loaded {len(deliveries)} deliveries from {path}")
    results, worst = replay(base_url, deliveries, ooo=ooo, verbose=verbose)
    failed = [(d, p) for d, p, _ in results if p]
    for d, problems in failed:
        print(f"\nFAIL delivery #{d['index']} (seq={d['request'].get('seq')}, "
              f"type={d['request'].get('type')})")
        for p in problems:
            print(f"   - {p}")
    print(f"\n{len(results) - len(failed)}/{len(results)} deliveries passed; "
          f"slowest {worst*1000:.0f}ms (limit 8000ms)")
    return 0 if not failed else 1


# --------------------------------------------------------------------------
# pytest entry point (skipped without a live server + data file)
# --------------------------------------------------------------------------


def test_night0_replay():
    import pytest

    base = os.environ.get("NW_BASE_URL")
    data = Path(os.environ.get("NW_NIGHT0", "Night_Watch_Night_0.json"))
    if not base or not data.exists():
        pytest.skip("set NW_BASE_URL and provide Night_Watch_Night_0.json to run")
    assert run(base, data, ooo=True, verbose=False) == 0


def test_diff_response_unit():
    exp = {"decision": "HOLD", "reason_codes": ["R"], "balance_after": 10, "facts": {"a": 1}}
    ok = {"decision": "HOLD", "reason_codes": ["R"], "balance_after": 10.0, "facts": {"a": 1}}
    assert diff_response(200, exp, 200, ok) == []
    assert diff_response(200, exp, 409, ok)
    assert diff_response(200, exp, 200, {**ok, "facts": {"a": True}})  # bool != int
    assert diff_response(200, exp, 200, {**ok, "facts": {"a": 1, "b": 2}})  # extra fact


def test_extract_delivery_shapes():
    d = extract_delivery({"request": {"seq": 2}, "expected": {"status": 409, "body": {"error": "STALE_SEQ"}}}, 0)
    assert (d["status"], d["body"]) == (409, {"error": "STALE_SEQ"})
    d = extract_delivery({"seq": 1, "type": "LOGIN", "expect": {"decision": "ACK"}}, 1)
    assert d["request"]["seq"] == 1 and d["body"]["decision"] == "ACK"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", default=os.environ.get("NW_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--file", default=os.environ.get("NW_NIGHT0", "Night_Watch_Night_0.json"))
    ap.add_argument("--no-ooo", action="store_true", help="send waves in order, no stagger")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    sys.exit(run(a.base_url, Path(a.file), ooo=not a.no_ooo, verbose=a.verbose))
