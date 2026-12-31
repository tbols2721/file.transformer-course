"""Benign HTTP canary using the Chapter 33 server, with no raw content logging."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.error
import urllib.request


def probe(url, model, timeout=30):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with exactly the word blue."}],
        "temperature": 0,
        "max_tokens": 8,
    }
    start = time.perf_counter()
    record = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "prompt_hash": hashlib.sha256(
            body["messages"][0]["content"].encode()
        ).hexdigest(),
        "judge_version": None,
        "judge_score": None,
        "refusal": None,
        "attempt": 1,
    }
    try:
        request = urllib.request.Request(
            url + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read())
        text = data["choices"][0]["message"]["content"]
        usage = data["usage"]
        if any(
            type(usage[k]) is not int or usage[k] < 0
            for k in ("prompt_tokens", "completion_tokens")
        ):
            raise ValueError("bad usage")
        record.update(status="ok", exact_match=text.strip() == "blue", **usage)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        record.update(status="error", exact_match=False, error_type=type(exc).__name__)
    record["latency_s"] = time.perf_counter() - start
    return record


def alerts(rows, latency_limit=30):
    if not rows:
        raise ValueError("empty monitoring window")
    reasons = []
    if any(r["status"] != "ok" for r in rows):
        reasons.append("transport_or_schema")
    if any(r["latency_s"] > latency_limit for r in rows):
        reasons.append("latency_budget")
    if any(not r["exact_match"] for r in rows):
        reasons.append("canary_contract")
    return {
        "n": len(rows),
        "alert": bool(reasons),
        "reasons": reasons,
        "scope": "fixed benign canary; no claim about live user quality",
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8061")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    rows = [probe(args.url, args.model) for _ in range(3)]
    args.out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    print(json.dumps(alerts(rows), sort_keys=True))
