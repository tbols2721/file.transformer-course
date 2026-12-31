"""obs.py -- structured logs, embedded metrics, and reading a failure from them.

One request writes one JSON line. The line holds numbers and labels (tokens,
latency, stop reason, model ID, status), never the question or the answer text:
notes are personal data, and a log group is read by more people than a table.

Importing this module has no side effects.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

NAMESPACE = "NotesQA"
# Each deployment publishes a per-route copy and an all-routes copy.
# Both identify the project and environment, even in a shared account and Region.
DIMENSION_SETS = [["project", "environment", "route"], ["project", "environment"]]
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
LONG_NUMBER = re.compile(r"\b\d{6,}\b")


def user_hash(user_id: str | None) -> str:
    """A stable label for one user that does not reveal the user ID."""
    return hashlib.sha256((user_id or "anonymous").encode()).hexdigest()[:12]


def redact(text: str) -> str:
    """Mask e-mail addresses and long digit runs. Use it if text must be logged at all."""
    return LONG_NUMBER.sub("<number>", EMAIL.sub("<email>", text))


def model_fields(model) -> dict:
    """Model metadata shared by API and worker logs; never includes answer text."""
    return {"model_id": model.model_id or "none", "input_tokens": model.input_tokens,
            "output_tokens": model.output_tokens, "stop_reason": model.stop_reason,
            "model_latency_ms": model.latency_ms, "model_attempts": model.attempts,
            "model_errors": model.errors, "degraded": model.degraded}


def request_record(*, request_id: str, route: str, status: int, latency_ms: int, user_id: str | None,
                   question_chars: int = 0, model=None, retrieved: int = 0, cold_start: bool = False,
                   error_code: str = "", idempotent_replay: bool = False,
                   project: str = "notesqa", environment: str = "dev") -> dict:
    """The fields logged for one request. ``model`` is a ModelResult or None."""
    record = {"event": "request", "request_id": request_id, "route": route, "status": status,
              "latency_ms": latency_ms, "user": user_hash(user_id), "question_chars": question_chars,
              "retrieved": retrieved, "cold_start": cold_start, "idempotent_replay": idempotent_replay,
              "project": project, "environment": environment}
    if error_code:
        record["error_code"] = error_code
    if model is not None:
        record.update(model_fields(model))
    return record


def with_metrics(record: dict, timestamp_ms: int) -> dict:
    """Add a CloudWatch embedded metric format header, so the same log line also makes metrics."""
    metrics = [{"Name": "latency_ms", "Unit": "Milliseconds"}]
    for name in ("input_tokens", "output_tokens"):
        if name in record:
            metrics.append({"Name": name, "Unit": "Count"})
    out = dict(record)
    out["degraded_count"] = 1 if record.get("degraded") else 0
    out["error_count"] = 1 if record["status"] >= 500 else 0
    metrics += [{"Name": "degraded_count", "Unit": "Count"}, {"Name": "error_count", "Unit": "Count"}]
    out["_aws"] = {"Timestamp": timestamp_ms,
                   "CloudWatchMetrics": [{"Namespace": NAMESPACE, "Dimensions": DIMENSION_SETS, "Metrics": metrics}]}
    return out


def emit(record: dict, timestamp_ms: int, write=print) -> str:
    """Write one JSON line to standard output, where Lambda collects it."""
    line = json.dumps(with_metrics(record, timestamp_ms), sort_keys=True)
    write(line)
    return line


def percentile(values: list[float], q: float) -> float:
    """The nearest-rank percentile: the smallest value with at least q percent of values at or below it."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def summarise(lines: list[str]) -> dict:
    """Read request log lines back and compute what a dashboard would show."""
    records = [json.loads(line) for line in lines if line.strip().startswith("{")]
    requests = [r for r in records if r.get("event") == "request"]
    latencies = [r["latency_ms"] for r in requests]
    by_status: dict[str, int] = {}
    for r in requests:
        by_status[str(r["status"])] = by_status.get(str(r["status"]), 0) + 1
    n = len(requests)
    return {
        "requests": n,
        "by_status": dict(sorted(by_status.items())),
        "error_rate_5xx": sum(1 for r in requests if r["status"] >= 500) / n if n else 0.0,
        "degraded_rate": sum(1 for r in requests if r.get("degraded")) / n if n else 0.0,
        "p50_ms": percentile(latencies, 50), "p95_ms": percentile(latencies, 95), "max_ms": max(latencies, default=0),
        "input_tokens": sum(r.get("input_tokens", 0) for r in requests),
        "output_tokens": sum(r.get("output_tokens", 0) for r in requests),
        "model_errors": sorted({code for r in requests for code in r.get("model_errors", [])}),
    }


def find_request(lines: list[str], request_id: str) -> list[dict]:
    """Every log record that carries this request ID, in order: the first step of any investigation."""
    return [r for r in (json.loads(l) for l in lines if l.strip().startswith("{")) if r.get("request_id") == request_id]
