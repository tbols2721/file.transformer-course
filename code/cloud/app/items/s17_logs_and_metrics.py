"""Section 10: structured logs and metrics from twelve requests, then reading one failure from the logs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # code/cloud/app, where the package lives
import offline

offline.make_safe()     # dummy keys, empty config files, no metadata lookup: BEFORE boto3 is imported

import json

import boto3

import harness
from harness import converse_ok
from notesqa import obs

Q = {"question": "How many warmup steps does the learning rate use?"}
ok = lambda ms: converse_ok("4000 steps (note 1).", 212, 18, latency_ms=ms)
script = [ok(800), ok(950), ok(700), "ThrottlingException", ok(1100), ok(900), ok(4200),
          "ThrottlingException", "ThrottlingException", "ThrottlingException", "ServiceUnavailableException",
          ok(850), converse_ok("4000 steps and then it", 212, 300, stop_reason="max_tokens", latency_ms=5200)]
plan = ["ask"] * 6 + ["bad", "ask", "ask", "notes", "ask", "boom"]      # the 12 requests, in order

with harness.world(script) as w:
    for n, kind in enumerate(plan, start=1):
        rid = f"req-{n:04d}"
        if kind == "ask":
            w.call("POST", "/ask", Q, request_id=rid)
        elif kind == "bad":
            w.call("POST", "/ask", {"q": "wrong field"}, request_id=rid)
        elif kind == "notes":
            w.call("GET", "/notes", request_id=rid)
        else:
            w.call("POST", "/ask", Q, request_id=rid)            # the stub is empty by now: an internal fault
    lines = list(w.deps.lines)

    first = json.loads(lines[0])
    print("one log line, pretty-printed (the _aws key is the embedded metric format header):")
    print(json.dumps(first, indent=1))

    print()
    print("what a dashboard would show for these", len(lines), "requests:")
    for key, value in obs.summarise(lines).items():
        print(f"   {key:<16}{value}")

    print()
    print("reading a failure: which requests returned 5xx or a degraded answer?")
    for line in lines:
        r = json.loads(line)
        if r["status"] >= 500 or r.get("degraded") or r.get("stop_reason") == "max_tokens":
            print("  ", {k: r[k] for k in ("request_id", "status", "latency_ms", "error_code", "stop_reason",
                                           "model_errors", "model_attempts", "degraded") if k in r})

    print()
    record = obs.find_request(lines, "req-0008")[0]
    print("req-0008 in full:", {k: v for k, v in record.items() if k != "_aws"})

    print()
    print("the text never reaches the log:", "warmup" not in "".join(lines), "| question_chars logged instead:", first["question_chars"])
    print("redact():", obs.redact("mail ada@example.org about invoice 20261208 today"))

    cw = boto3.client("cloudwatch")
    cw.put_metric_alarm(AlarmName="notesqa-dev-degraded-answers", Namespace=obs.NAMESPACE, MetricName="degraded_count",
                        Dimensions=[{"Name": "project", "Value": "notesqa"}, {"Name": "environment", "Value": "dev"},
                                    {"Name": "route", "Value": "POST /ask"}], Statistic="Sum", Period=300,
                        EvaluationPeriods=1, Threshold=5, ComparisonOperator="GreaterThanOrEqualToThreshold",
                        TreatMissingData="notBreaching")
    alarm = cw.describe_alarms(AlarmNames=["notesqa-dev-degraded-answers"])["MetricAlarms"][0]
    print("alarm:", {k: alarm[k] for k in ("AlarmName", "Namespace", "MetricName", "Statistic", "Period",
                                           "Threshold", "ComparisonOperator", "TreatMissingData")})

    print()
    records = [json.loads(line) for line in lines]
    print("5xx answers in these lines (error_count, every route):", sum(r["error_count"] for r in records))
    print("exceptions that escaped the handler (what Lambda's Errors metric counts): 0, "
          "because api_handler returned each 500 as a response")
