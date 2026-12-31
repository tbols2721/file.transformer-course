"""architecture.py -- the request path as data, and the questions to ask of it.

Each hop answers the five questions the lesson asks of any architecture:
who calls whom, with which identity, what is stored where, what fails how,
and what it costs. ``timeout_budget`` compares settings; socket timeouts and scheduling targets
do not guarantee total call deadlines.

Importing this module has no side effects.
"""
from __future__ import annotations

HOPS = [
    {"n": 1, "caller": "client", "callee": "API Gateway HTTP API",
     "identity": "a JWT from the identity provider, in the Authorization header",
     "stores": "nothing (access logs only)", "fails": "401 bad token, 429 throttled, 503 integration failure",
     "cost": "per request"},
    {"n": 2, "caller": "API Gateway", "callee": "Lambda function notesqa-api",
     "identity": "a resource-based policy on the function names apigateway.amazonaws.com",
     "stores": "nothing (logs only)", "fails": "429 no concurrency left, timeout, unhandled error -> 500",
     "cost": "per request + per GB-second"},
    {"n": 3, "caller": "notesqa-api", "callee": "DynamoDB table",
     "identity": "the function's execution role (IAM)",
     "stores": "notes, stored answers, jobs", "fails": "throttling, conditional check failed, access denied",
     "cost": "per read and write unit + per GB-month"},
    {"n": 4, "caller": "notesqa-api", "callee": "Amazon Bedrock (Converse)",
     "identity": "the function's execution role (IAM)",
     "stores": "nothing in your account by default", "fails": "429 throttling, 408 model timeout, 503 unavailable",
     "cost": "per input token + per output token"},
    {"n": 5, "caller": "notesqa-api", "callee": "SQS queue (asynchronous path)",
     "identity": "the function's execution role (IAM)",
     "stores": "messages for up to the retention period", "fails": "duplicates (at-least-once), poison messages -> DLQ",
     "cost": "per request"},
    {"n": 6, "caller": "Lambda event source mapping", "callee": "Lambda function notesqa-worker",
     "identity": "the worker's execution role reads the queue",
     "stores": "job results in the table", "fails": "retry after the visibility timeout, then the DLQ",
     "cost": "per request + per GB-second"},
]

# Seconds in the configured chain. Socket waits and model budgets are not total call deadlines.
TIMEOUTS = {
    "client": 35.0,
    "api_gateway_integration": 30.0,     # the documented maximum for an HTTP API
    "lambda_function": 29.0,
    "model_call_budget": 25.0,           # target for scheduling attempts and backoff
    "model_read_timeout": 20.0,          # wait between socket reads
    "dynamodb_call": 3.0,                # connect 1 + read 2, not a total call limit (handlers.deps)
}
DATA_CONNECT_TIMEOUT_S, DATA_READ_TIMEOUT_S = 1.0, 2.0   # the SDK's own 60-second defaults are far too long
CHAIN = ["client", "api_gateway_integration", "lambda_function", "model_call_budget", "model_read_timeout"]


def timeout_budget(timeouts: dict[str, float] = TIMEOUTS) -> list[dict]:
    """For each caller -> callee pair along the chain: is the caller's wait longer than the callee's?"""
    rows = []
    for outer, inner in zip(CHAIN, CHAIN[1:]):
        rows.append({"outer": outer, "outer_s": timeouts[outer], "inner": inner, "inner_s": timeouts[inner],
                     "ok": timeouts[outer] > timeouts[inner], "margin_s": timeouts[outer] - timeouts[inner]})
    return rows


def questions(hop: dict) -> list[str]:
    """The five questions, answered for one hop."""
    return [f"who calls whom?     {hop['caller']} -> {hop['callee']}",
            f"with which identity? {hop['identity']}",
            f"what is stored?      {hop['stores']}",
            f"what fails, and how? {hop['fails']}",
            f"what does it cost?   {hop['cost']}"]
