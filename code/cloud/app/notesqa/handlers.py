"""handlers.py -- the two Lambda entry points: ``api_handler`` and ``worker_handler``.

    client -> API Gateway HTTP API -> api_handler -> DynamoDB, Bedrock, SQS
                                      SQS queue   -> worker_handler -> DynamoDB, Bedrock

Routes served by api_handler:

    POST /notes          store a note                     -> 201
    GET  /notes          list the caller's notes          -> 200
    POST /ask            answer a question now            -> 200
    POST /jobs           queue a question for the worker  -> 202
    GET  /jobs/{job_id}  read a queued question's result  -> 200

Everything the handlers need from outside (table, queue, model client, clock)
lives in one ``Deps`` object. In Lambda, ``deps()`` builds it once per execution
environment from environment variables; tests call ``configure()`` with fakes.
Importing this module has no side effects.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Callable

from . import model as model_mod
from . import architecture, obs, retrieve, store
from .httpapi import (MAX_NOTE_CHARS, MAX_QUESTION_CHARS, MAX_TITLE_CHARS, ApiError, error_response,
                      parse_event, require_text, response)

ANSWER_TTL_SECONDS = 24 * 3600


@dataclass
class Deps:
    table: object                       # boto3 DynamoDB Table resource
    bedrock: object                     # bedrock-runtime client
    model_cfg: model_mod.ModelConfig
    sqs: object | None = None           # SQS client (only the API needs it)
    queue_url: str = ""
    now: Callable[[], float] = time.time                 # wall clock, seconds
    monotonic: Callable[[], float] = time.monotonic      # for measuring durations
    sleep: Callable[[float], None] = time.sleep
    log: Callable[[str], None] = print
    cold: bool = True                   # True until the first invocation has finished
    lines: list = field(default_factory=list)            # every log line written, for tests
    rng: random.Random | None = None                    # tests may supply a repeatable generator
    project: str = "notesqa"
    environment: str = "dev"


_deps: Deps | None = None


def configure(deps_obj: Deps | None) -> None:
    """Install dependencies (tests, the lesson's items) or clear them (pass None)."""
    global _deps
    _deps = deps_obj


def deps() -> Deps:
    """Return the dependencies, building them from the environment on first use.

    In Lambda this runs once per execution environment: the clients it creates are
    reused by every later invocation that lands in the same environment.
    """
    global _deps
    if _deps is None:
        import boto3
        from botocore.config import Config
        region = os.environ.get("AWS_REGION", "us-east-1")
        data = Config(connect_timeout=architecture.DATA_CONNECT_TIMEOUT_S, read_timeout=architecture.DATA_READ_TIMEOUT_S)
        _deps = Deps(
            table=boto3.resource("dynamodb", config=data).Table(os.environ["TABLE_NAME"]),
            bedrock=model_mod.make_client(region),
            model_cfg=model_mod.ModelConfig(model_id=os.environ["MODEL_ID"],
                                            fallback_model_id=os.environ.get("FALLBACK_MODEL_ID") or None,
                                            max_tokens=int(os.environ.get("MAX_TOKENS", "300"))),
            sqs=boto3.client("sqs", config=data), queue_url=os.environ.get("QUEUE_URL", ""),
            project=os.environ["PROJECT"], environment=os.environ["ENVIRONMENT"])
    return _deps


def iso(now: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now))


def time_left(context) -> Callable[[], int]:
    """How many milliseconds this invocation has left, from the Lambda context object."""
    return context.get_remaining_time_in_millis if context is not None else (lambda: 60_000)


def answer_question(d: Deps, user_id: str, question: str, context) -> tuple[dict, model_mod.ModelResult, int]:
    """Retrieve the caller's notes, rank them, ask the model. Shared by /ask and the worker."""
    notes = store.query_notes(d.table, user_id)["items"]
    ranked = retrieve.rank(question, notes, top_k=2)
    passages = [{"title": row["note"]["title"], "text": row["note"]["text"]} for row in ranked]
    result = model_mod.answer(d.bedrock, question, passages, d.model_cfg, time_left_ms=time_left(context),
                              sleep=d.sleep, clock=d.monotonic, rng=d.rng)
    body = {"answer": result.text, "degraded": result.degraded, "model_id": result.model_id,
            "sources": [{"note_id": row["note"]["note_id"], "title": row["note"]["title"],
                         "score": round(row["score"], 4)} for row in ranked],
            "usage": result.usage(), "stop_reason": result.stop_reason}
    return body, result, len(ranked)


# ------------------------------------------------------------------ routes
def post_note(d, req, context):
    title = require_text(req.body, "title", MAX_TITLE_CHARS)
    text = require_text(req.body, "text", MAX_NOTE_CHARS)
    item = store.put_note(d.table, req.user_id, iso(d.now()), title, text)
    return response(201, {"note_id": item["note_id"], "created": item["created"]}, request_id=req.request_id), {}


def get_notes(d, req, context):
    items = store.query_notes(d.table, req.user_id)["items"]
    notes = [{"note_id": i["note_id"], "created": i["created"], "title": i["title"]} for i in items]
    return response(200, {"notes": notes}, request_id=req.request_id), {}


def post_ask(d, req, context):
    question = require_text(req.body, "question", MAX_QUESTION_CHARS)
    key = req.headers.get("idempotency-key", "")
    if key:
        saved = store.get_answer(d.table, req.user_id, key)
        if saved:
            return (response(200, store.plain(saved["answer"]), request_id=req.request_id,
                             headers={"x-idempotent-replay": "true"}),
                    {"question_chars": len(question), "idempotent_replay": True})
    body, result, n_retrieved = answer_question(d, req.user_id, question, context)
    if key and not result.degraded:
        store.put_answer_once(d.table, req.user_id, key, store.to_dynamo(body), int(d.now()) + ANSWER_TTL_SECONDS)
    return (response(200, body, request_id=req.request_id),
            {"question_chars": len(question), "model": result, "retrieved": n_retrieved})


def post_job(d, req, context):
    question = require_text(req.body, "question", MAX_QUESTION_CHARS)
    key = req.headers.get("idempotency-key") or req.request_id
    job_id = hashlib.sha256(f"{req.user_id}|{key}".encode()).hexdigest()[:16]
    from botocore.exceptions import ClientError
    try:
        store.put_job(d.table, req.user_id, job_id, question, iso(d.now()))
        send = True
    except ClientError as err:
        if err.response["Error"]["Code"] != "ConditionalCheckFailedException":
            raise
        # The job exists already: the same request was sent twice. If the first try stored the job but
        # failed to send the message, nothing would ever process it; so while no worker has started it,
        # send the message again. A second copy is harmless: the worker skips a job that is DONE.
        existing = store.get_job(d.table, req.user_id, job_id)
        if existing is None:
            raise ApiError(503, "job_unavailable", "job state is unavailable; retry with the same idempotency key")
        send = existing.get("status") == "PENDING" and int(existing.get("attempts", 0)) == 0
    if send:
        d.sqs.send_message(QueueUrl=d.queue_url, MessageBody=json.dumps({"user_id": req.user_id, "job_id": job_id}))
    return (response(202, {"job_id": job_id, "status_url": f"/jobs/{job_id}"}, request_id=req.request_id),
            {"question_chars": len(question)})


def get_job(d, req, context):
    job = store.get_job(d.table, req.user_id, req.path_parameters.get("job_id", ""))
    if job is None:
        raise ApiError(404, "not_found", "no such job")
    body = {"job_id": job["job_id"], "status": job["status"]}
    if job["status"] == "DONE":
        body["result"] = store.plain(job["answer"])
    return response(200, body, request_id=req.request_id), {}


ROUTES = {"POST /notes": post_note, "GET /notes": get_notes, "POST /ask": post_ask,
          "POST /jobs": post_job, "GET /jobs/{job_id}": get_job}


def api_handler(event, context):
    """Lambda entry point for the HTTP API."""
    d = deps()
    start = d.monotonic()
    request_id = (event.get("requestContext") or {}).get("requestId", "")
    route, user_id, extra = event.get("routeKey", ""), None, {}
    try:
        req = parse_event(event)
        request_id, route, user_id = req.request_id, req.route_key, req.user_id
        if not user_id:
            raise ApiError(401, "unauthenticated", "no verified caller identity on the request")
        route_fn = ROUTES.get(route)
        if route_fn is None:
            raise ApiError(404, "not_found", f"no route {route}")
        out, extra = route_fn(d, req, context)
    except ApiError as err:
        out, extra = error_response(err, request_id), {"error_code": err.code}
    except Exception as err:            # anything unexpected: say nothing internal to the caller
        out = response(500, {"error": {"code": "internal", "message": "internal error"},
                             "request_id": request_id}, request_id=request_id)
        extra = {"error_code": type(err).__name__}
    record = obs.request_record(request_id=request_id, route=route, status=out["statusCode"],
                                latency_ms=int((d.monotonic() - start) * 1000), user_id=user_id,
                                cold_start=d.cold, project=d.project, environment=d.environment, **extra)
    d.lines.append(obs.emit(record, int(d.now() * 1000), write=d.log))
    d.cold = False
    return out


# ------------------------------------------------------------------ the queue worker
def process_job(d: Deps, user_id: str, job_id: str, context, *, model_metadata: dict | None = None) -> str:
    """Finish once; repeated or concurrent deliveries can still repeat the paid model call.

    Fill model_metadata before the final write, so a failed write or degraded result
    does not discard the model fields from the worker's log.
    """
    job = store.get_job(d.table, user_id, job_id)
    if job is None:
        raise ValueError(f"job {job_id} not found")
    if job["status"] == "DONE":
        return "already-done"
    store.count_attempt(d.table, user_id, job_id)
    body, result, _ = answer_question(d, user_id, job["question"], context)
    if model_metadata is not None:
        model_metadata.update(obs.model_fields(result))
    if result.degraded:
        raise RuntimeError("model unavailable; leave the message for a retry")
    return "done" if store.finish_job_once(d.table, user_id, job_id, store.to_dynamo(body)) else "already-done"


def worker_handler(event, context):
    """Lambda entry point for the SQS event source mapping.

    Returns the messages that failed, so only those are delivered again
    (the event source mapping must have ReportBatchItemFailures switched on).
    """
    d = deps()
    failures = []
    for record in event.get("Records", []):
        outcome, error = "", ""
        model_metadata = {}
        try:
            message = json.loads(record["body"])
            outcome = process_job(d, message["user_id"], message["job_id"], context, model_metadata=model_metadata)
        except Exception as err:
            failures.append({"itemIdentifier": record["messageId"]})
            outcome, error = "failed", type(err).__name__
        line = json.dumps({"event": "job", "message_id": record["messageId"], "outcome": outcome, "error": error,
                           "receive_count": int(record.get("attributes", {}).get("ApproximateReceiveCount", "1")),
                           "project": d.project, "environment": d.environment, **model_metadata},
                          sort_keys=True)
        d.log(line)
        d.lines.append(line)
    return {"batchItemFailures": failures}
