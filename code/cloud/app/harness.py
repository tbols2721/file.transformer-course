"""harness.py -- the offline world the lesson's items, tests and notebook run in.

It provides sample notes, a fake Lambda context, a clock you control, a Bedrock
client answered by botocore's Stubber, and ``world()``, which creates the table,
the queues and the bucket inside moto and wires them into the handlers.

Call ``offline.make_safe()`` before importing this module's users of boto3.
Importing this module has no side effects.
"""
from __future__ import annotations

import contextlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent / "enterprise") not in sys.path:
    sys.path.insert(0, str(HERE.parent / "enterprise"))

from notesqa import handlers, httpapi, model, store  # noqa: E402

USER = "user-ada"
OTHER_USER = "user-bo"
MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"      # the enterprise lesson's stub ID
FALLBACK_ID = "us.example.fallback-model-v1:0"                 # a PLACEHOLDER, not a real model ID
ISSUER = "https://cognito-idp.us-east-1.amazonaws.com/us-east-1_EXAMPLE"
AUDIENCE = "example-app-client-id"

SAMPLE_NOTES = [
    ("2026-11-03T09:15:00Z", "Attention scaling",
     "Scaled dot-product attention divides the scores by the square root of d_k so that the softmax "
     "does not saturate when d_k is large."),
    ("2026-11-10T18:40:00Z", "Learning rate warmup",
     "The paper raises the learning rate linearly for the first 4000 warmup steps and then decays it "
     "with the inverse square root of the step number."),
    ("2026-11-21T07:05:00Z", "Label smoothing",
     "Label smoothing of 0.1 makes the model less sure of itself. It hurts perplexity but improves "
     "accuracy and BLEU."),
    ("2026-12-01T12:00:00Z", "DynamoDB keys",
     "A partition key decides where an item lives. A sort key orders the items inside one partition. "
     "A Query needs the partition key."),
    ("2026-12-05T20:30:00Z", "Lambda cold start",
     "A cold start is the setup Lambda does before the first invocation in a new execution environment. "
     "Clients created outside the handler are reused by later invocations."),
    ("2026-12-07T08:20:00Z", "SQS visibility timeout",
     "After a consumer receives a message it is hidden for the visibility timeout. If the consumer does "
     "not delete it in time, the queue delivers it again."),
]


def sample_note_dicts() -> list[dict]:
    return [{"created": created, "title": title, "text": text} for created, title, text in SAMPLE_NOTES]


class FakeContext:
    """The parts of the Lambda context object the handlers use, with values you choose."""

    def __init__(self, remaining_ms: int = 29_000, request_id: str = "local-0001",
                 function_name: str = "notesqa-dev-api", memory_mb: int = 512):
        self.aws_request_id = request_id
        self.function_name = function_name
        self.memory_limit_in_mb = memory_mb
        self.invoked_function_arn = f"arn:aws:lambda:us-east-1:123456789012:function:{function_name}"
        self._remaining_ms = remaining_ms

    def get_remaining_time_in_millis(self) -> int:
        return self._remaining_ms


class FakeClock:
    """A clock that moves only when told to: ``sleep`` and ``tick`` advance it."""

    def __init__(self, start: float = 1796724000.0):       # 2026-12-08T10:00:00Z
        self.t = start
        self.slept: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.t += seconds

    def tick(self, seconds: float) -> None:
        self.t += seconds


def converse_ok(text: str, input_tokens: int, output_tokens: int, stop_reason: str = "end_turn",
                latency_ms: int = 900) -> dict:
    """A Converse response in the documented shape. The text and counts are invented for the lesson."""
    from stub_data import text_response
    return text_response(text, input_tokens, output_tokens, stop_reason=stop_reason, latency_ms=latency_ms)


def stubbed_bedrock(script: list, clock: FakeClock | None = None):
    """A bedrock-runtime client whose answers come from ``script``, first in, first out.

    Each entry is a Converse response dict, or a string naming an error code
    (for example "ThrottlingException"). Returns (client, stubber). If a clock is
    given, each scripted call advances it by the response's latencyMs (errors: 50 ms).
    """
    from botocore.stub import Stubber
    client = model.make_client("us-east-1")
    stubber = Stubber(client)
    for entry in script:
        if isinstance(entry, str):
            stubber.add_client_error("converse", service_error_code=entry, service_message=f"stubbed {entry}",
                                     http_status_code=429 if entry == "ThrottlingException" else 503)
        else:
            stubber.add_response("converse", entry)
    stubber.activate()
    if clock is not None:
        delays = [50 if isinstance(e, str) else e["metrics"]["latencyMs"] for e in script]
        real = client.converse

        def timed_converse(**kwargs):
            clock.tick(delays.pop(0) / 1000 if delays else 0.0)
            return real(**kwargs)
        client.converse = timed_converse
    return client, stubber


@dataclass
class World:
    table: object
    sqs: object
    s3: object
    queue_url: str
    dlq_url: str
    bucket: str
    clock: FakeClock
    deps: handlers.Deps
    stubber: object

    def call(self, method: str, path: str, body=None, *, user: str | None = USER, headers: dict | None = None,
             route_key: str | None = None, path_parameters: dict | None = None, request_id: str = "req-0001",
             context: FakeContext | None = None) -> dict:
        """Send one HTTP-shaped request through api_handler and return its response dict."""
        claims = {"sub": user, "iss": ISSUER, "aud": AUDIENCE} if user else None
        event = httpapi.make_event(method, path, body, headers=headers, claims=claims, route_key=route_key,
                                   path_parameters=path_parameters, request_id=request_id)
        return handlers.api_handler(event, context or FakeContext())

    def body(self, resp: dict) -> dict:
        return json.loads(resp["body"])


@contextlib.contextmanager
def world(script: list | None = None, *, seed_notes: bool = True, fallback: bool = True, quiet: bool = True,
          max_receive_count: int = 3, visibility_timeout: int = 30):
    """Create the service's resources in moto and install them in the handlers.

    Usage:  with harness.world([converse_ok(...)]) as w:  w.call("POST", "/ask", {...})
    """
    import boto3
    from moto import mock_aws
    with mock_aws():
        dynamodb = boto3.resource("dynamodb")
        table = store.create_table(dynamodb, "notesqa-dev")
        sqs = boto3.client("sqs")
        dlq_url = sqs.create_queue(QueueName="notesqa-dev-jobs-dlq")["QueueUrl"]
        dlq_arn = sqs.get_queue_attributes(QueueUrl=dlq_url, AttributeNames=["QueueArn"])["Attributes"]["QueueArn"]
        queue_url = sqs.create_queue(QueueName="notesqa-dev-jobs", Attributes={
            "VisibilityTimeout": str(visibility_timeout),
            "RedrivePolicy": json.dumps({"deadLetterTargetArn": dlq_arn, "maxReceiveCount": max_receive_count}),
        })["QueueUrl"]
        s3 = boto3.client("s3")
        bucket = "notesqa-dev-documents-123456789012"
        s3.create_bucket(Bucket=bucket)
        clock = FakeClock()
        bedrock, stubber = stubbed_bedrock(script or [], clock)
        cfg = model.ModelConfig(model_id=MODEL_ID, fallback_model_id=FALLBACK_ID if fallback else None)
        deps = handlers.Deps(table=table, bedrock=bedrock, model_cfg=cfg, sqs=sqs, queue_url=queue_url,
                             now=clock.now, monotonic=clock.now, sleep=clock.sleep, rng=random.Random(0),
                             log=(lambda line: None) if quiet else print)
        handlers.configure(deps)
        if seed_notes:
            for created, title, text in SAMPLE_NOTES:
                store.put_note(table, USER, created, title, text)
            store.put_note(table, OTHER_USER, "2026-12-02T10:00:00Z", "Private note of another user",
                           "The learning rate warmup in my other project is 500 steps.")
        try:
            yield World(table, sqs, s3, queue_url, dlq_url, bucket, clock, deps, stubber)
        finally:
            handlers.configure(None)


def sqs_event(messages: list[dict], queue_arn: str = "arn:aws:sqs:us-east-1:123456789012:notesqa-dev-jobs") -> dict:
    """Turn messages from sqs.receive_message into the event Lambda passes to a function."""
    return {"Records": [{
        "messageId": m["MessageId"], "receiptHandle": m["ReceiptHandle"], "body": m["Body"],
        "attributes": {"ApproximateReceiveCount": m.get("Attributes", {}).get("ApproximateReceiveCount", "1")},
        "messageAttributes": {}, "md5OfBody": m.get("MD5OfBody", ""), "eventSource": "aws:sqs",
        "eventSourceARN": queue_arn, "awsRegion": "us-east-1"} for m in messages]}


def deploy_in_moto(c: dict, project: str = "notesqa-dev") -> None:
    """Create, in moto, one of each kind of resource the Terraform configuration declares
    (except the HTTP API, whose mock needs a package this repository does not install)."""
    import io
    import zipfile
    from notesqa import policy
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("notesqa/handlers.py", "def api_handler(event, context):\n    return {}\n")
    names = policy.Names(table=project, queue=f"{project}-jobs", api_function=f"{project}-api",
                         worker_function=f"{project}-worker")
    c["dynamodb"].create_table(TableName=project, KeySchema=store.KEY_SCHEMA, AttributeDefinitions=store.ATTRIBUTES,
                               BillingMode="PAY_PER_REQUEST", Tags=[{"Key": "Project", "Value": "notesqa"}])
    dlq = c["sqs"].create_queue(QueueName=f"{project}-jobs-dlq", tags={"Project": "notesqa"})["QueueUrl"]
    dlq_arn = c["sqs"].get_queue_attributes(QueueUrl=dlq, AttributeNames=["QueueArn"])["Attributes"]["QueueArn"]
    queue = c["sqs"].create_queue(QueueName=f"{project}-jobs", tags={"Project": "notesqa"}, Attributes={
        "RedrivePolicy": json.dumps({"deadLetterTargetArn": dlq_arn, "maxReceiveCount": 5})})["QueueUrl"]
    queue_arn = c["sqs"].get_queue_attributes(QueueUrl=queue, AttributeNames=["QueueArn"])["Attributes"]["QueueArn"]
    bucket = f"{project}-documents-123456789012"
    c["s3"].create_bucket(Bucket=bucket)
    c["s3"].put_bucket_versioning(Bucket=bucket, VersioningConfiguration={"Status": "Enabled"})
    c["s3"].put_object(Bucket=bucket, Key="users/user-ada/documents/2026/12/a.txt", Body=b"one")
    c["s3"].put_object(Bucket=bucket, Key="users/user-ada/documents/2026/12/a.txt", Body=b"two")
    c["s3"].delete_object(Bucket=bucket, Key="users/user-ada/documents/2026/12/a.txt")     # leaves a delete marker
    for kind, document in (("api", policy.api_role_policy(names)), ("worker", policy.worker_role_policy(names))):
        role = c["iam"].create_role(RoleName=f"{project}-{kind}", Tags=[{"Key": "Project", "Value": "notesqa"}],
                                    AssumeRolePolicyDocument=json.dumps(policy.TRUST_POLICY))["Role"]["Arn"]
        c["iam"].put_role_policy(RoleName=f"{project}-{kind}", PolicyName="permissions",
                                 PolicyDocument=json.dumps(document))
        c["logs"].create_log_group(logGroupName=f"/aws/lambda/{project}-{kind}")
        c["logs"].put_retention_policy(logGroupName=f"/aws/lambda/{project}-{kind}", retentionInDays=14)
        c["lambda"].create_function(FunctionName=f"{project}-{kind}", Runtime="python3.13", Role=role,
                                    Handler=f"notesqa.handlers.{kind}_handler", Code={"ZipFile": buffer.getvalue()},
                                    Timeout=29, MemorySize=512, Tags={"Project": "notesqa"})
    c["lambda"].create_event_source_mapping(EventSourceArn=queue_arn, FunctionName=f"{project}-worker", BatchSize=1,
                                            FunctionResponseTypes=["ReportBatchItemFailures"])
    for name, namespace, metric in ((f"{project}-api-errors", "AWS/Lambda", "Errors"),
                                    (f"{project}-jobs-dlq-not-empty", "AWS/SQS", "ApproximateNumberOfMessagesVisible")):
        c["cloudwatch"].put_metric_alarm(AlarmName=name, Namespace=namespace, MetricName=metric, Statistic="Sum",
                                         Period=60, EvaluationPeriods=5, DatapointsToAlarm=3, Threshold=1,
                                         ComparisonOperator="GreaterThanOrEqualToThreshold",
                                         TreatMissingData="notBreaching")


def clients() -> dict:
    """The boto3 clients teardown.inventory needs. Call inside mock_aws()."""
    import boto3
    return {name: boto3.client(name) for name in ("lambda", "cloudwatch", "sqs", "logs", "s3", "dynamodb", "iam")}
