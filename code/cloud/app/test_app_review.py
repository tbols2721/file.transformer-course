"""Regression probes for the 2026-12-08 outside review; AWS stays in moto."""
import json
import random
import subprocess
import sys
import zipfile

import pytest

from test_app_units import (HERE, CFG, OK, PASSAGES, QUESTION, ScriptedClient,
                            SlowClient, aws_env, harness)
from notesqa import capacity, handlers, httpapi, model, obs, store
import tfparse


def test_archive_preserves_the_importable_package(tmp_path):
    archive = tfparse.load_dir()["data"]["archive_file.package"]
    source = tfparse.first(archive, "dynamic")["source"]
    assert 'fileset("${path.module}/../notesqa", "*.py")' in source["for_each"]
    content = tfparse.first(source, "content")
    assert content["filename"] == "notesqa/${source.value}"
    assert '../notesqa/${source.value}' in content["content"]
    package = tmp_path / "package.zip"
    with zipfile.ZipFile(package, "w") as out:
        for path in sorted((HERE / "notesqa").glob("*.py")):
            out.writestr(content["filename"].replace("${source.value}", path.name), path.read_bytes())
    result = subprocess.run([sys.executable, "-I", "-S", "-c",
                             f"import sys; sys.path.insert(0, {str(package)!r}); "
                             "from notesqa.handlers import api_handler, worker_handler; "
                             "assert callable(api_handler) and callable(worker_handler)"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("missing", [False, True])
def test_job_recovery_uses_strong_read_and_never_acknowledges_missing_job(harness, missing):
    with harness.world([]) as w:
        real_send = w.deps.sqs
        class BrokenSend:
            def send_message(self, **kwargs):
                raise RuntimeError("injected send failure")
        w.deps.sqs = BrokenSend()
        assert w.call("POST", "/jobs", QUESTION, headers={"Idempotency-Key": "lost"})["statusCode"] == 500
        w.deps.sqs = real_send
        original = w.table.get_item
        reads = []
        def read(**kwargs):
            reads.append(kwargs)
            return original(**kwargs) if kwargs.get("ConsistentRead") and not missing else {}
        w.table.get_item = read
        out = w.call("POST", "/jobs", QUESTION, headers={"Idempotency-Key": "lost"})
        messages = w.sqs.receive_message(QueueUrl=w.queue_url).get("Messages", [])
        assert reads[-1].get("ConsistentRead") is True
        assert out["statusCode"] == (503 if missing else 202)
        assert len(messages) == (0 if missing else 1)


def test_worker_mapping_gives_healthy_jobs_separate_time_budgets(harness):
    batch_size = tfparse.load_dir()["resources"]["aws_lambda_event_source_mapping.jobs"]["batch_size"]
    with harness.world([]) as w:
        client = SlowClient([OK] * 10, seconds=4.5)
        w.deps.bedrock = client
        w.deps.monotonic = lambda: client.t
        for i in range(10):
            store.put_job(w.table, harness.USER, str(i), QUESTION["question"], "2026-12-08")
        failures = []
        for start in range(0, 10, batch_size):
            began = client.t
            class ClockContext:
                def get_remaining_time_in_millis(self):
                    return int((29 - (client.t - began)) * 1000)
            event = {"Records": [{"messageId": str(i), "body": json.dumps({"user_id": harness.USER, "job_id": str(i)})}
                                 for i in range(start, min(start + batch_size, 10))]}
            failures.extend(handlers.worker_handler(event, ClockContext())["batchItemFailures"])
        assert failures == []
        assert len(client.calls) == 10


def test_budget_check_cannot_interrupt_a_call_that_exceeds_its_estimate():
    client = SlowClient([OK], seconds=30)
    result = model.answer(client, "q", PASSAGES, CFG, clock=lambda: client.t)
    assert result.text == "fine" and client.t > CFG.budget_s


def test_default_jitter_does_not_restart_a_fixed_seed(monkeypatch):
    seeds = []
    real_random = random.Random
    def factory(*args):
        seeds.append(args)
        return real_random(*args)
    monkeypatch.setattr(model.random, "Random", factory)
    for _ in range(3):
        client = ScriptedClient(["ThrottlingException", OK])
        model.answer(client, "q", PASSAGES, CFG, sleep=lambda _: None)
    assert seeds == [(), (), ()]


def test_document_name_and_timestamp_can_collide():
    assert store.document_key("ada", "2026-12-08T10:00:00Z", "Report A.txt") == \
           store.document_key("ada", "2026-12-08T10:00:00Z", "report-a.txt")


def test_capacity_includes_the_configured_route_limit():
    stage = tfparse.load_dir()["resources"]["aws_apigatewayv2_stage.default"]
    route_limit = tfparse.first(stage, "default_route_settings")["throttling_rate_limit"]
    limits = capacity.Limits(function_reserved_concurrency=20, model_tokens_per_minute=2_000_000)
    assert capacity.max_rps(1.8, 2150, limits)[0] == route_limit


@pytest.mark.parametrize("script,failed", [([OK], False), (["ThrottlingException"] * 4, True)])
def test_worker_logs_model_metadata_without_text(harness, script, failed):
    with harness.world(script) as w:
        job = w.body(w.call("POST", "/jobs", QUESTION))["job_id"]
        out = handlers.worker_handler({"Records": [{"messageId": "m", "body": json.dumps(
            {"user_id": harness.USER, "job_id": job})}]}, harness.FakeContext())
        line = json.loads(w.deps.lines[-1])
        fields = {"model_id", "input_tokens", "output_tokens", "stop_reason", "model_latency_ms",
                  "model_attempts", "model_errors", "degraded"}
        assert fields <= line.keys()
        assert line["degraded"] is failed
        assert bool(out["batchItemFailures"]) is failed
        assert not {"text", "answer", "question", "notes"} & line.keys()
        assert "warmup" not in w.deps.lines[-1]


def test_paid_call_can_repeat_after_a_failed_save_but_both_calls_are_logged(harness, monkeypatch):
    with harness.world([OK, OK]) as w:
        job = w.body(w.call("POST", "/jobs", QUESTION))["job_id"]
        event = {"Records": [{"messageId": "m", "body": json.dumps({"user_id": harness.USER, "job_id": job})}]}
        real_finish = store.finish_job_once
        def failed_save(*args):
            raise RuntimeError("injected failure after model completion")
        monkeypatch.setattr(store, "finish_job_once", failed_save)
        assert handlers.worker_handler(event, harness.FakeContext())["batchItemFailures"]
        assert json.loads(w.deps.lines[-1])["input_tokens"] == 10
        monkeypatch.setattr(store, "finish_job_once", real_finish)
        assert handlers.worker_handler(event, harness.FakeContext()) == {"batchItemFailures": []}
        assert json.loads(w.deps.lines[-1])["input_tokens"] == 10
        w.stubber.assert_no_pending_responses()


@pytest.mark.parametrize("body", ["{bad json", "[]", "x" * (httpapi.MAX_BODY_BYTES + 1)])
def test_invalid_bodies_keep_request_identity(harness, body):
    with harness.world([]):
        event = httpapi.make_event("POST", "/ask", body, request_id="req-malformed")
        out = handlers.api_handler(event, harness.FakeContext())
        assert out["headers"].get("x-request-id") == "req-malformed"
        assert json.loads(out["body"])["request_id"] == "req-malformed"
        assert json.loads(handlers.deps().lines[-1])["request_id"] == "req-malformed"


def test_parser_normalizes_headers_from_hand_built_events():
    event = httpapi.make_event("POST", "/ask", QUESTION)
    event["headers"] = {"Idempotency-Key": "k"}
    assert httpapi.parse_event(event).headers == {"idempotency-key": "k"}


def test_metrics_and_alarms_separate_project_and_environment():
    record = obs.request_record(request_id="r", route="POST /ask", status=500, latency_ms=1, user_id=None)
    identities = []
    for env in ("dev", "prod"):
        line = obs.with_metrics(dict(record, project="notesqa", environment=env), 0)
        dims = line["_aws"]["CloudWatchMetrics"][0]["Dimensions"]
        identities.append({tuple((name, line[name]) for name in names) for names in dims})
    assert identities[0].isdisjoint(identities[1])
    cfg = tfparse.load_dir()
    for name in ("server_errors", "degraded"):
        dims = cfg["resources"][f"aws_cloudwatch_metric_alarm.{name}"]["dimensions"]
        assert dims["project"] == "${var.project}" and dims["environment"] == "${var.environment}"
    for name in ("api", "worker"):
        env = tfparse.first(cfg["resources"][f"aws_lambda_function.{name}"], "environment")["variables"]
        assert env["PROJECT"] == "${var.project}" and env["ENVIRONMENT"] == "${var.environment}"
