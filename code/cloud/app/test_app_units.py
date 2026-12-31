"""Unit tests for the notes question-answering service (code/cloud/app/notesqa).

Each test checks one piece against something independent: a value worked by hand,
a second implementation, or a property that must hold. Everything that needs AWS
runs in moto or against botocore's Stubber, with dummy credentials set by a fixture.
"""
from __future__ import annotations

import base64
import copy
import json
import math
import random
import sys
from decimal import Decimal
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for extra in (HERE, HERE.parent / "enterprise"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import sim_queue  # noqa: E402
import tfparse  # noqa: E402
from notesqa import (architecture, auth, capacity, cost, httpapi, model, obs, policy, retrieve, review,  # noqa: E402
                     store, teardown)


@pytest.fixture
def aws_env(monkeypatch, tmp_path):
    """Dummy credentials, a fixed Region, no metadata lookup, empty config files: nothing real is readable."""
    for name in ("config", "credentials"):
        (tmp_path / name).write_text("")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    for key, value in {"AWS_ACCESS_KEY_ID": "testing", "AWS_SECRET_ACCESS_KEY": "testing",
                       "AWS_SESSION_TOKEN": "testing", "AWS_DEFAULT_REGION": "us-east-1", "AWS_REGION": "us-east-1",
                       "AWS_EC2_METADATA_DISABLED": "true", "AWS_CONFIG_FILE": str(tmp_path / "config"),
                       "AWS_SHARED_CREDENTIALS_FILE": str(tmp_path / "credentials")}.items():
        monkeypatch.setenv(key, value)


@pytest.fixture
def harness(aws_env):
    import harness as module
    return module


# ------------------------------------------------------------------ architecture
def test_timeout_chain_is_strictly_decreasing_and_detects_a_bad_value():
    assert all(row["ok"] for row in architecture.timeout_budget())
    assert architecture.TIMEOUTS["api_gateway_integration"] == 30          # the documented HTTP API limit
    bad = dict(architecture.TIMEOUTS, lambda_function=60)
    assert [row["ok"] for row in architecture.timeout_budget(bad)].count(False) == 1


def test_every_hop_answers_all_five_questions():
    assert len(architecture.HOPS) == 6
    for hop in architecture.HOPS:
        assert all(hop[key] for key in ("caller", "callee", "identity", "stores", "fails", "cost"))


# ------------------------------------------------------------------ HTTP layer
def test_parse_event_reads_identity_only_from_verified_claims():
    event = httpapi.make_event("POST", "/ask", {"question": "q", "user_id": "user-bo"}, claims={"sub": "user-ada"})
    assert httpapi.parse_event(event).user_id == "user-ada"
    assert httpapi.parse_event(httpapi.make_event("POST", "/ask", {"user_id": "user-bo"})).user_id is None


def test_parse_event_rejects_bad_input_with_400():
    for mutate, code in [(lambda e: e.update(body="{not json"), "bad_json"),
                         (lambda e: e.update(body="[1]"), "bad_json"),
                         (lambda e: e.update(version="1.0"), "unsupported_event"),
                         (lambda e: e.update(body="%%%", isBase64Encoded=True), "bad_encoding")]:
        event = httpapi.make_event("POST", "/ask", {"question": "q"})
        mutate(event)
        with pytest.raises(httpapi.ApiError) as err:
            httpapi.parse_event(event)
        assert (err.value.status, err.value.code) == (400, code)


def test_base64_body_and_header_case():
    event = httpapi.make_event("POST", "/ask", {"question": "hello"}, headers={"Idempotency-Key": "k"})
    assert "idempotency-key" in event["headers"] and "Idempotency-Key" not in event["headers"]
    event["body"] = base64.b64encode(event["body"].encode()).decode()
    event["isBase64Encoded"] = True
    assert httpapi.parse_event(event).body == {"question": "hello"}


def test_require_text_limits():
    assert httpapi.require_text({"q": "  hi  "}, "q", 10) == "hi"
    for body in (None, {}, {"q": ""}, {"q": 7}, {"q": "x" * 11}):
        with pytest.raises(httpapi.ApiError):
            httpapi.require_text(body, "q", 10)


def test_response_body_is_a_json_string_with_the_request_id():
    out = httpapi.response(201, {"a": 1}, request_id="r-1")
    assert out["statusCode"] == 201 and json.loads(out["body"]) == {"a": 1}
    assert out["headers"]["x-request-id"] == "r-1"


# ------------------------------------------------------------------ retrieval
def test_cosine_matches_a_value_worked_by_hand():
    # Two texts, vocabulary {a, b}. df(a) = 2, df(b) = 1, N = 2.
    texts = ["alpha alpha beta", "alpha"]
    df = retrieve.document_frequency(texts)
    idf_a, idf_b = math.log(3 / 3) + 1, math.log(3 / 2) + 1
    v1 = {"a": 2 * idf_a, "b": 1 * idf_b}   # alpha, beta
    v2 = {"a": 1 * idf_a}
    expected = (v1["a"] * v2["a"]) / (math.hypot(v1["a"], v1["b"]) * abs(v2["a"]))
    got = retrieve.cosine(retrieve.vector(texts[0], df, 2), retrieve.vector(texts[1], df, 2))
    assert got == pytest.approx(expected, rel=1e-12)


def test_rank_orders_thresholds_and_handles_no_notes():
    notes = [{"title": "cats", "text": "cats purr and sleep"}, {"title": "dogs", "text": "dogs bark loudly"},
             {"title": "queues", "text": "a queue delivers messages at least once"}]
    assert [r["note"]["title"] for r in retrieve.rank("why do dogs bark", notes)] == ["dogs"]
    assert retrieve.rank("quantum chromodynamics", notes) == []
    assert retrieve.rank("anything", []) == []
    scores = [r["score"] for r in retrieve.rank("cats and dogs sleep", notes, top_k=3, min_score=0.0)]
    assert scores == sorted(scores, reverse=True) and all(0.0 <= s <= 1.0 + 1e-12 for s in scores)


# ------------------------------------------------------------------ the model call
class ScriptedClient:
    """Stands in for bedrock-runtime: returns or raises what the script says, in order."""

    def __init__(self, script):
        self.script, self.calls = list(script), []

    def converse(self, **kwargs):
        from botocore.exceptions import ClientError
        self.calls.append(kwargs["modelId"])
        step = self.script.pop(0)
        if isinstance(step, str):
            raise ClientError({"Error": {"Code": step, "Message": step}}, "Converse")
        return step


OK = {"output": {"message": {"role": "assistant", "content": [{"text": "fine"}]}}, "stopReason": "end_turn",
      "usage": {"inputTokens": 10, "outputTokens": 2, "totalTokens": 12}, "metrics": {"latencyMs": 5}}
CFG = model.ModelConfig(model_id="primary", fallback_model_id="fallback")
PASSAGES = [{"title": "T", "text": "body"}]


def ask(script, **kwargs):
    client, slept = ScriptedClient(script), []
    result = model.answer(client, "q?", PASSAGES, CFG, sleep=slept.append, rng=random.Random(1), **kwargs)
    return client, slept, result


def test_model_success_first_try():
    client, slept, result = ask([OK])
    assert (client.calls, slept, result.text, result.degraded) == (["primary"], [], "fine", False)
    assert result.usage() == {"input_tokens": 10, "output_tokens": 2}


def test_model_retries_then_succeeds_with_bounded_jittered_waits():
    client, slept, result = ask(["ThrottlingException", "ModelTimeoutException", OK])
    assert client.calls == ["primary"] * 3 and result.attempts == 3
    assert result.errors == ["ThrottlingException", "ModelTimeoutException"]
    assert len(slept) == 2 and 0 <= slept[0] <= 0.2 and 0 <= slept[1] <= 0.4


def test_model_falls_back_then_degrades():
    client, _, result = ask(["ThrottlingException"] * 3 + [OK])
    assert client.calls == ["primary"] * 3 + ["fallback"] and result.model_id == "fallback" and not result.degraded
    client, _, result = ask(["ThrottlingException"] * 4)
    assert result.degraded and result.model_id is None and result.stop_reason == "degraded"
    assert "body" in result.text and result.usage() == {"input_tokens": 0, "output_tokens": 0}


def test_model_never_makes_more_calls_than_the_plan_allows():
    client, _, _ = ask(["ServiceUnavailableException"] * 10)
    assert len(client.calls) == CFG.max_attempts + 1


def test_model_non_retryable_error_is_raised_at_once():
    from botocore.exceptions import ClientError
    for code in ("ValidationException", "AccessDeniedException"):
        client = ScriptedClient([code, OK])
        with pytest.raises(ClientError):
            model.answer(client, "q?", PASSAGES, CFG, sleep=lambda s: None)
        assert client.calls == ["primary"]


def test_model_makes_no_call_without_time():
    client, _, result = ask([OK], time_left_ms=lambda: 100)
    assert client.calls == [] and result.degraded and result.errors == ["OutOfTime"]


class SlowClient(ScriptedClient):
    """A ScriptedClient whose every call takes ``seconds`` on a fake clock (a hung call ending at its timeout)."""

    def __init__(self, script, seconds):
        super().__init__(script)
        self.seconds, self.t = seconds, 0.0

    def converse(self, **kwargs):
        self.t += self.seconds() if callable(self.seconds) else self.seconds
        return super().converse(**kwargs)


def test_model_starts_no_attempt_whose_estimate_would_overrun_the_budget():
    # Review fault: the budget of section 1.2 was not enforced; a retry could start 20 s in and wait 20 s more.
    client = SlowClient(["ModelTimeoutException", OK], seconds=20.0)

    def sleep(s):
        client.t += s

    result = model.answer(client, "q?", PASSAGES, CFG, sleep=sleep, clock=lambda: client.t, rng=random.Random(0))
    assert client.calls == ["primary"] and result.degraded
    assert result.errors == ["ModelTimeoutException", "OutOfTime"]


def test_model_time_stays_in_budget_when_latencies_do_not_exceed_the_estimate():
    rng = random.Random(7)
    for _ in range(300):
        client = SlowClient(["ThrottlingException"] * 10, seconds=lambda: rng.uniform(0.0, CFG.attempt_limit_s))

        def sleep(s, client=client):
            client.t += s

        model.answer(client, "q?", PASSAGES, CFG, sleep=sleep, clock=lambda client=client: client.t,
                     rng=random.Random(rng.random()))
        assert client.t <= CFG.budget_s


def test_model_needs_one_full_attempt_plus_the_reserve_of_function_time():
    need = int(CFG.attempt_limit_s * 1000 + CFG.min_time_left_ms)          # 22 s + 3 s = 25,000 ms
    client, _, result = ask([OK], time_left_ms=lambda: need - 1)
    assert client.calls == [] and result.errors == ["OutOfTime"]
    client, _, result = ask([OK], time_left_ms=lambda: need)
    assert client.calls == ["primary"] and not result.degraded


def test_model_budget_matches_the_timeout_chain_and_the_client_settings():
    import inspect
    defaults = inspect.signature(model.make_client).parameters
    assert CFG.budget_s == architecture.TIMEOUTS["model_call_budget"]
    assert defaults["read_timeout"].default == architecture.TIMEOUTS["model_read_timeout"]
    assert CFG.attempt_limit_s == defaults["connect_timeout"].default + defaults["read_timeout"].default
    assert CFG.attempt_limit_s <= CFG.budget_s
    assert CFG.attempt_limit_s * 1000 + CFG.min_time_left_ms <= architecture.TIMEOUTS["lambda_function"] * 1000


def test_clients_built_for_lambda_use_the_declared_timeouts(aws_env, monkeypatch):
    # Review fault: architecture.TIMEOUTS declared 3 s for a DynamoDB call, but the clients kept the SDK's 60 s.
    from notesqa import handlers
    monkeypatch.setenv("TABLE_NAME", "notesqa-dev")
    monkeypatch.setenv("MODEL_ID", "primary")
    monkeypatch.setenv("PROJECT", "notesqa")
    monkeypatch.setenv("ENVIRONMENT", "dev")
    handlers.configure(None)
    try:
        d = handlers.deps()
        for client in (d.table.meta.client, d.sqs):
            cfg = client.meta.config
            assert cfg.connect_timeout + cfg.read_timeout == architecture.TIMEOUTS["dynamodb_call"]
        assert d.bedrock.meta.config.read_timeout == architecture.TIMEOUTS["model_read_timeout"]
        assert d.bedrock.meta.config.retries["total_max_attempts"] == 1
    finally:
        handlers.configure(None)


def test_backoff_is_full_jitter_under_a_capped_ceiling():
    rng = random.Random(0)
    for retry in range(1, 12):
        ceiling = min(CFG.max_delay_s, CFG.base_delay_s * 2 ** (retry - 1))
        samples = [model.backoff_delay(retry, CFG, rng) for _ in range(200)]
        assert 0 <= min(samples) and max(samples) <= ceiling <= CFG.max_delay_s


def test_request_has_the_documented_converse_shape_and_a_token_cap():
    request = model.build_request("m", "q?", PASSAGES, CFG)
    assert set(request) == {"modelId", "system", "messages", "inferenceConfig"}
    assert request["inferenceConfig"]["maxTokens"] == 300
    assert "[note 1: T]" in request["messages"][0]["content"][0]["text"]
    assert "(no notes matched)" in model.build_request("m", "q?", [], CFG)["messages"][0]["content"][0]["text"]


# ------------------------------------------------------------------ policies
N = policy.Names()


def test_api_and_worker_roles_differ_exactly_where_their_jobs_differ():
    api, worker = policy.api_role_policy(N), policy.worker_role_policy(N)
    decide = lambda p, a, r, c=None: policy.evaluate(p, a, r, c)[0]
    assert decide(api, "dynamodb:PutItem", N.table_arn) == "Allow" and decide(worker, "dynamodb:PutItem", N.table_arn) == "Deny"
    assert decide(api, "sqs:SendMessage", N.queue_arn) == "Allow" and decide(worker, "sqs:SendMessage", N.queue_arn) == "Deny"
    assert decide(worker, "sqs:DeleteMessage", N.queue_arn) == "Allow" and decide(api, "sqs:DeleteMessage", N.queue_arn) == "Deny"
    for p in (api, worker):
        for action in ("dynamodb:Scan", "dynamodb:DeleteTable", "dynamodb:DeleteItem", "iam:PassRole", "s3:GetObject", "*"):
            assert decide(p, action, N.table_arn) == "Deny"
        assert decide(p, "dynamodb:Query", N.table_arn.replace("notesqa-dev", "other")) == "Deny"
        assert decide(p, "bedrock:InvokeModel", N.model_arns()[0]) == "Deny"
        assert decide(p, "bedrock:InvokeModel", N.model_arns()[0], {"bedrock:InferenceProfileArn": N.profile_arn}) == "Allow"
        assert decide(p, "bedrock:InvokeModel", N.model_arns()[0], {"bedrock:InferenceProfileArn": "arn:other"}) == "Deny"
        assert policy.lint(p) == []


def test_the_traced_function_may_send_traces_and_only_it():
    # Review fault: lambda.tf sets Active tracing on the API function, but its role could not write to X-Ray.
    api, worker = policy.api_role_policy(N), policy.worker_role_policy(N)
    for action in ("xray:PutTraceSegments", "xray:PutTelemetryRecords"):
        assert policy.evaluate(api, action, "*")[0] == "Allow"
        assert policy.evaluate(worker, action, "*")[0] == "Deny"
    assert policy.evaluate(api, "xray:GetTraceSummaries", "*")[0] == "Deny"
    cfg = tfparse.load_dir()
    traced = {name for name, res in cfg["resources"].items()
              if name.startswith("aws_lambda_function.") and "tracing_config" in res}
    assert traced == {"aws_lambda_function.api"}
    # '*' is still a finding when any action in the statement could have been scoped
    mixed = {"Statement": [{"Sid": "M", "Effect": "Allow", "Action": ["xray:PutTraceSegments", "s3:GetObject"],
                            "Resource": "*"}]}
    assert policy.lint(mixed) == ["M: resource is '*'"]


def test_explicit_deny_beats_allow_and_default_is_deny():
    doc = {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": "s3:*", "Resource": "*"},
        {"Effect": "Deny", "Action": "s3:DeleteObject", "Resource": "arn:aws:s3:::b/*"}]}
    assert policy.evaluate(doc, "s3:GetObject", "arn:aws:s3:::b/k")[0] == "Allow"
    assert policy.evaluate(doc, "s3:DeleteObject", "arn:aws:s3:::b/k") == ("Deny", policy.evaluate(doc, "s3:DeleteObject", "arn:aws:s3:::b/k")[1])
    assert "explicit" in policy.evaluate(doc, "s3:DeleteObject", "arn:aws:s3:::b/k")[1]
    assert "implicit" in policy.evaluate(doc, "ec2:RunInstances", "*")[1]
    assert len(policy.lint(doc)) >= 2


def test_trust_policy_names_only_the_lambda_service():
    statement = policy.TRUST_POLICY["Statement"][0]
    assert statement["Principal"] == {"Service": "lambda.amazonaws.com"} and statement["Action"] == "sts:AssumeRole"


# ------------------------------------------------------------------ caller claims
def test_claim_checks_cover_each_documented_claim():
    now = 1_000_000
    good = {"iss": "I", "aud": "A", "exp": now + 10, "nbf": now - 10, "iat": now - 10, "scope": "read ask"}
    check = lambda c, **k: auth.check_claims(c, issuer="I", audiences=["A"], now=now, **k)[0]
    assert check(good)
    assert not check({**good, "iss": "J"}) and not check({**good, "aud": "B"})
    assert not check({**good, "exp": now}) and not check({**good, "nbf": now + 1}) and not check({**good, "iat": now + 1})
    assert check({**good, "aud": ["B", "A"]})
    no_aud = {k: v for k, v in good.items() if k != "aud"}
    assert not check(no_aud) and check({**no_aud, "client_id": "A"})
    assert check(good, required_scopes=["ask"]) and not check(good, required_scopes=["admin"])
    header, payload = auth.decode_unverified(auth.unsigned_example_token(good))
    assert payload == good and header["alg"] == "RS256"


# ------------------------------------------------------------------ cost and capacity
def test_cost_total_matches_an_independent_float_computation():
    prices, w = cost.load_prices(), cost.Workload()
    lines = cost.estimate(w, prices, requests=1000)
    by_hand = (1000 * w.output_tokens / 1e6 * 5.50 + 1000 * w.input_tokens / 1e6 * 1.10
               + 1000 * (w.lambda_memory_mb / 1024) * w.lambda_seconds * 0.0000166667 + 1000 / 1e6 * 0.20
               + 1000 / 1e6 * 1.00 + 1000 * w.dynamodb_write_units / 1e6 * 0.625
               + 1000 * w.dynamodb_read_units / 1e6 * 0.125 + 1000 * w.log_bytes / 1024 ** 3 * 0.50)
    assert float(cost.total(lines)) == pytest.approx(by_hand, rel=1e-9)
    assert float(cost.total(lines)) == pytest.approx(2.383291, abs=5e-7)
    tokens = sum(line.usd for line in lines if line.name.startswith("Bedrock"))
    assert tokens / cost.total(lines) > Decimal("0.99")


def test_cost_scales_linearly_and_async_adds_only_queue_requests():
    prices = cost.load_prices()
    one, ten = cost.total(cost.estimate(cost.Workload(), prices, 1000)), cost.total(cost.estimate(cost.Workload(), prices, 10000))
    assert ten == one * 10
    extra = cost.total(cost.estimate(cost.Workload(async_fraction=1.0), prices, 1000)) - one
    assert extra > 0 and extra < Decimal("0.05")


def test_concurrency_formula_and_first_limit():
    assert capacity.concurrency(10, 1.8) == pytest.approx(18.0)
    limits = capacity.Limits(function_reserved_concurrency=20)
    rate, name = capacity.max_rps(1.8, 2150, limits)
    assert name == "model tokens per minute" and rate == pytest.approx(200_000 / 2150 / 60)
    big = capacity.Limits(function_reserved_concurrency=20, model_tokens_per_minute=10 ** 9)
    assert capacity.max_rps(1.8, 2150, big) == (10.0, "API Gateway requests per second")


def test_quota_tokens_count_output_tokens_at_the_burndown_rate():
    # Review fault: the quota was charged input + output (the billed count); Bedrock's token burndown
    # page gives 5x for output tokens of Anthropic Claude models up to version 4.7.
    assert capacity.OUTPUT_BURNDOWN == 5
    assert capacity.quota_tokens(900, 250) == 900 + 5 * 250 == 2150
    assert capacity.quota_tokens(900, 250, burndown=1) == 1150                  # a model without burndown
    assert capacity.quota_tokens(900, 0) == 900


def test_token_bucket_never_admits_more_than_burst_plus_rate_times_time():
    for rps, seconds in ((5, 30), (20, 30), (200, 10)):
        row = capacity.ramp([(rps, seconds)], rate=10, burst=20)[0]
        assert row["accepted"] + row["throttled"] == row["sent"] == rps * seconds
        assert row["accepted"] <= 20 + 10 * seconds + 1
        if rps <= 10:
            assert row["throttled"] == 0


# ------------------------------------------------------------------ the queue model
def test_idempotent_consumer_never_duplicates_and_naive_tracks_p():
    for seed in range(3):
        assert sim_queue.run(0.5, 2000, 5, True, seed)["duplicate_rate"] == 0.0
        naive = sim_queue.run(0.2, 4000, 5, False, seed)
        assert abs(naive["duplicate_rate"] - 0.2) < 0.03
    assert sim_queue.run(0.0, 500, 5, False, 0) == {"duplicate_rate": 0.0, "dlq_rate": 0.0, "mean_receives": 1.0}
    assert sim_queue.run(1.0, 100, 5, False, 0)["dlq_rate"] == 1.0
    assert sim_queue.run(0.2, 500, 5, False, 7) == sim_queue.run(0.2, 500, 5, False, 7)


# ------------------------------------------------------------------ observability
def test_percentile_is_nearest_rank_and_redact_masks():
    values = [5, 1, 9, 3, 7]
    assert obs.percentile(values, 50) == 5 and obs.percentile(values, 95) == 9 and obs.percentile(values, 0) == 1
    assert obs.redact("write to a.b@example.org re 1234567") == "write to <email> re <number>"
    assert obs.user_hash("user-ada") != "user-ada" and obs.user_hash("user-ada") == obs.user_hash("user-ada")


def test_log_line_has_the_embedded_metric_header_the_specification_requires():
    record = obs.request_record(request_id="r", route="POST /ask", status=500, latency_ms=12, user_id="u")
    line = json.loads(obs.emit(record, 1_700_000_000_000, write=lambda s: None))
    header = line["_aws"]
    assert header["Timestamp"] == 1_700_000_000_000
    directive = header["CloudWatchMetrics"][0]
    assert directive["Namespace"] == "NotesQA" and directive["Dimensions"] == [["project", "environment", "route"], ["project", "environment"]]
    for metric in directive["Metrics"]:
        assert isinstance(line[metric["Name"]], (int, float))       # every declared metric has a numeric value
    assert all(dimension in line for dimension_set in directive["Dimensions"] for dimension in dimension_set)
    assert line["error_count"] == 1 and "user-ada" not in json.dumps(line)


def test_an_alarm_counts_the_500s_that_the_handler_returns():
    # Review fault: the only error alarm read AWS/Lambda Errors, which counts exceptions that escape the
    # handler and runtime failures such as timeouts. api_handler turns every exception into a 500 response,
    # so a broken service kept that alarm quiet. The service-wide error_count metric counts them.
    cfg = tfparse.load_dir()
    alarm = cfg["resources"]["aws_cloudwatch_metric_alarm.server_errors"]
    assert (alarm["namespace"], alarm["metric_name"], alarm["statistic"]) == ("NotesQA", "error_count", "Sum")
    assert set(alarm["dimensions"]) == {"project", "environment"}       # all routes, one deployment
    assert ["project", "environment"] in obs.DIMENSION_SETS
    lambda_alarm = cfg["resources"]["aws_cloudwatch_metric_alarm.api_errors"]
    assert (lambda_alarm["namespace"], lambda_alarm["metric_name"]) == ("AWS/Lambda", "Errors")


# ------------------------------------------------------------------ storage (moto)
def test_table_design_query_reads_only_one_users_items(harness):
    import boto3
    from moto import mock_aws
    with mock_aws():
        table = store.create_table(boto3.resource("dynamodb"), "t")
        for i in range(5):
            store.put_note(table, "ada", f"2026-12-0{i + 1}T00:00:00Z", f"n{i}", "text")
        for i in range(40):
            store.put_note(table, f"u{i}", "2026-11-01T00:00:00Z", "x", "y")
        q, s = store.query_notes(table, "ada"), store.scan_notes_of(table, "ada")
        assert q["scanned"] == 5 and s["scanned"] == 45 and len(q["items"]) == len(s["items"]) == 5
        assert [i["title"] for i in q["items"]] == ["n4", "n3", "n2", "n1", "n0"]
        assert [i["title"] for i in store.query_notes(table, "ada", newest_first=False, limit=2)["items"]] == ["n0", "n1"]
        assert store.query_notes(table, "nobody")["items"] == []
        assert all(item["pk"] == "USER#ada" for item in q["items"])


def test_conditional_writes_let_exactly_one_writer_win(harness):
    import boto3
    from moto import mock_aws
    with mock_aws():
        table = store.create_table(boto3.resource("dynamodb"), "t")
        wins = [store.put_answer_once(table, "ada", "k", {"n": i}, 0) for i in range(5)]
        assert wins == [True, False, False, False, False]
        assert store.plain(store.get_answer(table, "ada", "k")["answer"]) == {"n": 0}
        assert store.put_answer_once(table, "bo", "k", {"n": 9}, 0)             # another user's key does not collide
        store.put_job(table, "ada", "j", "q?", "2026-12-08T00:00:00Z")
        assert [store.finish_job_once(table, "ada", "j", {"a": i}) for i in range(3)] == [True, False, False]
        assert store.finish_job_once(table, "ada", "missing", {}) is False
        assert store.count_attempt(table, "ada", "j") == 1 and store.count_attempt(table, "ada", "j") == 2


def test_document_keys_are_safe_prefixed_and_separate_different_timestamps():
    key = store.document_key("user-ada", "2026-12-05T20:30:00Z", "My File (v2)/../x.TXT")
    assert key.startswith("users/user-ada/documents/2026/12/20261205T203000Z_")
    tail = key.split("/")[-1].split("_", 1)[1]
    assert tail == "my-file-v2.x.txt" and ".." not in key and " " not in key and tail == tail.lower() and key.count("/") == 5
    assert key != store.document_key("user-ada", "2026-12-05T20:30:01Z", "My File (v2)/../x.TXT")
    assert len(key.encode()) < 1024


# ------------------------------------------------------------------ handlers end to end (moto + Stubber)
QUESTION = {"question": "How many warmup steps does the learning rate use?"}


def test_ask_replays_by_idempotency_key_without_a_second_model_call(harness):
    with harness.world([harness.converse_ok("4000 steps (note 1).", 200, 10)]) as w:
        first = w.call("POST", "/ask", QUESTION, headers={"Idempotency-Key": "k"})
        again = w.call("POST", "/ask", QUESTION, headers={"Idempotency-Key": "k"})
        assert first["statusCode"] == again["statusCode"] == 200 and first["body"] == again["body"]
        assert again["headers"]["x-idempotent-replay"] == "true"
        w.stubber.assert_no_pending_responses()            # exactly one model call was made


def test_users_never_see_each_others_notes(harness):
    script = [harness.converse_ok("a", 1, 1), harness.converse_ok("b", 1, 1)]
    with harness.world(script) as w:
        mine = w.body(w.call("POST", "/ask", QUESTION))
        theirs = w.body(w.call("POST", "/ask", QUESTION, user=harness.OTHER_USER))
        assert [s["title"] for s in mine["sources"]] == ["Learning rate warmup"]
        assert [s["title"] for s in theirs["sources"]] == ["Private note of another user"]
        listed = w.body(w.call("GET", "/notes", user=harness.OTHER_USER))["notes"]
        assert [n["title"] for n in listed] == ["Private note of another user"]
        spoof = w.call("POST", "/notes", {"title": "t", "text": "x", "user_id": harness.OTHER_USER})
        assert spoof["statusCode"] == 201
        assert len(w.body(w.call("GET", "/notes", user=harness.OTHER_USER))["notes"]) == 1   # the spoof wrote to the caller


def test_status_codes_and_error_shape(harness):
    with harness.world([]) as w:
        cases = [(w.call("POST", "/ask", QUESTION, user=None), 401, "unauthenticated"),
                 (w.call("GET", "/nope"), 404, "not_found"),
                 (w.call("POST", "/ask", {"q": 1}), 400, "invalid_field"),
                 (w.call("GET", "/jobs/x", route_key="GET /jobs/{job_id}", path_parameters={"job_id": "x"}), 404, "not_found"),
                 (w.call("POST", "/ask", QUESTION, request_id="r-9"), 500, "internal")]
        for response, status, code in cases:
            body = json.loads(response["body"])
            assert response["statusCode"] == status and body["error"]["code"] == code and "request_id" in body
        assert json.loads(cases[-1][0]["body"])["error"]["message"] == "internal error"     # nothing internal leaks


def test_degraded_answer_is_a_200_marked_degraded_and_is_not_stored(harness):
    with harness.world(["ThrottlingException"] * 4 + [harness.converse_ok("real", 5, 5)]) as w:
        first = w.body(w.call("POST", "/ask", QUESTION, headers={"Idempotency-Key": "k"}))
        assert first["degraded"] is True and first["model_id"] is None and "Learning rate warmup" in first["answer"]
        second = w.body(w.call("POST", "/ask", QUESTION, headers={"Idempotency-Key": "k"}))
        assert second["degraded"] is False and second["answer"] == "real"


def test_logs_carry_numbers_and_never_text(harness):
    with harness.world([harness.converse_ok("The secret answer is plums.", 123, 45)]) as w:
        w.call("POST", "/ask", QUESTION, request_id="r-1")
        w.call("POST", "/notes", {"title": "Diary", "text": "my private thought about pears"}, request_id="r-2")
        logged = "".join(w.deps.lines)
        for forbidden in ("warmup", "plums", "pears", "Diary", harness.USER, "Bearer"):
            assert forbidden not in logged
        first = json.loads(w.deps.lines[0])
        assert (first["request_id"], first["input_tokens"], first["output_tokens"], first["stop_reason"]) == ("r-1", 123, 45, "end_turn")
        assert first["question_chars"] == len(QUESTION["question"]) and first["cold_start"] is True
        assert json.loads(w.deps.lines[1])["cold_start"] is False
        assert obs.find_request(w.deps.lines, "r-2")[0]["status"] == 201


def test_jobs_are_created_once_and_processed_once(harness):
    from notesqa import handlers
    with harness.world([harness.converse_ok("answer", 9, 3)]) as w:
        a = w.call("POST", "/jobs", QUESTION, headers={"Idempotency-Key": "j1"})
        b = w.call("POST", "/jobs", QUESTION, headers={"Idempotency-Key": "j1"})
        assert a["statusCode"] == b["statusCode"] == 202 and a["body"] == b["body"]
        job_id = w.body(a)["job_id"]
        assert len(w.table.scan()["Items"]) == len(harness.SAMPLE_NOTES) + 1 + 1          # notes + other user + ONE job
        messages = w.sqs.receive_message(QueueUrl=w.queue_url, MaxNumberOfMessages=10).get("Messages", [])
        assert len(messages) == 2                    # the job was still waiting, so the duplicate queued it again
        assert json.loads(messages[0]["Body"]) == {"user_id": harness.USER, "job_id": job_id}    # no question text in the queue
        context = harness.FakeContext()
        assert handlers.process_job(w.deps, harness.USER, job_id, context) == "done"
        assert handlers.process_job(w.deps, harness.USER, job_id, context) == "already-done"   # the second copy
        c = w.call("POST", "/jobs", QUESTION, headers={"Idempotency-Key": "j1"})
        assert c["body"] == a["body"]
        assert "Messages" not in w.sqs.receive_message(QueueUrl=w.queue_url, VisibilityTimeout=0)  # done: nothing sent
        w.stubber.assert_no_pending_responses()
        done = w.body(w.call("GET", f"/jobs/{job_id}", route_key="GET /jobs/{job_id}", path_parameters={"job_id": job_id}))
        assert done["status"] == "DONE" and done["result"]["answer"] == "answer"
        other = w.call("GET", f"/jobs/{job_id}", route_key="GET /jobs/{job_id}", path_parameters={"job_id": job_id},
                       user=harness.OTHER_USER)
        assert other["statusCode"] == 404                            # another user cannot read the job


def test_a_job_whose_message_was_lost_is_queued_by_the_retry(harness):
    # Review fault: if put_job succeeded and send_message failed, the caller got a 500, and its retry with the
    # same key met ConditionalCheckFailed and returned 202 without sending: the job stayed PENDING for ever.
    from botocore.exceptions import ClientError
    with harness.world([]) as w:
        real_send = w.sqs.send_message

        def broken_send(**kwargs):
            raise ClientError({"Error": {"Code": "InternalError", "Message": "stubbed"}}, "SendMessage")

        w.deps.sqs = type("BrokenSqs", (), {"send_message": staticmethod(broken_send)})()
        first = w.call("POST", "/jobs", QUESTION, headers={"Idempotency-Key": "lost"})
        assert first["statusCode"] == 500
        w.deps.sqs = type("Sqs", (), {"send_message": staticmethod(real_send)})()
        retry = w.call("POST", "/jobs", QUESTION, headers={"Idempotency-Key": "lost"})
        assert retry["statusCode"] == 202
        messages = w.sqs.receive_message(QueueUrl=w.queue_url, MaxNumberOfMessages=10).get("Messages", [])
        assert [json.loads(m["Body"])["job_id"] for m in messages] == [w.body(retry)["job_id"]]


def test_worker_reports_only_the_failed_records(harness):
    from notesqa import handlers
    with harness.world([harness.converse_ok("a", 1, 1)]) as w:
        w.call("POST", "/jobs", QUESTION, request_id="r-1")
        w.sqs.send_message(QueueUrl=w.queue_url, MessageBody="not json")
        w.sqs.send_message(QueueUrl=w.queue_url, MessageBody=json.dumps({"user_id": harness.USER, "job_id": "missing"}))
        messages = w.sqs.receive_message(QueueUrl=w.queue_url, MaxNumberOfMessages=10, AttributeNames=["All"])["Messages"]
        out = handlers.worker_handler(harness.sqs_event(messages), harness.FakeContext())
        failed = {f["itemIdentifier"] for f in out["batchItemFailures"]}
        good = [m["MessageId"] for m in messages if m["Body"].startswith("{") and "missing" not in m["Body"]]
        assert len(failed) == 2 and good[0] not in failed
        assert handlers.worker_handler({"Records": []}, harness.FakeContext()) == {"batchItemFailures": []}


def test_worker_leaves_the_message_when_the_model_is_unavailable(harness):
    from notesqa import handlers
    with harness.world(["ThrottlingException"] * 4) as w:
        job_id = w.body(w.call("POST", "/jobs", QUESTION))["job_id"]
        messages = w.sqs.receive_message(QueueUrl=w.queue_url, AttributeNames=["All"])["Messages"]
        out = handlers.worker_handler(harness.sqs_event(messages), harness.FakeContext())
        assert len(out["batchItemFailures"]) == 1
        assert store.get_job(w.table, harness.USER, job_id)["status"] == "PENDING"


# ------------------------------------------------------------------ teardown (moto)
def test_teardown_removes_everything_and_is_idempotent(harness):
    from moto import mock_aws
    with mock_aws():
        c = harness.clients()
        harness.deploy_in_moto(c)
        before = teardown.inventory(c, "notesqa")
        assert teardown.count(before) == 18 and all(before[k] for k in teardown.ORDER if k != "api")
        teardown.teardown(c, "notesqa", log=lambda line: None)
        assert teardown.count(teardown.inventory(c, "notesqa")) == 0
        teardown.teardown(c, "notesqa", log=lambda line: None)
        assert c["iam"].list_roles()["Roles"] == [] and c["s3"].list_buckets()["Buckets"] == []


def test_teardown_does_not_touch_other_projects(harness):
    from moto import mock_aws
    with mock_aws():
        c = harness.clients()
        harness.deploy_in_moto(c)
        c["sqs"].create_queue(QueueName="payroll-jobs")
        c["s3"].create_bucket(Bucket="payroll-data")
        teardown.teardown(c, "notesqa", log=lambda line: None)
        assert len(c["sqs"].list_queues()["QueueUrls"]) == 1 and len(c["s3"].list_buckets()["Buckets"]) == 1


# ------------------------------------------------------------------ Terraform as data, review
def test_terraform_wiring_checks_pass_and_can_fail():
    cfg = tfparse.load_dir()
    assert all(passed for _, passed, _ in tfparse.checks(cfg))
    broken = copy.deepcopy(cfg)
    broken["resources"]["aws_apigatewayv2_route.routes"]["authorization_type"] = "NONE"
    broken["resources"]["aws_sqs_queue.jobs"]["visibility_timeout_seconds"] = 30
    del broken["resources"]["aws_lambda_event_source_mapping.jobs"]["function_response_types"]
    failed = {name for name, passed, _ in tfparse.checks(broken) if not passed}
    assert failed == {"every route requires a JWT", "queue visibility timeout is 6 x the function timeout",
                      "the worker reports partial batch failures"}


def test_state_has_a_remote_backend_with_locking_per_environment():
    # Review fault: no backend block, so the deploy workflow's `apply` kept state on the CI runner and lost it.
    import hcl2
    versions = hcl2.loads((tfparse.TF_DIR / "versions.tf").read_text())
    assert any("backend" in block for block in versions["terraform"])
    keys = set()
    for env in ("dev", "prod"):
        cfg = tfparse.clean(hcl2.loads((tfparse.TF_DIR / "envs" / f"{env}.s3.tfbackend").read_text()))
        assert cfg["use_lockfile"] is True and cfg["encrypt"] is True and env in cfg["bucket"] and env in cfg["key"]
        keys.add((cfg["bucket"], cfg["key"]))
    assert len(keys) == 2
    for wf in ("plan", "deploy"):
        text = (HERE / "workflows" / f"{wf}.yml").read_text()
        inits = [line for line in text.splitlines() if " init " in line]
        assert inits and all("-backend-config=envs/prod.s3.tfbackend" in line for line in inits)


def test_the_lambda_integration_names_its_method():
    # Review fault: the provider documentation says integration_method "Must be specified if integration_type is not MOCK".
    integration = tfparse.load_dir()["resources"]["aws_apigatewayv2_integration.api"]
    assert integration["integration_type"] == "AWS_PROXY" and integration["integration_method"] == "POST"


def test_terraform_policies_match_the_python_policies():
    """The IAM statements in iam.tf name the same Sids and actions as notesqa/policy.py."""
    cfg = tfparse.load_dir()
    for kind, document in (("api", policy.api_role_policy(N)), ("worker", policy.worker_role_policy(N))):
        text = str(cfg["resources"][f"aws_iam_role_policy.{kind}"]["policy"])
        for statement in document["Statement"]:
            assert statement["Sid"] in text
            for action in policy.as_list(statement["Action"]):
                assert action in text, (kind, action)
        for absent in ("dynamodb:Scan", "dynamodb:DeleteItem", "dynamodb:*"):
            assert absent not in text


def test_environment_files_set_every_required_variable_and_differ_only_in_values():
    cfg = tfparse.load_dir()
    required = {name for name, body in cfg["variables"].items() if "default" not in body}
    dev, prod = (tfparse.load_tfvars(tfparse.TF_DIR / "envs" / f"{env}.tfvars") for env in ("dev", "prod"))
    assert required <= set(dev) and set(dev) == set(prod)
    assert dev["environment"] == "dev" and prod["environment"] == "prod"


def test_review_checklist_is_complete_and_blank_keeps_the_questions():
    assert review.count() == 24 and len(review.CHECKLIST) == 7
    assert all(q.endswith("?") and a and s for rows in review.CHECKLIST.values() for q, a, s in rows)
    blank = review.blank()
    assert [q for rows in blank.values() for q, _, _ in rows] == [q for rows in review.CHECKLIST.values() for q, _, _ in rows]
    assert all(a == "" for rows in blank.values() for _, a, _ in rows)
