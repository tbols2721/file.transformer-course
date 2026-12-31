"""Tests for the Bedrock lesson's code. Every test can fail.

Three groups:

1. unit tests of each module, with numbers worked by hand in the lesson;
2. safety: the whole application runs with sockets refused and with every file
   call under ``~/.aws`` recorded, and both records must stay empty;
3. evidence: the transcripts quoted in the lesson (saved under
   ``runs/bedrock_from_zero_20261208/``) must equal fresh program output, and every
   Python block in the lesson must run and print what the lesson shows.

Nothing here writes under ``work/``, ``runs/`` or ``tutorial/``; files go to ``tmp_path``.
"""
from __future__ import annotations

import io
import json
import math
import random
import re
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from offline import HomeAwsGuard, NetworkAttempt, SocketGuard, install_dummy_aws_env, offline_client  # noqa: E402

install_dummy_aws_env()          # before any module below imports botocore

from botocore.exceptions import ClientError, ParamValidationError  # noqa: E402
from botocore.stub import Stubber  # noqa: E402

import assistant as app  # noqa: E402
import converse as cv  # noqa: E402
import cost as costs  # noqa: E402
import evals  # noqa: E402
import lesson_check  # noqa: E402
import policy as pl  # noqa: E402
import rag  # noqa: E402
import retry  # noqa: E402
import sampling as sp  # noqa: E402
import tools as tl  # noqa: E402


def bedrock_make_figures():
    """This folder's make_figures.py, loaded by its path under a name of its own.

    code/cloud/app also has a file called make_figures.py. When both lessons' tests run in one
    pytest session, a plain `import make_figures` returns whichever of the two was imported first.
    """
    import importlib.util
    name = "bedrock_make_figures"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE / "make_figures.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]

EVIDENCE = ROOT / "runs" / "bedrock_from_zero_20261208"
MODEL = app.MODEL_ID
PROFILE_REGIONS = ["us-east-1", "us-east-2", "us-west-2"]


@pytest.fixture(autouse=True)
def no_network_and_no_home_aws():
    """Every test runs with sockets refused and ~/.aws watched; both must stay unused."""
    with SocketGuard() as sockets, HomeAwsGuard() as home:
        yield
    assert sockets.attempts == [], sockets.attempts
    assert home.touched == [], home.touched


def text_reply(text, tokens=(20, 10), stop="end_turn"):
    return {"output": {"message": {"role": "assistant", "content": [{"text": text}]}}, "stopReason": stop,
            "usage": {"inputTokens": tokens[0], "outputTokens": tokens[1], "totalTokens": sum(tokens)},
            "metrics": {"latencyMs": 400}}


# ---------------------------------------------------------------- the guards
def test_socket_guard_refuses_and_records():
    import socket
    with SocketGuard() as guard:
        with pytest.raises(NetworkAttempt):
            socket.create_connection(("192.0.2.1", 443), timeout=0.1)
        with pytest.raises(NetworkAttempt):
            socket.getaddrinfo("bedrock-runtime.us-east-1.amazonaws.com", 443)
    assert len(guard.attempts) == 2
    assert "bedrock-runtime" in guard.attempts[1]


def test_home_aws_guard_records_a_stat(tmp_path):
    fake = tmp_path / ".aws"
    fake.mkdir()
    with HomeAwsGuard(fake) as guard:
        (fake / "credentials").exists()
    assert guard.touched and guard.touched[0].endswith("credentials")


def test_offline_client_needs_the_dummy_environment(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "something-else")
    with pytest.raises(RuntimeError):
        offline_client("bedrock-runtime")


def test_an_unstubbed_call_is_refused_before_the_http_layer():
    """No stub, valid parameters: the client must refuse, and no socket call may happen."""
    client = offline_client("bedrock-runtime")
    with SocketGuard() as inner:
        with pytest.raises(NetworkAttempt, match="an offline client never sends"):
            client.converse(**cv.build_request(MODEL, [cv.user("hi")], max_tokens=10))
    assert inner.attempts == []


def test_every_request_sets_max_tokens():
    assert cv.build_request(MODEL, [cv.user("hi")])["inferenceConfig"]["maxTokens"] == 256
    bot = app.Assistant(offline_client("bedrock-runtime"), rag.Index.from_folder())
    assert bot.request([cv.user("hi")])["inferenceConfig"]["maxTokens"] == 300


def test_offline_client_endpoints_and_operations():
    runtime = offline_client("bedrock-runtime")
    control = offline_client("bedrock")
    assert runtime.meta.endpoint_url == "https://bedrock-runtime.us-east-1.amazonaws.com"
    assert "Converse" in runtime.meta.service_model.operation_names
    assert "Converse" not in control.meta.service_model.operation_names
    assert "ListFoundationModels" in control.meta.service_model.operation_names


# ------------------------------------------------------------------ converse
def test_build_request_shape_and_stubbed_call():
    client = offline_client("bedrock-runtime")
    request = cv.build_request(MODEL, [cv.user("What is a token?")], system="One sentence.",
                               max_tokens=120, temperature=0.2)
    assert request["inferenceConfig"] == {"maxTokens": 120, "temperature": 0.2}
    assert request["system"] == [{"text": "One sentence."}]
    with Stubber(client) as stub:
        stub.add_response("converse", text_reply("A token is a unit of text."), request)
        response = client.converse(**request)
        stub.assert_no_pending_responses()
    assert cv.text_of(response["output"]["message"]) == "A token is a unit of text."
    assert any("end_turn" in line for line in cv.describe_response(response))


def test_wrong_content_type_fails_before_any_network_use():
    client = offline_client("bedrock-runtime")
    with pytest.raises(ParamValidationError) as err:
        client.converse(modelId=MODEL, messages=[{"role": "user", "content": "hello"}])
    assert "messages[0].content" in str(err.value)


def test_check_messages_rules():
    cv.check_messages([cv.user("a"), cv.assistant("b"), cv.user("c")])
    with pytest.raises(cv.ConversationError):
        cv.check_messages([cv.assistant("b")])
    with pytest.raises(cv.ConversationError):
        cv.check_messages([cv.user("a"), cv.user("b")])


def test_stream_assembles_text_and_tool_use():
    client = offline_client("bedrock-runtime")
    request = cv.build_request(MODEL, [cv.user("hi")], max_tokens=50)
    events = cv.text_stream_events(["A token ", "is a piece ", "of text."], 21, 9)
    assert [next(iter(e)) for e in events] == ["messageStart", "contentBlockDelta", "contentBlockDelta",
                                               "contentBlockDelta", "contentBlockStop", "messageStop", "metadata"]
    seen = []
    got = cv.assemble_stream(cv.FakeStreamClient(client, [events]).converse_stream(**request)["stream"], seen.append)
    assert cv.text_of(got["output"]["message"]) == "A token is a piece of text." == "".join(seen)
    assert got["usage"]["totalTokens"] == 30
    tool = cv.assemble_stream(cv.tool_stream_events("tooluse_x", "delivery_cost",
                                                    ['{"order_to', 'tal": 25, "speed": "standard"}'], 300, 40))
    use = cv.tool_uses_of(tool["output"]["message"])[0]
    assert use["input"] == {"order_total": 25, "speed": "standard"} and tool["stopReason"] == "tool_use"


def test_stream_rejects_a_start_event_that_is_not_tool_use():
    """The guide says contentBlockStart is "Tool use only"; the reference also lists image
    and toolResult. Those features must be rejected until the assembler supports them."""
    client = offline_client("bedrock-runtime")
    events = cv.text_stream_events(["Hello"], 5, 1)
    events.insert(1, {"contentBlockStart": {"start": {"image": {"format": "png"}}, "contentBlockIndex": 1}})
    stream = cv.FakeStreamClient(client, [events]).converse_stream(**cv.build_request(MODEL, [cv.user("hi")]))
    with pytest.raises(cv.StreamError, match="unsupported content block start"):
        cv.assemble_stream(stream["stream"])


@pytest.mark.parametrize("delta", [{"reasoningContent": {"text": "reasoning"}},
                                  {"reasoningContent": {"signature": "must-preserve"}},
                                  {"futureContent": "unknown"}])
def test_stream_does_not_silently_drop_unsupported_content(delta):
    events = cv.text_stream_events(["Visible"], 5, 1)
    events.insert(1, {"contentBlockDelta": {"contentBlockIndex": 1, "delta": delta}})
    with pytest.raises(cv.StreamError, match="unsupported content block delta"):
        cv.assemble_stream(events)


def test_stream_does_not_silently_drop_guardrail_trace():
    events = cv.text_stream_events(["Blocked"], 5, 1, stop_reason="guardrail_intervened")
    events[-1]["metadata"]["trace"] = {"guardrail": {"inputAssessment": {}}}
    with pytest.raises(cv.StreamError, match="unsupported stream metadata"):
        cv.assemble_stream(events)


def test_stream_problems_are_raised():
    events = cv.text_stream_events(["a", "b"], 5, 2)
    with pytest.raises(cv.StreamError, match="messageStop"):
        cv.assemble_stream(events[:3])
    with pytest.raises(cv.StreamError, match="throttlingException"):
        cv.assemble_stream(events[:2] + [{"throttlingException": {"message": "slow down"}}])


def test_fake_stream_client_validates_events_against_the_service_model():
    client = offline_client("bedrock-runtime")
    bad = [{"messageStart": {"role": "assistant"}}, {"contentBlockDelta": {"delta": {"text": 5}, "contentBlockIndex": 0}}]
    with pytest.raises(Exception):
        cv.FakeStreamClient(client, [bad]).converse_stream(**cv.build_request(MODEL, [cv.user("hi")]))


def test_invoke_model_embedding_body_round_trip():
    client = offline_client("bedrock-runtime")
    body = json.dumps({"inputText": "return a book", "dimensions": 256, "normalize": True})
    params = {"modelId": "amazon.titan-embed-text-v2:0", "body": body,
              "contentType": "application/json", "accept": "application/json"}
    reply = {"embedding": [0.6, 0.8], "inputTextTokenCount": 3}
    with Stubber(client) as stub:
        stub.add_response("invoke_model", {"body": io.BytesIO(json.dumps(reply).encode()),
                                           "contentType": "application/json"}, params)
        assert cv.read_invoke_body(client.invoke_model(**params)) == reply


def test_guardrail_summary_reads_the_trace():
    blocked = text_reply("Sorry, I cannot help with that.", (0, 0), "guardrail_intervened")
    blocked["trace"] = {"guardrail": {"inputAssessment": {"gr1": {"topicPolicy": {"topics": [
        {"name": "Legal advice", "type": "DENY", "action": "BLOCKED"}]}}}}}
    summary = cv.guardrail_summary(blocked)
    assert summary == {"intervened": True, "where": ["input"],
                       "findings": [("topicPolicy", "Legal advice", "BLOCKED")]}
    assert cv.guardrail_summary(text_reply("fine"))["intervened"] is False


# ------------------------------------------------------------------ sampling
LOGITS = np.log([0.7, 0.2, 0.1])


def test_temperature_by_hand():
    assert np.allclose(sp.softmax(LOGITS, 1.0), [0.7, 0.2, 0.1])
    # T = 0.5 squares the probabilities: 0.49, 0.04, 0.01 -> divide by 0.54
    assert np.allclose(sp.softmax(LOGITS, 0.5), np.array([0.49, 0.04, 0.01]) / 0.54)
    assert sp.entropy_bits(sp.softmax(LOGITS, 0.5)) < sp.entropy_bits(sp.softmax(LOGITS, 1.0)) \
        < sp.entropy_bits(sp.softmax(LOGITS, 2.0))
    with pytest.raises(ValueError):
        sp.softmax(LOGITS, 0)


def test_top_p_matches_the_lab_model_away_from_ties():
    p = sp.softmax(LOGITS)
    for top_p, keep in ((0.6, [0]), (0.8, [0, 1]), (0.95, [0, 1, 2])):
        kept = [i for i, x in enumerate(sp.top_p_filter(p, top_p)) if x > 0]
        assert kept == keep == sp.lab_gpt_top_p_support(LOGITS, 1.0, top_p)
    assert math.isclose(sp.top_p_filter(p, 0.8).sum(), 1.0)


def test_sampling_counts_are_seeded():
    a = sp.sample_counts(LOGITS, 1.0, 1.0, 1000, 0)
    assert a.tolist() == sp.sample_counts(LOGITS, 1.0, 1.0, 1000, 0).tolist()
    assert a.sum() == 1000 and a[0] > a[1] > a[2]
    assert sp.sample_counts(LOGITS, 1.0, 0.6, 200, 3).tolist() == [200, 0, 0]


def test_context_budget_and_history_growth():
    b = sp.context_budget(200_000, 150_000, 64_000)
    assert b["room_for_output"] == 50_000 and not b["max_tokens_reachable"]
    rows = sp.history_growth(5, 400, 60, 150)
    assert [r["input_tokens"] for r in rows] == [460, 670, 880, 1090, 1300]
    assert rows[-1]["cumulative_input"] == 4400


# --------------------------------------------------------------------- tools
def test_schema_validation_messages():
    schema = app.DELIVERY_SCHEMA
    tl.validate(schema, {"order_total": 25, "speed": "standard"})
    for value, fragment in (({"order_total": 25, "speed": "next-day"}, "is not one of"),
                            ({"speed": "express"}, "missing required field 'order_total'"),
                            ({"order_total": "25", "speed": "express"}, "expected number, got str"),
                            ({"order_total": 25, "speed": "express", "gift": True}, "unexpected field 'gift'"),
                            ({"order_total": True, "speed": "express"}, "expected number")):
        with pytest.raises(tl.SchemaError, match=re.escape(fragment)):
            tl.validate(schema, value)
    with pytest.raises(tl.SchemaError):
        tl.validate({"type": "object", "patternProperties": {}}, {})       # unknown keyword is refused


def test_delivery_rules_match_the_handbook():
    assert app.delivery_cost({"order_total": 25, "speed": "standard"})["pounds"] == 3
    assert app.delivery_cost({"order_total": 45, "speed": "standard"})["pounds"] == 0
    assert app.delivery_cost({"order_total": 18, "speed": "standard", "member": True})["pounds"] == 0
    assert app.delivery_cost({"order_total": 18, "speed": "express", "member": True})["pounds"] == 7


def tool_reply(tool_id, name, tool_input, tokens=(400, 30)):
    return {"output": {"message": {"role": "assistant", "content": [
        {"toolUse": {"toolUseId": tool_id, "name": name, "input": tool_input}}]}}, "stopReason": "tool_use",
        "usage": {"inputTokens": tokens[0], "outputTokens": tokens[1], "totalTokens": sum(tokens)},
        "metrics": {"latencyMs": 400}}


def test_tool_loop_returns_errors_to_the_model_and_keeps_ids():
    registry = app.make_tools(rag.Index.from_folder())
    replies = iter([tool_reply("tooluse_1", "delivery_cost", {"order_total": 25, "speed": "next-day"}),
                    tool_reply("tooluse_2", "delivery_cost", {"order_total": 25, "speed": "express"}),
                    text_reply("Express delivery costs 7 pounds.")])
    result = tl.tool_loop(lambda messages: next(replies), [cv.user("next-day delivery?")], registry)
    assert result.text == "Express delivery costs 7 pounds." and result.model_calls == 3
    assert [c.status for c in result.calls] == ["error", "success"]
    first_result = result.messages[2]["content"][0]["toolResult"]
    assert first_result["toolUseId"] == "tooluse_1" and first_result["status"] == "error"
    assert [m["role"] for m in result.messages] == ["user", "assistant", "user", "assistant", "user", "assistant"]


def test_tool_loop_refuses_unknown_tools_and_stops_at_the_cap():
    registry = app.make_tools(rag.Index.from_folder())
    result = tl.tool_loop(lambda messages: tool_reply("tooluse_9", "delete_everything", {}),
                          [cv.user("hi")], registry, max_rounds=2)
    assert result.stop_reason == "tool_round_limit" and result.model_calls == 3 and len(result.calls) == 2
    assert all(c.status == "error" and "unknown tool" in str(c.output) for c in result.calls)


@pytest.mark.parametrize("exception", [RuntimeError, tl.SchemaError])
def test_tool_failure_does_not_return_private_exception_details(exception):
    def broken(args):
        raise exception("example private database /private/orders.sqlite")

    registry = {"broken": tl.Tool("broken", "fails", {"type": "object"}, broken)}
    blocks, calls = tl.run_tools(tool_reply("x", "broken", {})["output"]["message"], registry)
    assert blocks == [{"toolResult": {"toolUseId": "x", "status": "error",
                                     "content": [{"text": "Tool execution failed."}]}}]
    assert calls[0].output == "Tool execution failed."


def test_stubber_checks_the_second_request_carries_the_tool_result():
    """The request sent after a tool ran must contain the toolResult with the same ID."""
    client = offline_client("bedrock-runtime")
    index = rag.Index.from_folder()
    bot = app.Assistant(client, index)
    question = "What does express delivery cost on a 25 pound order?"
    first = tool_reply("tooluse_a", "delivery_cost", {"order_total": 25, "speed": "express"})
    messages = [cv.user(question)]
    after_tool = messages + [first["output"]["message"], {"role": "user", "content": [{"toolResult": {
        "toolUseId": "tooluse_a", "status": "success",
        "content": [{"json": {"pounds": 7, "rule": "express delivery costs 7 pounds"}}]}}]}]
    with Stubber(client) as stub:
        stub.add_response("converse", first, bot.request(messages))
        stub.add_response("converse", text_reply("It costs 7 pounds."), bot.request(after_tool))
        answer = bot.ask(question)
        stub.assert_no_pending_responses()
    assert answer.text == "It costs 7 pounds." and answer.ok


# --------------------------------------------------------------------- retry
def test_retry_schedule_by_hand():
    assert retry.caps(1.0, 20.0, 6) == [1.0, 2.0, 4.0, 8.0, 16.0, 20.0]
    assert retry.worst_total_wait(1.0, 20.0, 6) == 51.0
    assert retry.expected_total_wait(1.0, 20.0, 6) == 25.5
    assert math.isclose(retry.failure_probability(0.2, 3), 0.008)
    assert math.isclose(retry.expected_attempts(0.2, 3), 1.24)


def test_token_bucket_by_hand():
    bucket = retry.TokenBucket(5, 5)
    assert [bucket.take(0.0) for _ in range(7)] == [True] * 5 + [False] * 2
    assert bucket.level(0.4) == 2.0
    assert math.isclose(bucket.seconds_until(0.4, 3), 0.2)
    assert bucket.level(100.0) == 5                       # never above capacity


def test_retryable_set_matches_the_lesson_error_table():
    """Section 2.6: retry 429 throttling, 429 not-ready, 500 and 503 (408 'perhaps'); never 400/403/404."""
    assert {"ThrottlingException", "ModelNotReadyException", "InternalServerException",
            "ServiceUnavailableException"} <= retry.RETRYABLE
    assert not {"ValidationException", "AccessDeniedException", "ResourceNotFoundException"} & retry.RETRYABLE


def test_quota_tokens_match_the_documented_examples():
    assert retry.quota_tokens(1000, 32000, 100, 5) == {"reserved_at_start": 33000, "settled_at_end": 1500, "billed": 1100}
    assert retry.quota_tokens(3000, 32000, 1000, 5, 1000)["settled_at_end"] == 9000
    # quotas-token-burndown.html (read 2026-12-08): "Initial deduction when request is
    # made: 36,000 (= 3,000 + 1,000 + 32,000)" and "5,250 (= 3,000 + 1,000 + 1,250)":
    # cache WRITES are part of the reservation, cache reads (4,000 there) are not.
    assert retry.quota_tokens(3000, 32000, 1000, 5, cache_write_tokens=1000)["reserved_at_start"] == 36000
    assert retry.quota_tokens(3000, 1250, 1000, 5, cache_write_tokens=1000)["reserved_at_start"] == 5250
    assert retry.calls_per_minute(5_000_000, 6000, 64000) == 71
    assert retry.calls_per_minute(5_000_000, 6000, 300) == 793


def test_full_jitter_waits_stay_under_their_caps():
    rng = random.Random(1)
    for i, cap in enumerate(retry.caps(0.5, 8.0, 8)):
        for _ in range(200):
            assert 0 <= retry.wait_for("full_jitter", i, 0.5, 8.0, rng) <= cap
    assert retry.wait_for("exponential", 3, 0.5, 8.0, rng) == 4.0
    assert retry.wait_for("none", 3, 0.5, 8.0, rng) == 0.0


def test_call_with_retries_retries_throttling_but_not_access_denied():
    def error(code):
        return ClientError({"Error": {"Code": code, "Message": "x"}, "ResponseMetadata": {"HTTPStatusCode": 400}}, "Converse")
    outcomes = iter([error("ThrottlingException"), error("ThrottlingException"), {"ok": True}])

    def call():
        item = next(outcomes)
        if isinstance(item, Exception):
            raise item
        return item
    waits, log = [], []
    assert retry.call_with_retries(call, sleep=waits.append, rng=random.Random(0), log=log) == {"ok": True}
    assert len(waits) == 2 and len(log) == 2
    denied = iter([error("AccessDeniedException")])
    with pytest.raises(retry.GaveUp) as gave_up:
        retry.call_with_retries(lambda: (_ for _ in ()).throw(next(denied)), sleep=waits.append, rng=random.Random(0))
    assert gave_up.value.attempts == 1 and gave_up.value.code == "AccessDeniedException"
    assert len(waits) == 2                                 # no wait was added for AccessDenied
    with pytest.raises(retry.GaveUp, match="3 attempt"):
        retry.call_with_retries(lambda: (_ for _ in ()).throw(error("ThrottlingException")), max_attempts=3,
                                sleep=waits.append, rng=random.Random(0))


def test_retry_experiment_is_repeatable_and_jitter_helps():
    a = retry.experiment(40, 5, 5, 0.5, 8.0, 6, 10)
    b = retry.experiment(40, 5, 5, 0.5, 8.0, 6, 10)
    assert a == b
    by = {s["strategy"]: s for s in a}
    assert by["full_jitter"]["gave_up"]["mean"] < by["exponential"]["gave_up"]["mean"] < by["none"]["gave_up"]["mean"]


def test_retry_cli_refuses_to_write_under_runs(tmp_path, monkeypatch):
    # Isolate the repository boundary too, so tmp_path may itself live under
    # the real repository's runs/ during a constrained author job.
    root = tmp_path / "repo"
    monkeypatch.setattr(retry, "ROOT", root)
    with pytest.raises(SystemExit):
        retry.main(["--out", str(root / "runs" / "should_not_exist.json")])
    assert not (root / "runs" / "should_not_exist.json").exists()
    assert retry.main(["--out", str(root / "r.json"), "--seeds", "2"]) == 0
    assert json.loads((root / "r.json").read_text())["settings"]["seeds"] == 2


# ---------------------------------------------------------------------- cost
def test_cost_by_hand():
    prices = costs.load_prices()
    one = costs.call_cost(prices, 6000, 250)
    assert one["input"] == Decimal("0.0066") and one["output"] == Decimal("0.001375")
    assert one["total"] == Decimal("0.007975")
    month = costs.monthly(prices, 2000, 6000, 250)
    assert month["total"] == Decimal("478.5")
    assert costs.cache_break_even_calls(prices) == 2
    cached = costs.cached_prefix_cost(prices, 5000, 100, 1)
    assert cached["without_cache"] == Decimal("0.55") and cached["with_cache"] == Decimal("0.061325")


def test_price_file_is_dated_and_complete():
    raw = json.loads((HERE / "prices_example_2026-12-08.json").read_text())
    assert raw["looked_up_on"] == "2026-12-08" and raw["source"].startswith("https://pricing.us-east-1.amazonaws.com/")
    for key in raw["models"]:
        p = costs.load_prices(key=key)
        assert p.cache_read < p.input < p.cache_write < p.output


def test_an_undated_price_file_is_refused(tmp_path):
    raw = json.loads((HERE / "prices_example_2026-12-08.json").read_text())
    del raw["looked_up_on"]
    (tmp_path / "p.json").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="looked_up_on"):
        costs.load_prices(tmp_path / "p.json")


# ----------------------------------------------------------------------- rag
def test_chunks_overlap_and_cover_the_text():
    text = rag.load_corpus()["returns.txt"]
    chunks = rag.chunk_words(text, 24, 6)
    assert chunks[0].split()[-6:] == chunks[1].split()[:6]
    assert all(len(c.split()) <= 24 for c in chunks)
    assert chunks[-1].split()[-1] == text.split()[-1]
    # the numbers the lesson's 8.2 "Worked by hand" uses
    assert len(text.split()) == 72
    assert [len(c.split()) for c in chunks] == [24, 24, 24, 18]
    with pytest.raises(ValueError):
        rag.chunk_words(text, 6, 6)


def test_cosine_by_hand():
    vocab = rag.Vocabulary(["return a book within 30 days", "express delivery costs 7 pounds",
                            "return policy for a damaged book"])
    a, b, c = (rag.embed(t, vocab) for t in ("return a book", "return policy for a damaged book",
                                             "express delivery costs 7 pounds"))
    assert math.isclose(rag.cosine(a, b), 2 / (math.sqrt(2) * math.sqrt(4)))      # 0.7071
    assert rag.cosine(a, c) == 0.0
    assert rag.cosine(a, np.zeros_like(a)) == 0.0
    assert rag.top_k([0.1, 0.9, 0.4, 0.9], 2) == [1, 3]


def test_search_finds_the_returns_page_and_nothing_for_coffee():
    index = rag.Index.from_folder()
    hits = index.search("How many days do I have to return a book?", 3)
    assert hits[0].chunk.chunk_id == "returns.txt#0" and "30 days" in hits[0].chunk.text
    assert [h.score for h in hits] == sorted([h.score for h in hits], reverse=True)
    assert index.search("Do you sell coffee?", 3) == []


def test_retrieve_shapes_pass_the_service_model():
    """The request and response dictionaries are valid for bedrock-agent-runtime."""
    client = offline_client("bedrock-agent-runtime")
    index = rag.Index.from_folder()
    request = rag.retrieve_request("KB12345678", "return window", 3)
    response = rag.as_retrieve_response(index.search("return a book", 2))
    with Stubber(client) as stub:
        stub.add_response("retrieve", response, request)
        got = client.retrieve(**request)
    assert got["retrievalResults"][0]["location"]["s3Location"]["uri"].endswith("returns.txt")
    rg = rag.retrieve_and_generate_request(
        "KB12345678", pl.inference_profile_arn("us-east-1", pl.ACCOUNT, MODEL), "How many days?")
    with Stubber(client) as stub:
        stub.add_response("retrieve_and_generate", {"sessionId": "s-1", "output": {"text": "30 days."}}, rg)
        assert client.retrieve_and_generate(**rg)["output"]["text"] == "30 days."


# -------------------------------------------------------------------- policy
def test_least_privilege_policy_allows_exactly_what_the_call_needs():
    policy = pl.least_privilege_policy(MODEL, "us-east-1", PROFILE_REGIONS)
    for request, decision in pl.check_all(policy, pl.invoke_requests(MODEL, "us-east-1", PROFILE_REGIONS)):
        assert decision.allowed, (request, decision.trace)
    model = pl.foundation_model_arn("us-east-1", MODEL.split(".", 1)[1])
    profile = pl.inference_profile_arn("us-east-1", pl.ACCOUNT, MODEL)
    assert not pl.evaluate(policy, pl.Request("bedrock:InvokeModel", model)).allowed            # not via the profile
    assert not pl.evaluate(policy, pl.Request("bedrock:InvokeModelWithResponseStream", profile)).allowed
    assert not pl.evaluate(policy, pl.Request("bedrock:InvokeModel", pl.foundation_model_arn(
        "eu-west-1", MODEL.split(".", 1)[1]), {"bedrock:InferenceProfileArn": profile})).allowed
    assert not pl.evaluate(policy, pl.Request("bedrock:DeleteGuardrail", pl.guardrail_arn("us-east-1", pl.ACCOUNT, "g1"))).allowed
    assert pl.audit(policy) == []
    streaming = pl.least_privilege_policy(MODEL, "us-east-1", PROFILE_REGIONS, streaming=True)
    assert pl.evaluate(streaming, pl.Request("bedrock:InvokeModelWithResponseStream", profile)).allowed
    # bedrock:InferenceProfileArn has type ARN, so the builder uses an ARN operator (lesson 10.2)
    condition = policy["Statement"][1]["Condition"]
    assert condition == {"ArnEquals": {"bedrock:InferenceProfileArn": profile}}


def test_arn_equals_matches_component_by_component():
    """IAM: "Each of the six colon-delimited components of the ARN is checked separately"."""
    profile = pl.inference_profile_arn("us-east-1", pl.ACCOUNT, MODEL)       # resource part ends in ':0'
    assert pl.arn_match(profile, profile)
    assert pl.arn_match("arn:aws:bedrock:*:111122223333:inference-profile/us.*", profile)
    assert not pl.arn_match(profile, profile.replace("us-east-1", "us-east-2"))
    assert not pl.arn_match(profile, profile.replace("haiku", "Haiku"))                # case sensitive
    # a wildcard stays inside its component: '*' in the Region cannot also swallow the account
    spans = "arn:aws:bedrock:*:inference-profile/*:0"          # six components, account missing
    assert not pl.arn_match(spans, profile)
    assert pl.wildcard_match(spans, profile)                    # a whole-string match would let '*' span colons
    assert not pl.arn_match("arn:aws:bedrock:us-east-1:123456789012:*", "not-an-arn")
    assert pl._OPERATORS["ArnLike"] is pl._OPERATORS["ArnEquals"]                    # "behave identically"
    # lesson 10.3 "Common mistake": the same wildcard value under the two operators
    wide = "arn:aws:bedrock:*:111122223333:inference-profile/*"
    assert not pl.condition_holds({"StringEquals": {"bedrock:InferenceProfileArn": wide}},
                                  {"bedrock:InferenceProfileArn": profile})[0]           # literal text only
    assert pl.condition_holds({"ArnEquals": {"bedrock:InferenceProfileArn": wide}},
                              {"bedrock:InferenceProfileArn": profile})[0]               # a pattern: every profile
    ok, _ = pl.condition_holds({"ArnEquals": {"bedrock:InferenceProfileArn": profile}},
                               {"bedrock:InferenceProfileArn": profile})
    assert ok


def test_explicit_deny_wins_and_wildcards_are_flagged():
    profile = pl.inference_profile_arn("us-east-1", pl.ACCOUNT, MODEL)
    policy = pl.least_privilege_policy(MODEL, "us-east-1", PROFILE_REGIONS)
    policy["Statement"].append({"Sid": "NoGlobalRouting", "Effect": "Deny", "Action": "bedrock:InvokeModel*",
                                "Resource": "*", "Condition": {"StringEquals": {"aws:RequestedRegion": "unspecified"}}})
    denied = pl.evaluate(policy, pl.Request("bedrock:InvokeModel", profile, {"aws:RequestedRegion": "unspecified"}))
    assert not denied.allowed and denied.reason == "explicit deny" and denied.statement == "NoGlobalRouting"
    assert pl.evaluate(policy, pl.Request("bedrock:InvokeModel", profile, {"aws:RequestedRegion": "us-east-1"})).allowed
    wide = {"Version": "2012-10-17", "Statement": [{"Effect": "Allow", "Action": "bedrock:*", "Resource": "*"}]}
    assert len(pl.audit(wide)) == 2
    assert pl.action_matches("bedrock:invokemodel*", "bedrock:InvokeModelWithResponseStream")
    assert not pl.wildcard_match("arn:aws:bedrock:us-east-1::foundation-model/a", "arn:aws:bedrock:us-east-1::foundation-model/A")


# ------------------------------------------------- application and evidence
def run_demo():
    lines = []
    answers = app.run_script(app.load_script(), costs.load_prices(), out=lines.append)
    return answers, lines


def test_demo_session_behaviour():
    answers, lines = run_demo()
    assert [a.ok for a in answers] == [True, True, True, True, False]
    assert answers[0].sources[0] == "returns.txt#0"
    assert answers[1].failed_attempts and answers[1].failed_attempts[0][1] == "ThrottlingException"
    assert [c.status for c in answers[2].calls] == ["error", "success"]
    assert answers[4].stop_reason == "max_tokens"
    for line in lines:
        if line.strip().startswith("log:"):
            record = json.loads(line.split("log:", 1)[1])
            assert "user" not in record and "text" not in record          # no prompt text in the log


def test_log_uses_requested_model_and_never_untrusted_tool_names():
    client = offline_client("bedrock-runtime")
    bot = app.Assistant(client, rag.Index.from_folder(), model_id="different-model")
    secret = "CUSTOMER_PRIVATE_NOTE_123"
    with Stubber(client) as stub:
        stub.add_response("converse", tool_reply("x", secret, {}), bot.request([cv.user("question")]))
        stub.add_response("converse", text_reply("No such tool."))
        answer = bot.ask("question")
        stub.assert_no_pending_responses()
    record = json.loads(app.log_line(answer, costs.load_prices()))
    assert record["model_id"] == "different-model"
    assert record["tool_calls"] == ["unknown_tool:error"]
    assert secret not in json.dumps(record)
    answer.stop_reason = secret
    answer.calls[0].status = secret
    record = json.loads(app.log_line(answer, costs.load_prices()))
    assert record["stop_reason"] == "unknown_stop_reason"
    assert record["tool_calls"] == ["unknown_tool:unknown_status"]
    assert secret not in json.dumps(record)


def test_every_documented_stop_reason_has_a_named_branch():
    """The lesson's 2.5 table promises a named action for every stopReason value.

    The value list is read from the bedrock-runtime service model, so a value
    added by a future botocore shows up here instead of as "unexpected".
    """
    shape = offline_client("bedrock-runtime").meta.service_model.shape_for("StopReason")
    assert sorted(cv.STOP_REASONS) == sorted(shape.enum)
    for reason in cv.STOP_REASONS:
        ok, note = app.judge_stop(reason)
        assert ok == (reason == "end_turn"), reason
        assert "unexpected" not in note, (reason, note)
    assert app.judge_stop("not_a_documented_value")[1].startswith("unexpected")


def test_assistant_transcript_matches_the_evidence_file():
    saved = (EVIDENCE / "assistant_session.txt").read_text().splitlines()
    _, lines = run_demo()
    assert saved[0].startswith("Scripted run")
    assert saved[1:] == lines


def test_golden_set_passes_and_report_matches_the_evidence_file():
    results = evals.run_golden(evals.load_golden())
    assert all(r.passed for r in results), [(r.case_id, r.failures) for r in results if not r.passed]
    assert (EVIDENCE / "evals_report.txt").read_text() == evals.report(results) + "\n"


def test_a_wrong_answer_fails_its_golden_case():
    case = next(c for c in evals.load_golden() if c["id"] == "returns-window")
    broken = json.loads(json.dumps(case))
    broken["model_replies"][-1]["text"] = "You have 14 days."
    result = evals.run_case(broken, rag.Index.from_folder(), costs.load_prices())
    assert not result.passed and result.failures


def test_retry_and_cost_transcripts_match_the_evidence_files():
    saved = (EVIDENCE / "retry_experiment.txt").read_text().splitlines()
    table = retry.table(retry.experiment(40, 5, 5, 0.5, 8.0, 6, 10), 40).splitlines()
    assert saved[1:1 + len(table)] == table
    saved4 = (EVIDENCE / "retry_experiment_4_attempts.txt").read_text().splitlines()
    table4 = retry.table(retry.experiment(40, 5, 5, 0.5, 8.0, 4, 10), 40).splitlines()
    assert saved4[1:1 + len(table4)] == table4
    sheet = costs.worksheet(costs.load_prices(), 2000, 6000, 250, 5000, 150)
    assert (EVIDENCE / "cost_worksheet.txt").read_text() == sheet + "\n"


def test_figures_script_draws_every_figure(tmp_path):
    make_figures = bedrock_make_figures()
    assert make_figures.main(["--out", str(tmp_path)]) == 0
    made = sorted(p.name for p in tmp_path.glob("*.png"))
    assert made == sorted(f"{name}.png" for name in make_figures.NAMES) and len(made) >= 4
    for name in made:
        assert (tmp_path / name).stat().st_size > 10_000
        assert (ROOT / "tutorial" / "figures" / name).exists()


def test_modules_import_without_side_effects(tmp_path):
    """Importing every module in a fresh process prints nothing and creates no file."""
    names = "offline converse sampling tools retry cost rag policy assistant evals make_figures lesson_check"
    code = ("import sys, os; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1]); os.chdir(sys.argv[2])\n"
            f"for n in {names.split()!r}: __import__(n)\n"
            "print(sorted(os.listdir('.')))")
    p = subprocess.run([sys.executable, "-c", code, str(HERE), str(tmp_path)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip() == "[]"


# ------------------------------------------------------------- lesson checks
lesson = pytest.mark.skipif(not lesson_check.LESSON.exists(), reason="lesson file not present")


@lesson
def test_every_snippet_output_matches_the_lesson():
    problems = lesson_check.check_python()
    assert not problems, "\n\n".join(problems)


@lesson
def test_json_and_hcl_blocks_parse():
    assert lesson_check.check_json() == []
    assert lesson_check.check_hcl() == []
    assert len(lesson_check.fenced("hcl")) >= 1


@lesson
def test_snippets_use_the_offline_client_and_never_a_real_one():
    blocks = lesson_check.python_blocks()
    assert len(blocks) >= 40
    for code in blocks:
        if not lesson_check.runnable(code):
            continue
        assert "boto3.client(" not in code and "boto3.Session(" not in code, code[:200]
        if "offline_client(" in code or "import boto" in code or "from boto" in code:
            assert "install_dummy_aws_env()" in code, code[:200]
            first_use = min(code.index(s) for s in ("offline_client(", "import boto", "from boto") if s in code
                            and code.index(s) > code.index("install_dummy_aws_env"))
            assert code.index("install_dummy_aws_env()") < first_use, code[:200]


@lesson
def test_lesson_text_rules():
    text = lesson_check.LESSON.read_text()
    for stale in ("the owner", "this assignment", "executor", "the integrator", "another job", "when available"):
        assert stale not in text, stale
    for name in bedrock_make_figures().NAMES:
        assert f"(figures/{name}.png)" in text, name
    assert "## Sources" in text and "notebooks/nb00p_bedrock_from_zero.ipynb" in text
    assert "AdministratorAccess" not in text
    assert not re.search(r"AKIA[0-9A-Z]{16}", text)
