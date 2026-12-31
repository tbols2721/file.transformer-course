"""bedrock_app against botocore Stubber: plain turn, tool loop, retries, usage and cost.

Every response is stubbed and validated by botocore against the bedrock-runtime
service model; no request leaves this process.
"""
from __future__ import annotations

import random
import re
import sys
from decimal import Decimal
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "app")]

import ent_env  # noqa: E402

ent_env.install_dummy_aws_env()

import boto3  # noqa: E402
from botocore.stub import Stubber  # noqa: E402

import bedrock_app as ba  # noqa: E402
import stub_data as sd  # noqa: E402


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    ent_env.block_network(monkeypatch)


@pytest.fixture
def client():
    return boto3.client("bedrock-runtime", region_name="us-east-1")


def make_chat(client, **kw):
    delays = []
    chat = ba.BedrockChat(client, sd.STUB_MODEL_ID, system="Answer briefly.",
                          tools=[ba.LOOKUP_TERM], sleep=delays.append,
                          rng=random.Random(0), **kw)
    return chat, delays


def test_plain_turn_sends_documented_request(client):
    stub = Stubber(client)
    expected = {
        "modelId": sd.STUB_MODEL_ID,
        "messages": [{"role": "user", "content": [{"text": "Hello"}]}],
        "inferenceConfig": {"maxTokens": 256},
        "system": [{"text": "Answer briefly."}],
    }
    stub.add_response("converse", sd.text_response("Hello. Ask me about the platform.", 21, 9), expected)
    with stub:
        chat = ba.BedrockChat(client, sd.STUB_MODEL_ID, system="Answer briefly.", max_tokens=256)
        r = chat.ask([], "Hello")
    stub.assert_no_pending_responses()
    assert r.text == "Hello. Ask me about the platform."
    assert r.stop_reason == "end_turn"
    assert r.usage.as_dict() == {"input_tokens": 21, "output_tokens": 9, "cache_read_tokens": 0,
                                 "cache_write_tokens": 0, "calls": 1}
    assert [m["role"] for m in r.messages] == ["user", "assistant"]


def test_tool_use_loop(client):
    stub = Stubber(client)
    stub.add_response("converse", sd.tool_use_response("tooluse_A1", "lookup_term", {"term": "SCP"}, 310, 42))
    stub.add_response("converse", sd.text_response("An SCP caps what accounts may do; it grants nothing.", 402, 25))
    with stub:
        chat, _ = make_chat(client)
        r = chat.ask([], "What is an SCP?")
    assert r.tool_calls == [{"name": "lookup_term", "input": {"term": "SCP"}, "status": "success"}]
    assert [m["role"] for m in r.messages] == ["user", "assistant", "user", "assistant"]
    result_block = r.messages[2]["content"][0]["toolResult"]
    assert result_block["toolUseId"] == "tooluse_A1"
    assert result_block["content"][0]["json"]["term"] == "scp"
    assert (r.usage.input_tokens, r.usage.output_tokens, r.usage.calls) == (712, 67, 2)


def test_round_limit_allows_multiple_tool_blocks_and_counts_retries(client):
    """Rounds, tool executions, completed responses and HTTP attempts differ."""
    stub = Stubber(client)
    for round_number in range(5):
        for _ in range(3):
            stub.add_client_error("converse", service_error_code="ThrottlingException", http_status_code=429)
        response = sd.tool_use_response(f"first-{round_number}", "lookup_term", {"term": "ou"}, 10, 2)
        response["output"]["message"]["content"].append({
            "toolUse": {"toolUseId": f"second-{round_number}", "name": "lookup_term", "input": {"term": "scp"}}})
        stub.add_response("converse", response)
    with stub:
        chat, _ = make_chat(client)
        result = chat.ask([], "keep looking")
    stub.assert_no_pending_responses()
    assert result.stop_reason == "tool_round_limit"
    assert result.usage.calls == 5
    assert len(result.tool_calls) == 8
    assert result.attempts == 20
    assert result.attempts - result.usage.calls == len(result.retry_delays) == 15


def test_bad_tool_input_is_reported_not_run(client):
    stub = Stubber(client)
    stub.add_response("converse", sd.tool_use_response("tooluse_B", "lookup_term", {"term": "x" * 500}, 300, 40))
    stub.add_response("converse", sd.text_response("I could not look that up.", 350, 10))
    with stub:
        chat, _ = make_chat(client)
        r = chat.ask([], "Define a very long word")
    assert r.tool_calls[0]["status"] == "error"
    assert "too long" in r.messages[2]["content"][0]["toolResult"]["content"][0]["text"]


def test_throttling_is_retried_with_backoff(client):
    stub = Stubber(client)
    for _ in range(2):
        stub.add_client_error("converse", service_error_code="ThrottlingException",
                              service_message="Too many requests", http_status_code=429)
    stub.add_response("converse", sd.text_response("Done.", 30, 3))
    with stub:
        chat, delays = make_chat(client, base_delay=0.5, max_delay=8.0)
        r = chat.ask([], "Hi")
    assert r.attempts == 3 and r.text == "Done."
    assert len(delays) == 2 and delays == r.retry_delays
    assert 0 <= delays[0] <= 0.5 and 0 <= delays[1] <= 1.0


def test_retries_exhausted_raise(client):
    stub = Stubber(client)
    for _ in range(3):
        stub.add_client_error("converse", service_error_code="ThrottlingException", http_status_code=429)
    with stub:
        chat, delays = make_chat(client, max_attempts=3)
        with pytest.raises(ba.BedrockError) as info:
            chat.ask([], "Hi")
    assert info.value.code == "ThrottlingException" and info.value.attempts == 3
    assert len(delays) == 2


def test_validation_error_not_retried(client):
    stub = Stubber(client)
    stub.add_client_error("converse", service_error_code="ValidationException",
                          service_message="The provided model identifier is invalid.", http_status_code=400)
    with stub:
        chat, delays = make_chat(client)
        with pytest.raises(ba.BedrockError) as info:
            chat.ask([], "Hi")
    assert info.value.attempts == 1 and delays == []


def test_tool_round_limit(client):
    stub = Stubber(client)
    for i in range(3):
        stub.add_response("converse", sd.tool_use_response(f"t{i}", "lookup_term", {"term": "ou"}, 100, 10))
    with stub:
        chat, _ = make_chat(client, max_tool_rounds=2)
        r = chat.ask([], "loop")
    assert r.stop_reason == "tool_round_limit" and r.usage.calls == 3


class CountingToolClient:
    """A fake client (no AWS, no botocore) whose model asks for a tool on every call."""

    def __init__(self):
        self.model_calls = 0
        self.requests = []

    def converse(self, **kwargs):
        self.model_calls += 1
        self.requests.append(kwargs)
        return sd.tool_use_response(f"t{self.model_calls}", "lookup_term", {"term": "ou"}, 100, 10)


@pytest.mark.parametrize("limit", [0, 1, 4])
def test_round_limit_counts_model_calls_and_tool_runs(limit):
    """max_tool_rounds = N: at most N tool rounds and N + 1 model calls. The tool that the
    last call asks for is not run, because its result could never be sent back."""
    tool_runs = []
    tool = ba.Tool(ba.LOOKUP_TERM.name, ba.LOOKUP_TERM.description, ba.LOOKUP_TERM.input_schema,
                   lambda args: tool_runs.append(args) or {"term": args["term"], "definition": "x"})
    fake = CountingToolClient()
    chat = ba.BedrockChat(fake, sd.STUB_MODEL_ID, tools=[tool], max_tool_rounds=limit, sleep=lambda s: None)
    r = chat.ask([], "loop")
    assert r.stop_reason == "tool_round_limit"
    assert fake.model_calls == limit + 1 == r.usage.calls == r.attempts
    assert len(tool_runs) == limit == len(r.tool_calls)
    assert r.usage.input_tokens == 100 * (limit + 1)
    # Every tool result that exists was sent back to the model in a later call.
    results = [m for m in r.messages if "toolResult" in m["content"][0]]
    assert len(results) == limit
    for m in results:
        assert any(m in request["messages"] for request in fake.requests)
    # The turn ends on the model's unanswered request; stored history drops it.
    assert r.messages[-1]["role"] == "assistant" and "toolUse" in r.messages[-1]["content"][0]
    assert ba.compact_history(r.messages) == [r.messages[0]]


def test_default_round_limit_is_four_rounds_five_calls():
    fake = CountingToolClient()
    chat = ba.BedrockChat(fake, sd.STUB_MODEL_ID, tools=[ba.LOOKUP_TERM], sleep=lambda s: None)
    r = chat.ask([], "loop")
    assert chat.max_tool_rounds == 4
    assert (fake.model_calls, len(r.tool_calls)) == (5, 4)


def test_a_turn_that_ends_within_the_limit_runs_every_tool(client):
    """Two tool rounds, then an answer, with max_tool_rounds=2: nothing is cut off."""
    stub = Stubber(client)
    for i in range(2):
        stub.add_response("converse", sd.tool_use_response(f"t{i}", "lookup_term", {"term": "ou"}, 100, 10))
    stub.add_response("converse", sd.text_response("An OU is a folder of accounts.", 150, 9))
    with stub:
        chat, _ = make_chat(client, max_tool_rounds=2)
        r = chat.ask([], "What is an OU?")
    stub.assert_no_pending_responses()
    assert r.stop_reason == "end_turn" and r.usage.calls == 3 and len(r.tool_calls) == 2
    assert [m["role"] for m in r.messages] == ["user", "assistant", "user", "assistant", "user", "assistant"]


@pytest.mark.parametrize("error_name", ["ReadTimeoutError", "ConnectTimeoutError"])
def test_client_timeout_becomes_bedrock_error_without_retry(error_name):
    import botocore.exceptions as be

    class TimingOutClient:
        calls = 0

        def converse(self, **kwargs):
            self.calls += 1
            raise getattr(be, error_name)(endpoint_url="https://bedrock-runtime.us-east-1.amazonaws.com/")

    fake, delays = TimingOutClient(), []
    chat = ba.BedrockChat(fake, sd.STUB_MODEL_ID, sleep=delays.append)
    with pytest.raises(ba.BedrockError) as info:
        chat.ask([], "Hi")
    assert info.value.code == error_name and info.value.attempts == 1
    assert fake.calls == 1 and delays == []


def test_usage_and_cost_arithmetic():
    u = ba.Usage()
    u.add({"inputTokens": 310, "outputTokens": 42, "totalTokens": 352})
    u.add({"inputTokens": 402, "outputTokens": 25, "totalTokens": 427,
           "cacheReadInputTokens": 1000, "cacheWriteInputTokens": 0})
    # Round illustrative prices, NOT real ones: 1.00 and 5.00 USD per million.
    p = ba.Prices(Decimal("1.00"), Decimal("5.00"), cache_read_per_million=Decimal("0.10"))
    # 712*1 + 67*5 + 1000*0.10 = 712 + 335 + 100 = 1147 per million -> 0.001147
    assert ba.cost_usd(u, p) == Decimal("0.001147")


def test_guardrail_config_passed(client):
    stub = Stubber(client)
    stub.add_response("converse", sd.text_response("Sorry, I cannot help with that.", 50, 8,
                                                   stop_reason="guardrail_intervened"))
    with stub:
        chat = ba.BedrockChat(client, sd.STUB_MODEL_ID,
                              guardrail={"guardrailIdentifier": "gr-example", "guardrailVersion": "1",
                                         "trace": "disabled"})
        assert chat.request([])["guardrailConfig"]["guardrailVersion"] == "1"
        r = chat.ask([], "something disallowed")
    assert r.stop_reason == "guardrail_intervened"


def test_compact_history_keeps_text_turns():
    msgs = [{"role": "user", "content": [{"text": "q1"}]},
            {"role": "assistant", "content": [{"toolUse": {"toolUseId": "a", "name": "n", "input": {}}}]},
            {"role": "user", "content": [{"toolResult": {"toolUseId": "a", "content": [{"text": "r"}]}}]},
            {"role": "assistant", "content": [{"text": "a1"}]}]
    assert ba.compact_history(msgs) == [msgs[0], msgs[3]]
    long = [{"role": r, "content": [{"text": str(i)}]} for i in range(20) for r in ("user", "assistant")]
    kept = ba.compact_history(long, max_turns=2)
    assert len(kept) == 4 and kept[0]["role"] == "user"


def test_collect_stream():
    out = ba.collect_stream(sd.stream_events(["An SCP ", "grants ", "nothing."], 25, 6))
    assert out == {"text": "An SCP grants nothing.", "stop_reason": "end_turn",
                   "usage": {"inputTokens": 25, "outputTokens": 6, "totalTokens": 31}, "latency_ms": 530}


def test_real_client_factory_disables_sdk_retries():
    c = ba.make_client("us-east-1")
    assert c.meta.config.retries["total_max_attempts"] == 1
    # Both timeouts together stay below the smallest limit above them, so they can fire.
    assert c.meta.config.read_timeout == ba.READ_TIMEOUT_S == 20
    assert c.meta.config.connect_timeout == ba.CONNECT_TIMEOUT_S == 3
    variables = (HERE / "terraform/modules/qa_service/variables.tf").read_text()
    lambda_default = int(re.search(r'variable "timeout_seconds" \{.*?default\s*=\s*(\d+)', variables, re.S).group(1))
    assert ba.CONNECT_TIMEOUT_S + ba.READ_TIMEOUT_S < lambda_default < 30
    assert c.meta.service_model.service_name == "bedrock-runtime"
