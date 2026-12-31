"""The Lambda handler end to end: HTTP API event -> moto DynamoDB + stubbed Bedrock -> response."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "app")]

import ent_env  # noqa: E402

ent_env.install_dummy_aws_env()

import boto3  # noqa: E402
from botocore.stub import Stubber  # noqa: E402
from moto import mock_aws  # noqa: E402

import qa_handler  # noqa: E402
import stub_data as sd  # noqa: E402


def http_event(body, method="POST", subject="user-A", issuer="https://issuer.example"):
    """An API Gateway HTTP API payload format 2.0 event, reduced to the fields we read."""
    return {"version": "2.0", "routeKey": "POST /ask", "rawPath": "/ask",
            "requestContext": {"http": {"method": method, "path": "/ask"},
                "authorizer": {"jwt": {"claims": {"iss": issuer, "sub": subject}}}},
            "body": body if isinstance(body, str) else json.dumps(body), "isBase64Encoded": False}


@pytest.fixture
def env(monkeypatch):
    ent_env.block_network(monkeypatch)
    monkeypatch.setenv("TABLE_NAME", "qa-dev-conversations")
    monkeypatch.setenv("MODEL_ID", sd.STUB_MODEL_ID)
    monkeypatch.setenv("MAX_TOKENS", "400")
    with mock_aws():
        ddb = boto3.resource("dynamodb", region_name="us-east-1")
        table = ddb.create_table(TableName="qa-dev-conversations",
                                 KeySchema=[{"AttributeName": "session_id", "KeyType": "HASH"}],
                                 AttributeDefinitions=[{"AttributeName": "session_id", "AttributeType": "S"}],
                                 BillingMode="PAY_PER_REQUEST")
        bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
        stub = Stubber(bedrock)
        stub.activate()
        qa_handler.set_clients(bedrock=bedrock, table=table)
        yield table, stub
        stub.deactivate()
        qa_handler.set_clients()


def test_two_turns_persist_history(env, capsys):
    table, stub = env
    stub.add_response("converse", sd.tool_use_response("tu1", "lookup_term", {"term": "ou"}, 300, 40))
    stub.add_response("converse", sd.text_response("An OU is a folder of accounts.", 390, 12))
    first = qa_handler.handler(http_event({"session_id": "sess-0001", "question": "What is an OU?"}), None,
                               clock=lambda: 1_800_000_000.0)
    assert first["statusCode"] == 200
    body = json.loads(first["body"])
    assert body["answer"] == "An OU is a folder of accounts."
    assert body["usage"]["calls"] == 2 and body["usage"]["input_tokens"] == 690

    item = table.get_item(Key={"session_id": qa_handler.conversation_key(
        qa_handler.caller_identity(http_event({})), "sess-0001")})["Item"]
    stored = json.loads(item["messages"])
    assert [m["role"] for m in stored] == ["user", "assistant"]      # tool exchange compacted away
    assert int(item["expires_at"]) == 1_800_000_000 + 7 * 86400

    # second turn: the stored history is sent back to the model
    stub.add_response("converse", sd.text_response("Yes: SCPs attach to OUs.", 120, 9), {
        "modelId": sd.STUB_MODEL_ID,
        "messages": stored + [{"role": "user", "content": [{"text": "Can an SCP attach to one?"}]}],
        "inferenceConfig": {"maxTokens": 400},
        "system": [{"text": qa_handler.SYSTEM_PROMPT}],
        "toolConfig": {"tools": [qa_handler.LOOKUP_TERM.spec()]},
    })
    second = qa_handler.handler(http_event({"session_id": "sess-0001", "question": "Can an SCP attach to one?"}),
                                None, clock=lambda: 1_800_000_100.0)
    assert json.loads(second["body"])["answer"] == "Yes: SCPs attach to OUs."
    stub.assert_no_pending_responses()
    log_lines = [json.loads(l) for l in capsys.readouterr().out.splitlines()]
    assert [l["event"] for l in log_lines] == ["bedrock_turn", "bedrock_turn"]
    assert log_lines[0]["input_tokens"] == 690


@pytest.mark.parametrize("event,fragment", [
    (http_event("not json"), "body must be JSON"),
    (http_event({"session_id": "x", "question": "hi"}), "session_id"),
    (http_event({"session_id": "sess-0001", "question": "   "}), "question must be"),
    (http_event({"session_id": "sess-0001", "question": "q" * 2001}), "longer than"),
    (http_event({"session_id": "sess-0001", "question": "hi"}, method="GET"), "use POST"),
    (http_event("[1, 2]"), "JSON object"),
])
def test_bad_requests_get_400_without_model_call(env, event, fragment):
    _, stub = env
    r = qa_handler.handler(event, None)
    assert r["statusCode"] == 400 and fragment in json.loads(r["body"])["error"]
    stub.assert_no_pending_responses()


def test_throttled_after_retries_returns_429(env, monkeypatch):
    table, stub = env
    monkeypatch.setattr("bedrock_app.time.sleep", lambda s: None)
    for _ in range(4):
        stub.add_client_error("converse", service_error_code="ThrottlingException", http_status_code=429)
    r = qa_handler.handler(http_event({"session_id": "sess-0002", "question": "hi"}), None)
    assert r["statusCode"] == 429
    assert "Item" not in table.get_item(Key={"session_id": qa_handler.conversation_key(
        qa_handler.caller_identity(http_event({})), "sess-0002")})


def test_access_denied_returns_502(env):
    _, stub = env
    stub.add_client_error("converse", service_error_code="AccessDeniedException", http_status_code=403)
    r = qa_handler.handler(http_event({"session_id": "sess-0003", "question": "hi"}), None)
    assert r["statusCode"] == 502


def test_guardrail_env_is_wired(env, monkeypatch):
    monkeypatch.setenv("GUARDRAIL_ID", "gr-example")
    monkeypatch.setenv("GUARDRAIL_VERSION", "3")
    chat = qa_handler.build_chat()
    assert chat.request([])["guardrailConfig"] == {"guardrailIdentifier": "gr-example",
                                                   "guardrailVersion": "3", "trace": "disabled"}


def test_import_has_no_side_effects():
    import importlib
    mod = importlib.reload(qa_handler)
    assert mod._clients == {}


@pytest.mark.parametrize("other", [
    {"jwt": {"claims": {"iss": "https://issuer.example", "sub": "user-B"}}},
    {"jwt": {"claims": {"iss": "https://other.example", "sub": "user-A"}}},
    {"iam": {"userArn": "arn:aws:iam::123456789012:user/user-A"}},
])
def test_same_public_session_is_isolated_by_verified_caller(env, other):
    table, stub = env
    original_key = qa_handler.conversation_key(qa_handler.caller_identity(http_event({})), "sess-0001")
    original = {"session_id": original_key, "messages": json.dumps([
        {"role": "user", "content": [{"text": "PRIVATE_A"}]}]), "expires_at": 2000}
    table.put_item(Item=original)
    event = http_event({"session_id": "sess-0001", "question": "hello", "owner": "user-A"})
    event["requestContext"]["authorizer"] = other
    stub.add_response("converse", sd.text_response("new conversation", 10, 2), {
        "modelId": sd.STUB_MODEL_ID,
        "messages": [{"role": "user", "content": [{"text": "hello"}]}],
        "inferenceConfig": {"maxTokens": 400},
        "system": [{"text": qa_handler.SYSTEM_PROMPT}],
        "toolConfig": {"tools": [qa_handler.LOOKUP_TERM.spec()]},
    })
    assert qa_handler.handler(event, None, clock=lambda: 1000)["statusCode"] == 200
    assert table.get_item(Key={"session_id": original_key})["Item"] == original
    new_key = qa_handler.conversation_key(qa_handler.caller_identity(event), "sess-0001")
    assert new_key != original_key
    assert "PRIVATE_A" not in table.get_item(Key={"session_id": new_key})["Item"]["messages"]
    stub.assert_no_pending_responses()


@pytest.mark.parametrize("authorizer", [{}, {"jwt": {"claims": {"sub": "user-A"}}},
                                       {"jwt": {"claims": {"iss": "issuer", "sub": ""}}},
                                       {"iam": {}}, {"jwt": {"claims": {"iss": "issuer", "sub": ["x"]}}}])
def test_unverified_identity_fails_before_clients(env, monkeypatch, authorizer):
    def forbidden():
        pytest.fail("missing identity must not reach a client")
    monkeypatch.setattr(qa_handler, "_table", forbidden)
    monkeypatch.setattr(qa_handler, "_bedrock", forbidden)
    event = http_event({"session_id": "sess-0001", "question": "hello", "sub": "user-A"})
    event["requestContext"]["authorizer"] = authorizer
    event["headers"] = {"x-user-id": "user-A"}
    assert qa_handler.handler(event, None)["statusCode"] == 401


@pytest.mark.parametrize("expires", [1, 1000])
def test_expired_history_is_not_sent_or_revived(env, expires):
    table, stub = env
    event = http_event({"session_id": "sess-0001", "question": "new question"})
    key = qa_handler.conversation_key(qa_handler.caller_identity(event), "sess-0001")
    table.put_item(Item={"session_id": key, "messages": json.dumps([
        {"role": "user", "content": [{"text": "EXPIRED_PRIVATE"}]}]), "expires_at": expires})
    stub.add_response("converse", sd.text_response("fresh answer", 10, 2), {
        "modelId": sd.STUB_MODEL_ID,
        "messages": [{"role": "user", "content": [{"text": "new question"}]}],
        "inferenceConfig": {"maxTokens": 400},
        "system": [{"text": qa_handler.SYSTEM_PROMPT}],
        "toolConfig": {"tools": [qa_handler.LOOKUP_TERM.spec()]},
    })
    assert qa_handler.handler(event, None, clock=lambda: 1000)["statusCode"] == 200
    saved = table.get_item(Key={"session_id": key})["Item"]
    assert "EXPIRED_PRIVATE" not in saved["messages"]
    assert saved["expires_at"] == 1000 + 7 * 86400
    stub.assert_no_pending_responses()


def test_legacy_unowned_history_is_never_read(env):
    table, stub = env
    table.put_item(Item={"session_id": "sess-0001", "messages": "PRIVATE_LEGACY", "expires_at": 2000})
    key = qa_handler.conversation_key(qa_handler.caller_identity(http_event({})), "sess-0001")
    assert qa_handler.load_history(key, 1000) == []
    assert table.get_item(Key={"session_id": "sess-0001"})["Item"]["messages"] == "PRIVATE_LEGACY"


def test_iam_ownership_uses_full_arn_not_session_label():
    event = http_event({})
    identities = []
    for role in ("ReaderA", "ReaderB"):
        event["requestContext"]["authorizer"] = {
            "iam": {"userArn": f"arn:aws:sts::123456789012:assumed-role/{role}/same-label"}}
        identities.append(qa_handler.caller_identity(event))
    assert identities[0] != identities[1]
