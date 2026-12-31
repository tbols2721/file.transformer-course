"""converse.py -- the Converse request and response, taken apart field by field.

* ``user()``, ``assistant()``, ``build_request()``: build the request dictionary.
* ``check_messages()``: the conversation rules this lesson enforces before a call.
* ``describe_request()``, ``describe_response()``: one printed line per field.
* ``text_of()``, ``tool_uses_of()``: read content blocks out of a message.
* ``FakeStreamClient`` and ``assemble_stream()``: ConverseStream, event by event.
  botocore's Stubber cannot answer a streaming operation, so the fake client
  checks the request and every scripted event against the bedrock-runtime
  service model itself (the same check the Stubber makes).
* ``guardrail_summary()``: the response fields that say a guardrail acted.
* ``anthropic_invoke_body()``, ``read_invoke_body()``: the InvokeModel form.

Every response in this lesson is scripted. Nothing here contacts AWS.
Importing this module has no side effects.
"""
from __future__ import annotations

import json
from typing import Any, Iterable

ROLES = ("user", "assistant")

# What each stopReason means for YOUR code. The value list is the service model's.
STOP_REASONS = {
    "end_turn": "the model finished its answer; show it",
    "tool_use": "the model asks you to run a tool; run it and call again",
    "max_tokens": "the answer hit maxTokens and is cut off; do not treat it as complete",
    "stop_sequence": "the model produced one of your stopSequences; the text ends before it",
    "guardrail_intervened": "a guardrail blocked or changed content; the text is the guardrail's message",
    "content_filtered": "the provider's own filter removed the content",
    "malformed_model_output": "the model produced output Bedrock could not parse; retry or report",
    "malformed_tool_use": "the model produced a tool request Bedrock could not parse; retry or report",
    "model_context_window_exceeded": "input plus output did not fit the model's context window",
}


# ------------------------------------------------------------------ building
def user(text: str) -> dict:
    """A user message with one text block."""
    return {"role": "user", "content": [{"text": text}]}


def assistant(text: str) -> dict:
    """An assistant message with one text block."""
    return {"role": "assistant", "content": [{"text": text}]}


def build_request(model_id: str, messages: list[dict], *, system: str | None = None,
                  max_tokens: int = 256, temperature: float | None = None,
                  top_p: float | None = None, stop_sequences: list[str] | None = None,
                  tools: list[dict] | None = None, guardrail: dict | None = None,
                  cache_system: bool = False) -> dict:
    """The keyword arguments for ``client.converse(**request)``.

    ``max_tokens`` is always sent: an unset value means the model's maximum, and
    Bedrock reserves input + cache writes + maxTokens against the quota when the
    call starts (see ``retry.quota_tokens``).
    """
    inference: dict[str, Any] = {"maxTokens": max_tokens}
    if temperature is not None:
        inference["temperature"] = temperature
    if top_p is not None:
        inference["topP"] = top_p
    if stop_sequences:
        inference["stopSequences"] = list(stop_sequences)
    request: dict[str, Any] = {"modelId": model_id, "messages": messages, "inferenceConfig": inference}
    if system:
        request["system"] = [{"text": system}]
        if cache_system:
            request["system"].append({"cachePoint": {"type": "default"}})
    if tools:
        request["toolConfig"] = {"tools": tools}
    if guardrail:
        request["guardrailConfig"] = dict(guardrail)
    return request


class ConversationError(ValueError):
    """The messages list breaks a rule; fix it before calling the API."""


def check_messages(messages: list[dict]) -> None:
    """Raise ConversationError unless the list is a well-formed conversation.

    Rules checked here (a local teaching check, stricter than some models need):
    1. the list is not empty and starts with a user message;
    2. roles alternate user, assistant, user, ...;
    3. the last message is from the user (the model answers next);
    4. every message has at least one content block;
    5. every toolResult answers a toolUse in the assistant message just before it,
       and every toolUse is answered.
    """
    if not messages:
        raise ConversationError("messages is empty: there is nothing to answer")
    for i, message in enumerate(messages):
        role = message.get("role")
        if role not in ROLES:
            raise ConversationError(f"message {i}: role must be 'user' or 'assistant', got {role!r}")
        expected = ROLES[i % 2]
        if role != expected:
            raise ConversationError(f"message {i}: expected role {expected!r} here, got {role!r} "
                                    "(roles alternate, starting with user)")
        if not message.get("content"):
            raise ConversationError(f"message {i}: content is empty")
        results = [b["toolResult"]["toolUseId"] for b in message["content"] if "toolResult" in b]
        asked = ([b["toolUse"]["toolUseId"] for b in messages[i - 1]["content"] if "toolUse" in b]
                 if i > 0 else [])
        if role == "user" and sorted(results) != sorted(asked):
            raise ConversationError(f"message {i}: tool results {results} do not match the tool "
                                    f"requests {asked} in the assistant message before it")
        if role == "assistant" and results:
            raise ConversationError(f"message {i}: a toolResult belongs in a user message")
    if messages[-1]["role"] != "user":
        raise ConversationError("the last message must be from the user")


# ------------------------------------------------------------------- reading
def block_kind(block: dict) -> str:
    """The one key a content block has: 'text', 'toolUse', 'toolResult', ..."""
    return next(iter(block))


def text_of(message: dict) -> str:
    """Join the text blocks of a message; other block kinds contribute nothing."""
    return "".join(block.get("text", "") for block in message["content"])


def tool_uses_of(message: dict) -> list[dict]:
    """Every toolUse block in a message, in order."""
    return [block["toolUse"] for block in message["content"] if "toolUse" in block]


def describe_request(request: dict) -> list[str]:
    """One line per field of a Converse request, in reading order."""
    lines = [f"modelId            {request['modelId']}"]
    for block in request.get("system", []):
        kind = block_kind(block)
        detail = repr(block["text"]) if kind == "text" else json.dumps(block[kind])
        lines.append(f"system[{kind}]".ljust(19) + detail)
    for i, message in enumerate(request["messages"]):
        kinds = ", ".join(block_kind(b) for b in message["content"])
        lines.append(f"messages[{i}]".ljust(19) + f"role={message['role']:<9} blocks: {kinds}")
    for key, value in request.get("inferenceConfig", {}).items():
        lines.append(f"inferenceConfig.{key}".ljust(30) + repr(value))
    for tool in request.get("toolConfig", {}).get("tools", []):
        if "toolSpec" in tool:
            lines.append("toolConfig.tools".ljust(19) + tool["toolSpec"]["name"])
    if "guardrailConfig" in request:
        g = request["guardrailConfig"]
        lines.append("guardrailConfig".ljust(19) + f"{g['guardrailIdentifier']} version {g['guardrailVersion']}")
    return lines


def describe_response(response: dict) -> list[str]:
    """One line per field of a Converse response."""
    message = response["output"]["message"]
    usage = response["usage"]
    lines = [f"output.message.role     {message['role']}"]
    for i, block in enumerate(message["content"]):
        kind = block_kind(block)
        detail = repr(block["text"]) if kind == "text" else json.dumps(block[kind], sort_keys=True)
        lines.append(f"output.message.content[{i}] {kind}: {detail}")
    reason = response["stopReason"]
    lines.append(f"stopReason              {reason}  ({STOP_REASONS.get(reason, 'unknown value: treat as an error')})")
    lines.append(f"usage.inputTokens       {usage['inputTokens']}")
    lines.append(f"usage.outputTokens      {usage['outputTokens']}")
    lines.append(f"usage.totalTokens       {usage['totalTokens']}")
    for key in ("cacheReadInputTokens", "cacheWriteInputTokens"):
        if key in usage:
            lines.append(f"usage.{key}".ljust(24) + str(usage[key]))
    if "metrics" in response:
        lines.append(f"metrics.latencyMs       {response['metrics']['latencyMs']}")
    return lines


# ----------------------------------------------------------------- streaming
def text_stream_events(parts: list[str], input_tokens: int, output_tokens: int,
                       stop_reason: str = "end_turn", latency_ms: int = 530) -> list[dict]:
    """The events of a streamed text answer, in the order the user guide lists them."""
    events: list[dict] = [{"messageStart": {"role": "assistant"}}]
    events += [{"contentBlockDelta": {"delta": {"text": part}, "contentBlockIndex": 0}} for part in parts]
    events += [{"contentBlockStop": {"contentBlockIndex": 0}},
               {"messageStop": {"stopReason": stop_reason}},
               {"metadata": {"usage": {"inputTokens": input_tokens, "outputTokens": output_tokens,
                                       "totalTokens": input_tokens + output_tokens},
                             "metrics": {"latencyMs": latency_ms}}}]
    return events


def tool_stream_events(tool_use_id: str, name: str, json_parts: list[str], input_tokens: int,
                       output_tokens: int, preface: list[str] | None = None) -> list[dict]:
    """A streamed reply that speaks (optional) and then asks for one tool.

    The tool's input arrives as pieces of a JSON string; only the joined string parses.
    """
    events: list[dict] = [{"messageStart": {"role": "assistant"}}]
    index = 0
    if preface:
        events += [{"contentBlockDelta": {"delta": {"text": p}, "contentBlockIndex": 0}} for p in preface]
        events.append({"contentBlockStop": {"contentBlockIndex": 0}})
        index = 1
    events.append({"contentBlockStart": {"start": {"toolUse": {"toolUseId": tool_use_id, "name": name}},
                                         "contentBlockIndex": index}})
    events += [{"contentBlockDelta": {"delta": {"toolUse": {"input": part}}, "contentBlockIndex": index}}
               for part in json_parts]
    events += [{"contentBlockStop": {"contentBlockIndex": index}},
               {"messageStop": {"stopReason": "tool_use"}},
               {"metadata": {"usage": {"inputTokens": input_tokens, "outputTokens": output_tokens,
                                       "totalTokens": input_tokens + output_tokens},
                             "metrics": {"latencyMs": 610}}}]
    return events


class StreamError(RuntimeError):
    """The stream failed, ended early, or used a feature this assembler cannot preserve."""


def assemble_stream(events: Iterable[dict], on_text=None) -> dict:
    """Rebuild the lesson's text/tool-use subset of ConverseStream events.

    ``on_text(piece)`` is called for every text delta as it arrives (a user
    interface would print it). The return value has the same keys as a Converse
    response. Unsupported content or metadata is rejected, not silently lost.
    Reasoning signatures and guardrail traces require a fuller implementation.
    """
    blocks: dict[int, dict] = {}
    role, stop_reason, usage, metrics = None, None, None, None
    for event in events:
        kind = next(iter(event))
        body = event[kind]
        if kind == "messageStart":
            role = body["role"]
        elif kind == "contentBlockStart":
            start = body.get("start", {})
            if "toolUse" in start:
                blocks[body["contentBlockIndex"]] = {"toolUse": dict(start["toolUse"], input="")}
            elif start:
                raise StreamError("unsupported content block start")
        elif kind == "contentBlockDelta":
            index, delta = body["contentBlockIndex"], body["delta"]
            if "text" in delta:
                blocks.setdefault(index, {"text": ""})["text"] += delta["text"]
                if on_text:
                    on_text(delta["text"])
            elif "toolUse" in delta:
                blocks[index]["toolUse"]["input"] += delta["toolUse"]["input"]
            else:
                raise StreamError("unsupported content block delta")
        elif kind == "contentBlockStop":
            block = blocks.get(body["contentBlockIndex"])
            if block and "toolUse" in block:
                raw = block["toolUse"]["input"]
                try:
                    block["toolUse"]["input"] = json.loads(raw) if raw else {}
                except json.JSONDecodeError as err:
                    raise StreamError(f"tool input is not valid JSON: {raw!r}") from err
        elif kind == "messageStop":
            if set(body) - {"stopReason"}:
                raise StreamError("unsupported message stop metadata")
            stop_reason = body["stopReason"]
        elif kind == "metadata":
            if set(body) - {"usage", "metrics"}:
                raise StreamError("unsupported stream metadata")
            usage, metrics = body.get("usage"), body.get("metrics")
        elif kind.endswith("Exception"):
            raise StreamError(f"{kind}: {body.get('message', '')}")
        else:
            raise StreamError("unsupported stream event")
    if stop_reason is None:
        raise StreamError("the stream ended without a messageStop event")
    content = [blocks[i] for i in sorted(blocks)]
    response = {"output": {"message": {"role": role or "assistant", "content": content}},
                "stopReason": stop_reason, "usage": usage or {}}
    if metrics:
        response["metrics"] = metrics
    return response


class FakeStreamClient:
    """Answers ``converse_stream`` with scripted events, validated against the service model.

    ``client`` is a real (offline) bedrock-runtime client; only its service
    model is used. Each call pops the next scripted list of events.
    """

    def __init__(self, client, scripted: list[list[dict]]):
        from botocore.validate import ParamValidator

        model = client.meta.service_model
        self._input = model.operation_model("ConverseStream").input_shape
        self._event = model.shape_for("ConverseStreamOutput")
        self._validator = ParamValidator()
        self._scripted = list(scripted)
        self.requests: list[dict] = []

    def _check(self, value: dict, shape, what: str) -> None:
        report = self._validator.validate(value, shape)
        if report.has_errors():
            raise ValueError(f"{what} does not match the service model: {report.generate_report()}")

    def converse_stream(self, **request) -> dict:
        self._check(request, self._input, "request")
        if not self._scripted:
            raise AssertionError("no scripted stream left")
        events = self._scripted.pop(0)
        for event in events:
            if len(event) != 1:
                raise ValueError(f"a stream event has exactly one member, got {sorted(event)}")
            self._check(event, self._event, "event")
        self.requests.append(request)
        return {"stream": iter(events)}


# ---------------------------------------------------------------- guardrails
def guardrail_summary(response: dict) -> dict:
    """What a Converse response says about a guardrail.

    Returns ``{"intervened": bool, "where": [...], "findings": [...]}``. ``where``
    lists "input" and/or "output"; ``findings`` lists (policy, name, action)
    triples read from the trace, when the request asked for a trace.
    """
    intervened = response.get("stopReason") == "guardrail_intervened"
    trace = response.get("trace", {}).get("guardrail", {})
    where, findings = [], []

    def scan(assessment: dict) -> None:
        for topic in assessment.get("topicPolicy", {}).get("topics", []):
            findings.append(("topicPolicy", topic["name"], topic["action"]))
        for item in assessment.get("contentPolicy", {}).get("filters", []):
            findings.append(("contentPolicy", item["type"], item["action"]))
        for word in assessment.get("wordPolicy", {}).get("customWords", []):
            findings.append(("wordPolicy", word["match"], word["action"]))
        for pii in assessment.get("sensitiveInformationPolicy", {}).get("piiEntities", []):
            findings.append(("sensitiveInformationPolicy", pii["type"], pii["action"]))

    if trace.get("inputAssessment"):
        where.append("input")
        for assessment in trace["inputAssessment"].values():
            scan(assessment)
    if trace.get("outputAssessments"):
        where.append("output")
        for assessments in trace["outputAssessments"].values():
            for assessment in assessments:
                scan(assessment)
    return {"intervened": intervened, "where": where, "findings": findings}


# --------------------------------------------------------------- InvokeModel
def anthropic_invoke_body(messages: list[dict], max_tokens: int, system: str | None = None) -> str:
    """The JSON body InvokeModel needs for an Anthropic Claude model (Messages format).

    InvokeModel passes the body to the model provider unchanged, so each
    provider has its own body format. Converse hides that difference.
    """
    body: dict[str, Any] = {"anthropic_version": "bedrock-2023-05-31", "max_tokens": max_tokens,
                            "messages": [{"role": m["role"],
                                          "content": [{"type": "text", "text": b["text"]} for b in m["content"]]}
                                         for m in messages]}
    if system:
        body["system"] = system
    return json.dumps(body)


def read_invoke_body(response: dict) -> dict:
    """Read and parse the streaming ``body`` of an InvokeModel response (it can be read once)."""
    return json.loads(response["body"].read())
