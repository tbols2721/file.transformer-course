"""bedrock_app.py -- a small, real application module around Amazon Bedrock's Converse API.

What it gives you:

* ``BedrockChat.ask()``: one conversational turn, including a tool-use loop.
* Retries with capped exponential backoff and full jitter, for the error codes
  that are safe to retry (throttling, timeouts, service-side failures).
* ``Usage``: token accounting summed over every model call in a turn.
* ``cost_usd()``: cost from usage and per-million-token prices YOU supply
  (never hard-coded here; prices change -- look them up on the pricing page).
* ``collect_stream()``: assembles text and usage from ConverseStream events.
* ``make_client()``: the one place a real ``bedrock-runtime`` client is built.

In this lesson every call goes to a ``botocore.stub.Stubber`` (tests) or to a
fake client (experiment), never to AWS. To run against a real account, replace
the stubbed client with ``make_client("us-east-1")`` and pass a model or
inference-profile ID you listed with ``aws bedrock list-inference-profiles``.

Importing this module has no side effects (no client is created at import).
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable

from botocore.exceptions import ClientError, ConnectTimeoutError, ReadTimeoutError

# Error codes worth retrying. Everything else (ValidationException,
# AccessDeniedException, ResourceNotFoundException, ...) is a bug or a
# permission problem: retrying only repeats the failure and costs time.
RETRYABLE_ERRORS = frozenset({
    "ThrottlingException",
    "ModelTimeoutException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelNotReadyException",
})

# Client-side timeouts for one Converse HTTP call, in seconds (used by make_client).
# botocore's default for both is 60 seconds. The Lambda function may run for at most 29 s
# (the module's variable refuses 30 or more, default 25 s) and the HTTP API gives up after
# 30 s, so a 60-second read timeout could never fire: Lambda would stop the function first,
# with no error line and no usage line in the log. With 3 s to connect and 20 s for a read,
# a call that connects and then receives nothing is given up after about 3 + 20 = 23 s, which
# is below the 25 s default and leaves the handler about 2 s to log the failure and answer
# with an error.
# The two numbers are not a deadline for a whole call. The read timeout limits each wait for
# more data, not the time until the response is complete, so a response that keeps arriving
# in pieces can take longer than 23 s, and looking up the host name is outside both limits
# (urllib3's Timeout: https://urllib3.readthedocs.io/en/stable/reference/urllib3.util.html#urllib3.util.Timeout).
# They also apply to ONE call. A turn with retries or tool rounds can still exceed the Lambda timeout.
CONNECT_TIMEOUT_S = 3
READ_TIMEOUT_S = 20


# ----------------------------------------------------------------------- usage
@dataclass
class Usage:
    """Token counts summed over one or more Converse calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    calls: int = 0

    def add(self, usage: dict) -> None:
        """Add one Converse ``usage`` object (TokenUsage) to the running total."""
        self.input_tokens += int(usage.get("inputTokens", 0))
        self.output_tokens += int(usage.get("outputTokens", 0))
        self.cache_read_tokens += int(usage.get("cacheReadInputTokens", 0))
        self.cache_write_tokens += int(usage.get("cacheWriteInputTokens", 0))
        self.calls += 1

    def as_dict(self) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "calls": self.calls,
        }


@dataclass(frozen=True)
class Prices:
    """USD per 1,000,000 tokens, copied by YOU from the pricing page, with the date."""

    input_per_million: Decimal
    output_per_million: Decimal
    cache_read_per_million: Decimal = Decimal("0")
    cache_write_per_million: Decimal = Decimal("0")
    source: str = "https://aws.amazon.com/bedrock/pricing/"
    looked_up_on: str = "fill in"


MILLION = Decimal(1_000_000)


def cost_usd(usage: Usage, prices: Prices) -> Decimal:
    """Cost = sum over token kinds of (tokens / 1,000,000) x (price per million)."""
    total = (
        Decimal(usage.input_tokens) * prices.input_per_million
        + Decimal(usage.output_tokens) * prices.output_per_million
        + Decimal(usage.cache_read_tokens) * prices.cache_read_per_million
        + Decimal(usage.cache_write_tokens) * prices.cache_write_per_million
    ) / MILLION
    return total.quantize(Decimal("0.000001"))


# ----------------------------------------------------------------------- tools
@dataclass
class Tool:
    """A local function the model may ask us to run."""

    name: str
    description: str
    input_schema: dict
    func: Callable[[dict], Any]

    def spec(self) -> dict:
        return {"toolSpec": {"name": self.name, "description": self.description,
                             "inputSchema": {"json": self.input_schema}}}


class ToolInputError(ValueError):
    """The model asked for a tool with input that fails our checks."""


def validate_tool_input(schema: dict, data: Any) -> dict:
    """Minimal JSON-schema check: object, required keys, string types, maxLength.

    Model output is untrusted input. Check it before any tool runs.
    """
    if not isinstance(data, dict):
        raise ToolInputError("tool input must be a JSON object")
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in data:
            raise ToolInputError(f"missing required field {key!r}")
    for key, value in data.items():
        if key not in props:
            raise ToolInputError(f"unexpected field {key!r}")
        rule = props[key]
        if rule.get("type") == "string":
            if not isinstance(value, str):
                raise ToolInputError(f"field {key!r} must be a string")
            if len(value) > rule.get("maxLength", 10_000):
                raise ToolInputError(f"field {key!r} is too long")
    return data


GLOSSARY = {
    "scp": "A service control policy: an Organizations policy that caps what accounts in an OU may do. It grants nothing.",
    "ou": "An organizational unit: a folder of AWS accounts inside an organization.",
    "oidc": "OpenID Connect: a signed identity token; GitHub Actions uses it to assume an AWS role without stored keys.",
    "state": "Terraform state: the JSON record that maps your configuration to real resource IDs.",
}


def _lookup_term(args: dict) -> dict:
    term = args["term"].strip().lower()
    if term in GLOSSARY:
        return {"term": term, "definition": GLOSSARY[term]}
    return {"term": term, "definition": None, "note": "not in the platform glossary"}


LOOKUP_TERM = Tool(
    name="lookup_term",
    description="Look up the platform team's definition of a cloud term such as SCP, OU, OIDC or state.",
    input_schema={
        "type": "object",
        "properties": {"term": {"type": "string", "description": "The term to define", "maxLength": 40}},
        "required": ["term"],
    },
    func=_lookup_term,
)


# ------------------------------------------------------------------------ chat
@dataclass
class TurnResult:
    text: str
    stop_reason: str
    usage: Usage
    messages: list[dict]
    tool_calls: list[dict] = field(default_factory=list)
    attempts: int = 0          # Converse HTTP calls made, including retries
    retry_delays: list[float] = field(default_factory=list)


class BedrockError(RuntimeError):
    """A Converse call failed for good (non-retryable, or retries exhausted)."""

    def __init__(self, code: str, message: str, attempts: int):
        super().__init__(f"{code} after {attempts} attempt(s): {message}")
        self.code = code
        self.attempts = attempts


class BedrockChat:
    """One model, one system prompt, optional tools; ``ask()`` runs one turn.

    ``max_tool_rounds`` is the largest number of tool rounds in one turn. One tool round is:
    the model asks for tools, this code runs them, and the results go back to the model in
    the next call. A turn therefore makes at most ``max_tool_rounds + 1`` model calls and
    runs tools after at most ``max_tool_rounds`` of them. The extra call is the model's
    chance to answer with the last results. If it asks for a tool again, the tool is NOT
    run (its result could never be sent back) and the turn ends with ``tool_round_limit``.
    """

    def __init__(self, client, model_id: str, *, system: str | None = None,
                 max_tokens: int = 512, temperature: float | None = None,
                 tools: list[Tool] | None = None, max_attempts: int = 4,
                 base_delay: float = 0.5, max_delay: float = 8.0,
                 max_tool_rounds: int = 4, guardrail: dict | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 rng: random.Random | None = None):
        self.client = client
        self.model_id = model_id
        self.system = system
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.tools = {t.name: t for t in (tools or [])}
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.max_tool_rounds = max_tool_rounds
        self.guardrail = guardrail
        self.sleep = sleep
        self.rng = rng or random.Random()

    # -- request -------------------------------------------------------------
    def request(self, messages: list[dict]) -> dict:
        """The exact keyword arguments sent to ``client.converse``."""
        inference = {"maxTokens": self.max_tokens}   # always explicit: it reserves quota
        if self.temperature is not None:
            inference["temperature"] = self.temperature
        kwargs: dict[str, Any] = {"modelId": self.model_id, "messages": messages,
                                  "inferenceConfig": inference}
        if self.system:
            kwargs["system"] = [{"text": self.system}]
        if self.tools:
            kwargs["toolConfig"] = {"tools": [t.spec() for t in self.tools.values()]}
        if self.guardrail:
            kwargs["guardrailConfig"] = dict(self.guardrail)
        return kwargs

    def backoff(self, attempt: int) -> float:
        """Full jitter: a random wait in [0, min(max_delay, base * 2**attempt)]."""
        return self.rng.uniform(0, min(self.max_delay, self.base_delay * 2 ** attempt))

    def converse(self, messages: list[dict], result: TurnResult) -> dict:
        """Call Converse, retrying retryable errors; record attempts and waits.

        A client-side timeout (see READ_TIMEOUT_S) is not retried: a second wait of the same
        length would not fit in the Lambda timeout. It becomes a BedrockError, so the caller
        can log it and answer with an error.
        """
        for attempt in range(self.max_attempts):
            result.attempts += 1
            try:
                return self.client.converse(**self.request(messages))
            except (ReadTimeoutError, ConnectTimeoutError) as err:
                raise BedrockError(type(err).__name__, str(err), result.attempts) from err
            except ClientError as err:
                code = err.response.get("Error", {}).get("Code", "Unknown")
                message = err.response.get("Error", {}).get("Message", "")
                last = attempt == self.max_attempts - 1
                if code not in RETRYABLE_ERRORS or last:
                    raise BedrockError(code, message, result.attempts) from err
                delay = self.backoff(attempt)
                result.retry_delays.append(delay)
                self.sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    # -- one turn --------------------------------------------------------------
    def ask(self, history: list[dict], question: str) -> TurnResult:
        """Append the question, run model calls (and tools) until the model stops.

        At most ``max_tool_rounds`` tool rounds and ``max_tool_rounds + 1`` model calls (see
        the class docstring). When the limit stops the turn, the last message is the model's
        unanswered tool request; ``compact_history`` drops it before history is stored.
        """
        messages = list(history) + [{"role": "user", "content": [{"text": question}]}]
        result = TurnResult(text="", stop_reason="", usage=Usage(), messages=messages)
        for model_call in range(self.max_tool_rounds + 1):
            response = self.converse(messages, result)
            result.usage.add(response["usage"])
            assistant = response["output"]["message"]
            messages.append(assistant)
            result.stop_reason = response["stopReason"]
            if result.stop_reason != "tool_use":
                result.text = "".join(b.get("text", "") for b in assistant["content"])
                return result
            if model_call == self.max_tool_rounds:
                break   # the round limit is used up: a tool result could not be sent back
            messages.append({"role": "user", "content": self._run_tools(assistant, result)})
        result.stop_reason = "tool_round_limit"
        result.text = "Stopped: the model kept asking for tools."
        return result

    def _run_tools(self, assistant: dict, result: TurnResult) -> list[dict]:
        blocks = []
        for block in assistant["content"]:
            if "toolUse" not in block:
                continue
            use = block["toolUse"]
            tool = self.tools.get(use["name"])
            record = {"name": use["name"], "input": use.get("input"), "status": "success"}
            try:
                if tool is None:
                    raise ToolInputError(f"unknown tool {use['name']!r}")
                output = tool.func(validate_tool_input(tool.input_schema, use.get("input")))
                content = [{"json": output}]
            except ToolInputError as err:
                record["status"] = "error"
                content = [{"text": f"Tool error: {err}"}]
            result.tool_calls.append(record)
            blocks.append({"toolResult": {"toolUseId": use["toolUseId"], "content": content,
                                          "status": record["status"]}})
        return blocks


# --------------------------------------------------------------------- history
def compact_history(messages: list[dict], max_turns: int = 6) -> list[dict]:
    """Keep only plain-text user/assistant messages, last ``max_turns`` exchanges.

    Tool requests and results are intermediate; storing them costs tokens on
    every later turn. The result always starts with a user message.
    """
    text_only = [m for m in messages if m["content"] and all(set(b) == {"text"} for b in m["content"])]
    kept = text_only[-2 * max_turns:]
    while kept and kept[0]["role"] != "user":
        kept = kept[1:]
    return kept


# ------------------------------------------------------------------- streaming
def collect_stream(events) -> dict:
    """Assemble ConverseStream events (messageStart, contentBlockDelta, ..., metadata)."""
    text, stop_reason, usage, latency = [], None, {}, None
    for event in events:
        if "contentBlockDelta" in event:
            text.append(event["contentBlockDelta"]["delta"].get("text", ""))
        elif "messageStop" in event:
            stop_reason = event["messageStop"]["stopReason"]
        elif "metadata" in event:
            usage = event["metadata"].get("usage", {})
            latency = event["metadata"].get("metrics", {}).get("latencyMs")
    return {"text": "".join(text), "stop_reason": stop_reason, "usage": usage, "latency_ms": latency}


# ---------------------------------------------------------------------- client
def make_client(region: str):
    """The real client. SDK retries are switched off (total_max_attempts=1) because
    ``BedrockChat`` does its own retries; two retry layers multiply waits. The timeouts are
    set below the Lambda timeout so that they can fire (see CONNECT_TIMEOUT_S above).
    botocore Config: https://docs.aws.amazon.com/botocore/latest/reference/config.html"""
    import boto3
    from botocore.config import Config

    return boto3.client("bedrock-runtime", region_name=region,
                        config=Config(retries={"total_max_attempts": 1},
                                      connect_timeout=CONNECT_TIMEOUT_S, read_timeout=READ_TIMEOUT_S))


def usage_log_line(model_id: str, result: TurnResult, latency_ms: float) -> str:
    """One JSON line for CloudWatch Logs; Logs Insights can sum these fields."""
    return json.dumps({"event": "bedrock_turn", "model_id": model_id,
                       "stop_reason": result.stop_reason, "attempts": result.attempts,
                       "latency_ms": round(latency_ms, 1), **result.usage.as_dict()},
                      sort_keys=True)
