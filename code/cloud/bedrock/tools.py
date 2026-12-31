"""tools.py -- tool use (function calling) with the Converse API, written out in full.

* ``Tool``: a local Python function plus the description the model sees.
* ``validate()``: a small JSON Schema checker (the subset this lesson uses).
* ``run_tools()``: turn the model's toolUse blocks into toolResult blocks.
* ``tool_loop()``: request -> toolUse -> toolResult -> request ... until the
  model stops asking, with a cap on the number of rounds.

The model never runs anything. It writes a request for a tool; this code
decides whether to run it. Model output is untrusted input: every tool input
is validated before the function is called.

Importing this module has no side effects.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")     # the service model's rule for toolSpec.name


class SchemaError(ValueError):
    """A value does not match its JSON Schema. The message says where and why."""


_TYPES = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}
_KNOWN = {"type", "description", "properties", "required", "additionalProperties", "enum",
          "minimum", "maximum", "minLength", "maxLength", "items", "minItems", "maxItems"}


def validate(schema: dict, value: Any, path: str = "input") -> None:
    """Check ``value`` against ``schema``; raise SchemaError at the first problem.

    Supported keywords: type, properties, required, additionalProperties (false),
    enum, minimum, maximum, minLength, maxLength, items, minItems, maxItems.
    An unknown keyword raises, so a rule is never silently ignored.
    """
    unknown = set(schema) - _KNOWN
    if unknown:
        raise SchemaError(f"{path}: this checker does not support the keyword(s) {sorted(unknown)}")
    kind = schema.get("type")
    if kind is not None:
        if kind not in _TYPES:
            raise SchemaError(f"{path}: unknown type {kind!r}")
        if not _TYPES[kind](value):
            raise SchemaError(f"{path}: expected {kind}, got {type(value).__name__} {value!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise SchemaError(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            raise SchemaError(f"{path}: shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise SchemaError(f"{path}: longer than maxLength {schema['maxLength']} ({len(value)} characters)")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            raise SchemaError(f"{path}: {value} is below minimum {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            raise SchemaError(f"{path}: {value} is above maximum {schema['maximum']}")
    if isinstance(value, list):
        if len(value) < schema.get("minItems", 0):
            raise SchemaError(f"{path}: fewer than minItems {schema['minItems']}")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            raise SchemaError(f"{path}: more than maxItems {schema['maxItems']}")
        if "items" in schema:
            for i, item in enumerate(value):
                validate(schema["items"], item, f"{path}[{i}]")
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                raise SchemaError(f"{path}: missing required field {key!r}")
        for key, item in value.items():
            if key in properties:
                validate(properties[key], item, f"{path}.{key}")
            elif schema.get("additionalProperties") is False:
                raise SchemaError(f"{path}: unexpected field {key!r}")


@dataclass
class Tool:
    """A function the model may ask for, with the specification the model reads."""

    name: str
    description: str
    input_schema: dict
    func: Callable[[dict], Any]

    def __post_init__(self) -> None:
        if not TOOL_NAME.fullmatch(self.name):
            raise ValueError(f"tool name {self.name!r} must match [a-zA-Z0-9_-]+ and be 1 to 64 characters")
        if self.input_schema.get("type") != "object":
            raise ValueError("a tool's input schema must describe an object")

    def spec(self) -> dict:
        """The entry for ``toolConfig.tools``."""
        return {"toolSpec": {"name": self.name, "description": self.description,
                             "inputSchema": {"json": self.input_schema}}}


@dataclass
class ToolCall:
    """What happened to one toolUse block."""

    tool_use_id: str
    name: str
    input: Any
    status: str                 # "success" or "error"
    output: Any                 # the tool's return value, or the error text


def run_tools(assistant_message: dict, registry: dict[str, Tool]) -> tuple[list[dict], list[ToolCall]]:
    """Run every toolUse block; return (toolResult blocks, records).

    A failure (unknown tool, invalid input, an exception in the tool) becomes a
    toolResult with status "error", so the model can read the reason and try
    again. Unexpected tool failures return a fixed message with no exception
    detail. This lesson has no diagnostic log. An invalid input never reaches
    the tool.
    """
    blocks, calls = [], []
    for block in assistant_message["content"]:
        if "toolUse" not in block:
            continue
        use = block["toolUse"]
        name, tool_input = use["name"], use.get("input")
        try:
            tool = registry.get(name)
            if tool is None:
                raise SchemaError(f"unknown tool {name!r}; the tools are {sorted(registry)}")
            validate(tool.input_schema, tool_input)
        except SchemaError as err:
            status, output = "error", f"invalid tool request: {err}"
            content = [{"text": output}]
        else:
            try:
                output = tool.func(tool_input)
                status, content = "success", [{"json": output} if isinstance(output, dict) else {"text": str(output)}]
            except Exception:                            # includes SchemaError raised inside the tool
                status, output = "error", "Tool execution failed."
                content = [{"text": output}]
        blocks.append({"toolResult": {"toolUseId": use["toolUseId"], "content": content, "status": status}})
        calls.append(ToolCall(use["toolUseId"], name, tool_input, status, output))
    return blocks, calls


@dataclass
class LoopResult:
    text: str
    stop_reason: str
    messages: list[dict]
    calls: list[ToolCall] = field(default_factory=list)
    responses: list[dict] = field(default_factory=list)      # every model response, in order

    @property
    def model_calls(self) -> int:
        return len(self.responses)

    def usage_total(self) -> dict:
        keys = ("inputTokens", "outputTokens", "cacheReadInputTokens", "cacheWriteInputTokens")
        return {k: sum(r["usage"].get(k, 0) for r in self.responses) for k in keys}


def tool_loop(call_model: Callable[[list[dict]], dict], messages: list[dict],
              registry: dict[str, Tool], max_rounds: int = 4) -> LoopResult:
    """Call the model; while it asks for tools, run them and call again.

    ``call_model(messages)`` returns a Converse-shaped response. ``messages`` is
    not modified; the result carries the full conversation. A "round" is one
    model reply that asks for tools. After ``max_rounds`` rounds the loop stops
    with stop_reason "tool_round_limit" instead of calling the model again.
    """
    messages = list(messages)
    result = LoopResult(text="", stop_reason="", messages=messages)
    for round_number in range(max_rounds + 1):
        response = call_model(messages)
        result.responses.append(response)
        reply = response["output"]["message"]
        messages.append(reply)
        result.stop_reason = response["stopReason"]
        if result.stop_reason != "tool_use":
            result.text = "".join(b.get("text", "") for b in reply["content"])
            return result
        if round_number == max_rounds:
            break
        blocks, calls = run_tools(reply, registry)
        result.calls.extend(calls)
        messages.append({"role": "user", "content": blocks})
    result.stop_reason = "tool_round_limit"
    result.text = f"Stopped after {max_rounds} tool rounds without a final answer."
    return result


def transcript(messages: list[dict]) -> list[str]:
    """One line per content block: who spoke and what kind of block it was."""
    lines = []
    for i, message in enumerate(messages):
        for block in message["content"]:
            kind = next(iter(block))
            if kind == "text":
                detail = block["text"]
            elif kind == "toolUse":
                detail = f"{block['toolUse']['name']}({block['toolUse']['input']}) id={block['toolUse']['toolUseId']}"
            elif kind == "toolResult":
                r = block["toolResult"]
                detail = f"id={r['toolUseId']} status={r['status']} content={r['content']}"
            else:
                detail = str(block[kind])
            lines.append(f"[{i}] {message['role']:<9} {kind:<10} {detail}")
    return lines
