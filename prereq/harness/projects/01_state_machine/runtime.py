"""Deterministic protocol laboratory. No model service, network, or OS tools.

The scripted model is a test double. This is not a real LLM integration.
"""
from copy import deepcopy
from dataclasses import dataclass
import json
import re


class ProtocolError(ValueError):
    pass


@dataclass
class Run:
    state: str
    events: list
    model_steps: int
    tool_calls: int
    answer: str | None = None
    reason: str | None = None


def validate_message(value):
    if type(value) is not dict:
        raise ProtocolError("model message must be an object")
    kind = value.get("type")
    if kind == "final" and set(value) == {"type", "text"}:
        if type(value["text"]) is not str or len(value["text"]) > 4096:
            raise ProtocolError("invalid final text")
    elif kind == "tool_call" and set(value) == {"type", "id", "name", "arguments"}:
        if type(value["id"]) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", value["id"]):
            raise ProtocolError("invalid call ID")
        if type(value["name"]) is not str or not re.fullmatch(r"[a-z_]{1,32}", value["name"]):
            raise ProtocolError("invalid tool name")
        if type(value["arguments"]) is not dict:
            raise ProtocolError("tool arguments must be an object")
        # The validator accepts only a small, flat data language. No expressions.
        if len(value["arguments"]) > 8:
            raise ProtocolError("too many arguments")
        for key, item in value["arguments"].items():
            if type(key) is not str or len(key) > 32:
                raise ProtocolError("invalid argument key")
            if type(item) not in (int, str) or (type(item) is str and len(item) > 256):
                raise ProtocolError("arguments must be bounded text or integers")
            if type(item) is int and not (-10**9 <= item <= 10**9):
                raise ProtocolError("argument integer outside protocol bound")
    else:
        raise ProtocolError("unknown message shape")
    return deepcopy(value)


def add(arguments):
    if set(arguments) != {"a", "b"} or any(type(arguments[k]) is not int for k in ("a", "b")):
        raise ValueError("add requires exactly integer a and b")
    return {"sum": arguments["a"] + arguments["b"]}


def run(model, user, *, max_steps=6, max_tool_calls=3, cancelled=lambda: False):
    """One model message per step, at most one synchronous pure tool per step.

    Cancellation is cooperative between calls, not a preemption guarantee.
    Cancellation-callback exceptions propagate to the caller; max_steps=0
    returns budget_exhausted without calling the cancellation callback.
    """
    if type(user) is not str or len(user) > 4096:
        raise ValueError("user text must be a string of at most 4096 characters")
    for budget in (max_steps, max_tool_calls):
        if type(budget) is not int or not (0 <= budget <= 100):
            raise ValueError("budgets must be integers from zero through 100")
    result = Run("running", [{"type": "user", "text": user}], 0, 0)
    used = set()

    def stop(state, reason):
        result.state, result.reason = state, reason
        result.events.append({"type": "stopped", "state": state, "reason": reason})
        return result

    for _ in range(max_steps):
        if cancelled():
            return stop("cancelled", "cancelled before model step")
        result.model_steps += 1
        try:
            message = validate_message(model(deepcopy(result.events)))
        except ProtocolError as error:
            return stop("protocol_error", str(error))
        except Exception:
            return stop("model_error", "model callback failed")
        if cancelled():
            return stop("cancelled", "cancelled after model step")
        if message["type"] == "final":
            result.events.append(message)
            result.state, result.answer = "finished", message["text"]
            return result
        if message["id"] in used:
            return stop("protocol_error", "duplicate call ID")
        if result.tool_calls >= max_tool_calls:
            return stop("budget_exhausted", "tool-call budget exhausted")
        used.add(message["id"])
        result.events.append(message)
        result.tool_calls += 1  # Attempts, including validation failures, consume budget.
        if message["name"] != "add":
            payload = {"ok": False, "error": "unknown tool"}
        else:
            try:
                payload = {"ok": True, "value": add(message["arguments"])}
            except ValueError as error:
                payload = {"ok": False, "error": str(error)}
        result.events.append({"type": "tool_result", "id": message["id"], **payload})
    return stop("budget_exhausted", "model-step budget exhausted")


class ScriptedModel:
    def __init__(self, messages):
        self.messages = iter(deepcopy(messages))

    def __call__(self, transcript):
        return next(self.messages)


def demo():
    model = ScriptedModel([
        {"type": "tool_call", "id": "sum_1", "name": "add", "arguments": {"a": 17, "b": 25}},
        {"type": "final", "text": "The tool returned 42."},
    ])
    return run(model, "Add 17 and 25 with the arithmetic tool.")


if __name__ == "__main__":
    from dataclasses import asdict
    print(json.dumps(asdict(demo()), indent=2, sort_keys=True))
