"""assistant.py -- a command-line assistant with tools and retrieval, run against scripted replies.

The Lantern Books handbook assistant (the shop is invented; its four handbook
pages are in ``corpus/``). It joins every part of the lesson:

* a Converse request with a system prompt and explicit ``maxTokens``;
* two tools: ``search_handbook`` (retrieval over the toy corpus with
  ``rag.Index``) and ``delivery_cost`` (plain arithmetic with strict inputs);
* the tool loop, with validation of everything the model asks for;
* bounded retries with full jitter for the codes in ``retry.RETRYABLE``;
* usage and cost accounting, and one JSON log line per turn with no user text.

It runs entirely against ``botocore.stub.Stubber``: the "model" replies are read
from a script file (``scripts/demo_session.json``), so the run is repeatable and
free, and it proves the program's logic, not a model's quality.

    python code/cloud/bedrock/assistant.py --script code/cloud/bedrock/scripts/demo_session.json

Importing this module has no side effects (no client is created at import).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import converse as cv  # noqa: E402
import cost as costs  # noqa: E402
import rag  # noqa: E402
import retry  # noqa: E402
import tools as tl  # noqa: E402

# A string for the stubs. A stub accepts any ID, so this proves nothing about
# availability; list the real IDs in your account with ListInferenceProfiles.
MODEL_ID = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
DEMO_SCRIPT = HERE / "scripts" / "demo_session.json"

SYSTEM = ("You are the Lantern Books handbook assistant. Answer only from passages returned by the "
          "search_handbook tool, and name the page you used. Use delivery_cost for any delivery price. "
          "If the handbook does not answer the question, say so.")

SEARCH_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {"type": "string", "description": "Words to search the handbook for", "minLength": 2, "maxLength": 200},
        "k": {"type": "integer", "description": "How many passages to return", "minimum": 1, "maximum": 5},
    },
    "required": ["query"],
    "additionalProperties": False,
}

DELIVERY_SCHEMA = {
    "type": "object",
    "properties": {
        "order_total": {"type": "number", "description": "Order value in pounds", "minimum": 0, "maximum": 10000},
        "speed": {"type": "string", "enum": ["standard", "express"]},
        "member": {"type": "boolean", "description": "True if the customer is a Readers Club member"},
    },
    "required": ["order_total", "speed"],
    "additionalProperties": False,
}


def delivery_cost(args: dict) -> dict:
    """The handbook's delivery rules as arithmetic (see corpus/shipping.txt and membership.txt)."""
    total, speed, member = args["order_total"], args["speed"], args.get("member", False)
    if speed == "express":
        return {"pounds": 7, "rule": "express delivery costs 7 pounds"}
    if member:
        return {"pounds": 0, "rule": "members get free standard delivery"}
    if total > 40:
        return {"pounds": 0, "rule": "orders above 40 pounds ship free with standard delivery"}
    return {"pounds": 3, "rule": "standard delivery costs 3 pounds"}


def make_tools(index: rag.Index) -> dict[str, tl.Tool]:
    def search(args: dict) -> dict:
        hits = index.search(args["query"], k=args.get("k", 2))
        return {"passages": [{"source": h.chunk.chunk_id, "score": round(h.score, 3), "text": h.chunk.text}
                             for h in hits]}

    return {t.name: t for t in (
        tl.Tool("search_handbook", "Search the Lantern Books handbook (returns, shipping, membership, events) "
                "and return the most relevant passages with their source page.", SEARCH_SCHEMA, search),
        tl.Tool("delivery_cost", "Compute the delivery price in pounds for an order.", DELIVERY_SCHEMA, delivery_cost),
    )}


@dataclass
class Answer:
    text: str
    stop_reason: str
    ok: bool                                   # True only for a complete, unblocked answer
    note: str                                  # what the caller should know about a not-ok answer
    messages: list[dict]
    calls: list[tl.ToolCall]
    usage: dict
    model_calls: int
    model_id: str                              # the ID actually sent in requests
    allowed_tool_names: tuple[str, ...] = ()    # trusted registry names for logging
    failed_attempts: list[tuple] = field(default_factory=list)   # (attempt, error code, wait) per failure
    latency_ms: int = 0                        # sum of response metrics, NOT elapsed turn time

    @property
    def sources(self) -> list[str]:
        """Handbook chunks the tools returned during this turn."""
        found = []
        for call in self.calls:
            if call.name == "search_handbook" and call.status == "success":
                found += [p["source"] for p in call.output["passages"]]
        return found


class Assistant:
    """One model, one system prompt, two tools; ``ask()`` runs one user turn."""

    def __init__(self, client, index: rag.Index, *, model_id: str = MODEL_ID, max_tokens: int = 300,
                 temperature: float = 0.0, max_rounds: int = 3, max_attempts: int = 4,
                 guardrail: dict | None = None, sleep: Callable[[float], None] | None = None,
                 rng: random.Random | None = None):
        self.client, self.index, self.model_id = client, index, model_id
        self.max_tokens, self.temperature = max_tokens, temperature
        self.max_rounds, self.max_attempts = max_rounds, max_attempts
        self.guardrail = guardrail
        self.waits: list[float] = []
        self.sleep = sleep or self.waits.append          # default: record the wait, do not sleep
        self.rng = rng or random.Random(0)
        self.tools = make_tools(index)

    def request(self, messages: list[dict]) -> dict:
        return cv.build_request(self.model_id, messages, system=SYSTEM, max_tokens=self.max_tokens,
                                temperature=self.temperature,
                                tools=[t.spec() for t in self.tools.values()], guardrail=self.guardrail)

    def ask(self, question: str, history: list[dict] | None = None) -> Answer:
        messages = list(history or []) + [cv.user(question)]
        cv.check_messages(messages)
        failures: list[tuple] = []

        def call_model(msgs: list[dict]) -> dict:
            return retry.call_with_retries(lambda: self.client.converse(**self.request(msgs)),
                                           max_attempts=self.max_attempts, sleep=self.sleep,
                                           rng=self.rng, log=failures)

        result = tl.tool_loop(call_model, messages, self.tools, max_rounds=self.max_rounds)
        ok, note = judge_stop(result.stop_reason)
        return Answer(text=result.text, stop_reason=result.stop_reason, ok=ok, note=note,
                      messages=result.messages, calls=result.calls, usage=result.usage_total(),
                      model_calls=result.model_calls, model_id=self.model_id,
                      allowed_tool_names=tuple(self.tools), failed_attempts=failures,
                      latency_ms=sum(r.get("metrics", {}).get("latencyMs", 0) for r in result.responses))


STOP_NOTES = {
    "tool_use": "the model asked for a tool and the tool loop did not answer it; a bug in the program",
    "max_tokens": "the answer was cut off at maxTokens; show it as incomplete or ask again",
    "stop_sequence": "the model wrote a stop string; this assistant sets none, so report it",
    "guardrail_intervened": "a guardrail blocked or changed the content; the text is the guardrail's message",
    "content_filtered": "the provider filtered the content",
    "malformed_model_output": "Bedrock could not parse the model's output; retry or report",
    "malformed_tool_use": "Bedrock could not parse the model's tool request; retry or report",
    "model_context_window_exceeded": "input plus output did not fit the window; shorten the history",
    "tool_round_limit": "the model kept asking for tools; stopped to bound cost",
}


def judge_stop(stop_reason: str) -> tuple[bool, str]:
    """Is this stop reason a complete answer? If not, what should the caller do?

    Only ``end_turn`` is a complete answer for this assistant. Every documented
    value has its own note (``STOP_NOTES``); only a value the service model does
    not list falls through to "unexpected". A program that DOES send
    ``stopSequences`` would treat ``stop_sequence`` as complete; this one sends none.
    """
    if stop_reason == "end_turn":
        return True, ""
    return False, STOP_NOTES.get(stop_reason, f"unexpected stop reason {stop_reason!r}; treat as a failure")


def history_for_next_turn(answer: Answer) -> list[dict]:
    """Keep only the plain-text user and assistant messages of a finished turn.

    Tool requests and results are intermediate. Storing them would resend them
    (and bill them as input tokens) on every later turn. This does not cap the
    retained plain-text history. Call only after checking answer.ok. Do not use
    this filter with reasoning signatures that require unchanged messages.
    """
    kept = [m for m in answer.messages if all(set(b) == {"text"} for b in m["content"])]
    while kept and kept[-1]["role"] != "assistant":
        kept.pop()
    return kept


def log_line(answer: Answer, prices: costs.Prices) -> str:
    """Numbers and trusted labels only; latency_ms sums model response metrics.

    Tool names come from the application's registry, not arbitrary model text.
    An unknown stop reason is also replaced with a fixed label.
    """
    stop = answer.stop_reason if answer.stop_reason in {"end_turn", *STOP_NOTES} else "unknown_stop_reason"
    return json.dumps({
        "event": "assistant_turn", "model_id": answer.model_id, "stop_reason": stop, "ok": answer.ok,
        "model_calls": answer.model_calls, "failed_attempts": len(answer.failed_attempts),
        "tool_calls": [f"{c.name if c.name in answer.allowed_tool_names else 'unknown_tool'}:"
                       f"{c.status if c.status in {'success', 'error'} else 'unknown_status'}"
                       for c in answer.calls],
        "input_tokens": answer.usage["inputTokens"], "output_tokens": answer.usage["outputTokens"],
        "latency_ms": answer.latency_ms,
        "cost_usd": str(costs.usage_cost(prices, answer.usage).quantize(costs.Decimal("0.000001"))),
    }, sort_keys=True)


# ------------------------------------------------------------ scripted model
def reply_response(reply: dict) -> dict:
    """One scripted reply -> a Converse response dictionary."""
    tokens_in, tokens_out = reply.get("usage", [0, 0])
    content = []
    if reply.get("text"):
        content.append({"text": reply["text"]})
    for use in reply.get("tools", []):
        content.append({"toolUse": {"toolUseId": use["id"], "name": use["name"], "input": use["input"]}})
    stop = reply.get("stop", "tool_use" if reply.get("tools") else "end_turn")
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
            "usage": {"inputTokens": tokens_in, "outputTokens": tokens_out, "totalTokens": tokens_in + tokens_out},
            "metrics": {"latencyMs": reply.get("latency_ms", 400)}}


def add_replies(stubber, replies: list[dict]) -> None:
    """Queue scripted replies on a Stubber: ``{"error": code}`` or a reply for ``reply_response``."""
    for reply in replies:
        if "error" in reply:
            stubber.add_client_error("converse", reply["error"], reply.get("message", "scripted error"),
                                     reply.get("http", 429))
        else:
            stubber.add_response("converse", reply_response(reply))


def load_script(path: Path = DEMO_SCRIPT) -> list[dict]:
    return json.loads(Path(path).read_text())["turns"]


def run_script(turns: list[dict], prices: costs.Prices, out=print) -> list[Answer]:
    """Run a scripted session against a Stubber and print what happened, turn by turn."""
    from botocore.stub import Stubber

    from offline import install_dummy_aws_env, offline_client

    install_dummy_aws_env()
    client = offline_client("bedrock-runtime")
    bot = Assistant(client, rag.Index.from_folder())
    stubber = Stubber(client)
    for turn in turns:
        add_replies(stubber, turn["model_replies"])
    answers, history = [], []
    with stubber:
        for number, turn in enumerate(turns, start=1):
            answer = bot.ask(turn["user"], history)
            answers.append(answer)
            out(f"--- turn {number} ---")
            out(f"you:       {turn['user']}")
            for attempt, code, wait in answer.failed_attempts:
                out(f"  attempt {attempt} failed with {code}; " +
                    (f"waiting {wait:.3f} s (recorded, not slept)" if wait is not None else "not retried"))
            for call in answer.calls:
                out(f"  tool:    {call.name}({json.dumps(call.input, sort_keys=True)}) -> {call.status}")
                if call.status == "error":
                    out(f"           {call.output}")
            out(f"assistant: {answer.text}")
            if not answer.ok:
                out(f"  NOTE:    {answer.note}")
            out(f"  sources: {answer.sources}")
            out(f"  log:     {log_line(answer, prices)}")
            history = history_for_next_turn(answer) if answer.ok else history
    stubber.assert_no_pending_responses()
    total = {k: sum(a.usage[k] for a in answers) for k in ("inputTokens", "outputTokens")}
    out("--- session ---")
    out(f"model calls: {sum(a.model_calls for a in answers)}; input tokens: {total['inputTokens']}; "
        f"output tokens: {total['outputTokens']}; cost at the dated example prices: "
        f"${costs.usage_cost(prices, total).quantize(costs.Decimal('0.000001'))}")
    return answers


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", default=str(DEMO_SCRIPT), help="JSON file of user turns and scripted model replies")
    a = ap.parse_args(argv)
    print("Scripted run: every model reply below comes from the script file, not from a model. No AWS call is made.")
    run_script(load_script(Path(a.script)), costs.load_prices())
    return 0


if __name__ == "__main__":
    sys.exit(main())
