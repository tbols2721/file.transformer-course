# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Harness H001 workbench: state machines, tools and evidence
#
# Companion to [harness lesson 001](../../prereq/harness/lessons/001_state_machines_tools_and_evidence.md). The notebook follows the lesson's order: a state machine from nothing (a door), the agent loop as a state machine, the course's own runtime, step limits, the duplicate-ID check, tools with schemas, the Python objects, and an evidence log that is replayed and audited. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Change one value, predict the new output, run again.
#
# **No model is called.** Every "model" here is a scripted stand-in: a list of prepared messages handed out one at a time. Nothing uses the network. Every file is written inside one temporary folder, which the last cell removes.

# %% [markdown]
# ## Step 0: imports, the lesson's figure script, and a helper
#
# The lesson's figures are drawn by `code/prereq_steps/figures/fH001.py`; this cell loads that file by its path. `show(draw, ...)` draws one of the lesson's figures, with your settings, into the temporary folder and displays it.
#
# **Say it aloud:** "TMP is a new temporary folder."
#
# **Predict first:** how many figure functions does the lesson's script provide? (The lesson shows seven pictures.)

# %%
import hashlib
import importlib.util
import json
import math
import random
import re
import shutil
import tempfile
from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fH001.py"
spec = importlib.util.spec_from_file_location("fH001", script)
fH001 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fH001)

TMP = Path(tempfile.mkdtemp(prefix="pqH001_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__ + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


names = [n for n in ("door_machine", "agent_loop", "two_tool_trace", "validation_order", "shallow_deep",
                     "log_replay", "step_limit") if hasattr(fH001, n)]
print(len(names), "figure functions:", ", ".join(names))

# %% [markdown]
# **What to notice.** Seven functions, one per picture in the lesson. Each takes `plt` and a file path, and some take settings you can change.

# %% [markdown]
# ## Step 1: a state machine is a table
#
# The door has three states and four legal transitions. `step(state, event)` looks up the row for the pair and refuses a pair with no row, naming the state and the event. The cell runs the events in `events` from the state `start`; after a refusal it keeps the state and carries on.
#
# **Say it aloud:** "in state closed, event lock gives state locked."
#
# **Predict first:** with the default events, write the trace table on paper: state before, event, state after. Which events are refused?

# %%
TRANSITIONS = {
    ("closed", "open"): "open",
    ("open", "close"): "closed",
    ("closed", "lock"): "locked",
    ("locked", "unlock"): "closed",
}


def step(state, event):
    if (state, event) not in TRANSITIONS:
        raise ValueError(f"illegal transition: event {event!r} in state {state!r}")
    return TRANSITIONS[(state, event)]


start = "closed"                                                   # <- edit me
events = ["lock", "open", "unlock", "open", "lock", "close", "lock"]  # <- edit me

state = start
print(f"{'step':<5}{'state before':<14}{'event':<8}state after")
for i, event in enumerate(events, start=1):
    try:
        after = step(state, event)
        print(f"{i:<5}{state:<14}{event:<8}{after}")
        state = after
    except ValueError as error:
        print(f"{i:<5}{state:<14}{event:<8}refused: {error}")
show(fH001.door_machine)

# %% [markdown]
# **What to notice.** With the defaults, `open` in state locked (step 2) and `lock` in state open (step 5) are refused; every other event follows one arrow of the picture. Add an event that is not in the table at all, such as `"kick"`, and check that the refusal names it.

# %% [markdown]
# ## Step 2: the agent loop as a state machine
#
# Four states, six rules R1 to R6. `run_agent(script, M)` runs the loop with a scripted stand-in that hands out the messages in `script`, and prints one row per transition. A tool name that is not registered gives a `tool_error` (rule R6), which goes back to the model; a message whose `type` is unknown is a `bad_message` (R3); the step limit is R4.
#
# **Say it aloud:** "in state running tool, event tool error gives state waiting for model."
#
# **Predict first:** with the default script (the lesson's two-tool conversation), how many rows, model steps and tool calls? Then change the first tool name to `"plus"`: how many rows now, and does the run still end in `done`?

# %%
RULES = {
    ("waiting_for_model", "tool_call"): ("R1", "running_tool"),
    ("waiting_for_model", "final"): ("R2", "done"),
    ("waiting_for_model", "bad_message"): ("R3", "failed"),
    ("waiting_for_model", "step_limit"): ("R4", "failed"),
    ("running_tool", "tool_ok"): ("R5", "waiting_for_model"),
    ("running_tool", "tool_error"): ("R6", "waiting_for_model"),
}
AGENT_TOOLS = {"add": lambda a, b: a + b, "mul": lambda a, b: a * b}


def run_agent(script, M, show_rows=True):
    messages = iter(deepcopy(script))
    state, n, c, pending, rows = "waiting_for_model", 0, 0, None, []
    while state not in ("done", "failed"):
        if state == "waiting_for_model":
            if n == M:
                event, detail = "step_limit", f"{n} model steps used"
            else:
                message = next(messages, {"type": "nothing left in the script"})
                n += 1
                event = message.get("type") if message.get("type") in ("tool_call", "final") else "bad_message"
                pending = message
                detail = str(message.get("name", message.get("text", message.get("type"))))
        else:
            c += 1
            function = AGENT_TOOLS.get(pending["name"])
            if function is None:
                event, detail = "tool_error", f"unknown tool {pending['name']!r}"
            else:
                event, detail = "tool_ok", str(function(**pending["arguments"]))
        rule, after = RULES[(state, event)]
        rows.append((state, event, rule, after, detail))
        state = after
    if show_rows:
        for i, (before, event, rule, after, detail) in enumerate(rows, start=1):
            print(f"{i:<3}{before:<19}{event:<12}{rule:<4}{after:<19}{detail}")
        print("end:", state, "| model steps n =", n, "| tool attempts c =", c)
    return state, n, c


two_tool_script = [                                                                  # <- edit me
    {"type": "tool_call", "id": "c1", "name": "add", "arguments": {"a": 2, "b": 3}},
    {"type": "tool_call", "id": "c2", "name": "mul", "arguments": {"a": 5, "b": 4}},
    {"type": "final", "text": "(2 + 3) * 4 = 20"},
]
M = 6                                                                                # <- edit me
run_agent(two_tool_script, M)
show(fH001.agent_loop)
show(fH001.two_tool_trace)

# %% [markdown]
# **What to notice.** Five rows, R1 R5 R1 R5 R2, three model steps and two tool calls: the lesson's hand trace. Only tool-result values are computed by the tools; operands and final text are prepared constants. The stand-in never reads the results. Set `M = 2` and the third model call never happens: row 5 becomes R4, `step_limit`, and the run ends in `failed` even though the stand-in had a final message ready.

# %% [markdown]
# ## Step 3: the course's own runtime
#
# This cell loads `prereq/harness/projects/01_state_machine/runtime.py` by its path and runs it: once with the demo script, and once with a final message that claims 99. Its `run()` returns a `Run` dataclass with the state, the event list and the two counters.
#
# **Say it aloud:** "run of the scripted model, with max steps six and max tool calls three."
#
# **Predict first:** what state does the false-claim run end in?

# %%
rt_path = Path("..") / ".." / "prereq" / "harness" / "projects" / "01_state_machine" / "runtime.py"
rt_spec = importlib.util.spec_from_file_location("h001_runtime", rt_path)
runtime = importlib.util.module_from_spec(rt_spec)
rt_spec.loader.exec_module(runtime)

claim = "17 + 25 = 99"                                                               # <- edit me
for text in ("The tool returned 42.", claim):
    result = runtime.run(runtime.ScriptedModel([
        {"type": "tool_call", "id": "sum_1", "name": "add", "arguments": {"a": 17, "b": 25}},
        {"type": "final", "text": text},
    ]), "Add 17 and 25 with the arithmetic tool.", max_steps=6, max_tool_calls=3)
    tool_values = [e["value"]["sum"] for e in result.events if e["type"] == "tool_result"]
    print(f"state={result.state:<9} n={result.model_steps} c={result.tool_calls} tool evidence={tool_values} "
          f"answer={result.answer!r}")

# %% [markdown]
# **What to notice.** Both runs end in `finished` with the same tool evidence, 42. The runtime checks the shape of the protocol, not the truth of the answer. Step 11 adds the separate check.

# %% [markdown]
# ## Step 4: a model that never stops, and the two budgets
#
# `NeverStops` asks for one tool with a fresh ID on every call. For this model, with returning callbacks and no cancellation, the loop stops at model step min(M, C + 1). A model that sends a final message earlier can stop earlier.
#
# **Say it aloud:** "the run stops at the minimum of M and C plus one."
#
# **Predict first:** with M = 10 and C = 4, at which model step does the run stop, and why?

# %%
class NeverStops:
    def __init__(self):
        self.calls = 0

    def __call__(self, events):
        self.calls += 1
        return {"type": "tool_call", "id": f"c{self.calls}", "name": "add", "arguments": {"a": 1, "b": 1}}


def loop(model, max_steps, max_tool_calls):
    n = c = 0
    for _ in range(max_steps):
        n += 1
        message = model([])
        if message["type"] == "final":
            return "finished", n, c
        if c >= max_tool_calls:
            return "budget_exhausted: tool calls", n, c
        c += 1
    return "budget_exhausted: model steps", n, c


M_budget, C_budget = 10, 4                                                           # <- edit me
print("stopped:", loop(NeverStops(), M_budget, C_budget), "| predicted stop at model step",
      min(M_budget, C_budget + 1))

# %% [markdown]
# **What to notice.** (`budget_exhausted: tool calls`, 5, 4): four calls accepted, the fifth model step's request refused by the tool budget. Make `C_budget` larger than `M_budget` and the step budget fires first.

# %% [markdown]
# ## Step 5: where the duplicate check sits
#
# Two calls with the same ID. The tool appends to a list, so every run of it is visible. `check_first=True` is the runtime's order; `False` dispatches first and checks afterwards.
#
# **Say it aloud:** "note one is already in U, so the call is refused before dispatch."
#
# **Predict first:** how many effects in each order?

# %%
def dispatch_all(calls, check_first):
    used, effects = set(), []
    for call in calls:
        if not check_first:
            effects.append(call["text"])
        if call["id"] in used:
            continue
        used.add(call["id"])
        if check_first:
            effects.append(call["text"])
    return effects


calls = [{"id": "note_1", "text": "hello"}, {"id": "note_1", "text": "hello"},   # <- edit me
         {"id": "note_2", "text": "bye"}]
for check_first in (True, False):
    print("check first" if check_first else "check after", "->", dispatch_all(calls, check_first))

# %% [markdown]
# **What to notice.** Check first: `['hello', 'bye']`. Check after: `['hello', 'hello', 'bye']`. Both versions *know* about the duplicate; only one prevents it.

# %% [markdown]
# ## Step 6: a tool is a name, a schema and a function
#
# The four checks run in order: name registered, required arguments present, no extra arguments, exact types. Each tool function prints a line when it runs.
#
# **Say it aloud:** "validate, then dispatch."
#
# **Predict first:** for each call in `my_calls`, which check does it fail first, and how many "(running)" lines appear?

# %%
def add(a, b):
    print("    (add is running)")
    return a + b


def mul(a, b):
    print("    (mul is running)")
    return a * b


TOOLS = {"add": {"schema": {"a": int, "b": int}, "function": add},
         "mul": {"schema": {"a": int, "b": int}, "function": mul}}
TYPE_WORDS = {int: "integer", str: "string", bool: "boolean", float: "float"}


def check_call(name, arguments):
    if name not in TOOLS:
        return f"unknown tool {name!r}; available tools: {', '.join(sorted(TOOLS))}"
    schema = TOOLS[name]["schema"]
    for key in schema:
        if key not in arguments:
            return f"tool {name!r}: missing argument {key!r}"
    for key in arguments:
        if key not in schema:
            return f"tool {name!r}: unexpected argument {key!r}"
    for key, kind in schema.items():
        if type(arguments[key]) is not kind:
            got = TYPE_WORDS.get(type(arguments[key]), type(arguments[key]).__name__)
            return f"tool {name!r}: argument {key!r} must be {TYPE_WORDS[kind]}, got {got}"
    return None


def call_tool(name, arguments):
    problem = check_call(name, arguments)
    if problem is not None:
        return {"ok": False, "error": problem}
    return {"ok": True, "value": TOOLS[name]["function"](**arguments)}


my_calls = [("add", {"a": 2, "b": 3}), ("mul", {"a": 2.5, "b": 2}), ("add", {"b": 1}),   # <- edit me
            ("div", {"a": 1, "b": 2}), ("mul", {"a": 3, "b": 4, "scale": 2})]
for name, arguments in my_calls:
    print(f"{name}({arguments}) ->", call_tool(name, arguments))
show(fH001.validation_order)

# %% [markdown]
# **What to notice.** Only one "(running)" line appears, under the first call: only a call that passes all four checks reaches its function. `2.5` fails the exact-type check ("got float"), `{"b": 1}` fails the presence check on `a` (the schema is walked in order), `div` is unknown, and `scale` is an extra argument.

# %% [markdown]
# ## Step 7: the same calls without the checks
#
# The arguments go straight into the function. Watch for calls that "succeed" with a wrong value.
#
# **Say it aloud:** "is-instance of True, int, is true; type of True is int, is false."
#
# **Predict first:** what does `add(a="4", b="2")` return without the checks?

# %%
for name, arguments in [("add", {"a": "4", "b": "2"}), ("mul", {"a": True, "b": 7}),   # <- edit me
                        ("add", {"a": 2, "b": "3"})]:
    function = TOOLS[name]["function"]
    try:
        print(f"{name}({arguments}) -> ok, value {function(**arguments)!r}")
    except Exception as error:
        print(f"{name}({arguments}) -> {type(error).__name__}: {error}")
print("isinstance(True, int):", isinstance(True, int), "| type(True) is int:", type(True) is int)

# %% [markdown]
# **What to notice.** `'42'`: two strings joined, reported as a success. `True * 7` is 7, also a success. The third call starts running and then fails. The checks of step 6 refuse all three before anything runs.

# %% [markdown]
# ## Step 8: the dataclass and the deep copy
#
# A dataclass gets a generated `__init__` and `__repr__` and does not check its annotations. A shallow copy of a list of dictionaries shares the dictionaries; a deep copy does not.
#
# **Say it aloud:** "deep copy of events."
#
# **Predict first:** after changing the text through the shallow copy, what does `events[0]["text"]` print?

# %%
@dataclass
class Run:
    state: str
    model_steps: int


r = Run("running", 0)
r.model_steps = "seven"
print("dataclass accepted:", r)

original_text = "Add 2 and 2."                                                    # <- edit me
events_list = [{"type": "user", "text": original_text}]
shallow = list(events_list)
deep = deepcopy(events_list)
shallow[0]["text"] = "changed through the shallow copy"
deep[0]["text"] = "changed through the deep copy"
print("original now:", events_list[0]["text"])
print("shallow[0] is events_list[0]:", shallow[0] is events_list[0], "| deep[0] is events_list[0]:",
      deep[0] is events_list[0])
show(fH001.shallow_deep, original_text=original_text)

# %% [markdown]
# **What to notice.** The original shows the shallow copy's change; the deep copy's change stayed in its own dictionary. The picture draws the arrows: two lists point at one dictionary.

# %% [markdown]
# ## Step 9: an evidence log, replayed, and claims checked
#
# JSON is a text format for exchanging data; encoding a Python dictionary makes text, not executable instructions. The run is written to `TMP/run.jsonl`, one JSON line per event, in append mode. `replay` checks numbering, an initial user event, event-type order, unique call IDs, and results matching the pending call. It assumes the displayed field shapes; it does not validate tool arguments or budgets, or establish that the records are true. A prefix can end with a call pending. `check_claim` answers SUPPORTED, CONTRADICTED or NO EVIDENCE.
#
# **Say it aloud:** "the log records four for c one."
#
# **Predict first:** with the default claims, which verdicts?

# %%
LOG = TMP / "run.jsonl"
REPLAY_RULES = {("waiting_for_model", "tool_call"): "running_tool",
                ("waiting_for_model", "final"): "done",
                ("running_tool", "tool_result"): "waiting_for_model"}


def write_log(path, script):
    path.unlink(missing_ok=True)
    seq = 0

    def append(event):
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, sort_keys=True) + "\n")

    append({"seq": seq, "type": "user", "text": "task"})
    for message in script:
        seq += 1
        append({"seq": seq, **message})
        if message["type"] == "tool_call":
            seq += 1
            value = AGENT_TOOLS[message["name"]](**message["arguments"])
            append({"seq": seq, "type": "tool_result", "id": message["id"], "value": value})


def replay(path):
    state, results = "waiting_for_model", {}
    used, pending = set(), None
    with open(path, encoding="utf-8") as stream:
        events = [json.loads(line) for line in stream]
    if not events:
        raise ValueError("missing initial user event")
    for expected_seq, event in enumerate(events):
        if event["seq"] != expected_seq:
            raise ValueError(f"sequence gap: expected {expected_seq}, found {event['seq']}")
        kind = event["type"]
        if expected_seq == 0:
            if kind != "user":
                raise ValueError("missing initial user event")
            continue
        if kind == "user":
            raise ValueError("user event must be first and occur once")
        if (state, kind) not in REPLAY_RULES:
            raise ValueError(f"illegal transition at seq {event['seq']}: event {kind!r} in state {state!r}")
        if kind == "tool_call":
            if event["id"] in used:
                raise ValueError(f"duplicate call ID {event['id']!r}")
            used.add(event["id"])
            pending = event["id"]
        if kind == "tool_result":
            if event["id"] != pending:
                raise ValueError(f"result ID {event['id']!r} does not match pending call {pending!r}")
            pending = None
            results[event["id"]] = event["value"]
        state = REPLAY_RULES[(state, kind)]
    return state, results


def check_claim(results, call_id, claimed):
    if call_id not in results:
        return "NO EVIDENCE"
    return "SUPPORTED" if results[call_id] == claimed else f"CONTRADICTED (log: {results[call_id]})"


write_log(LOG, two_tool_script)
print(LOG.read_text(encoding="utf-8"))
state, results = replay(LOG)
print("replayed:", state, results)
claims = [("c1", 5), ("c2", 21), ("c3", 20)]                                       # <- edit me
for call_id, claimed in claims:
    print(f"claim 'call {call_id} returned {claimed}':", check_claim(results, call_id, claimed))
show(fH001.log_replay)

# %% [markdown]
# **What to notice.** The log holds six lines for the two-tool conversation (user, two calls, two results, final). Replay ends in `done` with `{'c1': 5, 'c2': 20}`. The default claims give SUPPORTED, CONTRADICTED (log: 20), NO EVIDENCE.

# %% [markdown]
# ## Step 10: auditing a damaged log with a hash chain
#
# With `use_chain`, the audit checks each link before applying the sequence, ordering and call-ID rules from replay. Each line carries `prev`, the SHA-256 of the line before. Choose a damage: `"none"`, `"delete"`, `"swap"`, `"edit"`, `"edit_final"` or `"truncate"`. The last two demonstrate the missing endpoint check: no later line checks the final fingerprint.
#
# **Say it aloud:** "prev is the fingerprint of the line before this one."
#
# **Predict first:** for `"edit"`, does the audit without the chain notice? With it, at which line?

# %%
def write_chained(path, events):
    previous = ""
    with open(path, "w", encoding="utf-8") as stream:
        for seq, event in enumerate(events):
            line = json.dumps({"seq": seq, "prev": previous, **event}, sort_keys=True)
            stream.write(line + "\n")
            previous = hashlib.sha256(line.encode("utf-8")).hexdigest()


def audit(path, use_chain):
    with open(path, encoding="utf-8") as stream:
        lines = [line.rstrip("\n") for line in stream]
    state, previous = "waiting_for_model", ""
    used, pending = set(), None
    if not lines:
        return "FAIL: missing initial user event"
    for expected, line in enumerate(lines):
        event = json.loads(line)
        if use_chain and event["prev"] != previous:
            return f"FAIL: line {expected} does not continue the line before it (hash mismatch)"
        previous = hashlib.sha256(line.encode("utf-8")).hexdigest()
        if event["seq"] != expected:
            return f"FAIL: sequence gap at line {expected} (found seq {event['seq']})"
        if expected == 0:
            if event["type"] != "user":
                return "FAIL: missing initial user event"
            continue
        if event["type"] == "user":
            return "FAIL: user event must be first and occur once"
        if (state, event["type"]) not in REPLAY_RULES:
            return f"FAIL: illegal transition: event {event['type']!r} in state {state!r}"
        if event["type"] == "tool_call":
            if event["id"] in used:
                return f"FAIL: duplicate call ID {event['id']!r}"
            used.add(event["id"])
            pending = event["id"]
        if event["type"] == "tool_result":
            if event["id"] != pending:
                return f"FAIL: result ID {event['id']!r} does not match pending call {pending!r}"
            pending = None
        state = REPLAY_RULES[(state, event["type"])]
    return f"ok: {len(lines)} lines, final state {state}"


EVENTS = [{"type": "user", "text": "Add 2 and 2."},
          {"type": "tool_call", "id": "c1", "name": "add", "arguments": {"a": 2, "b": 2}},
          {"type": "tool_result", "id": "c1", "value": 4},
          {"type": "final", "text": "The tool returned 4."}]
damage = "edit"                                                                    # <- edit me
CHAIN = TMP / "chained.jsonl"
write_chained(CHAIN, EVENTS)
lines = CHAIN.read_text(encoding="utf-8").splitlines(keepends=True)
if damage == "delete":
    del lines[2]
elif damage == "swap":
    lines[1], lines[2] = lines[2], lines[1]
elif damage == "edit":
    lines[2] = lines[2].replace('"value": 4', '"value": 5')
elif damage == "edit_final":
    lines[-1] = lines[-1].replace("returned 4.", "returned 9.")
elif damage == "truncate":
    lines.pop()
CHAIN.write_text("".join(lines), encoding="utf-8")
print("damage:", damage, "| without chain:", audit(CHAIN, False), "| with chain:", audit(CHAIN, True))

# %% [markdown]
# **What to notice.** An edit keeps the numbering and the transitions legal, so the audit without the chain says ok. The chain catches it at line 3, the line whose `prev` was the fingerprint of the original line 2. Editing the final text passes both audits; truncation also passes but ends in `waiting_for_model`. A trusted final fingerprint stored separately is needed to check the expected endpoint.

# %% [markdown]
# ## Step 11: finished is not succeeded
#
# The evaluator computes the answer itself and compares it with the last integer in the final text. In `r"-?\d+"`, `-?` permits an optional minus sign, `\d` matches a decimal digit (including Unicode digits), and `+` requires one or more such digits.
#
# **Say it aloud:** "the protocol finished; the task failed."
#
# **Predict first:** which of the texts in `finals` pass?

# %%
finals = ["The tool returned 42.", "17 + 25 = 99", "42, not 41", "forty-two"]       # <- edit me
expected = 17 + 25
for text in finals:
    numbers = re.findall(r"-?\d+", text)
    claimed = int(numbers[-1]) if numbers else None
    print(f"{text!r:<26} protocol: finished | claims {claimed} | task: {'PASS' if claimed == expected else 'FAIL'}")

# %% [markdown]
# **What to notice.** "42, not 41" fails and "forty-two" fails: the criterion "last integer in the text" is crude. Writing the criterion, and testing it on such cases, is part of the evaluation.

# %% [markdown]
# ## Step 12: how large should the step limit be? (a plot you can change)
#
# A memoryless stand-in finishes with probability `q` at each step; q here is a probability, not the earlier lifecycle state. A fixed seed repeats the random sequence. On a logarithmic axis equal distances represent equal multiplicative factors. The fraction of runs cut off by the limit M is predicted to be (1 − q)^M. The cell simulates `runs` seeded runs and plots both, then draws the lesson's figure with your q.
#
# **Say it aloud:** "the cut-off fraction is one minus q, to the power M."
#
# **Predict first:** with q = 0.5, what is the smallest M with at most 1% cut off?

# %%
q = 0.5                                                                            # <- edit me
runs = 5000                                                                        # <- edit me
target = 0.01                                                                      # <- edit me
rng = random.Random(1)
needed = []
for _ in range(runs):
    steps = 1
    while rng.random() >= q:
        steps += 1
    needed.append(steps)
Ms = list(range(1, 21))
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.semilogy(Ms, [(1 - q) ** M for M in Ms], color="#0072B2", label="predicted (1 - q)^M")
ax.semilogy(Ms, [max(sum(n > M for n in needed) / runs, 0.5 / runs) for M in Ms], "o", color="#E69F00",
            label=f"simulated, {runs} runs")
ax.axhline(target, color="#777777", linestyle="--", label=f"target {target}")
ax.set_xlabel("step limit M")
ax.set_ylabel("fraction cut off (log scale)")
ax.set_title(f"q = {q}: smallest M meeting the target is {math.ceil(math.log(target) / math.log(1 - q))}")
ax.legend()
plt.show()
show(fH001.step_limit, q=q)

# %% [markdown]
# **What to notice.** For q = 0.5: ln 0.01 / ln 0.5 ≈ 6.64 (two decimal places), so M = 7 (0.5^7 = 0.0078125 ≈ 0.0078, four decimal places). `ln(x)` is the natural logarithm, written `math.log(x)`. Each extra step halves the cut-off fraction, which is why the line is straight on the log axis. Simulated points at the far right are noisy or pinned to the floor `0.5 / runs`, because very few runs are that long.

# %% [markdown]
# ## Try it 1
#
# Add a state `broken` to the door, reachable from any state by the event `kick`, with no way out. Which state is terminal now? Check that `kick` is accepted and that `open` from `broken` is refused.

# %%
door2 = dict(TRANSITIONS)
for s in ("open", "closed", "locked"):
    door2[(s, "kick")] = "broken"
outgoing = {s for s, _ in door2}
all_states = outgoing | set(door2.values())
print("terminal states:", sorted(all_states - outgoing))
print("closed + kick ->", door2[("closed", "kick")], "| ('broken', 'open') in table:", ("broken", "open") in door2)

# %% [markdown]
# **Worked answer.** `broken` has no outgoing row, so it is terminal: the set of all states minus the states that appear on the left of some row. `kick` is accepted from each of the three old states, and `(broken, open)` has no row, so `step` would refuse it.

# %% [markdown]
# ## Try it 2
#
# Trace by hand, then check: the script is an unknown tool `sub`, then `add(a=1, b=1)`, then a final message, with M = 2. How does the run end?

# %%
state_end, n_end, c_end = run_agent([
    {"type": "tool_call", "id": "c1", "name": "sub", "arguments": {"a": 1, "b": 1}},
    {"type": "tool_call", "id": "c2", "name": "add", "arguments": {"a": 1, "b": 1}},
    {"type": "final", "text": "2"},
], M=2)
assert (state_end, n_end, c_end) == ("failed", 2, 2)

# %% [markdown]
# **Worked answer.** Row 1: R1 (n = 1). Row 2: `sub` is unknown, R6 (c = 1). Row 3: R1 (n = 2). Row 4: add gives 2, R5 (c = 2). Row 5: n = 2 equals M, so R4 fires before the third model call: `failed`. The final message was never asked for. Two model steps were not enough for a script that needs three.

# %% [markdown]
# ## Try it 3
#
# Write the message the model should receive for `add(a=2)` and for `add(a=2, b=3, c=4)`, then confirm with `check_call`.

# %%
for arguments in ({"a": 2}, {"a": 2, "b": 3, "c": 4}):
    print(arguments, "->", check_call("add", arguments))

# %% [markdown]
# **Worked answer.** "tool 'add': missing argument 'b'" and "tool 'add': unexpected argument 'c'". Each names the tool and the argument, so the model can correct exactly that part. The lesson's longer version also lists the expected arguments.

# %% [markdown]
# ## Try it 4
#
# The edited log of step 10 replays to `done`. Show that a claim check against the *edited* log calls "c1 returned 5" SUPPORTED, and say why that does not make the claim true.

# %%
write_chained(CHAIN, EVENTS)
edited = CHAIN.read_text(encoding="utf-8").replace('"value": 4', '"value": 5')
CHAIN.write_text(edited, encoding="utf-8")
edited_results = {e["id"]: e["value"] for e in map(json.loads, edited.splitlines()) if e["type"] == "tool_result"}
print("against the edited log:", check_claim(edited_results, "c1", 5), "| hash audit:", audit(CHAIN, True))

# %% [markdown]
# **Worked answer.** SUPPORTED, because the claim is checked against what the log says, and the log now says 5. The hash audit fails, which tells us the log was changed after it was written. Replay and claim checks establish consistency with the log; the chain checks the interior edit here. It does not detect a changed final record, suffix removal, or recomputed links without a trusted endpoint stored separately.

# %% [markdown]
# ## Try it 5
#
# Count, by enumeration, the scripts of 1 to 4 tool calls with IDs from {x, y, z} (then a final message, M = 6, C = 3) that end in each state with the runtime's order of checks. `product("xyz", repeat=length)` lists ordered tuples with repetition: `(x, y)` and `(y, x)` differ, and `(x, x)` is allowed. Each position has three choices, giving `3**length` scripts of that length. The outer loop collects lengths 1 through 4. Predict first: how many scripts, and how many finish?

# %%
def end_state(ids, M=6, C=3):
    used = set()
    for message in (list(ids) + ["FINAL"])[:M]:
        if message == "FINAL":
            return "finished"
        if message in used:
            return "protocol_error"
        if len(used) >= C:
            return "budget_exhausted"
        used.add(message)
    return "budget_exhausted"


counts = {}
all_scripts = [ids for length in range(1, 5) for ids in product("xyz", repeat=length)]
for ids in all_scripts:
    counts[end_state(ids)] = counts.get(end_state(ids), 0) + 1
print(len(all_scripts), "scripts:", dict(sorted(counts.items())))

# %% [markdown]
# **Worked answer.** 3 + 9 + 27 + 81 = 120 scripts. Finished: distinct IDs and at most three calls, 3 + 3·2 + 3·2·1 = 15. With only three IDs, a fourth new ID is impossible, so the tool budget never fires: the other 105 scripts repeat an ID and end in `protocol_error`.

# %% [markdown]
# ## Clean up
#
# The cell removes the temporary folder.
#
# **Say it aloud:** "remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/harness/lessons/001_state_machines_tools_and_evidence.md) and work its "More practice, fully worked" section on paper.
