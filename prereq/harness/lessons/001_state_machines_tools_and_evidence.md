# 001 Build the control loop around a model

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is followed by a "Step by step" part that slows it down: how to say each rule aloud, how to think about it, a trace by hand with no step skipped, the same thing in Python line by line, and a picture. This part of the course is about programs, not formulas, so "by hand" here means a **trace**: a table with one row per step that shows the state before the step, the event that arrives, the rule that fires, and the state after. You fill in the table on paper first; then a program prints the same table, and you compare. Every "model" in this layer is a small scripted stand-in (a Python list of prepared messages handed out one at a time). No snippet calls a real language model or uses the network. Run every snippet yourself: each is a complete program that runs alone in an empty folder.

## Prerequisites

Use the mathematics course's [functions](../../lessons/01_foundations/008_functions_coordinates_and_lines.md), [logic](../../lessons/02_algebra/009_sets_intervals_and_logic.md), and [induction](../../lessons/02_algebra/010_proofs_and_counterexamples.md). For the implementation use Python [collections](../../lessons/04_python/033_collections_mutation_and_copying.md), [function contracts](../../lessons/04_python/034_functions_scope_and_contracts.md), and [errors/tests](../../lessons/04_python/035_errors_modules_and_testing.md). The code also uses an ordinary class with a callable method and a dataclass, explained below.

No knowledge of a provider API or transformer is needed for this first control-flow lab. The [neural-network program](../../research/neural_networks/README.md) and later LLM lessons explain where real model messages come from. Here, a scripted substitute lets us examine the controller without uncertain model output.

## Learning goals

Separate model messages from tool authority and task evidence. Define a small message language, implement a bounded control loop, correlate tool results, classify failure states, preserve an event history, and test cancellation and duplicate calls. Explain why protocol completion does not establish task success.

## Mental model

A harness is a coordinator. It passes context to a model, receives a proposed message, checks its structure, chooses an allowed action, records the result, and repeats. A model message is data until the controller interprets it. The controller is itself ordinary software with bugs and limits; invoking a model does not make its file or process operations trustworthy automatically.

```text
user task -> model adapter -> message validation -> final message
                                  |
                               tool call
                                  |
                          policy and dispatcher
                                  |
                             tool result
                                  |
                       event history -> next model step
```

The first lab replaces the model adapter with a scripted sequence and the tool layer with integer addition. That simplification isolates protocol reasoning. It cannot demonstrate whether an actual model chooses good tools, resists misleading content, or solves an unfamiliar task.

## Speaking the language

In the vocabulary below, **idempotent** means that repeating the same operation has the same effect on the relevant state as performing it once. A call ID alone does not enforce that property. Lesson [002](002_persistence_retries_and_idempotency.md) teaches how a tool can enforce it.

- **Model:** the component that proposes messages. In the test, it is a Python callable returning prepared dictionaries; later it will be an adapter to a real inference service or local model.
- **Harness/runtime:** the software controlling the conversation and tools. It has a lifecycle, state, limits, and error handling independent of the model's prose.
- **Protocol:** agreed message shapes and ordering rules. “The object has a type field” is a structural rule; “every accepted call gets one result with the same ID” is an ordering rule.
- **Schema:** a definition of permitted structure and values. The lab enforces its schema directly instead of installing a validation library.
- **Dispatcher:** code mapping an accepted tool name to an implementation. A string that looks like a Python function name is not automatically callable.
- **Call ID:** a label linking one request to its result. It is not a permission token and does not by itself make execution idempotent.
- **Budget:** an upper bound on a defined quantity. A limit of six model steps is not a six-second timeout or a token limit.
- **Cancellation:** a request to stop. Cooperative cancellation is observed at explicit checkpoints; it does not forcibly interrupt a running function.
- **Test double:** a controlled substitute for a component in a test. The scripted model is a test double, not a trained neural network.
- **Evidence:** observations supporting a claim. A final sentence saying “done” is an observation of what the model said, not proof that a task's requirements hold.

Say `tool_result(id="sum_1", value={"sum":42})` as “the result correlated with call sum underscore one reports a sum of forty-two.” State the source of that value: the arithmetic tool, not an inferred fact about every part of the user task.

**JSON before the first use.** JSON (JavaScript Object Notation) is a text format for exchanging data. For example, `{"type": "final", "text": "done"}` is JSON text describing a message with two named fields. It is data, not an instruction to run code. Python dictionaries can represent such messages in memory; encoding them as JSON produces text. Lesson [036](../../lessons/04_python/036_files_and_data_validation.md) teaches this conversion; the evidence section below uses it. The official [Python JSON documentation](https://docs.python.org/3.13/library/json.html) calls JSON a "lightweight data interchange format".

## Define the state before the loop

Let the controller state be `(q,E,n,c,U)`. Here q is the lifecycle state; E is the ordered list of events; n is the count of model calls attempted; c is the count of accepted tool attempts; and U is the set of call IDs already accepted. M is the model-step budget and C is the tool-call budget.

The initial state has q=running, one user event, n=c=0, and U empty. A step checks cancellation, increments n, calls the model with a copy of E, validates its message, then checks cancellation again. A final message ends the loop with q=finished. A tool request is rejected before execution if its ID is already in U or c has reached C. Otherwise, record the request, add its ID to U, increment c, dispatch, and record one result.

The terminal states are finished, protocol_error, model_error, cancelled, and budget_exhausted. Terminal means the current invocation returns; it does not automatically mean successful work. A tool argument error is a result within the conversation, so the model could repair the request on a later step. A malformed protocol message stops this particular teaching runtime. Those are explicit design choices, not universal provider requirements. Cancellation-callback exceptions propagate to the caller; a zero-step run exhausts its budget without checking cancellation. The validator accepts constructed Python objects, while JSON is used only to display the demo record. A real transport decoder is still to build.

### Step by step: states, events and transitions, then the agent loop as a state machine

The section above writes the controller's state as a tuple `(q,E,n,c,U)` and describes, in prose, what each step does to it. That is a **state machine** described in words. This part builds a state machine from nothing, on a smaller example first (a door), then draws the agent loop as one, traces a two-tool conversation through it by hand, and finally traces the lesson's own tuple `(q,E,n,c,U)` through the demo run.

#### Idea 1: a state machine is a table

Four words first.

- A **state** is a name for the situation a system is in, chosen so that it tells you everything you need to decide what may happen next. A door is `closed`, `open` or `locked`.
- An **event** is something that arrives from outside and asks for a change: `open`, `close`, `lock`, `unlock`.
- A **transition** is one rule of the form "in state S, event X moves the system to state T". It is written `(S, X) -> T`.
- A **state machine** is a fixed set of states, a fixed set of events, and a table of transitions. A pair `(S, X)` that has no row in the table is an **illegal transition**: the machine refuses it.

**Say it aloud.** Read `("closed", "lock") -> "locked"` as "in state closed, event lock gives state locked". By meaning: "a closed door that receives a lock request becomes a locked door." Read `step(state, event)` as "step of state and event": the function that looks up the row for that pair and returns the next state. Do not say "the door locks itself"; nothing happens in a state machine until an event arrives. And do not read a missing row as "nothing happens". A missing row means "this request is wrong in this state", and the machine must say so.

**How to think about it.** The questions to ask, in order, for any state machine:

1. *What are the states?* Write them as a list. Here: closed, open, locked. A good test: could two situations with the same state name need different handling? If so, the states are too coarse.
2. *What are the events?* open, close, lock, unlock.
3. *For each pair (state, event), what happens?* Three states times four events is twelve pairs. Four have a row. The other eight are illegal. Writing all twelve forces you to decide each one instead of forgetting it.
4. *Which states end the machine?* A state with no outgoing row is **terminal**. The door has none: every state has at least one legal event. The agent loop below has two.
5. *What is the smallest example?* One event: closed + open gives open.
6. *What is the table NOT saying?* It says nothing about how long a transition takes, who sent the event, or whether the physical door obeyed. It describes what the program will accept.

**By hand, every step.** Write the table on paper first. One row per legal pair:

| state before | event | state after |
| --- | --- | --- |
| closed | open | open |
| open | close | closed |
| closed | lock | locked |
| locked | unlock | closed |

Now trace the events `lock, unlock, open, close`, starting from `closed`. One row per event; the "rule" column names the table row used.

| step | state before | event | rule that fires | state after |
| --- | --- | --- | --- | --- |
| 1 | closed | lock | row 3: (closed, lock) -> locked | locked |
| 2 | locked | unlock | row 4: (locked, unlock) -> closed | closed |
| 3 | closed | open | row 1: (closed, open) -> open | open |
| 4 | open | close | row 2: (open, close) -> closed | closed |

Then three requests that have no row:

1. State locked, event open. Look for the row (locked, open). There is none. Refuse, and name both: "event open in state locked".
2. State open, event lock. No row (open, lock). Refuse.
3. State closed, event kick. `kick` is not an event of this machine at all, so no row can contain it. Refuse.

Check by a different route: count. Every legal step in the trace above used a different row, and the trace ended where it began (closed), which is right for the sequence lock, unlock, open, close: each event was undone by the next one.

**In Python, line by line.** The table becomes a dictionary (lesson [033](../../lessons/04_python/033_collections_mutation_and_copying.md)) whose keys are `(state, event)` tuples and whose values are next states.

<!-- run:H001-01 -->
```python
# A state machine for a door, written as a table: (state, event) -> next state.
TRANSITIONS = {
    ("closed", "open"):   "open",
    ("open",   "close"):  "closed",
    ("closed", "lock"):   "locked",
    ("locked", "unlock"): "closed",
}

def step(state, event):
    """Return the next state, or raise ValueError naming the state and the event."""
    key = (state, event)
    if key not in TRANSITIONS:
        raise ValueError(f"illegal transition: event {event!r} in state {state!r}")
    return TRANSITIONS[key]

print("the table, one row per legal transition:")
for (state, event), after in TRANSITIONS.items():
    print(f"  {state:<7} + {event:<7} -> {after}")

state = "closed"
for event in ["lock", "unlock", "open", "close"]:
    after = step(state, event)
    print(f"{state:<7} --{event}--> {after}")
    state = after

for state, event in [("locked", "open"), ("open", "lock"), ("closed", "kick")]:
    try:
        step(state, event)
    except ValueError as error:
        print("refused:", error)
print("states that appear:", sorted({s for s, _ in TRANSITIONS} | set(TRANSITIONS.values())))
```
<!-- out:H001-01 -->
```text
the table, one row per legal transition:
  closed  + open    -> open
  open    + close   -> closed
  closed  + lock    -> locked
  locked  + unlock  -> closed
closed  --lock--> locked
locked  --unlock--> closed
closed  --open--> open
open    --close--> closed
refused: illegal transition: event 'open' in state 'locked'
refused: illegal transition: event 'lock' in state 'open'
refused: illegal transition: event 'kick' in state 'closed'
states that appear: ['closed', 'locked', 'open']
```

1. `TRANSITIONS = { ... }` builds the table. Each entry `("closed", "open"): "open"` has a tuple of two strings as its key and one string as its value. Say: "the key closed-and-open maps to open". After this statement `TRANSITIONS` holds four entries. The name is in capitals by convention, to say that the program never changes it.
2. `def step(state, event):` defines the function. Nothing runs yet.
3. Inside `step`, `key = (state, event)` builds the pair to look up. Say: "key is the tuple state, event".
4. `if key not in TRANSITIONS:` asks whether the table has a row for that pair. `in` on a dictionary tests its keys. Say: "if the key is not one of the table's keys".
5. `raise ValueError(f"...")` refuses. The message names the event and the state, so that whoever reads it knows which request failed and where. `{event!r}` inserts the event with its quotation marks (the `!r` asks for `repr`), so `'kick'` is visibly a string.
6. `return TRANSITIONS[key]` looks up the next state. This line runs only when the key exists, so the lookup cannot fail.
7. The first loop, `for (state, event), after in TRANSITIONS.items():`, walks the table. `items()` gives `(key, value)` pairs; the pattern `(state, event), after` unpacks the key tuple into two names at once. `{state:<7}` pads the text on the right to width 7 so the columns line up. The output prints the four rows of the paper table.
8. `state = "closed"` sets the starting state. The second loop sends four events. For each, `after = step(state, event)` computes the next state, the `print` shows the arrow, and `state = after` moves on. The four printed arrows are the four rows of the hand trace.
9. The third loop sends three requests that have no row. Each `step(...)` raises, the `except ValueError as error:` clause catches it (lesson [035](../../lessons/04_python/035_errors_modules_and_testing.md)), and the message is printed. Read the three `refused:` lines: each names the event and the state.
10. The last line collects every state named anywhere in the table. Iterating over `TRANSITIONS` yields its keys, each a `(state, event)` tuple. `for s, _ in TRANSITIONS` unpacks each tuple: `s` holds the state; `_` is an ordinary variable whose name conventionally says its value (the event here) is not used. `{s for s, _ in TRANSITIONS}` collects the states into a set, removing repeats. `set(TRANSITIONS.values())` collects the next states into another set. The set-union operator `|` keeps anything in either set. Finally `sorted(...)` returns their alphabetical list: three states.

**Picture.** Look first at the three boxes: they are the three states. Each solid blue arrow is one row of the table, labelled with its event, pointing from the state before to the state after. Count them: four arrows, four rows. Then look at the three dashed grey lines that end in an X. Each is a request with no row (open while locked, lock while open, and kick drawn from closed; kick is refused in every state), and the X says that `step` refuses it. Solid against dashed, and the word "refused", carry the same information as the colours. Conclude: the diagram and the table are the same object drawn two ways, and anything that is not an arrow is refused, not ignored.

![Three boxes labelled open, closed and locked; blue arrows labelled close, open, lock and unlock connect them; three dashed grey lines ending in X mark the refused requests open-while-locked, lock-while-open and kick](../../figures/H001_door_machine.png)

**Common mistake.** Writing the lookup with `dict.get` so that an illegal event cannot raise. There are two versions of this mistake, and both are quiet.

<!-- run:H001-02 -->
```python
TRANSITIONS = {("closed", "open"): "open", ("open", "close"): "closed",
               ("closed", "lock"): "locked", ("locked", "unlock"): "closed"}

def step_quiet(state, event):
    return TRANSITIONS.get((state, event), state)     # WRONG: an illegal event leaves the state as it was

def step_none(state, event):
    return TRANSITIONS.get((state, event))            # WRONG: an illegal event gives None

state = "locked"
for event in ["open", "open", "unlock"]:
    state = step_quiet(state, event)
    print("quiet version: after", repr(event), "the state is", repr(state))

state = "locked"
for event in ["open", "unlock"]:
    state = step_none(state, event)
    print("None version:  after", repr(event), "the state is", repr(state))
```
<!-- out:H001-02 -->
```text
quiet version: after 'open' the state is 'locked'
quiet version: after 'open' the state is 'locked'
quiet version: after 'unlock' the state is 'closed'
None version:  after 'open' the state is None
None version:  after 'unlock' the state is None
```

`d.get(key, default)` returns `default` when the key is missing, and `d.get(key)` returns `None`. In the quiet version the request "open a locked door" is dropped twice and nothing records that it was ever made; whoever sent it believes the door is open. In the None version the state becomes `None`, which is not a state of this machine, and the next legal event (`unlock`) is then also lost, far from the line that caused it. How to notice: a state machine whose `step` never raises, or a state variable that can hold a value outside the list of states. The repair is the version in the snippet before: test `key not in TRANSITIONS` and raise an error that names the state and the event.

#### Idea 2: the agent loop is a state machine

Now the same tool applied to the harness. Simplify the lesson's lifecycle state q to four states:

- `waiting_for_model`: the harness is about to ask the model for its next message.
- `running_tool`: the model asked for a tool; the harness is running it.
- `done`: the model gave a final message. Terminal.
- `failed`: the run stopped without a final message. Terminal. The lesson's runtime splits this into four named states (protocol_error, model_error, cancelled, budget_exhausted); here they are one, so that the picture stays small.

Six events, and six rules, named R1 to R6 so that a trace can cite them:

| rule | state before | event | state after |
| --- | --- | --- | --- |
| R1 | waiting_for_model | tool_call (the model asks for a tool) | running_tool |
| R2 | waiting_for_model | final (the model gives its answer) | done |
| R3 | waiting_for_model | bad_message (the model's message has the wrong shape) | failed |
| R4 | waiting_for_model | step_limit (M model steps already used) | failed |
| R5 | running_tool | tool_ok (the tool returned a value) | waiting_for_model |
| R6 | running_tool | tool_error (the tool refused the call) | waiting_for_model |

**Say it aloud.** Read R6 as "in state running tool, event tool error gives state waiting for model". By meaning: "a tool that refuses a call does not end the run; the refusal is recorded as a result, and the model can get another turn if the remaining budget and cancellation checks allow it." Read R4 as "in state waiting for model, event step limit gives state failed": "when the harness has already asked the model M times, it does not ask again; it stops." Do not say "the agent decided to stop" for R4. The model decides nothing here; the harness's counter decides.

**How to think about it.**

1. *What kind of object is the loop?* A state machine with two terminal states. Every run is a path through the diagram that starts at `waiting_for_model` and ends at `done` or `failed`, or (without R4) might never end.
2. *Who produces each event?* tool_call, final and bad_message come from the model's message, after the harness classifies it. tool_ok and tool_error come from the tool layer. step_limit comes from the harness's own counter. Knowing the producer of each event is the same as knowing whom to believe about it.
3. *What is fixed and what varies?* The table is fixed. The path varies with the model's messages.
4. *What would break it?* A path that can return to `waiting_for_model` forever. R1 followed by R5, over and over, is such a cycle. Only R4 cuts it. That is why the step limit is a rule of the machine and not an afterthought.
5. *What is it NOT saying?* `done` means the model sent a final message. It does not mean the answer is correct. The lesson's worked examples return to this.

**Picture.** Look first at the two boxes on the top row: the loop lives between them. Arrow R1 goes right (the model asks for a tool) and arrow R5 comes back (the tool's result is recorded). The dashed orange arc R6 also comes back: a tool error returns to the model too. Then look down: three arrows leave `waiting_for_model` for the two terminal boxes at the bottom, R2 to `done` and the dashed R3 and dotted R4 to `failed`. The terminal boxes are hatched and labelled "terminal": no arrow leaves them. Conclude: the only way out of the top row is through a model message (R2, R3) or the step limit (R4), and the only way to guarantee an exit is R4.

![The agent loop: boxes waiting_for_model and running_tool on top joined by arrows R1, R5 and a dashed arc R6; below, done and failed boxes reached by R2, R3 and R4](../../figures/H001_agent_loop.png)

**By hand, every step.** Trace a two-tool conversation. The task is "compute (2 + 3) × 4". There are two tools, `add(a, b)` and `mul(a, b)`. The scripted stand-in for the model holds three prepared messages, handed out in order, whatever the transcript says:

1. a tool call with ID `c1`: `add(a=2, b=3)`;
2. a tool call with ID `c2`: `mul(a=5, b=4)`;
3. a final message: `(2 + 3) * 4 = 20`.

The step limit is M = 6. Start: state `waiting_for_model`, model steps n = 0, tool calls c = 0.

| row | state before | event | rule that fires | state after | counters after |
| --- | --- | --- | --- | --- | --- |
| 1 | waiting_for_model | n = 0 < 6, so ask the model; it returns tool_call c1 add(a=2, b=3) | R1 | running_tool | n = 1, c = 0 |
| 2 | running_tool | add(2, 3) = 2 + 3 = 5; tool_ok | R5 | waiting_for_model | n = 1, c = 1 |
| 3 | waiting_for_model | n = 1 < 6, ask; tool_call c2 mul(a=5, b=4) | R1 | running_tool | n = 2, c = 1 |
| 4 | running_tool | mul(5, 4) = 5 × 4 = 20; tool_ok | R5 | waiting_for_model | n = 2, c = 2 |
| 5 | waiting_for_model | n = 2 < 6, ask; final "(2 + 3) * 4 = 20" | R2 | done | n = 3, c = 2 |

Step 6: the state is `done`, which is terminal, so the loop stops. Totals: three model steps, two tool calls. Check by a different route: each model message moved the machine once from `waiting_for_model` (rows 1, 3, 5: three messages, n = 3), and each tool call added one R5 row (rows 2 and 4: c = 2). The row count is n + c = 5.

**In Python, line by line.** The program prints the same five rows.

<!-- run:H001-03 -->
```python
# The agent loop as a state machine. The "model" is a scripted stand-in: a list of
# prepared messages handed out one per call. No language model is involved.
RULES = {
    ("waiting_for_model", "tool_call"):   ("R1", "running_tool"),
    ("waiting_for_model", "final"):       ("R2", "done"),
    ("waiting_for_model", "bad_message"): ("R3", "failed"),
    ("waiting_for_model", "step_limit"):  ("R4", "failed"),
    ("running_tool",      "tool_ok"):     ("R5", "waiting_for_model"),
    ("running_tool",      "tool_error"):  ("R6", "waiting_for_model"),
}
TERMINAL = {"done", "failed"}
TOOLS = {"add": lambda a, b: a + b, "mul": lambda a, b: a * b}

def step(state, event):
    if (state, event) not in RULES:
        raise ValueError(f"illegal transition: event {event!r} in state {state!r}")
    return RULES[(state, event)]

script = iter([
    {"type": "tool_call", "id": "c1", "name": "add", "arguments": {"a": 2, "b": 3}},
    {"type": "tool_call", "id": "c2", "name": "mul", "arguments": {"a": 5, "b": 4}},
    {"type": "final", "text": "(2 + 3) * 4 = 20"},
])

state, model_steps, tool_calls, max_steps = "waiting_for_model", 0, 0, 6
pending = None
row = 0
print(f"{'row':<4}{'state before':<19}{'event':<12}{'rule':<6}{'state after':<19}detail")
while state not in TERMINAL:
    if state == "waiting_for_model":
        if model_steps == max_steps:
            event, detail = "step_limit", f"{model_steps} model steps used"
        else:
            message = next(script)
            model_steps += 1
            event = message["type"] if message.get("type") in ("tool_call", "final") else "bad_message"
            if event == "tool_call":
                pending = message
                detail = f"{message['id']}: {message['name']}{message['arguments']}"
            else:
                detail = repr(message.get("text"))
    else:  # running_tool
        tool_calls += 1  # count every accepted attempt, including an unknown tool
        function = TOOLS.get(pending["name"])
        if function is None:
            event, detail = "tool_error", f"{pending['id']}: unknown tool"
        else:
            value = function(**pending["arguments"])
            event, detail = "tool_ok", f"{pending['id']} -> {value}"
    rule, after = step(state, event)
    row += 1
    print(f"{row:<4}{state:<19}{event:<12}{rule:<6}{after:<19}{detail}")
    state = after
print("final state:", state, "| model steps:", model_steps, "| tool calls:", tool_calls)
```
<!-- out:H001-03 -->
```text
row state before       event       rule  state after        detail
1   waiting_for_model  tool_call   R1    running_tool       c1: add{'a': 2, 'b': 3}
2   running_tool       tool_ok     R5    waiting_for_model  c1 -> 5
3   waiting_for_model  tool_call   R1    running_tool       c2: mul{'a': 5, 'b': 4}
4   running_tool       tool_ok     R5    waiting_for_model  c2 -> 20
5   waiting_for_model  final       R2    done               '(2 + 3) * 4 = 20'
final state: done | model steps: 3 | tool calls: 2
```

1. `RULES` is the six-row table. Each value is a pair `(rule name, state after)`, so that `step` can report which rule fired.
2. `TERMINAL = {"done", "failed"}` is a set: the states that end the loop.
3. `TOOLS` maps a tool's name to a function. `lambda a, b: a + b` is a function with no name that takes `a` and `b` and returns their sum (an anonymous function; the lesson's section on Python objects returns to `lambda`). Say: "add maps to the function of a and b that returns a plus b".
4. `step(state, event)` is the door's `step` again, now returning the pair `(rule, after)`.
5. `script = iter([...])` is the scripted stand-in for the model. `iter` turns the list into an **iterator**, an object that hands out one item each time `next` is called on it and remembers its place. It does not read the conversation; it hands out the three messages in order.
6. The line `state, model_steps, tool_calls, max_steps = ...` binds four names at once: the start state, both counters at zero, and the limit M = 6. `pending` will hold the tool call being run; `row` counts printed rows.
7. `while state not in TERMINAL:` runs one row per pass until the state is done or failed. Say: "while the state is not terminal".
8. In `waiting_for_model`, the first test `if model_steps == max_steps:` is rule R4's condition. It is checked before the model is asked. With six allowed steps and three needed, it never fires in this run.
9. Otherwise `message = next(script)` asks the stand-in for its next message and `model_steps += 1` counts the step. The next line classifies the message into an event: the message's `type` if it is one of the two known types, otherwise `bad_message`. `message.get("type")` returns `None` instead of raising when the key is missing, which here is exactly what is wanted: a message with no type is a bad message, not a crash.
10. For a tool call the message is kept in `pending`, and `detail` describes it for the printed row.
11. In `running_tool`, `tool_calls += 1` counts the accepted attempt before checking the name, so an unknown tool consumes one unit too. `TOOLS.get(pending["name"])` finds the function, or `None` for an unknown name (event tool_error, rule R6). `function(**pending["arguments"])` calls it: `**` unpacks the dictionary `{"a": 2, "b": 3}` into the keyword arguments `a=2, b=3`. The result is 5 in row 2 and 20 in row 4.
12. `rule, after = step(state, event)` applies the table; the `print` writes the row; `state = after` moves on.
13. The output shows the five rows of the hand trace in the same order, with the same rules (R1, R5, R1, R5, R2), and the totals three model steps and two tool calls.

**Picture.** The figure draws the same trace as three vertical lanes: the scripted model on the left, the harness in the middle, the tools on the right. Read it from top to bottom. Each solid arrow is one row of the trace, numbered as in the table; the dotted grey arrows are the harness calling a tool. The column on the far right gives the rule that fired and the state after each row. The tool-result values 5 and 20 are computed by the tools, on arrows that start in the tools lane. The request operands and final text are prepared constants in the script. Their agreement with the tool results does not show that the stand-in used those results: it never reads them. The harness is the only lane that talks to both.

![Three lanes, scripted model, harness and tools; five numbered arrows show tool_call c1, tool_ok 5, tool_call c2, tool_ok 20 and the final message, with the rule and state after each row in a right-hand column](../../figures/H001_two_tool_trace.png)

#### Idea 3: the lesson's state (q, E, n, c, U), traced through the demo

The section's state has five parts. Read `(q,E,n,c,U)` aloud as "q, E, n, c, U" and by meaning as "the lifecycle state, the event list, the number of model calls attempted, the number of tool attempts accepted, and the set of call IDs already accepted". q is a string, E a list of dictionaries, n and c integers, U a set of strings. M and C are not part of the state: they are the fixed limits the run was started with.

**Say it aloud.** "n is at most M" for `n ≤ M`: "the run never asks the model more often than its step budget allows". "sum_1 is in U": "a call with the ID sum_1 has already been accepted in this run".

**How to think about it.** Which parts can only grow? E only gets appended to; n and c only increase; U only gets new members. q changes once, from running to a terminal state, and then the function returns. A state whose parts only grow gives you a free check: if you see a smaller n later in a log, something is wrong with the log.

**By hand, every step.** The demo: the script is a tool call `sum_1` = add(a=17, b=25), then a final message. M = 6, C = 3. E starts with the user event, so `len(E) = 1`.

| step | what happens | rule in the section's text | q | n | c | U | len(E) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | initial state | "q=running, one user event, n=c=0, and U empty" | running | 0 | 0 | {} | 1 |
| 1 | model called | "increments n, calls the model" | running | 1 | 0 | {} | 1 |
| 2 | sum_1 not in U and c = 0 < 3, so accept | "record the request, add its ID to U, increment c, dispatch, and record one result" | running | 1 | 1 | {sum_1} | 3 |
| 3 | model called | "increments n" | running | 2 | 1 | {sum_1} | 3 |
| 4 | final message | "A final message ends the loop with q=finished" | finished | 2 | 1 | {sum_1} | 4 |

Step 2 adds two events (the request and its result), so `len(E)` goes from 1 to 3; step 4 adds the final message. Check against the original worked solution 1: "The first model step gives n=1; accepting sum_1 gives c=1 and U containing sum_1 ... The second model step gives n=2 and q=finished". The table agrees.

Two more by hand, from the original exercise 2. With M = 0 the loop body never runs: n = 0, no model call, no tool, q = budget_exhausted. With M = 6 and C = 0: step 1 calls the model (n = 1); it returns the tool call; `c < C` is `0 < 0`, false, so the call is refused before dispatch and q = budget_exhausted. If instead the script's first message were a final message, the run would finish with n = 1 and c = 0: no tool attempt is needed.

**In Python, line by line.** A shortened copy of `run()` from [runtime.py](../projects/01_state_machine/runtime.py), with the same order of checks, prints the state after every change. (It leaves out cancellation and message validation, which the next sections take up.)

<!-- run:H001-04 -->
```python
# The controller state (q, E, n, c, U) of the lesson's runtime, printed after every change.
# A shortened copy of run() in harness/projects/01_state_machine/runtime.py: the same order of
# checks, without cancellation and without message validation. The model is a scripted stand-in.
def run(script, M, C):
    q, E, n, c, U = "running", [{"type": "user", "text": "Add 17 and 25."}], 0, 0, set()
    model = iter(script)

    def report(where):
        print(f"  {where:<30} q={q:<16} n={n} c={c} U={sorted(U)} len(E)={len(E)}")

    def stop(state, where):
        nonlocal q
        q = state
        E.append({"type": "stopped", "state": state})
        report(where)

    report("initial state")
    for _ in range(M):
        n += 1
        message = next(model)
        report(f"model step {n} returned")
        if message["type"] == "final":
            E.append(message)
            q = "finished"
            report("final message recorded")
            return
        if message["id"] in U:
            return stop("protocol_error", "duplicate ID refused")
        if c >= C:
            return stop("budget_exhausted", "tool budget refused call")
        U.add(message["id"])
        E.append(message)
        c += 1
        args = message["arguments"]
        E.append({"type": "tool_result", "id": message["id"], "value": args["a"] + args["b"]})
        report("call accepted, result recorded")
    stop("budget_exhausted", "model-step budget used up")

demo = [{"type": "tool_call", "id": "sum_1", "name": "add", "arguments": {"a": 17, "b": 25}},
        {"type": "final", "text": "The tool returned 42."}]
for M, C in [(6, 3), (0, 3), (6, 0)]:
    print(f"M={M}, C={C}:")
    run(demo, M, C)
print("M=6, C=0, a script that answers at once:")
run([{"type": "final", "text": "42"}], 6, 0)
```
<!-- out:H001-04 -->
```text
M=6, C=3:
  initial state                  q=running          n=0 c=0 U=[] len(E)=1
  model step 1 returned          q=running          n=1 c=0 U=[] len(E)=1
  call accepted, result recorded q=running          n=1 c=1 U=['sum_1'] len(E)=3
  model step 2 returned          q=running          n=2 c=1 U=['sum_1'] len(E)=3
  final message recorded         q=finished         n=2 c=1 U=['sum_1'] len(E)=4
M=0, C=3:
  initial state                  q=running          n=0 c=0 U=[] len(E)=1
  model-step budget used up      q=budget_exhausted n=0 c=0 U=[] len(E)=2
M=6, C=0:
  initial state                  q=running          n=0 c=0 U=[] len(E)=1
  model step 1 returned          q=running          n=1 c=0 U=[] len(E)=1
  tool budget refused call       q=budget_exhausted n=1 c=0 U=[] len(E)=2
M=6, C=0, a script that answers at once:
  initial state                  q=running          n=0 c=0 U=[] len(E)=1
  model step 1 returned          q=running          n=1 c=0 U=[] len(E)=1
  final message recorded         q=finished         n=1 c=0 U=[] len(E)=2
```

1. The first line of `run` binds all five parts of the state at once, exactly as the section's text gives the initial state.
2. `report(where)` is a function defined inside `run`; it can read `q`, `n`, `c`, `U` and `E` because they are names of the enclosing function (lesson [034](../../lessons/04_python/034_functions_scope_and_contracts.md)). `sorted(U)` turns the set into a list in a fixed order, so the printed output is the same on every run.
3. `stop(state, where)` sets q to a terminal state, appends a `stopped` event (the runtime's `stop` does the same), and reports. `nonlocal q` is needed because `stop` *assigns* to `q`: without it, Python would make a new local name `q` inside `stop` and the outer `q` would not change. Reading needs no declaration; assigning does.
4. `for _ in range(M):` runs the body at most M times. `_` is the conventional name for a loop variable that is not used.
5. Inside: `n += 1` before the model call, as in the text ("increments n, calls the model"). Then the three checks in the runtime's order: final message, duplicate ID, tool budget. Only after all three does the call get accepted: `U.add`, append the request, `c += 1`, append one result.
6. If the loop finishes all M passes without returning, the last line stops with budget_exhausted.
7. The output's first block is the hand-trace table row for row. The M = 0 block has no model step at all. The M = 6, C = 0 block shows the refusal after one model call. In the stopped runs `len(E)` is 2 because of the `stopped` event. The last block finishes with c = 0.

I ran the real `runtime.py` on the same four cases on 2026-12-08: it returned the states finished, budget_exhausted, budget_exhausted, finished, with (n, c) = (2, 1), (0, 0), (1, 0), (1, 0) and 4, 2, 2, 2 events, the same as this copy.

**Why a researcher cares.** Every agent framework is this loop. The ReAct agent of [chapter 35, section 35.10](../../../tutorial/35_reasoning_agents_rag_moe.md) is the function `react(question, step_fn, tools, max_steps=6)` in [`code/19_moe_rag_agents.py`](../../../code/19_moe_rag_agents.py) (lines 944 to 963): it asks the model for text, parses an `Action:`, runs a tool, appends an `Observation:`, and stops at `finish[...]` or after `max_steps`. In the states of this section, a parsed action is R1, the observation is R5, `finish` is R2, an unparsable step is fed back as an error observation (a choice closer to R6 than to R3), and `max_steps` is R4. When an agent paper reports a success rate, the denominator includes runs that ended by R4; a change that makes the model loop more can lower the score without making a single answer worse, and you can only tell by counting how each run ended. The state machine is how you count.

## Prove scoped bounds

Assume every model callback, cancellation callback, and tool call returns or raises in finite time. The outer loop runs at most M iterations. Each iteration increments n once, so induction gives `0 ≤ n ≤ M`. Before an accepted tool attempt, the code checks `c < C`; incrementing gives `c ≤ C`. No other path increments c. Thus `0 ≤ c ≤ C` is preserved.

For call correlation, assume the invariant that all previous accepted IDs are in U and each accepted request has one result. Check membership before accepting a new call. A new ID is inserted exactly once, and this implementation's synchronous dispatch appends exactly one result whether the tool succeeds or returns its modeled validation error. Therefore repeated IDs cannot cause a second dispatch in this run.

These proofs depend on the actual transition order. They do not prove a wall-clock deadline: a single model callback could hang forever before the next cancellation check. They also do not cover interpreter termination between request and result. Durable recovery requires a journal and side-effect semantics, which later stages add.

### Step by step: why every loop needs a step limit, the two counting proofs, and where the duplicate check sits

**A correction to the text above.** "Each iteration increments n once" needs a cancellation exception. The runtime checks cancellation before the increment. Each pass increments n at most once: zero times if that first check cancels, once otherwise. After k entered passes, `0 ≤ n ≤ k ≤ M`, so the stated bound still holds. Running with `cancelled=lambda: True` returned state `cancelled`, n = 0 and c = 0 on the first pass.

The section proves three things: n never exceeds M, c never exceeds C, and a repeated call ID never causes a second dispatch. This part first shows what happens without the limit, then slows each proof down to one step per line, and then shows, by running both orders, why the position of the duplicate check matters.

#### Idea 1: a model that never stops

**Say it aloud.** "max steps equals six" for `max_steps=6`: "the loop body runs at most six times, so the model is asked at most six times." Do not say "the run takes at most six seconds". The original text warns about this: a step budget counts model calls, not time.

**How to think about it.**

1. *What decides when the loop ends?* Only messages the model sends (a final message) and limits the harness sets. The harness cannot make the model send a final message.
2. *What is the smallest example of a run that never ends?* A model that answers every call with one more tool call. Each tool call succeeds, R5 returns to `waiting_for_model`, R1 fires again, forever.
3. *Is that example realistic?* Yes. A real model can repeat a search that returns nothing useful, or alternate between two tools. Chapter 35 reports, from the ReAct paper's error analysis, reasoning errors "including loops that repeat earlier thoughts" ([section 35.10](../../../tutorial/35_reasoning_agents_rag_moe.md)).
4. *Which limit fires first?* For this never-stopping model, each step requests one tool with a fresh ID; every callback returns, and there is no cancellation or protocol error. The model-step limit M fires after M model calls. The tool-call limit C fires on request C + 1. Under those assumptions the run stops at model step min(M, C + 1). A model that sends a final message sooner stops sooner: `StopsAfter(1)` below with M = 6 and C = 3 finishes at n = 2, c = 1, rather than reaching min(6, 4) = 4.

**By hand, every step.** The model asks for a tool on every call. Compute where the run stops.

1. M = 6, C = 100. The tool limit would fire at model step C + 1 = 101. The step limit fires after model step 6. min(6, 101) = 6. Six model steps, six tool calls (every step's call was accepted, since 6 < 100). State: budget exhausted (model steps).
2. M = 6, C = 3. Steps 1, 2, 3: each call accepted, c becomes 1, 2, 3. Step 4: n = 4; the check `c >= C` is `3 >= 3`, true; refuse. min(6, 3 + 1) = 4. Four model steps, three tool calls. State: budget exhausted (tool calls).
3. M = 0, C = 3. `range(0)` is empty; the body never runs. Zero model steps, zero tool calls.
4. No model-step limit, but C = 1,000,000,000. The demonstration keeps the tool-call budget. Its watchdog stops the run at 10,000 model steps and accepted requests. Without the watchdog, the tool-budget check would stop it at model step C + 1 = 1,000,000,001: n increments before the request is refused, while c stays at C. The same code with C = 3 and no watchdog stops at n = 4, c = 3. A truly unbounded version would have to remove both budgets; this demonstration does not do that.

**In Python, line by line.** The first part runs the four cases above and the small C = 3 version without a watchdog. The second part checks the bounds n ≤ M and c ≤ C on every pair of small budgets and nine scripted behaviours, as a test of the proof (not a replacement for it).

<!-- run:H001-05 -->
```python
import itertools

class NeverStops:
    """Scripted stand-in for a model: every call asks for one more tool call, with a new ID."""
    def __init__(self):
        self.calls = 0
    def __call__(self, events):
        self.calls += 1
        return {"type": "tool_call", "id": f"c{self.calls}", "name": "add", "arguments": {"a": 1, "b": 1}}

def loop(model, max_steps, max_tool_calls, watchdog=None):
    n = c = 0
    events = []
    steps = range(max_steps) if max_steps is not None else itertools.count()
    for _ in steps:
        if watchdog is not None and n == watchdog:
            return "pulled the plug (demo watchdog)", n, c
        n += 1
        message = model(events)
        if message["type"] == "final":
            return "finished", n, c
        if c >= max_tool_calls:
            return "budget_exhausted: tool calls", n, c
        c += 1
        events.append(message)
    return "budget_exhausted: model steps", n, c

print("no step limit:   ", loop(NeverStops(), None, 10**9, watchdog=10_000))
print("M=6,  C=100:     ", loop(NeverStops(), 6, 100))
print("M=6,  C=3:       ", loop(NeverStops(), 6, 3))
print("M=0,  C=3:       ", loop(NeverStops(), 0, 3))
print("no step limit, C=3, no watchdog:", loop(NeverStops(), None, 3))

# Check the two bounds n <= M and c <= C on every pair of small budgets.
class StopsAfter:
    """Scripted stand-in: asks for k tool calls, then gives a final message."""
    def __init__(self, k):
        self.k, self.calls = k, 0
    def __call__(self, events):
        self.calls += 1
        if self.calls > self.k:
            return {"type": "final", "text": "done"}
        return {"type": "tool_call", "id": f"c{self.calls}", "name": "add", "arguments": {"a": 1, "b": 1}}

runs = violations = 0
outcomes = {}
for M in range(8):
    for C in range(8):
        for make in [NeverStops] + [lambda k=k: StopsAfter(k) for k in range(8)]:
            state, n, c = loop(make(), M, C)
            runs += 1
            violations += not (0 <= n <= M and 0 <= c <= C)
            outcomes[state] = outcomes.get(state, 0) + 1
print("runs checked:", runs, "| bound violations:", violations)
for state in sorted(outcomes):
    print(f"  {state:<30} {outcomes[state]}")
```
<!-- out:H001-05 -->
```text
no step limit:    ('pulled the plug (demo watchdog)', 10000, 10000)
M=6,  C=100:      ('budget_exhausted: model steps', 6, 6)
M=6,  C=3:        ('budget_exhausted: tool calls', 4, 3)
M=0,  C=3:        ('budget_exhausted: model steps', 0, 0)
no step limit, C=3, no watchdog: ('budget_exhausted: tool calls', 4, 3)
runs checked: 576 | bound violations: 0
  budget_exhausted: model steps  240
  budget_exhausted: tool calls   168
  finished                       168
```

1. `class NeverStops:` defines the stand-in. `__init__` sets a counter to zero. `__call__` makes an instance callable like a function (the section on Python objects explains this); each call adds one to the counter and returns a tool call whose ID is `c1`, `c2`, ... so that IDs never repeat. The `f"c{self.calls}"` is an f-string: the value of `self.calls` is inserted after the letter c.
2. `def loop(...)` is the controller, reduced to its counters. `n = c = 0` binds both names to zero.
3. `steps = range(max_steps) if max_steps is not None else itertools.count()` chooses what the `for` loop walks over. `range(6)` has six items. `itertools.count()` counts 0, 1, 2, ... without end: that is "no step limit". Say: "steps is range of max steps, unless max steps is None, in which case it is an endless count."
4. The watchdog test returns as soon as n reaches the watchdog value. It exists only so that the demonstration finishes; it plays the part of a person pressing Ctrl-C.
5. The rest of the body is the runtime's order: count the step, call the model, check for a final message, check the tool budget, accept.
6. The first output line: with no model-step limit and C = 1,000,000,000, the watchdog stopped the loop at 10,000 steps and 10,000 accepted tool requests. The next three lines are the three hand calculations: (6, 6), (4, 3), (0, 0), with the reason that ended each. The fifth line removes the watchdog and uses C = 3: the internal tool budget stops the run at (4, 3).
7. In the second part, `make` runs over nine ways to build a stand-in: `NeverStops`, and `StopsAfter(k)` for k from 0 to 7. The odd-looking `lambda k=k: StopsAfter(k)` freezes the current value of k into each lambda (without `k=k`, all eight lambdas would see the last k, 7).
8. `violations += not (0 <= n <= M and 0 <= c <= C)` adds 1 when a bound fails (`not` of a true condition is `False`, which counts as 0; `True` counts as 1).
9. Output: 8 × 8 × 9 = 576 runs, no violations, and every run ended in one of the three ways. A test over 576 cases supports the proof; the proof is what covers every M and C.

**Picture.** The figure belongs to the investigation at the end of this lesson, and it answers the question "how large should M be?". The horizontal axis is the step limit M. The vertical axis, on a logarithmic scale (equal vertical distances multiply the value by the same factor), is the fraction of runs that the limit cuts off, for a stand-in model that gives its final answer with probability 0.3 at each step. The blue line is the prediction; the orange dots are a seeded simulation: a random-number generator starts from a fixed seed, so the same program repeats the same sequence. The investigation below shows how. Look at the straight line: on a log scale a straight line means each extra step multiplies the cut-off fraction by the same number, 0.7. Find where the line crosses the dashed 1% line: between M = 12 and M = 13. Conclude: a step limit is a trade-off you can compute. Too small cuts off runs that would have finished; no limit lets a looping run go on forever.

![Fraction of runs stopped by the step limit against M from 1 to 16 on a log scale; the predicted line 0.7 to the power M and simulated dots agree and cross the 1 percent line near M equals 13](../../figures/H001_step_limit.png)

#### Idea 2: the counting proofs, one step per line

**Say it aloud.** `0 ≤ c ≤ C` reads "zero is less than or equal to c, which is less than or equal to capital C". By meaning: "the number of accepted tool attempts is never negative and never above the tool budget." An **invariant** is a statement about the state that is true at the start and that no transition can make false; so it is true in every state the run ever reaches.

**How to think about it.** A proof by induction over the steps of a program has the same three parts every time (lesson [010](../../lessons/02_algebra/010_proofs_and_counterexamples.md) on induction): (1) the statement is true in the initial state; (2) for every transition, if it is true before, it is true after; (3) so it is true after any number of transitions. The work is in (2): you must list *every* line that changes the quantity. If you miss one line, the proof is wrong.

**By hand, every step.** The tool-budget invariant `0 ≤ c ≤ C`.

1. What is to be shown: in every state the run reaches, 0 ≤ c ≤ C.
2. What may be assumed: C is an integer with 0 ≤ C (the runtime refuses other budgets: "budgets must be integers from zero through 100"); the only line that changes c is `result.tool_calls += 1`.
3. Base case. The initial state has c = 0. Since C ≥ 0, 0 ≤ 0 ≤ C. True. (Uses the assumption C ≥ 0.)
4. Transitions that do not change c: the model call, the final-message branch, every refusal, and the stops. Each leaves c as it was, so 0 ≤ c ≤ C stays true.
5. The one transition that changes c: it runs only after the check `if result.tool_calls >= max_tool_calls:` did *not* stop the run. So immediately before the increment, `c >= C` is false, which means c < C.
6. c and C are integers, so c < C means c ≤ C − 1. (Rule: between two integers, "less than" is "less than or equal to one less".)
7. After the increment the new value is c + 1 ≤ (C − 1) + 1 = C. And c + 1 > c ≥ 0. So 0 ≤ c + 1 ≤ C. True after.
8. Conclusion by induction over the steps: 0 ≤ c ≤ C in every reached state.

Where each hypothesis was used: C ≥ 0 in step 3; "the only increment is after the check" in steps 4 and 5; integers in step 6. Drop the integer assumption and step 6 fails: with C = 2.5, c = 2 passes the check `2 >= 2.5` (false), and the increment gives c = 3 > 2.5. That is one reason the runtime insists `type(budget) is int`.

The step-budget bound `n ≤ M` has the same shape, with the `for` loop doing the checking: `range(M)` hands out exactly M values, and n is incremented at most once per pass. An early cancellation returns before that increment. After k entered passes, n ≤ k ≤ M. In the simplified snippet above, which omits cancellation, n = k. Check by a different route: the 576 runs above found no violation of either bound.

#### Idea 3: the duplicate check must come before the effect

**Say it aloud.** "sum_1 is already in U, so the call is refused before dispatch." By meaning: "this run has already accepted a call with that label; a second call with the same label is a protocol violation, and nothing is executed for it."

**How to think about it.** The question is not "is the duplicate detected?" but "is it detected *before anything happens*?". A check placed after the dispatch still detects the duplicate, and the effect has already happened twice. For a pure tool like `add` that is harmless; for a tool that sends a message or moves money, it is the bug. Lesson [002](002_persistence_retries_and_idempotency.md) builds on exactly this point.

**By hand, every step.** Two calls with the same ID `note_1`. The tool appends a line to a list, so each run of it is visible.

Check before dispatch:

| step | state before | event | rule | effects after |
| --- | --- | --- | --- | --- |
| 1 | U = {} | call note_1 | note_1 not in U: add to U, dispatch | ["hello"] |
| 2 | U = {note_1} | call note_1 | note_1 in U: refuse, no dispatch | ["hello"] |

Check after dispatch:

| step | state before | event | rule | effects after |
| --- | --- | --- | --- | --- |
| 1 | U = {} | call note_1 | dispatch; then note_1 not in U: add | ["hello"] |
| 2 | U = {note_1} | call note_1 | dispatch; then note_1 in U: report duplicate | ["hello", "hello"] |

**In Python, line by line.**

<!-- run:H001-06 -->
```python
# Where the duplicate-ID check sits decides whether a repeated call runs twice.
# The tool has a visible effect: it appends a line to a list called `effects`.
calls = [
    {"id": "note_1", "name": "send_note", "arguments": {"text": "hello"}},
    {"id": "note_1", "name": "send_note", "arguments": {"text": "hello"}},   # the same ID again
]

def send_note(arguments, effects):
    effects.append(arguments["text"])
    return {"sent": len(effects)}

def check_before(calls):
    used, effects, log = set(), [], []
    for call in calls:
        if call["id"] in used:                           # 1. check
            log.append(f"{call['id']}: refused before dispatch (duplicate ID)")
            continue
        used.add(call["id"])                             # 2. record
        result = send_note(call["arguments"], effects)   # 3. dispatch
        log.append(f"{call['id']}: dispatched -> {result}")
    return effects, log

def check_after(calls):
    used, effects, log = set(), [], []
    for call in calls:
        result = send_note(call["arguments"], effects)   # 1. dispatch
        if call["id"] in used:                           # 2. check, too late
            log.append(f"{call['id']}: duplicate noticed AFTER dispatch -> {result}")
            continue
        used.add(call["id"])
        log.append(f"{call['id']}: dispatched -> {result}")
    return effects, log

for version in (check_before, check_after):
    effects, log = version(calls)
    print(version.__name__)
    for line in log:
        print("  ", line)
    print("   effects that happened:", effects, "| count:", len(effects))
```
<!-- out:H001-06 -->
```text
check_before
   note_1: dispatched -> {'sent': 1}
   note_1: refused before dispatch (duplicate ID)
   effects that happened: ['hello'] | count: 1
check_after
   note_1: dispatched -> {'sent': 1}
   note_1: duplicate noticed AFTER dispatch -> {'sent': 2}
   effects that happened: ['hello', 'hello'] | count: 2
```

1. `calls` holds two identical tool calls, as a model might send by mistake.
2. `send_note` is the tool. Its effect is `effects.append(...)`; it returns how many notes have been sent so far.
3. `check_before` keeps `used` (the set U), the list of effects, and a log of what it did. For each call it checks membership first; `continue` skips the rest of the loop body for a refused call. Only then does it record and dispatch.
4. `check_after` dispatches first and checks second. The check still finds the duplicate, and the log line says so, but `send_note` has already run.
5. `version.__name__` is the name a function was defined with, so the output says which version produced each block.
6. Output: the first version has one effect, the second has two (`{'sent': 2}`). Both "noticed" the duplicate. Only one prevented it.

**Common mistake.** Believing that a check that *detects* a problem also *prevents* it. The repair is to ask, for every check, "what has already happened by the time this line runs?", and to move the check before the first line with an effect. The original worked solution 3 says the same: "Ordering is part of the invariant, not an implementation detail that can be moved freely."

## Write a small data language

The runtime accepts two exact object shapes. A final message has `type` and `text`. A tool call has `type`, `id`, `name`, and `arguments`. Extra keys are rejected rather than silently ignored. IDs use a bounded ASCII label grammar. `re.fullmatch` requires the entire string to match its pattern: `[A-Za-z0-9_-]{1,32}` means one through 32 characters selected from uppercase/lowercase ASCII letters, digits, underscore, and hyphen. This recognizes labels rather than executing their content. Arguments are a small flat map with bounded text or integers; nested containers and booleans are rejected.

Python makes bool a subclass of int, so `isinstance(True, int)` would admit it. This teaching contract deliberately uses `type(value) is int` where plain integer input is required. Integer magnitude is bounded before dispatch. The addition tool separately requires exactly a and b, both integers. Protocol validation and tool validation answer different questions: is this a valid message, and is this a valid request for this particular operation?

There is no `eval`, shell-source construction, or automatic import by name. The exact registered name `add` selects one pure function. A tool request named `shell` receives an unknown-tool result. Future filesystem or command tools will need authority checks and real OS enforcement; this pure tool does not establish those boundaries for them.

### Step by step: a tool is a name, a schema and a function, and the arguments are checked first

The section describes two layers of checking: the protocol (is this a valid message?) and the tool (is this a valid request for this operation?). Only protocol-accepted calls reach the tool layer in the full runtime. For example, `True` as an argument stops that runtime during protocol validation; the stand-alone tool checker below also refuses it, but represents its own refusal as an error result. This part builds the tool layer from nothing: what a tool is as data, the order of the checks, each kind of bad call produced for real and turned into a message the model can act on, what goes wrong without the checks, and the ID grammar.

#### Idea 1: three parts, and the order of the checks

A **tool**, for a harness, is three things:

1. a **name**, the string the model writes to ask for it (`"add"`);
2. an **argument schema**, a description of which arguments are allowed and what type each must have (`a` must be an integer, `b` must be an integer, nothing else);
3. a **function**, the Python code that does the work.

**Say it aloud.** Read `{"schema": {"a": int, "b": int}, "function": add}` as "schema: a is int, b is int; function: add". By meaning: "this tool accepts exactly two arguments named a and b, both plain integers, and runs `add` on them." Read the rule as "validate, then dispatch": first check the arguments against the schema, and only if every check passes, call the function. Do not say "the function checks its arguments"; in this design the function never sees a bad call.

**How to think about it.**

1. *Who wrote the arguments?* The model. A model's output is text produced by a statistical process, so treat every argument as untrusted input, like a line of a CSV file from an unknown source (lesson [036](../../lessons/04_python/036_files_and_data_validation.md)).
2. *Why check before the function, not inside it?* Because a function can have an effect before it fails. Checking first means a bad call has no effect at all.
3. *In what order?* From the coarsest question to the finest. Is the name registered? (Without a tool there is no schema to check against.) Is every required argument present? Is there an argument the schema does not list? Does every value have the exact type? Each check may assume the earlier ones passed: the type check may index `arguments[key]` safely because the presence check ran first.
4. *What does a refusal look like?* Not a crash. A result `{"ok": False, "error": message}` that goes back to the model (rule R6 of the agent loop), so that the model can send a corrected call on its next step. The message must therefore name what was wrong and what is expected.
5. *What is it NOT saying?* A call that passes every check is well-formed. It may still be the wrong call for the task (adding when the task asked for a product).

The extra-argument check is what the JSON Schema standard calls `"additionalProperties": false`: "no additional properties will be allowed" ([Understanding JSON Schema, object reference](https://json-schema.org/understanding-json-schema/reference/object)). Real model interfaces describe tools with JSON Schema; the `Tool` class in [`code/cloud/enterprise/app/bedrock_app.py`](../../../code/cloud/enterprise/app/bedrock_app.py) (lines 110 to 121) holds exactly the three parts of this section: `name`, `input_schema` and `func` (plus a `description` for the model to read).

**By hand, every step.** Push six calls through the four checks. Write, for each call, the first check it fails.

| call | name registered? | required present? | no extras? | exact types? | outcome |
| --- | --- | --- | --- | --- | --- |
| add(a=2, b=3) | yes | yes | yes | yes | run add: 2 + 3 = 5 |
| shell(command='ls') | **no** | – | – | – | unknown tool |
| add(a=2) | yes | **no**: b missing | – | – | missing argument b |
| add(a=2, b='3') | yes | yes | yes | **no**: '3' is a string | wrong type for b |
| add(a=2, b=3, c=4) | yes | yes | **no**: c not in schema | – | unexpected argument c |
| mul(a=True, b=3) | yes | yes | yes | **no**: True is a bool | wrong type for a |

A dash means the check is never reached. Only the first row runs a function. Check by a different route: count the function runs. One "running" line should appear in the program's output, for the first call only.

**In Python, line by line.** Each tool function prints a line when it runs, so the output shows which calls reached a function.

<!-- run:H001-07 -->
```python
# A tool is three things: a name, an argument schema, and a function.
# The arguments are checked against the schema BEFORE the function runs.
def add(a, b):
    print("    (add is running)")
    return a + b

def mul(a, b):
    print("    (mul is running)")
    return a * b

TOOLS = {
    "add": {"schema": {"a": int, "b": int}, "function": add},
    "mul": {"schema": {"a": int, "b": int}, "function": mul},
}
TYPE_WORDS = {int: "integer", str: "string", bool: "boolean", float: "float"}

def check_call(name, arguments):
    """Return None if the call may run, or a message the model could act on."""
    if name not in TOOLS:
        return f"unknown tool {name!r}; available tools: {', '.join(sorted(TOOLS))}"
    schema = TOOLS[name]["schema"]
    expected = ", ".join(f"{key} ({TYPE_WORDS[kind]})" for key, kind in schema.items())
    for key in schema:
        if key not in arguments:
            return f"tool {name!r}: missing argument {key!r}; expected {expected}"
    for key in arguments:
        if key not in schema:
            return f"tool {name!r}: unexpected argument {key!r}; expected {expected}"
    for key, kind in schema.items():
        value = arguments[key]
        if type(value) is not kind:
            got = TYPE_WORDS.get(type(value), type(value).__name__)
            return (f"tool {name!r}: argument {key!r} must be {TYPE_WORDS[kind]}, "
                    f"got {got} {value!r}")
    return None

def call_tool(name, arguments):
    problem = check_call(name, arguments)
    if problem is not None:
        return {"ok": False, "error": problem}
    return {"ok": True, "value": TOOLS[name]"function" (not included in public edition)}

cases = [
    ("good call",        "add",   {"a": 2, "b": 3}),
    ("unknown tool",     "shell", {"command": "ls"}),
    ("missing argument", "add",   {"a": 2}),
    ("wrong type",       "add",   {"a": 2, "b": "3"}),
    ("extra argument",   "add",   {"a": 2, "b": 3, "c": 4}),
    ("boolean as int",   "mul",   {"a": True, "b": 3}),
]
for label, name, arguments in cases:
    print(f"{label}: {name}({arguments})")
    print("   ->", call_tool(name, arguments))
```
<!-- out:H001-07 -->
```text
good call: add({'a': 2, 'b': 3})
    (add is running)
   -> {'ok': True, 'value': 5}
unknown tool: shell({'command': 'ls'})
   -> {'ok': False, 'error': "unknown tool 'shell'; available tools: add, mul"}
missing argument: add({'a': 2})
   -> {'ok': False, 'error': "tool 'add': missing argument 'b'; expected a (integer), b (integer)"}
wrong type: add({'a': 2, 'b': '3'})
   -> {'ok': False, 'error': "tool 'add': argument 'b' must be integer, got string '3'"}
extra argument: add({'a': 2, 'b': 3, 'c': 4})
   -> {'ok': False, 'error': "tool 'add': unexpected argument 'c'; expected a (integer), b (integer)"}
boolean as int: mul({'a': True, 'b': 3})
   -> {'ok': False, 'error': "tool 'mul': argument 'a' must be integer, got boolean True"}
```

1. `add` and `mul` are the functions. Each prints a marker line, so that you can see in the output whether it ran.
2. `TOOLS` is the registry: name → (schema, function). In the schema the values are the type objects `int` themselves, not strings. Say: "add's schema maps a to the type int and b to the type int".
3. `TYPE_WORDS` turns a type object into a word for the message (`int` → "integer").
4. `check_call` performs the four checks in order and returns at the first failure. `name not in TOOLS` is check 1; the message lists the available tools, sorted, so the model can pick a real one. `', '.join(...)` puts a comma and a space between the names.
5. `expected` is built once: `"a (integer), b (integer)"`. It is appended to the missing and extra messages, so the model sees the full contract.
6. `for key in schema: if key not in arguments` is check 2. `for key in arguments: if key not in schema` is check 3. Reading the two lines side by side: the first walks the schema and looks in the arguments; the second walks the arguments and looks in the schema.
7. The type check, `type(value) is not kind`, compares the exact type. Idea 3 below explains why `isinstance` would be wrong here.
8. `call_tool` is the dispatcher: refuse with the message, or call the function with `**arguments`.
9. Output: "(add is running)" appears once, under the good call. Each bad call gets a refusal that names the tool, the argument and the expected contract. Compare the outcomes with the hand table: they agree row for row.

**Picture.** Read the figure from left to right along the top row: four check boxes joined by "yes" arrows, ending in the hatched box "run the function". Each check box has a dashed "no" arrow down to the bad call that leaves at that check. The wrong-type exit holds two calls: a string where an integer is needed, and `True`. Conclude: a call can reach the function only along the top row, and a bad call leaves at the *first* check it fails, so the order of the checks decides which message the model receives.

![Four check boxes in a row, name registered, required arguments present, no extra arguments, exact types, then run the function; dashed no-arrows lead down to the four kinds of bad call](../../figures/H001_validation_order.png)

#### Idea 2: what happens without the checks

**Common mistake.** Passing the model's arguments straight to the function and catching whatever exception comes out. It looks equivalent. Run it.

<!-- run:H001-08 -->
```python
# The same tools with NO schema check: the arguments go straight into the function.
def add(a, b):
    print("    (add is running)")
    return a + b

def mul(a, b):
    print("    (mul is running)")
    return a * b

TOOLS = {"add": add, "mul": mul}

def call_unchecked(name, arguments):
    try:
        return {"ok": True, "value": TOOLSname (not included in public edition)}
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}

for name, arguments in [("shell", {"command": "ls"}), ("add", {"a": 2}), ("add", {"a": 2, "b": "3"}),
                        ("add", {"a": "2", "b": "3"}), ("add", {"a": 2, "b": 3, "c": 4}),
                        ("mul", {"a": True, "b": 3})]:
    print(f"{name}({arguments})")
    print("   ->", call_unchecked(name, arguments))
print("isinstance(True, int):", isinstance(True, int), "| type(True) is int:", type(True) is int,
      "| True + 2 =", True + 2)
```
<!-- out:H001-08 -->
```text
shell({'command': 'ls'})
   -> {'ok': False, 'error': "KeyError: 'shell'"}
add({'a': 2})
   -> {'ok': False, 'error': "TypeError: add() missing 1 required positional argument: 'b'"}
add({'a': 2, 'b': '3'})
    (add is running)
   -> {'ok': False, 'error': "TypeError: unsupported operand type(s) for +: 'int' and 'str'"}
add({'a': '2', 'b': '3'})
    (add is running)
   -> {'ok': True, 'value': '23'}
add({'a': 2, 'b': 3, 'c': 4})
   -> {'ok': False, 'error': "TypeError: add() got an unexpected keyword argument 'c'"}
mul({'a': True, 'b': 3})
    (mul is running)
   -> {'ok': True, 'value': 3}
isinstance(True, int): True | type(True) is int: False | True + 2 = 3
```

Read the output line by line.

1. `shell`: `KeyError: 'shell'`. The model learns that something called `'shell'` was a missing key. It does not learn which tools exist.
2. `add(a=2)`: Python's own message, "missing 1 required positional argument: 'b'". Usable, but it talks about Python's positional arguments, not the tool's contract.
3. `add(a=2, b='3')`: "(add is running)" appears, *then* the error. The function started before it failed. For `add` nothing was changed; for a tool with an effect, the effect could happen before the failure.
4. `add(a='2', b='3')`: no error at all. `'2' + '3'` joins two strings, `'23'`, and the result is reported as a success. This is the worst row: a wrong answer with `ok: True`.
5. `add(a=2, b=3, c=4)`: "got an unexpected keyword argument 'c'". Usable.
6. `mul(a=True, b=3)`: no error. `True * 3` is 3, reported as a success.

How to notice: any dispatcher that calls the function before checking, or that relies on exceptions to find bad input. The repair is the checker of the previous snippet: four explicit checks, before the call, each producing a message written for the model.

#### Idea 3: why `type(value) is int` and not `isinstance`

**Say it aloud.** `isinstance(True, int)` is "is-instance of True, int": "is True an int or an instance of a subclass of int?". `type(True) is int` is "type of True is int": "is the exact type of True the class int itself?".

**How to think about it.** The Python documentation says: "The `bool` class is a subclass of `int`" ([built-in functions, `bool`](https://docs.python.org/3.13/library/functions.html#bool)), and `isinstance` returns True for "an instance of the classinfo argument, or of a (direct, indirect, or virtual) subclass thereof" ([`isinstance`](https://docs.python.org/3.13/library/functions.html#isinstance)). So `isinstance(True, int)` is True, and arithmetic accepts `True` as 1. The last line of the snippet above printed `isinstance(True, int): True | type(True) is int: False | True + 2 = 3`. A model that writes `true` in JSON means a truth value, not the number one. The contract wants plain integers, so it compares the exact type.

**By hand, every step.**

1. `type(True)` is `bool`. (Rule: the type of a truth value is `bool`.)
2. `bool is int`: two different class objects, so False. The exact-type check refuses `True`.
3. `isinstance(True, int)`: `bool` is a subclass of `int`, so True. An `isinstance` check would accept it.
4. `True + 2`: `True` behaves as 1 in arithmetic, 1 + 2 = 3. Nothing would warn you.

#### Idea 4: the ID grammar and `re.fullmatch`

**Say it aloud.** `[A-Za-z0-9_-]{1,32}` reads "from 1 to 32 characters, each chosen from capital A to Z, small a to z, digits 0 to 9, underscore, or hyphen". By meaning: "a short label made only of ASCII letters, digits, underscore and hyphen". `re.fullmatch(pattern, label)` reads "does the whole label match the pattern?".

**How to think about it.** The Python documentation distinguishes the two functions: `re.match` succeeds "If zero or more characters at the beginning of *string* match", while `re.fullmatch` succeeds "If the whole *string* matches" ([re module](https://docs.python.org/3.13/library/re.html)). For a validator, only "the whole string" is acceptable: a label that *starts* well and continues with a space and a shell command must be refused.

**In Python, line by line.**

<!-- run:H001-09 -->
```python
import re

PATTERN = r"[A-Za-z0-9_-]{1,32}"
labels = [("sum_1", "sum_1"), ("sum 1", "sum 1"), ("sum_1; rm -rf /", "sum_1; rm -rf /"), ("", ""),
          ("x" * 32, "32 x's"), ("x" * 33, "33 x's"), ("naïve", "naïve")]
for label, shown in labels:
    whole = re.fullmatch(PATTERN, label) is not None
    start = re.match(PATTERN, label) is not None
    print(f"{shown!r:<18} fullmatch: {str(whole):<5}  match (start only): {start}")
```
<!-- out:H001-09 -->
```text
'sum_1'            fullmatch: True   match (start only): True
'sum 1'            fullmatch: False  match (start only): True
'sum_1; rm -rf /'  fullmatch: False  match (start only): True
''                 fullmatch: False  match (start only): False
"32 x's"           fullmatch: True   match (start only): True
"33 x's"           fullmatch: False  match (start only): True
'naïve'            fullmatch: False  match (start only): True
```

1. `r"..."` is a raw string: backslashes in it are kept as written. This pattern has none, but writing regular expressions as raw strings is the habit that avoids surprises.
2. `labels` pairs each test label with a short name to print (so that 33 x's do not spoil the columns).
3. `re.fullmatch(...)` returns a match object or `None`; `is not None` turns that into True or False. The same for `re.match`.
4. Output: `sum_1` passes both. `sum 1`, `sum_1; rm -rf /`, 33 x's and `naïve` fail `fullmatch` but pass `match`, because each *begins* with allowed characters. (The `ï` in naïve is not an ASCII letter.) The empty string fails both: the pattern needs at least one character. Exactly 32 x's pass: the bound `{1,32}` includes 32.

**Why a researcher cares.** The tool-call errors a model makes are data. In [`bedrock_app.py`](../../../code/cloud/enterprise/app/bedrock_app.py), `validate_tool_input` (lines 128 to 148) states the rule in its docstring, "Model output is untrusted input. Check it before any tool runs.", and `_run_tools` (lines 301 to 320) turns an unknown tool or a bad input into a `toolResult` with status `error` that goes back to the model, which is rule R6. If you evaluate a model's tool use, the fraction of calls refused at each of the four checks is a measurement of the model; a harness that lets `'2' + '3'` through as `'23'` records a model error as a success and corrupts that measurement silently.

## Understand the Python objects

`Run` is a dataclass: the decorator generates initialization and representation methods from its declared fields. The `@dataclass` decorator receives the class after its definition and supplies those generated methods. An annotation such as `str | None` means text or the absence marker None; it does not itself reject other assignments. Type annotations document intent here; Python does not automatically enforce them. The runtime's explicit checks establish its input contract.

`ScriptedModel` stores an iterator over a deep copy of the prepared messages. Defining `__call__` makes an instance callable with ordinary function-call syntax. Each invocation returns the next prepared dictionary. The default cancellation argument `lambda: False` is an anonymous zero-argument function that always returns False; replacing it with another callable supplies the cancellation policy. Exhausting that script raises an exception, which the runtime classifies as a model callback failure.

The model receives `deepcopy(events)` so changes to its local copy do not mutate the controller's saved nested dictionaries. The returned message is also validated and copied. This is an ownership guarantee for those objects. The callback remains trusted code in the same process and could access other Python objects or operating-system resources; copying a transcript is not a sandbox.

### Step by step: the dataclass, the callable stand-in, the lambda and the deep copy

The section names five Python constructs the runtime uses. Each is shown here on its own, run, and traced.

**Say it aloud.**

- `@dataclass` above `class Run:` reads "dataclass decorator on class Run". By meaning: "after the class body is defined, hand the class to `dataclass`, which adds an `__init__` and a `__repr__` built from the annotated fields." The documentation: the module "provides a decorator and functions for automatically adding generated special methods such as `__init__()` and `__repr__()` to user-defined classes" ([dataclasses](https://docs.python.org/3.13/library/dataclasses.html)).
- `answer: str | None = None` reads "answer, annotated as str or None, with default None". By meaning: "the field is meant to hold text or the absence marker; if you do not pass it, it is None."
- `model(transcript)` where `model` is a `ScriptedModel` reads "call model with transcript". By meaning: "run the `__call__` method of the object `model`". The data model reference: "Instances of arbitrary classes can be made callable by defining a `__call__()` method in their class" ([data model, class instances](https://docs.python.org/3.13/reference/datamodel.html)).
- `lambda: False` reads "lambda returning False": "a function with no name and no parameters that returns False."
- `deepcopy(events)` reads "deep copy of events": "a new list, with new copies of every dictionary inside it, all the way down."

**How to think about it.** For each construct, ask what kind of object it produces and what it does *not* do.

1. `@dataclass` produces an ordinary class with generated methods. It does *not* check types: "With two exceptions described below, nothing in `@dataclass` examines the type specified in the variable annotation" (same page; the exceptions are `ClassVar` and `InitVar`, which this runtime does not use).
2. `ScriptedModel(...)` produces an object that can be called. Each call advances an iterator. When the iterator is used up, `next` raises `StopIteration`: "If *default* is given, it is returned if the iterator is exhausted, otherwise `StopIteration` is raised" ([`next`](https://docs.python.org/3.13/library/functions.html#next)). The runtime catches it with `except Exception` and stops with `model_error`.
3. `lambda: False` produces a function object. Calling it returns False every time.
4. `deepcopy` versus a shallow copy: "A shallow copy constructs a new compound object and then (to the extent possible) inserts references into it to the objects found in the original. A deep copy constructs a new compound object and then, recursively, inserts copies into it of the objects found in the original." ([copy](https://docs.python.org/3.13/library/copy.html)). The events are a list *of dictionaries*, so a shallow copy of the list still shares the dictionaries.

**By hand, every step.** Trace the copy experiment of the snippet below, with boxes and arrows on paper.

1. `events = [{"type": "user", "text": "Add 2 and 2."}]`. One list object, L1, holding a reference to one dictionary, D1.
2. `shallow = list(events)`. A new list L2. Its one slot refers to D1, the same dictionary. (Rule: a shallow copy inserts references to the original's items.)
3. `deep = deepcopy(events)`. A new list L3, whose slot refers to a new dictionary D2 with the same contents. (Rule: a deep copy inserts copies, recursively.)
4. `shallow[0]["text"] = "changed through the shallow copy"`. `shallow[0]` is D1. D1's text changes. `events[0]` is also D1, so the original now shows the new text.
5. `deep[0]["text"] = "changed through the deep copy"`. `deep[0]` is D2. D2 changes; D1 does not. The original still shows the text from step 4.
6. `shallow[0] is events[0]`: both are D1, True. `deep[0] is events[0]`: D2 is not D1, False.

**In Python, line by line.**

<!-- run:H001-10 -->
```python
from copy import deepcopy
from dataclasses import dataclass

@dataclass
class Run:
    state: str
    events: list
    model_steps: int
    tool_calls: int
    answer: str | None = None

r = Run("running", [{"type": "user", "text": "Add 2 and 2."}], 0, 0)
print("1.", r)
r.model_steps = "seven"                       # the annotation says int; nothing stops this
print("2. model_steps is now", repr(r.model_steps))

class ScriptedModel:
    """A stand-in for a model: hands out prepared messages, one per call."""
    def __init__(self, messages):
        self.messages = iter(deepcopy(messages))
    def __call__(self, transcript):
        return next(self.messages)

model = ScriptedModel([{"type": "final", "text": "4"}])
print("3. callable(model):", callable(model))
print("4. first call:", model([]))
try:
    model([])
except StopIteration:
    print("5. second call: StopIteration (the script is used up)")

never_cancel = lambda: False
print("6. never_cancel() ->", never_cancel())

events = [{"type": "user", "text": "Add 2 and 2."}]
shallow = list(events)
deep = deepcopy(events)
shallow[0]["text"] = "changed through the shallow copy"
print("7. after changing the shallow copy, original:", events[0]["text"])
deep[0]["text"] = "changed through the deep copy"
print("8. after changing the deep copy,    original:", events[0]["text"])
print("9. same inner dict?  shallow:", shallow[0] is events[0], "| deep:", deep[0] is events[0])
```
<!-- out:H001-10 -->
```text
1. Run(state='running', events=[{'type': 'user', 'text': 'Add 2 and 2.'}], model_steps=0, tool_calls=0, answer=None)
2. model_steps is now 'seven'
3. callable(model): True
4. first call: {'type': 'final', 'text': '4'}
5. second call: StopIteration (the script is used up)
6. never_cancel() -> False
7. after changing the shallow copy, original: changed through the shallow copy
8. after changing the deep copy,    original: changed through the shallow copy
9. same inner dict?  shallow: True | deep: False
```

1. The `@dataclass` line and the class body declare five fields with annotations. No `__init__` is written; the decorator generates it, taking the fields in order, with `answer` defaulting to None.
2. `r = Run("running", [...], 0, 0)` calls the generated `__init__`. Line 1 of the output is the generated `__repr__`: the class name and every field with its value.
3. `r.model_steps = "seven"` assigns a string to a field annotated `int`. Output line 2 shows that it was accepted. This is why the runtime has explicit checks such as `type(budget) is not int`: the annotations document intent; the checks enforce it.
4. `ScriptedModel.__init__` stores an iterator over a deep copy of the messages (so later changes to the caller's list cannot change the script). `__call__` returns the next message.
5. Output line 3: `callable(model)` is True because the class defines `__call__`. Line 4: the first call returns the one prepared message.
6. The second call raises `StopIteration`, caught and reported on line 5. Inside the runtime the same exception is caught by `except Exception:` and the run ends with `model_error`, which falls under worked solution 4's general rule for an ordinary non-`ProtocolError` exception from the model callback. The earlier paragraph on `ScriptedModel` identifies script exhaustion as such a callback failure.
7. `never_cancel = lambda: False` and its call give line 6. The runtime's default `cancelled=lambda: False` is this object: "never cancelled".
8. Lines 7 to 9 are the copy experiment traced by hand above, with the same results.

**Common mistake.** Copying the transcript with `list(events)` or `events.copy()` before handing it to a callback, and believing the controller's history is protected. Line 7 of the output shows the failure: the change made through the shallow copy reached the original. The repair is `deepcopy`, as the runtime does. And the limit the section states remains: `deepcopy` protects the controller's *list*; the callback is still ordinary code in the same process and can do anything Python can do.

**Picture.** The figure is the paper drawing of the hand trace. On the left are the three list objects; on the right, the dictionaries they refer to. Look first at the two arrows that end at D1: the solid blue one from `events` and the dashed orange one from the shallow copy, labelled "the SAME dict". Then look at the bottom row: the deep copy's arrow ends at a different, hatched dictionary D2. Conclude: a change made through any arrow that ends at D1 is seen through every other arrow that ends at D1; only the deep copy is cut off from the original.

![Three lists on the left; events and the shallow copy both point to the same dictionary D1, the deep copy points to a separate dictionary D2](../../figures/H001_shallow_deep.png)

## Worked examples

Run `python3 harness/projects/01_state_machine/runtime.py` from the workspace root. The output is JSON containing the complete demo history. First comes the user's addition task. The scripted model requests call `sum_1` with a=17 and b=25. The tool result is exactly 42. The next scripted message is final text reporting that value. The counters are two model steps and one tool attempt.

Change the final script text to “17 + 25 = 99” without changing the tool request. The protocol can still end in finished because that text is structurally valid. The tool event still reports 42. The test suite includes this deliberately false final claim to prevent a mistaken equation between completion of message exchange and correctness of the answer. A task evaluator must use a specified criterion and appropriate evidence.

Now prepare two calls with the same ID. The first can execute and produce its result. The second is rejected before another dispatch. This provides per-run duplicate prevention, not recovery after a process crash. Restarting with an empty U loses that history; a durable external operation would need a persisted idempotency key and an independently enforced operation contract.

For an unknown tool, the accepted attempt produces an error result and consumes one tool-call unit. If failures were free, the tool-call budget alone would not bound failed attempts; the separate model-step budget would still bound them in this protocol. The model-step budget is a second independent limit, including steps that end in a final answer or error.

### Step by step: evidence is a log you can replay, audit, and check claims against

**A correction to the text above.** The command `python3 harness/projects/01_state_machine/runtime.py` runs from `prereq/`, not from the repository root. On 2026-12-08, with the repository interpreter, the root run exited with code 2 and `[Errno 2] No such file or directory`; the run from `prereq/` exited with code 0 and printed the JSON demo with `"state": "finished"`, `"model_steps": 2`, `"tool_calls": 1` and `"sum": 42`. From the repository root, use `OMP_NUM_THREADS=4 .venv/bin/python prereq/harness/projects/01_state_machine/runtime.py`. From `prereq/`, use `OMP_NUM_THREADS=4 ../.venv/bin/python harness/projects/01_state_machine/runtime.py`. The historical verifier check exits 1 here; the separate 2026-12-08 x86_64 record (not included in this public edition), made with `.venv/bin/python`, differs from `results.json` only in machine and Python version after every field was compared. Fresh `verify.py --check` runs pointed at that new file passed all 10 tests with both `.venv/bin/python -B` and `python3 -B`; RECORDS.md (not included in public edition) gives the commands and limits.

The worked examples end with a warning: a run can finish with a false final claim, and the event history is what shows it. This part turns the history into **evidence**: an append-only file with one line per event, written so that a different program, later, can replay the run from the file alone, check the recorded event order and call/result IDs, and check a claim such as "the tool returned 4" against what was recorded. The original runtime's history lives in memory; the original Translation practice says it "is not yet a durable recovery log". The log built here is the step between the two: it is on disk, but this lesson does not yet make it survive a crash in the middle of a write. Lesson [002](002_persistence_retries_and_idempotency.md) does that.

Before the code, three tools.

- **JSON** is a text format for nested data: objects (Python dictionaries with string keys), arrays (lists), strings, numbers, true, false and null. Lesson [036](../../lessons/04_python/036_files_and_data_validation.md) teaches it in full. Here two functions are needed: `json.dumps(value)` "Serialize[s] *obj* to a JSON formatted `str`", and `json.loads(text)` turns the text back into Python objects ([json module](https://docs.python.org/3.13/library/json.html)). With `sort_keys=True`, "dictionaries will be outputted sorted by key", so the same event always gives the same line. With the default `indent=None`, "no newlines are inserted", so one event is exactly one line.
- **JSON Lines** is the convention of writing one JSON value per line, with the line terminator `\n` ([jsonlines.org](https://jsonlines.org/), which calls it "a great format for log files"). A file in this format can be appended to without rewriting what is already there, and read back one line at a time.
- **Append mode.** `open(path, "a")` opens a file "for writing, appending to the end of file if it exists" ([`open`](https://docs.python.org/3.13/library/functions.html#open)). Mode `"w"` would instead truncate the file first, erasing the history.

#### Idea 1: write the log, replay it, check a claim

**Say it aloud.** A line such as `{"id": "c1", "seq": 2, "type": "tool_result", "value": 4}` reads "event number two: the tool result for call c1, value four". **Replay** reads "rebuild the run's state by feeding the logged events, in order, through the same state machine". A **claim check** reads "look up the event that would support the claim, and compare". Say "the log records 4 for c1", not "the tool returned 4": the log is evidence of what was recorded, under the assumption that the harness recorded honestly.

**How to think about it.**

1. *What must each line contain so that the run can be replayed?* Its position (`seq`, counting from 0), its kind (`type`), and every field the state machine needs: for a tool call the ID, name and arguments; for a result the ID and the value.
2. *What makes the log append-only?* Only mode `"a"` is used to write it, and nothing ever rewrites a line. That is a property of the program, not of the file: the operating system will let anyone with permission edit it (Idea 2).
3. *What can replay find?* Gaps in the numbering; a missing initial user event or an extra user event; transitions the state machine refuses (a result with no pending call; a final message while a tool is running); duplicate call IDs; a result whose ID differs from the pending call. It keeps a set `used` of accepted IDs and one `pending` ID. A call must be new; its result must match `pending`, then clear it. These examples assume the displayed field shapes. They do not rerun full message or tool validation, check budgets, or establish that the recorded values are true. A prefix may end with a call still pending; the returned state makes that visible.
4. *What are the possible answers to a claim check?* Three, not two: SUPPORTED (the log has the event and the value matches), CONTRADICTED (the log has the event and the value differs), NO EVIDENCE (the log has no such event). "No evidence" is not "false"; it means the claim cannot be checked from this log.

**By hand, every step.** The task is "Add 2 and 2." The scripted stand-in sends a tool call `c1` = add(a=2, b=2), then the final text "The tool returned 4."

Writing the log:

1. seq 0: the user event.
2. seq 1: the tool call c1, with its arguments.
3. The harness runs add: 2 + 2 = 4. seq 2: the tool result for c1, value 4.
4. seq 3: the final message.

Replaying it, with the three rules R1 (waiting_for_model + tool_call → running_tool), R2 (waiting_for_model + final → done) and R5 (running_tool + tool_result → waiting_for_model):

| line | state before | event | rule | state after | n | c |
| --- | --- | --- | --- | --- | --- | --- |
| seq 0 | waiting_for_model | user | (not a transition) | waiting_for_model | 0 | 0 |
| seq 1 | waiting_for_model | tool_call c1 | R1 | running_tool | 1 | 0 |
| seq 2 | running_tool | tool_result c1 = 4 | R5 | waiting_for_model | 1 | 1 |
| seq 3 | waiting_for_model | final | R2 | done | 2 | 1 |

Checking claims against the results found, {c1: 4}: "c1 returned 4" → the log has c1, value 4 equals 4 → SUPPORTED. "c1 returned 5" → value 4 is not 5 → CONTRADICTED. "c9 returned 4" → no result for c9 → NO EVIDENCE.

**In Python, line by line.**

**Run in a fresh folder.** This program appends to `run.jsonl` and starts numbering at zero. Running it twice in the same folder appends a second run and raises `ValueError: sequence gap: expected 4, found 0`. For a new run, use another empty folder or change `LOG` to an unused filename; keep the old log as evidence. Appending is not resuming: a resume protocol must recover the prior sequence and state.

<!-- run:H001-11 -->
```python
import json

LOG = "run.jsonl"
RULES = {
    ("waiting_for_model", "tool_call"):   "running_tool",
    ("waiting_for_model", "final"):       "done",
    ("running_tool",      "tool_result"): "waiting_for_model",
}

def append_event(event):
    """Append one event as one JSON line. Mode "a" never overwrites earlier lines."""
    with open(LOG, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, sort_keys=True) + "\n")

# 1. A run, driven by a scripted stand-in for a model (no language model involved).
script = [{"type": "tool_call", "id": "c1", "name": "add", "arguments": {"a": 2, "b": 2}},
          {"type": "final", "text": "The tool returned 4."}]
seq = 0
append_event({"seq": seq, "type": "user", "text": "Add 2 and 2."})
for message in script:
    seq += 1
    append_event({"seq": seq, **message})
    if message["type"] == "tool_call":
        seq += 1
        args = message["arguments"]
        append_event({"seq": seq, "type": "tool_result", "id": message["id"], "value": args["a"] + args["b"]})
print("the log file, line by line:")
with open(LOG, encoding="utf-8") as stream:
    for line in stream:
        print("  ", line.rstrip("\n"))

# 2. Replay: rebuild the run from the log alone, checking every transition.
def replay(path):
    state, n, c, used, results = "waiting_for_model", 0, 0, set(), {}
    pending = None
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
        if (state, kind) not in RULES:
            raise ValueError(f"illegal transition at seq {event['seq']}: event {kind!r} in state {state!r}")
        if kind in ("tool_call", "final"):
            n += 1
        if kind == "tool_call":
            if event["id"] in used:
                raise ValueError(f"duplicate call ID {event['id']!r}")
            used.add(event["id"])
            pending = event["id"]
        if kind == "tool_result":
            if event["id"] != pending:
                raise ValueError(f"result ID {event['id']!r} does not match pending call {pending!r}")
            pending = None
            c += 1
            results[event["id"]] = event["value"]
        state = RULES[(state, kind)]
    return state, n, c, results

state, n, c, results = replay(LOG)
print("replayed: state =", state, "| model steps =", n, "| tool results =", c, "| values =", results)

# 3. Check claims against the log instead of believing them.
def check_claim(results, call_id, claimed):
    if call_id not in results:
        return "NO EVIDENCE: the log has no result for this call"
    if results[call_id] == claimed:
        return f"SUPPORTED: the log records {results[call_id]}"
    return f"CONTRADICTED: the log records {results[call_id]}, not {claimed}"

for call_id, claimed in [("c1", 4), ("c1", 5), ("c9", 4)]:
    print(f"claim 'call {call_id} returned {claimed}':", check_claim(results, call_id, claimed))

# Construct invalid histories; these are audit probes, not tool executions.
with open(LOG, encoding="utf-8") as stream:
    good = [json.loads(line) for line in stream]
for label, second_id, result_id in [("old result ID", "c2", "c1"),
                                    ("duplicate call ID", "c1", "c1")]:
    bad = good[:3] + [{**good[1], "id": second_id},
                     {**good[2], "id": result_id, "value": 5}, good[3]]
    with open("invalid.jsonl", "w", encoding="utf-8") as stream:
        for seq, event in enumerate(bad):
            stream.write(json.dumps({**event, "seq": seq}, sort_keys=True) + "\n")
    try:
        replay("invalid.jsonl")
    except ValueError as error:
        print(label + ":", error)
```
<!-- out:H001-11 -->
```text
the log file, line by line:
   {"seq": 0, "text": "Add 2 and 2.", "type": "user"}
   {"arguments": {"a": 2, "b": 2}, "id": "c1", "name": "add", "seq": 1, "type": "tool_call"}
   {"id": "c1", "seq": 2, "type": "tool_result", "value": 4}
   {"seq": 3, "text": "The tool returned 4.", "type": "final"}
replayed: state = done | model steps = 2 | tool results = 1 | values = {'c1': 4}
claim 'call c1 returned 4': SUPPORTED: the log records 4
claim 'call c1 returned 5': CONTRADICTED: the log records 4, not 5
claim 'call c9 returned 4': NO EVIDENCE: the log has no result for this call
old result ID: result ID 'c1' does not match pending call 'c2'
duplicate call ID: duplicate call ID 'c1'
```

1. `append_event` opens the file in mode `"a"`, writes one line, and closes it (the `with` block closes the file when it ends). `json.dumps(event, sort_keys=True)` gives the text; `+ "\n"` ends the line. Opening and closing for each event is slow for a real system but makes the point plain: every event is on disk, as far as Python is concerned, before the next one is produced.
2. The run: `seq` counts lines. `{"seq": seq, **message}` builds a new dictionary with the `seq` key first and then every key of `message` (`**` unpacks one dictionary into another). For a tool call, a second line with the result follows, with the next `seq`.
3. The first print block reads the file back and shows the four lines. Notice the keys in each line are in alphabetical order (`arguments`, `id`, `name`, `seq`, `type`): that is `sort_keys=True`.
4. `replay(path)` reads the file and turns each line back into a dictionary with `json.loads`. `enumerate(events)` pairs each event with the number 0, 1, 2, ...; a line whose `seq` differs from its position means a line is missing or out of order.
5. The first event must be `user`; a later `user` is refused. Every other event must have a row in `RULES` for the current state, or replay refuses it, naming the line, the event and the state.
6. `n` counts model messages (tool calls and finals); `c` counts results. `used` rejects a repeated call ID. `pending` holds the current call ID; a result must match it before it is cleared to `None`. `results` maps each checked result ID to its recorded value. The final probes construct a result for an earlier call and a duplicate call; both are refused. The state-table check alone would accept their event types.
7. The output line "replayed: ..." is the last row of the hand-replay table: state done, two model steps, one result, `{'c1': 4}`.
8. `check_claim` returns one of three verdicts. The three output lines are the three hand verdicts.

**Picture.** On the left are the four log lines, one box per line, in file order. The blue arrows lead to the state that replay computes after each line: the column reads waiting_for_model, running_tool, waiting_for_model, done, the same as the replay table. The dashed orange arcs on the far left, labelled "prev = SHA-256", belong to Idea 2: each line carries a fingerprint of the line before it. The text at the bottom gives the three claim verdicts. Conclude: the log is enough to recompute the run's end state, and a claim is answered by pointing at one line.

![Four log lines on the left joined by dashed hash-chain arcs, each with an arrow to the replayed state on the right, ending in done; the three claim verdicts below](../../figures/H001_log_replay.png)

#### Idea 2: auditing a damaged log, and a hash chain

**Say it aloud.** To **audit** a log is to check its records against stated consistency rules. Completeness needs separate evidence of where the log should end. A **hash function** such as SHA-256 maps any text to a fixed-size fingerprint (64 hexadecimal digits for SHA-256 as `hexdigest()` gives it); changing even one character of the text gives a different fingerprint, in practice. Read `"prev": "<64 hex digits>"` as "the fingerprint of the line before this one". A **hash chain** is a log in which every line carries the fingerprint of the previous line, so that an edit to a line before the last can be detected by the link in the next line, provided that link is left unchanged and the edited line has a different fingerprint. The final line has no next link.

**How to think about it.** Which damage does each check catch?

1. A deleted interior line: the numbering has a gap. The `seq` check catches it. Removing a suffix leaves no gap in the remaining lines.
2. Two lines swapped: the numbering is out of order. The `seq` check catches it.
3. A value edited in place (4 changed to 5): the numbering is intact, and the edited log is still a legal run. Replay accepts it. Only the hash chain catches it, because the edited line's fingerprint no longer equals the `prev` stored in the next line.
4. What the chain does NOT catch: an edit to the final line, removal of a suffix, or an edit followed by recomputation of all later fingerprints. This audit accepts a consistent prefix; its `ok` does not establish completeness. To check a specific complete log, save its final fingerprint separately in a trusted place and compare the recomputed final fingerprint against it. A writer who can replace both the file and that reference can still conceal changes.

`hashlib.sha256(data)` creates a SHA-256 hash object, and `hexdigest()` returns the digest "as a string object of double length, containing only hexadecimal digits" ([hashlib](https://docs.python.org/3.13/library/hashlib.html)). A **bit** has two possible values, 0 and 1. A **byte** has eight bits, so it has 2⁸ = 256 possible values. **Hexadecimal** is base 16, with digits 0–9 and a–f. One hexadecimal digit represents four bits because 2⁴ = 16. Two hexadecimal digits represent one byte because 16² = 256. SHA-256 produces 32 bytes, which take 32 × 2 = 64 hexadecimal characters.

**By hand, every step.** Predict each audit result before running.

| damage | seq check | transitions | hash chain |
| --- | --- | --- | --- |
| none | ok | ok | ok |
| delete line 2 (the tool result) | line 2 now holds seq 3: gap | – (stops at the gap) | line 2's prev is the fingerprint of the deleted line, not of line 1: mismatch |
| swap lines 1 and 2 | line 1 holds seq 2: gap | – | line 1's prev is the fingerprint of the old line 1: mismatch |
| edit "value": 4 into 5 on line 2 | ok | ok (still a legal run) | line 2's own prev is unchanged, so line 2 passes; line 3's prev is the fingerprint of the *original* line 2: mismatch reported at line 3 |
| edit final text | ok | ok | ok: no later line checks the changed final fingerprint |
| remove final line | ok | ok: ends in waiting_for_model | ok: every remaining link still matches |

**In Python, line by line.**

<!-- run:H001-12 -->
```python
import hashlib
import json

RULES = {("waiting_for_model", "tool_call"): "running_tool",
         ("waiting_for_model", "final"): "done",
         ("running_tool", "tool_result"): "waiting_for_model"}
EVENTS = [{"type": "user", "text": "Add 2 and 2."},
          {"type": "tool_call", "id": "c1", "name": "add", "arguments": {"a": 2, "b": 2}},
          {"type": "tool_result", "id": "c1", "value": 4},
          {"type": "final", "text": "The tool returned 4."}]

def write_chained(path, events):
    """Each line carries seq and the SHA-256 of the previous line's text ("prev")."""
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
        if (state, event["type"]) not in RULES:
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
        state = RULES[(state, event["type"])]
    return f"ok: {len(lines)} lines, final state {state}"

def damage(path, how):
    with open(path, encoding="utf-8") as stream:
        lines = stream.readlines()
    if how == "delete the tool result":
        del lines[2]
    elif how == "swap two lines":
        lines[1], lines[2] = lines[2], lines[1]
    elif how == "edit 4 into 5":
        lines[2] = lines[2].replace('"value": 4', '"value": 5')
    elif how == "edit final text":
        lines[-1] = lines[-1].replace("returned 4.", "returned 9.")
    elif how == "remove final line":
        lines.pop()
    with open(path, "w", encoding="utf-8") as stream:
        stream.writelines(lines)

for how in ["no damage", "delete the tool result", "swap two lines", "edit 4 into 5",
            "edit final text", "remove final line"]:
    write_chained("run.jsonl", EVENTS)
    damage("run.jsonl", how)
    print(f"{how:<24} without chain: {audit('run.jsonl', False)}")
    print(f"{'':<24} with chain:    {audit('run.jsonl', True)}")

# Even a correctly computed chain can contain an invalid protocol history.
wrong_result = [EVENTS[0], EVENTS[1], {**EVENTS[2], "id": "c9"}, EVENTS[3]]
duplicate = EVENTS[:3] + [EVENTS[1], EVENTS[2], EVENTS[3]]
for label, events in [("wrong result ID", wrong_result), ("duplicate call ID", duplicate)]:
    write_chained("invalid.jsonl", events)
    print(label + " with a valid chain:", audit("invalid.jsonl", True))
```
<!-- out:H001-12 -->
```text
no damage                without chain: ok: 4 lines, final state done
                         with chain:    ok: 4 lines, final state done
delete the tool result   without chain: FAIL: sequence gap at line 2 (found seq 3)
                         with chain:    FAIL: line 2 does not continue the line before it (hash mismatch)
swap two lines           without chain: FAIL: sequence gap at line 1 (found seq 2)
                         with chain:    FAIL: line 1 does not continue the line before it (hash mismatch)
edit 4 into 5            without chain: ok: 4 lines, final state done
                         with chain:    FAIL: line 3 does not continue the line before it (hash mismatch)
edit final text          without chain: ok: 4 lines, final state done
                         with chain:    ok: 4 lines, final state done
remove final line        without chain: ok: 3 lines, final state waiting_for_model
                         with chain:    ok: 3 lines, final state waiting_for_model
wrong result ID with a valid chain: FAIL: result ID 'c9' does not match pending call 'c1'
duplicate call ID with a valid chain: FAIL: duplicate call ID 'c1'
```

1. `write_chained` writes all four events. Each line's dictionary gets `seq` and `prev`; `prev` is `""` for the first line. After writing a line, `previous` becomes that line's fingerprint: `line.encode("utf-8")` turns the text into bytes (a hash function works on bytes), `hashlib.sha256(...)` hashes them, `.hexdigest()` gives the 64-character text.
2. `audit` reads the lines and walks them. With `use_chain`, it first compares the stored `prev` with the fingerprint it computed for the line before. Then it checks `seq`, the initial user event, transitions, unique call IDs and the pending result ID, as in replay.
3. `damage` applies one of the five kinds of damage by rewriting the file (this program plays the part of whoever damaged the log).
4. The loop writes a fresh log, damages it, and audits it twice: without the chain, and with it.
5. Output: the undamaged log passes both. Deletion and swapping are caught both ways (by the numbering alone, and by the chain). The edit passes the audit without the chain ("ok: 4 lines, final state done") and is caught with it, at line 3, as the hand table predicted. Both audits accept the edited final text and the log with its last line removed. The latter ends in `waiting_for_model`, not `done`; the program reports that state but does not require completion. The last two probes have correctly computed chains but invalid call/result IDs. The ID checks reject both: a matching chain does not make a protocol history legal.

**Common mistake.** Treating "replay succeeded" as "the log is true". The edited log replays to `done` with a recorded value of 5, and a claim check against it would call "c1 returned 5" SUPPORTED. Replay checks consistency, not truth. Evidence is only as good as the guarantee about who could write the log; say which guarantee you have.

#### Idea 3: finished is not succeeded

**Say it aloud.** "The run finished" means "the protocol ended with a well-formed final message". "The task succeeded" means "the answer meets the task's criterion, checked by something other than the model". Never say the second when you have only checked the first.

**How to think about it.** Three different sources of a number: the model's final text (a claim), the tool's recorded result (evidence, as good as the tool and the log), and an independent calculation by the evaluator (the criterion). The original worked example's false claim, "17 + 25 = 99", finishes the protocol exactly like the honest one.

**By hand, every step.**

1. Independent answer: 17 + 25. 7 + 5 = 12, write 2 carry 1; 1 + 2 + 1 = 4. Result 42.
2. Tool evidence in both runs: the result event for sum_1 has sum 42.
3. Honest run: the last integer in "The tool returned 42." is 42. 42 = 42. PASS.
4. False run: the last integer in "17 + 25 = 99" is 99. 99 ≠ 42. FAIL.
5. Protocol state in both: the last event is a final message, so finished.

**In Python, line by line.**

<!-- run:H001-13 -->
```python
import re

# Two finished runs with the same tool evidence and different final text.
# The final messages come from a scripted stand-in, not from a model.
runs = {
    "honest": [{"type": "user", "text": "Add 17 and 25 with the arithmetic tool."},
               {"type": "tool_call", "id": "sum_1", "name": "add", "arguments": {"a": 17, "b": 25}},
               {"type": "tool_result", "id": "sum_1", "ok": True, "value": {"sum": 42}},
               {"type": "final", "text": "The tool returned 42."}],
    "false claim": [{"type": "user", "text": "Add 17 and 25 with the arithmetic tool."},
                    {"type": "tool_call", "id": "sum_1", "name": "add", "arguments": {"a": 17, "b": 25}},
                    {"type": "tool_result", "id": "sum_1", "ok": True, "value": {"sum": 42}},
                    {"type": "final", "text": "17 + 25 = 99"}],
}

def protocol_state(events):
    return "finished" if events[-1]["type"] == "final" else "not finished"

def evaluate(events):
    """Task criterion: the last integer in the final text equals 17 + 25, computed here independently."""
    expected = 17 + 25
    tool = [e["value"]["sum"] for e in events if e["type"] == "tool_result" and e.get("ok")]
    numbers = re.findall(r"-?\d+", events[-1]["text"])
    claimed = int(numbers[-1]) if numbers else None
    verdict = "PASS" if claimed == expected else "FAIL"
    return expected, tool, claimed, verdict

for name, events in runs.items():
    expected, tool, claimed, verdict = evaluate(events)
    print(f"{name:<12} protocol: {protocol_state(events):<9} | independent answer {expected} | "
          f"tool evidence {tool} | final text claims {claimed} | task: {verdict}")
```
<!-- out:H001-13 -->
```text
honest       protocol: finished  | independent answer 42 | tool evidence [42] | final text claims 42 | task: PASS
false claim  protocol: finished  | independent answer 42 | tool evidence [42] | final text claims 99 | task: FAIL
```

1. `runs` holds two event lists that differ only in the final text.
2. `protocol_state` labels these two prepared histories from the last event's type. It is a shortcut for this comparison, not a validator for arbitrary histories; the runtime also validates messages and their order.
3. `evaluate` computes `expected = 17 + 25` itself, collects the tool's recorded sums, and extracts the claim. `re.findall(r"-?\d+", text)` returns every run of digits, with an optional minus sign, as a list of strings: `['17', '25', '99']` for the false run. `numbers[-1]` is the last one. Read the pattern in parts: `-?` permits zero or one minus sign; `\d` matches a decimal digit (including Unicode decimal digits); `+` requires one or more repetitions of that digit pattern. Thus the digits need not be identical. This extracts integers as text; it is not a parser for arithmetic statements.
4. Output: both runs are "finished"; both have tool evidence [42]; one claims 42 (PASS), the other 99 (FAIL).

The criterion "the last integer in the text" is crude: "42, not 41" would be scored as 41. Writing the criterion, and testing the criterion itself on such cases, is part of the evaluation design. [Chapter 58](../../../tutorial/58_building_evals_from_scratch.md) asks exactly this question at full size: whether a measured gap between two models "measure[s] arithmetic, or the way each model writes its final line".

**Why a researcher cares.** Agent evaluations are claims about logs. [Chapter 61, section 61.3](../../../tutorial/61_eval_and_test_infrastructure.md) says of retried tests: "If the test runner retries only to suppress red badges, report both first-attempt and final outcomes", and its troubleshooting table lists "Rerun passes after an HTTP failure" with the action "Retain first-attempt failure and classify retry policy explicitly". Both are only possible if every attempt was written to a log that can be replayed. In your own experiments, the log line is the unit of evidence: a reported success rate should be recomputable from the logs by a program that does not trust the agent's final messages.

## Translation practice

Translate “call the model three times at most” into a model-step bound, not a tool-call bound. A model may request no tool, one tool, or an invalid message. In this particular protocol there is at most one tool request per step; later parallel-call protocols need a different count.

Repair “the model is allowed to run anything because it returned valid JSON.” JSON syntax only establishes a data encoding. Schema validation, tool registration, policy, execution isolation, and result interpretation are additional boundaries.

Repair “we logged the answer, therefore we can replay the work.” A final answer omits requests, decisions, tool outcomes, and partially completed side effects. This in-memory event list is useful for inspection but is not yet a durable recovery log.

## Exercises

1. Trace q, n, c, and U through the demo's two steps. Identify every event's producer.
2. With M=0 and C=3, what executes? With M=6 and C=0, can a final message still finish the run?
3. Why does a duplicate ID fail before a second tool result? What would change if membership were checked after dispatch?
4. Classify an unknown tool name, nested argument object, string argument for addition, and an ordinary non-ProtocolError Exception from the model callback. Contrast an exception from the cancellation callback.
5. Explain why True is rejected as an integer even though Python arithmetic can add it to two.
6. A callback mutates its supplied history, then returns a final message. Which state is preserved, and which broader security claim does not follow?
7. Cancellation becomes true while a model callback is running. Can this controller interrupt it? What happens when it returns a tool call?
8. Prove the tool-call budget invariant and name the assumptions needed for termination.
9. The exact tool result is 42 and the final claim is 99. Which state can the runtime return, and which evidence should a correctness evaluator use?
10. Design a crash-recovery scenario showing why a unique in-memory call ID is insufficient for an external side effect.

## Worked solutions

1. Initially q=running, n=c=0, U empty. The first model step gives n=1; accepting sum_1 gives c=1 and U containing sum_1. The dispatcher produces the tool result. The second model step gives n=2 and q=finished, with c and U unchanged. User, model, tool runtime, and model respectively produce the four events.
2. M=0 invokes neither model nor tool and returns budget_exhausted. C=0 still allows a model call and a structurally valid final message, because no tool attempt is needed. A tool request instead stops before dispatch.
3. The ID is already in U, so the pre-dispatch check stops the run. Checking afterward would allow the duplicate side effect before discovering the violation. Ordering is part of the invariant, not an implementation detail that can be moved freely.
4. A valid name absent from the allowlist gives an error tool result. Nested arguments violate the protocol and stop the run before dispatch. A string accepted by the flat message language but supplied to add violates that tool's schema and gives an error result. An ordinary non-ProtocolError Exception from the model callback gives model_error, without inventing a tool result. A ProtocolError raised there is classified protocol_error; cancellation-callback exceptions propagate outside this classification.
5. The contract requires a plain integer, and bool is a distinct type used for truth values. Permitting implicit bool arithmetic would weaken that contract. The boundary is intentionally stricter than Python's general arithmetic conversion behavior.
6. The saved nested event list is preserved because the callback gets a deep copy. The callback is still ordinary trusted code, so this does not confine memory access, files, network operations, or execution time.
7. It cannot preempt the synchronous call. After the callback returns, the second cancellation check stops before recording/dispatching the proposed tool call. A hung callback requires a different timeout/cancellation architecture.
8. Start at c=0. The only increment is after checking c<C; the new value is at most C. All other transitions leave c unchanged. Termination also requires every invoked callback/tool to finish and the finite outer budget; a numerical iteration limit alone does not imply finite elapsed time.
9. It can return finished because the final message passes the structural protocol. The evaluator must compare the required arithmetic result with trusted calculation or the validated tool evidence and reject the false claim. It should not replace that criterion with a check of the word finished.
10. Suppose a transfer-like lab operation completes, then the process crashes before persisting its result. On restart, an empty U permits the same operation again. A durable intent/result record plus operation-level idempotency or reconciliation is needed. This lab deliberately uses pure addition to avoid pretending that in-memory deduplication solves that external problem.

## Checkpoint

Reconstruct the state transition order from memory, explain every counter and failure state, and add a new pure tool with independently specified success and failure tests. Preserve the distinction among well-formed protocol, permitted action, completed execution, and successful task. Before adding real model or OS adapters, identify which new claims require transport tests, authority enforcement, durable state, and held-out evaluation.

[Runnable project](../projects/01_state_machine/README.md) · [Full harness progression](../COURSE_MAP.md) · [Linux shell/terminal track](../../linux/COURSE_MAP.md)

## Thinking like a researcher

### Questions to ask every time

When you read or build a control loop around a model, in this order:

1. What are the states, and which are terminal? Can I write them as a list?
2. What are the events, and who produces each one: the model, a tool, or the harness itself?
3. For every pair (state, event), what happens? Which pairs are refused, and does the refusal name the state and the event?
4. What guarantees that the loop ends? Name the counter, its limit, and the line that checks it. Is the check before the work it limits?
5. For each tool: what is its name, its argument schema and its function? Are the arguments checked before the function runs? What message does each kind of bad call produce, and could a model act on it?
6. What does the log record, one line per event? Could a different program replay the run from the log alone?
7. For every claim in a final message: which log line supports it? SUPPORTED, CONTRADICTED, or NO EVIDENCE?
8. Who could have written or changed the log? What does a successful replay establish, and what does it not?
9. What does "finished" mean in this harness, and what separate criterion decides "succeeded"?

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- The ReAct loop: [chapter 35, section 35.10](../../../tutorial/35_reasoning_agents_rag_moe.md), "A minimal ReAct agent, built". The code is `react(question, step_fn, tools, max_steps=6, log=print)` in [`code/19_moe_rag_agents.py`](../../../code/19_moe_rag_agents.py), lines 944 to 963, and the scripted stand-in `ScriptedLLM` at line 966, whose docstring says it "Shows the control flow when no LLM is available and makes the loop testable. Clearly not a language model." Its tests are `test_react_loop_terminates_and_calls_the_calculator` (line 158) and `test_calculator_is_safe_and_correct` (line 152) in [`code/test_moe_rag_agents.py`](../../../code/test_moe_rag_agents.py).
- A production-shaped tool loop with a round limit: `BedrockChat` in [`code/cloud/enterprise/app/bedrock_app.py`](../../../code/cloud/enterprise/app/bedrock_app.py). The class docstring (lines 199 to 208) defines the limit: "A turn therefore makes at most `max_tool_rounds + 1` model calls and runs tools after at most `max_tool_rounds` of them." `ask` (lines 276 to 299) is the loop; when the limit is used up it ends with `stop_reason = "tool_round_limit"`, which is rule R4. `Tool` (lines 110 to 121) is the three-part tool of this lesson; `validate_tool_input` (lines 128 to 148) checks the input before any tool runs; `_run_tools` (lines 301 to 320) turns an unknown tool or bad input into an error result for the model, which is rule R6.
- The companion runtime and its tests: [`runtime.py`](../projects/01_state_machine/runtime.py) and [`test_runtime.py`](../projects/01_state_machine/test_runtime.py). `test_duplicate_id_rejected_before_second_tool` (line 21) and `test_final_claim_does_not_prove_task_success` (line 70) are the two ideas of this lesson that are easiest to get wrong, written as tests.
- Evidence and retries in evaluation: [chapter 61](../../../tutorial/61_eval_and_test_infrastructure.md), section 61.3 on reporting first-attempt and final outcomes, and the troubleshooting table of section 61.10.

### A small investigation

**Question.** A step limit M cuts off some runs that would have finished. How large must M be so that at most 1% of runs are cut off, for a model that finishes with a fixed probability at each step?

**Set-up.** The stand-in model has no memory: at every model step it gives a final message with probability q = 0.3 (q now denotes a probability, not the lifecycle state used earlier), and otherwise asks for one more tool call. (This is a modelling assumption for the investigation, not a description of any real model; real models are not memoryless.) A run is cut off by the limit when it would need more than M steps.

**Prediction, written before running.** A run needs more than M steps exactly when each of its first M steps is "not final". Each step is not final with probability 1 − q = 0.7, and the steps are independent by assumption, so by the multiplication rule for independent events (lesson [052](../../lessons/06_probability/052_conditional_probability_bayes_and_independence.md)) the probability is 0.7^M. For a cut-off of at most 1%: 0.7^M ≤ 0.01. Here `ln` is the natural logarithm: `ln(x)` asks which exponent of the number e gives positive x; Python writes it `math.log(x)`. See [lesson 014](../../lessons/02_algebra/014_exponentials_and_logarithms.md) for the rules. Take logarithms (both sides positive; the logarithm is increasing): M · ln 0.7 ≤ ln 0.01. ln 0.7 is negative, so dividing by it reverses the inequality: M ≥ ln 0.01 / ln 0.7 ≈ 12.91 (rounded to two decimal places; use the unrounded logarithms to decide the integer bound). The smallest whole M is 13, where 0.7^13 ≈ 0.0097. A second prediction concerns the average number of steps without a limit. Call it T to avoid reusing E, the event list. The first step always happens. With probability q the model finishes there; otherwise the same memoryless process starts again. Thus T = 1 + (1 − q)T. Subtract (1 − q)T to get qT = 1, then divide by q > 0: T = 1/q = 10/3 ≈ 3.33, rounded to two decimal places. For 0 < q < 1 the average is finite: the probabilities of needing another step form the convergent geometric series 1 + (1 − q) + (1 − q)² + … .

**Criterion, decided before running.** Simulate 20,000 runs with a seeded generator. The prediction holds if, for every M checked, the simulated fraction is within three standard errors of 0.7^M. Here p = 0.7^M is the predicted probability and N = 20,000 is the number of independent simulated runs. The **standard error**, √(p(1 − p)/N), measures the typical variation of the estimated fraction across repeated samples of N runs. Each cut-off indicator is 0 or 1 with variance p(1 − p); averaging N independent indicators divides that variance by N, then the square root returns to fraction units. Three standard errors is a chosen diagnostic tolerance, not a theorem that all these estimates must pass. It allows more sampling variation than one or two; even a correct simulation can fail it by chance. The different M values reuse the same runs, so these checks are correlated.

**By hand, every step.** Why this is the standard error: An **indicator** X is 1 when a run is cut off and 0 otherwise. Let p be its chance of being 1. The expectation `E[X]` means the probability-weighted average of X; here E is an expectation operator, not the earlier event list. Variance means the expected squared distance from that average.

1. Take p = 7/10, the prediction for M = 1. X is 1 with probability 7/10 and 0 with probability 3/10.
2. Its mean is `(7/10) × 1 + (3/10) × 0 = 7/10` (definition of expectation).
3. The deviations from that mean are `1 − 7/10 = 3/10` and `0 − 7/10 = −7/10` (subtraction).
4. The variance is `(7/10)(3/10)² + (3/10)(−7/10)² = 63/1000 + 147/1000 = 21/100` (weighted squared deviations). The other route, `p − p² = 7/10 − 49/100 = 21/100`, agrees.
5. For general p, the same calculation gives `p(1 − p)² + (1 − p)p² = p − 2p² + p³ + p² − p³ = p − p² = p(1 − p)` (expand and collect terms). Equivalently X² = X for both possible values, so `E[X²] − E[X]² = p − p²`.
6. For N independent runs, write `D_i = X_i − p`, the deviation of run i's indicator. Each has mean zero. For different runs, independence gives `E[D_i D_j] = E[D_i]E[D_j] = 0`. Expanding `(D_1 + … + D_N)²` therefore leaves N copies of `p(1 − p)` after taking the expectation; all cross terms vanish. The sum's variance is `Np(1 − p)`.
7. The fraction is the sum divided by N. Its squared deviation divides by N², so its variance is `Np(1 − p)/N² = p(1 − p)/N`, for N > 0. For two independent runs in the small example, it is `21/200`. Independence is used in step 6; correlated runs can have nonzero cross terms.
8. Take the square root to obtain the standard error, `√(p(1 − p)/N)`. Say it aloud: "the square root of p times one minus p, divided by N, all under the square root." It describes variation in the fraction across repeated sets of N runs.

The first lines of the next snippet check the small example with exact fractions, including all four pairs of indicators for N = 2. Each pair's probability is the product of its two probabilities because the runs are independent. `one` holds each possible indicator and its probability. The first `sum` weights the values; the second weights their squared deviations. The nested loops choose each possible pair, `Fraction(x + y, 2)` averages its indicators, and `wx * wy` weights the squared deviation by the pair's probability. The prints compare this direct enumeration with division of the single-run variance by two. The rest runs the stated simulation.

**Method.** `random.Random(0)` makes a generator with its own state, seeded so that the numbers are the same on every run. The documentation: "You can instantiate your own instances of `Random` to get generators that don't share state", and "By reusing a seed value, the same sequence should be reproducible from run to run as long as multiple threads are not running" ([random](https://docs.python.org/3.13/library/random.html)). `rng.random()` returns a float in `0.0 <= X < 1.0`; "final" is the event `rng.random() < q`, which has probability q.

<!-- run:H001-14 -->
```python
import math
import random
from fractions import Fraction

p = Fraction(7, 10)
one = [(0, 1 - p), (1, p)]  # (indicator, probability)
mean = sum(x * weight for x, weight in one)
variance = sum((x - mean) ** 2 * weight for x, weight in one)
mean_variance = sum((Fraction(x + y, 2) - mean) ** 2 * wx * wy
                    for x, wx in one for y, wy in one)
print("indicator mean:", mean, "| variance:", variance)
print("two-run mean variance:", mean_variance, "| formula:", variance / 2)

q, runs = 0.3, 20000            # chance of a final message at each step; number of simulated runs
rng = random.Random(0)          # a seeded generator: the same numbers on every run of this program

# A stand-in model with no memory: at every step it gives a final message with probability q.
# Record how many model steps each run would need if there were no limit.
needed = []
for _ in range(runs):
    steps = 1
    while rng.random() >= q:    # not final this time: one more step
        steps += 1
    needed.append(steps)

print(" M  predicted (1-q)^M  simulated  difference  3 standard errors")
worst = 0.0
for M in (1, 2, 3, 5, 8, 13, 16):
    predicted = (1 - q) ** M
    simulated = sum(1 for n in needed if n > M) / runs   # cut off: it needed more than M steps
    se = math.sqrt(predicted * (1 - predicted) / runs)
    worst = max(worst, abs(simulated - predicted) / se)
    print(f"{M:>2}  {predicted:>17.5f}  {simulated:>9.5f}  {simulated - predicted:>+10.5f}  {3 * se:>17.5f}")
print("largest difference in standard errors:", round(worst, 2))
print("longest run needed", max(needed), "steps; mean", round(sum(needed) / runs, 3), "(1/q =", round(1 / q, 3), ")")
M_needed = math.ceil(math.log(0.01) / math.log(1 - q))
print("smallest M with predicted cut-off <= 1%:", M_needed, "->", round((1 - q) ** M_needed, 5))
```
<!-- out:H001-14 -->
```text
indicator mean: 7/10 | variance: 21/100
two-run mean variance: 21/200 | formula: 21/200
 M  predicted (1-q)^M  simulated  difference  3 standard errors
 1            0.70000    0.69705    -0.00295            0.00972
 2            0.49000    0.48775    -0.00225            0.01060
 3            0.34300    0.34275    -0.00025            0.01007
 5            0.16807    0.16755    -0.00052            0.00793
 8            0.05765    0.05665    -0.00100            0.00494
13            0.00969    0.00875    -0.00094            0.00208
16            0.00332    0.00350    +0.00018            0.00122
largest difference in standard errors: 1.36
longest run needed 24 steps; mean 3.315 (1/q = 3.333 )
smallest M with predicted cut-off <= 1%: 13 -> 0.00969
```

**Result.** Every simulated fraction is within three standard errors of the prediction; the largest difference is 1.36 standard errors. The mean number of steps, 3.315, is close to 1/q ≈ 3.333 (rounded to three decimal places). The smallest M with a predicted cut-off of at most 1% is 13, with 0.00969 (simulated 0.00875). The figure in the section on step limits plots the same seeded runs for M from 1 to 16 on a logarithmic axis.

**What would have changed my mind.** A simulated fraction more than three standard errors from 0.7^M at several values of M would prompt a check of the independence assumption and the code; random sampling variation could also cause a failure. And the result only says something about memoryless models. A real model's chance of finishing may depend on its history. Repeated actions alone do not show whether that chance rises, falls or stays fixed. A stand-in that repeats twice then finishes has next-step completion probabilities 0, 0, 1; a permanently trapped stand-in has 0, 0, 0. Measure completion by step before deciding whether extra steps help. For a real agent, keep histories of both finished and cut-off runs, compare specified budgets, and report the fraction cut off beside every success rate.

### Say it in one minute

"A harness around a model is a state machine. I write its states and events as a table: waiting for the model, running a tool, done, failed, and one rule for each legal pair. Anything not in the table is refused with an error that names the state and the event. The model's messages are events, not commands; a tool call is checked against the tool's schema, name, required arguments, no extras and exact types, before the function runs, and an accepted call to an unknown tool or with invalid tool arguments gets an error result. Protocol violations and exhausted budgets stop this runtime. Every loop needs a step limit, because only the model can send a final message and nothing forces it to; the limit is checked before the work it limits, and by induction the counters never pass their budgets. The duplicate-ID check also goes before the effect, because detecting a duplicate after running it does not undo it. Every event is appended as one JSON line, so a separate program can replay the run, check the stated ordering and call-ID rules, and check each claim against the recorded tool results: supported, contradicted, or no evidence. Finished means the protocol ended with a final message. Succeeded is a separate verdict, from an independent criterion."

## More practice, fully worked

### Problem 1 (routine, trace by hand)

The door machine of this lesson starts in `closed`. A program that keeps going after a refusal (the state does not change on a refused event) receives the events `open, lock, close, lock, open, unlock, open`. Write the trace table, then run the check.

<!-- run:H001-15 -->
```python
TRANSITIONS = {("closed", "open"): "open", ("open", "close"): "closed",
               ("closed", "lock"): "locked", ("locked", "unlock"): "closed"}

def step(state, event):
    if (state, event) not in TRANSITIONS:
        raise ValueError(f"illegal transition: event {event!r} in state {state!r}")
    return TRANSITIONS[(state, event)]

state = "closed"
for event in ["open", "lock", "close", "lock", "open", "unlock", "open"]:
    try:
        state = step(state, event)
        print(f"{event:<7} accepted, state is now {state}")
    except ValueError as error:
        print(f"{event:<7} refused ({error}); state stays {state}")
```
<!-- out:H001-15 -->
```text
open    accepted, state is now open
lock    refused (illegal transition: event 'lock' in state 'open'); state stays open
close   accepted, state is now closed
lock    accepted, state is now locked
open    refused (illegal transition: event 'open' in state 'locked'); state stays locked
unlock  accepted, state is now closed
open    accepted, state is now open
```

**Worked solution.**

| step | state before | event | row of the table | state after |
| --- | --- | --- | --- | --- |
| 1 | closed | open | (closed, open) -> open | open |
| 2 | open | lock | no row: refused | open |
| 3 | open | close | (open, close) -> closed | closed |
| 4 | closed | lock | (closed, lock) -> locked | locked |
| 5 | locked | open | no row: refused | locked |
| 6 | locked | unlock | (locked, unlock) -> closed | closed |
| 7 | closed | open | (closed, open) -> open | open |

Two refusals, at steps 2 and 5, each naming the event and the state. The program's output agrees line for line.

### Problem 2 (by hand: a tool error is not the end)

The scripted stand-in sends three messages: a tool call `c1` to a tool named `plus` with a=2, b=2 (no such tool is registered; only `add` is); a tool call `c2` to `add` with a=2, b=2; a final message "2 + 2 = 4". Count c as in the lesson's runtime: every accepted attempt, including a failed one, uses one unit of the tool budget. Trace the agent loop with rules R1 to R6 and give n and c after every row.

**Worked solution.**

1. Row 1. State waiting_for_model. The model is asked (n = 1); event tool_call c1. Rule R1. State running_tool. c = 0.
2. Row 2. State running_tool. The attempt is accepted (c = 1); `plus` is not registered, so the event is tool_error. Rule R6. State waiting_for_model. The run continues: the error goes back to the model.
3. Row 3. State waiting_for_model. Ask (n = 2); event tool_call c2. Rule R1. State running_tool.
4. Row 4. State running_tool. Accepted (c = 2); add(2, 2) = 4; event tool_ok. Rule R5. State waiting_for_model.
5. Row 5. State waiting_for_model. Ask (n = 3); event final. Rule R2. State done.

Totals: n = 3, c = 2, of which one attempt failed. The check:

<!-- run:H001-16 -->
```python
# Problem 2 check: an unknown tool, a repair, then a final message. Scripted stand-in, no model.
RULES = {("waiting_for_model", "tool_call"): ("R1", "running_tool"),
         ("waiting_for_model", "final"): ("R2", "done"),
         ("running_tool", "tool_ok"): ("R5", "waiting_for_model"),
         ("running_tool", "tool_error"): ("R6", "waiting_for_model")}
TOOLS = {"add": lambda a, b: a + b}
script = iter([{"type": "tool_call", "id": "c1", "name": "plus", "arguments": {"a": 2, "b": 2}},
               {"type": "tool_call", "id": "c2", "name": "add", "arguments": {"a": 2, "b": 2}},
               {"type": "final", "text": "2 + 2 = 4"}])
state, n, c, pending = "waiting_for_model", 0, 0, None
row = 0
while state not in ("done", "failed"):
    if state == "waiting_for_model":
        message = next(script)
        n += 1
        event = message["type"]
        pending = message
    else:
        c += 1                                   # every accepted attempt counts, as in the runtime
        function = TOOLS.get(pending["name"])
        if function is None:
            event = "tool_error"
        else:
            value = function(**pending["arguments"])
            print(f"   {pending['id']}: tool returned {value}")
            event = "tool_ok"
    rule, after = RULES[(state, event)]
    row += 1
    print(f"{row}  {state:<18} {event:<10} {rule}  {after:<18} n={n} c={c}")
    state = after
```
<!-- out:H001-16 -->
```text
1  waiting_for_model  tool_call  R1  running_tool       n=1 c=0
2  running_tool       tool_error R6  waiting_for_model  n=1 c=1
3  waiting_for_model  tool_call  R1  running_tool       n=2 c=1
   c2: tool returned 4
4  running_tool       tool_ok    R5  waiting_for_model  n=2 c=2
5  waiting_for_model  final      R2  done               n=3 c=2
```

### Problem 3 (find and repair the error)

A colleague's controller allows C = 3 tool calls. Its budget check is written `if c > C: refuse`. Find what it does wrong, show it with a run, and repair it.

<!-- run:H001-17 -->
```python
# Problem: an off-by-one tool budget. C = 3 tool calls are allowed.
def accepted_calls(C, requested, check):
    c = 0
    for _ in range(requested):
        if check(c, C):
            break                     # refuse: budget exhausted
        c += 1                        # accept and dispatch one call
    return c

wrong = lambda c, C: c > C            # refuses only once c has gone PAST C
right = lambda c, C: c >= C           # refuses as soon as c has reached C
for C in (0, 1, 3, 10):
    print(f"C={C}: wrong check accepts {accepted_calls(C, 10, wrong)}, right check accepts {accepted_calls(C, 10, right)}")
```
<!-- out:H001-17 -->
```text
C=0: wrong check accepts 1, right check accepts 0
C=1: wrong check accepts 2, right check accepts 1
C=3: wrong check accepts 4, right check accepts 3
C=10: wrong check accepts 10, right check accepts 10
```

**Worked solution.** Trace C = 3 by hand with the wrong check. c = 0: is 0 > 3? No, accept, c = 1. c = 1: 1 > 3? No, c = 2. c = 2: no, c = 3. c = 3: is 3 > 3? No, accept, c = 4. c = 4: 4 > 3, refuse. Four calls accepted, one more than the budget. The proof of the lesson's invariant fails at its step 5: the check must guarantee c < C before the increment, and `not (c > C)` only guarantees c ≤ C, so the increment can reach C + 1. For nonnegative integers C and `requested`, the wrong check accepts `min(requested, C + 1)` calls; the right check accepts `min(requested, C)`. The wrong version exceeds its budget only when at least C + 1 calls are requested. With ten requests and C = 10, both accept ten calls; the input ends before the faulty boundary is reached. With C = 0 and at least one request, the wrong version still accepts one forbidden call. The repair is `c >= C`, the runtime's own line `if result.tool_calls >= max_tool_calls:`. How to notice such a mistake in general: test C = 0, where an off-by-one permits a forbidden call, and C = 1, where it accepts twice the budget: (2 − 1)/1 = 1, a 100% excess. For C = 0 a relative percentage is undefined because it would divide by zero.

### Problem 4 (explain aloud)

Explain to a colleague, in a few sentences, why a run that ends in the state `finished` has not been shown to have succeeded, and what you would need to say that it succeeded.

**Model answer.** "Finished means the protocol ended normally: the model sent a well-formed final message, and the harness accepted it. It is a statement about the shape of the conversation, not about the answer. In this lesson's runtime, a final message that says 17 + 25 = 99 finishes exactly like one that says 42, even though the tool's recorded result is 42. To say the run succeeded I need a criterion for the task, written before I look at the outputs, and a check of the final answer against that criterion using something other than the model: an independent calculation, or the tool's result read from the log. Then I report both: how many runs finished, and how many of those passed the criterion."

### Problem 5 (coding: a new pure tool with tests)

The original Checkpoint asks for "a new pure tool with independently specified success and failure tests". Add a tool `sub(a, b)` that returns a − b, with the four argument checks, and a `unittest` suite whose expected values come from hand arithmetic, including a case that shows the order of arguments matters.

<!-- run:H001-18 -->
```python
import unittest

def sub(a, b):
    return a - b

TOOLS = {"sub": {"schema": {"a": int, "b": int}, "function": sub}}

def call_tool(name, arguments):
    if name not in TOOLS:
        return {"ok": False, "error": f"unknown tool {name!r}; available tools: {', '.join(sorted(TOOLS))}"}
    schema = TOOLS[name]["schema"]
    missing = [k for k in schema if k not in arguments]
    extra = [k for k in arguments if k not in schema]
    if missing:
        return {"ok": False, "error": f"tool {name!r}: missing argument {missing[0]!r}"}
    if extra:
        return {"ok": False, "error": f"tool {name!r}: unexpected argument {extra[0]!r}"}
    for key, kind in schema.items():
        if type(arguments[key]) is not kind:
            return {"ok": False, "error": f"tool {name!r}: argument {key!r} must be {kind.__name__}"}
    return {"ok": True, "value": TOOLS[name]"function" (not included in public edition)}

class SubTests(unittest.TestCase):
    def test_success_values_from_hand_arithmetic(self):
        self.assertEqual(call_tool("sub", {"a": 10, "b": 3}), {"ok": True, "value": 7})
        self.assertEqual(call_tool("sub", {"a": 3, "b": 10}), {"ok": True, "value": -7})   # order matters
        self.assertEqual(call_tool("sub", {"a": 0, "b": 0}), {"ok": True, "value": 0})

    def test_each_kind_of_bad_call_is_refused(self):
        for arguments in ({"a": 1}, {"a": 1, "b": 2, "c": 3}, {"a": 1, "b": "2"}, {"a": True, "b": 2}):
            result = call_tool("sub", arguments)
            self.assertFalse(result["ok"])
            self.assertNotIn("value", result)
        result = call_tool("subtract", {"a": 1, "b": 2})
        self.assertFalse(result["ok"])
        self.assertNotIn("value", result)

suite = unittest.defaultTestLoader.loadTestsFromTestCase(SubTests)
result = unittest.TestResult()
suite.run(result)
print("tests run:", result.testsRun, "| failures:", len(result.failures), "| errors:", len(result.errors))
print(call_tool("sub", {"a": 1, "b": "2"}))
```
<!-- out:H001-18 -->
```text
tests run: 2 | failures: 0 | errors: 0
{'ok': False, 'error': "tool 'sub': argument 'b' must be int"}
```

**Worked solution.** The program above is one solution. The parts to check:

1. The expected values come from hand arithmetic, not from calling `sub`: 10 − 3 = 7; 3 − 10 = −7; 0 − 0 = 0. The second case is chosen so that a version that computed b − a, or a + b, would fail: 3 + 10 = 13 and 10 − 3 = 7 are both different from −7.
2. The failure test covers each kind of bad call: missing (`{"a": 1}`), extra (`c`), wrong type (`"2"`), boolean (`True`), and an unknown name (`subtract`). For each it checks `ok` is False *and* that no `value` was produced.
3. `unittest.TestResult()` collects the outcome without printing a report; `testsRun` confirms that both tests ran (lesson [035](../../lessons/04_python/035_errors_modules_and_testing.md) explains why to check the count). Output: two tests, no failures, no errors, and the refusal message for a string argument.

### Problem 6 (connects to machine learning: a real tool-round limit)

In [`bedrock_app.py`](../../../code/cloud/enterprise/app/bedrock_app.py), `BedrockChat.ask` runs `for model_call in range(self.max_tool_rounds + 1)`. With `max_tool_rounds = 4`: (a) a model that asks for tools on every call: how many model calls, how many tool rounds, and which stop reason? (b) a model that asks for tools twice and then answers? (c) Why does the loop allow one more model call than tool rounds?

**Worked solution.** By hand, for (a): `range(5)` gives model_call = 0, 1, 2, 3, 4. At 0, 1, 2, 3 the model asks for tools, `model_call == 4` is false, and the tools run: four tool rounds. At model_call = 4 the model asks again; `model_call == self.max_tool_rounds` is true, so the loop breaks *without* running the tools (the docstring: "its result could never be sent back"). Five model calls, four tool rounds, stop reason `tool_round_limit`. For (b): calls 0 and 1 ask for tools (two rounds), call 2 answers: three model calls, two rounds, `end_turn`. For (c): the last tool round's results must be sent back to the model, and that takes one more model call; without it, the model's work in round 4 would be wasted. The check below copies the loop's shape with a scripted stand-in in place of the Bedrock client.

<!-- run:H001-19 -->
```python
# The loop shape of BedrockChat.ask() in code/cloud/enterprise/app/bedrock_app.py, with a scripted
# stand-in in place of the Bedrock client. No network, no model.
def ask(model, max_tool_rounds):
    model_calls = tool_rounds = 0
    for model_call in range(max_tool_rounds + 1):
        model_calls += 1
        stop_reason = model()
        if stop_reason != "tool_use":
            return "end_turn", model_calls, tool_rounds
        if model_call == max_tool_rounds:
            break                      # a tool result could not be sent back, so the tool is not run
        tool_rounds += 1               # run the requested tools; their results go to the next call
    return "tool_round_limit", model_calls, tool_rounds

def always_tools():
    return "tool_use"

def tools_then_answer(k):
    replies = iter(["tool_use"] * k + ["end_turn"])
    return lambda: next(replies)

for R in (0, 1, 4):
    print(f"max_tool_rounds={R}: always asks for tools ->", ask(always_tools, R))
print("max_tool_rounds=4: two tool rounds, then an answer ->", ask(tools_then_answer(2), 4))
print("max_tool_rounds=4: four tool rounds, then an answer ->", ask(tools_then_answer(4), 4))
```
<!-- out:H001-19 -->
```text
max_tool_rounds=0: always asks for tools -> ('tool_round_limit', 1, 0)
max_tool_rounds=1: always asks for tools -> ('tool_round_limit', 2, 1)
max_tool_rounds=4: always asks for tools -> ('tool_round_limit', 5, 4)
max_tool_rounds=4: two tool rounds, then an answer -> ('end_turn', 3, 2)
max_tool_rounds=4: four tool rounds, then an answer -> ('end_turn', 5, 4)
```

The output agrees: (5, 4) with `tool_round_limit` for (a), (3, 2) with `end_turn` for (b), and (5, 4) with `end_turn` when the model answers exactly on the last allowed call. Call `max_tool_rounds` the round budget R. One round is a batch of tool requests from one model response. This loop permits at most R rounds and R + 1 model turns. `_run_tools` walks every `toolUse` block in that response, so R bounds individual tool calls only when each round contains at most one call. A local batch with three valid requests ran three functions in one round; R = 1 is not an individual-call budget C = 1. The lesson's earlier C counts individual accepted attempts. Here a model turn is one pass through `ask`; transport retries inside `converse` have a separate attempt count.

### Problem 7 (hard: test the duplicate-ID argument on every short script)

The lesson's proof says a repeated ID can never cause a second dispatch, *because* membership is checked before dispatch. Test the argument, and test that the order matters: enumerate every script of 1 to 5 tool calls whose IDs are drawn from {w, x, y, z}, followed by a final message, with M = 6 and C = 3. Run each script with the runtime's order (check, then effect) and with the wrong order (effect, then check). Count scripts in which some ID is dispatched twice, and scripts with more than C dispatches. Predict the counts before running.

**Worked solution.** Predictions. Number of scripts: 4 + 4² + 4³ + 4⁴ + 4⁵ = 4 + 16 + 64 + 256 + 1024 = 1364. With the runtime's order there should be no double dispatch and never more than 3 dispatches (the two invariants). Which scripts finish? Those whose IDs are all different and that need at most 3 tool calls: lengths 1, 2, 3 with distinct IDs, 4 + 4·3 + 4·3·2 = 4 + 12 + 24 = 40. Which exhaust the tool budget? Those whose first four IDs are all different (the fourth call is refused by the budget): length 4 with distinct IDs, 4·3·2·1 = 24, plus length 5 whose first four are distinct, 24 × 4 = 96, total 120. Every other script repeats an ID among its first calls before the budget check is reached: 1364 − 40 − 120 = 1204 protocol errors. With the wrong order, every one of the 1204 protocol-error scripts has already run the repeated ID a second time when the check notices it, so 1204 double dispatches; and the 120 budget-exhausted scripts have run their fourth call before the budget check refused it. That is only part of the over-budget count: a repeated fourth ID also runs before its duplicate check. There are 4·3·2·3 = 72 such scripts of length 4 and 72·4 = 288 of length 5, making 360 more. Total predicted over-budget scripts: 120 + 360 = 480.

**In Python, line by line.** `product("wxyz", repeat=length)` enumerates ordered tuples of the chosen length. Every position can independently contain w, x, y or z; repeats are allowed. For length 2, `(w, x)` and `(x, w)` are different scripts, and `(w, w)` is included. There are four choices at each position, so the count is `4**length`. The outer `for length in range(1, 6)` collects lengths 1 through 5. A script here is the tuple of IDs; `run` turns it into call messages and appends a final message. The official [`itertools.product` documentation](https://docs.python.org/3.13/library/itertools.html#itertools.product) calls this the "Cartesian product of the input iterables" and relates it to nested loops.

<!-- run:H001-20 -->
```python
from itertools import product

def run(ids, check_first, M=6, C=3):
    """Tool calls with the given IDs, then a final message. Returns (end state, dispatches per ID)."""
    used, dispatched = set(), {}
    script = [{"type": "tool_call", "id": i} for i in ids] + [{"type": "final"}]
    for message in script[:M]:
        if message["type"] == "final":
            return "finished", dispatched
        if not check_first:                                   # the wrong order: effect first
            dispatched[message["id"]] = dispatched.get(message["id"], 0) + 1
        if message["id"] in used:
            return "protocol_error", dispatched
        if len(used) >= C:
            return "budget_exhausted", dispatched
        used.add(message["id"])
        if check_first:                                       # the runtime's order: check, then effect
            dispatched[message["id"]] = dispatched.get(message["id"], 0) + 1
    return "budget_exhausted", dispatched

scripts = [ids for length in range(1, 6) for ids in product("wxyz", repeat=length)]
for check_first in (True, False):
    states, doubled, over_budget = {}, 0, 0
    for ids in scripts:
        state, dispatched = run(ids, check_first)
        states[state] = states.get(state, 0) + 1
        doubled += any(count > 1 for count in dispatched.values())
        over_budget += sum(dispatched.values()) > 3
    print("check before dispatch" if check_first else "check after dispatch ",
          "| scripts:", len(scripts), "| an ID run twice:", doubled, "| more than C = 3 runs:", over_budget)
    print("   end states:", dict(sorted(states.items())))
```
<!-- out:H001-20 -->
```text
check before dispatch | scripts: 1364 | an ID run twice: 0 | more than C = 3 runs: 0
   end states: {'budget_exhausted': 120, 'finished': 40, 'protocol_error': 1204}
check after dispatch  | scripts: 1364 | an ID run twice: 1204 | more than C = 3 runs: 480
   end states: {'budget_exhausted': 120, 'finished': 40, 'protocol_error': 1204}
```

The output confirms every count: 1364 scripts; end states 40 finished, 120 budget exhausted, 1204 protocol errors in both versions (the *verdicts* are the same); zero double dispatches and zero over-budget scripts with the right order; 1204 double dispatches and 480 scripts with more than three runs with the wrong order. An independent count gives the same 480: in the wrong order the fourth tool call is dispatched before any check can refuse it, whether it repeats an earlier ID or is a fourth new one. So a script dispatches more than three times exactly when its first three IDs are all different and it has a fourth call: 4 · 3 · 2 = 24 such prefixes, times 4 choices for the fourth ID, is 96 scripts of length 4, plus 96 × 4 = 384 of length 5, total 480. The verdicts agreeing while the effects differ is the lesson in one line: a check that reports correctly can still be too late.

## Notebook

The companion notebook is the workbench for this lesson: [`notebooks/prereq_steps/pqH001_state_machines_tools_and_evidence.ipynb`](../../../notebooks/prereq_steps/pqH001_state_machines_tools_and_evidence.ipynb). It follows the lesson's order. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after each cell it says what to notice. Values that you can change are marked `# <- edit me`: the door's events, the script of the scripted stand-in and the budgets M and C, the tool calls sent through the four checks, the claims checked against the log, the damage done to a log, and the probability q of the step-limit plot. It runs the course's own `runtime.py` once, draws this lesson's figures, and ends with five "Try it" exercises with worked answers that run. It writes files only inside a temporary folder that it removes at the end.

## Sources

Every page below was opened on 2026-12-08, and each quotation in the added layer was checked against the page. The Python pages are the documentation for version 3.13, the interpreter that ran every snippet (3.13.5).

**Primary sources**

1. Python Software Foundation. *The Python Standard Library*, "json: JSON encoder and decoder". https://docs.python.org/3.13/library/json.html (accessed 2026-12-08). Used for: `dumps` and `loads`; `sort_keys`; no newlines with the default `indent`. Section: evidence.
2. Python Software Foundation. *The Python Standard Library*, "Built-in Functions": `open` (the modes `'a'`, `'w'`, `'x'`), `isinstance`, `next`, `iter`, `bool`. https://docs.python.org/3.13/library/functions.html (accessed 2026-12-08). Sections: the data language (bool as a subclass of int); the Python objects (`next` and `StopIteration`); evidence (append mode).
3. Python Software Foundation. *The Python Standard Library*, "dataclasses: Data Classes". https://docs.python.org/3.13/library/dataclasses.html (accessed 2026-12-08). Used for: generated `__init__` and `__repr__`; annotations are not examined except for `ClassVar` and `InitVar`. Section: the Python objects.
4. Python Software Foundation. *The Python Standard Library*, "copy: Shallow and deep copy operations". https://docs.python.org/3.13/library/copy.html (accessed 2026-12-08). Used for: the definitions of shallow and deep copy. Section: the Python objects.
5. Python Software Foundation. *The Python Language Reference*, chapter 3, "Data model", section on class instances. https://docs.python.org/3.13/reference/datamodel.html (accessed 2026-12-08). Used for: instances made callable by `__call__`. Section: the Python objects.
6. Python Software Foundation. *The Python Standard Library*, "re: Regular expression operations". https://docs.python.org/3.13/library/re.html (accessed 2026-12-08). Used for: `match` against `fullmatch`; character classes and `{m,n}`, `?`, `\d`, `+`. Section: the data language.
7. Python Software Foundation. *The Python Standard Library*, "hashlib: Secure hashes and message digests". https://docs.python.org/3.13/library/hashlib.html (accessed 2026-12-08). Used for: `sha256()` and `hexdigest()`. Section: evidence (hash chain).
8. Python Software Foundation. *The Python Standard Library*, "random: Generate pseudo-random numbers". https://docs.python.org/3.13/library/random.html (accessed 2026-12-08). Used for: separate seeded `Random` instances; reproducibility by seed; the range of `random()`. Section: the investigation.
9. JSON Lines. https://jsonlines.org/ (accessed 2026-12-08). Used for: the three rules of the format (UTF-8, one JSON value per line, `\n` terminator) and "a great format for log files". Section: evidence.
10. JSON Schema. *Understanding JSON Schema*, "object" reference. https://json-schema.org/understanding-json-schema/reference/object (accessed 2026-12-08). Used for: `required` and `"additionalProperties": false`. Section: the data language.
11. Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., Cao, Y. "ReAct: Synergizing Reasoning and Acting in Language Models" (submitted 6 October 2022). https://arxiv.org/abs/2210.03629 (accessed 2026-12-08). Used for: the interleaving of reasoning traces and actions that the agent loop formalizes; the error classes are quoted through chapter 35, which cites the paper's pages. Sections: the agent loop; step limits.

12. Python Software Foundation. *The Python Standard Library*, "math: Mathematical functions", `log`. https://docs.python.org/3.13/library/math.html#math.log (accessed 2026-12-08). "With one argument, return the natural logarithm of x (to base e)." Used for the investigation.

13. Python Software Foundation. *The Python Standard Library*, "itertools", `product`. https://docs.python.org/3.13/library/itertools.html#itertools.product (accessed 2026-12-08). Used for ordered sequences with repetition and the script counts in Problem 7.

**Secondary sources to expand with**

1. Wikipedia. "Finite-state machine". https://en.wikipedia.org/wiki/Finite-state_machine (accessed 2026-12-08). The general definition ("can be in exactly one of a finite number of states at any given time"), the classic turnstile example, and state-transition tables; a second telling of Idea 1 of the first section.
2. The repository's own chapter 35, section 35.10, and `code/19_moe_rag_agents.py`: the same loop with a regular-expression parser and a real small model filling in the messages, with the failure modes that appear when it does.
3. The repository's own chapter 61: what an evaluation must log and report when runs are retried, gated and monitored.

**Unverified**

- "Changing even one character of the text gives a different fingerprint, in practice" (the hash chain idea) is the standard expectation for a cryptographic hash function such as SHA-256; the hashlib page does not state it, and this lesson did not open a page that does. The snippet shows it for one edit only.
