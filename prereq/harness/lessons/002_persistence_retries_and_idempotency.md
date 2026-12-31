# 002 Persistence, retries, and idempotent effects

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each content section is followed by a "Step by step" part that slows it down: how to say each rule aloud, how to think about it, a trace by hand with no step skipped, the same thing in Python line by line, and a picture. As in lesson 001, "by hand" in this part of the course means a **trace**: a table with one row per step that shows the state before, the event, the rule that applies, and the state after. Fill it in on paper, then run the program that prints the same table. A "crash" in a snippet is either an exception raised on purpose at a chosen step (in the same process) or, where the lesson says so, a child process ended with `os._exit`. A "network" is a few lines of Python that lose a request or a reply when told to. No snippet calls a real model, a real service or the network.

## Prerequisites

Read [001](001_state_machines_tools_and_evidence.md), especially the difference between a model request, a tool result, and task success. Use Python [files and validation](../../lessons/04_python/036_files_and_data_validation.md), [exceptions](../../lessons/04_python/035_errors_modules_and_testing.md), and [classes](../../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md). Elementary [logic](../../lessons/02_algebra/009_sets_intervals_and_logic.md) and [invariants](../../lessons/04_python/032_control_flow_and_invariants.md) support the proofs. This lesson introduces databases and transactions locally; no database course is assumed.

The first harness held history in Python memory. A terminated process loses that memory. Now build a persistence component that survives specified process exits. Its tool changes a toy integer counter. There is no model service or arbitrary command executor. The [project protocol](../projects/02_recovery/PROTOCOL.md) defines the implemented scope.

## Learning goals

Distinguish acceptance, execution, observation, and completion. Design durable intent before action. Explain an ambiguous outcome without turning uncertainty into a false success or failure. Derive a scoped at-most-once effect guarantee using stable keys and atomic storage. Implement recovery, test interruption boundaries, and explain what remains unproved about power loss, external services, and arbitrary shell commands.

## Mental model

Imagine a coordinator with a notebook and a workshop with its own ledger. The coordinator writes “request A: add seven,” asks the workshop to perform it, then writes the returned receipt. If the coordinator disappears between the workshop's action and recording the receipt, its notebook contains an unanswered request. The workshop may already have completed the work.

The two records serve different authorities. The coordinator's notebook records what it accepted and learned. The workshop's ledger records effects it owns. Copying the notebook does not give the coordinator authority to reverse an effect. Writing “done” before asking the workshop creates a different defect: a crash can leave a false completion record for work never performed.

The analogy needs machinery. Paper notes are not database transactions, and writing bytes does not automatically guarantee survival under every hardware failure. We will delegate atomic storage to SQLite, name its assumptions, and test abrupt process termination. This lesson proves a property of a small protocol under assumptions; it does not prove every layer from application code through physical storage.

## Speaking the language

- **Persistence:** state retained outside a process so a later process can read it. A file is one persistence mechanism; a global Python variable is not.
- **Durability:** a committed change survives failures within the storage system's stated assumptions. Specify which failures. A process-exit test is not a power-loss test.
- **Database:** an organized store with operations for reading and changing related records. A **table** groups records called rows; a **column** names one field of a row.
- **SQL:** the language used here to request database operations. SQL source and bound parameter values are separate inputs, just as shell source and an argument vector are different objects.
- **Primary key:** a column whose value uniquely identifies a row. The database rejects two rows with the same key. Uniqueness does not mean authenticity.
- **Transaction:** a group of database changes committed as a unit or rolled back. **Commit** makes the group accepted by the storage system; **rollback** abandons its uncommitted changes.
- **Atomicity:** observers and recovery do not accept a transaction's half-finished update as a committed whole. It does not mean “the entire distributed workflow occurs instantaneously.”
- **Intent:** a persisted description of an accepted operation that may still need execution or reconciliation.
- **Receipt:** the tool's saved result associated with a particular operation. A historical receipt need not equal the current state after later work.
- **Retry:** another attempt to obtain an operation's result. Whether it repeats the effect depends on the operation contract.
- **Idempotent:** applying an operation again has the same relevant state effect as applying it once. State the operation and what equality means.
- **Deduplication key:** a stable identifier used by the effect owner to recognize the same operation. A new key describes a new operation to that owner.
- **Reconciliation:** comparing available evidence to decide the state of uncertain work. In this project, asking the keyed tool again returns its original receipt or applies the previously unapplied effect.

Read `J[k] = pending(a)` as “journal entry k records an accepted amount a with no saved receipt.” Read `L[k] = (a,r)` as “the ledger binds operation k to amount a and original receipt r.” Pending describes the coordinator's knowledge. It is not a statement that no effect happened.

## Derive the uncertainty window

Let the coordinator have three durable states for a request: absent, pending, or completed. Let the tool have two relevant states: no keyed effect, or one committed keyed effect. The ordinary path is:

```text
(absent, no effect)
  -- commit intent --> (pending, no effect)
  -- commit tool   --> (pending, one effect)
  -- save receipt  --> (completed, one effect)
```

The state `(pending, one effect)` is normal. It can exist for a short interval during every successful call. A crash merely makes that interval visible when the process restarts. Reversing the order of the first two steps creates an effect without an accepted durable request. Reversing the last two creates a completed request without an effect.

Suppose an ordinary tool increments a counter and returns no durable key. The coordinator records intent, sends the request, then loses contact. Two worlds match its local evidence: the request never reached the tool, or the tool incremented the counter and its response was lost. Retrying repairs the first world but repeats the effect in the second. Refusing to retry avoids duplication in the second but leaves the first unfinished. No decision based solely on this identical local evidence can guarantee both outcomes. Additional protocol support or reconciliation evidence is needed.

This is an indistinguishability argument: equal observations can hide different realities. It is not a claim that all distributed computation is impossible. The tool can supply a stable keyed receipt, an externally queryable operation status, a conditional update, or a transaction that changes what the coordinator can know and do.

### Step by step: what a crash loses, the uncertainty window, the double charge, and the two delivery guarantees

This part traces each claim of the section: an exception that models losing the run's progress while its committed effects survive; the four ordinary state pairs, with what a restart sees after a crash in each gap; the double charge (a retry after a lost reply runs the effect twice); and the exact meaning of "at most once" and "at least once".

#### Idea 1: a crash loses memory; committed effects can survive

**Say it aloud.** "The process crashed after the effect and before the record." By meaning: "the change in the outside world happened; the program's note that it happened did not get written, and the program's memory is gone." For this committed-counter example, do not say "the crash undid the step". A process crash loses volatile memory. A committed effect survives within the storage system's stated failure assumptions; an uncommitted database update can roll back, and a buffered file write may never reach the file. In this first simulation, each counter change stands for an already committed external effect.

**How to think about it.**

1. *What is in the run's memory?* Python objects: lists, dictionaries, counters. They live in the process. When the process ends, they are gone (the original: "A terminated process loses that memory").
2. *Where do the effects live?* Outside the process: a file, a database, a bank, a counter in another program. Ask which changes committed and which bytes reached storage; being outside the process alone does not establish durability.
3. *What does a restart know?* Only what it can recover from surviving records. Here it has no saved progress and starts from the beginning.
4. *What goes wrong then?* In this unkeyed simulation, restarting from the beginning repeats every effect that survived the crash.

**By hand, every step.** Three requests A = 7, B = 5, C = 3 must each add their amount to an outside counter, once. The intended total is 7 + 5 + 3 = 15. The run crashes at step 2, after B's effect and before B is recorded.

| step | event | outside counter after | run's memory `done` after |
| --- | --- | --- | --- |
| 1 | A: add 7, record A | 0 + 7 = 7 | [A] |
| 2 | B: add 5 | 7 + 5 = 12 | [A] (B not recorded yet) |
| 2 | crash | 12 | gone |
| restart 1 | A: add 7 | 12 + 7 = 19 | [A] |
| restart 2 | B: add 5 | 19 + 5 = 24 | [A, B] |
| restart 3 | C: add 3 | 24 + 3 = 27 | [A, B, C] |

Final counter 27, against 15 intended: A and B each happened twice. Check by a different route: 27 − 15 = 12, which is exactly the counter at the moment of the crash (the effects that were repeated).

**In Python, line by line.**

<!-- run:H002-01 -->
```python
# What a crash loses. The run's memory is ordinary Python objects; the effects it caused
# live somewhere else (here: the dictionary `world`, standing for an external counter).
class Crash(Exception):
    """Stands for the process dying at a chosen step (raised on purpose, in-process)."""

world = {"counter": 0}                       # outside the run: survives the "crash"
requests = [("A", 7), ("B", 5), ("C", 3)]    # what the run must do, in order

def run(requests, crash_at=None):
    done = []                                # the run's memory: which requests finished
    for step, (call_id, amount) in enumerate(requests, start=1):
        world["counter"] += amount           # the effect
        if step == crash_at:
            raise Crash(f"died after the effect of step {step}, before recording it")
        done.append(call_id)                 # the record of the effect
    return done

try:
    run(requests, crash_at=2)
except Crash as error:
    print("crash:", error)
print("after the crash: world counter =", world["counter"], "| restart will not reuse the previous `done` list")

done = run(requests)                         # a restart knows nothing, so it starts again
print("after restarting from scratch:", done, "| world counter =", world["counter"])
print("intended total:", sum(amount for _, amount in requests))
```
<!-- out:H002-01 -->
```text
crash: died after the effect of step 2, before recording it
after the crash: world counter = 12 | restart will not reuse the previous `done` list
after restarting from scratch: ['A', 'B', 'C'] | world counter = 27
intended total: 15
```

1. `class Crash(Exception)` defines an exception type that stands for "the process died here". Raising it on purpose at a chosen step lets a snippet show a crash without killing the interpreter.
2. `world = {"counter": 0}` is created outside `run`, so it outlives any call to `run`: it plays the outside world.
3. Inside `run`, `done = []` creates a new list for that call. A returned list or a retained exception traceback can keep local objects alive after the call exits. This simulation starts a fresh call without recovering the previous list.
4. `enumerate(requests, start=1)` numbers the steps from 1. Each step makes the effect (`world["counter"] += amount`), then, unless this is the crash step, records it.
5. `raise Crash(...)` at step 2 exits `run` before `done.append` for B. The exception's traceback records the calls that led to the error and can retain the `run` frame and its local `done = ['A']`. Exiting a call is not immediate destruction of its objects ([Python data model](https://docs.python.org/3.13/reference/datamodel.html#traceback-objects)). Actual process termination loses that process's memory; raising here only models a restart that ignores the old progress.
6. Output line 2: the outside counter is 12 after the crash. The third line: a restart from scratch runs all three requests and the counter reaches 27, against the intended 15.

#### Idea 2: the four ordinary state pairs, and what a restart sees

**Say it aloud.** Read `(pending, one effect)` as "pending, one effect": "the coordinator's journal says the request is accepted with no receipt yet, and the tool has already applied it once." Read the original's `J[k] = pending(a)` as "journal entry k is pending with amount a".

**How to think about it.** Two records, two owners (the original's notebook and workshop ledger). The coordinator's journal has three states (absent, pending, completed); the tool has two (no effect, one effect). There are 3 × 2 = 6 pairs; the ordinary path visits four of them. A crash can happen in any gap between two steps. The question to ask at each gap: "after a restart, what does the journal say, and is it the whole truth?"

**By hand, every step.** The ordinary path, with a crash placed after each pair:

| crash after | journal on restart | tool on restart | what the journal alone suggests | truth |
| --- | --- | --- | --- | --- |
| nothing done | absent | no effect | no request | correct: nothing to do |
| commit intent | pending | no effect | "pending" | the effect did not happen |
| commit tool | pending | one effect | "pending" | the effect DID happen |
| save receipt | completed | one effect | completed | correct: nothing to do |

Rows 2 and 3 have the same journal entry and different truths. That is the original's "Two worlds match its local evidence". The journal cannot tell them apart; only the tool's record can.

**Picture.** Read the top row from left to right: the four ordinary pairs, joined by the three steps commit intent, commit tool, save receipt. Below each pair, an X marks a crash at that point, with what a restart sees. Look at the two middle columns: both say "restart sees: pending", one with "the effect did NOT happen" and one with "the effect DID happen". The red double arrow at the bottom joins them. The hatched box is `(pending, one effect)`: the original says this pair "is normal. It can exist for a short interval during every successful call." Conclude: the uncertainty is not caused by the crash; the crash only freezes a moment that every call passes through.

![Four boxes in a row, the ordinary journal and tool state pairs joined by commit intent, commit tool and save receipt; below each, an X with what a restart sees; the two middle restarts both see pending but differ in whether the effect happened](../../figures/H002_uncertainty_window.png)

#### Idea 3: the double charge, produced for real

**Say it aloud.** "No reply" is "the coordinator did not receive an answer". It is not "the tool did nothing" (the original's Translation practice: "Do not translate it into “the tool did nothing.”"). "Retry" is "send the same request again".

**How to think about it.** An attempt can end in three ways: the request is lost (the tool never sees it; no effect), the reply is lost (the tool ran it; effect; the coordinator sees nothing), or ok. The coordinator's observation for the first two is identical: "no reply". So any rule that decides from that observation alone treats both the same way. "Never retry" is wrong in the first world (the effect never happens); "retry until a reply" is wrong in the second (the effect happens twice).

**By hand, every step.** The tool adds 7 to a counter that starts at 0. Two worlds, two policies.

World 1, request lost then ok, policy "never retry":

1. Attempt 1. The request is lost. Counter stays 0. Coordinator sees: no reply.
2. Policy: never retry. Stop. Counter 0. Intended 7. Lost effect.

World 1, policy "retry until a reply":

1. Attempt 1. Request lost. Counter 0. No reply.
2. Retry. Attempt 2 ok: counter 0 + 7 = 7, reply arrives. Stop. Counter 7. Correct.

World 2, reply lost then ok, policy "never retry":

1. Attempt 1. The tool runs: counter 0 + 7 = 7. The reply is lost. No reply.
2. Stop. Counter 7. Correct, but the coordinator does not know it.

World 2, policy "retry until a reply":

1. Attempt 1. Counter 7. Reply lost. No reply.
2. Retry. Attempt 2: the tool runs again, counter 7 + 7 = 14. Reply arrives. Counter 14. **Double charge.**

In both worlds, attempt 1 looked the same to the coordinator: "no reply".

**In Python, line by line.**

<!-- run:H002-02 -->
```python
# The double charge, produced for real. The tool adds `amount` to a counter. The network between
# coordinator and tool is simulated: each attempt can lose the request or lose the reply.
def make_tool():
    state = {"counter": 0}
    def tool(amount):
        state["counter"] += amount
        return {"balance_after": state["counter"]}
    return tool, state

def send(tool, amount, fate):
    """One attempt. fate is 'ok', 'request_lost' or 'reply_lost'. Returns the reply or None."""
    if fate == "request_lost":
        return None                      # the tool never saw the request
    reply = tool(amount)                 # the tool runs: the effect happens
    if fate == "reply_lost":
        return None                      # ... but the coordinator never sees the reply
    return reply

def coordinator(policy, fates):
    tool, state = make_tool()
    seen = []
    for fate in fates:
        reply = send(tool, 7, fate)
        seen.append("reply" if reply else "no reply")
        if reply is not None or policy == "never retry":
            break
    return seen, state["counter"]

for world, fates in [("request lost, then ok", ["request_lost", "ok"]),
                     ("reply lost, then ok", ["reply_lost", "ok"])]:
    for policy in ("never retry", "retry until a reply"):
        seen, counter = coordinator(policy, fates)
        print(f"{world:<22} | {policy:<20} | coordinator saw {seen} | counter = {counter} (intended 7)")
```
<!-- out:H002-02 -->
```text
request lost, then ok  | never retry          | coordinator saw ['no reply'] | counter = 0 (intended 7)
request lost, then ok  | retry until a reply  | coordinator saw ['no reply', 'reply'] | counter = 7 (intended 7)
reply lost, then ok    | never retry          | coordinator saw ['no reply'] | counter = 7 (intended 7)
reply lost, then ok    | retry until a reply  | coordinator saw ['no reply', 'reply'] | counter = 14 (intended 7)
```

1. `make_tool()` returns two things: a function `tool` that adds to a counter, and the dictionary `state` that holds the counter, so the caller can inspect it afterwards. The inner function can change `state["counter"]` because it changes the dictionary's contents; it does not rebind the name.
2. `send(tool, amount, fate)` is one attempt over the simulated network. For `request_lost` it returns `None` before calling the tool. For `reply_lost` it calls the tool (the effect happens) and then returns `None`.
3. `coordinator(policy, fates)` makes a fresh tool, then tries the fates in order. `seen` records only reply/no-reply labels; it omits the contents of each receipt. It stops when a reply arrives, or after the first attempt if the policy is "never retry".
4. The two nested loops try both policies in both worlds. Output: the four cases of the hand trace, with counters 0, 7, 7, 14. Before the retry decision, both worlds give the coordinator `None`, so the decision faces identical evidence. After a successful retry, the actual receipts differ: `{'balance_after': 7}` in the request-lost world and `{'balance_after': 14}` in the reply-lost world. The printed `seen` labels hide that later difference; only the first no-reply observation establishes the uncertainty used in the argument.

**Picture.** The left panel is the double charge as a sequence diagram: the coordinator's line on the left, the tool's on the right, time going down. Attempt 1 changes the counter from 0 to 7; its reply (dashed) ends in an X: lost. The coordinator retries; attempt 2 changes the counter from 7 to 14. The right panel is the same timeline with the repair of the next section: the key `pay_A` and amount 7 are written to the journal first, attempt 2 finds the key already applied, changes nothing and returns the original receipt 7. Conclude: the retry is the same in both panels; what differs is whether the receiver can recognise it.

![Two sequence diagrams side by side; without a key a retry after a lost reply moves the counter from 7 to 14; with an idempotency key the retry finds the key and returns receipt 7](../../figures/H002_double_charge.png)

#### Idea 4: at most once, at least once, stated exactly

Delivery describes how often one logical request reaches a receiver. An effect is the state change the receiver makes. A sender policy alone does not define either guarantee.

- **At-most-once delivery:** the logical request reaches the receiver zero or one times. This does not specify whether the sender retries; a transport could itself suppress duplicates.
- **At-least-once delivery:** the logical request eventually reaches the receiver one or more times, under the service's delivery assumptions. It does not by itself establish that execution succeeded or a reply reached the sender.
- **At-most-once effect:** the receiver commits the intended state change at most once, even if the request is delivered repeatedly. Eventual successful execution is a separate requirement for exactly one effect.

The simulation below assumes the network can lose a request or reply but cannot duplicate a delivery. Each arriving attempt executes once and each delivered reply confirms success. Under these assumptions, sending once gives zero or one effects; retrying until a successful reply gives one or more effects if that reply eventually arrives. A receiver that durably and atomically deduplicates the same key and arguments reduces those effects to one. The in-memory set models that receiver without crashes.

The table and snippet use `at-most-once` as shorthand for this simulation's send-once policy, and `at-least-once` for its retry-until-success policy. Those are examples under the assumptions, not general definitions. One send followed by two deliveries to the unkeyed add-seven tool would give 0 + 7 + 7 = 14. Real transports can redeliver: the [SQS delivery documentation](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/standard-queues-at-least-once-delivery.html) says "you might get that message copy again".

**Say it aloud.** "With eventual successful execution, repeated delivery to a receiver that atomically deduplicates the same key and arguments gives one committed effect." Do not call this exactly-once delivery: several messages can reach the receiver. If none arrives, no effect occurs.

**How to think about it.** Separate delivery, execution, and observation. In this simulation, a lost request leaves the send-once policy with zero effects. Lost replies can make the retry policy repeat an unkeyed effect without bound. The keyed receiver permits at most one effect; a successful reply establishes that it occurred.

**By hand, every step.** Count effects in four worlds.

| world | at-most-once | at-least-once | at-least-once + key |
| --- | --- | --- | --- |
| ok | send 1 → effect 1 | send 1 → effect 1 | send 1 → effect 1 |
| request lost, then ok | send 1 (lost) → 0 | send 2 → 0 + 1 = 1 | send 2 → 1 |
| reply lost, then ok | send 1 (effect, reply lost) → 1 | send 2 → 1 + 1 = 2 | send 2 → 1 (second send finds the key) |
| reply lost twice, then ok | send 1 → 1 | send 3 → 1 + 1 + 1 = 3 | send 3 → 1 |

**In Python, line by line.**

<!-- run:H002-03 -->
```python
# At-most-once, at-least-once, and at-least-once delivery to a keyed (idempotent) receiver.
# Count how many times the effect happens in each world.
def deliver(policy, fates):
    effects, ledger, attempts = 0, set(), 0
    for fate in fates:
        attempts += 1
        if fate != "request_lost":                       # the receiver got this attempt
            if policy == "at-least-once + key":
                if "k1" not in ledger:
                    ledger.add("k1")
                    effects += 1
            else:
                effects += 1
        replied = fate == "ok"
        if policy == "at-most-once" or replied:
            break
    return effects, attempts

worlds = {"ok": ["ok"], "request lost, then ok": ["request_lost", "ok"],
          "reply lost, then ok": ["reply_lost", "ok"], "reply lost twice, then ok": ["reply_lost", "reply_lost", "ok"]}
policies = ["at-most-once", "at-least-once", "at-least-once + key"]
print(f"{'world':<28}" + "".join(f"{p:>22}" for p in policies))
for world, fates in worlds.items():
    cells = []
    for policy in policies:
        effects, attempts = deliver(policy, fates)
        cells.append(f"effects {effects}, sends {attempts}")
    print(f"{world:<28}" + "".join(f"{c:>22}" for c in cells))
```
<!-- out:H002-03 -->
```text
world                                 at-most-once         at-least-once   at-least-once + key
ok                              effects 1, sends 1    effects 1, sends 1    effects 1, sends 1
request lost, then ok           effects 0, sends 1    effects 1, sends 2    effects 1, sends 2
reply lost, then ok             effects 1, sends 1    effects 2, sends 2    effects 1, sends 2
reply lost twice, then ok       effects 1, sends 1    effects 3, sends 3    effects 1, sends 3
```

1. `deliver(policy, fates)` counts `effects` and `attempts` (printed as "sends"). `ledger` is the keyed receiver's set of applied keys.
2. If the attempt's request arrives (`fate != "request_lost"`), the receiver acts: the keyed policy adds an effect only when the key `"k1"` is new; the other two always add one.
3. The loop stops after one attempt for at-most-once, or when a reply arrives.
4. Output: the hand table, cell for cell. The only column with "effects 1" in every row is the last.

**Picture.** The grid has one row per world and one column per policy; each cell gives the number of effects and a word: once (hatched lines), lost (cross-hatched), duplicated (dotted). Look down each column. The first column has one "lost" cell, the second has two "duplicated" cells, the third is "once" all the way down. Conclude: sending once can lose the operation, while retrying can duplicate it. Under this simulation's assumptions, the keyed receiver prevents duplication and the delivered success reply establishes completion.

![Effect counts for send-once, retry-until-success, and keyed-retry policies in four worlds where the network only loses requests or replies; only the keyed policy gives one effect in every displayed world](../../figures/H002_delivery.png)

**Common mistake.** Believing that a "sent" flag in the coordinator's own records fixes this. The original exercise 7 shows why: a flag written before sending can say "sent" when nothing arrived; a flag written after sending can be missing when the effect happened. Both flags live on the coordinator's side, and the coordinator's side cannot see the tool. The repair must involve the receiver (a key it checks, or a status it can be asked about).

**Why a researcher cares.** AWS Lambda is a hosted service that runs a function with a configured time limit for each invocation ([timeout documentation](https://docs.aws.amazon.com/lambda/latest/dg/configuration-timeout.html), checked 2026-12-08). Every model API call made by an evaluation or an agent goes over a network. In [`bedrock_app.py`](../../../code/cloud/enterprise/app/bedrock_app.py) a client-side timeout is deliberately not retried (lines 251 to 263): `converse` turns it into a `BedrockError` at once, and its docstring gives the reason, "a second wait of the same length would not fit in the Lambda timeout". A repeated model call changes nothing outside the provider; at worst it costs a second call; a tool call that writes a file, sends a message or starts a training job has a lasting effect, and a duplicate there corrupts the experiment. [Chapter 61](../../../tutorial/61_eval_and_test_infrastructure.md) (section 61.10) lists "Rerun passes after an HTTP failure" as a transport problem whose first attempt must be retained: you cannot interpret a retried result unless you know which world the first attempt was in.

## Prove the keyed tool property

Let B be the counter, and let L be a finite mapping from keys to pairs `(amount, receipt)`. A call `apply(k,a)` uses one tool transaction:

1. If k exists, require its recorded amount to equal a and return its recorded receipt. Do not change B.
2. Otherwise, compute `B' = B + a`, record `L[k] = (a,B')`, set B to B', and commit both changes together.

Here a is a positive bounded integer. The initial B is zero and L is empty. The invariant is `B = sum(amount for each key in L)`. Initially both sides are zero. An existing-key call leaves both sides unchanged. A new-key commit adds exactly a to both sides. An uncommitted transaction contributes neither update on successful recovery under the storage assumptions. Induction over committed transactions preserves the invariant.

For a fixed key, there is at most one transition from absent to present because the key is unique and writers serialize the check plus insert. Therefore that key contributes its amount at most once. Repeating `apply(k,a)` can run code and read storage many times while changing the counter once. “At most one effect” does not mean “one invocation.” Different keys are deliberately different operations, even when their amounts are equal.

Reject a different amount under an existing key. Otherwise, after one request `(k,7)`, a retry `(k,9)` would ambiguously reuse a receipt for a changed action. Matching IDs are insufficient: identity must bind the relevant arguments. An actual file-edit tool might also bind workspace identity, expected file version, patch contents, and permissions; the integer toy contract cannot supply those semantics automatically.

At-most-once effect is a safety property: no permitted history duplicates that key's contribution. Eventual completion is a liveness property: accepted work eventually finishes. It requires additional assumptions such as available storage, a running recovery worker, absence of permanent errors, and fair scheduling. A program that never executes anything meets an at-most-once bound but is not useful. Our finite tests demonstrate completion in their environments; they do not prove indefinite future availability.

### Step by step: the idempotency key, traced; the invariant proof, slowed; safety and liveness

#### Idea 1: the repair, step by step

An **idempotency key** is a label chosen by the sender for one intended operation, stored by the sender before the first attempt, sent with every attempt, and recorded by the receiver together with the effect. The receiver's rule is the original's `apply(k,a)`: if k is already recorded, return the recorded receipt (and refuse a different amount); otherwise make the effect and record `(k, amount, receipt)` in the same step.

**Say it aloud.** `L[k] = (a, r)` reads "the ledger binds key k to amount a and receipt r". `apply(k, a)` reads "apply k with amount a". By meaning: "perform the operation named k, unless it has already been performed, in which case report what it produced the first time."

**How to think about it.** Four questions, in order.

1. *When is the key chosen?* Once, before the first attempt, and written down (the journal entry). A key chosen inside the retry loop is a new key on every attempt (see the common mistake below).
2. *Who checks it?* The receiver, the owner of the effect. The original: "The effect owner enforces uniqueness inside its own transaction."
3. *Are the check and the effect one step?* They must be. If the receiver could crash between "make the effect" and "record the key", a retry would find no key and repeat the effect: the original's split-transaction control ("commits the effect separately from its key").
4. *What does a repeated request return?* The *original* receipt. Not the current balance; the original's worked example "Original receipt versus current state" explains why.

**By hand, every step.** The receiver starts with counter B = 0 and an empty ledger L. The coordinator has an empty journal J.

| step | actor | action | J after | B after | L after |
| --- | --- | --- | --- | --- | --- |
| 1 | coordinator | store key pay_A with amount 7, receipt unknown | {pay_A: (7, none)} | 0 | {} |
| 2 | coordinator → receiver | attempt 1: apply(pay_A, 7) | same | 0 + 7 = 7 | {pay_A: (7, 7)} |
| 3 | network | the reply is lost | same | 7 | same |
| 4 | coordinator → receiver | attempt 2: apply(pay_A, 7); pay_A is in L, amounts equal: return 7, change nothing | same | 7 | same |
| 5 | coordinator | reply 7 arrives; record it | {pay_A: (7, 7)} | 7 | same |
| 6 | someone | apply(pay_A, 9): pay_A is bound to 7, not 9: refuse | same | 7 | same |

The counter ends at 7, one effect, after two attempts.

**In Python, line by line.** The first part prints the six steps. The second part runs 2000 random histories of five operations each, through a network that loses requests and replies at random, and checks the receiver's invariant on each; it also runs every history against a tool with no key.

<!-- run:H002-04 -->
```python
# The repair: an idempotency key, chosen and stored BEFORE the first attempt, and a tool that
# records (key -> amount, receipt) in the same step as the effect.
class KeyedTool:
    def __init__(self):
        self.counter = 0
        self.ledger = {}                                 # key -> (amount, receipt)
    def apply(self, key, amount):
        if key in self.ledger:
            old_amount, receipt = self.ledger[key]
            if old_amount != amount:
                raise ValueError(f"key {key!r} is already bound to amount {old_amount}, not {amount}")
            return {"balance_after": receipt, "replayed": True}
        self.counter += amount                           # effect and record together
        self.ledger[key] = (amount, self.counter)
        return {"balance_after": self.counter, "replayed": False}

def send(tool, key, amount, fate):
    if fate == "request_lost":
        return None
    reply = tool.apply(key, amount)
    return None if fate == "reply_lost" else reply

tool = KeyedTool()
journal = {}                                             # the coordinator's durable notes
journal["pay_A"] = {"amount": 7, "receipt": None}        # 1. store the key and amount first
print("1. journal:", journal, "| counter:", tool.counter)
for attempt, fate in enumerate(["reply_lost", "ok"], start=1):
    reply = send(tool, "pay_A", 7, fate)                 # 2. attempt with the stored key
    print(f"2.{attempt} attempt {attempt}, fate {fate:<10} -> reply {reply} | counter {tool.counter} "
          f"| ledger {tool.ledger}")
    if reply is not None:
        journal["pay_A"]["receipt"] = reply["balance_after"]   # 3. record the receipt
        break
print("3. journal:", journal, "| counter:", tool.counter)

try:
    tool.apply("pay_A", 9)                               # same key, different amount
except ValueError as error:
    print("4. refused:", error)

# Check the invariant counter == sum of ledger amounts over many random histories.
import random
rng = random.Random(7)
histories = violations = duplicates_without_key = 0
for _ in range(2000):
    keyed, plain = KeyedTool(), {"counter": 0}
    intended = 0
    for op in range(5):
        amount = rng.randint(1, 9)
        intended += amount
        while True:
            fate = rng.choice(["ok", "request_lost", "reply_lost"])
            reply = send(keyed, f"op{op}", amount, fate)
            if fate != "request_lost":
                plain["counter"] += amount               # the same history without a key
            if reply is not None:
                break
    histories += 1
    violations += keyed.counter != sum(a for a, _ in keyed.ledger.values()) or keyed.counter != intended
    duplicates_without_key += plain["counter"] != intended
print("histories:", histories, "| keyed tool wrong:", violations, "| unkeyed tool wrong:", duplicates_without_key)
```
<!-- out:H002-04 -->
```text
1. journal: {'pay_A': {'amount': 7, 'receipt': None}} | counter: 0
2.1 attempt 1, fate reply_lost -> reply None | counter 7 | ledger {'pay_A': (7, 7)}
2.2 attempt 2, fate ok         -> reply {'balance_after': 7, 'replayed': True} | counter 7 | ledger {'pay_A': (7, 7)}
3. journal: {'pay_A': {'amount': 7, 'receipt': 7}} | counter: 7
4. refused: key 'pay_A' is already bound to amount 7, not 9
histories: 2000 | keyed tool wrong: 0 | unkeyed tool wrong: 1946
```

1. `KeyedTool.apply` is the receiver's rule. The branch for a known key returns the recorded receipt with `"replayed": True`, or raises if the amount differs. Otherwise `self.counter += amount` and `self.ledger[key] = (amount, self.counter)` happen together, with no point between them at which this program could be interrupted by a lost message.
2. `journal["pay_A"] = {...}` is step 1: the key and amount are written before any attempt.
3. The attempt loop uses the same key both times. Output lines 2.1 and 2.2: after attempt 1 the counter is 7 and the reply is `None` (lost); attempt 2 returns `balance_after 7` with `replayed True`, and the counter is still 7.
4. Line 3 records the receipt. Line 4 shows the refusal of a changed amount.
5. The random part: `random.Random(7)` is a seeded generator (lesson 001's investigation explains seeding). For each history and each of five operations, attempts continue until a reply arrives; each attempt's fate is drawn from three equally likely outcomes. `plain["counter"]` receives every amount whose request arrived, as a tool without a key would.
6. Output: of 2000 histories, the keyed tool was wrong in 0 (its counter always equalled the intended total and the sum of its ledger), and the tool without a key was wrong in 1946.

Check 1946 by a different route. For one operation, the tool without a key is right only if no "reply lost" happens before the first "ok". Request-lost attempts change nothing, so only the race between "ok" and "reply lost" matters, and the two are equally likely: the chance that "ok" comes first is 1/2. Five independent operations are all right with chance (1/2)^5 = 1/32 = 0.03125, so about 2000 × (1 − 0.03125) = 1937.5 histories are expected to be wrong. 1946 is close to that: the difference is 8.5 histories. To judge the spread, count each correct history as 1 and each wrong one as 0. For a 0-or-1 outcome I with probability p of 1, its mean is 1 × p + 0 × (1 − p) = p. Variance is the mean squared distance from that mean. When I = 1, the squared distance is (1 − p)²; when I = 0, it is p². Weight each by its probability: p(1 − p)² + (1 − p)p² = p(1 − p)((1 − p) + p) = p(1 − p), by factoring the common term and adding the probabilities. Variances add for independent histories, so the count over n histories has variance np(1 − p) and standard deviation √(np(1 − p)). Here n = 2000 and p = 0.03125, giving √(2000 × 0.03125 × 0.96875) ≈ 7.8 histories (one decimal place). The wrong count has the same spread because it is 2000 minus the correct count. Dividing the count by n divides every deviation from its mean by n, so it divides each squared deviation, and thus the variance, by n². The fraction therefore has variance np(1 − p)/n² = p(1 − p)/n. Taking its square root gives the standard error, the standard deviation of the fraction over repeated experiments: √(p(1 − p)/n). These are spread estimates under independence, not guarantees for one run.

**Common mistake.** Generating the key inside the retry loop. A UUID (universally unique identifier) is a 128-bit identifier intended to distinguish objects. `uuid.uuid4()` makes a random UUID; `.hex` writes it as 32 hexadecimal (base-16) characters. Random generation makes collisions unlikely, not impossible. Choose one identifier per intended operation, then preserve it across retries.

<!-- run:H002-05 -->
```python
# Common mistake: a fresh key for each attempt. The receiver deduplicates correctly, but it is
# never shown the same key twice, so every attempt is a new operation to it.
import uuid

counter, seen = 0, set()
def apply(key, amount):
    global counter
    if key not in seen:
        seen.add(key)
        counter += amount
    return counter

for attempt, fate in enumerate(["reply_lost", "ok"], start=1):
    key = uuid.uuid4().hex                    # WRONG: generated inside the retry loop
    receipt = apply(key, 7)
    print(f"attempt {attempt}: new key, fate {fate}, counter now {counter}")
    if fate == "ok":
        break
print("counter:", counter, "(intended 7) | keys the receiver saw:", len(seen))
```
<!-- out:H002-05 -->
```text
attempt 1: new key, fate reply_lost, counter now 7
attempt 2: new key, fate ok, counter now 14
counter: 14 (intended 7) | keys the receiver saw: 2
```

The receiver deduplicates correctly, and the counter still reaches 14: it saw two different keys, so it performed two operations. The original says it in one line: "Generating a new random ID changes the operation under this protocol." How to notice: find the line that creates the key and check that it runs once per intended operation, before the first attempt, and that its value is stored where a restarted process can find it. `uuid.uuid4()` ("Generate a random UUID", [uuid](https://docs.python.org/3.13/library/uuid.html)) is a fine way to make a key, and a wrong place to call it.

#### Idea 2: the invariant proof, slowed down

**Say it aloud.** `B = sum(amount for each key in L)` reads "B equals the sum of the amounts over all keys in L". By meaning: "the counter holds exactly the total of the operations the ledger has recorded, no more and no less."

**By hand, every step.**

1. What is to be shown: after every committed transaction, B = Σ L, where Σ L means the sum of the recorded amounts.
2. What may be assumed: (a) B starts at 0 and L starts empty; (b) the only code that changes B or L is one `apply` transaction; (c) a transaction is atomic: after recovery, either both of its changes are present or neither is (the storage assumption, from SQLite in the real lab); (d) the check "is k in L?" and the insert happen inside one transaction that no other writer can interleave with (`BEGIN IMMEDIATE`, in the real lab).
3. Base case. B = 0 and Σ of an empty ledger = 0. Equal. (Uses a.)
4. Case "k already in L with the same amount": nothing is written. B and L are unchanged, so B = Σ L still holds. (Uses b.)
5. Case "k already in L with a different amount": refused, nothing written. Unchanged. (Uses b.)
6. Case "k new": the transaction sets B' = B + a and adds (k, a, B') to L. New Σ L = old Σ L + a. New B = old B + a = old Σ L + a. Equal. (Uses b; uses c, because the argument needs both changes or neither.)
7. Case "transaction started and did not commit" (a crash inside it): by (c), neither change is present after recovery, so B and L are as before. Equal.
8. By induction over committed transactions, B = Σ L always. (Lesson [010](../../lessons/02_algebra/010_proofs_and_counterexamples.md) on induction.)
9. At most one effect per key: a key goes from absent to present at most once, because after it is present step 4 or 5 applies; (d) prevents two writers from both seeing "absent" and both inserting. So each key adds its amount at most once.

Where each assumption is needed, shown by dropping it. Drop (c): the original's split-transaction control "commits the effect separately from its key, then exits; it leaves counter 7 with zero keyed entries", so B = 7 and Σ L = 0, and 7 ≠ 0 (the original's worked solution 8). Drop (d): two writers can observe pay_A as absent, but this alone does not imply two committed effects. If the ledger still enforces its unique key and an insertion failure rolls back the whole effect-and-insert transaction, the loser commits nothing. For example, after one writer commits counter 7 and key A, a writer acting on an earlier absence observation can temporarily reach 14, fail the duplicate-key insert, and roll back to 7. SQLite also permits only one write transaction at a time; a deferred read transaction may fail with SQLITE_BUSY when upgraded ([transaction reference](https://www.sqlite.org/lang_transaction.html)). Thus (d) supplies the simple serialized proof above; uniqueness plus whole-transaction rollback can also preserve safety when an absence check races. Two committed effects require another failure, such as committing the counter despite the duplicate-key error. The lab's four-process test exercises competing callers under its chosen serialization. The snippet above checks the invariant on 2000 histories in one process with no crashes; it supports the proof but covers neither (c) nor (d). The lab's crash and four-process tests are what exercise those.

#### Idea 3: safety and liveness

**Say it aloud.** A **safety property** says "nothing bad ever happens" (no key's amount is counted twice). A **liveness property** says "something good eventually happens" (every accepted request eventually gets its receipt).

**How to think about it.** The two pull against each other, and each is easy to satisfy alone. A program that never sends anything is perfectly safe and never live. A program that retries without a key is live (in a network that eventually delivers) and not safe. The keyed design is safe under the stated assumptions, and live only under more assumptions (the original lists them: "available storage, a running recovery worker, absence of permanent errors, and fair scheduling"). When someone says a system is "reliable", ask which of the two they mean and under which assumptions.

**Picture.** The double-charge figure in the previous section shows the safety repair: the right panel's retry finds the key. Liveness has no single picture: it is the claim that the arrows eventually stop at a reply.

**Why a researcher cares.** Long training and evaluation jobs are agent loops with effects: they write checkpoints, append results, and launch jobs. A launcher that retries "start training job" after a timeout, without a job identifier the scheduler deduplicates, can start two runs that write to the same output folder; the corrupted results then look like noise in the experiment. [Chapter 61, section 61.8](../../../tutorial/61_eval_and_test_infrastructure.md) applies the same idea to a results database: "Re-ingesting the same record does not create another independent observation; the primary key makes the operation idempotent", and warns that the key must be chosen at the level of the observation, or "distinct runs with identical aggregate values may collapse together".

## From tables to Python operations

The journal table has ID, amount, and `balance_after` columns. SQL NULL is a missing-value marker. Here NULL means no receipt recorded; zero is not substituted for it. The ledger has a singleton counter row and a table of keyed effects. `SELECT` reads, `INSERT` adds a row, and `UPDATE` changes existing rows. `WHERE id=?` filters rows using a separately bound value. The tuple `(call_id,)` supplies that one value; the comma makes it a one-element tuple.

`sqlite3.connect` opens a connection to the embedded database library; this project starts no database server. `connection.execute` returns a cursor over the query's result. `fetchone()` obtains one row as a tuple, or None if no row remains; `fetchall()` obtains the remaining rows as a list. Code such as `fetchone()[0]` selects the first column of an expected row. The schema guarantees a singleton counter at initialization, and this project trusts that other actors do not delete it.

`IS NULL` tests the missing marker; SQL `= NULL` is not the appropriate missing-value test. `STRICT` tables restrict stored types, `NOT NULL` requires a value, and `CHECK` constrains an expression. The receipt column deliberately permits NULL until completion. These database checks complement the Python argument contract; they do not replace it. `ORDER BY rowid` uses SQLite's internal row identifier to enumerate this append-only journal's accepted requests in insertion order. It is not a timestamp or a guarantee about effect order under concurrent workers.

The code never formats argument strings into SQL. A bound text value remains data. Validating the ASCII ID grammar also restricts the application protocol, but the SQL parameter boundary should remain even with broader names. Validation and safe value binding serve different purposes.

The SQLite connections use Python 3.12's explicit `autocommit=True` option. The code then issues SQL `BEGIN IMMEDIATE`, `COMMIT`, and `ROLLBACK` itself. Python's `.commit()` method has no effect in this mode, so mixing the two styles would be an implementation error. BEGIN IMMEDIATE starts a write transaction before the read/check/update sequence. Another writer may wait or receive a lock error. There is no automatic promise of infinite retries. See the primary [Python transaction reference](https://docs.python.org/3.12/library/sqlite3.html#transaction-control) and [SQLite transaction reference](https://www.sqlite.org/lang_transaction.html).

**Before reading the next paragraph.** A decorator, written `@name` above a function definition, passes that function to `name` and binds the result to the function's name. A generator function contains `yield`: calling it creates a generator that can pause at `yield` and later resume. Here `@contextmanager` wraps that generator for `with`: it runs setup up to `yield`, lets the caller's block run, then resumes for cleanup. Idea 5 below traces both the normal and exception paths.

`@contextmanager` converts the generator function `transaction` into an object usable with `with`. Execution runs to `yield`, the caller's block runs, then execution continues to COMMIT. If the block raises, the exception is delivered back at yield; the handler rolls back an active transaction and raises again. `BaseException` includes KeyboardInterrupt, so that interruption also takes the rollback path. A return inside the with block still exits the context manager before returning to the caller. Thus `_apply`'s computed receipt is delivered only after its transaction context commits successfully.

`os._exit(73)` is intentionally different from raising an exception. It terminates the worker immediately without running Python finally blocks or closing connections through their normal code paths. The parent process then reopens the database. This tests SQLite recovery after an abruptly ended process; it does not emulate a machine suddenly losing electrical power.

### Step by step: saving state so a crash cannot tear it, resuming from it, and the SQLite operations

**Reading the text above.** A "singleton counter row" is the one row that stores the counter. The counter table holds that one running total; the effects table separately holds one record per applied key.

The lab stores its state in SQLite under the storage assumptions above. Before reading that code, examine complete-file replacement with one writer, then compare it with a database transaction. A file replacement alone does not supply all of SQLite's transaction guarantees.

**Running the file-writing snippets.** The printed programs use paths relative to the current working directory. They do not create or enter temporary folders themselves. The checker supplies a fresh folder for each program. You must do the same for each manual run and rerun: H002-08 otherwise loads old completed receipts while resetting its simulated counter, and H002-09 tries to create a table that already exists.

Save exactly one snippet as a Python file in a disposable location. From the repository root, run the launcher below with that file's path. `TemporaryDirectory` creates an empty folder; `subprocess.run` starts a fresh interpreter there; leaving the `with` block deletes that folder and its contents. Repeat the launcher for each snippet or rerun. The copied source file remains yours to remove afterward.

```bash
OMP_NUM_THREADS=4 .venv/bin/python - /path/to/snippet.py <<'PY'
from pathlib import Path
import subprocess
import sys
import tempfile

source = Path(sys.argv[1]).read_text(encoding="utf-8")
with tempfile.TemporaryDirectory(prefix="h002_") as folder:
    script = Path(folder) / "snippet.py"
    script.write_text(source, encoding="utf-8")
    subprocess.run([sys.executable, "-B", str(script)], cwd=folder, check=True)
PY
```

Here `/path/to/snippet.py` is a placeholder: replace it with your saved file's path. Keep these destructive teaching examples away from real state files.

#### Idea 1: a plain write can tear the file

**Say it aloud.** "A torn file" means "a file that holds part of the old content, part of the new, or only part of the new: no complete state". `open(path, "w")` reads "open path for writing, emptying it first".

**How to think about it.** Ask, for every moment of the save: "if the process died now, would the file on disk hold a complete state?" For a plain write the answer is "no" from the moment `open(..., "w")` runs, because the Python documentation for `open` defines `'w'` as "open for writing, truncating the file first" ([built-in functions](https://docs.python.org/3.13/library/functions.html#open)). The old state is destroyed before the new one exists.

**By hand, every step.** The file holds step 3's state. The program saves step 4's state and dies halfway.

| moment | event | file on disk | complete state on disk? |
| --- | --- | --- | --- |
| 0 | before the save | step 3's JSON | yes (step 3) |
| 1 | `open("state.json", "w")` | empty | no |
| 2 | write the first half of step 4's text | `{"counter": 19, "done": ["A"` | no |
| 3 | crash | same | no: step 3 and step 4 are both lost |

**In Python, line by line.**

<!-- run:H002-06 -->
```python
import json

class Crash(Exception):
    pass

def save_plain(path, state, crash_halfway=False):
    text = json.dumps(state, sort_keys=True)
    with open(path, "w", encoding="utf-8") as stream:      # "w" empties the file at once
        if crash_halfway:
            stream.write(text[: len(text) // 2])
            raise Crash("died halfway through the write")
        stream.write(text)

save_plain("state.json", {"step": 3, "counter": 15, "done": ["A", "B", "C"]})
print("saved:", open("state.json", encoding="utf-8").read())

try:
    save_plain("state.json", {"step": 4, "counter": 19, "done": ["A", "B", "C", "D"]}, crash_halfway=True)
except Crash as error:
    print("crash:", error)
text = open("state.json", encoding="utf-8").read()
print("the file now holds:", repr(text))
try:
    json.loads(text)
except json.JSONDecodeError as error:
    print("loading it:", type(error).__name__ + ":", error)
print("step 3's state is gone too: the file was emptied before the new text was written")
```
<!-- out:H002-06 -->
```text
saved: {"counter": 15, "done": ["A", "B", "C"], "step": 3}
crash: died halfway through the write
the file now holds: '{"counter": 19, "done": ["A"'
loading it: JSONDecodeError: Expecting ',' delimiter: line 1 column 29 (char 28)
step 3's state is gone too: the file was emptied before the new text was written
```

1. `json.dumps(state, sort_keys=True)` turns the dictionary into a JSON string ("Serialize obj to a JSON formatted str", [json](https://docs.python.org/3.13/library/json.html)); `sort_keys=True` fixes the key order so the output is the same on every run.
2. `with open(path, "w", ...)` empties the file the moment it runs.
3. With `crash_halfway=True`, the function writes half the text and raises. The `with` block closes the file on the way out, so the half that was written reaches the file.
4. Output: the file holds `'{"counter": 19, "done": ["A"'`, and `json.loads` raises `JSONDecodeError` (the documentation: "If the data being deserialized is not a valid JSON document, a JSONDecodeError will be raised"). The message gives the position, character 28, where the text stops making sense.

A real crash (power loss, `os._exit`) can leave other partial contents than a raised exception does, because the operating system may not yet have written what Python handed it. The failure is the same kind: no complete state.

#### Idea 2: the atomic-write pattern, one line at a time

**Say it aloud.** "Write to a temporary file, flush, fsync, then replace." By meaning: "build the new file completely beside the old one, make sure its bytes are on the disk, then swap it in with one operation that either happens fully or not at all."

This implementation assumes one writer at a time and no other actor modifying its fixed temporary pathname. Two overlapping saves can share `state.json.tmp`: writer A completes it, writer B truncates it and writes only a prefix, then A replaces the target with B's incomplete file. Concurrent saves need separate temporary files; coordinating competing state updates is an additional requirement. The trace below uses one writer throughout.

The pattern, built line by line:

1. `temporary = path + ".tmp"`: a new file, in the same folder as the target. Same folder, because `os.replace` "may fail if src and dst are on different filesystems" ([os.replace](https://docs.python.org/3.13/library/os.html#os.replace)).
2. `with open(temporary, "w") as stream: stream.write(text)`: the old `state.json` is not touched.
3. `stream.flush()`: Python keeps written text in a buffer inside the process; `flush()` hands it to the operating system ("Flush the write buffers of the stream if applicable", [io](https://docs.python.org/3.13/library/io.html#io.IOBase.flush)).
4. `os.fsync(stream.fileno())`: `stream.fileno()` returns the integer file descriptor, the process-local number for this open file. `fsync` expects that number rather than the Python stream object. It asks the operating system to put the bytes on the disk. The documentation: "Force write of file with filedescriptor fd to disk", and "If you're starting with a buffered Python file object f, first do f.flush(), and then do os.fsync(f.fileno()), to ensure that all internal buffers associated with f are written to disk" ([os.fsync](https://docs.python.org/3.13/library/os.html#os.fsync)).
5. `os.replace(temporary, path)`: the documentation: "If dst exists and is a file, it will be replaced silently if the user has permission", and "If successful, the renaming will be an atomic operation (this is a POSIX requirement)". Atomic: another reader sees either the old file or the new one, never a mixture.

**How to think about it.** Under the single-writer assumption, ask at each line: "if the process died here, what would `state.json` hold?" Before line 5, the old complete state, because nothing has touched it. After line 5, the new complete state. There is no line at which the answer is "neither". Steps 3 and 4 matter for a different reason: without them, the replace can happen before the new file's bytes exist on the disk, so a machine crash could leave a complete-looking name with incomplete contents.

**By hand, every step.**

| crash placed | `state.json` after the crash | `state.json.tmp` left over? |
| --- | --- | --- |
| while writing the temporary file | old state (untouched) | yes, half written |
| after fsync, before replace | old state | yes, complete |
| after replace | new state | no (it became `state.json`) |
| no crash | new state | no |

The left-over temporary file is harmless: the next save opens it with `"w"`, which empties it. A loader must read only `state.json`.

**In Python, line by line.**

<!-- run:H002-07 -->
```python
import json
import os

class Crash(Exception):
    pass

def save_atomic(path, state, crash_at=None):
    text = json.dumps(state, sort_keys=True)
    temporary = path + ".tmp"                            # 1. a temporary file in the same folder
    with open(temporary, "w", encoding="utf-8") as stream:
        stream.write(text[: len(text) // 2])             # 2a. write ...
        if crash_at == "while writing":
            raise Crash(crash_at)
        stream.write(text[len(text) // 2:])              # 2b. ... all of it
        stream.flush()                                   # 3. Python's buffer -> the operating system
        os.fsync(stream.fileno())                        # 4. the operating system -> the disk
        if crash_at == "after fsync":
            raise Crash(crash_at)
    os.replace(temporary, path)                          # 5. swap the new file in, in one step
    if crash_at == "after replace":
        raise Crash(crash_at)

old = {"step": 3, "counter": 15}
new = {"step": 4, "counter": 19}
for crash_at in ["while writing", "after fsync", "after replace", None]:
    for leftover in ("state.json", "state.json.tmp"):
        if os.path.exists(leftover):
            os.remove(leftover)
    save_atomic("state.json", old)
    try:
        save_atomic("state.json", new, crash_at=crash_at)
    except Crash:
        pass
    loaded = json.loads(open("state.json", encoding="utf-8").read())
    which = "old" if loaded == old else "new" if loaded == new else "torn"
    print(f"crash {str(crash_at):<14} -> state.json holds the {which} state {loaded}; "
          f"temporary file left over: {os.path.exists('state.json.tmp')}")
```
<!-- out:H002-07 -->
```text
crash while writing  -> state.json holds the old state {'counter': 15, 'step': 3}; temporary file left over: True
crash after fsync    -> state.json holds the old state {'counter': 15, 'step': 3}; temporary file left over: True
crash after replace  -> state.json holds the new state {'counter': 19, 'step': 4}; temporary file left over: False
crash None           -> state.json holds the new state {'counter': 19, 'step': 4}; temporary file left over: False
```

1. `save_atomic` follows the five steps above, with numbered comments. `crash_at` raises at a chosen point to stand for a crash there.
2. The loop runs each crash point from a clean start: it removes any leftovers, saves the old state normally, then saves the new state with the crash.
3. `which` names what `state.json` holds: `"old"`, `"new"`, or `"torn"` if it is neither. Output: the four rows of the hand table; `"torn"` never appears.

One limit, stated plainly: this snippet checks the order of the steps with raised exceptions. It does not cut the power, so it does not test the disk's behaviour. For the rename itself to survive a power loss, POSIX systems also need the *folder* to be flushed (an `fsync` on the directory); the Python documentation does not say this, so this lesson lists it under Unverified in the Sources.

**Picture.** Two rows, read left to right in time. The top row is the plain write: after the first box, every box is cross-hatched, meaning "no complete state on disk", ending in "CRASH: torn file". The bottom row is the atomic pattern: every box says "old state" until the last, hatched in lines, which says "new state (os.replace)". Conclude: in this single-writer trace, the plain write has a window of several steps with nothing usable on disk; the atomic pattern has no such window, only a single switch.

![Two timelines with one writer and no outside edits: the plain write empties state.json and can leave it torn; replacing a complete temporary file keeps the old complete state until os.replace publishes the new one](../../figures/H002_torn_write.png)

#### Idea 3: persist after every step, then resume from the file

**Say it aloud.** "Persist after every step" means "after each step finishes, save the state atomically, so that a crash loses at most the step in progress". "Resume" means "on start, load the saved state and continue from the next step it names".

**How to think about it.** Saving after every step shrinks what a crash can lose to one step. It does not remove the uncertainty window: a crash after the step's effect and before the save means the resumed run repeats that one step. With a plain tool, the effect then happens twice; with a keyed tool, the repeat is harmless. Persistence and idempotency solve different halves: persistence remembers what finished; the key makes the unfinished step safe to repeat.

**By hand, every step.** Requests A = 7, B = 5, C = 3; crash after B's effect, before the save. Plain tool. `next` is the zero-based index of the next request: A is index 0, B is 1, and C is 2. Saving `next = 1` after A therefore means B is next. A value of 3 means all three requests are recorded.

| step | event | counter | saved file after |
| --- | --- | --- | --- |
| 1 | A: effect, save | 7 | next 1, receipts [7] |
| 2 | B: effect | 12 | next 1, receipts [7] |
| 2 | crash | 12 | next 1, receipts [7] |
| resume | load: next = 1 | 12 | |
| 3 | B again: effect, save | 17 | next 2, receipts [7, 17] |
| 4 | C: effect, save | 20 | next 3, receipts [7, 17, 20] |

Counter 20, intended 15: B happened twice (20 − 15 = 5 = B's amount). Compare the in-memory run of Idea 1, which ended at 27: persistence reduced the damage from two repeated effects to one. With the keyed tool, step 3 finds key B, returns its receipt 12 and changes nothing, so the run ends at 15 with receipts [7, 12, 15].

**In Python, line by line.**

<!-- run:H002-08 -->
```python
import json
import os

class Crash(Exception):
    pass

def save_atomic(path, state):
    with open(path + ".tmp", "w", encoding="utf-8") as stream:
        stream.write(json.dumps(state, sort_keys=True))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(path + ".tmp", path)

def load(path):
    if not os.path.exists(path):
        return {"next": 0, "receipts": []}
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)

REQUESTS = [("A", 7), ("B", 5), ("C", 3)]

def run(path, tool, crash_after_effect_of=None):
    state = load(path)                                    # resume: start where the file says
    print(f"   start at request {state['next']} with receipts {state['receipts']}")
    while state["next"] < len(REQUESTS):
        call_id, amount = REQUESTS[state["next"]]
        receipt = tool(call_id, amount)                   # the effect
        if call_id == crash_after_effect_of:
            raise Crash(f"died after the effect of {call_id}, before saving")
        state["receipts"].append(receipt)
        state["next"] += 1
        save_atomic(path, state)                          # persist after every step
    return state

for kind in ("plain tool", "keyed tool"):
    world = {"counter": 0, "seen": {}}
    def plain(call_id, amount):
        world["counter"] += amount
        return world["counter"]
    def keyed(call_id, amount):
        if call_id not in world["seen"]:
            world["counter"] += amount
            world["seen"][call_id] = world["counter"]
        return world["seen"][call_id]
    tool = plain if kind == "plain tool" else keyed
    path = kind.replace(" ", "_") + ".json"
    print(kind + ":")
    try:
        run(path, tool, crash_after_effect_of="B")
    except Crash as error:
        print("   crash:", error, "| counter =", world["counter"])
    final = run(path, tool)
    print(f"   finished: receipts {final['receipts']} | counter = {world['counter']} (intended 15)")
```
<!-- out:H002-08 -->
```text
plain tool:
   start at request 0 with receipts []
   crash: died after the effect of B, before saving | counter = 12
   start at request 1 with receipts [7]
   finished: receipts [7, 17, 20] | counter = 20 (intended 15)
keyed tool:
   start at request 0 with receipts []
   crash: died after the effect of B, before saving | counter = 12
   start at request 1 with receipts [7]
   finished: receipts [7, 12, 15] | counter = 15 (intended 15)
```

1. `load(path)` returns the saved state, or a fresh one if no file exists. That fresh start is correct here only because "no file" means "never started"; Idea 2 of the next section shows when it is wrong.
2. `run` loops while `state["next"]` is below the number of requests: one effect, then the record, then `save_atomic`.
3. `crash_after_effect_of="B"` raises right after B's effect, before the save: the uncertainty window.
4. The second `run(path, tool)` is the restart. It loads the file and continues from request 1 (B).
5. Output: the plain tool ends with receipts `[7, 17, 20]` and counter 20; the keyed tool with `[7, 12, 15]` and counter 15, the hand tables exactly.

**Common mistake.** Treating "it saves after every step" as "it is crash safe". The plain-tool row above saves after every step and still double-charges. Ask the second question every time: "what happens to the step that was running when the crash came?"

#### Idea 4: the SQLite operations of the lab, one at a time

**Say it aloud.** `SELECT id FROM calls WHERE balance_after IS NULL` reads "select the id from calls where balance-after is null": by meaning, "list the requests with no receipt yet". `?` in SQL reads "a value supplied separately". `BEGIN IMMEDIATE` reads "begin a write transaction now".

**By hand, every step.** What the table holds after each statement:

| statement | table `calls` after | `in_transaction` |
| --- | --- | --- |
| `BEGIN IMMEDIATE` | empty | True |
| `INSERT ('A', 7, NULL)` | (A, 7, NULL), uncommitted | True |
| `COMMIT` | (A, 7, NULL), committed | False |
| `BEGIN IMMEDIATE` | same | True |
| `INSERT ('B', 5, NULL)` | (A, 7, NULL), (B, 5, NULL) uncommitted | True |
| `ROLLBACK` | (A, 7, NULL) | False |
| close and reopen | (A, 7, NULL) | False |

**In Python, line by line.**

<!-- run:H002-09 -->
```python
import sqlite3

db = sqlite3.connect("journal.sqlite3", autocommit=True)   # explicit transactions below
db.execute("CREATE TABLE calls (id TEXT PRIMARY KEY, amount INTEGER NOT NULL, balance_after INTEGER) STRICT")

# A committed transaction.
db.execute("BEGIN IMMEDIATE")
db.execute("INSERT INTO calls VALUES (?, ?, NULL)", ("A", 7))       # ? marks a bound value
print("inside the transaction, in_transaction =", db.in_transaction)
db.execute("COMMIT")
print("after COMMIT, in_transaction =", db.in_transaction)

# A rolled-back transaction.
db.execute("BEGIN IMMEDIATE")
db.execute("INSERT INTO calls VALUES (?, ?, NULL)", ("B", 5))
db.execute("ROLLBACK")
db.close()

db = sqlite3.connect("journal.sqlite3", autocommit=True)           # a new connection: what survived?
print("rows after reopening:", db.execute("SELECT * FROM calls ORDER BY rowid").fetchall())
print("pending with IS NULL:", db.execute("SELECT id FROM calls WHERE balance_after IS NULL").fetchall())
print("pending with = NULL: ", db.execute("SELECT id FROM calls WHERE balance_after = NULL").fetchall())
try:
    db.execute("INSERT INTO calls VALUES (?, ?, NULL)", ("A", 9))
except sqlite3.IntegrityError as error:
    print("second row with key A:", type(error).__name__ + ":", error)
odd_id = "C'); DROP TABLE calls; --"
db.execute("INSERT INTO calls VALUES (?, ?, NULL)", (odd_id, 3))   # stays data, never SQL
print("ids stored:", [row[0] for row in db.execute("SELECT id FROM calls ORDER BY rowid")])
db.close()
```
<!-- out:H002-09 -->
```text
inside the transaction, in_transaction = True
after COMMIT, in_transaction = False
rows after reopening: [('A', 7, None)]
pending with IS NULL: [('A',)]
pending with = NULL:  []
second row with key A: IntegrityError: UNIQUE constraint failed: calls.id
ids stored: ['A', "C'); DROP TABLE calls; --"]
```

1. `sqlite3.connect("journal.sqlite3", autocommit=True)` opens (and creates) a database file. With `autocommit=True` the module opens no transactions by itself; the code writes `BEGIN IMMEDIATE`, `COMMIT` and `ROLLBACK` itself. The documentation for `commit()`: "If autocommit is True, or there is no open transaction, this method does nothing" ([sqlite3](https://docs.python.org/3.13/library/sqlite3.html#sqlite3.Connection.commit)), which is the original's warning about mixing styles.
2. `CREATE TABLE ... STRICT`: `id TEXT PRIMARY KEY` makes the id unique; `balance_after INTEGER` has no `NOT NULL`, so it may hold NULL (no receipt yet).
3. `db.in_transaction`: "True if a transaction is active (there are uncommitted changes), False otherwise". Output lines 1 and 2: True inside, False after `COMMIT`.
4. The second transaction inserts B and rolls back. After closing and reopening, only A remains: output line 3 is `[('A', 7, None)]`. NULL arrives in Python as `None`.
5. `IS NULL` finds A; `= NULL` finds nothing, because in SQL a comparison with NULL is neither true nor false. Output lines 4 and 5.
6. Inserting A again raises `IntegrityError: UNIQUE constraint failed: calls.id`: the primary key is the uniqueness rule the keyed ledger relies on.
7. In SQL, `DROP TABLE calls` removes the table named `calls`; `;` ends a statement, and `--` starts a comment through the end of the line. The opening `C');` resembles an attempt to close a quoted value and start another statement. Here the whole ID is bound with `?`, so those characters remain data. The table survives and the last line lists the ID. This demonstrates safe binding; it does not establish that this exact string would execute successfully in every unsafe SQL construction.

#### Idea 5: the transaction context manager, traced

**Say it aloud.** `with transaction(db):` reads "with a transaction on db". By meaning: "run this block inside BEGIN; commit if it finishes, roll back if it raises".

**How to think about it.** The Python documentation for `contextmanager`: "At the point where the generator yields, the block nested in the with statement is executed. The generator is then resumed after the block is exited. If an unhandled exception occurs in the block, it is reraised inside the generator at the point where the yield occurred" ([contextlib](https://docs.python.org/3.13/library/contextlib.html#contextlib.contextmanager)). So `yield` is the hole where the caller's block goes, and the code after `yield` runs when the block leaves, by `return` included.

**By hand, every step.** `add(7)` then `add(5, fail=True)`, counter starting at 0.

| order | where | what runs | counter (committed) |
| --- | --- | --- | --- |
| 1 | generator | BEGIN IMMEDIATE | 0 |
| 2 | block | UPDATE counter + 7 | 0 (7 uncommitted) |
| 3 | block | `return 7`: the block exits | 0 (7 uncommitted) |
| 4 | generator, after yield | COMMIT | 7 |
| 5 | caller | receives 7 | 7 |
| 6 | generator | BEGIN IMMEDIATE | 7 |
| 7 | block | UPDATE counter + 5 | 7 (12 uncommitted) |
| 8 | block | raise RuntimeError | 7 (12 uncommitted) |
| 9 | generator, at yield | except: ROLLBACK, re-raise | 7 |
| 10 | caller | receives RuntimeError | 7 |

Row 4 before row 5 is the original's point: "`_apply`'s computed receipt is delivered only after its transaction context commits successfully."

**In Python, line by line.**

<!-- run:H002-10 -->
```python
import sqlite3
from contextlib import contextmanager

@contextmanager
def transaction(connection):
    print("     BEGIN IMMEDIATE")
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield
        print("     COMMIT")
        connection.execute("COMMIT")
    except BaseException as error:
        print("     ROLLBACK because of", type(error).__name__)
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise

db = sqlite3.connect(":memory:", autocommit=True)
db.execute("CREATE TABLE counter (value INTEGER)")
db.execute("INSERT INTO counter VALUES (0)")

def add(amount, fail=False):
    with transaction(db):
        print("     block: UPDATE counter")
        db.execute("UPDATE counter SET value = value + ?", (amount,))
        if fail:
            raise RuntimeError("tool failed after the update")
        total = db.execute("SELECT value FROM counter").fetchone()[0]
        print("     block: return", total)
        return total

print("1. add(7):")
print("   the caller received", add(7))
print("2. add(5, fail=True):")
try:
    add(5, fail=True)
except RuntimeError as error:
    print("   the caller received the exception:", error)
print("3. counter now:", db.execute("SELECT value FROM counter").fetchone()[0])
```
<!-- out:H002-10 -->
```text
1. add(7):
     BEGIN IMMEDIATE
     block: UPDATE counter
     block: return 7
     COMMIT
   the caller received 7
2. add(5, fail=True):
     BEGIN IMMEDIATE
     block: UPDATE counter
     ROLLBACK because of RuntimeError
   the caller received the exception: tool failed after the update
3. counter now: 7
```

1. `transaction` is a generator function decorated with `@contextmanager`. Its `print` calls show when each part runs; the lab's version has no prints.
2. `except BaseException` catches every exception type, including `KeyboardInterrupt`, so an interruption also rolls back. `raise` with no argument re-raises the same exception after the rollback.
3. `add` puts its `UPDATE` and following `SELECT` inside one `with` block and returns from inside it. This is update-then-read: the snippet has no initial `SELECT`.
4. Output: for `add(7)`, `COMMIT` is printed before "the caller received 7"; for the failing call, `ROLLBACK because of RuntimeError`, and the counter is still 7 afterwards.

`Lab` is a context manager too. Its `__enter__` returns the object and `__exit__` closes both connections. Closing a connection and committing a transaction are separate actions; the code commits explicitly. A thrown tool error may leave a durable pending journal request. The caller should inspect and resume using the same ID, not infer that every earlier step rolled back.

**Reading the `with` protocol.** In `with Lab(...) as lab:`, Python creates the manager, calls its `__enter__()` method, and assigns the returned object to `lab`. Once entry succeeds, leaving the block calls `__exit__`, including on `return` or an exception. That method receives exception details (or three `None` values on a normal exit). `Lab.__exit__` closes its connections and returns no true value, so it does not suppress exceptions. These special method names are how a class defines its behavior under `with`.

## Preserve identities and ownership

Initialization generates one client namespace and one ledger identity using UUIDs, which provide identifiers intended to be distinct. They are not secrets or authorization tokens. The journal stores its namespace and the identity of the ledger it expects. The actual tool key is `client_namespace + '/' + call_id`. Restricting slash out of a call ID gives a simple unambiguous separator.

Reopening a lab requires both files to exist. A missing ledger is not silently recreated: doing that would erase duplicate detection while leaving pending requests in the journal. Replacing it with another newly initialized ledger is rejected by the identity check. These are useful accident checks, not defenses against an attacker able to edit both identities. The trusted computing base includes this code, Python, SQLite, the filesystem and operating system, and actors allowed to modify these stores.

The effect owner enforces uniqueness inside its own transaction. The coordinator cannot grant itself that guarantee by logging a key next to an arbitrary shell command. Consider `append seven bytes to a file`: if the append and key record live in unrelated stores, a crash can separate them just as it separated the earlier counter update and receipt. A carefully designed conditional file replacement or transactional service may offer a stronger operation, but the guarantee must come from the actual effect boundary.

The initializer creates a new directory with mode 0700, subject to ordinary operating-system semantics. This reduces ordinary cross-user access; it is not hostile-workspace containment. Paths and files are trusted in the project. An attacker with sufficient filesystem authority can replace them. Do not infer a sandbox from a temporary directory or database schema.

### Step by step: building an unambiguous key, and refusing a missing ledger

**Reading mode 0700.** These are octal (base-8) permission digits, written `0o700` in Python. The three permission digits apply to the owner, group, and other users. The owner's 7 is 4 + 2 + 1: read, write, and search. For a directory, search means traverse it to reach entries. The two zeros grant no permissions to the group or others. This describes ordinary permission bits, subject to the operating-system qualifications above.

#### Idea 1: why the slash rule makes the key unambiguous

**Say it aloud.** `client_namespace + '/' + call_id` reads "the namespace, a slash, then the call ID". By meaning: "this lab's name for this request".

**How to think about it.** A key is only useful if different requests get different keys. Joining unrestricted components with `/` can be ambiguous when both may contain `/`, as the two pairs below show. A slash-free namespace alone makes splitting at the first slash unambiguous, even if the call ID contains slashes: `a/b/c` then means namespace `a`, ID `b/c`; namespace `a/b` is forbidden. The lab's namespace is 32 hexadecimal digits (from `uuid4().hex`), so it is slash-free and has a fixed length. Forbidding `/` in call IDs is an additional protocol restriction, not a necessary condition for locating this separator.

**By hand, every step.**

1. Pair 1: namespace `a/b`, ID `c`. Key: `a/b` + `/` + `c` = `a/b/c`.
2. Pair 2: namespace `a`, ID `b/c`. Key: `a` + `/` + `b/c` = `a/b/c`.
3. Same key for two different requests: the second would be treated as a retry of the first and get the first's receipt.
4. With the rules, pair 1 is refused (`a/b` is not 32 hex digits) and pair 2 is refused (`b/c` contains a slash).

**In Python, line by line.**

<!-- run:H002-11 -->
```python
import re
import uuid

def key(namespace, call_id):
    return namespace + "/" + call_id

# Without a rule about the slash, two different (namespace, ID) pairs can give one key.
print("('a/b', 'c') ->", key("a/b", "c"))
print("('a', 'b/c') ->", key("a", "b/c"))
print("same key:", key("a/b", "c") == key("a", "b/c"))

# The lab's rules: the namespace is 32 hex digits (no slash), the ID grammar has no slash.
def checked_key(namespace, call_id):
    if not re.fullmatch(r"[0-9a-f]{32}", namespace):
        raise ValueError("namespace must be 32 lowercase hex digits")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", call_id):
        raise ValueError("call ID must be 1..32 ASCII letters, digits, _ or -")
    return key(namespace, call_id)

for pair in [("a/b", "c"), ("0" * 32, "b/c"), ("0" * 32, "request_1")]:
    try:
        print(pair, "->", checked_key(*pair))
    except ValueError as error:
        print(pair, "-> refused:", error)

first, second = uuid.uuid4().hex, uuid.uuid4().hex     # two labs, two namespaces
print("namespace length:", len(first), "| two new namespaces equal:", first == second)
print("same call ID, different labs, same key:", checked_key(first, "request_1") == checked_key(second, "request_1"))
```
<!-- out:H002-11 -->
```text
('a/b', 'c') -> a/b/c
('a', 'b/c') -> a/b/c
same key: True
('a/b', 'c') -> refused: namespace must be 32 lowercase hex digits
('00000000000000000000000000000000', 'b/c') -> refused: call ID must be 1..32 ASCII letters, digits, _ or -
('00000000000000000000000000000000', 'request_1') -> 00000000000000000000000000000000/request_1
namespace length: 32 | two new namespaces equal: False
same call ID, different labs, same key: False
```

1. `key` joins with no checks. The first three output lines show the collision.
2. `checked_key` applies both rules with `re.fullmatch`, which succeeds only when the whole string matches (lesson 001's tools section). The next three output lines: the two bad pairs are refused, the good one gives `000...0/request_1`.
3. `uuid.uuid4().hex` is a random 128-bit identifier written as 32 hexadecimal digits ("Generate a random UUID", [uuid](https://docs.python.org/3.13/library/uuid.html#uuid.uuid4)). In this run the two labs get different namespaces, so the same call ID gives different keys. Output: length 32, not equal, keys different. UUID generation intends to avoid collisions; the separator rule proves only that distinct valid (namespace, call ID) pairs encode unambiguously.

**Common mistake.** Using the call ID alone as the key in a ledger shared by several clients. Two clients that both number their requests `request_1` would collide, and the second client's payment would come back as a replay of the first's. The namespace is what makes the key global.

#### Idea 2: a missing ledger must stop the program, not be recreated

The real lab's `connect` function opens URI filenames such as `file:ledger.sqlite3?mode=rw` with `uri=True`. The option `mode=rw` means read-write an existing database; it refuses a missing file. Initialization instead uses `mode=rwc`, which also permits creation ([SQLite URI options](https://www.sqlite.org/uri.html), checked 2026-12-08). Keeping those modes separate prevents recovery from silently creating an empty ledger.

**Say it aloud.** "Refuse a missing ledger" means "if the record of applied keys is gone, stop and report it, instead of starting an empty one".

**How to think about it.** The ledger records which keys were applied. Recreating it discards that evidence. A pending request may never have run, or its effect may already have committed. Resuming with an empty ledger applies each arriving pending request; this duplicates an effect only if that request was already applied and its effect survived the ledger loss. In the example below, A has already happened. If instead A = 7 were still unapplied and B = 5 had happened, resuming both would give 5 + 7 + 5 = 17: A once and B twice. The original: "doing that would erase duplicate detection while leaving pending requests in the journal."

**By hand, every step.** Journal: A = 7 pending. Truth: A was applied; the external total is 7. Then the ledger file is lost.

| policy | step | ledger | external total |
| --- | --- | --- | --- |
| recreate | open: missing, make empty | {} | 7 |
| recreate | resume A: key not in ledger, apply | {A} | 7 + 7 = 14 |
| refuse | open: missing, raise | (none) | 7 |

**In Python, line by line.**

<!-- run:H002-12 -->
```python
import json
import os

# The journal says request A (amount 7) is pending. The ledger had already applied it,
# and the external system it stands for (a bank, say) shows the 7. Then the ledger file is lost.
def open_ledger(path, recreate_if_missing):
    if not os.path.exists(path):
        if not recreate_if_missing:
            raise FileNotFoundError(f"ledger {path!r} is missing; refusing to start a new one")
        return {"counter": 0, "effects": {}}            # a fresh ledger remembers nothing
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)

def apply(ledger, external, key, amount):
    if key in ledger["effects"]:
        return ledger["effects"][key]
    ledger["counter"] += amount
    external["total"] += amount                         # the real-world effect
    ledger["effects"][key] = ledger["counter"]
    return ledger["counter"]

for recreate in (True, False):
    external = {"total": 7}                             # the 7 already happened
    journal_pending = [("ns/A", 7)]
    with open("ledger.json", "w", encoding="utf-8") as stream:
        json.dump({"counter": 7, "effects": {"ns/A": 7}}, stream)
    os.remove("ledger.json")                            # the file is lost
    try:
        ledger = open_ledger("ledger.json", recreate_if_missing=recreate)
        for key, amount in journal_pending:
            apply(ledger, external, key, amount)
        print(f"recreate={recreate}: resume ran; external total = {external['total']} (intended 7)")
    except FileNotFoundError as error:
        print(f"recreate={recreate}: {error}; external total = {external['total']}")
```
<!-- out:H002-12 -->
```text
recreate=True: resume ran; external total = 14 (intended 7)
recreate=False: ledger 'ledger.json' is missing; refusing to start a new one; external total = 7
```

1. `open_ledger` returns a fresh empty ledger or raises, depending on `recreate_if_missing`.
2. `apply` is the keyed rule; `external["total"]` stands for the real-world effect the ledger records (a bank balance, say).
3. Each round writes a ledger that already contains A, then deletes the file to stand for the loss.
4. Output: recreating gives an external total of 14 (A paid twice); refusing raises and leaves 7. Refusing is not a repair: someone still has to restore the ledger from a backup or check the external system. It only prevents the program from making things worse.

**Why a researcher cares.** The same pattern appears whenever results are stored next to the record of what has been run. If an evaluation harness keeps "which items are done" in one file and the scores in another, deleting the first and rerunning silently duplicates scores; if it treats a missing results database as "start fresh", a resumed run can mix two runs' outputs. [Chapter 61, section 61.8](../../../tutorial/61_eval_and_test_infrastructure.md) stores results with a primary key for this reason, so that re-ingesting the same record does not create a second observation.

## Worked examples

### Original receipt versus current state

Start with B=0. Call A adds 7, storing receipt 7. Call B adds 5, storing receipt 12. Retrying A returns 7 and leaves B=12. Returning 12 for A would report a new observation, not the original operation's receipt. Both values can be useful, but they must have different meanings in the interface.

Run the self-contained project demo from the workspace root:

```console
python3 -B harness/projects/02_recovery/recovery.py
```

The JSON contains receipts seven, twelve, and seven, then a status containing balance twelve and two effects. It uses a disposable directory and removes it afterward. No external counter or model is involved.

### Crash after the effect

The worker validates `request_1,7`, commits pending intent, commits counter 7 with the keyed receipt, and exits before saving the journal receipt. On reopen, journal result is NULL, counter is 7, and there is one ledger effect. `resume()` requests the same key and amount. The ledger returns receipt 7 without incrementing. The journal records it. Repeating resume finds no pending work. Retrying the completed ID returns its recorded receipt.

### Crash inside the tool transaction

The worker commits intent, begins a tool transaction, changes the counter to 7, then exits before inserting the receipt. That update was uncommitted. On reopen the recovered counter is 0 and there is no effect entry. Resuming executes the transaction and reaches counter 7 with one receipt. Atomicity concerns committed/recovered state; a process inside its own open transaction may temporarily see its updates.

### No accepted intent

The worker exits before committing intent. Reopen shows no request. Resume does nothing because there is no durable request to resume. The test then explicitly resubmits the known original inputs. Recording a request outside this project, such as in a larger conversation journal, could permit an outer layer to resubmit it. This component cannot recover information it never persisted.

### A rejected defect is informative

One control deliberately retries after effect commit with a new ID. It gets counter 14 instead of 7. Another commits the effect separately from its key, then exits; it leaves counter 7 with zero keyed entries. These failures locate two required mechanisms: stable identity and atomic effect-plus-receipt storage. Merely seeing the correct implementation produce 7 would not show that the tests can detect either missing mechanism.

### Step by step: the worked examples as a real crash matrix

**A correction to the text above.** The demo path is relative to `prereq/`, not to the repository root. On 2026-12-08, running it with the repository interpreter from the root exited 2 with `[Errno 2] No such file or directory`. From `prereq/` it exited 0 and printed receipts 7, 12, 7, final balance 12 and two effects. From the root use `OMP_NUM_THREADS=4 .venv/bin/python -B prereq/harness/projects/02_recovery/recovery.py`; from `prereq/` use `OMP_NUM_THREADS=4 ../.venv/bin/python -B harness/projects/02_recovery/recovery.py`.

The worked examples above describe crashes. This part produces four of them with a real process ended by `os._exit(73)`, using a cut-down copy of the lab written by the snippet itself (the companion code is not imported or changed). This copy isolates transaction boundaries: it omits input validation, stored-amount comparisons in both the journal and ledger, and store-identity checks. It assumes every call with an existing ID uses its original amount. For example, after `execute("request_1", 7)` finishes, this copy returns 7 for `execute("request_1", 9)` instead of rejecting it. Use the full lab for the argument-binding contract; do not infer it from this crash-only example.

**Say it aloud.** `os._exit(73)` reads "exit the process at once with status 73". The Python documentation: "Exit the process with status n, without calling cleanup handlers, flushing stdio buffers, etc." ([os._exit](https://docs.python.org/3.13/library/os.html#os._exit)). "Crash matrix" means "the same request run once per crash point, with the result checked after recovery at each".

**How to think about it.** For each crash point, predict three things before running: what the journal holds, what the ledger holds, and what `resume` does. The prediction comes from one rule: a transaction that committed before the crash is there after reopening; a transaction that had begun and not committed is not.

**By hand, every step.** One request, `request_1` with amount 7. The worker's three transactions are T1 (journal intent), T2 (ledger update and effect row, together), T3 (journal receipt).

| killed at | committed before the kill | journal after reopen | counter, effects | what resume does | final |
| --- | --- | --- | --- | --- | --- |
| after_intent | T1 | (request_1, 7, NULL) | 0, 0 | T2 applies: counter 7; T3 | 7, 1 effect |
| ledger_after_update | T1 (T2 begun, not committed) | (request_1, 7, NULL) | 0, 0 (the update was rolled back) | same as above | 7, 1 effect |
| after_effect | T1, T2 | (request_1, 7, NULL) | 7, 1 | T2 finds key ns/request_1, returns 7, changes nothing; T3 | 7, 1 effect |
| after_result | T1, T2, T3 | (request_1, 7, 7) | 7, 1 | nothing is pending | 7, 1 effect |

Row 3 is the uncertainty window of the first section, resolved by the key. Row 2 is the original's "Crash inside the tool transaction": the update to 7 existed only inside an open transaction, so it did not survive. A second `resume` must do nothing in every row (no pending rows remain).

**In Python, line by line.**

<!-- run:H002-13 -->
```python
import sqlite3
import subprocess
import sys
from pathlib import Path

# A small copy of the recovery lab: a journal and a keyed ledger in two SQLite files.
# A worker process is killed with os._exit(73) at a named stage; the parent reopens and resumes.
LAB = '''
import os, sqlite3, sys
from contextlib import contextmanager

@contextmanager
def transaction(db):
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise

def connect(name):
    return sqlite3.connect(name, autocommit=True)

def setup():
    j, l = connect("journal.sqlite3"), connect("ledger.sqlite3")
    j.execute("CREATE TABLE calls (id TEXT PRIMARY KEY, amount INTEGER, balance_after INTEGER)")
    l.execute("CREATE TABLE counter (value INTEGER)")
    l.execute("INSERT INTO counter VALUES (0)")
    l.execute("CREATE TABLE effects (key TEXT PRIMARY KEY, amount INTEGER, balance_after INTEGER)")

def execute(call_id, amount, crash_at=None):
    def hook(stage):
        if stage == crash_at:
            os._exit(73)                      # abrupt: no finally, no close, no commit
    j, l = connect("journal.sqlite3"), connect("ledger.sqlite3")
    with transaction(j):                      # 1. intent
        row = j.execute("SELECT balance_after FROM calls WHERE id=?", (call_id,)).fetchone()
        if row is None:
            j.execute("INSERT INTO calls VALUES (?, ?, NULL)", (call_id, amount))
        elif row[0] is not None:
            return row[0]
    hook("after_intent")
    key = "ns/" + call_id
    with transaction(l):                      # 2. effect and receipt, one transaction
        old = l.execute("SELECT balance_after FROM effects WHERE key=?", (key,)).fetchone()
        if old is not None:
            total = old[0]
        else:
            total = l.execute("SELECT value FROM counter").fetchone()[0] + amount
            l.execute("UPDATE counter SET value=?", (total,))
            hook("ledger_after_update")
            l.execute("INSERT INTO effects VALUES (?, ?, ?)", (key, amount, total))
    hook("after_effect")
    with transaction(j):                      # 3. receipt into the journal
        j.execute("UPDATE calls SET balance_after=? WHERE id=?", (total, call_id))
    hook("after_result")
    return total

def resume():
    j = connect("journal.sqlite3")
    pending = j.execute("SELECT id, amount FROM calls WHERE balance_after IS NULL ORDER BY rowid").fetchall()
    return [execute(call_id, amount) for call_id, amount in pending]

if __name__ == "__main__":
    setup()
    print(execute("request_1", 7, crash_at=sys.argv[1]))
'''
Path("lab.py").write_text(LAB)
sys.path.insert(0, ".")

def look():
    j, l = sqlite3.connect("journal.sqlite3"), sqlite3.connect("ledger.sqlite3")
    calls = j.execute("SELECT id, amount, balance_after FROM calls").fetchall()
    counter = l.execute("SELECT value FROM counter").fetchone()[0]
    effects = l.execute("SELECT COUNT(*) FROM effects").fetchone()[0]
    j.close(); l.close()
    return calls, counter, effects

import lab
for stage in ["after_intent", "ledger_after_update", "after_effect", "after_result"]:
    for name in ("journal.sqlite3", "ledger.sqlite3"):
        Path(name).unlink(missing_ok=True)
    done = subprocess.run([sys.executable, "lab.py", stage], capture_output=True, text=True)
    calls, counter, effects = look()
    print(f"killed at {stage:<20} exit {done.returncode} | journal {calls} | counter {counter}, effects {effects}")
    first = lab.resume()
    second = lab.resume()
    calls, counter, effects = look()
    print(f"{'':<23}resume -> {first}, again -> {second} | journal {calls} | counter {counter}, effects {effects}")
```
<!-- out:H002-13 -->
```text
killed at after_intent         exit 73 | journal [('request_1', 7, None)] | counter 0, effects 0
                       resume -> [7], again -> [] | journal [('request_1', 7, 7)] | counter 7, effects 1
killed at ledger_after_update  exit 73 | journal [('request_1', 7, None)] | counter 0, effects 0
                       resume -> [7], again -> [] | journal [('request_1', 7, 7)] | counter 7, effects 1
killed at after_effect         exit 73 | journal [('request_1', 7, None)] | counter 7, effects 1
                       resume -> [7], again -> [] | journal [('request_1', 7, 7)] | counter 7, effects 1
killed at after_result         exit 73 | journal [('request_1', 7, 7)] | counter 7, effects 1
                       resume -> [], again -> [] | journal [('request_1', 7, 7)] | counter 7, effects 1
```

1. `LAB` is the text of a small program, written to `lab.py` in the temporary folder. It has the lab's three transactions and a `hook(stage)` that calls `os._exit(73)` when `stage` equals the crash point given on the command line.
2. `transaction` is the context manager traced in the step-by-step part of "From tables to Python operations" (Idea 5).
3. In `execute`, T1 inserts the intent unless the request exists; if it exists with a receipt, it returns the receipt. T2 checks the key and, if new, updates the counter and inserts the effect row in one transaction; `hook("ledger_after_update")` sits between the two writes. T3 writes the receipt into the journal.
4. The parent runs `subprocess.run([sys.executable, "lab.py", stage], ...)`: a separate Python process, so `os._exit` ends only the child. `done.returncode` is 73, the status given to `os._exit`.
5. `look()` opens the two files in the parent and reads what survived. Then `lab.resume()` runs twice in the parent.
6. Output: each pair of lines matches a row of the hand table; every row ends with counter 7 and 1 effect, and every second resume returns `[]`.

**Common mistake.** Testing crash recovery with `raise` only. A raised exception runs `finally` blocks and `with`-block exits, so the rollback code runs; the real lab's `os._exit` deliberately skips that and leaves recovery to SQLite. Both kinds of test are useful; they test different things. And neither cuts power to the disk, which the original says plainly.

## Inspect the implementation and evidence

Read `execute`, `_intent`, `_apply`, and `resume` in [recovery.py](../projects/02_recovery/recovery.py). Draw each transaction boundary before reading the tests. The journal's 100-call budget includes pending rows, so repeated tool failures cannot create unlimited accepted IDs. Retries of existing rows remain legal at the limit. The ledger bounds its integer total; there is no floating-point money calculation.

Run the [test suite](../projects/02_recovery/test_recovery.py) and [record verifier](../projects/02_recovery/verify.py):

```console
python3 -B harness/projects/02_recovery/test_recovery.py
python3 -B harness/projects/02_recovery/verify.py --check
```

The fixed protocol contains seventeen test methods, including a seven-stage crash matrix and two deliberately defective controls. The four-process test starts competing duplicate requests and checks one effect. It is evidence about that finite run, not exhaustive verification of every scheduling interleaving. A separate writer-lock test demonstrates an observable lock error followed by recovery after the lock is released.

The verifier records implementation and protocol hashes, runtime identities, test names, and intermediate/final states. A saved passing result for different source bytes does not establish the current source's behavior. The checker reruns before comparing. Python/SQLite version changes can legitimately change the record; inspect them and rerun before replacing evidence.

The code requests SQLite's EXTRA synchronization setting with DELETE journal mode. These settings are relevant to durability but are not tested power-loss guarantees. SQLite's [atomic commit explanation](https://www.sqlite.org/atomiccommit.html) names storage assumptions, and its [synchronization reference](https://www.sqlite.org/pragma.html#pragma_synchronous) distinguishes modes. We observe local process-crash recovery at named points, with no disk fault injection or power-cycle experiment.

### Step by step: retries, backoff with jitter, and a total time budget

**A correction to the text above.** The test and verifier paths also start from `prereq/`. From the repository root, both printed commands exited 2 with `[Errno 2] No such file or directory`. From `prereq/`, using `../.venv/bin/python -B` with those paths, the tests printed `Ran 17 tests` and `OK` (exit 0). The verifier printed `record differs from current runtime, sources, or test evidence` (exit 1). A fresh record passed all 17 tests; comparison found only runtime differences: the saved record is aarch64 / Python 3.12.3 / SQLite 3.45.1, and this run is x86_64 / Python 3.13.5 / SQLite 3.46.1. The saved evidence remains unchanged. From the root, add `prereq/` before each `harness/...` path and use `.venv/bin/python`. The separate 2026-12-08 x86_64 record (not included in this public edition), made with `.venv/bin/python`, was compared field by field with `results.json`: only machine, Python version and SQLite version differ. Fresh `verify.py --check` runs pointed at the new file passed all 17 tests with both `.venv/bin/python -B` and `python3 -B`; RECORDS.md (not included in public edition) gives the commands and limits.

The lab retries by resuming pending requests. A program that talks to a remote service retries in a loop, and that loop needs three decisions the lab never faces: which failures to retry, how long to wait between attempts, and when to give up. This part builds each one and then reads them in [`bedrock_app.py`](../../../code/cloud/enterprise/app/bedrock_app.py), the repository's client for a hosted model with tools. Every "service" here is a scripted stand-in.

#### Idea 1: which failures are worth retrying

**Say it aloud.** "Retryable" means "the same request might succeed if sent again later". "Permanent" means "the same request will fail the same way every time".

**How to think about it.** Two questions decide each failure. First: can the next attempt turn out differently? If the request itself is wrong (bad arguments, no permission), no. Second: is it safe to send again? If an effect may already have happened (a lost reply, a timeout, or a server error after a commit), a retry needs an idempotent operation or a stable key that the receiver deduplicates. Otherwise, reconcile the effect before retrying. A call with no lasting effect has no duplicate-effect risk, but it can still repeat a charge or consume capacity. The comment above `RETRYABLE_ERRORS` in `bedrock_app.py` (lines 32 to 41) gives the first rule in one sentence: "Everything else (ValidationException, AccessDeniedException, ResourceNotFoundException, ...) is a bug or a permission problem: retrying only repeats the failure and costs time."

**By hand, every step.** Classify each failure by the two questions. Here throttling means a request refused before any effect, and connection refusal means the request never arrived. Check the service's contract before applying those assumptions; an error name alone does not establish them.

| failure | can the next attempt differ? | safe to send again? | decision |
| --- | --- | --- | --- |
| throttled ("slow down") | yes, after waiting | yes: refused before any effect | retry with backoff |
| connection refused | yes | yes: the request never arrived | retry with backoff |
| reply timed out or server error | maybe | only if idempotent or keyed: the effect may have happened | reconcile otherwise |
| validation error | no | (irrelevant) | do not retry |
| access denied | no | (irrelevant) | do not retry |

**In Python, line by line.**

<!-- run:H002-14 -->
```python
# Which failures are worth retrying? A retry helps only if the next attempt can turn out differently.
RETRY_POLICY = {
    # failure                          (retry?, why)
    "ThrottlingException":            ("yes, with backoff", "the service asked us to slow down; waiting changes the outcome"),
    "ServiceUnavailableException":    ("check effect safety", "retry with backoff only if no effect, idempotent, or deduplicated; reconcile otherwise"),
    "InternalServerException":        ("check effect safety", "a fault can follow a committed effect; retry only if idempotent or deduplicated"),
    "connection refused":             ("yes, with backoff", "the request never arrived, so no effect happened"),
    "reply timed out":                ("check effect safety", "the effect may have happened; retry only if idempotent or deduplicated"),
    "ValidationException":            ("no",                "the same request is invalid every time"),
    "AccessDeniedException":          ("no",                "permissions do not change by waiting"),
    "unknown tool / bad arguments":   ("no",                "return the error to the model; a CHANGED call may succeed"),
    "key bound to a different amount": ("no",               "a conflict in the request itself, not a passing fault"),
}
for failure, (decision, why) in RETRY_POLICY.items():
    print(f"{failure:<33} {decision:<18} {why}")

def attempts_used(clears_after, max_attempts=4):
    """Attempts until success, for a failure that clears after `clears_after` attempts (None: never)."""
    for attempt in range(1, max_attempts + 1):
        if clears_after is not None and attempt > clears_after:
            return f"succeeded on attempt {attempt}"
    return f"gave up after {max_attempts} attempts"

print("transient failure (clears after 2):", attempts_used(2))
print("permanent failure (never clears):  ", attempts_used(None))
```
<!-- out:H002-14 -->
```text
ThrottlingException               yes, with backoff  the service asked us to slow down; waiting changes the outcome
ServiceUnavailableException       check effect safety retry with backoff only if no effect, idempotent, or deduplicated; reconcile otherwise
InternalServerException           check effect safety a fault can follow a committed effect; retry only if idempotent or deduplicated
connection refused                yes, with backoff  the request never arrived, so no effect happened
reply timed out                   check effect safety the effect may have happened; retry only if idempotent or deduplicated
ValidationException               no                 the same request is invalid every time
AccessDeniedException             no                 permissions do not change by waiting
unknown tool / bad arguments      no                 return the error to the model; a CHANGED call may succeed
key bound to a different amount   no                 a conflict in the request itself, not a passing fault
transient failure (clears after 2): succeeded on attempt 3
permanent failure (never clears):   gave up after 4 attempts
```

1. `RETRY_POLICY` maps each failure name to a decision and a reason. The first three names are among the error codes in `bedrock_app.py`'s `RETRYABLE_ERRORS`; the others are described in words.
2. `attempts_used(clears_after, max_attempts=4)` counts attempts until a failure that clears after a given number of attempts goes away, or until the attempts run out.
3. Output: the table, then a transient failure succeeding on attempt 3 and a permanent one using all 4 attempts. Retrying a permanent failure only spends attempts and time.

**Common mistake.** Retrying "unknown tool / bad arguments" from a model the same way. The same request fails the same way. The useful move is to send the error back to the model so that its *next* request can be different: lesson 001's runtime hands the model `{"ok": False, "error": ...}` as the tool result for exactly this reason ([runtime.py](../projects/01_state_machine/runtime.py), lines 104 to 109).

#### Idea 2: exponential backoff with full jitter, by hand then by code

**Say it aloud.** `min(max_delay, base * 2**attempt)` reads "the smaller of max-delay and base times two to the power attempt". `uniform(0, cap)` reads "a random number between zero and the cap". By meaning: "wait longer after each failure, up to a ceiling, and pick a random point inside that wait so that clients do not retry in step".

**How to think about it.** Two separate ideas. *Exponential backoff*: double the wait after every failure, so a struggling service gets more and more room (cap 0.5, 1, 2, 4, 8 seconds with base 0.5). *Jitter*: many clients that failed at the same moment would otherwise all retry at the same moments. Choosing the wait at random below the cap spreads them out. The AWS Architecture Blog post that named the scheme: "The solution isn't to remove backoff. It's to add jitter" ([Exponential Backoff and Jitter](https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/)), where the version used here is called "Full Jitter". `bedrock_app.py` line 247 to 249 uses the same formula, with the docstring "Full jitter: a random wait in [0, min(max_delay, base * 2**attempt)]".

**By hand, every step.** base = 0.5 s, max_delay = 8 s, five waits. The fractions u below are the first five values of `random.Random(2026).random()`, rounded to six decimal places. The table multiplies those displayed fractions exactly; its running totals approximate the program, which uses unrounded draws. Both totals round to 5.8468 s at four decimal places. The Python documentation says `uniform(a, b)` is computed as "a + (b-a) * random()" ([random](https://docs.python.org/3.13/library/random.html#random.uniform)), so with a = 0, wait = u × cap.

| attempt | cap = min(8, 0.5 × 2^attempt) | u | wait = u × cap | running total |
| --- | --- | --- | --- | --- |
| 0 | min(8, 0.5 × 1) = 0.5 | 0.119120 | 0.119120 × 0.5 = 0.059560 | 0.059560 |
| 1 | min(8, 0.5 × 2) = 1 | 0.502516 | 0.502516 × 1 = 0.502516 | 0.562076 |
| 2 | min(8, 0.5 × 4) = 2 | 0.511823 | 0.511823 × 2 = 1.023646 | 1.585722 |
| 3 | min(8, 0.5 × 8) = 4 | 0.860001 | 0.860001 × 4 = 3.440004 | 5.025726 |
| 4 | min(8, 0.5 × 16) = 8 | 0.102637 | 0.102637 × 8 = 0.821096 | 5.846822 |

The largest possible total is the sum of the caps: 0.5 + 1 + 2 + 4 + 8 = 15.5 s. Note attempt 4: the cap reached the ceiling (0.5 × 16 = 8 equals max_delay), and the random wait was short (0.82 s). Jitter means a later wait can be shorter than an earlier one.

**In Python, line by line.**

<!-- run:H002-15 -->
```python
import random

base, max_delay = 0.5, 8.0                     # seconds, as in bedrock_app.py's defaults
draws = random.Random(2026)                    # seeded: the same "random" numbers every run
check = random.Random(2026)                    # a second generator with the same seed

print("attempt  cap = min(max_delay, base * 2**attempt)  u = random()  wait = uniform(0, cap)  u * cap")
total = 0.0
for attempt in range(5):
    cap = min(max_delay, base * 2 ** attempt)
    wait = draws.uniform(0, cap)
    u = check.random()
    total += wait
    print(f"{attempt:>7}  {cap:>40.1f}  {u:>12.6f}  {wait:>21.4f}  {u * cap:>7.4f}")
print(f"total wait over the five retries: {total:.4f} s | largest possible: {sum(min(max_delay, base * 2 ** a) for a in range(5)):.1f} s")
```
<!-- out:H002-15 -->
```text
attempt  cap = min(max_delay, base * 2**attempt)  u = random()  wait = uniform(0, cap)  u * cap
      0                                       0.5      0.119120                 0.0596   0.0596
      1                                       1.0      0.502516                 0.5025   0.5025
      2                                       2.0      0.511823                 1.0236   1.0236
      3                                       4.0      0.860001                 3.4400   3.4400
      4                                       8.0      0.102637                 0.8211   0.8211
total wait over the five retries: 5.8468 s | largest possible: 15.5 s
```

1. `random.Random(2026)` makes a generator with its own seed, separate from the module's shared one, so the run gives the same numbers every time and touches no other code's randomness.
2. `check` is a second generator with the same seed. Calling `check.random()` gives the fraction `u` that `draws.uniform(0, cap)` used, because both generators produce the same sequence and `uniform` draws one `random()` per call.
3. Output: the columns `wait` and `u * cap` agree in every row, and the total 5.8468 s matches the hand table's 5.846822 rounded to four places.

**Picture.** The left panel: hatched bars are the caps, doubling from 0.5 to 8; a diamond in each bar is the wait chosen, labelled with its value. The diamonds sit at random heights inside their bars. The right panel: the solid step line is the running total of the actual waits; the dashed step line is the running total if every wait hit its cap; the dotted horizontal line is a time budget of 5 s. Conclude: jitter on average halves the waiting compared with the caps, and the budget line shows where a time limit would stop the loop (the next idea).

![Left, bars of the backoff caps 0.5, 1, 2, 4, 8 seconds with a diamond marking each seeded full-jitter wait; right, the running total of waits against the running total of caps and a 5 second budget line](../../figures/H002_backoff.png)

#### Idea 3: a total time budget, with a clock the test controls

**Say it aloud.** "A total time budget" means "a limit on the time from the first attempt to giving up, across all attempts and waits". `time.monotonic()` reads "the monotonic clock".

**How to think about it.** A maximum number of attempts bounds how many times you try, but not how long it takes: with the caps above, four retries can take up to 7.5 s of waiting plus the time of the attempts themselves. `bedrock_app.py` configures connection and read timeouts, but its comment "These bound ONE call" overstates what they enforce. The [urllib3 timeout reference](https://urllib3.readthedocs.io/en/stable/reference/urllib3.util.html#urllib3.util.Timeout) distinguishes time between reads from a complete-response deadline; DNS resolution can also fall outside socket timeouts. Their sum is not a bound on the whole call. In this toy, operations take no time and failures make no external effect, so repeating them is safe. Its budget check limits scheduled waits; it cannot interrupt a slow or stuck operation. A real implementation needs a deadline mechanism that can stop a running call when the remaining budget expires, as well as checks before calls and waits. Capping socket timeouts alone does not enforce that complete-call deadline. Here the budget is checked before each wait: if the time used so far plus the next wait would pass the budget, stop now rather than wait and then fail anyway.

The clock matters. `time.monotonic()` is documented as "a monotonic clock, i.e. a clock that cannot go backwards. The clock is not affected by system clock updates. The reference point of the returned value is undefined, so that only the difference between the results of two calls is valid" ([time](https://docs.python.org/3.13/library/time.html#time.monotonic)). So measure elapsed time as a difference of two `monotonic()` calls, never with the wall clock, and never print a raw `monotonic()` value as if it meant something. For a test, pass in a fake clock whose `sleep` moves it forward: the loop runs instantly and gives the same times every run.

**By hand, every step.** Budget 5 s, the same waits as above, an operation that keeps failing.

| attempt fails at | elapsed | next wait | elapsed + wait | over 5? | action |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 0.0596 | 0.0596 | no | wait |
| 2 | 0.0596 | 0.5025 | 0.5621 | no | wait |
| 3 | 0.5621 | 1.0236 | 1.5857 | no | wait |
| 4 | 1.5857 | 3.4400 | 5.0257 | yes | give up after 4 attempts at elapsed 1.5857 |

Without the budget, the loop would wait 3.44 s more, try a fifth time, wait 0.82 s and try a sixth: about 5.85 s for nothing.

**In Python, line by line.**

<!-- run:H002-16 -->
```python
import random
import time

class FakeClock:
    """A clock the program controls, so the run is the same every time. sleep() moves it forward."""
    def __init__(self):
        self.now = 0.0
    def monotonic(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds

def call_with_retries(operation, *, clock, rng, max_attempts=6, base=0.5, max_delay=8.0, budget=5.0):
    start = clock.monotonic()
    for attempt in range(max_attempts):
        try:
            return operation(), attempt + 1, round(clock.monotonic() - start, 4)
        except TimeoutError:                            # stands for a retryable failure
            if attempt == max_attempts - 1:
                return "gave up: attempts used up", attempt + 1, round(clock.monotonic() - start, 4)
            wait = rng.uniform(0, min(max_delay, base * 2 ** attempt))
            if clock.monotonic() - start + wait > budget:
                return "gave up: time budget", attempt + 1, round(clock.monotonic() - start, 4)
            print(f"   attempt {attempt + 1} failed at t={clock.monotonic() - start:.4f}; waiting {wait:.4f} s")
            clock.sleep(wait)

def fails_first(n):
    count = {"calls": 0}
    def operation():
        count["calls"] += 1
        if count["calls"] <= n:
            raise TimeoutError("busy")
        return "ok"
    return operation

for n in (2, 10):
    print(f"an operation that fails {n} times:")
    print("  ->", call_with_retries(fails_first(n), clock=FakeClock(), rng=random.Random(2026)))

t0 = time.monotonic()
t1 = time.monotonic()
print("the real clock: time.monotonic() differences are never negative:", t1 - t0 >= 0)
```
<!-- out:H002-16 -->
```text
an operation that fails 2 times:
   attempt 1 failed at t=0.0000; waiting 0.0596 s
   attempt 2 failed at t=0.0596; waiting 0.5025 s
  -> ('ok', 3, 0.5621)
an operation that fails 10 times:
   attempt 1 failed at t=0.0000; waiting 0.0596 s
   attempt 2 failed at t=0.0596; waiting 0.5025 s
   attempt 3 failed at t=0.5621; waiting 1.0236 s
  -> ('gave up: time budget', 4, 1.5857)
the real clock: time.monotonic() differences are never negative: True
```

1. `FakeClock` has `monotonic()` (returns its own number) and `sleep(seconds)` (adds to it). The retry function receives the clock as an argument instead of calling `time` directly, so a test can control time.
2. In `call_with_retries(operation, *, clock, rng, ...)`, the bare `*` makes every following parameter keyword-only: pass `clock=FakeClock()`, not a second positional argument. The function records `start`, then calls the operation on each attempt. `except TimeoutError` represents a safe-to-repeat failure in this toy; a real timeout needs the effect-safety check from Idea 1. Other exceptions pass through unretried.
3. Before waiting it checks `clock.monotonic() - start + wait > budget` and stops if so. It returns the outcome, the number of attempts and the elapsed time.
4. `fails_first(n)` makes an operation that raises n times and then succeeds.
5. Output: failing twice, the call succeeds on attempt 3 after 0.5621 s of fake time; failing ten times, it gives up because of the budget after 4 attempts at 1.5857 s, the hand table's last row. The last line uses the real `time.monotonic()` and prints only whether a difference is non-negative, so the output is the same on every machine.

**Common mistake.** Two retry layers. If the HTTP library retries 3 times, each library call can make 1 + 3 = 4 attempts. If your loop retries 4 times, it can call that library 1 + 4 = 5 times. One outer operation can therefore make 4 × 5 = 20 network attempts; both layers add waits. `make_client` in `bedrock_app.py` (line 353) turns the library's retries off for this reason: "SDK retries are switched off (total_max_attempts=1) because ``BedrockChat`` does its own retries; two retry layers multiply waits."

**Why a researcher cares.** An evaluation that calls a model API thousands of times will meet throttling. Without backoff and jitter, its parallel workers retry together and are throttled again; without a budget, one stuck item can stall the whole run. And the retries change what is measured: [chapter 61, section 61.3](../../../tutorial/61_eval_and_test_infrastructure.md) says "Retries can be honest when the estimand includes them", warns that "A rate limit may become worse when retried immediately", and concludes "Thus an operational retry policy also needs bounded backoff and a total budget." Record every attempt, not only the last, so the analysis can tell a model failure from a transport failure. The same holds for agents: the ReAct loop of [chapter 35, section 35.10](../../../tutorial/35_reasoning_agents_rag_moe.md) runs a tool after every `Action` and stops "after `max_steps`"; `BedrockChat.ask` stops after `max_tool_rounds` tool rounds. A step limit bounds the agent's decisions; a retry budget bounds the time spent on any one of them. A real agent needs both.

## Translation practice

Translate “the request timed out” into a knowledge statement: the coordinator did not obtain a timely result; the effect may or may not have committed. Do not translate it into “the tool did nothing.”

Translate “retry request k” into “request the result for the same persisted namespace, ID, and arguments.” Generating a new random ID changes the operation under this protocol.

Repair “the database commits the agent task atomically.” Each database commits its own transaction. The workflow between journal and ledger contains a visible uncertainty window. The model's task may require many other effects and acceptance criteria.

Repair “the receipt proves task success.” It proves, under the trusted tool/storage contract, that the specified counter operation has a recorded result. It does not prove that the model requested the correct amount or that the user's broader objective was satisfied.

## Exercises

1. Starting from zero, execute `(A,4)`, `(B,6)`, `(A,4)`. Give each receipt, final counter, and number of effects. Explain the third receipt.
2. Enumerate the three journal states and two tool states in the ordinary path. Which pending state contains an effect? Why is it not necessarily a defect?
3. Prove the invariant `B = sum of amounts in L` for a new key, an existing key, and an aborted tool transaction. State the storage assumption used in the last case.
4. A retry uses A with amount 9 after A was bound to 4. Choose among return old receipt, apply extra 5, or reject. Explain the project's choice and why a new business action needs explicit semantics.
5. A worker exits before intent. What does resume return? What information must an outer layer supply to perform the intended request afterward?
6. A worker exits after updating the counter but before committing the tool transaction. Compare that outcome with exit after the tool commit but before saving the journal result.
7. Explain why a local “sent” flag does not fix a remote increment tool with no deduplication support. Construct the two indistinguishable histories.
8. Describe why committing the counter and receipt separately is defective. Which invariant would the supplied wrong control violate?
9. There are 100 accepted pending journal IDs and zero effects. Can a new ID be accepted? Can an existing one be retried? Identify which budget is being enforced.
10. Why does `return total` inside `_apply` not return before its surrounding context manager commits? Why would substituting `.commit()` under `autocommit=True` be wrong?
11. A ledger file disappears while its journal survives. Evaluate silently creating a new ledger. Explain what the implemented missing-file and identity checks do and what an attacker with write access could defeat.
12. Extend the proof goal to an arbitrary `append` command. Identify the missing mechanism. Then name three claims not established by the seven crash tests.

## Worked solutions

1. The receipts are 4, 10, and 4. The final counter is 10 and there are two effects. A's receipt records its original post-operation balance. B changed the present counter but did not rewrite A's historical result. The third call reads A's keyed result and adds nothing.
2. Journal states are absent, pending, and completed; tool states are absent keyed effect and committed keyed effect. The ordinary pairs are `(absent,absent)`, `(pending,absent)`, `(pending,committed)`, and `(completed,committed)`. The third pair is unavoidable between the separate commits. Pending is incomplete coordinator knowledge, so it permits both tool realities.
3. Initially zero equals the empty sum. A new key adds a to the counter and one amount a to the map in one transaction, preserving equality. An existing matching key changes neither, preserving equality. An aborted transaction contributes neither committed update, assuming SQLite recovery supplies its stated atomicity under the applicable storage conditions. Separately committing just the counter would break that last argument.
4. Reject. A's identity is already bound to amount 4; calling it 9 is not a retry of the same request. Returning the old receipt would conceal a changed request, and adding 5 invents amendment semantics absent from the contract. A separate intended increment must be explicitly requested with its own stable identity and amount.
5. Resume returns an empty list because no accepted request exists. An outer layer must provide the original ID and amount, with the correct persisted namespace/store context, to resubmit. The lab test has those inputs and supplies them explicitly. This does not demonstrate recovery of never-written memory.
6. Before tool commit, reopening rolls back the uncommitted counter change; the pending request can perform its first effect. After tool commit, the effect and receipt already exist; the pending request must query/retry the same key and obtain the original receipt without a second change. The journal can look identical in both cases, so the ledger contract resolves the uncertainty.
7. Marking sent before sending can leave a sent flag when nothing was delivered. Marking it after sending can leave no flag when the effect happened. Even with a sent flag, an absent response fits both a dropped request and a committed effect with a dropped response. Without new evidence or an idempotent effect contract, blindly retrying and never retrying each fail one desired property.
8. A crash after the counter commit but before receipt commit leaves B increased with no corresponding amount in L. The control yields B=7 and an empty L, so `7 ≠ 0` violates the invariant. A later request cannot deduplicate against a missing key. The fix must put the effect and receipt in the same atomic owner-side transaction or supply another equivalent enforcement mechanism.
9. A new ID is rejected; an existing matching ID may be retried. The 100 limit bounds distinct accepted intents, including unfinished ones. It is neither a limit on invocations nor a wall-clock bound. Keeping pending requests in the count prevents failures from bypassing the acceptance budget.
10. Exiting a with block invokes its context manager before the function returns. The generator resumes after yield and issues SQL COMMIT; if that raises, the caller receives the exception rather than the computed normal return. Python `.commit()` is a no-op in the selected autocommit mode, so it would not commit the explicit SQL transaction as intended. Use one understood transaction-control style consistently.
11. A fresh ledger forgets previously committed keys, so resuming an old pending request might repeat an already-real effect in a corresponding external system. `mode=rw` refuses a missing store, and the saved identity rejects an accidentally substituted fresh ledger. An attacker able to rewrite both stores could forge matching identities or results. The checks are continuity checks within a trusted storage boundary, not authentication or malicious-filesystem containment.
12. Appending and recording a key must have a common atomic effect boundary, or the append must offer another independently enforced conditional/idempotent contract. Merely adding a journal row does not make an arbitrary command idempotent. The seven tests do not establish power-loss survival, all scheduling/interruption points, general command idempotency, infinite future liveness, real model integration, or correct user-task selection. Any three of these, with the relevant missing evidence, answer the question.

## Checkpoint

Advance when you can reconstruct all four ordinary state pairs, explain why a pending request may already have an effect, prove the counter invariant with its assumptions, and predict every crash-matrix row before running it. Demonstrate the wrong-key and split-transaction controls and explain the two different reasons they fail. State which component enforces the effect guarantee and why its key is not an authorization token. Keep the larger harness map active: transport, actual model integration, command isolation, context, editing, and task evaluation require their own implementations and evidence.

## Thinking like a researcher

### Questions to ask every time

When you read or build any program whose steps change something outside itself, in this order:

1. What are the effects, and who owns each one? Which records live in the process, which on disk, which in another system?
2. Draw every point at which the process could die. For each: what is on disk, and what has happened outside? Which pairs of situations look the same to a restarted process?
3. Is every save atomic under its stated assumptions? Find the line that opens the state file. Is it `"w"` on the real file (can tear), or a complete temporary file followed by `os.replace`? Is the temporary path private to this writer, or is there one writer at a time? Are all intended bytes written and flushed before replacement, with `fsync` for the durability goal? How are competing state updates coordinated?
4. What does a restart do with a step that was running at the crash? Does it repeat it? Is the repeat safe?
5. Who chooses the idempotency key, when, and where is it stored? Is it chosen once before the first attempt, or inside the retry loop? Does it bind the arguments, so that a changed request is refused?
6. Does the receiver check the key and make the effect in one transaction?
7. Which failures does the retry loop retry? Does it retry a timeout without a key? Does it retry a validation error?
8. What bounds the retries: a number of attempts, a total time budget, or both? Is there a second retry layer underneath that multiplies them?
9. Which property is claimed: at most one effect (safety) or eventual completion (liveness)? Under which assumptions?
10. What test would fail if each mechanism were removed? (The lab's two defective controls answer this for the key and for the single transaction.)

### Where this lives in real systems

Each pointer below was opened and checked on 2026-12-08.

- A production-shaped retry loop: `BedrockChat` in [`code/cloud/enterprise/app/bedrock_app.py`](../../../code/cloud/enterprise/app/bedrock_app.py). `RETRYABLE_ERRORS` (lines 32 to 41) lists the five error codes worth retrying; `backoff` (lines 247 to 249) is full jitter; `converse` (lines 251 to 273) retries only those codes, never a client-side timeout, and never after the last attempt; the defaults are `max_attempts=4`, `base_delay=0.5`, `max_delay=8.0` and `max_tool_rounds=4`. The comment at lines 43 to 49 overstates the connection/read settings as bounding one complete call; the timeout discussion above explains the limit. `make_client` turns the library's own retries off because "two retry layers multiply waits". The class takes an injectable `sleep` and `rng`, the same move as the fake clock of this lesson.
- The tool loop that the retries sit inside: `BedrockChat.ask` (lines 276 to 300) makes at most `max_tool_rounds + 1` model calls; and the ReAct loop of [chapter 35, section 35.10](../../../tutorial/35_reasoning_agents_rag_moe.md), which stops "at `finish[...]` or after `max_steps`".
- Retries and idempotent storage in evaluation: [chapter 61](../../../tutorial/61_eval_and_test_infrastructure.md), section 61.3 ("Thus an operational retry policy also needs bounded backoff and a total budget."), section 61.8 (a primary key makes re-ingestion idempotent; choose the record's identity "at the observation level"), and the troubleshooting table of section 61.10 ("Rerun passes after an HTTP failure": retain the first attempt).
- The lab and its evidence: [`recovery.py`](../projects/02_recovery/recovery.py) and [`test_recovery.py`](../projects/02_recovery/test_recovery.py). `test_02_all_named_crash_boundaries_and_repeated_resume` (line 45) is the crash matrix; `test_15_changed_retry_key_control_exposes_duplicate_effect` (line 221) and `test_16_split_effect_and_receipt_control_exposes_orphan_effect` (line 232) are the two defective controls; `test_10_missing_store_is_not_silently_recreated` (line 165) is the missing-ledger refusal.
- Outside this repository: the Stripe API's idempotent requests, where "A client generates an idempotency key, which is a unique key that the server uses to recognize subsequent retries of the same request", and "The idempotency layer compares incoming parameters to those of the original request and errors if they're not the same to prevent accidental misuse" ([Stripe API reference](https://docs.stripe.com/api/idempotent_requests)). That is the original's `apply(k,a)` with its refusal of a changed amount, in a payment service.

### A small investigation

**Question.** One hundred clients are refused by a busy service at the same moment, and each retries four times with exponential backoff (base 0.5 s, max_delay 8 s). How much does full jitter lower the largest number of retries in a fixed bin `[0.1j, 0.1(j + 1))` seconds, for nonnegative integer j? A bin includes its left edge and excludes its right edge. Its edges stay fixed at multiples of 0.1 s; we do not slide the interval to find a larger count.

**Set-up.** The service stays busy, so every attempt fails and every client makes all four retries; this isolates the timing. The clients are stand-ins that only compute their retry times; no service exists.

**Prediction, written before running.** Without jitter, every client waits exactly 0.5, 1, 2 and 4 s, so all 100 retries arrive together at 0.5, 1.5, 3.5 and 7.5 s: the busiest bin holds 100, and only 4 bins are used. With full jitter, the first retry is uniform on [0, 0.5], which spreads 100 clients over 5 bins, about 20 each. For the second retry, call the two independent waits X and Y. X is uniform on [0, 0.5], so an interval of width dx has probability dx/0.5. Y is uniform on [0, 1], so an interval of height dy has probability dy/1. Independence means multiply: the pair lands in their small rectangle with probability (dx/0.5)(dy/1) = (dx × dy)/0.5. Equal-area rectangles therefore have equal probabilities. Adding such pieces gives a region's probability as its area divided by the full rectangle's area, 0.5. Here dx and dy name interval widths, not derivatives. For 0 ≤ t ≤ 0.5, pairs with X + Y ≤ t form a right triangle with area t²/2. Dividing by the rectangle's area gives probability t². Thus the chance of a second retry in [0.4, 0.5] is 0.5² − 0.4² = 0.09, giving 100 × 0.09 = 9 expected second retries there. The first and second retries alone contribute 20 + 9 = 29 on average; later retries add a little more. I estimate a busiest bin near 30, around 0.4 to 0.5 s. This is an estimate of a random peak, not a guaranteed bound. The total remains 400: jitter spreads retries, it does not remove them.

**Criterion, decided before running.** The prediction holds if the busiest jittered bin holds between 20 and 40 retries (at most 40% of the no-jitter peak), the total is 400 for both, and the no-jitter run uses exactly 4 bins.

<!-- run:H002-17 -->
```python
import random
from collections import Counter

clients, retries, base, max_delay, window = 100, 4, 0.5, 8.0, 0.1
rng = random.Random(0)

def retry_times(jitter):
    """Times at which each client sends retries 1..4, if every attempt fails (the server stays busy)."""
    times = []
    for _ in range(clients):
        t = 0.0
        for attempt in range(retries):
            cap = min(max_delay, base * 2 ** attempt)
            t += rng.uniform(0, cap) if jitter else cap
            times.append(t)
    return times

for jitter in (False, True):
    times = retry_times(jitter)
    per_bin = Counter(int(t / window) for t in times)
    busiest = max(per_bin.values())
    print(f"{'full jitter' if jitter else 'no jitter':<12} retries sent: {len(times)} | busiest fixed {window} s bin: "
          f"{busiest} retries | bins used: {len(per_bin)} | last retry at {max(times):.2f} s")
```
<!-- out:H002-17 -->
```text
no jitter    retries sent: 400 | busiest fixed 0.1 s bin: 100 retries | bins used: 4 | last retry at 7.50 s
full jitter  retries sent: 400 | busiest fixed 0.1 s bin: 31 retries | bins used: 63 | last retry at 6.67 s
```

**Result.** No jitter: busiest bin 100, 4 bins used, last retry at 7.50 s (0.5 + 1 + 2 + 4). Full jitter: busiest bin 31, inside the predicted range, with 400 retries spread over 63 bins. The criterion is met. The figure shows where the 31 sits: the first half second, where the first retries of all clients fall.

![A histogram of retries per fixed 0.1 second bin for 100 clients with full jitter, mostly below 31, against four spikes of 100 retries each at 0.5, 1.5, 3.5 and 7.5 seconds without jitter](../../figures/H002_jitter_herd.png)

**What would have changed my mind.** A peak outside 20 to 40 would fail this run's prediction criterion, but would not identify a cause. A single run can exceed 40 with independent random waits. Repeating the same calculation with seed 30 produced a peak of 45. Check many seeds before attributing an unusually high peak to a bug. Possible bugs include the wrong jitter range or restarting the generator with the same seed in each worker, which makes workers repeat the same waits. This result says nothing about how fast the service recovers; no service was simulated. Report the spread across seeds before claiming a general peak reduction.

### Say it in one minute

"A process crash loses volatile memory. Committed effects survive under the storage assumptions; uncommitted updates can roll back. So I save state after every step. With one writer at a time, I save it atomically: write a temporary file, flush, fsync, then `os.replace`, which swaps it in all at once; a plain write can leave a torn file. Saving does not remove the window between an effect and its record: after a crash in that window, the journal says 'pending' whether or not the effect happened, and no amount of looking at my own records can tell. The repair belongs to the receiver: I choose one idempotency key per operation before the first attempt, store it, and send it every time; the receiver applies a key at most once, in the same transaction as the effect, and returns the original receipt to a repeat. With eventual successful execution, repeated delivery to such a receiver gives one committed effect. Retries then become safe, but they still need limits: retry only failures that can turn out differently, wait with exponential backoff and full jitter so that clients do not retry in step, and stop at a total time budget."

## More practice, fully worked

### Problem 1 (routine, by hand)

base = 1 s, max_delay = 10 s, full jitter. Suppose the five random fractions u come out as 0.25, 0.5, 0.75, 0.1, 0.9. Compute each cap and each wait, the total, and the largest possible total.

**Solution.** cap = min(10, 1 × 2^attempt): attempt 0, min(10, 1) = 1; attempt 1, min(10, 2) = 2; attempt 2, min(10, 4) = 4; attempt 3, min(10, 8) = 8; attempt 4, min(10, 16) = 10 (the ceiling). Waits u × cap: 0.25 × 1 = 0.25; 0.5 × 2 = 1; 0.75 × 4 = 3; 0.1 × 8 = 0.8; 0.9 × 10 = 9. Total: 0.25 + 1 + 3 + 0.8 + 9 = 14.05 s. Largest possible: 1 + 2 + 4 + 8 + 10 = 25 s. Check:

<!-- run:H002-18 -->
```python
base, max_delay = 1.0, 10.0
fractions = [0.25, 0.5, 0.75, 0.1, 0.9]        # given "random" fractions u, one per wait
total = 0.0
for attempt, u in enumerate(fractions):
    cap = min(max_delay, base * 2 ** attempt)
    wait = u * cap
    total += wait
    print(f"attempt {attempt}: cap = min({max_delay:g}, {base:g} * 2**{attempt}) = {cap:g}; wait = {u} * {cap:g} = {wait:g}")
print("total wait:", round(total, 6), "| largest possible:", sum(min(max_delay, base * 2 ** a) for a in range(5)))
```
<!-- out:H002-18 -->
```text
attempt 0: cap = min(10, 1 * 2**0) = 1; wait = 0.25 * 1 = 0.25
attempt 1: cap = min(10, 1 * 2**1) = 2; wait = 0.5 * 2 = 1
attempt 2: cap = min(10, 1 * 2**2) = 4; wait = 0.75 * 4 = 3
attempt 3: cap = min(10, 1 * 2**3) = 8; wait = 0.1 * 8 = 0.8
attempt 4: cap = min(10, 1 * 2**4) = 10; wait = 0.9 * 10 = 9
total wait: 14.05 | largest possible: 25.0
```

### Problem 2 (routine, trace by hand)

A keyed counter starts at 0 with an empty ledger. It receives `apply(A, 4)`, `apply(B, 6)`, `apply(A, 4)`, `apply(A, 9)`. Write the trace: state before, request, rule that applies, state after and receipt.

**Solution.**

| counter, ledger before | request | rule | counter, ledger after | receipt |
| --- | --- | --- | --- | --- |
| 0, {} | apply(A, 4) | A new: add, record | 4, {A: (4, 4)} | 4 |
| 4, {A} | apply(B, 6) | B new: add, record | 10, {A: (4, 4), B: (6, 10)} | 10 |
| 10, {A, B} | apply(A, 4) | A known, same amount: return original receipt | 10, same | 4 |
| 10, {A, B} | apply(A, 9) | A known, different amount: refuse | 10, same | (refused) |

The third receipt is 4, the original, not the current 10. Invariant: 10 = 4 + 6.

<!-- run:H002-19 -->
```python
class KeyedCounter:
    def __init__(self):
        self.counter, self.ledger = 0, {}
    def apply(self, key, amount):
        if key in self.ledger:
            bound, receipt = self.ledger[key]
            if bound != amount:
                raise ValueError(f"{key} is bound to {bound}, not {amount}")
            return receipt
        self.counter += amount
        self.ledger[key] = (amount, self.counter)
        return self.counter

c = KeyedCounter()
for key, amount in [("A", 4), ("B", 6), ("A", 4), ("A", 9)]:
    try:
        receipt = c.apply(key, amount)
        print(f"apply({key}, {amount}) -> receipt {receipt} | counter {c.counter} | effects {len(c.ledger)}")
    except ValueError as error:
        print(f"apply({key}, {amount}) -> refused: {error} | counter {c.counter} | effects {len(c.ledger)}")
print("invariant counter == sum of amounts:", c.counter == sum(a for a, _ in c.ledger.values()))
```
<!-- out:H002-19 -->
```text
apply(A, 4) -> receipt 4 | counter 4 | effects 1
apply(B, 6) -> receipt 10 | counter 10 | effects 2
apply(A, 4) -> receipt 4 | counter 10 | effects 2
apply(A, 9) -> refused: A is bound to 4, not 9 | counter 10 | effects 2
invariant counter == sum of amounts: True
```

### Problem 3 (find and repair)

This program means to save state atomically. Predict what `state.json` holds at the line marked WRONG, then run it.

<!-- run:H002-20 -->
```python
import os

def on_disk(path):
    """What another reader sees right now: open the file separately and read it."""
    with open(path, encoding="utf-8") as other:
        return repr(other.read())

with open("note.txt", "w", encoding="utf-8") as stream:
    stream.write('{"step": 4}')
    print("after write():     another reader sees", on_disk("note.txt"))
    stream.flush()
    print("after flush():     another reader sees", on_disk("note.txt"))
    os.fsync(stream.fileno())
    print("after os.fsync():  another reader sees", on_disk("note.txt"), "(same text; now also on the disk)")

# The order matters: replacing before the data has left Python's buffer.
with open("state.json", "w", encoding="utf-8") as stream:
    stream.write('{"step": 3}')
with open("state.json.tmp", "w", encoding="utf-8") as stream:
    stream.write('{"step": 4}')
    os.replace("state.json.tmp", "state.json")           # WRONG: too early
    print("replaced before flush: state.json holds", on_disk("state.json"))
print("after the with block closed the file:  state.json holds", on_disk("state.json"))
```
<!-- out:H002-20 -->
```text
after write():     another reader sees ''
after flush():     another reader sees '{"step": 4}'
after os.fsync():  another reader sees '{"step": 4}' (same text; now also on the disk)
replaced before flush: state.json holds ''
after the with block closed the file:  state.json holds '{"step": 4}'
```

**Solution.** The first three lines show the mechanism: for this short string and buffering configuration, after `write()` another reader sees `''`, because the text is still in Python's buffer inside the process; `flush()` hands it to the operating system, and only then can another reader see it. The bug: `os.replace` runs before `flush()`, so the new name points at an empty file in this short-write example. A crash at that moment would leave `state.json` empty: the torn-file failure that the pattern was meant to prevent, with both the old and new states lost. In this buggy short-write example, the file becomes complete when the `with` block closes it and flushes the buffer. Closing is not generally the first moment another reader can see complete data: the first block explicitly flushes while still open. A large write may already expose some or all bytes before an explicit flush; do not assume it always leaves an empty file or always a partial prefix. The repair moves the replace after the block and adds the flush and fsync:

<!-- run:H002-21 -->
```python
import json
import os

def on_disk(path):
    with open(path, encoding="utf-8") as other:
        return repr(other.read())

def save_atomic(path, state):
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(state, sort_keys=True))
        stream.flush()                                  # buffer -> operating system
        os.fsync(stream.fileno())                       # operating system -> disk
    os.replace(temporary, path)                         # only now, after the file is complete and closed

with open("state.json", "w", encoding="utf-8") as stream:
    stream.write('{"step": 3}')
save_atomic("state.json", {"step": 4})
print("after save_atomic: state.json holds", on_disk("state.json"),
      "| temporary file left:", os.path.exists("state.json.tmp"))
```
<!-- out:H002-21 -->
```text
after save_atomic: state.json holds '{"step": 4}' | temporary file left: False
```

How to spot it in review: all intended bytes must be written and flushed before replacement; `fsync` serves the stated durability goal. This example also closes the stream first. On the POSIX system used here, replacement can occur while the stream is still open if writing is complete, the buffers have been flushed and fsynced, and no further writes occur. Being outside `with` is not the essential condition. Further durability steps may follow replacement; retain the power-loss limitation stated above.

### Problem 4 (explain aloud)

A tool call to "send the weekly report e-mail" times out after 20 seconds. A colleague says: "It timed out, so it failed; run it again." Explain, aloud, in four or five sentences, why that is not safe, and what would make it safe.

**Solution.** "A timeout tells us that no reply arrived within 20 seconds; it does not tell us what the tool did. The request may have been lost, in which case nothing was sent, or the tool may have sent the e-mail and the reply was lost or slow, in which case it was sent. From our side the two look identical, so 'it failed' is a guess. Running it again is safe only if the receiver can recognise the repeat: we send the same idempotency key, chosen once for this week's report, and the mail service sends at most one message per key. Without a key, the safe moves are to ask the service whether the message was sent, or to accept that the user may get it twice."

Things to check in your answer: you said what a timeout *does* mean (no reply in time); you named the two worlds; you put the repair on the receiver's side; you kept the same key for the retry.

### Problem 5 (coding)

Write a `KeyedCounter` class whose `apply(key, amount)` makes each key's effect at most once, binds the key to its amount, returns the original receipt to a repeat, and refuses an amount that is not a positive integer. Write tests first: same key twice; changed amount; two different keys with the same amount; and the invariant counter = sum of bound amounts.

**Solution.**

<!-- run:H002-22 -->
```python
import unittest

class KeyedCounter:
    """An idempotent receiver: each key is applied at most once and is bound to its amount."""
    def __init__(self):
        self.counter, self.ledger = 0, {}
    def apply(self, key, amount):
        if type(amount) is not int or amount < 1:
            raise ValueError("amount must be a positive integer")
        if key in self.ledger:
            bound, receipt = self.ledger[key]
            if bound != amount:
                raise ValueError(f"{key} is bound to {bound}, not {amount}")
            return receipt
        self.counter += amount
        self.ledger[key] = (amount, self.counter)
        return self.counter

class ReceiverTests(unittest.TestCase):
    def test_same_key_twice_is_one_effect_with_the_original_receipt(self):
        c = KeyedCounter()
        self.assertEqual(c.apply("A", 7), 7)
        self.assertEqual(c.apply("B", 5), 12)
        self.assertEqual(c.apply("A", 7), 7)          # original receipt, not today's 12
        self.assertEqual(c.counter, 12)

    def test_changed_amount_under_a_key_is_refused_without_effect(self):
        c = KeyedCounter()
        c.apply("A", 7)
        with self.assertRaises(ValueError):
            c.apply("A", 9)
        self.assertEqual(c.counter, 7)

    def test_different_keys_are_different_operations(self):
        c = KeyedCounter()
        c.apply("A", 7)
        c.apply("B", 7)
        self.assertEqual(c.counter, 14)

    def test_invariant_counter_equals_sum_of_bound_amounts(self):
        c = KeyedCounter()
        for key, amount in [("A", 3), ("B", 4), ("A", 3), ("C", 1), ("B", 4)]:
            c.apply(key, amount)
        self.assertEqual(c.counter, sum(a for a, _ in c.ledger.values()))

result = unittest.TestResult()
unittest.defaultTestLoader.loadTestsFromTestCase(ReceiverTests).run(result)
print("tests run:", result.testsRun, "| failures:", len(result.failures), "| errors:", len(result.errors))
```
<!-- out:H002-22 -->
```text
tests run: 4 | failures: 0 | errors: 0
```

Line by line: `type(amount) is not int` refuses `True` and `7.0` as well as strings (lesson 001 explains why `isinstance` would accept `True`). The known-key branch checks the amount before returning, so a changed request never gets the old receipt. The new-key branch updates the counter and records the key in two adjacent lines; in a database those two lines would sit in one transaction. The tests are run with `unittest.TestResult` so that the snippet prints one summary line; in a project file you would run `python -m unittest`.

### Problem 6 (machine learning: the worst case of a model client)

`BedrockChat` in `bedrock_app.py` has `max_attempts=4`, `base_delay=0.5`, `max_delay=8.0`, `max_tool_rounds=4`. (a) For one `converse` call that is throttled every time, how many attempts are made, how many waits, and what is the largest total wait? (b) For one turn (`ask`), what is the largest number of model calls, of attempts, and of total backoff waiting? (c) What does a read timeout do? Check (a) and (c) against a copy of the retry loop with a scripted client.

**Solution.**

(a) The loop runs `for attempt in range(4)`; it waits after attempts 0, 1 and 2, and on attempt 3 (`last`) it raises instead of waiting. So 4 attempts and 3 waits, with caps min(8, 0.5 × 2^a) = 0.5, 1, 2. The largest total wait is 0.5 + 1 + 2 = 3.5 s. The cap 8 is never reached with these defaults.

(b) A turn makes at most `max_tool_rounds + 1` = 5 model calls (the class docstring). Each can make up to 4 attempts, so at most 5 × 4 = 20 attempts and 5 × 3.5 = 17.5 s of backoff waiting, before counting the time of the calls themselves. The client configures a 3 s connection timeout and a 20 s read timeout ([botocore configuration](https://docs.aws.amazon.com/botocore/latest/reference/config.html)). Their sum is not a complete-call deadline: read timeouts limit intervals between socket reads, and DNS resolution can fall outside those limits. The 17.5 s bound covers backoff waits only. Enforcing a total elapsed-time budget requires an additional deadline mechanism. Compare this project's configured Lambda default of 25 s (`timeout_seconds` in [`variables.tf`](../../../code/cloud/enterprise/terraform/modules/qa_service/variables.tf)): the code's own comment says "A turn with retries or tool rounds can still exceed the Lambda timeout." There is no total budget across the turn.

(c) A read timeout is not retried: `converse` turns it into a `BedrockError` on the first attempt.

<!-- run:H002-23 -->
```python
import random

# The retry loop of BedrockChat.converse() in code/cloud/enterprise/app/bedrock_app.py, with a scripted
# client in place of Amazon Bedrock. No network.
RETRYABLE_ERRORS = {"ThrottlingException", "ModelTimeoutException", "ServiceUnavailableException",
                    "InternalServerException", "ModelNotReadyException"}

class ClientError(Exception):
    def __init__(self, code):
        super().__init__(code)
        self.code = code

class ReadTimeoutError(Exception):
    pass

def converse(client, max_attempts=4, base_delay=0.5, max_delay=8.0, rng=None):
    attempts, delays = 0, []
    for attempt in range(max_attempts):
        attempts += 1
        try:
            return client(), attempts, delays
        except ReadTimeoutError:
            return "BedrockError(ReadTimeoutError)", attempts, delays        # not retried
        except ClientError as err:
            last = attempt == max_attempts - 1
            if err.code not in RETRYABLE_ERRORS or last:
                return f"BedrockError({err.code})", attempts, delays
            delays.append(round(rng.uniform(0, min(max_delay, base_delay * 2 ** attempt)), 4))

def always(exception):
    def client():
        raise exception
    return client

for name, client in [("throttled every time", always(ClientError("ThrottlingException"))),
                     ("invalid request", always(ClientError("ValidationException"))),
                     ("read timeout", always(ReadTimeoutError()))]:
    outcome, attempts, delays = converse(client, rng=random.Random(2026))
    print(f"{name:<21} -> {outcome:<34} attempts {attempts} | waits {delays} | caps used "
          f"{[min(8.0, 0.5 * 2 ** a) for a in range(len(delays))]}")
```
<!-- out:H002-23 -->
```text
throttled every time  -> BedrockError(ThrottlingException)  attempts 4 | waits [0.0596, 0.5025, 1.0236] | caps used [0.5, 1.0, 2.0]
invalid request       -> BedrockError(ValidationException)  attempts 1 | waits [] | caps used []
read timeout          -> BedrockError(ReadTimeoutError)     attempts 1 | waits [] | caps used []
```

The copy keeps the control flow of `converse` (lines 251 to 273) and replaces the AWS client with functions that raise. The waits printed are the first three of the same seeded generator used earlier in this lesson, 0.0596, 0.5025 and 1.0236, each below its cap. For a researcher running evaluations through this client, (b) is the number to plan around: a heavily throttled turn can spend most of its time limit waiting, and the attempt counts recorded in `TurnResult` are what show this in the logs.

### Problem 7 (harder: how often does at-least-once duplicate?)

Each attempt's request is lost with probability a = 0.2, and, if it arrives, its reply is lost with probability b = 0.1, independently. The sender retries until a reply arrives; the receiver has no key. Derive the mean number of effects per operation, the fraction of operations with a duplicate, and the mean number of attempts. Then check by simulation.

**Solution.**

1. Every attempt whose request arrives makes an effect. Look only at those attempts: each one ends the operation if its reply arrives (probability 1 − b) and leads to another arrived attempt otherwise. A geometric count is the number of independent trials up to and including the first success, with the same success probability p on every trial. Let T be its mean. One trial always happens; with probability 1 − p, the process then starts over with mean T remaining trials. Thus T = 1 + (1 − p)T, so pT = 1 and T = 1/p for p > 0. Here the trials are arrived attempts and success means a delivered reply, so p = 1 − b. The mean effects are 1 / (1 − b) = 1 / 0.9 = 10/9 ≈ 1.1111 (four decimal places). The request-loss probability a does not appear: lost requests cost attempts but make no effects.
2. A duplicate means two or more effects, which happens exactly when the first arrived attempt's reply is lost: probability b = 0.1.
3. Each attempt ends the operation with probability (1 − a)(1 − b) = 0.8 × 0.9 = 0.72, so the number of attempts is geometric with mean 1 / 0.72 = 25/18 ≈ 1.3889 (four decimal places).

<!-- run:H002-24 -->
```python
import random

a, b = 0.2, 0.1           # a: chance an attempt's request is lost; b: chance its reply is lost
operations = 100_000
rng = random.Random(11)
total_effects = duplicated = total_attempts = 0
for _ in range(operations):
    effects = attempts = 0
    while True:                                  # at-least-once: retry until a reply arrives
        attempts += 1
        if rng.random() < a:
            continue                             # request lost: no effect, no reply
        effects += 1                             # the receiver ran the effect (no key)
        if rng.random() < b:
            continue                             # reply lost: retry
        break
    total_effects += effects
    total_attempts += attempts
    duplicated += effects > 1
p = (1 - a) * (1 - b)
print(f"mean effects per operation: {total_effects / operations:.4f} | predicted 1/(1-b) = {1 / (1 - b):.4f}")
print(f"fraction duplicated:        {duplicated / operations:.4f} | predicted b = {b}")
print(f"mean attempts:              {total_attempts / operations:.4f} | predicted 1/((1-a)(1-b)) = {1 / p:.4f}")
```
<!-- out:H002-24 -->
```text
mean effects per operation: 1.1117 | predicted 1/(1-b) = 1.1111
fraction duplicated:        0.1008 | predicted b = 0.1
mean attempts:              1.3895 | predicted 1/((1-a)(1-b)) = 1.3889
```

All three simulated values are within about 0.001 of the predictions (100,000 operations, so the standard error of the duplicate fraction—the spread of that fraction across independent repetitions, using √(p(1 − p)/n) derived above—is √(0.1 × 0.9 / 100000) ≈ 0.00095, rounded to five decimal places). The useful conclusion for practice: without a key, the duplicate rate equals the reply-loss rate, however reliable the request path is. Making requests more reliable does not fix duplicates; only the receiver can.

## Notebook

The companion notebook is the workbench for this lesson: [`notebooks/prereq_steps/pqH002_persistence_retries_and_idempotency.ipynb`](../../../notebooks/prereq_steps/pqH002_persistence_retries_and_idempotency.ipynb). It follows the lesson's order: the crash that loses memory, the double charge, the delivery table, the keyed tool, the torn and the atomic write, persist and resume, SQLite transactions, the real `os._exit` crash matrix, backoff with jitter and the time budget, and the herd of clients. Before each code cell it says what the cell does, gives a line to say aloud and asks for a prediction; after each cell it says what to notice. Values that you are meant to change are marked `# <- edit me` (the crash step, the network's loss probabilities, the backoff base and ceiling, the budget, the number of clients). It draws this lesson's figures live, includes a plot whose parameters you can change, and ends with five "Try it" exercises with answers. Every file it writes goes into a temporary folder that it deletes at the end.

## Sources

Every page below was opened on 2026-12-08, and each quotation in the added layer was checked against the page. The Python pages are the documentation for version 3.13, the interpreter that ran every snippet (3.13.5). The original lesson's own links (Python 3.12 `sqlite3`, SQLite's transaction, atomic commit and pragma pages) are kept as they were.

**Primary sources**

1. Python Software Foundation. *The Python Standard Library*, "os: Miscellaneous operating system interfaces": `os.replace`, `os.fsync`, `os._exit`. https://docs.python.org/3.13/library/os.html (accessed 2026-12-08). Used for: "If successful, the renaming will be an atomic operation (this is a POSIX requirement)"; "The operation may fail if src and dst are on different filesystems"; "first do f.flush(), and then do os.fsync(f.fileno())"; `_exit` "without calling cleanup handlers, flushing stdio buffers, etc." Sections: saving state; the crash matrix.
2. Python Software Foundation. *The Python Standard Library*, "io: Core tools for working with streams", `IOBase.flush`. https://docs.python.org/3.13/library/io.html (accessed 2026-12-08). Used for: "Flush the write buffers of the stream if applicable." Section: saving state.
3. Python Software Foundation. *The Python Standard Library*, "Built-in Functions", `open`. https://docs.python.org/3.13/library/functions.html (accessed 2026-12-08). Used for: `'w'` "open for writing, truncating the file first". Section: saving state (the torn file).
4. Python Software Foundation. *The Python Standard Library*, "json: JSON encoder and decoder". https://docs.python.org/3.13/library/json.html (accessed 2026-12-08). Used for: `dumps` ("Serialize obj to a JSON formatted str"); "If the data being deserialized is not a valid JSON document, a JSONDecodeError will be raised." Section: saving state.
5. Python Software Foundation. *The Python Standard Library*, "time: Time access and conversions", `time.monotonic`. https://docs.python.org/3.13/library/time.html (accessed 2026-12-08). Used for: "a clock that cannot go backwards", "not affected by system clock updates", "only the difference between the results of two calls is valid". Section: retries (time budget).
6. Python Software Foundation. *The Python Standard Library*, "random: Generate pseudo-random numbers", `uniform`. https://docs.python.org/3.13/library/random.html (accessed 2026-12-08). Used for: `uniform` computed as "a + (b-a) * random()". Section: retries (backoff by hand).
7. Python Software Foundation. *The Python Standard Library*, "sqlite3: DB-API 2.0 interface for SQLite databases". https://docs.python.org/3.13/library/sqlite3.html (accessed 2026-12-08). Used for: `commit()` does nothing "If autocommit is True"; `in_transaction` "True if a transaction is active (there are uncommitted changes), False otherwise". Section: the SQLite operations.
8. Python Software Foundation. *The Python Standard Library*, "contextlib: Utilities for with-statement contexts", `contextmanager`. https://docs.python.org/3.13/library/contextlib.html (accessed 2026-12-08). Used for: the generator runs to `yield`, the block runs, and an exception "is reraised inside the generator at the point where the yield occurred". Section: the transaction context manager.
9. Python Software Foundation. *The Python Standard Library*, "uuid: UUID objects according to RFC 4122", `uuid4`. https://docs.python.org/3.13/library/uuid.html (accessed 2026-12-08). Used for: "Generate a random UUID." Sections: the idempotency key; identities.
10. Brooker, M. "Exponential Backoff and Jitter". *AWS Architecture Blog*, 4 March 2015, with a May 2023 update. https://aws.amazon.com/blogs/architecture/exponential-backoff-and-jitter/ (accessed 2026-12-08). Used for: "The solution isn't to remove backoff. It's to add jitter"; the name "Full Jitter". Section: retries.
11. Stripe. *API reference*, "Idempotent requests". https://docs.stripe.com/api/idempotent_requests (accessed 2026-12-08). Used for: the client-generated key the server uses "to recognize subsequent retries of the same request", and the comparison of parameters with the original request. Section: Thinking like a researcher.

12. SQLite. *URI filenames*, https://www.sqlite.org/uri.html (accessed 2026-12-08). The modes distinguish “read-write” from “read-write and created if it does not exist”. Used for `mode=rw` in Preserve identities.
13. Python Software Foundation. *The Python Language Reference*, “Compound statements”, https://docs.python.org/3.13/reference/compound_stmts.html (accessed 2026-12-08). “may only be passed by keyword arguments”; describes decorators and the `with` protocol. Used for the transaction introduction, `Lab`, and the retry signature.
14. SQLite. *DROP TABLE*, https://www.sqlite.org/lang_droptable.html (accessed 2026-12-08). “The DROP TABLE statement removes a table”. *SQL Comment Syntax*, https://www.sqlite.org/lang_comment.html (accessed 2026-12-08): “Comments are treated as whitespace by the parser.” Used for the bound-ID example.
15. Python Software Foundation. *stat*, https://docs.python.org/3.13/library/stat.html (accessed 2026-12-08). “Owner has read permission”; “Owner has write permission”; “Owner has execute permission”. Used for the permission digits. The `io` source above defines `fileno`: “Return the underlying file descriptor (an integer) of the stream if it exists.” Used for atomic-write step 4.
16. Amazon Web Services. *Configure Lambda Event Function timeout*, https://docs.aws.amazon.com/lambda/latest/dg/configuration-timeout.html (accessed 2026-12-08). “Timeout is the maximum amount of time in seconds that a Lambda function can run.” Used for the first Lambda definition. The 25-second setting comes from the linked project configuration, not a claim about the service default.

17. Amazon Web Services. *Amazon SQS at-least-once delivery*, https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/standard-queues-at-least-once-delivery.html (accessed 2026-12-08). "you might get that message copy again". Used to distinguish delivery guarantees from sender policies.
18. urllib3. *Utilities: Timeout*, https://urllib3.readthedocs.io/en/stable/reference/urllib3.util.html#urllib3.util.Timeout (accessed 2026-12-08). "not the total amount of time for the request to return a complete response". Used for the complete-call deadline limitation.
19. Amazon Web Services. *Botocore Config Reference*, https://docs.aws.amazon.com/botocore/latest/reference/config.html (accessed 2026-12-08). "attempting to make a connection"; "attempting to read from a connection". Used for the meaning of the client's two timeout settings.
20. Python Software Foundation. *Data model: traceback objects*, https://docs.python.org/3.13/reference/datamodel.html#traceback-objects (accessed 2026-12-08). `tb_frame` "Points to the execution frame of the current level." Used to distinguish exiting a function from losing process memory.
21. SQLite. *Transaction*, https://www.sqlite.org/lang_transaction.html (accessed 2026-12-08). "only one simultaneous write transaction"; "or return SQLITE_BUSY". Used for the limits of the raced-check argument. The whole-transaction rollback example was also run locally.

22. Python Software Foundation. *tempfile*, https://docs.python.org/3.13/library/tempfile.html#tempfile.TemporaryDirectory (accessed 2026-12-08): "provide automatic cleanup". *subprocess*, https://docs.python.org/3.13/library/subprocess.html#subprocess.run (accessed 2026-12-08): "Run the command described by args." Used for the fresh-folder snippet launcher.

**Secondary sources to expand with**

1. The repository's own [`bedrock_app.py`](../../../code/cloud/enterprise/app/bedrock_app.py): a complete retry loop with an error classification, full-jitter backoff, per-call timeouts, a tool-round limit and injectable `sleep` and `rng` for testing.
2. The repository's own [chapter 61](../../../tutorial/61_eval_and_test_infrastructure.md), sections 61.3, 61.8 and 61.10: what retries do to an evaluation's estimate, idempotent result storage, and retaining first attempts.
3. The repository's own [chapter 35](../../../tutorial/35_reasoning_agents_rag_moe.md), section 35.10: the ReAct loop with a step limit, the loop that tool calls with effects sit inside.
4. SQLite. "Atomic Commit In SQLite". https://www.sqlite.org/atomiccommit.html (already linked by the original lesson): how SQLite itself uses a journal and `fsync` to make a commit atomic, the same idea as the atomic-write pattern at a larger scale.

**Unverified**

1. That a renamed file survives a power loss only if the containing directory is also flushed with `fsync` (opening the directory and calling `os.fsync` on its descriptor). This is widely stated for POSIX file systems, and the snippets here do not need it because they never cut power. The Python 3.13 documentation for `os.replace` and `os.fsync` does not say it, and this layer did not check it against a primary source such as the POSIX standard or a file-system manual.
