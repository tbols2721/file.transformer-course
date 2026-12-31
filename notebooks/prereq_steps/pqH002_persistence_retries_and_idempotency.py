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
# # Harness H002 workbench: persistence, retries and idempotent effects
#
# Companion to [harness lesson 002](../../prereq/harness/lessons/002_persistence_retries_and_idempotency.md). The notebook follows the lesson's order: a crash that loses the run's memory, the double charge, the three delivery policies, the idempotency key, the torn file and the atomic write, persist and resume, SQLite transactions, a real crash matrix with `os._exit`, backoff with jitter, a total time budget, and many clients retrying at once. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`. Change one value, predict the new output, run again.
#
# **No real service is called.** Every "tool", "network" and "service" here is a few lines of Python that behave as told; a "crash" is an exception raised on purpose, except in Step 8, where a child process is really ended with `os._exit`. Nothing uses the network. Every file is written inside one temporary folder, which the last cell removes.

# %% [markdown]
# ## Step 0: imports, the lesson's figure script, and a helper
#
# The lesson's figures are drawn by `code/prereq_steps/figures/fH002.py`; this cell loads that file by its path. `show(draw, ...)` draws one of the lesson's figures, with your settings, into the temporary folder and displays it.
#
# **Say it aloud:** "TMP is a new temporary folder; every file this notebook writes goes inside it."
#
# **Predict first:** how many figure functions does the lesson's script provide? (The lesson shows six pictures.)

# %%
import importlib.util
import json
import math
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import uuid
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fH002.py"
spec = importlib.util.spec_from_file_location("fH002", script)
fH002 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fH002)

TMP = Path(tempfile.mkdtemp(prefix="pqH002_"))


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__ + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


names = [n for n in ("uncertainty_window", "double_charge", "delivery", "torn_write", "backoff", "jitter_herd")
         if hasattr(fH002, n)]
print(len(names), "figure functions:", ", ".join(names))

# %% [markdown]
# **What to notice.** Six functions, one per picture in the lesson. Each takes `plt` and a file path; `backoff` and `jitter_herd` also take settings you can change (Steps 9 and 11).

# %% [markdown]
# ## Step 1: a crash loses memory; committed effects can survive
#
# `world` stands for already committed external effects; `done` is the run's memory. Uncommitted database changes can roll back, and buffered writes may never reach a file. Committed effects survive within the storage system's failure assumptions. The run makes each effect, then records it. `crash_at` raises an exception right after that step's effect, before its record. Then a restart that knows nothing runs everything again.
#
# **Say it aloud:** "the process crashed after the effect and before the record."
#
# **Predict first:** with `crash_at = 2` and amounts 7, 5, 3, what is the counter after the crash, and after the restart? Then predict for `crash_at = 3`.

# %%
class Crash(Exception):
    """Stands for the process dying at a chosen step."""


requests = [("A", 7), ("B", 5), ("C", 3)]   # <- edit me
crash_at = 2                                 # <- edit me (1, 2 or 3)

world = {"counter": 0}


def run(requests, crash_at=None):
    done = []
    for step, (call_id, amount) in enumerate(requests, start=1):
        world["counter"] += amount
        if step == crash_at:
            raise Crash(f"died after the effect of step {step}")
        done.append(call_id)
    return done


try:
    run(requests, crash_at=crash_at)
except Crash as error:
    print("crash:", error, "| counter =", world["counter"])
run(requests)
intended = sum(a for _, a in requests)
print("after restarting from scratch: counter =", world["counter"], "| intended", intended,
      "| repeated effects add up to", world["counter"] - intended)

# %% [markdown]
# **What to notice.** Raising `Crash` exits the call but can leave its frame and local list alive through the exception traceback. The simulation ignores that retained state and starts a fresh call; a real process termination loses the process's memory. With `crash_at = 2`: 12, then 27. The extra 12 is exactly the counter at the crash: every effect before the crash happened twice. With `crash_at = 3` the extra is 15, all three amounts. The picture below is the lesson's map of where a crash can fall in one keyed call, and what a restart sees there.

# %%
show(fH002.uncertainty_window)

# %% [markdown]
# ## Step 2: the double charge
#
# Each attempt has a fate: `ok`, `request_lost` (the tool never sees it) or `reply_lost` (the tool runs, the reply vanishes). The coordinator either never retries or retries until a reply arrives. The cell prints reply/no-reply labels and the final counter for `worlds`; those labels omit the actual receipt contents.
#
# **Say it aloud:** "no reply does not mean the tool did nothing."
#
# **Predict first:** for "reply lost, then ok" with "retry until a reply", what is the counter? What did the coordinator see in that world, and in "request lost, then ok"?

# %%
worlds = {"request lost, then ok": ["request_lost", "ok"],      # <- edit me (add worlds)
          "reply lost, then ok": ["reply_lost", "ok"],
          "reply lost twice, then ok": ["reply_lost", "reply_lost", "ok"]}


def coordinator(policy, fates, amount=7):
    counter, seen = 0, []
    for fate in fates:
        if fate != "request_lost":
            counter += amount                   # the tool ran
        seen.append("reply" if fate == "ok" else "no reply")
        if fate == "ok" or policy == "never retry":
            break
    return seen, counter


for name, fates in worlds.items():
    for policy in ("never retry", "retry until a reply"):
        seen, counter = coordinator(policy, fates)
        print(f"{name:<26} | {policy:<20} | saw {seen} | counter {counter} (intended 7)")

# %% [markdown]
# **What to notice.** Before the retry decision, the first two worlds both give no reply, so the coordinator has identical evidence. After a successful retry, the actual receipts differ: balance 7 versus 14. The printed labels hide that later difference. The uncertainty argument concerns the evidence before choosing to retry. The picture shows the double charge and its repair side by side.

# %%
show(fH002.double_charge)

# %% [markdown]
# ## Step 3: at most once, at least once, and at least once to a keyed receiver
#
# `deliver` counts effects and sends for each policy. Delivery guarantees describe how often a logical request reaches the receiver, not whether the sender retries. Here the network only loses requests or replies, never duplicates deliveries; every arriving attempt executes once, and each reply confirms success. The policy labels abbreviate send-once and retry-until-success under those assumptions. The keyed set models durable, atomic deduplication without crashes.
#
# **Say it aloud:** "with eventual successful execution, repeated delivery to a receiver that atomically deduplicates the same key and arguments gives one committed effect."
#
# **Predict first:** fill in the 4 by 3 table of effects on paper before running.

# %%
def deliver(policy, fates):
    effects, ledger, sends = 0, set(), 0
    for fate in fates:
        sends += 1
        if fate != "request_lost":
            if policy != "at-least-once + key" or "k1" not in ledger:
                ledger.add("k1")
                effects += 1
        if policy == "at-most-once" or fate == "ok":
            break
    return effects, sends


all_worlds = {"ok": ["ok"], **worlds}
policies = ["at-most-once", "at-least-once", "at-least-once + key"]
print(f"{'world':<27}" + "".join(f"{p:>22}" for p in policies))
for name, fates in all_worlds.items():
    print(f"{name:<27}" + "".join(f"{'effects %d, sends %d' % deliver(p, fates):>22}" for p in policies))

# %% [markdown]
# **What to notice.** Only the last column says "effects 1" in every row. At-most-once loses the effect when the request is lost; at-least-once repeats it once per lost reply.

# %%
show(fH002.delivery)

# %% [markdown]
# ## Step 4: the idempotency key, and how often a missing key hurts
#
# `KeyedTool.apply(key, amount)` returns the original receipt for a known key, refuses a changed amount, and otherwise makes the effect and records the key together. The cell then simulates many operations through a network that loses requests with probability `a` and replies with probability `b`, and counts how often a tool with no key ends with a duplicate.
#
# **Say it aloud:** "the ledger binds key k to amount a and receipt r."
#
# **Predict first:** with a = 0.2 and b = 0.1, what fraction of operations does the keyed tool get wrong? The unkeyed tool? (The lesson's Problem 7 derives the second.)

# %%
class KeyedTool:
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


a, b = 0.2, 0.1              # <- edit me: request-loss and reply-loss probabilities
operations = 20000           # <- edit me
rng = random.Random(11)      # <- edit me (the seed)

keyed, plain_wrong = KeyedTool(), 0
for op in range(operations):
    plain_effects = 0
    while True:
        if rng.random() < a:
            continue                          # request lost
        keyed.apply(f"op{op}", 1)
        plain_effects += 1
        if rng.random() < b:
            continue                          # reply lost: retry
        break
    plain_wrong += plain_effects != 1
print("keyed tool: counter", keyed.counter, "for", operations, "operations ->",
      "wrong" if keyed.counter != operations else "one effect each")
print(f"unkeyed tool: fraction duplicated {plain_wrong / operations:.4f} | predicted b = {b}")

# %% [markdown]
# **What to notice.** The keyed counter equals the number of operations exactly. The unkeyed duplicate fraction is close to `b` and does not depend on `a`: set `a = 0.6` and run again. The plot below makes that visible: it is a plot you can change.

# %%
reply_loss = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]   # <- edit me
request_loss = 0.3                                  # <- edit me
runs = 4000                                         # <- edit me
plot_rng = random.Random(3)
simulated = []
for bb in reply_loss:
    dup = 0
    for _ in range(runs):
        effects = 0
        while True:
            if plot_rng.random() < request_loss:
                continue
            effects += 1
            if plot_rng.random() < bb:
                continue
            break
        dup += effects > 1
    simulated.append(dup / runs)
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(reply_loss, reply_loss, color="#0072B2", linestyle="--", label="predicted: fraction = b")
ax.plot(reply_loss, simulated, color="#E69F00", linestyle="none", marker="o", markersize=8,
        label=f"simulated, request loss {request_loss}")
ax.set_xlabel("reply-loss probability b")
ax.set_ylabel("fraction of operations with a duplicate effect")
ax.set_title("At-least-once without a key: duplicates track reply loss")
ax.legend()
plt.show()

# %% [markdown]
# **What to notice.** The circles sit on the dashed line whatever the request-loss value. Making requests more reliable does not reduce duplicates; only a receiver that recognises the key does.

# %% [markdown]
# ## Step 5: a plain write can tear the file
#
# `save_plain` opens the file with `"w"` (which empties it) and, if told to, writes only half the text and raises.
#
# **Say it aloud:** "open for writing, truncating the file first."
#
# **Predict first:** after the crash, does the file hold step 3's state, step 4's state, or neither?

# %%
state_path = TMP / "state.json"


def save_plain(path, state, crash_halfway=False):
    text = json.dumps(state, sort_keys=True)
    with open(path, "w", encoding="utf-8") as stream:
        if crash_halfway:
            stream.write(text[: len(text) // 2])
            raise Crash("died halfway through the write")
        stream.write(text)


save_plain(state_path, {"step": 3, "counter": 15})
try:
    save_plain(state_path, {"step": 4, "counter": 19}, crash_halfway=True)
except Crash as error:
    print("crash:", error)
text = state_path.read_text(encoding="utf-8")
print("file holds:", repr(text))
try:
    json.loads(text)
except json.JSONDecodeError as error:
    print("loading:", type(error).__name__, "-", error)

# %% [markdown]
# **What to notice.** Neither: half of step 4's text, which `json.loads` refuses. Step 3's state was destroyed the moment the file was opened with `"w"`.

# %% [markdown]
# ## Step 6: the atomic write, crashed at each point
#
# `stream.fileno()` returns the integer file descriptor, the process-local number for the open file. `os.fsync` expects that number rather than the Python stream object.
#
# `save_atomic` writes a temporary file, flushes, fsyncs, then calls `os.replace`. `crash_at` raises at one of three points. This fixed temporary path requires one writer at a time and no outside modification of that file. Concurrent saves need separate temporary files and coordination of state updates. Closing before replacement is this example's choice; on POSIX, completing and flushing all writes before replacement is the essential ordering, with fsync for durability.
#
# **Say it aloud:** "write to a temporary file, flush, fsync, then replace."
#
# **Predict first:** for each crash point, which state does `state.json` hold, and is a `.tmp` file left over?

# %%
def save_atomic(path, state, crash_at=None):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    text = json.dumps(state, sort_keys=True)
    with open(temporary, "w", encoding="utf-8") as stream:
        stream.write(text[: len(text) // 2])
        if crash_at == "while writing":
            raise Crash(crash_at)
        stream.write(text[len(text) // 2:])
        stream.flush()
        os.fsync(stream.fileno())
    if crash_at == "after fsync":
        raise Crash(crash_at)
    os.replace(temporary, path)
    if crash_at == "after replace":
        raise Crash(crash_at)


old, new = {"step": 3, "counter": 15}, {"step": 4, "counter": 19}
for point in ["while writing", "after fsync", "after replace", None]:   # <- edit me (order, or drop some)
    for leftover in (state_path, TMP / "state.json.tmp"):
        leftover.unlink(missing_ok=True)
    save_atomic(state_path, old)
    try:
        save_atomic(state_path, new, crash_at=point)
    except Crash:
        pass
    loaded = json.loads(state_path.read_text(encoding="utf-8"))
    which = "old" if loaded == old else "new" if loaded == new else "torn"
    print(f"crash {str(point):<14} -> {which} state | .tmp left over: {(TMP / 'state.json.tmp').exists()}")

# %% [markdown]
# **What to notice.** With one writer, "torn" never appears: before the replace the old state is intact, after it the new one is. A left-over `.tmp` file is harmless under that assumption; the next save empties it. This exception test does not establish power-loss survival.

# %%
show(fH002.torn_write)

# %% [markdown]
# ## Step 7: persist after every step, then resume
#
# `run_saved` loads the saved state (or starts fresh), and after each step's effect records the receipt and saves atomically. `next` is a zero-based request index: 0 means A, 1 means B, 2 means C, and 3 means all are recorded. `crash_after` raises after one request's effect, before its save. Each new experiment removes its old saved file because it also resets the simulated world; the second call within that experiment preserves the file to test resuming.
#
# **Say it aloud:** "a crash loses at most the step in progress; the key makes that step safe to repeat."
#
# **Predict first:** with the crash after B, what are the final receipts and counter for each tool?

# %%
REQUESTS = [("A", 7), ("B", 5), ("C", 3)]   # <- edit me
crash_after = "B"                            # <- edit me ("A", "B", "C" or None)


def load(path):
    if not path.exists():
        return {"next": 0, "receipts": []}
    return json.loads(path.read_text(encoding="utf-8"))


def run_saved(path, tool, crash_after=None):
    state = load(path)
    while state["next"] < len(REQUESTS):
        call_id, amount = REQUESTS[state["next"]]
        receipt = tool(call_id, amount)
        if call_id == crash_after:
            raise Crash(f"died after the effect of {call_id}")
        state["receipts"].append(receipt)
        state["next"] += 1
        save_atomic(path, state)
    return state


for kind in ("plain", "keyed"):
    counter = {"value": 0}
    seen = {}

    def tool(call_id, amount, kind=kind):
        if kind == "keyed" and call_id in seen:
            return seen[call_id]
        counter["value"] += amount
        seen[call_id] = counter["value"]
        return counter["value"]

    path = TMP / f"run_{kind}.json"
    path.unlink(missing_ok=True)  # reset saved progress with this new simulated world
    try:
        run_saved(path, tool, crash_after=crash_after)
    except Crash as error:
        print(f"{kind}: {error}")
    final = run_saved(path, tool)
    print(f"{kind}: receipts {final['receipts']} | counter {counter['value']} | intended {sum(a for _, a in REQUESTS)}")

# %% [markdown]
# **What to notice.** Plain: `[7, 17, 20]`, counter 20, B twice. Keyed: `[7, 12, 15]`, counter 15. Saving after every step is not enough on its own; the step that was running at the crash is repeated.

# %% [markdown]
# ## Step 8: SQLite transactions, then a real crash matrix
#
# The `@contextmanager` decorator wraps the function below it for use with `with`. That function is a generator: it contains `yield`, where execution can pause. The wrapper runs setup to `yield`, runs the caller's block, then resumes cleanup. An exception in the block is raised at that paused `yield`, so the handler can roll back.
#
# First, one committed and one rolled-back transaction with explicit `BEGIN IMMEDIATE`, `COMMIT` and `ROLLBACK` (the lab's style, `autocommit=True`). Then a cut-down copy of the lab is written into the temporary folder and run in a child process that is ended with `os._exit(73)` at a named stage; the notebook reopens the databases and resumes.
#
# This cut-down copy omits argument validation, stored-amount comparisons in both stores, and identity checks. It assumes repeated IDs keep their original amounts: after completing `execute("request_1", 7)`, it returns 7 for a changed amount of 9 instead of rejecting it. The full lab supplies the argument-binding contract.
#
# **Say it aloud:** "under the storage assumptions, a committed transaction survives reopening; an uncommitted one rolls back."
#
# **Predict first:** for each stage, what are the counter and the number of effect rows right after the kill, and after resuming?

# %%
demo_path = TMP / "journal_demo.sqlite3"
demo_path.unlink(missing_ok=True)  # this cell starts a fresh experiment on every run
db = sqlite3.connect(demo_path, autocommit=True)
db.execute("CREATE TABLE calls (id TEXT PRIMARY KEY, amount INTEGER NOT NULL, balance_after INTEGER) STRICT")
db.execute("BEGIN IMMEDIATE")
db.execute("INSERT INTO calls VALUES (?, ?, NULL)", ("A", 7))
db.execute("COMMIT")
db.execute("BEGIN IMMEDIATE")
db.execute("INSERT INTO calls VALUES (?, ?, NULL)", ("B", 5))
db.execute("ROLLBACK")
print("rows:", db.execute("SELECT * FROM calls").fetchall(),
      "| IS NULL:", db.execute("SELECT id FROM calls WHERE balance_after IS NULL").fetchall(),
      "| = NULL:", db.execute("SELECT id FROM calls WHERE balance_after = NULL").fetchall())
db.close()

LAB = '''
import os, sqlite3, sys
from contextlib import contextmanager
FOLDER = "."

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
    return sqlite3.connect(os.path.join(FOLDER, name), autocommit=True)

def setup():
    j, l = connect("journal.sqlite3"), connect("ledger.sqlite3")
    j.execute("CREATE TABLE calls (id TEXT PRIMARY KEY, amount INTEGER, balance_after INTEGER)")
    l.execute("CREATE TABLE counter (value INTEGER)")
    l.execute("INSERT INTO counter VALUES (0)")
    l.execute("CREATE TABLE effects (key TEXT PRIMARY KEY, amount INTEGER, balance_after INTEGER)")

def execute(call_id, amount, crash_at=None):
    def hook(stage):
        if stage == crash_at:
            os._exit(73)
    j, l = connect("journal.sqlite3"), connect("ledger.sqlite3")
    with transaction(j):
        row = j.execute("SELECT balance_after FROM calls WHERE id=?", (call_id,)).fetchone()
        if row is None:
            j.execute("INSERT INTO calls VALUES (?, ?, NULL)", (call_id, amount))
        elif row[0] is not None:
            return row[0]
    hook("after_intent")
    key = "ns/" + call_id
    with transaction(l):
        old = l.execute("SELECT balance_after FROM effects WHERE key=?", (key,)).fetchone()
        if old is not None:
            total = old[0]
        else:
            total = l.execute("SELECT value FROM counter").fetchone()[0] + amount
            l.execute("UPDATE counter SET value=?", (total,))
            hook("ledger_after_update")
            l.execute("INSERT INTO effects VALUES (?, ?, ?)", (key, amount, total))
    hook("after_effect")
    with transaction(j):
        j.execute("UPDATE calls SET balance_after=? WHERE id=?", (total, call_id))
    hook("after_result")
    return total

def resume():
    j = connect("journal.sqlite3")
    pending = j.execute("SELECT id, amount FROM calls WHERE balance_after IS NULL ORDER BY rowid").fetchall()
    return [execute(call_id, amount) for call_id, amount in pending]

if __name__ == "__main__":
    FOLDER = sys.argv[2]
    setup()
    print(execute("request_1", 7, crash_at=sys.argv[1]))
'''
lab_file = TMP / "lab_copy.py"
lab_file.write_text(LAB)
lab_spec = importlib.util.spec_from_file_location("lab_copy", lab_file)
lab = importlib.util.module_from_spec(lab_spec)
lab_spec.loader.exec_module(lab)


def look(folder):
    j = sqlite3.connect(folder / "journal.sqlite3")
    l = sqlite3.connect(folder / "ledger.sqlite3")
    out = (j.execute("SELECT balance_after FROM calls").fetchall(),
           l.execute("SELECT value FROM counter").fetchone()[0],
           l.execute("SELECT COUNT(*) FROM effects").fetchone()[0])
    j.close()
    l.close()
    return out


stages = ["after_intent", "ledger_after_update", "after_effect", "after_result"]   # <- edit me
for stage in stages:
    folder = Path(tempfile.mkdtemp(prefix=stage + "_", dir=TMP))
    done = subprocess.run([sys.executable, str(lab_file), stage, str(folder)], capture_output=True, text=True)
    receipts, counter, effects = look(folder)
    lab.FOLDER = str(folder)
    first, second = lab.resume(), lab.resume()
    receipts2, counter2, effects2 = look(folder)
    print(f"{stage:<20} exit {done.returncode} | after kill: receipt {receipts}, counter {counter}, effects {effects}"
          f" | resume {first}, again {second} | final: counter {counter2}, effects {effects2}")

# %% [markdown]
# **What to notice.** Exit status 73 in every row: the child really died at that stage. After `ledger_after_update` the counter is 0 again (the open transaction did not survive). After `after_effect` the counter is 7 with a pending journal entry, and resume returns 7 without a second effect: the key at work. Every row ends at counter 7 with 1 effect, and the second resume does nothing.

# %% [markdown]
# ## Step 9: exponential backoff with full jitter
#
# `cap = min(max_delay, base * 2**attempt)` and `wait = rng.uniform(0, cap)`. A second generator with the same seed gives the fraction `u` behind each wait, so that `u * cap` can be compared with the wait.
#
# **Say it aloud:** "the smaller of max-delay and base times two to the attempt; then a random point below it."
#
# **Predict first:** with base 0.5 and max_delay 8, what are the five caps? What is the largest possible total?

# %%
base, max_delay, seed, attempts = 0.5, 8.0, 2026, 5   # <- edit me
draws, check = random.Random(seed), random.Random(seed)
total = 0.0
for attempt in range(attempts):
    cap = min(max_delay, base * 2 ** attempt)
    wait, u = draws.uniform(0, cap), check.random()
    total += wait
    print(f"attempt {attempt}: cap {cap:<5g} u {u:.6f}  wait {wait:.4f}  u*cap {u * cap:.4f}")
print(f"total {total:.4f} s | largest possible {sum(min(max_delay, base * 2 ** k) for k in range(attempts)):g} s")

# %% [markdown]
# **What to notice.** Caps 0.5, 1, 2, 4, 8; largest total 15.5 s; the actual total about 5.85 s. The wait and `u * cap` agree in every row, because `uniform(0, cap)` is computed as `0 + (cap - 0) * random()`. Set `max_delay = 3` and watch the caps stop doubling.

# %%
show(fH002.backoff, base=base, max_delay=max_delay, seed=seed, attempts=attempts, budget=5.0)   # <- edit me (budget)

# %% [markdown]
# ## Step 10: a total time budget, with a fake clock
#
# These toy failures make no external effect, so retrying is safe. A real timeout or server error may follow a committed effect: retry only an idempotent operation or a stable key the receiver deduplicates, or reconcile the effect first.
#
# The retry loop takes a clock object. `FakeClock.sleep` moves its time forward instantly, so the run is the same every time and takes no real time. Before each wait the loop checks whether the elapsed time plus the wait would pass the budget.
#
# **Say it aloud:** "only the difference between two monotonic readings means anything."
#
# **Predict first:** with a 5 s budget and an operation that always fails, after how many attempts does the loop give up, and why?

# %%
class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def call_with_retries(operation, clock, rng, max_attempts=6, base=0.5, max_delay=8.0, budget=5.0):
    start = clock.monotonic()
    for attempt in range(max_attempts):
        try:
            return operation(), attempt + 1, round(clock.monotonic() - start, 4)
        except TimeoutError:
            if attempt == max_attempts - 1:
                return "gave up: attempts used up", attempt + 1, round(clock.monotonic() - start, 4)
            wait = rng.uniform(0, min(max_delay, base * 2 ** attempt))
            if clock.monotonic() - start + wait > budget:
                return "gave up: time budget", attempt + 1, round(clock.monotonic() - start, 4)
            clock.sleep(wait)


def always_fails():
    raise TimeoutError("busy")


for budget in (5.0, 10.0):   # <- edit me
    print(f"budget {budget}:", call_with_retries(always_fails, FakeClock(), random.Random(2026), budget=budget))

# %% [markdown]
# **What to notice.** With 5 s it stops after 4 attempts at 1.5857 s, because the next wait (3.44 s) would end at 5.03 s. With 10 s the budget never binds and the attempts run out after 6, at 5.8468 s. This loop bounds scheduled waits for instantaneous toy operations. It cannot interrupt a slow or stuck call. A real time budget needs a mechanism that can stop a running call at its deadline and checks before calls and waits. Connection/read timeout settings alone do not bound complete-call elapsed time; an attempt limit separately bounds tries.

# %% [markdown]
# ## Step 11: many clients retrying at once
#
# A peak is random. One seed with a peak above 40 would not establish correlated waits. Repeat over many seeds and compare the spread before diagnosing a bug.
#
# All clients fail at time 0 and the service stays busy. Without jitter each waits exactly the cap; with full jitter, a random point below it. The figure counts retries in fixed bins `[j * window, (j + 1) * window)`, starting at zero. It does not maximize over sliding windows.
#
# **Say it aloud:** "jitter spreads the retries; it does not remove them."
#
# **Predict first:** without jitter, how many retries land in the busiest fixed 0.1 s bin? With jitter, roughly how many? (The lesson's investigation predicts about 30.)

# %%
clients, window = 100, 0.1   # <- edit me
show(fH002.jitter_herd, clients=clients, window=window)

# %% [markdown]
# **What to notice.** Four spikes the height of the number of clients without jitter, against a spread histogram whose busiest fixed bin is near the start. Double `clients` and both grow, but the spikes double while the jittered peak stays a fraction of them.

# %% [markdown]
# ## Try it 1
#
# A keyed counter receives `apply(A, 4)`, `apply(B, 6)`, `apply(A, 4)`, `apply(C, 6)`, `apply(B, 6)`. Predict the receipts and the final counter, then run.

# %%
t1 = KeyedTool()
print([t1.apply(k, v) for k, v in [("A", 4), ("B", 6), ("A", 4), ("C", 6), ("B", 6)]], "| counter", t1.counter)

# %% [markdown]
# **Worked answer.** Receipts 4, 10, 4, 16, 10; counter 16 = 4 + 6 + 6. The repeats of A and B return their original receipts; C is a different key, so it is a new operation even though its amount equals B's.

# %% [markdown]
# ## Try it 2
#
# A UUID is a 128-bit identifier intended to distinguish objects. `uuid.uuid4()` generates one randomly; `.hex` writes it as 32 hexadecimal (base-16) characters. This makes collisions unlikely, not impossible. Preserve the same identifier for every attempt at one operation.
#
# This retry loop makes a fresh key on every attempt. With fates reply lost, reply lost, ok, what is the counter? Fix it so the counter is 7.

# %%
t2 = KeyedTool()
for fate in ["reply_lost", "reply_lost", "ok"]:
    key = uuid.uuid4().hex                 # the bug: move this line above the loop
    t2.apply(key, 7)
    if fate == "ok":
        break
print("counter with a fresh key per attempt:", t2.counter)

t2_fixed = KeyedTool()
key = uuid.uuid4().hex                     # chosen once, before the first attempt
for fate in ["reply_lost", "reply_lost", "ok"]:
    t2_fixed.apply(key, 7)
    if fate == "ok":
        break
print("counter with one key:", t2_fixed.counter)

# %% [markdown]
# **Worked answer.** 21 with the bug (three keys, three operations), 7 with one key chosen before the loop. In a real program the key must also be stored where a restarted process can find it, as the lab's journal does.

# %% [markdown]
# ## Try it 3
#
# By hand: base 1 s, max_delay 10 s, fractions u = 0.25, 0.5, 0.75, 0.1, 0.9. Compute the waits and total, then check.

# %%
us = [0.25, 0.5, 0.75, 0.1, 0.9]
waits = [u * min(10, 1 * 2 ** k) for k, u in enumerate(us)]
print([round(w, 6) for w in waits], "total", round(sum(waits), 6))

# %% [markdown]
# **Worked answer.** Caps 1, 2, 4, 8, 10; waits 0.25, 1, 3, 0.8, 9; total 14.05 s.

# %% [markdown]
# ## Try it 4
#
# Without a rule about the slash, which two (namespace, call ID) pairs below give the same key? Predict, then run.

# %%
pairs = [("lab1", "x/y"), ("lab1/x", "y"), ("lab1", "x_y")]
keys = [ns + "/" + cid for ns, cid in pairs]
print(keys, "| distinct:", len(set(keys)))

# %% [markdown]
# **Worked answer.** The first two both give `lab1/x/y`: 2 distinct keys for 3 requests when both components are unrestricted. A slash-free namespace alone makes the first slash an unambiguous separator, even if the call ID has slashes: namespace `lab1/x` would be invalid. The lab uses 32 hex digits for the namespace and additionally forbids slashes in call IDs.

# %% [markdown]
# ## Try it 5
#
# A geometric count is the number of independent trials up to and including the first success, with fixed success probability p > 0. Its mean T obeys T = 1 + (1 − p)T: one trial always happens, then failure restarts the process. Thus pT = 1 and T = 1/p. Identify the trial and success event for each mean below.
#
# At-least-once without a key: with request loss a = 0.5 and reply loss b = 0.25, predict the mean number of effects per operation and the mean number of attempts, then simulate.

# %%
a5, b5, n5 = 0.5, 0.25, 50000
r5 = random.Random(5)
eff = att = 0
for _ in range(n5):
    while True:
        att += 1
        if r5.random() < a5:
            continue
        eff += 1
        if r5.random() < b5:
            continue
        break
print(f"mean effects {eff / n5:.4f} (predicted {1 / (1 - b5):.4f}) | mean attempts {att / n5:.4f} "
      f"(predicted {1 / ((1 - a5) * (1 - b5)):.4f})")

# %% [markdown]
# **Worked answer.** Effects 1 / (1 − b) = 1 / 0.75 = 4/3 ≈ 1.3333 (the request-loss probability does not enter); attempts 1 / ((1 − a)(1 − b)) = 1 / 0.375 = 8/3 ≈ 2.6667. Both decimals are rounded to four places. The simulation agrees within about 0.01.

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
# **What to notice.** `True`: nothing this notebook wrote is left on disk. Go back to the [lesson](../../prereq/harness/lessons/002_persistence_retries_and_idempotency.md) and work its "More practice, fully worked" section on paper.
