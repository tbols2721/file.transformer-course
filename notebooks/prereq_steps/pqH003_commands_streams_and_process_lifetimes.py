# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Harness H003 workbench: commands, byte streams and process lifetimes
#
# Companion to [harness lesson 003](../../prereq/harness/lessons/003_commands_streams_and_process_lifetimes.md). The notebook follows the lesson's order. Read the lesson's section first, then work the matching step here.
#
# **How to use each step.** Before each code cell, a text cell says what the cell does, gives a **Say it aloud** line and a **Predict first** prompt. Write your prediction on paper, then run the cell. After the cell, **What to notice** says what the output means.
#
# **What you can change.** Every value marked `# <- edit me`: the file name sent through the toy shell, the child's exit status, the pipe capacity and output size of the deadlock simulation, the quota and fragment sizes of the capture trace, the timeouts, and the grace interval of the signal picture. Change one value, predict the new output, run again.
#
# **Safety rules this notebook keeps.** It starts no program except `sys.executable` (the Python running this kernel) with a short inline program. Every child is started in a new process group, and every cell that starts one ends by checking that its group is empty. All files go into one temporary folder, removed at the end. **Run time:** about 15 seconds.

# %% [markdown]
# ## Step 0: imports, the lesson's figure script, and two helpers
#
# The cell loads the tools and the lesson's figure script `code/prereq_steps/figures/fH003.py` by its path. It defines `show(draw, **settings)`, which draws one of the lesson's figures with your settings, and `group_empty(pgid)`, which waits up to 5 s until no process is left in a process group.
#
# **Say it aloud:** "group empty of pgid: send signal zero to the group until the kernel says no such group."
#
# **Predict first:** how many figure functions does the script offer?

# %%
import base64
import fcntl
import importlib.util
import os
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import matplotlib.pyplot as plt
from IPython.display import Image, display
# %matplotlib inline

script = Path("..") / ".." / "code" / "prereq_steps" / "figures" / "fH003.py"
spec = importlib.util.spec_from_file_location("fH003", script)
fH003 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fH003)

TMP = Path(tempfile.mkdtemp(prefix="pqH003_"))
START = Path.cwd()
PY = sys.executable


def show(draw, **settings):
    """Draw one of the lesson's figures with your settings and display it."""
    target = TMP / (draw.__name__ + ".png")
    draw(plt, target, **settings)
    display(Image(filename=str(target)))


def group_empty(pgid, limit=5.0):
    """True once no process (zombies included) is left in group pgid; False if some remain after `limit` s."""
    end = time.monotonic() + limit
    while time.monotonic() < end:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.01)
    return False


def start(code, *args, **kwargs):
    """Start inline Python as the leader of a new process group."""
    return subprocess.Popen([PY, "-c", code, *args], start_new_session=True, **kwargs)


print([name for name in ("argv_vs_shell", "pipe_deadlock", "capture_bound", "process_lifetime",
                         "process_group", "signal_timeline") if hasattr(fH003, name)])

# %% [markdown]
# **What to notice.** Six figure functions, one per picture in the lesson. `TMP` is a new empty folder; nothing has been started yet.

# %% [markdown]
# ## Step 1: a command string is cut again; an argument list is not
#
# The cell cuts a command string the way a POSIX shell does (with `shlex`), runs a toy shell that understands `show` and `touch` (it starts no program), and then sends the same name to a real child as one element of argv.
#
# **Say it aloud:** "the string show-space-name is cut at spaces and at the semicolon; the list keeps the name as one element."
#
# **Predict first:** with the name below, how many commands does the toy shell run, and does a file named `INJECTED` appear?

# %%
name = "report 1; touch INJECTED"          # <- edit me: try "plain.txt" or "a b c"
os.chdir(TMP)
Path(name).write_text("hello\n")
lexer = shlex.shlex("show " + name, posix=True, punctuation_chars=True)
lexer.whitespace_split = True
tokens = list(lexer)
print("tokens:", tokens)

commands, current = [], []
for token in tokens + [";"]:
    if token == ";":
        if current:
            commands.append(current)
        current = []
    else:
        current.append(token)
for command in commands:
    print("toy shell runs:", command)
    if command[0] == "touch":
        Path(command[1]).touch()
print("INJECTED exists after the string form:", Path("INJECTED").exists())
Path("INJECTED").unlink(missing_ok=True)

p = start("import sys; print(sys.argv[1:])", name, stdout=subprocess.PIPE, text=True)
print("argv the child received:", p.communicate()[0].strip())
print("INJECTED exists after the list form:", Path("INJECTED").exists())
print("group empty:", group_empty(p.pid))

# %% [markdown]
# **What to notice.** The launch list has the name at index 3. Python consumes `-c` and its code, sets `sys.argv[0]` to `"-c"`, and puts the name at `sys.argv[1]`; the printed slice selects it. Two commands: the `;` in the name ended the first command, and `touch INJECTED` ran as a second one. The list form delivered the whole name as one element and created nothing. With the name `plain.txt` there is one command and no difference between the forms, which is why tests with ordinary names never find the problem.

# %% [markdown]
# Draw the lesson's picture with your name.
#
# **Say it aloud:** "draw argv versus shell for this name."
#
# **Predict first:** with `name = "a b c"`, how many word boxes appear in the top row?

# %%
show(fH003.argv_vs_shell, name=name)

# %% [markdown]
# **What to notice.** Striped boxes are the words of a second command. The bottom row always has four argv boxes, whatever the name contains.

# %% [markdown]
# ## Step 2: `subprocess.run`, one argument at a time, and the exit-status byte
#
# The cell runs one child with `capture_output`, `text` and `check`, then a child that exits with the status you choose.
#
# **Say it aloud:** "run, capture output true, text true, check true: collect both streams as strings and raise on a nonzero status."
#
# **Predict first:** for `status = 300`, what does the parent see? (Write the binary of 300 first.)

# %%
done = subprocess.run([PY, "-c", "print('hello')"], capture_output=True, text=True, check=True)
print("stdout:", repr(done.stdout), "| type:", type(done.stdout).__name__, "| returncode:", done.returncode)

status = 300                                # <- edit me: 0, 3, 255, 256, 259, 300
done = subprocess.run([PY, "-c", f"import sys; sys.exit({status})"])
print(f"sys.exit({status}) -> parent sees {done.returncode}; status & 0xFF = {status & 0xFF}; "
      f"binary {status:b} -> low 8 bits {status & 0xFF:08b}")
try:
    subprocess.run([PY, "-c", "import sys; sys.exit(3)"], check=True)
except subprocess.CalledProcessError as error:
    print(type(error).__name__, "with returncode", error.returncode)

# %% [markdown]
# **What to notice.** 300 is `100101100` in binary; the parent keeps the low 8 bits, `00101100`, which is 44. A child that exits with 256 looks successful to its parent. `check=True` turned status 3 into an exception.

# %% [markdown]
# ## Step 3: three streams, and the order of a merged pipe
#
# The child writes one line to stdout and one to stderr and exits with 3. First the streams are captured separately, then merged into one pipe.
#
# **Say it aloud:** "stderr equals STDOUT: send stream two into stream one's pipe."
#
# **Predict first:** in the merged output, which line comes first? Then set `unbuffered = True` and predict again.

# %%
unbuffered = False                          # <- edit me: True starts the child with python -u
child = "import sys; print('out line'); sys.stderr.write('err line\\n'); sys.exit(3)"
flags = ["-u"] if unbuffered else []
separate = subprocess.run([PY, *flags, "-c", child], capture_output=True, text=True)
print("returncode", separate.returncode, "| stdout", repr(separate.stdout), "| stderr", repr(separate.stderr))
merged = subprocess.run([PY, *flags, "-c", child], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print("merged:", repr(merged.stdout))

# %% [markdown]
# **What to notice.** Without `-u`, the stderr line comes first: stdout to a pipe is block-buffered and waits in the child until exit, while stderr is line-buffered. With `-u` both are unbuffered and the order follows the writes. A merged log's order is a property of buffering, not of time.

# %% [markdown]
# ## Step 4: a pipe holds 65536 bytes
#
# The cell fills a non-blocking pipe and counts what fits.
#
# **Say it aloud:** "os dot write returns the count the kernel accepted."
#
# **Predict first:** with `chunk_size = 1000`, how many bytes fit before `BlockingIOError`?

# %%
chunk_size = 4096                           # <- edit me: 1000, 4096, 10000
r, w = os.pipe()
os.set_blocking(w, False)
total = 0
while True:
    try:
        total += os.write(w, b"x" * chunk_size)
    except BlockingIOError:
        break
print("capacity", fcntl.fcntl(w, fcntl.F_GETPIPE_SZ), "| accepted", total)
os.close(r)
os.close(w)

# %% [markdown]
# **What to notice.** With 4096-byte chunks exactly 65536 fit. On the machine that wrote this notebook, 1000-byte chunks stopped at 64000 bytes and 10000-byte chunks at 64096 (the last write was partial: writes above PIPE_BUF = 4096 may be split). How many bytes fit depends on the sizes of the writes as well as on the capacity, so a program must never rely on "exactly 65536 bytes fit"; the capacity is only an upper bound.

# %% [markdown]
# Trace partial stdin progress with a small counter model. Offset counts bytes accepted; the next write offers `data[offset:]`. These chosen small partial counts are not Linux pipe measurements: nonblocking writes up to `PIPE_BUF` are all-or-nothing.
#
# **Say it aloud:** "advance by the accepted count; retry the same suffix after would-block."
#
# **Predict first:** after accepting three bytes, then making no progress, which suffix must be retried?

# %%
data = b"ABCDEFGH"                     # <- edit me: keep eight bytes for these counts
offset = 0                                # count of bytes already accepted
accepted_parts = []
print("event | offered | accepted | offset after | next suffix")
for event, accepted in enumerate((3, None, 2, 3), start=1):
    suffix = data[offset:]
    if accepted is None:                   # model a BlockingIOError: no progress
        print(event, "|", suffix, "| would block |", offset, "|", data[offset:])
        continue
    assert 0 < accepted <= len(suffix)
    accepted_parts.append(suffix[:accepted])
    offset += accepted                     # advance by the returned count only
    print(event, "|", suffix, "|", accepted, "|", offset, "|", data[offset:])
print("accepted bytes reconstruct input:", b"".join(accepted_parts) == data)
print("model accepted all input:", offset == len(data))

# %% [markdown]
# **What to notice.** The offsets are 3, 3, 5 and 8. The suffix after would-block stays `DEFGH`. The accepted prefixes reconstruct the input exactly. This checks the accounting rule; only a child acknowledgement could establish that it consumed the bytes.

# %% [markdown]
# ## Step 5: the deadlock, simulated, with a plot you can change
#
# A simulation with plain variables: the child writes `err_bytes` to stderr, then one byte to stdout; the parent follows a reading policy. The plot shows the bytes waiting in the stderr pipe after each step.
#
# **Say it aloud:** "the parent waits for stdout end of file; the child waits for stderr room: a cycle."
#
# **Predict first:** with `capacity = 4`, for which values of `err_bytes` does the policy `stdout-first` deadlock?

# %%
capacity = 4                                # <- edit me
err_bytes = 6                               # <- edit me


def simulate(policy, err_bytes, capacity):
    pipe = {"out": 0, "err": 0}
    todo = [[name, count] for name, count in (("err", err_bytes), ("out", 1)) if count > 0]
    exited, history = False, []
    for step in range(1, 200):
        child_blocked = False
        if todo:
            name = todo[0][0]
            if pipe[name] < capacity:
                pipe[name] += 1
                todo[0][1] -= 1
                if todo[0][1] == 0:
                    todo.pop(0)
            else:
                child_blocked = True
        elif not exited:
            exited = True
        stdout_done = exited and pipe["out"] == 0
        allowed = (["err"] if stdout_done else ["out"]) if policy == "stdout-first" else ["out", "err"]
        parent_blocked = True
        for name in allowed:
            if pipe[name] > 0:
                pipe[name] -= 1
                parent_blocked = False
                break
        history.append(pipe["err"])
        if child_blocked and parent_blocked:
            return "deadlock", history
        if exited and parent_blocked:
            return "finished", history
    return "too long", history


fig, ax = plt.subplots(figsize=(8, 4))
for policy, style, marker in (("stdout-first", "-", "o"), ("either", "--", "s")):
    outcome, history = simulate(policy, err_bytes, capacity)
    ax.plot(range(1, len(history) + 1), history, linestyle=style, marker=marker, label=f"{policy}: {outcome}")
    print(policy, "->", outcome, "after", len(history), "steps")
ax.axhline(capacity, color="grey", linestyle=":", label=f"capacity {capacity}")
ax.set_xlabel("step")
ax.set_ylabel("bytes waiting in the stderr pipe")
ax.set_title("A full pipe that nobody reads stops the writer")
ax.legend()
plt.show()
for e in range(0, 2 * capacity + 1):
    print("err_bytes", e, "->", simulate("stdout-first", e, capacity)[0])

# %% [markdown]
# **What to notice.** `stdout-first` deadlocks exactly when `err_bytes > capacity`: the solid line climbs to the capacity and stays there. `either` keeps the pipe near empty (dashed line). The last loop prints the boundary: every value up to the capacity finishes.

# %% [markdown]
# Now the real thing, ended by a timeout, then repaired with `communicate`. Then the lesson's picture.
#
# **Say it aloud:** "communicate reads both pipes while it waits."
#
# **Predict first:** how many stderr bytes are in the pipe when the stuck child is killed?

# %%
writer = "import sys; sys.stderr.write('e' * 200000); sys.stderr.flush(); print('done')"
p = start(writer, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
box = {}
reader = threading.Thread(target=lambda: box.update(out=p.stdout.read()))
reader.start()
reader.join(timeout=1.0)                    # <- edit me: the time we are willing to watch
print("stdout read still waiting after the timeout:", reader.is_alive())
p.kill()
reader.join()
print("stderr bytes that fitted in the pipe:", len(p.stderr.read()), "| returncode", p.wait())
p.stdout.close()
p.stderr.close()
print("group empty:", group_empty(p.pid))
q = start(writer, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
try:
    out, err = q.communicate(timeout=10)
except subprocess.TimeoutExpired:
    q.kill()
    q.communicate()                         # this fixture has one child and no descendants
    raise
print("communicate:", out, len(err), "stderr bytes | returncode", q.returncode, "| group empty:", group_empty(q.pid))
show(fH003.pipe_deadlock)

# %% [markdown]
# **What to notice.** 65536 bytes: the pipe's capacity. The killed child's status is −9. `communicate` returned all 200000 bytes and `b'done\n'`. If its timeout expires, the handler kills this single child and finishes communication to reap it before propagating the timeout.

# %% [markdown]
# The analogous stdin/stdout cycle has two full pipes. The parent sends all its input before reading output; the child sends all its output before reading input. Each round below tries one byte in each direction.
#
# **Say it aloud:** "the parent waits for stdin room; the child waits for stdout room."
#
# **Predict first:** with capacity four and six writes each, on which round do both block?

# %%
capacity = 4                              # <- edit me: a simulated capacity, not a kernel setting
writes_each = 6                           # <- edit me: keep above capacity to show the cycle
queued_in = queued_out = 0
for step in range(1, min(capacity, writes_each) + 2):
    if step > writes_each:
        print("both finished writing; reads can begin")
        break
    parent = "blocked" if queued_in == capacity else "writes"
    child = "blocked" if queued_out == capacity else "writes"
    queued_in += parent == "writes"
    queued_out += child == "writes"
    print(step, "parent", parent, "| child", child, "| queued", (queued_in, queued_out))
    if parent == child == "blocked":
        break

# %% [markdown]
# **What to notice.** Four writes fill both simulated pipes. The fifth blocks both writers, so neither reaches its later read. Draining stdout lets the child finish writing and start reading stdin; that releases the parent. A selector loop coordinates pending input writes with output reads.

# %% [markdown]
# ## Step 6: the capture bound, traced and drawn
#
# The cell applies the runner's rule to fragments you choose and draws the lesson's picture for them.
#
# **Say it aloud:** "request the room plus one; keep the minimum of k and the room."
#
# **Predict first:** with `B = 5` and fragments `(1, 1, 1, 1, 1, 1)`, at which read does truncation appear, and what are stored and observed?

# %%
B = 5                                       # <- edit me
fragments = (2, 2, 2)                       # <- edit me: (6,), (1, 1, 1, 1, 1, 1), (5, 0)
c, seen = 0, 0
for i, offered in enumerate(fragments, start=1):
    request = min(65536, B - c + 1)
    k = min(offered, request)
    kept = min(k, B - c)
    over = k > B - c
    print(f"read {i}: c={c} request={request} k={k} kept={kept} -> c={c + kept}, truncated={over}")
    c, seen = c + kept, seen + k
    assert 0 <= c <= B
    if over or k == 0:
        break
print("stored", c, "observed", seen)
show(fH003.capture_bound, B=B, pieces=fragments)

# %% [markdown]
# **What to notice.** The stored count never passes B; the observed count passes it by exactly one read's excess, and only then is truncation set. With `(5, 0)` the second read returns 0 bytes (end of file) and no truncation is reported.

# %% [markdown]
# ## Step 7: bytes, a cut character, and base64
#
# `U+00E9` names a Unicode code point in hexadecimal: E is fourteen, so `14 * 16 + 9 = 233`. `U+` is a prefix, not addition. In eleven binary places the number is `00011101001`. The UTF-8 two-byte pattern has five and six payload positions: put `00011` after `110` and `101001` after `10` to get `11000011 10101001`, or bytes 195 and 169.
#
# **Say it aloud:** "decode the first four bytes as UTF-8, strictly."
#
# **Predict first:** with `quota = 5`, does strict decoding succeed?

# %%
quota = 4                                   # <- edit me: 3, 4, 5
payload = format(ord("é"), "011b")
byte_bits = ["110" + payload[:5], "10" + payload[5:]]
derived = bytes(int(bits, 2) for bits in byte_bits)
print("payload:", payload, "| UTF-8 bits:", byte_bits, "| bytes:", list(derived))
print("matches UTF-8 encoder:", derived == "é".encode("utf-8"))
raw = subprocess.run([PY, "-c", "import sys; sys.stdout.buffer.write('café'.encode() + bytes([27, 0, 10]))"],
                     capture_output=True).stdout
prefix = raw[:quota]
print("bytes:", list(raw), "| prefix:", prefix)
try:
    print("strict:", repr(prefix.decode("utf-8")))
except UnicodeDecodeError as error:
    print("strict:", type(error).__name__, error.reason)
print("backslashreplace:", repr(prefix.decode("utf-8", errors="backslashreplace")))
print("base64:", base64.b64encode(raw).decode("ascii"), "| round trip:", base64.b64decode(base64.b64encode(raw)) == raw)

# %% [markdown]
# **What to notice.** Backslash replacement displays bad-byte values but is not reversible: literal backslashes can produce the same text. Keep raw bytes or base64. A quota of 4 cuts `é` (bytes 195, 169) after its first byte; strict decoding refuses it. A quota of 5 keeps both bytes and decodes. Base64 carries ESC and NUL as plain letters and returns the same bytes.

# %% [markdown]
# A final pair of bytes needs base64 padding. Sixteen input bits form two full six-bit groups and four leftover bits. Append two zero bits to finish the third group; `=` occupies the absent fourth encoded character. It does not encode another byte.
#
# **Say it aloud:** "sixteen payload bits, two zero pad bits, three alphabet indices, one equals sign."
#
# **Predict first:** the final two bytes of the lesson's seventeen-byte example are `t` and newline. Which three indices and letters do they produce?

# %%
tail = b"t\n"                             # <- edit me: keep exactly two bytes
assert len(tail) == 2
bits = "".join(format(byte, "08b") for byte in tail)
padded = bits + "00"
groups = [padded[i:i + 6] for i in range(0, 18, 6)]
values = [int(group, 2) for group in groups]
alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
manual = "".join(alphabet[value] for value in values) + "="
print("bits:", bits, "| groups:", groups, "| indices:", values)
print("manual:", manual, "| encoder:", base64.b64encode(tail).decode("ascii"))
assert base64.b64decode(manual) == tail

# %% [markdown]
# **What to notice.** The groups `011101`, `000000`, `101000` give 29, 0, 40: `dAo=`. The final two zeros complete a six-bit group; the decoder discards them and recovers the two input bytes.

# %% [markdown]
# ## Step 8: end of file before exit, and exit before end of file
#
# `P_PID` selects one child by PID. The integer flags are combined by bitwise OR (`|`): report exits, do not block, do not reap. Boolean `or` would not combine them.
#
# **Say it aloud:** "waitid with WNOWAIT: look at the exit without collecting it."
#
# **Predict first:** in history A, when the read returns, has the child exited?

# %%
def exited(p):
    return os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


sleep_after_close = 1.0                     # <- edit me: how long child A works after closing stdout
p = start(f"import os, time; os.write(1, b'bye\\n'); os.close(1); time.sleep({sleep_after_close})",
          stdout=subprocess.PIPE)
print("A: read", p.stdout.read(), "| exited at end of file:", exited(p), "| status", p.wait())
p.stdout.close()
print("A: group empty:", group_empty(p.pid))
p = start("import subprocess, sys; subprocess.Popen([sys.executable, '-c', "
          "'import time; time.sleep(1); print(\"grandchild done\")'])", stdout=subprocess.PIPE)
while not exited(p):
    time.sleep(0.01)
print("B: child exited; now reading (this waits for the grandchild) ...")
print("B: read", p.stdout.read(), "| status", p.wait())
p.stdout.close()
print("B: group empty:", group_empty(p.pid))

# %% [markdown]
# **What to notice.** In A, end of file came while the child still slept. In B, the child exited first, and the read waited about a second for the grandchild that held the pipe. Normal completion needs both events.

# %% [markdown]
# ## Step 9: the zombie state, produced and reaped
#
# The default SIGCHLD disposition (`SIG_DFL`) ignores the notification while retaining an exited child's wait status, assuming no other reaper or `SA_NOCLDWAIT` flag. Explicit `SIG_IGN` instead discards terminating children's statuses automatically, so this zombie observation requires the default policy. See [wait(2), Notes](https://man7.org/linux/man-pages/man2/wait.2.html), checked 2026-12-09.
#
# `/proc/<pid>/stat` starts with the PID, a parenthesized name, then the state. `rsplit(")", 1)[1]` takes the suffix after the name; `split()[0]` selects the state. Splitting on spaces first would misread a name containing spaces.
#
# **Say it aloud:** "Z: exited, not yet waited for."
#
# **Predict first:** what state letter does the child show after it exits but before `wait()`?

# %%
def state_letter(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return None


p = start("import sys, time; time.sleep(0.5); sys.exit(7)")
time.sleep(0.25)
print("alive:", state_letter(p.pid))
while not exited(p):
    time.sleep(0.01)
print("exited, not waited:", state_letter(p.pid))
print("wait() returns", p.wait(), "| after reaping:", state_letter(p.pid))
show(fH003.process_lifetime)

# %% [markdown]
# **What to notice.** S while sleeping, Z after the exit, `None` after `wait()`: the `/proc` entry is gone. Reuse also requires that no process group or session retains that number. This child has no descendants.

# %% [markdown]
# ## Step 10: a timeout kills one process; a group signal kills the group
#
# **Say it aloud:** "kill p g of pgid, SIGKILL: every member of the group."
#
# **Predict first:** after `p.kill()` alone, is the grandchild alive?

# %%
parent_code = ("import subprocess, sys, time; "
               "g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
               "print(g.pid, flush=True); time.sleep(30)")
p = start(parent_code, stdout=subprocess.PIPE, text=True)
grandchild = int(p.stdout.readline())
p.kill()
while not exited(p):
    time.sleep(0.01)                         # observe exit without reaping before the group signal
try:
    os.kill(grandchild, 0)
    print("after p.kill(): grandchild PID exists")
except ProcessLookupError:
    print("after p.kill(): grandchild gone")
os.killpg(p.pid, signal.SIGKILL)
p.wait()                                    # final group signal is complete; now reap
p.stdout.close()
print("after killpg: group empty:", group_empty(p.pid))
show(fH003.process_group)

# %% [markdown]
# **What to notice.** Under this fixture's assumption that the grandchild is still sleeping, it survived the direct kill and became an orphan. A signal-0 probe checks a number's existence, not its identity or running state. Cleanup uses the original group: WNOWAIT kept the leader unreaped until the final group signal, preserving that target even if a descendant ended early. The final probe observes that the group is empty.

# %% [markdown]
# ## Step 11: SIGTERM against SIGKILL
#
# **Say it aloud:** "SIGTERM asks; SIGKILL cannot be caught."
#
# **Predict first:** which of the three children leaves its scratch file behind?

# %%
grace = 1.0                                 # <- edit me: the grace interval before SIGKILL
child = """
import os, signal, sys, time
mode = sys.argv[1]
open('scratch_' + mode, 'w').close()
if mode == 'handles':
    def on_term(signum, frame):
        os.remove('scratch_handles')
        os.write(1, ('child: got signal ' + str(signum) + ' - removed my scratch file' + os.linesep).encode('utf-8'))
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_term)
elif mode == 'ignores':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print('ready', flush=True)
time.sleep(30)
"""
for mode in ("default", "handles", "ignores"):
    p = start(child, mode, stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline() == "ready\n"
    p.terminate()
    try:
        p.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    rest = p.stdout.read()
    p.stdout.close()
    print(f"{mode:8} returncode {p.returncode:3} | scratch file left: {Path('scratch_' + mode).exists()} "
          f"| group empty: {group_empty(p.pid)} | handler output: {rest!r}")
show(fH003.signal_timeline, grace=grace)

# %% [markdown]
# **What to notice.** `default` (−15) and `ignores` (−9, after the grace) leave their files: no cleanup code ran. `handles` removed the file, wrote its message with one `os.write`, and exited 0. `os.linesep` keeps the newline intact inside the parent's child-source string. The parent's receipt of `ready` proves handler installation, not return from the child's print. The next step explains why that handler bypasses Python's buffer. Send TERM first, then KILL after a grace.

# %% [markdown]
# ## Step 12: force a signal inside a buffered write
#
# The Python handler runs later in the main thread, at an interpreter check; that check can be inside an unfinished I/O call. "Not reentrant" means the same thread cannot enter this buffered stream again before its earlier operation has returned. The lesson's new Idea 2 traces who holds the stream at each moment. Here a raw byte collector sends SIGTERM inside its first write, so the handler always meets a busy buffer. No scheduling race decides the outcome. The intentional exception is caught and saved in memory; the diagnosis is printed only after the handler returns.
#
# **Say it aloud:** "the outer write holds the buffer; the signal handler tries to enter it again."
#
# **Predict first:** will the raw collector contain the handler's line, and which exception will be saved?
#
# Sources opened 2026-12-09: Python 3.13 [io, Reentrancy](https://docs.python.org/3.13/library/io.html#reentrancy) and [signal, Execution of Python signal handlers](https://docs.python.org/3.13/library/signal.html#execution-of-python-signal-handlers).

# %%
import io
import signal

class SignalOnWrite(io.RawIOBase):
    def __init__(self):
        super().__init__()
        self.data = bytearray()
        self.sent = False

    def writable(self):
        return True

    def write(self, data):
        self.data.extend(data)
        if not self.sent:
            self.sent = True
            signal.raise_signal(signal.SIGTERM)
        return len(data)

raw = SignalOnWrite()
stream = io.TextIOWrapper(io.BufferedWriter(raw), encoding='utf-8', newline='\n')
caught = []

def on_term(signum, frame):
    try:
        print('handler: signal received', file=stream, flush=True)
    except RuntimeError as error:
        caught.append(type(error).__name__ + ': ' + str(error))

previous = signal.signal(signal.SIGTERM, on_term)
try:
    print('main: ready', file=stream, flush=True)
finally:
    signal.signal(signal.SIGTERM, previous)
    stream.close()
print('caught:', caught[0])
print('raw received:', bytes(raw.data))
print('handler restored:', signal.getsignal(signal.SIGTERM) == previous)

# %% [markdown]
# **What to notice.** `RuntimeError` rejects the handler's nested print. The collector contains only the main line. The `finally` restores the previous SIGTERM disposition and closes the stream. This demonstration catches the error, so its own execution succeeds. An uncaught error in the old H003-16 handler could instead end the child with status 1 after scratch removal and before its message or intended exit. Empty captured stdout does not mean empty stderr: inspect the traceback too.
#
# Line by line: `__init__` initializes the base class, byte collector and one-signal gate. `writable` permits the wrapper to use the collector. `write` saves the bytes, closes the gate, raises the signal, then returns the accepted byte count. The wrappers encode text and add the buffer. `on_term` tries the nested print and records its exception without I/O. The main print triggers the test; the final prints run outside the handler and show the saved evidence.

# %% [markdown]
# ## Step 13: record first, write after the interrupted call returns
#
# Use the same collector and the same forced signal point. Change only what the handler does and where the reporting happens. A flag is a Boolean that records whether an event occurred. The lesson's following `remember` passage, H003-17, uses this same separation for process registration.
#
# **Say it aloud:** "pending becomes true in the handler; the main flow sees it after print returns."
#
# **Predict first:** which lines now reach the collector? Why does the second write not send another signal?

# %%
import io
import signal

class SignalOnWrite(io.RawIOBase):
    def __init__(self):
        super().__init__()
        self.data = bytearray()
        self.sent = False

    def writable(self):
        return True

    def write(self, data):
        self.data.extend(data)
        if not self.sent:
            self.sent = True
            signal.raise_signal(signal.SIGTERM)
        return len(data)

raw = SignalOnWrite()
stream = io.TextIOWrapper(io.BufferedWriter(raw), encoding='utf-8', newline='\n')
pending = False

def on_term(signum, frame):
    global pending
    pending = True

previous = signal.signal(signal.SIGTERM, on_term)
try:
    print('main: ready', file=stream, flush=True)
    if pending:
        print('main: signal received', file=stream, flush=True)
finally:
    signal.signal(signal.SIGTERM, previous)
    stream.close()
print('signal recorded:', pending)
print('raw received:', bytes(raw.data))
print('handler restored:', signal.getsignal(signal.SIGTERM) == previous)

# %% [markdown]
# **What to notice.** Both lines arrive. `global pending` makes the handler's assignment update the outer flag. No stream operation occurs in the handler. The first print returns before the main flow checks `pending` and prints again. `self.sent` prevents another signal on that second write. Restoration and closing are unchanged. The flag records at least one signal, not a count; main-flow handling requires a reachable flag check.
#
# Step 11 shows the other repair for a short message: one `os.write` through descriptor 1 bypasses Python's buffered stream. It does not guarantee that arbitrary writes cannot block or fail. A training handler that prints `saving checkpoint` can fail before reaching the save. `logging` is not a blanket repair: its [Thread Safety documentation](https://docs.python.org/3.13/library/logging.html#thread-safety), opened 2026-12-09, warns about locks inside signal handlers. Actual behavior depends on its configuration. Defer checkpoint work and validate the saved state.

# %% [markdown]
# ## Try it 1
#
# Predict the return code the parent sees for `sys.exit(513)`, then check.

# %%
predicted = 513 - 2 * 256
seen = subprocess.run([PY, "-c", "import sys; sys.exit(513)"]).returncode
print("predicted", predicted, "| seen", seen)
assert predicted == seen

# %% [markdown]
# **Worked answer.** 513 = 2 × 256 + 1, so the low byte is 1. In binary 513 is `1000000001`; the low 8 bits are `00000001`.

# %% [markdown]
# ## Try it 2
#
# With B = 3 and fragments (1, 1, 5), trace stored, observed and truncated by hand, then run the rule.

# %%
B, c, seen = 3, 0, 0
for offered in (1, 1, 5):
    k = min(offered, min(65536, B - c + 1))
    over = k > B - c
    c, seen = c + min(k, B - c), seen + k
    if over:
        break
print("stored", c, "| observed", seen, "| truncated", over)
assert (c, seen, over) == (3, 4, True)

# %% [markdown]
# **Worked answer.** Read 1: request 4, k = 1, keep 1. Read 2: request 3, k = 1, keep 1. Read 3: request 2, so the kernel returns k = 2 of the 5 waiting bytes; room is 1; keep 1; 2 > 1 sets truncated. Stored 3, observed 4.

# %% [markdown]
# ## Try it 3
#
# Show that a child's line written without flush is not readable by the parent within 0.5 s, and that the same line with `-u` is.

# %%
for flags in ([], ["-u"]):
    p = subprocess.Popen([PY, *flags, "-c", "import time; print('hi'); time.sleep(2)"], stdout=subprocess.PIPE,
                         start_new_session=True)
    sel = selectors.DefaultSelector()
    sel.register(p.stdout, selectors.EVENT_READ)
    ready = bool(sel.select(timeout=0.5))
    sel.close()
    p.kill()
    p.wait()
    p.stdout.close()
    print("flags", flags, "| readable within 0.5 s:", ready, "| group empty:", group_empty(p.pid))

# %% [markdown]
# **Worked answer.** Without `-u`: `False`, the line sits in the child's block buffer. With `-u`: `True`, the line reaches the pipe at once. Readiness promises bytes or EOF, not a complete line: `b'partial'` would also make the pipe readable. A blocking line read can still wait; a line deadline needs nonblocking byte reads and accumulation through newline or EOF. Text iteration also yields a final nonempty fragment at EOF even without a newline.

# %% [markdown]
# ## Try it 4
#
# A string command for a file name you choose: count how many commands a shell would run. Which characters made a difference?

# %%
for candidate in ("notes.txt", "my notes.txt", "a;b", "x | y", "$(echo hi)"):
    lex = shlex.shlex("show " + candidate, posix=True, punctuation_chars=True)
    lex.whitespace_split = True
    toks = list(lex)
    print(f"{candidate!r:14} -> tokens {toks}")

# %% [markdown]
# **Worked answer.** `notes.txt`: one command with one argument. `my notes.txt`: one command, but the name is split into two arguments. `a;b`: two commands. `x | y`: a pipeline, `|` is its own token. `$(echo hi)`: `shlex` does not perform command substitution, so it only shows the token boundaries; a real shell would run `echo hi` and paste its output. That last line is a reminder that a model of a parser is not the parser.

# %% [markdown]
# ## Try it 5
#
# Write the TERM, grace, KILL cleanup for a group whose leader ignores TERM and has a grandchild, and prove the group is empty.

# %%
p = start("import signal, subprocess, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
          "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdout=subprocess.DEVNULL); "
          "print('ready', flush=True); time.sleep(30)", stdout=subprocess.PIPE)
try:
    with selectors.DefaultSelector() as sel:
        os.set_blocking(p.stdout.fileno(), False)
        sel.register(p.stdout, selectors.EVENT_READ)
        ready = bytearray()
        deadline = time.monotonic() + 5.0
        while ready != b"ready\n" and time.monotonic() < deadline:
            for key, _ in sel.select(timeout=0.02):
                try:
                    part = os.read(key.fd, 1024)
                except BlockingIOError:
                    continue
                if not part:
                    raise AssertionError("leader exited before its acknowledgement")
                ready.extend(part)
        assert ready == b"ready\n", "handler readiness not confirmed"
finally:
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        try:
            os.killpg(p.pid, signal.SIGTERM)
            time.sleep(0.2)
            still = not exited(p)
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            finally:
                p.wait()
    finally:
        signal.signal(signal.SIGINT, previous)
p.stdout.close()
print("leader still alive after TERM:", still, "| returncode after KILL:", p.wait(), "| group empty:", group_empty(p.pid))

# %% [markdown]
# **Worked answer.** The parent received `ready` after the leader installed SIG_IGN, before sending TERM. The leader ignored TERM (still alive), its grandchild took the default action and ended. KILL ended the leader (−9). `exited(p)` used WNOWAIT, so it could not reap the leader; the last group signal was sent before `p.wait()`. Cleanup ignores additional SIGINT until the leader is reaped, then restores the saved disposition. Any original interruption propagates afterward. Process creation itself still assumes no interruption, as in lesson practice 5.

# %% [markdown]
# ## Try it 6
#
# A SIGTERM handler removes a scratch file, prints `saving checkpoint`, saves, and exits 0. The parent reports status 1, no further stdout, and no scratch file. Trace the nested-write failure. Does that prove a checkpoint exists? Repair the handler so the main flow does the cleanup and reporting after its interrupted print returns.
#
# **Say it aloud:** "file removal is one effect; successful recovery needs its own evidence."
#
# **Predict first:** in this small cleanup-only check, what order should `events` record? It tests deferral, not checkpoint saving.

# %%
scratch_file = Path("signal_practice_scratch")
scratch_file.touch()
pending = False
events = []
raw = SignalOnWrite()
stream = io.TextIOWrapper(io.BufferedWriter(raw), encoding="utf-8", newline="\n")

def remember(signum, frame):
    global pending
    pending = True

previous = signal.signal(signal.SIGTERM, remember)
try:
    print("main: ready", file=stream, flush=True)
    events.append("print returned")
    if pending:
        scratch_file.unlink()
        events.append("scratch removed")
        print("main: cleanup complete", file=stream, flush=True)
        events.append("message written")
finally:
    signal.signal(signal.SIGTERM, previous)
    stream.close()
    scratch_file.unlink(missing_ok=True)
print("events:", events)
print("raw received:", bytes(raw.data))
assert events == ["print returned", "scratch removed", "message written"]

# %% [markdown]
# **Worked answer.** The old handler could remove its file, then re-enter the busy stdout buffer and raise `RuntimeError` before saving or exiting 0. Those summary fields are compatible with other exceptions too: inspect stderr for the traceback. File removal alone cannot prove a saved checkpoint. In this repair the handler sets a flag and returns. The outer print finishes, then the main flow removes the scratch file and writes the completion line. The assertion checks that order. A real recovery path must save and validate its checkpoint separately; this byte collector does neither. A sleep in the parent would not establish a safe point inside the child.

# %% [markdown]
# ## Clean up
#
# **Say it aloud:** "leave the folder, then remove the tree at TMP."
#
# **Predict first:** after this cell, does the folder still exist?

# %%
os.chdir(START)
shutil.rmtree(TMP)
print("temporary folder removed:", not TMP.exists())

# %% [markdown]
# **What to notice.** `True`: nothing this notebook wrote is left on disk, and every group it created was checked empty. Go back to the [lesson](../../prereq/harness/lessons/003_commands_streams_and_process_lifetimes.md) and work its "More practice, fully worked" section on paper.
