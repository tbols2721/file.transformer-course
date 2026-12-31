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
# # Notebook 0p-bash: Linux and bash, one command at a time, from Python
#
# Companion to [Day 0 primer: Linux and bash](../tutorial/00_primer_linux_bash.md).
# Every shell command here runs for real, through Python's `subprocess.run(["bash", "-c", ...])`, inside a temporary
# folder that is deleted at the end. Before each command the notebook prints it as you would type it (`$ ...`) and a
# plain-English reading; after it, the output and the **exit code**. Where it helps, the same idea is then done in pure
# Python so you can see what the shell does for you.
#
# **What you can tinker with**
# - any command string passed to `run(...)`: change it and predict the output first
# - the log file's contents and the `grep` pattern
# - the order of redirections (`> file 2>&1` versus `2>&1 > file`)
# - the permission bits passed to `os.chmod` and the octal number you decode
# - the size of the toy tree that the lesson's own `code/day0/benchmark_paths.sh` walks
#
# **Run time:** a few seconds. Nothing is written outside the temporary folder; the only process started in the
# background is a `sleep` that the notebook stops itself.

# %% [markdown]
# ## 0. Setup: a scratch folder and a helper that reads each command aloud
#
# `run(cmd, says)` prints `$ cmd`, then `# says` (how to read it aloud), runs `bash -c cmd` in the scratch folder, and
# prints the output and the exit code. `bash -c "..."` starts a fresh Bash that runs that one line and exits.
#
# **Say it aloud:** "`subprocess.run(['bash', '-c', cmd], cwd=WORK)` starts a child Bash whose current directory is
# WORK."
#
# **Predict first:** if `cmd` is `cd /`, does Python's own current directory change?

# %%
import os
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, ".")
from nbhelpers import CODE

ROOT = CODE.parent
LESSON = ROOT / "tutorial" / "00_primer_linux_bash.md"
WORK = Path(tempfile.mkdtemp(prefix="nb00p_bash_"))
print("scratch folder:", WORK)


def run(cmd, says="", env=None, show=True):
    if show:
        print("$", cmd)
        if says:
            print("#", says)
    r = subprocess.run(["bash", "-c", cmd], cwd=WORK, capture_output=True, text=True, timeout=30, env=env)
    if show:
        for line in r.stdout.rstrip("\n").splitlines():
            print("  " + line)
        for line in r.stderr.rstrip("\n").splitlines():
            print("  [stderr] " + line)
        print(f"  [exit code {r.returncode}]\n")
    return r


# %% [markdown]
# **What to notice.** The folder is under the system's temporary directory. Every command below runs there, so
# nothing touches your real files.

# %% [markdown]
# ## 1. Builtins versus programs: why `cd` must live inside Bash
#
# `type NAME` tells you what Bash will run for NAME. `cd` is a **builtin**: code inside Bash itself. `ls` is a separate
# **program** on disk that Bash starts as a child. A child process cannot change its parent's current directory, so a
# `cd` program could never work; it has to be a builtin.
#
# **Say it aloud:** "`cd` changes the directory of the shell that runs it, and nobody else's."
#
# **Predict first:** after `run("cd / && pwd")`, what does Python's `os.getcwd()` print?

# %%
run("type cd; type ls", "ask Bash what 'cd' and 'ls' are")
before = os.getcwd()
run("cd / && pwd", "the child Bash moves to / and prints where it is")
print("Python's directory before:", before)
print("Python's directory after :", os.getcwd(), "(unchanged:", before == os.getcwd(), ")")

# %% [markdown]
# **What to notice.** The child Bash printed `/`, but Python, the parent, stayed put. That is the lesson's
# one-command proof (`type cd` printed `cd is a shell builtin` on the Spark) and its reason.

# %% [markdown]
# ## 2. Where am I? Paths, absolute and relative
#
# An **absolute path** starts at `/`, the root. A **relative path** starts at the current directory. `.` means "this
# directory", `..` means "the parent". `~` means your home directory (Bash expands it; most programs do not).
#
# **Say it aloud:** "`pwd` prints the current directory; `ls -la` lists everything in it, including names that start with
# a dot."
#
# **Predict first:** what does `Path("project/../project/./data").resolve()` simplify to?

# %%
run("mkdir -p project/data && printf 'hello\\n' > project/data/a.txt && touch project/.hidden",
    "make nested folders, write a one-line file, create an empty hidden file")
run("pwd; ls; echo ---; ls -a project", "print the current directory, list it, then list project including dot names")
p = WORK / "project/../project/./data"
print("written :", p)
print("resolved:", p.resolve())
print("relative to WORK:", p.resolve().relative_to(WORK.resolve()))

# %% [markdown]
# **What to notice.** Plain `ls project` would hide `.hidden`; `ls -a` shows it plus `.` and `..`. `resolve()` does on
# paper what the kernel does when it follows a path: `..` steps up, `.` stays.

# %% [markdown]
# ## 3. Reading files: `cat`, `head`, `tail`, `wc`
#
# We write a 20-line training log from Python, then read parts of it with the shell. `head -n 3` prints the first
# three lines, `tail -n 2` the last two, `wc -l` counts newline characters.
#
# **Say it aloud:** "`head -n 3 train.log` reads only the top of the file; it never loads the rest."
#
# **Predict first:** what does `wc -l` print for a file of 20 lines that ends with a newline?

# %%
N_STEPS = 20                                                                     # <- edit me
lines = [f"step={i} loss={2.5 * 0.9 ** i:.3f}" if i % 5 else f"eval step={i} acc={0.5 + i / 50:.2f}" for i in range(1, N_STEPS + 1)]
(WORK / "train.log").write_text("\n".join(lines) + "\n")
run("head -n 3 train.log", "show the first three lines")
run("tail -n 2 train.log", "show the last two lines")
run("wc -l train.log", "count the lines")
print("Python agrees:", len((WORK / "train.log").read_text().splitlines()), "lines")

# %% [markdown]
# **What to notice.** `wc -l` counts newline characters, so a file whose last line lacks a newline counts one short.
# Python's `splitlines()` counts lines, which is why the two agree here only because we ended the file with `\n`.

# %% [markdown]
# ## 4. Pipes: one program's output becomes the next one's input
#
# `grep PATTERN file` prints matching lines. `|` connects its **standard output** to the **standard input** of the next
# program. `grep 'eval' train.log | wc -l` therefore counts the evaluation lines (lesson entry 10). Then we build the
# same pipe by hand with `subprocess.Popen`, so you can see the plumbing.
#
# **Say it aloud:** "grep writes matching lines into the pipe; wc reads the pipe and counts them."
#
# **Predict first:** how many `eval` lines does a 20-step log with an eval every 5 steps have?

# %%
PATTERN = "eval"                                                                 # <- edit me
run(f"grep '{PATTERN}' train.log | wc -l", f"count the lines containing '{PATTERN}'")

grep = subprocess.Popen(["grep", PATTERN, "train.log"], cwd=WORK, stdout=subprocess.PIPE)
wc = subprocess.Popen(["wc", "-l"], stdin=grep.stdout, stdout=subprocess.PIPE, text=True)
grep.stdout.close()                     # so grep gets a signal if wc exits early
print("by hand with Popen:", wc.communicate()[0].strip())
print("pure Python       :", sum(PATTERN in line for line in lines))

# %% [markdown]
# **What to notice.** Three ways, one answer. In the `Popen` version you can see that a pipe is literally `grep`'s
# `stdout` handed to `wc` as its `stdin`; the shell's `|` does exactly this wiring.

# %% [markdown]
# ## 5. Redirection: `>`, `>>`, and `2>&1` (order matters)
#
# `>` sends standard output to a file, **truncating** it first. `>>` appends. Every program also has **standard error**
# (stream 2) for diagnostics. `2>&1` means "make stream 2 go wherever stream 1 goes *right now*". Bash applies
# redirections left to right, so the order changes the result (lesson entries 11 and 12).
#
# **Say it aloud:** "`> both.txt 2>&1`: first stdout goes to the file, then stderr follows it there. `2>&1 > out.txt`:
# first stderr copies stdout's old destination (the screen), then only stdout moves to the file."
#
# **Predict first:** in the second order, which line lands on the screen?

# %%
run("printf 'first\\n' > out.txt; printf 'second\\n' >> out.txt; cat out.txt", "write, append, read")
noisy = "bash -c 'printf \"result\\n\"; printf \"diagnostic\\n\" >&2'"
run(f"{noisy} > both.txt 2>&1; echo '--- file:'; cat both.txt", "both streams into the file")
r = run(f"{noisy} 2>&1 > only.txt; echo '--- file:'; cat only.txt", "stderr to the old stdout, then stdout to the file")

# %% [markdown]
# **What to notice.** In the first order the file holds both lines. In the second, `diagnostic` appears in the
# captured *stdout* (it went where stdout pointed before the `>`), and the file holds only `result`.

# %% [markdown]
# ## 6. Exit codes, and why a pipe can hide a failure
#
# Every program ends with an **exit code**: 0 means success, anything else a kind of failure. `$?` holds the last one.
# `grep` returns 1 when nothing matched (not an error, just "no"). A pipeline's exit code is normally the **last**
# program's, so `false | true` "succeeds". `set -o pipefail` makes the pipeline fail if any stage failed, and
# `PIPESTATUS` lists every stage's code.
#
# **Say it aloud:** "Without pipefail, the pipe reports only its last stage; with pipefail, the rightmost failure wins."
#
# **Predict first:** what are the two exit codes printed for `false | true`, without and with `pipefail`?

# %%
run("true; echo \"true -> $?\"; false; echo \"false -> $?\"", "run true and false, print each exit code")
run("grep 'no-such-thing' train.log; echo \"grep exit code: $?\"", "grep with no match")
run("false | true; echo \"no pipefail: $?  stages: ${PIPESTATUS[*]}\"", "pipe exit code is the last stage's")
run("set -o pipefail; false | true; echo \"pipefail:    $?\"", "now any failing stage fails the pipe")

# %% [markdown]
# **What to notice.** `grep` answered 1, which a script with `set -e` would treat as a failure, so scripts often write
# `grep ... || true` on purpose. The lesson's scripts start with `set -euo pipefail` so that a hidden failure stops
# them.

# %% [markdown]
# ## 7. Environment variables: what a child inherits
#
# A shell **variable** lives only in that shell. `export` turns it into an **environment variable**, which every child
# started afterwards inherits (lesson entry 13). From Python, `subprocess.run(..., env=...)` sets a child's environment
# directly.
#
# **Say it aloud:** "Assignment makes a shell variable; `export` puts it in the environment of future children."
#
# **Predict first:** the lesson printed `before=[]` and `after=[Spark]`. Will we?

# %%
run("unset DAY0_NAME; DAY0_NAME=Spark; bash -c 'printf \"before=[%s]\\n\" \"${DAY0_NAME-}\"'; "
    "export DAY0_NAME; bash -c 'printf \"after=[%s]\\n\" \"$DAY0_NAME\"'", "lesson entry 13, verbatim")
child_env = dict(os.environ, DAY0_NAME="set-from-python")                         # <- edit me
run("printf 'child sees: %s\\n' \"$DAY0_NAME\"", "the child reads the variable Python gave it", env=child_env)
print("Python's own os.environ has DAY0_NAME:", "DAY0_NAME" in os.environ)

# %% [markdown]
# **What to notice.** Same output as the lesson's Spark run. Giving a child an environment does not change the parent:
# Python's own environment still lacks `DAY0_NAME`. This is how `OMP_NUM_THREADS=4 python ...` limits only that one run.

# %% [markdown]
# ## 8. Quoting: one path with a space is still one argument
#
# Bash splits an unquoted command line on spaces. Single quotes keep text literal; double quotes keep it as one word but
# still expand `$VARS`. Python's `shlex.split` follows the same rules, so we can watch the splitting directly.
#
# **Say it aloud:** "`\"$DAY0_DIR\"` is one argument however many spaces it contains."
#
# **Predict first:** how many words does `ls two words` have? `ls 'two words'`?

# %%
for line in ["ls two words", "ls 'two words'", 'ls "two words"', "printf '%s\\n' $HOME '$HOME'"]:
    print(f"{line:32s} -> {shlex.split(line)}")
print()
run("mkdir -p 'two words'; D='two words'; ls -d -- \"$D\"; ls -d -- $D", "quoted works, unquoted splits into two names")

# %% [markdown]
# **What to notice.** The quoted `ls` finds the folder; the unquoted one looks for two folders, `two` and `words`, and
# fails with exit code 2. `shlex.split` leaves `$HOME` unexpanded because only a shell expands variables; it only shows
# where the word boundaries fall.

# %% [markdown]
# ## 9. Permission bits, decoded in Python
#
# `ls -l` starts each line with ten characters such as `-rwxr-xr-x`: the file type, then three groups of `rwx` for the
# **owner**, the **group** and **others**. Each group is three bits: read = 4, write = 2, execute = 1, so `rwx` = 7 and
# `r-x` = 5, and the whole mode is written in octal, `755`. A script needs the execute bit to run as `./script.sh`
# (lesson entry 15); without it Bash answers "Permission denied" with exit code 126.
#
# **Say it aloud:** "755 = owner rwx (4+2+1), group r-x (4+1), others r-x (4+1)."
#
# **Predict first:** what does `640` look like as letters?

# %%
def decode(mode):
    """Turn the low 9 permission bits into rwx letters, by hand."""
    out = ""
    for who in (6, 3, 0):                                  # owner, group, others: shift by 6, 3, 0 bits
        bits = (mode >> who) & 0b111
        out += ("r" if bits & 4 else "-") + ("w" if bits & 2 else "-") + ("x" if bits & 1 else "-")
    return out


script = WORK / "hello.sh"
script.write_text('#!/usr/bin/env bash\nprintf "I can run\\n"\n')
os.chmod(script, 0o644)                                                          # <- edit me
run("ls -l hello.sh; ./hello.sh", "list its permissions, then try to run it")
os.chmod(script, 0o755)                                                          # what chmod +x does here
run("ls -l hello.sh; ./hello.sh", "after adding execute bits")
m = script.stat().st_mode
print(f"st_mode = {oct(m)}  -> permission bits {oct(stat.S_IMODE(m))} -> by hand {decode(m)} -> stat.filemode {stat.filemode(m)}")
for octal in (0o755, 0o644, 0o640, 0o600):                                       # <- edit me
    print(f"{oct(octal)[2:]} = {decode(octal)}")

# %% [markdown]
# **What to notice.** With mode 644 the run fails with exit code 126; after 755 it prints `I can run`. Our `decode`
# and Python's `stat.filemode` agree; `filemode` adds the leading `-` meaning "regular file".

# %% [markdown]
# ## 10. Processes: start one, find it, stop only it
#
# Every running program is a **process** with a numeric **PID**. We start `sleep 30` in the background from Python,
# look at it with `ps`, then send it **SIGTERM** (signal 15, "please stop"), which is what plain `kill PID` sends
# (lesson entry 16). A process killed by a signal reports a negative return code in Python.
#
# **Say it aloud:** "`ps -o pid,stat,etime,cmd -p PID` shows exactly one process: mine."
#
# **Predict first:** what return code will Python report after SIGTERM?

# %%
proc = subprocess.Popen(["sleep", "30"])
time.sleep(0.2)
run(f"ps -o pid,stat,etime,cmd -p {proc.pid}", "show only my sleep process")
proc.send_signal(signal.SIGTERM)
rc = proc.wait(timeout=5)
print(f"return code after SIGTERM: {rc}  (= -{signal.Signals(-rc).value}, {signal.Signals(-rc).name})")
r = run(f"ps -p {proc.pid} >/dev/null; echo \"ps exit code: $?\"", "is it still there?")

# %% [markdown]
# **What to notice.** Python reports `-15`: "ended by signal 15". `ps -p` then exits 1, because the PID is gone. We
# targeted one PID we started; never kill by name on a shared machine.

# %% [markdown]
# ## 11. The lesson's 🔬 experiment on a toy tree
#
# The lesson times `ls -R | wc -l` against `find | wc -l` on the Spark's checkout, in both orders, using
# `code/day0/benchmark_paths.sh`. That script walks `$HOME/file.transformer`. We run the **same script** with `HOME`
# pointed at the scratch folder, where we build a toy tree, so it walks our tree instead of yours. Then we print the
# lesson's recorded Spark numbers.
#
# **Say it aloud:** "Counterbalancing: run A then B, then B then A, so that 'whichever runs second is faster' cannot pose
# as 'B is faster'."
#
# **Predict first:** do the two commands print the same count? (`ls -R` prints directory headings and blank lines;
# `find` prints one line per path, including the start directory.)

# %%
DIRS, FILES_PER_DIR = 40, 25                                                     # <- edit me
tree = WORK / "home" / "file.transformer"
for d in range(DIRS):
    sub = tree / f"dir{d:02d}"
    sub.mkdir(parents=True)
    for f in range(FILES_PER_DIR):
        (sub / f"f{f:02d}.txt").write_text("x")
print(f"toy tree: {DIRS} directories x {FILES_PER_DIR} files = {DIRS * FILES_PER_DIR} files\n")
r = run(f"bash {shlex.quote(str(CODE / 'day0' / 'benchmark_paths.sh'))}", "the lesson's script, on the toy tree",
        env=dict(os.environ, HOME=str(WORK / "home")))

text = LESSON.read_text()
ref = text.split("One run of the script on the Spark", 1)[1].split("```text", 1)[1].split("```", 1)[0]
print("recorded on the Spark (lesson, author's reference):" + ref.rstrip())

# %% [markdown]
# **What to notice.** The counts differ by design: for our tree `find` prints 1 + directories + files lines, while
# `ls -R` prints, per directory, a heading, its entries and a blank line. The two commands count *display lines*,
# not the same inventory, exactly as the lesson's "What this does not show" warns. On a tree this small both take
# milliseconds and the order effects are noise; the Spark's tree is far larger, which is why its timings separate.
# The `elapsed=` lines appear as `[stderr]` at the end because Bash's `time` keyword writes to standard error, which our
# helper collects separately from standard output (section 5).

# %%
n_find = 1 + DIRS + DIRS * FILES_PER_DIR
# Lines printed by ls -R: top heading + its DIRS entries + a blank line, then per directory a heading + its files + a blank line,
# minus the final blank line
n_ls = (1 + DIRS + 1) + DIRS * (1 + FILES_PER_DIR + 1) - 1
print("predicted find lines:", n_find, "| predicted ls -R lines:", n_ls)
print("script printed      :", [l for l in r.stdout.splitlines() if l.strip().isdigit()][:2])

# %% [markdown]
# **What to notice.** The predicted counts match the script's output, so we understand exactly what each pipeline
# counts. That is the habit: predict the number, then check it.

# %% [markdown]
# ## Try it
#
# 1. **Redirection.** Predict, then run: `ls no-such-file > out.txt 2>&1; cat out.txt`. What does the file contain?
# 2. **Exit codes.** With `set -o pipefail`, what does `grep zzz train.log | wc -l; echo $?` print?
# 3. **Permissions.** Decode `0o750` and `0o711`. Who can list a directory with `711`?
# 4. **Environment.** Give a child `OMP_NUM_THREADS=2` from Python and have it print the variable; does Python's
#    environment change?
#
# Clean-up comes last, after the answers.

# %% [markdown]
# **Answer 1.** Both streams went to the file, so the error message is in it and nothing reaches the screen.

# %%
run("ls no-such-file > out.txt 2>&1; echo \"ls exit code: $?\"; cat out.txt")

# %% [markdown]
# **Answer 2.** `wc` prints `0`, but the pipeline's code is 1, from `grep`'s "no match", because of `pipefail`.

# %%
run("set -o pipefail; grep zzz train.log | wc -l; echo \"pipeline exit code: $?\"")

# %% [markdown]
# **Answer 3.** On a directory, `x` means "may enter", `r` means "may list". With `711`, group and others may enter a
# directory if they know a name inside, but cannot list it.

# %%
for octal in (0o750, 0o711):
    print(oct(octal)[2:], "=", decode(octal))

# %% [markdown]
# **Answer 4.**

# %%
run("echo \"OMP_NUM_THREADS in the child: $OMP_NUM_THREADS\"", env=dict(os.environ, OMP_NUM_THREADS="2"))
print("Python still has:", os.environ.get("OMP_NUM_THREADS"))

# %% [markdown]
# ## Clean up
#
# Delete the scratch folder and confirm it is gone.

# %%
import shutil

shutil.rmtree(WORK)
print("scratch folder removed:", not WORK.exists())
