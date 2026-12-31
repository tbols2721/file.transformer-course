# 003 Commands, byte streams, and process lifetimes

<!-- steps-layer: 2026-12-08 -->

This lesson has a step-by-step layer added on 2026-12-08. The original text is unchanged. Each section is followed by a "Step by step" part that slows it down: how to say each statement aloud, how to think about it, a trace by hand with no step skipped, the same thing in Python line by line, and a picture. This part of the course is about programs, not formulas, so "by hand" here means a TRACE: a table with one row per step that shows the state before, the event, the rule that fires, and the state after. The program then prints the same table, so you can compare. Every snippet is a complete program that uses only the standard library. It starts no program except `sys.executable`, the Python interpreter that runs the snippet, with a short inline program after `-c`. It waits for or kills every process it starts, and it ends by checking that none is left. Paste a snippet into a new file in an empty folder, run it, and compare your output with the output printed under it.

## Prerequisites

Read harness [001](001_state_machines_tools_and_evidence.md) and [002](002_persistence_retries_and_idempotency.md). Use the Linux lessons on [arguments](../../linux/lessons/01_bash/001_shell_commands_and_argument_vectors.md), [pipelines and descriptors](../../linux/lessons/01_bash/004_pipelines_redirections_and_process_state.md), and [failure design](../../linux/lessons/01_bash/006_robust_scripts_and_failure_design.md). The [small shell](../../linux/lessons/02_build_shell/007_building_a_small_shell.md) and [PTY terminal](../../linux/lessons/03_build_terminal/008_building_a_pty_terminal.md) make related mechanisms inspectable. For Python, use functions, exceptions, context managers, and classes from the main course; the readiness API and OS interfaces are explained here.

The first harness dispatched pure addition. The second project made a particular counter effect recoverable. Now implement an actual program-execution component. It can be integrated with a model adapter later, but executing an OS tool adds authority and resource problems even before a model exists. Read the [runnable project's contract](../projects/03_command_runner/PROTOCOL.md) alongside this lesson.

## Learning goals

Specify a command as executable, argv, environment, directory, and standard streams. Implement independent, bounded byte-stream capture while feeding stdin. Distinguish pipe EOF, direct-child exit, process-group cleanup, and task success. Explain why a PID must not be treated as a permanent identity, why a deadline is not always a hard wall-clock bound, and why argv and cwd checks do not supply an execution sandbox.

## Mental model

A command tool is a temporary supervisor. It starts a process, owns particular descriptors, observes events, enforces local budgets, and collects evidence. It is not merely a function from command text to printed text. The process may continue after closing output, a descendant may keep output open after the first process exits, and captured bytes may be binary or misleading.

Think of three separate ledgers: which bytes were accepted or observed, which processes the supervisor still owns, and why the supervisor decided to stop. Those ledgers answer different questions. Exit zero cannot prove all descendants ended; an empty pipe cannot prove the writer process ended; a timeout cannot prove no side effects occurred.

The implementation starts a new session and group for each command. That gives a useful group to signal during cleanup. A process can create descendants in another group or session, so this membership boundary is not a hostile-code boundary. The child runs with the runner's operating-system authority unless another enforcement mechanism restricts it.

## Speaking the language

- **Executable:** the program file selected for exec. **argv:** the ordered vector of argument strings passed to that program. It already has element boundaries.
- **Environment:** a separate mapping of string names to string values inherited at exec. It is not the full parent process state or its Python dictionary namespace.
- **Working directory:** the starting directory used to resolve relative pathnames. Programs can usually change it and can use absolute paths.
- **File descriptor:** a process-local integer referring to an open resource. Closing your copy does not close every copy held by other processes.
- **Pipe:** a kernel-managed byte stream with read and write endpoints. It has finite capacity. It has no inherent line, JSON, or message boundaries.
- **Backpressure:** a slower reader prevents a writer from continuing indefinitely. In a blocking pipe, a write may wait for space.
- **Nonblocking:** an operation reports that it would block rather than waiting for readiness. It may still perform partial work.
- **Readiness:** the OS reports that a particular operation can make progress or observe a condition such as EOF. It is not a promise that the entire stream or command is complete.
- **PID:** a current process identifier. **PGID:** a process-group identifier. **Session:** a related collection of groups, relevant to terminals and job control.
- **Leader:** in this project, the directly launched process whose PID also starts its new session and group. It need not be the only process doing the requested work.
- **Reap:** consume a terminated child's wait status. An unreaped terminated child retains process-table identity; it is often called a zombie.
- **Cancellation:** a request that the supervisor stop work. **Termination:** causing a process to exit, commonly by signal. The terms are connected but not equivalent.
- **Capture quota:** a limit on bytes this component retains. It is not a memory or disk limit on the executed program.

Read `waitid(..., WNOWAIT)` as “observe a waitable child's status without consuming it.” Read `killpg(pgid, SIGTERM)` as “request termination of processes in this group, subject to signal permissions,” not “erase the whole descendant tree.” Read `returncode=-15` as “the direct child was terminated by signal fifteen” under Python's POSIX subprocess convention.

## Specify the action before launching

Our library accepts one absolute executable path and a list or tuple of argument strings. Later elements may be empty and may contain spaces, newlines, wildcard characters, or text resembling shell source. The runner passes those strings directly with `shell=False`; it does not reconstruct a shell command line.

For example, the data string `$(touch injected)` passed to an argument-inspection program remains that string. However, explicitly launching `/bin/bash` with arguments `-c` and that string selects Bash as an interpreter. The program itself then interprets source. Direct argv transport protects one interpretation boundary; it does not authorize every program or make every argument language inert.

The default environment sent to exec contains PATH and LC_ALL only. Passing an explicit mapping replaces that default. The runner copies argv and environment before calling cancellation callbacks, so ordinary mutation of the original containers cannot change the action after validation. This is object ownership, not isolation from malicious Python code running in the same interpreter.

The selected starting directory is resolved within a trusted workspace. A symlink leading outside is rejected for that initial directory. An accepted program can still open an absolute pathname outside the workspace, use the network, or start another process. The tests demonstrate this using a harmless sibling fixture owned by the test. Resolving a path and comparing its prefix or ancestry does not configure an OS filesystem boundary. Concurrent hostile replacement of path components is also outside the initial-directory check's contract.

These distinctions will matter when a real model proposes a command: schema validation describes data shape; policy decides whether the user authorized the action; the OS enforces confinement if configured; this runner manages the approved process's ordinary lifetime. No one layer substitutes for the other three.

### Step by step: a command is a list of strings, and starting it is a contract

This part slows the section down into five ideas: what a process and a command are; why an argument list is safe where a command string is not; the arguments of `subprocess.run`, one at a time; the three standard streams and the exit status; and the environment and the starting directory.

#### Idea 1: a process, a program, and the parts of a command

Some words first. A **program** is a file that holds instructions, such as the Python interpreter at the path stored in `sys.executable`. A **process** is one running instance of a program: it has its own memory, its own open files, and a number called its **PID** (process identifier). The process that asks the operating system to start another process is the **parent**; the new process is its **child**. In Python, the module `subprocess` asks the operating system to start a child and gives you an object that represents it. `sys.executable` is "a string giving the absolute path of the executable binary for the Python interpreter" ([sys documentation](https://docs.python.org/3.13/library/sys.html#sys.executable)). The snippets of this lesson start only that program, with a short Python program after the option `-c`, which tells Python to "execute the Python code in *command*" ([command-line documentation](https://docs.python.org/3.13/using/cmdline.html#cmdoption-c)).

**Say it aloud.** Read `subprocess.run([sys.executable, "-c", code, name])` symbol by symbol: "subprocess dot run, called with one list: sys dot executable, the string dash c, code, name." Read it by meaning: "start one new process that runs the Python interpreter; give it four argument strings, in this order, with these exact boundaries; wait until it ends; return a record of what happened." Do not say "run this command line". There is no line here: there is a list of four separate strings.

**How to think about it.** Before you start any process, answer these questions in order. They are the "specify the action" checklist of the section.

1. *Which program file runs?* Here: the file named by `sys.executable`, an absolute path. Lesson 003's runner requires an absolute path for `argv[0]`, so no search through the folders of `PATH` decides which file runs.
2. *Which argument strings, in which order?* The list is the **argument vector**, written argv. Element 0 names the program; the rest are its arguments. Each element is one complete string, and the boundaries between elements are part of the data.
3. *Which environment?* A separate mapping from names to strings, such as `PATH`. Idea 5 shows what is inherited when you do not choose.
4. *Which starting directory?* The folder in which relative file names are resolved.
5. *Where do the three standard streams go?* Input (stream 0), output (stream 1), errors (stream 2). Idea 4 traces them.
6. *What is the child allowed to do?* It runs with your operating-system authority: your files, your network. Nothing in the five answers above limits that.
7. *What is the smallest example?* A child that prints its own argv. Snippet H003-01 uses exactly that.
8. *What is the list NOT saying?* It does not say "use a shell". No program reads the list as text and cuts it again.

#### Idea 2: a command string is cut again by a shell; an argument list is not

A **shell** (for example `/bin/sh` or Bash) is a program that reads a line of text and turns it into commands. It cuts the line into words at spaces, treats some characters as instructions (`;` ends a command, `|` connects two commands, `$(...)` runs a command and pastes its output), and then starts the programs it finds. **Shell injection** happens when a program glues untrusted text into a command string: characters in that text, which were meant as data, are read by the shell as instructions. The Python documentation states the rule: "Unlike some other popen functions, this library will not implicitly choose to call a system shell. This means that all characters, including shell metacharacters, can safely be passed to child processes. If the shell is invoked explicitly, via `shell=True`, it is the application's responsibility to ensure that all whitespace and metacharacters are quoted appropriately to avoid shell injection vulnerabilities" ([subprocess documentation, Security Considerations](https://docs.python.org/3.13/library/subprocess.html#security-considerations)).

**Say it aloud.** Read `"show " + name` as "the string show-space, concatenated with name". By meaning: "a single line of text whose word boundaries will be decided later, by whoever parses it." Read `[sys.executable, "-c", child, name]` as "a list of four strings". By meaning: "four arguments whose boundaries are already decided." Read a `;` inside a command string as "end of command" when you speak about what a shell will do, and as "the character semicolon" when you speak about what the file name contains. The danger is exactly that the same character has these two readings.

**How to think about it.**

1. *What kind of object travels?* In the string form, one `str`. In the list form, a `list` of `str`. The operating system's call that starts a program (exec) receives an argv list in both cases; the question is who builds that list. In the list form, you build it. In the string form with `shell=True`, Python starts `/bin/sh` with the arguments `-c` and your string, and the shell builds the lists.
2. *What would break the string form?* Any character the shell treats specially, inside data: a space, `;`, `|`, `&`, `$`, a quote, a newline. File names may legally contain all of these (only `/` and the NUL byte are excluded from a Linux file name).
3. *What is the smallest example?* A file named `report 1; touch INJECTED`. It is a legal name. A space splits `report` from `1`; the `;` ends the first command; `touch INJECTED` becomes a second command that creates an empty file named `INJECTED`. Creating an empty file is harmless, which is why the course uses it to show the mechanism.
4. *What does the list form NOT protect?* The original text says it: if the list itself is `["/bin/bash", "-c", text]`, you have chosen a shell as the program, and it reads `text` as source code. The list form protects one boundary: the step from your data to the program's argv.

**By hand, every step.** Trace how a POSIX shell cuts the string `show report 1; touch INJECTED`. The state is "the words of the current command". The rules are: (R1) a space ends a word; (R2) a word is appended to the current command; (R3) `;` or the end of the line ends the command, which then runs. Python's `shlex` module, which "makes it easy to write lexical analyzers for simple syntaxes resembling that of the Unix shell" ([shlex documentation](https://docs.python.org/3.13/library/shlex.html)), cuts the string into the same tokens when `punctuation_chars=True`, an option under which "any run of these characters" from `();<>|&` "is returned as a single token".

| step | state before (current command) | event (next token) | rule that fires | state after | effect |
| --- | --- | --- | --- | --- | --- |
| 1 | `[]` | `show` | R2 | `[show]` | none |
| 2 | `[show]` | `report` (R1 ended it at the space) | R2 | `[show, report]` | none |
| 3 | `[show, report]` | `1` | R2 | `[show, report, 1]` | none |
| 4 | `[show, report, 1]` | `;` | R3 | `[]` | runs `show` with arguments `report`, `1` |
| 5 | `[]` | `touch` | R2 | `[touch]` | none |
| 6 | `[touch]` | `INJECTED` | R2 | `[touch, INJECTED]` | none |
| 7 | `[touch, INJECTED]` | end of line | R3 | `[]` | runs `touch INJECTED`: a new file appears |

Count the result: one string became two commands. The file name was split into four pieces (`report`, `1`, `touch`, `INJECTED`) and none of them names the real file. Check by a different route: the list form needs no table at all. `argv[3]` is the whole name in the launch list, by construction, because nobody cuts it. Inside Python, `-c` consumes the code argument and sets `sys.argv[0]` to `"-c"`; the name becomes `sys.argv[1]`. Thus `sys.argv[1:]` in H003-01 prints only the name. These are two argument lists at different stages, not conflicting indices ([Python command-line documentation](https://docs.python.org/3.13/using/cmdline.html#cmdoption-c), checked 2026-12-08).

**In Python, line by line.** The snippet creates the file with the dangerous name, builds the command string, cuts it with `shlex` as a shell would, and then runs a toy shell that understands two words, `show` and `touch`. The toy shell starts no program: it plays the shell's role inside Python, so that the snippet obeys this course's rule of starting only `sys.executable`. Then the snippet sends the same name through the list form to a real child.

<!-- run:H003-01 -->
```python
import os
import shlex
import subprocess
import sys

name = "report 1; touch INJECTED"          # a legal, harmless file name: a space and a semicolon
with open(name, "w") as f:
    f.write("hello\n")
print("files at the start:", sorted(os.listdir(".")))

# 1. Gluing the name into ONE command string, as a careless program would.
line = "show " + name
print("command string:", repr(line))

# 2. Cut the string the way a POSIX shell does. With punctuation_chars=True, ';' is its own token.
lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
lexer.whitespace_split = True
tokens = list(lexer)
print("tokens:", tokens)

# 3. A toy shell: ';' ends a command; the first word picks an action. It starts no program.
def toy_shell(tokens):
    command = []
    print("step | token      | rule that fires              | current command after")
    for step, token in enumerate(tokens + ["<end>"], start=1):
        if token not in (";", "<end>"):
            command.append(token)
            print(f"{step:4} | {token!r:10} | a word: append it            | {command}")
            continue
        print(f"{step:4} | {token!r:10} | end of command: run it       | []")
        word, args = command[0], command[1:]
        if word == "show":
            print("     |            |   runs show with", args)
        elif word == "touch":
            open(args[0], "w").close()
            print("     |            |   runs touch with", args, "-> creates", args[0])
        command = []

toy_shell(tokens)
print("files after the string form:", sorted(os.listdir(".")))
os.remove("INJECTED")

# 4. The list form: the name travels as ONE element of argv; no shell cuts it.
child = "import sys; print(sys.argv[1:])"
done = subprocess.run([sys.executable, "-c", child, name], capture_output=True, text=True)
print("argv the child received after -c:", done.stdout.strip())
print("files after the list form:", sorted(os.listdir(".")))
try:
    os.waitpid(-1, os.WNOHANG)          # any child left over? ChildProcessError means none
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-01 -->
```text
files at the start: ['report 1; touch INJECTED', 'snippet.py']
command string: 'show report 1; touch INJECTED'
tokens: ['show', 'report', '1', ';', 'touch', 'INJECTED']
step | token      | rule that fires              | current command after
   1 | 'show'     | a word: append it            | ['show']
   2 | 'report'   | a word: append it            | ['show', 'report']
   3 | '1'        | a word: append it            | ['show', 'report', '1']
   4 | ';'        | end of command: run it       | []
     |            |   runs show with ['report', '1']
   5 | 'touch'    | a word: append it            | ['touch']
   6 | 'INJECTED' | a word: append it            | ['touch', 'INJECTED']
   7 | '<end>'    | end of command: run it       | []
     |            |   runs touch with ['INJECTED'] -> creates INJECTED
files after the string form: ['INJECTED', 'report 1; touch INJECTED', 'snippet.py']
argv the child received after -c: ['report 1; touch INJECTED']
files after the list form: ['report 1; touch INJECTED', 'snippet.py']
children left: none
```

1. `name = "report 1; touch INJECTED"` binds `name` to the 24-character file name. Say: "name is the string report, space, one, semicolon, space, touch, space, INJECTED."
2. The `with open(name, "w")` block creates a file with exactly that name and writes `hello` into it. The first printed list shows the snippet's own file and this one. The operating system accepted the name: spaces and semicolons are legal.
3. `line = "show " + name` glues the name into one string. After it, `line` holds `'show report 1; touch INJECTED'`.
4. `shlex.shlex(line, posix=True, punctuation_chars=True)` creates a lexer, an object that hands out tokens one at a time. `lexer.whitespace_split = True` tells it to cut only at whitespace and punctuation runs. `tokens = list(lexer)` collects all tokens: six of them, with `';'` alone.
5. `toy_shell(tokens)` walks the tokens. For an ordinary word it appends to `command` and prints a row; for `';'` or the added marker `'<end>'` it runs the collected command and empties the list. The printed table has the same seven rows as the table by hand.
6. The `touch` branch calls `open(args[0], "w").close()`, which creates an empty file. That is the injected effect. The next printed list contains `INJECTED`.
7. `os.remove("INJECTED")` removes it, so that the list form starts from the same files.
8. `subprocess.run([sys.executable, "-c", child, name], capture_output=True, text=True)` starts one real child. Its program, `child`, prints `sys.argv[1:]`: the arguments after the program text. The child received a list with one element, the whole name. No `INJECTED` file appears.
9. The last `try` asks the operating system for any child of this process that is still there. The `-1` means any direct child; `os.WNOHANG` means return without waiting. If children exist but none has ended, the result is `(0, 0)`. An exited child instead yields its PID and status and is reaped. Neither result prints the success line; only `ChildProcessError` does. This check covers direct children, not grandchildren. `os.waitpid(-1, os.WNOHANG)` raises `ChildProcessError` when "there are no matching children that could be waited for" ([os documentation](https://docs.python.org/3.13/library/os.html#os.waitpid)). So `children left: none` is a check, not a hope. Every snippet that starts a process ends with this check, or with a stronger one.

The same experiment with a real shell, run once on the machine that wrote this lesson inside an empty scratch folder (`[run here]`, not one of the checked snippets, because it starts `/bin/sh`): `subprocess.run("wc -c " + name, shell=True, capture_output=True, text=True)` printed

```text
returncode: 0
stdout: '0 total\n'
stderr: 'wc: report: No such file or directory\nwc: 1: No such file or directory\n'
files: ['INJECTED', 'report 1; touch INJECTED']
```

and the list form `["wc", "-c", name]` printed `'6 report 1; touch INJECTED\n'` with no new file. Notice the return code 0: a shell reports the exit status of the LAST command it ran, here the successful `touch`. The failure of `wc` is visible only in stderr. A string command can hide a failure and add an effect at the same time.

**Picture.** Look first at the top row: the command string cut into word boxes. The boxes with diagonal stripes and the label "command 2 starts here" are the words the shell runs as a second command. The `;` between the groups is labelled "ends a command". Then look at the bottom row: four boxes, one per element of the argument list, labelled `argv[0]` to `argv[3]`; the whole file name sits in one box. Stripes carry the same information as the colour. Conclude: the string form lets a parser you did not write decide where your data ends; the list form decides it before any program starts.

![Top: the string 'show report 1; touch INJECTED' cut into five word boxes, with the semicolon ending command one and the striped boxes touch and INJECTED forming command two. Bottom: four argv boxes, the last holding the whole file name.](../../figures/H003_argv_vs_shell.png)

**Common mistake.** Making a list by splitting a string at spaces, in the belief that "a list is safe". The list is safe only if its elements are the intended arguments.

<!-- run:H003-02 -->
```python
name = "report 1; touch INJECTED"
line = "show " + name
print("line.split():", line.split())
print("number of elements:", len(line.split()), "| the file name survived as one element:", name in line.split())
```
<!-- out:H003-02 -->
```text
line.split(): ['show', 'report', '1;', 'touch', 'INJECTED']
number of elements: 5 | the file name survived as one element: False
```

`str.split()` with no argument cuts at every run of whitespace. The 24-character name became four pieces, `'report'`, `'1;'`, `'touch'` and `'INJECTED'`, so the list has 5 elements instead of 2, and the program would look for files that do not exist. How to notice: count the elements and compare with the number of arguments you meant (here 2: `show` and one name). The repair: build the list from the pieces you already have, `["show", name]`, and never re-parse a string that you glued together.

#### Idea 3: `subprocess.run`, one argument at a time

`subprocess.run(args, ...)` starts a child, waits for it to end, and returns a `CompletedProcess` object with the fields `args`, `returncode`, `stdout` and `stderr`. Each keyword argument changes one thing. The documentation sentences for each (all from the [subprocess documentation](https://docs.python.org/3.13/library/subprocess.html)):

- `capture_output=True`: "If *capture_output* is true, stdout and stderr will be captured. When used, the internal Popen object is automatically created with *stdout* and *stderr* both set to PIPE."
- `text=True`: "file objects for stdin, stdout and stderr are opened in text mode using the specified *encoding* and *errors* or the io.TextIOWrapper default. [...] By default, file objects are opened in binary mode."
- `check=True`: "If *check* is true, and the process exits with a non-zero exit code, a CalledProcessError exception will be raised."
- `timeout=`: "If the timeout expires, the child process will be killed and waited for. The TimeoutExpired exception will be re-raised after the child process has terminated."

A **pipe**, defined in the original text above, is the kernel's one-way byte channel. `PIPE` asks `subprocess` to create one pipe per captured stream: the child writes into one end, and the parent reads from the other.

**Say it aloud.** `subprocess.run(args, capture_output=True, text=True, timeout=1.0, check=True)`: "subprocess dot run of args, capture output true, text true, timeout one point zero, check true." By meaning: "start the program; collect its output and its errors through two pipes; decode both to strings; if it runs longer than about one second, kill it and raise; if it ends with a nonzero status, raise." Do not say "timeout=1.0 means the call returns after exactly one second". It means "stop waiting after about one second, then kill and reap", and killing and reaping take more time.

**How to think about it.**

1. *What does each argument change?* `capture_output` changes where streams 1 and 2 go (to pipes instead of your terminal). `text` changes the TYPE of the captured values (`str` instead of `bytes`). `check` changes what a nonzero status does (an exception instead of a number you must inspect). `timeout` adds a deadline.
2. *What stays the same?* The child still writes stdout through descriptor 1. It can inspect that descriptor: `os.isatty(1)` detects a terminal, and `os.fstat(1)` reports the resource type. Capture can therefore change buffering, formatting, or other program behaviour. Idea 4 shows Python buffering stdout differently when it goes to a pipe.
3. *What is the smallest example for each?* A child that prints one line (for capture and text), a child that exits with status 3 (for check), a child that sleeps 10 seconds (for timeout). The snippet uses exactly these.
4. *What breaks?* `text=True` with output that is not valid text in the chosen encoding; the section "Keep bytes until a consumer chooses an encoding", idea 1 (snippet H003-10), shows that case. And `timeout` with a child that started its own children: section "Hold identity" shows that `run` kills the direct child only.

**In Python, line by line.**

<!-- run:H003-03 -->
```python
import os
import subprocess
import sys

PY = sys.executable          # the Python running this file; the only program these examples start
say = "print('hello from the child')"

# (a) No capture: the child inherits this program's stdout and writes there directly.
print("(a) before the child", flush=True)
a = subprocess.run([PY, "-c", say])
print("(a) returncode:", a.returncode, "| stdout attribute:", a.stdout)

# (b) capture_output=True: stdout and stderr each go into a pipe; run() collects bytes.
b = subprocess.run([PY, "-c", say], capture_output=True)
print("(b) stdout:", repr(b.stdout), "| type:", type(b.stdout).__name__)

# (c) text=True: the same bytes, decoded to str (newlines become '\n').
c = subprocess.run([PY, "-c", say], capture_output=True, text=True)
print("(c) stdout:", repr(c.stdout), "| type:", type(c.stdout).__name__)

# (d) check=True: a nonzero exit status becomes an exception.
try:
    subprocess.run([PY, "-c", "import sys; sys.exit(3)"], check=True)
except subprocess.CalledProcessError as e:
    print("(d)", type(e).__name__, "| returncode:", e.returncode)

# (e) timeout=1.0: run() waits at most about 1.0 s, then kills the child and raises.
slow = "import sys, time; print('started', flush=True); time.sleep(10)"
try:
    subprocess.run([PY, "-c", slow], capture_output=True, text=True, timeout=1.0)
except subprocess.TimeoutExpired as e:
    print("(e)", type(e).__name__, "| timeout:", e.timeout)
    print("(e) output so far:", repr(e.output), "| type:", type(e.output).__name__)

try:
    os.waitpid(-1, os.WNOHANG)          # a child left over? ChildProcessError means there is none
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-03 -->
```text
(a) before the child
hello from the child
(a) returncode: 0 | stdout attribute: None
(b) stdout: b'hello from the child\n' | type: bytes
(c) stdout: 'hello from the child\n' | type: str
(d) CalledProcessError | returncode: 3
(e) TimeoutExpired | timeout: 1.0
(e) output so far: b'started\n' | type: bytes
children left: none
```

1. `PY = sys.executable` stores the interpreter's path. `say` holds a one-line child program.
2. Part (a): `print(..., flush=True)` writes the parent's line and pushes it out at once; without `flush`, Python might hold it in its buffer and print it after the child's line. `subprocess.run([PY, "-c", say])` captures nothing, so the child writes straight into the parent's own stdout: `hello from the child` appears between the parent's lines. `a.stdout` is `None`: nothing was captured, so there is nothing to return.
3. Part (b): with `capture_output=True` the child's line goes into a pipe. `b.stdout` holds `b'hello from the child\n'`, of type `bytes`. Say: "bytes: hello from the child, backslash n."
4. Part (c): `text=True` decodes the same bytes. `c.stdout` is the `str` `'hello from the child\n'`.
5. Part (d): the child runs `sys.exit(3)`. With `check=True`, `run` raises `CalledProcessError`; the handler prints its type and `e.returncode`, which is 3.
6. Part (e): the child prints `started`, flushes, and sleeps 10 seconds. After about 1.0 second, `run` kills it, waits for it, and raises `TimeoutExpired`. `e.timeout` is `1.0`. `e.output` holds what was captured before the kill: `b'started\n'`, of type `bytes`, even though the call said `text=True`.
7. The final check prints `children left: none`: the killed child was reaped by `run`.

**Common mistake.** Treating `e.output` of a `TimeoutExpired` as a `str` because the call said `text=True`. The output above shows `type: bytes`. The documentation says so: the attribute "is always bytes when any output was captured regardless of the `text=True` setting. It may remain `None` instead of `b''` when no output was observed." Code such as `e.output.splitlines()` followed by a comparison with a `str` fails silently (a `bytes` never equals a `str`), and `"x" in e.output` raises `TypeError`. How to notice: print `type(e.output)`. The repair: `partial = (e.output or b"").decode("utf-8", errors="replace")`, which handles `None`, decodes, and states the error policy.

#### Idea 4: three streams and one exit status

Processes normally receive three standard streams through **file descriptors**: small integers that name open resources (defined in the original list above). Descriptor 0 is **standard input** (stdin), 1 is **standard output** (stdout), 2 is **standard error** (stderr). The launcher must arrange them; any of these descriptors can instead be closed, including across exec. When the process ends, it leaves one small integer, the **exit status**, for its parent. By convention 0 means "succeeded" and any other value means "failed in some way"; the program decides what each value means.

**Say it aloud.** `returncode == 3`: "return code equals three." By meaning: "the direct child ended normally and reported status three." `stderr=subprocess.STDOUT`: "standard error equals subprocess dot STDOUT". By meaning: "send stream 2 into the same pipe as stream 1." Do not say "stderr is for errors, so a nonzero status means stderr has text". They are independent: the snippet's child writes a warning to stderr and could still exit 0; another child could exit 1 and write nothing.

**How to think about it.**

1. *How many separate results does one run produce?* Four: the stdout bytes, the stderr bytes, the exit status, and the effects on the world (files written). Each needs its own check.
2. *Who decides the order of the bytes?* Within one stream, the order of the writes. Across two streams, nobody records a common order (the original section "Keep bytes" says this). When you merge them into one pipe, buffering inside the child decides what arrives first.
3. *How big is the exit status?* One byte. The exit(3) manual page says "the least significant byte of status (i.e., status & 0xFF) is returned to the parent" ([exit(3)](https://man7.org/linux/man-pages/man3/exit.3.html)).

**By hand, every step.** Compute what the parent sees for `sys.exit(259)`.

1. Write 259 in powers of two: 259 = 256 + 2 + 1. (Place value in base two.)
2. In binary, 259 is `1 0000 0011`: nine bits. (256 is bit 8; 2 is bit 1; 1 is bit 0.)
3. `& 0xFF` keeps bits 0 to 7 and clears the rest. (0xFF is `1111 1111`, eight ones.)
4. Bit 8 is cleared. What remains is `0000 0011`. (Definition of bitwise and.)
5. `0000 0011` is 2 + 1 = 3. The parent sees 3.
6. The same steps for 256: binary `1 0000 0000`; keeping bits 0 to 7 leaves `0000 0000`, which is 0. A program that "fails with status 256" looks successful.
7. Check by a different route: the remainder of 259 divided by 256 is 259 − 256 = 3, and of 256 divided by 256 is 0. Taking the low byte is the same as taking the remainder modulo 256 for nonnegative numbers. The snippet prints both cases.

**In Python, line by line.**

<!-- run:H003-04 -->
```python
import os
import subprocess
import sys

child = """
import sys
data = sys.stdin.read()                      # stream 0: read everything the parent sends
sys.stdout.write("out: got " + str(len(data)) + " characters\\n")   # stream 1
sys.stderr.write("err: something worth a warning\\n")             # stream 2
sys.exit(3)                                  # the exit status
"""
done = subprocess.run([sys.executable, "-c", child], input="abc\n",
                      capture_output=True, text=True)
print("returncode:", done.returncode)
print("stdout:", repr(done.stdout))
print("stderr:", repr(done.stderr))

# Merge stream 2 into stream 1: one pipe, one string, no way left to tell them apart.
merged = subprocess.run([sys.executable, "-c", child], input="abc\n",
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print("merged stdout:", repr(merged.stdout), "| stderr:", merged.stderr)

# The exit status is one byte: the parent sees the value modulo 256.
for code in (0, 3, 255, 256, 259):
    r = subprocess.run([sys.executable, "-c", f"import sys; sys.exit({code})"])
    print("child calls sys.exit(" + str(code) + ") -> parent sees", r.returncode)

try:
    os.waitpid(-1, os.WNOHANG)          # a child left over? ChildProcessError means there is none
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-04 -->
```text
returncode: 3
stdout: 'out: got 4 characters\n'
stderr: 'err: something worth a warning\n'
merged stdout: 'err: something worth a warning\nout: got 4 characters\n' | stderr: None
child calls sys.exit(0) -> parent sees 0
child calls sys.exit(3) -> parent sees 3
child calls sys.exit(255) -> parent sees 255
child calls sys.exit(256) -> parent sees 0
child calls sys.exit(259) -> parent sees 3
children left: none
```

1. `child` is a five-line program. It reads all of stdin with `sys.stdin.read()`, writes one line to stdout, one line to stderr, and calls `sys.exit(3)`.
2. `subprocess.run(..., input="abc\n", capture_output=True, text=True)` sends the four characters `a`, `b`, `c`, newline to the child's stdin, then closes it, so the child's `read()` ends. The child reports `got 4 characters`.
3. The three printed lines show three separate results: `returncode: 3`, the stdout string and the stderr string.
4. The second call uses `stdout=subprocess.PIPE, stderr=subprocess.STDOUT`: one pipe for both streams. Now `merged.stdout` holds both lines and `merged.stderr` is `None`. Look at the order: the stderr line comes FIRST, although the child wrote its stdout line first. The reason is buffering in the child: "When interactive, the `stdout` stream is line-buffered. Otherwise, it is block-buffered like regular text files. The `stderr` stream is line-buffered in both cases" ([sys documentation](https://docs.python.org/3.13/library/sys.html#sys.stdout)). A pipe is not interactive, so the stdout line waited in the child's buffer until exit, while the stderr line went out at once.
5. The loop runs five children that exit with 0, 3, 255, 256 and 259, and prints what the parent sees: 0, 3, 255, 0, 3. These are the numbers from the trace by hand.

**Why a researcher cares.** Evaluation code for language models runs generated programs and test scripts as child processes and grades them by exit status and output. Chapter 58 uses a helper for trusted, chapter-authored fixtures, which captures output, sets a timeout and ends the process group; its contract excludes model-generated or untrusted code ([tutorial/58_building_evals_from_scratch.md](../../../tutorial/58_building_evals_from_scratch.md), the section on executing code; the helper is `trusted_subprocess` in [code/evals/scorers.py](../../../code/evals/scorers.py), line 84). If the grader reads only stdout, a crash that prints a plausible answer before failing counts as correct; if it treats status 256 as failure, it never sees one, because the parent receives 0. Score each of the four results separately.

#### Idea 5: the environment and the starting directory

The **trusted computing base** (TCB) is the hardware, firmware and software on which enforcement of a security policy depends. For example, a filesystem boundary must trust the kernel and its configuration to deny forbidden opens. This runner also assumes its Python code, selected programs and callbacks behave as specified; it trusts filesystem actors not to replace its inputs maliciously. Those assumptions do not establish confinement. This is the term used in exercise 12 ([NIST glossary](https://csrc.nist.gov/glossary/term/trusted_computing_base), checked 2026-12-08).

The **environment** is a list of `NAME=value` strings that a process receives when it starts. Python shows it as the mapping `os.environ`. If you pass no `env=` argument, the child inherits a copy of the parent's environment, including any secret stored there. If you pass a mapping, that mapping replaces it. The **working directory** is the folder against which relative names such as `notes.txt` are resolved; `cwd=` chooses it for the child.

**Say it aloud.** `env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}`: "env is the dictionary with PATH mapped to slash usr slash bin colon slash bin, and LC underscore ALL mapped to C." By meaning: "the child starts with exactly these two variables and no others from us." Read `target.is_relative_to(root)` as "target is relative to root": "the resolved starting folder lies inside the workspace folder". Do not say "the child is confined to the workspace". The check chooses where the child starts; it does not limit where it can go.

**How to think about it.**

1. *What is inherited when I say nothing?* Everything in the parent's environment. The original text's runner avoids this by defaulting to `PATH` and `LC_ALL` only. Lesson 004 relies on the same idea: the API key of the parent must not reach a tool's child process.
2. *Can the child add variables of its own?* Yes. A Python child may set `LC_CTYPE` itself: when `LC_ALL` is not set and the locale is the plain `C` locale, "the `LC_CTYPE` environment variable will also be set accordingly in the current process environment before the Python runtime is initialized" ([PYTHONCOERCECLOCALE](https://docs.python.org/3.13/using/cmdline.html#envvar-PYTHONCOERCECLOCALE)). So "what the child reports" and "what the parent passed" are two different observations.
3. *What does resolving a path do?* `Path.resolve()` follows symbolic links and removes `..`, giving the real location. A **symbolic link** (symlink) is a file that points to another path. Comparing the resolved path with the workspace rejects a link that leads outside.
4. *What does it not do?* It does not stop the program from opening `/any/absolute/path` after it starts.

**In Python, line by line.**

<!-- run:H003-05 -->
```python
import os
import subprocess
import sys
from pathlib import Path

os.environ["DEMO_API_KEY"] = "not-a-real-key"     # pretend the parent holds a credential
show = "import os; print(sorted(os.environ))"
has_key = "import os; print('DEMO_API_KEY' in os.environ)"

inherited = subprocess.run([sys.executable, "-c", has_key], capture_output=True, text=True).stdout.strip()
print("env not given: the child sees DEMO_API_KEY:", inherited)
explicit = subprocess.run([sys.executable, "-c", show], env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                          capture_output=True, text=True).stdout.strip()
print("env={'PATH': ..., 'LC_ALL': 'C'}:     ", explicit)
empty = subprocess.run([sys.executable, "-c", show], env={}, capture_output=True, text=True).stdout.strip()
print("env={} (empty mapping):             ", empty, "<- added by the child Python itself")

# The starting directory: a workspace, a sibling folder, and a symlink pointing out of the workspace.
Path("workspace").mkdir()
Path("sibling").mkdir()
Path("sibling/private.txt").write_text("outside the workspace\n")
Path("workspace/link").symlink_to(Path("..") / "sibling")
root = Path("workspace").resolve()
for cwd in (".", "link"):
    target = (root / cwd).resolve()
    print(f"cwd {cwd!r:7} resolves inside the workspace: {target.is_relative_to(root)}")

# An accepted cwd does not confine the program: it can still open an absolute path outside.
outside = str(Path("sibling/private.txt").resolve())
reader = "import sys; print(open(sys.argv[1]).read().strip())"
done = subprocess.run([sys.executable, "-c", reader, outside], cwd=root, capture_output=True, text=True)
print("child started in the workspace read:", repr(done.stdout.strip()))
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-05 -->
```text
env not given: the child sees DEMO_API_KEY: True
env={'PATH': ..., 'LC_ALL': 'C'}:      ['LC_ALL', 'PATH']
env={} (empty mapping):              ['LC_CTYPE'] <- added by the child Python itself
cwd '.'     resolves inside the workspace: True
cwd 'link'  resolves inside the workspace: False
child started in the workspace read: 'outside the workspace'
children left: none
```

1. `os.environ["DEMO_API_KEY"] = "not-a-real-key"` puts a pretend credential into the parent's environment.
2. The first child is started with no `env=`. It prints whether `DEMO_API_KEY` is in its environment: `True`. The secret was inherited.
3. The second child gets `env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}` and prints all its variable names: exactly `['LC_ALL', 'PATH']`.
4. The third child gets `env={}`. It prints `['LC_CTYPE']`: a variable we did not pass. The child Python added it during start-up, as the documentation quoted above says.
5. The `Path(...).mkdir()` lines build a workspace folder, a sibling folder with a file, and a symlink `workspace/link` that points to `../sibling`.
6. The loop resolves two candidate starting folders. `.` resolves to the workspace itself: inside, `True`. `link` resolves to the sibling: inside, `False`. This is the rejection the original text describes.
7. The last child starts with `cwd=root`, an accepted folder, and is given the absolute path of the sibling's file. It reads it. Accepted starting folder, unrestricted reach.

**Common mistake.** Passing `env={"PATH": ...}` to fix one variable and forgetting that this REPLACES the whole environment, or the opposite: passing nothing and forgetting that this INHERITS everything, secrets included. The snippet shows both outcomes. The repair is to decide on purpose: build the child's mapping from an allow-list of names, as the runner does.

## Derive the pipe deadlock before fixing it

Suppose the parent first reads stdout to EOF, then reads stderr. The child writes enough stderr to fill that pipe before it finishes stdout. The child blocks waiting for stderr space. The parent blocks waiting for stdout EOF. The child cannot close stdout because it has not progressed past its blocked stderr write. Both are waiting on progress that their chosen order prevents.

Feeding all stdin before reading output creates another cycle. The parent can block writing a large input while the child blocks writing a response. Neither drains the pipe the other needs. Small examples may fit in kernel buffers and conceal both defects. A passing “echo hello” cannot establish correct handling of full pipes.

The runner uses `selectors.DefaultSelector` to wait for whichever registered endpoint is ready. It registers stdout and stderr for read events and stdin for write events while input remains. Each registration stores a label identifying the stream. A returned selection key supplies its file object and that label; an event mask identifies the readiness kind.

The parent endpoints are nonblocking. A write advances by the actual byte count returned, preserving the remaining suffix for a later event. A read appends the actual bytes received. `BlockingIOError` means readiness did not yield immediate progress by the time the operation was attempted; the loop retries on a later readiness event. A zero-length read on these pipes reports EOF, after queued bytes are drained and all writers are closed. `BrokenPipeError` on stdin means its readers closed; the runner closes its write endpoint and continues observing the command's outputs and status.

The child endpoints remain ordinary streams. Nonblocking mode on the parent's pipe end is not an instruction to the program to use an asynchronous API. The OS and program retain their own buffering behavior. A program may delay output until it flushes; readiness cannot reveal bytes still sitting in its user-space buffer.

### Step by step: a pipe holds a fixed number of bytes, and a fixed reading order can stop both processes

Three ideas: a pipe has a capacity and a full pipe makes the writer wait; the deadlock as a trace; and the repair, reading both pipes as data arrives.

#### Idea 1: a pipe is a box of fixed size between two processes

**Say it aloud.** `r, w = os.pipe()`: "r comma w equals os dot pipe." By meaning: "ask the kernel for a new pipe; r is the descriptor of its read end and w of its write end." `os.write(w, chunk)` returns a number: say "os dot write to w of chunk returns the count of bytes the kernel accepted", not "writes chunk". The count can be smaller than the chunk.

**How to think about it.**

1. *What kind of object is a pipe?* A queue of bytes inside the kernel, with a fixed capacity. The pipe(7) manual page: "A pipe has a limited capacity. If the pipe is full, then a write(2) will block or fail, depending on whether the O_NONBLOCK flag is set", and "Since Linux 2.6.11, the pipe capacity is 16 pages (i.e., 65,536 bytes in a system with a page size of 4096 bytes)" ([pipe(7)](https://man7.org/linux/man-pages/man7/pipe.7.html)).
2. *What does "block" mean?* The process is put to sleep inside the call until the call can make progress. Its code does not continue to the next line.
3. *How does a reader learn that no more data will come?* When every write end is closed and the queue is empty, "an attempt to read(2) from the pipe will see end-of-file (read(2) will return 0)". In Python, `os.read` then returns `b''` ([os.read](https://docs.python.org/3.13/library/os.html#os.read): "If the end of the file referred to by *fd* has been reached, an empty bytes object is returned").
4. *What is the smallest experiment?* Keep both ends in one process, make the write end non-blocking so that a full pipe raises `BlockingIOError` instead of sleeping forever, and write until it raises.

**In Python, line by line.**

<!-- run:H003-06 -->
```python
import fcntl
import os
import select

r, w = os.pipe()                       # r: read end, w: write end, both in this one process
print("capacity reported by the kernel:", fcntl.fcntl(w, fcntl.F_GETPIPE_SZ), "bytes")
print("PIPE_BUF, the largest all-or-nothing write:", select.PIPE_BUF, "bytes")

os.set_blocking(w, False)              # a full pipe now raises instead of waiting forever
total = 0
chunk = b"x" * 4096
while True:
    try:
        total += os.write(w, chunk)    # os.write returns how many bytes it accepted
    except BlockingIOError:
        break
print("bytes accepted before the pipe was full:", total)

first = os.read(r, 10)                 # reading makes room again
print("read back:", first, "| room made:", len(first))
try:
    os.write(w, b"y" * 4096)
except BlockingIOError as e:
    print("a 4096-byte write still does not fit:", type(e).__name__)
more = os.read(r, 65536)
print("after draining", len(more), "more bytes, a write succeeds:", os.write(w, b"y" * 4096))
os.close(w)
rest = b""
while True:
    piece = os.read(r, 65536)
    if piece == b"":                   # empty bytes: every write end is closed and the pipe is empty
        break
    rest += piece
print("last piece size:", len(rest), "| then os.read returned b'' (end of file)")
os.close(r)
```
<!-- out:H003-06 -->
```text
capacity reported by the kernel: 65536 bytes
PIPE_BUF, the largest all-or-nothing write: 4096 bytes
bytes accepted before the pipe was full: 65536
read back: b'xxxxxxxxxx' | room made: 10
a 4096-byte write still does not fit: BlockingIOError
after draining 65526 more bytes, a write succeeds: 4096
last piece size: 4096 | then os.read returned b'' (end of file)
```

1. `os.pipe()` returns two descriptors. `fcntl.fcntl(w, fcntl.F_GETPIPE_SZ)` asks the kernel for this pipe's capacity: 65536 bytes. The pipe(7) page says the capacity "can be queried and set using the fcntl(2) F_GETPIPE_SZ and F_SETPIPE_SZ operations".
2. `select.PIPE_BUF` is 4096: the pipe(7) page says "(On Linux, PIPE_BUF is 4096 bytes.)" Writes of at most that size are all-or-nothing.
3. `os.set_blocking(w, False)` sets the non-blocking flag on the write end ([os.set_blocking](https://docs.python.org/3.13/library/os.html#os.set_blocking)).
4. The `while True` loop writes 4096-byte chunks and adds the accepted counts. After 16 chunks the pipe is full; the 17th write raises `BlockingIOError` and the loop ends. Total: 65536, the capacity.
5. `os.read(r, 10)` takes 10 bytes out. Then a 4096-byte write STILL fails. The reason is the all-or-nothing rule for small writes: with the non-blocking flag and n at most PIPE_BUF, "If there is room to write n bytes to the pipe, then write(2) succeeds immediately, writing all n bytes; otherwise write(2) fails, with errno set to EAGAIN." Ten bytes of room is not room for 4096.
6. Reading the remaining 65526 bytes empties the pipe; now a 4096-byte write is accepted.
7. `os.close(w)` closes the only write end. The loop reads the last 4096 bytes and then gets `b''`: end of file.

**A partial stdin write, traced.** The original paragraph says to advance by the returned byte count. An **offset** is the index of the next byte still to send; it is also the count already accepted. `data[offset:]` selects that unsent suffix. If `os.write(fd, data[offset:])` returns `k`, use `offset += k`. Keep the offset unchanged if the nonblocking call raises `BlockingIOError`.

**Say it aloud.** "Offer the suffix starting at offset; advance by the count accepted." Do not say "advance by the count offered": that would skip bytes after a partial write.

**By hand, every step.** Use `b"ABCDEFGH"` and model successive write results of three bytes, would-block, two bytes and three bytes. These are chosen results for tracing the offset, not measured Linux writes. On a Linux nonblocking pipe an eight-byte write is at most `PIPE_BUF` and is all-or-nothing; partial writes are possible when the request exceeds `PIPE_BUF` ([pipe(7)](https://man7.org/linux/man-pages/man7/pipe.7.html), checked 2026-12-09). The small model keeps the suffix visible.

| readiness event | offset before | suffix offered | result | offset after | suffix for the next event |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | `ABCDEFGH` | accepts `ABC`: 3 bytes | 0 + 3 = 3 | `DEFGH` |
| 2 | 3 | `DEFGH` | would block: no bytes accepted | 3 | `DEFGH` |
| 3 | 3 | `DEFGH` | accepts `DE`: 2 bytes | 3 + 2 = 5 | `FGH` |
| 4 | 5 | `FGH` | accepts `FGH`: 3 bytes | 5 + 3 = 8 | empty |

At the last row, the offset equals the input length. Unregister stdin's write event and close the parent's write end; the child sees EOF after draining accepted bytes. A `BrokenPipeError` instead means no reader remains, so close the endpoint and record early closure without claiming the unsent suffix was delivered. Even a full accepted count does not prove the child read or used those bytes. Check by another route: concatenate the accepted prefixes, `ABC` + `DE` + `FGH`, to recover the input without a gap or duplicate.

**In Python, line by line.** This counter model starts no child and makes no system calls. It applies the offset rule to the chosen results.

<!-- run:H003-23 -->
```python
data = b"ABCDEFGH"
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
```
<!-- out:H003-23 -->
```text
event | offered | accepted | offset after | next suffix
1 | b'ABCDEFGH' | 3 | 3 | b'DEFGH'
2 | b'DEFGH' | would block | 3 | b'DEFGH'
3 | b'DEFGH' | 2 | 5 | b'FGH'
4 | b'FGH' | 3 | 8 | b''
accepted bytes reconstruct input: True
model accepted all input: True
```

1. `data` holds the whole input; `offset` starts at zero. `accepted_parts` records only the prefixes accepted by the model.
2. Each event forms `suffix` from the current offset. `None` stands for a would-block result, so `continue` leaves the offset unchanged.
3. A positive count appends `suffix[:accepted]` and increases the offset by that count. The next printed suffix starts at the updated index.
4. The two final comparisons independently check byte reconstruction and the total accepted count. Neither comparison establishes child consumption.

#### Idea 2: the deadlock as a trace

A **deadlock** is a state in which two or more parties each wait for an event that only another waiting party can cause, so no party ever moves. The original text derives one in words. Here it is as a table, with a tiny pipe of capacity 4 bytes so that every step fits on the page. The child writes 6 bytes to stderr, then 1 byte to stdout, then exits. The parent reads stdout until end of file and only then reads stderr.

**Say it aloud.** "The parent is blocked on stdout end of file; the child is blocked on stderr room." By meaning: "each one waits for something only the other can do." Do not say "the child hung" or "the program is slow". Neither process is slow: both are asleep, each inside one system call, and they will sleep forever.

**How to think about it.**

1. *What is each party waiting for?* Write it as "A waits for event E, and only B can cause E". The parent waits for end of file on stdout; only the child can cause it (by exiting or closing stdout). The child waits for room in stderr; only the parent can cause it (by reading stderr).
2. *Is there a cycle?* Parent waits on child, child waits on parent: yes. A cycle of waits with no timeout is a deadlock.
3. *Why do small tests pass?* If everything the child writes to stderr fits in the pipe, the child never waits, finishes stdout, exits, and the wrong order works. The first trace below shows it.
4. *What would break the cycle?* Any of: the parent reads stderr while waiting for stdout; the pipe were bigger than the output (never guaranteed); a timeout ends the wait (it ends the wait, not the cause).

**By hand, every step.** Capacity 4, stderr bytes 6. State: (bytes in stdout pipe, bytes in stderr pipe). Each step, the child acts first, then the parent. Rules: (C1) the child writes one byte if its current pipe has room; (C2) otherwise it blocks; (P1) the parent reads one byte from stdout if there is one; (P2) otherwise, if stdout has not reached end of file, it blocks.

| step | state before (out, err) | child event | rule | parent event | rule | state after (out, err) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | (0, 0) | writes 1 to err | C1 | stdout empty: waits | P2 | (0, 1) |
| 2 | (0, 1) | writes 1 to err | C1 | waits | P2 | (0, 2) |
| 3 | (0, 2) | writes 1 to err | C1 | waits | P2 | (0, 3) |
| 4 | (0, 3) | writes 1 to err | C1 | waits | P2 | (0, 4) |
| 5 | (0, 4) | err full: BLOCKED | C2 | still waits: BLOCKED | P2 | (0, 4) |

At step 5 both are blocked and the state no longer changes: deadlock. The child still owes 2 stderr bytes and 1 stdout byte. Check by a different route: count capacity. The child must place 6 bytes in a pipe that holds 4 and that nobody reads, so it must block when 4 + 1 = 5 bytes have been attempted, at step 5. The same count with 3 stderr bytes gives no block (3 is at most 4), which is the passing small test.

The program below prints the same table. It is a simulation: plain Python variables stand for the pipes, so you can watch every step. The next snippet then produces the real thing with real processes.

<!-- run:H003-07 -->
```python
CAPACITY = 4                                   # a tiny pipe, so that the table stays short

def simulate(policy, err_bytes):
    """Child: write err_bytes bytes to stderr, then 1 byte to stdout, then exit.
    Parent 'stdout-first': read stdout until end of file, only then stderr.
    Parent 'either': read from whichever pipe holds data."""
    pipe = {"out": 0, "err": 0}                # bytes waiting in each pipe
    todo = [[name, count] for name, count in (("err", err_bytes), ("out", 1)) if count > 0]
                                               # the child's remaining writes, in order
    exited = False
    print(f"policy {policy!r}, stderr bytes {err_bytes}, pipe capacity {CAPACITY}")
    print("step | child does                | parent does                | in stdout | in stderr")
    for step in range(1, 50):
        # The child moves first: write one byte if there is room, block if not, exit when done.
        if todo:
            name = todo[0][0]
            if pipe[name] < CAPACITY:
                pipe[name] += 1
                todo[0][1] -= 1
                if todo[0][1] == 0:
                    todo.pop(0)
                child = f"writes 1 byte to {name}"
            else:
                child = f"BLOCKED: {name} pipe full"
        elif not exited:
            exited, child = True, "exits, closing both pipes"
        else:
            child = "(has exited)"
        # Then the parent: which pipes may it read now?
        stdout_done = exited and pipe["out"] == 0          # end of file on stdout
        if policy == "stdout-first":
            allowed = ["err"] if stdout_done else ["out"]
        else:
            allowed = ["out", "err"]
        parent = None
        for name in allowed:
            if pipe[name] > 0:
                pipe[name] -= 1
                parent = f"reads 1 byte from {name}"
                break
        if parent is None:
            parent = "end of file on both" if exited else "BLOCKED: waits on " + " or ".join(allowed)
        print(f"{step:4} | {child:25} | {parent:26} | {pipe['out']:9} | {pipe['err']:9}")
        if child.startswith("BLOCKED") and parent.startswith("BLOCKED"):
            print("-> both blocked, each waiting for the other: deadlock\n")
            return
        if parent == "end of file on both":
            print("-> finished\n")
            return

simulate("stdout-first", err_bytes=3)          # small output: the wrong order still finishes
simulate("stdout-first", err_bytes=6)          # more stderr than the pipe holds
simulate("either", err_bytes=6)                # the repair
```
<!-- out:H003-07 -->
```text
policy 'stdout-first', stderr bytes 3, pipe capacity 4
step | child does                | parent does                | in stdout | in stderr
   1 | writes 1 byte to err      | BLOCKED: waits on out      |         0 |         1
   2 | writes 1 byte to err      | BLOCKED: waits on out      |         0 |         2
   3 | writes 1 byte to err      | BLOCKED: waits on out      |         0 |         3
   4 | writes 1 byte to out      | reads 1 byte from out      |         0 |         3
   5 | exits, closing both pipes | reads 1 byte from err      |         0 |         2
   6 | (has exited)              | reads 1 byte from err      |         0 |         1
   7 | (has exited)              | reads 1 byte from err      |         0 |         0
   8 | (has exited)              | end of file on both        |         0 |         0
-> finished

policy 'stdout-first', stderr bytes 6, pipe capacity 4
step | child does                | parent does                | in stdout | in stderr
   1 | writes 1 byte to err      | BLOCKED: waits on out      |         0 |         1
   2 | writes 1 byte to err      | BLOCKED: waits on out      |         0 |         2
   3 | writes 1 byte to err      | BLOCKED: waits on out      |         0 |         3
   4 | writes 1 byte to err      | BLOCKED: waits on out      |         0 |         4
   5 | BLOCKED: err pipe full    | BLOCKED: waits on out      |         0 |         4
-> both blocked, each waiting for the other: deadlock

policy 'either', stderr bytes 6, pipe capacity 4
step | child does                | parent does                | in stdout | in stderr
   1 | writes 1 byte to err      | reads 1 byte from err      |         0 |         0
   2 | writes 1 byte to err      | reads 1 byte from err      |         0 |         0
   3 | writes 1 byte to err      | reads 1 byte from err      |         0 |         0
   4 | writes 1 byte to err      | reads 1 byte from err      |         0 |         0
   5 | writes 1 byte to err      | reads 1 byte from err      |         0 |         0
   6 | writes 1 byte to err      | reads 1 byte from err      |         0 |         0
   7 | writes 1 byte to out      | reads 1 byte from out      |         0 |         0
   8 | exits, closing both pipes | end of file on both        |         0 |         0
-> finished
```

1. `CAPACITY = 4` sets the size of each simulated pipe.
2. `pipe = {"out": 0, "err": 0}` holds the bytes waiting in each pipe. `todo` is the child's list of remaining writes: 6 (or 3) to `err`, then 1 to `out`; an entry with a count of 0 is left out by the `if count > 0` filter. Each entry is a small list so that its count can be decreased in place.
3. Inside the loop the child acts first. If `todo` is not empty and its current pipe has room (`pipe[name] < CAPACITY`), it adds one byte and decreases the remaining count (rule C1); otherwise it is blocked (C2). When `todo` is empty it exits once.
4. `stdout_done = exited and pipe["out"] == 0` is the definition of end of file: no writer left and nothing queued.
5. For the policy `"stdout-first"`, `allowed` is `["out"]` until `stdout_done`, then `["err"]`. For `"either"`, both pipes are allowed.
6. The parent reads one byte from the first allowed pipe that holds data; if none does, it is blocked (or finished, if the child has exited).
7. The row is printed. If both strings start with `BLOCKED`, the loop reports a deadlock and returns.
8. First run, 3 stderr bytes: the parent waits during steps 1 to 3, but the child never blocks, so everything finishes at step 8. Second run, 6 stderr bytes: rows 1 to 5 match the hand table, and step 5 is the deadlock. Third run, policy `"either"`: the parent drains stderr as it fills, and all 7 bytes pass through.

**Picture.** Look first at the left panel: the two striped boxes are the blocked processes. Follow the arrows clockwise: solid arrows mean "is blocked waiting for", dashed arrows mean "which can only happen when". The parent waits for the stdout pipe to reach end of file, which needs the child to finish; the child waits for room in the full stderr pipe, which needs the parent to read stderr. The arrows close a loop: that loop is the deadlock. The right panel has the same four boxes with no stripes and no loop: the parent reads whichever pipe has data, so both pipes keep draining.

![Left: parent blocked reading stdout, child blocked writing to a full stderr pipe holding 65536 of 65536 bytes, arrows forming a cycle. Right: the parent reads both pipes and the cycle is gone.](../../figures/H003_pipe_deadlock.png)

**The input/output wait cycle from exercise 3.**

**Say it aloud.** "The parent waits for room in stdin; the child waits for room in stdout." By meaning: each must read before the other can finish writing.

**How to think about it.** Use two simulated pipes, each with capacity four bytes. The parent must write six stdin bytes before it starts reading stdout. The child must write six stdout bytes before it starts reading stdin. Neither closes its endpoint. This is a chosen ordering, not a claim about real pipe capacities.

**By hand, every step.** State is `(queued stdin bytes, queued stdout bytes)`. Each round the parent tries one write, then the child tries one write. Rule W: a byte enters if its pipe has room; otherwise the writer blocks. Rule R: neither process reads until all six of its own writes finish.

| round | state before | parent event | child event | state after |
| --- | --- | --- | --- | --- |
| 1 | (0, 0) | writes byte 1 to stdin (W) | writes byte 1 to stdout (W) | (1, 1) |
| 2 | (1, 1) | writes byte 2 to stdin (W) | writes byte 2 to stdout (W) | (2, 2) |
| 3 | (2, 2) | writes byte 3 to stdin (W) | writes byte 3 to stdout (W) | (3, 3) |
| 4 | (3, 3) | writes byte 4 to stdin (W) | writes byte 4 to stdout (W) | (4, 4) |
| 5 | (4, 4) | byte 5 blocks: stdin full | byte 5 blocks: stdout full | (4, 4) |

Both still owe two writes, so rule R prevents either read. To free stdin the child must read; to free stdout the parent must read. The cycle now repeats without progress. Check independently by counting: each tries to place six bytes in an unread four-byte pipe, so neither can finish. `communicate(input=...)` coordinates input writes with output reads for a cooperating child; a bounded runner uses nonblocking writes and reads with readiness events. Draining stdout frees the child to finish its writes and begin reading stdin, which frees the parent. The notebook repeats this trace with counters you can change.

#### Idea 3: the real deadlock, ended by a timeout, then repaired with `communicate`

**Say it aloud.** `reader.join(timeout=1.0)`: "reader dot join, timeout one point zero." By meaning: "wait at most one second for the helper thread to finish, then continue either way." `p.communicate(timeout=10)`: "p dot communicate, timeout ten." By meaning: "send any input, read stdout and stderr at the same time until both reach end of file, wait for the child to exit, and give up after ten seconds."

**How to think about it.**

1. *How do we watch a hang without hanging?* We put the blocking read into a **thread**: a second line of execution inside the same process, created with the `threading` module. The thread can block forever; the main program waits for it at most one second and then looks at the evidence.
2. *What evidence shows the cycle?* Three observations: the stdout read is still waiting after 1.0 s; the child is in state `S` (sleeping) in `/proc/<pid>/stat`, a file the Linux kernel provides for each process, whose third field is "One of the following characters, indicating process state", with S meaning "Sleeping in an interruptible wait" ([proc_pid_stat(5)](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)); and the child has not exited.
3. *How do we end it without losing the evidence?* Kill the child first, so that it cannot write more, then read what the pipes hold. Killing closes the child's pipe ends, so the stdout read in the thread returns at end of file.
4. *What does `communicate` do differently?* The documentation of `Popen.wait` warns: "This will deadlock when using `stdout=PIPE` or `stderr=PIPE` and the child process generates enough output to a pipe such that it blocks waiting for the OS pipe buffer to accept more data. Use `Popen.communicate()` when using pipes to avoid that" ([subprocess documentation](https://docs.python.org/3.13/library/subprocess.html#subprocess.Popen.wait)). `communicate` reads both pipes as data arrives, which is the policy `"either"` of the simulation.

<!-- run:H003-08 -->
```python
import os
import subprocess
import sys
import threading

# The child writes 200000 bytes to stderr FIRST, then one short line to stdout.
child = "import sys; sys.stderr.write('e' * 200000); sys.stderr.flush(); print('done')"
p = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

# The wrong order: read stdout to end of file, and only then read stderr.
# The read runs in a helper thread so that the main program can stop waiting after 1.0 s.
box = {}
reader = threading.Thread(target=lambda: box.update(out=p.stdout.read()))
reader.start()
reader.join(timeout=1.0)
print("after 1.0 s, is the stdout read still waiting?", reader.is_alive())
with open(f"/proc/{p.pid}/stat") as f:
    state = f.read().rsplit(")", 1)[1].split()[0]
print("child state letter in /proc:", state, "(S = sleeping: blocked in its write to stderr)")
print("has the child exited?", p.poll() is not None)

# End it: kill first, so that the child cannot write more; the stdout read then sees end of file.
p.kill()
reader.join()
err = p.stderr.read()
p.wait()
print("returncode:", p.returncode, "| stdout bytes:", len(box["out"]), "| stderr bytes in the pipe:", len(err))

# The repair: communicate() reads both pipes at the same time until both reach end of file.
p = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
try:
    out, err = p.communicate(timeout=10)
except subprocess.TimeoutExpired:
    p.kill()
    p.communicate()                          # finish the pipes and reap before propagating
    raise
print("with communicate(): returncode", p.returncode, "| stdout", repr(out), "| stderr bytes", len(err))

try:
    os.waitpid(-1, os.WNOHANG)          # a child left over? ChildProcessError means there is none
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-08 -->
```text
after 1.0 s, is the stdout read still waiting? True
child state letter in /proc: S (S = sleeping: blocked in its write to stderr)
has the child exited? False
returncode: -9 | stdout bytes: 0 | stderr bytes in the pipe: 65536
with communicate(): returncode 0 | stdout b'done\n' | stderr bytes 200000
children left: none
```

1. `child` writes 200000 `e` characters to stderr, flushes, then prints `done` to stdout. 200000 is more than three times the pipe capacity of 65536.
2. `subprocess.Popen(...)` starts the child and returns at once, without waiting. Both streams go to pipes.
3. `box = {}` is a dictionary the thread will fill. `threading.Thread(target=...)` creates a thread whose job is `box.update(out=p.stdout.read())`: read stdout to end of file and store the result. `reader.start()` starts it.
4. `reader.join(timeout=1.0)` waits at most one second. `reader.is_alive()` is `True`: the read is still blocked.
5. In `/proc/<pid>/stat`, field 1 is the PID, field 2 is the executable name in parentheses, and field 3 is the state letter. The name can contain spaces or parentheses. `rsplit(")", 1)` cuts at the last closing parenthesis; `[1]` takes the suffix; `split()[0]` takes its first word, field 3. The `/proc` read prints `S`: the child sleeps inside its stderr write. `p.poll()` returns `None` while the child runs and its exit code after it ends. On POSIX it also reaps an exited child; it is not a status-only look. Here `p.poll() is not None` is `False`: it has not exited, so nothing was reaped. Both halves of the cycle are now observed.
6. `p.kill()` sends SIGKILL (section "Own interruption" explains signals). The child dies; its pipe ends close; the thread's read returns `b''`, and `reader.join()` returns.
7. `p.stderr.read()` collects what had fitted in the stderr pipe: 65536 bytes, the capacity. `p.wait()` reaps the child; `returncode` is `-9`, "terminated by signal 9".
8. The repair starts the same child again and calls `communicate(timeout=10)`. It returns `b'done\n'` and all 200000 stderr bytes, with return code 0. If its own timeout expires, the handler kills this single child, finishes communication to drain and reap it, then propagates the timeout. Practice 3 exercises that path. Descendant cleanup needs the group policy taught later.
9. `children left: none` confirms that both children were reaped.

**Common mistake.** Testing a command runner only with tiny outputs such as `echo hello`, seeing it pass, and concluding that its reading order is safe. The simulation's first run is that test: it finishes. The original text says it: "A passing 'echo hello' cannot establish correct handling of full pipes." How to notice: in a test, make the child write more than 65536 bytes to the stream you read SECOND. The repair: read both streams together, with `communicate` or with a selector loop as in the runner.

**Why a researcher cares.** Training and evaluation jobs write long logs to stderr (warnings, progress bars) and results to stdout. A driver script that reads one stream to the end before the other will run fine on small tests and then stop forever, with no error message, on the first full run that prints more than 64 KiB of warnings. Chapter 61 ([tutorial/61_eval_and_test_infrastructure.md](../../../tutorial/61_eval_and_test_infrastructure.md)) asks a runner to "enforce a process timeout" and to "retain partial attempts when the runner is killed"; the deadlock is one reason the timeout is needed, and the drained pipes are where the partial evidence lives.

## Prove the local capture bound

Let B be the per-stream capture quota, and let c be the bytes currently stored for one stream. Initially c=0. Require `0 ≤ c ≤ B`. The next read requests at most `min(65536, B−c+1)` bytes. Let k be the number actually returned. Append only `min(k,B−c)` bytes. Then

```text
c_new = c + min(k, B−c) ≤ c + (B−c) = B.
```

The stored count remains nonnegative, so induction preserves the bound. If k exceeds the remaining room, at least one excess byte was observed; set the stream's truncation flag and stop collection. Without the extra one-byte probe, reaching exactly B would leave ambiguity between an exactly sized stream and a longer one. With B=0, an empty stream may finish normally, while reading its first byte establishes overflow without storing it.

There are two buffers, so their persistent captured payload is at most 2B. One active read also has at most 65536 bytes of temporary data, plus Python objects and allocator overhead. This is not a total resident-memory bound. Kernel pipe buffers, interpreter objects, child memory, files, and network buffers are different resources. The parent also accepts a bounded input byte string; slicing chunks can create temporary allocations. State exactly what the proof counts.

The observed-byte counters count reads made by this parent. They do not count everything the program generated, everything left in pipes, or everything discarded after stopping. A truncation flag means quota overflow was observed. After a timeout, the flag might be false even though uncaptured output remains. Completeness needs separate state, not an inference from one flag.

### Step by step: the capture bound, as a trace and as an induction proof

This section has one formula, one proof by induction and one trick (the extra one-byte probe). Each is slowed down below.

#### Idea 1: reading the formulas aloud

**Say it aloud.**

- `0 ≤ c ≤ B`: "zero is less than or equal to c, which is less than or equal to B." By meaning: "the stored byte count for this stream is never negative and never above the quota."
- `min(65536, B−c+1)`: "the minimum of sixty-five thousand five hundred thirty-six and B minus c plus one." By meaning: "ask the kernel for the remaining room plus one byte, but never more than 64 KiB in one read." (1 KiB is 1024 bytes, so 64 KiB is 65536 bytes.)
- `min(k, B−c)`: "the minimum of k and B minus c." By meaning: "keep the bytes that fit in the remaining room and no more."
- `c_new = c + min(k, B−c) ≤ c + (B−c) = B`: "c new equals c plus the minimum of k and B minus c, which is at most c plus the quantity B minus c, which equals B." By meaning: "after appending, the stored count is still at most the quota." Do not read the `≤` in the middle as "equals": the minimum can be smaller than B − c.

**How to think about it.**

1. *What kind of objects are B, c and k?* Nonnegative whole numbers of bytes. B is fixed for the whole run. c changes after every read. k is the result of one read and is chosen by the kernel, not by us: anything from 0 up to the requested size.
2. *What is fixed and what varies?* B is fixed. The request size depends on c. The sequence of k values depends on timing and is not reproducible; the proof must hold for EVERY possible sequence.
3. *What would break the bound?* Appending `k` bytes instead of `min(k, B − c)`. Or a negative `B − c`, which the invariant forbids.
4. *What is the smallest example?* B = 0. The request is `min(65536, 0 − 0 + 1) = 1` byte. An empty stream returns k = 0: end of file, nothing stored, no truncation. A one-byte stream returns k = 1 > 0 = B − c: overflow is proven, and `min(1, 0) = 0` bytes are stored.
5. *What does the bound NOT say?* It counts the bytes stored in one capture buffer. It says nothing about memory used by Python objects, by the kernel, or by the child. The original text lists these.

#### Idea 2: the proof by induction, step by step

**What is to be shown.** For every number of reads n = 0, 1, 2, …, the stored count after n reads, written c_n, satisfies `0 ≤ c_n ≤ B`.

**What may be assumed.** (A1) B is a nonnegative integer. (A2) Each read returns k bytes with `0 ≤ k ≤ request`, where `request = min(65536, B − c + 1)`. (A3) Exactly `min(k, B − c)` bytes are appended. (A4) Collection stops at the first read that shows `k > B − c`.

**By hand, every step.** An induction proof has two parts: a base case (the claim holds at the start) and a step (if it holds after n reads, it holds after n + 1 reads).

1. Base case: before any read, c_0 = 0. (Definition: the buffer starts empty.)
2. `0 ≤ 0` is true and `0 ≤ B` is true by A1. So `0 ≤ c_0 ≤ B`. (The base case uses A1.)
3. Step: assume `0 ≤ c_n ≤ B` for some n. (The induction hypothesis.)
4. Then `B − c_n ≥ 0`. (Subtract c_n from both sides of `c_n ≤ B`.)
5. The next read returns some k with `k ≥ 0`. (A2.)
6. The appended count is `a = min(k, B − c_n)`. (A3.)
7. `a ≥ 0`, because both numbers inside the minimum are at least 0. (Steps 4 and 5; the minimum of two nonnegative numbers is nonnegative.)
8. `a ≤ B − c_n`, because a minimum is at most each of its arguments. (Definition of minimum.)
9. `c_{n+1} = c_n + a`. (The buffer grows by the appended count.)
10. Lower bound: `c_{n+1} = c_n + a ≥ 0 + 0 = 0`. (Steps 3 and 7: a sum of nonnegative numbers is nonnegative.)
11. Upper bound: `c_{n+1} = c_n + a ≤ c_n + (B − c_n) = B`. (Step 8: add c_n to both sides; then c_n − c_n = 0.)
12. So `0 ≤ c_{n+1} ≤ B`. By induction the claim holds for every n.

Where each hypothesis is used: A1 in step 2 and through step 4; A2 in step 5; A3 in step 6. A4 is not needed for the bound; it is needed for the *meaning* of the truncation flag. Drop A3 (append all k bytes) and the proof fails at step 8: with B = 5, c = 4 and k = 2, the buffer would hold 6 bytes.

#### Idea 3: why one extra byte is requested

**How to think about it.** Suppose the buffer is exactly full: c = B. If the runner asked for 0 more bytes, it could never tell "the stream had exactly B bytes" from "the stream had more". Asking for `B − c + 1 = 1` byte resolves it: a reply of 0 bytes (end of file) means "exactly B"; a reply of 1 byte means "more than B, overflow proven". The one extra byte is observed and counted but never stored.

**By hand, every step.** Trace B = 5 when the kernel delivers the six bytes in three fragments of 2. State: c (stored), seen (observed), truncated.

| read | state before (c, seen) | request = min(65536, 5 − c + 1) | event: k | rule | appended = min(k, 5 − c) | state after (c, seen, truncated) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | (0, 0) | 6 | 2 | k ≤ 5 − 0: keep all | 2 | (2, 2, False) |
| 2 | (2, 2) | 4 | 2 | k ≤ 5 − 2: keep all | 2 | (4, 4, False) |
| 3 | (4, 4) | 2 | 2 | k > 5 − 4 = 1: overflow | 1 | (5, 6, True) |

Collection stops after read 3. Stored 5, observed 6. Check by a different route: when the six bytes arrive in ONE read (request 6, k = 6), the rule gives appended `min(6, 5) = 5` and truncated True: the same final state (5, 6, True). The result does not depend on how the kernel fragments the stream, which is what the original worked example 2 claims.

Exercise 4 of the original, B = 8: before read 2, c = 6. Request = `min(65536, 8 − 6 + 1) = 3`. The read returns k = 3. Appended = `min(3, 8 − 6) = 2`. New c = 8. Observed rises by 3. Since 3 > 2, truncated becomes True.

**In Python, line by line.** The function applies the rule to a list of read results, prints one row per read, and checks the invariant with `assert` after every read. The last lines apply the same rule to a real pipe.

<!-- run:H003-09 -->
```python
import os

def capture(B, pieces):
    """Apply the runner's rule to a list of read results; print one row per read."""
    c, observed, truncated = 0, 0, False
    print(f"B={B}  | step | c before | request min(65536, B-c+1) | k | appended min(k, B-c) | c after | truncated")
    for step, piece in enumerate(pieces, start=1):
        request = min(65536, B - c + 1)
        data = piece[:request]               # a read never returns more than it was asked for
        k = len(data)
        appended = min(k, B - c)
        observed += k
        c_after = c + appended
        if k > B - c:
            truncated = True
        print(f"       | {step:4} | {c:8} | {request:25} | {k} | {appended:20} | {c_after:7} | {truncated}")
        assert 0 <= c_after <= B             # the invariant of the proof
        c = c_after
        if truncated:
            break
    print(f"       stored {c}, observed {observed}, truncated {truncated}")

capture(5, [b"xxxxxx"])                 # six bytes arrive in one read
capture(5, [b"xx", b"xx", b"xx"])       # the same six bytes in three fragments
capture(5, [b"xxxxx", b""])             # exactly five bytes, then end of file (b"")
capture(8, [b"xxxxxx", b"xxx"])         # exercise 4: c=6 before the second read, k=3
capture(0, [b""])                       # quota zero, empty stream: end of file at once
capture(0, [b"x"])                      # quota zero, one byte: overflow without storing it

# The same rule on a real pipe: write six bytes, close the writer, read with B=5.
r, w = os.pipe()
os.write(w, b"xxxxxx")
os.close(w)
B, c = 5, 0
data = os.read(r, min(65536, B - c + 1))
print("real pipe: asked for", min(65536, B - c + 1), "got", len(data), "-> keep", min(len(data), B - c),
      "| truncated:", len(data) > B - c)
os.close(r)
```
<!-- out:H003-09 -->
```text
B=5  | step | c before | request min(65536, B-c+1) | k | appended min(k, B-c) | c after | truncated
       |    1 |        0 |                         6 | 6 |                    5 |       5 | True
       stored 5, observed 6, truncated True
B=5  | step | c before | request min(65536, B-c+1) | k | appended min(k, B-c) | c after | truncated
       |    1 |        0 |                         6 | 2 |                    2 |       2 | False
       |    2 |        2 |                         4 | 2 |                    2 |       4 | False
       |    3 |        4 |                         2 | 2 |                    1 |       5 | True
       stored 5, observed 6, truncated True
B=5  | step | c before | request min(65536, B-c+1) | k | appended min(k, B-c) | c after | truncated
       |    1 |        0 |                         6 | 5 |                    5 |       5 | False
       |    2 |        5 |                         1 | 0 |                    0 |       5 | False
       stored 5, observed 5, truncated False
B=8  | step | c before | request min(65536, B-c+1) | k | appended min(k, B-c) | c after | truncated
       |    1 |        0 |                         9 | 6 |                    6 |       6 | False
       |    2 |        6 |                         3 | 3 |                    2 |       8 | True
       stored 8, observed 9, truncated True
B=0  | step | c before | request min(65536, B-c+1) | k | appended min(k, B-c) | c after | truncated
       |    1 |        0 |                         1 | 0 |                    0 |       0 | False
       stored 0, observed 0, truncated False
B=0  | step | c before | request min(65536, B-c+1) | k | appended min(k, B-c) | c after | truncated
       |    1 |        0 |                         1 | 1 |                    0 |       0 | True
       stored 0, observed 1, truncated True
real pipe: asked for 6 got 6 -> keep 5 | truncated: True
```

1. `capture(B, pieces)` takes the quota and a list of `bytes` objects, each standing for what one read returned. It starts with `c = 0`, `observed = 0`, `truncated = False`.
2. `request = min(65536, B - c + 1)` computes the request size.
3. `data = piece[:request]` models the kernel's promise that a read returns at most the requested size. `k = len(data)`.
4. `appended = min(k, B - c)` and `c_after = c + appended` are the two formulas. `observed += k` counts every byte read.
5. `if k > B - c: truncated = True` sets the flag exactly when an extra byte was seen.
6. `assert 0 <= c_after <= B` stops the program with `AssertionError` if the invariant ever failed. It never fires.
7. The six calls print six tables: one read of six bytes; three reads of two (the table by hand); exactly five bytes followed by `b""` (end of file, no truncation); exercise 4; and the two B = 0 cases from idea 1.
8. The real pipe: `os.write(w, b"xxxxxx")` puts six bytes in, `os.close(w)` closes the writer, and `os.read(r, 6)` returns all six. The rule keeps 5 and sets truncated.

**Picture.** Look first at the dotted horizontal line: the quota B = 5. The solid staircase with round markers is the stored count c after each read; it climbs 0, 2, 4, 5 and never crosses the line. The dashed staircase with square markers is the observed count; it follows c until read 3, where it reaches 6, one step above the line. The label at that point says what the extra byte proves. Conclude: the stored count is bounded by construction, and overflow is detected by observation, not guessed from a full buffer.

![Step plot for B=5 with three reads of two bytes: the stored count climbs 0, 2, 4, 5 and stays at or below the dotted quota line; the observed count reaches 6 at read 3, marked as the proof of overflow.](../../figures/H003_capture_bound.png)

**Common mistake.** Concluding "truncated" when the buffer is exactly full: `truncated = (len(buffer) == B)`. With B = 5 and a stream of exactly five bytes this reports truncation that did not happen; the third table of the snippet shows the correct answer, `truncated False`. How to notice: test the exact-size case and the size-plus-one case, as the original exercise 5 asks. The repair: request one byte more than the room, and set the flag only when a read returns more than the room.

## Keep bytes until a consumer chooses an encoding

`stdout` and `stderr` are byte strings. The runner performs no UTF-8 decoding, newline conversion, or NUL removal. This lets a binary echo test preserve all 256 byte values, including bytes that cannot be displayed as ordinary text.

A **decoder** interprets bytes under an encoding such as UTF-8. Its error policy must be chosen: rejecting malformed input, replacing it, or preserving a reversible escaped representation answer different needs. Output quotas are byte quotas, so a captured prefix may end halfway through a multibyte sequence. Silently applying a replacement decoder would lose information about that boundary.

For the CLI's JSON, `Result.protocol()` uses **base64**, an encoding of arbitrary bytes into an ASCII alphabet. It is reversible data encoding, not encryption, validation, or trust. Printing base64 prevents an ESC byte in command output from directly becoming a terminal clear-screen control in the JSON display. The project tests NUL, invalid UTF-8, ESC, carriage return, and newline. A later UI may provide an explicitly escaped text view alongside raw bytes.

The two streams have separate order. Within stdout, a retained byte sequence has its original pipe order; the same holds for stderr. Selecting readable endpoints does not establish which cross-stream write occurred first. If a user needs a single merged ordering, that must be specified by another capture design with its own implications. Do not sort timestamps after the fact and claim an exact causal order you never observed.

### Step by step: bytes first, text only when a consumer chooses an encoding

Two ideas: a quota can cut a character in half, and base64 carries any bytes as plain ASCII text.

#### Idea 1: a byte quota can end in the middle of a character

**Say it aloud.** `prefix.decode("utf-8")`: "prefix dot decode, U T F eight." By meaning: "interpret these bytes as UTF-8 text, and raise an error if they are not valid UTF-8." `errors="replace"`: "errors equals replace": "put the replacement character U+FFFD in place of each malformed part." Do not say "convert the bytes to a string" as if there were one answer: there is one answer per encoding and error policy.

**How to think about it.**

1. *What kind of object is captured?* A `bytes` object: a sequence of whole numbers from 0 to 255. Not characters.
2. *What is an encoding?* A rule that maps characters to bytes. In UTF-8, ordinary English letters take one byte each and `é` takes two: RFC 3629 gives the pattern `110xxxxx 10xxxxxx` for characters from U+0080 to U+07FF ([RFC 3629, section 3](https://www.rfc-editor.org/rfc/rfc3629)). `é` is U+00E9, encoded as the bytes 195 and 169 (hexadecimal C3 A9).
3. *What breaks?* A quota of 4 bytes on `café` keeps `c`, `a`, `f` and the FIRST byte of `é`. That prefix is a correct capture of 4 bytes, and it is not valid UTF-8. RFC 3629 says decoders "MUST protect against decoding invalid sequences".
4. *What do the error policies do?* From the [codecs documentation](https://docs.python.org/3.13/library/codecs.html#error-handlers): `'strict'`: "Raise UnicodeError (or a subclass), this is the default"; `'replace'`: "On decoding, use `�` (U+FFFD, the official REPLACEMENT CHARACTER)"; `'backslashreplace'`: "On decoding, use hexadecimal form of byte value with format `\xhh`". The last displays the invalid byte's numeric value. It is not a reversible encoding of arbitrary input: literal backslashes are left unchanged, so valid text can look like an escaped bad byte. Keep raw bytes or base64 for a reversible record.
5. *What else hides in output bytes?* Control bytes such as ESC (27), which a terminal reads as the start of a command, and NUL (0), which C-style strings treat as an end marker.

**By hand, every step.** Derive the UTF-8 bytes of `é` rather than memorizing them.

1. A Unicode **code point** is a number in the Unicode character system. `U+00E9` names that number in hexadecimal (base sixteen); `U+` is a notation prefix, not addition. Say "U plus zero zero E nine". Hex digit E means fourteen, so `00E9` is `14 × 16 + 9 = 233`.
2. Write 233 as powers of two: `128 + 64 + 32 + 8 + 1`. Its binary digits are `11101001`.
3. The two-byte pattern `110xxxxx 10xxxxxx` has eleven payload positions: five plus six. Pad the number on the left with zeros to fill them: `00011101001`. The zeros do not change its value.
4. Split at the five/six boundary: `00011` and `101001`. Prefix the first group with `110`, the second with `10`: `11000011 10101001`.
5. Convert back: `11000011` is `128 + 64 + 2 + 1 = 195`; `10101001` is `128 + 32 + 8 + 1 = 169`. These are hex C3 and A9. The prefixes identify the start and continuation; they are not bits of the code-point number.
6. Check by a different route: H003-10 compares these constructed bytes with Python's UTF-8 encoder. [RFC 3629 §3](https://www.rfc-editor.org/rfc/rfc3629.txt), checked 2026-12-08, says "Fill in the bits marked x from the bits of the character number".

#### Idea 2: base64, by hand

Base64 maps every 3 bytes (24 bits) to 4 characters from a 64-character alphabet: "The encoding process represents 24-bit groups of input bits as output strings of 4 encoded characters" ([RFC 4648, section 4](https://www.rfc-editor.org/rfc/rfc4648)). The Python module "provides functions for encoding binary data to printable ASCII characters and decoding such encodings back to binary data" ([base64 documentation](https://docs.python.org/3.13/library/base64.html)).

**Say it aloud.** `base64.b64encode(raw).decode("ascii")`: "base64 dot b64encode of raw, then decode as ASCII." By meaning: "turn arbitrary bytes into a string of safe letters, digits, `+`, `/` and `=`." Do not say "encrypt": anyone can decode it, and it proves nothing about where the bytes came from.

**By hand, every step.** Encode the three bytes of `two` (these are the first three bytes of the original worked example 1, whose base64 starts with `dHdv`).

1. Look up the byte values: `t` = 116, `w` = 119, `o` = 111. (ASCII table.)
2. Write each in 8 bits: 116 = 64 + 32 + 16 + 4 → `01110100`; 119 = 64 + 32 + 16 + 4 + 2 + 1 → `01110111`; 111 = 64 + 32 + 8 + 4 + 2 + 1 → `01101111`. (Place value in base two.)
3. Join them: `011101000111011101101111`, 24 bits. (Concatenation.)
4. Cut into four groups of 6 bits: `011101`, `000111`, `011101`, `101111`. (24 = 4 × 6.)
5. Convert each group: `011101` = 16 + 8 + 4 + 1 = 29; `000111` = 4 + 2 + 1 = 7; `011101` = 29; `101111` = 32 + 8 + 4 + 2 + 1 = 47. (Place value.)
6. Look up the alphabet, where 0–25 are `A`–`Z`, 26–51 are `a`–`z`, 52–61 are `0`–`9`, 62 is `+`, 63 is `/`: 29 → `d` (29 − 26 = 3, the fourth lowercase letter), 7 → `H`, 29 → `d`, 47 → `v` (47 − 26 = 21, the twenty-second lowercase letter). RFC 4648's table lists "7 H", "29 d", "47 v".
7. Result: `dHdv`. Check by a different route: the snippet prints `base64 module says: dHdv`, and the worked example's base64 string begins with the same four characters.

**In Python, line by line.**

<!-- run:H003-10 -->
```python
import base64
import os
import subprocess
import sys

# Derive the two-byte UTF-8 sequence from the code-point number.
number = ord("é")
payload = format(number, "011b")
byte_bits = ["110" + payload[:5], "10" + payload[5:]]
derived = bytes(int(bits, 2) for bits in byte_bits)
print("code point:", f"U+{number:04X}", "=", number, "| payload:", payload)
print("UTF-8 bits:", " ".join(byte_bits), "| bytes:", list(derived))
print("matches Python UTF-8:", derived == "é".encode("utf-8"))

# The child writes raw bytes: 'caf', then the two UTF-8 bytes of 'é', then ESC, NUL and a newline.
child = "import sys; sys.stdout.buffer.write('café'.encode('utf-8') + bytes([27, 0, 10]))"
raw = subprocess.run([sys.executable, "-c", child], capture_output=True).stdout
print("bytes:", raw, "| length:", len(raw))
print("each byte as a number:", list(raw))

B = 4                                    # a capture quota that cuts 'é' in half
prefix = raw[:B]
print("first", B, "bytes:", prefix)
try:
    prefix.decode("utf-8")               # strict: refuse malformed input
except UnicodeDecodeError as e:
    print("strict decode:", type(e).__name__, "-", e.reason, "at byte", e.start)
print("replace decode:", repr(prefix.decode("utf-8", errors="replace")))
print("backslashreplace decode:", repr(prefix.decode("utf-8", errors="backslashreplace")))
literal = b"caf\\xc3"
print("distinct bytes, same decoded text:", prefix != literal,
      prefix.decode("utf-8", errors="backslashreplace") == literal.decode("utf-8"))

encoded = base64.b64encode(raw).decode("ascii")
print("base64 text:", encoded)
print("decodes back to the same bytes:", base64.b64decode(encoded) == raw)

# base64 by hand for the 3 bytes of "two": 24 bits -> four 6-bit groups -> four characters
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
three = b"two"
bits = "".join(format(byte, "08b") for byte in three)
print("bytes", list(three), "-> bits", bits)
for i in range(4):
    group = bits[6 * i: 6 * i + 6]
    print(f"  group {i + 1}: {group} = {int(group, 2):2} -> {ALPHABET[int(group, 2)]!r}")
print("base64 module says:", base64.b64encode(three).decode("ascii"))
try:
    os.waitpid(-1, os.WNOHANG)          # a child left over? ChildProcessError means there is none
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-10 -->
```text
code point: U+00E9 = 233 | payload: 00011101001
UTF-8 bits: 11000011 10101001 | bytes: [195, 169]
matches Python UTF-8: True
bytes: b'caf\xc3\xa9\x1b\x00\n' | length: 8
each byte as a number: [99, 97, 102, 195, 169, 27, 0, 10]
first 4 bytes: b'caf\xc3'
strict decode: UnicodeDecodeError - unexpected end of data at byte 3
replace decode: 'caf�'
backslashreplace decode: 'caf\\xc3'
distinct bytes, same decoded text: True True
base64 text: Y2Fmw6kbAAo=
decodes back to the same bytes: True
bytes [116, 119, 111] -> bits 011101000111011101101111
  group 1: 011101 = 29 -> 'd'
  group 2: 000111 =  7 -> 'H'
  group 3: 011101 = 29 -> 'd'
  group 4: 101111 = 47 -> 'v'
base64 module says: dHdv
children left: none
```

The opening lines reproduce the bit derivation. `ord("é")` returns its code-point number; `format(number, "011b")` writes eleven binary digits with leading zeros. The two slices select five and six payload bits. Prefixing them makes two byte strings; `int(bits, 2)` reads each as a binary integer and `bytes(...)` collects those integers. The final comparison checks the result against the independent encoder.

1. The child writes raw bytes with `sys.stdout.buffer.write(...)`: `sys.stdout.buffer` is the byte layer under the text stream, so no encoding step is applied. It writes `café` encoded as UTF-8, then the bytes 27 (ESC), 0 (NUL) and 10 (newline).
2. `raw` is the captured `bytes`: 8 bytes. `list(raw)` shows each one as a number: 99, 97, 102 for `c`, `a`, `f`; 195, 169 for `é`; 27, 0, 10.
3. `prefix = raw[:4]` is what a 4-byte quota keeps: `b'caf\xc3'`. Say "c, a, f, then the byte hex C3".
4. Strict decoding raises `UnicodeDecodeError` with the reason `unexpected end of data` at byte 3 (counting from 0): the sequence that started with C3 ended before its second byte.
5. `errors="replace"` gives `'caf�'`: the information about which byte was there is gone. `errors="backslashreplace"` gives `'caf\\xc3'` (the doubled backslash is how `repr` shows one backslash): readable, but not reversible for arbitrary bytes. The next printed comparison shows that the distinct valid ASCII bytes `b"caf\\xc3"` decode to the same text as the invalid prefix.
6. `base64.b64encode(raw)` gives `Y2Fmw6kbAAo=`; the `=` is padding, because 8 bytes are not a multiple of 3. Decoding it returns bytes equal to `raw`: `True`.
7. The last block repeats the trace by hand: it prints the 24 bits of `two`, the four 6-bit groups, their values 29, 7, 29, 47 and their letters.

**Common mistake.** Decoding captured output with `errors="replace"` (or `text=True` plus a replacing policy) and then storing only the text. The output above shows that `'caf�'` no longer says which byte was cut. How to notice: a `�` in a log of program output. The repair, as in the original text: keep the raw bytes (or their base64) as the evidence, and produce a decoded view separately, with the policy stated next to it.

**Why a researcher cares.** Tokenizers work on bytes. Lesson 004 and the main course's tokenizer chapters ([tutorial/00_tokenizer_build_1_text_and_bytes.md](../../../tutorial/00_tokenizer_build_1_text_and_bytes.md)) start from the same fact: text is stored as bytes under an encoding, and a cut at an arbitrary byte can split a character. When a tool's output is fed back to a model, a silently replaced byte changes what the model reads; when a benchmark compares outputs, two different byte strings can decode to the same replaced text and be scored equal.

## Separate EOF, exit, and stopping reasons

The loop checks cancellation, then its monotonic deadline, then whether it has both output EOFs and an exited direct child. A **monotonic clock** measures elapsed intervals without wall-clock corrections. It is appropriate for durations; it does not make scheduling instantaneous.

A live process can close descriptors one and two, then continue computing. Both EOFs are then observable while the leader is still alive. Conversely, the leader can exit zero after forking a child that retains stdout. The retained write descriptor prevents EOF. The test suite creates both situations and verifies that the loop does not confuse them.

Terminal runner states describe the supervisor's decision: exited, timeout, output_limit, cancelled, or spawn_error. The actual leader return code is a separate value. For example, a leader can exit zero while a descendant holds its pipe until timeout. The result then has state timeout and returncode zero. The convenience field `ok` requires state exited and returncode zero; it does not grade the user's task or infer that every requested side effect was correct.

`stdin_written` counts successful bytes handed to the kernel, not bytes the program read or used. A program can exit zero after consuming only part of its input. The early-close flag and byte count expose what the runner observed. A task-specific tool must decide whether incomplete consumption violates its application contract.

### Step by step: lines arrive when the child flushes, and end of file is not exit

Three ideas: reading a child's output line by line as it arrives; why a line can sit unseen inside the child; and the two orders of "end of file" and "exit".

#### Idea 1: streaming a child's output line by line

**Say it aloud.** `for line in p.stdout:`: "for line in p dot stdout." By meaning: "yield each newline-terminated line; at end of file, also yield any remaining nonempty text without a newline, then stop." For example, a child that writes only `last without newline` and exits yields one string, `'last without newline'`. The [text-stream documentation](https://docs.python.org/3.13/library/io.html#io.TextIOBase.readline), checked 2026-12-08, says "Read until newline or EOF". `print(..., flush=True)` in the child: "print, flush true": "hand this line to the pipe now, instead of keeping it in my buffer."

**How to think about it.**

1. *Where can a line be?* In three places: inside the child's own buffer (memory of the child process, invisible to everyone else), inside the pipe (kernel memory, readable by the parent), or already read by the parent.
2. *Who moves it from the first place to the second?* Only the child, by flushing: explicitly (`flush=True`, `sys.stdout.flush()`), automatically when its buffer is full, or at exit. The original text says: "readiness cannot reveal bytes still sitting in its user-space buffer."
3. *Why does it matter that stdout is a pipe?* Because Python's stdout is "block-buffered" when it is not interactive ([sys documentation](https://docs.python.org/3.13/library/sys.html#sys.stdout)): a print to a pipe is held until the buffer fills or the program ends. The same program run in a terminal shows each line at once, which is why this surprises people.
4. *How can the parent put a deadline on receiving a line?* A **selector** waits for descriptor readiness with a timeout ([selectors documentation](https://docs.python.org/3.13/library/selectors.html), checked 2026-12-08). Readiness means bytes or EOF can be read; it does not promise a newline. If the child writes `b'partial'` and keeps its pipe open, the selector reports readiness, but a blocking `readline()` still waits for a newline or EOF. For a line deadline, set the descriptor nonblocking, read byte chunks, and accumulate them until a newline or EOF. Check the same monotonic deadline between reads and bound each selector wait by the remaining time. The line loop below demonstrates a cooperative child with complete lines; it does not enforce such a deadline.

**By hand, every step.** Trace the child that prints a line, then waits for the parent's go-ahead on stdin, three times. State: (where line i is, child status).

| step | state before | event | rule | state after |
| --- | --- | --- | --- | --- |
| 1 | child running, nothing written | child prints `step 1 of 3` with flush | flush moves the line into the pipe | line 1 in the pipe; child waits on stdin |
| 2 | line 1 in the pipe | parent's loop asks for a line | a complete line is in the pipe: return it | parent prints it; child still running |
| 3 | parent holds line 1 | parent writes `go` to stdin and flushes | the child's `readline` returns | child prints line 2 with flush |
| 4–7 | as steps 2–3 for lines 2 and 3 | parent sends the third `go` | third `readline` returns | child has finished all three iterations |
| 8 | child has finished `range(1, 4)` | child exits, closing stdout | drained pipe reaches end of file | parent's `for` loop ends; parent then closes stdin |

Without `flush`: at step 1 the line goes into the child's buffer, not the pipe. The parent's selector sees nothing for its whole timeout. Only when stdin is closed does the child finish its loop and exit, and the exit flushes all three lines at once.

**In Python, line by line.**

<!-- run:H003-11 -->
```python
import os
import selectors
import subprocess
import sys

# The child prints a line, then waits until the parent answers on stdin before it prints the next.
child_flush = """
import sys
for i in range(1, 4):
    print("step", i, "of 3", flush=True)    # flush: hand the line to the pipe now
    sys.stdin.readline()                     # wait for the parent's go-ahead
"""
p = subprocess.Popen([sys.executable, "-c", child_flush], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, text=True)
for line in p.stdout:                        # one iteration per line, as each line arrives
    print("parent received:", repr(line), "| child still running:", p.poll() is None)
    p.stdin.write("go\n")
    p.stdin.flush()
p.stdin.close()
print("end of file on stdout; returncode", p.wait())

# The same child WITHOUT flush: the line waits in the child's own buffer, not in the pipe.
child_buffered = child_flush.replace(", flush=True", "")
p = subprocess.Popen([sys.executable, "-c", child_buffered], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, text=True)
sel = selectors.DefaultSelector()
sel.register(p.stdout, selectors.EVENT_READ)
ready = sel.select(timeout=1.0)              # wait at most 1.0 s for the pipe to become readable
print("without flush, readable within 1.0 s:", bool(ready))
p.stdin.close()                              # the child's readline now sees end of file and continues
rest = p.stdout.read()                       # at exit the child's buffer is flushed into the pipe
print("everything arrived at the end, at once:", repr(rest))
print("returncode", p.wait())
sel.close()

try:
    os.waitpid(-1, os.WNOHANG)          # a child left over? ChildProcessError means there is none
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-11 -->
```text
parent received: 'step 1 of 3\n' | child still running: True
parent received: 'step 2 of 3\n' | child still running: True
parent received: 'step 3 of 3\n' | child still running: True
end of file on stdout; returncode 0
without flush, readable within 1.0 s: False
everything arrived at the end, at once: 'step 1 of 3\nstep 2 of 3\nstep 3 of 3\n'
returncode 0
children left: none
```

1. `child_flush` prints `step i of 3` with `flush=True`, then blocks in `sys.stdin.readline()` until the parent sends a line.
2. `subprocess.Popen(..., stdin=PIPE, stdout=PIPE, text=True)` starts it with two pipes in text mode.
3. `for line in p.stdout:` receives `'step 1 of 3\n'`. At that moment `p.poll() is None` is `True`: the child is still running, so the line was streamed, not collected at the end.
4. `p.stdin.write("go\n")` and `p.stdin.flush()` send the go-ahead. The parent's writes are buffered too, so the parent must flush as well.
5. After three lines and three go-aheads, the child's loop finishes and the child exits. Stdout reaches end of file, the parent's `for` loop ends, and only then the parent closes stdin. `p.wait()` returns 0.
6. `child_buffered` is the same program with `, flush=True` removed (`str.replace`).
7. `sel.register(p.stdout, selectors.EVENT_READ)` asks to be told when stdout is readable. `sel.select(timeout=1.0)` returns an empty list after one second: `readable within 1.0 s: False`. The line exists, inside the child, where no selector can see it.
8. `p.stdin.close()` lets the child's `readline` return an empty string, so the child runs its loop to the end without waiting and exits. `p.stdout.read()` then receives all three lines in one piece.

**Common mistake.** Blaming the parent's reading code when output from a child Python program arrives "all at the end". The second half of the snippet shows the cause is in the child. The repair: in a child you control, flush after each line, or start Python with `-u`, which forces "the stdout and stderr streams to be unbuffered" ([command-line documentation](https://docs.python.org/3.13/using/cmdline.html#cmdoption-u)), or set `PYTHONUNBUFFERED`. For a program you do not control, a pseudo-terminal can make it believe it is interactive; the Linux course's [PTY lesson](../../linux/lessons/03_build_terminal/008_building_a_pty_terminal.md) builds one.

#### Idea 2: end of file and exit are two different events

**Say it aloud.** "stdout reached end of file": by meaning, "every write end of the stdout pipe is closed and the pipe is empty." "The leader exited": "the direct child ended; its status is waiting to be collected." Do not say "the program finished" for either one alone. The original text: "Exit zero cannot prove all descendants ended; an empty pipe cannot prove the writer process ended."

**How to think about it.**

1. *Who holds the write end of the pipe?* Every process that has a copy of the descriptor: the child, and any process the child started that inherited it. End of file comes only when ALL copies are closed.
2. *Can end of file come first?* Yes: the child closes descriptor 1 and keeps running (history A below).
3. *Can exit come first?* Yes: the child exits, but a grandchild still holds a copy of descriptor 1 (history B).
4. *How do we look at "exited" without changing anything?* With `os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)`. `os.P_PID` tells `waitid` that `pid` names one specific child. Each option is an integer flag with its own set bit; bitwise OR (`|`) combines the selected bits into one integer, so all three options apply. Read the flags as "report exits, do not block, do not reap". Python's Boolean `or` would select one truthy operand instead of combining flags. From the [os documentation](https://docs.python.org/3.13/library/os.html#os.waitid): WEXITED "causes child processes that have terminated to be reported"; with WNOHANG, "If [...] there are no matching children in the requested state, `None` is returned"; and WNOWAIT "causes `waitid()` to leave the child in a waitable state, so that a later `wait*()` call can be used to retrieve the child status information again".
5. *What does the runner require for normal completion?* Both: end of file on both outputs AND the leader's exit observed. Until both hold, it keeps collecting, or stops for a reason (timeout, quota, cancellation).

**By hand, every step.** Two traces. State: (stdout end of file?, leader exited?). Rule N: "normal completion when both are true."

History A (the child closes stdout, then sleeps 1 s):

| step | state before | event | rule | state after |
| --- | --- | --- | --- | --- |
| 1 | (no, no) | child writes `last words` and closes descriptor 1 | last write end closed and pipe drained after the read: end of file | (yes, no) |
| 2 | (yes, no) | the runner checks | N needs both: keep waiting | (yes, no) |
| 3 | (yes, no) | 1 s later the child exits | exit observed | (yes, yes) |
| 4 | (yes, yes) | the runner checks | N holds: state `exited` | done |

History B (the child starts a grandchild that holds stdout for 1 s, then exits at once):

| step | state before | event | rule | state after |
| --- | --- | --- | --- | --- |
| 1 | (no, no) | child starts grandchild; both hold the write end | | (no, no) |
| 2 | (no, no) | child exits | exit observed with WNOWAIT | (no, yes) |
| 3 | (no, yes) | the runner checks | N needs both: keep waiting | (no, yes) |
| 4 | (no, yes) | grandchild prints and exits, closing the last write end | end of file | (yes, yes) |
| 5 | (yes, yes) | the runner checks | N holds | done |

**In Python, line by line.**

<!-- run:H003-12 -->
```python
import os
import subprocess
import sys
import time

def exited_without_reaping(p):
    """True if the child has ended. WNOWAIT leaves its status in place, so p.wait() still works later."""
    return os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None

# History A: end of file BEFORE exit. The child closes its stdout, then keeps working for 1 s.
a = "import os, time; os.write(1, b'last words\\n'); os.close(1); time.sleep(1.0)"
p = subprocess.Popen([sys.executable, "-c", a], stdout=subprocess.PIPE)
data = p.stdout.read()                       # returns when the pipe reports end of file
print("A: read", data, "then end of file. Has the child exited?", exited_without_reaping(p))
print("A: returncode after waiting:", p.wait())
p.stdout.close()

# History B: exit BEFORE end of file. The child starts a grandchild that keeps stdout open for 1 s.
b = ("import subprocess, sys; "
     "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(1.0); print(\"grandchild done\")'])")
p = subprocess.Popen([sys.executable, "-c", b], stdout=subprocess.PIPE, start_new_session=True)
while not exited_without_reaping(p):         # look every 10 ms until the child has ended
    time.sleep(0.01)
os.set_blocking(p.stdout.fileno(), False)    # a read now raises instead of waiting
try:
    os.read(p.stdout.fileno(), 100)
    print("B: unexpected: data or end of file already")
except BlockingIOError:
    print("B: the child has exited, but the pipe has no end of file yet: a reader would wait")
os.set_blocking(p.stdout.fileno(), True)
print("B: later the reader got", p.stdout.read(), "and then end of file")
print("B: the child's returncode:", p.wait())
p.stdout.close()

for _ in range(500):                         # the grandchild is gone once its group is empty
    try:
        os.killpg(p.pid, 0)
    except ProcessLookupError:
        print("processes left in the child's group: none")
        break
    time.sleep(0.01)
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-12 -->
```text
A: read b'last words\n' then end of file. Has the child exited? False
A: returncode after waiting: 0
B: the child has exited, but the pipe has no end of file yet: a reader would wait
B: later the reader got b'grandchild done\n' and then end of file
B: the child's returncode: 0
processes left in the child's group: none
children left: none
```

1. `exited_without_reaping(p)` wraps the `waitid` call from point 4: `True` once the child has ended, and the status stays available.
2. History A: the child writes `last words\n` straight to descriptor 1 with `os.write`, closes descriptor 1, and sleeps 1 s. `p.stdout.read()` returns `b'last words\n'` when end of file arrives. At that moment `exited_without_reaping(p)` is `False`: end of file came first. `p.wait()` then waits for the exit and returns 0.
3. History B: the child starts a grandchild that sleeps 1 s and prints, and the child exits at once. `start_new_session=True` puts both in a new process group, so that the end of the snippet can check that the group is empty.
4. The `while` loop looks every 10 ms until the child has exited.
5. `os.set_blocking(..., False)` and `os.read(...)` raise `BlockingIOError`: no data and no end of file yet, so a blocking reader would wait. Exit came first.
6. With blocking restored, `p.stdout.read()` waits until the grandchild prints `grandchild done` and exits; then end of file. `p.wait()` returns 0, the child's own status, collected now.
7. The `killpg(p.pid, 0)` loop checks the group. `os.killpg` sends a signal "to the process group *pgid*" ([os documentation](https://docs.python.org/3.13/library/os.html#os.killpg)), and signal 0 means "no signal is sent, but existence and permission checks are still performed" ([kill(2)](https://man7.org/linux/man-pages/man2/kill.2.html)). `ProcessLookupError` means no member is left.

**Common mistake.** Writing `out = p.stdout.read(); code = p.wait()` and assuming that the read returning means the job is done, or the reverse, `code = p.wait()` first and then reading, which in history B returns a status of 0 while output is still arriving. How to notice: test both histories, as the project's tests do. The repair: track the two events separately, and decide normal completion only when both have been observed.

**Why a researcher cares.** Distributed training starts several worker processes through a launcher such as `torchrun`. Chapter 36 ([tutorial/36_experiments_one_gpu_to_many.md](../../../tutorial/36_experiments_one_gpu_to_many.md), the multi-process section) states that "On an exception, the launcher must terminate the remaining workers and preserve each traceback", and that a worker dying can make another appear to hang. "Terminated" and "finished writing its log" are the two events of this idea; a launcher that checks only one of them reports a run as over while a worker still writes, or waits forever on a pipe held by a worker that will never exit. One naming trap: chapter 36 also uses the words "process group" for the set of workers that take part in collective operations (`dist.init_process_group`). That is a PyTorch object, not the operating-system process group of the next section.

## Hold identity until the final group signal

Reaping a terminated process allows its numeric PID to be reused. If a supervisor calls `poll()` or `wait()` and later sends a signal using an old numeric group ID, it may no longer have the identity argument it thought it had. A live process object in Python is not itself an OS reservation of an already-reaped PID.

This implementation observes exit with Linux `waitid` and WNOWAIT. It leaves the direct child unreaped until after its final group signal. The child's numeric identity remains reserved during that period. Cleanup closes owned pipes, sends TERM to the original group, allows a short configured grace interval, sends KILL to that group, and only then waits to consume the direct child's status. TERM may be handled or ignored; KILL cannot be caught by the target, although kernel state can still delay termination. Linux's [wait interface](https://man7.org/linux/man-pages/man2/waitid.2.html) and [signal permissions](https://man7.org/linux/man-pages/man2/kill.2.html) define these mechanisms.

The command is a foreground job for this component. Cleanup also runs after normal leader completion, so leftover members of its original group are targeted for termination. The runner does not retain them as detached managed jobs or wait for each member individually. A process that creates a different session or group is outside that cleanup set. A complete hostile-process boundary requires additional OS enforcement and a different threat model; process groups alone cannot supply it.

The runner requires exclusive ownership of its direct child's wait status. It rejects ignored/nondefault SIGCHLD policy before launch because automatic or external reaping defeats that ownership. It also probes child ownership before group signals and refuses a numeric signal after detected loss. This is not a substitute for the no-concurrent-reaper rule: another reaper could race between a probe and a signal. The test that deliberately consumes the status confirms refusal in the detected case.

### Step by step: a process's lifetime, the zombie state, timeouts, and process groups

Four ideas: the lifetime of a child as a state diagram; why a PID is not a permanent name; what a timeout leaves behind; and ending a whole process group.

#### Idea 1: the lifetime of a child, with the zombie state produced and reaped

**Say it aloud.** "The child is a zombie": by meaning, "the child has ended, and the kernel keeps its exit status until the parent collects it." The wait(2) manual page: "A child that terminates, but has not been waited for becomes a 'zombie'" ([wait(2)](https://man7.org/linux/man-pages/man2/wait.2.html)). "The parent reaps the child": "the parent collects the status with a wait call, and the kernel frees the entry". Do not say "a zombie is a process that will not die". It has already died; it is waiting to be counted.

**How to think about it.**

1. *What are the states?* Created (the operating system made the process; the program is being loaded), running (alive; Linux shows R when it is on a processor and S when it sleeps, for example in `time.sleep` or a blocked read), exited but not yet waited for (zombie, letter Z), and reaped (gone: no `/proc/<pid>` entry).
2. *Which event moves it between states?* exec succeeding (created → running); exiting or being killed by a signal (running → zombie); the parent's wait (zombie → reaped).
3. *Who can make the last move?* Only the parent (or, if the parent has died, the process that adopts the orphan: "If a parent process terminates, then its 'zombie' children (if any) are adopted by init(1), (or by the nearest 'subreaper' process [...]); init(1) automatically performs a wait to remove the zombies", wait(2)).
4. *Why does reaping matter?* The page says that "performing a wait allows the system to release the resources associated with the child". After that, the number can be given to a new process.
5. *Can we look at the status without reaping?* Yes: `waitid` with WNOWAIT leaves it, as the previous section showed.

**By hand, every step.** Trace the snippet's child, which sleeps 0.5 s and exits with status 7. State: (state letter, status available?, `/proc` entry?).

| step | state before | event | rule | state after |
| --- | --- | --- | --- | --- |
| 1 | — | `Popen` starts the child | fork, then exec of Python | (S, no, yes): sleeping in `time.sleep` |
| 2 | (S, no, yes) | the child calls `sys.exit(7)` | running → exited | (Z, yes, yes) |
| 3 | (Z, yes, yes) | parent calls `waitid(..., WNOWAIT)` | a look; nothing consumed | (Z, yes, yes), status 7 read |
| 4 | (Z, yes, yes) | parent calls `p.wait()` | the status is consumed | (none, no, no): reaped; returns 7 |
| 5 | reaped | parent calls `os.waitpid(pid, 0)` again | no such child | `ChildProcessError` |

**In Python, line by line.**

<!-- run:H003-13 -->
```python
import os
import subprocess
import sys
import time

def state_letter(pid):
    """Field 3 of /proc/<pid>/stat: R running, S sleeping, Z zombie. None if the entry is gone."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return None

def ended(pid):
    """Has the child ended? WNOWAIT: look at its status without consuming it."""
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None

# created -> running: the child sleeps 0.5 s, then exits with status 7
p = subprocess.Popen([sys.executable, "-c", "import time, sys; time.sleep(0.5); sys.exit(7)"])
pid = p.pid
time.sleep(0.2)
print("1. running:  state", state_letter(pid), "| ended:", ended(pid))

# running -> exited, not yet waited for (zombie)
while not ended(pid):
    time.sleep(0.01)
print("2. exited:   state", state_letter(pid), "| ended:", ended(pid))
info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
print("   waitid with WNOWAIT reads exit status", info.si_status, "and leaves it in place")
print("   state after that look:", state_letter(pid))

# exited -> reaped: wait() consumes the status; the kernel frees the process-table entry
print("3. wait() returns", p.wait())
print("   reaped:   state", state_letter(pid), "(no /proc entry: the PID may now be reused)")
try:
    os.waitpid(pid, 0)
except ChildProcessError as e:
    print("   waiting a second time:", type(e).__name__)
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-13 -->
```text
1. running:  state S | ended: False
2. exited:   state Z | ended: True
   waitid with WNOWAIT reads exit status 7 and leaves it in place
   state after that look: Z
3. wait() returns 7
   reaped:   state None (no /proc entry: the PID may now be reused)
   waiting a second time: ChildProcessError
children left: none
```

1. `state_letter(pid)` reads `/proc/<pid>/stat` and returns its third field. The second field is "The filename of the executable, in parentheses" ([proc_pid_stat(5)](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)) and may itself contain spaces or parentheses, so the code splits at the LAST `)` with `rsplit(")", 1)` and takes the first word after it. A missing file means the entry is gone, and the function returns `None`.
2. `ended(pid)` is the WNOWAIT look from the previous section.
3. After 0.2 s the child is in `time.sleep`: state `S`, `ended: False`. That is the "running" state of the diagram; S is how Linux shows a running process that is asleep.
4. The `while` loop looks every 10 ms until `ended` is `True`. The state letter is now `Z`: a zombie, produced on purpose.
5. `os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)` returns a result whose `si_status` is 7, the exit status. The state letter after the look is still `Z`: the look consumed nothing.
6. `p.wait()` returns 7 and reaps. `state_letter(pid)` is now `None`: the `/proc` entry is gone, and the number may be reused.
7. `os.waitpid(pid, 0)` raises `ChildProcessError`: there is nothing left to wait for. The final check prints `children left: none`.

**Picture.** Look first at the four boxes from left to right: created, running, exited-not-waited, reaped. The arrows between them carry the event that causes each move: exec succeeds, exit or a signal, the parent's wait. The striped box is the zombie state that the snippet produced. Below it, the dashed arrow leaves the box and comes back to it: that is `waitid` with WNOWAIT, a look that changes nothing. The text at the top says why the runner uses that look: while the child is a zombie, its PID, which is also its group ID, cannot be given to another process.

![State diagram: created, running, exited not waited (zombie, striped), reaped; a dashed loop on the zombie state labelled waitid WNOWAIT](../../figures/H003_process_lifetime.png)

#### Idea 2: a PID is a number that the kernel recycles

**Say it aloud.** "Signal the group whose ID is the leader's PID": by meaning, "send a signal to every process whose process-group number equals this number, whoever they are NOW." Do not say "signal my job". The kernel does not know about your job; it knows numbers.

**How to think about it.** The original text says reaping "allows its numeric PID to be reused". So the safe order is: observe the exit without reaping, send the last group signal while the zombie still holds the number, and reap only then.

**By hand, every step.** The hazard, traced. The leader has PID 4242, which is also its group ID (numbers chosen for the trace).

| step | state before | event | rule | state after |
| --- | --- | --- | --- | --- |
| 1 | leader 4242 is a zombie; grandchild is in group/session 4242 | supervisor calls `p.poll()` | the leader is reaped | number 4242 is still reserved by the existing group/session |
| 2 | grandchild still holds stdout | grandchild calls `setsid()` | it leaves the old group and session; no other member remains | old number 4242 can now be reused; stdout is still open |
| 3 | old number is free | an unrelated process starts in a new session | the kernel may allocate 4242 to it | an unrelated group 4242 now exists |
| 4 | supervisor still waits for stdout EOF | deadline passes; `killpg(4242, SIGKILL)` | signal goes to current group 4242 | unrelated group is killed; escaped grandchild is not |

The [Linux fork(2) manual](https://man7.org/linux/man-pages/man2/fork.2.html), checked 2026-12-08, says a new PID "does not match the ID of any existing process group" or session. Reaping alone does not free 4242 while either still uses it. The grandchild can leave with `setsid()` because it is not the group leader ([setsid(2)](https://man7.org/linux/man-pages/man2/setsid.2.html)). This is a possible ordering derived from those rules, not a recorded PID-reuse experiment.

With the runner's order, step 1 uses WNOWAIT: the unreaped leader itself reserves 4242 even if every descendant leaves. The final group signal cannot hit a newly allocated group 4242. It still cannot reach the escaped grandchild. Then the runner reaps. A missing `/proc/<pid>` entry alone is not proof that no group or session retains that number.

#### Idea 3: what a timeout leaves behind

**Say it aloud.** `subprocess.run(args, timeout=1.0)` raising `TimeoutExpired`: "run timed out after one second." By meaning, from the documentation: "If the timeout expires, the child process will be killed and waited for." Read "the child process" literally: ONE process, the direct child. `p.communicate(timeout=1.0)` raising `TimeoutExpired` means something different again: "The child process is not killed if the timeout expires, so in order to cleanup properly a well-behaved application should kill the child process and finish communication" ([subprocess documentation](https://docs.python.org/3.13/library/subprocess.html#subprocess.Popen.communicate)).

**How to think about it.**

1. *Which processes exist when the timeout fires?* The direct child and everything it started.
2. *Which ones does `run` kill?* Only the direct child, with SIGKILL, and it reaps it.
3. *What happens to the grandchild?* It keeps running. Its parent is gone, so it becomes an **orphan** and is adopted by init or a subreaper.
4. *What does a PID probe establish?* The snippet's child writes the grandchild's PID into a file. `os.kill(pid, 0)` checks whether that number currently names a process we may signal; it does not reserve its identity or distinguish a live process from a zombie.
5. *What is risky about acting on a PID read from a file?* This short demonstration assumes the original grandchild remains alive until cleanup. Neither its 30 s sleep nor a recent signal-0 check guarantees that assumption: the supervisor could pause, the grandchild could exit and be reaped, and the number could be reused before SIGKILL. The [kill(2) manual](https://man7.org/linux/man-pages/man2/kill.2.html), checked 2026-12-08, promises only "existence and permission checks" for signal 0. Use a held process identity for general cleanup, such as the unreaped-leader group scheme in idea 4; do not copy this numeric-PID cleanup as a general solution.

**In Python, line by line.**

<!-- run:H003-14 -->
```python
import os
import signal
import subprocess
import sys
import time

def alive(pid):
    """Signal 0 checks existence and permission; nothing is delivered."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True

# The child starts a grandchild that sleeps 30 s, writes the grandchild's PID to a file, then sleeps too.
child = """
import subprocess, sys, time
g = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
open('grandchild.pid', 'w').write(str(g.pid))
time.sleep(30)
"""
try:
    subprocess.run([sys.executable, "-c", child], timeout=1.0)
except subprocess.TimeoutExpired as e:
    print("run() raised", type(e).__name__, "after", e.timeout, "s; it killed and reaped the direct child")

grandchild = int(open("grandchild.pid").read())
print("grandchild still alive after the timeout:", alive(grandchild))

# Clean up the leftover by its PID (it is not our child: we cannot wait for it, only signal it).
os.kill(grandchild, signal.SIGKILL)
for _ in range(500):                         # its new parent reaps it; give that up to 5 s
    if not alive(grandchild):
        break
    time.sleep(0.01)
print("grandchild alive after SIGKILL:", alive(grandchild))
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-14 -->
```text
run() raised TimeoutExpired after 1.0 s; it killed and reaped the direct child
grandchild still alive after the timeout: True
grandchild alive after SIGKILL: False
children left: none
```

1. `alive(pid)` sends signal 0 with `os.kill`; `ProcessLookupError` means "The target process or process group does not exist" ([kill(2)](https://man7.org/linux/man-pages/man2/kill.2.html), the ESRCH error). That page also notes that a zombie still counts as existing.
2. The child starts a grandchild that sleeps 30 s, with its stdout and stderr sent to `DEVNULL` (so that it holds none of our pipes), writes the grandchild's PID into `grandchild.pid`, and sleeps 30 s itself.
3. `subprocess.run([...], timeout=1.0)` raises `TimeoutExpired` after about 1 s. By then `run` has killed and reaped the child.
4. The snippet reads the PID from the file. Under the stated identity assumption, `alive(grandchild)` being `True` shows that the timeout did not remove it. The probe alone cannot establish that it is the same process.
5. Under that same assumption, `os.kill(grandchild, signal.SIGKILL)` ends the grandchild. It is not our child, so we cannot wait for it; its adopter reaps it. The loop checks every 10 ms for up to 5 s until `alive` is `False`. The helper's name is shorthand for a numeric existence check, not proof of identity or of running state.
6. `children left: none`: no child of ours remains.

#### Idea 4: a new session, a new group, and one signal for all of them

A **process group** is a set of processes that share a group number, the PGID; a signal can be sent to all of them with one call. A **session** is a set of groups (used by terminals for job control). The setsid(2) manual page: "setsid() creates a new session if the calling process is not a process group leader", "The calling process is the leader of the new session", and "The calling process also becomes the process group leader of a new process group in the session" ([setsid(2)](https://man7.org/linux/man-pages/man2/setsid.2.html)), so its group ID equals its PID. In Python, `start_new_session=True` means: "the setsid() system call will be made in the child process prior to the execution of the subprocess" ([subprocess documentation](https://docs.python.org/3.13/library/subprocess.html#subprocess.Popen)). Processes the child starts afterwards are in the same group unless they move themselves.

**Say it aloud.** `os.killpg(pgid, signal.SIGKILL)`: "os dot kill p g, of pgid and SIGKILL." By meaning: "send SIGKILL to every process in group pgid." The kill(2) page gives the same rule for a negative PID: "If pid is less than -1, then sig is sent to every process in the process group whose ID is -pid."

**How to think about it.**

1. *Why a NEW group?* If the child stayed in our group, a group signal would hit us too. The snippet checks that our group differs.
2. *Which processes does the group signal reach?* The leader and every descendant that stayed in the group. Not a descendant that called `setsid()` itself: the original text says such a process "is outside that cleanup set".
3. *How do we prove nothing is left?* `os.killpg(pgid, 0)` raises `ProcessLookupError` when the group has no member at all, zombies included. Orphaned members are reaped by their adopter shortly after they die, so the check is repeated for up to 5 s.

**By hand, every step.** State: (leader, grandchild, group members).

| step | state before | event | rule | state after |
| --- | --- | --- | --- | --- |
| 1 | — | `Popen(..., start_new_session=True)` | child calls setsid: PGID = its PID | (running, —, {leader}) |
| 2 | (running, —, {leader}) | leader starts grandchild | children inherit the group | (running, running, {leader, grandchild}) |
| 3 | as above | `communicate(timeout=1.0)` expires | no kill: only a timeout | unchanged |
| 4 | as above | `killpg(pgid, SIGKILL)` | every member receives SIGKILL | (zombie, zombie or reaped, …) |
| 5 | leader zombie | `communicate()` | reads the rest, reaps the leader | (reaped, …) |
| 6 | grandchild orphan | adopter waits for it | reaped | group empty: `killpg(pgid, 0)` raises |

<!-- run:H003-15 -->
```python
import os
import signal
import subprocess
import sys
import time

def group_has_members(pgid):
    """killpg with signal 0: is any process (zombies included) still in the group?"""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True

child = """
import subprocess, sys, time
subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'],
                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print('child and grandchild started', flush=True)
time.sleep(30)
"""
# start_new_session=True: the child calls setsid(); its PID becomes its session ID and group ID.
p = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, text=True,
                     start_new_session=True)
pgid = p.pid
print("child's group ID equals its PID:", os.getpgid(p.pid) == p.pid)
print("our group ID differs:", os.getpgid(0) != pgid)
try:
    p.communicate(timeout=1.0)
except subprocess.TimeoutExpired:
    print("communicate() timed out; the child is NOT killed by this")
ended = os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
print("child still running:", not ended)

os.killpg(pgid, signal.SIGKILL)              # every process in the group, grandchild included
out, _ = p.communicate()                     # read what is left and reap the direct child
print("child returncode:", p.returncode, "| its output:", repr(out))
for _ in range(500):                          # the orphaned grandchild is reaped by its new parent
    if not group_has_members(pgid):
        break
    time.sleep(0.01)
print("processes left in the group:", "some" if group_has_members(pgid) else "none")
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-15 -->
```text
child's group ID equals its PID: True
our group ID differs: True
communicate() timed out; the child is NOT killed by this
child still running: True
child returncode: -9 | its output: 'child and grandchild started\n'
processes left in the group: none
children left: none
```

1. The child starts a grandchild that sleeps 30 s, prints one line, and sleeps 30 s.
2. `start_new_session=True` makes the child a session and group leader. `os.getpgid(p.pid) == p.pid` is `True`; `os.getpgid(0)`, our own group, differs. `os.getpgid` returns "the process group id of the process with process id *pid*. If *pid* is 0, the process group id of the current process is returned" ([os documentation](https://docs.python.org/3.13/library/os.html#os.getpgid)).
3. `p.communicate(timeout=1.0)` raises `TimeoutExpired`; the WNOWAIT check reports that the child still runs. This check leaves the status unconsumed even if the child exits before we look. If `communicate` completed normally, it could already have reaped the leader: this demonstration assumes the timeout path, and must not send a later numeric group signal after such normal completion. Practice 5 shows the collection loop that preserves ownership on both paths.
4. `os.killpg(pgid, signal.SIGKILL)` ends both processes with one call.
5. `p.communicate()` reads what is left (`'child and grandchild started\n'`) and reaps the leader: return code `-9`.
6. The loop repeats `killpg(pgid, 0)` until it raises: `processes left in the group: none`. Then `children left: none`.

**Picture.** Look first at the dashed blue rectangle in each panel: the new session and group that `start_new_session=True` created. Inside it, the leader (the direct child) and the grandchild. In the left panel, `p.kill()` reaches only the leader: its box is striped and marked ENDED, while the grandchild's plain box is marked SURVIVES (orphan). In the right panel, `os.killpg(pgid, SIGKILL)` reaches both: both boxes are striped and ENDED. The note at the bottom names the limit: a process that calls `setsid()` itself leaves the rectangle and escapes both.

![Two panels: left, kill() ends the leader and the grandchild survives as an orphan; right, killpg() ends both members of the new group](../../figures/H003_process_group.png)

**Common mistake.** Copying the documentation's pattern `proc.kill(); proc.communicate()` into a tool runner and believing it stops "the command". The snippet H003-14 shows the grandchild alive after exactly that kind of cleanup. How to notice: start a child that starts a grandchild, time it out, and check the grandchild's PID. The repair: start the child in a new session and signal its group, as H003-15 does, and then prove the group is empty.

**Why a researcher cares.** Chapter 58's helper for trusted code fixtures starts a new session and sends group SIGKILL before waiting on its timeout path ([code/evals/scorers.py](../../../code/evals/scorers.py), `trusted_subprocess`). The repository's terminal lesson runner uses a different helper, [stop_group](../../../code/research/lesson.py), called from `execute` on Ctrl+C. It sends group TERM. Then it looks at the leader with `os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)`, which reports an ended child without reaping it, and counts the other live members of the group from `/proc`. When the leader has ended and no other member is left, it stops waiting. When the grace is over and something remains, it sends group KILL. Only after that does it call `proc.wait()`, which reaps the leader. Its tests record every `os.killpg` call together with whether the leader was still unreaped at that moment ([test_stop_group_sends_every_group_signal_while_the_leader_is_uncollected](../../../code/research/test_lesson.py)), and check that a TERM-ignoring descendant does not survive an early leader exit ([test_interrupted_run_leaves_no_descendant](../../../code/research/test_lesson.py)).

**Limits of that code example.** Until 2026-12-09 `stop_group` reaped the leader in its first `wait`, before its final numeric group signal. It therefore did not implement this lesson's identity-preservation rule. A remaining original group or session still reserves the number, as the fork rule above explains. But if its last member leaves or is reaped, that reservation can disappear; a later probe or KILL can address a reused group number. A signal-0 probe does not reserve identity between calls. The third review of this lesson pointed out the mismatch, and the helper was changed: it now keeps the leader unreaped with WNOWAIT until the final group signal, as the harness project and practice 5 do. Three limits remain, and each follows from that rule or from what the helper leaves out. (1) Signal 0 cannot tell the helper whether a member is left, because an ended and unreaped leader is still a member of its group and signal 0 succeeds for it. The helper reads the group number of every process from `/proc/<pid>/stat` instead, which exists on Linux only. (2) When the caller has already reaped the leader, the helper sends no group signal at all, because the number is no longer reserved. A descendant still in that group is then not stopped. In `execute` this happens only if the interrupt arrives after `proc.wait()` has returned. (3) The helper does not ignore SIGINT while it works, as the harness project's cleanup does. A second Ctrl+C during the grace interrupts the stop itself. This distinction matters when interrupted experiments otherwise leave work running or signal an unrelated job.

## Own interruption and cleanup paths

An interruption can arrive after the operating system created a child but before Python assigned the returned Popen object to a local variable. A finally block that sees no registered child cannot clean it up. The small-shell project exposed this window earlier; the runner applies the same explicit ownership reasoning.

During process creation, a temporary SIGINT handler records that an interrupt arrived. Once creation returns and the child object is assigned, the previous handler is restored and the interrupt is replayed. A caught signal handler resets on exec; blocking the signal with a mask would instead be inherited by the child and needs different handling. Already ignored SIGINT is preserved. The runner requires a Python handler or ignored disposition, avoiding replay into an immediate default termination that would bypass Python cleanup.

If the previous handler raises KeyboardInterrupt, the surrounding finally now knows the child. Cleanup temporarily ignores additional SIGINT to keep repeated keyboard interruption from abandoning its resource work. After cleanup, the original exception propagates. An unexpected callback or setup exception likewise propagates after cleaning the owned child. The tests inject a real SIGINT immediately after the real process-creation method returns, not merely a synthetic exception before any child existed.

This is not survival under every signal. Killing the harness with SIGKILL prevents Python cleanup; this library does not install an external SIGTERM lifecycle policy. A cancellation callback that never returns can prevent the next deadline check. Process creation and uninterruptible kernel waits can exceed a requested duration. Python's [subprocess reference](https://docs.python.org/3.12/library/subprocess.html) describes creation-time timeout limitations. Our guarantee is a bounded collection policy with observed cleanup behavior under stated assumptions, not a hard real-time supervisor.

### Step by step: signals, SIGTERM against SIGKILL, and the interrupt window

Three ideas: what a signal is and what each of the three common ones does to a child; why a handler must not re-enter a busy buffered stream; and the "remember, then replay" handling of an interrupt that arrives while a child is being created.

#### Idea 1: a signal asks; SIGKILL does not ask

A **signal** is a small numbered notice that the kernel delivers to a process. For each signal the process has a **disposition**: the default action, ignore, or a handler (a function of its own). The signal(7) manual page lists the defaults: SIGTERM, "Termination signal", default action Term (end the process); SIGKILL, "Kill signal", Term; SIGINT, "Interrupt from keyboard", Term; SIGCHLD, "Child stopped, terminated, or continued", Ign; and "The signals SIGKILL and SIGSTOP cannot be caught, blocked, or ignored" ([signal(7)](https://man7.org/linux/man-pages/man7/signal.7.html)). Python's [signal documentation](https://docs.python.org/3.13/library/signal.html) adds two facts used below: SIGINT's "Default action is to raise KeyboardInterrupt", and "A Python signal handler does not get executed inside the low-level (C) signal handler. Instead, the low-level signal handler sets a flag which tells the virtual machine to execute the corresponding Python signal handler at a later point (for example, at the next bytecode instruction)."

**SIGCHLD has a special default.** The signal table's `Ign` describes ignoring the notification. With the default disposition, `SIG_DFL`, and no other reaper or `SA_NOCLDWAIT` flag, Linux still keeps an exited child's wait status: H003-13 can observe a zombie and later reap it. Explicitly installing `signal.signal(signal.SIGCHLD, signal.SIG_IGN)` changes that policy: terminating children do not become waitable zombies, so their exit statuses cannot be collected later. The `SA_NOCLDWAIT` flag requests the same automatic-discard behavior. Thus "default action ignore" and "explicit SIG_IGN" are not interchangeable for SIGCHLD ([wait(2), Notes](https://man7.org/linux/man-pages/man2/wait.2.html), checked 2026-12-09). Say: "Ignore the notification by default; retain the status for wait. Explicitly ignore SIGCHLD; discard the status automatically." The runner rejects the latter because its WNOWAIT identity reservation needs an exclusively owned, waitable child.

**Say it aloud.** `p.send_signal(signal.SIGTERM)`: "p dot send signal, SIGTERM", pronounced "sig-term". By meaning: "ask the child to end; it may clean up first, or refuse." `p.kill()`: "p dot kill": by meaning, "send SIGKILL: the kernel ends the child; no code of the child runs." `returncode == -15`: "minus fifteen": "terminated by signal 15", from the rule "A negative value `-N` indicates that the child was terminated by signal `N` (POSIX only)" ([subprocess documentation](https://docs.python.org/3.13/library/subprocess.html#subprocess.Popen.returncode)). Do not say "SIGTERM kills the process". It asks; the outcome depends on the child.

**How to think about it.**

1. *What does the child's disposition decide?* With the default, SIGTERM ends it at once, without running any of its cleanup code. With a handler, the child runs the handler and decides what to do (here: remove its scratch file and exit 0). With SIG_IGN, nothing happens.
2. *What can always end a child?* SIGKILL. It cannot be handled, so it also cannot clean up. The scratch file stays.
3. *Why TERM first, then KILL?* TERM gives a well-behaved program the chance to remove temporary files, flush logs, release locks. KILL after a grace interval guarantees an end even for a program that ignores TERM. The runner does exactly this, with a configurable grace.
4. *Why does the parent wait for "ready" before signalling?* A signal that arrives before the child has installed its handler meets the default disposition. The child prints `ready` only after `signal.signal(...)`, and the parent reads that line first.
5. *What does a handled signal turn into?* Whatever the handler does. Here it calls `sys.exit(0)`, so the parent sees 0, not -15. A parent cannot tell "exited 0 after a signal" from "finished normally" by the status alone.

**By hand, every step.** Three children, the same program, three dispositions. State: (alive?, scratch file?, returncode).

| step | child | state before | event | rule | state after |
| --- | --- | --- | --- | --- | --- |
| 1 | default | (yes, yes, —) | SIGTERM | default action Term | (no, yes, −15) |
| 2 | handles | (yes, yes, —) | SIGTERM | handler runs: remove file, write with `os.write`, `sys.exit(0)` | (no, no, 0) |
| 3 | ignores | (yes, yes, —) | SIGTERM | SIG_IGN: nothing | (yes, yes, —) |
| 4 | ignores | (yes, yes, —) | 1.0 s pass; parent's `wait` times out | grace over | unchanged |
| 5 | ignores | (yes, yes, —) | SIGKILL | cannot be caught | (no, yes, −9) |

Check by a different route: the numbers. `signal.SIGTERM` is 15 and `signal.SIGKILL` is 9 on Linux; the negative return codes are minus those numbers. The snippet prints both.

**In Python, line by line.**

<!-- run:H003-16 -->
```python
import os
import signal
import subprocess
import sys
import time

# One child program, three behaviours. It makes a scratch file, reports 'ready', then sleeps.
child = """
import os, signal, sys, time
mode = sys.argv[1]
open('scratch_' + mode, 'w').close()
if mode == 'handles':
    def on_term(signum, frame):
        os.remove('scratch_handles')          # clean up, then exit on purpose
        os.write(1, ('child: got signal ' + str(signum) + ' - removed my scratch file' + os.linesep).encode('utf-8'))
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_term)
elif mode == 'ignores':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
print('ready', flush=True)
time.sleep(30)
"""

def start(mode):
    p = subprocess.Popen([sys.executable, "-c", child, mode], stdout=subprocess.PIPE, text=True)
    assert p.stdout.readline() == "ready\n"   # do not signal before the handler is installed
    return p

for mode in ("default", "handles", "ignores"):
    p = start(mode)
    p.send_signal(signal.SIGTERM)             # the same as p.terminate() on Linux
    try:
        p.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        print(mode + ": still running 1.0 s after SIGTERM; sending SIGKILL")
        p.kill()
        p.wait()
    rest = p.stdout.read()
    p.stdout.close()
    print(mode + ": returncode", p.returncode, "| printed", repr(rest),
          "| scratch file left behind:", os.path.exists("scratch_" + mode))

print("SIGTERM is", int(signal.SIGTERM), "and SIGKILL is", int(signal.SIGKILL))
try:
    signal.signal(signal.SIGKILL, lambda s, f: None)
except OSError as e:
    print("installing a SIGKILL handler:", type(e).__name__, e)
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-16 -->
```text
default: returncode -15 | printed '' | scratch file left behind: True
handles: returncode 0 | printed 'child: got signal 15 - removed my scratch file\n' | scratch file left behind: False
ignores: still running 1.0 s after SIGTERM; sending SIGKILL
ignores: returncode -9 | printed '' | scratch file left behind: True
SIGTERM is 15 and SIGKILL is 9
installing a SIGKILL handler: OSError [Errno 22] Invalid argument
children left: none
```

1. The child program reads its mode from `sys.argv[1]` and creates the file `scratch_<mode>`.
2. In mode `handles` it defines `on_term(signum, frame)`, a handler: a Python signal handler always receives the signal number and the current frame. It removes the scratch file, writes the complete line with one `os.write(1, ...)`, and calls `sys.exit(0)`. Descriptor 1 is stdout; `.encode('utf-8')` supplies bytes and `os.linesep` supplies the newline. This bypasses Python's buffered writer, so the handler does not re-enter it if `ready` is still being flushed. Idea 2 explains that failure. `signal.signal(signal.SIGTERM, on_term)` installs it.
3. In mode `ignores` it installs `signal.SIG_IGN`, which "will simply ignore the given signal".
4. In every mode it prints `ready` and sleeps 30 s.
5. `start(mode)` starts the child and reads one line; `assert ... == "ready\n"` makes sure the handler is in place before any signal is sent.
6. The loop sends SIGTERM with `p.send_signal(signal.SIGTERM)` (the documentation: `terminate()` "On POSIX OSs the method sends SIGTERM to the child") and waits at most 1.0 s.
7. `default`: return code −15, nothing printed, the scratch file left behind.
8. `handles`: return code 0, the handler's line written with `os.write`, the scratch file removed. The parent's label `printed` describes the captured stdout, regardless of which writing function produced it.
9. `ignores`: still running after 1.0 s, so the loop sends SIGKILL with `p.kill()` ("On POSIX OSs the function sends SIGKILL to the child") and reaps. Return code −9, the scratch file left behind.
10. `signal.signal(signal.SIGKILL, ...)` fails with `OSError: [Errno 22] Invalid argument`: the kernel refuses a handler for SIGKILL. That is the "cannot be caught" rule, observed.

**Picture.** Look first at the vertical line at t = 0: SIGTERM is sent to all three children. Each row is one child; the grey part is "running before the signal", the X is where the process ended. The top two rows end within milliseconds: the first by the default action (−15, no cleanup), the second through its handler (0, cleanup done). The dashed bar in the third row is a child that ignores SIGTERM and keeps running until the dotted line, where SIGKILL ends it (−9, no cleanup). Conclude: TERM is a request whose outcome the child decides; KILL is final and skips all cleanup, so it belongs at the end of the grace interval, not at the start.

![Timeline of three children after SIGTERM at t=0: default action ends at once with -15; a handler cleans up and exits 0; an ignoring child runs until SIGKILL at 1 s and ends with -9](../../figures/H003_signal_timeline.png)

**Common mistake.** Sending SIGKILL first "to be sure". The `ignores` row shows what is lost: the scratch file stays. A real child might leave a half-written checkpoint, a lock file, or a GPU context. How to notice: files left behind by tools that "timed out". The repair: SIGTERM, a short grace, then SIGKILL, to the group (previous section).

#### Idea 2: a handler can interrupt a stream that is already busy

The `ready` line in H003-16 proves that the handler was installed. It does not prove that the child's `print('ready', flush=True)` has returned. The bytes can reach the parent's pipe reader while the child is still finishing that call. Sending SIGTERM at that moment exposes a second kind of interruption window.

**Say it aloud.** "Reentrant" means "able to enter the same operation again before an earlier call has finished". "This buffered stream is not reentrant" means "the same thread must not enter it again while it is already using it". Say `os.write(1, message)` as "os dot write, descriptor one, message bytes": "send these bytes through standard output's descriptor without entering Python's buffered stream". Do not say "flush means the call has finished". A reader sees delivered bytes, not the writer's return from a function.

**How to think about it.**

1. *When does a Python handler run?* The low-level signal handler records a pending signal. Python calls the Python function later, in the main thread of the main interpreter. A **bytecode instruction** is one instruction executed by Python's interpreter; a boundary between instructions is one possible place to notice the signal. C code can also check for pending signals while a Python call is still in progress. This is deferred execution, not a promise to wait until the whole call returns ([Python signal documentation](https://docs.python.org/3.13/library/signal.html#execution-of-python-signal-handlers), checked 2026-12-09).
2. *What is the object we could enter twice?* Standard output normally has a text layer over a buffered byte writer. The buffer is Python memory used to hold bytes before sending them onward. While that writer works, it holds a lock that protects its internal state. A handler runs on the same thread as the interrupted write. Another `print` through that writer tries to enter it again. Python raises `RuntimeError` instead ([Python io documentation, Reentrancy](https://docs.python.org/3.13/library/io.html#reentrancy), checked 2026-12-09).
3. *Where can the bad ordering happen here?* CPython 3.13's buffered flush checks pending signals after a raw write, before releasing the buffer's lock. Thus bytes can already be in the pipe while the writer is still busy ([CPython bufferedio.c](https://github.com/python/cpython/blob/3.13/Modules/_io/bufferedio.c), `_bufferedwriter_flush_unlocked` and `_enter_buffered_busy`, checked 2026-12-09). The parent's speed changes how often it encounters that window; it does not change the rule.
4. *What is the smallest reliable experiment?* Make a raw writer raise the signal from inside its own `write`. That places the handler inside the outer buffered operation on every run. No sleep, other process or load-dependent timing decides the order. We catch the intentional error so the demonstration can report it and finish.

**By hand, every step.** Trace the old version of H003-16, whose handler called `print`. "Holds the stream" below means "has entered its buffered operation and has not released its lock". The parent reads a different object, its end of the pipe.

| step | event | who holds the child's buffered stdout? | consequence |
| --- | --- | --- | --- |
| 1 | child starts `print('ready', flush=True)` | child's main thread, in the outer print | the buffer sends `ready` and its newline to the pipe |
| 2 | parent reads `ready` and sends SIGTERM | the outer print can still hold it | receiving bytes does not wait for the print to return |
| 3 | Python checks the pending signal and calls `on_term` | the interrupted outer print still holds it | the handler runs on that same main thread |
| 4 | handler removes `scratch_handles` | the outer print still holds it | the file is gone; reporting and normal exit remain undone |
| 5 | handler tries its own `print` | same thread tries to enter the busy writer again | `RuntimeError` interrupts the handler before `sys.exit(0)` |
| 6 | uncaught exception ends the child | the outer operation unwinds | parent collects status 1 and no handler line on stdout |

The parent can therefore report `returncode 1`, `printed ''`, and `scratch file left behind: False`. Cleanup is half done in the sense that removal succeeded but the message and intended exit did not. The absent file cannot prove the handler completed. This is harder to diagnose from that summary than a failure with a captured explanation: its reporting operation failed too. It is not necessarily a silent crash. H003-16 inherits stderr, where Python normally writes the traceback; its `printed` field summarizes stdout alone. Retain stderr as well when diagnosing such a failure.

Check the causal story by a different route: force the same nested access below. It has no scratch file and catches the exception, so it demonstrates the buffer failure, not the uncaught child's exit status. Its own process exits successfully on purpose.

**In Python, line by line.** [run here] This uses plain Python's standard library. A **raw stream** accepts bytes without a Python buffering layer. A **subclass** supplies selected methods of an existing class. `SignalOnWrite` supplies a byte collector in place of a disk or pipe. `BufferedWriter` adds the buffer under test, and `TextIOWrapper` encodes text into bytes for it.

<!-- run:H003-24 -->
```python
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
```
<!-- out:H003-24 -->
```text
caught: RuntimeError: reentrant call inside <_io.BufferedWriter>
raw received: b'main: ready\n'
handler restored: True
```

1. `import io` supplies stream classes. `import signal` supplies the signal operations.
2. `class SignalOnWrite(io.RawIOBase):` defines a kind of raw stream. Say "SignalOnWrite inherits from io dot RawIOBase". It keeps the base class's close behavior and supplies its own writing behavior.
3. `def __init__(self):` runs when a stream is made; `self` is that instance. `super().__init__()` initializes its base class. `self.data = bytearray()` makes an empty, changeable byte sequence. `self.sent = False` records that this instance has not sent its signal yet.
4. `def writable(self):` answers the wrapper's capability check. `return True` permits writing to this raw stream.
5. `def write(self, data):` receives the bytes offered by the buffer. `self.data.extend(data)` saves them before any signal is raised. `if not self.sent:` selects only the first write. `self.sent = True` closes that gate before the handler runs. `signal.raise_signal(signal.SIGTERM)` sends SIGTERM to this process while the outer buffered write is still active. `return len(data)` reports that all offered bytes were accepted.
6. `raw = SignalOnWrite()` creates the collector. The next line wraps `raw` first in `io.BufferedWriter`, then in `io.TextIOWrapper`. `encoding='utf-8'` chooses text encoding. `newline='\n'` keeps newline bytes fixed. `stream` is the text interface to the same underlying buffer throughout this example.
7. `caught = []` creates a list for the error message. `def on_term(signum, frame):` defines the handler; its required arguments are unused here. Its `try` attempts `print(..., file=stream, flush=True)`: say "print to this stream, then flush". `except RuntimeError as error:` catches the forbidden nested access. `caught.append(...)` records the exception type and message in memory; it performs no stream I/O.
8. `previous = signal.signal(signal.SIGTERM, on_term)` installs the handler and saves the earlier disposition. The outer `try` prints `main: ready` to `stream`. Flushing enters our raw `write`, which raises the signal before returning. The handler's nested print fails and is caught, so the outer write can finish.
9. `finally:` restores the saved disposition even if the outer operation fails. `stream.close()` closes the wrappers and raw stream. The ordinary `raw.data` attribute still holds our saved bytes.
10. The last three prints run after the test stream is closed, through ordinary stdout. `caught[0]` is the saved error. `bytes(raw.data)` shows what reached the raw collector: the outer line alone. The comparison with `previous` checks that the signal disposition was restored. No handler tries to print the diagnosis of its own failed print.

**Two repairs.** H003-16 now builds the whole message, encodes it to bytes, and makes one `os.write(1, ...)` call. For this short message into a pipe with room, it is one system call with no Python output buffer to re-enter. `os.linesep` adds the newline without putting a `\n` escape inside the parent's triple-quoted child source. That escape would otherwise be interpreted once by the parent before the child parses its program. This repair removes this buffer failure; it does not promise that arbitrary writes cannot block, fail or write only a prefix. The [os.write documentation](https://docs.python.org/3.13/library/os.html#os.write), checked 2026-12-09, specifies the returned byte count and notes retries of interrupted system calls.

The other repair makes the handler only record that the signal arrived. The main flow checks the record after returning from the interrupted operation, then does the I/O and cleanup. See the existing `remember` pattern in [Idea 3, the interrupt window](#idea-3-the-interrupt-window-remember-then-replay), H003-17: it records the interrupt first and acts on it after registration. Here is the same forced-write experiment with a Boolean flag instead of I/O in the handler.

<!-- run:H003-25 -->
```python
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
```
<!-- out:H003-25 -->
```text
signal recorded: True
raw received: b'main: ready\nmain: signal received\n'
handler restored: True
```

1. The imports, class, collector and wrappers are identical to H003-24. The first raw write still raises SIGTERM while the buffer is busy; the experiment has not moved the signal to an easier moment.
2. `pending = False` starts a flag, a Boolean used to remember an event. `def on_term(signum, frame):` defines the new handler. `global pending` says that the following assignment changes the outer variable rather than creating a local one. `pending = True` records receipt and returns without touching a stream.
3. `previous = signal.signal(...)` saves and replaces the disposition as before. In the outer `try`, the first print triggers the signal. The handler sets the flag and returns, allowing the raw write and then the whole print to return.
4. Only now does `if pending:` run. The buffer is free, so the main flow's second print can enter it and write `main: signal received`. The collector's `sent` flag prevents another signal on this write.
5. `finally` restores the disposition and closes the stream as before. The final prints show the recorded flag, both lines in the collected bytes, and successful restoration. Compare the extra line with H003-24's missing handler line.

A flag records that at least one signal arrived; it is not an event count. Main-flow cleanup must have a reachable place to check it. These examples do not promise prompt cleanup if the main flow stays blocked indefinitely.

**Common mistake.** "I already used `flush=True`, so it is safe to print in the handler." The forced example uses it on both prints and still catches `RuntimeError`. Flushing sends bytes onward; it does not permit nested entry into the same buffer. Another mistake is adding a sleep in the parent to make the failure rarer. A delay does not prove the child has returned from the call. Repair the handler's access to the stream, or defer its work.

**Why a researcher cares.** A training job might handle SIGTERM by printing `saving checkpoint` and then saving model state. If that print re-enters a busy stream and its exception escapes, the save is never reached. A checkpoint is a saved training state used to resume a run; [Chapter 36's checkpoint discussion](../../../tutorial/36_experiments_one_gpu_to_many.md#363-configuration-and-reproducibility-a-small-module-you-can-understand) explains what it must retain. Replacing `print` with `logging` does not establish safe signal handling: the [logging documentation](https://docs.python.org/3.13/library/logging.html#thread-safety), checked 2026-12-09, warns about locks in signal handlers. The precise failure depends on the configured logging handler; this experiment does not prove every logging call raises this exception or ends the job. Keep the signal handler small, perform saving and reporting in the main flow, and verify the saved checkpoint rather than inferring success from a missing scratch file.


#### Idea 3: the interrupt window: remember, then replay

**Say it aloud.** "A SIGINT arrived between process creation and registration": by meaning, "the user pressed Ctrl+C after the kernel created the child but before our variable `child` pointed to it, so a `finally` block would see `None` and could not clean it up."

**How to think about it.**

1. *What is the window?* The time between "the operating system created the child" and "Python stored the `Popen` object in our variable". An exception raised inside it leaves a child that no code knows about.
2. *What does the runner do?* During creation it installs a handler that only records "an interrupt arrived". After the child is stored, it puts the previous handler back and, if an interrupt was recorded, raises the signal again ("replays" it) with `signal.raise_signal`, which "Sends a signal to the calling process". Now the exception happens when the `finally` block already knows the child.
3. *Why not block SIGINT instead?* The original text: a blocked signal mask "would instead be inherited by the child and needs different handling", while "A caught signal handler resets on exec". signal(7) confirms: on exec, "the dispositions of handled signals are reset to the default", while "the dispositions of ignored signals are left unchanged".
4. *What is the smallest experiment?* No child at all: a function appends "child created", raises SIGINT against itself, then appends "child registered". Without protection the second entry never happens.

**By hand, every step.** State: (log, pending interrupts).

| step | state before | event | rule | state after |
| --- | --- | --- | --- | --- |
| 1 | ([], []) | unprotected: "child created" | | (["child created"], []) |
| 2 | (["child created"], []) | SIGINT arrives | default handler raises KeyboardInterrupt now | registration skipped |
| 3 | | protected: handler := remember | | ([], []) |
| 4 | ([], []) | "child created" | | (["child created"], []) |
| 5 | (["child created"], []) | SIGINT arrives | remember handler appends 2 | (["child created"], [2]) |
| 6 | as above | "child registered" | | (["child created", "child registered"], [2]) |
| 7 | as above | restore old handler; replay | old handler raises KeyboardInterrupt | log gains "KeyboardInterrupt, after registration" |

(2 is the number of SIGINT on Linux.)

<!-- run:H003-17 -->
```python
import signal

signal.signal(signal.SIGINT, signal.default_int_handler)   # Python's usual Ctrl+C behaviour, set explicitly
log = []

def create_and_register():
    """Stands in for 'start the child, then store the Popen object'. A Ctrl+C arrives in between."""
    log.append("child created")
    signal.raise_signal(signal.SIGINT)        # the interrupt lands in the window
    log.append("child registered")

# Without protection: the default handler raises KeyboardInterrupt inside the window.
log.clear()
try:
    create_and_register()
except KeyboardInterrupt:
    log.append("KeyboardInterrupt")
print("unprotected:", log)

# With the runner's idea: remember the interrupt, finish registering, then replay it.
log.clear()
previous = signal.getsignal(signal.SIGINT)
pending = []
signal.signal(signal.SIGINT, lambda signum, frame: pending.append(signum))
try:
    create_and_register()
finally:
    signal.signal(signal.SIGINT, previous)    # put the old handler back first
    try:
        if pending:
            signal.raise_signal(signal.SIGINT)   # replay: the old handler now raises
    except KeyboardInterrupt:
        log.append("KeyboardInterrupt, after registration")
print("protected:  ", log)
print("handler restored:", signal.getsignal(signal.SIGINT) is previous)
```
<!-- out:H003-17 -->
```text
unprotected: ['child created', 'KeyboardInterrupt']
protected:   ['child created', 'child registered', 'KeyboardInterrupt, after registration']
handler restored: True
```

1. `signal.signal(signal.SIGINT, signal.default_int_handler)` sets Python's usual Ctrl+C behaviour explicitly. Python installs it at start-up only "if the parent process has not changed it" (signal documentation); a parent that ignores SIGINT would otherwise change this snippet's output.
2. `create_and_register()` appends "child created", sends SIGINT to its own process with `signal.raise_signal`, then appends "child registered".
3. Unprotected run: the log is `['child created', 'KeyboardInterrupt']`. Registration never happened: in a runner, this is the lost child.
4. Protected run: `previous = signal.getsignal(signal.SIGINT)` saves the current handler. The new handler, a `lambda`, appends the signal number to `pending`.
5. `create_and_register()` now completes: both entries are logged.
6. The `finally` block restores `previous`, then replays the interrupt; the old handler raises `KeyboardInterrupt`, which the inner `except` records.
7. `handler restored: True` confirms restoration of the handler saved in `previous`, after the snippet explicitly installed `signal.default_int_handler`. It does not compare with the disposition present on entry to the program. Starting with SIGINT ignored would still print `True`, although the entry disposition was replaced.

**Why a researcher cares.** Long experiments are stopped with Ctrl+C. The repository's terminal lesson runner catches `KeyboardInterrupt` and calls `stop_group` ([code/research/lesson.py](../../../code/research/lesson.py)). That helper handles the tested early-leader-exit case and, since 2026-12-09, keeps the leader unreaped through the last group signal; see the limits of that code example in "Hold identity". It does not implement the harness project's deferred-SIGINT registration scheme. If an interrupt lands before registration, a training process can remain after its launcher exits and hold resources needed by the next experiment.

## Worked examples

### 1. Preserve an existing argument vector

From the workspace root:

```console
python3 -B harness/projects/03_command_runner/runner.py -- /usr/bin/printf '%s\n' 'two words' '' '*.txt'
```

Your outer Bash processes the written quotes first. It gives the runner literal strings; the runner then gives printf those strings as argv elements. The output bytes are seventeen bytes: nine characters in `two words` plus newline, one empty line, and five characters in `*.txt` plus newline. No glob expansion occurs inside the runner. The JSON reports state exited, returncode zero, stdout_read seventeen, empty stderr, and both output EOFs. Its base64 stdout is `dHdvIHdvcmRzCgoqLnR4dAo=`.

### 2. One byte proves overflow

Set B=5 and let the child write six x bytes. The parent may read all six at once or receive smaller fragments. It retains five, observes at least the sixth, marks stdout truncated, and stops with output_limit. Its observed stdout count is six under this read rule; later producer output, if any, is not counted. If the stream instead has exactly five x bytes and EOF, it can complete without truncation. The distinction is the extra observation, not how many bytes happen to fill the buffer.

### 3. A zero-status leader can accompany timeout

A child forks one descendant. The descendant retains stdout and ignores TERM; the leader exits zero. The supervisor observes the leader through WNOWAIT but sees no stdout EOF. At its deadline it stops collecting, sends TERM then KILL to the original group, and finally reaps the leader. The recorded state is timeout, leader returncode zero, and capture_eof false. A separate test worker adopts and reaps its own orphaned descendant to verify the KILL outcome. That test-only subreaper setting is local to the worker, not a host-wide configuration change.

### 4. A path check demonstrates its own limit

The test workspace has a symlink pointing to an owned sibling directory. Requesting that symlink as the starting cwd is rejected. Running a permitted Python program from the accepted workspace and asking it to read an absolute filename in the same sibling directory succeeds. These two results are consistent: the check constrains the initial directory selection, while ordinary process authority still permits the read. A policy document describing a workspace boundary would be insufficient without actual filesystem enforcement.

### 5. A timeout does not undo a write

Imagine an approved program writes a file, then waits forever. Killing it after the deadline does not remove the file. A model retry may repeat another side effect, overwrite a result, or encounter a partial artifact. The earlier keyed-counter tool had an owner-enforced atomic receipt; a generic command has no equivalent built in. Before integrating the two components, specify the command's own idempotency or reconciliation contract. Do not copy a call ID into a log and claim exactly-once command effects.

### Step by step: the five worked examples, reproduced

Examples 2 and 4 were reproduced earlier in this layer (the capture tables of snippet H003-09, and the symlink and outside-read of H003-05). This part slows down example 1 (seventeen bytes) and example 3 (a zero-status leader with a timeout), and adds the questions to ask for example 5.

**A correction to the text above.** "From the workspace root" means the `prereq/` folder for these relative paths, not this repository's root. On 2026-12-08, the example command run from the repository root exited 2 and reported `[Errno 2] No such file or directory` for `harness/projects/03_command_runner/runner.py`. From `prereq/`, using `OMP_NUM_THREADS=4 ../.venv/bin/python -B` in place of `python3 -B`, it exited 0 and printed the JSON record reproduced below: `stdout_read` is 17 and `stdout_base64` is `dHdvIHdvcmRzCgoqLnR4dAo=`.

#### Example 1: counting seventeen bytes

**Say it aloud.** The original command `runner.py -- /usr/bin/printf '%s\n' 'two words' '' '*.txt'`: "runner dot py, dash dash, slash usr slash bin slash printf, the format percent s backslash n, then three arguments: two words, the empty string, star dot t x t." By meaning: "run printf with a format that prints each argument followed by a newline, and three literal strings as arguments." The `--` tells the runner's own option parser that everything after it belongs to the command.

**How to think about it.**

1. *Who removes the quotes?* Your outer shell, before the runner starts. The runner receives `two words` (9 characters, with a space), an empty string, and `*.txt`, and passes them on unchanged.
2. *Why does `*.txt` stay literal?* Wildcard expansion is a shell feature. The quotes stopped the outer shell; the runner never uses a shell.
3. *What exactly is printed?* Each argument, then one newline byte.

**By hand, every step.**

1. `two words`: t, w, o, space, w, o, r, d, s = 9 bytes; plus newline = 10. (Each ASCII character is one byte in UTF-8.)
2. The empty string: 0 bytes; plus newline = 1.
3. `*.txt`: *, ., t, x, t = 5 bytes; plus newline = 6.
4. Total: 10 + 1 + 6 = 17. (Addition.)
5. Check by a different route: base64 makes 4 characters from each 3 bytes; 17 bytes = 5 full groups of 3 (15 bytes, 20 characters) plus 2 bytes, which give 3 characters and one `=` of padding, so 24 characters in all. The original's string `dHdvIHdvcmRzCgoqLnR4dAo=` has 24 characters and ends in one `=`.

Slow down that last partial group. The final two bytes are `t` and newline: 116 and 10. Their eight-bit forms are `01110100` and `00001010`. Joining them gives sixteen bits, `0111010000001010`. Cut into groups of six: `011101`, `000000`, and four leftover bits `1010`. Append two zero bits on the right to finish the third group: `101000`. The group values are 29, 0 and 40, whose alphabet entries are `d`, `A` and `o`. There is no fourth group of input bits, so `=` fills the fourth character position: `dAo=`. The decoder removes the two zero pad bits; it does not append a zero byte. [RFC 4648 §4](https://www.rfc-editor.org/rfc/rfc4648.txt), checked 2026-12-08, specifies "three characters followed by one \"=\" padding character" for a sixteen-bit final group. H003-18 checks the bit construction against `b64encode`.

**In Python, line by line.** The snippet's child plays the role of `printf '%s\n'`, because snippets start only `sys.executable`.

<!-- run:H003-18 -->
```python
import base64
import os
import subprocess
import sys

# Stand-in for /usr/bin/printf '%s\n': a child that writes each argument followed by a newline.
printf_like = "import sys; sys.stdout.buffer.write(b''.join(a.encode() + b'\\n' for a in sys.argv[1:]))"
args = ["two words", "", "*.txt"]
done = subprocess.run([sys.executable, "-c", printf_like, *args], capture_output=True)
out = done.stdout
print("argv elements after the program:", args)
for a in args:
    print(f"  {a!r:12} -> {len(a.encode())} bytes + 1 newline = {len(a.encode()) + 1}")
print("total bytes:", len(out))
print("stdout:", out)
print("base64:", base64.b64encode(out).decode("ascii"))
tail_bits = "".join(format(byte, "08b") for byte in out[-2:])
padded = tail_bits + "00"                 # finish the third six-bit group
groups = [padded[i:i + 6] for i in range(0, 18, 6)]
values = [int(group, 2) for group in groups]
alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
manual = "".join(alphabet[value] for value in values) + "="
print("tail bits:", tail_bits, "| groups:", groups, "| values:", values)
print("tail base64:", manual, "| matches encoder:", manual == base64.b64encode(out[-2:]).decode("ascii"))
print("returncode:", done.returncode, "| stderr:", done.stderr)
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
```
<!-- out:H003-18 -->
```text
argv elements after the program: ['two words', '', '*.txt']
  'two words'  -> 9 bytes + 1 newline = 10
  ''           -> 0 bytes + 1 newline = 1
  '*.txt'      -> 5 bytes + 1 newline = 6
total bytes: 17
stdout: b'two words\n\n*.txt\n'
base64: dHdvIHdvcmRzCgoqLnR4dAo=
tail bits: 0111010000001010 | groups: ['011101', '000000', '101000'] | values: [29, 0, 40]
tail base64: dAo= | matches encoder: True
returncode: 0 | stderr: b''
children left: none
```

1. `printf_like` writes, for each argument after the program text, its UTF-8 bytes followed by `b'\n'`, as one `bytes` object to `sys.stdout.buffer`.
2. `subprocess.run([sys.executable, "-c", printf_like, *args], capture_output=True)`: the `*args` spreads the three strings into the list as three separate elements.
3. The loop prints the per-argument count from the trace: 10, 1, 6.
4. `len(out)` is 17; `out` is `b'two words\n\n*.txt\n'`; its base64 is `dHdvIHdvcmRzCgoqLnR4dAo=`, the original's value.
5. `out[-2:]` selects the final two bytes. `format(..., "08b")` gives eight bits per byte, and `join` concatenates them. `padded` adds the two pad bits; `range(0, 18, 6)` selects the three groups, and `int(group, 2)` turns them into alphabet indices. `manual` appends the padding character and is checked against the encoder.

The real runner, run once on the machine that wrote this layer (from the `prereq/` folder of this repository, which is the "workspace root" for the original commands; `[run here]`, Python 3.13.5), printed

```text
{"capture_eof": true, "error": null, "ok": true, "returncode": 0, "state": "exited", "stderr_base64": "", "stderr_read": 0, "stderr_truncated": false, "stdin_closed_early": false, "stdin_written": 0, "stdout_base64": "dHdvIHdvcmRzCgoqLnR4dAo=", "stdout_read": 17, "stdout_truncated": false}
```

#### Example 3: timeout with leader status zero

**Say it aloud.** "State timeout, return code zero, capture end of file false": by meaning, "the supervisor stopped because its deadline passed; the leader had ended normally with status 0; stdout never reached end of file."

**How to think about it.**

1. *How can all three be true at once?* The leader exits 0 quickly, but a descendant it started holds stdout open and ignores TERM. Exit is observed; end of file never comes; the deadline passes.
2. *Why does the supervisor read the status only at the end?* It observes the exit with WNOWAIT (section "Hold identity", idea 2) so that the group ID stays reserved until the last group signal.
3. *What ends the descendant?* SIGTERM is ignored; SIGKILL to the group ends it.

**By hand, every step.** State: (exit observed, end of file, stopping reason).

| step | state before | event | rule | state after |
| --- | --- | --- | --- | --- |
| 1 | (no, no, —) | leader starts the descendant and exits 0; descendant installs SIG_IGN and writes `ready` | WNOWAIT sees exit; parent reads acknowledgement | (yes, no, —) |
| 2 | (yes, no, —) | loop checks | normal completion needs end of file too | (yes, no, —) |
| 3 | (yes, no, —) | deadline passes | stop with reason timeout | (yes, no, timeout) |
| 4 | | TERM to the group | descendant ignores it | descendant alive |
| 5 | | after 0.1 s, nonblocking read still would block; then KILL to the group | a writer survived the grace; KILL cannot be caught | descendant ends |
| 6 | | `p.wait()` | reaps the leader | returns 0 |

<!-- run:H003-19 -->
```python
import os
import selectors
import signal
import subprocess
import sys
import time

# Only the descendant writes "ready", AFTER installing its TERM-ignore disposition.
leader = """
import subprocess, sys
code = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(30)"
subprocess.Popen([sys.executable, '-c', code], stderr=subprocess.DEVNULL)
"""
with selectors.DefaultSelector() as sel:
    p = subprocess.Popen([sys.executable, "-c", leader], stdout=subprocess.PIPE, start_new_session=True)
    try:
        os.set_blocking(p.stdout.fileno(), False)
        sel.register(p.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + 1.0
        state, eof, seen_exit = None, False, False
        received = bytearray()
        while state is None:
            if time.monotonic() >= deadline:
                state = "timeout"
                break
            if os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                seen_exit = True              # observe without releasing the group identity
            if seen_exit and eof:
                state = "exited"
                break
            for key, _ in sel.select(timeout=0.02):
                try:
                    data = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                if data:
                    received.extend(data)
                else:
                    eof = True
                    sel.unregister(key.fileobj)
        ready = received == b"ready\n"
        assert ready and seen_exit and not eof, "fixture did not reach the intended state"
        print("descendant acknowledged TERM-ignore:", ready)
        print("stopping reason:", state, "| leader exit observed:", seen_exit, "| stdout end of file:", eof)
        os.killpg(p.pid, signal.SIGTERM)
        time.sleep(0.1)
        try:
            os.read(p.stdout.fileno(), 1)
        except BlockingIOError:
            print("stdout still has a writer after TERM grace:", True)
        else:
            raise AssertionError("expected an empty pipe held open by the descendant")
    finally:
        # Keep the leader unreaped until this final group signal, including on assertion failure.
        try:
            os.killpg(p.pid, signal.SIGKILL)
        finally:
            p.stdout.close()
            p.wait()
print("leader returncode, read only now:", p.returncode)
for _ in range(500):
    try:
        os.killpg(p.pid, 0)                   # observation only after reaping
    except ProcessLookupError:
        print("processes left in the group: none")
        break
    time.sleep(0.01)
else:
    raise AssertionError("group cleanup not confirmed")
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
else:
    raise AssertionError("a direct child remained")
```
<!-- out:H003-19 -->
```text
descendant acknowledged TERM-ignore: True
stopping reason: timeout | leader exit observed: True | stdout end of file: False
stdout still has a writer after TERM grace: True
leader returncode, read only now: 0
processes left in the group: none
children left: none
```

1. The descendant installs `SIG_IGN`, prints `ready` with a flush, and keeps stdout open while it sleeps. The leader exits zero. The parent accumulates byte chunks, so the acknowledgement may arrive in fragments.
2. The selector watches nonblocking stdout. WNOWAIT observes leader exit without consuming its status. At the deadline, assertions require the complete acknowledgement, leader exit and no EOF before the code claims the intended history.
3. TERM is sent only after that acknowledgement. After the grace, `os.read(..., 1)` raises `BlockingIOError`: the pipe is empty but still has a writer. Since the leader has exited and this fixture starts one descendant, that descendant still holds stdout after TERM.
4. The `finally` block sends group KILL before reaping the leader, even if a check fails. The leader's return code is still zero. The subsequent empty-group observation confirms no member remains. This goes beyond the old output, which could look identical when TERM arrived before the descendant installed its disposition.
5. The final direct-child check catches an unreaped child. No signal that changes a process is sent after reaping. The group check cannot cover a descendant that leaves the group, which this fixture does not do.

#### Example 5: the questions to ask about a timeout and a file

**Say it aloud.** "The deadline expired and the process was killed": by meaning, "we stopped waiting and ended the process; we did not undo anything it did."

**How to think about it.** Ask, in order: (1) What effects can this command have (files, network, other processes)? (2) Which of them could have happened before the kill? (3) Is there a record that tells me which did (a receipt, as in lesson 002's keyed counter)? (4) If I retry, does a second run repeat, overwrite or conflict with the first? (5) If I cannot answer (3), the honest result is "unknown", and a retry needs an idempotency or reconciliation design first.

## Read the code and the observed record

In [runner.py](../projects/03_command_runner/runner.py), `_validate` snapshots and checks input, `_register_before_sigint` handles the creation window, the selector loop moves bounded byte chunks, `_observe` preserves waitable identity, and `_cleanup` performs the last signals before reaping. `Result.protocol` separates bytes from display. This decomposition puts a named ownership responsibility at each transition.

Run the [tests](../projects/03_command_runner/test_runner.py) and [verifier](../projects/03_command_runner/verify.py):

```console
python3 -B harness/projects/03_command_runner/test_runner.py
python3 -B harness/projects/03_command_runner/verify.py --check
```

The project records 28 named tests and deterministic observations for the two descendant scenarios and the cwd boundary. It includes full-pipe and binary fixtures, invalid inputs, setup/callback faults, spawn interruption, repeated descriptor checks, exact/overflow budgets, and a deliberately violated reaping contract. The record hashes implementation, tests, fixture, verifier, and protocol. Read the report (not included in public edition) for the actual host/runtime and the remaining unverified behavior. Passing tests do not convert an ordinary process runner into a hostile-code sandbox or a working real-model agent.

### Step by step: reading the runner with this layer's ideas

**A correction to the text above.** Run both relative test commands from `prereq/`, using `OMP_NUM_THREADS=4 ../.venv/bin/python -B` instead of `python3 -B`. On 2026-12-08, both commands exited 2 from the repository root with `[Errno 2] No such file or directory`. From `prereq/`, `test_runner.py` exited 0 and its tail was:

```text
Ran 28 tests in 1.610s

OK
```

From the same folder, `verify.py --check` exited 1 and printed:

```text
record differs from current runtime, sources, or test evidence
```

The tests passed; the saved runtime-specific record did not match this run. Do not overwrite the historical record to hide the mismatch. The separate 2026-12-08 x86_64 record (not included in this public edition), made with `.venv/bin/python`, differs from `results.json` only in machine and Python version after every field was compared. Fresh `verify.py --check` runs pointed at the new file passed all 28 tests with both `.venv/bin/python -B` and `python3 -B`; RECORDS.md (not included in public edition) gives the commands and limits.

**Say it aloud.** "`_observe` preserves waitable identity": by meaning, "the function looks at the leader's exit with `waitid(..., WEXITED | WNOHANG | WNOWAIT)` and reaps nothing, so the leader's PID, which is also the group ID, cannot be reused yet." "`_cleanup` performs the last signals before reaping": "close our pipe ends, TERM to the group, grace, KILL to the group, and only then `wait`."

**How to think about it.** Read each function of [runner.py](../projects/03_command_runner/runner.py) with one question: which ownership does it hold, and which idea of this layer explains it?

| part of runner.py | what it holds or decides | idea in this layer | snippet |
| --- | --- | --- | --- |
| `_validate` | argv is a list of strings with an absolute program path; env defaults to `PATH` and `LC_ALL`; cwd resolves inside the workspace | "Specify the action", ideas 1, 2 and 5 | H003-01, H003-05 |
| `Popen(..., shell=False, start_new_session=True, close_fds=True)` | no shell; a new session and group; no inherited descriptors except 0, 1, 2 | ideas 2 and "Hold identity" idea 4 | H003-01, H003-15 |
| the selector loop | reads stdout and stderr and writes stdin as each becomes ready | "Derive the pipe deadlock", ideas 2 and 3 | H003-07, H003-08 |
| `room + 1` read size, `data[:room]`, the truncation flag | the capture bound and the one-byte probe | "Prove the local capture bound" | H003-09 |
| `_observe` | exit observed without reaping | "Separate EOF, exit", idea 2; "Hold identity", ideas 1 and 2 | H003-12, H003-13 |
| `_register_before_sigint` | the interrupt window: remember, then replay | "Own interruption", idea 3 | H003-17 |
| `_cleanup` | close pipes, TERM to group, grace, KILL to group, then `wait` | "Own interruption", idea 1; "Hold identity", idea 4 | H003-16, H003-19 |
| `Result.protocol` | raw bytes carried as base64, not rendered | "Keep bytes", idea 2 | H003-10 |

The project's tests are named after the same ideas: `test_02_both_full_output_pipes_are_drained`, `test_07_eof_does_not_mean_child_exit`, `test_12_cancel_ready_child_that_ignores_term`, `test_15_real_sigint_during_spawn_is_deferred_until_registration`, `test_26_group_signals_precede_reaping` ([test_runner.py](../projects/03_command_runner/test_runner.py)). Run from the `prereq/` folder of this repository (the "workspace root" of the commands above), on the machine that wrote this layer with Python 3.13.5, `python3 -B harness/projects/03_command_runner/test_runner.py` ended with `Ran 28 tests in 1.567s` and `OK` (`[run here]`). `verify.py --check` printed `record differs from current runtime, sources, or test evidence`: the stored record names Python 3.12.3 on aarch64 (see the report (not included in public edition)), and a different runtime is a different observation. That message is the verifier doing its job, not a failure of the tests.

## Translation practice

Translate “run this command” into executable, argv, environment, cwd, input bytes, budgets, and authorized effects. If one of these is unspecified, identify the default explicitly.

Translate “stdout is finished” into “the read endpoint returned zero bytes after all writers closed and queued data was drained.” State why that does not prove the leader exited.

Repair “the timeout guarantees the tool changed nothing.” The supervisor stopped collecting and attempted termination according to its policy; the process may already have performed persistent effects.

Repair “only 64 KiB is allowed.” Say whether you mean each captured stream, both captured streams together, input size, child memory, kernel buffers, or disk output. A number without its counted object is not an enforceable resource contract.

## Exercises

1. Specify argv for a literal empty argument, a literal asterisk, and a string containing a newline. Explain which outer-shell quotes are needed for the CLI and why those quote characters are not stored in argv.
2. Explain why `shell=False` with `/bin/bash`, `-c`, and supplied source still executes shell source. Which boundary does direct argv actually protect?
3. Draw the wait cycle when the parent reads stdout fully before stderr and the child fills stderr first. Then give the analogous input/output cycle.
4. For quota B=8, current captured count c=6, and next read returning k=3, compute the request bound, appended count, new stored count, observed count increment, and truncation outcome. Prove the invariant for arbitrary allowed c.
5. Compare an empty output at B=0, one output byte at B=0, exactly eight bytes at B=8, and nine bytes at B=8. Which must overflow, and which require EOF before normal completion can be established?
6. A command writes a two-byte UTF-8 character and capture stops after its first byte. Explain why the stored byte prefix can be correct even though it is not valid complete text. What does base64 preserve and what does it not establish?
7. Give one execution with EOF before leader exit and one with leader exit before EOF. State the expected runner stopping condition in each.
8. The result says timeout, returncode zero, and capture_eof false. Give a coherent process/descriptor history producing all three. Why would using only returncode be misleading?
9. Derive why group signals must precede direct-child reaping in this design. Explain the exclusive-reaper precondition and why checking ownership once is insufficient against a concurrent reaper.
10. Describe the spawn/registration interrupt window and the actual regression test. Why not simply block SIGINT without accounting for the child's inherited mask?
11. Distinguish bytes written to stdin from bytes consumed by the child. What should a higher-level tool do if complete consumption is part of its contract?
12. An accepted command can read an absolute file outside its starting workspace. Is the cwd validator necessarily broken? Name the missing enforcement layer and the trusted computing base.
13. A process changes a file, emits one byte, then hangs. What does timeout establish about that file? Contrast retrying this command with the earlier keyed counter.
14. State the missing evidence behind each claim: “all descendants are stopped,” “the whole job finishes in exactly five seconds,” “there is a globally ordered transcript,” and “the model solved the task because ok is true.”

## Worked solutions

1. A CLI suffix such as `'' '*' $'a\nb'` gives three strings: length zero, one literal asterisk, and a/newline/b. Bash consumes quote syntax while constructing arguments. The runner receives those values and does not parse them again. A programmatic caller supplies the three strings directly without inventing shell quotes inside them.
2. Bash is an interpreter, and `-c` explicitly asks it to parse the following string as source. shell=False prevents Python from implicitly introducing another shell parse; it does not disable the selected executable's semantics. Authorizing interpreters and their source is a separate policy decision.
3. The parent waits for stdout EOF, which requires the child to finish or close its writer. The child is blocked on a full stderr pipe, whose space requires the parent to read stderr. The input/output cycle similarly has the parent blocked writing stdin while the child is blocked writing stdout. Multiplex both output reads and pending input writes instead of imposing those whole-stream orders.
4. The maximum request is min(65536,8−6+1)=3. Three bytes are observed, only two are appended, c becomes eight, and overflow is established by the third byte. In general `c+min(k,B−c)≤B`, and nonnegative terms preserve the lower bound. This proves stored payload bounds; it does not count unobserved producer output or total memory.
5. Empty output at zero quota may complete after EOF and leader exit. One byte at zero quota must overflow. Exactly eight bytes at quota eight can complete once EOF and leader exit are observed. Nine bytes at quota eight must overflow when the ninth is read. Filling the quota exactly is not itself evidence of excess.
6. The quota is in bytes, not decoded characters, so retaining the exact prefix obeys the capture contract. A strict UTF-8 decoder can correctly reject that incomplete sequence. Base64 preserves the byte values reversibly and keeps raw controls out of the JSON display. It supplies no encryption, content authenticity, instruction authority, or proof that the producer emitted its full intended output.
7. A live child closes stdout/stderr and sleeps: EOFs occur first, and collection continues until leader exit, cancellation, or deadline. A leader exits after forking a descendant that retains a writer: exit occurs first, and collection continues until output EOFs or a stopping limit. Both events are needed for normal completion in this design.
8. The zero-exit leader leaves a descendant holding stdout. WNOWAIT observes the zero status while the pipe stays open. The deadline expires before EOF, so timeout is recorded; group cleanup stops the descendant, then waiting returns the leader's stored zero status. Returncode alone would hide the supervisor's failure to observe completion within its collection budget.
9. Reaping releases the numeric identity and may permit PID reuse. Holding the direct child unreaped reserves the leader PID, which names the group created for this job, until the final group signal. Another reaper would destroy that premise. A probe can detect prior loss but cannot prevent another thread from reaping immediately afterward, so exclusive ownership is required throughout, not merely at one check.
10. The OS can create the process before Popen returns to the assignment. SIGINT in that interval could raise while the local child variable is still None. The regression wraps the real creation method, sends a real SIGINT after it created the child, and checks that cleanup reaps the registered child. A temporary remembering handler defers the exception until registration. Blocking the signal would give the child a blocked mask unless deliberately corrected, changing the child's execution contract.
11. A successful parent write means the kernel accepted bytes into the pipe, not that the program read or validated them. If full consumption matters, the application needs an acknowledgment or a protocol result establishing it, with appropriate failure checks. Exit zero and a full stdin_written count alone cannot prove semantic consumption.
12. No. The validator's stated job is selecting an initial directory inside the workspace. Filesystem confinement requires actual OS-enforced restrictions, whose design must cover symlinks, races, file-descriptor access, and other namespaces/resources as relevant. The present trusted computing base includes Python, the runner, OS/kernel, selected program, trusted callbacks, and filesystem actors; it does not resist an arbitrary hostile program with the user's authority.
13. Timeout establishes the supervisor's stopping decision and reported cleanup observations. It does not roll back the file change. Retrying can repeat or alter persistent effects. The counter's key and atomic owner-side receipt made that particular effect deduplicatable; the generic command has no such contract. Inspect/reconcile the operation or design a conditional/idempotent tool before automatic retries.
14. Original-group signals do not cover descendants that escape to new groups/sessions. Scheduling, process creation, callbacks, cleanup grace, and uninterruptible kernel waits prevent an exact five-second completion promise. Separate stdout/stderr capture preserves each stream's order but supplies no total cross-stream order. Finally, ok only reports normal leader completion with status zero; a task evaluator still needs the user's acceptance criteria and independent evidence of correct artifacts or effects.

## Checkpoint

Advance when you can draw the parent/child descriptor ownership, explain both full-pipe deadlocks, prove the capture bound, and predict the two descendant tests without executing them. Explain the difference between observed completion, bounded collection, process-group cleanup, and OS isolation. Then reproduce the verifier, inspect raw bytes through the explicit result protocol, and identify what would be needed to connect this component to policy, a real model, durable jobs, and independently evaluated coding tasks.

## Thinking like a researcher

### Questions to ask every time

Before you start a process, and again when you read a result, ask these in order:

1. Which program file runs, named by an absolute path? Which argv, element by element? Is any element a string that some program will parse again (a shell, `-c`, an interpreter)?
2. Which environment does the child get: inherited, or an explicit mapping? Does it contain a secret the child does not need?
3. Which starting directory, and do I know that this choice confines nothing?
4. Where do streams 0, 1 and 2 go? Will anything read both output pipes while the child runs?
5. Which deadline, on which clock, and what happens when it passes: kill only the direct child, or the whole group?
6. Did I observe end of file on every output AND the leader's exit? Which one came first?
7. Which signals, in which order, with how much grace? Can the child clean up?
8. Did I reap my child only after the last group signal? Did I prove the group is empty?
9. Which bytes did I store, which did I observe, and which might I never have seen?
10. What effects may have happened that no exit status reports?

### Where this lives in real systems

- Chapter 58's code-execution helper `trusted_subprocess` ([code/evals/scorers.py](../../../code/evals/scorers.py), line 84) uses `start_new_session=True`, an explicit small environment, and `os.killpg(p.pid, signal.SIGKILL)` on timeout. Chapter 58 itself ([tutorial/58_building_evals_from_scratch.md](../../../tutorial/58_building_evals_from_scratch.md)) says why this is not a sandbox: "The helper does not deny network access or host filesystem access."
- The repository's terminal lesson runner `execute` ([code/research/lesson.py](../../../code/research/lesson.py)) streams output and starts a new session. On Ctrl+C, `stop_group` sends group TERM, watches the leader without reaping it (`waitid` with WNOWAIT), counts the other group members from `/proc` through the grace, sends KILL if anything remains, and reaps the leader last. Its tests cover a TERM-ignoring child left by an exited leader and record that both group signals are sent while the leader is unreaped. Since 2026-12-09 this follows the harness project's unreaped-leader rule; before that date it reaped first (see "Hold identity"). Descendants that move out of the group remain outside its reach, and nothing is sent when the caller has already reaped the leader.
- Chapter 61 ([tutorial/61_eval_and_test_infrastructure.md](../../../tutorial/61_eval_and_test_infrastructure.md)) requires runners to "enforce a process timeout" and to "retain partial attempts when the runner is killed".
- Chapter 36 ([tutorial/36_experiments_one_gpu_to_many.md](../../../tutorial/36_experiments_one_gpu_to_many.md)) runs worker processes through a launcher that "must terminate the remaining workers".
- Harness lesson [004](004_real_models_tool_calls_and_transport.md) runs one fixed command through this lesson's runner and keeps the API credential out of the child's environment.

### A small investigation

**Question.** How many bytes can a child write to a stdout pipe that nobody reads before it blocks?

**Prediction, written first.** For a pipe with the 65536-byte capacity measured in H003-06, I predict exit within one second at the selected sizes up to that capacity, and a timeout at the selected larger sizes. The mechanism predicts a blocked write above capacity while the pipe stays unread; the timed observation alone cannot establish permanent blocking.

**Method.** For several sizes n, start a child that writes n bytes to stdout and flushes; the parent does NOT read; wait at most 1 s for the child to exit; then kill (harmless if it already ended), drain the pipe with `communicate`, and reap.

**Criterion, decided before running.** Test 1000, 65535, 65536, 65537 and 100000 bytes. The first three should exit within one second; the last two should time out. A different result challenges this prediction for this setup. Agreement on these five inputs does not establish a result for every size.

<!-- run:H003-20 -->
```python
import os
import subprocess
import sys

def finishes_alone(n):
    """Does a child that writes n bytes to an unread stdout pipe exit within 1 s?"""
    code = f"import sys; sys.stdout.buffer.write(b'x' * {n}); sys.stdout.flush()"
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    try:
        p.wait(timeout=1.0)
        result = True
    except subprocess.TimeoutExpired:
        result = False
    p.kill()                                  # no effect if it already ended
    p.communicate()                           # drain and reap in every case
    return result

prediction = 65536
print("predicted boundary for the five trials:", prediction)
for n in (1000, 65535, 65536, 65537, 100000):
    print(f"n = {n:6}: exits within 1.0 s without a reader: {finishes_alone(n)}")
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
else:
    raise AssertionError("a direct child remained at the final check")
```
<!-- out:H003-20 -->
```text
predicted boundary for the five trials: 65536
n =   1000: exits within 1.0 s without a reader: True
n =  65535: exits within 1.0 s without a reader: True
n =  65536: exits within 1.0 s without a reader: True
n =  65537: exits within 1.0 s without a reader: False
n = 100000: exits within 1.0 s without a reader: False
children left: none
```

**Result.** The child exited within one second at 1000, 65535 and 65536 bytes. It did not exit within that interval at 65537 or 100000 bytes. These five observations agree with the predicted boundary for this run. They neither test every size nor prove permanent blocking. **What would have changed my mind.** Any different Boolean would trigger another check of the actual pipe capacity, accepted output and process state. A timeout below capacity could also reflect delayed scheduling or startup; it would not by itself identify a blocked write. A further question to try: what changes when the child writes in many small pieces with `flush()` after each? Predict first, and distinguish the pipe-capacity argument from what each timed trial actually measures.

### Say it in one minute

"A command is a program path plus a list of argument strings, an environment, a starting directory and three streams. A list keeps argument boundaries; a command string gives a shell the right to cut and run your data. Output arrives through pipes of fixed size, so a parent must read both output pipes while the child runs, or both can block forever. End of file and exit are two events, and normal completion needs both. A timeout ends waiting; it does not end the child's children: start the child in a new session and signal its group, SIGTERM first and SIGKILL after a grace, and reap the leader only after the last group signal, because reaping can allow its number to be reused once no group or session retains it. Then check that nothing is left. None of this is a sandbox: the child still has your authority."

## More practice, fully worked

**1. (By hand, routine.)** A child calls `sys.exit(300)`. What return code does the parent see? Another child is ended by SIGTERM's default action. What is its `returncode`?

*Solution.* (1) The parent receives the low byte: `status & 0xFF` (exit(3)). (2) 300 = 256 + 44. (3) 256 is bit 8, cleared by `& 0xFF`. (4) What remains is 44. The parent sees 44. Check: 300 − 256 = 44. For the second child: SIGTERM is signal 15; a child terminated by signal N has `returncode` −N; so −15. (Snippet H003-16 printed −15 for the `default` mode.)

**2. (By hand, routine.)** Quota B = 3. The stream holds 7 bytes, and the kernel returns them in reads of 1, 1, 5 bytes if asked for that many. Trace c, the request, k, the appended count and the truncation flag.

*Solution.* Read 1: c = 0, request = min(65536, 3 − 0 + 1) = 4, k = 1 (the kernel returned 1), appended = min(1, 3) = 1, c = 1, 1 ≤ 3 − 0 so no flag. Read 2: request = min(65536, 3 − 1 + 1) = 3, k = 1, appended = min(1, 2) = 1, c = 2, no flag. Read 3: request = min(65536, 3 − 2 + 1) = 2. The kernel has 5 bytes but returns at most 2: k = 2. appended = min(2, 1) = 1, c = 3. k = 2 > 1 = B − c(before): truncated. Stored 3, observed 4. Check: the stored count equals B and the observed count exceeds it by exactly the bytes of the last read beyond the room (1 byte).

**3. (Find and repair the error.)** This helper "hangs sometimes". Run it, find the cause, and repair it.

<!-- run:H003-21 -->
```python
import os
import subprocess
import sys

child = "import sys; sys.stderr.write('w' * 100000); print('result=42')"

def buggy(code):
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        p.wait(timeout=1.0)                   # BUG: waits while nobody drains the pipes
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        return "stuck: killed after 1.0 s, returncode " + str(p.returncode)
    return p.stdout.read().decode()

def repaired(code, timeout=10):
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = p.communicate(timeout=timeout)  # drains both pipes while waiting
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()                      # drain and reap this single child
        raise                                # preserve the caller's timeout result
    return out.decode().strip() + f" (stderr bytes: {len(err)}, returncode {p.returncode})"

print("buggy:   ", buggy(child))
print("repaired:", repaired(child))
try:
    repaired("import time; time.sleep(30)", timeout=0.1)
except subprocess.TimeoutExpired:
    print("repaired timeout: propagated after cleanup")
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
else:
    raise AssertionError("a direct child remained at the final check")
```
<!-- out:H003-21 -->
```text
buggy:    stuck: killed after 1.0 s, returncode -9
repaired: result=42 (stderr bytes: 100000, returncode 0)
repaired timeout: propagated after cleanup
children left: none
```

*Solution.* `buggy` calls `p.wait(timeout=1.0)` while both output pipes are connected and nobody reads them. The child writes 100000 bytes to stderr, more than the 65536-byte pipe, and blocks; `wait` waits for an exit that cannot come. The 1.0 s timeout turns the hang into the line `stuck: killed after 1.0 s, returncode -9`. This is the exact case the documentation warns about for `Popen.wait`. The repair, `repaired`, calls `communicate(timeout=10)`, which reads both pipes while it waits: it returns `result=42`, 100000 stderr bytes, and status 0. "Sometimes" is explained by size: a child with less than 64 KiB of stderr never fills the pipe. The helper is for one trusted child with finite output and no descendants. Its own timeout handler kills that child, calls `communicate()` again to finish the pipes and reap, and re-raises the original timeout. The sleeping-child call exercises this branch; the final `waitpid` check confirms no direct child remains. The [Python subprocess documentation](https://docs.python.org/3.13/library/subprocess.html#subprocess.Popen.communicate), checked 2026-12-09, states that the timeout itself does not kill the child. Group cleanup requires the separate policy in practice 5.

**4. (Explain aloud.)** Explain to a colleague, in under a minute, why `subprocess.run(cmd, timeout=5)` can leave processes running after it raises `TimeoutExpired`, and what to do instead.

*Model answer.* "`run` with a timeout kills and reaps exactly one process: the one it started. If that process started its own children, they are not touched; they lose their parent and keep running as orphans, adopted by init. To stop the whole job, start the child with `start_new_session=True`, so that it leads a new process group whose ID equals its PID; on timeout send SIGTERM to that group with `os.killpg`, wait a short grace, send SIGKILL to the group, then reap the leader, and check with `killpg(pgid, 0)` that the group is empty. A process that creates its own new session escapes even this; that needs operating-system enforcement such as a Linux control group (`cgroup`): a kernel grouping used to account for and limit resources. Children inherit cgroup membership; creating a new session does not change it. Containment also requires restricting permission to migrate processes out of that cgroup. A cgroup alone is not a filesystem or network sandbox ([kernel cgroup v2 documentation](https://docs.kernel.org/admin-guide/cgroup-v2.html), checked 2026-12-08)."

**5. (Coding.)** Write `run_bounded(code, timeout)` for trusted inline Python with finite output. Collect stdout until the leader exits and stdout reaches EOF, or until the collection deadline. Return `(state, returncode, stdout)`. On every path after launch, signal the original group with TERM, wait a grace, send KILL, and only then reap the leader. Call it from Python's main thread, with exclusive ownership of the child's wait status, default SIGCHLD handling, signalable group members, no descendants leaving the group, and no interruption during process creation. Ignore additional SIGINT during cleanup; restore the saved disposition afterward and propagate any original collection exception. These are Python cleanup guarantees under those assumptions; SIGKILL against the supervisor can still prevent cleanup. Check for an empty group afterward; raise if it is still observed after 5 s. Test quick, slow and TERM-ignoring children, plus a normally exiting leader and a TERM-obeying leader whose grandchild closes stdout and ignores TERM.

<!-- run:H003-22 -->
```python
import os
import selectors
import signal
import subprocess
import sys
import time

def run_bounded(code, timeout):
    """Collect until exit+EOF or timeout; clean the original group before reaping.
    Teaching scope: trusted finite-output code, exclusive child ownership,
    main thread, default SIGCHLD, signalable group members, no escaping
    descendants or interruption during launch; no supervisor SIGKILL.
    This bounds collection time, not output memory or all cleanup time.
    """
    out = bytearray()
    state, eof = "timeout", False
    # Allocate before launch; the context closes the selector even if Popen raises.
    with selectors.DefaultSelector() as sel:
        p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        try:                                # protect setup as soon as p is assigned
            os.set_blocking(p.stdout.fileno(), False)
            sel.register(p.stdout, selectors.EVENT_READ)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                ended = os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
                if ended and eof:
                    state = "exited"
                    break
                for key, _ in sel.select(timeout=min(0.02, max(0, deadline - time.monotonic()))):
                    try:
                        data = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    if data:
                        out.extend(data)
                    else:
                        eof = True
                        sel.unregister(key.fileobj)
        finally:
            previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
            try:
                try:
                    p.stdout.close()
                finally:
                    # ALWAYS signal the group before reaping, even if the leader exited.
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                        time.sleep(0.2)
                    finally:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        finally:
                            p.wait()        # the only reap, after the final group signal
            finally:
                signal.signal(signal.SIGINT, previous)
    for _ in range(500):
        try:
            os.killpg(p.pid, 0)              # observation only; no further TERM or KILL
        except ProcessLookupError:
            break
        time.sleep(0.01)
    else:
        raise RuntimeError("group still has members; cleanup not confirmed")
    return state, p.returncode, bytes(out)

print(run_bounded("print('quick')", timeout=2.0))
print(run_bounded("import time; print('slow', flush=True); time.sleep(30)", timeout=0.5))
stubborn = ("import signal, subprocess, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); time.sleep(30)")
print(run_bounded(stubborn, timeout=0.5))

# Two regressions: a grandchild closes stdout and ignores TERM before the leader continues.
grandchild = ("import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
              "print('ready', flush=True); os.close(1); time.sleep(30)")
leader = ("import subprocess, sys, time; "
          f"g = subprocess.Popen([sys.executable, '-c', {grandchild!r}], stdout=subprocess.PIPE); "
          "assert g.stdout.readline() == b'ready\\n'; g.stdout.close(); ")
print("leader exits, descendant closed stdout:", run_bounded(leader, timeout=2.0))
print("leader obeys TERM, descendant ignores:", run_bounded(leader + "time.sleep(30)", timeout=0.5))
try:
    os.waitpid(-1, os.WNOHANG)
except ChildProcessError:
    print("children left: none")
else:
    raise AssertionError("a direct child remained at the final check")
```
<!-- out:H003-22 -->
```text
('exited', 0, b'quick\n')
('timeout', -15, b'slow\n')
('timeout', -9, b'')
leader exits, descendant closed stdout: ('exited', 0, b'')
leader obeys TERM, descendant ignores: ('timeout', -15, b'')
children left: none
```

*Solution, line by line.* Allocate `out`, the initial state and the selector before starting a child. The selector's `with` block closes it even if launch fails. After `Popen` assigns the new group leader to `p`, the child-cleanup `try` protects descriptor setup and collection. The selector reads stdout without blocking, and `waitid` with WNOWAIT observes exit without reaping. `ended and eof` establishes normal collection completion; the monotonic deadline ends collection otherwise.

The outer `finally` saves the current SIGINT disposition and installs `SIG_IGN` before cleanup. The nested `finally` blocks ensure pipe-close or grace errors still reach KILL and `wait`. TERM, grace, KILL and reaping finish before the saved disposition is restored. An original `KeyboardInterrupt` or setup exception then propagates; another SIGINT during cleanup is ignored. Changing a handler requires the main thread ([Python signal documentation](https://docs.python.org/3.13/library/signal.html#signal.signal), checked 2026-12-08). This order also cleans descendants after normal leader exit. The returned bytes are those collected before cleanup; bytes produced during cleanup are not retained. This helper has no capture quota and is for small trusted outputs.

The first three results show normal exit, TERM termination and KILL termination. The two added cases wait for the grandchild's `ready` line before allowing the leader to continue, so its TERM-ignoring handler is installed. That grandchild closes its output pipe; it cannot hold collection open. The unconditional KILL still targets it before the leader is reaped. Each return follows an empty-group observation. A group probe after reaping addresses the current numeric group: reuse could cause a conservative failure, so it must never trigger another destructive signal. The probe cannot establish that escaped descendants are gone. The helper does not promise a hard total deadline, safe hostile-code execution, or the launch-interruption handling of the full runner.

**6. (Hard.)** A supervisor calls `p.poll()` in its loop to detect the leader's exit, then on timeout calls `os.killpg(p.pid, signal.SIGKILL)`. Describe an execution in which this kills an unrelated process, and give the repair.

*Solution.* (1) Leader 4242 exits and `poll()` reaps it. (2) The grandchild holding stdout calls `setsid()`, leaving group and session 4242; no member remains in either. Only now can that number be reused. (3) An unrelated new process receives PID 4242 and leads its own new group 4242. (4) The old supervisor times out and signals that unrelated group. The escaped grandchild is outside it and is not killed. Linux forbids the original trace in which an old group 4242 and a newly allocated process 4242 coexist (see the fork rule in "Hold identity", idea 2). The repair is to observe exit with `os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)`, send the final group signal while the leader still reserves the number, and reap afterward. This protects the numeric signal target; escaped descendants require a separate containment mechanism.

**7. (Connects to machine learning.)** An evaluation harness runs 500 generated programs, each with `subprocess.run(..., timeout=10)`. Ten programs start a background process and then loop forever. After the run, the GPU is still busy and the last 100 items took twice as long as the first 100. Explain, and design the fix and the evidence.

*Solution.* Each timeout killed only the direct child (H003-14). The ten background processes survived as orphans and kept using CPU or GPU, so later items ran on a busier machine; their timing (and any timeout-based scores) are biased by earlier items, which breaks the assumption that items are measured under the same conditions. Fix: run each item in a new session, signal the group on timeout (TERM, grace, KILL), and prove the group empty before starting the next item (H003-15, problem 5). Evidence: record, per item, the stopping reason, the leader's status, whether both end-of-file events were seen, and the result of the empty-group check; and record the machine's load before each item so that a leak shows up in the data. Chapter 58 adds that this is still not a sandbox for hostile code: that needs filesystem, network and resource enforcement outside the process.

**8. (Find the cause, repair it, explain aloud.)** A child removes its scratch file in a SIGTERM handler, then calls `print('saving checkpoint', flush=True)`, saves a checkpoint, and calls `sys.exit(0)`. Its main flow had just flushed `ready` to stdout. The parent receives `ready`, sends SIGTERM, then reports status 1, no further stdout, and no scratch file. Give an ordering that explains all three observations. Does the missing file prove that the checkpoint was saved? Repair the design without adding a delay to the parent. Which evidence would distinguish your explanation from another exception in cleanup?

*Solution.* (1) The main print writes `ready` to the pipe but still holds its buffered writer. (2) The parent reads those bytes and sends SIGTERM. (3) Python runs the handler while that outer operation is still active. (4) Removing the scratch file succeeds. (5) The handler's print re-enters the busy writer and raises `RuntimeError`. (6) If uncaught, this exception prevents both the save and `sys.exit(0)`; Python ends with status 1. The missing file proves only that removal happened. It does not prove a saved checkpoint or successful cleanup.

Repair: initialize a flag before installing the handler; have the handler only set that flag. After the interrupted operation returns, the main flow checks it, saves and validates the checkpoint, reports the result, and performs the remaining cleanup. H003-25 demonstrates the deferred I/O; it does not implement checkpoint saving or validation. A main loop must reach its flag check for this design to make progress. For the short diagnostic alone, one `os.write` bypasses the buffer as in H003-16, but it does not make a complex save operation safe inside the handler. A parent sleep changes timing without establishing any of these conditions.

Collect stderr and inspect the traceback: reentrant-buffer failure inside the handler's print, called from the main print, supports this explanation. The three summary fields alone do not uniquely identify it; a different exception after removal could produce them. Check the checkpoint's contents separately. Say aloud: "The file was removed; the handler did not finish; I need the traceback and the saved state before claiming recovery."

## Notebook

The companion notebook is this lesson's workbench. It follows the lesson's order: the toy shell and the argv list, `subprocess.run` argument by argument, the three streams, the pipe capacity and the deadlock simulation (with a capacity and an output size you can change, and a plot of the bytes waiting in the pipe at each step), the capture-bound trace with your own quota and fragment sizes, the zombie state observed live, the timeout and the process group, the three signal dispositions, and the forced buffered-write interruption with its flag-only repair. It draws every figure of the lesson and ends with six "Try it" exercises with worked answers. Every process it starts is checked away at the end of its cell.

[Open the notebook: pqH003_commands_streams_and_process_lifetimes.ipynb](../../../notebooks/prereq_steps/pqH003_commands_streams_and_process_lifetimes.ipynb)

## Sources

**Primary sources**

1. Python Software Foundation, *subprocess — Subprocess management*, Python 3.13 documentation, https://docs.python.org/3.13/library/subprocess.html, accessed 2026-12-08. Used for: `capture_output`, `text`, `check`, `timeout` in `run`; the `TimeoutExpired` attributes; the security note on shells; the `Popen.wait` deadlock warning; `communicate` and its timeout; `start_new_session`; negative `returncode`; `send_signal`, `terminate`, `kill`; list versus string arguments. Sections: "Specify the action" ideas 2–4, "Derive the pipe deadlock" idea 3, "Hold identity" ideas 3–4, "Own interruption" idea 1.
2. Python Software Foundation, *signal — Set handlers for asynchronous events*, Python 3.13 documentation, https://docs.python.org/3.13/library/signal.html, accessed 2026-12-08. Used for: when Python handlers run, SIGINT's default action, `signal.signal`, `SIG_IGN`, `raise_signal`, SIGKILL cannot be caught. Section "Own interruption".
3. Python Software Foundation, *os — Miscellaneous operating system interfaces*, Python 3.13 documentation, https://docs.python.org/3.13/library/os.html, accessed 2026-12-08. Used for: `os.read` end of file, `os.pipe`, `os.set_blocking`, `os.getpgid`, `os.kill`, `os.killpg`, `os.waitpid` with `WNOHANG` and `ChildProcessError`, `os.waitid` with `WEXITED`, `WNOHANG`, `WNOWAIT`. Sections throughout.
4. Python Software Foundation, *sys*, *selectors*, *shlex*, *base64*, *codecs* (Error Handlers) and *Command line and environment* pages, Python 3.13 documentation: https://docs.python.org/3.13/library/sys.html, https://docs.python.org/3.13/library/selectors.html, https://docs.python.org/3.13/library/shlex.html, https://docs.python.org/3.13/library/base64.html, https://docs.python.org/3.13/library/codecs.html, https://docs.python.org/3.13/using/cmdline.html, accessed 2026-12-08. Used for: stdout buffering and `sys.executable`; `select` and `DefaultSelector`; `shlex` and `punctuation_chars`; base64 functions; `strict`, `replace`, `backslashreplace`; `-c`, `-u`, `PYTHONCOERCECLOCALE`.
5. Michael Kerrisk (maintainer), Linux man-pages project: pipe(7) https://man7.org/linux/man-pages/man7/pipe.7.html; kill(2) https://man7.org/linux/man-pages/man2/kill.2.html; setsid(2) https://man7.org/linux/man-pages/man2/setsid.2.html; wait(2) https://man7.org/linux/man-pages/man2/wait.2.html; signal(7) https://man7.org/linux/man-pages/man7/signal.7.html; proc_pid_stat(5) https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html; exit(3) https://man7.org/linux/man-pages/man3/exit.3.html; accessed 2026-12-08. Used for: pipe capacity, PIPE_BUF, end of file; signalling a group and signal 0; sessions and groups; zombies, adoption, WNOWAIT; default signal actions and exec; the state letters; the exit-status byte.
6. F. Yergeau, *UTF-8, a transformation format of ISO 10646*, RFC 3629, https://www.rfc-editor.org/rfc/rfc3629, accessed 2026-12-08. Used for the two-byte pattern and the rule that decoders must reject invalid sequences ("Keep bytes", idea 1).
7. S. Josefsson, *The Base16, Base32, and Base64 Data Encodings*, RFC 4648, https://www.rfc-editor.org/rfc/rfc4648, accessed 2026-12-08. Used for 24-bit groups, the alphabet values 7, 29, 47, and padding ("Keep bytes", idea 2; worked example 1).

8. Linux man-pages, *fork(2)*, https://man7.org/linux/man-pages/man2/fork.2.html, accessed 2026-12-08: PID allocation excludes existing process-group and session IDs ("Hold identity", idea 2; practice 6).
9. NIST, *Trusted computing base (TCB)*, https://csrc.nist.gov/glossary/term/trusted_computing_base, accessed 2026-12-08: policy-enforcement components ("Specify the action", idea 5).
10. Linux kernel, *Control Group v2*, https://docs.kernel.org/admin-guide/cgroup-v2.html, accessed 2026-12-08: inherited membership and explicit migration (practice 4).

11. Python Software Foundation, *io — Core tools for working with streams*, Python 3.13 documentation, https://docs.python.org/3.13/library/io.html#io.TextIOBase.readline, accessed 2026-12-08: a line read ends at newline or EOF; file objects support line iteration ("Separate EOF, exit", idea 1).

12. Python Software Foundation, *io — Core tools for working with streams*, Python 3.13 documentation, [Reentrancy](https://docs.python.org/3.13/library/io.html#reentrancy), accessed 2026-12-09. Used for: buffered objects reject same-thread re-entry with `RuntimeError`; signal-handler I/O can trigger it, including through standard streams and `print`. Section "Own interruption", idea 2; H003-24 and H003-25.
13. Python Software Foundation, *signal — Set handlers for asynchronous events*, Python 3.13 documentation, [Execution of Python signal handlers](https://docs.python.org/3.13/library/signal.html#execution-of-python-signal-handlers) and the following "Signals and threads" section, accessed 2026-12-09. Used for: deferred Python-handler execution in the main thread, rather than immediate execution in the low-level handler. Section "Own interruption", idea 2.
14. Python Software Foundation, *os — Miscellaneous operating system interfaces*, Python 3.13 documentation, [os.write](https://docs.python.org/3.13/library/os.html#os.write), accessed 2026-12-09. Used for: writing bytes to a descriptor, returned counts and retries after interrupted system calls. H003-16 and "Own interruption", idea 2.
15. Python Software Foundation, *CPython 3.13 source: Modules/_io/bufferedio.c*, https://github.com/python/cpython/blob/3.13/Modules/_io/bufferedio.c, accessed 2026-12-09. Used for: `_bufferedwriter_flush_unlocked` checks pending signals after raw writes; `_enter_buffered_busy` rejects re-entry by the current thread. Section "Own interruption", idea 2. These are CPython implementation details.
16. Python Software Foundation, *logging — Logging facility for Python*, Python 3.13 documentation, [Thread Safety](https://docs.python.org/3.13/library/logging.html#thread-safety), accessed 2026-12-09. Used for: the warning about locks and logging from signal handlers. Section "Own interruption", idea 2; not evidence that all logging configurations fail identically.

**Sources rechecked for the third repair (2026-12-09).** Python 3.13 [subprocess](https://docs.python.org/3.13/library/subprocess.html#subprocess.Popen.communicate) for caller-owned timeout cleanup; Linux [write(2)](https://man7.org/linux/man-pages/man2/write.2.html) and [pipe(7)](https://man7.org/linux/man-pages/man7/pipe.7.html) for returned write counts and the nonblocking `PIPE_BUF` cases; Linux [wait(2), Notes](https://man7.org/linux/man-pages/man2/wait.2.html) for default versus explicit SIGCHLD-ignore policy; Linux [fork(2)](https://man7.org/linux/man-pages/man2/fork.2.html) for group/session ID reservations. These dates apply to these checks; the earlier source list remains a historical record.

**Secondary sources to expand with**

- Michael Kerrisk, *The Linux Programming Interface* (No Starch Press, 2010): chapters on process creation, termination, monitoring child processes, process groups and sessions, signals, and pipes; the standard deep reference for every system call used here.
- W. Richard Stevens and Stephen A. Rago, *Advanced Programming in the UNIX Environment*, 3rd edition (Addison-Wesley, 2013): process control, process relationships and signals, with careful treatment of races.
- Remzi H. Arpaci-Dusseau and Andrea C. Arpaci-Dusseau, *Operating Systems: Three Easy Pieces*, free online at https://pages.cs.wisc.edu/~remzi/OSTEP/: chapter 5, "Process API" (fork, exec, wait), at an introductory level.
- This course's Linux lessons: [arguments](../../linux/lessons/01_bash/001_shell_commands_and_argument_vectors.md), [pipelines and process state](../../linux/lessons/01_bash/004_pipelines_redirections_and_process_state.md), and [traps, signals and child ownership](../../linux/lessons/05_processes/011_traps_signals_and_child_ownership.md), which approach the same mechanisms from Bash.

**Unverified**

- The two printed secondary books were not opened for this layer; their chapter descriptions are offered only as pointers. The OSTEP page was opened and lists chapter 5, "Process API".
- The timings in snippets (1.0 s timeouts, 0.1 s grace, 5 s polling limits) were chosen with wide margins on one machine; a much slower or heavily loaded machine could change an output line, for example the `started` line captured before a timeout.
