# 004 — Pipelines, redirections, and process state

## Prerequisites

Complete lessons 001–003: construct argv without reparsing data, quote expansions, read command statuses, and trace a `while IFS= read -r line` loop. Each example below is a separate program for a fresh empty directory under clean, noninteractive Bash 5.2. It creates only local demonstration files. Predict stdout and the final shell state before executing it.

## Learning goals

Draw where each command's input, output, and diagnostics go. Explain descriptor duplication in source order, capture pipeline statuses before overwriting them, and distinguish a child's state from its parent's. Consume a stream in the current shell without forgetting to inspect its producer. Own every background child you start: retain its identifier and collect its completion status.

## Mental model

A **file descriptor** is a small integer in one process's table of open connections. Descriptor 0 conventionally supplies standard input, 1 standard output, and 2 standard error. A connection can reach a terminal, regular file, pipe, or another kernel object. A descriptor is not a pathname: a pathname is used to find an object when opening it. Duplicating a descriptor creates another reference to the same open connection, including its current file offset where applicable.

A **pipe** carries a byte stream between processes. It does not carry Bash variables or preserve the writer's individual `printf` calls as records. Reader and writer can run concurrently. A reader can block waiting for bytes; a writer can block when the pipe's buffer is full. End-of-file arrives after all write ends are closed and buffered bytes are consumed. An accidentally inherited write end can therefore keep a reader waiting.

Draw two diagrams: the process tree, showing which shell owns which child, and the descriptor connections, showing where bytes travel. They answer different questions. A child normally inherits copies of its parent's descriptors and initial state, but changing a child's variable or working directory does not update the parent. Shared open files can still receive observable writes. A subshell is therefore state separation, not a security sandbox.

## Speaking the language

| Source | Spoken reading | State change |
| --- | --- | --- |
| `command < input` | “Read standard input from input” | Open a file onto descriptor 0 |
| `command > output` | “Write standard output to output” | Create or truncate the output file before running the command |
| `command >> output` | “Append standard output” | Open for appending without initial truncation |
| `2>&1` | “Duplicate descriptor one onto descriptor two” | Copy descriptor one's current destination; do not establish a future tracking rule |
| `command1 \| command2` | “Pipe the first command's stdout into the second's stdin” | Connect two stream endpoints |
| `( commands )` | “Run a parenthesized list in a subshell” | Isolate shell-state changes |
| `{ commands; }` | “Group commands in this shell” | Group syntax alone does not create a subshell |
| `command &` | “Start a background command” | Continue without waiting for its completion |
| `wait "$pid"` | “Collect this child's completion status” | Wait for the specified child, not an arbitrary process with similar text |

The braces require separators: spaces after `{` and a semicolon or newline before `}`. The surrounding context still matters: a brace group placed in a pipeline can execute in a subshell. A descriptor duplication uses the destination existing at that point in left-to-right redirection processing. Bash's [redirection contract](https://www.gnu.org/software/bash/manual/html_node/Redirections.html) also specifies that redirections belong to shell syntax; they are removed from the executed command's argv.

## Translation practice

Translate “save both streams in one file” into the ordered state transitions “open file as descriptor 1; duplicate 1 as descriptor 2,” then into `command >combined 2>&1`. Translate “save stdout but leave stderr on the original stdout connection” into `command 2>&1 >only-output`.

Repair “the pipe sends the variable to the next command”: it transports bytes, and the receiving process must interpret those bytes. Repair “the last command succeeded, so the pipeline succeeded completely”: a single status can omit earlier failures. Predict the counterexamples below, then explain aloud which state or evidence changed.

## Worked examples

### 1. Redirections change connections, not argument strings

```bash
printf 'first\n' > data.txt
printf 'second\n' >> data.txt
/bin/cat < data.txt
printf 'replacement\n' > data.txt
/bin/cat < data.txt
```
```output
first
second
replacement
```

The final `>` truncates the previous file. `cat` receives no filename argument here; it reads descriptor 0. Opening happens before the command begins, so `command <file >file` can destroy the original contents before command code can protect them. Write a replacement to separate owned storage when preservation matters.

### 2. Descriptor duplication order changes the result

```bash
{ printf 'out-A\n'; printf 'err-A\n' >&2; } > combined.txt 2>&1
{ printf 'out-B\n'; printf 'err-B\n' >&2; } 2>&1 > output.txt
printf 'combined:\n'
/bin/cat combined.txt
printf 'stdout-only:\n'
/bin/cat output.txt
```
```output
err-B
combined:
out-A
err-A
stdout-only:
out-B
```

In the second group, descriptor 2 first receives the old stdout connection. Replacing descriptor 1 afterward does not move descriptor 2. `err-B` is therefore observed on the example's stdout, with no output on its stderr. A common destination does not by itself guarantee predictable ordering between concurrent writers; these particular writes are sequential builtins in each group.

### 3. An explicitly opened descriptor has an explicit lifetime

```bash
exec {report_fd}> report.txt
printf 'alpha\n' >&"$report_fd"
printf 'beta\n' >&"$report_fd"
exec {report_fd}>&-
/bin/cat report.txt
```
```output
alpha
beta
```

With no command argument, `exec` applies redirections to the current shell. `{report_fd}` asks Bash to allocate a descriptor and store its number in a variable; the example deliberately does not assume the number. `>&-` closes that descriptor. Closing this reference does not close another process's inherited copy. `exec program ...`, in contrast, replaces the shell's program image; it is not needed to open a persistent descriptor.

### 4. A quoted here-document preserves its body

```bash
label=expanded
/bin/cat <<'TEXT'
literal $label
TEXT
/bin/cat <<< "$label"
```
```output
literal $label
expanded
```

A **here-document** supplies the lines until its delimiter as command input. Quoting the delimiter prevents parameter, command, and arithmetic expansion in its body. The closing delimiter here has no indentation. A **here-string**, `<<<`, supplies one expanded string followed by a newline. These are input mechanisms, not a way to insert untrusted text into program source.

### 5. Capture the complete status vector immediately

```bash
(exit 7) | (exit 3) | /bin/cat
observed=("$?" "${PIPESTATUS[@]}")
printf 'default overall=%s stages=%s,%s,%s\n' "${observed[@]}"
set -o pipefail
(exit 7) | (exit 3) | /bin/cat
observed=("$?" "${PIPESTATUS[@]}")
printf 'pipefail overall=%s stages=%s,%s,%s\n' "${observed[@]}"
```
```output
default overall=0 stages=7,3,0
pipefail overall=3 stages=7,3,0
```

`PIPESTATUS` is Bash's indexed array of the most recent foreground pipeline's component statuses. An ordinary command also replaces it. In `observed=(...)`, all the right-side expansions occur before this assignment becomes the latest command, so one assignment saves both the aggregate status and the vector. Doing `status=$?` first and reading PIPESTATUS afterward loses the original vector.

Without pipefail, the final component supplies the aggregate. With pipefail, the rightmost nonzero component supplies it, or zero if all succeeded. “Rightmost” means position in the pipeline, not last to finish. Pipefail does not prevent downstream commands from starting, undo their writes, or terminate them at the first failure. Bash waits for the foreground pipeline's components; the [pipeline contract](https://www.gnu.org/software/bash/manual/html_node/Pipelines.html) states these rules.

### 6. A redirected loop preserves current-shell state

```bash
printf 'red\nblue\n' > rows.txt
count=0
/bin/cat rows.txt | while IFS= read -r row; do
    count=$((count + 1))
done
printf 'after pipeline=%s\n' "$count"
while IFS= read -r row; do
    count=$((count + 1))
done < rows.txt
printf 'after redirected loop=%s\n' "$count"
```
```output
after pipeline=0
after redirected loop=2
```

In default noninteractive Bash, the piped loop executes in a subshell and its count disappears when that child finishes. Redirection on the loop supplies input without placing the loop in a pipeline. Bash has an explicit `lastpipe` option that can run the last component in the current shell when job control is off; it is not enabled here. Do not silently depend on a caller's option settings. These particular files contain complete newline-terminated records; choose the final-record and read-error policy from lesson 003 for other inputs. A producer redirected to a file and checked before this loop also permits validating complete production before consumption.

### 7. Grouping and a pipeline connection are separate decisions

```bash
state=parent
( state=child; printf 'inside=%s\n' "$state" )
printf 'after parentheses=%s\n' "$state"
{ state=current; }
printf 'after braces=%s\n' "$state"
printf 'saved instead of piped\n' > side.txt | /bin/cat
printf 'file='; /bin/cat side.txt
```
```output
inside=child
after parentheses=parent
after braces=current
file=saved instead of piped
```

Bash establishes the pipe before applying the first command's explicit redirection. That redirection replaces the writer's pipe connection with the file, so cat receives no bytes. The pipeline still has processes and statuses; writing `|` does not guarantee that data actually reaches it.

### 8. Starting a child is different from observing success

```bash
( printf 'child data\n' > child.txt; exit 6 ) &
child_pid=$!
if wait "$child_pid"; then
    child_status=0
else
    child_status=$?
fi
printf 'child status=%s\n' "$child_status"
/bin/cat child.txt
```
```output
child status=6
child data
```

`$!` identifies the most recent background job's process in this simple case. Save it before launching another. The successful asynchronous launch is not the completed child's result; `wait` supplies that result. The child wrote data before failing, so existence of output is also insufficient. Bare `wait` waits for children but does not provide this per-child accounting. A PID is reusable over time: use it as the handle of the child you just created and own, not as a durable identity for unrelated future actions.

### 9. Process substitution needs its own producer check

```bash
exec {input_fd}< <(printf 'one\ntwo\n'; exit 9)
producer_pid=$!
count=0
while IFS= read -r row; do
    count=$((count + 1))
done <&"$input_fd"
consumer_status=$?
exec {input_fd}<&-
if wait "$producer_pid"; then
    producer_status=0
else
    producer_status=$?
fi
printf 'rows=%s consumer=%s producer=%s\n' "$count" "$consumer_status" "$producer_status"
```
```output
rows=2 consumer=0 producer=9
```

`<(commands)` creates a file-like input connection to asynchronous command output; the preceding `<` attaches that connection to our allocated descriptor. The process substitution's failure is not a pipeline component and pipefail does not incorporate it. This Bash 5.2 pattern saves the producer PID immediately after the single substitution, retains the descriptor while reading, closes it, and explicitly waits. The successful loop consumed two records yet the producer failed. It is unsafe to interpret its partial input as a verified complete result.

Process substitution is not available on every shell or operating system; GNU documents its [asynchronous connection semantics](https://www.gnu.org/software/bash/manual/html_node/Process-Substitution.html). For several producers, or for output substitutions such as `>(consumer)`, design explicit completion accounting for each process. Where stream failure handling becomes tangled, use an owned temporary file, check its producer, then consume it. A pipe reader that exits early can cause a writer to receive SIGPIPE or an I/O failure; whether that is expected depends on the application contract.

## Exercises

1. Draw descriptor 1 and 2 after `>both 2>&1` and after `2>&1 >only`. Explain why moving the first connection later does not move its duplicate.
2. A command takes input and output pathnames. Explain why replacing it with `command <data >data` is not an in-place transformation strategy, even if command itself never deletes files.
3. A three-stage pipeline returns component statuses 4,0,2. Give its aggregate with and without pipefail. Repeat for 4,0,0. Which stage's exit time matters?
4. Diagnose `pipeline; saved=$?; stages=("${PIPESTATUS[@]}")`. Write the correct one-assignment snapshot and explain the expansion timing.
5. A piped while loop prints a count of three inside its body, but the caller sees zero. Give two distinct reasons that a successful printed count does not establish a complete successful operation, and give a state-preserving arrangement.
6. Explain why enabling lastpipe changes a state assumption but does not verify a producer, authorize its output, or make Bash a security sandbox.
7. You start two background children, both writing files. What must be saved after each launch, and what must be checked before using either file? Why is bare wait insufficient for reporting individual failures?
8. Trace example 9's descriptor and status lifetimes. Explain why consumer status zero coexists with producer status nine. What would pipefail change there?
9. A consumer reads one line and exits while a producer plans a million lines. Why can the producer fail, and why is blindly ignoring that failure as wrong as automatically labeling every such failure a defect?
10. A child still holds a write end after the intended producer exits. Explain why the reader might wait indefinitely for EOF, and identify the resource ownership mistake.
11. Distinguish a quoted here-document from a here-string. Explain what happens to `$name` in each and whether the input necessarily ends with a newline.

## Worked solutions

1. The first order opens both as descriptor 1 and then copies that connection to 2, so both reach both. The second copies original stdout to 2 and then opens only as descriptor 1; stderr retains original stdout. Duplication copies the current open connection, not a reference to “whatever integer 1 means in the future.”
2. The shell opens redirections before the command runs. Opening the same file for `>` truncates it; an already opened input descriptor still refers to the now-truncated object. Use separate output storage and validate before a deliberate replacement. Whether a replacement is atomic or durable needs a filesystem-level design beyond this example.
3. For 4,0,2 both modes return two because the last component failed. For 4,0,0 the default returns zero and pipefail returns four. Pipeline position determines the rightmost nonzero status; completion order is irrelevant.
4. The saved assignment is itself a foreground command and replaces PIPESTATUS, normally with its own zero status. Use `observed=("$?" "${PIPESTATUS[@]}")` immediately after the pipeline. Every expansion reads the previous command's state before the assignment completes. Later inspect the preserved ordinary array.
5. The loop's variable may belong only to a pipeline subshell. Separately, the producer may emit three records and then fail, so its printed output is partial evidence. Redirect a checked file into a current-shell loop, or use the explicitly owned process-substitution pattern and validate its producer before accepting the result.
6. Lastpipe can put the final foreground pipeline element in the current shell with job control off. It does not inspect earlier statuses or data meaning, change privileges, or restrict filesystem effects. State placement, validation, and authority are different concerns.
7. Save `$!` after each launch in a distinct variable or array entry. Wait for each saved child, record each status, and validate its output before use. A file can contain partial data from a failed child. Bare wait does not return a vector of the children's results; explicit per-child waits support attribution.
8. Opening allocates an input descriptor and starts the producer; the immediately saved `$!` names that producer. The loop runs in the current shell, reads both records, and finishes with its own successful body status. The descriptor is closed; wait then recovers the producer's nine. Process substitution is not part of a `|` pipeline, so pipefail contributes no missing status.
9. After all readers close, another write can encounter a broken pipe. If “deliver every record” was the contract, that is failure. If the declared operation intentionally takes a prefix, it may be expected early termination. Decide using the required operation, not merely the existence of a nonzero status; still distinguish it from unrelated producer errors.
10. EOF requires every writer reference to close. The extra child inherited a connection it did not need, extending that resource's lifetime. Close unnecessary descriptors before launching children, or in the appropriate child setup. Waiting for one named writer does not prove no other reference remains.
11. A quoted here-document delimiter suppresses expansion inside the body, so `$name` stays literal. A here-string such as `<<< "$name"` expands the quoted value and adds one newline. The illustrated here-document includes its body line's terminating newline. Neither mechanism is a transparent container for arbitrary binary Bash-variable data.

## Checkpoint

For a proposed stream-processing script, draw its process tree and descriptor graph. Mark where every variable update lives, which process owns each connection, how each child status is collected, and when output becomes acceptable to consume. Correctly predict examples 2, 5, 6, and 9, then reproduce their outputs. A correct descriptor graph explains transport; the next lessons add function and failure contracts around that transport.

## Primary references

The installed GNU Bash 5.2 reference manual's pipelines, redirections, process substitution, and command-execution-environment sections supplied the interface definitions. Local `help exec`, `help wait`, and `help read` were also inspected. The linked GNU pages describe the corresponding features; observed examples specifically target Bash 5.2.21 on Linux aarch64.

[Previous lesson](003_status_tests_and_control_flow.md) · [Next lesson](005_functions_arrays_and_interfaces.md) · [Linux course](../../README.md)
