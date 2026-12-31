# 011 — Traps, signals, and child ownership

## Prerequisites

Complete [004 — Descriptors and process state](../01_bash/004_pipelines_redirections_and_process_state.md), [006 — Failure design](../01_bash/006_robust_scripts_and_failure_design.md), and [009–010 — Bash data boundaries](../04_bash_data/009_parameter_expansion_and_patterns.md). Know how to save `$!`, wait for a child, redirect a loop, and preserve a status before another command overwrites it. The [mini-shell](../../projects/01_mini_shell/README.md) and [terminal](../../projects/02_terminal/README.md) provide concrete examples of which component owns a child or a terminal connection.

Every Bash fence is independent under clean, noninteractive Bash 5.2 with job control disabled, in a fresh empty directory. Each is followed by exact stdout; the entire block returns zero with empty stderr. PIDs are compared rather than printed because their numeric values are not reproducible. Examples use only their own processes and working-directory files, without root or a network. They do not change the launching terminal's settings.

## Learning goals

Separate process identity, parentage, grouping, and Bash job bookkeeping. Distinguish sending a signal from observing termination. Explain trap installation, deferred expansion, status preservation, inheritance, and restoration. Design cooperative child completion through an owned channel. Derive pipe EOF and SIGPIPE from descriptor ownership, and reject cleanup shortcuts that can signal unrelated processes.

## Mental model

Draw three structures, not one. A **process tree** relates parents to children. A **process group** collects processes for operations such as terminal job control and group signaling. A **descriptor graph** connects processes to pipes, files, and terminals. Creating a child changes the first structure; it does not necessarily create a new process group or close inherited descriptors.

Bash also maintains a **job table** in its own memory, recording asynchronous work and observed statuses. That table is not the operating system's process table. A job can represent a pipeline with several processes. The shell may collect a child's kernel exit information before your explicit `wait`; it can keep the status for later retrieval. Therefore “I have not called wait yet” does not prove the PID is still reserved in the kernel.

A signal requests a defined action. Its **disposition** is the receiver's current rule: default action, ignore, or a handler. Default action is signal-specific: some signals terminate, some stop or continue execution, and others have different defaults. A trap arranges shell code to run when Bash handles a signal or a shell event; it is not an independent parallel thread. Standard signals can coalesce while pending, so counting handler runs is not a reliable message-counting protocol. Use an actual data channel for messages that must not merge.

Ownership means recording the child you launched, defining how it completes, collecting its status, and closing the connections you own. It does not mean authority over every descendant forever. A stopped, blocked, failed, or externally terminated process may not obey a hoped-for cleanup path. No shell prologue converts this into a universal supervision guarantee.

## Speaking the language

| Term or form | Spoken reading | Meaning |
| --- | --- | --- |
| PID | “Process ID” | Reusable numeric identifier of a process |
| PPID | “Parent process ID” | Current parent relationship; not necessarily the original creator forever |
| PGID | “Process-group ID” | Identifies a group; often initially the leader's PID |
| SID | “Session ID” | Identifies a collection of process groups with job-control relationships |
| `$$` | “Dollar dollar” | Shell PID value retained in Bash subshell environments |
| `$BASHPID` | “Current Bash process ID” | Identifies the Bash process evaluating the expansion |
| `$!` | “Last asynchronous process ID” | Save immediately after the launch whose status you intend to collect |
| `trap 'action' TERM` | “Handle TERM using this action” | Save shell source to execute when Bash handles the signal |
| `trap '' TERM` | “Ignore TERM” | An empty action is different from restoring default handling |
| `trap - TERM` | “Restore TERM's original handling” | Remove the installed trap, subject to inherited-disposition rules |
| `trap 'action' EXIT` | “Run action when this shell exits” | EXIT is a shell event, not a signal someone can send |
| `kill -TERM "$pid"` | “Request TERM delivery to this PID” | Success is not a completion receipt |

A session contains process groups; a process belongs to one group and one session at a time. A controlling terminal, when present, designates a foreground process group. Keyboard-generated signals normally target that foreground group, not “whichever PID looks like the shell.” A background shell command and a terminal's background process group are not interchangeable concepts. In these noninteractive examples, `&` does not establish a separate job-control group. See the [Linux process-group/session description](https://man7.org/linux/man-pages/man7/credentials.7.html) and [GNU job-control model](https://www.gnu.org/software/bash/manual/html_node/Job-Control-Basics.html).

A **zombie** is a terminated child whose kernel exit information has not yet been collected by an eligible parent. It is not still executing its old program. Bash can reap that kernel information asynchronously and retain a separate shell-level status. A PID remembered after that point can later identify another process. `kill -0` merely checks existence/permission at one instant; it does not pin identity or make a later signal safe. The [Linux wait interface](https://man7.org/linux/man-pages/man2/waitpid.2.html) explains the kernel boundary.

## Translation practice

1. Translate “the child was signaled” into what is known and what still requires observation.
2. Explain why a negative PID passed to a signaling interface means a process group, not a recursive walk of the process tree.
3. Repair “an EXIT trap guarantees cleanup” by naming execution paths it cannot cover.
4. Explain why a pipe with no more useful producer work can still fail to deliver EOF.

Answers: a successful send establishes delivery permission/request processing, not completed termination or reverted effects. A group is a separate membership relation and can include siblings or omit descendants. EXIT cleanup cannot run after SIGKILL, loss of the process/runtime, or power loss, and can itself fail. EOF requires all write-end references to close, including inherited copies that never write a byte.

## Worked examples

### 1. Dollar dollar and BASHPID answer different questions

```bash
parent_dollar=$$
parent_bash=$BASHPID
(
    if [[ $$ == "$parent_dollar" ]]; then
        printf 'subshell keeps dollar-dollar\n'
    fi
    if [[ $BASHPID != "$parent_bash" ]]; then
        printf 'subshell has a different BASHPID\n'
    fi
    printf '%s\n' "$BASHPID" > child.pid
) &
child=$!
wait "$child"
IFS= read -r observed < child.pid
if [[ $observed == "$child" ]]; then
    printf 'saved last-async ID identifies this child\n'
fi
/bin/bash --noprofile --norc -c '
    if [[ $$ == "$BASHPID" ]]; then
        printf "fresh Bash has matching shell IDs\n"
    fi'
```
```output
subshell keeps dollar-dollar
subshell has a different BASHPID
saved last-async ID identifies this child
fresh Bash has matching shell IDs
```

A parenthesized list creates a subshell environment without reinitializing Bash's `$$` value. `BASHPID` reflects the process actually evaluating it. A fresh executed Bash initializes its own shell identity. The parent reads the child's file only after collecting completion, so there is no guess about when it was written. `$!` is captured before another asynchronous launch can replace it. For an asynchronous pipeline its interpretation needs the pipeline's job context; do not treat it as an automatic list of all stage PIDs. [GNU's Bash-variable reference](https://www.gnu.org/software/bash/manual/html_node/Bash-Variables.html) defines BASHPID.

### 2. A background child need not have a private process group

```bash
set +m
owner=$BASHPID
/usr/bin/ps -o pgid= -o sid= -p "$owner" > parent.group
(
    current=$BASHPID
    /usr/bin/ps -o pgid= -o sid= -p "$current" > child.group
) &
child=$!
wait "$child"
read -r parent_group parent_session < parent.group
read -r child_group child_session < child.group
if [[ $parent_group == "$child_group" ]]; then
    printf 'same process group\n'
fi
if [[ $parent_session == "$child_session" ]]; then
    printf 'same session\n'
fi
```
```output
same process group
same session
```

`set +m` disables monitor/job-control mode explicitly. `ps` here observes only processes this example owns; its numeric output is used for comparisons. The child inherits its group and session. A terminal-facing shell with job control enabled uses additional kernel operations to establish jobs and foreground ownership. The educational mini-shell does not implement that machinery; the terminal project's PTY establishes a session for its child, but it does not thereby become a universal descendant supervisor.

Never copy `kill 0` or `kill -- -$$` into cleanup as shorthand for “my children.” Zero targets the caller's process group; a negative number selects a group by PGID. That group may contain the invoking shell or other work, and `$$` may not be its PGID. A genuine group supervisor must establish the group, track its lifetime and membership assumptions, and prevent identifier-reuse mistakes. No group-signaling shortcut is executed here. [Linux kill semantics](https://man7.org/linux/man-pages/man2/kill.2.html) specify those targets and permission checks.

### 3. A trap is saved source, expanded when it runs

```bash
label=before
report_signal() {
    printf 'handler label=<%s>\n' "$label"
}
trap 'report_signal' USR1
label='after two words'
kill -USR1 "$BASHPID"
printf 'shell continued\n'
trap - USR1
```
```output
handler label=<after two words>
shell continued
```

USR1 is a user-defined signal whose default action on this platform is termination; the installed handler changes that action for this shell. The builtin signals this currently executing Bash process, not a saved PID from an earlier job. Returning from the handler permits ordinary execution to continue.

Single quotes preserve the action at installation. The function later reads the current label and passes it through a quoted data expansion. Using double quotes around an action can expand variables during installation instead; embedding data into that saved source can also create unintended shell syntax. Prefer a fixed handler function with explicit state over constructing trap source from untrusted text. Sending a signal does not erase the receiver's earlier writes.

### 4. Preserve the exit status before cleanup commands overwrite it

```bash
if /bin/bash --noprofile --norc -c '
    cleanup() {
        saved=$?
        trap - EXIT
        printf "cleanup observed status=%s\n" "$saved"
        exit "$saved"
    }
    trap cleanup EXIT
    exit 7
'; then
    status=0
else
    status=$?
fi
printf 'caller observed status=%s\n' "$status"
```
```output
cleanup observed status=7
caller observed status=7
```

The first handler command saves the status that led to EXIT. Printing or removing a trap produces a new command status, so capture first. The handler disables its own EXIT action before explicitly exiting with the saved value, making its final policy clear. A cleanup failure might instead deserve a different reported status; that choice belongs in the interface. EXIT is not synonymous with TERM, and an unhandled signal is not a promise that this handler will run. Handle the termination paths you intend to support and still document SIGKILL and other unclean exits.

### 5. Restore a caller's handler rather than silently replacing it

```bash
trap 'printf "original handler\n"' USR1
saved_trap=$(trap -p USR1)
trap 'printf "temporary handler\n"' USR1
kill -USR1 "$BASHPID"
if [[ -n $saved_trap ]]; then
    eval "$saved_trap"
else
    trap - USR1
fi
kill -USR1 "$BASHPID"
trap - USR1
```
```output
temporary handler
original handler
```

`trap -p` emits Bash source describing the installed action. Here the string comes directly from Bash's own trap formatter for this trusted shell state; evaluating it restores that exact prior definition. This narrow source round-trip is different from evaluating user text, filenames, or tool output. An empty saved string means no prior installed action, so reset instead. Bash supports inspecting traps with this trap-only command-substitution idiom.

This straight-line example has no early return or failing body. A reusable helper must also restore state on every exit path it promises, while preserving its result. Alternatively, place temporary trap changes in a subshell if no parent mutation is required. Trap changes are shell-global state, not automatically local to a function; `local` variables alone do not restore them. Restoration is not an atomic shield against every intervening signal.

### 6. An inherited ignored disposition differs from a caught handler

```bash
trap '' USR1
/bin/bash --noprofile --norc -c '
    trap - USR1
    kill -USR1 "$BASHPID"
    printf "child retained inherited ignore\n"
'
trap - USR1
printf 'parent restored its original handling\n'
```
```output
child retained inherited ignore
parent restored its original handling
```

An ignored disposition can survive execution of another program. A signal ignored when a noninteractive Bash starts cannot simply be trapped or reset there using `trap`; the fresh Bash therefore continues after signaling itself. By contrast, a caught handler is not arbitrary executable code inherited across an external program's exec. Caught traps in subshell environments also have reset rules; do not assume a parent cleanup function automatically protects every child.

When job control is disabled, Bash starts asynchronous commands with SIGINT and SIGQUIT ignored in addition to inherited dispositions. Consequently, “send Ctrl-C's signal to every background worker” is not a complete shutdown design. Choose a deliberate termination or cooperative protocol and verify the actual receiver's behavior. GNU documents [signal handling and asynchronous commands](https://www.gnu.org/software/bash/manual/html_node/Signals.html); Linux documents [disposition inheritance](https://man7.org/linux/man-pages/man7/signal.7.html).

### 7. ERR is conditional shell behavior, not a universal exception hook

```bash
trap 'printf "ERR observed status=%s\n" "$?"' ERR
false
printf 'continued without errexit\n'
if false; then
    printf 'unexpected success\n'
else
    printf 'conditional failure handled explicitly\n'
fi
trap - ERR
```
```output
ERR observed status=1
continued without errexit
conditional failure handled explicitly
```

The ERR action can run even when `set -e` is off. It has syntactic exclusions related to the errexit contexts discussed in lesson 006; the tested `if` condition is one exclusion. Functions, subshells, and command substitutions also have inheritance rules, with `errtrace`/`set -E` affecting ERR inheritance. Neither enabling an option nor adding an ERR trap makes every nonzero status an exception with automatic rollback. Explicitly classify expected failures and check the results that determine correctness.

### 8. Let a trap request a cooperative shutdown; perform work in normal flow

```bash
/usr/bin/mkfifo control
exec {control_fd}<> control
(
    IFS= read -r request <&"$control_fd"
    if [[ $request == stop ]]; then
        printf 'worker acknowledged stop\n' > worker.txt
    fi
    exec {control_fd}>&-
) &
child=$!
stop_requested=no
trap 'stop_requested=yes' USR1
kill -USR1 "$BASHPID"
if [[ $stop_requested == yes ]]; then
    printf 'stop\n' >&"$control_fd"
fi
wait "$child"
exec {control_fd}>&-
trap - USR1
/bin/cat worker.txt
printf 'owner collected completion\n'
```
```output
worker acknowledged stop
owner collected completion
```

A **FIFO**, or named pipe, is a filesystem name for a pipe-style byte channel. `mkfifo` creates the name, not a file of stored record bytes. On Linux, opening it with `<>` supplies both read and write access without waiting for another opener; this behavior is not a portable POSIX FIFO recipe. The allocated descriptor is inherited by the child. The protocol contains one newline-terminated command, and the parent sends it only after its flag is set. The child's read can wait for the message, so no sleep establishes correctness.

The trap only records a request. Normal control flow sends the cooperative message and collects the child's completion; the handler does not walk PIDs or interrupt arbitrary cleanup. The child must honor this protocol. A worker stuck elsewhere, ignoring its channel, or exiting abnormally requires another policy. This example has one reader and one writer of a short fixed message; it is not a general multiple-writer record protocol.

### 9. EOF depends on every inherited write reference

```bash
/usr/bin/mkfifo stream
exec {anchor}<> stream
exec {input_fd}< stream
(
    exec {anchor}>&-
    /bin/cat <&"$input_fd" > received.txt
    exec {input_fd}<&-
) &
reader=$!
printf 'payload\n' >&"$anchor"
exec {anchor}>&-
exec {input_fd}<&-
wait "$reader"
/bin/cat received.txt
printf 'reader completed after writer references closed\n'
```
```output
payload
reader completed after writer references closed
```

Opening `input_fd` succeeds because the parent's read/write anchor already holds a writer. The child explicitly closes its inherited anchor before reading. The parent writes and closes its own anchor. After the buffered payload is consumed, no write references remain, so cat observes EOF and exits. Keeping the child's unused anchor open would prevent that EOF: the reader itself would still hold a write reference, even though it never intended to write. Closing the FIFO pathname or merely deciding “production is done” is not the needed state transition.

The example closes the inherited reader reference too when finished. A descriptor copy belongs to the process holding it; closing the parent's copy does not revoke the child's. Linux's [pipe reference](https://man7.org/linux/man-pages/man7/pipe.7.html) derives EOF from the absence of write ends and describes why unnecessary descriptor copies matter.

### 10. A closed reader can cause a writer's SIGPIPE

```bash
/usr/bin/yes record | /usr/bin/head -n 1
observed=("${PIPESTATUS[@]}")
printf 'writer status=%s reader status=%s\n' "${observed[@]}"
```
```output
record
writer status=141 reader status=0
```

`yes` keeps producing; `head` accepts one line and closes its input. Once all reader references are gone, a later write generates SIGPIPE for the writer. With the ordinary disposition used here, the writer terminates. Bash reports `128 + 13 = 141` for SIGPIPE on this Linux system, while the reader reports success. No relative sleep duration is involved: the producer continues until the reader's closure makes further writing fail.

If SIGPIPE is ignored, the write instead exposes an EPIPE error to the program, which must choose its response. Pipe buffering and write sizes affect when the event occurs; they do not change the ownership rule. Whether this producer termination counts as an application failure depends on the contract: a deliberate one-line sample differs from a task that requires the complete stream. `pipefail` chooses an aggregate status, not that policy. A number above 128 alone does not uniquely prove a signal, because a process can deliberately exit with the same number; lesson 012 examines that ambiguity.

## Ownership rules before writing cleanup

Record each launch immediately, and collect each required result with an explicit completion policy. Do not search command names and assume every match belongs to you. Do not signal a saved numeric PID after its lifetime may have ended. Bash may already have reaped a child while retaining its status, so postponing explicit `wait` does not solve numeric PID reuse. A `kill -0` check followed by `kill` has a race between its two operations.

For these lessons, cooperative channels and draining finite owned children avoid destructive PID-based cleanup. Stronger enforcement can require a supervisor with kernel-backed process handles, carefully established groups, or another containment mechanism, plus defined behavior for escape and lifetime reuse. Neither process groups nor sessions automatically include every future descendant. Re-parenting, new groups, new sessions, and programs that daemonize change the relevant relationships. The shell/terminal project contracts intentionally state their narrower direct-child and original-group limits.

Signals also require permission. An ordinary process cannot assume authority to signal any chosen PID; privilege does not make a mistaken target correct. The examples use fixed handlers and self-signals, and no process-group broadcast. An EXIT trap may remove owned files or close owned descriptors, but must not infer ownership from a reusable number or a convenient pathname pattern.

## Exercises

1. In a parenthesized Bash child, compare `$$`, `BASHPID`, and the parent's captured `$!`. Which value should identify the Bash process actually executing a self-signal?
2. Draw the process-tree, process-group, and descriptor relationships for example 2. Explain why `&` alone does not authorize `kill -- -$!` as group cleanup.
3. Distinguish successful signal delivery, a handler returning, a process terminating, and a collected child status. Which observations imply the next?
4. A developer installs `trap "printf '%s\n' '$label'" TERM` with data supplied by a user. Identify both the expansion-time mistake and the source/data boundary problem. Give a fixed-action alternative.
5. An EXIT handler prints “cleaning” before assigning `saved=$?`. Diagnose the resulting evidence loss and give the required operation order.
6. A helper temporarily replaces USR1 handling but returns early before restoration. Explain the caller-visible defect and when a subshell is an appropriate isolation choice.
7. Why are `trap '' USR1` and `trap - USR1` not interchangeable? Predict a fresh noninteractive Bash's attempt to undo an ignored-on-entry signal.
8. Explain why an ERR trap does not see every failure in a function invoked as an `if` condition. Which earlier lesson supplies the relevant control-flow context?
9. Prove that example 8's worker cannot complete the intended acknowledgment before the stop message exists. State the assumptions needed for eventual completion.
10. In example 9, keep the child's anchor descriptor open. Why can EOF fail even after the parent closes every one of its own descriptors? Would removing the FIFO's pathname fix it?
11. Derive statuses 141 and 0 in example 10. State how ignoring SIGPIPE changes the writer's interface, and why `pipefail` cannot decide whether one-line sampling was successful.
12. A cleanup routine uses `kill -0 "$old_pid" && kill -TERM "$old_pid"`. Explain why both commands can succeed while the second targets the wrong process.
13. Compare a kernel zombie with a completed Bash job whose status is cached. Why does “not explicitly waited yet” fail as a proof of stable PID identity?
14. A project claims all descendants are stopped because it signaled one process group. Construct a counterexample and state what evidence and enforcement a stronger claim would require.

## Worked solutions

1. `$$` keeps the original shell's value in this subshell environment; BASHPID changes to the actual child's PID. For the simple asynchronous subshell, the parent's captured `$!` equals that child BASHPID. Use the current BASHPID for the taught builtin self-signal. Do not replace this with a stored ID from an unrelated earlier operation.
2. There is a parent/child edge, but both processes have the same PGID and SID with job control off. Descriptors are inherited separately. `$!` is a process identifier, not proof that a group of that number exists or contains only authorized work. Even an intentionally created group requires a lifetime and membership contract.
3. A successful signal request does not prove the receiver ran its handler, terminated, or produced a completion result. A handler can return and allow the process to continue. Termination makes status collectable, but a particular controller still needs the relevant wait result. None of the earlier observations alone implies the next in the general case.
4. Double quotes expand label at installation, taking a snapshot rather than reading the later value. Inserting that value into the saved action makes its characters part of shell source, potentially breaking its supposed quoting. Define `report(){ printf '%s\n' "$label"; }` and install the fixed action `trap report TERM` if current-value semantics are intended. A snapshot can instead be stored as data in a separately owned variable read by that function.
5. The printf normally leaves zero, hiding the exit cause. First save `$?`, then disable or adjust the handler if needed, perform owned cleanup, and explicitly implement the chosen final-status policy. If cleanup failures should supersede the original failure, record both before choosing; do not let the last incidental command choose accidentally.
6. Traps belong to the shell, so later caller signals run the helper's stale action. Restore the saved definition on each promised exit path. A subshell can isolate trap changes when parent state does not need to be modified; its separate lifecycle must still be accounted for. Trap restoration itself does not guarantee recovery from uncatchable termination.
7. The empty action selects ignore; the dash requests original handling. Ignored-on-entry signals cannot be reset/trapped normally by a fresh noninteractive Bash, so the fresh child in the example retains ignore. In the parent, reset restores the disposition it originally inherited, which was not that newly installed ignore.
8. ERR follows conditional syntactic exclusions related to errexit. Testing a function can change how failures inside its body are treated; it is not an exception boundary wrapped around every command. Lesson 006 develops that distinction. Use explicit checks for correctness-critical operations instead of assuming the trap observed them all.
9. The child executes its acknowledgment write only after its read obtained the newline-terminated stop message and the value matched stop. FIFO blocking establishes that causal dependency, independent of scheduling speed. Completion additionally assumes the parent sends, the processes get scheduled, reads/writes succeed, and neither is externally killed or stuck elsewhere. A finite message does not by itself prove a wall-clock deadline.
10. The child's unused anchor is still a write-end reference. The kernel cannot report EOF while that writer exists, even though it will never send data. Unlinking a FIFO name does not close already-open descriptors. Close the actual inherited descriptor in the process holding it; ownership is about references, not merely names.
11. Head reads one line, prints it, and exits zero. Yes eventually attempts a write after all readers close; ordinary SIGPIPE termination becomes Bash status 128+13=141 here. Ignoring the signal exposes EPIPE to the writer instead. Pipefail only aggregates component statuses; whether early reader completion is the requested result is an application decision.
12. The first check does not reserve the target. The old process can exit and its number can be reused before the second call, or the number may already identify another permitted process. Both calls can then succeed for an unintended lifetime. Use a design with a genuine identity/lifetime guarantee; a repeated numeric check is not such a guarantee.
13. A kernel zombie still has exit information pending kernel collection and retains its kernel identity. Bash can collect it automatically, release that identity, and keep the result in its own table. Later explicit wait can retrieve a shell-cached result. These are different lifetimes; a cached result does not make sending a signal to its numeric PID safe.
14. A child can start another session or move its work into a different process group, escaping the original group's membership. A group signal does not recursively traverse parentage. A stronger design must define the allowed process behavior, maintain appropriate ownership/containment, account for process creation and escape, and observe completion within that scope. Neither successful signal delivery nor one exited leader proves all descendants stopped.

## Checkpoint

Before adding a trap, state which process owns it, when its variables expand, what status it preserves, and how its predecessor is restored. Before signaling, state why the identifier still denotes an authorized lifetime and why its target set is correct. Before waiting for EOF, enumerate every writer reference. Trace a normal path, a caught failure, an ignored signal, and an unclean termination separately. The next lesson builds completion accounting and a bounded pool without pretending that a trap turns Bash into an arbitrary-process supervisor.

## Primary references

GNU's [signals](https://www.gnu.org/software/bash/manual/html_node/Signals.html), [trap builtin](https://www.gnu.org/software/bash/manual/html_node/Bourne-Shell-Builtins.html), [Bash variables](https://www.gnu.org/software/bash/manual/html_node/Bash-Variables.html), and [job control](https://www.gnu.org/software/bash/manual/html_node/Job-Control-Basics.html) were checked against installed Bash 5.2 documentation and local help. Linux's [signals](https://man7.org/linux/man-pages/man7/signal.7.html), [process credentials/groups](https://man7.org/linux/man-pages/man7/credentials.7.html), [wait](https://man7.org/linux/man-pages/man2/waitpid.2.html), [kill](https://man7.org/linux/man-pages/man2/kill.2.html), and [pipes](https://man7.org/linux/man-pages/man7/pipe.7.html) describe the kernel mechanisms and their limits.
