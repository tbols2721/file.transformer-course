# 016 — Process groups, sessions and terminal foreground ownership

## Prerequisites

Read [007 — the small shell](../../../linux/lessons/02_build_shell/007_building_a_small_shell.md), [008 — the PTY terminal](../../../linux/lessons/03_build_terminal/008_building_a_pty_terminal.md), [011 — signal and child ownership](../../../linux/lessons/05_processes/011_traps_signals_and_child_ownership.md) and [012 — waiting and bounded concurrency](../../../linux/lessons/05_processes/012_waiting_and_bounded_concurrency.md). Review Python [functions](../../../lessons/04_python/034_functions_scope_and_contracts.md), [exceptions](../../../lessons/04_python/035_errors_modules_and_testing.md) and [files/data validation](../../../lessons/04_python/036_files_and_data_validation.md). Descriptor copying and close-on-exec are developed in the published [Linux015 lesson](../../../linux/lessons/07_descriptors/015_descriptor_references_and_exec_inheritance.md). The original authoring PLAN (not included in public edition) predates Linux015 publication; its older staged015 context is historical.

This lesson explains the independently reviewed finite mechanism. At the staged checkpoint (2026-10-04), the staged finite suite passed 36 groups (9 normal fixtures and 22 named fault/control records) in one source-bound execution. Its independent native/report review accepted that staged scope. The separately executed desktop receipt covers 2 routes, 6 panels and 24 controls; independent teaching/browser review accepted that staged scope. Those receipts did not establish relocated/canonical execution. Current canonical source, native, desktop and publication status is recorded in the current report (not included in public edition). Read the [lab guide](../../labs/04_job_control/README.md), [protocol](../../labs/04_job_control/PROTOCOL.md) and observed report (not included in public edition). Browser calculations are a declared state model; their controls execute no native fixture or terminal operation.

## Learning goals

Separate parentage from group/session membership and terminal foreground ownership. Derive which processes a configured interrupt character targets. Predict background terminal reads, selected writes and terminal-control operations under explicit flags and signal policies. Distinguish a stop, continuation, termination and collected result. Design cleanup over acquired children and descriptors without using a reusable number as permanent identity. Explain the machinery still required to extend our shell with `jobs`, `fg` and `bg`.

## Mental model

Draw three structures plus lifecycle state. The process tree answers **who is the current parent?** The grouping diagram answers **which process group and session contain a process?** The terminal diagram answers **which session owns the controlling terminal and which group is foreground?** Running, stopped and terminated are additional states of a process. Changing one structure need not change the others.

Consider symbolic processes C, A1, A2 and B1. C is the coordinator and parent of the other three. A1 and A2 belong to group A. B1 belongs to group B. All belong to session S. Terminal T controls S and selects A as foreground. B1 is background relative to T even if it runs and produces a heartbeat. A stopped A1 still belongs to A; stopping it does not move the terminal's foreground selection.

```text
parent tree:        C -> A1, A2, B1
session S groups:  A = {A1, A2}; B = {B1}; coordinator group = {C}
terminal T:        controlling session S; foreground group A
process states:    independent running/stopped/terminated observations
```

A shell **job table** is another structure in shell memory. A job might represent a pipeline whose members share a process group. The kernel does not know that the user calls it job `%1`, and it does not parse `fg`. Our lesson007 shell has no such table or background grammar. Our lesson008 terminal transports bytes and renders a declared output subset; it does not supply missing shell semantics.

### Define the notation before deriving the rules

Let **P** be the finite set of modeled processes. A set lists members without implying an order. Let `parent(p)` be the current parent of process p, `g(p)` its process-group ID and `s(p)` its session ID. Let **T** identify one controlling terminal and **F(T)** its foreground process-group ID. An ID is a label in this calculation; native PIDs are reusable numeric identifiers, not these persistent symbolic labels.

Read `p ∈ P` as “p is a member of P.” Read `=` as “equals.” Read `∧` as “and,” requiring both statements. Read `⇒` as “implies”: whenever the left conditions hold, the stated right consequence follows under our declared rules. Read `⇔` as “if and only if,” requiring both directions. Membership in a group is:

`members(G) = {p ∈ P : g(p) = G}`.

The colon means “such that.” Every group belongs to one session. For members of the same group, session membership agrees. A valid foreground selection requires a nonempty group in the controlling terminal's associated session. For a process in that session, define:

`foreground(p,T) ⇔ g(p) = F(T)`.

This is a relation to T. It says nothing about whether p is scheduled, stopped, done, authorized for a task, or useful. Merely having a descriptor for a terminal also does not prove that terminal is the process's **controlling** terminal.

With ISIG enabled, VINTR enabled rather than set to the disabled control-character value, and incoming input byte equal to VINTR, the terminal generates SIGINT for its foreground group. The selected set is `members(F(T))`. Each receiver's disposition and mask then determine termination, a handler, pending delivery or ignored delivery. Sending two ordinary signals does not promise two handler calls: ordinary signals may coalesce.

For background reads, our base case requires a non-orphaned group with default, unblocked SIGTTIN. A background attempt to read its controlling terminal generates SIGTTIN for the group; its default action stops the group. Ignoring or blocking SIGTTIN, or an orphaned group, can instead produce EIO. An **orphaned group** has no member with a parent outside that group but inside the same session. Our ordinary worker group is not orphaned because coordinator C is its parent, outside its group and inside S.

For background writes, the comparable base case uses default, unblocked SIGTTOU and a non-orphaned group. TOSTOP clear permits the declared ordinary terminal write; TOSTOP set causes SIGTTOU, whose default action stops the group. **Background terminal-control operations have separate rules.** In particular, a background `tcsetpgrp` caller can receive SIGTTOU even with TOSTOP clear, unless it blocks or ignores that signal. Do not generalize the write rule to every tty operation. [Linux controlling-terminal rules](https://man7.org/linux/man-pages/man7/credentials.7.html), [termios](https://man7.org/linux/man-pages/man3/termios.3.html), [read errors](https://man7.org/linux/man-pages/man2/read.2.html) and [foreground selection](https://man7.org/linux/man-pages/man3/tcgetpgrp.3.html) support these distinctions.

## Speaking the language

| Term | Spoken meaning and local contract |
| --- | --- |
| PID / PPID | Process ID / parent process ID. Current identity label and current parent relationship. Reparenting can change PPID. A collected PID can be reused. |
| PGID / group leader | Process-group ID / a process whose PID equals that PGID. Group membership is separate from ancestry; leader termination does not necessarily empty the group. |
| SID / session leader | Session ID / a process whose PID equals SID. A session contains process groups and may have a controlling terminal. |
| Controlling terminal | Terminal associated with the session. `isatty(fd)` asks about an endpoint, not this session association. |
| Foreground group | Group currently selected by that terminal. Background here means another group in the same session, not simply a command written with `&`. |
| PTY | Pseudo-terminal master/slave pair. Input written to the master enters the slave-side line discipline; slave output can be read at the master. |
| Line discipline | Kernel byte processing, including line collection, echo, editing and configured signal characters. It is not the shell parser or screen renderer. |
| ISIG / VINTR | Enable special signal-character interpretation / the configured interrupt character. VINTR is explicitly byte `0x03` in the proposed fixture. Hexadecimal `0x03` equals decimal three. |
| ICANON / ECHO | Canonical line collection / kernel echo. Disabling canonical collection does not by itself disable ISIG. Echo does not prove an application consumed input. |
| TOSTOP / NOFLSH | Selected background-write stopping / disable signal-character queue flushing. Exact flags, rather than the informal word raw, define our case. |
| Disposition / mask | Default, ignored or handled signal action / signals whose delivery is blocked. Blocked signals may remain pending. |
| SIGINT / SIGTSTP | Interrupt / terminal suspend. Default actions differ: interrupt terminates; terminal suspend stops. |
| SIGTTIN / SIGTTOU | Terminal input/output job-control signals for the selected background operations. Default action is stop. |
| SIGCONT | Continue a stopped process. Continuing does not transfer tty ownership or establish task completion. |
| Waitable / reaped | A child event/status is available to its eligible owner / a terminal status has been collected, releasing its kernel PID identity. Stop observation does not reap a terminated child. |
| pidfd | Linux file descriptor referring to a particular process. Direct cleanup can use this handle without signaling a recycled PID. The handle is not a process-group handle. |
| Subreaper | Process-local Linux attribute allowing a live ancestor to adopt orphaned descendants and collect their statuses. Our proposed fresh disposable supervisor alone gets it. |
| Job table | Shell records over jobs, members and observed states. Kernel process groups do not implement shell job names, grammar or policy. |

### APIs and ownership before implementation

`os.setsid()` creates a session and a process group for a caller that is not already a group leader; both new IDs equal its PID. Initially it has no controlling terminal. Fork preserves group/session membership; exec preserves those identities. `os.setpgid(pid,pgid)` sets allowed group membership: zero pid means caller and zero pgid means that process's PID. Joining an existing group requires the same session. A session leader cannot be moved to another group. A parent cannot change a child with this API after that child has executed a new program image; EACCES is one relevant failure. [setsid](https://man7.org/linux/man-pages/man2/setsid.2.html) and [setpgid](https://man7.org/linux/man-pages/man2/setpgid.2.html) define the restrictions.

Python `subprocess.Popen` creates a process handle from a fixed argument vector. `shell=False` passes that vector without a shell-source parse. `start_new_session=True` performs setsid in the child before exec. `process_group=0` performs setpgid there for a new group; an allowed existing PGID can join a group. These parameters avoid an arbitrary `preexec_fn`. `close_fds=True` closes unintended nonstandard descriptors for exec; `pass_fds` lists the exact control handles retained. We still register each returned process and pipe immediately: creation and bookkeeping are separate operations. [Python Popen](https://docs.python.org/3.12/library/subprocess.html#subprocess.Popen) documents the child setup.

`os.openpty()` returns new master and slave descriptors. A newly created session leader without a controlling tty can use Linux `TIOCSCTTY` with argument zero to associate its new slave. Argument one can request stealing a terminal under additional privilege; it is excluded. No operation in this lab may target the everyday terminal, `/dev/tty`, or a caller-selected tty. [TIOCSCTTY](https://man7.org/linux/man-pages/man2/TIOCSCTTY.2const.html) specifies acquisition.

`os.tcgetpgrp(fd)` reads foreground selection from the caller's controlling tty. `os.tcsetpgrp(fd,pgid)` selects a nonempty group belonging to that tty's associated session. The coordinator verifies group membership and retains its leader identity; it temporarily blocks SIGTTOU only around its own handoff and restores the previous mask in `finally`. No child is launched under that temporary mask. `signal.pthread_sigmask` changes the calling thread's blocked set, so a copied mask requires deliberate child policy.

`termios.tcgetattr` retrieves attributes as a structured list; `tcsetattr` applies a list at a specified update point such as `TCSANOW`. Read-back checks the actual chosen flags and control bytes. The proposed noncanonical cases use VMIN one and VTIME zero, meaning a positive blocking read awaits at least one byte; a monotonic owner deadline and cleanup remain separate. Python's [termios](https://docs.python.org/3.12/library/termios.html) and [signal](https://docs.python.org/3.12/library/signal.html) APIs explain these structures.

`os.waitid` reports typed child events. `WSTOPPED`, `WCONTINUED` and `WEXITED` select kinds; `WNOHANG` avoids waiting for an unavailable event; `WNOWAIT` observes without consuming it. `CLD_STOPPED` with SIGTTIN is not `CLD_KILLED` with SIGINT. A continued event can be missed as a distinct observation if the child exits before collection; our resumed byte acknowledgement is a separate observation. Calling `Popen.poll()` or `wait()` can reap, so neither is an identity-preserving replacement for WNOWAIT. [Linux wait](https://man7.org/linux/man-pages/man2/waitpid.2.html) defines the event boundary.

`os.pidfd_open` acquires a process identity handle. Acquire it while exclusive ownership retains the real unreaped child; default SIGCHLD, no competing reaper and no auto-reap policy matter. `signal.pidfd_send_signal` targets that one process. A successful request is not a completion receipt. The dedicated supervisor's process-local subreaper role permits adoption and collection if the coordinator exits; it does not make arbitrary unknown PIDs owned. [pidfd acquisition](https://man7.org/linux/man-pages/man2/pidfd_open.2.html), [pidfd signaling](https://man7.org/linux/man-pages/man2/pidfd_send_signal.2.html) and [subreaper adoption](https://man7.org/linux/man-pages/man2/PR_SET_CHILD_SUBREAPER.2const.html) are distinct interfaces.

## Translation practice

1. Translate “the child is in the background” into a relationship to a named terminal.
2. Repair “Ctrl-C kills the shell PID.”
3. Translate “wait reported a stop” into what happened and what remains owned.
4. Repair “put the job in the foreground by sending SIGCONT.”

Answers: its PGID differs from that controlling terminal's foreground PGID, within the associated session. A configured interrupt byte under ISIG causes the tty to generate SIGINT for the selected group, then each member's signal policy applies. Stop means execution was suspended; it does not establish exit or collect a terminal result. SIGCONT resumes execution; foreground handoff is a separate terminal operation.

## Worked examples

### 1. Move the foreground selection, preserve the process tree

Use the graph from the mental model. First `F(T)=A`. Then `foreground(A1,T)` and `foreground(A2,T)` are true while `foreground(B1,T)` is false. Set `F(T)=B`. The foreground predicates reverse, but `parent(A1)=parent(A2)=parent(B1)=C` remains true. Each group stays in S. A1 can remain stopped throughout either selection; foreground membership and process state answer different questions.

Selecting group X in another session would violate the same-session precondition. A useful native negative control uses a separately owned fixed child in its own session, records the rejected handoff and preserves T's earlier foreground group. It never tests against an unrelated existing user's group.

### 2. Input byte, group target and default termination

Before action, both A workers report ready with explicit default, unblocked SIGINT. B is also ready. T has ISIG on, VINTR byte three, echo off and noncanonical collection. Write one byte `0x03` to the owned master. The line discipline recognizes VINTR, consumes its control meaning and generates SIGINT for group A. The proposed oracle observes actual terminal wait events for both A workers: `CLD_KILLED` with SIGINT. B's subsequent control acknowledgement is a finite responsiveness observation. It does not prove every possible signal history or bounded delivery latency.

In a fresh control, set ISIG off before readiness. The same byte is then data: the foreground read acknowledges exact `0x03` and eventually exits normally. This positive data/termination observation avoids passing because no signal happened during an arbitrary sleep. Merely switching ICANON off would not create this control, because ISIG is an independent flag.

### 3. Read stop, handoff, continuation, data and collection

Set `F(T)=A`. B has default unblocked SIGTTIN and is non-orphaned: its parent C is in another group in S. B announces READ over its separate control pipe and attempts a one-byte tty read. The owner observes `CLD_STOPPED` with SIGTTIN. B has not exited, and the READ announcement does not prove the read returned.

The owner transfers `F(T)` to B, confirms it, sends SIGCONT to B's owned pidfd and writes byte X to the master. B acknowledges X, completes its action, then exits. Collection of the actual terminal result releases the child's wait obligation. Keeping `F(T)=A` while sending SIGCONT can simply make the resumed background read stop again; continuation is not a foreground operation.

### 4. Write permission and tty-control permission differ

With `F(T)=A`, B is background. In a fresh TOSTOP-clear case B writes W; the master captures W and the separate done message acknowledges completion. In a TOSTOP-set case with default unblocked SIGTTOU, B stops when attempting that write. Handoff to B plus SIGCONT lets the write finish; the exact W capture and done acknowledgement establish the resumed action.

Now consider C while group B is foreground. C is background too. `tcsetpgrp` to reclaim the terminal has its own SIGTTOU rule even when TOSTOP is clear. Temporarily blocking SIGTTOU around C's verified handoff is a specific control policy, restored afterward. It is not permission to launch children with all job-control signals accidentally blocked.

### 5. Cleanup preserves observations and ownership

A guard registers every child/descriptor on acquisition before delivering a deferred caller interrupt. On an ordinary failure it stops admission and retains the failure and completed observations. It requests cooperative abort, resumes stopped owned workers if necessary, requests TERM, escalates after the declared grace to KILL through pinned individual handles, and collects every eligible child. If C dies, the fresh supervisor adopts its descendants and collects them using verified ownership.

Closing one descriptor can itself fail after releasing its number. Remove the number from the registry before close, avoid blind retry, and still attempt all remaining owned closes. Preserve the original/first failure and attach cleanup errors. Monotonic phase thresholds initiate this policy; final waits, scheduling and kernel blocking prevent a hard realtime promise. Killing the supervisor, power loss or hostile descendant escape remains outside the guarantee.

## Mechanism before browser controls

The owned coordinator explicitly ignores SIGHUP while restoring and closing its own PTY; workers explicitly restore default declared dispositions and unblock them before READY. The supervisor’s SIGINT/SIGTERM/SIGHUP handlers request cleanup. These fixed policies are recorded, not assumed to describe every shell.

Three declared desktop panels follow these explanations: (1) separate tree/group/session/foreground graph, (2) interrupt-byte interpretation with explicit flags and dispositions, and (3) background access and stop/continue transitions. Their controls operate on fixed declared templates. A documented-rule calculation outside a reachable native fixture trace must say so before controls. Native receipts remain separate; browser code launches no process and changes no terminal.

The model does not implement scheduling, user-space read-ahead buffering, arbitrary orphan lifecycle, full terminal emulation or a shell parser. Additional ignored/blocked signal cases can illustrate documented rules while remaining outside the finite native evidence. The calculations express declared predictions; the finite observed source-bound evidence is separate.

## Exercises

1. C is parent of A1, A2 and B1. A1/A2 are in A and B1 in B, all in S. T selects B. List foreground members and unchanged parent relationships.
2. A2 stops while T selects A. Does its group change? Does T automatically select B?
3. A terminal descriptor passes `isatty`. What additional facts are needed before using it as this session's controlling tty?
4. A child forks and then successfully execs without changing its group/session. Which relationships initially copy and which group/session identities survive exec?
5. A group X belongs to another session. Why can it not become foreground on T? Design an owned negative control.
6. ISIG is on, VINTR is byte three, and T selects A. Derive recipients of input byte three. Why is direct signaling of A1 alone a different operation?
7. ICANON is off and ISIG on. Is byte three necessarily ordinary read data? How does the declared literal-byte control differ?
8. SIGINT is blocked in a modeled recipient. Why does a generated signal not imply immediate termination, and why is handler counting not a message protocol?
9. B is a non-orphaned background group with default unblocked SIGTTIN. It announces READ and then stops. Which acknowledgement is still missing, and what two distinct operations permit its declared read to complete?
10. Compare B's ordinary tty write under TOSTOP clear/set and default unblocked SIGTTOU. Is a successful send or action announcement enough to prove W reached the master?
11. C is background with TOSTOP clear and calls `tcsetpgrp`. Why is the ordinary-write rule insufficient? State a scoped coordinator policy.
12. A stopped child is observed with WNOWAIT. May its owner remove the child record as though it has exited? Explain observation, completion and reaping.
13. An owned close reports EIO after releasing its descriptor. What are the safe registry and remaining-close rules?
14. A proposed test “passes if B shows no output for one second after Ctrl-C.” Replace it with useful finite positive observations, and state their limits.
15. These fixtures pass. What still prevents the lesson007 shell from supporting real `jobs`, `fg` and `bg`? Name at least five missing mechanisms.

## Worked solutions

1. `members(F(T))=members(B)={B1}`. Each child's parent is still C. Foreground selection changes a terminal relation, not the process tree.
2. A2 retains PGID A and SID S. T continues selecting A unless an explicit operation changes it. Stop is lifecycle state, not membership or automatic terminal reclamation.
3. Confirm the caller belongs to the associated session, the terminal is its controlling tty and the descriptor names that terminal. In the lab, trace acquisition from the newly allocated pair and verify the session and tty APIs. `isatty` alone proves none of that association.
4. Fork gives the child a new PID and initially copies PGID and SID. The child's initial PPID is the spawning parent's PID, not the parent's PPID. Successful exec preserves PGID/SID while replacing the program image. It does not necessarily retain every descriptor: close-on-exec and Popen child setup are separate policies.
5. A foreground target must be a nonempty group in the terminal's associated session. Create only a fixed owned child in a separately created session, retain its identity, reject the local request and, if declared, observe EPERM on a bounded kernel probe. Do not choose an unrelated live group number.
6. Both A1 and A2 belong to `members(A)`, so terminal-generated SIGINT targets that group. Direct A1 signaling omits A2 and bypasses input interpretation and tty foreground selection. Their final outcomes still depend on dispositions and masks.
7. No. Noncanonical collection disables line-based collection, while ISIG independently recognizes VINTR. The literal-byte control explicitly switches ISIG off while retaining the declared byte and other relevant settings, then requires an exact data acknowledgement and normal exit.
8. Blocked delivery can leave SIGINT pending; default termination occurs only when it is delivered under that policy. Ordinary signals can coalesce, and Python handler execution is not an independent parallel message channel. Use fixed control frames for counted acknowledgements. This modeled policy is not claimed as native fixture coverage.
9. The actual returned-byte acknowledgement is missing. First transfer and verify T's foreground selection to B; separately continue B through its owned handle. Then provide X and require exact read/done acknowledgement and terminal result. Resume without handoff can repeat the stop.
10. TOSTOP clear permits the declared ordinary background write. Set makes default unblocked SIGTTOU stop this non-orphaned group before the declared action completes. Observe exact W on the master plus done acknowledgement and actual exit; an announced attempt or successful signal request does not establish those facts.
11. `tcsetpgrp` has its own background SIGTTOU behavior. C can block only SIGTTOU around its verified same-session handoff, confirm the result and restore the old mask in `finally`. No workers are spawned under the temporary mask. Ignoring or blocking everything globally would change unrelated policies.
12. No. A stop observation establishes suspension, not termination. WNOWAIT leaves status available; the owner keeps the child and handle registered. After an actual terminal event and all intended identity-dependent operations, collection discharges the wait obligation and releases kernel identity.
13. Remove the owned number before calling close, so an after-release error never prompts a blind retry of a reusable integer. Attempt every remaining owned close, preserve the original/first error and report secondary cleanup errors. Missing release is failure, not success inferred from intention.
14. Observe both default-policy foreground members' actual SIGINT termination events; require the background worker to complete a subsequent control acknowledgement. In a fresh ISIG-off control require exact byte-three read and normal exit. These finite events show the declared mechanism in those cases, not universal signal absence, race freedom or delivery latency.
15. Missing pieces include background grammar, a job table for every pipeline member, race-aware group assignment/launch barriers, group-wide stop/termination collection, foreground reclamation, saved per-job tty modes, SIGCHLD event handling, correct child signal resets, `fg`/`bg` policies, and exit/HUP/disown policy. The fixtures supply kernel-mechanism evidence, not these shell features.

## Checkpoint

Draw the tree, group/session membership and T's foreground relation separately. Predict the two interrupt controls and both TOSTOP outcomes before using a browser control. Explain why a stop, a resume, a byte acknowledgement and a reaped result are distinct observations. Name every acquired child and descriptor owner in a failure trace.

Then propose a later shell extension without claiming it already exists: job records for pipeline members, group launch barriers, stopped-job states, foreground transfer and reclamation, per-job terminal attributes and `jobs`/`fg`/`bg` commands. Broader Bash compatibility, C implementation, hostile-code isolation, general descendant supervision and hard realtime bounds remain separate work. The accepted [command runner](../../../harness/projects/03_command_runner/README.md) manages its original group; it does not acquire these interactive shell features from this lesson.
