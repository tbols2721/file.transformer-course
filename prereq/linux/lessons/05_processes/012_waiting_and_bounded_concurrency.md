# 012 — Waiting and bounded concurrency

## Prerequisites

Complete [011 — Traps, signals, and child ownership](011_traps_signals_and_child_ownership.md). Review [004](../01_bash/004_pipelines_redirections_and_process_state.md) for pipeline status, [005](../01_bash/005_functions_arrays_and_interfaces.md) for arrays and function results, and [006](../01_bash/006_robust_scripts_and_failure_design.md) for explicit failure policies.

Each Bash fence runs independently in a fresh empty directory under clean, noninteractive Bash 5.2 with job control off. Exact stdout follows each block; the complete block has status zero and empty stderr. Expected failures and signal-termination diagnostics are captured. No example uses root, a network, external user files, or a process-group broadcast. Files, FIFOs, and children belong to their individual example. Output order is either established by synchronization or chosen by the parent's reporting policy, not guessed from sleep durations.

## Learning goals

Collect every owned result without confusing a launch with completion. Understand exact waits, no-argument waits, nonchild errors, signal-like statuses, interrupted waits, and `wait -n -p`. Distinguish a bounded number of tracked tasks from actual CPU parallelism. Derive a simple pool's occupancy invariant, implement drain and stop-admitting policies, and explain the limits of cancellation and elapsed-time claims.

## Mental model

A scheduler owns a finite input list and a set of launched tasks whose results have not been collected. Launching adds an entry; collecting the result removes one. A concurrency limit L restricts that set. A task may already have exited while its entry remains, so the number of actually running workers is at most the number tracked. Conversely, an empty tracking set is meaningful only if every launch was registered and every relevant result accounted for.

A PID saved from `$!` is an input to Bash's child-status bookkeeping, not a general-purpose process handle for later signaling. `wait` retrieves information about children/jobs known to this shell; it cannot adopt an arbitrary unrelated process merely because you know its PID. The shell can cache status after kernel reaping. That distinction matters for `wait -n`, identifier reuse, and cleanup, as lesson 011 explains.

A **drain** policy stops launching at the chosen point and waits for already admitted work to finish. A **stop-admitting-on-error** policy refuses more input after observing a failure but can still drain existing tasks. **Forceful cancellation** is a different operation: it requires a real process-lifetime and signaling design. Calling all three “fail fast” hides which actions actually occur. None rolls back writes already performed by a task.

## Speaking the language

| Form or term | Spoken reading | Contract |
| --- | --- | --- |
| `wait "$child"` | “Collect this known child's result” | Returns its shell status, subject to interruption/error rules |
| `wait "$a" "$b"` | “Wait for a and b; report the last specified result” | It does not aggregate both statuses |
| `wait` | “Wait for the shell's eligible background work” | Without IDs, reports zero on ordinary completion rather than each child's failure |
| `wait -n` | “Wait for one eligible job” | Not a durable queue of every historical child completion |
| `wait -n -p completed ...` | “Collect one result and assign its identifier” | The variable is unset first; test whether it was assigned |
| `wait -f ...` | “Wait for termination, not just job-state change” | Relevant when job control is enabled |
| Admission | “Accept a task for launching” | Consumes one tracked slot |
| Collection | “Record the wait result” | Releases a tracked slot only after the chosen completion rule |
| Head-of-line blocking | “An older task delays collecting later tasks” | Can leave capacity unused even when later tasks already finished |

An exit status is not a full structured cause. Bash commonly reports `128 + signal_number` for signal termination, but an ordinary `exit` can choose the same value. A trapped signal can also interrupt a wait and produce a value above 128 even though the child is still running. The status, the trap state, the `-p` output variable where applicable, and the program's contract must be interpreted together. See [GNU wait](https://www.gnu.org/software/bash/manual/html_node/Job-Control-Builtins.html) and [signal handling](https://www.gnu.org/software/bash/manual/html_node/Signals.html).

## Translation practice

1. Translate “run at most two at a time” into a state invariant before choosing a loop.
2. Repair “wait returned nonzero, so the child is definitely finished.”
3. Distinguish “stop after observing a failure” from “no task ever starts after another task physically fails.”
4. Explain why printing completed results in input order says nothing about their physical completion order.

Answers: keep `0 ≤ tracked ≤ 2`, register every launch, and release slots only on the defined collection path. A wait may instead be interrupted or reject an unknown identifier. A failure can exist before the scheduler observes it, so additional tasks may already be admitted. The parent can buffer or delay reports independently of when children finish.

## Worked examples

### 1. Collect statuses individually when every result matters

```bash
(exit 4) &
first=$!
(exit 0) &
second=$!
if wait "$first" "$second"; then
    combined=0
else
    combined=$?
fi
printf 'multi-ID wait=%s\n' "$combined"
(exit 4) &
first=$!
(exit 0) &
second=$!
for child in "$first" "$second"; do
    if wait "$child"; then
        status=0
    else
        status=$?
    fi
    printf 'individual=%s\n' "$status"
done
(exit 9) &
wait
printf 'bare wait=%s\n' "$?"
```
```output
multi-ID wait=0
individual=4
individual=0
bare wait=0
```

The first call returns the result for the final ID in its argument list, which is the successful second child. It does not compute a failure summary. The second pair is collected separately in the parent's chosen order. Bare wait on the third child returns zero when its no-ID operation completes, so it is not a substitute for per-task accounting. Each launch here is finite; neither ordering nor aggregate policy is inferred from a race between exit times.

### 2. Wait is not a general PID-liveness interface

```bash
if wait "$BASHPID" 2> diagnostic.txt; then
    status=0
else
    status=$?
fi
printf 'nonchild wait status=%s\n' "$status"
diagnostic=$(< diagnostic.txt)
if [[ $diagnostic == *'not a child'* ]]; then
    printf 'nonchild diagnostic observed\n'
fi
```
```output
nonchild wait status=127
nonchild diagnostic observed
```

A process is not its own child. Bash rejects this wait without implying that the process does not exist. The example checks meaningful diagnostic text rather than printing a nondeterministic PID. Likewise, a newly executed Bash generally cannot collect the original shell's child just because the numeric ID was passed as an argument. Preserve ownership in the process that launched the work, or use a deliberately designed supervisor protocol.

### 3. A signal-like status is not a unique cause code

```bash
{
    (kill -TERM "$BASHPID") &
    child=$!
    if wait "$child"; then
        status=0
    else
        status=$?
    fi
    printf 'terminated child status=%s\n' "$status"
} 2> termination.txt
(exit 143) &
child=$!
if wait "$child"; then
    status=0
else
    status=$?
fi
printf 'ordinary exit status=%s\n' "$status"
```
```output
terminated child status=143
ordinary exit status=143
```

The first child signals its own currently executing Bash process. Its termination is `128 + 15 = 143` on this Linux system, and any shell-generated termination notice is captured. The second explicitly exits 143. A caller seeing only the numeric Bash status cannot distinguish those causes. Lower-level wait APIs can retain a separate termination-by-signal field; a Bash integer interface compresses that information. Do not classify every value above 128 as proof that your cancellation succeeded.

### 4. Completed-job eligibility and cached exact status can differ

```bash
(exit 7) &
child=$!
while [[ -n $(jobs -pr) ]]; do
    :
done
completed=stale
if wait -n -p completed "$child" 2> diagnostic.txt; then
    next_status=0
else
    next_status=$?
fi
if [[ -v completed ]]; then
    assigned=yes
else
    assigned=no
fi
if wait "$child"; then
    exact_status=0
else
    exact_status=$?
fi
printf 'next status=%s assigned=%s\n' "$next_status" "$assigned"
printf 'exact cached status=%s\n' "$exact_status"
```
```output
next status=127 assigned=no
exact cached status=7
```

`jobs -pr` reports running job PIDs. This small observation loop waits until the one finite child is no longer reported running; it is a deliberate demonstration, not a scalable scheduler. It avoids a fixed sleep that would merely hope the child had finished. Under this Bash 5.2 sequence the completed job is no longer eligible for `wait -n`, but an exact wait still retrieves its cached status.

`-p completed` unsets the variable before waiting, so an old value cannot identify a new completion. The returned 127 and absent identifier describe the next-job interface's failure here, not a child that exited 127. A child can itself exit 127, so use the identifier assignment to distinguish the applicable branch. This example also shows why `jobs` output is an observation of mutable shell bookkeeping, not a persistent application queue.

### 5. Normalize either fast-child path without losing its result

```bash
(exit 6) &
child=$!
if wait -n -p completed "$child" 2> next-diagnostic.txt; then
    status=0
else
    status=$?
fi
if [[ ! -v completed ]]; then
    if (( status != 127 )); then
        printf 'unexpected wait interruption\n' >&2
        exit 1
    fi
    if wait "$child"; then
        status=0
    else
        status=$?
    fi
    completed=$child
fi
if [[ $completed == "$child" ]]; then
    printf 'identified owned child\n'
fi
printf 'child status=%s\n' "$status"
```
```output
identified owned child
child status=6
```

Depending on scheduling, the next-job wait may collect this child, or the child may already need the exact cached-status path. The example accepts either, gives both the same observable meaning, and does not claim which internal route occurred. Its preconditions are one known finite child, no other consumer of that child's status, and no caught signal during this collection. An unexpected interruption is an explicit error branch, not silently mislabeled completion.

For several jobs, only remove the application entry corresponding to an assigned/otherwise positively collected child. Do not decrement a counter just because a wait returned. Do not use an empty `-p` variable as an array subscript. A reusable event-driven scheduler needs to handle cached completed jobs, unknown IDs, interruption, and its own bookkeeping consistently; spelling `wait -n` alone supplies none of that design.

### 6. Establish a completion order with messages, not timers

```bash
/usr/bin/mkfifo go-one go-two ready-one ready-two
exec {go_one}<> go-one
exec {go_two}<> go-two
exec {ready_one}<> ready-one
exec {ready_two}<> ready-two
worker() {
    printf 'ready\n' >&"$3"
    IFS= read -r request <&"$2"
    printf '%s\n' "$1" > "done-$1.txt"
    exec {go_one}>&- {go_two}>&- {ready_one}>&- {ready_two}>&-
}
worker one "$go_one" "$ready_one" &
first=$!
worker two "$go_two" "$ready_two" &
second=$!
IFS= read -r ready <&"$ready_one"
IFS= read -r ready <&"$ready_two"
printf 'both workers reached their protocol\n'
printf 'go\n' >&"$go_two"
wait "$second"
printf 'collected='; /bin/cat done-two.txt
printf 'go\n' >&"$go_one"
wait "$first"
printf 'collected='; /bin/cat done-one.txt
exec {go_one}>&- {go_two}>&- {ready_one}>&- {ready_two}>&-
```
```output
both workers reached their protocol
collected=two
collected=one
```

Each child announces readiness on its own channel and cannot finish its intended path until a go message arrives on its separate channel. The parent receives both readiness messages, releases worker two, collects it, then releases worker one. The first child therefore remains live while the second is collected. Distinct channels avoid confusing one child's message with another's or letting a worker consume its own readiness token.

As in lesson 011, Linux read/write FIFO opens are a declared platform choice. The children inherit descriptors for both workers; this finite one-message protocol does not infer completion from EOF, and each closes its copies before returning. A larger implementation should give each worker only the descriptors it needs, especially if EOF or SIGPIPE has protocol meaning. The example establishes overlapping live children, not simultaneous CPU execution or a speedup measurement.

### 7. A trapped signal can interrupt wait before the child exits

```bash
/usr/bin/mkfifo acknowledge
exec {ack_fd}<> acknowledge
owner=$BASHPID
seen=no
trap 'seen=yes' USR1
(
    while :; do
        kill -USR1 "$owner"
        if IFS= read -r -t 0.02 message <&"$ack_fd"; then
            break
        fi
    done
    exec {ack_fd}>&-
    exit 0
) &
child=$!
if wait "$child"; then
    interrupted=0
else
    interrupted=$?
fi
printf 'ack\n' >&"$ack_fd"
while :; do
    seen=no
    if wait "$child"; then
        final=0
        break
    else
        final=$?
        if [[ $seen == yes ]]; then
            continue
        fi
        break
    fi
done
exec {ack_fd}>&-
trap - USR1
if (( interrupted > 128 )); then
    printf 'first wait interrupted\n'
fi
printf 'final child status=%s\n' "$final"
```
```output
first wait interrupted
final child status=0
```

This is a controlled signal experiment: the controller stays alive until its child is collected, and no unrelated process sends signals or consumes the channel. The child repeatedly notifies that live controller, then waits up to 0.02 seconds for acknowledgment. A timed-out read retries; the timeout is a retry interval, not an assumption that the parent reached wait within that duration. If an early signal arrives before wait, no acknowledgment exists yet and another notification follows. The child cannot take its normal exit until the parent acknowledges after the first interrupted wait.

GNU Bash returns a status above 128 from a wait interrupted by a trapped signal, then executes the trap. The first result is therefore not this child's final zero. After acknowledgment, a notification already in flight can interrupt collection again. The loop records trap activity separately and repeats as needed; it does not retry solely because a numeric status exceeds 128. This child is specified to exit zero, and the example is not a general reusable status classifier under arbitrary overlapping signals and exits.

The experiment uses a parent PID only while this owned protocol keeps that parent alive; it is not a saved-PID cleanup strategy. An externally killed controller is outside the fixture's precondition. The repeated-notification design is also not a production shutdown service. Production cancellation should use an appropriate lifetime-safe supervisor or a carefully specified cooperative channel and handle loss of either participant.

### 8. An asynchronous wrapper can preserve a pipeline's detailed evidence

```bash
(
    set -o pipefail
    (exit 4) | (exit 0)
    observed=("$?" "${PIPESTATUS[@]}")
    printf 'aggregate=%s stages=%s,%s\n' "${observed[@]}" > pipeline.txt
    exit "${observed[0]}"
) &
wrapper=$!
if wait "$wrapper"; then
    status=0
else
    status=$?
fi
printf 'wrapper status=%s\n' "$status"
/bin/cat pipeline.txt
```
```output
wrapper status=4
aggregate=4 stages=4,0
```

The parent owns the wrapper and gets one status from it. Inside, the wrapper snapshots its own pipeline vector before another command overwrites it, writes diagnostic evidence, and exits with the selected aggregate. The parent's PIPESTATUS is not the child's vector. The wrapper waits for its foreground pipeline before writing the record, so its own completion also establishes that those foreground stages finished under this program's scope. It says nothing about arbitrary additional background descendants a different stage might create.

The saved file is a controlled diagnostic record, not a successful application result: the pipeline failed. A real wrapper must account for failure to write its evidence too. Here the owned file is writable and small; the example isolates where pipeline information exists and how to communicate it across the process boundary.

### 9. A bounded queue with two explicit failure policies

This worked program schedules a finite list of four authored tasks. Each writes its square to an owned file; task two then deliberately fails with status seven, demonstrating that output can exist without success. The parent admits at most two uncollected tasks. It collects in launch order using exact waits, so it does not depend on `wait -n` eligibility. The `drain` policy admits all input; the `stop` policy stops admitting after an observed failure and drains tasks already admitted. No PID is signaled.

```bash
run_pool() {
    local policy=$1 limit=2 next=0 task child status
    local stop=no admitted=0 succeeded=0 failed=0
    local -a tasks=(1 2 3 4) pids=() labels=()
    while (( next < ${#tasks[@]} || ${#pids[@]} > 0 )); do
        while [[ $stop == no ]] && \
              (( next < ${#tasks[@]} && ${#pids[@]} < limit )); do
            task=${tasks[next]}
            (
                printf '%s\n' "$((task * task))" > "result-$policy-$task.txt"
                if (( task == 2 )); then
                    exit 7
                fi
                exit 0
            ) &
            child=$!
            pids+=("$child")
            labels+=("$task")
            next=$((next + 1))
            admitted=$((admitted + 1))
            printf '%s launch=%s tracked=%s\n' "$policy" "$task" "${#pids[@]}"
        done
        if (( ${#pids[@]} == 0 )); then
            break
        fi
        task=${labels[0]}
        if wait "${pids[0]}"; then
            status=0
        else
            status=$?
        fi
        pids=("${pids[@]:1}")
        labels=("${labels[@]:1}")
        if (( status == 0 )); then
            succeeded=$((succeeded + 1))
            printf '%s result=%s value=%s\n' "$policy" "$task" "$(< "result-$policy-$task.txt")"
        else
            failed=$((failed + 1))
            if [[ $policy == stop ]]; then
                stop=yes
            fi
        fi
        printf '%s collect=%s status=%s tracked=%s\n' \
            "$policy" "$task" "$status" "${#pids[@]}"
    done
    printf '%s admitted=%s succeeded=%s failed=%s\n' \
        "$policy" "$admitted" "$succeeded" "$failed"
    (( failed == 0 ))
}
for policy in drain stop; do
    if run_pool "$policy"; then
        status=0
    else
        status=$?
    fi
    printf '%s pool status=%s\n' "$policy" "$status"
done
```
```output
drain launch=1 tracked=1
drain launch=2 tracked=2
drain result=1 value=1
drain collect=1 status=0 tracked=1
drain launch=3 tracked=2
drain collect=2 status=7 tracked=1
drain launch=4 tracked=2
drain result=3 value=9
drain collect=3 status=0 tracked=1
drain result=4 value=16
drain collect=4 status=0 tracked=0
drain admitted=4 succeeded=3 failed=1
drain pool status=1
stop launch=1 tracked=1
stop launch=2 tracked=2
stop result=1 value=1
stop collect=1 status=0 tracked=1
stop launch=3 tracked=2
stop collect=2 status=7 tracked=1
stop result=3 value=9
stop collect=3 status=0 tracked=0
stop admitted=3 succeeded=2 failed=1
stop pool status=1
```

`pids` and `labels` are dense indexed arrays in the same order. Their element counts agree; element zero identifies the oldest uncollected task. The quoted slice `"${pids[@]:1}"` expands elements starting at offset one, preserving each boundary; assigning it to a new dense array removes the first queue entry. This is an array slice, not the scalar-character slicing taught in lesson 009. The fixed task IDs are bounded arithmetic values and safe owned filename components; this program does not accept unvalidated command text or an arbitrary queue from another party.

Derive the bound. Initially the queue length Q is zero. Admission is allowed only when Q is less than L=2; adding one yields Q≤L. Collection removes one previously tracked entry after its exact wait. No other path changes Q. Induction over these transitions gives `0≤Q≤2`. Every admitted task is eventually collected under the finite-task, successful-launch, successful-I/O, no-controller-interruption preconditions here. Because some queued tasks may already have exited, the bound is conservative: actually running workers are no more than Q. It does not prove that two workers always execute simultaneously.

The pool's final arithmetic command returns zero only when `failed==0`; otherwise it returns one. This is an aggregate policy, not propagation of task two's seven. Successful task output is printed only after collecting zero; the failed task's file is not accepted or displayed as a successful result. The caller catches the pool failure, so the full demonstration still exits zero. File-write, launch, and read failures are outside this small fixture's stated success assumptions and would need their own handling in a production scheduler.

Launch-order collection is simple but can waste capacity. If task one is slow and task two has already exited, the parent still waits for one rather than reclaiming two's slot immediately. Completion-driven scheduling can improve utilization, but then needs accurate completion-to-task correlation, cached-status handling, interruption policy, and output ownership. This conservative queue chooses a clear bound and reproducible accounting, not an optimal throughput claim.

The stop run admits task three after collecting task one, before observing task two's failure. It then admits no task four. That is exactly “stop on observed failure,” even if task two physically failed earlier. Both policies drain registered work; neither force-stops arbitrary executables, undoes writes, handles controller SIGKILL, or promises a hard deadline. The current program intentionally has no trap that kills old PIDs.

## What would a production scheduler add?

A complete interface must validate the queue and limit, handle partial launch failure, define input/output ownership, and distinguish a trapped interruption from a final wait result. A worker that can create descendants needs a declared supervision boundary. A worker that can hang makes unbounded draining an intentional tradeoff, not a timeout. Signal escalation needs correct group establishment or stable kernel handles, and stronger containment requires another enforcement layer. Output-volume limits, memory limits, CPU/time limits, authority checks, and result validation are independent requirements.

Do not attempt to fix the queue by placing `trap 'kill 0' EXIT` around it. That changes the signal target to a process group the script may not own. Do not signal every old entry in an array after `kill -0`: Bash can cache already-reaped statuses and the numeric PID can be reused. The [mini-shell](../../projects/01_mini_shell/README.md) and [terminal](../../projects/02_terminal/README.md) implement their own narrower process policies; their documentation should be read before treating either as a reusable supervisor.

## Exercises

1. Two children return 5 and 0. Compare `wait "$a" "$b"`, separate exact waits, and bare wait. Which records every failure?
2. A fresh shell receives another shell's child PID as `$1`. Why can its wait return 127 while that process is alive? How should a program report that distinction?
3. Give three different explanations for an observed status 143. What additional evidence can distinguish an interrupted wait from child completion?
4. Explain every state transition in example 4: why the running-job observation ends, why `-p` is unset, and how direct wait still returns seven.
5. In a `wait -n -p completed` loop, a programmer removes an entry whenever status is nonzero. Give both a legitimate failed-child case and a noncompletion case showing why that rule is wrong.
6. Why does example 5 suppress a next-job diagnostic but still classify absent completion explicitly? Which preconditions would need expansion for a reusable many-child helper?
7. In example 6, can worker one finish before worker two is collected? Derive the answer from the message dependencies rather than from which worker starts first.
8. Explain why the retry interval in example 7 does not establish its ordering. Why can one signal sent only once before wait produce a deadlock in a naive acknowledgment design?
9. Why is retrying every wait status above 128 unsafe? Give a child behavior that can make such a loop repeat forever even without new signals.
10. Derive the two pipeline stage statuses, aggregate, wrapper status, and location of PIPESTATUS in example 8. What arbitrary-descendant claim does the wrapper's completion not establish?
11. Prove `0≤Q≤L` for the pool, and list the ownership assumptions that connect Q to actually running children. Why is Q not itself a measurement of CPU parallelism?
12. Trace both pool policies until their first observed failure. Which task may already have been admitted, and why is that consistent with the stated stop policy?
13. Suppose task one blocks forever while task two has finished. What happens in the launch-order queue? Compare draining, completion-driven collection, and forceful cancellation as distinct design choices.
14. Why is task two's result file not evidence of successful completion? What does aggregate status one communicate, and what information must be retained separately?
15. A teammate proposes `jobs -p | xargs kill` as generic pool cleanup. Identify at least three missing identity, grouping, lifetime, status, or authority guarantees.
16. Design a synchronized test of a pool limit of three. Specify what workers wait for, what the parent observes, which counts are asserted, and which performance or containment claims that finite test cannot establish.

## Worked solutions

1. Multi-ID wait returns the last specified result, zero here, after waiting for both. Separate waits give five and zero and permit an explicit aggregate. Bare wait also returns zero on its ordinary no-ID completion. Individual results, retained with task identity, record every required failure; a zero aggregate from the other forms does not imply all children succeeded.
2. Parentage and shell bookkeeping belong to the original launcher; passing a number does not transfer them. Status 127 means this wait interface could not provide the requested child result, not that the target is absent. Report an ownership/collection error separately from a child's completed status, and have the actual owner collect or expose a defined result channel.
3. The child could terminate from TERM on this platform, explicitly exit 143, or still be alive while a trapped TERM interrupts the parent's wait. A `-p` identifier when using that interface, a deliberately recorded trap event, and the program's allowed child outcomes help classify the case. The integer alone cannot supply the lost cause distinction.
4. The one authored child exits seven and Bash stops reporting it as running. This sequence leaves no eligible next job for that `-n` request, so it returns 127 without assigning completed; the prior stale value was unset. Bash still retains the exact child's cached exit information, which direct wait retrieves as seven. The kernel PID need not remain allocated merely because that cache exists.
5. A child that finishes with status seven is a real completion and should release its slot, with its failure recorded. A wait interrupted by a caught signal can return nonzero without any child completing; removing an arbitrary entry loses ownership and may violate the concurrency bound. Likewise an invalid-ID/eligibility error is not proof that a particular queue entry finished. Require a positively identified result path.
6. It anticipates the documented/observed fast-child eligibility distinction and redirects that diagnostic into an owned file, then only accepts the specific absent-ID/127 path for exact fallback. It does not convert every failure into success. Multiple children, other wait consumers, cancellation, launch failure, unrelated jobs, and unexpected signals require a more complete bookkeeping and recovery contract.
7. No, under the example's successful-I/O and normal-execution preconditions. Worker one requires a go message, and the parent sends it only after collecting worker two. Both readiness messages are observed first. Start order alone would not establish this; the channels create the causal edges.
8. If a signal arrives early, the child times out awaiting acknowledgment and sends another; the parent acknowledges only after its wait returns. The timeout paces retries rather than proving parent readiness. With a single early signal, a parent might handle it, enter wait afterward, and block while the child waits for acknowledgment that is sent only after wait returns. Repetition until acknowledgment removes that particular lost-notification ordering assumption in the controlled experiment.
9. A child can deliberately exit 143, or be terminated by a signal and have that completed status cached. Repeated exact waits may keep returning that same nonzero value without any new interruption. Treating all values above 128 as “wait again” can therefore never finish. Classification needs additional state and a declared signal/child-outcome contract.
10. The stages return four and zero. Pipefail selects the rightmost nonzero status, four. The snapshot inside the wrapper contains aggregate four and vector four,zero, and the wrapper explicitly exits four. The parent receives that one wrapper result; its own PIPESTATUS is unrelated to the wrapper's stored vector. Arbitrary grandchildren/background work created by other programs are not proved finished by this finite foreground-pipeline example.
11. Base Q=0. Admission requires Q<L and increments once; collection of an existing tracked child decrements once; all other transitions preserve Q. Registration must not be skipped, entries must map to the intended children, and interrupted waits must not be mistaken for completion. Every still-running worker then has an entry, so live workers≤Q≤L. Already-finished uncollected children can remain in Q, and runnable processes need not receive simultaneous CPU time.
12. Both launch one and two, collect one successfully, and launch three. They next collect two's seven. Drain continues and admits four; stop sets its admission flag and drains three without admitting four. The policy begins when the scheduler observes failure, not when the child physically exits. Effects by already admitted tasks can still occur after the failure is observed.
13. The parent blocks on one, retaining both entries and not admitting more input. This preserves the upper bound but underuses capacity. Completion-driven collection could reclaim two while one remains pending; draining still waits for one eventually. Forceful cancellation is another action requiring a safe process-lifetime/targeting mechanism and a policy for partial effects. An iteration limit or concurrency bound alone does not bound elapsed time.
14. The child writes the square before deliberately exiting seven; file existence or plausible contents does not establish successful execution. The parent therefore declines to publish that value as a success. Aggregate one means at least one task failed under this pool's policy. Keep each task's original status and identity separately if downstream diagnosis needs seven or the particular failing task rather than only the summary.
15. Jobs output is a mutable observation rather than durable lifetime identity; numeric PIDs may become stale; jobs/pipelines and arbitrary descendants have different membership; the target set may not represent only this pool; signaling success does not collect exit statuses; and default signal handling may not stop a target. Text piping into a signal command supplies none of those missing guarantees. Do not implement cleanup by broad enumeration.
16. Start authored workers that report readiness and block on separate owned release channels. Track each launch and assert no fourth worker is admitted while three uncollected entries occupy the limit. Release one, collect its exact result, then permit one replacement and check the bound after every transition. Exercise failure and stop-admitting policies too. Such a finite test checks the selected schedules and accounting; it does not prove every interleaving, throughput improvement, hard deadlines, arbitrary descendant containment, or recovery after controller destruction.

## Checkpoint

Build a table mapping each admitted task to its PID, result location, collection state, and final status. Trace a normal completion, an early completed job, a nonchild ID, a trapped interruption, and a deliberate nonzero child exit without merging them. Prove the occupancy bound, state when new admission stops, and explain how already admitted tasks finish. Choose a more capable supervisor when the required guarantees exceed this Bash program's finite, cooperative ownership model.

## Primary references

GNU's [job-control builtins](https://www.gnu.org/software/bash/manual/html_node/Job-Control-Builtins.html), [signals](https://www.gnu.org/software/bash/manual/html_node/Signals.html), [arrays](https://www.gnu.org/software/bash/manual/html_node/Arrays.html), and [asynchronous command lists](https://www.gnu.org/software/bash/manual/html_node/Lists.html) define the Bash interfaces. Installed Bash 5.2 `help wait`, `help jobs`, and `help trap` were inspected; the executable examples establish the shown local results. Linux's [wait interface](https://man7.org/linux/man-pages/man2/waitpid.2.html) and [signal model](https://man7.org/linux/man-pages/man7/signal.7.html) distinguish kernel lifetime and termination information from Bash's status representation.
