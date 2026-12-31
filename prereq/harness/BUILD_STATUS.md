# Harness course status

Updated 2026-10-04. **In progress.** The user requested a coding-agent harness track with the implementation depth of the Linux course, alongside the original mathematics, Python, neural-network, and LLM curriculum.

## Implemented first block

One [lesson](lessons/001_state_machines_tools_and_evidence.md) explains the state machine, protocol, invariants, budgets, call/result correlation, trust boundaries, cancellation, and task-evidence distinction, with ten exercises and worked solutions. The [runnable protocol lab](projects/01_state_machine/README.md) includes a deterministic scripted model, pure arithmetic tool, ten tests, an actual source-hashed record, and replay verification. Independent code review covered the protocol and boundary cases. The execution report (not included in public edition) states the precise scope.

## Local recovery component

[Lesson 002](lessons/002_persistence_retries_and_idempotency.md) adds twelve complete exercises and derives the invariant behind owner-enforced keyed effects. The [recovery lab](projects/02_recovery/README.md) uses actual SQLite journal and tool stores, seven named abrupt-process boundaries, persisted identity/budget checks, competing workers, and two defective controls. Seventeen tests and exact external-directory replay passed on Python 3.12.3 / SQLite 3.45.1; the report (not included in public edition) and source-hashed record (not included in this public edition) state the scope. Independent technical, teaching, and execution review checked all twelve solutions and added real-process conflicting-retry probes. This is a toy-counter recovery mechanism, not complete conversation persistence or general shell-command recovery.

## Real command component

[Lesson 003](lessons/003_commands_streams_and_process_lifetimes.md) adds fourteen solved exercises and a [Linux command runner](projects/03_command_runner/README.md) with binary input/output, explicit argv/environment, bounded capture, deadline/cancellation states, process-group signals, and direct-child reaping. Twenty-eight tests pass. Actual descendant fixtures distinguish leader exit from pipe EOF and observe cleanup in their owned process groups. Independent review found and corrected custom signal-handler exception classification and fixture PID publication; the report (not included in public edition) records these findings and exact limits. This is a foreground execution component with ordinary user authority, not a sandbox, durable command service, or real-model harness.

## Required continuation

The full [map](COURSE_MAP.md) remains required. A real model adapter, streaming protocol, token/cost accounting, filesystem/edit tools and command-dispatch integration, permissions and OS isolation, full-conversation persistence and recovery, context/memory, interactive UI, multi-agent work, held-out task evaluation, and operational deployment are not delivered. The simulator, keyed-counter recovery, and command components establish their stated mechanisms; they must not stand in for actual model integration or a working coding agent.

Continue the mathematical and neural-network foundations as the LLM material develops. The shell and terminal projects supply process/I/O knowledge for future tool execution but do not provide an execution sandbox or model policy by themselves.
