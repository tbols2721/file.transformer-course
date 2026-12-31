# Build an LLM coding-agent harness

Start with [lesson 001](lessons/001_state_machines_tools_and_evidence.md) and the [protocol laboratory](projects/01_state_machine/README.md). The [build status](BUILD_STATUS.md) separates delivery from plans. The [course map](COURSE_MAP.md) preserves the full progression into actual models, tools, contexts, permissions, isolation, recovery, evaluation, and operation.

The first implementation is a deterministic protocol simulator with one pure arithmetic tool. A scripted test double supplies model messages. It makes control flow inspectable without contacting a model service or requiring credentials. It does **not** establish real LLM behavior, coding-task success, prompt-injection resistance, or secure execution of operating-system tools. Those remain distinct implementation and evaluation gates.

Continue with [lesson 002](lessons/002_persistence_retries_and_idempotency.md) and the [local recovery lab](projects/02_recovery/README.md). It adds real SQLite persistence, stable operation identities, atomic toy-counter effects, and abrupt-process recovery tests. Twelve worked exercises connect the invariant proof to actual storage boundaries. A keyed counter is a scoped persistence component; integrating durable conversations, arbitrary tools, and real model calls remains further work.

This course connects the [mathematics/Python/AI sequence](../COURSE_MAP.md) to the [Linux engineering sequence](../linux/COURSE_MAP.md). Models produce proposed messages; a harness interprets them; the OS enforces actual process/filesystem boundaries. Building a shell and terminal helps expose the mechanisms that later tool execution must manage.

[Lesson 003](lessons/003_commands_streams_and_process_lifetimes.md) builds a [real Linux command component](projects/03_command_runner/README.md): explicit argv, binary pipes, bounded capture, deadlines, cancellation, and direct-child reaping. Its 28 tests include actual descendant lifetimes and failure injection. Fourteen solved exercises explain the mechanisms and their limits. Integration with a real model and independent OS isolation remain required.
