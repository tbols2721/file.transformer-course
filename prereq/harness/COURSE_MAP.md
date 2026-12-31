# Build a coding-agent harness from first principles

This is a required new track, currently **in progress**. The first [state-machine lesson](lessons/001_state_machines_tools_and_evidence.md) and [deterministic protocol lab](projects/01_state_machine/README.md) are implemented; lesson 002 adds a scoped local recovery component, and lesson 003 adds real foreground command execution, and [lesson 004](lessons/004_real_models_tool_calls_and_transport.md) adds an independently reviewed bounded real-model adapter/tool smoke study with saved current40-test evidence and two fixed live exchanges. Production adapter/streaming robustness, held-out coding-task evaluation and broader reliability remain under construction. The user's request calls for depth comparable to the Linux course while retaining mathematics, Python, neural networks, and LLM training. A harness is the program around a model that manages interaction, context, tools, execution, and evidence. It is not the model's weights, a shell, or an operating-system security boundary by itself.

## Learning sequence and implementation gates

| Stage | Teach and build | Evidence required |
| --- | --- | --- |
| 1. Python runtime and state | Values, object ownership, exceptions, iterators, async execution, typed records, serialization, deterministic state machines | Trace each state transition; reject malformed records; preserve failures without inventing model output |
| 2. What an LLM supplies | Tokenization, embeddings, causal attention, logits, distributions, sampling, context limits, training versus inference | Derive and implement a tiny causal model and sampling loop after the math/neural prerequisites |
| 3. Deterministic harness core | User/model/tool messages, tool-call IDs, dispatcher, terminal states, budgets, scripted mock model | Exact event traces; unknown tools, duplicate IDs, malformed arguments, cancellation, and exhausted budgets tested |
| 4. Real model adapter | Provider protocol, streaming, tool schemas, transport errors, timeouts, usage accounting, model/version identity | Real request and tool round trip; distinguish connection, protocol, model, tool, and task failures |
| 5. Tools and execution | Read/edit files, structured patches, argv-based commands, working roots, process groups, stdout/stderr limits, stdin, terminals | Tests for literal input, path boundaries, descendants, timeouts, output truncation, and cleanup; no claim that argv alone provides isolation |
| 6. Policy and isolation | User intent, trust boundaries, instruction versus evidence, privilege, capabilities, sandbox enforcement, approval semantics | Independent enforcement tests; denied operations fail closed; stale approval cannot authorize a changed action |
| 7. Context and memory | Token budgets, retrieval, chunking, provenance, summaries, state versus transcript, conflicting evidence | Retrieval controls, lost-context tests, provenance checks, and measured task effects |
| 8. Editing and software work | Workspace inventory, repository state, diff generation, targeted tests, environment contracts | End-to-end repair task with preserved unrelated changes and reproducible validation |
| 9. Persistence and recovery | Durable event log, checkpoints, replay, idempotency, retries, partially executed tools, resumed jobs | Crash injection at each side-effect boundary; distinguish resume from accidental duplicate execution |
| 10. Interaction and observability | CLI and terminal UI, streamed updates, interruption, progress, traces, cost/time/resource budgets | Usable interactive session; deterministic replay and bounded cancellation latency |
| 11. Multi-agent execution | Task ownership, concurrent edits, shared state, message protocols, delegation, review, merge/conflict resolution | Controlled tasks demonstrate benefit and costs; prevent falsely treating agreement as independent verification |
| 12. Evaluation and optimization | Task distributions, baselines, hidden tests, leakage, success criteria, uncertainty, repeated trials, ablations | Held-out evaluations with raw records, failure categories, and confidence estimates; no training-on-test selection |
| 13. Security evaluation | Prompt injection through tool output, hostile repositories, command injection, path escape, resource exhaustion, secret handling | Authored controlled attacks, policy decisions, actual enforcement, repaired regressions, and documented residual risks |
| 14. Production operation | Versioning, dependency pinning, authentication boundaries, telemetry, retention, deployment, incident recovery | Reproducible build, configured service, recovery drill, and observable workload behavior |
| 15. Research capstone | State a falsifiable question about context, planning, tools, or collaboration; implement a baseline and controlled alternatives | Predeclared protocol, real tasks, independent review, raw results, uncertainty, negative results, and supported conclusions |

The initial mock-model harness teaches control flow without a credential dependency. It remains explicitly distinct from real LLM integration. [Lesson 002](lessons/002_persistence_retries_and_idempotency.md) now supplies a scoped part of stage 9: local durable intent and keyed toy-tool receipts, with seven named process-crash boundaries and two wrong controls. It does not yet persist a whole model conversation or make arbitrary commands idempotent. Current provider/API behavior must be checked against official documentation when that adapter is built, and credentials remain outside source, prompts, fixtures, and reports.

## Connections to the other courses

The [math/Python course](../COURSE_MAP.md) teaches the distributions, optimization, linear algebra, calculus, experiments, and programs needed to understand the model. The [neural-network program](../research/neural_networks/README.md) builds forward/backward computation and training before advanced architectures. The [Linux course](../linux/COURSE_MAP.md) supplies process, terminal, filesystem, networking, isolation, and operating-system mechanisms behind tool execution.

The shell-building project makes command interpretation explicit. The terminal project makes interactive I/O explicit. The harness then manages these tools around a model, preserving the distinction between a model suggesting an action, a policy accepting it, the runtime executing it, and evidence showing the intended result.

## Teaching and completion

Every stage needs a self-contained tutorial, precise vocabulary, worked code, exercises/solutions, a runnable project, failure controls, and independent review. The first simulator is not a real-model coding-agent harness. Preserve every stage until its artifact and runtime evidence exist. An API request that succeeds, a mock trace that matches, or a model's claim of success cannot alone establish a working agent or completed task.

[Lesson 003](lessons/003_commands_streams_and_process_lifetimes.md) now supplies part of stage 5 through a [tested command runner](projects/03_command_runner/README.md). File/edit tools, tool-dispatch integration, independently enforced isolation, and durable jobs remain separate requirements. A checked initial working directory is not filesystem confinement.
