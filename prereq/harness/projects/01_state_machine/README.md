# Protocol state-machine laboratory

Run from the workspace root:

```console
python3 harness/projects/01_state_machine/runtime.py
python3 harness/projects/01_state_machine/test_runtime.py
python3 harness/projects/01_state_machine/verify.py --check
```

The demo executes a scripted request for `add(a=17,b=25)`, records the exact tool result 42, and accepts a scripted final message. It uses system Python's standard library, with no network, credentials, subprocess, filesystem tool, or actual LLM. [The lesson](../../lessons/001_state_machines_tools_and_evidence.md) explains every stage and supplies exercises/solutions.

## Local protocol contract

Model messages have exactly one of two shapes: a `final` with text, or a `tool_call` with an ID, name, and argument object. Unknown keys, malformed IDs, oversized content, nested values, booleans masquerading as integers, and out-of-range integers are rejected. This is an authored teaching protocol, not a claim to implement any provider API format.

One model callback runs per step. It receives a deep copy of the prior event history. The result is validated and copied before dispatch. Call IDs must be unique within the run. Each accepted tool attempt, including an unknown-tool or wrong-argument failure, consumes the tool-call budget and produces exactly one correlated result. The only registered tool is pure integer addition with two integer arguments. Strings remain data and are never evaluated as expressions or commands.

Zero through 100 model steps and tool attempts may be configured. Cancellation is checked before and after each model call, preventing the following dispatch when observed. It is cooperative, not interruption of a hung callback. Cancellation-callback exceptions propagate; with zero model steps the runtime returns budget_exhausted without consulting cancellation. Validation receives already constructed Python objects; it is not a JSON-byte decoder. Model callbacks execute as ordinary trusted Python functions in the same process; transcript copying does not sandbox them or limit their memory, CPU, or external access.

A returned `finished` state means a syntactically valid final message was received. It does **not** mean the task was accomplished. A test intentionally returns the false final claim `17 + 25 = 99` after an exact tool result of 42. The runtime preserves both. A later evaluator must judge task correctness from appropriate evidence.

## Tests and limitations

The observed report (not included in public edition) and saved record (not included in this public edition) document executed scope and source hashes. The tests use an independently specified complete event trace and numerical answer, malformed-message cases, duplicate-call rejection before a second dispatch, separate protocol/tool/model failures, zero budgets, failed-attempt counting, transcript mutation, and both cancellation boundaries. They explicitly demonstrate the distinction between finishing and succeeding.

The current core is synchronous and in memory. It does not implement real model transport, streaming, concurrent tools, durable replay, crash recovery, idempotent external side effects, wall-clock timeouts, token/cost accounting, approvals, OS isolation, retrieval, persistence, or a task-success evaluator. [The full map](../../COURSE_MAP.md) retains these requirements. An arithmetic allowlist is deliberately small so the control protocol can be understood before execution authority is expanded.
