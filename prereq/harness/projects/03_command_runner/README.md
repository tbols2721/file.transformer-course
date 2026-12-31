# Execute a command and account for its lifetime

Read [lesson 003](../../lessons/003_commands_streams_and_process_lifetimes.md) and the [protocol](PROTOCOL.md). This is an actual Linux command runner with explicit argv, binary input/output, bounded capture, cancellation, deadlines, original-process-group cleanup, and direct-child reaping. It executes with your ordinary authority; it is not a sandbox or an authorization policy.

From the workspace root:

```console
python3 -B harness/projects/03_command_runner/runner.py -- /usr/bin/printf '%s\n' 'two words' '' '*.txt'
python3 -B harness/projects/03_command_runner/test_runner.py
python3 -B harness/projects/03_command_runner/verify.py --check
```

The demo returns one JSON object. Decoding its stdout_base64 yields exactly `two words`, an empty line, and literal `*.txt`, each newline-terminated. It creates no matching files and performs no glob expansion. Child nonzero status or a runner limit gives CLI exit one; input-contract errors give argparse exit two. The JSON retains the actual child status separately.

The library's `run(argv, workspace=..., ...)` returns a frozen Result with raw stdout/stderr bytes and explicit completion/limit metadata. See [runner.py](runner.py). Default environment values are deliberate and small; use an explicit mapping when a reviewed command requires other variables. A relative starting directory is checked against the selected workspace. An authorized program can still access absolute paths outside it. Do not connect arbitrary model proposals to this runner without the separately required policy and OS-isolation layer.

The [tests](test_runner.py) use new owned directories, local Python children, and byte fixtures. A [separate process fixture](process_fixture.py) becomes a subreaper only within that worker so it can verify and reap its own orphaned descendants. It changes no host service or global policy. See the observed report (not included in public edition), record (not included in this public edition), and [verifier](verify.py). Canonical evidence uses system Python 3.12.3 on Linux/aarch64; no new dependency or credential is required.

This component is separate from the earlier [keyed-counter recovery lab](../02_recovery/README.md). A generic command does not inherit that tool's idempotency. Durable jobs, arbitrary side-effect reconciliation, real model integration, threading/async integration, escaped descendants, cgroup enforcement, and held-out coding tasks remain to implement.
