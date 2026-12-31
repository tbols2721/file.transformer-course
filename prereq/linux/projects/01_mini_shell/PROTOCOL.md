# Mini-shell verification contract, version 2

This contract documents the authored checks before the saved verification run. Development checks ran while the code was built; this is not a claim of a preregistered experiment. All fixtures are owned temporary files and ordinary child processes. No root access, network, package installation, user startup file, or host configuration edit is required.

## Interface and invariants

The [README](README.md) defines the complete admitted language and status rules. The implementation must finish lexing and parsing before execution, preserve literal argument boundaries, reject forbidden builtin pipelines before state changes, and pass explicit argv lists to subprocess with shell interpretation disabled. It must launch all pipeline stages before waiting, promptly close parent pipe copies, and reap all direct children on normal completion and handled launch failure. The no-argument stdin mode reserves script input; command children receive `/dev/null` in that mode.

Caller-directory preservation is a process-boundary guarantee for the CLI, not for embedding the Shell object and invoking its cd builtin in the same process. Tests perform changing-directory cases in a child shell and compare the test runner's directory before and after.

## Defect model and twenty gates

The verifier names all twenty test methods explicitly and rejects missing or unexpected tests. Each test independently checks return codes, data, diagnostics, or owned child handles rather than trusting a success message from the implementation.

1. Lexing: quoted/unquoted concatenation, empty words, escapes, literal pipes, and adjacent operators.
2. Parse rejection: empty stages, lists, redirections, unsupported operators, unclosed quotes, dangling escapes, empty command names, line endings, NUL, and builtins in pipelines. A launch spy requires zero Popen calls for rejected input.
3. Real argv: spaces, empty strings, apostrophes, double quotes, protected metacharacters, leading hyphens, and Unicode round-trip through a separate Python process's JSON output.
4. Literal data: dollar, glob, tilde, and hash stay literal even when a matching file exists.
5. Negative control: an intentionally defective whitespace-only splitter fails the fixed expected argv for a quoted two-word argument and an empty argument.
6. Streaming: three real stages pass a byte count equal to a freshly queried local pipe capacity plus one MiB, exceeding that capacity, then read EOF and report the exact byte count.
7. Early consumer: a reader takes one byte and exits; the writer must observe its broken pipe and finish. A retained parent reader would keep the writer blocked.
8. Pipeline ownership and status: wait for an upstream delayed marker even when the last stage exits first; use the last stage's nonzero code; return zero for a failing upstream stage followed by a successful final stage.
9. Single-process status: preserve exit seven and map SIGTERM to 143.
10. Launch errors: missing executable returns 127; a created nonexecutable file returns 126, with no stdout.
11. Working directory: builtin cd persists across subsequent commands; a child program's chdir does not change the shell's directory; the invoking test runner stays in its original directory.
12. Failed cd and HOME: failed chdir preserves the shell's directory; missing HOME fails; admitted HOME is used by no-argument cd.
13. Exit: explicit value, previous status, blank-line preservation, no commands after exit, malformed/huge decimal inputs, and long leading-zero input.
14. Input channel separation: stdin script commands see EOF from `/dev/null`, leaving the following command intact; `-c` can consume explicitly supplied stdin data.
15. Normal reaping: real Popen handles have terminal return codes, parent pipe objects are closed, and a subsequent waitpid on each owned child raises ChildProcessError because no waitable child remains.
16. Partial launch failure: after starting a sleeping stage, a missing next stage returns 127, stops the started child, closes its pipe object, and passes the same reaping check.
17. Escalation: synchronize with an owned child after it installs a SIGTERM-ignoring handler, then fail the next launch. The child must end with Popen returncode −9 and be reaped after the shared grace deadline.

18. Spawn-boundary interruption: after a real process is created inside Popen but before Popen returns, send actual SIGINT to the parent. Require status 130, registration of that exact owned child, no subsequent stage launch, closed parent pipe handles, and complete reaping. Restore the previous parent handler.
19. Main-thread contract: invoke run_line from another Python thread and require status two plus a diagnostic, with zero Popen calls.
20. Inherited ignored SIGINT: preserve an ignored parent disposition and verify that the child still observes SIGINT as ignored.

The last three gates were added during independent review on 2026-10-04 after reproducing a child-registration race. Version 1's seventeen checks did not cover that window. Version 2 keeps the language and status contract and strengthens launch ownership verification.

The gate names correspond to test methods, not independent statistical observations. No test is skipped. CLI cases have an eight-second observation timeout, while the synchronized escalation setup has a separate three-second readiness deadline. The test harness creates a separate session for each CLI fixture and kills that owned process group if its timeout expires, preventing its fixed children from retaining captured output pipes. This harness cleanup is not job control implemented by the mini-shell. These limits detect hangs for these fixtures; they are not product execution deadlines or real-time operating-system guarantees.

## Record and replay

[verify.py](verify.py) runs the complete test class, records the exact method inventory and counts, and hashes the shell, tests, verifier, and this protocol with SHA-256. Runtime fields record Python version, kernel family, and machine architecture. It fails if any test fails, errors, skips, or the expected inventory changes. The successful JSON intentionally excludes unstable wall time and temporary paths. No result file is written without `--output`; `--check` reruns and compares the saved record to current evidence.

The recorded checks cover direct foreground children on the current Linux runtime. They do not prove full Bash grammar, shell expansion semantics, all scheduling interleavings, resource-exhaustion behavior, PTY behavior, terminal signal delivery, job control, grandchildren cleanup, or learner mastery. Popen may choose an optimized spawn path; no particular fork/vfork/posix_spawn system-call sequence was traced.
