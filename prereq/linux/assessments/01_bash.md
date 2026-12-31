# Assessment 01 — Bash boundaries and reliable small programs

Complete lessons [001](../lessons/01_bash/001_shell_commands_and_argument_vectors.md), [002](../lessons/01_bash/002_quoting_expansion_and_data_boundaries.md), [003](../lessons/01_bash/003_status_tests_and_control_flow.md), [004](../lessons/01_bash/004_pipelines_redirections_and_process_state.md), [005](../lessons/01_bash/005_functions_arrays_and_interfaces.md), and [006](../lessons/01_bash/006_robust_scripts_and_failure_design.md), then the [record-audit lab](../labs/01_bash/README.md).

Work in disposable owned directories with Bash 5.2. No question requires administrator privileges, a network, or access to other people's files. Make written predictions before executing anything. Every snippet below is assessment source text rather than an independently runnable lesson fixture; quoted variable names and status observations are part of the problem. Treat the runtime as clean unless a question changes an option.

There are 100 points. Questions 5 and 8 are worth ten points each; all others are worth eight. Award points for the explanation as well as the result. An experienced engineer may use this as a diagnostic, but a passing automated check is not a substitute for reasoning about data, state, and failure.

## 1. Source words and argument vectors — 8 points

An outer Bash executes this command:

```text
/bin/bash --noprofile --norc -c 'printf "count=%s\n" "$#"; printf "arg=<%s>\n" "$@"' worker 'red blue' '' '*.log'
```

Give the child's `$0`, `$#`, and three argument values. Predict stdout exactly. Explain which quotes are shell syntax and whether any filename expansion occurs on the literal asterisk. Allocate four points to the values/output and four to the boundary explanation.

## 2. Expansion is not general reparsing — 8 points

Let `payload='x; printf unexpected'` and `arguments=('a b' '' '*')`. Compare forwarding `"$payload"`, `$payload`, and `"${arguments[@]}"` to a command that only prints each argument. Assume the working directory contains `one.txt` and `two.txt`.

Give the resulting argument counts and contents. Explain whether the semicolon executes another command. Finally, identify what would change if the programmer passed the payload to `eval`. Split the points between predictions and the parsing/trust explanation.

## 3. State across functions and child processes — 8 points

Predict all three printed lines:

```text
export label=parent
mutate() { label=changed; }
outer() { local label=local; mutate; printf 'function=%s\n' "$label"; }
outer
/bin/bash --noprofile --norc -c 'label=child; printf "child=%s\n" "$label"'
printf 'parent=%s\n' "$label"
```

Explain why one mutation reaches a caller's local variable while the other cannot change the parent's variable. Distinguish dynamic scope from exported environment inheritance.

## 4. Status is evidence with a short lifetime — 8 points

A producer returns seven. A programmer writes:

```text
if ! producer; then
    status=$?
    printf 'producer status=%s\n' "$status"
fi
```

Predict the printed status. Replace this with a control structure that preserves the original seven while reporting it. Explain why printing a message before saving `$?` is also wrong. Your replacement must distinguish success and failure without using `set -e` as its failure policy.

## 5. Validate decimal data before arithmetic — 10 points

Write a Bash function `parse_small_decimal` with this contract: accept exactly one argument of one to six ASCII decimal digits; print its base-ten value and a newline; return zero for valid input; return 64 with a stderr diagnostic for invalid input; leave caller variables unchanged. Leading zeros and numerical zero are valid. Do not evaluate input as arithmetic before validating its grammar and length.

State the results for `08`, `000000`, `-1`, `1+2`, and seven-digit `1000000`. Explain why quoting the argument does not make recursive arithmetic evaluation safe, and why the bound makes overflow irrelevant for this contract. Six points cover implementation, four the reasoning.

## 6. Redirection order describes descriptor state — 8 points

For a command that writes `DATA` plus newline to stdout and `NOTE` plus newline to stderr, compare:

```text
command >combined.txt 2>&1
command 2>&1 >data.txt
```

List each destination and the contents of each file after a separate clean invocation. Explain why `2>&1` is not a rule that follows later changes to descriptor one. Also explain why `command <source.txt >source.txt` is unsafe for preserving that source file.

## 7. Capture pipeline results together — 8 points

A three-stage pipeline completes with statuses 7, 3, and 0. Give its default aggregate and its aggregate with `pipefail`. Explain why “the last failing process to finish” is not the selection rule.

Write one assignment that captures both the aggregate and every component status immediately after the pipeline. Explain why two separate assignments, first for `$?` and then for `PIPESTATUS`, do not preserve the same evidence. Address the difference between launch success and completed child success.

## 8. Text records, EOF, and binary boundaries — 10 points

Write a loop over `records.txt` that preserves leading/trailing spaces and backslashes, counts newline-terminated empty records, and also accepts a final nonempty record lacking a newline. The loop's count must remain available in the current shell. State why a pipeline into the loop may lose that count.

Does this line loop establish that the original input contained no NUL bytes? Explain the audit lab's bounded `read -d '' -n 4096` alternative and how it distinguishes a NUL delimiter from a full chunk. Identify a separate reason that `read` status one alone is insufficient evidence of successful source completion. Six points cover implementation and ordinary EOF; four cover binary/read-error limits.

## 9. A declaration can hide failure — 8 points

A function `produce` prints `partial` with no newline and returns eight. Compare:

```text
local result=$(produce)
```

with a separate declaration followed by assignment inside `if`. Explain which command supplies the status in each case. Write a function that captures the output and status but prints an accepted result only when the producer succeeds; otherwise it reports the original status on stderr and returns that nonzero status.

## 10. Cleanup owns resources and preserves status — 8 points

Design a small function or script fragment that owns one temporary directory created with `mktemp -d`, removes only that directory on exit, and preserves an existing failure status of seven while performing cleanup. State when the cleanup handler is registered and how its path argument is protected.

Explain why removing a generic matching pathname or an unverified caller-provided path would be a different and unacceptable ownership policy. State a limitation: an exit handler cannot guarantee cleanup after every possible termination or machine failure.

## 11. Publication after validation — 8 points

The record-audit parser accepts all received records, but the source-reader stage returns nine after producing those bytes. State whether the CLI should print a summary and what its handled status should be. Explain the role of command substitution and immediate status-vector capture in this decision.

Then consider `upstream_program | record_audit.sh -`. Identify which process's status the CLI cannot discover from EOF, and which component owns that verification. Distinguish syntactically valid data from successful upstream work.

## 12. Test a real interface, including a wrong control — 8 points

Design at least eight contract cases for the audit CLI. Include one valid leading-zero case, one hostile filename, one malformed adjacent-empty-field case, an unterminated final record, NUL near a chunk boundary, a record-count or total-byte bound, a late invalid record that must suppress all stdout, and a fixed arithmetic-injection payload that must remain data.

For each case specify the expected status, whether stdout is empty, and whether stderr is empty. Include one independently derived expected numeric summary. Explain how the deliberately unsafe control demonstrates that the marker detector works, and why it must run only in an owned temporary directory with a fixed supplied fixture. Finally, name two claims these tests do not establish.

## Review and next step

Compare your answers with [the separate worked solutions](01_bash_solutions.md) only after your first attempt. For each mismatch, identify whether the mistake concerned source parsing, data representation, state scope, status capture, resource ownership, or the declared contract. Re-run just the relevant controlled example, then explain the corrected model in your own words.

A useful checkpoint is at least 85/100 with no unresolved error involving input becoming code, losing producer failure, publishing invalid results, or cleaning up unowned files. This is a study criterion, not an automatic certification. Broader Bash, Linux systems, programming, operations, and security work remains beyond this first assessment.
