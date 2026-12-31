# 006 — Robust scripts and failure design

## Prerequisites

Complete lessons 001–005. You need precise argument boundaries, explicit command-status checks, descriptor lifetimes, per-child waiting, and functions with documented output and mutation effects. The examples are independent, deterministic programs for fresh empty directories under clean noninteractive Bash 5.2. Expected failures are deliberately caught. None requires root, a network connection, or a change to the everyday host's configuration.

## Learning goals

Specify what success means before writing a script. Distinguish an expected negative answer from an operational failure. Preserve the original status, prevent partial producer output from being accepted, and clean up only resources the script owns. Explain the limits of errexit, nounset, pipefail, and traps through concrete execution contexts. Build an abnormal-input and failure-path test plan instead of using a prologue as a correctness argument.

## Mental model

A script is a state machine: each command consumes a state, may emit bytes or change external resources, and supplies a completion status. A **failure policy** says which outcomes permit the next transition. A **postcondition** describes what must be true after success; an **invariant** describes what must stay true while work progresses. “The output file contains a complete validated result” is a postcondition. “The old result remains untouched until the replacement passes validation” is an invariant.

A failed command can already have written bytes, created a file, or changed another service. Checking its status does not reverse those effects. A **transaction** would provide stronger all-or-nothing behavior, but an arbitrary sequence of shell commands is not automatically a transaction. Staging output in an owned temporary location and choosing a commit step can preserve one useful invariant without promising universal rollback or crash durability.

The trust boundary begins at arguments, environment values, input files, and executable lookup. Quoting preserves strings; validation decides permitted values; filesystem permissions constrain available operations. The interpreter, invoked utilities, kernel, and relevant filesystem behavior are part of the trusted computing base. These unprivileged examples test local behavior, not isolation against malicious programs running with the same account.

## Speaking the language

| Form | Spoken reading | Scope |
| --- | --- | --- |
| `if command; then ...; else ...; fi` | “Branch on this command's status” | An explicit decision about this operation |
| `status=$?` | “Save the preceding status now” | A later command would replace that observation |
| `set -e` | “Enable errexit” | Exit on certain unhandled failing contexts, with documented exceptions |
| `set -u` | “Reject many unset-parameter expansions” | Does not reject empty or malformed values |
| `set -o pipefail` | “Aggregate pipeline failures” | Does not validate output or collect process-substitution status |
| `trap cleanup EXIT` | “Run cleanup when this shell exits” | Cleanup hook for catchable shell exit paths |
| `umask 077` | “Remove group and other permission bits from creation requests” | Affects subsequently created objects, not existing files |
| `mktemp -d TEMPLATE` | “Create a uniquely named temporary directory” | Obtain a new resource before claiming ownership |

An exit status is normally in 0–255: zero means success by shell convention, and nonzero meanings belong to each interface. This lesson chooses statuses such as 64 for an invalid request, 70 for a setup or cleanup problem, and 74 for a write failure. These are explicit conventions in our examples, not assumptions that every utility uses those meanings.

The permission mask is written in octal, base eight. Each of the owner, group, and other permission digits combines read=4, write=2, and execute/search=1. The mask removes requested bits: 077 leaves owner permissions available while removing group and other bits. It does not add permission or modify an existing file. The dedicated worker below changes only its own mask; a direct function call changing umask would affect later creations by its caller too. Filesystem permissions and directory search rules receive a full treatment in later lessons.

## Translation practice

Translate “use the producer's output only if it completes successfully” into an `if` around the actual producing command, then a separate validation and acceptance step. Translate “preserve a failed worker's status even if cleanup succeeds” into capturing `$?` at the beginning of the EXIT handler and exiting with that saved value after cleanup.

Repair “set -e means stop on every error” by naming an ignored context and predicting its trace below. Repair “the temporary pathname belongs to me because I invented it” by distinguishing a guessed name from successful exclusive creation.

## Worked examples

### 1. Capture the status before reporting it, and beware inversion

```bash
if (exit 7); then
    status=0
else
    status=$?
fi
printf 'saved failure=%s\n' "$status"
if ! (exit 7); then
    printf 'after inversion=%s\n' "$?"
fi
```
```output
saved failure=7
after inversion=0
```

The `else` starts with the failed command's status. In the second form, `!` has already inverted nonzero into success, so `$?` is zero. Use `if command; then ...; else status=$?; ...; fi` when the original value matters. A diagnostic printed before saving the status would also replace the value with the diagnostic command's status.

### 2. Errexit can stop an ordinary failing command

```bash
if /bin/bash --noprofile --norc -e -c '
    printf "before failure\n"
    /bin/bash --noprofile --norc -c "exit 5"
    printf "unreachable\n"
'; then
    status=0
else
    status=$?
fi
printf 'child status=%s\n' "$status"
```
```output
before failure
child status=5
```

The child has its own Bash interpreter and -e setting. Its failing simple command is not being tested inside that child, so it exits before unreachable. The parent intentionally checks that child's status. This demonstrates one context; it is not a proof of a universal stop-on-failure rule.

### 3. Testing a function can suppress errexit inside its body

```bash
set -e
misleading() {
    false
    printf 'continued after false\n'
}
if misleading; then
    printf 'function reported success\n'
fi
checked() {
    if false; then
        printf 'unreachable\n'
    else
        return 9
    fi
}
if checked; then
    printf 'unexpected success\n'
else
    printf 'explicit failure=%s\n' "$?"
fi
```
```output
continued after false
function reported success
explicit failure=9
```

The first function is invoked as the condition of `if`. Bash ignores errexit through that tested function's body; the successful final printf becomes its return status. An explicit branch and return in checked behaves as its author intended regardless of that exception. Functions used as conditions must implement their own failure paths.

Other exceptions include commands tested by while or until, status inversion with `!`, nonfinal commands of `&&` or `||` lists, and nonfinal pipeline components. Pipefail affects a pipeline's aggregate status, not those commands' effects. Command substitutions have additional inheritance rules: non-POSIX Bash normally clears errexit in their subshell unless `inherit_errexit` is set. An ERR trap follows related exception rules and is not a universal exception mechanism. Read the actual [set contract](https://www.gnu.org/software/bash/manual/html_node/The-Set-Builtin.html) and reason about the call context.

### 4. Unset, empty, and invalid are three different states

```bash
set -u
empty=''
printf 'unset fallback=<%s>\n' "${missing-default}"
printf 'empty with dash=<%s>\n' "${empty-default}"
printf 'empty with colon-dash=<%s>\n' "${empty:-default}"
count=banana
case $count in
    [123]) printf 'accepted count\n' ;;
    *) printf 'invalid count rejected\n' ;;
esac
```
```output
unset fallback=<default>
empty with dash=<>
empty with colon-dash=<default>
invalid count rejected
```

`${name-word}` substitutes the fallback only when unset; `${name:-word}` also uses it when empty. Nounset permits the declared defaulting forms. It cannot establish that a set string is a number, pathname, host, or permitted option. An expansion such as `${name:?message}` can terminate a noninteractive shell when its required value is unset or empty; decide whether that abrupt exit fits the interface instead of inserting it everywhere.

### 5. Arithmetic commands also produce statuses

```bash
count=0
if ((count++)); then
    printf 'old value was nonzero\n'
else
    printf 'old value was zero; new count=%s\n' "$count"
fi
count=$((count + 1))
printf 'after assignment=%s status=%s\n' "$count" "$?"
```
```output
old value was zero; new count=1
after assignment=2 status=0
```

`((expression))` succeeds when its arithmetic result is nonzero. Post-increment returns the old value, so incrementing zero has status one even though the variable changed as intended. Under errexit in an untested context, that can stop a script unexpectedly. Arithmetic expansion inside a valid assignment has different command-status semantics. Neither approach removes the need to validate arithmetic inputs or avoid overflow.

### 6. A cleanup trap preserves status and removes only owned resources

```bash
/bin/cat > worker.bash <<'BASH'
umask 077
if work=$(mktemp -d ./owned.XXXXXX); then
    :
else
    exit 70
fi
cleanup() {
    status=$?
    trap - EXIT
    if /bin/rm -- "$work/result.txt" && /bin/rmdir -- "$work"; then
        printf 'cleanup complete\n'
    else
        printf 'cleanup failed\n' >&2
        if (( status == 0 )); then status=70; fi
    fi
    exit "$status"
}
trap cleanup EXIT
if printf 'owned data\n' > "$work/result.txt"; then
    printf 'work prepared\n'
else
    exit 74
fi
exit 17
BASH
if /bin/bash --noprofile --norc worker.bash; then
    worker_status=0
else
    worker_status=$?
fi
printf 'worker status=%s\n' "$worker_status"
shopt -s nullglob
leftovers=(./owned.*)
printf 'owned directories left=%s\n' "${#leftovers[@]}"
```
```output
work prepared
cleanup complete
worker status=17
owned directories left=0
```

GNU `mktemp -d` actually creates the directory and returns its path; a guessed `/tmp/name.$$` does not provide this creation guarantee. The template is under the example's owned working directory, and the random path is not included in the deterministic output. The directory and one fixed child file are the entire cleanup scope. The script deletes that known file, then uses rmdir, which refuses a nonempty directory; it never recursively deletes an arbitrary input path. See the [GNU mktemp contract](https://www.gnu.org/software/coreutils/manual/html_node/mktemp-invocation.html).

At handler entry, `$?` is the exit status being preserved. Cleanup disables its own EXIT trap before exiting explicitly. An original nonzero failure is retained even when cleanup also fails; cleanup failure after otherwise successful work becomes status 70. A production handler also needs the exact resource-acquisition state: for example, a file-open failure before result.txt exists must not be mistaken for evidence that the file was created. This small handler deliberately reports any incomplete removal rather than concealing it.

There is a window between creation and installing the trap, and no shell trap can recover from SIGKILL, power loss, or every filesystem failure. Unpredictable names and permissions do not isolate resources from a malicious process with equivalent account authority. Document any external sweep or recovery policy separately; cleanup is best-effort recovery with observable failures, not a crash-proof guarantee.

### 7. A caught termination request can follow a declared exit path

```bash
/bin/cat > signal-worker.bash <<'BASH'
trap 'printf "exit cleanup\n"' EXIT
trap 'exit 143' TERM
kill -s TERM "$BASHPID"
printf 'unreachable\n'
BASH
if /bin/bash --noprofile --norc signal-worker.bash; then
    status=0
else
    status=$?
fi
printf 'termination status=%s\n' "$status"
```
```output
exit cleanup
termination status=143
```

This child sends a termination request to itself. BASHPID denotes the currently executing Bash process; it is not printed because PIDs vary. The TERM handler deliberately exits 143, following a commonly used 128+signal convention, and normal shell exit invokes its EXIT handler. This is a chosen exit status, not proof that the process actually died from an uncaught signal. A caught INT request could similarly be mapped to 130 by an explicitly installed handler.

Signals can arrive between steps. Bash can defer a trap while waiting for a foreground command; interrupting a wait builtin has different behavior. Killing the shell does not automatically terminate all of its descendants. If a script launches long-lived children, its design must retain their handles, decide who receives termination, and wait for their completion. Installing a trap in a sourced file changes the caller's traps, so this example uses a dedicated child script. GNU documents [trap handling](https://www.gnu.org/software/bash/manual/html_node/Bourne-Shell-Builtins.html) and [signal behavior](https://www.gnu.org/software/bash/manual/html_node/Signals.html).

### 8. A failed producer does not replace the accepted result

```bash
printf 'accepted old result\n' > final.txt
produce() {
    printf 'incomplete new result\n'
    return 5
}
if produce > staged.txt; then
    /bin/mv -- staged.txt final.txt
else
    producer_status=$?
    /bin/rm -- staged.txt
    printf 'producer rejected=%s\n' "$producer_status"
fi
/bin/cat final.txt
```
```output
producer rejected=5
accepted old result
```

In this example the empty working directory owns both names, so no existing third-party staged file is at risk. The deliberately failing producer's bytes are discarded, preserving the old result. General scripts should place staging files in exclusively created owned storage, validate their full content, check the commit operation's own status, and define replacement policy. A same-filesystem rename can provide an atomic name replacement under appropriate conditions; it does not establish durable storage after power loss, preserve all metadata, or turn a multi-file update into one transaction.

### 9. Launch success does not authorize consuming child output

```bash
( printf 'partial child result\n' > child.txt; exit 4 ) &
child_pid=$!
if wait "$child_pid"; then
    /bin/cat child.txt
else
    child_status=$?
    /bin/rm -- child.txt
    printf 'child output discarded; status=%s\n' "$child_status"
fi
if [[ -e child.txt ]]; then
    printf 'unexpected leftover\n'
else
    printf 'no accepted output\n'
fi
```
```output
child output discarded; status=4
no accepted output
```

This extends lesson 004's child-status accounting into an acceptance policy. The parent owns the child and the result path, waits, and only accepts output on success. A successful wait still does not validate the data's format or scientific meaning. For multiple children, collect each status explicitly; for a background pipeline, one PID does not by itself provide every component's independent result.

## Design and verification before production use

Start with a concrete interface: required inputs, accepted values, trusted commands, output format, and status meanings. Name each external effect and the point after which it cannot simply be undone. Choose a lifecycle for every temporary resource and child: acquire, retain the handle, use, validate, release, and record failure. Then challenge that lifecycle.

| Defect to challenge | A useful observation | What a pass does not prove |
| --- | --- | --- |
| Producer emits partial data and fails | Old accepted output survives; new data is rejected | All possible producer failures are handled |
| Argument contains whitespace, newline, `*`, or leading hyphen | Original argument boundary reaches the intended parser | The selected operation is authorized |
| Required value is unset, empty, malformed, or out of range | Defined status and diagnostics without accidental effects | Every environment variable is harmless |
| Cleanup fails | Original error remains attributable and cleanup failure is reported | Recovery from SIGKILL or machine failure |
| Child fails after creating output | Parent waits and rejects the partial file | Child cannot damage other accessible resources |
| A function is called in an if condition | Explicit error returns still work | Errexit catches every internal failure |

`bash -n script` checks syntax without running the commands. It cannot establish a file's contents, a tool's status contract, or runtime permissions. `set -x` traces expanded commands and can expose secrets; it is a targeted diagnostic whose output is itself sensitive. A temporary working directory keeps examples tidy but does not constrain arbitrary command authority. Tests, review, and a stated deployment boundary complement each other.

## Exercises

1. Give a success postcondition and a preservation invariant for a script replacing a report. Explain why “exit status zero” alone is not either specification.
2. Diagnose `if ! worker; then rc=$?; ...; fi` when the original worker returned six. Give a structure preserving six and explain where diagnostic output belongs.
3. Trace the misleading function in example 3. Why does enabling -e inside that same tested function not repair its control flow? Give an explicit failure path.
4. Distinguish an unset token, an empty token, and a malformed token under set -u. Explain the difference between `${token-fallback}` and `${token:-fallback}`.
5. Explain the status of `((count++))` when count is zero, and distinguish that status from the side effect. Give a predictable update suitable for a counter whose value is already validated.
6. Design the status policy for an EXIT handler when work succeeds but cleanup fails, and when both fail. Explain why the handler must capture its entering status before running other commands.
7. A script proposes `work=/tmp/report.$$` followed by recursive deletion on EXIT. Identify the missing ownership evidence and give a narrower resource lifecycle.
8. Explain what example 7 proves about TERM and EXIT, and what it does not prove about SIGKILL, foreground-child interruption, or descendant termination.
9. A producer exits zero after emitting a syntactically invalid report. Is the commit allowed under the stated report contract? Add the missing gate and describe the status of a failed commit operation itself.
10. A successful parent launch is followed by a child writing three rows and returning four. What must happen before those rows become accepted output? Explain why reading until EOF alone is insufficient.
11. Explain why passing `bash -n` and one successful normal-input run do not establish robust behavior. Name four abnormal cases and their expected observable outcomes.
12. Decide whether the lessons' mktemp directory and clean environment form a security sandbox. Identify the actual authority and at least two resources still reachable by a deliberately malicious command running there.

## Worked solutions

1. A postcondition might require the final pathname to contain a complete report passing a stated schema, with a specified permission policy. An invariant might require the previous accepted report to remain unchanged until validation and the commit decision succeed. Zero is only an observed status; a buggy command can return it with incorrect or missing output. Connect statuses to tested content and state requirements.
2. Inversion turns six into zero before rc is read. Use `if worker; then rc=0; else rc=$?; fi`, then print diagnostics using the saved rc. Ordinary diagnostic text belongs on stderr when stdout is the data channel. Printing first would overwrite the status to be saved.
3. Because the entire function call is the if condition, Bash ignores errexit in its body. False returns one, printf runs and returns zero, and the function reports success. Setting -e within the same ignored context does not remove the exception. Use `if operation; then ...; else saved=$?; return "$saved"; fi` or another explicit tested branch at the failing operation.
4. Nounset can reject a direct expansion of an unset parameter, but accepts an empty or malformed set string. The dash fallback handles only unset; colon-dash handles unset and empty. Validate syntax and permitted values separately. A nonempty attacker-controlled string is not trustworthy merely because it passes an unset check.
5. Post-increment evaluates to the old zero, so the arithmetic command returns one while storing one. `count=$((count + 1))` has assignment-command success for valid arithmetic without substitutions and stores the next value. The validated domain still must prevent overflow and unintended arithmetic expressions.
6. Preserve the original nonzero work status and separately report cleanup failure; if work succeeded, choose a documented nonzero cleanup status. Capture the entering `$?` first because removal, logging, and even assignments become new commands. Disable an EXIT trap before explicitly exiting from its handler so the handler's intended control flow is clear.
7. An invented pathname does not establish that this run created and owns the object; predictable names can collide or be manipulated. Exclusively create an owned temporary directory with mktemp, retain its returned path, create only declared members, and remove only those members and the directory. Validate resource-acquisition state and report leftovers. Permissions and unpredictability still do not isolate from equivalent account authority.
8. The child received its self-sent TERM, ran the installed handler, chose exit status 143, and executed the EXIT cleanup message. SIGKILL cannot be caught. Signal delivery and shell trap timing while a foreground child runs need separate handling. Descendants do not necessarily receive the shell's signal or terminate merely because the shell exits; they require an explicit supervision policy.
9. No. Successful production is necessary but the report must also pass its schema and content checks before commit. Run validation explicitly, reject and clean up staging on validation failure, and check the rename or other commit command itself. A failed commit is an operational failure even if production and validation succeeded. Never print a success claim merely because the script reached the end.
10. Save the child handle, wait for it, observe four, and reject or quarantine the partial output under the declared policy. EOF means no more stream bytes are available from open writers, not that the producer completed its intended task. A successful producer would still require the content-validation gate.
11. Syntax checking does not execute runtime paths, and one ordinary run samples one case. Test a missing argument for the defined usage status; malformed content for rejection without replacing old data; a failing producer for partial-output discard; and a cleanup failure for preserved original status plus an observable diagnostic. Also exercise failed children and leading-hyphen or whitespace-containing operands where the interface permits them.
12. No. The process still has the invoking account's kernel-enforced filesystem and process privileges. It may access readable home files and writable locations outside the temporary directory, and it may invoke accessible programs or open allowed network connections. A clean environment reduces accidental inherited settings; it does not impose a privilege boundary. Actual containment requires separately designed and verified enforcement.

## Checkpoint

For one proposed automation, write its interface, invariant, success postcondition, failure statuses, resource ownership, and child lifecycle before writing the happy path. Predict every worked example's output, then introduce a failing producer and show that existing accepted data survives. Explain why its error handling remains meaningful when a function is called inside if. Your evidence should identify the checked failure modes and the recovery paths still outside its scope.

## Primary references

The installed GNU Bash 5.2 manual's set, trap, signals, and command-execution-environment sections and local `help set` and `help trap` were inspected. The linked GNU manuals specify the corresponding shell and mktemp interfaces. The examples were executed on Bash 5.2.21; trap and error-context behavior must be checked when changing shell dialects or operating environments.

[Previous lesson](005_functions_arrays_and_interfaces.md) · [Linux course](../../README.md)
