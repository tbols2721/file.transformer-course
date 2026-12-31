# Assessment 01 — Worked solutions

Attempt [the assessment](01_bash.md) first. These answers explain the reasoning needed to distinguish a working-looking script from one that preserves the stated contract. Code is shown as source text to inspect or adapt into an owned test, rather than as a universal standalone recipe.

## 1. Source words and argument vectors

The child's `$0` is `worker`, `$#` is three, and its positional arguments are `red blue`, an empty string, and `*.log`. Exact stdout is:

```text
count=3
arg=<red blue>
arg=<>
arg=<*.log>
```

The outer single-quoted program is one argument to `-c`; the next argument supplies `$0` rather than entering `$@`. The parent's quotes preserve the three data boundaries. The child's standalone `"$@"` forwards each parameter separately, retaining the empty one. Syntax quotes are removed by the shell that parses them. The asterisk remains data because both boundary crossings protect it from filename expansion. Award four points for the exact values/output and four for these distinctions.

## 2. Expansion is not general reparsing

`"$payload"` supplies one argument: `x; printf unexpected`. The unquoted `$payload` splits into three arguments under default IFS: `x;`, `printf`, and `unexpected`. The semicolon came from expanded data; it is not reparsed as a command operator.

`"${arguments[@]}"` supplies exactly three arguments: `a b`, empty, and `*`. The quoted asterisk does not become either filename. Passing the payload to `eval` introduces a new parse: the semicolon then separates shell commands. Preserving argv does not mean it is safe to pass data into another interpreter. Award four points for counts/content and four for distinguishing splitting, globbing, and explicit reparsing.

## 3. State across functions and child processes

The output is:

```text
function=changed
child=child
parent=parent
```

Bash functions normally run in the current shell. `outer` creates a local binding with dynamic scope, so the called `mutate` sees and modifies that nearest `label`. Returning from `outer` removes the local binding and exposes the original global one again. The new external Bash receives an exported copy of `parent`, changes its own state, and prints `child`; it cannot assign into the parent process. Award four points for the output, four for the two different state mechanisms.

## 4. Status is evidence with a short lifetime

The printed value in the flawed version is zero: `!` has already inverted the producer's nonzero status. A correct structure is:

```text
if producer; then
    printf 'producer succeeded\n'
else
    status=$?
    printf 'producer status=%s\n' "$status"
fi
```

Inside the failure branch, the first assignment captures seven. The assignment itself then becomes the most recent command, so later work uses the saved variable. A logging command placed first would overwrite the status before it could be saved. Award two points for the prediction, four for a correct implementation, and two for the timing explanation.

## 5. Validate decimal data before arithmetic

One implementation is:

```text
parse_small_decimal() {
    local LC_ALL=C decimal
    if (($# != 1)); then
        printf 'expected one decimal argument\n' >&2
        return 64
    fi
    decimal=$1
    if [[ ! $decimal =~ ^[0-9]{1,6}$ ]]; then
        printf 'expected one to six ASCII decimal digits\n' >&2
        return 64
    fi
    printf '%s\n' "$((10#$decimal))"
}
```

`local LC_ALL=C` selects this function's character-matching convention without changing the caller's value. The numerical conversion happens only after a complete digit-and-length match. `08` prints eight; `000000` prints zero. The other three values fail with status 64, empty stdout, and a diagnostic. Leading-zero octal interpretation is avoided with `10#`.

Quoting preserves the argument boundary but does not stop Bash arithmetic from recursively interpreting variable text as an expression. The lexical gate removes arithmetic syntax; the six-digit range is at most 999,999, safely inside the target Bash's integer range. This implementation introduces only local bindings and does not change caller variables. Award six points for the contract-preserving function and four for the reasoning and classifications.

## 6. Redirection order describes descriptor state

For `>combined.txt 2>&1`, Bash first opens/truncates the file on stdout, then duplicates that connection onto stderr. The file contains the command's `DATA` and `NOTE` writes, in this specified sequential example; both streams go there.

For `2>&1 >data.txt`, stderr first receives the original stdout connection, then stdout is replaced with the file connection. `data.txt` receives `DATA`; `NOTE` goes to the original stdout destination. Descriptor duplication copies the connection at that point, not a future-following relationship.

With `<source.txt >source.txt`, Bash opens the input and then truncates that same file for output before command execution. Reading it later cannot recover the old bytes. Preserve input by using separate owned output storage and a deliberate publication procedure. Award four points for destinations and four for the model and truncation risk.

## 7. Capture pipeline results together

The default aggregate is zero. With `pipefail`, it is three, the rightmost nonzero component status. Pipeline position determines the result, independently of finish order. Immediately after the pipeline:

```text
observed=("$?" "${PIPESTATUS[@]}")
```

All expansions on the right occur before this assignment completes and changes the current status state. The resulting array contains the aggregate followed by 7, 3, 0. With `status=$?` followed by another assignment of `PIPESTATUS`, the second reads evidence about the assignment, not the original pipeline.

Likewise, starting a background command and obtaining its process identifier does not establish completed success. Save its handle and collect its result with `wait` when the program owns that child. Award four points for statuses and capture, four for the evidence/lifecycle explanation.

## 8. Text records, EOF, and binary boundaries

A text-policy loop is:

```text
count=0
while IFS= read -r line || [[ -n $line ]]; do
    count=$((count + 1))
    printf '<%s>\n' "$line"
done < records.txt
printf 'count=%s\n' "$count"
```

Empty `IFS` prevents field trimming/splitting; `-r` preserves backslashes. A newline-terminated empty record is still a successful read. At EOF, `read` can assign a final nonempty fragment and return failure; the `-n` test allows that fragment once. Redirection puts the loop in the current shell. In the usual pipeline arrangement it runs in a subshell, so the parent cannot observe its updated count.

This ordinary line read does not prove that input lacked NUL: Bash can silently discard those bytes. Under `LC_ALL=C`, `read -r -d '' -n 4096 chunk` uses NUL as its delimiter and counts bytes. Successful length below 4096 means NUL was found; a full successful chunk requires another read to inspect later bytes. Nonzero read status can mean EOF or a read failure. The lab additionally checks its source-reader process's completion status before publishing. Award six points for the loop and EOF model, four for the representation/completion caveats.

## 9. A declaration can hide failure

In `local result=$(produce)`, the tested outer command is the declaration builtin. Its success can report zero while the producer failed. Declare first, then observe assignment-only substitution status:

```text
consume_checked() {
    local result status
    if result=$(produce); then
        printf '%s\n' "$result"
    else
        status=$?
        printf 'producer failed with status %s\n' "$status" >&2
        return "$status"
    fi
}
```

For the stipulated producer, stdout is empty, stderr describes eight, and the function returns eight. The captured partial text is not promoted to accepted output. On producer success, output is printed and the print's status is returned; a failed output write is therefore not silently made successful. Award four points for explaining the hidden failure and four for the complete checked function.

## 10. Cleanup owns resources and preserves status

A script fragment can use an exit trap as follows:

```text
owned_directory=''
cleanup() {
    local original=$?
    trap - EXIT
    if [[ -n $owned_directory ]]; then
        /bin/rm -rf -- "$owned_directory"
    fi
    exit "$original"
}
if owned_directory=$(mktemp -d); then
    trap cleanup EXIT
else
    printf 'cannot create owned temporary directory\n' >&2
    exit 74
fi
exit 7
```

The creation must succeed before its returned pathname is treated as owned. The trap captures the existing status before running cleanup commands, clears itself to avoid recursive handling, quotes the exact path, and preserves the original seven. The path comes from the successful allocator, not untrusted input or a wildcard search. The fragment assumes the trusted allocator and stable ownership described in the lesson; additional isolation may be needed when hostile concurrent filesystem mutation is in scope.

A cleanup error may warrant an additional diagnostic or a documented alternate status policy; this exercise specifically requires preserving seven. `SIGKILL`, power loss, or a crash can prevent a trap from running at all. Award four points for ownership/implementation and four for status preservation and limitations.

## 11. Publication after validation

The CLI must print no summary and return 74 when parsing succeeds but its source stage returns nine. The parser's output remains provisional inside command substitution. Immediate capture of both pipeline statuses prevents the successful parser from hiding failed source completion; only then does the outer function publish.

When the CLI receives stdin from `upstream_program`, its own `cat` reader can observe EOF without knowing that upstream program's exit status. The invoking shell owns that pipeline and must check the upstream status as well. Syntactically valid bytes can be partial, stale, or emitted by an ultimately failed operation. Award four points for the local gate and four for the external ownership distinction.

## 12. Test a real interface, including a wrong control

A suitable case table is:

| Case | Status | Stdout | Stderr |
| --- | ---: | --- | --- |
| Header plus `a`, `ok`, `0008` and `b`, `fail`, `09` | 0 | Four summary lines: records 2, ok 1, fail 1, bytes 17 | Empty |
| The same content in a quoted filename containing spaces or literal `$(...)`, passed after `--` | 0 | Same summary; no filename-derived marker | Empty |
| An adjacent empty middle TSV field | 65 | Empty | Diagnostic |
| Valid final record lacking newline | 0 | Same numeric result as its newline-terminated equivalent | Empty |
| NUL at offset 4096 after otherwise valid bytes | 65 | Empty | Diagnostic |
| 10,001 otherwise valid records | 65 | Empty | Diagnostic |
| Valid rows followed by a malformed final row | 65 | Empty, including no early partial totals | Diagnostic |
| Fixed array-subscript arithmetic-injection text in the byte field | 65 | Empty and no marker file | Diagnostic |

Seventeen is independently obtained as decimal eight plus decimal nine, not by accepting the script's printed total as the expected answer. The intentionally wrong arithmetic control creates its fixed marker in an owned disposable directory; observing that marker shows the detector is capable of noticing the named mistake. The accepted CLI rejects the same fixture before arithmetic and leaves no marker. Do not substitute arbitrary user-provided programs into this demonstration.

These tests do not prove security against every malicious program or environment, prevent concurrent filesystem races, establish peak memory or performance, or finish Linux systems training. Award four points for concrete cases and expected channels/statuses, two for the independent expectation/control, and two for honest scope limits.

## Interpreting the score

Use the assessment's 85-point study threshold together with correction of every unresolved data-to-code, failed-producer, invalid-publication, and resource-ownership mistake. A high total with one of those errors is a reason to revisit the relevant lesson, not to hide it in an average. The lab report (not included in public edition) records program checks; it cannot certify the learner's understanding.
