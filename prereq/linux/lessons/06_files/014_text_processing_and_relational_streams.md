# 014 — Text processing and relational streams

## Prerequisites

Complete [004 — Pipelines and descriptors](../01_bash/004_pipelines_redirections_and_process_state.md), [006 — Failure design](../01_bash/006_robust_scripts_and_failure_design.md), [009 — Parameter expansion and patterns](../04_bash_data/009_parameter_expansion_and_patterns.md), [010 — Records and argument parsing](../04_bash_data/010_records_bytes_and_argument_parsing.md), and [013 — Paths, traversal, and race windows](013_paths_traversal_and_race_windows.md). You should distinguish shell source from an argument, preserve quoted data, capture `PIPESTATUS` immediately, and explain why newline is not a safe filename delimiter.

Every Bash block here starts independently in an empty owned directory under clean Bash 5.2. Each has exact stdout, empty stderr, and overall status zero; intentional failures are captured. The commands are GNU grep, GNU sed, GNU awk, and GNU coreutils, locally exercised with versions 3.11, 4.9, 5.2.1, and 9.4 respectively. No installation, privileged operation, network program, or existing user file is needed. The examples deliberately use small finite inputs; their working directories are not sandboxes.

## Learning goals

Choose a parser from a declared record grammar; distinguish fixed strings, basic regular expressions, and extended regular expressions; read sed and AWK as programs; validate fields before arithmetic; specify sorting and equality rules; derive the size of a duplicate-key join; preserve failure evidence through a pipeline; and publish a report only after its inputs, associations, and commands have passed their checks.

## Mental model

A text command consumes a stream with a particular interpretation. `grep` normally selects whole newline-delimited lines. `sed` transforms an active record using a program. AWK runs rules over records and fields while retaining variables and arrays between records. `sort` orders records by a comparison rule. `uniq` compares neighboring records. `join` associates records from two sorted inputs by equal keys. None of those interpretations follows merely from a file's `.log` or `.tsv` suffix.

These examples use ASCII text with known framing. GNU grep has binary-data detection and can replace normal matching-line output with a binary-file notice; `-a` changes that behavior, not the validity or safety of the bytes as text. Terminal control bytes should not become trusted display merely because a command accepted them. Encoding validation and safely displaying arbitrary bytes are separate tasks.

Three languages can appear in one command: Bash parses the command line; the selected tool parses its program or pattern; that program parses the input records. Single quotes prevent Bash from interpreting a fixed program. They do not make that program's regular expressions literal. Conversely, quoting a variable preserves its argument boundary but does not neutralize sed syntax, regular-expression operators, AWK assignment operands, or an option parser.

Our report uses an intentionally narrow **schema**, meaning a contract for valid records. Each request has three tab-separated fields: user ID, status, and transferred bytes. It accepts 1–1000 records, with an optional final newline. IDs match the ASCII pattern `[a-z][a-z0-9_]{0,7}`; statuses are exactly `200`, `404`, or `500`; bytes are decimal `0` or a nonzero digit followed by at most three digits. There is no header, quoting, embedded tab/newline, carriage return, or NUL inside a field. Only status 200 counts as success. Bytes are summed for every request, independently of success. These are exercise rules, not a complete HTTP logging standard.

The six requests used below are:

| User | Status | Bytes |
| --- | ---: | ---: |
| amy | 200 | 10 |
| bob | 500 | 0 |
| amy | 200 | 15 |
| cara | 404 | 0 |
| bob | 200 | 7 |
| amy | 500 | 0 |

Before executing anything, count Amy's three requests, two successes, and 25 bytes; Bob's two requests, one success, and 7 bytes; Cara's one request, zero successes, and zero bytes. Overall: **6 requests, 3 successes, 32 bytes**. This hand calculation supplies an expected result independent of the implementation.

The trust boundary is between fixed programs and their input records. Schema checks enforce this format; quoted arguments preserve shell boundaries; command statuses establish whether a stage completed successfully. None restricts a program's filesystem or network authority. The final publication example assumes an owned directory with no competing writers, ordinary successful local filesystem operations, and trusted installed tools. It is not a hostile-directory, crash-durability, resource-containment, or arbitrary-binary parser design.

## Speaking the language

- A **regular expression**, or **regex**, describes a set of matching strings. **BRE** is read “basic regular expression”; **ERE** is “extended regular expression.” Their operator spellings differ. “Extended” does not mean “matches literal data more safely.”
- A **fixed string** is compared as data rather than interpreted as regex syntax. A **substring** can occur inside a larger string; an **exact match** covers the whole selected record or field.
- A **record** is one framed item; a **field** is a component inside it. **TSV** means “tab-separated values,” but our contract also specifies whether tabs may appear inside values and how empty fields behave.
- A **predicate** is a true/false test. A **projection** chooses fields. An **aggregation** combines many records, for example by counting or summing them for each user.
- A **key** is the value used for comparison or association. It is not necessarily unique. A **unique key** occurs at most once in the specified input.
- A **join** combines records whose keys compare equal. An **inner join** emits only matching pairs. An **unmatched** record has no partner. **Cardinality** means the number of records in a result.
- A **locale** supplies conventions such as character classes, collation, and numeric formatting. **Collation** is a string-ordering rule. `LC_ALL=C` selects consistent byte-oriented behavior for the ASCII data here; it is not Unicode normalization or validation.
- **Publication** is the moment a candidate becomes the report callers are allowed to use. Bytes written before a failure are still bytes; they do not become a successful report because they look plausible.

Read `grep -F -x -e "$needle" -- "$file"` as “select lines equal to a fixed pattern supplied by needle, with file as an operand.” The `-e` consumes the next argument as a pattern even if it begins with a hyphen. Read `sed -n '...p'` as “disable automatic printing and let this program print explicitly.” Read `awk -F "$tab" '$2 == 200 { count++ } END { print count+0 }'` as “split each record at tabs, increment count when field two compares numerically equal to 200, then print the final count.” The `$2` in that single-quoted program is AWK field access, not Bash's second positional parameter.

Read `sort -t "$tab" -k1,1` as “separate fields with tab and compare from the beginning through the end of field one.” Read `-k2,2n` as “compare just field two numerically.” Omitting the ending field in `-k1` includes the rest of the record in that key. Read `join -t "$tab" -1 1 -2 1 left right` as “match field one in the left input with field one in the right input, using tabs.”

## Translation practice

1. Translate “this user-supplied dot must match a dot, not any character” into a grep mode.
2. Translate “a record must have exactly three fields, including empty ones” into a field-count check, then explain why the separator matters.
3. Translate “two requests share an ID, but the account table has only one row for that ID” into the number of joined records.
4. Repair “the last pipeline command succeeded, so the report is complete.”

Answers: select `grep -F` and, for whole-line equality, add `-x`; the one-pattern interface must reject newlines in the supplied pattern. Use `NF == 3` after choosing a tab field separator that preserves empty tab-delimited fields, then validate each field separately. The join has two pairs for that ID. The final command's success says nothing about earlier failures: collect every stage status and withhold a candidate if the required stages did not succeed.

## Worked examples

### 1. Choose fixed strings, BRE, or ERE deliberately

```bash
export LC_ALL=C
printf '%s\n' 'amy.1' 'amyX1' 'amy11' '-x' > names.txt
needle='amy.1'
printf 'fixed whole line:\n'
grep -F -x -e "$needle" -- names.txt
printf 'ERE dot:\n'
grep -E -e '^amy.1$' -- names.txt
printf 'BRE two digits:\n'
grep -e '^amy[0-9]\{2\}$' -- names.txt
printf 'ERE two digits:\n'
grep -E -e '^amy[0-9]{2}$' -- names.txt
printf 'leading hyphen:\n'
grep -F -x -e '-x' -- names.txt
```
```output
fixed whole line:
amy.1
ERE dot:
amy.1
amyX1
amy11
BRE two digits:
amy11
ERE two digits:
amy11
leading hyphen:
-x
```

The anchors `^` and `$` require the pattern to reach the beginning and end. A dot matches a character; `[0-9]` chooses an ASCII digit under the declared locale. `{2}` repeats the preceding expression twice in ERE; its BRE spelling is `\{2\}`. ERE uses `(...)`, `|`, `+`, and `?` for grouping, alternatives, one-or-more repetition, and optionality. GNU BRE has backslashed extensions for several such operators; do not copy those spellings into a different regex language and assume identical meaning. Neither Bash globs nor Python/PCRE regexes are interchangeable with these expressions.

`-F` removes regex interpretation but not grep's pattern-list grammar: a newline within one `-e` argument separates patterns. An empty fixed pattern matches every line unless `-x` restricts it to an empty line. A “one literal line” API must reject embedded newline and declare an empty-value policy. See [grep matching control](https://www.gnu.org/software/grep/manual/html_node/Matching-Control.html).

### 2. A negative search result is different from an error

```bash
export LC_ALL=C
printf 'amy\nbob\n' > names.txt
if grep -F -x -e amy -- names.txt > selected; then rc=0; else rc=$?; fi
printf 'match=%s\n' "$rc"
if grep -F -x -e cara -- names.txt > selected; then rc=0; else rc=$?; fi
printf 'no-match=%s\n' "$rc"
if grep -F -x -e amy -- absent.txt > selected 2> diagnostic; then
    rc=0
else
    rc=$?
fi
printf 'missing-file=%s\n' "$rc"
if [[ -s diagnostic ]]; then printf 'diagnostic=captured\n'; fi
```
```output
match=0
no-match=1
missing-file=2
diagnostic=captured
```

For GNU grep, status zero means a selected line, one means none, and two normally means an error. Classify these outcomes rather than adding `|| true`, which would also hide an unreadable file. An empty selection can be valid data under a report's contract. `grep -q` can return success once it finds a match even if an error occurred; it can also stop reading early, causing an upstream writer to encounter a closed pipe. To assess a complete scan, choose a consuming operation and check its status rather than treating a quiet existence check as validation. [GNU grep's status contract](https://www.gnu.org/software/grep/manual/html_node/Exit-Status.html) states the quiet-mode exception.

### 3. Sed has a program, a working buffer, and a printing rule

```bash
export LC_ALL=C
printf 'error error\nok 200\nerror 500\njunk\n' > notes.txt
printf 'first substitution:\n'
sed 's/error/ERROR/' notes.txt
printf 'validated shape and captured fields:\n'
sed -n -E 's/^(ok|error) ([0-9]+)$/status=\1 code=\2/p' notes.txt
printf 'whole match in replacement:\n'
printf 'error error\n' | sed 's/error/[&]/g'
```
```output
first substitution:
ERROR error
ok 200
ERROR 500
junk
validated shape and captured fields:
status=ok code=200
status=error code=500
whole match in replacement:
[error] [error]
```

For this line-oriented program, sed reads a record into **pattern space**, executes commands, and normally prints the resulting buffer. `s/pattern/replacement/` substitutes the first match. `g` repeats substitution across matches in that buffer. `-n` disables normal printing, while the `p` flag on a substitution prints only when that substitution succeeds. Without `-n`, successful `s/.../.../p` generally prints twice. Capturing parentheses number groups from the left; replacement `\1` and `\2` insert their text. Replacement `&` inserts the entire match. These replacement rules are a separate interpretation from the search regex. [The sed execution cycle](https://www.gnu.org/software/sed/manual/html_node/Execution-Cycle.html) explains buffer and printing behavior.

This fixed program filters shapes; it does not report rejected lines as an error. Sed normally succeeds even if no substitution happened. Do not use its zero exit status as proof that all records matched a schema. Also, `sed "s/$old/$new/g"` combines untrusted values with program syntax: delimiter characters, backslashes, regex operators, and replacement `&` each need context-specific treatment. Shell quotation alone is insufficient. Prefer fixed programs and a data interface when values are arbitrary; do not use `eval` to construct these commands. We write new files instead of introducing in-place editing here.

### 4. AWK records and fields are not shell words

```bash
export LC_ALL=C
printf 'amy\t\t7\nbob\t200\t10\n' > fields.tsv
printf 'default whitespace:\n'
awk '{ printf "row=%d fields=%d second=<%s>\n", NR, NF, $2 }' < fields.tsv
printf 'tab separator:\n'
awk -F $'\t' '{ printf "row=%d fields=%d second=<%s>\n", NR, NF, $2 }' < fields.tsv
printf 'record rebuild:\n'
printf 'amy\t200\t10\n' |
    awk -F $'\t' 'BEGIN { OFS="|" } { $2="ok"; print $0 }'
```
```output
default whitespace:
row=1 fields=2 second=<7>
row=2 fields=3 second=<200>
tab separator:
row=1 fields=3 second=<>
row=2 fields=3 second=<200>
record rebuild:
amy|ok|10
```

AWK's default record separator `RS` is newline. `$0` is the current record, without that separator; `$1`, `$2`, and so on are its fields. `NR` counts records read; `NF` is the current field count. `FS` selects input field splitting; `-F` sets it before processing. Default `FS=" "` has special whitespace behavior, ignoring surrounding whitespace and collapsing runs. A single tab separator instead preserves empty fields between adjacent tabs, including leading or trailing empty fields. A completely empty record has zero fields. [AWK's field-splitting rules](https://www.gnu.org/software/gawk/manual/html_node/Field-Splitting-Summary.html) specify these distinctions.

`OFS` is the output field separator used by `print a,b,c` and when field assignments rebuild `$0`. Setting `OFS` alone does not rewrite the unchanged original `$0`. Assigning `$2` does rebuild it. Therefore an AWK program that changes fields may intentionally normalize spacing; it is not a byte-preserving copier.

A rule has the form `pattern { action }`. An omitted pattern means every record. `BEGIN` runs before input; `END` runs after normal input processing. An omitted action means print the record. `printf` has an explicit format and does not automatically append a newline; `print` normally does. These are AWK language constructs even where names resemble shell builtins.

### 5. Supply literal data without turning it into AWK source

```bash
export LC_ALL=C
printf '%s\n' '[x]\path' 'xxpath' '1' '01' > 'key=value'
needle='[x]\path'
printf 'literal backslash and brackets:\n'
NEEDLE="$needle" awk '("x" $0) == ("x" ENVIRON["NEEDLE"]) { print }' < 'key=value'
printf 'literal numeric-looking text:\n'
NEEDLE='01' awk '("x" $0) == ("x" ENVIRON["NEEDLE"]) { print }' < 'key=value'
```
```output
literal backslash and brackets:
[x]\path
literal numeric-looking text:
01
```

`ENVIRON` is AWK's array of environment strings. The command-scoped `NEEDLE=...` passes NUL-free data without concatenating it into source or decoding AWK command-line assignment escapes. AWK concatenation is juxtaposition: `"x" $0` prefixes the record with x. That prefix forces a nonnumeric string comparison, keeping textual `01` different from `1`. For a literal substring, use `index($0, ENVIRON["NEEDLE"]) > 0`; an empty needle needs an explicit policy. In contrast, `$0 ~ variable` interprets that variable as a regex. `-v name=value` is useful for controlled values but processes AWK escape sequences; it is not the same raw-data interface for backslashes.

The comparison distinction matters because AWK input fields and environment values can acquire numeric-string types: two numeric-looking inputs may compare numerically. The fixed string prefix makes the intended textual equality explicit. See [GNU awk's variable typing](https://www.gnu.org/software/gawk/manual/html_node/Variable-Typing.html).

Redirection supplies one already-opened input stream, so a filename `key=value` cannot become an AWK variable assignment. Even following `--`, an operand of the form `name=value` has AWK-specific meaning; a pathname such as `./key=value` also avoids that ambiguity. An operand `-` means stdin to many tools even after option parsing ends. These are reasons to understand each command's argument contract in addition to quoting. See [AWK command-line operands](https://www.gnu.org/software/gawk/manual/html_node/Other-Arguments.html).

### 6. Validate an entire small schema before reporting acceptance

```bash
export LC_ALL=C
cat > validate.awk <<'AWK'
BEGIN { FS="\t" }
NF != 3 || $1 !~ /^[a-z][a-z0-9_]{0,7}$/ ||
$2 !~ /^(200|404|500)$/ || $3 !~ /^(0|[1-9][0-9]{0,3})$/ || NR > 1000 {
    bad=1
    exit 2
}
END {
    if (bad || NR == 0) exit 2
    printf "accepted rows=%d\n", NR
}
AWK
printf 'amy\t200\t10\nbob\t500\t0\n' > good.tsv
printf 'amy\t200\t10\nbob\t500\t0x\n' > bad.tsv
: > empty.tsv
for file in good.tsv bad.tsv empty.tsv; do
    if awk -f validate.awk < "$file" > candidate; then
        printf '%s: ' "$file"
        cat candidate
    else
        rc=$?
        printf '%s: rejected status=%s\n' "$file" "$rc"
    fi
done
```
```output
good.tsv: accepted rows=2
bad.tsv: rejected status=2
empty.tsv: rejected status=2
```

The quoted here-document writes fixed AWK source, preserving `$1` and backslashes. Each complete rule's test uses `||` for “or”; `!~` means “does not match this ERE.” Invalid shape, forbidden characters, unsupported status, noncanonical decimal, or too many records sets `bad` and exits. **AWK still runs `END` after this explicit exit**, so the guard is necessary. Otherwise the failure path could print a misleading success summary. [AWK's exit semantics](https://www.gnu.org/software/gawk/manual/html_node/Exit-Statement.html) document that control flow.

Read `[a-z][a-z0-9_]{0,7}` as “one lowercase ASCII letter, then zero through seven lowercase letters, digits, or underscores”: the total ID length is one through eight. The decimal alternative permits either the single digit zero or a leading digit 1–9 followed by zero through three digits. Anchors require the complete field to fit. `bad` initially behaves as numeric zero in this test; setting it to one records that validation failed. AWK checks ordinary rules in source order for each record, so an early failure exit prevents a later aggregation rule from consuming that invalid record.

Checking only `$3 + 0 >= 0` would be inadequate: numeric conversion can accept a numeric prefix or convert unsuitable text to zero. Validate the spelling before arithmetic. The anchored patterns also reject CRLF's residual carriage return and NUL within a field in the GNU awk used here. AWK accepts a final nonempty record without newline; that is allowed by this schema. Requiring a final delimiter would need an additional framing check. `NR > 1000` bounds accepted record count, not the memory needed to read a maliciously huge first record. This validator is not a resource limiter.

### 7. Aggregate only validated requests, then order the result

```bash
export LC_ALL=C
printf 'amy\t200\t10\nbob\t500\t0\namy\t200\t15\ncara\t404\t0\nbob\t200\t7\namy\t500\t0\n' > requests.tsv
if awk -F $'\t' '
    NF != 3 || $1 !~ /^[a-z][a-z0-9_]{0,7}$/ ||
    $2 !~ /^(200|404|500)$/ || $3 !~ /^(0|[1-9][0-9]{0,3})$/ || NR > 1000 {
        bad=1; exit 2
    }
    { requests[$1]++; ok[$1] += ($2 == 200); bytes[$1] += $3 }
    END {
        if (bad || NR == 0) exit 2
        for (user in requests)
            printf "%s requests=%d ok=%d bytes=%d\n", user, requests[user], ok[user], bytes[user]
    }
' < requests.tsv > summary.raw; then
    sort -- summary.raw
else
    printf 'rejected\n'
fi
```
```output
amy requests=3 ok=2 bytes=25
bob requests=2 ok=1 bytes=7
cara requests=1 ok=0 bytes=0
```

An AWK **associative array** maps keys, here user IDs, to values. `requests[$1]++` increments the entry for the current ID; a new numeric entry behaves initially as zero. `($2 == 200)` contributes 1 when true and 0 when false. `for (user in requests)` visits existing keys; ordinary iteration order is not a presentation contract, so an explicit C-locale sort determines output order. Array indexing here does not evaluate the ID as shell code or construct an arithmetic expression.

The aggregate invariant after k valid records is: each user's request count equals its appearances among those k, its success count equals its 200 records, and its byte sum equals the sum of its validated byte fields. The update adds exactly the next record's contribution. The empty prefix initializes every sum to zero; induction gives the claimed values at EOF. With at most 1000 records and 9999 bytes each, every sum is at most 9,999,000, comfortably within exact integer representation for ordinary GNU awk's binary64 arithmetic. Do not extrapolate this bound to arbitrary-size logs or financial decimal arithmetic.

### 8. Ordering records and deciding equality are separate choices

```bash
export LC_ALL=C
printf 'amy 10\nbob 2\ncara 2\n' > totals.txt
printf 'text field two:\n'
sort -k2,2 -- totals.txt
printf 'numeric field two:\n'
sort -k2,2n -k1,1 -- totals.txt
printf 'unique whole records:\n'
sort -u -- totals.txt
printf 'unique numeric key only:\n'
sort -u -k2,2n -- totals.txt
```
```output
text field two:
amy 10
bob 2
cara 2
numeric field two:
bob 2
cara 2
amy 10
unique whole records:
amy 10
bob 2
cara 2
unique numeric key only:
bob 2
amy 10
```

Lexical comparison puts the initial byte `1` before `2`; numeric comparison puts 2 before 10. `-n` is a comparator, not a validator of a field's complete grammar. Sort normally breaks tied keys by comparing whole records. `-s` disables that last comparison and preserves tied records' input order. `-u` also disables it and retains one representative per equal comparison key. Thus `sort -u -k2,2n` discards Cara even though her full record differs from Bob's. It does not validate uniqueness; it destroys evidence of a repeated key. A unique account table should reject duplicate IDs, not silently keep whichever account happened to come first. [GNU sort](https://www.gnu.org/software/coreutils/manual/html_node/sort-invocation.html) specifies these comparison choices.

### 9. Uniq counts neighboring runs, so establish adjacency first

```bash
export LC_ALL=C
printf 'amy\nbob\namy\namy\n' > users.txt
printf 'runs in original order:\n'
uniq -- users.txt
printf 'global counts by user:\n'
sort -- users.txt | uniq -c | awk '{ printf "%s count=%d\n", $2, $1 }'
stages=("${PIPESTATUS[@]}")
printf 'stage-statuses=%s\n' "${stages[*]}"
```
```output
runs in original order:
amy
bob
amy
global counts by user:
amy count=3
bob count=1
stage-statuses=0 0 0
```

`uniq` merges adjacent equal records; it does not remember every prior record. Sorting puts all identical IDs together, and `uniq -c` prefixes each run with its count. The display AWK intentionally uses whitespace splitting because this intermediate format consists of a numeric count and a validated space-free ID. It would not reconstruct an arbitrary original line containing leading spaces. The independent total is 3 + 1 = 4, equal to the input record count. Sorting changes order; preserving first-seen order would require a different algorithm and memory policy. See [GNU uniq](https://www.gnu.org/software/coreutils/manual/html_node/uniq-invocation.html).

### 10. A join emits pairs, including every duplicate-key combination

```bash
export LC_ALL=C
tab=$'\t'
printf 'bob\t7\namy\t10\namy\t15\ndan\t9\n' > left.tsv
printf 'amy\tred\nbob\tgreen\namy\tblue\ncara\tops\n' > right.tsv
sort -s -t "$tab" -k1,1 -- left.tsv > left.sorted
sort -s -t "$tab" -k1,1 -- right.tsv > right.sorted
printf 'matching pairs:\n'
join --check-order -t "$tab" left.sorted right.sorted |
    awk -F '\t' '{ printf "%s amount=%s team=%s\n", $1, $2, $3 }'
printf 'left without a match:\n'
join --check-order -t "$tab" -v 1 left.sorted right.sorted |
    awk -F '\t' '{ printf "%s amount=%s\n", $1, $2 }'
printf 'right without a match:\n'
join --check-order -t "$tab" -v 2 left.sorted right.sorted |
    awk -F '\t' '{ printf "%s team=%s\n", $1, $2 }'
```
```output
matching pairs:
amy amount=10 team=red
amy amount=10 team=blue
amy amount=15 team=red
amy amount=15 team=blue
bob amount=7 team=green
left without a match:
dan amount=9
right without a match:
cara team=ops
```

For a key with m left rows and n right rows, each left row gets n partners, so the result contains m × n rows for that key. Amy therefore contributes 2 × 2 = 4 rows; Bob contributes 1; unmatched keys contribute zero to this inner join. This is a **many-to-many** association, not a request to pick the first match. If a report should associate each request with exactly one account, require unique account IDs and reject requests with no account. Adding join-output totals without that rule can double count requests.

Both inputs use the same locale, delimiter, and first-field lexical comparison. Numeric sorting of keys such as `2` and `10` would not meet this join's lexical ordering contract. `-s` here preserves the deliberately supplied order within each equal-key group. The default output contains the key, remaining left fields, then remaining right fields; `-v 1` and `-v 2` select only unmatched records from the indicated input. [GNU join](https://www.gnu.org/software/coreutils/manual/html_node/join-invocation.html) defines pairing; its [pre-sorting guidance](https://www.gnu.org/software/coreutils/manual/html_node/Sorting-files-for-join.html) requires compatible comparisons.

### 11. An order check can fail after producing candidate output

```bash
export LC_ALL=C
tab=$'\t'
printf 'bob\t2\namy\t1\n' > unsorted.tsv
printf 'amy\tred\nbob\tblue\n' > accounts.tsv
if join --check-order -t "$tab" unsorted.tsv accounts.tsv > candidate 2> diagnostic; then
    printf 'published=yes\n'
else
    rc=$?
    printf 'published=no join-status=%s\n' "$rc"
fi
if [[ -s diagnostic ]]; then printf 'diagnostic=captured\n'; fi
```
```output
published=no join-status=1
diagnostic=captured
```

The whole command fails, and the candidate is not a report. Do not depend on how much output preceded detection. Explicit `--check-order` is useful because the default check does not diagnose every wrongly ordered input. It verifies ordering, not field validity, uniqueness, or key coverage. Pre-sort checked inputs and retain the join's status. A legitimate empty inner join still has status zero, so output cardinality also needs a contract. [Join's general options](https://www.gnu.org/software/coreutils/manual/html_node/General-options-in-join.html) define these checks.

### 12. A producer can emit valid-looking records and still fail

```bash
export LC_ALL=C
set -o pipefail
produce() {
    printf 'amy\nbob\n'
    return 7
}
produce | awk 'END { print NR }' | sort > candidate
observed=("$?" "${PIPESTATUS[@]}")
printf 'pipeline=%s stages=%s %s %s\n' "${observed[0]}" "${observed[1]}" "${observed[2]}" "${observed[3]}"
if (( observed[0] == 0 )); then
    printf 'published=yes\n'
else
    printf 'published=no\n'
fi
```
```output
pipeline=7 stages=7 0 0
published=no
```

AWK successfully counted two records, and sort successfully copied the count. Neither can know that the producer failed before finishing its intended dataset. `pipefail` makes this pipeline nonzero; simultaneous assignment expansions save the aggregate status and every component before the assignment itself changes status. There is no `set -e`: the program deliberately inspects failure. An intermediate grep status one might instead be an allowed empty selection, so a real composition must classify its stages rather than equating every nonzero value with the same event.

Pipes are streaming connections, not transactions. Checking statuses after output has already gone to a caller cannot retract those bytes. Redirect to an owned candidate when acceptance must wait. Likewise, `join <(sort left) <(sort right)` does not put the sort statuses in join's exit status; process substitutions require their own supervision. Checked ordinary files make the data dependencies and status boundaries explicit in the next example.

### 13. Build and publish a report with validated associations

The account schema has exactly two tab-separated fields: ID and team. It accepts 1–1000 records, optionally without a final newline. IDs use the same one-to-eight-character grammar as requests and must be unique in this table. Team names match `[a-z][a-z0-9_]{0,15}`: one lowercase ASCII letter followed by up to fifteen lowercase letters, digits, or underscores. Empty fields, headers, quoting, embedded delimiters, carriage returns, and NUL are not accepted. The validator enforces these rules before joining.

The account table maps Amy and Bob to `research`, Cara to `ops`, and Dan to `support`. Extra accounts are allowed. Every user appearing in the requests must have exactly one account. Predict `ops` as 1 request, 0 successes, 0 bytes and `research` as 5 requests, 3 successes, 32 bytes; Dan contributes no request and no output row.

```bash
export LC_ALL=C
tab=$'\t'
printf 'amy\t200\t10\nbob\t500\t0\namy\t200\t15\ncara\t404\t0\nbob\t200\t7\namy\t500\t0\n' > requests.tsv
printf 'bob\tresearch\namy\tresearch\ndan\tsupport\ncara\tops\n' > accounts.tsv
build_report() {
    awk -F '\t' '
        NF != 3 || $1 !~ /^[a-z][a-z0-9_]{0,7}$/ ||
        $2 !~ /^(200|404|500)$/ || $3 !~ /^(0|[1-9][0-9]{0,3})$/ || NR > 1000 {
            bad=1; exit 2
        }
        { requests[$1]++; ok[$1] += ($2 == 200); bytes[$1] += $3 }
        END {
            if (bad || NR == 0) exit 2
            for (user in requests)
                printf "%s\t%d\t%d\t%d\n", user, requests[user], ok[user], bytes[user]
        }
    ' < requests.tsv > users.raw || return
    sort -t "$tab" -k1,1 -- users.raw > users.sorted || return
    awk -F '\t' '
        NF != 2 || $1 !~ /^[a-z][a-z0-9_]{0,7}$/ ||
        $2 !~ /^[a-z][a-z0-9_]{0,15}$/ || NR > 1000 {
            bad=1; exit 2
        }
        seen[$1]++ { bad=1; exit 2 }
        { team[$1]=$2 }
        END {
            if (bad || NR == 0) exit 2
            for (user in team) printf "%s\t%s\n", user, team[user]
        }
    ' < accounts.tsv > accounts.raw || return
    sort -t "$tab" -k1,1 -- accounts.raw > accounts.sorted || return
    join --check-order -t "$tab" -v 1 users.sorted accounts.sorted > unmatched || return
    if [[ -s unmatched ]]; then return 3; fi
    join --check-order -t "$tab" users.sorted accounts.sorted > joined.tsv || return
    awk -F '\t' '
        { requests[$5] += $2; ok[$5] += $3; bytes[$5] += $4 }
        END {
            for (team in requests)
                printf "%s requests=%d ok=%d bytes=%d\n", team, requests[team], ok[team], bytes[team]
        }
    ' < joined.tsv > report.raw || return
    sort -- report.raw > report.pending || return
    mv -- report.pending report.txt || return
}
if build_report; then
    cat -- report.txt
else
    rc=$?
    printf 'report rejected status=%s\n' "$rc"
fi
```
```output
ops requests=1 ok=0 bytes=0
research requests=5 ok=3 bytes=32
```

The request aggregation emits one row per ID: ID, request count, success count, and byte sum. The account validator also bounds its rows, validates its two fields, and rejects repeated IDs. Its `seen[$1]++` test is false at the first occurrence because post-increment yields the old value zero; the second occurrence yields one and rejects the input. The following rule records the team only if processing has not exited. Both validators suppress their `END` output after a schema rejection.

Each `|| return` propagates the failed command's status from the function, including redirection or sorting failures. Bare `return` uses the preceding command's status. No later phase treats that candidate as accepted. After sorting, the unmatched-left check establishes account coverage; a nonempty unmatched file produces the explicitly chosen application status 3. The join then produces five fields: ID, requests, successes, bytes, team. The last AWK groups by that fifth field. Finally, successful `mv` in this one directory publishes the complete candidate under its final name.

Why do totals survive the join? There is one user-summary row for each observed ID. Coverage gives at least one account per such ID; uniqueness gives at most one. Hence every summary row has exactly one partner. Grouping those joined rows by team partitions the same user summaries: total requests remain 6, successes 3, bytes 32. Without uniqueness, a user could be counted twice; without coverage, it could disappear. Checking only the grand byte total would miss errors involving zero-byte requests, so all three independently calculated totals matter.

This example publishes once in a fresh owned directory. Earlier candidates may remain on failure; they are not accepted reports. A pre-existing final report would remain unchanged until a successful rename, which requires callers to distinguish old from new success. Same-filesystem rename does not by itself guarantee crash durability, coordinate competing writers, secure hostile pathname replacement, or undo other side effects. A reusable application would own a private temporary directory, preserve diagnostics, define cleanup and freshness, and apply the pathname lessons from 013. Expected schema statuses 2 and 3 are application choices; real tool errors still require diagnostics, not interpretation from those numbers alone.

### 14. Keep filename framing separate from text-table framing

```bash
export LC_ALL=C
names=($'odd\nname' 'plain')
printf '%s\n' "${names[@]}" > misleading-lines
printf 'names=%s newline-records=' "${#names[@]}"
awk 'END { print NR }' < misleading-lines
printf '%s\0' "${names[@]}" | sort -z > names.nul
while IFS= read -r -d '' name; do
    printf 'name=%q\n' "$name"
done < names.nul
```
```output
names=2 newline-records=3
name=$'odd\nname'
name=plain
```

One filename contains a newline, so newline record count is not filename count. Here GNU `sort -z` preserves NUL framing; Bash reads the NUL-delimited values without storing their delimiters. Any later newline-oriented stage would break that protocol again. This exercise sorts strings representing possible filenames and does not access those paths. `%q` makes the newline visible for display; it is not the data format passed between stages.

CSV may contain quoted commas, escaped quotes, and embedded record newlines; splitting on comma is not its parser. JSON has nested structures, escapes, types, and insignificant formatting whitespace; a line search is not a structural query. Use a parser for the actual grammar and define its version, encoding, duplicate-key/field policy, and error handling. Do not “clean” an unknown format into TSV with substitutions and then assume the original meaning survived. Our narrow ASCII TSV grammar earns its simple implementation by rejecting those additional languages.

## Exercises

1. **Predict regex selection.** Given `a.b`, `axb`, and `aab`, compare `grep -F -x -e 'a.b'` with `grep -E -e '^a.b$'`. What does single-quoting change?
2. **Design a literal query.** A caller supplies `-n`, an empty string, or a string containing newline. Specify a “one exact nonempty line” grep interface and the handling of all three inputs.
3. **Classify outcomes.** A grep stage returns 1 and a later sort returns 0. When is that acceptable? Why is `grep ... || true` insufficient? Explain one limit of `grep -q` as a complete-input check.
4. **Trace sed.** Predict `sed 's/error/ok/p'` on one line `error error`. Repair it to print exactly one transformed line with both occurrences replaced. Explain the replacement meaning of `&`.
5. **Trace field splitting.** For `amy<TAB><TAB>7`, derive `NF` and `$2` under default AWK splitting and under `FS="\t"`. What happens to `$0` after assigning `$2="ok"` with `OFS="|"`?
6. **Keep data literal.** A search value is the two characters backslash and n. Explain why interpolating it into AWK source or relying on `-v` as a raw-byte interface is inappropriate. Give a fixed-program exact-string comparison, including numeric-looking strings.
7. **Debug validation.** Why does `bad row → exit 2` need an `END` guard? Explain why `$3 + 0 >= 0` does not prove the declared decimal grammar. Classify bytes `0`, `00`, `01`, `9999`, `10000`, `1e2`, and `2x`.
8. **Prove the aggregation bound.** Derive the largest accepted byte sum and explain why the proof needs both a row-count bound and a field-value bound. Name a resource bound it does not establish.
9. **Derive changed totals.** Add `cara<TAB>200<TAB>9` to the six requests. Derive user and team outputs by hand, including overall totals. Do not rerun code as your derivation.
10. **Choose deduplication semantics.** Why do `sort -u` and `sort -u -k2,2n` have different results on `amy 10`, `bob 2`, `cara 2`? Why is neither a check that the original second-field keys were unique?
11. **Count runs.** For `amy, bob, amy, amy` as four newline records, predict `uniq` and derive the global counts. What data restriction makes the display AWK after `uniq -c` appropriate?
12. **Count joined pairs.** One key occurs three times on the left and twice on the right. Another key occurs once only on the left. How many inner-join rows result? What must change to guarantee one account per request?
13. **Repair join ordering.** Inputs were sorted numerically by ID under one locale, then joined lexically under another. Explain why “both are sorted” is insufficient. Supply consistent sort/join settings for ASCII tab-delimited first-field keys.
14. **Find a lost producer failure.** A producer emits 100 records then returns 7; AWK and sort return zero. Derive the default aggregate status, the pipefail status, and `PIPESTATUS`. Explain why printing the candidate before checking cannot be repaired just by returning nonzero afterward.
15. **Challenge the report.** Predict behavior if accounts has duplicate Amy rows, has no Bob row, or has one extra Dan row. Explain which check handles each and why summing bytes alone is a weak regression assertion.
16. **Design rejection checks.** Give six input cases and independent expected decisions that would distinguish the stated schema from a permissive numeric-conversion implementation. Include empty data, extra/empty fields, a missing final newline, and a non-ASCII or control byte.
17. **Preserve filename boundaries.** Explain why a newline pipeline miscounts the two names in example 14 and why adding quotes around command substitution cannot repair it. Specify the framing that every stage would need to preserve.
18. **Choose a parser and publication contract.** A new log claims to be CSV and can contain quoted newlines. Explain why neither `awk -F,` nor a sed replacement is adequate. State what you must specify about parsing, failure evidence, candidate publication, and old reports before treating the transformed output as accepted.

## Worked solutions

1. Fixed whole-line matching selects only `a.b`. The ERE selects all three because dot matches the middle character and the anchors cover the whole line. Single quotes stop Bash from interpreting the pattern; grep still interprets it according to `-F` or `-E`. See examples 1 and 5 if shell quoting and the tool's grammar became conflated.

2. Validate that the value is nonempty and contains no newline, then invoke `grep -F -x -e "$needle" -- "$file"` with a pathname whose special-operand policy is also defined. `-n` is valid data because `-e` consumes it as the pattern. Reject the empty value and the newline-containing value under this chosen contract. Otherwise the former could select empty lines and the latter would become multiple patterns. Do not trim or escape a user's value into a different query without declaring that transformation.

3. Status 1 can mean the filter correctly found zero matching records; a contract allowing an empty result may accept that stage while still requiring sort success. Other nonzero statuses signal errors and must not be normalized the same way. `|| true` loses that distinction. A quiet grep can stop after a match and hide a later input error or close the producer's pipe early. Use a full scan and explicit status classification when completeness matters; see examples 2 and 12.

4. The substitution produces `ok error`. The `p` flag prints it once, then default printing prints the same line again. `sed -n 's/error/ok/gp'` emits one line `ok ok`: `g` replaces both matches, `p` prints the successful result, and `-n` suppresses the additional automatic print. Replacement `&` inserts the matched text; to produce a literal ampersand in a fixed replacement, escape it as `\&`. This is a replacement-language issue, not ordinary shell word splitting.

5. Default whitespace splitting yields two fields, `amy` and `7`, so `NF=2` and `$2="7"`. Single-tab splitting yields three fields with an empty second field. Under the latter, assigning the second field to `ok` rebuilds `$0` with the chosen output separator as `amy|ok|7`. Merely setting `OFS` without assigning a field would leave the original tabbed `$0` unchanged. See example 4.

6. The two characters must remain data; source interpolation changes the program, and AWK assignment escape processing can turn `\n` into a newline. Pass the value using a command-scoped environment variable and the fixed program `("x" $0) == ("x" ENVIRON["NEEDLE"]) { print }`, with input supplied by redirection. Prefixing both operands forces string equality, so `01` and `1` remain distinct. This is a NUL-free, newline-free whole-record query contract; it is not a binary serialization system. See example 5.

7. An explicit AWK exit during input processing still enters `END`; set and test a failure flag before emitting acceptance. Numeric conversion is more permissive than the grammar and can erase lexical distinctions. Accepted values are `0` and `9999`. Reject `00` and `01` for leading zeros, `10000` for five digits, `1e2` for exponent syntax, and `2x` for trailing text. All may have some numeric interpretation, which is exactly why validating spelling first matters.

8. There are at most 1000 nonnegative terms, each at most 9999, giving `1000 × 9999 = 9,999,000`. Without the row bound, the sum could grow arbitrarily; without the value bound, one record could exceed the chosen arithmetic range. The bound does not constrain allocation while reading a huge invalid record, total process memory, runtime, or filesystem space. The proof covers accepted numerical values under the declared schema, not hostile-resource containment.

9. Amy remains `3,2,25`; Bob remains `2,1,7`; Cara becomes `2,1,9` in requests/successes/bytes order. Thus `ops` becomes `2,1,9`, and `research` remains `5,3,32`. Overall requests are `6+1=7`, successes `3+1=4`, bytes `32+9=41`. Dan still contributes no row. This derivation checks that success counts and byte totals are separate aggregates.

10. Whole-record uniqueness keeps all three different lines. Numeric second-field uniqueness treats Bob and Cara as equal because both keys are 2, retains one representative, and also keeps Amy's 10. Both commands produce a deduplicated output and normally succeed; neither reports that the original input violated a unique-key constraint. Detect and reject repeated keys before discarding them, as the account validator does. See examples 8 and 13.

11. The original runs are `amy`, `bob`, and `amy,amy`, so `uniq` emits three lines: Amy, Bob, Amy. Sorting first makes one Amy run of length 3 and one Bob run of length 1. The display AWK assumes each original ID is one nonempty whitespace-free token; otherwise `$2` need not represent the original line. The counts sum to four, independently checking cardinality.

12. The shared key yields `3 × 2 = 6` pairs. The unmatched key yields zero, so the total remains six. For exactly one account per request, reject duplicate account keys and reject every request key without an account. Sorting alone guarantees neither. If unmatched requests must instead be retained with an explicit missing-account marker, that is a different association and reporting contract; choose and test it deliberately.

13. Ordering is always relative to a comparator. Lexically, `10` precedes `2`; numerically, 2 precedes 10. Different locales may also order text differently. Use `LC_ALL=C` consistently, `sort -t "$tab" -k1,1` for both inputs, and `join --check-order -t "$tab" -1 1 -2 1 ...` for matching. Keep the same tab delimiter and lexical comparison, without an incompatible numeric or case-folding sort option. Quote all actual path operands and respect each tool's special-operand contract.

14. The default pipeline status is the last command's zero. With pipefail it is 7, the rightmost nonzero stage status. The immediate vector is `(7 0 0)`. The emitted 100 records may be a proper prefix of an intended larger dataset; downstream success cannot certify that the producer finished. Already-published output cannot be taken back through an exit status. Buffer into an owned candidate and publish only after all required statuses pass. Capture the vector before running any diagnostic command.

15. Duplicate Amy account rows produce application status 2 during account validation, even if the two team names agree. Missing Bob survives field validation but leaves an unmatched observed ID, causing application status 3. An extra unique valid Dan account is allowed and contributes no joined request summary. A missing zero-byte failed request could leave byte totals unchanged while reducing request count; count requests, successes, and bytes independently. The full fixture's expected values are 6, 3, and 32.

16. One suitable suite is: empty file → reject; `amy<TAB>200<TAB>0<TAB>x` → reject for four fields; `amy<TAB><TAB>0` → reject for an empty status; `amy<TAB>200<TAB>2x` → reject for a nondecimal suffix; `amy<TAB>200<TAB>0` without final newline → accept one record; `amy<TAB>200<TAB>0<CR><LF>` → reject because CR remains in the byte field. Add `00` and `1e2` rejections to challenge alternate numeric spellings, and a valid `9999` boundary to prevent an overrestrictive validator. Expected decisions come from the written grammar, not from copying the validator's return values.

17. The first name supplies one internal newline plus its framing newline, so the two names become three text records. Quoting command substitution prevents later splitting, but does not restore lost boundaries or trailing newlines. NUL-delimited records preserve these NUL-free filename strings, provided every producer, sorter, filter, and reader uses that same framing. `sort -z` and `read -r -d ''` are the illustrated pair. Converting one intermediate to ordinary lines breaks the guarantee again.

18. A CSV parser must distinguish field separators and record terminators from commas/newlines inside quoted fields, and must decode the specified quote escapes. Simple delimiter splitting and substitutions do not track that state. Specify the CSV dialect and encoding, expected columns and field types, empty/duplicate policy, malformed-input behavior, and size limits. Execute a parser for that contract and retain its completion status alongside downstream statuses. Write to a private candidate, publish only after all checks succeed, and distinguish any old final report from this run's success. Rename publication still needs a separate durability and concurrency design if those guarantees are required.

## Checkpoint

The [report contract checker](../../tools/check_bash_files.py) extracts example 13's actual function and challenges its schema, association, and publication rules with 32 separately specified cases and a deliberately removed duplicate-account check. Run `python3 linux/tools/check_bash_files.py --check` from the workspace root to compare current behavior and source hashes with the saved evidence (not included in public edition). These are additional delivery checks; complete the reasoning exercises yourself.

You are ready to continue when you can predict a regex match without confusing Bash quotation with regex syntax; trace sed's printing cycle; distinguish an AWK field from a shell argument; reject malformed decimal data before arithmetic; explain why ordinary AWK array traversal needs an explicit output-order rule; derive `m × n` join cardinality; state a compatible sort/join comparator; and identify which status and semantic checks allow a candidate to become a report. Reproduce the six-request totals by hand and explain how duplicate accounts, missing accounts, and a failed producer each break a different assumption.

Passing these examples demonstrates the observed implementation on the declared local tool versions. It does not establish mastery, arbitrary-format parsing, universal portability, or hostile-input resource safety.

## Primary references

- [GNU grep programs and matching](https://www.gnu.org/software/grep/manual/html_node/grep-Programs.html), [regular expressions](https://www.gnu.org/software/grep/manual/html_node/Regular-Expressions.html), and [exit status](https://www.gnu.org/software/grep/manual/html_node/Exit-Status.html).
- [GNU sed regular-expression syntax](https://www.gnu.org/software/sed/manual/html_node/BRE-vs-ERE.html), [substitution](https://www.gnu.org/software/sed/manual/html_node/The-_0022s_0022-Command.html), and [execution cycle](https://www.gnu.org/software/sed/manual/html_node/Execution-Cycle.html).
- [GNU awk field splitting](https://www.gnu.org/software/gawk/manual/html_node/Field-Splitting-Summary.html), [command-line operands](https://www.gnu.org/software/gawk/manual/html_node/Other-Arguments.html), [assignment options](https://www.gnu.org/software/gawk/manual/html_node/Assignment-Options.html), and [exit control flow](https://www.gnu.org/software/gawk/manual/html_node/Exit-Statement.html).
- [GNU sort](https://www.gnu.org/software/coreutils/manual/html_node/sort-invocation.html), [uniq](https://www.gnu.org/software/coreutils/manual/html_node/uniq-invocation.html), [join](https://www.gnu.org/software/coreutils/manual/html_node/join-invocation.html), [pre-sorting for join](https://www.gnu.org/software/coreutils/manual/html_node/Sorting-files-for-join.html), and [join options](https://www.gnu.org/software/coreutils/manual/html_node/General-options-in-join.html).

The primary manuals define the interfaces. The hand-derived totals and isolated exact-output executions provide evidence for these finite examples; neither substitutes for a broader program contract.
