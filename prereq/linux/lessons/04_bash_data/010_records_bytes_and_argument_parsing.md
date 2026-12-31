# 010 — Records, bytes, and argument parsing

## Prerequisites

Complete [004 — Pipelines and descriptors](../01_bash/004_pipelines_redirections_and_process_state.md), [005 — Functions and arrays](../01_bash/005_functions_arrays_and_interfaces.md), [006 — Failure design](../01_bash/006_robust_scripts_and_failure_design.md), and [009 — Parameter expansion and patterns](009_parameter_expansion_and_patterns.md). You should be able to preserve `"$@"`, capture a failing command's status, explain a redirected loop's state, and choose between literal and pattern operands.

Each Bash block is a standalone example for clean Bash 5.2 in a fresh empty working directory, with exact stdout immediately following. Expected failures are handled; each whole block has empty stderr and status zero. No example requires root, a network, or existing user files. All example files belong to the disposable directory. The parsers are teaching interfaces with explicit finite examples, not a claim to support arbitrary binary input or every command-line convention.

## Learning goals

Specify record boundaries before reading a stream; distinguish an empty record from end-of-file; preserve spaces, backslashes, and significant newline bytes; process NUL-delimited shell strings without trying to store NUL itself; recognize `IFS`, command substitution, encoding, and memory limits; and write short- and long-option parsers that preserve an existing argv.

## Mental model

An argument vector already has boundaries supplied by the caller. A file or pipe is a byte stream and needs a **framing rule** to recover boundaries. A common rule ends each record with a delimiter. Newline-delimited text and NUL-delimited pathnames are different protocols, even if both are printed one item per screen line by a diagnostic command.

On Linux, NUL is byte value zero. It cannot be embedded in a pathname or a process argument string; slash separates pathname components. A filename can contain a newline, a tab, quotes, or a leading hyphen. NUL can therefore separate pathnames without confusing a newline *inside* a name with a separator. This does not make NUL-separated records a format for arbitrary binary payloads: a payload containing NUL would require another framing or escaping rule.

Bash variables and array elements do not preserve embedded NUL as ordinary string content. Use them for NUL-free records; let a file or pipe carry the delimiter bytes. Quotation preserves a string that Bash already holds. It cannot recover bytes discarded while reading or capturing that string. A UTF-8 decoder, a field splitter, a shell-source parser, and an option parser interpret different languages; invoking one is not a substitute for another.

The examples run as an ordinary unprivileged process. Temporary working-directory files prevent accidental name collisions within the exercise; they are not a sandbox. Real paths and external commands would still use the process's authority. The final parsers print their accepted data instead of modifying files or starting another program.

## Speaking the language

- A **byte** is an integer from zero to 255. An **encoding** maps text to bytes; UTF-8 uses one or more bytes per Unicode code point. A user-visible character can involve multiple code points.
- A **record** is one item defined by a protocol. A **delimiter** marks its end; an **unterminated tail** contains bytes after the final complete delimiter without its own ending delimiter.
- **EOF**, read aloud “end of file,” is a condition reported when a read cannot obtain more data; it is not a byte stored after the last record. An empty record still needs a delimiter under the formats used here.
- A **field** is a component *within* a record. `IFS` controls a splitting convention; it is not a CSV grammar or an encoding validator.
- An **operand** is an argument that names the thing an operation acts on, such as a pathname. An **option** selects behavior; an **option argument** supplies an option's value. In `--label 'two words' file`, the label value is not the file operand.
- A **parser contract** states accepted spellings, required values, duplicate policy, where options end, what remains as operands, and how errors are reported.

Read `IFS= read -r -d '' record` as “read through NUL, with no field splitting and no backslash decoding, assigning the preceding bytes to record.” `IFS=` supplies an empty separator setting for this builtin invocation; it does not change the record delimiter. `-d ''` selects NUL in Bash; it does not mean “read an empty record.” Read `mapfile -d '' -t records` as “collect NUL-delimited records in an array and remove the delimiter.” The [GNU builtin reference](https://www.gnu.org/software/bash/manual/html_node/Bash-Builtins.html) defines these interfaces.

`printf '%q' "$value"` prints a Bash-quoted diagnostic representation: spaces and control bytes become visible through escapes. Its output is Bash-specific display syntax, not a general serialization format and not a reason to use `eval`. All `%q` examples below choose `LC_ALL=C` for deterministic ASCII/byte display.

## Translation practice

1. Translate “keep all bytes before the newline, including surrounding spaces and backslashes” into a `read` invocation, then name a byte it still cannot preserve in a variable.
2. Explain why an empty file represents zero NUL-delimited records while a one-byte file containing NUL represents one empty record.
3. Translate “accept long options only before the first operand, unless `--` ends them sooner” into the stopping rule for a loop over positional parameters.
4. Repair “quoting command substitution makes it a lossless byte capture.”

Answers: use `IFS= read -r value` for NUL-free text; it removes the newline delimiter and skips NUL bytes. No delimiter means no complete record; one NUL completes an empty record. Stop on `--` after consuming it, or on the first ordinary operand without consuming it. Quotation prevents later splitting/globbing, but command substitution already removes trailing newlines and cannot retain NUL.

## Worked examples

### 1. Field splitting is a chosen grammar

```bash
printf '  red  blue  \n' > spaces.txt
IFS=$' \t\n' read -r first second < spaces.txt
printf 'split=<%s>|<%s>\n' "$first" "$second"
IFS= read -r whole < spaces.txt
printf 'whole=<%s>\n' "$whole"
printf 'alpha::gamma:delta\n' > fields.txt
IFS=: read -r first middle rest < fields.txt
printf 'colon=<%s>|<%s>|<%s>\n' "$first" "$middle" "$rest"
printf 'a,"b,c",d\n' > quoted.txt
IFS=, read -r first second rest < quoted.txt
printf 'not CSV=<%s>|<%s>|<%s>\n' "$first" "$second" "$rest"
```
```output
split=<red>|<blue>
whole=<  red  blue  >
colon=<alpha>|<>|<gamma:delta>
not CSV=<a>|<"b>|<c",d>
```

Space, tab, and newline in `IFS` have whitespace behavior: leading/trailing separator whitespace is trimmed, and runs separate fields. The adjacent non-whitespace colons instead allow an empty middle field. If more fields remain than variable names, `read` assigns the remaining text, including intervening separators, to the last variable. It fills missing named fields with empty values.

The comma example is deliberately the wrong parser for CSV. Quotes arriving in input are ordinary data to this `read`; they do not begin a quoted CSV field or a shell-quoted word. Even `read -a` into an array is not a general delimiter parser: trailing empty-field behavior need not match a format's intended field count. Use a parser implementing the specified grammar when delimiters can be escaped, quoted, or embedded. [GNU's word-splitting rules](https://www.gnu.org/software/bash/manual/html_node/Word-Splitting.html) explain the whitespace distinction.

### 2. Preserve empty lines and choose an unterminated-tail policy

```bash
export LC_ALL=C
printf 'alpha\r\n\nlast' > lines.txt
count=0
while IFS= read -r line || [[ -n $line ]]; do
    count=$((count + 1))
    printf '%s bytes=%s value=%q\n' "$count" "${#line}" "$line"
done < lines.txt
printf 'records=%s\n' "$count"
```
```output
1 bytes=6 value=$'alpha\r'
2 bytes=0 value=''
3 bytes=4 value=last
records=3
```

The first `read` consumes newline, leaving the carriage-return byte (`\r`) in the string. The second succeeds with an empty value because it consumed an actual newline delimiter. The third reaches EOF after assigning `last`, so `read` fails but the nonempty-tail condition admits that record. A subsequent read at EOF leaves no tail, ending the loop. Redirecting the loop keeps `count` in the current shell.

This is the lesson 003 idiom under an explicit policy: accept a final nonempty unterminated text record. It is appropriate for the owned regular-file fixture here, not proof that every failed `read` means clean EOF under all descriptors, timeouts, and assignment failures. If a format demands complete delimiter termination, the same fallback silently changes the accepted language. If a format specifies CRLF endings, remove the one framing carriage return deliberately; blindly deleting all carriage returns can change data.

### 3. A line reader cannot preserve NUL inside its value

```bash
export LC_ALL=C
printf 'a\0b\n' > bytes.bin
IFS= read -r line < bytes.bin
printf 'read bytes=%s value=%s\n' "${#line}" "$line"
printf 'file bytes=%s\n' "$(/usr/bin/wc -c < bytes.bin)"
```
```output
read bytes=2 value=ab
file bytes=4
```

The file contains a, NUL, b, and newline: four bytes. Ordinary Bash `read` skips NUL; the newline ends the record and is removed. Only a and b remain. Neither `-r` nor empty `IFS` makes a shell variable a binary buffer. For exact binary copying, keep the data in streams/files and use an appropriate byte-oriented program. `read -N` can request a character count but does not remove this NUL limitation.

### 4. NUL framing preserves newlines inside records

```bash
export LC_ALL=C
printf '%s\0' 'two words' $'line\nbreak' '' '*.txt' > records.bin
count=0
while IFS= read -r -d '' record; do
    count=$((count + 1))
    printf '%s bytes=%s value=%q\n' "$count" "${#record}" "$record"
done < records.bin
printf 'records=%s\n' "$count"
```
```output
1 bytes=9 value=two\ words
2 bytes=10 value=$'line\nbreak'
3 bytes=0 value=''
4 bytes=5 value=\*.txt
records=4
```

The NUL bytes are delimiters carried by the file, not array-element content. The third successful `read` proves that an empty value need not mean EOF. The fourth record's asterisk stays data because later use is quoted. Each successful iteration consumes a delimiter and its preceding bytes; this finite file has four delimiters, so it yields four iterations. A malformed final nonempty tail would be assigned by a failing read but omitted by this loop. Detect that case when complete framing is part of the contract.

### 5. Reject a nonempty NUL tail before publishing accepted records

```bash
export LC_ALL=C
read_complete_records() {
    local record='' item
    local -a staged=()
    while IFS= read -r -d '' record; do
        staged+=("$record")
    done < "$1"
    if [[ -n $record ]]; then
        printf 'missing final NUL\n' >&2
        return 65
    fi
    printf 'accepted=%s\n' "${#staged[@]}"
    for item in "${staged[@]}"; do
        printf 'value=%q\n' "$item"
    done
}
printf '%s\0' alpha '' > complete.bin
read_complete_records complete.bin
printf 'alpha\0tail' > truncated.bin
if read_complete_records truncated.bin > rejected.stdout 2> diagnostic.txt; then
    printf 'unexpected acceptance\n'
else
    status=$?
    printf 'rejected=%s\n' "$status"
    if [[ ! -s rejected.stdout ]]; then
        printf 'no accepted output published\n'
    fi
    /bin/cat diagnostic.txt
fi
```
```output
accepted=2
value=alpha
value=''
rejected=65
no accepted output published
missing final NUL
```

The parser stages complete records and checks the final nonempty tail before printing accepted output. Therefore this malformed-input case does not publish a successful prefix as if it were the whole result. `-s` tests whether a file has nonzero size. Status 65 is this function's authored malformed-record convention, not a universal Bash code.

This function has a narrow precondition: its argument names one of the already-created, readable, finite regular-file fixtures, and reads complete without an I/O fault. It is not a general file-opening or I/O-error detector: failure to open or another `read` error needs separate handling, and Bash's status alone does not uniquely distinguish all failures from EOF. The staging array also consumes memory proportional to input size. A production protocol needs resource limits, reliable I/O-error reporting, and a separate producer-success check. A file ending immediately after a NUL has no extra empty record; an empty record requires another NUL.

### 6. Map records into an array without reparsing their contents

```bash
export LC_ALL=C
printf '%s\0' 'a b' '' $'x\ny' > records.bin
mapfile -d '' -t records < records.bin
printf 'nul count=%s\n' "${#records[@]}"
for record in "${records[@]}"; do
    printf 'nul value=%q\n' "$record"
done
printf 'first\n\nlast' > lines.txt
mapfile -t lines < lines.txt
printf 'line count=%s\n' "${#lines[@]}"
printf 'last=%s\n' "${lines[2]}"
```
```output
nul count=3
nul value=a\ b
nul value=''
nul value=$'x\ny'
line count=3
last=last
```

`mapfile`, also called `readarray`, fills an indexed array directly. It does not apply `IFS` splitting or interpret backslashes as shell quoting. `-t` removes a terminating delimiter; by default that delimiter is newline, while `-d ''` selects NUL. A final unterminated item can still be stored, as the second file demonstrates. `mapfile` success is not a proof of strict delimiter termination.

This convenience reads the selected records into memory; without a limit, a large or unbounded input is unsuitable. `-n N` can limit the number read, but neither a record-count limit nor a read loop alone limits the bytes in one record. With no explicit origin, `mapfile` clears the destination array before assignment. Do not use `mapfile` to infer that a process-substitution producer succeeded: the consumer's result and the producer's status remain separate, as lesson 004 explains.

### 7. Byte counts and text characters require an encoding policy

```bash
export LC_ALL=C
printf '\303\251' > utf8.bin
IFS= read -r -N 2 bytes < utf8.bin
printf 'C-locale length=%s\n' "${#bytes}"
printf 'escaped=%q\n' "$bytes"
```
```output
C-locale length=2
escaped=$'\303\251'
```

The octal byte escapes produce hexadecimal C3 A9, which UTF-8 encodes as the single code point U+00E9, é. In the C locale the example counts two bytes. It does not ask the terminal to display the character or assume another locale is installed. `read -N 2` requests two characters under the selected locale and, unlike `-n`, does not stop early at its usual delimiter. Here both bytes are non-NUL and available, so the read succeeds.

A UTF-8 locale can make Bash length/slicing count multibyte characters differently. Neither counting mode is a grapheme-cluster editor, an encoding validator, or normalization. If a protocol is byte-defined, use byte-aware interfaces and document allowed bytes. If it is text-defined, choose and validate its encoding with a suitable text tool rather than assuming that successful shell input validated UTF-8.

### 8. A sentinel preserves trailing newlines, but producer status still matters

```bash
export LC_ALL=C
producer() {
    printf 'A\n\n'
    return "$1"
}
plain=$(producer 0)
printf 'plain bytes=%s\n' "${#plain}"
for requested_status in 0 7; do
    if captured=$(producer "$requested_status"; saved=$?; printf '.'; exit "$saved"); then
        captured=${captured%.}
        printf 'accepted bytes=%s value=%q\n' "${#captured}" "$captured"
    else
        saved=$?
        printf 'discarded producer status=%s\n' "$saved"
    fi
done
```
```output
plain bytes=1
accepted bytes=3 value=$'A\n\n'
discarded producer status=7
```

Command substitution normally strips every trailing newline. Appending one known non-newline byte stops that trimming at the sentinel. Removing exactly that final dot with `${captured%.}` restores the preceding bytes, even if the producer's own output also ended in dots. The saved status must be returned explicitly because a successful sentinel `printf` would otherwise mask a failed producer. `exit` ends the command-substitution subshell, not the parent.

This technique is for finite, NUL-free text under the controlled successful-sentinel-write conditions here. It cannot preserve NUL, bound memory, recover an interrupted capture, or turn partial failed output into accepted data. For streaming or arbitrary binary data, prefer files/descriptors and an explicit success protocol. Do not substitute `eval` for a decoder.

### 9. Getopts parses short options and consumes required values literally

```bash
parse_short() {
    local OPTIND=1 OPTARG option
    local verbose=no output=''
    while getopts ':vo:' option; do
        case $option in
            v) verbose=yes ;;
            o) output=$OPTARG ;;
            :) printf 'missing value for -%s\n' "$OPTARG" >&2; return 64 ;;
            \?) printf 'unknown option -%s\n' "$OPTARG" >&2; return 64 ;;
        esac
    done
    shift "$((OPTIND - 1))"
    printf 'verbose=%s output=<%s> operands=%s\n' "$verbose" "$output" "$#"
    local operand
    for operand in "$@"; do
        printf 'operand=<%s>\n' "$operand"
    done
}
parse_short -voresult -- '-input'
parse_short -o -- operand
parse_short file -v
if parse_short -o 2> diagnostic.txt; then
    printf 'unexpected acceptance\n'
else
    saved=$?
    printf 'rejected=%s\n' "$saved"
    /bin/cat diagnostic.txt
fi
```
```output
verbose=yes output=<result> operands=1
operand=<-input>
verbose=no output=<--> operands=1
operand=<operand>
verbose=no output=<> operands=2
operand=<file>
operand=<-v>
rejected=64
missing value for -o
```

The option string gives `-v` no value and `-o` a required value. The leading colon makes errors available through parser variables without automatic diagnostics. This extends lesson 005's parser: `-voresult` clusters `-v` with `-o` and its attached value; `-o --` consumes `--` *as the required value*. The delimiter has its option-ending role only when the parser is looking for another option, not while consuming a required option argument. A leading hyphen is therefore permitted in an output value here.

The first ordinary operand stops this short-option parser; `file -v` leaves both as operands. The function uses fresh local parser state for each call and returns 64 on an invalid option or missing value. Its authored policy accepts an empty output value, repeated `-v` has no additional effect, and repeated `-o` uses the last value. It accepts any number of operands. None of those application policies is supplied automatically by `getopts`. The builtin does not implement a general GNU long-option parser. See [GNU's getopts contract](https://www.gnu.org/software/bash/manual/html_node/Bourne-Shell-Builtins.html).

### 10. A small long-option parser needs a written contract

This interface accepts `--quiet`, and at most one `--label VALUE` or `--label=VALUE`. Empty label values are allowed. Required values may begin with a hyphen; `--label --` uses `--` as the label. There are no abbreviations, short aliases, or combined flags. Parsing stops at the first ordinary operand or consumes `--` and stops. At least one operand is required. Repeated `--quiet` is harmless; a duplicate label is an error even if its value is unchanged. Errors return 64 with diagnostics and no accepted-result output.

```bash
parse_long() {
    local quiet=no label='' label_seen=no operand
    local -a operands
    while (( $# > 0 )); do
        case $1 in
            --quiet) quiet=yes; shift ;;
            --label|--label=*)
                if [[ $label_seen == yes ]]; then
                    printf 'duplicate --label\n' >&2
                    return 64
                fi
                label_seen=yes
                if [[ $1 == --label ]]; then
                    if (( $# < 2 )); then
                        printf 'missing --label value\n' >&2
                        return 64
                    fi
                    label=$2
                    shift 2
                else
                    label=${1#--label=}
                    shift
                fi
                ;;
            --) shift; break ;;
            -*) printf 'unknown option: %s\n' "$1" >&2; return 64 ;;
            *) break ;;
        esac
    done
    if (( $# == 0 )); then
        printf 'at least one operand required\n' >&2
        return 64
    fi
    operands=("$@")
    printf 'quiet=%s label-seen=%s label=<%s> operands=%s\n' \
        "$quiet" "$label_seen" "$label" "${#operands[@]}"
    for operand in "${operands[@]}"; do
        printf 'operand=<%s>\n' "$operand"
    done
}
parse_long --quiet --label='two words' -- '-n' ''
parse_long --label= file --quiet
parse_long --label -- item
if parse_long --label=one --label=two file > rejected.stdout 2> diagnostic.txt; then
    printf 'unexpected acceptance\n'
else
    saved=$?
    printf 'rejected=%s\n' "$saved"
    if [[ ! -s rejected.stdout ]]; then
        printf 'no accepted output published\n'
    fi
    /bin/cat diagnostic.txt
fi
```
```output
quiet=yes label-seen=yes label=<two words> operands=2
operand=<-n>
operand=<>
quiet=no label-seen=yes label=<> operands=2
operand=<file>
operand=<--quiet>
quiet=no label-seen=yes label=<--> operands=1
operand=<item>
rejected=64
no accepted output published
duplicate --label
```

`case` distinguishes the exact token `--label` from the pattern `--label=*`. The prefix removal extracts everything after the first fixed `--label=` prefix, including any later equals signs. `label_seen` distinguishes “absent” from “present with an empty value.” Each accepted option consumes one or two positional arguments, so the remaining count decreases; `break` leaves a finite suffix to be validated as operands. Count checks occur before reading a required `$2` or shifting two places.

The array assignment preserves the untouched operand boundaries. A real wrapper would pass them to a known target using `"${operands[@]}"` and that target's documented option-termination policy. It would not join them into a string or invoke a second shell parse. A quoted `--label=*` string supplied as data does not request filename expansion here. Conversely, this parser's exact patterns deliberately reject unknown option spellings before the operand boundary.

Printing `operand=<...>` is a teaching display, not a lossless interchange format for arbitrary operands containing newlines or angle brackets. The array retains those boundaries internally, but a subsequent reader of this display cannot infer them reliably. Choose a real output protocol if another program must reconstruct the list.

## Exercises

1. Predict the values produced by `IFS=: read -r first second rest` from the newline-terminated record `a::b:c`. Explain why the last variable differs from simply the third field.
2. Why do spaces, tabs, and colons in `IFS` not all have identical empty-field behavior? Give the correct interface for preserving an entire line of NUL-free text without trimming.
3. Compare a zero-byte file, a one-newline file, and a file containing `x` with no newline under example 2's policy. Give each record count and the last value, if any.
4. A text protocol requires CRLF terminators. Why is blindly removing every carriage return wrong? Explain where a framing CR belongs and which malformed cases must be specified by the protocol.
5. Trace the four bytes a, NUL, b, newline through ordinary `read`. Contrast a NUL-delimited read of the same file and explain why the remaining bytes do not automatically form a valid second record.
6. Specify a NUL-delimited stream representing `a b`, an empty string, and a string containing x, newline, y. Count the bytes under ASCII and identify exactly where delimiters occur.
7. A NUL stream contains `good`, NUL, `broken`, then EOF. Compare the plain loop in example 4, the staged check in example 5, and a consumer allowed to process an unterminated final record. Which one meets a strict complete-framing contract?
8. Why can an empty value from a successful `read -d ''` be a real record, while an empty value from a failed EOF read is not an extra record? Explain why testing only the variable's length loses information.
9. Does successful `mapfile -d '' -t items` prove producer success, final delimiter termination, bounded memory, or valid UTF-8? Explain each answer and propose what evidence is missing.
10. Under `LC_ALL=C`, how many bytes are octal `303 251`, and what Unicode code point do they encode in UTF-8? Why is counting Unicode code points still different from counting visible cursor positions?
11. A producer prints `x`, three newline bytes, and returns 9. Explain plain substitution, sentinel capture with no saved status, and the status-preserving sentinel pattern. Which text may the caller accept under a “producer must succeed” contract?
12. Apply the short parser's contract to `-voresult -- -f`, `-o -- file`, and `file -v`. Explain option/value/operand boundaries and why `--` has different roles.
13. Extend the long-parser reasoning to `--label=a=b file`, `--label '' file`, `--label`, `--qui file`, and `-- --quiet`. State success/error and resulting values without running it.
14. A developer deletes `label_seen` and tests `[[ -n $label ]]` to detect duplicates. Give a counterexample, repair it, and name the earlier lesson's distinction this error violates.
15. A wrapper stores its parsed operands using `joined="$*"` and later executes `tool $joined`. Give two different original argument lists that become indistinguishable, and describe a second corruption caused by filename expansion.
16. Design four additional parser tests beyond the printed long-parser calls. Include malformed input, a boundary between option and operand interpretation, and a value that looks like shell source. Specify stdout/stderr/status expectations and the enforcement limits of the parser.

## Worked solutions

1. `first=a`, `second` empty, and `rest=b:c`. The adjacent non-whitespace colons create an empty middle field. With only three destination names, the final name receives the remaining fields and their intervening delimiter, rather than silently dropping c.
2. IFS whitespace trims edges and collapses runs under that convention; a non-whitespace delimiter can separate empty fields. Use `IFS= read -r line`: empty IFS suppresses field splitting/trimming and `-r` disables backslash processing. This still removes the chosen record delimiter and cannot preserve embedded NUL. It is not a general CSV or binary reader.
3. Empty file: zero records, no last record. One newline: one record whose value is empty. Bare x: one record with value x because the explicit tail policy admits the nonempty assignment despite the read's EOF status. A strict newline-terminated protocol would reject or omit that final x instead, so the policy must be stated.
4. CR is the byte immediately before LF in a CRLF delimiter. A CR elsewhere may be data; globally deleting it changes the payload. Specify whether lone LF, lone CR, and an EOF tail are errors or accepted variants. Once the format has identified its delimiter, remove that framing CR, for example with `${line%$'\r'}` on a line whose ending has been validated. The suffix operation alone does not prove that CR was present.
5. Ordinary line reading skips NUL, consumes newline, and assigns ab. A NUL-delimited read instead succeeds with a, leaving b and newline unread. Those remaining bytes lack another NUL, so a subsequent read reaches EOF with a nonempty unterminated tail containing b and newline. A strict NUL-record consumer must reject that tail rather than call the newline its delimiter.
6. The stream is a, space, b, NUL, NUL, x, newline, y, NUL: nine bytes. The delimiters are bytes four, five, and nine using one-based byte positions. The second delimiter immediately after the first completes an empty record; the embedded newline in the third record is data.
7. The plain loop processes good and omits broken; it does not detect invalid final framing. The staged check rejects with no accepted-result output under its regular-file/no-I/O-error precondition. The permissive consumer would admit two records, explicitly changing the language. Only the rejecting staged policy meets the specified strict framing requirement among these three, and a production implementation additionally needs real I/O and resource-error handling.
8. Success means the NUL delimiter was consumed even when zero payload bytes preceded it. EOF failure with zero payload means no new delimiter was consumed and no new record exists. The status and the value together carry the relevant information; value length alone conflates an empty record with no record.
9. None follows. The consumer's status does not report a process-substitution producer's status; collect that separately. Mapfile accepts an unterminated final item; validate framing if required. Arrays store data in memory, so impose record and byte limits or use a streaming design. Reading bytes into shell strings does not validate an encoding; use an actual decoder with an explicit malformed-input policy. Shell NUL limitations still apply.
10. They are two bytes, hexadecimal C3 A9, encoding U+00E9, é. Under C these are counted as two byte-sized characters in the example. A visible grapheme can involve a base character plus combining code points or a more complex sequence; display width can differ as well. Neither byte length nor code-point count automatically equals terminal cursor columns.
11. Plain substitution keeps only x and has the producer's failing status when used in a simple assignment. Adding a dot without saving/returning the producer status makes the later successful printf report success, potentially accepting failed output. The taught pattern preserves the newline bytes behind the sentinel but returns status 9, so the caller discards the captured output. None may be accepted as a successful result under the stated contract.
12. First: verbose yes, output result, sole operand -f after the consumed separator. Second: verbose no, output `--`, sole operand file because a required value consumes the next token literally. Third: parsing stops at file, leaving both file and -v as operands and verbose no. `--` is an option terminator only at a point where the parser is selecting the next option.
13. `--label=a=b file` succeeds with label `a=b` and one operand file. `--label '' file` succeeds with a present-empty label. Bare `--label` fails with missing-value diagnostic and status 64. `--qui file` fails as an unknown option because abbreviations are not supported. `-- --quiet` succeeds with no label, quiet no, and one literal operand `--quiet`.
14. `--label= --label=second file` defeats the nonempty-value test because the first accepted label is empty. Preserve a separate seen flag, or another explicit setness representation, so “present” and “nonempty” remain different. This is lesson 009's three-state configuration distinction applied to parser state.
15. With default space joining, the two-element list `('a b' 'c')` and the three-element list `('a' 'b' 'c')` both become `a b c`; empty arguments can disappear too. Later unquoted expansion splits again and can turn a literal asterisk into existing filenames. Store `operands=("$@")` and forward `"${operands[@]}"` without joining or `eval`, applying the target's own option contract separately.
16. One suitable set: bare `--label` returns 64 with only `missing --label value` on stderr; bare `--` returns 64 with only `at least one operand required`; `file --unknown` succeeds and displays two operands because parsing stopped at file; `--label '$(printf changed)' file` succeeds with that exact literal label, status zero, and empty stderr. Confirm no unexpected file/output side effect from the apparent source text. These tests check this parser's contract and boundary preservation; they do not prove the eventual target operation is authorized or safe under all inputs.

## Checkpoint

Before accepting data, write down its encoding, delimiter, empty-record meaning, EOF policy, size limits, and producer-success requirement. Before forwarding argv, specify accepted options, required values, duplicate handling, stopping rules, and operand count. Derive the exact list instead of judging its printed appearance. Then test empty values, embedded newlines, backslashes, leading hyphens, missing delimiters, duplicate options, and failed producers. Explain separately which checks establish syntax, successful execution, and permission to perform a real operation.

## Primary references

GNU's [Bash builtins](https://www.gnu.org/software/bash/manual/html_node/Bash-Builtins.html), [word splitting](https://www.gnu.org/software/bash/manual/html_node/Word-Splitting.html), [command substitution](https://www.gnu.org/software/bash/manual/html_node/Command-Substitution.html), and [getopts](https://www.gnu.org/software/bash/manual/html_node/Bourne-Shell-Builtins.html) document the shell interfaces. Local Bash 5.2 `help read`, `help mapfile`, and `help getopts` were inspected and every displayed example was executed independently. These observations establish the stated Bash/locale cases, not portability to every shell, transport, or text encoding.
