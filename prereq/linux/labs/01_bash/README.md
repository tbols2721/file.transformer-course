# Bash lab 01 — Audit records across a strict data boundary

This lab turns lessons [001](../../lessons/01_bash/001_shell_commands_and_argument_vectors.md)–[006](../../lessons/01_bash/006_robust_scripts_and_failure_design.md) into a small executable tool. [record_audit.sh](record_audit.sh) reads a bounded tab-separated file or standard input, validates every record, and prints a summary only after the complete input and its reader have succeeded. It changes no input files, creates no temporary files, and needs no root or network access. It uses Bash 5.2 and GNU `/bin/cat` on Linux.

The implementation is accompanied by an [independent Python contract checker](../../tools/check_bash_lab.py), an actual test record (not included in this public edition), and an execution report (not included in public edition). Passing these checks establishes this declared lab contract on the recorded runtime, not universal shell correctness or completion of Linux training.

## Prerequisites and learning goals

Before using the implementation as an answer, explain argv versus source, quoted expansion, stdout versus status, functions and dynamic scope, descriptor redirection, and pipeline status capture. The next step is to combine them: write a contract precise enough that another implementation can disagree with your program, validate data before arithmetic, and separate tentative computation from publishing an accepted result.

A **TSV** record separates fields with tab bytes. The delimiter is one byte, not a decorative amount of horizontal whitespace. A **grammar** specifies which byte sequences are accepted. An **invariant** is a property that must hold at a particular stage or through repeated operations. Here the main invariant is: the aggregate includes exactly the fully validated records processed so far, and no summary is externally visible yet.

## Exact interface

Invoke `record_audit.sh --help`, `record_audit.sh FILE`, or `record_audit.sh -- FILE`. There must be exactly one file argument except for the standalone help form. A filename containing spaces remains one quoted argument. Use `--` before a filename beginning with `-`. A file named `--help` is accessible as `-- --help`; a file literally named `-` is accessible as `./-`. The bare argument `-`, including after `--`, selects standard input.

Named input must resolve to a regular file; symbolic links to regular files are allowed. FIFOs and devices can instead be supplied through standard input by a caller that manages their lifetime. The named file is opened read-only. The program does not claim that an untrusted party cannot replace a pathname between its type check and open, or change a file while it is being read. Treat the source as stable while auditing it; a pathname check is not a privileged filesystem security boundary.

| Item | Accepted form |
| --- | --- |
| Header | Exactly the 15 bytes `id`, tab, `status`, tab, `bytes`, followed by a newline before any records |
| Number of records | 1 through 10,000 |
| Identifier | 1–32 ASCII bytes; first is a letter or digit; remaining bytes are letters, digits, `_`, `.`, or `-` |
| Status | Exactly `ok` or `fail`, case-sensitive |
| Byte-count field | 1–9 ASCII decimal digits; leading zeros allowed; numerical value 0 through 999,999,999 |
| Record separators | Newline bytes; a final record without a terminating newline is accepted |
| Field separators | Exactly two tab bytes per record; no empty field or extra field |
| Record size | At most 47 bytes, excluding its newline |
| Whole input size | At most 480,016 bytes |
| Rejected bytes | NUL, carriage return, and any other byte not admitted by the grammar |

Carriage return is often abbreviated **CR**; CRLF is a carriage return followed by newline. CRLF is rejected, not silently normalized. A byte-order mark is not part of this header. Repeated identifiers are accepted and counted as separate records: uniqueness checking is not part of this constant-state contract.

The largest record has 32 identifier bytes + 2 tabs + 4 status bytes + 9 decimal bytes = 47 bytes. Ten thousand such records with newlines plus the 16-byte newline-terminated header gives 480,016 bytes. The largest aggregate is 10,000 × 999,999,999 = 9,999,999,990,000. The implementation checks that its Bash arithmetic represents that product before consuming input. It compares the computed value to a literal string, so two overflowing arithmetic operands cannot accidentally validate each other.

## Output and status

On success, stdout contains four newline-terminated lines in this order: `records=COUNT`, `ok=COUNT`, `fail=COUNT`, and `bytes=TOTAL`. Both `ok` and `fail` rows contribute their byte counts. For the delivered [sample.tsv](sample.tsv), the exact summary is:

```text
records=3
ok=2
fail=1
bytes=17
```

| Status | Contract |
| ---: | --- |
| 0 | Successful audit or successful help output |
| 64 | Invalid invocation or unknown option |
| 65 | Malformed input or exceeded protocol bound |
| 74 | Handled open, I/O, producer-completion, or arithmetic-runtime failure |

These are this CLI's chosen meanings, not a promise that all Unix commands use these numbers. On a handled audit failure, stdout is empty and diagnostics go to stderr. If the parser and input reader both fail, the parser's nonzero status takes precedence: rejecting a stream early may cause the reader to receive a broken-pipe signal. The reader's diagnostics remain visible. A real source read error that also leaves malformed partial data therefore may return 65; it is still rejected with no summary. If the parser succeeds but its reader fails, the result is rejected with 74.

External termination by a signal is outside these handled status categories. A failed output destination can receive part of an already validated summary before reporting a write error; output atomicity is not claimed. The publication guarantee is that invalid or incompletely read input never yields a successful summary.

## Run and verify

Run these commands from the repository root:

```console
linux/labs/01_bash/record_audit.sh linux/labs/01_bash/sample.tsv
python3 -B linux/tools/check_bash_lab.py
python3 -B linux/tools/check_bash_lab.py --check
```

The canonical Linux-course record uses system Python 3.12.3, independently of the adjacent AI course virtual environment. The earlier successful Python 3.14.8 record is preserved as results_python314.json (not included in this public edition). Exact provenance checks intentionally distinguish those interpreters. The checker also invokes the script by absolute pathname from a separate temporary directory. It uses Python's standard library, not an installed test framework. For a separately saved observed record, use `--output /tmp/bash-audit-results.json` and later `--check /tmp/bash-audit-results.json`. Preserve delivered evidence when investigating a mismatch; do not replace it solely to make a check green.

To supply standard input, redirect an already complete file with `record_audit.sh - < sample.tsv`. If a caller constructs input with a pipeline, the caller must inspect that upstream producer's status as taught in lesson 004. The CLI can observe its own reader's completion, not the exit status of an unrelated process on the other side of inherited stdin.

## Walk through the implementation

### 1. Parse options without reparsing data

`main` recognizes standalone help, an optional `--`, and exactly one source argument. It never assembles shell program text from a filename. Quoted descriptor and argument expansions preserve filenames containing spaces, tabs, newlines, quotes, asterisks, or apparent `$(...)` syntax. A program argument and a shell program are different representations.

`exec {input_fd}< ...` opens a named file read-only and stores the allocated descriptor number. For stdin, descriptor duplication preserves the same input connection. The source descriptor is explicitly closed after collection. The script does not use `eval`, `bash -c`, or input-derived variable names.

### 2. Read bounded chunks without silently discarding NUL

A usual `read -r line` can silently skip NUL bytes in Bash. That would transform invalid input before validation. This parser instead uses `IFS= read -r -d '' -n 4096 chunk` under `LC_ALL=C`. The empty `-d` delimiter means NUL; `-n` stops after at most 4096 bytes or at that delimiter.

A successful read with fewer than 4096 bytes means it encountered NUL and the input is rejected. A successful full chunk can be followed by a zero-length successful read if the next byte is NUL, which is also rejected. EOF returns nonzero and can still supply a final partial chunk. Boundary tests cover NUL immediately before, at, and after chunk boundaries, and EOF exactly at 4096 and 8192 bytes.

The pending string contains at most a bounded chunk plus a bounded unfinished line. Complete newline-delimited lines are removed and processed. Any remaining unfinished record longer than 47 bytes is rejected. This keeps the application's parsing state bounded independently of record count; it is a source-structure argument, not a measured peak-memory result. The shell, `cat`, and kernel also use their own bounded implementation buffers.

### 3. Preserve empty fields until the grammar rejects them

Splitting with default whitespace rules would collapse adjacent tabs and discard some empty fields. Instead, parameter expansion separates the prefix before the first tab, then the prefix before the next, retaining empty strings. A remaining tab is an extra field. Only after these boundary checks are identifier, status, and decimal text validated.

### 4. Validate syntax and range before arithmetic

The decimal field must match 1–9 ASCII digits. Only then does `10#` request base-ten arithmetic. A literal string such as `08` is decimal eight; an arithmetic expression such as `1+2`, an array-subscript payload, a sign, whitespace, or ten digits is invalid data. Bash arithmetic can recursively interpret variable contents as expressions, so quoting alone is not a substitute for this lexical gate.

After a row passes all checks, increment the record count, enforce its maximum, add its byte value, and update the status count. With the bounded count and field value, the proved aggregate maximum fits the checked runtime. No input text becomes an expression before validation.

### 5. Validate the reader before publishing

Bash's `read` status one does not by itself distinguish clean EOF from every read failure. GNU `cat` therefore reads the opened source and feeds the parser through a pipe. `collect_checked` immediately copies both `PIPESTATUS` entries. The parser's provisional summary is captured inside command substitution, where it cannot yet reach the caller's stdout.

Only a successful parser and a successful reader permit `main` to print that small summary. A test injects a source stage that emits valid input and then returns nine: the parser would accept the bytes, but the publication gate rejects the result. Another test supplies an actual directory descriptor as stdin and observes GNU `cat`'s read error. These test different parts of the failure model.

This arrangement checks the CLI's source reader, not the history or authenticity of its data. An upstream program can write syntactically valid records and then fail; when invoked through stdin, observing that program remains the caller's responsibility. An open stream that never reaches a bound or EOF can wait indefinitely; the caller owns cancellation and deadlines.

## Checks, controls, and what they mean

The independent oracle operates on whole Python byte strings, splits exact byte delimiters, validates ASCII regular expressions, and sums Python integers. It does not call Bash or duplicate the production chunk-reader algorithm. Its whole-input storage is acceptable in a small test fixture; it is not evidence about the production parser's memory use.

Valid fixtures include zero, leading zeros, duplicate identifiers, the maximum identifier, the full 10,000-record maximum-total input, exact chunk-boundary EOF, seeded varied examples, and an unterminated last line. Rejected fixtures cover empty/extra columns, CRLF, NUL, invalid encodings, control bytes, numeric expressions, injection text, and every declared size/count boundary. File tests cover hostile names and verify original content, mode, and modification time remain unchanged.

One intentionally wrong control evaluates a fixed arithmetic-injection string in an owned temporary directory. It creates a marker there. The correct CLI rejects the same bytes and leaves no marker. This shows the detector can observe that named defect; it is not a general proof against every shell vulnerability. The control never receives user-supplied code and has no effects outside its disposable fixture directory.

## Exercises

1. Derive the maximum line size, input size, and numeric total from the field grammar. Identify which maximum depends on the longer status word.
2. Explain why `IFS=$'\t' read ...` is insufficient for detecting every adjacent empty TSV field.
3. Predict how `000000009`, `08`, `1+2`, `-1`, and `1000000000` are classified, including their values when accepted.
4. Explain why a final nonempty line without a newline is valid but one additional empty newline-delimited record is invalid.
5. Trace NUL at byte offset 4096, using zero-based offsets. Why is checking only the first chunk insufficient?
6. Identify where a malformed final record could otherwise cause a partial result to be published. State the invariant that prevents it here.
7. Distinguish the actual directory-read failure test from the injected valid-prefix-then-failure test. What does each prove, and what does neither prove?
8. Explain how a caller must handle `producer | record_audit.sh -` when producer completion matters. What cannot the audit script learn from EOF alone?
9. Modify a personal disposable copy to remove the decimal lexical gate. Predict the risk before running only the supplied owned control. Do not use external or user-supplied payloads.
10. Propose adding identifier uniqueness. Explain how that changes the constant-state requirement and why it must be a protocol change rather than a hidden assumption.

## Worked solutions

1. A maximal row is 32 + 1 + 4 + 1 + 9 = 47 bytes; `fail` supplies the four-byte status. Add one newline per row, multiply by 10,000, and add the 16-byte header to obtain 480,016. Summing 10,000 values bounded by 999,999,999 yields 9,999,999,990,000.
2. Tab is IFS whitespace, and whitespace field splitting can collapse runs and trim fields. Distinct malformed TSV byte sequences can therefore become the same apparent fields. Exact delimiter slicing retains empty values for explicit rejection.
3. Nine-digit `000000009` is nine, and two-digit `08` is eight in explicitly selected base ten. The expression and sign violate the digit-only grammar. `1000000000` is ten digits and violates the length bound.
4. EOF closes the final nonempty record by policy. A further newline after a newline-terminated last row represents an extra empty record, which lacks required fields. EOF policy is not blanket permission to ignore blank lines.
5. The first 4096-byte read can be full and successful without including the NUL at the next offset. The following read stops immediately at NUL, succeeds with an empty chunk, and is rejected. The loop must validate every chunk, including a zero-length successful read.
6. Printing totals as rows are processed would expose provisional data before discovering a bad final row. Here aggregation stays internal, the parser's final summary is captured, and publication requires successful parsing and source-reader completion. Invalid input never reaches the public summary print.
7. A directory descriptor produces an actual kernel read error reported by `cat`; it checks rejection and diagnostic handling. The injected producer emits valid bytes then fails; it checks that parser success alone does not authorize publication. Neither is a physical disk-fault campaign or a proof about all hardware failures.
8. The caller should immediately capture the pipeline's full status vector or an appropriate `pipefail` result, and avoid promoting output when a required stage fails. EOF describes closure of the byte stream, not the producer's business-level success or exit status.
9. Arithmetic can interpret a variable's text recursively, including an array-subscript expression containing command substitution. The supplied negative control demonstrates creation of its owned marker. Retain lexical validation and explicit base conversion in the accepted implementation.
10. Detecting arbitrary repeated identifiers requires remembering earlier identifiers or using external storage. That state grows with the number of distinct records. The present contract intentionally counts duplicates; a uniqueness feature needs new resource bounds, tests, and documentation.

## Checkpoint and limits

Explain why both **all bytes valid** and **reader completed successfully** are required, and point to the code enforcing each. Reproduce the checker and exact saved-record comparison from outside the repository. Then implement a small alternative parser against the same independent fixtures without changing the contract to fit your result.

The trusted components are Bash, GNU `cat`, the ordinary user execution environment, and the operating system. This is not a sandbox for malicious startup configuration or compromised executables. It performs no authorization, authenticity checking, cryptographic integrity verification of incoming records, filesystem race prevention, or general binary-file analysis. Its ASCII grammar deliberately rejects binary content rather than interpreting it. No performance, arbitrary-input security, or whole-course completion claim is made.
