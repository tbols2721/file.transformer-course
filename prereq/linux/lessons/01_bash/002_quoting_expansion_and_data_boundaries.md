# 002 — Quoting, expansion, and data boundaries

## Prerequisites

Complete [001 — Shell commands and argument vectors](001_shell_commands_and_argument_vectors.md). You should distinguish Bash source from argument strings, read a variable expansion, and explain why an exported value is copied to a child.

Use a separate empty disposable directory for every example. Each Bash block is standalone under a clean Bash 5.2 environment, ends successfully, and has an exact following output block. The examples create only a few named files in their working directory. An experienced reader can first predict the argument counts in examples 2–6 and the bytes in examples 8–9, then study whichever rules were surprising.

## Learning goals

You will trace Bash's expansion stages, preserve empty and whitespace-containing arguments, distinguish an argument list from a joined string, and explain why a newline is data rather than an automatic record boundary in argv. You will recognize when quotation prevents splitting, when a program can still interpret an argument as an option or format, and why using `eval` changes the trust boundary.

## Mental model

Bash parses program text before most expansions occur. Parsing identifies commands, operators, and quoted regions. Expansion then replaces or multiplies words according to their context. Ordinary command-argument expansion proceeds through these stages:

1. **Brace expansion** creates alternatives written directly in source, such as `{red,blue}` or `{1..3}`.
2. **Tilde expansion** can replace an unquoted leading `~` with a home-directory path. Parameter expansion, arithmetic expansion, and command substitution also occur in this stage, processed left to right. A **parameter** is a named variable or a special value such as `$1` or `$?`. Arithmetic expansion computes an integer expression. Command substitution captures a command's standard output.
3. **Word splitting** can divide the results of unquoted parameter expansion, command substitution, and arithmetic expansion into multiple fields.
4. **Filename expansion**, also called **globbing**, can replace unquoted patterns with matching pathnames.
5. **Quote removal** removes syntax quote characters present in the original source.

Process substitution is another expansion available on Linux; it supplies a file-like connection to a command. It is outside this lesson's executable subset. Naming the stage does not make a pipe, a substitution, or a file connection interchangeable.

Not every context applies every stage. Assignment values and the conditional syntax taught in lesson 003 have different rules from ordinary arguments. Double quotes suppress ordinary word splitting and filename expansion, while still allowing parameter expansion, command substitution, and arithmetic expansion. Single quotes preserve every enclosed character literally; a single quote cannot itself occur inside one single-quoted region.

**Expansion is not a second general parse of Bash source.** A semicolon or quote character that arrives from a variable is usually data, not newly recognized syntax. However, unquoted expansion can still split data into fields and expand filename patterns. `eval` explicitly concatenates its arguments and reparses the result as commands. That extra parsing is precisely why using `eval` to “fix quoting” can turn untrusted data into code.

## Speaking the language

| Form | Spoken reading | Effect |
| --- | --- | --- |
| `'literal $name'` | “Literal dollar name” | Suppresses expansion within these quotes |
| `"$name"` | “Expand name while preserving one argument” | Retains spaces, newlines, and an empty value |
| `\$name` | “Escaped dollar sign” | The dollar loses its expansion role here |
| `"$@"` | “Each positional argument separately, quoted” | Preserves the list, including empty elements |
| `"$*"` | “All positional arguments joined” | Produces one string, joined by the first `IFS` character |
| `"${items[@]}"` | “Each array element separately, quoted” | Preserves an indexed array's argument boundaries |
| `$(command)` | “Command substitution” | Captures stdout and removes all trailing newline bytes |
| `$'a\nb'` | “ANSI-C quoted a newline b” | Bash decodes the escape into a real newline byte |
| `*.txt` | “A filename pattern ending in dot text” | Unquoted, matches existing names under the current glob rules |

`IFS` is the **internal field separator** variable. By default it contains space, tab, and newline. With that default, unquoted expansion splits on these whitespace characters, collapsing runs and discarding leading/trailing separator whitespace. Non-whitespace `IFS` delimiters have different empty-field behavior; do not generalize the whitespace example into a complete delimiter parser. Quoting the expansion avoids this splitting entirely. `IFS` also affects `read`, which lesson 003 covers.

An **indexed array** stores a sequence of individually addressable values. `items=('first' 'two words')` assigns two elements; `${items[0]}` selects the first. Array elements are shell strings, not argv until a command expansion turns them into arguments. Unlike a space-separated “command string,” an array can retain empty elements and embedded spaces without inventing a parsing convention.

`set -- ...` replaces this shell's positional parameters with the supplied arguments. `--` ends `set`'s option processing. `${#value}` gives a string's length in characters; with `LC_ALL=C` and the ASCII bytes used here, these are also byte counts. **Locale** settings control character interpretation and sorting; `LC_ALL=C` selects the simple deterministic convention used by these examples.

## Translation practice

1. Translate `printf '%s\n' "$value"` into the format argument and exactly one data argument, even when the value is empty.
2. Explain why expanding a variable containing `a; b` does not normally introduce a command-separating semicolon, yet leaving it unquoted can still change argv.
3. Give the difference between preserving three array elements and joining their visible text with spaces.
4. Predict which bytes survive when command substitution receives `first`, a newline, `second`, and two trailing newlines.

## Worked examples

### 1. Three ways to protect a dollar sign

```bash
label='two words'
printf '<%s>\n' '$label' "$label" \$label
```
```output
<$label>
<two words>
<$label>
```

The second data argument expands the variable; the first and third contain a literal dollar sign. Quotes and a backslash can have different source spelling while producing identical argument bytes.

### 2. Unquoted expansion changes argument count

```bash
text='red blue'
set -- $text
printf 'unquoted count=%s\n' "$#"
printf '<%s>\n' "$@"
set -- "$text"
printf 'quoted count=%s\n' "$#"
printf '<%s>\n' "$@"
```
```output
unquoted count=2
<red>
<blue>
quoted count=1
<red blue>
```

`"$@"` is a deliberate exception to “double quotes produce one argument”: when used as its own word, it produces one argument per positional parameter. That preserves the boundaries already established. With no positional parameters, this standalone expansion produces no arguments at all.

### 3. Glob syntax asks the filesystem for names

```bash
export LC_ALL=C
printf '' > alpha.txt
printf '' > beta.txt
printf '' > .hidden.txt
printf '<%s>\n' *.txt '*.txt'
```
```output
<alpha.txt>
<beta.txt>
<*.txt>
```

The unquoted `*.txt` becomes two sorted filenames in this directory. Under the default settings used here, a leading dot must be explicitly matched, so `.hidden.txt` is omitted. The quoted pattern remains a literal string. A glob does not match file contents and need not name only regular files: a matching directory name would also participate.

### 4. A nonmatching glob is not automatically an empty list

```bash
set -- *.absent
printf 'default count=%s value=<%s>\n' "$#" "$1"
shopt -s nullglob
set -- *.absent
printf 'nullglob count=%s\n' "$#"
```
```output
default count=1 value=<*.absent>
nullglob count=0
```

`shopt` changes Bash-specific behavior; `-s nullglob` enables removal of nonmatching patterns. Another option, `failglob`, makes a nonmatch an expansion error instead. These examples start in separate clean shells, so enabling an option in one does not affect another. A robust script chooses and documents its glob behavior rather than assuming every pattern matched.

### 5. Preserve a list or deliberately join it

```bash
IFS=:
set -- 'red blue' '' '*.cfg'
printf 'count=%s\n' "$#"
printf 'separate=<%s>\n' "$@"
printf 'joined=<%s>\n' "$*"
set --
/bin/bash --noprofile --norc -c 'printf "empty list count=%s\n" "$#"' demo "$@"
```
```output
count=3
separate=<red blue>
separate=<>
separate=<*.cfg>
joined=<red blue::*.cfg>
empty list count=0
```

`"$*"` joins with a colon here because it is the first character of `IFS`. This loses boundary information if the original strings can themselves contain colons. The child count demonstrates the empty-list case without relying on `printf`'s behavior when its format has missing arguments.

### 6. Build argv as an array

```bash
arguments=('two words' '' '*.txt')
/bin/bash --noprofile --norc -c 'printf "count=%s\n" "$#"; printf "arg=<%s>\n" "$@"' inspect "${arguments[@]}"
```
```output
count=3
arg=<two words>
arg=<>
arg=<*.txt>
```

The outer array expansion supplies three arguments. Neither shell splits the first argument or expands the asterisk in the third. To execute a command with assembled data, prefer a known command name followed by `"${arguments[@]}"` over a string to be reparsed. Arrays are a Bash feature; they are not available in every shell called `sh`.

### 7. Assignment values are not ordinary command arguments

```bash
value='a b *'
copy=$value
printf 'copy=<%s>\n' "$copy"
```
```output
copy=<a b *>
```

The assignment context does not perform word splitting or filename expansion on this value. Nevertheless, quoting it when later used as an ordinary command argument matters. Quoting assignments consistently is also a useful habit when moving expressions into other contexts; do not justify unquoted command arguments by pointing to this assignment example.

### 8. Command substitution removes trailing newlines

```bash
export LC_ALL=C
value=$(printf 'first\nsecond\n\n')
printf '<%s>\n' "$value"
printf 'bytes=%s\n' "${#value}"
```
```output
<first
second>
bytes=12
```

Command substitution executes its commands in a subshell environment, which starts with a copy of the current shell state, including unexported variables. This differs from launching a fresh external `/bin/bash`, which receives exported environment entries. Changes made inside the substitution do not assign back into the calling shell.

The embedded newline survives; both trailing newlines disappear. Quoting `"$(command)"` suppresses later splitting, but it does not disable this newline removal. The assignment context above already preserves the captured value against splitting. If exact arbitrary bytes matter, use files or streams with an explicit record protocol instead of treating command substitution as a lossless binary container. Bash variables cannot preserve NUL bytes as ordinary string content.

### 9. A newline byte differs from a backslash followed by n

```bash
export LC_ALL=C
literal='a\nb'
actual=$'a\nb'
printf 'lengths=%s,%s\n' "${#literal}" "${#actual}"
printf 'literal=%s\n' "$literal"
printf 'actual=<%s>\n' "$actual"
```
```output
lengths=4,3
literal=a\nb
actual=<a
b>
```

`%s` copies its string argument; it does not decode `\n` in that data argument. Bash's `$'...'` syntax decoded the second value before `printf` received it. Similarly, quoting filenames preserves newline bytes inside them; it does not make a line-based listing a reliable serialization of filenames.

### 10. Brace expansion occurs before variable expansion

```bash
last=3
printf '<%s>\n' {1..3} {1..$last}
```
```output
<1>
<2>
<3>
<{1..3}>
```

The first source word is a brace sequence. The second is not a valid numeric sequence at the brace-expansion stage; later parameter expansion inserts `3`, but Bash does not go back and repeat brace expansion. For a variable-dependent repetition count, use a loop with explicit arithmetic rather than `eval`.

### 11. Data containing shell syntax stays data

```bash
payload='$(printf unexpected); *.txt "quoted"'
tool=printf
"$tool" '%s\n' "$payload"
```
```output
$(printf unexpected); *.txt "quoted"
```

The variable `tool` chooses a command name; here its value is the fixed builtin name `printf`. The payload remains one data argument: the apparent substitution and semicolon are not executed. Feeding this payload to `eval` or `bash -c` would cross into command parsing. Quoting a command name does not authorize it: if an untrusted source can select arbitrary executables, preserving argv alone is not a security policy.

### 12. Programs have their own option and format rules

```bash
printf 'stored data\n' > ./-n
/bin/cat -- ./-n
printf '%s\n' '-n' '%s%s'
```
```output
stored data
-n
%s%s
```

`./-n` is a pathname in the current directory. GNU `cat` recognizes `--` as the end of its options; the `./` prefix also keeps the pathname from starting with `-`. Quotes solve shell splitting, not every program's option parsing. The fixed `printf` format makes `%s%s` ordinary data rather than two format directives. Check a program's documented interface before assuming it recognizes `--`.

## Exercises

1. Predict the argument count for `set -- "$missing"` when `missing` is unset in the default shell, and compare it with `set -- $missing`. Do not enable `nounset` for this question.
2. Explain why a quoted asterisk and an unquoted asterisk can produce different arguments even though they look similar on screen.
3. The directory contains `one.txt`, `two.txt`, and `.secret.txt`. Under the default settings, list the arguments produced by `*.txt`; explain why the answer may change when a new directory named `three.txt` is created.
4. With positional parameters `a:b`, an empty string, and `c`, and `IFS=:`, derive the exact result of `"$*"`. Explain why it does not uniquely describe the original argument list.
5. Explain the no-argument behavior of standalone `"$@"` and why a quoted empty scalar variable has different behavior.
6. Design an array holding `a b`, an empty string, and `*`. Describe the expansion needed to forward exactly those three values to a command.
7. A command emits `x`, two embedded newlines, `y`, and three trailing newlines. Give the resulting variable content and ASCII byte count after command substitution.
8. Explain why `last=3` does not make `{1..$last}` expand like `{1..3}` and why reparsing with `eval` is an unnecessary change in trust.
9. A variable contains the literal text `; printf surprise`. Explain what quoting guarantees, what unquoted expansion can change, and what ordinary expansion does not do.
10. Give two reasons why quoting a filename alone may not be enough to pass it safely to an arbitrary external command.
11. Distinguish the four bytes in single-quoted `a\nb` from the three bytes produced by `$'a\nb'`. Which program or language stage performs decoding in each case?
12. Explain why command substitution is unsuitable for preserving a binary file that contains NUL bytes and significant trailing newlines.

## Worked solutions

1. The quoted expansion contributes one empty argument. The unquoted empty expansion contributes no argument after word splitting. Enabling `set -u`, also called `nounset`, changes unset-variable behavior and can cause expansion to fail instead; it is not enabled here.
2. Quotes suppress filename expansion. The quoted asterisk is a literal character; the unquoted pattern can expand into multiple matching pathnames, or remain literal under the default nonmatch rule.
3. The arguments are `one.txt` and `two.txt` in the controlled sorting convention. The leading-dot name is excluded. Globbing selects matching directory entries, not only regular files, so adding `three.txt` as a directory adds another matching argument.
4. The joined string is `a:b::c`. The colon inside the first element is indistinguishable from inserted separators after joining. Several different lists can produce that string.
5. Standalone `"$@"` with zero positional parameters expands to zero words. `"$empty"` preserves one argument whose length is zero. List length and element length are different quantities.
6. Assign `items=('a b' '' '*')` and forward using `"${items[@]}"` as its own word. Quoting this list expansion preserves three separate elements without splitting or globbing their contents.
7. The value contains `x`, newline, newline, `y`: four ASCII bytes. All three trailing newline bytes are stripped. Quoting at the point of later use retains the two internal newlines.
8. Brace expansion happens before substitution of `$last`; it is not repeated afterward. Use an arithmetic loop for a dynamic bound. `eval` introduces a new code parser over data and broadens what can execute.
9. Quoting preserves the value as one argument. Unquoted expansion may split it into several arguments and expand pattern characters if present. Ordinary parameter expansion does not turn the semicolon into a command separator. A later explicit parser such as `eval` would change that.
10. The receiving command may treat a leading dash as an option, and its particular argument position may treat text as another language, such as a format, regular expression, or shell program. Preserve shell boundaries and also respect the program's own argument contract.
11. Single quotes preserve `a`, backslash, `n`, `b`; `%s` prints those four bytes unchanged. ANSI-C quoting tells Bash to decode `\n` into one newline, leaving `a`, newline, `b`. Format-string escapes in `printf` are a separate decoding mechanism.
12. Substitution deliberately strips trailing newlines, and Bash variables cannot hold NUL as ordinary string content. Those are representation losses even before any unquoted splitting. Use byte-preserving files or streams and an explicit format.

## Checkpoint

Given a Bash command, annotate its original source words, expansion stages, final argument count, and each argument's contents. Demonstrate preservation of an empty argument, a space, an asterisk, and a newline. Explain why “quote all variables” is a useful starting habit but not a complete account of array expansion, program options, format strings, or authorization.

Continue to [003 — Status, tests, and control flow](003_status_tests_and_control_flow.md).

## Primary references

Rules were checked against the installed GNU Bash 5.2 reference manual, sections 3.1.2, 3.4.2, and 3.5, plus `help set`, `help printf`, and `help shopt`. GNU's corresponding references are [quoting](https://www.gnu.org/software/bash/manual/html_node/Quoting.html), [shell expansions](https://www.gnu.org/software/bash/manual/html_node/Shell-Expansions.html), [command substitution](https://www.gnu.org/software/bash/manual/html_node/Command-Substitution.html), and [arrays](https://www.gnu.org/software/bash/manual/html_node/Arrays.html). These examples target Bash 5.2 rather than promising portability to every `sh` implementation.
