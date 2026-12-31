# 001 — Shell commands, argument vectors, and process boundaries

## Prerequisites

No prior shell programming is required. You need a Linux machine with GNU Bash 5.2 and an ordinary user account. A **directory** is a named container for files and other directories. A **working directory** is the directory against which relative names are resolved. Use a disposable empty working directory for each example; these examples need neither administrator access nor a network connection and do not edit your home directory.

An experienced engineer may first attempt the translation questions and checkpoint. Explain the outcomes before executing them; familiarity with a command's spelling is different from predicting its boundaries and state changes. Return to each explanation that your prediction misses.

Every Bash block below is a complete, separate example. The following `output` block gives its exact standard output. Do not type the word `output`, Markdown fences, or a prompt symbol. Examples assume a clean, noninteractive Bash 5.2 environment: Bash reads supplied program text without an interactive prompt or personal startup changes. Your interactive configuration may define aliases (command-name text shortcuts) or functions with the same names.

## Learning goals

You will distinguish terminal, shell, running program, and kernel; identify the command name and argument boundaries; separate output from exit status; and predict which variable changes cross a parent/child process boundary. You will also learn enough quoting and redirection to inspect those boundaries without confusing data with commands.

## Mental model

A **terminal** is an interface that carries input and output. A graphical terminal application provides a window; a remote connection can provide another terminal interface. A **shell** is a program that reads a command language. Bash is one shell. A **process** is a running instance of a program with state such as variables, a working directory, and open input/output connections. The **kernel** is the operating-system component that manages processes, memory, and access to devices and files. The terminal does not parse Bash syntax, and Bash is not the kernel.

For an ordinary command, think through four steps: Bash parses source text; Bash expands words according to its language rules; Bash identifies and executes a command; Bash receives or produces a status. A command can be a **builtin**, implemented inside Bash, or an **external program**, whose executable is stored in a file. Later lessons add functions, which are named groups of shell commands.

An external program receives an **argument vector**, conventionally called **argv**: an ordered list of strings. The conventional first string identifies the invoked program; later strings are its arguments. Linux passes those strings separately. It does not turn them back into one space-separated command for the program to parse. A string can contain a space or be empty. Strings passed through argv cannot contain a zero byte, often called **NUL**, because that byte terminates a string at this interface.

For builtins there need not be an external process launch, but command words still have argument boundaries. A shell **word** is a unit of source text that Bash parses before expansion; adjacent quoted and unquoted portions can belong to the same word. Quotes used as Bash syntax determine boundaries and are removed before invocation. The receiving program normally never sees those quote characters.

A process has **standard input** (input channel 0), **standard output** (output channel 1), and **standard error** (diagnostic channel 2). These channels are identified by small integers called **file descriptors**. They can connect to a terminal, file, or another process. Output bytes and **exit status** are separate results. A silent command can succeed; a command that prints useful text can fail.

## Speaking the language

| Written form | Say it aloud | Meaning here |
| --- | --- | --- |
| `printf '%s\n' 'two words'` | “Print one string followed by a newline” | `printf` gets a format argument and one data argument |
| `topic='shell words'` | “Bind topic to shell words” | Assign a shell variable; spaces around `=` would change the syntax |
| `"$topic"` | “Expand topic as one argument” | Substitute its value without splitting it into several arguments |
| `export topic` | “Mark topic for export” | Include its value in subsequently launched commands' environments |
| `$?` | “The most recent status” | Status of the command that just completed |
| `$#`, `$1` | “Argument count,” “argument one” | Number of positional parameters and the first such parameter |
| `2>diagnostic.txt` | “Send descriptor two to diagnostic dot text” | Open that file for this command's diagnostics, creating or truncating it |

`printf` is the builtin used for predictable output. Its first argument is a **format string**: `%s` requests one string argument, and `\n` requests a newline byte. A newline moves displayed text to the next line. Single quotes preserve the characters inside them while Bash parses the command; in a format string, `printf` subsequently interprets the backslash escape. Keep the format fixed and supply changing text through `%s`. When more data arguments remain, `printf` reuses its format.

`/bin/bash` is an **absolute pathname**, beginning at the filesystem root `/`. It launches another Bash here. With `-c`, Bash reads the following argument as program text. The next argument becomes that shell's `$0`; arguments after it become `$1`, `$2`, and so on. `$0` for this interface is a label supplied to Bash, not a count of positional parameters and not necessarily the executable's path. `--noprofile --norc` suppresses the usual profile and interactive startup files; examples additionally assume a clean environment without a `BASH_ENV` startup hook.

## Translation practice

Before executing examples, translate these statements into boundaries and effects:

1. `printf '%s\n' 'red blue' ''` has three arguments after the command name: a format, one string containing a space, and an empty string. Predict its two output lines.
2. `topic=local` changes the current shell. Does that alone promise that a new external program receives `topic`?
3. A command prints `payload` and returns status 7. What evidence exists about its output? What does Bash conclude about its status?
4. A child shell changes a variable. Does this assignment reach backward into the parent shell's variable storage?

## Worked examples

### 1. Source words become arguments

```bash
printf '%s\n' 'red blue' '' 'green'
```
```output
red blue

green
```

There are three data arguments. The middle argument is present and empty; it produces an empty output line. A missing argument and an empty argument are different states.

### 2. Inspect a child's positional parameters

```bash
/bin/bash --noprofile --norc -c 'printf "label=<%s> count=%s\n" "$0" "$#"; printf "one=<%s>\ntwo=<%s>\nthree=<%s>\n" "$1" "$2" "$3"' demo 'two words' '' '*.log'
```
```output
label=<demo> count=3
one=<two words>
two=<>
three=<*.log>
```

The outer single quotes protect the child's program text from the parent. The child interprets the double-quoted expansions when it runs. The semicolon separates two commands inside that text. Neither the space nor the asterisk in a quoted data argument creates another argument. Lesson 002 explains asterisks and expansion fully.

### 3. Builtin versus external program

```bash
type -t printf
type -t /bin/bash
```
```output
builtin
file
```

`type` asks this shell how it interprets a command name. `-t` requests a short classification. An external `printf` may also exist, but this clean shell resolves the unqualified name to its builtin. Bash can locate external names through `PATH`, a colon-separated list of search directories, or use an explicit pathname. A name containing `/` is not searched through `PATH`.

### 4. Output does not imply success

```bash
if /bin/bash --noprofile --norc -c 'printf "payload\n"; exit 7'; then
    result=0
else
    result=$?
fi
printf 'status=%s\n' "$result"
```
```output
payload
status=7
```

`exit 7` ends the child with status 7. `if` tests a command's status: zero chooses `then`; a nonzero status chooses `else`. `fi` closes the conditional. The first command in the failure branch saves `$?` before any later command overwrites it. This is a deliberate failure handled by the example; the final successful `printf` gives the example status zero. Lesson 003 develops conditions in detail.

### 5. Binding and reading a variable

```bash
course_topic=kernel
printf '<%s>\n' "$course_topic"
course_topic='shell words'
printf '<%s>\n' "$course_topic"
```
```output
<kernel>
<shell words>
```

A **binding** associates a name with a value. The assignment does not execute a program named `course_topic`. By contrast, inserting spaces around `=` would make a different command structure. Use task-specific variable names; do not repurpose system names such as `PATH` or `HOME` for ordinary data.

### 6. A shell variable is not automatically an exported variable

```bash
course_topic=local
/bin/bash --noprofile --norc -c 'printf "before=<%s>\n" "${course_topic-unset}"'
export course_topic
/bin/bash --noprofile --norc -c 'printf "after=<%s>\n" "$course_topic"'
```
```output
before=<unset>
after=<local>
```

`${course_topic-unset}` substitutes the word `unset` when that variable is absent; it is not an assignment. An **environment** is a collection of `name=value` strings passed to a newly executed program. Export marks this variable for inclusion. The child initializes its own variable from that environment. This is a copied value, not shared storage.

### 7. Supply a value to one external command

```bash
course_topic=parent
course_topic=one_command /bin/bash --noprofile --norc -c 'printf "child=<%s>\n" "$course_topic"'
printf 'parent=<%s>\n' "$course_topic"
```
```output
child=<one_command>
parent=<parent>
```

The prefix assignment changes this external command's environment without replacing the parent's value. This example is deliberately about an external command: shell functions, assignment-only commands, and special builtins have additional rules and should not be inferred from it.

### 8. A child cannot assign into its parent

```bash
export course_topic=parent
/bin/bash --noprofile --norc -c 'course_topic=child; printf "inside=<%s>\n" "$course_topic"'
printf 'outside=<%s>\n' "$course_topic"
```
```output
inside=<child>
outside=<parent>
```

To communicate a changed value, a child needs an explicit channel such as output that the parent reads. Export does not create a shared variable. The same distinction explains why an external program cannot directly change its parent's working directory; `cd`, the command that changes the shell's working directory, must operate within the relevant shell context.

### 9. Keep data and diagnostics on separate channels

```bash
/bin/bash --noprofile --norc -c 'printf "data\n"; printf "diagnostic\n" >&2' 2>diagnostic.txt
printf 'saved diagnostic: '
/bin/cat diagnostic.txt
```
```output
data
saved diagnostic: diagnostic
```

`>&2` sends that `printf` to standard error. The outer `2>` connects the child's standard error to a file in this example's working directory. `/bin/cat` copies the file's contents to standard output. Thus the whole example has empty standard error while preserving the diagnostic for inspection. Redirection is processed by Bash; `2>diagnostic.txt` is not an argument passed to the child program.

## Exercises

1. Draw the path from typing in a terminal to Bash launching an external program. Label the terminal, Bash, program process, and kernel's role.
2. For `printf '%s\n' 'a b' '' c`, list every argument after the command name and predict the exact output, including blank lines.
3. Explain why `"two words"` normally arrives without the quote characters. How would literal quote characters differ from quoting syntax?
4. A child Bash is called with `-c`, program text, label `worker`, then arguments `red` and `blue`. Give `$0`, `$#`, `$1`, and `$2` inside it.
5. Explain what `type -t printf` establishes and what it does not establish about an external executable named `printf`.
6. A command emits no bytes and returns zero. Another emits a report and returns 7. Classify each status without inventing facts about whether the report is usable.
7. Starting from a fresh shell, predict the difference between an ordinary variable assignment and exporting that same variable before launching a child.
8. A variable is exported as `parent`; a child changes it to `child`. What value is retained in the parent, and why?
9. Predict parent and child values for an external command prefixed with `course_topic=temporary` when the parent's value is `persistent`.
10. Explain which component handles `2>diagnostic.txt`, whether it becomes argv data, and whether printing to descriptor 2 necessarily means a nonzero exit status.

## Worked solutions

1. The terminal transports characters to Bash. Bash parses and expands its language, resolves the command, and requests program execution through operating-system interfaces. The kernel manages the processes and their resources. Output can travel back through the terminal; the kernel does not interpret the command's Bash quoting syntax.
2. The arguments are the format `%s\n`, `a b`, an empty string, and `c`. The output is `a b`, then an empty line, then `c`, each ending in a newline. The quote characters used for grouping are not in the data arguments.
3. Bash treats these quotes as instructions while parsing and removes them. To send quote characters as data, protect them from their syntax role, for example by putting a double quote inside single quotes. Lesson 002 gives the general rules.
4. `$0` is `worker`, `$#` is `2`, `$1` is `red`, and `$2` is `blue`. The `-c` program-text argument and the label are not counted by `$#`.
5. It establishes how the current clean shell resolves that command name: a builtin. It neither proves the absence of an external version nor measures which implementation would run under a different alias, function, configuration, or explicit pathname.
6. Zero means shell success even without output. Seven is nonzero, so Bash treats the command as unsuccessful. The report may contain partial or useful data; its program-specific meaning requires that program's contract.
7. The ordinary assignment creates a shell binding. Export additionally marks it for the environment of later external commands. A fresh child does not automatically receive every private shell variable.
8. The parent retains `parent`. The child modifies its own variable storage; an inherited environment is not a shared mutable dictionary.
9. The child receives `temporary` and the parent retains `persistent`. The prefix assignment is scoped to the illustrated external invocation.
10. Bash processes the redirection and sets up the output connection. It is not an argv argument. A program can emit diagnostics and still return zero, just as it can fail without emitting diagnostics; status is separate.

## Checkpoint

Without running a command, explain the difference among a source word, an argument string, a variable binding, an exported environment entry, output bytes, and status. Then reproduce examples 2, 4, 6, and 8 in separate disposable directories and explain every output line. Passing an output comparison checks execution; predicting and explaining the boundaries checks understanding.

Continue to [002 — Quoting, expansion, and data boundaries](002_quoting_expansion_and_data_boundaries.md).

## Primary references

Semantics were checked against the installed GNU Bash 5.2 manual at `/usr/share/doc/bash/bashref.html`, sections 3.2.1, 3.7.2–3.7.5, and builtin documentation from `help printf`, `help type`, and `help export`. Corresponding GNU references are [simple commands](https://www.gnu.org/software/bash/manual/html_node/Simple-Commands.html), [command execution](https://www.gnu.org/software/bash/manual/html_node/Executing-Commands.html), and [environment](https://www.gnu.org/software/bash/manual/html_node/Environment.html). Online editions can describe a newer Bash; the executable examples target Bash 5.2.
