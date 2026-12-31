# 007 — Build a small shell: source, argv, pipes, and process ownership

## Prerequisites

Complete [001](../01_bash/001_shell_commands_and_argument_vectors.md) and [002](../01_bash/002_quoting_expansion_and_data_boundaries.md). You should distinguish quoting syntax from an argument's characters and distinguish a child's state from its parent's state. The implementation uses standard-library Python rather than requiring a compiler or third-party package. Review the main course's [Python foundations](../../../lessons/04_python/031_values_names_and_types.md) through functions and exceptions, and [ordinary classes](../../../lessons/07_scientific_python/060_classes_methods_and_object_contracts.md), if lists, methods, or exception handlers are unfamiliar.

The tested host is Linux `example-gpu-host`, system Python 3.12.3, aarch64, observed through the CLI on 2026-10-04. This project does not use the AI course's virtual environment. Use an ordinary account and trusted, disposable examples. The shell launches real programs with your account's authority; it is not a sandbox.

## Learning goals

Construct a small command language and trace its source into tokens, argument vectors, subprocesses, descriptors, and statuses. Explain why a stateful builtin must execute in the appropriate shell process, why pipelines must run concurrently, and why descriptor closure and child reaping are part of correctness. Build and test the provided implementation while identifying the exact boundaries that a later terminal, job-control shell, or C implementation must add.

## Mental model

Draw the shell as a translator followed by a process supervisor. Translation decides which strings a program receives and which connections the source requests. Supervision creates those processes, closes connections it no longer owns, and collects child completion. The kernel carries bytes and manages process state. The terminal carries interactive input and output; it does not parse this language.

This diagram is useful:

```text
source text -> lexer -> tokens -> parser -> [argv, argv, ...]
                                                  |
                                           pipeline executor
                                                  |
                                child A --pipe--> child B
                                                  |
                                    wait for every direct child
                                                  |
                                          declared shell status
```

The model does not imply that source is safe, that a successful parse authorizes a command, or that killing a parent kills all descendants. It also does not predict whether Python's process launcher uses fork, vfork, or an optimized spawn path internally. Our contract concerns the created processes, their arguments and descriptors, and their observed lifetimes.

## The deliverable and the language we are building

The implementation is [mini_shell.py](../../projects/01_mini_shell/mini_shell.py), with [tests](../../projects/01_mini_shell/test_mini_shell.py), a [contract](../../projects/01_mini_shell/PROTOCOL.md), and an execution report (not included in public edition). Read the source alongside this lesson. These are running artifacts, not a sketch to be silently completed by another shell.

Our grammar is

```text
line     := empty | command ('|' command)*
command  := word+
```

The symbol `:=` means “is defined as.” Parentheses group a grammar expression; `*` means zero or more repetitions; `+` means one or more. Those symbols describe the grammar here; they are not source characters to type into our shell. A **word** is one resulting argument string, possibly empty after quoting. A command's first word must be nonempty. A **pipeline** is an ordered list of commands with each preceding stdout connected to the next stdin.

There is no expansion phase in this language. `$HOME`, `*.txt`, `~`, and `#tag` are literal words. Hash does not start a comment. We do not implement variables, assignment prefixes, command substitution, pathname expansion, aliases, functions, lists, conditionals, loops, redirection, or background jobs. Unquoted `;`, `&`, `<`, `>`, `(`, `)`, and backtick are rejected. Two adjacent pipes form an empty stage and are rejected; they are not logical OR.

This is an explicit design boundary, not a claim of Bash compatibility. Building a small language exposes the components that Bash combines; it does not replace learning Bash's full grammar and semantics. A future feature needs a grammar change, execution policy, teaching explanation, and tests rather than a string replacement that happens to work once.

## Lexing makes quote state explicit

A **lexer** reads characters and emits **tokens**: labeled pieces used by the parser. Our tokens are ordinary Python pairs such as `("word","two words")` and `("pipe","|")`. Distinguishing a token's kind from its text is essential: a quoted literal pipe is a word, while an unquoted pipe is syntax.

The function `lex` maintains five pieces of state: the current character position, accumulated word characters, a Boolean named started, the current quote kind, and the completed token list. Started is necessary because an empty quoted word has no characters but still exists. If the implementation used only “is the character list nonempty?” as its flush condition, `''` would disappear and every later argument number could shift.

The ordinary state interprets space and tab as word boundaries. A quote enters a quoted state; a pipe ends any pending word and emits an operator token. Adjacent quoted and unquoted pieces contribute to the same pending word. Thus the source `a' b'" c"` produces the single argument `a b c`. A **state transition** changes the interpretation of later characters; it does not necessarily append a character to the word.

Single quotes preserve all characters until the next single quote. Outside single quotes, backslash consumes the next character as literal data, including inside double quotes. Consequently our `"a\q"` produces `aq`. Bash normally retains that backslash inside double quotes because q is not one of the characters for which its double-quote backslash rule removes the slash. Our simpler rule is intentional and tested. Do not reuse the mini-shell's quoting assumptions in a Bash script.

Backslash at the end is an error, as is an unclosed quote. No continuation prompt is implemented. The lexer rejects NUL, carriage return, and embedded newline anywhere, even inside quotes. NUL cannot appear in an argv string at the execution interface. Newlines can appear in arguments on Linux, but this lesson deliberately excludes them from its source language. Those are different reasons for exclusion. [Linux execve argument interface](https://man7.org/linux/man-pages/man2/execve.2.html).

Consider this trace without running it:

```text
source:  tool 'two words' '' x\ y '|'
tokens:  word(tool), word(two words), word(), word(x y), word(|)
argv:    ["tool", "two words", "", "x y", "|"]
```

The word boundary is retained even where the word's value is empty. Quotes and protective backslashes have done their job and are removed. A naive whitespace split cannot produce this argv because it has no quote state and cannot distinguish missing from empty arguments.

## Parsing rejects incomplete structures before effects

A **parser** checks how tokens fit the grammar and produces a structured representation. Here it collects words into one argv list until a pipe token ends that command. The result is a list of argv lists. `one|two arg` therefore produces `[["one"],["two","arg"]]` regardless of spaces around the pipe.

The parser rejects a leading pipe, trailing pipe, repeated pipe without a command, and empty command name. It also rejects any multi-stage pipeline containing `cd` or `exit`. The implementation finishes lexing and parsing the entire line before launching anything. Therefore malformed source such as `writer | reader ; extra` produces a syntax error without first starting writer.

That guarantee ends when execution begins. If stage one successfully launches and stage two's executable is missing, stage one might already have written a file. Cleanup can stop it and reclaim owned child state; it cannot undo arbitrary filesystem effects. Do not describe process launch as a transaction with universal rollback.

The parser does not consult PATH, check executable permissions, or decide whether a requested program is trustworthy. Those are later execution and authorization questions. A grammar is a rule for interpreting source, not a security policy for all programs that source might name.

## Passing argv avoids reparsing by another shell

The executor calls `subprocess.Popen` with a list of argument strings and `shell=False`. The requested executable receives those separate strings. There is no call to a second shell to interpret a reconstructed string. A **Popen object** is Python's handle for a created child: it exposes the PID, selected pipe objects, and a return code once completion has been observed. [Python subprocess interface](https://docs.python.org/3.12/library/subprocess.html#subprocess.Popen).

The first standalone example shows the argument boundary we want to preserve. This Bash block runs independently in an empty temporary working directory, uses no project file, has empty stderr, and returns zero:

```bash
python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' 'two words' '' '|' '$HOME'
```
```output
["two words", "", "|", "$HOME"]
```

Bash constructs the four data arguments for this demonstration; Python displays them as JSON. In the project, our lexer and parser construct the same kind of list. JSON quotes are display syntax introduced by the reporting program, not evidence that the original shell quote characters survived.

Avoid joining this list with spaces and handing it to another command-language interpreter. Doing so loses the proof of each boundary: an argument containing spaces, a semicolon, or a pipe can acquire syntax meaning again. Conversely, direct argv does not make every program invocation harmless. `python3 -c` deliberately treats its next argument as Python source. Every receiving program has its own data and option contract.

PATH and inherited environment affect which executable runs. A command containing a slash supplies a path; an ordinary name is resolved through the executable search mechanism used by subprocess. This shell does not sanitize the inherited environment, inspect executable contents, or supply an allowlist. The trusted computing base includes this code, Python's standard library/runtime, the selected external programs, and the kernel. The kernel enforces filesystem permissions; our parser enforces only its grammar and builtin-placement restrictions.

## Builtins change state in the shell process

An ordinary external program is a child process. Its changed working directory does not alter its parent's working directory. A **builtin** is executed by the shell implementation itself when a command needs shell-local behavior. Our `cd` calls `os.chdir` in the shell process; subsequent children inherit that changed directory. The successful operation changes the kernel's current-directory state, not the textual contents of a variable. [Linux chdir and inheritance](https://man7.org/linux/man-pages/man2/chdir.2.html).

The standalone Bash example illustrates the same process boundary. The parentheses start a subshell context whose cd does not change the parent context. It creates only one directory in the example's temporary workspace:

```bash
course_original=$PWD
mkdir child
(
    cd child || exit 1
    printf 'child directory: %s\n' "${PWD##*/}"
)
if [[ $PWD == "$course_original" ]]; then
    printf 'parent directory unchanged\n'
else
    exit 1
fi
```
```output
child directory: child
parent directory unchanged
```

`${PWD##*/}` removes the longest prefix matching `*/`, leaving the final path component for this simple directory. `[[ ... ]]` compares the quoted saved path with the current one. These are Bash features used to demonstrate a boundary, not features admitted by the mini-shell.

Our cd accepts either one literal directory or no argument, in which case it consults inherited HOME. There is no option parser, `cd -`, logical symlink tracking, or PWD/OLDPWD update. A failed chdir leaves the old directory unchanged and returns one. Too many arguments return two. The CLI runs in its own child process, preserving the directory of the Bash that launched it. If you embed `Shell` in another Python application, however, calling its cd changes that Python process's directory; the class is not a directory-isolated container.

Exit is a control decision rather than an external executable. `run_line` returns an immutable Outcome record containing a status and an exit-request flag. Python's `@dataclass(frozen=True)` generates the record's ordinary initialization and makes field reassignment unsupported; it is a convenience for carrying this result, not a process-management operation. The command loop sees the flag and stops before reading the next command.

With no argument, exit uses the preceding status. With one argument, it accepts ASCII decimal values from zero through 255, including leading zeros. Bad values report status two and leave a stdin-script loop able to read the next command. Blank lines preserve the preceding status. Validating decimal length after stripping leading zeros avoids converting an arbitrarily long nonzero numeral just to discover it exceeds 255.

Why prohibit `cd destination | consumer`? A full shell needs a carefully stated execution context for pipeline builtins. Running cd in the main shell would affect later commands, whereas running it in a child would not. We choose a clear rejection before effects until those semantics are taught. Likewise, exit must not silently terminate the entire shell from an unspecified pipeline position.

## Pipes are byte streams with reference-counted lifetimes

A **file descriptor** is a process-local integer referring to an open resource. Descriptors zero, one, and two conventionally carry stdin, stdout, and stderr. A **pipe** has a read end and a write end; it carries bytes without message boundaries. An empty pipe can block a reader while writers still exist. A full pipe can block a writer until a reader drains it. [Linux pipe semantics](https://man7.org/linux/man-pages/man7/pipe.7.html).

For two commands A and B, A's stdout must become the pipe's write end, and B's stdin its read end. The final command's stdout remains inherited. Stderr remains separate and inherited for every stage. A command can therefore produce successful pipeline data while also emitting diagnostics outside the pipeline.

Launch **all stages before waiting**. If the parent waits for a producer before starting its consumer, a sufficiently large producer can fill the pipe and block. The parent waits for that blocked producer, while the only program that could drain the pipe has not started. This is a deadlock caused by the launch order, not slow computation. The tests size a producer's output above a freshly queried local pipe capacity; they do not assume one universal capacity constant.

After launching each successor, our parent closes its duplicate of the preceding read end. The successor already has its own standard-input connection. Retaining the parent's unused reader matters when the consumer exits early: the writer still sees a reader, can fill the pipe, and may wait forever for data consumption that will never occur.

EOF, meaning end-of-file, is a condition rather than a special data byte. After queued bytes have been consumed, a reader sees EOF when all write-end references have closed. Similarly, when all read-end references close, a write triggers SIGPIPE, or reports EPIPE if that signal is ignored. A program's signal policy determines its response. Closing a stream is therefore part of the protocol, not merely memory tidying.

Popen creates the requested pipe and arranges the child's standard descriptors. We request `close_fds=True` so unintended nonstandard descriptors are not inherited, and `restore_signals=True` for the documented child signal restoration. For each intermediate stage, `child.stdout` is the parent's read handle, assigned to `previous_read` until the next launch. The final stage has no captured stdout, so its `child.stdout` is None. The `finally` blocks close the remaining parent handle even when a launch fails.

This third standalone Bash example moves bytes through two already running stages and counts them only after EOF. It has no project-file dependency:

```bash
python3 -c 'import sys; sys.stdout.write("abc" * 100000)' |
python3 -c 'import sys; print(len(sys.stdin.read()))'
```
```output
300000
```

The calculation is 3·100000 characters; they are ASCII here, so that is also the byte count. The demonstration proves this transfer completed locally. It does not measure throughput, require that one write corresponds to one read, or prove correctness for arbitrary producers.

## Waiting owns completion, while status chooses a summary

Termination and reaping are separate events. After a child terminates, the kernel retains waitable completion information until its parent collects it. A terminated but unreaped process is commonly called a **zombie**. `wait`/`waitpid` collect child state; an apparently absent output stream alone does not prove that collection occurred. [Linux wait semantics](https://man7.org/linux/man-pages/man2/waitpid.2.html).

On ordinary completion, the implementation calls `wait()` on every direct child, then chooses the last stage's return code as the pipeline status. All stages were already launched, so waiting in list order does not prevent them from running concurrently. A delayed first stage must finish even if the final stage has already exited. The test checks a file written by that first stage before allowing the pipeline result to count as complete.

This shell has no pipefail option. A pipeline with first-stage status seven and last-stage status zero returns zero. That is the declared summary rule, not a claim that every stage succeeded. For a child terminated by signal S, Popen reports −S; we map that to 128+S. For example, SIGTERM is signal fifteen on this Linux interface, producing shell status 143.

Syntax and builtin-usage failures return two. A missing executable returns 127. Other launch OS errors return 126. A launch exception differs from a successfully launched program returning a nonzero code. A program that returns seven really ran; a missing second stage did not. Do not erase this distinction by reporting only “the pipeline failed.”

If a later launch fails, started stages remain our responsibility. `stop_and_reap` sends SIGTERM to still-running direct children, uses one shared half-second grace deadline, then sends SIGKILL to survivors and waits for them. A **deadline** is a point in time by which grace ends; computing one deadline avoids giving every child an additional half-second sequentially. Monotonic time is used so wall-clock adjustments do not change that interval.

The escalation test does not rely on a lucky scheduling delay. It waits for an owned child to create a readiness file after installing a handler that ignores SIGTERM, then causes the next launch to fail. The expected killed return code is −9. A subsequent `os.waitpid(pid,os.WNOHANG)` must raise ChildProcessError for each owned handle, demonstrating that the test runner has no remaining waitable child at that PID. This is stronger than observing a stored status alone and remains scoped to those direct children.

A launch also has a smaller ownership race: the operating system can create a child before `Popen` returns its handle to our code. If SIGINT immediately raises KeyboardInterrupt during that interval, a cleanup loop over only previously registered handles misses the new child. This is not hypothetical: review synchronized a real SIGINT after OS spawn and reproduced a still-running unregistered child.

The `defer_sigint_until_registered` context manager temporarily records parent SIGINT while the executor constructs Popen, appends its handle to the child list, and records its pipe handle. A **context manager** runs setup before a `with` body and cleanup as the body finishes, including exception paths. Here its cleanup restores the prior signal handler and re-delivers a remembered signal. With Python's ordinary SIGINT handler, KeyboardInterrupt then occurs after ownership is explicit, so the existing stop-and-reap path can clean up. The regression sends actual SIGINT inside the real launch boundary and checks the child's registration and reaping rather than merely mocking a successful return.

A blocked signal mask would be inherited by the child, which could unintentionally prevent its SIGINT handling. This implementation instead installs a caught parent handler, whose disposition resets on child exec. If SIGINT was already ignored, it leaves that disposition untouched so child inheritance remains unchanged. The short deferral coalesces pending SIGINT into one later delivery; it does not promise a count of keyboard interrupts. The previous handler is restored, so a caller's custom handling remains its policy. Because Python permits signal-handler changes only in the main thread, `Shell.run_line` explicitly rejects another thread before launching anything. Direct `lex` and `parse` calls do not launch children or install handlers.

These are practical cleanup guarantees for handled paths. They do not promise descendant cleanup, recovery after the shell itself is killed, immunity to repeated interruption during cleanup, or bounded completion of uninterruptible kernel waits. A process can launch children of its own; terminating only that process does not provide a process-tree policy. Process groups, sessions, job tables, and a controlling terminal are later machinery.

## A command loop must define who owns stdin

The CLI has three modes. `-c` executes one supplied command line, with the first external stage inheriting stdin. A terminal stdin starts a read-evaluate-print loop, abbreviated **REPL**: print `mini$ ` to stderr, read one line, execute it, repeat. Here “evaluate” means run our parsed representation; the code does not use Python eval or pass source to another shell. Nonterminal stdin supplies one command per line without prompts.

The last mode has an important contract: stdin is the shell's command-text channel, so the first external stage receives `/dev/null`. That device immediately supplies EOF when read. If shell and program instead read the same script stream, a program could consume the next commands. Python's buffered text reader could also have read ahead, making a naive sharing scheme depend on buffering details. Reserving stdin makes the control/data boundary explicit. It differs from Bash and is tested separately from `-c` data input.

The loop removes one terminating newline from each script line before lexing. Embedded line endings in a `-c` argument are rejected rather than treated as multiple commands. A normal command failure updates the last status and the loop continues. EOF returns that status; exit requests stop immediately. A KeyboardInterrupt while reading produces a new prompt opportunity with status 130; during execution it invokes the direct-child cleanup path.

This shell does not create a PTY, put a terminal into raw mode, or manage foreground process groups. It inherits existing terminal connections. A Ctrl-C typed at a terminal is processed by terminal and process-group rules before the shell's exception handler becomes relevant. Printing a prompt does not implement job control. Keep the later terminal project separate: a terminal and a shell cooperate through an interface, but are different programs.

## Worked examples

The following recipes require the repository root and the supplied files. They are not independent executable-example fences. First inspect the grammar and `execute` implementation, then run the declared checks:

```console
python3 -B -m unittest discover -s linux/projects/01_mini_shell -p test_mini_shell.py -v
python3 -B linux/projects/01_mini_shell/verify.py --check
python3 -B linux/projects/01_mini_shell/mini_shell.py -c "printf '%s\n' alpha beta | wc -l"
```

The recorded verifier gate contains twenty tests. Consult the report and current output rather than treating that count as proof of all shell behavior. The pipeline recipe parses two argv lists: `printf`, format `%s\n`, `alpha`, `beta`; and `wc`, `-l`. The external printf writes two newline-terminated lines, and wc counts two. The parent shell used to launch Python performs its own outer quoting first.

For a code-reading pass, follow `main` to `run_line`, then `parse`, `lex`, and `execute`; return through Outcome to the loop. On a second pass, follow only failure paths: unclosed quote, prohibited builtin pipeline, failed cd, missing executable at stage two, and interruption. For each path, identify which process or descriptor already exists and who must clean it up.

## Speaking the language

Read `word("|")` as “a word whose value is one pipe character,” and `pipe("|")` as “a pipeline-operator token.” Read an argv list aloud with explicit boundaries, including “empty argument.” Say “the shell closes its duplicate read descriptor,” not “the shell closes the whole pipe,” because other processes may retain their own references.

Read `previous_read = child.stdout` as “remember the parent's handle that the next child's stdin will use.” Read `child.wait()` as “collect this direct child's completion, waiting if necessary.” Read `return shell_status(children[-1].returncode)` as “summarize the completed pipeline with its final stage according to our status mapping.” Keep execution, termination, reaping, and summary status separate in your explanation.

## Translation practice

Translate “send one argument containing a space and one empty argument” into the desired argv first, then into source quoting. Translate “stream a producer's stdout into a consumer's stdin while keeping diagnostics separate” into descriptor connections before selecting Popen arguments. Translate “a missing later command leaves no unreaped direct child” into a failure test that owns the child handles and checks them after cleanup.

Repair “the pipe character always starts a pipeline”: it does so only in the ordinary lexer state without escaping. Repair “zero pipeline status proves all stages succeeded”: it summarizes only the last stage here. Repair “cd is just an executable”: a child can change its own directory, but the persistent shell directory needs a builtin or another explicitly chosen shared-state mechanism. Repair “we built a terminal because a prompt is visible”: prompt output and command parsing do not implement terminal transport, rendering, or job control.

## Exercises

1. Tokenize and parse `tool ab' cd' "" x\ y '|' | sink z`. Give exact token kinds and argv lists. Why is `started` required even if word's character list is empty?
2. Compare `tool "a\q"` and `tool 'a\q'` in this shell, then contrast the double-quoted case with Bash. Which implementation branch explains each result?
3. Classify `| tool`, `tool || sink`, `tool |`, `tool > out`, `tool ';'`, and `tool $HOME *.txt #tag`. Identify rejection versus literal arguments. Does creating a matching `.txt` file change the last argv?
4. Propose a test showing that a syntax error after a plausible first command causes no child launch. Contrast the guarantee with a missing second-stage executable after a valid parse.
5. Trace A's stdout and B's stdin for `A | B`, including the parent's temporary pipe handle. Explain the different consequences of retaining an unnecessary read end and retaining an unnecessary write end.
6. A writes more bytes than the pipe can hold, and the parent waits for A before launching B. Draw the wait dependencies proving deadlock. Does making the pipe larger establish correctness for arbitrary output sizes?
7. The first stage returns seven and the last returns zero. Separately, the last stage terminates from SIGTERM. Give this shell's statuses and explain which stages still must be waited for.
8. A third-stage executable is missing after two earlier stages launched. List the required cleanup steps and an observable postcondition. Which earlier effects cannot be rolled back? What additional problem arises if a stage spawned its own child?
9. Starting in directory P, the mini-shell runs standalone `cd child`, then an external program changes itself to `/`, then another program reports its directory. Which directory is reported? What directory does the outer Bash retain? How would embedding the Shell object change the reasoning?
10. A stdin script's first external program calls read-until-EOF. Describe its input in this project, explain why the next command survives, and contrast `-c` supplied with explicit input bytes. Why is sharing a buffered script stream an implementation decision rather than “obviously the same as Bash”?
11. Describe outcomes for `exit`, `exit 7`, `exit -1`, `exit 256`, and a blank line after a command returns nine. Which inputs end a script? Why should a 5000-digit invalid status not trigger an uncaught Python integer-conversion failure?
12. Design a reliable test of SIGTERM-to-SIGKILL cleanup without assuming the child installs its handler within a chosen sleep duration. Define the readiness event, handled failure, expected return code, and reaping evidence.
13. Identify the trust boundary, enforcement point, authority, and trusted computing base for an argv containing literal `';'`. Explain why no second-shell interpretation is helpful but does not make `python3 -c` with untrusted source safe.
14. SIGINT arrives after the operating system creates a child but before Popen returns. Explain why a registered-child cleanup list alone is insufficient. Describe what must be included inside the deferral region, when the saved parent handler is restored, why a signal mask is not used, and what happens to an already ignored SIGINT disposition.
15. Propose the next design steps for implementing job control and a terminal. Name which component owns parsing, byte transport, foreground process-group selection, terminal mode, and screen rendering. Which current tests could remain unchanged, and which new observations would be required?

## Worked solutions

1. Tokens are word(tool), word(ab cd), word(), word(x y), word(|), pipe(|), word(sink), word(z). The argv lists are `["tool","ab cd","","x y","|"]` and `["sink","z"]`. Started distinguishes a syntactically present empty word from no word in progress. The quote transitions alone can set that flag without appending characters.
2. Double quotes produce `aq`, because backslash outside single quotes consumes and appends the next character. Single quotes produce the three characters a, backslash, q, because their branch handles ordinary contents literally. Bash retains the slash in the double-quoted case as well; our deliberately simpler rule is not Bash's quoting grammar.
3. The first three fail because one pipe side is empty. Unquoted `>` is rejected. Quoted semicolon becomes a literal argument, not a list separator. The last line yields `["tool","$HOME","*.txt","#tag"]`; there is no expansion or comment step. A matching file does not alter that list, so the fixture should create one to challenge accidental globbing.
4. Supply source such as `writer | reader ; extra`, spy on Popen, and require syntax status two with zero launch calls. For an executable failure after successful parsing, earlier children may exist and have effects; require termination and reaping of owned children, not a false assertion that nothing ran. A launch spy tests ordering for that rejected case, while real subprocess fixtures test cleanup.
5. A writes through fd one to the pipe; B reads through fd zero from it. Popen initially gives the parent a read handle used to start B. The parent closes its duplicate immediately after B obtains its own input connection. A retained reader can prevent a broken-pipe indication when B exits, leaving A blocked on a full pipe. A retained writer can prevent B from seeing EOF after A exits. Which end is retained changes the failure.
6. The parent waits for A to finish. A waits for pipe space. Space requires B to read. B cannot read because the parent has not launched it. Enlarging capacity only moves the output size at which the same cycle occurs. Launch all stages before waiting, then independently verify descriptor closure so that eventual completion signals remain correct.
7. The ordinary completed pipeline returns zero; the SIGTERM-final-stage case returns 128+15=143 on this Linux target. Every direct stage must be waited for in both cases. A last-stage summary is not a substitute for collecting earlier children or reporting a separate policy if upstream failures should matter.
8. Close the parent's remaining pipe reader, request termination of still-running direct children, wait within the shared grace deadline, kill survivors, and reap every owned child. Tests require terminal handle return codes, closed parent pipe objects, and no remaining waitable direct child. Already-written files, sent messages, or other effects are not undone. A grandchild is outside the current direct-child cleanup policy; process-group or descendant management needs a separate design.
9. The final program reports P/child, assuming the directory exists and the first cd succeeds. The external program's change to `/` affects only itself. Outer Bash remains at P because mini-shell is its child. Embedding Shell and invoking cd in the same Python process changes that process's directory; there is no extra process boundary merely because the operation is a method.
10. In script mode the first stage reads `/dev/null`, immediately sees EOF, and cannot consume future command lines. The shell alone reads those commands. Under `-c`, first-stage stdin is inherited and can carry the supplied input bytes. A buffered shell reader might prefetch some script bytes, while a child reading the same underlying descriptor sees another position; reproducing a mature shell's policy requires deliberate stream and parser architecture.
11. After status nine, exit without an argument ends with nine and exit 7 ends with seven. Exit −1 and exit 256 are usage errors returning two without an exit request. A blank line preserves nine and does not exit. Strip leading zeros, validate admitted ASCII decimal syntax, and reject an obviously too-large normalized string before integer conversion. Inputs should fail through the shell's declared diagnostic/status path, not escape as interpreter exceptions.
12. The child installs a SIGTERM-ignoring handler, then creates a readiness file in the test's owned temporary directory. The launcher wrapper waits for that exact event with a bounded readiness deadline, then attempts a guaranteed missing next-stage path. Cleanup should escalate after grace, producing Popen returncode −9. Waitpid must report no remaining waitable owned child afterward. The readiness event establishes order; an arbitrary sleep merely guesses it.
13. The parser treats protected semicolon as data and Popen passes an explicit argv list without requesting shell interpretation. That enforces the boundary between this shell's grammar and child arguments. The child still runs with the user's permissions, selected through inherited execution environment. The trusted components include our implementation, Python, chosen executable, and kernel. A Python interpreter explicitly accepts source after `-c`; protecting shell boundaries does not validate that source or remove its authority.
14. The new child is real but its handle is not yet available in the list, so iterating that list cannot stop or reap it. Defer parent SIGINT through Popen creation, child-list insertion, and pipe-handle bookkeeping. Restore the previous handler and re-deliver a pending signal only afterward; with the usual Python handler, KeyboardInterrupt enters cleanup after ownership is established. A blocked mask would survive into the child, while a caught handler resets on exec. Already ignored SIGINT is left alone so the child retains that inherited ignored policy. Main-thread enforcement makes the signal-handler operations valid; it does not make concurrent Shell use safe.
15. Parsing belongs to the shell. A PTY supplies a terminal-like transport and line-discipline interface; process sessions and controlling-terminal setup need explicit ownership. A job-control shell must manage process groups and select the terminal's foreground group, handling stop/continue and completion transitions. Terminal-mode changes belong to whichever component manages raw/canonical interaction and must be restored; rendering belongs to a terminal frontend. Lexer/argv and basic pipeline tests remain useful. Add actual PTY tests for input, output, window size, EOF, signal delivery, foreground transfer, stopped jobs, and restoration rather than inferring these from pipes or prompt text.

## Checkpoint

Read the implementation until you can trace one successful pipeline and each rejection/cleanup path without calling it “shell magic.” Predict a quoted empty argument, a literal pipe, a forbidden builtin pipeline, an early reader exit, and a missing later stage before running their tests. Explain which file descriptors each process retains and when each direct child becomes reaped.

Then implement one small grammar extension in a disposable copy only after writing its contract and falsification tests. A completed local test suite establishes these implemented cases, not Bash completeness, terminal behavior, general process-tree cleanup, security isolation, or learner mastery. The continuing course adds those subjects explicitly.

[Project README](../../projects/01_mini_shell/README.md) · Verification report (not included in public edition) · [Linux course](../../README.md)
