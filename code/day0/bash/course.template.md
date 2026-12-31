# Day 0 course: Bash fluency

> **Level:** 101 → 301. Assumes the 90-minute Linux/Bash operating primer (not included in public edition) and the shell introduction in §27.2 (not included in public edition).
> **Goal:** move through a terminal confidently, construct correct argument vectors, write and debug small scripts, and explain the scripts that run this research project.
> **Code:** course directory (not included in public edition), drill runner (not included in public edition), tests (not included in public edition), evidence and report (not included in public edition).
> **Time:** ~12 hours over two weeks, plus daily 15-minute retrieval practice.

The operating primer taught you to start programs. Here you learn how text becomes arguments, processes, files, and statuses. That model makes unfamiliar scripts readable and quoting failures explainable.

All executions were CPU-only on the Spark. **[run on the Spark]** labels observed output, retained with commands and statuses in `runs/day0_bash/evidence/*.json`. Historical GPU logs are data: no training, cloud launch, dotfile edit, or system installation occurred. Work from the repo root; disposable fixtures and the user-space ShellCheck download stay under `runs/day0_bash/`.

{{ex:host}}

Inline backticks explain syntax. Keyboard recipes require a terminal and are **(unverified)** interactively here. Remote templates have verified previews; network execution remains **(unverified)**.

### 🧠 Think: the question behind this chapter

The owner asked how to become fluid enough that shell mechanics stop consuming attention during research. The question is not how many command names you recognize, but whether you can predict what a command will do before it runs. The prior temptation is to memorize attractive one-liners. Our alternative hypothesis is that a small execution model plus spaced reconstruction will transfer to unfamiliar scripts.

Prediction: ____ of the nominal 245 entries in `runs/28b_session_commands.md` contain a pipe character. Write the number before measuring. Also predict whether that equals the number of entries containing an actual shell pipeline. These are different hypotheses: a pipe character inside a quoted regex or Python string is still text but is not a shell operator. We will measure the first exactly and state the second as an interpretation requiring parsing.

## B.1 What fluency means and how you get it

> **Mental model:** `source text → argument vectors + descriptor changes → processes → statuses`.
> Bash is a text-to-process compiler with a defined evaluation sequence, followed by execution.
> **Replace:** “the terminal runs the sentence I meant.” It runs the syntax you supplied.
> **One-command proof:** the traced example below exposes the expanded command arguments.

Four levels guide practice: type a known command; chain commands without losing data; author a small script from a contract; explain unfamiliar scripts and shell behavior. “First time” is a target for the first checked run, not permission to omit testing.

The working expansion map is:

```text
read line
  → history expansion, when enabled
  → tokenize / recognize grammar / expand eligible aliases during parsing
  → brace expansion
  → tilde; parameter/variable, command substitution, arithmetic expansion
       (nested constructs are evaluated as needed; the latter operate left-to-right)
  → word splitting of eligible unquoted expansion results
  → filename expansion, also called globbing
  → quote removal
  → redirections and command execution
       function / builtin / PATH-resolved executable
```

You may remember the requested mnemonic “read → history → alias → tokenize → braces → tilde → variable → command substitution → arithmetic → splitting → globbing → quote removal → redirections → execute.” Keep two corrections attached: alias handling belongs to parsing, not an independent pre-tokenization pass; parameter, command, and arithmetic expansion are not three global sweeps over the line. Process substitution joins the expansion work where supported. Bash parses compound commands before running their bodies. Assignment-only commands also have special expansion/redirection rules. The [GNU expansion specification](https://www.gnu.org/s/bash/manual/html_node/Shell-Expansions.html) defines these boundaries; our measured examples establish the local behavior.

{{ex:stages}}

Read the trace: braces create words without consulting files; arithmetic produces text; IFS controls unquoted splitting; unmatched globs remain literal by default. Trace quotes represent argument boundaries, not characters passed to programs. Tracing exposes expanded commands, not every parser transition.

{{ex:alias}}

Aliases replace eligible command words while parsing. Definition and use occupy separate lines in this proof. Prefer functions for argument-taking behavior. Revisit the B.1 model whenever quoting breaks: identify the lost boundary and the stage that lost it. SSH, regex, JSON, and arithmetic still introduce their own language rules.

Practice three five-minute blocks: retrieve yesterday’s operation, solve a new drill, explain one failure through B.1. Preserve the first prediction and result. Retry failed drills the following day. Each weekend, annotate a real script’s inputs, outputs, state changes, and failure policy without executing it.

## B.2 Muscle memory

> **Mental model:** `keyboard → terminal line discipline → Readline → complete command → Bash`.
> Editing changes an input buffer; execution starts only when that buffer is submitted.
> **Replace:** “every control key is a shell command.” Some keys belong to the terminal or tmux.
> **One-command proof:** list actual Readline function names below.

{{ex:readline}}

Readline edits interactive input. The table assumes Emacs bindings: Control chords or Alt (often Escape then a key). Terminals and tmux can intercept them. `set -o vi` selects modal editing: Escape enters command mode; `i` resumes insertion. Learn one scheme first.

| Key/action | Meaning |
|---|---|
| Ctrl-A | beginning of line |
| Ctrl-E | end of line |
| Ctrl-B | backward character |
| Ctrl-F | forward character |
| Alt-B | backward word |
| Alt-F | forward word |
| Ctrl-Left | word left, terminal dependent |
| Ctrl-Right | word right, terminal dependent |
| Backspace | erase previous character |
| Ctrl-D | delete character; EOF on empty line |
| Alt-D | kill following word |
| Ctrl-W | kill preceding whitespace word |
| Ctrl-K | kill to end |
| Ctrl-U | kill to beginning |
| Ctrl-Y | yank killed text |
| Alt-Y | rotate previous kills after yank |
| Ctrl-T | transpose characters |
| Alt-T | transpose words |
| Alt-U | uppercase word |
| Alt-L | lowercase word |
| Alt-C | capitalize word |
| Ctrl-_ | undo editing |
| Ctrl-L | clear/redraw display |
| Ctrl-P / Up | previous history item |
| Ctrl-N / Down | next history item |
| Ctrl-R | reverse incremental search |
| Ctrl-S | forward incremental search if delivered |
| Ctrl-G | abort incremental search |
| Tab | complete; repeated Tab lists candidates |
| Alt-. | insert previous command's last argument |

If Ctrl-S freezes the display, Ctrl-Q resumes terminal flow control. That is not evidence of stalled training. prereq/linux/projects/02_terminal (not included in public edition) explains the deeper keyboard, PTY, and line-discipline boundary.

History shorthand: `!!` previous entry, `!$` last word, `!*` arguments, `^old^new` first textual replacement. Inspect expansions before mutations. `fc` edits and then executes history; `fc -l` only lists it. The controlled `history -p` proof expands without executing. Keep these shortcuts out of scripts.

{{ex:history}}

`HISTSIZE` bounds memory history; `HISTFILESIZE` bounds saved lines. `HISTCONTROL=ignoredups:ignorespace` suppresses adjacent duplicates and space-prefixed entries, not securely hidden commands. `shopt -s histappend` appends on exit; `HISTTIMEFORMAT='%F %T '` displays timestamps. Avoid casually overwriting concurrent history with `history -w`. Follow §28b.3 (not included in public edition) for dotfiles.

Programmable completion understands subcommands through loaded functions. An executable’s presence does not prove completion is loaded. Git/Docker often ship definitions; uv offers `uv generate-shell-completion bash`. Review generated code and follow §28b.3 rather than editing dotfiles here. This probe only checks availability:

{{ex:completion}}

Aliases abbreviate fixed text; functions accept and validate arguments. `cd -` uses `$OLDPWD`; pushd/popd maintain a stack. `$_` holds the last argument but intervening commands overwrite it. `CDPATH` changes relative cd search and can add stdout: neutralize it with `CDPATH=` when capturing directories.

{{ex:navigation}}

Five-minute drill: type a harmless long-path printf; edit both ends without arrows; replace a middle argument; kill/yank its suffix; retrieve with Ctrl-R; cancel with Ctrl-G; complete the path; navigate away and return with `cd -`. Judge buffer accuracy before speed.

## B.3 Quoting, completely

> **Mental model:** `one source word → expansion → one or many argv elements`.
> Quotes preserve boundaries while choosing which expansions remain active.
> **Replace:** “quotes become part of the filename.” Syntax quotes normally disappear before execution.
> **One-command proof:** compare quoted and unquoted expansion against real hostile-looking filenames.

{{ex:quoting}}

Single quotes preserve every enclosed character literally. A single quote cannot occur inside them; close the quote, represent the apostrophe separately, and reopen. Double quotes preserve spaces and glob characters while allowing parameter expansion, command substitution, and arithmetic. Backslash has a limited special role inside double quotes, especially before dollar, backtick, double quote, backslash, or newline. Outside quotes, backslash protects the following character. `$'…'` decodes ANSI-C escapes such as newline and tab before passing the resulting single word.

Unquoted does not mean “expand variables normally.” It means eligible results can undergo **word splitting and then globbing**, the two dangerous stages in B.1. A variable containing `loss best*` first becomes `loss` and `best*`; the latter can match filenames. A literal star protected by `"$var"` remains a literal star. The correct default is `"$var"` and `"${array[@]}"` whenever constructing arguments. Assignment context and `[[ … ]]` do not perform ordinary splitting/globbing, but using those exceptions deliberately is different from forgetting quotes.

{{ex:atstar}}

`"$@"` forwards each argument separately, retaining empty arguments. Unquoted `$*` joins and then undergoes splitting/globbing. `"$*"` joins into one word using the first character of `IFS`. It is appropriate for a human-readable summary, not for launching another program. A command string containing quote characters is still data; Bash does not reinterpret quotes produced by parameter expansion as syntax. Adding `eval` creates a second parse and turns data into code. Prefer arrays instead.

Command substitution captures stdout and removes trailing newlines. Its inner program has its own quoting context. Thus `"$(wc -l < "$p")"` correctly quotes both the outer result and the inner pathname. It cannot preserve arbitrary binary data: Bash variables cannot contain NUL bytes. If exact trailing newlines or binary framing matter, keep data in a file or pipe.

{{ex:subquote}}

SSH adds another parser. In the schematic `ssh host 'bash -c "…"'`, first your local shell removes its single quotes; then the remote login shell parses `bash -c "…"`; then the new Bash parses the program passed after `-c`. Mark every dollar sign with the layer that must expand it. Outer single quotes prevent local expansion, but double quotes parsed remotely can still expand variables before the inner Bash runs. A backslash can defer that expansion another level. The local nested-Bash proof above exercises the parsing without making a network connection.

The actual repo's remote_run.sh (not included in public edition) uses a quoted heredoc and `bash -s`, with `printf '%q '` protecting arguments in the string SSH sends. Its comments correctly acknowledge that SSH joins command arguments into remote source text. `%q` emits Bash-compatible syntax; do not claim it works with every remote login shell. The tmux command inside that script adds another parser. Its names and command strings must be treated as trusted code or validated carefully; a nice outer quote does not make every inner interpolation safe.

{{ex:heredoc}}

A quoted heredoc delimiter, `<<'EOF'`, disables expansion in its body. An unquoted delimiter allows parameter, command, and arithmetic expansions; ordinary double quotes written in the body are data, not an independent quoting shield. `<<-EOF` strips leading tab bytes, not spaces. A here-string, `<<< "$value"`, supplies the value plus a newline. Neither is a byte-exact replacement for every file protocol.

Regex tools create a second language boundary. Single-quote a fixed `grep -E` expression so Bash does not expand its characters. In basic `sed`, capture groups usually use `\(…\)` and replacement `\1`; with `sed -E`, use `(…)`. Replacement `&` means the complete match. An embedded slash can terminate `s/old/new/`; choose a different delimiter and still escape replacement ampersands and backslashes when interpolating arbitrary data. Use `grep -F` when the pattern is literal text. `--` stops option recognition in programs that support it, so a filename beginning with a dash remains a filename. Quoting alone does not solve option injection.

Twelve puzzles follow. Cover the output first, predict argv or stdout, and name the expansion stage responsible. Each observed answer follows its own command; the explanations are: boundary preserved, boundary split, single-quoted literal, decoded tab, argument vector, joined word, semicolon remains data, trailing-newline removal, nested quoting, sed's capture language, option termination, and the `bash -c` positional-argument boundary.

{{puzzles}}

## B.4 Variables and parameter expansion

> **Mental model:** `shell variables ⊃ exported environment; arrays ≠ strings`.
> A variable belongs to a shell; export copies selected values into child environments.
> **Replace:** “export makes a variable global across running processes.” Children cannot rewrite the parent.
> **One-command proof:** assignments, defaults, trimming, and indirection below.

{{ex:params}}

Assignments have no spaces around `=`; `name = value` tries to execute `name`. `name=value command` provides a command-local environment value. Distinguish unset, empty, and nonempty. `local` creates a function binding; `readonly` or `declare -r` prevents reassignment. Declaration flags `-x`, `-i`, `-a`, `-A` mean exported, integer, indexed array, associative array. Function declarations are local by default.

| Form | Meaning | Reading habit |
|---|---|---|
| `${v:-default}` | substitute when unset or empty | does not assign |
| `${v:=default}` | assign when unset or empty | mutates shell state |
| `${v:?message}` | fail when unset or empty | validate required configuration |
| `${v:+alternate}` | alternate when set and nonempty | conditional text |
| `${v-default}` | default only when unset | empty is a valid value |
| `${#v}` | length | characters in current locale |
| `${v#pattern}` / `${v##pattern}` | shortest/longest matching prefix removed | patterns are globs |
| `${v%pattern}` / `${v%%pattern}` | shortest/longest matching suffix removed | `.pt` suffix handling |
| `${v/pat/repl}` / `${v//pat/repl}` | first/all replacements | no regex capture language |
| `${v^^}` / `${v,,}` | uppercase/lowercase | locale matters |
| `${v:offset:length}` | substring | negative offset needs separation from `:-` |
| `${!name}` | indirect lookup | name identifies another variable |
| `${!prefix@}` | variable names with prefix | introspection, not their values |
| `${a[@]}` | array elements | double-quote it |
| `${#a[@]}` | number of elements | not the largest index |
| `${a[-1]}` | final indexed element | modern Bash feature |
| `${a[@]:offset:length}` | slice of elements | preserve its quotes |

{{ex:arrays}}

Represent argv as `cmd=(python train.py --out "$out")`; append `cmd+=(--resume "$checkpoint")`; execute `"${cmd[@]}"`. Indexed arrays can be sparse: count need not equal largest index plus one. Associative-array order is unspecified; sort keys for reports.

`mapfile`/`readarray` collect bounded input lines into an array; `-t` removes delimiters. `IFS=: read -r -a parts` splits fields. Whitespace delimiters collapse, so tab-IFS read is not strict TSV parsing. The record audit (not included in public edition) teaches exact delimiters, NUL rejection, bounds, and producer completion.

{{ex:declare}}

`$((…))` produces a number as text. `((…))` is a command whose status is zero when the arithmetic result is nonzero. `let` is another arithmetic command with the same truth convention; it offers little advantage over explicit arithmetic syntax. Bash integer arithmetic truncates division and has finite width. It is not a floating-point statistics language. `declare -i` also evaluates assignments arithmetically, so it is unsuitable as a validator of arbitrary text.

Validate digit grammar and length before arithmetic. Leading zero can select octal; `10#` requests decimal. Quotes do not prevent arithmetic interpretation. `printf -v` assigns without a subprocess; `%q` serializes Bash syntax, `%s` prints data. Keep data out of the format string.

Ten checked expansion drills: suffix removal (6), basename (8), uppercase (9), substring (10), slash replacement (11), length (12), argv append (13), last element (14), decimal validation (18), and dated seed naming (48). Explain why each needs no subprocess and where a dedicated parser would become clearer.

## B.5 Control flow and tests

> **Mental model:** `command → status; status zero selects the success branch`.
> A condition is a command, not necessarily a special boolean expression.
> **Replace:** “zero means false everywhere.” Shell success is zero; arithmetic truth is converted to status.
> **One-command proof:** compare string, integer, and file tests.

{{ex:tests}}

`[` is a command, commonly a builtin, whose final argument must be `]`. It needs correctly separated and quoted operands. `[[` is Bash syntax: it avoids ordinary splitting and globbing of expanded operands, supports pattern and regex tests, and expresses conjunction without confusing `test` argument counts. Prefer `[[ … ]]` in Bash scripts; use properly quoted `[ … ]` for portable `sh`. Inside `[[ $x == pattern ]]`, an unquoted right side is a glob pattern; quoting that right side requests literal matching. Inside `[[ $x =~ regex ]]`, an unquoted expression is an extended regex; quoting it changes matching semantics.

| Test | Meaning | Important distinction |
|---|---|---|
| `-n "$x"`, `-z "$x"` | nonempty, empty string | unset requires a default with nounset |
| `"$a" == "$b"`, `!=` | string equality/inequality | `=` is portable with `[` |
| `$a < $b`, `$a > $b` in `[[` | lexical ordering | not numeric comparison |
| `-eq -ne -lt -le -gt -ge` | integer comparisons | validate external numeric input |
| `(( a < b ))` | arithmetic condition | no `$` needed on variable names |
| `-e`, `-f`, `-d` | exists, regular file, directory | symlink tests differ |
| `-L` / `-h` | symbolic link | can be dangling |
| `-r`, `-w`, `-x` | access checks | not a race-free authorization policy |
| `-s` | nonempty file | says nothing about data validity |
| `a -nt b`, `a -ot b` | modification-time ordering | not content equivalence |
| `a -ef b` | same underlying file | aliases through hard links possible |
| `!`, `&&`, `||` in `[[` | negation, conjunction, disjunction | group explicitly when unclear |

`BASH_REMATCH[0]` holds the whole regex match; later elements hold groups. Save them before another regex test. `if`/`elif` chooses the first successful command. `case` uses glob patterns and ordinary `;;` arm terminators; it suits options and file types, not regex replacement.

{{ex:loops}}

List `for` iterates expanded words; C-style `for` performs arithmetic initialization, condition, and update. For files, quote the directory prefix, leave the pattern suffix unquoted: `"$dir"/*.json`. `nullglob` turns no match into no words. Hidden files need a separate `dotglob` policy.

Looping over `$(…)` requires a restricted producer contract permitting splitting and forbidding glob characters. Trusted `seq` output qualifies; arithmetic loops are simpler. `$(ls)` and arbitrary filenames do not. Choose glob arrays, text records, or NUL framing according to the data.

`while IFS= read -r line || [[ -n $line ]]` preserves whitespace, backslashes, and final fragments. Redirect into the loop to retain counters; a piped loop normally runs in a subshell. `< <(producer)` preserves loop state but not automatic producer-status checking. Stage or explicitly wait when completion matters.

`until` repeats while its condition fails; `break` exits and `continue` advances. `select` prints a numbered menu and prompt to stderr. `REPLY` preserves the typed text; validate the selected variable because invalid choices can leave it empty.

{{ex:select}}

The launcher (not included in public edition) supplies a complete `getopts` example: a leading colon in the option string selects explicit error handling; `n` is a flag; `r:` and `t:` require arguments. Each successful call advances `OPTIND`; after the loop, shifting by `OPTIND-1` removes parsed options. `OPTARG` holds a value or offending option character. `:` reports a missing value; `?` reports an unknown option. `getopts` does not natively implement GNU long options: the launcher normalizes recognized long flags first and preserves everything after `--` as command data.

Statuses form an API. `true` and `:` return success; `false` fails. `:` is also a useful explicit no-op in branches and defaulting expressions. Reserve nonzero codes for distinguishable failures and document them. `exit` terminates the script; a function generally uses `return`. Save `$?` immediately. In `if ! command; then`, `$?` describes the negated condition, so it is already zero: use an ordinary `if command; then … else rc=$?` when the original failure code matters.

## B.6 Functions, scope and return values

> **Mental model:** `function call = same shell + new positional parameters + optional local bindings`.
> A function returns a small status; its data must travel through an explicit channel.
> **Replace:** “return prints a Python-like object.” It sets an exit status.
> **One-command proof:** local bindings and a subshell behave differently.

{{ex:scope}}

Both `name() { …; }` and `function name { …; }` define functions. Prefer the first. Functions normally run in the current shell, but pipelines/substitutions can create child contexts. Calls replace positional parameters while `$0` still names the script. `FUNCNAME`, `BASH_SOURCE`, and `BASH_LINENO` describe names, source files, and call locations.

Locals use dynamic scope: `change` can mutate its caller’s local label, leaving the global unchanged. Use distinctive local names and documented output-variable conventions. Hidden global mutations make libraries difficult to reason about.

Return data on stdout, success through status, or in a documented output variable. Command substitution strips trailing newlines. `local value=$(produce)` can mask failure behind declaration success: declare first and test assignment. The factorial proof illustrates recursion, not efficient shell computation.

{{ex:lookup}}

Sourcing executes inside the caller, so libraries should avoid surprise options or work. `declare -f` prints definitions; `type` explains resolution. `export -f` passes functions to child Bash through Bash-specific environment encoding, not to Python, dash, or already-running processes.

“Alias → keyword → function → builtin → PATH” combines phases: aliases/keywords belong to parsing; execution searches functions, builtins, then PATH. `command` bypasses functions but may use a builtin; `builtin` explicitly requests one. `enable -n` disables one in that shell. `hash` caches paths; `hash -t` inspects and `hash -r` clears them.

For “command not found,” inspect the actual PATH and lookup context before reinstalling anything. Cron, SSH, an interactive shell, and an activated venv can inherit different state; §28b.3 explains startup files.

## B.7 Redirection, pipes and process substitution, deeply

> **Mental model:** `process fd 0 ← input; fd 1 → data; fd 2 → diagnostics`.
> A file descriptor is a numbered connection, and redirection rewires connections in order.
> **Replace:** “2>&1 permanently means follow stdout.” It duplicates stdout's current destination.
> **One-command proof:** the two orderings below produce different destinations.

{{ex:fds}}

`>` opens a destination for writing and truncates an existing regular file before the command starts. `>>` opens for append. `<` opens for reading. `2>&1` duplicates descriptor one onto descriptor two. Therefore `>log 2>&1` combines both streams in the log, while `2>&1 >log` leaves stderr on the old stdout destination. `&>log` is Bash shorthand for combined redirection. `|` connects the left command's stdout to the right command's stdin; `|&` additionally redirects stderr into that pipe after the command's explicit redirections.

Extra descriptors let you retain independent streams: `exec 3<file` opens input descriptor three in the current shell; `read … <&3` reads it; `exec 3<&-` closes it. An `exec` with only redirections changes the shell's descriptors; with a command, it replaces the shell process image. `/dev/null` consumes writes and yields EOF on reads. `/dev/stdin` refers to the current standard input connection. These names are interfaces to connections, not substitutes for understanding who owns the open stream.

`set -o noclobber` rejects ordinary `>` overwrites of existing regular files; `>|` overrides it. It does not cover append, programs opening their own files, or every race. Preserve evidence with unique run directories. Never redirect a transformation back onto its input: truncation precedes reading.

{{ex:pipestatus}}

Without `pipefail`, a pipeline normally reports the last stage's status. With it, the rightmost nonzero stage determines failure, independent of completion order. `PIPESTATUS` exposes each stage's status. Copy it immediately, along with `$?` if needed, in one assignment. Even a diagnostic `printf` or a separate assignment updates the status evidence. `grep -q` and `head` can close input early; an upstream writer may receive SIGPIPE. Decide whether early termination is expected instead of blindly treating every nonzero pipeline status as data corruption.

`tee` copies input to stdout and files. The orchestrator idiom `exec > >(tee log) 2>&1` redirects subsequent shell output through an asynchronous logger, whose status is not automatically aggregated. The proof saves its PID, closes writers, and waits. A direct per-command pipeline simplifies critical status accounting.

{{ex:tee}}

Process substitution `<(producer)` provides a filename-like path from which another command reads producer output; `>(consumer)` provides a writing path. `diff <(…) <(…)` is concise for bounded stream comparisons. These processes are asynchronous, and a successful `diff` does not prove that both producers completed successfully. For an important report, stage producer results, check their statuses, then compare the files.

{{ex:xargs}}

`xargs` constructs argv; its default whitespace/quote parser is unsuitable for arbitrary filenames. Use `find -print0 | xargs -0`; `-n` limits arguments, `-P` concurrent invocations, `-I{}` performs substitution and changes batching. GNU `-r` avoids empty-input execution. `find -exec command {} +` directly preserves argv. Neither gives a filesystem snapshot.

{{ex:fifo}}

`mkfifo` creates a named pipe, not persistent file contents. Reader and writer must rendezvous; start the reader before opening the writer. Wait for owned processes. Use an ordinary pipeline when a named rendezvous adds no value.

{{ex:optional}}

GNU `parallel` is **[expected if absent]**: it offers richer job scheduling and result grouping, but no output from an uninstalled command is invented here. `stdbuf -oL` requests line buffering for compatible programs using standard C I/O. It cannot override every runtime or a program that reconfigures its own buffering. `unbuffer` is **[expected if absent]** and uses a pseudo-terminal approach. Python's `-u` or `PYTHONUNBUFFERED=1` is the explicit producer-side choice used in this repo. See §27.2 (not included in public edition) for the introductory pipe/log story.

`script` records terminal controls; tee only copies streams. Prefer plain logs for parsing. Interactive recording is **(unverified)** here.

## B.8 Subshells, groups, jobs, signals

> **Mental model:** `parent shell → owned child PID → wait → terminal status`.
> A child inherits state but has its own lifetime; launching is not completion.
> **Replace:** “background means detached and successful.” It only means the parent does not wait immediately.
> **One-command proof:** scope, child status, cleanup, and timeout below.

{{ex:jobs}}

Parentheses run a group in a subshell environment. Braces group commands in the current shell and need syntactic separators before the closing brace. `$$` identifies the invoking shell and can remain unchanged inside a Bash subshell; `$BASHPID` identifies the current Bash process. `$!` is the most recent asynchronous job PID; `$?` is the most recent status; `$-` lists enabled shell option letters. Save the value when you acquire ownership, before another command changes it.

Appending `&` starts asynchronous work. `wait "$pid"` both synchronizes with a child and obtains its status. Bare `wait` waits for jobs but is inadequate when you must preserve each failure. `jobs` lists the interactive shell's job table, `fg` brings a job to the terminal foreground, and `bg` continues a stopped job in the background. These depend on job control, which is usually disabled in scripts. A stopped process and a slow process are different diagnoses.

`disown` changes job-table/hangup handling; `nohup` ignores SIGHUP and may redirect terminal streams. Neither supervises completion. Use explicit `</dev/null` and log destinations. `setsid` changes session relationships without adding restart or resource policy. Use Chapter 27’s tmux workflow for interactive research.

Signals notify processes asynchronously. `kill` sends one: TERM requests termination, INT commonly reflects Ctrl-C, and KILL cannot be caught. `kill -l` lists them. Use an owned PID, not broad name matching; a PID can be reused after its process exits.

EXIT traps clean up on shell exit. ERR follows errexit-like exceptions; `set -E` enables inheritance. INT/TERM handlers must deliberately terminate or resume. `trap - INT` restores default handling. SIGKILL, power loss, and arbitrary descendants defeat universal cleanup guarantees.

`timeout --kill-after` bounds and escalates termination. `flock lock timeout 600 cmd` starts the runtime allowance after admission. Reversing the order charges queue wait too: wrong for that runtime policy, valid for a total deadline. `flock -w` separately bounds waiting. The CPU demo lock cannot replace the machine GPU lock.

{{ex:pool}}

Read pool.sh (not included in public edition): register each `$!` in an associative array, wait with `wait -n -p done_pid` at capacity, remove that PID, accumulate failures, and drain the remainder. EXIT cleanup terminates/waits for owned direct children. It does not supervise arbitrary grandchildren. Make a fixed child fail and check aggregation before adaptation.

`coproc` exposes a child’s pipe endpoints for bidirectional communication. Know the term; choose Python when framing, cancellation, retries, and several conversations dominate the script.

## B.9 The text toolkit, as a progression

> **Mental model:** `question → record grammar → selection → transformation → aggregation → evidence`.
> Tools operate on declared records and fields; they do not understand “training runs” automatically.
> **Replace:** “extract every number and average them.” Identify the metric and sampling convention first.
> **One-command proof:** questions 4–7 separate validation minima, throughput, and sampled training loss.

Identify the record schema before parsing: JSONL contains one object per line; JSON may contain one entire array. The requested runs/36, multigpu, and H100 logs exist. `runs/27b/laptop_measurements.log` is absent; no missing measurement is invented.

`grep` selects records. `-F` means literal strings; `-E` extended regex; `-P` PCRE where supported; `-o` prints matching portions; `-c` counts matching lines rather than individual matches; `-n` prefixes line numbers. `-A`/`-B` show context after/before, `-v` inverts selection, `-w` requests word boundaries, `-l` prints matching filenames, and `-r` recursively searches directories. Restrict recursive searches to intended text trees rather than scanning checkpoints and downloaded binaries. A no-match status of one is often an expected answer, while a read error is different.

`sed` transforms streams. `-n` suppresses default printing; an address range such as `2,4p` prints selected records; `s///` substitutes; `&` in replacement means the full match; capture references recover groups. Several `-e` arguments compose transformations. `y/abc/ABC/` transliterates individual characters. `sed -i.bak` edits with a backup under GNU sed; practice only on an owned copy, inspect the diff, and remember that editing grammar differs across platforms. A successful command can still make a semantically wrong change.

`awk` is a record-processing language. `$1` is the first field, `$0` the whole record, `NF` the field count, and `NR` the running record number. A pattern selects records and its action updates state or prints. `BEGIN` initializes before input, `END` reports afterward. Associative arrays collect counts or grouped totals. `printf` controls decimal precision and alignment. Always handle empty input before dividing by a count. A mean over logged checkpoints is a mean of those samples, not automatically a time-weighted or token-weighted training mean.

`cut` selects simple delimited fields; `tr` translates or squeezes characters; `sort -k` selects keys, `-n` numeric order, `-h` human-unit order, `-u` uniqueness, and `-t` a delimiter. `uniq -c` counts adjacent runs of identical records, so sort first when grouping an unordered stream. `wc` counts lines, words, or bytes; line count counts newline delimiters and can differ from a parser accepting a final unterminated record. `head` selects initial records; `tail -n +k` starts at record k; `tail -f` follows appended output until interrupted. Following a file is interactive and has no finite completion result unless you bound it.

`paste` combines by line position; `join` combines by matching sorted keys. `column -t` aligns a display, not a machine-readable interchange format. `comm` compares sorted sets of lines, and `diff` explains sequence changes. `jq` parses JSON structurally and should replace regex-based JSON extraction. `date -d` performs GNU date arithmetic; set UTC for reproducible calendar examples. `seq` produces numeric sequences; `shuf` randomizes records and needs a controlled random source for repeatable sampling. `bc` handles decimal arithmetic, while `numfmt` converts byte-unit displays. None changes what a measurement actually means.

These thirty queries report a changing checkout snapshot. Question 12 excludes this course output and uses NUL records until display; newline filenames make that display ambiguous. Question 13 only surveys existing chapters. Question 3 counts physical first words, not parsed command names.

{{questions}}

Question 7 averages printed loss samples; question 20 averages all JSON loss records. They need not agree. Question 6 reports archived cumulative throughput including startup, not a general hardware speedup.

corpus_python.py (not included in public edition) independently reproduces block/pipe counts, sweep validation minima, and final throughput. Compare the outputs. Switch when nested parsing, schema validation, or structured errors outweigh the convenience of a pipeline.

{{ex:python_queries}}

## B.10 Scripts that work the first time

> **Mental model:** `contract → validated argv → owned resources → checked work → published result`.
> A reliable script declares what success means and refuses to publish success after failed work.
> **Replace:** “set -e makes every failure safe.” Context changes which failures trigger it.
> **One-command proof:** the exceptions below explain two frequent surprises.

{{ex:strict}}

`#!/usr/bin/env bash` selects Bash through PATH; `bash script` bypasses executable-bit requirements. The launcher skeleton (not included in public edition) sets `-Eeuo pipefail`, `IFS=$'\n\t'`, repo location, library imports, usage, and option parsing. This policy does not prove correctness. Narrow IFS changes joined displays and never replaces quotes.

`-e` has conditional and list exceptions. Calling a function as an if-condition can suppress errexit throughout its body. `((i++))` returns failure when its old value was zero; assign `i=$((i+1))` for an unconditional update. `-u` requires defaults for optional variables. `pipefail` also exposes expected SIGPIPE; handle it deliberately.

The launcher uses library functions `usage`, `die`, timestamped `log`, and `require`. It previews by default; `--execute` runs exact argv. It locks a run name, allocates a unique directory, checks workload and tee statuses, then renames a temporary status file. Launch success is never completion success.

The EXIT trap removes only its allocated temporary file and preserves status; logs survive. `mktemp` provides uniqueness. INT/TERM handlers terminate deliberately. Closing the lock descriptor in the workload avoids descendant retention; this still is not universal process supervision.

{{ex:launcher}}

Idempotency means repeating an operation preserves intended state. The sweep validates arguments, serializes work, aggregates failures, and writes completion only after workload and tee succeed. Resume identity includes mode, steps, and LR, but not source/dataset hashes. Change identity when inputs change. CPU demonstrations only print parameters.

{{ex:sweep}}

`orchestrate_v2.sh` previews an existing-host workflow with argv arrays, bounded probes, capped backoff, checked stages, and log retrieval. Execution needs the cloud approval marker. Remote behavior is **(unverified)**. An existing session.log is rejected before launch; concurrent launchers and remote cancellation still require stronger coordination; stopping monitoring does not stop cloud billing.

{{ex:orchestrate}}

Read the source against these physical-line annotations; continuation lines share their logical command. Predict behavior for spaces, missing arguments, failed children, interruptions, and reused output directories before improving anything.

{{dissections}}

`sync.sh` contrasts exclusion arrays with split optional flags; `transfer_bench.sh` validates remote basenames and checks checksums; `tunnel.sh` validates names and locks helper-owned state; `net_check.sh` bounds probes. Read setup_spark and spark_first_hour without invoking their installation/dotfile paths.

ShellCheck inspects source without executing workloads. The official [v0.11.0 aarch64 release](https://github.com/koalaman/shellcheck/releases/tag/v0.11.0) lives under runs/day0_bash, with its archive hash recorded. Every NVIDIA shell script was scanned recursively. Findings require interpretation; a clean scan does not prove lifecycle or remote correctness.

{{shellcheck}}

SC2029 marks expansion on the SSH client side, which can be intentional after validation; [its explanation](https://www.shellcheck.net/wiki/SC2029) asks you to inspect the intended boundary. SC1090/SC1091 mark limits of source following. SC2148 occurs on sourced fragments without a declared shell. SC2164 flags unchecked directory changes; SC2206 flags splitting during array construction; SC2012 flags parsing `ls`; SC2016 can represent intentional deferred expansion; SC2001 suggests a builtin substitution. No existing NVIDIA script was changed. The three improved scripts and templates pass ShellCheck; their narrowly scoped suppressions explain intentional remote expansion and trap-invoked cleanup functions.

`bash -n` checks parsing without executing. `set -x` or `bash -x` traces expanded commands; `PS4='+ ${BASH_SOURCE}:${LINENO}: '` makes locations visible. Trace only inputs you are prepared to put in a log: expansion can reveal credentials. The actual improved launcher is traced here in preview mode:

{{ex:trace_excerpt}}

The complete trace is retained in trace.json (local/historical artifact omitted).

`BASH_XTRACEFD` separates traces from data. `caller` reports a stack frame; DEBUG traps run before many commands. Both can aid controlled debugging, but instrumentation changes timing. Begin with a deterministic example.

{{ex:xtracefd}}

{{ex:debug}}

Exercise: extend a copy’s option validation, sweep identity, or remote completion freshness. Describe the defect your test must reject first. Preserve all original scripts.

## B.11 Patterns this project lives on

> **Mental model:** `small template + explicit contract + one smoke check → reusable habit`.
> Reuse a understood structure, not a string copied without its assumptions.
> **Replace:** “a familiar one-liner is automatically safe in a new context.” Its ownership and input contract still matter.
> **One-command proof:** the template smoke transcripts below exercise each local interface.

The command-pattern catalogue now lives in §28c.14 (not included in public edition); it was split from the requested §28b.14. Use it for the historical command-by-command walkthrough. This section contributes executable, bounded learning templates rather than another catalogue.

| Template | Contract to remember | Adaptation question |
|---|---|---|
| `launcher.sh` | preview by default; exact argv | what constitutes completed success? |
| `watcher.sh` | fixed-string log match, deadline, capped backoff | could the marker be stale? |
| `remote_one_shot.sh` | Bash-compatible remote quoting, preview first | which parser sees each dollar sign? |
| `nohup_job.sh` | owned child, stdin EOF, captured output | who waits after the launching shell exits? |
| `sweep_resume.sh` | completion markers after success | is run identity complete enough? |
| `idempotent_setup.sh` | create only missing course fixture | how would you detect configuration drift? |
| `sync_dry_run.sh` | local rsync fixture with no deletion | is source/destination direction correct? |
| `lock_wrapper.sh` | separate CPU lock, bounded workload | queue deadline or runtime deadline? |
| `report.sh` | Markdown from printf plus literal heredoc | which results are observations? |
| `scheduled.sh` | explicit PATH, cwd, environment | does it depend on interactive startup? |
| `pool.sh` | bounded direct children and collected statuses | can a child create descendants? |

{{templates}}

An unbounded watcher can outlive a crashed producer forever. Cap sleeps at the remaining deadline and bound each SSH probe independently. Match a fresh run-specific completion marker, not old appended text.

Setup creates a repeatable local fixture without installing packages. Real idempotency must verify versions and compatibility, not merely existence. Sync’s smoke test proves preview leaves its destination empty; remote adaptation also requires checking direction, exclusions, trailing slash, and delete policy.

Cron or a systemd timer can invoke the scheduled wrapper. It specifies PATH, cwd, environment, and launcher policy without relying on interactive startup. Neither scheduler is installed here. Deployment belongs to §28b.10 (not included in public edition).

## B.12 Portability and performance

> **Mental model:** `declared interpreter + declared tool dialect + measured workload`.
> Similar-looking shells and utilities do not promise identical semantics.
> **Replace:** “a .sh suffix specifies the language.” The shebang or explicit interpreter does.
> **One-command proof:** dash rejects a Bash array, and checkbashisms identifies extensions.

{{ex:portable}}

Bash, dash, and zsh are different languages with overlapping syntax. `#!/bin/sh` requests the platform's POSIX-style shell interface; on many Linux systems that is dash. Indexed and associative arrays, `[[ … ]]`, `${v//pat/repl}`, process substitution, and `mapfile` are not portable `sh` features. Running `sh bash_script.sh` overrides the shebang and asks the wrong interpreter to parse it. Zsh also has different default splitting and glob behaviors; apparent similarity is not a compatibility guarantee.

Containers often contain a minimal `/bin/sh` and BusyBox utilities. The file may parse there while GNU-specific `find -printf`, `sort -z`, `date -d`, or `grep -P` fails. Write down the utility dialect as well as the shell. `checkbashisms` is verified as present here; on another machine it is **[expected if absent]** rather than a reason to install system packages during this course.

macOS historically ships Bash 3.2 in its system location. That baseline lacks modern conveniences including associative arrays, `mapfile`, case-conversion expansions, negative indexed-array subscripts, and `wait -n -p`. These portability notes are **(unverified on macOS)**; this course's runnable contract is Bash 5.2 on the Spark. Select a compatible implementation deliberately instead of progressively deleting syntax until errors disappear.

{{ex:performance}}

Both timed loops assign the same text. The observed difference reflects repeated substitution overhead versus a builtin, under current CPU load. It rejects needless per-record forks, not predicts training speed.

Read a file once with `while … done < file`; avoid repeated cat calls inside a loop. A single awk pass may outperform and clarify a complicated Bash character loop. Measure the boundary that dominates the work.

| Keep it in Bash when… | Switch to Python when… |
|---|---|
| commands already perform the substantive work | your script implements the substantive algorithm |
| data is argv, paths, or a simple stream | data is nested JSON, binary, or a complex schema |
| failure policy is a small sequence of statuses | recovery needs structured exceptions and retries |
| one process or a small fixed pipeline suffices | several asynchronous protocols must cooperate |
| a reader can audit the whole flow quickly | quoting and parsing dominate the code |
| builtins avoid trivial per-record forks | arithmetic, statistics, or large collections matter |

Twenty lines is a complexity prompt, not a law. The mini-shell project (not included in public edition) models argv, streaming, waiting, and launch failures in Python while deliberately omitting Bash expansion/job control. Its smaller contract makes mechanisms inspectable.

## B.13 The drill set

> **Mental model:** `predict → retrieve → run → compare → explain → revisit`.
> A drill measures an observable contract and also demands an explanation of the mechanism.
> **Replace:** “the reference solution passed, therefore I am fluent.” That proves the fixture, not your retrieval.
> **One-command proof:** the supplied solutions pass all fifty independent checks.

{{ex:drills}}

Each numbered drill (not included in public edition) holds a task and check wrapper; solutions (not included in public edition) remain separate. Independent Python oracles assert stdout, stderr, and status, including real-log questions. A deliberately unquoted implementation is rejected as a negative control.

`./drill.sh 7` prints the task; `--solution` reveals it; `--check path/to/answer.sh` tests it. Without a path, it expects `drills/work/07.sh`, never silently the solution. Use the repo-relative runner path from the root. Stop after five minutes to identify and review the missing concept.

{{drill_index}}

Provenance: prereq assessment (not included in public edition) questions 1, 5, 7, 9–11 supplied argument, decimal, status, and publication contracts, with worked solutions (not included in public edition). Tasks are rewritten around this repo. Take the original assessment closed-book afterward; its bounded record audit goes deeper on malformed input.

| Level | Observable capability | Evidence drills |
|---|---|---|
| 1: type | navigate, preserve a single value, inspect output | 1–12 |
| 2: chain | preserve records and statuses across tools | 13–24, 33–38 |
| 3: author | validate input, preserve failures, own resources | 25–32, 39–48 |
| 4: explain | trace every boundary in an unfamiliar script | 49–50 plus oral script dissection |

Week one: B.1–B.7 and drills 1–25. Week two: B.8–B.14 and drills 26–50. Reserve longer sessions for dissection and the researcher experiment. Rotate passed drills back into practice; explain changed inputs instead of memorizing outputs.

### 🔬 Do: an experiment, end to end

Hypothesis: shell composition appears often enough in the project's real command history to justify learning argument and stream boundaries early. Prediction: use the number you recorded before B.1. Design: the unit is one Bash fenced block in the frozen historical command log. The treatment category is “contains a literal pipe character”; the control category is “does not.” No random sampling or seed is needed because this is a census. Keep the source file unchanged and compare an awk implementation with the independent Python query.

{{ex:research}}

| Your prediction | Observed pipe-text count | Total entries | Absolute prediction error | Interpretation limit |
|---|---|---|---|---|
| fill before running | copy your measurement | copy your measurement | compute afterward | text classification is not shell parsing |

The reference census observes 193 pipe-text entries and 52 without among 245 blocks. Do those results match your prediction? Inspect several pipe-containing entries: distinguish a pipeline, `||`, a regex alternative, and source inside a heredoc. What would change your mind about the composition hypothesis? A parser-based audit showing that most counted characters occur only in embedded text would weaken that interpretation. The exact text count would remain correct. Do not turn an easily measured proxy into a stronger unmeasured claim.

### 🛠 Build: the artefact

Keep the drill runner, your first improved launcher, and a short explanation of one corrected failure. Keep your portfolio under `work/day0/bash/`. Add a Markdown entry with the question, run command, observed status, and links to evidence. “Done” means your answer passes its check, handles a changed input, and you can name the failure that the check rejects. The supplied suite's reference result is below; it does not replace your own attempt.

{{tests}}

### 🗣 Speak: explain it out loud

Use a two-minute skeleton: **claim**, “Bash first interprets source, then constructs argv and descriptor connections”; **why**, explain splitting and globbing after expansion; **evidence**, reconstruct the space-and-star filename experiment and one pipeline-status example; **caveat**, nested interpreters such as SSH or sed introduce additional languages. Draw the B.1 map from memory, then place double quotes around the stages they suppress. Draw the two redirection orders as descriptor arrows.

Write a concise abstract about the measured command-log census. State the corpus, the record definition, the counting method, the observed categories, and the limit of literal-character counting. Do not claim that all 193 entries executed a pipeline. End with a proposed parser-based follow-up rather than a declaration of universal shell fluency.

A senior colleague asks: “Why not count every line containing a pipe?” *Because multiline commands would contribute more than once, changing the unit of analysis.* “What does a passing drill check establish?” *The submitted program met these supplied cases on this runtime; it does not establish all-input correctness or independent understanding.* “How would you distinguish a robust launcher from a lucky success?” *Test malformed arguments, failed children, log-write failures, timeouts, and repeated invocations, then inspect ownership and publication behavior.*

### 📓 Act: the researcher's log

Use the research log format (not included in public edition): date, question, prediction, result, surprise, next. Preserve your original prediction and score its absolute count error. Add which expansion-stage explanation changed, the first failed drill, your correction, and the next retrieval date. Separate measured output from your interpretation of it.

Open questions: how should process ownership extend to grandchildren (§27.4 (not included in public edition))? How should a training run's identity incorporate code and configuration (Chapter 36 (not included in public edition))? How does shell-level reproducibility differ from a reproducible research claim (Chapter 49 (not included in public edition))?

**Submit for critique:** paste your log entry, abstract, and result table with critique_prompt.md (not included in public edition) into Claude or Codex. Request review against rubric.md (not included in public edition). Record the critique, one agreement, one evidence-backed disagreement if warranted, and your next action. Do not replace your original work with the mentor's polished version; retain the change in reasoning.

## B.14 Troubleshooting

> **Mental model:** `symptom → smallest reproducer → violated boundary → repair → regression check`.
> Diagnose the mechanism before changing the surrounding system.
> **Replace:** “try sudo, another quote, or another timeout.” First identify which process and parser failed.
> **One-command proof:** B.10's strict-mode experiment reproduces two failures without any training.

The owner identified historical pkill self-kill and escaped-pipe incidents; the command archive contains the relevant patterns. We explain them without rerunning broad kills or claiming a new observation of the old process tree. Other rows combine course reproductions with inspected script hazards.

| Symptom | Cause to test | Repair and evidence |
|---|---|---|
| `pkill -f` kills the wrapper itself | wrapper command line includes its own search text | signal an owned child PID; inspect process identities first |
| `pgrep 'a\|b'` misses alternatives | pgrep uses extended regex; escaped pipe can mean literal pipe | use the intended ERE `a|b`; do not copy grep-BRE escaping |
| SSH background launch hangs or eats input | child retains inherited stdin or SSH stream | use explicit `</dev/null` and output destinations; test EOF |
| `sed: unknown option to s` | data contains an unescaped delimiter | choose delimiter and escape replacement syntax, or use a parser |
| `[: too many arguments` | unquoted value split into several operands | quote `[ "$x" = … ]` or use `[[ … ]]` |
| cron says command not found | noninteractive PATH differs | explicit PATH and interpreter; test the scheduled wrapper |
| `bash\r` or odd syntax errors | CRLF bytes in a script | inspect bytes; normalize an owned copy and run `bash -n` |
| `set -e` does not stop a function | function is called in a tested context | explicit status checks for required operations |
| `((i++))` stops the script | arithmetic old value was zero | assign the increment or deliberately handle its status |
| loop mangles filenames from `$(ls)` | command substitution split and globbed output | glob array or NUL-framed find |
| “No files” becomes literal `*.pt` | unmatched pattern retained | use nullglob and check array length |
| `local x=$(work)` looks successful | declaration hid substitution failure | declare first, then test assignment |
| error report says status zero | `!` or an intervening command changed `$?` | capture in the ordinary else branch immediately |
| pipeline reports only tee success | default status is last stage | pipefail plus immediate PIPESTATUS capture |
| loop count stays zero | pipeline loop ran in a child shell | redirect into the loop; check producer separately |
| `08` fails arithmetic | leading zero selected octal | validate digits, then `10#` conversion |
| remote variable is unexpectedly local | expansion happened before SSH transmission | annotate parser layers; defer or serialize deliberately |
| log remains empty while work runs | producer buffers nonterminal stdout | producer unbuffering or supported stdbuf; inspect actual process |
| parser silently drops final record | read assigned data but returned EOF failure | accept a nonempty final fragment when contract permits |
| resume skips changed experiments | marker identity omits inputs or source revision | version the run identity and inspect existing evidence |

Preserve invocation, cwd, interpreter, input bytes, and both output channels. Reduce failures to owned fixtures. Syntax checks establish parseability; traces expose constructed commands; assertions test declared contracts. Choose evidence for the actual question.

## ✅ Check yourself

1. Why can an unquoted variable create several filenames? *Its expansion can undergo word splitting and then globbing; quoting the argument suppresses both.*
2. Does a semicolon stored in a variable automatically become a shell operator? *No. Ordinary expansion is not general reparsing; an explicit interpreter such as eval changes that boundary.*
3. Why does `"$@"` forward arguments correctly while `"$*"` usually does not? *The former preserves separate elements and empties; the latter joins them into one word.*
4. What does `2>&1` copy? *The connection currently held by descriptor one, not a promise to follow its future changes.*
5. Why can a function change a caller's local variable? *Bash uses dynamic scope; a called function can resolve that active local binding.*
6. What must happen immediately after a pipeline when every stage matters? *Capture its status vector, and the aggregate if needed, before another command overwrites them.*
7. Why is a completion marker stronger than an existing output directory? *A directory can exist after partial failure; a correctly published marker records checked completion for a declared run identity.*
8. What does “50/50 pass” establish? *The provided solutions satisfied the declared fixtures on this Spark. Fluency additionally requires unaided reconstruction, changed-input reasoning, and explanation.*

Next: Chapter 0: Foundations → (not included in public edition)
