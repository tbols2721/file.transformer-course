# Day 0 course: Bash fluency

> **Level:** 101 → 301. Assumes the [90-minute Linux/Bash operating primer](00_primer_linux_bash.md) and the shell introduction in [§27.2](27_linux_and_ssh.md) (portable overview).
> **Goal:** move through a terminal confidently, construct correct argument vectors, write and debug small scripts, and explain the scripts that run this research project.
> **Code:** [course directory](../code/day0/bash/), [drill runner](../code/day0/bash/drill.sh), [tests](../code/day0/bash/test_bash_course.py), evidence and report (local/historical artifact omitted).
> **Time:** ~12 hours over two weeks, plus daily 15-minute retrieval practice.

The operating primer taught you to start programs. Here you learn how text becomes arguments, processes, files, and statuses. That model makes unfamiliar scripts readable and quoting failures explainable.

All executions were CPU-only on the Spark. **[run on the Spark]** labels observed output, retained with commands and statuses in `runs/day0_bash/evidence/*.json`. Historical GPU logs are data: no training, cloud launch, dotfile edit, or system installation occurred. Work from the repo root. Your disposable fixtures go under `work/day0/bash/`; the author's receipts stay under `runs/day0_bash/`. Create the fixture folder once before the first example, because `mktemp` does not create parent directories: `mkdir -p work/day0/bash/tmp`.

**[run on the Spark]**

```bash
hostname; uname -m; bash --version | head -n 1; tmux -V
```

```text
example-gpu-host
aarch64
GNU bash, version 5.2.21(1)-release (aarch64-unknown-linux-gnu)
tmux 3.4
```


Inline backticks explain syntax. Keyboard recipes require a terminal and are **(unverified)** interactively here. Remote templates have verified previews; network execution remains **(unverified)**.

### 🧠 Think: the question behind this chapter

The question is how to become fluid enough that shell mechanics stop consuming attention during research. The question is not how many command names you recognize, but whether you can predict what a command will do before it runs. The prior temptation is to memorize attractive one-liners. Our alternative hypothesis is that a small execution model plus spaced reconstruction will transfer to unfamiliar scripts.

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
  → tilde; parameter/variable, arithmetic expansion, command substitution
       (and process substitution): one left-to-right pass, nested constructs
       evaluated as needed
  → word splitting of eligible unquoted expansion results
  → filename expansion, also called globbing
  → quote removal
  → redirections and command execution
       function / builtin / PATH-resolved executable
```

You may remember the requested mnemonic “read → history → alias → tokenize → braces → tilde → variable → command substitution → arithmetic → splitting → globbing → quote removal → redirections → execute.” Keep two corrections attached: alias handling belongs to parsing, not an independent pre-tokenization pass; parameter, command, and arithmetic expansion are not three global sweeps over the line. Process substitution joins the expansion work where supported. Bash parses compound commands before running their bodies. Assignment-only commands also have special expansion/redirection rules. The [GNU expansion specification](https://www.gnu.org/s/bash/manual/html_node/Shell-Expansions.html) defines these boundaries; our measured examples establish the local behavior.

**[run on the Spark]**

```bash
set -x; echo {a,b}{1,2}; echo ~; v='red blue'; printf '<%s>\n' "$v"; printf '%s\n' "$(printf child)"; echo $((2**10)); IFS=:; v='a:b c'; printf '<%s>\n' $v; echo *.nothing; set +x
```

```text
+ echo a1 a2 b1 b2
a1 a2 b1 b2
+ echo /home/learner
/home/learner
+ v='red blue'
+ printf '<%s>\n' 'red blue'
<red blue>
++ printf child
+ printf '%s\n' child
child
+ echo 1024
1024
+ IFS=:
+ v='a:b c'
+ printf '<%s>\n' a 'b c'
<a>
<b c>
+ echo '*.nothing'
*.nothing
+ set +x
```


Read the trace: braces create words without consulting files; arithmetic produces text; IFS controls unquoted splitting; unmatched globs remain literal by default. Trace quotes represent argument boundaries, not characters passed to programs. Tracing exposes expanded commands, not every parser transition. Typed into an interactive shell, the one-liner leaves `IFS=:` in force afterwards; run `unset IFS` to restore default splitting.

**[run on the Spark]**

```bash
bash --noprofile --norc -O expand_aliases -c $'alias p=printf\np "alias=%s\\n" yes'
```

```text
alias=yes
```


Aliases replace eligible command words while parsing. Definition and use occupy separate lines in this proof. Prefer functions for argument-taking behavior. ([Aliases](https://www.gnu.org/software/bash/manual/html_node/Aliases.html) [from docs]) Revisit the B.1 model whenever quoting breaks: identify the lost boundary and the stage that lost it. SSH, regex, JSON, and arithmetic still introduce their own language rules.

Practice three five-minute blocks: retrieve yesterday’s operation, solve a new drill, explain one failure through B.1. Preserve the first prediction and result. Retry failed drills the following day. Each weekend, annotate a real script’s inputs, outputs, state changes, and failure policy without executing it.

## B.2 Muscle memory

> **Mental model:** `keyboard → terminal line discipline → Readline → complete command → Bash`.
> Editing changes an input buffer; execution starts only when that buffer is submitted.
> **Replace:** “every control key is a shell command.” Some keys belong to the terminal or tmux.
> **One-command proof:** list actual Readline function names below.

**[run on the Spark]**

```bash
bash --noprofile --norc -c 'bind -l 2>/dev/null | grep -E "^(beginning-of-line|end-of-line|reverse-search-history|yank)$"'
```

```text
beginning-of-line
end-of-line
reverse-search-history
yank
```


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

If Ctrl-S freezes the display, Ctrl-Q resumes terminal flow control. That is not evidence of stalled training. [prereq/linux/projects/02_terminal](../prereq/linux/projects/02_terminal/README.md) explains the deeper keyboard, PTY, and line-discipline boundary.

History shorthand: `!!` previous entry, `!$` last word, `!*` arguments, `^old^new` first textual replacement. Inspect expansions before mutations. `fc` edits and then executes history; `fc -l` only lists it. The controlled `history -p` proof expands without executing. Keep these shortcuts out of scripts.

**[run on the Spark]**

```bash
bash --noprofile --norc -c 'set -o history; history -s "printf one two"; history -p "!!" "!$" "!*" "^one^ONE"'
```

```text
printf one two
two
one two
printf ONE two
```


`HISTSIZE` bounds memory history; `HISTFILESIZE` bounds saved lines. `HISTCONTROL=ignoredups:ignorespace` suppresses adjacent duplicates and space-prefixed entries, not securely hidden commands. `shopt -s histappend` appends on exit; `HISTTIMEFORMAT='%F %T '` displays timestamps. ([Bash Variables](https://www.gnu.org/software/bash/manual/html_node/Bash-Variables.html) [from docs]) ([The Shopt Builtin](https://www.gnu.org/software/bash/manual/html_node/The-Shopt-Builtin.html) [from docs]) Avoid casually overwriting concurrent history with `history -w`. Follow [§28b.3](28b_spark_workstation_setup.md) (portable overview) for dotfiles.

Programmable completion understands subcommands through loaded functions. An executable’s presence does not prove completion is loaded. Git/Docker often ship definitions; uv offers `uv generate-shell-completion bash`. ([uv installation: shell autocompletion](https://docs.astral.sh/uv/getting-started/installation/) [from docs]) Review generated code and follow §28b.3 rather than editing dotfiles here. This probe only checks availability:

**[run on the Spark]**

```bash
for tool in git docker uv; do if command -v "$tool" >/dev/null; then printf '%s executable present\n' "$tool"; else printf '%s absent\n' "$tool"; fi; done; for file in /usr/share/bash-completion/completions/git /usr/share/bash-completion/completions/docker; do if [[ -f $file ]]; then printf '%s present\n' "$file"; else printf '%s absent\n' "$file"; fi; done
```

```text
git executable present
docker executable present
uv executable present
/usr/share/bash-completion/completions/git present
/usr/share/bash-completion/completions/docker present
```


Aliases abbreviate fixed text; functions accept and validate arguments. `cd -` uses `$OLDPWD`; pushd/popd maintain a stack. `$_` holds the last argument but intervening commands overwrite it. `CDPATH` changes relative cd search and can add stdout: neutralize it with `CDPATH=` when capturing directories.

**[run on the Spark]**

```bash
(cd code; pushd day0 >/dev/null; printf '%s\n' "${PWD##*/}"; popd >/dev/null; printf '%s\n' "${PWD##*/}"; cd - >/dev/null; printf '%s\n' "${OLDPWD##*/}"); printf '%s\n' last_argument; printf '%s\n' "$_"
```

```text
day0
code
code
last_argument
last_argument
```


Five-minute drill: type a harmless long-path printf; edit both ends without arrows; replace a middle argument; kill/yank its suffix; retrieve with Ctrl-R; cancel with Ctrl-G; complete the path; navigate away and return with `cd -`. Judge buffer accuracy before speed.

## B.3 Quoting, completely

> **Mental model:** `one source word → expansion → one or many argv elements`.
> Quotes preserve boundaries while choosing which expansions remain active.
> **Replace:** “quotes become part of the filename.” Syntax quotes normally disappear before execution.
> **One-command proof:** compare quoted and unquoted expansion against real hostile-looking filenames.

**[run on the Spark]**

```bash
d=$(mktemp -d work/day0/bash/tmp/quote.XXXXXX); (cd "$d"; touch 'loss best*' 'loss best1' best1; v='loss best*'; printf 'unquoted:\n'; printf '<%s>\n' $v; printf 'quoted:\n'; printf '<%s>\n' "$v"); rm -rf -- "$d"
```

```text
unquoted:
<loss>
<best1>
quoted:
<loss best*>
```


Single quotes preserve every enclosed character literally. A single quote cannot occur inside them; close the quote, represent the apostrophe separately, and reopen. Double quotes preserve spaces and glob characters while allowing parameter expansion, command substitution, and arithmetic. Backslash has a limited special role inside double quotes: it escapes only a following dollar, backtick, double quote, backslash, or newline, and is otherwise kept literally. ([Double Quotes](https://www.gnu.org/software/bash/manual/html_node/Double-Quotes.html) [from docs]) In an interactive shell `!` is also special inside double quotes (history expansion). Outside quotes, backslash protects the following character. `$'…'` decodes ANSI-C escapes such as newline and tab before passing the resulting single word.

Unquoted does not mean “expand variables normally.” It means eligible results can undergo **word splitting and then globbing**, the two dangerous stages in B.1. A variable containing `loss best*` first becomes `loss` and `best*`; the latter can match filenames. A literal star protected by `"$var"` remains a literal star. The correct default is `"$var"` and `"${array[@]}"` whenever constructing arguments. Assignment context and `[[ … ]]` do not perform ordinary splitting/globbing, but using those exceptions deliberately is different from forgetting quotes.

**[run on the Spark]**

```bash
set -- 'red blue' '' '*'; printf '@:\n'; printf '<%s>\n' "$@"; printf '*:\n'; printf '<%s>\n' "$*"; printf 'unquoted star:\n'; (set -f; printf '<%s>\n' $*)
```

```text
@:
<red blue>
<>
<*>
*:
<red blue  *>
unquoted star:
<red>
<blue>
<*>
```


`"$@"` forwards each argument separately, retaining empty arguments. Unquoted `$*` (like unquoted `$@`) yields each argument as a separate word, then each undergoes splitting/globbing and empty arguments vanish. `"$*"` joins into one word using the first character of `IFS`. ([Special Parameters](https://www.gnu.org/software/bash/manual/html_node/Special-Parameters.html) [from docs]) It is appropriate for a human-readable summary, not for launching another program. A command string containing quote characters is still data; Bash does not reinterpret quotes produced by parameter expansion as syntax. Adding `eval` creates a second parse and turns data into code. Prefer arrays instead.

Command substitution captures stdout and removes trailing newlines. ([Command Substitution](https://www.gnu.org/software/bash/manual/html_node/Command-Substitution.html) [from docs]) Its inner program has its own quoting context. Thus `"$(wc -l < "$p")"` correctly quotes both the outer result and the inner pathname. It cannot preserve arbitrary binary data: Bash variables cannot contain NUL bytes. If exact trailing newlines or binary framing matter, keep data in a file or pipe.

**[run on the Spark]**

```bash
p='runs/36/sweep-lr0.001-s0/metrics.jsonl'; printf 'records=%s\n' "$(wc -l < "$p")"; bash -c 'bash -c "printf \"%s\\n\" \"\$1\"" inner "$1"' outer 'a b*'
```

```text
records=4
a b*
```


SSH adds another parser. In the schematic `ssh host 'bash -c "…"'`, first your local shell removes its single quotes; then the remote login shell parses `bash -c "…"`; then the new Bash parses the program passed after `-c`. Mark every dollar sign with the layer that must expand it. Outer single quotes prevent local expansion, but double quotes parsed remotely can still expand variables before the inner Bash runs. A backslash can defer that expansion another level. The local nested-Bash proof above exercises the parsing without making a network connection.

The actual repo's remote_run.sh (not included in public edition) uses a quoted heredoc and `bash -s`, with `printf '%q '` protecting arguments in the string SSH sends. Its comments correctly acknowledge that SSH joins command arguments into remote source text. `%q` emits Bash-compatible syntax; do not claim it works with every remote login shell. The tmux command inside that script adds another parser. Its names and command strings must be treated as trusted code or validated carefully; a nice outer quote does not make every inner interpolation safe.

**[run on the Spark]**

```bash
v=Spark
cat <<EOF
expanded: $v
EOF
cat <<'EOF'
literal: $v
EOF
```

```text
expanded: Spark
literal: $v
```


A quoted heredoc delimiter, `<<'EOF'`, disables expansion in its body. An unquoted delimiter allows parameter, command, and arithmetic expansions; ordinary double quotes written in the body are data, not an independent quoting shield. `<<-EOF` strips leading tab bytes, not spaces. ([Redirections](https://www.gnu.org/software/bash/manual/html_node/Redirections.html) [from docs]) A here-string, `<<< "$value"`, supplies the value plus a newline. Neither is a byte-exact replacement for every file protocol.

Regex tools create a second language boundary. Single-quote a fixed `grep -E` expression so Bash does not expand its characters. In basic `sed`, capture groups usually use `\(…\)` and replacement `\1`; with `sed -E`, use `(…)`. Replacement `&` means the complete match. An embedded slash can terminate `s/old/new/`; choose a different delimiter and still escape replacement ampersands and backslashes when interpolating arbitrary data. Use `grep -F` when the pattern is literal text. `--` stops option recognition in programs that support it, so a filename beginning with a dash remains a filename. Quoting alone does not solve option injection.

Twelve puzzles follow. Cover the output first, predict argv or stdout, and name the expansion stage responsible. Each observed answer follows its own command; the explanations are: boundary preserved, boundary split, single-quoted literal, decoded tab, argument vector, joined word, semicolon remains data, trailing-newline removal, nested quoting, sed's capture language, option termination, and the `bash -c` positional-argument boundary.

**Puzzle 1.**

**[run on the Spark]**

```bash
v='a b'; printf '<%s>\n' "$v"
```

```text
<a b>
```


**Puzzle 2.**

**[run on the Spark]**

```bash
v='a b'; printf '<%s>\n' $v
```

```text
<a>
<b>
```


**Puzzle 3.**

**[run on the Spark]**

```bash
v='*'; printf '%s\n' '$v'
```

```text
$v
```


**Puzzle 4.**

**[run on the Spark]**

```bash
printf '<%s>\n' $'a\tb'
```

```text
<a	b>
```


**Puzzle 5.**

**[run on the Spark]**

```bash
set -- a 'b c'; printf '<%s>\n' "$@"
```

```text
<a>
<b c>
```


**Puzzle 6.**

**[run on the Spark]**

```bash
set -- a 'b c'; printf '<%s>\n' "$*"
```

```text
<a b c>
```


**Puzzle 7.**

**[run on the Spark]**

```bash
x='one; echo two'; printf '%s\n' "$x"
```

```text
one; echo two
```


**Puzzle 8.**

**[run on the Spark]**

```bash
printf '%s\n' "$(printf 'x\n\n')"
```

```text
x
```


**Puzzle 9.**

**[run on the Spark]**

```bash
v='a b'; printf '%s\n' "$(printf '<%s>' "$v")"
```

```text
<a b>
```


**Puzzle 10.**

**[run on the Spark]**

```bash
printf '%s\n' 'loss=2.5' | sed 's/loss=\(.*\)/value=\1/'
```

```text
value=2.5
```


**Puzzle 11.**

**[run on the Spark]**

```bash
printf '%s\n' '-n' | grep -- '-n'
```

```text
-n
```


**Puzzle 12.**

**[run on the Spark]**

```bash
bash -c 'printf "<%s>\n" "$1"' tag 'a b'
```

```text
<a b>
```


## B.4 Variables and parameter expansion

> **Mental model:** `shell variables ⊃ exported environment; arrays ≠ strings`.
> A variable belongs to a shell; export copies selected values into child environments.
> **Replace:** “export makes a variable global across running processes.” Children cannot rewrite the parent.
> **One-command proof:** assignments, defaults, trimming, and indirection below.

**[run on the Spark]**

```bash
unset v; printf 'default=%s\n' "${v:-cpu}"; : "${v:=spark}"; printf 'assigned=%s alternate=%s length=%s\n' "$v" "${v:+present}" "${#v}"; p=runs/36/best.pt; printf '%s %s %s\n' "${p##*/}" "${p%/*}" "${p%.pt}"; printf '%s %s %s\n' "${p/runs/logs}" "${v^^}" "${v:1:3}"; name=v; printf '%s\n' "${!name}"; RUN_A=1; RUN_B=2; printf '%s\n' "${!RUN_@}"
```

```text
default=cpu
assigned=spark alternate=present length=5
best.pt runs/36 runs/36/best
logs/36/best.pt SPARK par
spark
RUN_A
RUN_B
```


Assignments have no spaces around `=`; `name = value` tries to execute `name`. `name=value command` provides a command-local environment value. Distinguish unset, empty, and nonempty. `local` creates a function binding; `readonly` or `declare -r` prevents reassignment. Declaration flags `-x`, `-i`, `-a`, `-A` mean exported, integer, indexed array, associative array. Inside a function, `declare` (like `local`) creates a local variable unless you add `-g`.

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

**[run on the Spark]**

```bash
a=('lr 1' '' '*'); a+=(done); printf 'n=%s last=%s\n' "${#a[@]}" "${a[-1]}"; printf '<%s>\n' "${a[@]:1:2}"; declare -A rate=([spark]=1 [cloud]=4); printf 'cloud=%s\n' "${rate[cloud]}"; mapfile -t rows < runs/36/sweep-lr0.001-s0/metrics.jsonl; printf 'records=%s\n' "${#rows[@]}"; IFS=: read -r -a parts <<< 'host:22'; printf '%s\n' "${parts[@]}"
```

```text
n=4 last=done
<>
<*>
cloud=4
records=4
host
22
```


Represent argv as `cmd=(python train.py --out "$out")`; append `cmd+=(--resume "$checkpoint")`; execute `"${cmd[@]}"`. Indexed arrays can be sparse: count need not equal largest index plus one. Associative-array order is unspecified; sort keys for reports.

`mapfile`/`readarray` collect bounded input lines into an array; `-t` removes delimiters. `IFS=: read -r -a parts` splits fields. Whitespace delimiters collapse, so tab-IFS read is not strict TSV parsing. The [record audit](../prereq/linux/labs/01_bash/README.md) teaches exact delimiters, NUL rejection, bounds, and producer completion.

**[run on the Spark]**

```bash
declare -i n=2; n+=3; declare -r label=Spark; declare -x COURSE_VISIBLE=yes; bash -c 'printf "export=%s\n" "$COURSE_VISIBLE"'; printf -v name 'run-%s-%03d' "$label" "$n"; printf '%s\n' "$name"; printf '%q\n' 'a b*'; let 'n+=1'; ((n+=1)); printf 'n=%s\n' "$n"
```

```text
export=yes
run-Spark-005
a\ b\*
n=7
```


`$((…))` produces a number as text. `((…))` is a command whose status is zero when the arithmetic result is nonzero. `let` is another arithmetic command with the same truth convention; it offers little advantage over explicit arithmetic syntax. Bash integer arithmetic truncates division and has finite width. ([Shell Arithmetic](https://www.gnu.org/software/bash/manual/html_node/Shell-Arithmetic.html) [from docs]) It is not a floating-point statistics language. `declare -i` also evaluates assignments arithmetically, so it is unsuitable as a validator of arbitrary text.

Validate digit grammar and length before arithmetic. Leading zero can select octal; `10#` requests decimal. Quotes do not prevent arithmetic interpretation. `printf -v` assigns without a subprocess; `%q` serializes Bash syntax, `%s` prints data. Keep data out of the format string.

Ten checked expansion drills: suffix removal (6), basename (8), uppercase (9), substring (10), slash replacement (11), length (12), argv append (13), last element (14), decimal validation (18), and dated seed naming (48). Explain why each needs no subprocess and where a dedicated parser would become clearer.

## B.5 Control flow and tests

> **Mental model:** `command → status; status zero selects the success branch`.
> A condition is a command, not necessarily a special boolean expression.
> **Replace:** “zero means false everywhere.” Shell success is zero; arithmetic truth is converted to status.
> **One-command proof:** compare string, integer, and file tests.

**[run on the Spark]**

```bash
x=run-007; if [[ $x == run-* && $x =~ ^run-([0-9]+)$ ]]; then printf 'digits=%s\n' "${BASH_REMATCH[1]}"; fi; [[ 10 < 2 ]]; printf 'string-status=%s\n' "$?"; ((10 < 2)); printf 'integer-status=%s\n' "$?"; [[ -f runs/36/sweep_summary.json ]]; printf 'file-status=%s\n' "$?"
```

```text
digits=007
string-status=0
integer-status=1
file-status=0
```

The last test reads `runs/36/sweep_summary.json`. Git does not track that file; Chapter 36's sweep driver (`code/nvidia/sweep.py`) writes it. On a clone without it the last line is `file-status=1` **[run here]**.


`[` is a command, commonly a builtin, whose final argument must be `]`. It needs correctly separated and quoted operands. `[[` is Bash syntax: it avoids ordinary splitting and globbing of expanded operands, supports pattern and regex tests, and expresses conjunction without confusing `test` argument counts. Prefer `[[ … ]]` in Bash scripts; use properly quoted `[ … ]` for portable `sh`. Inside `[[ $x == pattern ]]`, an unquoted right side is a glob pattern; quoting that right side requests literal matching. Inside `[[ $x =~ regex ]]`, an unquoted expression is an extended regex; quoting it changes matching semantics. ([Conditional Constructs](https://www.gnu.org/software/bash/manual/html_node/Conditional-Constructs.html) [from docs])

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
| `!`, `&&`, `\|\|` in `[[` | negation, conjunction, disjunction | group explicitly when unclear |

`BASH_REMATCH[0]` holds the whole regex match; later elements hold groups. Save them before another regex test. `if`/`elif` chooses the first successful command. `case` uses glob patterns and ordinary `;;` arm terminators; it suits options and file types, not regex replacement.

**[run on the Spark]**

```bash
n=0; printf 'a\nb\n' | while IFS= read -r line; do n=$((n+1)); done; printf 'pipe=%s\n' "$n"; while IFS= read -r line; do n=$((n+1)); done < <(printf 'a\nb\n'); printf 'redirect=%s\n' "$n"; for ((i=0;i<3;i++)); do ((i==1)) && continue; printf 'i=%s\n' "$i"; done; shopt -s nullglob; a=(runs/36/*.nothing); printf 'matches=%s\n' "${#a[@]}"
```

```text
pipe=0
redirect=2
i=0
i=2
matches=0
```


List `for` iterates expanded words; C-style `for` performs arithmetic initialization, condition, and update. For files, quote the directory prefix, leave the pattern suffix unquoted: `"$dir"/*.json`. `nullglob` turns no match into no words. Hidden files need a separate `dotglob` policy.

Looping over `$(…)` requires a restricted producer contract permitting splitting and forbidding glob characters. Trusted `seq` output qualifies; arithmetic loops are simpler. `$(ls)` and arbitrary filenames do not. Choose glob arrays, text records, or NUL framing according to the data.

`while IFS= read -r line || [[ -n $line ]]` preserves whitespace, backslashes, and final fragments. Redirect into the loop to retain counters; a piped loop normally runs in a subshell. `< <(producer)` preserves loop state but not automatic producer-status checking. Stage or explicitly wait when completion matters.

`until` repeats while its condition fails; `break` exits and `continue` advances. `select` prints a numbered menu and prompt to stderr. ([Conditional Constructs](https://www.gnu.org/software/bash/manual/html_node/Conditional-Constructs.html) [from docs]) `REPLY` preserves the typed text; validate the selected variable because invalid choices can leave it empty.

**[run on the Spark]**

```bash
PS3='choose> '; select word in inspect quit; do printf 'selected=%s\n' "$word"; break; done <<< 1
```

```text
1) inspect
2) quit
choose> selected=inspect
```


The [launcher](../code/day0/bash/launch_v2.sh) supplies a complete `getopts` example: a leading colon in the option string selects explicit error handling; `n` is a flag; `r:` and `t:` require arguments. Each successful call advances `OPTIND`; after the loop, shifting by `OPTIND-1` removes parsed options. `OPTARG` holds a value or offending option character. `:` reports a missing value; `?` reports an unknown option. ([Bourne Shell Builtins: getopts](https://www.gnu.org/software/bash/manual/html_node/Bourne-Shell-Builtins.html) [from docs]) `getopts` does not natively implement GNU long options: the launcher normalizes recognized long flags first and preserves everything after `--` as command data.

Statuses form an API. `true` and `:` return success; `false` fails. `:` is also a useful explicit no-op in branches and defaulting expressions. Reserve nonzero codes for distinguishable failures and document them. `exit` terminates the script; a function generally uses `return`. Save `$?` immediately. In `if ! command; then`, `$?` describes the negated condition, so it is already zero: use an ordinary `if command; then … else rc=$?` when the original failure code matters.

## B.6 Functions, scope and return values

> **Mental model:** `function call = same shell + new positional parameters + optional local bindings`.
> A function returns a small status; its data must travel through an explicit channel.
> **Replace:** “return prints a Python-like object.” It sets an exit status.
> **One-command proof:** local bindings and a subshell behave differently.

**[run on the Spark]**

```bash
label=outer; change() { label=changed; }; f() { local label=local; change; printf 'function=%s\n' "$label"; }; f; (label=child); printf 'parent=%s\n' "$label"; fact() { if (($1 <= 1)); then printf 1; else printf '%s' "$(( $1 * $(fact "$(($1-1))") ))"; fi; }; printf 'factorial=%s\n' "$(fact 5)"
```

```text
function=changed
parent=outer
factorial=120
```


Both `name() { …; }` and `function name { …; }` define functions. Prefer the first. Functions normally run in the current shell, but pipelines/substitutions can create child contexts. Calls replace positional parameters while `$0` still names the script. `FUNCNAME`, `BASH_SOURCE`, and `BASH_LINENO` describe names, source files, and call locations.

Locals use dynamic scope: `change` can mutate its caller’s local label, leaving the global unchanged. ([Shell Functions](https://www.gnu.org/software/bash/manual/html_node/Shell-Functions.html) [from docs]) Use distinctive local names and documented output-variable conventions. Hidden global mutations make libraries difficult to reason about.

Return data on stdout, success through status, or in a documented output variable. Command substitution strips trailing newlines. `local value=$(produce)` can mask failure behind declaration success: declare first and test assignment. The factorial proof illustrates recursion, not efficient shell computation.

**[run on the Spark]**

```bash
source code/day0/bash/lib.sh; type -t log; type -t printf; type -t if; command printf 'builtin still allowed\n'; builtin printf 'explicit builtin\n'; (enable -n printf; type -t printf); hash -r; hash -t cat 2>/dev/null || printf 'cat not cached\n'; f() { printf 'exported function\n'; }; export -f f; bash -c f; declare -f f
```

```text
function
builtin
keyword
builtin still allowed
explicit builtin
file
cat not cached
exported function
f () 
{ 
    printf 'exported function\n'
}
```


Sourcing executes inside the caller, so libraries should avoid surprise options or work. `declare -f` prints definitions; `type` explains resolution. `export -f` passes functions to child Bash through Bash-specific environment encoding, not to Python, dash, or already-running processes.

“Alias → keyword → function → builtin → PATH” combines phases: aliases/keywords belong to parsing; execution searches functions, builtins, then PATH. ([Command Search and Execution](https://www.gnu.org/software/bash/manual/html_node/Command-Search-and-Execution.html) [from docs]) `command` bypasses functions but may use a builtin; `builtin` explicitly requests one. `enable -n` disables one in that shell. `hash` caches paths; `hash -t` inspects and `hash -r` clears them.

For “command not found,” inspect the actual PATH and lookup context before reinstalling anything. Cron, SSH, an interactive shell, and an activated venv can inherit different state; §28b.3 explains startup files.

## B.7 Redirection, pipes and process substitution, deeply

> **Mental model:** `process fd 0 ← input; fd 1 → data; fd 2 → diagnostics`.
> A file descriptor is a numbered connection, and redirection rewires connections in order.
> **Replace:** “2>&1 permanently means follow stdout.” It duplicates stdout's current destination.
> **One-command proof:** the two orderings below produce different destinations.

**[run on the Spark]**

```bash
d=$(mktemp -d work/day0/bash/tmp/fd.XXXXXX); emit() { printf 'DATA\n'; printf 'NOTE\n' >&2; }; emit >"$d/both" 2>&1; emit 2>&1 >"$d/data"; printf 'both:\n'; cat "$d/both"; printf 'data:\n'; cat "$d/data"; exec 3<"$d/data"; IFS= read -r line <&3; exec 3<&-; printf 'fd3=%s\n' "$line"; rm -rf -- "$d"
```

```text
NOTE
both:
DATA
NOTE
data:
DATA
fd3=DATA
```


`>` opens a destination for writing and truncates an existing regular file before the command starts. `>>` opens for append. `<` opens for reading. `2>&1` duplicates descriptor one onto descriptor two. Therefore `>log 2>&1` combines both streams in the log, while `2>&1 >log` leaves stderr on the old stdout destination. `&>log` is Bash shorthand for combined redirection. `|` connects the left command's stdout to the right command's stdin; `|&` additionally redirects stderr into that pipe after the command's explicit redirections. ([Redirections](https://www.gnu.org/software/bash/manual/html_node/Redirections.html) [from docs]) ([Pipelines](https://www.gnu.org/software/bash/manual/html_node/Pipelines.html) [from docs])

Extra descriptors let you retain independent streams: `exec 3<file` opens input descriptor three in the current shell; `read … <&3` reads it; `exec 3<&-` closes it. An `exec` with only redirections changes the shell's descriptors; with a command, it replaces the shell process image. `/dev/null` consumes writes and yields EOF on reads. `/dev/stdin` refers to the current standard input connection. These names are interfaces to connections, not substitutes for understanding who owns the open stream.

`set -o noclobber` rejects ordinary `>` overwrites of existing regular files; `>|` overrides it. It does not cover append, programs opening their own files, or every race. Preserve evidence with unique run directories. Never redirect a transformation back onto its input: truncation precedes reading.

**[run on the Spark]**

```bash
set -o pipefail; (exit 7) | (exit 3) | cat; observed=("$?" "${PIPESTATUS[@]}"); printf 'aggregate and stages: %s\n' "${observed[*]}"; diff <(printf 'a\nb\n') <(printf 'a\nb\n'); printf 'diff status=%s\n' "$?"
```

```text
aggregate and stages: 3 7 3 0
diff status=0
```


Without `pipefail`, a pipeline normally reports the last stage's status. With it, the rightmost nonzero stage determines failure, independent of completion order. ([Pipelines](https://www.gnu.org/software/bash/manual/html_node/Pipelines.html) [from docs]) `PIPESTATUS` exposes each stage's status. Copy it immediately, along with `$?` if needed, in one assignment. Even a diagnostic `printf` or a separate assignment updates the status evidence. `grep -q` and `head` can close input early; an upstream writer may receive SIGPIPE. Decide whether early termination is expected instead of blindly treating every nonzero pipeline status as data corruption.

`tee` copies input to stdout and files. The orchestrator idiom `exec > >(tee log) 2>&1` redirects subsequent shell output through an asynchronous logger, whose status is not automatically aggregated. The proof saves its PID, closes writers, and waits. A direct per-command pipeline simplifies critical status accounting.

**[run on the Spark]**

```bash
d=$(mktemp -d work/day0/bash/tmp/tee.XXXXXX); (exec > >(tee "$d/log") 2>&1; logger=$!; printf 'stdout\n'; printf 'stderr\n' >&2; exec 1>&- 2>&-; wait "$logger"); printf 'saved lines='; wc -l < "$d/log"; rm -rf -- "$d"
```

```text
stdout
stderr
saved lines=2
```


Process substitution `<(producer)` provides a filename-like path from which another command reads producer output; `>(consumer)` provides a writing path. `diff <(…) <(…)` is concise for bounded stream comparisons. These processes are asynchronous, and a successful `diff` does not prove that both producers completed successfully. ([Process Substitution](https://www.gnu.org/software/bash/manual/html_node/Process-Substitution.html) [from docs]) For an important report, stage producer results, check their statuses, then compare the files.

**[run on the Spark]**

```bash
printf '%s\0' 'a b' '*' '' | xargs -0 -n 1 -P 1 printf '<%s>\n'; printf 'runA\nrunB\n' | xargs -I{} printf 'inspect %s\n' '{}'
```

```text
<a b>
<*>
<>
inspect runA
inspect runB
```


`xargs` constructs argv; its default whitespace/quote parser is unsuitable for arbitrary filenames. Use `find -print0 | xargs -0`; `-n` limits arguments, `-P` concurrent invocations, `-I{}` performs substitution and changes batching. GNU `-r` avoids empty-input execution. `find -exec command {} +` directly preserves argv. Neither gives a filesystem snapshot.

**[run on the Spark]**

```bash
d=$(mktemp -d work/day0/bash/tmp/fifo.XXXXXX); mkfifo "$d/pipe"; cat <"$d/pipe" & pid=$!; printf 'fifo message\n' >"$d/pipe"; wait "$pid"; rm -rf -- "$d"
```

```text
fifo message
```


`mkfifo` creates a named pipe, not persistent file contents. Reader and writer must rendezvous; start the reader before opening the writer. Wait for owned processes. Use an ordinary pipeline when a named rendezvous adds no value.

**[run on the Spark]**

```bash
for cmd in parallel unbuffer checkbashisms stdbuf script; do if command -v "$cmd" >/dev/null; then printf '%s present\n' "$cmd"; else printf '%s absent\n' "$cmd"; fi; done
```

```text
parallel absent
unbuffer absent
checkbashisms present
stdbuf present
script present
```


GNU `parallel` is **[expected if absent]**: it offers richer job scheduling and result grouping, but no output from an uninstalled command is invented here. `stdbuf -oL` requests line buffering for compatible programs using standard C I/O. It cannot override every runtime or a program that reconfigures its own buffering. ([coreutils: stdbuf](https://www.gnu.org/software/coreutils/manual/html_node/stdbuf-invocation.html) [from docs]) `unbuffer` is **[expected if absent]** and uses a pseudo-terminal approach. Python's `-u` or `PYTHONUNBUFFERED=1` is the explicit producer-side choice used in this repo. See [§27.2](27_linux_and_ssh.md) (portable overview) for the introductory pipe/log story.

`script` records terminal controls; tee only copies streams. Prefer plain logs for parsing. Interactive recording is **(unverified)** here.

## B.8 Subshells, groups, jobs, signals

> **Mental model:** `parent shell → owned child PID → wait → terminal status`.
> A child inherits state but has its own lifetime; launching is not completion.
> **Replace:** “background means detached and successful.” It only means the parent does not wait immediately.
> **One-command proof:** scope, child status, cleanup, and timeout below.

**[run on the Spark]**

```bash
v=parent; (v=child; printf 'subshell=%s\n' "$v"); { v=group; }; printf 'parent=%s\n' "$v"; (exit 7) & pid=$!; if wait "$pid"; then :; else printf 'child status=%s\n' "$?"; fi; bash -c 'trap "printf cleanup\\\\n" EXIT; exit 3'; printf 'trap status=%s\n' "$?"; kill -l TERM; timeout 0.05 sleep 1; printf 'timeout status=%s\n' "$?"
```

```text
subshell=child
parent=group
child status=7
cleanup
trap status=3
15
timeout status=124
```


Parentheses run a group in a subshell environment. Braces group commands in the current shell and need syntactic separators before the closing brace. `$$` identifies the invoking shell and can remain unchanged inside a Bash subshell; `$BASHPID` identifies the current Bash process. ([Special Parameters](https://www.gnu.org/software/bash/manual/html_node/Special-Parameters.html) [from docs]) ([Bash Variables](https://www.gnu.org/software/bash/manual/html_node/Bash-Variables.html) [from docs]) `$!` is the most recent asynchronous job PID; `$?` is the most recent status; `$-` lists enabled shell option letters. Save the value when you acquire ownership, before another command changes it.

Appending `&` starts asynchronous work. `wait "$pid"` both synchronizes with a child and obtains its status. Bare `wait` waits for jobs but is inadequate when you must preserve each failure. `jobs` lists the interactive shell's job table, `fg` brings a job to the terminal foreground, and `bg` continues a stopped job in the background. These depend on job control, which is usually disabled in scripts. A stopped process and a slow process are different diagnoses.

`disown` changes job-table/hangup handling; `nohup` ignores SIGHUP and may redirect terminal streams. Neither supervises completion. Use explicit `</dev/null` and log destinations. `setsid` changes session relationships without adding restart or resource policy. Use Chapter 27’s tmux workflow for interactive research.

Signals notify processes asynchronously. `kill` sends one: TERM requests termination, INT commonly reflects Ctrl-C, and KILL cannot be caught. `kill -l` lists them. Use an owned PID, not broad name matching; a PID can be reused after its process exits.

EXIT traps clean up on shell exit. ERR follows errexit-like exceptions; `set -E` enables inheritance. ([The Set Builtin](https://www.gnu.org/software/bash/manual/html_node/The-Set-Builtin.html) [from docs]) INT/TERM handlers must deliberately terminate or resume. `trap - INT` restores default handling. SIGKILL, power loss, and arbitrary descendants defeat universal cleanup guarantees.

`timeout --kill-after` bounds and escalates termination. ([coreutils: timeout](https://www.gnu.org/software/coreutils/manual/html_node/timeout-invocation.html) [from docs]) `flock lock timeout 600 cmd` starts the runtime allowance after admission. Reversing the order charges queue wait too: wrong for that runtime policy, valid for a total deadline. `flock -w` separately bounds waiting. The CPU demo lock cannot replace the machine GPU lock.

**[run on the Spark]**

```bash
bash code/day0/bash/templates/pool.sh 2
```

```text
pool failures=0
```


Read [pool.sh](../code/day0/bash/templates/pool.sh): register each `$!` in an associative array, wait with `wait -n -p done_pid` at capacity, ([Job Control Builtins](https://www.gnu.org/software/bash/manual/html_node/Job-Control-Builtins.html) [from docs]) remove that PID, accumulate failures, and drain the remainder. EXIT cleanup terminates/waits for owned direct children. It does not supervise arbitrary grandchildren. Make a fixed child fail and check aggregation before adaptation.

`coproc` exposes a child’s pipe endpoints for bidirectional communication. Know the term; choose Python when framing, cancellation, retries, and several conversations dominate the script.

## B.9 The text toolkit, as a progression

> **Mental model:** `question → record grammar → selection → transformation → aggregation → evidence`.
> Tools operate on declared records and fields; they do not understand “training runs” automatically.
> **Replace:** “extract every number and average them.” Identify the metric and sampling convention first.
> **One-command proof:** questions 4–7 separate validation minima, throughput, and sampled training loss.

Identify the record schema before parsing: JSONL contains one object per line; JSON may contain one entire array. The requested runs/36, multigpu, and H100 logs exist. `runs/27b/laptop_measurements.log` is absent; no missing measurement is invented.

`grep` selects records. `-F` means literal strings; `-E` extended regex; `-P` PCRE where supported; `-o` prints matching portions; `-c` counts matching lines rather than individual matches; `-n` prefixes line numbers. `-A`/`-B` show context after/before, `-v` inverts selection, `-w` requests word boundaries, `-l` prints matching filenames, and `-r` recursively searches directories. Restrict recursive searches to intended text trees rather than scanning checkpoints and downloaded binaries. A no-match status of one is often an expected answer, while a read error is different. ([GNU grep manual, Exit Status](https://www.gnu.org/software/grep/manual/grep.html#Exit-Status) [from docs])

`sed` transforms streams. `-n` suppresses default printing; an address range such as `2,4p` prints selected records; `s///` substitutes; `&` in replacement means the full match; capture references recover groups. Several `-e` arguments compose transformations. `y/abc/ABC/` transliterates individual characters. `sed -i.bak` edits with a backup under GNU sed; practice only on an owned copy, inspect the diff, and remember that editing grammar differs across platforms. A successful command can still make a semantically wrong change.

`awk` is a record-processing language. `$1` is the first field, `$0` the whole record, `NF` the field count, and `NR` the running record number. A pattern selects records and its action updates state or prints. `BEGIN` initializes before input, `END` reports afterward. Associative arrays collect counts or grouped totals. `printf` controls decimal precision and alignment. Always handle empty input before dividing by a count. A mean over logged checkpoints is a mean of those samples, not automatically a time-weighted or token-weighted training mean.

`cut` selects simple delimited fields; `tr` translates or squeezes characters; `sort -k` selects keys, `-n` numeric order, `-h` human-unit order, `-u` uniqueness, and `-t` a delimiter. `uniq -c` counts adjacent runs of identical records, so sort first when grouping an unordered stream. ([coreutils: uniq](https://www.gnu.org/software/coreutils/manual/html_node/uniq-invocation.html) [from docs]) `wc` counts lines, words, or bytes; line count counts newline delimiters and can differ from a parser accepting a final unterminated record. `head` selects initial records; `tail -n +k` starts at record k; `tail -f` follows appended output until interrupted. Following a file is interactive and has no finite completion result unless you bound it.

`paste` combines by line position; `join` combines by matching sorted keys. `column -t` aligns a display, not a machine-readable interchange format. `comm` compares sorted sets of lines, and `diff` explains sequence changes. `jq` parses JSON structurally and should replace regex-based JSON extraction. `date -d` performs GNU date arithmetic; set UTC for reproducible calendar examples. `seq` produces numeric sequences; `shuf` randomizes records and needs a controlled random source for repeatable sampling. `bc` handles decimal arithmetic, while `numfmt` converts byte-unit displays. None changes what a measurement actually means.

These thirty queries report a changing checkout snapshot. Question 12 excludes this course output and uses NUL records until display; newline filenames make that display ambiguous. Question 13 only surveys existing chapters. Question 3 counts physical first words, not parsed command names.

**1. How many historical command entries exist?**

**[run on the Spark]**

```bash
grep -c '^## [0-9]' runs/28b_session_commands.md
```

```text
245
```


**2. How many fenced commands contain a pipe character?**

**[run on the Spark]**

```bash
awk '/^```bash$/ {inside=1; has=0; total++; next} /^```$/ && inside {pipes+=has; inside=0} inside && index($0,"|") {has=1} END {printf "blocks=%d pipe-text=%d without=%d\n",total,pipes,total-pipes}' runs/28b_session_commands.md
```

```text
blocks=245 pipe-text=193 without=52
```

This answers the 🧠 question's first half exactly. It cannot answer the second (how many are shell pipelines): `index($0,"|")` cannot tell `a | b` from `a || b` or a quoted `\|`. The 🔬 experiment estimates that number from a labelled sample.


**3. Which first words occur most often? (First physical line per entry.)**

**[run on the Spark]**

```bash
awk '/^```bash$/ {getline; print $1}' runs/28b_session_commands.md | sort | uniq -c | sort -nr | head -n 8
```

```text
     56 ssh
     32 python3
     19 cd
     15 sed
     14 until
     13 cat
     12 OMP_NUM_THREADS=4
     11 .venv/bin/python
```


**4. What is the best validation loss in each sweep directory?**

**[run on the Spark]**

```bash
for f in runs/36/sweep-*/metrics.jsonl; do printf '%s\t' "${f%/*}"; jq -s 'map(.val_loss) | min' "$f"; done
```

```text
runs/36/sweep-lr0.0003-s0	3.2199034690856934
runs/36/sweep-lr0.001-s0	2.9057812094688416
runs/36/sweep-lr0.003-s0	3.0183922052383423
```


**5. Which sweep has the lowest recorded best loss?**

**[run on the Spark]**

```bash
jq -r 'min_by(.best_val) | [.name,.best_val] | @tsv' runs/36/sweep_summary.json
```

```text
sweep-lr0.001-s0	2.9057812094688416
```

Question 5 reads the same untracked `runs/36/sweep_summary.json`. Without the file, `jq` prints `Could not open file` and exits with status 2. The tracked metrics give the same answer **[run here]**:

```bash
for f in runs/36/sweep-*/metrics.jsonl; do printf '%s\t' "${f%/*}"; jq -s 'map(.val_loss) | min' "$f"; done | sort -t$'\t' -k2,2n | head -n 1
```

```text
runs/36/sweep-lr0.001-s0	2.9057812094688416
```


**6. What is final cumulative throughput by L40S world size?**

**[run on the Spark]**

```bash
for n in 1 2 4; do awk -v n="$n" '{for(i=2;i<=NF;i++) if($i=="tok/s") v=$(i-1)} END {print n,v}' "runs/multigpu/ddp-$n.txt"; done
```

```text
1 29913
2 50682
4 39556
```


**7. What are the mean and maximum sampled world-one losses?**

**[run on the Spark]**

```bash
awk '$1=="step" {n++; s+=$4; if(n==1 || $4>m)m=$4} END {printf "samples=%d mean=%.4f max=%.4f\n",n,s/n,m}' runs/multigpu/ddp-1.txt
```

```text
samples=4 mean=2.5404 max=2.7797
```


**8. Which lines record H100 step timing?**

**[run on the Spark]**

```bash
grep -nE 's/step|tok/s' runs/h100/session.log | head -n 4
```

```text
72:trained 300 steps in 0.7 min   -> 0.143 s/step, ~174k tokens/s; 100k steps ~ 4.0 h ~ $21 at $5.15/h
```


**9. How many sampled step lines are in each L40S file?**

**[run on the Spark]**

```bash
grep -c '^step ' runs/multigpu/ddp-{1,2,4}.txt
```

```text
runs/multigpu/ddp-1.txt:4
runs/multigpu/ddp-2.txt:4
runs/multigpu/ddp-4.txt:4
```


**10. What context surrounds the multigpu completion marker?**

**[run on the Spark]**

```bash
grep -n -B 1 -A 1 -F ':: done ===' runs/multigpu/session.log
```

```text
114-+-----------------------------------------------------------------------------------------+
115::: done ===
```


**11. Which archived L40S text files contain a throughput unit?**

**[run on the Spark]**

```bash
grep -l -w 'tok/s' runs/multigpu/ddp-*.txt
```

```text
runs/multigpu/ddp-1.txt
runs/multigpu/ddp-2.txt
runs/multigpu/ddp-4.txt
```


**12. What are the ten largest files under runs, excluding this active course output?**

**[run on the Spark]**

```bash
find runs -path runs/day0_bash -prune -o -type f -printf '%s\t%p\0' | sort -z -nr | head -z -n 10 | tr '\0' '\n'
```

```text
994157056	runs/41/qwen-f16.gguf
988097824	runs/hf_cache/hub/blobs/bb/bb5ff7e71536bbce6378f6d4bb523a77f1e9455965702d18bec33f599d5851f7
988097824	runs/hf_cache/hub/blobs/ae/aeb713fdee2a083353a999d46771858f952744509d8af12868a1e95e9c45c7e3
548105171	runs/hf_cache/hub/blobs/63/63bed80836ee0758c8fd4f8975d59bb0b864263ee2753547c358e8a37cde8758
545426465	runs/39/raw_train.jsonl
531068416	runs/41/qwen-q8_0.gguf
529391587	runs/39/clean_train.jsonl
500590664	runs/hf_cache/datasets/wmt___wmt14/de-en/0.0.0/b199e406369ec1b7634206d3ded5ba45de2fe696/wmt14-train-00001-of-00003.arrow
500503104	runs/hf_cache/datasets/wmt___wmt14/de-en/0.0.0/b199e406369ec1b7634206d3ded5ba45de2fe696/wmt14-train-00000-of-00003.arrow
500454640	runs/39/hf_cache/datasets/Salesforce___wikitext/wikitext-103-raw-v1/0.0.0/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-train-00000-of-00002.arrow
```


**13. Which existing tutorial chapters lack a Next line?**

**[run on the Spark]**

```bash
grep -L '^Next:' tutorial/*.md | sort
```

```text
tutorial/00_primer_c.md
tutorial/00_primer_cuda.md
tutorial/00_primer_docker_compose.md
tutorial/00_primer_gpu_quickstart.md
tutorial/00_primer_internet.md
tutorial/00_primer_linux_systems.md
tutorial/00_primer_nvidia.md
tutorial/13_exercises_glossary_references.md
```


**14. Which JSON keys are present in the first metrics record?**

**[run on the Spark]**

```bash
head -n 1 runs/36/sweep-lr0.001-s0/metrics.jsonl | jq -r 'keys[]'
```

```text
lr
seconds
step
tokens_per_second
train_loss
val_loss
```


**15. How many validation records are present per sweep?**

**[run on the Spark]**

```bash
wc -l runs/36/sweep-*/metrics.jsonl
```

```text
   4 runs/36/sweep-lr0.0003-s0/metrics.jsonl
   4 runs/36/sweep-lr0.001-s0/metrics.jsonl
   4 runs/36/sweep-lr0.003-s0/metrics.jsonl
  12 total
```


**16. What is the last validation record?**

**[run on the Spark]**

```bash
tail -n 1 runs/36/sweep-lr0.001-s0/metrics.jsonl | jq -c '{step,val_loss}'
```

```text
{"step":200,"val_loss":2.9057812094688416}
```


**17. What do the records after the first two say?**

**[run on the Spark]**

```bash
tail -n +3 runs/36/sweep-lr0.001-s0/metrics.jsonl | jq -r '[.step,.val_loss] | @tsv'
```

```text
150	2.9457205533981323
200	2.9057812094688416
```


**18. How do I align step and validation columns?**

**[run on the Spark]**

```bash
jq -r '[.step,.val_loss] | @tsv' runs/36/sweep-lr0.001-s0/metrics.jsonl | column -t
```

```text
50   3.3802552223205566
100  3.114739418029785
150  2.9457205533981323
200  2.9057812094688416
```


**19. What loss values does the plain-text world-one log contain?**

**[run on the Spark]**

```bash
sed -nE 's/^step +([0-9]+) loss ([0-9.]+).*/step=\1 loss=\2/p' runs/multigpu/ddp-1.txt
```

```text
step=25 loss=2.7797
step=50 loss=2.7478
step=75 loss=2.3032
step=100 loss=2.3307
```


**20. What is the mean of every world-one JSON training loss?**

**[run on the Spark]**

```bash
jq '[.[].loss] | add/length' runs/multigpu/ddp-1.json
```

```text
2.6987391352653503
```


**21. What unique section banners occur near the H100 run start?**

**[run on the Spark]**

```bash
grep '^===' runs/h100/session.log | head -n 5 | sed 's/===//g'
```

```text
 Tue Oct  6 16:29:45 UTC 2026 :: host 192-222-53-61 :: x86_64 
 python / cuda toolkit 
 installing uv + venv (torch index cu128) 
 verify 
 test suite 
```


**22. What GPU name is recorded, without rereading a live GPU?**

**[run on the Spark]**

```bash
grep -oP "name='\K[^']+" runs/multigpu/ddp-1.txt
```

```text
NVIDIA L40S
```


**23. Which sample steps are shared by world one and world four?**

**[run on the Spark]**

```bash
comm -12 <(awk '$1=="step" {print $2}' runs/multigpu/ddp-1.txt | sort) <(awk '$1=="step" {print $2}' runs/multigpu/ddp-4.txt | sort)
```

```text
100
25
50
75
```


**24. Can I compare sampled losses side by side?**

**[run on the Spark]**

```bash
paste <(awk '$1=="step" {print $2,$4}' runs/multigpu/ddp-1.txt) <(awk '$1=="step" {print $4}' runs/multigpu/ddp-4.txt)
```

```text
25 2.7797	2.6216
50 2.7478	2.4458
75 2.3032	1.8888
100 2.3307	1.7556
```


**25. Can I join the logs on step rather than line position?**

**[run on the Spark]**

```bash
join <(awk '$1=="step" {print $2,$4}' runs/multigpu/ddp-1.txt | sort -k1,1) <(awk '$1=="step" {print $2,$4}' runs/multigpu/ddp-4.txt | sort -k1,1)
```

```text
100 2.3307 1.7556
25 2.7797 2.6216
50 2.7478 2.4458
75 2.3032 1.8888
```


**26. What are the metric file sizes in human units?**

**[run on the Spark]**

```bash
find runs/36 -name metrics.jsonl -type f -exec stat -c '%s %n' {} + | sort -n | head -n 4 | numfmt --field=1 --to=iec
```

```text
712 runs/36/sweep-lr0.0003-s0/metrics.jsonl
716 runs/36/sweep-lr0.003-s0/metrics.jsonl
718 runs/36/sweep-lr0.001-s0/metrics.jsonl
1.1K runs/36/shell-300/metrics.jsonl
```


**27. How many command-log lines are not tags?**

**[run on the Spark]**

```bash
grep -v '^\*tags:' runs/28b_session_commands.md | wc -l
```

```text
3456
```


**28. What UTC date is one week after this archived session?**

**[run on the Spark]**

```bash
date -u -d '2026-10-06 +7 days' '+%F'
```

```text
2026-10-13
```


**29. How many nonempty words are in the world-one log?**

**[run on the Spark]**

```bash
tr -s '[:space:]' '\n' < runs/multigpu/ddp-1.txt | sed '/^$/d' | wc -l
```

```text
90
```


**30. How large is world-four speedup, computed from the final log samples?**

**[run on the Spark]**

```bash
a=$(awk '/tok\/s/ {for(i=2;i<=NF;i++) if($i=="tok/s") v=$(i-1)} END {print v}' runs/multigpu/ddp-1.txt); b=$(awk '/tok\/s/ {for(i=2;i<=NF;i++) if($i=="tok/s") v=$(i-1)} END {print v}' runs/multigpu/ddp-4.txt); printf 'scale=3; %s/%s\n' "$b" "$a" | bc
```

```text
1.322
```


Question 7 averages printed loss samples; question 20 averages all JSON loss records. They need not agree. Question 6 reports archived cumulative throughput including startup, not a general hardware speedup.

[corpus_python.py](../code/day0/bash/corpus_python.py) independently reproduces block/pipe counts, sweep validation minima, and final throughput. Compare the outputs. Switch when nested parsing, schema validation, or structured errors outweigh the convenience of a pipeline.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B code/day0/bash/corpus_python.py
```

```text
blocks=245 pipe-text=193
runs/36/sweep-lr0.0003-s0	3.2199034690856934
runs/36/sweep-lr0.001-s0	2.9057812094688416
runs/36/sweep-lr0.003-s0	3.0183922052383423
1 29913
2 50682
4 39556
```


## B.10 Scripts that work the first time

> **Mental model:** `contract → validated argv → owned resources → checked work → published result`.
> A reliable script declares what success means and refuses to publish success after failed work.
> **Replace:** “set -e makes every failure safe.” Context changes which failures trigger it.
> **One-command proof:** the exceptions below explain two frequent surprises.

**[run on the Spark]**

```bash
bash -e -c 'i=0; ((i++)); echo unreachable'; printf 'increment status=%s\n' "$?"; bash -e -c 'f() { false; echo continued; }; if f; then echo function-success; fi'
```

```text
increment status=1
continued
function-success
```


`#!/usr/bin/env bash` selects Bash through PATH; `bash script` bypasses executable-bit requirements. The [launcher skeleton](../code/day0/bash/launch_v2.sh) sets `-Eeuo pipefail`, `IFS=$'\n\t'`, repo location, library imports, usage, and option parsing. This policy does not prove correctness. Narrow IFS changes joined displays and never replaces quotes.

`-e` has conditional and list exceptions. Calling a function as an if-condition can suppress errexit throughout its body. ([The Set Builtin](https://www.gnu.org/software/bash/manual/html_node/The-Set-Builtin.html) [from docs]) `((i++))` returns failure when its old value was zero; assign `i=$((i+1))` for an unconditional update. `-u` requires defaults for optional variables. `pipefail` also exposes expected SIGPIPE; handle it deliberately.

The launcher uses library functions `usage`, `die`, timestamped `log`, and `require`. It previews by default; `--execute` runs exact argv. It locks a run name, allocates a unique directory, checks workload and tee statuses, then renames a temporary status file. Launch success is never completion success.

The EXIT trap removes only its allocated temporary file and preserves status; logs survive. `mktemp` provides uniqueness. INT/TERM handlers terminate deliberately. Closing the lock descriptor in the workload avoids descendant retention; this still is not universal process supervision.

**[run on the Spark]**

```bash
bash code/day0/bash/launch_v2.sh --dry-run -r fluency -t 5 -- printf "%s\n" "a b"
```

```text
+ timeout --kill-after=2 5 printf %s\\n a\ b 
```


Idempotency means repeating an operation preserves intended state. The sweep validates arguments, serializes work, aggregates failures, and writes completion only after workload and tee succeed. Resume identity includes mode, steps, and LR, but not source/dataset hashes. Change identity when inputs change. CPU demonstrations only print parameters.

**[run on the Spark]**

```bash
bash code/day0/bash/sweep_v2.sh --dry-run --cpu-demo --steps 20 -- 1e-3 3e-4
```

```text
+ printf cpu\ demo\ lr=%s\ steps=%s\\n 1e-3 20 
+ printf cpu\ demo\ lr=%s\ steps=%s\\n 3e-4 20 
```


`orchestrate_v2.sh` previews an existing-host workflow with argv arrays, bounded probes, capped backoff, checked stages, and log retrieval. Execution needs the cloud approval marker. Remote behavior is **(unverified)**. An existing session.log is rejected before launch; concurrent launchers and remote cancellation still require stronger coordination; stopping monitoring does not stop cloud billing.

**[run on the Spark]**

```bash
bash code/day0/bash/orchestrate_v2.sh --host example-host --dry-run
```

```text
+ ssh -o BatchMode=yes -o ConnectTimeout=5 example-host cd\ \"\$HOME/file.transformer\"\ \|\|\ exit\;\ mkdir\ -p\ runs/multigpu\ \|\|\ exit\;\ if\ test\ -e\ runs/multigpu/session.log\;\ then\ echo\ \"Refusing\ stale\ session.log\;\ archive\ the\ previous\ run\ first\"\ \>\&2\;\ exit\ 64\;\ fi\;\ \{\ MULTIGPU_SESSION_APPROVED=1\ nohup\ bash\ code/nvidia/multi_gpu_session.sh\ \</dev/null\ \>runs/multigpu/nohup.out\ 2\>\&1\ \&\ \} 
preview: wait for SSH, sync source, launch, await marker, retrieve logs
```


Read the source against these physical-line annotations; continuation lines share their logical command. Predict behavior for spaces, missing arguments, failed children, interruptions, and reused output directories before improving anything.

**runs/codex_launch.sh (local/historical artifact omitted)** — physical lines in the inspected source.

| Lines | Read it as |
|---|---|
| 1 | Select Bash. |
| 2–3 | Document usage and intended background behavior. |
| 4 | Enable errexit, nounset, pipeline failure. |
| 5 | Require a job argument. |
| 6 | Change to the repository relative to this script. |
| 7 | Resolve executable or choose a fallback pathname. |
| 8 | Explain model-selection intent. |
| 9 | Choose a default through case patterns. |
| 10 | Honor an explicit model override. |
| 11 | Begin job-to-path dispatch. |
| 12–62 | Each arm chooses PROMPT and OUT; interpolated arms reuse the validated job pattern. |
| 63 | Reject an unknown job with status two. |
| 64 | Close case. |
| 65 | Create the output directory before redirecting. |
| 66–68 | Start the CLI with quoted executable/model/output arguments and fixed options. |
| 69 | Print the background PID; this reports launch, not eventual success. |

**[code/nvidia/sweep_lr.sh](../code/nvidia/sweep_lr.sh)** — physical lines in the inspected source.

| Lines | Read it as |
|---|---|
| 1 | Select Bash. |
| 2–11 | Document workload, usage, locking, outputs, and the `RUNS_DIR` override. |
| 12 | Enable three strict-mode options. |
| 13 | Blank separator. |
| 14 | Default steps; tolerate shift failure when no arguments were supplied. |
| 15 | Preserve remaining arguments as an array. |
| 16 | Supply defaults only for an empty array. |
| 17 | Blank separator. |
| 18 | Assume a home-relative repo path. |
| 19 | Change directory. |
| 20 | Source the venv activation script in this shell. |
| 21 | Export CPU-thread limit. |
| 22 | Request unbuffered Python output. |
| 23 | Blank separator. |
| 24 | Capture a timestamp as text. |
| 25 | Build a dated sweep directory name; `RUNS_DIR` overrides the parent. |
| 26 | Create it. |
| 27 | Name the summary file. |
| 28 | Blank separator. |
| 29 | Describe partial-result reporting. |
| 30–31 | Install ERR and INT diagnostics. The ERR handler only prints; the INT handler prints and exits 130, so Ctrl-C stops the loop. |
| 32 | Blank separator. |
| 33 | Write the header through tee. |
| 34 | Iterate one preserved LR argument at a time. |
| 35 | Build that run output path. |
| 36 | Announce it. |
| 37–39 | Explain lock, timeout, logging, and failure handling. |
| 40 | Begin a pipeline condition with lock acquisition and timeout. |
| 41–42 | Supply quoted training arguments; merge stderr and tee into a per-LR log. |
| 43 | Extract the final best-loss phrase; parser assumes this text exists. |
| 44 | Append the success summary. |
| 45 | Enter failure branch. |
| 46 | Read first pipeline status before a later command replaces it. |
| 47 | Close conditional. |
| 48 | Finish loop. |
| 49 | Print the summary; previous failed runs do not automatically make final exit nonzero. |

**runs/brev/orchestrate_l40s.sh (local/historical artifact omitted)** — physical lines in the inspected source.

| Lines | Read it as |
|---|---|
| 1 | Select Bash. |
| 2–3 | Document an already provisioned cloud instance. |
| 4 | Enable nounset and pipefail, but deliberately no errexit. |
| 5 | Assign executable, instance name, and log path. |
| 6 | Change directory without an explicit checked branch. |
| 7 | Redirect the shell through asynchronous tee; unquoted LOG can split. |
| 8 | Announce waiting. |
| 9 | Enumerate readiness attempts using seq. |
| 10 | Capture the matching status line and display it. |
| 11 | Break on running; otherwise sleep. |
| 12 | End loop without proving readiness on exhaustion. |
| 13 | Refresh SSH configuration and inspect hosts. |
| 14 | Store a multi-argument SSH invocation as one string. |
| 15 | Retry connectivity; loop exhaustion still continues. |
| 16 | Announce syncing. |
| 17 | Rsync source with exclusions; string splitting constructs SSH arguments. |
| 18 | Announce launch. |
| 19 | Send remote source containing nohup, redirects, and background execution. |
| 20 | Begin completion polling. |
| 21 | Sleep between probes. |
| 22 | Look for the done marker; it can be stale. |
| 23 | Probe process-name text; a matching command is not durable job identity. |
| 24 | Display recent log progress. |
| 25 | End polling without distinguishing all timeout paths. |
| 26 | Announce result retrieval. |
| 27 | Rsync results back with cache/checkpoint exclusions. |
| 28 | List retrieved files. |
| 29 | Announce completion while the cloud instance remains running. |

`sync.sh` contrasts exclusion arrays with split optional flags; `transfer_bench.sh` validates remote basenames and checks checksums; `tunnel.sh` validates names and locks helper-owned state; `net_check.sh` bounds probes. Read setup_spark and spark_first_hour without invoking their installation/dotfile paths.

ShellCheck inspects source without executing workloads. The author used the official [v0.11.0 aarch64 release](https://github.com/koalaman/shellcheck/releases/tag/v0.11.0), unpacked in the course output folder. Git does not track that binary, and the tracked tree holds no archive hash for it (unverified). The command below creates `work/day0/bash/evidence/` and uses the binary at `work/day0/bash/shellcheck-v0.11.0/shellcheck`; without that binary it uses the `shellcheck` on your `PATH`, and another version can report different findings. With no ShellCheck at all it writes no scan; read the author's receipt: `cat runs/day0_bash/evidence/shellcheck-nvidia.txt`. Every NVIDIA shell script was scanned recursively. Findings require interpretation; a clean scan does not prove lifecycle or remote correctness.

**[run on the Spark]**

```bash
.venv/bin/python -B code/day0/bash/collect_evidence.py >/dev/null; cat work/day0/bash/evidence/shellcheck-nvidia.txt
```

```text
ShellCheck 0.11.0: 19 scripts, 16 findings, exit 1
code/nvidia/transfer_bench.sh:20: SC2029 info: Note that, unescaped, this expands on the client side.
code/nvidia/transfer_bench.sh:32: SC2029 info: Note that, unescaped, this expands on the client side.
code/nvidia/transfer_bench.sh:35: SC2029 info: Note that, unescaped, this expands on the client side.
code/nvidia/sweep_lr.sh:18: SC1091 info: Not following: .venv/bin/activate was not specified as input (see shellcheck -x).
code/nvidia/dotfiles/env.sh:1: SC2148 error: Tips depend on target shell and yours is unknown. Add a shebang or a 'shell' directive.
code/nvidia/dotfiles/bashrc_block.sh:1: SC2148 error: Tips depend on target shell and yours is unknown. Add a shebang or a 'shell' directive.
code/nvidia/dotfiles/bashrc_block.sh:18: SC2164 warning: Use 'cd ... || exit' or 'cd ... || return' in case cd fails.
code/nvidia/dotfiles/bashrc_block.sh:36: SC1091 info: Not following: ./.envrc was not specified as input (see shellcheck -x).
code/nvidia/dotfiles/bashrc_block.sh:53: SC1091 info: Not following: /usr/share/bash-completion/bash_completion was not specified as input (see shellcheck -x).
code/nvidia/dotfiles/bashrc_block.sh:56: SC1090 warning: ShellCheck can't follow non-constant source. Use a directive to specify location.
code/nvidia/ch30_spark_runs.sh:8: SC2164 warning: Use 'cd ... || exit' or 'cd ... || return' in case cd fails.
code/nvidia/ch30_spark_runs.sh:36: SC2016 info: Expressions don't expand in single quotes, use double quotes for that.
code/nvidia/ch30_spark_runs.sh:41: SC2016 info: Expressions don't expand in single quotes, use double quotes for that.
code/nvidia/ch30_spark_runs.sh:59: SC2012 info: Use find instead of ls to better handle non-alphanumeric filenames.
code/nvidia/brev_sync.sh:54: SC2206 warning: Quote to prevent word splitting/globbing, or split robustly with mapfile or read -a.
code/nvidia/brev_bootstrap.sh:217: SC2001 style: See if you can use ${variable//search/replace} instead.
```

The full analyzer JSON and command statuses are retained beside this transcript. The displayed summary is formatted by the evidence collector from those findings.


SC2029 marks expansion on the SSH client side, which can be intentional after validation; [its explanation](https://www.shellcheck.net/wiki/SC2029) asks you to inspect the intended boundary. SC1090/SC1091 mark limits of source following. SC2148 occurs on sourced fragments without a declared shell. SC2164 flags unchecked directory changes; SC2206 flags splitting during array construction; SC2012 flags parsing `ls`; SC2016 can represent intentional deferred expansion; SC2001 suggests a builtin substitution. No existing NVIDIA script was changed. The three improved scripts and templates pass ShellCheck; their narrowly scoped suppressions explain intentional remote expansion and trap-invoked cleanup functions.

`bash -n` checks parsing without executing. `set -x` or `bash -x` traces expanded commands; `PS4='+ ${BASH_SOURCE}:${LINENO}: '` makes locations visible. Trace only inputs you are prepared to put in a log: expansion can reveal credentials. The actual improved launcher is traced here in preview mode:

**[run on the Spark]**

```bash
PS4='+ ${BASH_SOURCE}:${LINENO}: ' bash -x code/day0/bash/launch_v2.sh --dry-run -r trace -- printf '%s\n' 'a b' 2>&1 | tail -n 12
```

```text
+ /home/learner/file.transformer/code/day0/bash/lib.sh:7: [[ 30 =~ ^[0-9]{1,6}$ ]]
+ /home/learner/file.transformer/code/day0/bash/lib.sh:7: (( 10#30 > 0 ))
+ code/day0/bash/launch_v2.sh:34: seconds=30
+ code/day0/bash/launch_v2.sh:35: (( 3 ))
+ code/day0/bash/launch_v2.sh:36: cmd=("$@")
+ code/day0/bash/launch_v2.sh:37: show timeout --kill-after=2 30 printf '%s\n' 'a b'
+ /home/learner/file.transformer/code/day0/bash/lib.sh:6: printf '+ '
+ + /home/learner/file.transformer/code/day0/bash/lib.sh:6: printf '%q ' timeout --kill-after=2 30 printf '%s\n' 'a b'
timeout --kill-after=2 30 printf %s\\n a\ b + /home/learner/file.transformer/code/day0/bash/lib.sh:6: printf '\n'

+ code/day0/bash/launch_v2.sh:38: (( dry == 0 ))
+ code/day0/bash/launch_v2.sh:38: exit 0
```


The complete trace is retained in trace.json (local/historical artifact omitted). The line numbers come from the Spark's copy of the launcher. The current `launch_v2.sh` has three more lines near the top, so your trace shows `launch_v2.sh:37` to `:41` where this one shows `:34` to `:38` **[run here]**. The line numbers in the `checkbashisms` output of B.12 are older for the same reason.

`BASH_XTRACEFD` separates traces from data. ([Bash Variables](https://www.gnu.org/software/bash/manual/html_node/Bash-Variables.html) [from docs]) `caller` reports a stack frame; DEBUG traps run before many commands. In the second proof below `caller 0` prints nothing, because a function called from a `bash -c` string has no calling frame to report. Put the same two lines in a script file and it prints the calling line number, `main`, and the file name **[run here]**. Both can aid controlled debugging, but instrumentation changes timing. Begin with a deterministic example.

**[run on the Spark]**

```bash
d=$(mktemp -d work/day0/bash/tmp/trace.XXXXXX); (exec 8>"$d/trace"; BASH_XTRACEFD=8; PS4='+ demo: '; set -x; printf 'data only\n'; set +x); cat "$d/trace"; rm -rf -- "$d"
```

```text
data only
+ demo: printf 'data only\n'
+ demo: set +x
```


**[run on the Spark]**

```bash
f() { caller 0; }; f; (trap 'printf "DEBUG before: %s\n" "$BASH_COMMAND"' DEBUG; printf 'body\n'; trap - DEBUG)
```

```text
DEBUG before: printf 'body\n'
body
DEBUG before: trap - DEBUG
```


Exercise: extend a copy’s option validation, sweep identity, or remote completion freshness. Describe the defect your test must reject first. Preserve all original scripts.

## B.11 Patterns this project lives on

> **Mental model:** `small template + explicit contract + one smoke check → reusable habit`.
> Reuse a understood structure, not a string copied without its assumptions.
> **Replace:** “a familiar one-liner is automatically safe in a new context.” Its ownership and input contract still matter.
> **One-command proof:** the template smoke transcripts below exercise each local interface.

The [command-pattern catalogue now lives in §28c.14](28c_spark_command_patterns.md#28c14-the-orchestrators-command-log-explained-and-expanded); it was split from the requested §28b.14. Use it for the historical command-by-command walkthrough. This section contributes executable, bounded learning templates rather than another catalogue.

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

**[launcher.sh](../code/day0/bash/templates/launcher.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/launcher.sh -- printf hello
```

```text
+ timeout --kill-after=2 30 printf hello 
```


**[watcher.sh](../code/day0/bash/templates/watcher.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/watcher.sh runs/multigpu/session.log ':: done ===' 1
```

```text
matched
```


**[remote_one_shot.sh](../code/day0/bash/templates/remote_one_shot.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/remote_one_shot.sh
```

```text
remote source: printf %s\\n hello\ remote 
```


**[nohup_job.sh](../code/day0/bash/templates/nohup_job.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/nohup_job.sh
```

```text
stdin EOF
```


**[sweep_resume.sh](../code/day0/bash/templates/sweep_resume.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/sweep_resume.sh --cpu-demo -- 1e-3
```

```text
+ printf cpu\ demo\ lr=%s\ steps=%s\\n 1e-3 30 
```


**[idempotent_setup.sh](../code/day0/bash/templates/idempotent_setup.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/idempotent_setup.sh
```

```text
threads=4
```


**[sync_dry_run.sh](../code/day0/bash/templates/sync_dry_run.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/sync_dry_run.sh
```

```text
>f+++++++++ a b
```


**[lock_wrapper.sh](../code/day0/bash/templates/lock_wrapper.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/lock_wrapper.sh
```

```text
locked CPU demo
```


**[report.sh](../code/day0/bash/templates/report.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/report.sh
```

```text
# Bash practice report

Host: example-gpu-host
Question: did argument boundaries survive?
Evidence: attach the drill check output.
Limitation: a passing fixture is not a proof for every input.
```


**[scheduled.sh](../code/day0/bash/templates/scheduled.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/scheduled.sh
```

```text
+ timeout --kill-after=2 30 /usr/bin/printf %s\\n scheduled\ demo 
```


**[pool.sh](../code/day0/bash/templates/pool.sh)**

**[run on the Spark]**

```bash
bash code/day0/bash/templates/pool.sh 2
```

```text
pool failures=0
```


An unbounded watcher can outlive a crashed producer forever. Cap sleeps at the remaining deadline and bound each SSH probe independently. Match a fresh run-specific completion marker, not old appended text.

Setup creates a repeatable local fixture without installing packages. Real idempotency must verify versions and compatibility, not merely existence. Sync’s smoke test proves preview leaves its destination empty; remote adaptation also requires checking direction, exclusions, trailing slash, and delete policy.

Cron or a systemd timer can invoke the scheduled wrapper. It specifies PATH, cwd, environment, and launcher policy without relying on interactive startup. Neither scheduler is installed here. Deployment belongs to [§28b.10](28b_spark_workstation_setup.md) (portable overview).

## B.12 Portability and performance

> **Mental model:** `declared interpreter + declared tool dialect + measured workload`.
> Similar-looking shells and utilities do not promise identical semantics.
> **Replace:** “a .sh suffix specifies the language.” The shebang or explicit interpreter does.
> **One-command proof:** dash rejects a Bash array, and checkbashisms identifies extensions.

**[run on the Spark]**

```bash
dash -c 'a=(x)' 2>&1; printf 'dash array status=%s\n' "$?"; checkbashisms -f code/day0/bash/launch_v2.sh 2>&1 | head -n 9
```

```text
dash: 1: Syntax error: "(" unexpected
dash array status=2
possible bashism in code/day0/bash/launch_v2.sh line 4 ($'...' should be "$(printf '...')"):
IFS=$'\n\t'
possible bashism in code/day0/bash/launch_v2.sh line 5 ($BASH_SOMETHING):
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
possible bashism in code/day0/bash/launch_v2.sh line 5 (bash arrays, ${name[0|*|@]}):
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
possible bashism in code/day0/bash/launch_v2.sh line 7 (should be '.', not 'source'):
source "$ROOT/code/day0/bash/lib.sh"
possible bashism in code/day0/bash/launch_v2.sh line 11 ('((' should be '$(('):
```


Bash, dash, and zsh are different languages with overlapping syntax. `#!/bin/sh` requests the platform's POSIX-style shell interface ([POSIX Shell Command Language](https://pubs.opengroup.org/onlinepubs/9799919799/utilities/V3_chap02.html) [from docs]); on Debian and Ubuntu that is dash (`/bin/sh -> dash` on this laptop **[run here]**). Indexed and associative arrays, `[[ … ]]`, `${v//pat/repl}`, process substitution, and `mapfile` are not portable `sh` features. Running `sh bash_script.sh` overrides the shebang and asks the wrong interpreter to parse it. Zsh also has different default splitting and glob behaviors; apparent similarity is not a compatibility guarantee.

Containers often contain a minimal `/bin/sh` and BusyBox utilities. The file may parse there while GNU-specific `find -printf`, `sort -z`, `date -d`, or `grep -P` fails. Write down the utility dialect as well as the shell. `checkbashisms` is verified as present here; on another machine it is **[expected if absent]** rather than a reason to install system packages during this course.

macOS historically ships Bash 3.2 in its system location. That baseline lacks modern conveniences including associative arrays, `mapfile`, case-conversion expansions, negative indexed-array subscripts, and `wait -n -p`. These portability notes are **(unverified on macOS)**; this course's runnable contract is Bash 5.2 on the Spark. Select a compatible implementation deliberately instead of progressively deleting syntax until errors disappear.

**[run on the Spark]**

```bash
TIMEFORMAT='%R seconds'; printf '10000 substitutions: '; time for ((i=0;i<10000;i++)); do x=$(printf x); done; printf '10000 builtins: '; time for ((i=0;i<10000;i++)); do printf -v x '%s' x; done; printf 'last=%s\n' "$x"
```

```text
10000 substitutions: 3.025 seconds
10000 builtins: 0.024 seconds
last=x
```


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

Twenty lines is a complexity prompt, not a law. The [mini-shell project](../prereq/linux/projects/01_mini_shell/README.md) models argv, streaming, waiting, and launch failures in Python while deliberately omitting Bash expansion/job control. Its smaller contract makes mechanisms inspectable.

## B.13 The drill set

> **Mental model:** `predict → retrieve → run → compare → explain → revisit`.
> A drill measures an observable contract and also demands an explanation of the mechanism.
> **Replace:** “the reference solution passed, therefore I am fluent.” That proves the fixture, not your retrieval.
> **One-command proof:** the supplied solutions pass all fifty independent checks.

**[run on the Spark]**

```bash
bash code/day0/bash/drill.sh --all-solutions | tail -n 2
```

```text
drill 50: PASS (1 cases)
50/50 pass
```


Each [numbered drill](../code/day0/bash/drills/) holds a task and check wrapper; [solutions](../code/day0/bash/drills/solutions/) remain separate. Independent Python oracles assert stdout, stderr, and status, including real-log questions. A deliberately unquoted implementation is rejected as a negative control.

`./drill.sh 7` prints the task; `--solution` reveals it; `--check path/to/answer.sh` tests it. Without a path, it expects `drills/work/07.sh`, never silently the solution. Use the repo-relative runner path from the root. Stop after five minutes to identify and review the missing concept.

| Drills | Focus |
|---|---|
| 1–5 | basename, argv, count, final argument, defaults |
| 6–10 | suffixes, hostile paths, basename, case, substring |
| 11–15 | replacement, length, arrays, final element, unique sort |
| 16–20 | EOF, whitespace, decimal validation, files, case |
| 21–25 | regex groups, parity, getopts, shift, scope |
| 26–30 | failed producer, channels, PIPESTATUS, subshell, group |
| 31–35 | wait, cleanup, mapfile, IFS, descriptor input |
| 36–40 | steps, loss statistics, throughput, JSON minimum, command blocks |
| 41–45 | pipe census, globs, NUL filenames, set intersection, checksum |
| 46–50 | substitution, grouped counts, run names, argv through Python, pool |

Provenance: [prereq assessment](../prereq/linux/assessments/01_bash.md) questions 1, 5, 7, 9–11 supplied argument, decimal, status, and publication contracts, with [worked solutions](../prereq/linux/assessments/01_bash_solutions.md). Tasks are rewritten around this repo. Take the original assessment closed-book afterward; its bounded record audit goes deeper on malformed input.

| Level | Observable capability | Evidence drills |
|---|---|---|
| 1: type | navigate, preserve a single value, inspect output | 1–12 |
| 2: chain | preserve records and statuses across tools | 13–24, 33–38 |
| 3: author | validate input, preserve failures, own resources | 25–32, 39–48 |
| 4: explain | trace every boundary in an unfamiliar script | 49–50 plus oral script dissection |

Week one: B.1–B.7 and drills 1–25. Week two: B.8–B.14 and drills 26–50. Reserve longer sessions for dissection and the researcher experiment. Rotate passed drills back into practice; explain changed inputs instead of memorizing outputs.

### 🔬 Do: an experiment, end to end

**Hypothesis.** Shell composition appears often enough in the project's real command history to justify learning argument and stream boundaries early. **Prediction:** use the two numbers you recorded before B.1: the pipe-character count, and whether it equals the number of entries that execute an actual pipeline. Add one more now, in your log: the *share* of pipe-character entries that are real pipelines (a percentage).

**Research move: validate a cheap proxy with a hand-labelled random sample.** A character census is exact but measures text, not shell syntax. Label a small random sample by hand and report the proportion with an interval saying how far the sample could be from the full set.

**Design.** The unit is one Bash fenced block in the frozen command log `runs/28b_session_commands.md`. Step 1, a census: "contains a literal pipe character" versus "does not"; two independent implementations (awk and Python) must agree. Step 2, a sample: 20 pipe-character blocks drawn with a fixed seed (`random.Random(0)`), each labelled by you as `pipeline` (at least one `|` that a shell, local or remote, executes as a pipe) or `other` (only `||`, a regex alternative such as `\|`, text inside a comment or string, or a heredoc body). Keep the source file unchanged.

**Metric.** Census counts per category; the sampled share of real pipelines, with a 95% Wilson interval, and the implied number of pipeline entries among the 193.

**Variance source (the error bar).** The census has none (a complete count; disagreeing implementations reveal a bug). The sample has sampling error, quantified by the interval, and rater error, which a second rater labelling independently measures.

**[run on the Spark]** (or on the laptop; the file is the same):

```bash
mkdir -p work/day0/bash_fluency
awk '/^```bash$/ {inside=1; has=0; total++; next} /^```$/ && inside {n[has]++; inside=0} inside && index($0,"|") {has=1} END {printf "category\tentries\npipe character\t%d\nno pipe character\t%d\ntotal\t%d\n",n[1],n[0],total}' runs/28b_session_commands.md
.venv/bin/python - <<'EOF' | tee work/day0/bash_fluency/census_check.txt
import random, re
blocks = re.findall(r"^```bash\n(.*?)^```$", open("runs/28b_session_commands.md").read(), re.S | re.M)
pipe = [i for i, b in enumerate(blocks) if "|" in b]
print(f"python census: blocks={len(blocks)} pipe_character={len(pipe)} without={len(blocks) - len(pipe)}")
sample = sorted(random.Random(0).sample(pipe, 20))
with open("work/day0/bash_fluency/sample.md", "w") as out:
    for i in sample:
        lines = [l for l in blocks[i].splitlines() if "|" in l]
        out.write(f"## block {i}\nlabel: ____\n" + "\n".join("    " + l for l in lines) + "\n\n")
print("wrote work/day0/bash_fluency/sample.md: label each block pipeline / other")
EOF
```

```text
category	entries
pipe character	193
no pipe character	52
total	245
python census: blocks=245 pipe_character=193 without=52
wrote work/day0/bash_fluency/sample.md: label each block pipeline / other
```

Open `sample.md`; each block shows its lines containing `|`. Replace each `____` with `pipeline` or `other`, then compute the interval:

```bash
.venv/bin/python - <<'EOF' | tee work/day0/bash_fluency/sample_score.txt
import math, re
labels = re.findall(r"^label: *(\S+)", open("work/day0/bash_fluency/sample.md").read(), re.M)
n, k = len(labels), sum(label == "pipeline" for label in labels)
assert n == 20 and all(label in ("pipeline", "other") for label in labels), "label every block pipeline or other"
z, p = 1.96, k / n
centre = (p + z * z / (2 * n)) / (1 + z * z / n)
half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
lo, hi = centre - half, centre + half
print(f"sample={n} pipeline={k} share={p:.2f} wilson95={lo:.2f}..{hi:.2f} "
      f"implied_pipeline_entries={193 * lo:.0f}..{193 * hi:.0f} of 193")
EOF
```

| Your prediction | Observed pipe-text count | Total entries | Absolute prediction error | Predicted pipeline share | Sampled share (95% interval) |
|---|---|---|---|---|---|
| fill before running | copy your measurement | copy your measurement | compute afterward | fill before labelling | copy your score |

<details><summary>Author's labels (open after you have labelled your own sample)</summary>

The author labelled the same 20 blocks on 2026-10-06 **[run here]**. Four were `other`: 30, 97 and 136 (only `\|` inside a grep pattern) and 169 (a comment `36 | 27b | integration` and a `||`). The other 16 were pipelines, several inside a remote `ssh '…'` command. Score:

```text
sample=20 pipeline=16 share=0.80 wilson95=0.58..0.92 implied_pipeline_entries=113..177 of 193
```

So about 113–177 of the 193 entries execute a pipeline: an estimate with a wide interval, because 20 is a small sample. One rater, no second-rater check.

</details>

**Analysis questions.** Did awk and Python agree? Which `other` cases did your sample contain? Is a pipeline inside an `ssh '…'` string a pipeline of *this* shell (say which definition you used)? How many labelled blocks would halve the interval's width? (About four times as many.)

**What would change your mind about the composition hypothesis.** If your interval's upper end falls below 50%, most counted characters are not pipelines and the "composition is everywhere" reading of 193/245 is wrong; a parser-based audit comes next. The exact text count would remain correct. If a second rater disagrees with you on more than 2 of 20 blocks, the label rule is too vague; sharpen it and relabel. Do not turn an easily measured proxy into a stronger unmeasured claim.

**What this does not show.** How often pipelines *failed*, or whether pipes were the right tool; anything about command logs other than this one.

### 🛠 Build: the artefact

Keep the drill runner, your first improved launcher, and a short explanation of one corrected failure. Keep this course’s drill portfolio under `work/day0/bash/`. Add a Markdown entry with the question, run command, observed status, and links to evidence. “Done” means your answer passes its check, handles a changed input, and you can name the failure that the check rejects. The supplied suite's reference result is below; it does not replace your own attempt.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -B -m pytest code/day0/bash/test_bash_course.py -q -o cache_dir=work/day0/bash/pytest-cache
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```text
........................................................................ [ 38%]
........................................................................ [ 76%]
............................................                             [100%]
188 passed in 3.23s
```

### 🗣 Speak: explain it out loud

Use a two-minute skeleton: **claim**, “Bash first interprets source, then constructs argv and descriptor connections”; **why**, explain splitting and globbing after expansion; **evidence**, reconstruct the space-and-star filename experiment and one pipeline-status example; **caveat**, nested interpreters such as SSH or sed introduce additional languages. Draw the B.1 map from memory, then place double quotes around the stages they suppress. Draw the two redirection orders as descriptor arrows.

Write a 150-word abstract about the measured command-log census and your labelled sample. State the corpus, the record definition, the counting method, the observed categories, the sampled pipeline share with its 95% interval, and the limit of literal-character counting. Do not claim that all 193 entries executed a pipeline. End with a proposed parser-based follow-up rather than a declaration of universal shell fluency.

A senior colleague asks: “Why not count every line containing a pipe?” *Because multiline commands would contribute more than once, changing the unit of analysis.* “What does a passing drill check establish?” *The submitted program met these supplied cases on this runtime; it does not establish all-input correctness or independent understanding.* “How would you distinguish a robust launcher from a lucky success?” *Test malformed arguments, failed children, log-write failures, timeouts, and repeated invocations, then inspect ownership and publication behavior.*

### 📓 Act: the researcher's log

Append an entry to your Day 0 log, `work/day0/log.md`, in the [research log format](../code/research/research_log_template.md). Preserve your original predictions and score them; separate measured output from interpretation.

```text
### Day 0: Bash fluency, pipe census and pipeline sample
Date (with timezone):
Question: how many of the 245 command-log entries contain a pipe character, and what share of those execute a pipeline?
Prediction (written before B.1 and before labelling): pipe-character count ____ ; equals pipeline count: yes / no ; pipeline share ____%
Result: census ____ / ____ (awk and Python agree: ____); sample ____ of 20 pipelines, Wilson 95% ____ to ____; raw: work/day0/bash_fluency/
Surprise:
Prediction score (hit = your share inside the interval, near = within 10 points of it, miss = further; then the count's absolute error): ____
Drills: first failed drill ____ ; correction ____ ; next retrieval date ____
Next (one action, e.g. a second rater for the 20 labels, or 40 more labelled blocks):
Critique and my response:
```

**Score the predictions** against what you wrote before measuring, not against what now seems obvious.

**Open questions:** how should process ownership extend to grandchildren ([§27.4](27_linux_and_ssh.md) (portable overview))? How should a training run's identity incorporate code and configuration ([Chapter 36](36_experiments_one_gpu_to_many.md))? How does shell-level reproducibility differ from a reproducible research claim ([Chapter 49](49_reproducing_papers.md))?

**Submit for critique:** save your 🗣 abstract as `work/day0/bash_fluency/abstract.md`, render the prompt with your entry, abstract and result table, then ask Claude or Codex for a review against [rubric.md](../code/research/rubric.md) using [critique_prompt.md](../code/research/critique_prompt.md); this course has an abstract, so use the full prompt rather than the Day 0 variant:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: Bash fluency/,$p' work/day0/log.md)" ABSTRACT=work/day0/bash_fluency/abstract.md \
  RESULTS=work/day0/bash_fluency/sample_score.txt RAW=work/day0/bash_fluency/census_check.txt \
  > work/day0/bash_fluency/critique_prompt.txt
```

Ask the critic, as a second rater, to label the 20 blocks in `sample.md` without seeing your labels. Record the critique, one agreement, one evidence-backed disagreement if warranted, and your next action. Do not replace your original work with the mentor's polished version; retain the change in reasoning.

**Done when** this prints `ok` (it fails on a fresh clone; `sample_score.txt` is non-empty only after all 20 labels are filled):

```bash
test -s work/day0/bash_fluency/sample_score.txt && test -s work/day0/bash_fluency/critique_prompt.txt \
  && sed -n '/^### Day 0: Bash fluency/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## B.14 Troubleshooting

> **Mental model:** `symptom → smallest reproducer → violated boundary → repair → regression check`.
> Diagnose the mechanism before changing the surrounding system.
> **Replace:** “try sudo, another quote, or another timeout.” First identify which process and parser failed.
> **One-command proof:** B.10's strict-mode experiment reproduces two failures without any training.

Historical pkill self-kill and escaped-pipe incidents occurred while this tutorial was built; the command archive contains the relevant patterns. We explain them without rerunning broad kills or claiming a new observation of the old process tree. Other rows combine course reproductions with inspected script hazards.

| Symptom | Cause to test | Repair and evidence |
|---|---|---|
| `pkill -f` kills the wrapper itself | wrapper command line includes its own search text | signal an owned child PID; inspect process identities first |
| `pgrep 'a\\|b'` misses alternatives | pgrep uses extended regex; escaped pipe can mean literal pipe | use the intended ERE `a\|b`; do not copy grep-BRE escaping |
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

## Sources

All URLs were opened on 2026-12-08. The local manual pages (`man bash` for Bash 5.2.37, `man xargs`, `man find`, `man flock`, `man timeout`, `man tail`, `man stdbuf`) were read on the laptop the same day. The online Bash manual describes a newer Bash release than the 5.2 used here; each cited rule was also found in the local 5.2 page.

**Primary sources**

1. *Bash Reference Manual*, Free Software Foundation, <https://www.gnu.org/software/bash/manual/html_node/index.html>. Pages used: [Shell Expansions](https://www.gnu.org/software/bash/manual/html_node/Shell-Expansions.html) (B.1); [Aliases](https://www.gnu.org/software/bash/manual/html_node/Aliases.html) (B.1, B.6); [Double Quotes](https://www.gnu.org/software/bash/manual/html_node/Double-Quotes.html) and [ANSI-C Quoting](https://www.gnu.org/software/bash/manual/html_node/ANSI_002dC-Quoting.html) (B.3); [Special Parameters](https://www.gnu.org/software/bash/manual/html_node/Special-Parameters.html) (B.3, B.8); [Command Substitution](https://www.gnu.org/software/bash/manual/html_node/Command-Substitution.html) (B.3, B.6); [Redirections](https://www.gnu.org/software/bash/manual/html_node/Redirections.html) (B.3, B.7); [Shell Parameter Expansion](https://www.gnu.org/software/bash/manual/html_node/Shell-Parameter-Expansion.html) and [Arrays](https://www.gnu.org/software/bash/manual/html_node/Arrays.html) (B.4); [Shell Arithmetic](https://www.gnu.org/software/bash/manual/html_node/Shell-Arithmetic.html) (B.4, B.14); [Conditional Constructs](https://www.gnu.org/software/bash/manual/html_node/Conditional-Constructs.html) and [Bash Conditional Expressions](https://www.gnu.org/software/bash/manual/html_node/Bash-Conditional-Expressions.html) (B.5); [Bourne Shell Builtins](https://www.gnu.org/software/bash/manual/html_node/Bourne-Shell-Builtins.html) (`getopts`, `trap`; B.5, B.8); [Shell Functions](https://www.gnu.org/software/bash/manual/html_node/Shell-Functions.html) and [Command Search and Execution](https://www.gnu.org/software/bash/manual/html_node/Command-Search-and-Execution.html) (B.6); [Bash Builtins](https://www.gnu.org/software/bash/manual/html_node/Bash-Builtins.html) (`declare`, `mapfile`, `printf`, `caller`; B.4, B.10); [Pipelines](https://www.gnu.org/software/bash/manual/html_node/Pipelines.html), [Lists](https://www.gnu.org/software/bash/manual/html_node/Lists.html), [Command Grouping](https://www.gnu.org/software/bash/manual/html_node/Command-Grouping.html) and [Process Substitution](https://www.gnu.org/software/bash/manual/html_node/Process-Substitution.html) (B.7, B.8); [Job Control Builtins](https://www.gnu.org/software/bash/manual/html_node/Job-Control-Builtins.html) (`wait -n -p`; B.8); [Signals](https://www.gnu.org/software/bash/manual/html_node/Signals.html) (B.8); [Coprocesses](https://www.gnu.org/software/bash/manual/html_node/Coprocesses.html) (B.8); [The Set Builtin](https://www.gnu.org/software/bash/manual/html_node/The-Set-Builtin.html) (B.8, B.10); [Bash Variables](https://www.gnu.org/software/bash/manual/html_node/Bash-Variables.html) and [The Shopt Builtin](https://www.gnu.org/software/bash/manual/html_node/The-Shopt-Builtin.html) (B.2, B.5, B.10); [Event Designators](https://www.gnu.org/software/bash/manual/html_node/Event-Designators.html) and [Bash History Builtins](https://www.gnu.org/software/bash/manual/html_node/Bash-History-Builtins.html) (B.2).
2. `man bash`, section READLINE, Bash 5.2.37, local page. Every key in the B.2 table was matched to its default Emacs-mode binding there.
3. *GNU Coreutils manual*, Free Software Foundation: [timeout](https://www.gnu.org/software/coreutils/manual/html_node/timeout-invocation.html) (B.8), [uniq](https://www.gnu.org/software/coreutils/manual/html_node/uniq-invocation.html), [sort](https://www.gnu.org/software/coreutils/manual/html_node/sort-invocation.html), [tee](https://www.gnu.org/software/coreutils/manual/html_node/tee-invocation.html), [stdbuf](https://www.gnu.org/software/coreutils/manual/html_node/stdbuf-invocation.html), [nohup](https://www.gnu.org/software/coreutils/manual/html_node/nohup-invocation.html), [mktemp](https://www.gnu.org/software/coreutils/manual/html_node/mktemp-invocation.html) (B.7 to B.9).
4. *GNU Grep manual*, <https://www.gnu.org/software/grep/manual/grep.html> (options and exit status; B.9).
5. *GNU sed manual*, <https://www.gnu.org/software/sed/manual/sed.html> (`s` command, `&`, `-i[SUFFIX]`; B.3, B.9).
6. `man xargs` and `man find` (GNU findutils 4.10.0, local pages): `-0`, `-r` as a GNU extension, `-exec … {} +` (B.7). `man flock` (util-linux, local page): `-w` (B.8).
7. *jq 1.8 Manual*, <https://jqlang.org/manual/> (`--slurp`, `min_by`; B.9). The laptop has jq 1.7; both features ran there.
8. `pgrep(1)`, procps-ng, <https://man7.org/linux/man-pages/man1/pgrep.1.html> (the pattern is an extended regular expression; `-f` matches the full command line; B.14).
9. *The Open Group Base Specifications Issue 8 (POSIX.1-2024), Shell Command Language*, <https://pubs.opengroup.org/onlinepubs/9799919799/utilities/V3_chap02.html> (the portable `sh` baseline; B.12).
10. ShellCheck: [release v0.11.0](https://github.com/koalaman/shellcheck/releases/tag/v0.11.0) and [SC2029](https://www.shellcheck.net/wiki/SC2029) (B.10).
11. *uv documentation, Installation: shell autocompletion*, Astral, <https://docs.astral.sh/uv/getting-started/installation/> (B.2).

**Secondary sources to expand with**

- Greg Wooledge and contributors, *BashGuide*, *BashFAQ* and *BashPitfalls*, <https://mywiki.wooledge.org/> (quoting, arrays, `set -e` pitfalls).
- Arnold Robbins and Nelson H. F. Beebe, *Classic Shell Scripting* (O'Reilly, 2005): portable shell and the text toolkit.
- Brian W. Kernighan and Rob Pike, *The Unix Programming Environment* (Prentice Hall, 1984): pipes, filters, and the shell as a language.
- Alfred V. Aho, Brian W. Kernighan and Peter J. Weinberger, *The AWK Programming Language*, 2nd ed. (Addison-Wesley, 2023).
- Michael Kerrisk, *The Linux Programming Interface* (No Starch, 2010): file descriptors, signals, process groups.
- MIT, *The Missing Semester of Your CS Education*, <https://missing.csail.mit.edu/> (shell tools and scripting lectures).

**Unverified claims**

- macOS ships Bash 3.2 and lacks the listed features (B.12): not tested on macOS and no Apple page was opened.
- Zsh's different default splitting and globbing, and the BusyBox utility gaps (B.12): not tested here.
- The ShellCheck archive hash (B.10): no hash is in the tracked tree.
- Interactive keyboard recipes, `script` recording, and all remote execution: labelled (unverified) in the text.

Next: [Chapter 0: Foundations →](00_foundations_ai_ml_deep_learning.md)
