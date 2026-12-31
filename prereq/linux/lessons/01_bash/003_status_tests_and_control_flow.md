# 003 — Exit status, tests, and control flow

## Prerequisites

Complete [001](001_shell_commands_and_argument_vectors.md) and [002](002_quoting_expansion_and_data_boundaries.md). You should preserve argument boundaries, understand a copied child environment, and distinguish the bytes printed by a command from its status. This lesson introduces the control structures needed for useful Bash programs; it does not assume programming experience.

Every Bash block runs independently in an empty disposable directory under clean Bash 5.2, with exact output shown immediately after it. No block requires root, a network, or home-directory changes. Expected failures are inspected or handled. Experienced readers can begin with the translation questions and examples 4, 10–13 to diagnose gaps in their status model.

## Learning goals

You will branch on commands' statuses, distinguish string tests from integer arithmetic, preserve a failure before another command overwrites it, and write loops that retain both whitespace and a final line lacking a newline. You will also explain short-circuit evaluation, pipeline status, subprocess variable scope, and the limits of automatic exit-on-error behavior.

## Mental model

Bash control flow asks whether a command succeeded. **Status zero is shell success; nonzero is not success.** A test command can use status 1 to mean an ordinary false proposition, not a malfunction. A command-specific interface may use several nonzero statuses for different meanings, so read that interface rather than treating every nonzero value as the same operational error.

`if commands; then ...; elif commands; then ...; else ...; fi` executes the condition commands and chooses a branch using the last condition command's status. `elif` means “else, test another condition.” The terminating `fi` closes the construct. Semicolons separate commands when writing several parts on one line; newlines can perform that separation too.

`while commands; do ...; done` repeats while the condition succeeds. `until commands; do ...; done` repeats while the condition fails. `for item in words; do ...; done` iterates over the expanded list of words. An iteration is one execution of the body. `break` leaves the nearest loop; `continue` skips to that loop's next iteration. Ensure loops can finish: a changing counter or a consumed input stream gives a concrete stopping argument.

`[[ ... ]]` is Bash conditional syntax, not an external program. It handles strings, patterns, and file predicates without ordinary word splitting or pathname expansion of its operands. `[ ... ]` is another interface: `[` is a command, and its final `]` must be a separate argument. Its arguments still need ordinary command quoting. These interfaces are related but not interchangeable spellings.

Integer arithmetic has another success rule: the command `(( expression ))` succeeds if the expression's numerical value is nonzero. Thus **arithmetic nonzero maps to shell status zero**. The expansion `$(( expression ))` instead supplies the computed integer as text; it is not by itself a conditional command. Keeping these two levels separate prevents a common inversion error.

## Speaking the language

| Form | Spoken reading | Meaning |
| --- | --- | --- |
| `if command; then` | “If the command succeeds” | Branch on status, not printed text |
| `[[ -n $text ]]` | “Text is nonempty” | True when the string has at least one character |
| `[[ -z $text ]]` | “Text is empty” | True when the string has zero characters |
| `[[ $text == "$expected" ]]` | “Text equals this literal expected string” | Quote the right-hand operand for literal comparison |
| `[[ -f $path ]]` | “Path resolves to a regular file” | Tests a property at that moment; does not guarantee a later open will see the same object |
| `[ "$count" -eq 3 ]` | “Count is numerically equal to three” | Command-style integer comparison |
| `(( count < 3 ))` | “Count is less than three” | Bash arithmetic conditional |
| `left && right` | “Run right if left succeeds” | Short-circuit command list |
| `left || right` | “Run right if left fails” | Short-circuit command list |
| `! command` | “Negate the command's success” | Status zero becomes one; nonzero becomes zero |
| `IFS= read -r line` | “Read one line without field trimming or backslash decoding” | Preserve line contents, excluding the newline delimiter |

`true` and `false` are commands that produce no output and return zero and one respectively. `$?` holds the most recent status. An assignment such as `saved=$?` captures it, but the assignment itself then becomes the most recent command. Inspect or save a status before running unrelated output or tests.

`&&` and `||` between commands have equal precedence and associate left to right. Inside `[[ ... ]]`, they combine conditional expressions and `&&` has higher precedence than `||`. To avoid hidden dependence on precedence, use explicit grouping or a clear `if` structure.

The file tests `-f` and `-d` ask whether a path resolves to a regular file or directory; `-e` asks whether the path exists, following a symbolic link. A **symbolic link** is a filesystem entry that refers to another pathname; `-L` tests the link entry itself, including a link whose target is missing. These are observations, not atomic guarantees about later operations. Security-sensitive file-opening procedures are a later systems topic.

## Translation practice

1. A program prints `false` and returns zero. Does `if program` take its success branch?
2. `count=0` followed by `((count++))` changes which value, and reports which status? Distinguish the old expression value from the new stored value.
3. Translate `A && B || C` into the circumstances in which B runs and those in which C runs. Is it always equivalent to `if A; then B; else C; fi`?
4. A successful `printf` follows a failed command. What will a later expansion of `$?` describe?
5. A file's last text record does not end in a newline. Does an ordinary newline-reading loop necessarily execute its body for that last record?

## Worked examples

### 1. Save the status while it still describes the intended command

```bash
if false; then
    printf 'unexpected success\n'
else
    saved=$?
    printf 'failure status=%s\n' "$saved"
fi
printf 'latest status=%s\n' "$?"
```
```output
failure status=1
latest status=0
```

The first saved value describes `false`. The later zero comes from the successful conditional branch, whose last command was `printf`. An `if` command returns the status of the last command executed in its selected branch, or zero if no condition succeeds and no branch runs. Do not treat every later `$?` as a permanent record of the original failure.

### 2. Literal comparison differs from pattern comparison

```bash
name='report.log'
pattern='*.log'
if [[ $name == $pattern ]]; then
    printf 'pattern matched\n'
fi
if [[ $name == "$pattern" ]]; then
    printf 'literal matched\n'
else
    printf 'literal did not match\n'
fi
```
```output
pattern matched
literal did not match
```

For `==` inside `[[ ]]`, an unquoted right-hand operand is a pattern; `*` matches any string here. This is string pattern matching, not a search of the directory. Quoting the right-hand expansion makes the asterisk literal. Spaces inside an operand are not split in either version.

### 3. Choose a test interface deliberately

```bash
text='two words'
count=3
printf 'sample\n' > record.txt
if [[ -n $text && -f record.txt ]]; then
    printf 'text and file present\n'
fi
if [ "$count" -eq 3 ]; then
    printf 'integer equal\n'
fi
```
```output
text and file present
integer equal
```

Inside `[[ ]]`, `&&` joins two predicates. In the second condition, the spaces after `[` and before `]` create required separate arguments. The quoted count is valid integer text here. Supplying malformed integer text to `[` is an error, not the same as a valid unequal comparison. Do not use the historical `-a` and `-o` operators to assemble complex `[` expressions; use separate tests joined by shell operators or use `[[ ]]` in Bash.

### 4. Arithmetic truth and post-increment status

```bash
count=0
if ((count++)); then
    printf 'old value was nonzero\n'
else
    saved=$?
    printf 'old value was zero; status=%s\n' "$saved"
fi
printf 'new count=%s\n' "$count"
count=$((count + 1))
printf 'after assignment=%s\n' "$count"
```
```output
old value was zero; status=1
new count=1
after assignment=2
```

The postfix `++` operator increments the variable but gives the expression its old value. Zero makes the arithmetic command return status one even though the increment happened successfully. The later arithmetic expansion computes a value for an assignment. With no command substitution, this valid assignment returns zero, independently of whether its assigned numeric value is zero.

### 5. Validate bounded decimal text before arithmetic

```bash
export LC_ALL=C
input=08
if [[ $input =~ ^[0-9]+$ ]] && ((${#input} <= 6)); then
    number=$((10#$input))
    printf 'decimal=%s\n' "$number"
else
    printf 'invalid input\n'
fi
```
```output
decimal=8
```

`=~` tests a regular expression. Here `^` anchors its start, `[0-9]` accepts one ASCII decimal digit under `LC_ALL=C`, `+` requires one or more, and `$` anchors its end. This validates the entire string before arithmetic evaluation; quoting the whole regular-expression operand would make it literal instead. The second test limits the text to six digits, a deliberate small range for this example. `10#` explicitly selects base ten: otherwise Bash interprets a leading-zero integer literal as octal, in which `08` is invalid.

Bash arithmetic is fixed-width integer arithmetic, not the unbounded integer mathematics used in a proof. It can overflow without a diagnostic. Values of variable names can also be interpreted recursively as arithmetic expressions; arithmetic is not a safe general parser for untrusted text. This example accepts only a bounded unsigned decimal language, then converts it. The same rule does not automatically handle signs, decimal fractions, or arbitrary large values.

### 6. A short-circuit list is not always an if/else

```bash
true && false || printf 'fallback ran\n'
if true; then
    if false; then
        printf 'second command succeeded\n'
    else
        printf 'success branch encountered failure\n'
    fi
else
    printf 'initial condition failed\n'
fi
```
```output
fallback ran
success branch encountered failure
```

The first list runs its fallback because the middle command failed, even though the first command succeeded. If the middle command can fail, `A && B || C` cannot express “run C only when A fails.” The explicit conditional states which failure belongs to which branch.

### 7. Iterate over argument boundaries, including an empty element

```bash
count=0
for item in 'red blue' '' green; do
    count=$((count + 1))
    printf '%s:<%s>\n' "$count" "$item"
done
printf 'total=%s\n' "$count"
```
```output
1:<red blue>
2:<>
3:<green>
total=3
```

The loop traverses three words, not four whitespace-delimited visual pieces. Each body execution increments the counter, and there are finitely many words. Quoted `"$@"` or `"${items[@]}"` can supply a previously constructed list with the same preservation rules.

### 8. Preserve whitespace, backslashes, and a final unterminated line

```bash
printf '  alpha  \nbeta\\tail\nlast' > records.txt
count=0
while IFS= read -r line || [[ -n $line ]]; do
    count=$((count + 1))
    printf '%s:<%s>\n' "$count" "$line"
done < records.txt
printf 'records=%s\n' "$count"
```
```output
1:<  alpha  >
2:<beta\tail>
3:<last>
records=3
```

`< records.txt` connects the whole loop's input to the file. `read` ordinarily ends a record at a newline, removes that delimiter, and reports success. With `IFS=` it does not trim or split the text; `-r` keeps backslashes literal. At end-of-file, abbreviated **EOF**, `read` can assign the remaining text but return a nonzero status because no newline completed the read. The `|| [[ -n $line ]]` condition admits that final nonempty record. On the next read, the value is empty and both tests fail, ending the loop. A newline-terminated empty record still produces a successful read and is processed.

This is a text-file pattern, not a general binary protocol. It intentionally accepts a missing final newline; if that indicates a truncated or invalid record in your file format, reject it instead. Read errors, interrupted input, and binary records need additional policy beyond this small regular-file example.

### 9. A piped loop can run in another shell context

```bash
shopt -u lastpipe
count=0
printf 'a\nb\n' | while IFS= read -r line; do
    count=$((count + 1))
done
printf 'parent count=%s\n' "$count"
```
```output
parent count=0
```

A **pipeline** connects one command's standard output to the next command's standard input using `|`. By default, Bash runs components of a multi-command pipeline in subshell environments, generally separate processes; changes to variables there do not update the parent. `shopt -u lastpipe` explicitly disables the option that can allow the final pipeline component to run in the current shell when job control is inactive. Example 8 redirects input into the loop instead, preserving its counter in the current shell. Do not “fix” this scoping issue with export; exported variables are still copied.

### 10. Pipeline success depends on the selected policy

```bash
set +o pipefail
if false | true; then
    codes=("${PIPESTATUS[@]}")
    printf 'default pipeline succeeded; components=%s,%s\n' "${codes[0]}" "${codes[1]}"
fi
set -o pipefail
if false | true; then
    printf 'unexpected pipeline success\n'
else
    saved=$?
    printf 'pipefail status=%s\n' "$saved"
fi
```
```output
default pipeline succeeded; components=1,0
pipefail status=1
```

Without `pipefail`, a foreground pipeline returns its last command's status. With `pipefail`, it returns the rightmost nonzero component status, or zero if all succeed. “Rightmost” means position in the pipeline, not which process finishes last. `PIPESTATUS` is Bash's array of individual statuses for the most recent foreground pipeline. The first command inside the success branch copies it before another command replaces that evidence. Capturing `$?` and `PIPESTATUS` in separate later commands will not preserve both original values automatically.

### 11. Exit-on-error is conditional, not a universal exception mechanism

```bash
/bin/bash --noprofile --norc -c '
set -e
if false; then
    printf "unexpected success\n"
fi
printf "continued after tested failure\n"
'
```
```output
continued after tested failure
```

`set -e`, also called **errexit**, does not exit for every nonzero status. Tested conditions are among its explicit exceptions. Exceptions also apply to conditions of `while` and `until`, commands in `&&`/`||` lists other than the final command, negated pipelines, and non-final pipeline components subject to the pipeline status rules. Error-exit behavior therefore depends on the surrounding syntax.

A particularly important extension of that rule appears with functions. The syntax `name() { commands; }` defines a shell function; writing its name invokes those commands. Consider the next complete child-shell example:

```bash
/bin/bash --noprofile --norc -c '
set -e
fail_then_print() {
    false
    printf "function continued\n"
}
if fail_then_print; then
    printf "condition succeeded\n"
fi
'
```
```output
function continued
condition succeeded
```

Because the function invocation is tested by `if`, errexit is ignored within this function body. The successful final `printf` becomes its status. A function that needs to stop on a particular failure must check that failure explicitly and return an appropriate nonzero status. `return` ends a function and supplies its status; it differs from `exit`, which exits the shell context. Adding `set -e` is not a substitute for specifying expected failures and propagation. Further nuances, including command-substitution inheritance and traps, belong to later error-handling lessons; do not infer their behavior from this demonstration.

### 12. Capturing output can preserve status, while embedding output can hide it

```bash
if value=$(false); then
    printf 'unexpected assignment success\n'
else
    saved=$?
    printf 'assignment status=%s value=<%s>\n' "$saved" "$value"
fi
if printf '%s' "$(false)"; then
    printf 'outer printf succeeded\n'
fi
```
```output
assignment status=1 value=<>
outer printf succeeded
```

An assignment-only command containing command substitution takes the status of its last command substitution, assuming no other error. The first condition can therefore detect failure. In the second condition, `printf` is the command being tested; the inner failure does not make the outer successful print fail. Capturing output and choosing which status to propagate are separate design decisions.

### 13. Use case for a small explicit vocabulary

```bash
action=inspect
case "$action" in
    inspect|list)
        printf 'read-only branch\n'
        ;;
    change)
        printf 'change branch\n'
        ;;
    *)
        printf 'unknown action\n'
        ;;
esac
```
```output
read-only branch
```

`case` compares one expanded value with patterns in order. `inspect|list` accepts either literal word. `;;` finishes the selected branch; `esac` closes the construct. The final `*` handles remaining strings. This is dispatch over an explicit vocabulary, not permission to run arbitrary input as a command. A real program must also enforce authorization within any branch that changes state.

## Exercises

1. A command prints the word `false` but returns zero. Which `if` branch runs, and why?
2. Show why printing a log message before capturing `$?` can lose the original failure. Describe the correct order in words.
3. Compare `[[ $name == $pattern ]]` and `[[ $name == "$pattern" ]]` for name `x.txt` and pattern `*.txt`. Does either consult the filesystem?
4. Starting with count zero, give the stored count and status after `((count++))`. Compare with `count=$((count + 1))` from the same starting state.
5. Explain why testing digit-only text, imposing a length limit, and using `10#` solve different problems. Would this unsigned-decimal contract accept `-2` or `3.5`?
6. Give a counterexample to treating `A && B || C` as if/else. State precisely why C runs in your example.
7. Predict the iterations of `for item in 'a b' '' c`. Would joining those values into a string and later expanding it unquoted preserve the loop?
8. Explain the role of each part of `IFS= read -r line || [[ -n $line ]]`. What happens to an empty newline-terminated record, and to a final nonempty record lacking a newline?
9. A piped loop changes `count`, but the parent still prints zero. Explain the scope and give the input-redirection alternative without exporting the variable.
10. A pipeline's component statuses, left to right, are 3, 7, and 0. Give its default and `pipefail` statuses. Does finish order matter?
11. Explain why `set -e` does not exit in example 11, including the function variant. Why is this more than a stylistic objection?
12. Explain the status difference between `value=$(false)` and `printf '%s' "$(false)"`. Assume the outer print itself succeeds.
13. Design a `case` vocabulary with two accepted actions and a fallback. Explain why interpolating an action into `bash -c` would be a different operation.
14. Negating a failed command using `!` produces which status? If you inspect `$?` in the resulting success branch, can you recover the original status 7 from it?

## Worked solutions

1. The success branch runs. Bash inspects status zero, not the human-readable text `false`.
2. The log command becomes the most recent command and replaces `$?`. First branch on the intended command and save its status immediately in the failure branch; then log using the saved value.
3. The unquoted pattern comparison succeeds because `*` matches `x`. The quoted literal comparison fails because `x.txt` does not equal the literal five-character string `*.txt`. Neither comparison lists directory entries; both compare strings.
4. Post-increment stores one but evaluates to the old zero, so `((count++))` returns one. The assignment with arithmetic expansion stores one and returns zero in this valid assignment-only case. A successful state change does not imply every command form reports zero.
5. The digit test restricts the input language and excludes executable arithmetic expressions. The length bound keeps this particular accepted numeric range small. The base prefix avoids octal interpretation of leading zeros. The stated grammar rejects both `-2` and `3.5`; supporting other representations requires a separate contract.
6. Let A be `true`, B be `false`, and C print a fallback. A succeeds, so B runs; B fails, so the whole left `&&` list has nonzero status and C runs. In an actual `if A` success branch, failure of B does not retroactively choose the `else` branch.
7. There are three iterations: `a b`, empty, and `c`. Joining and unquoted splitting can turn `a b` into two fields and remove the empty element, so it is not an equivalent representation.
8. Empty `IFS` prevents field trimming/splitting; `-r` preserves backslashes; `read` obtains a record; the final conditional admits partial nonempty text at EOF. A newline-terminated empty record succeeds at `read` and enters the loop. An unterminated nonempty final record makes `read` fail but passes `-n`, entering once before EOF ends the loop.
9. With the demonstrated default pipeline behavior, the loop updates a subshell's copy. Use `while ...; do ...; done < records.txt` so the loop runs in the current shell and reads the file through redirected standard input. Export does not create shared state.
10. The default is zero, the final component's status. With `pipefail` it is seven, the rightmost nonzero status. Finish order does not change that selection.
11. The failed condition is intentionally being tested. Bash's errexit exceptions apply to that syntax, and a tested function invocation causes its body to run with errexit ignored. The body can continue and end with success after an internal failure, so correctness of failure propagation is affected.
12. The assignment-only command adopts its substitution's status one. The other command's status is the successful outer `printf` status zero. Both substitutions capture empty output; output equality does not imply status equality.
13. For example, accept literal `inspect` and `list`, and use `*` to report unsupported input. This maps data to explicitly written branches. `bash -c` instead treats the supplied string as shell program source, introducing parsing and possible execution beyond that vocabulary.
14. `!` converts any nonzero status to zero. The resulting `$?` reports that negated status, so it cannot distinguish an original seven from another nonzero value. To retain the original status, use an ordinary `if command; then ...; else saved=$?; ...; fi` structure.

## Checkpoint

Predict both output and final status for the examples before running them. Explain one case where nonzero is a valid false proposition, one where a failed inner command is hidden by outer success, and one where a variable update occurs in another process context. Write a whitespace-preserving file loop and justify its stopping condition and EOF policy.

The first three lessons establish a small, executable reasoning base. They do not complete Bash, Linux administration, systems programming, or security training. Continue through the course map for functions, redirections, process control, failure handling, testing, and controlled systems labs as those units are delivered.

## Primary references

Semantics were checked against the installed GNU Bash 5.2 manual, sections 3.2.3–3.2.5, 3.7.5, 4.3.1, and 6.4–6.5, and local `help [[`, `help read`, `help set`, and `help let`. Corresponding GNU references are [conditional constructs](https://www.gnu.org/software/bash/manual/html_node/Conditional-Constructs.html), [pipelines](https://www.gnu.org/software/bash/manual/html_node/Pipelines.html), [the set builtin](https://www.gnu.org/software/bash/manual/html_node/The-Set-Builtin.html), and [shell arithmetic](https://www.gnu.org/software/bash/manual/html_node/Shell-Arithmetic.html). The examples target Bash 5.2; Bash-specific constructs should not be silently transplanted into scripts declaring another shell.
