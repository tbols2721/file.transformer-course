# 005 — Functions, arrays, and interfaces

## Prerequisites

Complete lessons 001–004, especially the distinction between argv and source, quoted array expansion, success status zero, and current-shell versus child state. Every Bash example here runs independently in a fresh empty directory under clean noninteractive Bash 5.2. No example relies on a function defined by a previous block.

## Learning goals

Write a function with an explicit argument and result contract. Separate output bytes, completion status, and caller-state effects. Use local variables while understanding Bash's dynamic scope. Preserve argv in arrays, validate option values before arithmetic, and parse repeated function invocations without retaining a previous parser's position.

## Mental model

A **function** is a named shell command list. Defining it records instructions; invoking it executes those instructions. The function receives its own positional parameters `$1`, `$2`, and so on. `$#` counts them, `"$@"` preserves their boundaries, and `shift` discards a specified number from the function's current argument list. Its caller's positional parameters are restored afterward.

An ordinary function call runs in the current shell. It can change variables, directories, options, traps, and open descriptors unless its implementation deliberately preserves them. A function is not automatically a child process. Command substitution around a call runs that evaluation in a subshell environment and captures its stdout, changing both the result path and which state can survive.

Write three lines of an **interface contract** before implementation: accepted arguments; output and status meanings; permitted effects. For example: “Accept one exact profile name from fast or safe. Print its numeric setting to stdout. Return zero when valid, 64 for an invalid request, write any diagnostic to stderr, and change no caller variables.” The number 64 is this interface's chosen status, not a Bash guarantee about every command.

## Speaking the language

| Source | Spoken reading | Meaning |
| --- | --- | --- |
| `name() { ...; }` | “Define function name” | Store a command body |
| `name "$argument"` | “Invoke name with one preserved argument” | Execute its body with those positional parameters |
| `local value=...` | “Create a local value binding” | Shadow an outer variable during this call |
| `return 7` | “Return status seven” | Stop this function and supply a nonzero completion status |
| `printf '%s\n' "$value"` | “Write value as one line” | Produce output bytes, not a return-status object |
| `items+=("$value")` | “Append one array element” | Preserve the value as a separate element |
| `"${!items[@]}"` | “Each populated array index” | Enumerate indices rather than element values |
| `getopts ':n:v' option` | “Parse n with a value and v without a value” | Advance through options with explicit silent-error handling |

`local` uses **dynamic scope**: a called function can see and modify a local variable in its caller unless it shadows that name itself. Local therefore means bounded lifetime and visibility through the call chain, not lexical privacy. Bash's [function documentation](https://www.gnu.org/software/bash/manual/html_node/Shell-Functions.html) explains this scope model. Choose deliberate local names and explicit arguments rather than depending on invisible caller bindings.

## Translation practice

Translate “invoke the checker once with these three original strings” into an array and `checker "${arguments[@]}"`. Translate “the producer may print a partial result and fail” into an assignment inside an explicit `if`, with the status captured immediately in `else`. Repair “return the string with return”: `return` supplies a small integer status; stdout, a file, or an explicitly documented caller variable supplies data.

Before running each example, predict both its text and which names remain changed afterward. Those are separate questions even when the text looks correct.

## Worked examples

### 1. Positional arguments belong to the invocation

```bash
show() {
    printf 'function count=%s first=<%s>\n' "$#" "$1"
    shift
    printf 'remaining=<%s>\n' "$@"
}
set -- outer unchanged
show 'two words' '' tail
printf 'caller count=%s first=%s\n' "$#" "$1"
```
```output
function count=3 first=<two words>
remaining=<>
remaining=<tail>
caller count=2 first=outer
```

The empty argument survives both the call and the shift. This function assumes at least one argument; production code must validate that assumption before reading `$1`. A shell function's `$0` remains the shell or script name; it does not automatically become the function's name.

### 2. A local binding can be visible to a called function

```bash
label=global
mutate_visible() { label=changed; }
outer() {
    local label=local
    mutate_visible
    printf 'inside outer=%s\n' "$label"
}
outer
printf 'global=%s\n' "$label"
```
```output
inside outer=changed
global=global
```

The called function assigns the nearest visible label, which is outer's local binding. Returning removes that binding and exposes the unchanged global label. This is a useful controlled demonstration, not a recommendation to build hidden cross-function dependencies. Explicit inputs make a function's required state reviewable.

### 3. Output, status, and mutation are different channels

```bash
count=0
produce() {
    count=$((count + 1))
    printf 'partial value\n'
    return 7
}
if captured=$(produce); then
    status=0
else
    status=$?
fi
printf 'captured=<%s> status=%s caller-count=%s\n' "$captured" "$status" "$count"
if produce > direct.txt; then
    direct_status=0
else
    direct_status=$?
fi
printf 'direct status=%s caller-count=%s\n' "$direct_status" "$count"
/bin/cat direct.txt
```
```output
captured=<partial value> status=7 caller-count=0
direct status=7 caller-count=1
partial value
```

The assignment-only command gets the command substitution's status. Captured output remains available even when that status is failure; do not promote it to a valid result automatically. Command substitution removes trailing newlines, as lesson 002 demonstrated. The direct call changes the current shell's count; its redirection changes only the output destination, not the process context.

### 4. A declaration can hide a substitution's status

```bash
fail_after_output() { printf 'fragment'; return 8; }
bad_capture() {
    local value=$(fail_after_output)
    printf 'declaration status=%s value=<%s>\n' "$?" "$value"
}
good_capture() {
    local value status
    if value=$(fail_after_output); then
        status=0
    else
        status=$?
    fi
    printf 'producer status=%s value=<%s>\n' "$status" "$value"
}
bad_capture
good_capture
```
```output
declaration status=0 value=<fragment>
producer status=8 value=<fragment>
```

`local` is a command, so its successful declaration supplies the first status. Separating declaration from assignment makes the producer's completion result observable. The same concern applies to other declaration builtins such as `export` and `readonly`; do not infer their status from a substitution that happened while constructing their arguments.

### 5. Arrays preserve argument boundaries and can contain gaps

```bash
arguments=('two words' '' '*.cfg')
arguments+=('--literal')
inspect() {
    printf 'count=%s\n' "$#"
    printf 'arg=<%s>\n' "$@"
}
inspect "${arguments[@]}"
unset 'arguments[1]'
printf 'populated=%s\n' "${#arguments[@]}"
for index in "${!arguments[@]}"; do
    printf 'index=%s value=<%s>\n' "$index" "${arguments[index]}"
done
```
```output
count=4
arg=<two words>
arg=<>
arg=<*.cfg>
arg=<--literal>
populated=3
index=0 value=<two words>
index=2 value=<*.cfg>
index=3 value=<--literal>
```

Deleting one element does not renumber the rest. `${#arguments[@]}` counts populated elements, not the largest index plus one. Quoting the argument to unset avoids filename expansion of its bracket syntax. The numeric array index here comes from Bash's own populated-index list. Arithmetic subscripts are expression contexts; do not feed an untrusted expression into one as though it were an inert string key.

### 6. Associative keys are strings, and ordering is a separate contract

```bash
declare -A endpoint=([primary]='host one' [backup]='host two')
for role in primary backup; do
    printf '%s=<%s>\n' "$role" "${endpoint[$role]}"
done
printf 'entries=%s\n' "${#endpoint[@]}"
```
```output
primary=<host one>
backup=<host two>
entries=2
```

An **associative array** maps nonempty string keys to values; `declare -A` selects that kind instead of a numeric-indexed array. The example supplies its traversal order explicitly. Do not promise alphabetical or insertion order for a general associative-array expansion. Ordinary exported environment variables are strings; exporting a Bash array does not serialize its elements into a portable environment value. Choose an explicit argument, file, or record format when crossing a process boundary. See GNU's [array reference](https://www.gnu.org/software/bash/manual/html_node/Arrays.html).

### 7. Validate a finite input contract before using a value

```bash
setting() {
    if (( $# != 1 )); then
        printf 'expected one profile\n' >&2
        return 64
    fi
    case $1 in
        fast) printf '3\n' ;;
        safe) printf '1\n' ;;
        *) printf 'unknown profile\n' >&2; return 64 ;;
    esac
}
if value=$(setting safe); then
    printf 'accepted=%s\n' "$value"
fi
if value=$(setting 'fast; unexpected' 2> diagnostic.txt); then
    printf 'unexpected acceptance\n'
else
    status=$?
    printf 'rejected=%s\n' "$status"
    /bin/cat diagnostic.txt
fi
```
```output
accepted=1
rejected=64
unknown profile
```

The case statement matches an exact allowed word. Quoting protects the argument boundary, while validation establishes that the value belongs to the function's accepted domain. Those are separate requirements. The deliberate error's stderr is captured and then displayed as observed stdout, so the overall example has empty stderr and exits successfully.

### 8. Parse options with a fresh parser position on every call

```bash
repeat_message() {
    local OPTIND=1 OPTARG option
    local count=1 verbose=no item index
    while getopts ':n:v' option; do
        case $option in
            n) count=$OPTARG ;;
            v) verbose=yes ;;
            :) printf 'missing value for -%s\n' "$OPTARG" >&2; return 64 ;;
            \?) printf 'unknown option -%s\n' "$OPTARG" >&2; return 64 ;;
        esac
    done
    shift "$((OPTIND - 1))"
    case $count in
        [123]) ;;
        *) printf 'count must be 1, 2, or 3\n' >&2; return 64 ;;
    esac
    if (( $# != 1 )); then
        printf 'expected one message\n' >&2
        return 64
    fi
    item=$1
    printf 'verbose=%s count=%s\n' "$verbose" "$count"
    for ((index=0; index<count; index++)); do
        printf '<%s>\n' "$item"
    done
}
repeat_message -v -n 2 -- 'two words'
repeat_message -- '-n'
if repeat_message -n 2> diagnostic.txt; then
    printf 'unexpected acceptance\n'
else
    status=$?
    printf 'rejected=%s\n' "$status"
    /bin/cat diagnostic.txt
fi
```
```output
verbose=yes count=2
<two words>
<two words>
verbose=no count=1
<-n>
rejected=64
missing value for -n
```

`getopts` advances OPTIND, the index of the next argument to process, and places a required option value in OPTARG. A local OPTIND initialized to one prevents this call from inheriting a previous parse position. The leading colon in `:n:v` suppresses automatic diagnostics: the function handles `:` for a missing required value and `?` for an unknown option. `n:` declares that n needs a value; v does not. `--` ends option parsing, permitting a message beginning with a hyphen. The shift removes only the parsed arguments.

The arithmetic loop `for ((index=0; index<count; index++))` has three expressions. Bash first initializes `index` to zero once. Before each iteration it tests `index<count`: a nonzero arithmetic value permits the body to run, and zero ends the loop. After each completed body it evaluates `index++`, increasing the index by one, then tests again. Thus count two runs the body with indices zero and one. These expressions are arithmetic, so variable names do not need a dollar sign; this is a different loop form from `for item in ...`, which visits a list of words.

This contract accepts counts 1–3 using a string pattern before evaluating them arithmetically; a string of digits of arbitrary length would still require range and overflow handling. Bash's getopts parses short options, not a complete GNU long-option language. It stops at the first ordinary operand unless `--` ended options earlier. The [builtin contract](https://www.gnu.org/software/bash/manual/html_node/Bourne-Shell-Builtins.html) and local `help getopts` specify its parser variables and status conventions.

### 9. Source includes commands in the current shell

```bash
printf '%s\n' 'included_value=defined' 'printf "include executed\n"' > definitions.bash
. ./definitions.bash
printf 'caller value=%s\n' "$included_value"
```
```output
include executed
caller value=defined
```

The dot builtin, also spelled source in Bash, executes the file in the current shell; it does not merely read declarations. A sourced library can change the caller's state and execute arbitrary commands with its authority. Use a deliberate path and review its trust boundary. `bash file` executes in another process; `./file` instead asks the operating system to execute the file and may use its shebang. These are different interfaces with different state and permission requirements.

## Exercises

1. A caller has positional parameters outer and tail. A function receives a, an empty string, and b, then shifts once. Give both argument lists before and after return. Does `$0` change to the function name?
2. In example 2, change mutate_visible so it declares `local label=private`. What does outer print, and why? Which model of local scope would incorrectly predict the original example?
3. A function prints a row and returns seven. Explain what the caller receives through a direct call, a pipe, and a command substitution. In which arrangement can a current-shell variable mutation survive?
4. Explain why `local result=$(producer)` can report success when producer failed. Give a complete structure that preserves the original failure status without losing captured output.
5. An array has elements at indices 0 and 5. What does its element count mean? Explain why iterating arithmetic indices from zero to count−1 is wrong, and give the correct traversal expansion.
6. You have a command name chosen by the program and arguments `two words`, an empty string, and `*`. Describe how to store and invoke them without eval. Which additional trust question remains if the command name itself is user-controlled?
7. An associative array contains primary and backup endpoints. Does its general expansion promise the display order used here? How would you create a portable child-process interface for those two values?
8. For `getopts ':n:v'`, explain the leading colon, the colon after n, OPTIND, OPTARG, and `shift "$((OPTIND-1))"`. Why is local OPTIND=1 necessary for a reusable function?
9. Predict parsing for `-n 2 -- '-v'`, `-n`, `-x`, and `message -v`. Which cases have an option error, which have an operand-contract error, and which can succeed under example 8?
10. Why does matching only `[0-9]+` not fully validate a count before arithmetic? Explain how the count contract in example 8 avoids that problem.
11. Compare `. ./library.bash`, `bash ./library.bash`, and a function call. Identify process context, potential caller effects, and the authority given to the source.
12. Design an interface returning multiple arbitrary argument strings. Explain why space joining and command substitution are insufficient general encodings, and identify one explicit alternative.

## Worked solutions

1. During the call the function first has a, empty, b, then empty, b after shift. The caller's outer, tail are restored afterward. `$0` remains the shell or script name. A function's positional parameters and its name are different pieces of state.
2. The modified helper prints nothing and its private local disappears on return; outer retains local and prints that value. The global remains global. A lexical-private interpretation of Bash local would wrongly predict that the original helper could not alter outer's binding. Bash resolves visible local names through the active call chain.
3. A direct call writes to the caller's current stdout and returns seven; its variable changes can survive. A function in a normal multi-command pipeline runs in a subshell, and its status must be found through pipeline rules. Command substitution captures output without trailing newlines in a subshell and an assignment-only capture reports seven. Output and state must be considered independently, and the lastpipe exception requires explicit settings.
4. Local's declaration status masks the substitution's status. First declare `local result status`; then use `if result=$(producer); then status=0; else status=$?; fi`. Use or discard the output according to that status. Returning status afterward requires an explicit `return "$status"`; printing a diagnostic first must not overwrite the saved value.
5. The count is two although the largest index is five. Iterating 0 and 1 omits index five and visits a missing element. Use `for index in "${!items[@]}"; do ...; done` for populated indices, or `"${items[@]}"` when only the values matter.
6. Put the arguments in `args=('two words' '' '*')` and invoke the fixed command with `"${args[@]}"`. An array can also hold the command as its first element and execute with `"${command[@]}"`. Preserving bytes does not authorize an attacker-selected executable or its effects; keep command selection within an explicit policy.
7. No. Traverse an explicit ordered key list if order matters. To pass two endpoint values, supply two quoted arguments in a documented primary-then-backup order, or use a structured file with a declared format. Exporting the array is not a portable serialization protocol.
8. The leading colon requests silent option errors; n's following colon requires a value. OPTIND tracks where parsing will resume; OPTARG holds the option value or, in silent error cases, the offending option letter. Shift removes consumed arguments, leaving operands. Resetting a local OPTIND prevents previous calls from changing the next call's starting point and preserves the caller's parser state.
9. The first parses count two and treats -v as the single message, so it succeeds. Bare -n reports a missing option value; -x reports an unknown option. In message -v, getopts stops at message and leaves two operands, so the function rejects the operand count; it does not parse the trailing -v as a flag.
10. Digit syntax alone admits values larger than Bash's integer range and may admit leading-zero forms with unintended base interpretation. Define a range and parse under an explicit base policy. Here a single character from 1,2,3 is accepted before arithmetic, bounding both value and representation.
11. Sourcing executes current-shell commands with the caller's privileges and can change caller state. A new Bash process isolates its shell variable and directory changes but retains inherited authority over files and other accessible resources. A direct function executes in the current shell and likewise needs an effects contract. Neither process separation nor file extension establishes trustworthy code.
12. Space joining loses empty elements and embedded boundaries; command substitution strips trailing newlines and cannot store NUL bytes. Across a process boundary, pass a true quoted argv list when possible. For a byte-stream result consisting of strings without NUL, choose a NUL-delimited record protocol, parse it deliberately, and independently collect the producer's status. Within one shell a deliberately documented array output interface is another choice, but its name and mutation rules must be explicit.

## Checkpoint

Write a function contract, then predict its argv, stdout, stderr, status, and surviving state for success and at least two malformed calls. Explain the failure of declaration-plus-capture and test repeated option parsing. You are ready for failure design when you can name every data channel and every caller effect without executing the function to guess what it does.

## Primary references

Semantics were checked against the installed GNU Bash 5.2 reference manual's shell-functions, arrays, and builtin sections and local `help local`, `help getopts`, and `help return`. The links above identify GNU's corresponding public references. Bash arrays and dynamic local scope are versioned shell interfaces, not properties of every program named sh.

[Previous lesson](004_pipelines_redirections_and_process_state.md) · [Next lesson](006_robust_scripts_and_failure_design.md) · [Linux course](../../README.md)
