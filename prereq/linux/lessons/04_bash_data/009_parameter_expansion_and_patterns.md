# 009 — Parameter expansion and patterns

## Prerequisites

Complete [002 — Quoting and expansion](../01_bash/002_quoting_expansion_and_data_boundaries.md), [003 — Tests and control flow](../01_bash/003_status_tests_and_control_flow.md), [005 — Functions and arrays](../01_bash/005_functions_arrays_and_interfaces.md), and [006 — Failure design](../01_bash/006_robust_scripts_and_failure_design.md). You should distinguish a scalar string from an argument list and an expansion's value from a command's status.

Every Bash block is independent: run it in a fresh empty directory with a clean Bash 5.2 environment using `bash --noprofile --norc`. Exact stdout follows each block; expected errors are caught, stderr is empty, and the whole block returns zero. Examples change only their own shell state and disposable working-directory files. They need neither privileges nor a network. This lesson extends the earlier quoting rules into deliberate transformations; it does not repeat the introductory argument-count exercises.

## Learning goals

Choose defaults using setness and emptiness separately; recognize expansion that assigns or exits; slice bounded text; remove and replace glob-pattern matches; distinguish filesystem globbing, conditional matching, and regular expressions; preserve literal user text inside those contexts; and assemble optional command arguments without reparsing shell source.

## Mental model

A parameter expansion is a small operation embedded in a shell word. First ask which parameter is being read, which operation is selected, whether it changes shell state, and where its result will be used. `"${name:-guest}"` supplies a string; `"${name:=guest}"` can also assign. Double quotes protect the resulting ordinary argument against word splitting and filename expansion. They do not turn every pattern *inside* an expansion into literal text.

A scalar variable has three relevant states: **unset**, **set to the empty string**, and **set to a nonempty string**. Emptiness is not the same as falsehood: the string `0` is nonempty. An application's meaning for an empty configuration value must be specified before choosing an operator. The following table uses a literal fallback D and an alternate A:

| State of x | `${x-D}` | `${x:-D}` | `${x+A}` | `${x:+A}` |
| --- | --- | --- | --- | --- |
| Unset | D | D | empty | empty |
| Set, empty | empty | D | A | empty |
| Set to v | v | v | A | A |

In these default/alternate forms, the colon adds the emptiness test. Substring syntax uses a colon differently; its following arithmetic expression selects a position. Read the complete operator, not an isolated punctuation mark. [GNU's parameter-expansion reference](https://www.gnu.org/software/bash/manual/html_node/Shell-Parameter-Expansion.html) specifies these distinct forms.

Patterns also have a context. A glob pattern can select directory entries, remove a matching prefix from a string, or test a string in `[[ ]]`. Only the first operation looks at the filesystem. A regular expression is a different pattern language. No transformation here proves that a pathname is authorized, canonical, or safe to open later.

## Speaking the language

| Form | Spoken reading | Operation |
| --- | --- | --- |
| `${value+x}` | “x if value is set” | Detect setness even when the value is empty |
| `${value:-fallback}` | “Value, or fallback if unset or empty” | Select without assigning |
| `${value:=fallback}` | “Assign fallback if unset or empty, then expand value” | Can change the variable |
| `${value:?message}` | “Require a set, nonempty value” | On failure, diagnose and exit a noninteractive shell |
| `${text:2:3}` | “Three characters starting at offset two” | Slice a scalar string using a zero-based offset |
| `${text: -2}` | “From two characters before the end” | The space distinguishes a negative offset from `:-` |
| `${text#pattern}` / `${text##pattern}` | “Remove the shortest / longest matching prefix” | Match only at the beginning |
| `${text%pattern}` / `${text%%pattern}` | “Remove the shortest / longest matching suffix” | Match only at the end |
| `${text//pattern/replacement}` | “Replace every match” | Uses glob patterns, not regular expressions |
| `[[ $text == $pattern ]]` | “Text matches this shell pattern” | The unquoted right-hand expansion is a pattern |
| `[[ $text =~ $regex ]]` | “Text contains a regular-expression match” | Anchors are needed to require a whole-string match |

A **prefix** starts at the beginning of a string; a **suffix** ends at its end. “Shortest” and “longest” describe the portion removed, not the portion left. A glob `*` matches any string, including empty; `?` matches one character; `[abc]` matches one listed character. `[!abc]` negates that set in glob syntax. A regular expression instead uses `.` for any character and `*` to repeat the preceding expression. Its negated bracket form is `[^abc]`. Do not transfer punctuation rules between the two languages.

An **anchor** constrains where a regex can match: `^` means the beginning and `$` the end. Parentheses group an expression and capture its matched substring. **Literal matching** gives punctuation its ordinary character meaning. The examples use ASCII with `LC_ALL=C` where character classes, ordering, or lengths matter. A locale affects characters and ranges; a user-visible glyph can contain several Unicode code points, so a character slice is not a general text-editor cursor operation.

## Translation practice

1. Translate “an explicit empty value disables the label; use a default only when it is absent” into a default operator. Compare a policy that forbids empty labels.
2. Read `${path##*/}` aloud and identify which slash it effectively uses when the string contains several slashes.
3. Explain why `"${text#$prefix}"` and `"${text#"$prefix"}"` can differ despite both having outer double quotes.
4. Replace “an array makes any command safe” with separate claims about argument boundaries, command authority, and the command's own option language.

Answers: use `${label-default}` for the first policy; `${label:-default}` substitutes for empty too, while `${label:?message}` rejects it. The longest prefix matching `*/` ends at the last slash. Inner quotes make a variable-supplied removal pattern literal. An array preserves strings and boundaries; it neither authorizes the executable nor overrides its argument semantics.

## Worked examples

### 1. Observe all three variable states

```bash
show_state() {
    printf '%s minus=<%s> colon-minus=<%s> plus=<%s> colon-plus=<%s>\n' \
        "$1" "${value-D}" "${value:-D}" "${value+A}" "${value:+A}"
}
unset value
show_state unset
value=''
show_state empty
value=0
show_state zero
```
```output
unset minus=<D> colon-minus=<D> plus=<> colon-plus=<>
empty minus=<> colon-minus=<D> plus=<A> colon-plus=<>
zero minus=<0> colon-minus=<0> plus=<A> colon-plus=<A>
```

The function reads the current `value` in each call. Its parameter `$1` is the descriptive row label. `+` supplies the alternate A rather than the parameter's stored value. These forms work for checking an unset scalar without first expanding it as an unguarded `$value` under `set -u`.

### 2. Defaults are selected lazily; assignment is a separate effect

```bash
fallback() {
    printf 'fallback ran\n' >> calls.txt
    printf 'guest'
}
value=present
printf 'first=%s\n' "${value:-$(fallback)}"
unset value
printf 'second=%s\n' "${value:-$(fallback)}"
printf 'set after default=<%s>\n' "${value+x}"
printf 'assigned=%s\n' "${value:=member}"
printf 'stored=%s\n' "$value"
/bin/cat calls.txt
```
```output
first=present
second=guest
set after default=<>
assigned=member
stored=member
fallback ran
```

The fallback word's command substitution runs only when needed. The file records one invocation; it belongs to this example. The `:-` result did not assign `value`. The later `:=` did assign it in the current shell. A fallback is not merely inert text if its source contains command substitution or arithmetic. Do not insert untrusted shell source there. The related `${value=word}` assigns only if unset; assignment through these operators does not apply to positional or special parameters.

### 3. A required-value expansion can terminate a shell

```bash
if /bin/bash --noprofile --norc -c \
    'value=""; : "${value:?nonempty value required}"; printf "unreachable\n"' \
    2> diagnostic.txt; then
    printf 'unexpected success\n'
else
    status=$?
    printf 'child status=%s\n' "$status"
    diagnostic=$(< diagnostic.txt)
    if [[ $diagnostic == *'nonempty value required'* ]]; then
        printf 'required-value diagnostic observed\n'
    fi
fi
value=''
printf 'question without colon permits empty=<%s>\n' "${value?must be set}"
```
```output
child status=127
required-value diagnostic observed
question without colon permits empty=<>
```

`:` is the do-nothing builtin, but Bash must expand its arguments first. The noninteractive child exits during expansion, before either `:` or the following print can complete. This is not just a command returning false to a nearby `if` in the same shell. The parent catches the child's status and checks the meaningful part of its diagnostic, avoiding dependence on executable-name formatting. Status 127 is the observed result for this Bash 5.2 invocation; the interface guarantee needed here is a failing status, not a portable choice of that number. For recoverable validation in a reusable function, an explicit `if` and `return` often expresses the interface more clearly than a fatal expansion.

### 4. Scalar substring offsets are arithmetic, with an explicit origin

```bash
export LC_ALL=C
text=abcdef
printf 'length=%s\n' "${#text}"
printf 'middle=%s\n' "${text:1:3}"
printf 'tail=%s\n' "${text: -2}"
printf 'without endpoints=%s\n' "${text:1:-1}"
printf 'default operator=%s\n' "${text:-2}"
printf 'zero length=<%s>\n' "${text:2:0}"
```
```output
length=6
middle=bcd
tail=ef
without endpoints=bcde
default operator=abcdef
zero length=<>
```

Positions are `a=0, b=1, …, f=5`. Offset one and length three select positions one through three. Negative offset −2 starts at `6−2=4`. A negative length −1 names an exclusive end at `6−1=5`, leaving positions one through four. This negative-length rule is not “take minus one characters.” The end must not precede the start. These are scalar rules: positional-parameter and array slices have additional indexing rules and are outside this example's contract.

Offsets and lengths are arithmetic expressions. Lesson 003's input-validation warning still applies: arbitrary text in an arithmetic variable can be interpreted as an expression. Validate a bounded integer language before using external text as a slice coordinate. `LC_ALL=C` makes the six ASCII characters six bytes; it does not turn a substring operation into a general binary-data container.

### 5. Shortest and longest removal are anchored string operations

```bash
path=archive/run/report.log
printf 'short prefix=%s\n' "${path#*/}"
printf 'long prefix=%s\n' "${path##*/}"
printf 'short suffix=%s\n' "${path%/*}"
printf 'long suffix=%s\n' "${path%%/*}"
printf 'nonmatch=%s\n' "${path%.csv}"
printf 'original=%s\n' "$path"
```
```output
short prefix=run/report.log
long prefix=report.log
short suffix=archive/run
long suffix=archive
nonmatch=archive/run/report.log
original=archive/run/report.log
```

The shortest prefix `*/` is `archive/`; the longest is `archive/run/`. For suffix `/*`, the shortest is `/report.log`, and the longest is `/run/report.log`. No directory was created or inspected. The original value is unchanged because removal returns a value rather than assigning. A nonmatching pattern leaves the string unchanged.

These expressions manipulate spelling. A trailing slash can yield an empty final component; `..` is not resolved; a symbolic link is not followed. A lexical prefix check such as “starts with allowed-directory/” is therefore not an authorization boundary for opening a pathname.

### 6. Quote the pattern operand when its punctuation must be literal

```bash
prefix='a*b'
exact='a*b.tail'
other='axxb.tail'
printf 'literal exact=%s\n' "${exact#"$prefix"}"
printf 'literal other=%s\n' "${other#"$prefix"}"
printf 'pattern other=%s\n' "${other#$prefix}"
```
```output
literal exact=.tail
literal other=axxb.tail
pattern other=.tail
```

Outer double quotes preserve one resulting argument. The inner `"$prefix"` marks its asterisk as a literal character for removal. Without those inner quotes, `a*b` is a pattern that also matches `axxb`. Bash recognizes the nested expansion's syntax; the inner quotes do not simply terminate the surrounding ordinary argument. Fixed prefixes and data supplied as literal prefixes should not accidentally become a pattern language.

### 7. Pattern substitution has its own replacement rules

```bash
export LC_ALL=C
text='a1 a2'
printf 'first=%s\n' "${text/a/X}"
printf 'all=%s\n' "${text//a/X}"
printf 'digits=%s\n' "${text//[0-9]/#}"
printf 'start=%s\n' "${text/#a/X}"
printf 'end=%s\n' "${text/%2/Z}"
shopt -s patsub_replacement
replacement='&!'
printf 'matched text=%s\n' "${text/a/$replacement}"
printf 'literal replacement=%s\n' "${text/a/"$replacement"}"
```
```output
first=X1 a2
all=X1 X2
digits=a# a#
start=X1 a2
end=a1 aZ
matched text=a!1 a2
literal replacement=&!1 a2
```

One slash replaces the first matching portion; two replace all matches. The `#` and `%` variants constrain the match to the start or end. The replacement `#` in the digit example is ordinary text. When several lengths can match at a selected position, substitution uses the longest matching portion; this is shell-pattern matching, not regex capture replacement.

In Bash 5.2, the `patsub_replacement` option makes an unquoted `&` in the replacement insert the matched text. The example enables it explicitly. Quoting the replacement operand itself preserves the literal ampersand; quoting the whole expansion alone does not. A shorter expression is not an excuse to leave pattern or replacement interpretation unspecified. No substitute value here is reparsed as a shell command.

### 8. Filesystem globbing and conditional patterns inspect different things

```bash
export LC_ALL=C
printf '' > visible.log
printf '' > .hidden.log
printf 'glob=<%s>\n' *.log
text='.cache/run.log'
if [[ $text == *.log ]]; then
    printf 'string pattern matched slash and leading dot\n'
fi
pattern='*.log'
if [[ $text == "$pattern" ]]; then
    printf 'literal matched\n'
else
    printf 'literal did not match\n'
fi
```
```output
glob=<visible.log>
string pattern matched slash and leading dot
literal did not match
```

The ordinary unquoted glob enumerates existing names under filename-expansion rules. Leading dots require explicit treatment there, and `*` does not cross pathname separators there. In `[[ ]]`, the pattern examines the already supplied string; there is no directory lookup and those filename-specific restrictions do not apply. Glob matching in this conditional covers the entire string. See [GNU's pattern rules](https://www.gnu.org/software/bash/manual/html_node/Pattern-Matching.html) and [conditional constructs](https://www.gnu.org/software/bash/manual/html_node/Conditional-Constructs.html) for the context distinction.

### 9. Regular expressions have captures, anchors, and an error status

```bash
export LC_ALL=C
text=item-204
regex='^([a-z]+)-([0-9]+)$'
if [[ $text =~ $regex ]]; then
    captures=("${BASH_REMATCH[@]}")
    printf 'whole=%s word=%s digits=%s\n' "${captures[0]}" "${captures[1]}" "${captures[2]}"
fi
if [[ $text =~ "$regex" ]]; then
    printf 'literal matched\n'
else
    printf 'quoted regex is literal\n'
fi
if [[ $text =~ [0-9]+ ]]; then
    printf 'unanchored digits found\n'
fi
invalid='['
if [[ $text =~ $invalid ]]; then
    printf 'unexpected match\n'
else
    status=$?
    printf 'invalid regex status=%s\n' "$status"
fi
```
```output
whole=item-204 word=item digits=204
quoted regex is literal
unanchored digits found
invalid regex status=2
```

Assignment quotes preserve the regex spelling in `regex`; leaving its expansion unquoted on the right of `=~` allows regex interpretation without ordinary word splitting or filename expansion in this context. `[a-z]+` means one or more lowercase ASCII letters here, and `[0-9]+` means one or more digits. The full match occupies `BASH_REMATCH[0]`; parenthesized groups occupy indices one and two. Bash writes this array in global scope. Copy captures immediately if later matches must not overwrite them; do not declare `BASH_REMATCH` local as a workaround.

A regex match returns status zero, a nonmatch one, and invalid regex syntax two. Thus “nonzero” is not always ordinary nonmatching data. A pattern supplied by another party may change the accepted language or consume resources even though it is not shell code. Use a fixed, reviewed pattern when validating a fixed protocol.

### 10. Choose glob options locally and preserve optional argv as elements

```bash
export LC_ALL=C
printf '' > public.cfg
printf '' > .private.cfg
(
    shopt -s dotglob nullglob
    matches=(*.cfg *.absent)
    printf 'local matches=%s\n' "${#matches[@]}"
    printf 'match=<%s>\n' "${matches[@]}"
)
if shopt -q dotglob; then
    printf 'parent dotglob enabled\n'
else
    printf 'parent dotglob disabled\n'
fi
inspect() {
    local argument index=0
    printf 'argc=%s\n' "$#"
    for argument in "$@"; do
        printf '%s:<%s>\n' "$index" "$argument"
        index=$((index + 1))
    done
}
label=''
options=(--format plain)
if [[ -v label ]]; then
    options+=(--label "$label")
fi
paths=('-n' 'two words' '*.cfg')
inspect "${options[@]}" -- "${paths[@]}"
```
```output
local matches=2
match=<.private.cfg>
match=<public.cfg>
parent dotglob disabled
argc=8
0:<--format>
1:<plain>
2:<--label>
3:<>
4:<-->
5:<-n>
6:<two words>
7:<*.cfg>
```

`dotglob` includes leading-dot names in these patterns; `nullglob` removes a nonmatching pattern. Parentheses isolate option changes in a subshell. `shopt -q` asks about an option using status without printing. Other options can change outcomes: `failglob` treats a nonmatch as an expansion error; `nocaseglob` changes filename case matching; `nocasematch` changes conditional matching. Extended glob syntax also has parsing requirements. These examples rely on clean Bash defaults except where they explicitly set an option, not on arbitrary interactive startup configuration.

`[[ -v label ]]` tests whether the scalar is set. Empty is an intentional value, so the option and its empty argument are included. The inspector receives eight elements; it does not implement an option parser. A real target must document whether it accepts `--`, permits an empty label, and treats the following arguments as operands. The [next lesson](010_records_bytes_and_argument_parsing.md) builds such contracts.

Aliases substitute shell source while Bash reads commands; they are not arrays of already parsed arguments. They are normally disabled in a noninteractive Bash unless `expand_aliases` is enabled. The clean examples use no aliases or inherited functions. An array expansion does not retroactively perform alias expansion, and safe argument construction does not authenticate a command chosen through `PATH`. Prefer explicit functions or reviewed executable names for a script interface. [GNU's alias reference](https://www.gnu.org/software/bash/manual/html_node/Aliases.html) explains the read-time behavior.

## Exercises

1. For x unset, empty, and `0`, predict `${x-word}`, `${x:-word}`, `${x+yes}`, and `${x:+yes}`. Give an application where treating empty as meaningful matters.
2. A program must use a default without modifying configuration. Another must persist the default in the current shell. Choose expansions and describe how `${x=word}` differs from `${x:=word}`.
3. Explain why `: "${x:?required}" || recover` is not a reliable recoverable-validation design in a noninteractive shell with x unset. Supply the condition and return strategy for a function that should return 64 instead.
4. Let `text=0123456789`. Derive `${text:2:4}`, `${text: -3}`, `${text:2:-2}`, and `${text:-3}`. Name two reasons not to accept arbitrary input directly as the offset.
5. For `path=one/two/three/four`, compute all four removals using prefix `*/` and suffix `/*`. State whether the file must exist.
6. With `prefix='v[12]'` and `text='v1.log'`, compare `"${text#$prefix}"` and `"${text#"$prefix"}"`. Which form expresses a literal user-supplied prefix?
7. With `text='ab12ab'`, compute `${text/ab/X}`, `${text//ab/X}`, `${text/#ab/X}`, and `${text/%ab/X}`. Explain why `${text/[0-9]+/X}` does not mean “replace a run of digits.”
8. Under enabled `patsub_replacement`, choose a way to replace `ab` with the literal text `&done` rather than the matched text followed by `done`. Explain which quote layer matters.
9. Explain why `.cache/a.log` can match `*.log` in `[[ ]]` while a directory glob of that spelling does not traverse `.cache`. Distinguish default dot handling from the slash boundary.
10. Write a fixed regex for exactly `item-` followed by one to four ASCII digits. Specify its locale, whether its variable expansion is quoted at match time, and how you distinguish nonmatch from invalid syntax.
11. A helper performs another `=~` test after you captured two groups. Explain why using `BASH_REMATCH[1]` afterward may be wrong and give a preservation strategy.
12. Build the argument list for a configured empty `--label`, followed by `--` and the operands `-r`, an empty string, and `a b`. Give the element count. Compare it with an unset label.
13. A sourced helper enables `nullglob` and `dotglob` globally. Describe an observable caller regression and two ways to keep its option policy from leaking.
14. Critique “this path begins with our root string, so it is safe to open” and “this command is in an array, so it is safe to execute.” Name the missing enforcement boundary in each.

## Worked solutions

1. Unset gives `word`, `word`, empty, empty. Empty gives empty, `word`, `yes`, empty. `0` gives `0`, `0`, `yes`, `yes`. An empty label can mean “show no label,” while an unset label requests a default. The string zero is nonempty regardless of any later numeric interpretation.
2. Use `${x:-word}` to select a fallback for unset/empty without assigning; use `${x:=word}` to assign under those conditions. The `=` form without a colon assigns only for unset, preserving an existing empty value. Assignment in a subshell still cannot mutate the parent's variable.
3. Expansion can terminate the shell before the command list reaches `recover`; it is not a false return from `:`. In a function, test `if [[ -z ${x-} ]]; then printf '%s\n' 'required' >&2; return 64; fi`. The guarded expansion treats both unset and empty as empty. The caller can then inspect the function's status explicitly.
4. Results are `2345`, `789`, `234567`, and the unchanged `0123456789`. The first has four characters; the negative length in the third sets exclusive endpoint eight. Offsets are arithmetic expression contexts, so untrusted expressions can have unintended interpretation; they may also exceed intended bounds or overflow fixed-width arithmetic. Validate a finite numeric range rather than relying on the slice to sanitize it.
5. `#*/` gives `two/three/four`; `##*/` gives `four`; `%/*` gives `one/two/three`; `%%/*` gives `one`. The removed prefix/suffix length determines the result. Existence is irrelevant: all four are string operations.
6. Pattern interpretation removes `v1`, leaving `.log`. Literal interpretation looks for the exact prefix `v[12]`, finds none, and leaves `v1.log`. Inner quotation of `"$prefix"` is the literal-prefix interface; outer quotes retain one argument in either case.
7. Results are `X12ab`, `X12X`, `X12ab`, and `ab12X`. In glob syntax, `[0-9]` matches one digit and `+` is an ordinary plus sign, not repetition. A fixed regex has a different language, and Bash's pattern replacement does not become regex replacement merely because regex notation was inserted.
8. Set `replacement='&done'` and use `"${text/ab/"$replacement"}"`. The replacement operand's quotes inhibit special ampersand substitution. The surrounding double quotes alone only protect the resulting ordinary argument against splitting and globbing.
9. Conditional patterns operate on a complete supplied string, where `*` can cover the leading dot and slash. Filename expansion works within pathname components; `*` cannot supply a missing slash in the pattern. Leading-dot components additionally need explicit dot matching or a suitable glob option. Enabling `dotglob` alone does not make `*.log` recursive.
10. Under `LC_ALL=C`, assign `regex='^item-[0-9]{1,4}$'`, then test `[[ $text =~ $regex ]]`. `{1,4}` is an extended-regex repetition bound. Quoting the variable expansion at match time would demand literal punctuation. Save a failed test's status immediately: one means no match and two invalid regex. The fixed pattern should already be tested, but error classification remains part of the interface.
11. Another match can replace the global array. Immediately after the first successful match, copy it using `saved=("${BASH_REMATCH[@]}")`, then use `saved[1]` and `saved[2]`. A failed match is not permission to use old or assumed captures; branch on success before copying.
12. Use an options array, conditionally append `--label` and `"$label"` when `[[ -v label ]]`, and invoke the known target with `"${options[@]}" -- '-r' '' 'a b'`. A set-empty label gives six arguments after the command name: two option elements, one separator, and three operands. An unset label gives four. Joining into one string loses these boundaries and cannot represent this contract reliably.
13. A formerly literal nonmatching glob can disappear, and formerly excluded dotfiles can become arguments. Isolate the helper's work in a subshell when caller mutation is unnecessary, or save and restore exactly the options it owns across all exit paths. Sourcing executes in the caller, so undocumented global changes alter the caller's language environment.
14. String spelling does not resolve `..`, symbolic links, or races between checking and opening; a real filesystem design must enforce allowed access at the actual open operation. An array preserves argv but does not restrict which executable or operation is authorized. The target program still interprets options, formats, and paths under the process's authority.

## Checkpoint

Without running code, derive each expansion's output and identify whether it can assign, start a substitution, consult the filesystem, or terminate a shell. Then test inputs that are unset, empty, whitespace, `*`, brackets, leading hyphens, and multibyte text under a declared locale. Keep scalar operations separate from array slicing, and mark regex and glob contexts before choosing quote placement. Continue only when you can explain why the exact argv is correct and what that claim does not establish about authority or data encoding.

## Primary references

The examples were checked against the installed GNU Bash 5.2 manual and local `help` output, and against GNU's online reference sections on [parameter expansion](https://www.gnu.org/software/bash/manual/html_node/Shell-Parameter-Expansion.html), [patterns](https://www.gnu.org/software/bash/manual/html_node/Pattern-Matching.html), [conditionals](https://www.gnu.org/software/bash/manual/html_node/Conditional-Constructs.html), [filename expansion](https://www.gnu.org/software/bash/manual/html_node/Filename-Expansion.html), and [aliases](https://www.gnu.org/software/bash/manual/html_node/Aliases.html). The online manual can describe newer Bash versions; the executable contract here is Bash 5.2 with the stated settings.
