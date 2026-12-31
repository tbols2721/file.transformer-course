# 013 — Pathnames, traversal, and race windows

## Prerequisites

Complete [004 — Pipelines and descriptors](../01_bash/004_pipelines_redirections_and_process_state.md), [009 — Parameter expansion and patterns](../04_bash_data/009_parameter_expansion_and_patterns.md), [010 — Records and bytes](../04_bash_data/010_records_bytes_and_argument_parsing.md), and [011–012 on child ownership and waiting](../05_processes/012_waiting_and_bounded_concurrency.md). You should preserve array elements with `"${items[@]}"`, distinguish a producer's result from its output, and explain NUL framing, a redirected loop, PIPESTATUS, process substitution, and an explicitly owned wait.

Every Bash block below is independent: execute it with `bash --noprofile --norc` in a fresh empty disposable working directory. Each block creates its own fixtures there, has the exact stdout shown immediately afterward, empty stderr, and status zero on the stated environment. The observed environment is ordinary Linux on `example-gpu-host`, Bash 5.2.21, GNU findutils 4.9.0, and GNU coreutils 9.4. No root, installation, network, existing user files, or host configuration change is involved.

The fixtures assume a local writable filesystem supporting hard links and symbolic links, successful setup and ordinary small-file I/O, and no unrelated writer or interrupting signal. Where failure is the subject, it is introduced explicitly and its status is captured. The temporary directory belongs to the runner; it is not a security sandbox. Run the entire block there, rather than pasting its file-creation lines into a directory containing valuable names.

## Learning goals

Preserve a pathname as bytes through argument construction, traversal, sorting, and display. Handle leading hyphens without confusing shell quoting with an application's option grammar. Distinguish hard links, symbolic links, metadata observations, and open-file references. Capture traversal and downstream failures before accepting an inventory. Demonstrate a time-of-check/time-of-use defect with deterministic ordering. Explain why a read-only report can be useful evidence without being a filesystem snapshot or a safe authorization token for later mutation.

## Mental model

A pathname is an instruction for looking up an object through a directory namespace. It is not the object. Think of a directory as a mapping from names to filesystem objects, rather than a box whose printed labels uniquely identify permanent contents. A file can have several names; a name can later refer to a different file. Lookup interprets each component using the process's current directory or root, directory search permissions, and any applicable symbolic links.

There are four different boundaries to preserve:

1. **Shell boundary:** one pathname must become one argument. Quotes and arrays preserve existing argument boundaries.
2. **Stream boundary:** when paths cross a file or pipe, records need framing. NUL separates pathnames without colliding with a byte inside a component.
3. **Application boundary:** the receiving utility decides which arguments are options or special operands. A quoted `-n` is still the two bytes `-n`.
4. **Time boundary:** a later lookup can reach a different object. No choice of delimiter prevents replacement between observations.

A successful parser proves something about bytes it received. A successful producer provides separate completion evidence. A completed traversal provides observations across an interval. None of these alone freezes the namespace or grants authority to modify every observed object. We build a read-only inventory precisely enough to state those limits.

The authority in these examples is the ordinary user's filesystem access. The shell and GNU programs run with that authority; the kernel enforces filesystem access checks. Filenames cross into command arguments and terminal output, so we keep them out of shell source and display them through a fixed `printf` format. The trusted computing base for the examples includes Bash, the invoked utilities, the kernel, and the owned fixture directory. Arbitrary concurrent writers and maliciously replaced executables are outside that controlled demonstration; later sections explain why adding an untrusted writable directory changes the problem.

## Speaking the language

| Term or notation | Read it aloud | Meaning here |
| --- | --- | --- |
| Pathname | “a lookup path” | A sequence of components separated by slash. |
| Component | “one name between separators” | A directory-entry name, with no embedded slash or NUL. |
| `./name` | “name relative to this directory” | A relative spelling that starts with dot-slash rather than an option-looking hyphen. |
| Inode | “eye-node” | A filesystem object's identity and metadata structure; an inode number belongs to a filesystem, not a universal number space. |
| Hard link | “another directory entry for the same inode” | A second name for an existing object, not a copy of its bytes. |
| Symbolic link | “a link containing a pathname” | A distinct object whose stored path is resolved when an operation follows it. |
| Dereference | “follow the link to its target” | Resolve the link instead of reporting the link object itself. |
| Metadata | “information about the object” | For example type, size, ownership, timestamps, and link count. |
| Traversal | “walk a directory tree” | Discover entries and descend according to an explicit policy. |
| TOCTOU | “time of check, time of use” | A condition was checked, but the relevant state may change before an action uses it. |
| Snapshot | “one consistent captured state” | Stronger than a sequence of successful observations of a changing tree. |
| `-print0` / `read -d ''` | “print NUL / read through NUL” | A compatible pathname-record producer and Bash consumer. |

On the ordinary Linux filesystem used here, component bytes can include spaces, newlines, quotes, glob characters, and bytes that are not valid UTF-8 text. Slash is a separator and NUL ends the string passed to the kernel; neither can occur inside a component. Specific filesystems can impose additional restrictions. Dot and dot-dot have directory-navigation meanings, so not every nonempty byte sequence is an ordinary freely chosen component. [Linux pathname rules](https://man7.org/linux/man-pages/man7/pathname.7.html).

An absolute pathname starts at `/`; a relative one starts from an applicable directory, ordinarily the process's working directory. `./` removes an option-looking prefix, but does not restrict where later `..` components or symlinks can lead. A textual prefix such as `./tree/` is not a containment proof. An inode number combined with its device identifier can distinguish currently observed objects in the usual filesystem model, but numbers can be reused after an object's lifetime. It is not a durable lifetime handle.

## Translation practice

1. Translate “pass the exact name in this variable as one ordinary operand” into two separate checks: one for Bash and one for the receiving utility.
2. Repair “five lines of find output means five files.”
3. Translate “accept an inventory only if every pipeline stage completed successfully” into the status evidence you must save.
4. Repair “the file is regular and not a symlink, therefore opening the same pathname later is safe.”
5. Explain what “read-only inventory” promises about intentional writes, and what it does not promise about concurrent change or access timestamps.

Answers: quote `"$path"`, then use the utility's documented option terminator and operand rules; sometimes a `./` prefix is also needed. Newlines may be part of a name, so count NUL-framed records instead of display lines. Snapshot PIPESTATUS immediately after the pipeline and require every required stage's status to be zero. A test is an observation before an open; replacement or parent-directory changes can intervene. Read-only means this workflow does not intentionally modify the surveyed entries or their contents; reading and traversal can still have filesystem side effects such as access-time updates under the mount's policy, and the report need not be a snapshot.

## Worked examples

### 1. Literal names survive quotation, including bytes that are not text

The builtin `:` performs no operation, but Bash still performs its redirection: `: > "$name"` creates an empty file, or truncates an existing one. Here all six names are new in an empty directory. The array holds separate strings, and the quoted expansion passes each complete string to the redirection. `$'...'` supplies the already-taught Bash escape notation; octal `\377` is byte 255. `LC_ALL=C` makes the byte counts and `%q` diagnostics predictable.

```bash
export LC_ALL=C
names=('two words' $'line\nbreak' '-n' '*.txt' 'back\slash' $'byte-\377')
for name in "${names[@]}"; do
    : > "$name"
    printf 'name=%q bytes=%s\n' "$name" "${#name}"
done
printf 'created=%s\n' "${#names[@]}"
```
```output
name=two\ words bytes=9
name=$'line\nbreak' bytes=10
name=-n bytes=2
name=\*.txt bytes=5
name=back\\slash bytes=10
name=$'byte-\377' bytes=6
created=6
```

The asterisk is a literal byte in the created filename. It is not a request to select every `.txt` file because the expansion remains quoted. The backslash is also data. `%q` escapes values for human inspection without placing a raw newline or high byte into the terminal display; it does not change the stored names. These strings should never be turned into executable shell source with `eval`. Choosing simple names for your own work is convenient; accepting existing filenames requires understanding the wider input space.

### 2. A leading hyphen belongs to the application's grammar

GNU `cat` copies named files to stdout. With no file operands it reads stdin; `-n` is an option to number output lines. Its `--` ends option parsing, but the operand `-` still denotes stdin. `/dev/null` supplies immediate EOF when read. We deliberately create files named `-n` and `-`; `./` makes their spellings unambiguous file operands.

```bash
printf 'data\n' > ./-n
name=-n
captured=$(/usr/bin/cat "$name" < /dev/null)
printf 'quoted but option: bytes=%s\n' "${#captured}"
printf 'option terminator: '
/usr/bin/cat -- "$name"
printf 'relative prefix: '
/usr/bin/cat "./$name"
printf 'dash file\n' > ./-
printf 'special dash operand: '
printf 'stream\n' | /usr/bin/cat -- -
printf 'literal dash pathname: '
/usr/bin/cat ./-
```
```output
quoted but option: bytes=0
option terminator: data
relative prefix: data
special dash operand: stream
literal dash pathname: dash file
```

The first command receives exactly one argument, `-n`, so Bash quoting did its job. `cat` still interprets that argument as an option and reads the empty stdin stream. No error is required: the wrong operation can succeed. Command substitution captures only the resulting text here; it is not used for a pathname list.

`cat -- "$name"` handles the option-looking `-n`. `cat "./$name"` also works for that relative component. But `cat -- -` still reads stdin, so the filename consisting of one hyphen needs `./-` or another non-special spelling. Generalize the reasoning, not an unconditional slogan that `--` makes every operand literal. Commands differ in their grammars; the [GNU coreutils manual](https://www.gnu.org/software/coreutils/manual/coreutils.html) documents these `cat` conventions.

### 3. Find is a traversal producer, not a line-counting format

`mkdir` creates directories; `-p` also creates missing parents and accepts existing directories. GNU `find` takes starting paths and then an expression. Here `-P`, before the starting path, requests the default policy of not following encountered symlinks. `-type f` selects regular files; the following action is applied only when that test succeeds. `-print` appends newline to each selected pathname, whereas `-print0` appends NUL. The traversal includes dot-prefixed entries and descends into subdirectories; it is not shell `*` expansion.

GNU `sort -z` sorts NUL-delimited items and keeps that delimiter. With `LC_ALL=C`, these names have deterministic byte ordering. We explicitly sort because traversal order is not our report-order contract. GNU `wc -l` counts newline bytes, not pathname records. The commands use separate intermediate files outside `./tree`, and each producer is checked before its output is read.

```bash
export LC_ALL=C
/usr/bin/mkdir -p -- ./tree/nested
for path in './tree/two words' $'./tree/line\nbreak' ./tree/-odd ./tree/.hidden ./tree/nested/plain; do
    : > "$path"
done
/usr/bin/find -P ./tree -type f -print > lines.txt || exit 1
/usr/bin/find -P ./tree -type f -print0 > paths.bin || exit 1
/usr/bin/sort -z -- paths.bin > ordered.bin || exit 1
printf 'newline count=%s\n' "$(/usr/bin/wc -l < lines.txt)"
count=0
while IFS= read -r -d '' path; do
    count=$((count + 1))
    printf 'path=%q\n' "$path"
done < ordered.bin
printf 'pathname count=%s\n' "$count"
```
```output
newline count=6
path=./tree/-odd
path=./tree/.hidden
path=$'./tree/line\nbreak'
path=./tree/nested/plain
path=./tree/two\ words
pathname count=5
```

There are five selected entries but six newline bytes in the line-oriented output: the name `line`-newline-`break` contributes an extra one. The NUL reader gets five complete names, preserving the embedded newline. An unquoted `for path in $(find ...)` would add word splitting and possibly glob expansion to the framing defect. Quoting the entire command substitution would instead make one combined string; it would not reconstruct the lost per-path boundaries.

`-print0` preserves exact names, even bytes unsuitable for direct terminal display. Keep that stream for machine consumption and use `%q` for these human diagnostics. The [GNU find filename-output rules](https://www.gnu.org/software/findutils/manual/html_node/find_html/Unusual-Characters-in-File-Names.html) and [GNU sort delimiter contract](https://www.gnu.org/software/coreutils/manual/html_node/sort-invocation.html) support these distinct jobs. `sort -z` is not a strict framing validator: do not infer that its successful output proves arbitrary input ended with a complete delimiter.

For an arbitrary starting name, GNU find has its own expression grammar. Its `--` does not generally disambiguate all option-looking starting paths. Prefix a nonempty relative starting pathname with `./`, or use an appropriate absolute pathname, and preserve it as one argument. That solves argument classification; it does not authenticate the target or establish containment. This behavior is also documented in the installed findutils 4.9.0 `find(1)` manual.

### 4. Complete records can be a failed producer's partial result

A missing starting path is a deterministic failure independent of user-ID-specific directory permissions. The first starting path exists; the second does not. Both stdout and diagnostics are retained in separate owned files. The `if` branches capture find's actual result before another command replaces `$?`.

```bash
: > ./present
if /usr/bin/find -P ./present ./absent -type f -print0 > partial.bin 2> diagnostic.txt; then
    producer_status=0
else
    producer_status=$?
fi
count=0
while IFS= read -r -d '' path; do
    count=$((count + 1))
done < partial.bin
printf 'producer=%s complete records=%s\n' "$producer_status" "$count"
if [[ -s diagnostic.txt ]]; then
    printf 'diagnostic captured\n'
fi
if (( producer_status != 0 )); then
    printf 'accepted inventory=no\n'
fi
```
```output
producer=1 complete records=1
diagnostic captured
accepted inventory=no
```

The valid NUL terminator proves that one complete record was produced. It says nothing about whether all requested roots were examined. The traversal returned one and left a diagnostic; accepting the successful prefix would silently change “inventory both roots” into “inventory whichever part was produced before failure.” Keep failed output as diagnostic evidence if useful, but label it partial and do not publish it as the accepted complete inventory.

We check whether the diagnostic file is nonempty rather than printing an arbitrary pathname-bearing error directly into a terminal. Empty stderr would not prove success either; the producer status remains the primary completion signal. This example does not claim that status one identifies every possible find failure cause on every platform.

### 5. Process substitution needs an explicit producer wait

Lesson 004 introduced `<(command)` and a separately allocated input descriptor. Reuse that ownership pattern for NUL records: open the descriptor, immediately save the substitution's `$!`, consume its data, close the descriptor, and wait for that exact producer. No unrelated asynchronous launch overwrites the saved identity. These finite fixtures have no caught signal interrupting the wait; lesson 012 explains why a general wait classifier needs more context.

```bash
set -o pipefail
: > ./present
exec {source_fd}< <(/usr/bin/find -P ./present ./absent -type f -print0 2> diagnostic.txt)
producer=$!
count=0
while IFS= read -r -d '' path; do
    count=$((count + 1))
done <&"$source_fd"
loop_status=$?
exec {source_fd}<&-
if wait "$producer"; then
    producer_status=0
else
    producer_status=$?
fi
printf 'loop=%s records=%s producer=%s\n' "$loop_status" "$count" "$producer_status"
if (( producer_status != 0 )); then
    printf 'accepted inventory=no\n'
fi
```
```output
loop=0 records=1 producer=1
accepted inventory=no
```

The loop succeeds because its last body assignment succeeds. Its final failed read stops iteration; that does not turn the loop's status into the find status. `pipefail` is enabled, but a process substitution is not a `|` pipeline stage, so it contributes no producer result to that policy. The explicit wait recovers find's failure.

Counting while consuming is harmless local staging here. Deleting, changing permissions, or publishing accepted records inside that loop would act before the producer was known to have succeeded. Waiting afterward cannot undo those effects. A consumer that stops early also needs a cancellation/draining policy: closing its reader can affect the producer, and a producer that never finishes makes an unbounded wait remain unbounded. This example assumes complete draining of its small finite stream.

### 6. Preserve the status of every stage before publishing

Now combine traversal and sorting into a foreground pipeline. `observed=("$?" "${PIPESTATUS[@]}")` captures the aggregate and both component statuses in one assignment before another command replaces them. Its indices are aggregate at zero, find at one, and sort at two. The roots array always preserves the starting-path boundaries. The second run adds one missing root deliberately.

```bash
export LC_ALL=C
set -o pipefail
/usr/bin/mkdir -- ./tree
: > ./tree/b
: > ./tree/a
for mode in complete incomplete; do
    roots=(./tree)
    if [[ $mode == incomplete ]]; then
        roots+=(./absent)
    fi
    /usr/bin/find -P "${roots[@]}" -type f -print0 2> diagnostic.txt |
        /usr/bin/sort -z > staged.bin
    observed=("$?" "${PIPESTATUS[@]}")
    printf '%s aggregate=%s find=%s sort=%s\n' "$mode" "${observed[@]}"
    if (( observed[1] == 0 && observed[2] == 0 )); then
        while IFS= read -r -d '' path; do
            printf 'accepted=%s\n' "$path"
        done < staged.bin
    else
        printf 'accepted inventory=no\n'
    fi
done
```
```output
complete aggregate=0 find=0 sort=0
accepted=./tree/a
accepted=./tree/b
incomplete aggregate=1 find=1 sort=0
accepted inventory=no
```

In the incomplete case, sort successfully orders the bytes it received, while find reports failure. Sorting cannot infer the requested root set or repair missing input. Requiring both stage statuses catches the distinction even without relying on the aggregate; pipefail is useful but not a substitute for retaining detailed evidence.

The two stages can run concurrently, and sort may create partial output before a failure becomes known. Only the controller decides whether `staged.bin` is accepted. The diagnostic and staging files are outside the surveyed tree, preventing the inventory from discovering its own growing output. We do not claim atomic publication to a downstream reader: writing a final report can itself fail and requires a separate delivery policy.

### 7. A hard link shares an object; a symlink stores a path

GNU `ln SOURCE NEWNAME` creates a hard link by default. For the ordinary regular files here it creates another name for the same object, within the same filesystem. `ln -s TARGET LINKNAME` instead creates a symbolic link containing the target pathname text; the target need not exist. Relative target text is resolved from the symlink's containing directory, not from whichever working directory a later caller happens to use.

GNU `stat -c FORMAT -- PATH` prints selected metadata followed by newline. `%h` is the hard-link count. Bash `[[ first -ef second ]]` compares the observed device and inode numbers; `-L` tests for a symlink, while `-e` ordinarily follows a link to test its target. GNU `rm -- PATH` removes the named directory entry in this fixture. We remove only the regular file created in this block, never a preexisting user's file. [Linux link semantics](https://man7.org/linux/man-pages/man7/symlink.7.html) and [Bash file tests](https://www.gnu.org/software/bash/manual/html_node/Bash-Conditional-Expressions.html).

```bash
printf 'old\n' > ./original
/usr/bin/ln -- ./original ./alias
/usr/bin/ln -s -- original ./soft
if [[ ./original -ef ./alias ]]; then
    printf 'hard links share identity\n'
fi
printf 'hard-link count=%s\n' "$(/usr/bin/stat -c '%h' -- ./original)"
printf 'changed\n' > ./alias
printf 'through original: '
/usr/bin/cat -- ./original
/usr/bin/rm -- ./original
printf 'remaining count=%s\n' "$(/usr/bin/stat -c '%h' -- ./alias)"
printf 'through alias: '
/usr/bin/cat -- ./alias
if [[ -L ./soft && ! -e ./soft ]]; then
    printf 'symlink exists; target missing\n'
fi
```
```output
hard links share identity
hard-link count=2
through original: changed
remaining count=1
through alias: changed
symlink exists; target missing
```

Writing through `alias` changes the bytes visible through `original` because both reach one object. Removing `original` reduces its ordinary regular-file hard-link count from two to one; `alias` still reaches the data. `soft`, however, stores the text `original`. Once that name is removed, the symlink remains but its target lookup fails. Such a link is called **dangling**. It does not automatically retarget to the surviving hard-link name.

The name “original” grants no special status after a hard link exists. Both names are peers. Hard-link count is not a count of open descriptors or the number of processes using a file. An open reference can keep an unlinked file available after its final directory entry is removed. Hard links also complicate pathname-based policy: a spelling beneath one directory does not prove the object's data has no other name elsewhere on the same filesystem.

### 8. A symlink policy changes traversal scope

This fixture has two owned sibling directories. The symlink inside `tree` points to `../outside`; every write still belongs to the disposable working directory. `find -L` follows links and can consequently visit a target beyond the lexical `./tree/` subtree. In contrast, `-P` does not descend through that encountered link. GNU stat follows the final symlink only when `-L` is requested; `%F` reports its file type as text under the C locale.

```bash
export LC_ALL=C
/usr/bin/mkdir -- ./tree ./outside
: > ./tree/local
: > ./outside/remote
/usr/bin/ln -s -- ../outside ./tree/link
for policy in -P -L; do
    /usr/bin/find "$policy" ./tree -type f -print0 > paths.bin || exit 1
    /usr/bin/sort -z -- paths.bin > ordered.bin || exit 1
    printf 'policy=%s\n' "$policy"
    while IFS= read -r -d '' path; do
        printf 'path=%s\n' "$path"
    done < ordered.bin
done
printf 'link object=%s\n' "$(/usr/bin/stat -c '%F' -- ./tree/link)"
printf 'followed object=%s\n' "$(/usr/bin/stat -L -c '%F' -- ./tree/link)"
```
```output
policy=-P
path=./tree/local
policy=-L
path=./tree/link/remote
path=./tree/local
link object=symbolic link
followed object=directory
```

The spelling `./tree/link/remote` begins with `./tree/`, but its contents are reached in `outside`. This is a concrete failure of a string-prefix containment argument. Default `-P` is often a suitable inventory policy, yet it is not a general confinement primitive: ancestor lookup, explicit starting paths, mounts, and concurrent namespace changes still need separate consideration. In particular, a trailing slash or an intermediate symlink in a supplied starting path can require resolution before a traversal policy sees an entry.

Choose and record the policy; do not silently switch to `-L` because a count looked too small. Following links can introduce repeated views of objects and cycles; finding an object twice is not necessarily finding two independent copies. The example has no cycle. The difference between reporting a link and its target is specified by [GNU stat](https://www.gnu.org/s/coreutils/manual/html_node/stat-invocation.html); our find policy was checked against the installed GNU manual and this execution.

### 9. Equal metadata values do not establish identity

The next fixture creates both regular files before the observation. Each contains five bytes. GNU stat `%d` reports the device identifier and `%i` the inode number; combining them is more informative than an inode number alone. `%s` reports the size. GNU `mv SOURCE DEST` renames the source to the destination in this same-directory fixture, replacing the existing regular destination. We display equality comparisons rather than nondeterministic inode numbers.

```bash
printf 'SAFE\n' > ./chosen
printf 'RISK\n' > ./replacement
before_id=$(/usr/bin/stat -c '%d:%i' -- ./chosen) || exit 1
before_size=$(/usr/bin/stat -c '%s' -- ./chosen) || exit 1
/usr/bin/mv -- ./replacement ./chosen || exit 1
after_id=$(/usr/bin/stat -c '%d:%i' -- ./chosen) || exit 1
after_size=$(/usr/bin/stat -c '%s' -- ./chosen) || exit 1
if [[ $before_size == "$after_size" ]]; then
    printf 'size unchanged=%s\n' "$after_size"
fi
if [[ $before_id != "$after_id" ]]; then
    printf 'device/inode pair changed\n'
fi
printf 'current contents: '
/usr/bin/cat -- ./chosen
```
```output
size unchanged=5
device/inode pair changed
current contents: RISK
```

The unchanged size is compatible with both different bytes and a different object. Here the two files existed simultaneously before the replacement, so the comparison demonstrates two distinct identities without depending on an inode-reuse race. A copy with identical contents would also normally be a different object. Conversely, one object can change its bytes while retaining its device/inode pair.

Do not elevate this pair into a permanent identifier: after deletion, reuse is possible, and the two stat calls themselves are separate observations. Timestamps are additional evidence rather than an object-lifetime lock. Even fields returned by one Linux stat call can reflect different moments under concurrent changes. [Linux stat's observation contract](https://man7.org/linux/man-pages/man2/stat.2.html). Whether a report needs identity, contents, a consistent version, or merely a current size is a requirement to state, not a choice a convenient command can make for you.

### 10. Demonstrate the check/use gap with an exact schedule

Bash `-f` tests whether the resolved object is a regular file; `! -L` rejects a final symlink at that observation. `&&` requires both tests to succeed. We then insert a controlled replacement between that check and the read. This deliberately defective sequence modifies only its own files and reads only its own target. A second process is unnecessary to prove the logic defect: the same ordered state changes expose the vulnerable interval deterministically.

```bash
printf 'SAFE\n' > ./chosen
printf 'RISK\n' > ./elsewhere
if [[ -f ./chosen && ! -L ./chosen ]]; then
    printf 'check accepted a regular non-symlink\n'
    /usr/bin/rm -- ./chosen
    /usr/bin/ln -s -- elsewhere ./chosen
    printf 'later read: '
    /usr/bin/cat -- ./chosen
fi
```
```output
check accepted a regular non-symlink
later read: RISK
```

At check time, `chosen` was a regular file containing SAFE. At use time, it was a link to a different file containing RISK. The string, quoting, and successful earlier test were unchanged. All expected commands can return zero while the intended condition no longer holds.

The race window is the interval between condition observation and the lookup used for the action. Rechecking immediately before use makes another check/use pair; it does not merge those actions. Saving a NUL-delimited list or canonicalized pathname does not reserve its objects either. GNU find's [discussion of list-production races](https://www.gnu.org/software/findutils/manual/html_node/find_html/Race-Conditions-with-_002dprint-and-_002dprint0.html) explicitly separates safe filename representation from later namespace changes. A normal busy application can cause changes too; malicious intent is not necessary for an inconsistent inventory.

### 11. An open descriptor survives a name change, but does not freeze bytes

`exec {held}< ./chosen` opens the current target once and retains a descriptor. A later `<&"$held"` duplicates that existing input reference for read; it does not repeat the pathname lookup. Closing with `exec {held}<&-` releases our retained descriptor. In the first half, replacement changes the name while the old opened object remains readable. In the second half, a writer changes the still-open object's contents in place before the first read from it.

```bash
printf 'old\n' > ./chosen
printf 'new\n' > ./replacement
exec {held}< ./chosen
/usr/bin/mv -- ./replacement ./chosen || exit 1
IFS= read -r by_name < ./chosen
IFS= read -r by_descriptor <&"$held"
exec {held}<&-
printf 'pathname=%s held descriptor=%s\n' "$by_name" "$by_descriptor"
printf 'first\n' > ./mutable
exec {live}< ./mutable
printf 'second\n' > ./mutable
IFS= read -r changed <&"$live"
exec {live}<&-
printf 'same open file after write=%s\n' "$changed"
```
```output
pathname=new held descriptor=old
same open file after write=second
```

An open descriptor provides a stronger connection to the opened object than saving its pathname. It is not an immutable content snapshot. The second redirection truncates and rewrites `mutable` while the read descriptor's offset is still zero, so that descriptor reads the new bytes. Its read-only access mode limits operations through that descriptor; it does not prevent another authorized descriptor from writing. [Linux open-file descriptions](https://man7.org/linux/man-pages/man2/open.2.html).

Opening first also does not prove the selected object was authorized: the original lookup might already have followed an unwanted link or encountered a special file. A robust systems interface may use a trusted directory descriptor, constrained relative lookup, and metadata checks on the opened descriptor, followed by the operation through that same descriptor. On Linux, `openat2` offers kernel-enforced resolution restrictions such as staying beneath a directory and rejecting symlinks. Those are distinct policies, not magic properties of every relative open. Ordinary `O_NOFOLLOW` affects the final component rather than all ancestor components. These names preview the [Linux openat2 interface](https://man7.org/linux/man-pages/man2/openat2.2.html); implementing a correct wrapper, content-consistency policy, and error handling belongs to a later C lesson. Bash pathname tests do not provide that entire interface.

### 12. Assemble a staged read-only inventory with an explicit limit

This final function surveys only its two-file owned fixture. The source tree is unchanged during the inventory. It intentionally writes only staging and diagnostic files outside that tree. Require both traversal and sorting to succeed; collect metadata into arrays; reject a nonempty unterminated tail; publish the human report only after collection succeeds. The status 74 is this function's chosen producer/metadata failure convention, and 65 its malformed-data convention, not universal Bash meanings.

The case pattern `*[!0-9]*` rejects any non-digit in stat's size result; the separate empty alternative rejects an empty result. No size is used as an unchecked arithmetic expression. The arrays retain path and size at matching indices. Every path is quoted when passed to stat and escaped only when displayed.

```bash
export LC_ALL=C
/usr/bin/mkdir -- ./tree
printf 'abc\n' > './tree/two words'
printf 'x\n' > $'./tree/line\nbreak'
inventory() {
    local path='' size i
    local -a stages=() paths=() sizes=()
    /usr/bin/find -P ./tree -type f -print0 2> find.err |
        /usr/bin/sort -z > staged.bin 2> sort.err
    stages=("${PIPESTATUS[@]}")
    if (( stages[0] != 0 || stages[1] != 0 )); then
        return 74
    fi
    while IFS= read -r -d '' path; do
        if size=$(/usr/bin/stat -c '%s' -- "$path" 2> stat.err); then
            case $size in
                ''|*[!0-9]*) return 65 ;;
            esac
            paths+=("$path")
            sizes+=("$size")
        else
            return 74
        fi
    done < staged.bin
    if [[ -n $path ]]; then
        return 65
    fi
    printf 'observed entries=%s\n' "${#paths[@]}"
    for ((i=0; i<${#paths[@]}; i++)); do
        printf 'path=%q size=%s\n' "${paths[i]}" "${sizes[i]}"
    done
}
if inventory; then
    printf 'inventory status=0\n'
else
    status=$?
    printf 'inventory failed=%s\n' "$status"
fi
```
```output
observed entries=2
path=$'./tree/line\nbreak' size=2
path=./tree/two\ words size=4
inventory status=0
```

Under these fixed preconditions, the report includes two pathname observations with their observed sizes. Command substitution is acceptable for the trusted stat format's short decimal result; it would be unsuitable for arbitrary pathname bytes or NUL records. The final failed read leaves an empty variable at clean EOF; a nonempty leftover would indicate an unterminated tail. As in lesson 010, Bash read's failure alone is not a general proof of clean EOF rather than every possible descriptor/I/O failure. This small regular-file fixture assumes successful staging-file reads.

The function does not open source contents, change permissions, or remove surveyed entries. It still does not establish one consistent filesystem snapshot. Between find and stat, a path can disappear or change type; a symlink replacement could make default stat report link metadata instead of the previously discovered regular file. Even a successful complete run should be described as “the observed entries and metadata under this traversal policy,” not a guarantee about what later actions will touch.

The arrays and sort require finite resources. A real interface needs bounds on record count, record length, total bytes, staging space, traversal time, and acceptable I/O failures. An empty successful selection would mean zero matching observations, not a producer error. Multiple roots also need a stated duplicate policy. Publishing the final text can fail after a prefix, so strict consumers need a separate complete-report delivery rule. This teaching function is an inspectable composition of the earlier mechanisms, not a hardened all-input inventory service.

## A read-only workflow you can explain

Before an actual inventory, specify the owned or explicitly authorized starting roots, which entry types matter, whether links are followed, and where reports are stored. Use a separate trusted output directory outside the surveyed roots. Decide how to handle missing entries, permission failures, partial traversals, duplicates, and changing metadata. Retain the exact invocation, runtime versions, stage statuses, diagnostics, and the report's byte framing. Only then interpret the observations.

For a cooperative quiescent tree, the staged Bash pattern is understandable and useful. For a changing tree, report the time interval and limitations; neither sorting nor zero exit status creates a snapshot. For a tree writable by an adversary, decide which authority boundary must be enforced by the kernel and an appropriate descriptor-based program. Avoid turning a read-only list into a privileged mutation queue by adding a command in the consumer body.

Three common proposed shortcuts fail for different reasons. Parsing `ls` display output confuses display with a pathname protocol. Reading `find -print0` through command substitution loses the NUL boundaries Bash cannot store. Checking ownership or regular-file status and then opening by name repeats an independently changeable lookup. Correct the failed boundary rather than adding more quotation to every symptom.

A read-only workflow also needs an honest side-effect definition. Reading directory entries or file data can affect access-time metadata depending on filesystem and mount policy; network filesystems can perform remote requests. This lesson makes no bit-for-bit noninterference claim. It demonstrates no intentional writes to the surveyed objects, modest owned local fixtures, and specific observed completion evidence.

## Exercises

Predict results and name the assumptions before running an example. None of these tasks authorizes inspecting or mutating unrelated host files.

1. A component contains a space, newline, backslash, asterisk, and byte 255. Which bytes make it impossible on the ordinary Linux filesystem used here? Explain why UTF-8 validity and shell quoting are separate issues. Can slash or NUL be added inside that component?
2. Derive the byte count and `%q` display for the `line`-newline-`break` fixture. Why is the escaped display not the original byte sequence? What would a raw `%s` display do to the visual record boundary?
3. Explain why quoted `cat "$name"` succeeds without reading the file when name is `-n`. Repair that case and then handle a file named exactly `-`. Why is one universal `--` rule insufficient?
4. Trace example 3's five pathname records into six newline bytes. Explain the separate failures introduced by unquoted command substitution, a line reader, and plain sort without `-z`.
5. A relative root is named `-report`. Give an unambiguous find starting-path spelling and the position of `-P`. Does prefixing `./` prevent the root from being a symlink, or prevent later `..` from leaving the directory?
6. A producer emits three well-framed paths and exits seven. A consumer processes all three and exits zero. Give the acceptance decision for ordinary pipeline status, pipefail, explicit PIPESTATUS, and process substitution without a wait. Which design retains the detailed evidence?
7. In example 5, explain why loop status is zero, why pipefail does not recover the producer result, when `$!` must be saved, and why closing the descriptor is separate from waiting.
8. Explain why executing writes inside the loop and rejecting after a failed wait is not transactional behavior. Propose a staging order for a read-only report and state a remaining publication failure.
9. Start with one regular-file name, create a hard link, then a symlink to the first name. Predict hard-link count, the effect of writing through the hard link, and both surviving names' behavior after removing the first entry. Does the symlink add one to the target's hard-link count?
10. A symlink at `tree/link` contains `../outside`. Relative to what directory is that target resolved? Compare `find -P ./tree -type f` with `find -L ./tree -type f`. Why can a textual `./tree/` report prefix still lead outside?
11. Construct two different five-byte files and replace one with the other. Which of pathname, size, bytes, and device/inode pair can stay equal or change in that particular schedule? Why is the same pair observed next week not proof of a continuous lifetime?
12. Give two distinct reasons why matching device/inode pairs do not imply unchanged bytes. Contrast an identity observation with a content snapshot and with authority to modify the file.
13. Describe the exact three phases of example 10. Why does a deterministic single-process replacement demonstrate a defect relevant to concurrency? Would a second test immediately before cat prove the problem solved?
14. Trace which object each read reaches in example 11. Why can the old object remain readable after replacement, and why does the later in-place write reach an already-open reader? What does a read-only descriptor actually restrict?
15. Design the failure policy for an inventory whose find succeeds but stat fails on its fourth observed pathname. What evidence should remain, what should not be called a complete accepted report, and why could earlier observations still be useful?
16. List the final function's requirements before publishing, then name four guarantees it does not establish. Include at least one byte/I/O limitation, one resource limitation, one namespace limitation, and one delivery limitation.
17. A reviewer proposes “use `-P`, compare the path prefix, test `! -L`, and then run a privileged update.” Identify the missing trust and enforcement boundaries. State a stronger systems-level design direction without claiming that Bash implements it.
18. Design a disposable regression fixture set for a read-only inventory. Include hostile names, a missing root, a dangling link, two hard links, deterministic replacement, and an output location check. For each, name the observation that would reject a broken implementation. Which broad correctness claim would still be unsupported?

## Worked solutions

1. None of the listed bytes is intrinsically disallowed in the ordinary component fixture; byte 255 need not decode as valid UTF-8, but the kernel pathname interface is not a UTF-8 validator. Quoting controls how the shell constructs arguments, not whether bytes form readable text. Slash would separate components, and NUL cannot be embedded in the pathname string passed to the kernel. Other filesystems may impose further restrictions, and dot/dot-dot are special names rather than arbitrary ordinary entries.
2. Four bytes for `line`, one newline, and five for `break` total ten. Under the C locale, the display is `$'line\nbreak'`: the visible backslash and letter n describe the one newline byte, along with Bash quoting notation. The displayed representation has different bytes from the filename. Raw `%s` would move the following portion to a new display line, making a one-path-per-line report ambiguous. `%q` is diagnostic notation, not permission to evaluate untrusted text as a command.
3. The shell passes one exact argument `-n`; cat treats it as its line-numbering option and reads stdin because no file operand remains. EOF from `/dev/null` yields no output and zero status. Both `cat -- "$name"` and `cat "./$name"` reach the intended `-n` file under the example's relative-component assumption. For the single-hyphen filename, use `cat ./-`: `cat -- -` retains cat's special stdin operand meaning. A utility can have semantics beyond option recognition.
4. Each of five paths receives one newline from `-print`; the embedded newline contributes the sixth. A line reader splits that one name into separate records. Unquoted substitution additionally splits spaces and can expand glob characters against the shell's current directory; substitution also cannot preserve NUL framing. Plain sort treats newline as its item separator, so it can rearrange pieces of one pathname. A compatible NUL protocol must be preserved at every stream-processing stage, followed by quoting at the argv boundary.
5. Use `find -P ./-report -type f -print0`, with the policy before the starting path and the expression afterward. If the root comes from a variable known to be a nonempty relative pathname, pass `"./$root"` as one argument. Prefixing changes the spelling's parser classification; it neither checks the entry's type nor prevents `..` or symlink resolution. Arbitrary absolute and relative inputs need an explicit normalization policy, not blind prefixing of both categories.
6. An ordinary pipeline ending in the successful consumer has aggregate zero and can wrongly accept. Pipefail yields seven for this two-stage case and rejects. Capturing PIPESTATUS immediately retains seven and zero separately, supporting correct rejection and diagnosis. A process substitution's failure does not become the main consumer's status; without an explicit owned wait, the same false acceptance remains possible. Record the producer and consumer outcomes separately rather than guessing from output presence.
7. At least one loop body runs and its increment assignment returns zero; the failed condition read terminates the loop without making its status the producer's one. Process substitution runs asynchronously outside the pipefail stage list. Save `$!` immediately after opening this one substitution, before another asynchronous launch changes it. Closing releases our read descriptor; waiting retrieves the child's completion status. Neither action substitutes for the other, and interrupted waits would require the broader lesson-012 policy.
8. The writes already happened before failure was learned; a later nonzero result cannot undo their effects. For a report, produce and retain a staged pathname stream, confirm producer/stage success, gather and validate the selected metadata, then publish the accepted result. Failed staging can remain labeled diagnostic evidence. A final output write can still fail after sending a prefix, so report delivery needs its own complete-result convention if a consumer must distinguish all-or-nothing publication.
9. Creating the ordinary hard link raises the target's count from one to two. The symbolic link is a separate object containing text and does not add to that target count. Writing through either hard-link name changes the same data. Removing the first name leaves count one and the other hard link readable. The symlink still exists, but its text names the removed entry, so it dangles; it does not discover and follow the surviving alias automatically. Names are mappings, not ranked originals and backups.
10. Resolve `../outside` from the directory containing the link, `tree`, yielding the sibling outside directory. `-P` does not descend into the encountered symlink, while `-L` can reach its target and report `./tree/link/remote`. That spelling remains under the textual prefix even though lookup used a different directory object. The printed prefix does not encode the history of resolution. A traversal-policy choice and a confinement guarantee are different requirements.
11. In the scheduled fixture, the pathname `chosen` remains the same string and size remains five. The bytes change from SAFE-newline to RISK-newline. The device/inode pair changes because the replacement was a distinct simultaneously existing file. This demonstrates that equal size and name do not establish identity. After an object's lifetime ends, its identifier can be reused, so a later match does not prove the same object persisted continuously. Time and lifetime assumptions matter.
12. First, an authorized writer can modify one live object without changing its identity, so even a genuinely continuous pair does not imply unchanged contents. Second, observations at separated times can encounter identifier reuse after an old object's removal. An identity observation concerns what was looked up then; a snapshot requires a coherent captured content/version policy; authority comes from an explicit authorization and enforcement model. None follows automatically from the other two.
13. Check: observe a regular non-symlink at chosen. Change: remove that entry and create a symlink to elsewhere. Use: cat looks up chosen again and follows the new link. The ordered demonstration shows there exists a schedule in which the earlier condition and later action disagree; a concurrently running process could provide the middle phase. A second separate check still leaves an interval before open. Repair requires the relevant condition and action to be tied to an appropriately opened object or enforced lookup policy, not merely a shorter interval.
14. The first descriptor is opened on the old chosen object. Moving replacement onto chosen changes subsequent pathname lookup to the new object, while the held open reference still reaches the old one. In the second half, no name replacement is needed: the writable redirection truncates and rewrites the same object before the retained reader consumes bytes at offset zero. Its read-only mode prevents writes through that descriptor, not writes through other authorized opens. Object retention is useful, but it is not content immutability.
15. Preserve the successful producer statuses, staged paths, stat's nonzero result, the failed pathname in an escaped or framed form, and any diagnostics. Do not label the partially gathered metadata a complete accepted report under an all-required-lookups policy. Earlier records can support a clearly marked partial investigation; they cannot establish the missing fourth observation. A changing pathname might also succeed while reaching another object, so detecting this explicit failure does not make the remaining observations a snapshot.
16. Require both pipeline components to succeed, successful size collection for each consumed record, nonempty decimal size text, no nonempty leftover NUL tail, and aligned path/size arrays before the publishing loop. The function assumes successful regular staging-file reads and does not distinguish all possible read failures from EOF. It has no general record/byte/time resource bounds. It does not prevent changes between find, stat, and later use, or confirm a consistent tree state. It does not make multiple final printf calls atomic or ensure delivery after an output failure. These are interface limits, not reasons to ignore the checks it does perform.
17. `-P` is a traversal policy, the prefix is a string property, and `! -L` is a time-specific final-entry observation. None proves trusted ancestor directories, stable resolution until use, exclusive control over hard-linked data, or authorization for a later privileged mutation. A stronger design starts with a trusted directory handle, applies appropriate kernel resolution restrictions, validates the object obtained, and performs the authorized operation through that handle where the operation permits it. It must still define content consistency, special-file handling, error recovery, and privilege scope. Merely listing API names is not an implementation or proof.
18. Include spaces, embedded newlines, leading hyphens, literal glob characters, backslashes, and a non-UTF-8 byte; require exact framed names and escaped diagnostics. A missing root must make producer completion fail even if valid prefix records exist. A dangling link must remain distinguishable from an absent link entry, and the declared `-P`/`-L` policy must determine traversal behavior. Two hard links should share observed identity without being called two independent copies. Schedule a replacement after a check and require the report/test to expose its limit rather than assert continuity. Keep output outside the root and assert no report file appears among surveyed entries. These fixtures reject selected defects; finite runs do not prove arbitrary-input correctness, every possible interleaving, kernel-enforced containment, or a coherent filesystem snapshot.

## Checkpoint

Apply these distinctions in the [read-only inventory lab](../../labs/02_inventory/README.md). It adds an explicit CLI, externally staged NUL report, acceptance bounds, independent fixtures, and fault-injected contract checks to this lesson's deliberately smaller two-file function. Its checks still do not create a filesystem snapshot.

Explain a complete path from filename bytes to argv, from traversal to NUL records, from records to staged metadata, and from stage statuses to an accepted observation report. Then identify every operation that resolves a pathname again. Demonstrate why quoting, `--`, NUL framing, producer success, object identity, and content consistency solve different problems.

You are ready to extend this workflow when you can reproduce the hidden-producer failure and the deterministic check/use replacement, distinguish hard links from symlink text, retain and close an owned descriptor, and state precisely what an ordinary read-only Bash inventory does and does not establish. Before any later mutation exercise, design its authority and resolution boundary separately; do not treat this inventory as a durable authorization list.

## Primary references

The [GNU findutils manual](https://www.gnu.org/software/findutils/manual/html_mono/find.html), its [security model](https://www.gnu.org/software/findutils/manual/html_node/find_html/Security-Considerations-for-find.html), GNU's linked sort/stat pages, and Bash's linked file-test reference define the command interfaces. Installed findutils 4.9.0 and coreutils 9.4 manuals were also inspected where current online pages describe newer releases. Linux's linked pathname, symlink, stat, open, and openat2 manuals define the lower-level distinctions. Examples were executed on the stated local versions; documentation and finite experiments do not establish behavior on every filesystem or under arbitrary concurrent modification.
