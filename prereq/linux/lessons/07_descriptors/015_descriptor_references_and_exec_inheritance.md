# 015 — Descriptor references, shared offsets, and exec inheritance

The mechanisms in this lesson have been independently reviewed. Its browser
controls calculate declared state transitions; they launch no process. Native
observations come from the separately run [owned laboratory](../../labs/03_descriptors/README.md).
Neither a diagram nor a passed fixture proves general supervision or isolation.

## Prerequisites

Read [004: redirections and process state](../01_bash/004_pipelines_redirections_and_process_state.md),
[011: child and descriptor ownership](../05_processes/011_traps_signals_and_child_ownership.md),
and [012: bounded waiting](../05_processes/012_waiting_and_bounded_concurrency.md).
You should predict left-to-right redirection, distinguish launch from completion,
and collect each child you launch. Existing Python lessons on functions, exceptions,
context managers and bytes help, but the interfaces used here are defined below.

## Learning goals

By the checkpoint, predict which reads advance one shared offset, which closures
remove one reference, which references survive replacing a program, and why an
empty pipe can still lack EOF. Connect those predictions to actual fixed bytes and
explicit child acknowledgements, rather than to elapsed time or a PID listing.

After completing the lesson, you should be able to:

- Predict returned bytes and shared offsets for duplicate and reopened references.
- Distinguish closing one table entry from pipe EOF and collecting a child.
- Predict fork copying and the four declared exec inheritance policies.
- Compare modeled predictions with fixed bytes, acknowledgements and wait status.

## Mental model

A **pathname** is a name used to locate a filesystem object. Opening it resolves
that name and obtains a reference. Renaming or unlinking the name does not retarget
an existing open reference. A pathname is neither a descriptor nor an offset.
The laboratory owns a temporary regular file containing exactly `ABCDEF`.
It uses no user files and tests no pathname race or hostile-code containment.

A **descriptor table** belongs to a process. An entry is addressed by a
nonnegative integer: conventional entries 0, 1 and 2 are stdin, stdout and stderr.
The same integer in two unrelated processes can refer to different objects.
An integer can also be reused after close; checking “descriptor 10 is open” later
is insufficient to identify the object originally associated with 10.

An **open-file description** is kernel state for an open connection. For our
regular file it includes a current byte offset and status flags. Several table
entries, including entries in different processes, can reference that description.
Two independent opens of the same pathname normally obtain distinct descriptions,
even though both reach the same underlying file. The diagrams use symbolic names
A and B for descriptions; those names are teaching labels, not kernel addresses.
The [Linux open contract](https://man7.org/linux/man-pages/man2/open.2.html) defines
these layers and sharing rules.

```text
process P                         descriptions              underlying bytes
fd a ─┐
      ├─────────────────────────▶ A(offset 0) ─────────────▶ ABCDEF
fd b ─┘                          shared by a and b
fd c ───────────────────────────▶ B(offset 0) ─────────────▶ same file
```

**Duplication** adds a table entry referencing the same description. It does not
copy the bytes or create an independently advancing offset. **Reopening** obtains
a new description through a pathname. **Closing** removes one table entry; it does
not remove every entry that reaches the same description. Do not confuse closing
one reference with deleting the pathname or collecting a child.

## Speaking the language

| Notation | Say it aloud | Meaning here |
| --- | --- | --- |
| `D(P,a)=A` | “Process P, descriptor a, references A” | An edge in the descriptor graph |
| `o(A)` | “Offset of A” | Next regular-file byte position in description A |
| `N` | “File length” | Six bytes for our fixed file |
| `r(A)` | “References to A” | Count of modeled table edges, not a kernel counter read by the lab |
| `C(P,a)` | “Close-on-exec for this entry” | A flag on one descriptor entry |
| `Q` | “Queued pipe bytes” | Bytes waiting to be read from the pipe |
| `W` | “Open writer references” | Every remaining modeled write-end reference |
| `b''` | “Empty bytes” | Zero bytes returned, not the characters of a printed label |
| `EAGAIN` | “Try again” | Nonblocking read cannot currently obtain data; not EOF |
| `FD_CLOEXEC` | “File descriptor close on exec” | Remove this entry on successful program replacement |
| `O_APPEND` | “Open status append” | Writes through this description append; shared by duplicates |
| `fork` | “Create a child with copied table entries” | Child entries still reference the shared descriptions |
| `exec` | “Replace this process's program image” | No new process from exec itself; marked entries close |

## Translation practice

Translate “duplicate a” into “add one edge to A.” Translate “open the same file
again” into “create B with an independent offset.” Translate “close a in P” into
“remove D(P,a), leaving any D(P,b) or D(child,a) alone.” A reference graph answers
resource lifetime; a process tree answers parentage. Both are needed.

## Derive the rules

Let n be the positive number of bytes requested, k the number actually returned,
and o be the current description offset `o(A)`. N is the current file length.
`min(x,y)` means “choose the smaller value”; `max(x,y)` means “choose the larger.”
The symbol `⇔` is spoken “if and only if”: both directions of the stated condition
are required. For the finite immutable regular file, a positive read request
returns k bytes, with `0 ≤ k ≤ n`, and advances the description's offset by k. The abstract
browser fixture returns `k=min(n,max(0,N−o))`; that exact full finite-file behavior
is its declared model. General I/O can return a short read, encounter an error,
or observe concurrent changes. A regular file's EOF is the current offset at or
beyond its current end; another writer can later grow it. It is not a universal
promise that nothing will ever arrive again.

Duplication leaves `o(A)` unchanged and increases modeled `r(A)` by one.
A successful close decreases that count by one. Fork adds the child's copies;
those copies still reach A and therefore share offsets and status flags.
A successful exec removes entries with `C=1`; other entries remain unless the
launching library deliberately closes them first. A failing exec does not perform
the successful replacement described here.

Descriptor flags are per entry. After duplication, changing a's close-on-exec flag does not change b's flag.
At fork, the child initially copies the parent entry's current flag value. After
fork, changing either process's entry flag does not change the other's copy. Status flags are per description:
setting append on b changes A and is visible through a; reopening c still has B's
own flags. Access mode is also part of the open description; duplicating a
read-only reference does not grant write access. The lab changes an append flag
on an owned read/write regular file but does not claim to test append races or
atomic multi-writer records. See [dup](https://man7.org/linux/man-pages/man2/dup.2.html)
and [fcntl](https://man7.org/linux/man-pages/man2/fcntl.2.html).

A pipe is a stream with a buffer, not a seekable regular file. For a positive
nonblocking read request, derive these mutually exclusive cases:

| State before read | Observation | Transition |
| --- | --- | --- |
| `Q>0` | Data, up to request size | Remove the returned bytes from Q |
| `Q=0` and `W>0` | Would block (`EAGAIN`) | No bytes consumed; no EOF proof |
| `Q=0` and `W=0` | Empty bytes, EOF | No writer reference remains and buffer is drained |

Thus `EOF ⇔ Q=0 and W=0` for this fixed pipe-read model. Closing every writer
while Q is positive still leaves readable data. Draining Q while a spare writer
exists still produces would-block. A reader requests one byte here; a zero-byte
read could return empty bytes without testing EOF. See the upstream
[pipe contract](https://man7.org/linux/man-pages/man7/pipe.7.html).

## Python and shell interfaces before implementation

A **system call** enters the kernel to request an operation. Python's `os` and
`fcntl` functions are language interfaces to low-level operations; Bash applies
redirection as part of interpreting shell syntax. Their defaults can differ.
Linux `dup()` clears the duplicate's close-on-exec flag; Python `os.dup()` makes
its new descriptor noninheritable. Do not transfer the C syscall default to Python.
[Python's descriptor API](https://docs.python.org/3.12/library/os.html#os.dup)
and [inheritance rules](https://docs.python.org/3.12/library/os.html#inheritance-of-file-descriptors)
state the Python policy. Our Linux runtime is verified separately from documentation.

| Interface | Inputs and result | Purpose and ownership |
| --- | --- | --- |
| `os.open(path, flags)` | Path plus access/creation flags; returns integer | Caller owns a newly opened reference |
| `os.dup(a)` | Existing a; returns new integer b | Caller owns b; a and b share description |
| `os.read(a,n)` | Positive maximum byte count; returns `bytes` | Returned length, not requested length, advances offset |
| `os.write(a,data)` | `bytes`; returns count actually written | General code must handle short writes; fixed tiny pipe writes are checked by observations |
| `os.lseek(a,0,os.SEEK_CUR)` | Zero relative move; returns offset | Observe a seekable file's current shared position; pipes are not seekable |
| `os.close(a)` | Owned reference | Remove it; do not later treat the integer as persistent identity |
| `os.fstat(a)` | Open reference; returns metadata | Compare device/inode of an owned regular file; a validity check alone is weaker |
| `os.get_inheritable(a)` / `set_inheritable(a,bool)` | Entry flag | Python false corresponds to close-on-exec on Unix |
| `fcntl.fcntl(a,F_GETFL)` / `F_SETFL` | Description status bitmask | Read/change permitted status flags, preserving unrelated bits |
| `os.fork()` | No args; child gets 0, parent gets child PID | Copies descriptor entries; child must exit and parent must reap |
| `os.pipe()` | Returns read and write integers | Own and close both endpoint references |
| `os.set_blocking(a,False)` | Existing reference | Enables nonblocking I/O status; duplicates share that status |
| `Popen(argv,close_fds=True,pass_fds=...)` | Fixed argument vector, explicit environment | Launch/replace a child with declared descriptor policy |
| `communicate(timeout=...)` | Optional input and timeout | Collect child streams/status; timeout still needs owned-child cleanup |

The remaining implementation interfaces support ownership and control, not new
file semantics:

| Interface | Meaning before reading the complete source |
| --- | --- |
| `F_DUPFD_CLOEXEC` with minimum 64 | Allocate an unused duplicate at least 64 and mark that new entry close-on-exec; still share its description |
| `selectors.DefaultSelector`, `register`, `select(timeout)` | Wait for readiness on the owned control fd; readiness may mean data or EOF, so inspect the actual read |
| `os.waitpid(pid,os.WNOHANG)` | Collect this direct child's status if available; zero means not collected yet |
| `os.waitstatus_to_exitcode(status)` | Convert wait status to ordinary exit code or negative signal number, such as −9 for SIGKILL |
| `child.poll()` / `wait(timeout=...)` | Observe/collect this tracked child; collecting status is distinct from pipe EOF |
| `child.kill()` / `os.kill(pid,SIGKILL)` | Signal only the still-owned direct child on a failure path, then collect its status |
| `os._exit(code)` | End the fork child without running copied Python cleanup or flushing inherited buffered output |
| `sys.executable`, `-I`, `-B` | Current Python interpreter, isolated startup, and no bytecode-cache writing for the fixed child |
| `subprocess.PIPE`, `DEVNULL`, `fileno()` | Explicit owned stream channels, an empty input source, and the integer backing a stream object |

`errno` names error conditions: EBADF is an invalid descriptor, EAGAIN/EWOULDBLOCK
is a nonblocking no-data condition, and EIO is an I/O failure. The failure tests
inject EIO only after a real close released an owned descriptor. Linux can report
a late close error after release; retrying that integer could close a reused
entry. Cleanup attempts every remaining owned close once and preserves the first
failure. The parent’s cleanup guard begins immediately after fork so a post-fork
close error still leads to collection of that child. These tests establish those
specific ordinary-error paths, not arbitrary crash recovery. See
[Linux close error semantics](https://man7.org/linux/man-pages/man2/close.2.html).

An **exception** is a raised failure transferred to the nearest matching handler.
`BlockingIOError` distinguishes nonblocking no-data from a successful empty read.
A `finally` block runs on ordinary exits and caught failures so owned descriptors
and children can be released. A **context manager** pairs acquisition and cleanup;
`with TemporaryDirectory()` creates and removes our disposable directory.
Neither mechanism guarantees cleanup after SIGKILL, kernel faults or power loss.
`bytes.hex()` displays exact bytes in a JSON string: `41` is the byte for A,
`4142` is AB, and an empty string encodes zero bytes.

On Unix Python creates descriptors noninheritable by default. That affects
successful exec, not pure fork. In a fresh fixed subprocess, `close_fds=True`
closes unlisted descriptors above the standard streams even if marked inheritable;
`close_fds=False` permits only entries whose inheritable flags allow exec;
`pass_fds=(a,)` explicitly retains a across exec while forcing close-fds policy
for other nonstandard entries. This does not change the parent's flag. These are
POSIX subprocess rules, not Windows handle advice. The child verifies both the
owned object's device/inode and the expected byte A; a recycled integer pointing
at another file fails the probe. See [subprocess descriptor policy](https://docs.python.org/3.12/library/subprocess.html#subprocess.Popen).

Bash processes redirections left-to-right. `>file 2>&1` opens descriptor 1 then
copies that current connection to 2. `2>&1 >file` preserves original stdout as
2's destination before replacing 1. `exec {name}>file` without a command persists
a newly allocated descriptor in the current shell; `exec {name}>&-` closes it.
`<>file` opens a file for reading and writing, creating it if absent without
initial truncation. Our fresh owned report uses this read/write mode so an open
reference is readable; a write-only reference could fail a read even before close.
`read -u "$name"` reads from a numbered descriptor. At EOF on an open readable
reference it returns status 1 without a bad-descriptor diagnostic; immediately after
close with no intervening open it reports the distinct bad-descriptor failure. Opening a diagnostic
redirection first could recycle the closed number! That actual author mistake is
preserved in the initial failed receipt, not silently treated as a successful test.
The installed GNU manual, sections 3.6 and 3.6.8, was inspected when the linked
[online GNU redirection page](https://www.gnu.org/software/bash/manual/html_node/Redirections.html)
could not be fetched. Numeric descriptor allocations are never assumed.

## Worked examples

### 1. Duplication and reopening

Start `a→A(0)`, duplicate `b→A`, then reopen `c→B(0)`. Read two bytes from a:
AB, A's offset 2. Read two from b: CD, A's offset 4. Read two from c: AB,
B's offset 2. The observation vector is `(AB,CD,AB)` and offsets `(4,4,2)`.
Close a: b still references A. Its next two bytes are EF; its next positive read
returns zero bytes. A wrong “dup copies the offset” model predicts `(AB,AB,AB)`.
That is a negative prediction, not a second valid interpretation of the native trace.

```python-stage
# Run only inside your own temporary directory; this illustrates the native probe.
import os
fd = os.open("offset.bin", os.O_RDONLY)  # authored ABCDEF fixture already exists
copy = os.dup(fd)
try:
    first = os.read(fd, 2)   # b'AB'
    second = os.read(copy, 2)  # b'CD'; same description, advanced offset
finally:
    os.close(copy)
    os.close(fd)
```

The complete lab owns every created descriptor even if duplication/opening fails;
this minimal excerpt assumes duplication succeeded before entering `try`.

### 2. Fork copies entries; exec tests a different policy

The parent's a is noninheritable before fork. At fork the child initially copies
that false flag and obtains an a reaching A. The fixed child inspects the copied
flag, changes only its own flag to true, reads AB, closes its data reference,
sends the bounded acknowledgement, and exits. The parent receives that
acknowledgement and collects the child's status before observing A at 2 and
reading CD. Its own flag remains false. This separates copied entry flags from
shared position and establishes read order without a concurrent-read race.

For a separately reset file, the exec matrix is:

| Parent flag | `close_fds` | Explicit `pass_fds` | Fixed child observation | Parent offset after child |
| --- | --- | --- | --- | --- |
| False | False | None | Closed, no byte | 0 |
| True | False | None | Correct fixture, A | 1 |
| True | True | None | Closed, no byte | 0 |
| False | True | This fd | Correct fixture, A | 1 |

The parent uses a descriptor at least 64 to reduce accidental interpreter
allocation collisions, but identity and bytes remain the oracle. The specific
child's successful exec and inspection do not prove all programs preserve it:
a new program can deliberately close or replace an inherited reference.

### 3. Close writers and drain data separately

The writer child writes XY, then reports `written`. Parent closes its own ordinary
writer copy and reads X, then Y. Before asking the child to close, a further
nonblocking read reports would-block. Parent sends C; child closes its writer and
reports `closed`. A positive read now returns zero bytes: EOF. Parent sends E,
then collects the child's zero exit status. No arbitrary sleep decides any success.

Negative control: retain one duplicated parent writer. The same child's `closed`
acknowledgement is insufficient. The reader still gets would-block after XY drains.
Only closing the spare parent writer allows EOF. Buffered control: read only X
before C. After `closed`, the next read still yields Y, followed by EOF. Those
controls independently demonstrate both parts of `Q=0 and W=0`.

### 4. Bash order and a closure failure

The fixed Bash script runs in an owned directory with no startup files and an
explicit small environment. Its sequential groups produce exact stdout:

```text
err-B
combined=out-A,err-A
stdout-only=out-B
allocated=alpha,beta
closed=yes
```

The second group's err-B uses original stdout. The allocated read/write descriptor writes
alpha and beta, then is closed. An immediate `read -u` fails with status 1 and a
bad-descriptor diagnostic on stderr. The enclosing script intentionally checks
that failure and returns zero. Paired native negative checks distinguish an open readable reference at EOF
(status 1, empty stderr) from a closed reference (status 1, bad-descriptor stderr).
A nonempty diagnostic is expected evidence here,
not an unexplained successful-program error. The checker validates the diagnostic
shape without treating an allocated descriptor number as fixed identity.

## Mechanism before browser controls

There are three separate panels. The offset/reference panel starts by opening a,
then duplicates or reopens b, independently opens c, reads in a declared order,
and optionally closes only a. Its selected-step control shows that sequence's
reference graph and positions. It does not perform fork or exec.

The inheritance panel separately copies one parent's entry into a modeled child,
then applies pure fork or successful exec policy. For pure fork, the fixed child
changes only its own entry flag before reading; the parent flag stays unchanged.
For exec, the flag and explicit close/pass policy determine which reference
survives. Its graph shows state after the child read, before child close. Supported
additional flag/read-size combinations illustrate rules; only explicitly marked
native defaults or the declared fork/exec matrix are observed process evidence.
Graph permission never proves authorization.

The pipe panel separately models Q and every declared writer edge. Its next positive read
is data, would-block or EOF by the derived table. Changing an extra writer must
change EOF eligibility when Q is zero; changing Q must reveal remaining data even
when all writer edges close. A model does not observe live processes or a hidden
kernel reference count. These graphs exclude pathname races, multithreaded
launch races, user-space read-ahead buffering, general job control, security isolation and performance.

## Exercises

Predict first, draw the edges, then use the native trace or browser calculation.

1. With a→A, b→A, c→B and bytes ABCDEF, read a(2), b(2), c(2). State bytes and offsets.
2. Replace duplication with reopening for b. Predict the same sequence. Why does
   equal device/inode not prove shared offset?
3. Close a after example 1. Predict b(2) then b(1); identify which edge disappeared.
4. a is read-only. Can dup(a) make b writable? Which layer owns access mode?
5. Set a's close-on-exec flag. Does b's flag change? Then set A's append flag
   through b. Does a observe it? Does independently reopened c observe it?
6. Parent a is noninheritable; pure fork child reads two bytes. Is its a absent?
   What does parent read next after a child acknowledgement?
7. Child changes its entry flag and closes its a. Which parent state changes,
   and which does not?
8. Predict all four rows of the exec matrix, including parent offsets. Explain
   why `pass_fds` does not require permanently changing the parent's flag.
9. A newly execed child finds its target integer valid, but identity is wrong.
   Is inheritance established? Give an additional content check and its limits.
10. Q=2, W=0, request one byte repeatedly. List the observations and transitions.
11. Q=0, W=1, nonblocking positive read. What is observed? Would a blocking read
    establish EOF immediately? Would a zero-byte read establish it?
12. The intended writer acknowledged close, but parent kept a duplicate write
    end. Repair the reference graph and explain why waiting longer is not a repair.
13. Parent closes every writer, but a forked child retained one. Does the parent's
    close set the child's entry to closed? What must the lifecycle design do?
14. Why can Python `file.read(1)` through a buffered wrapper fetch more kernel
    bytes than requested? Why does this lab use `os.read` for offset evidence?
15. A timeout occurs before `written`. Can you report EOF or writer completion?
    State what cleanup is owned, what must be recorded, and the deadline limitation.

## Worked solutions

1. AB, CD, AB; offsets a=4,b=4,c=2. The first two entries reach one description A;
   the third advances B independently.
2. AB, AB, AB; offsets a2,b2,c2. A and b's new description have independent
   positions even though metadata identifies the same file object.
3. EF then zero bytes. Only a's edge disappears; b still reaches A at offset 4,
   advances to 6, then finds the current end on a positive read.
4. No. Duplication retains the description's read-only access mode. Obtain a
   separately authorized writable open if the operation actually requires it.
5. b's close-on-exec stays independent. a and b share A's append status; c uses
   B, so its append status stays unchanged. Flags with similar names live at
   different layers and need different diagrams.
6. a exists in the pure fork child. Noninheritability controls exec closure.
   Ordered child AB consumption advances shared A to2, so parent reads CD.
7. Parent flag does not change, parent entry remains. Shared position can change
   through child reads. Closing one copied child edge does not remove the parent.
8. Closed/0, fixture A/1, closed/0, fixture A/1. The subprocess child setup keeps
   only explicitly passed descriptors under close-fds policy and allows them
   through exec, leaving the parent flag false in the last row.
9. No; the integer has been reused or replaced. Require matching device/inode
   of this owned file and the expected byte at a controlled offset. This scoped
   check is not cryptographic identity or a general hostile-path race defense.
10. First data byte leaves Q=1; second leaves Q=0; the third returns empty bytes.
    Removing writer edges does not discard queued data.
11. Would-block. A blocking read waits for data or all writers to close. A request
    for zero bytes can return empty without inspecting EOF, so use a positive size.
12. Close the parent's spare reference after it is no longer needed. As long as
    that edge exists W stays positive, independent of time or intended writer exit.
13. No. Fork copied the entry. Close unneeded child writer copies during child
    setup, or let its explicitly owned completion close them; then drain bytes.
    Waiting for one PID does not enumerate every writer owner.
14. A buffered wrapper can read ahead and retain bytes in user memory. Its logical
    read position and the kernel description offset differ. Raw `os.read` observes
    one kernel read's returned bytes without that extra buffering layer.
15. No success fact is established. Record missing acknowledgement, close owned
    channels, kill only the registered direct child if needed, and reap it. The
    timeout is a failure safeguard; spawn, scheduling and kernel waits prevent
    claiming a universal hard elapsed deadline or descendant supervision.

## Checkpoint

Draw tables, descriptions and underlying objects for examples 1–3. Predict each
returned byte and each successful close before reading the receipt. Reproduce the
strict source-hashed checker in a fresh process. Explain why “inheritable false”
still permits a pure fork read; why one writer's exit is insufficient for EOF;
and why close, EOF and reaping are three distinct observations.

In the accepted [mini-shell](../../projects/01_mini_shell/mini_shell.py),
`Shell.execute` creates each pipeline child with `close_fds=True` and closes the
parent's previous read-stream copy after the next child's input is attached.
That copy is a reader reference: it matters for writers observing loss of readers,
not directly for a reader waiting on the last writer's closure. The
[command runner](../../../harness/projects/03_command_runner/runner.py) deliberately
captures stdout/stderr, closes input, observes leader status and captures EOF as
separate facts. Do not relabel a leader exit as all-stream closure.

Continue with the [unfinished Linux map](../../COURSE_MAP.md).
A future systems implementation will add C wrappers, short-I/O loops, pathname
races, descriptor passing, richer scheduling and job control. This lesson tests
small owned references and direct children; it supplies no containment boundary.

## Primary sources and actual evidence

The [source log](../../labs/03_descriptors/PRIMARY_SOURCES.md) records the official clauses inspected on
2026-10-04 and distinguishes installed runtime from documentation maintenance
versions. The [protocol](../../labs/03_descriptors/PROTOCOL.md) freezes fixture acceptance before the
final checker run. Execution receipts live in `../../labs/03_descriptors/evidence/`; only named successful
source-bound records count as native evidence. The initial Bash negative-control
failure and its archived source bytes remain in the staged history linked by
the evidence report (not included in public edition). A browser graph is
separate modeled evidence, even where its default bytes match that native trace.
