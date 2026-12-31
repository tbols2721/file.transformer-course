# Fixed owned descriptor acceptance protocol

The mechanisms and fixed acceptance conditions below have been independently reviewed.
The evidence report (not included in public edition) records exact executions, scope and limits.
Only fixed trusted code below is executed, with explicit child environment
`PATH=/usr/bin:/bin, LC_ALL=C`. No arbitrary command, external file, credential,
listener, installation, host configuration or existing course source is changed.

## Scope and bytes

Owned temporary files contain exactly six ASCII bytes ABCDEF. Only the fixed
Bash script, current Python executable and fixed child source are launched.
No numeric descriptor/PID allocation is a pass criterion. The exec child requires
both owned fixture device/inode equality and byte A; merely finding a valid integer
is insufficient. Metadata equality is a scoped owned-file check, not a hostile
pathname or cryptographic authenticity guarantee.

1. Three offset reads must be AB,CD,AB; simultaneous offsets 4,4,2. Closing original
   reference leaves duplicate reads EF then empty bytes. Reopened next read is CD.
2. New Python a,b,c descriptors must be noninheritable. Setting a inheritable
   yields True,False,False; setting append through duplicate b yields True,True,False.
3. Pure fork child reads AB despite noninheritability, changes only its entry
   flag, closes its data reference and acknowledges. Parent stays noninheritable,
   sees offset 2, reads CD and reaps child status 0.
4. Exec policy observations: false flag/close_fds false → closed/offset 0;
   true flag/close_fds false → fixture A/offset 1;
   true flag/close_fds true → closed/offset 0;
   false flag/explicit pass_fds → fixture A/offset 1 with parent flag still false.
   Every inspection child must exit0, emit no stderr and be reaped.
5. Fixed writer emits XY and acknowledges written before reads. Parent closes
   ordinary writer copy. Drained case reads X,Y,would-block, then after child
   close acknowledgement reads EOF. Retained-parent-writer control still reads
   would-block after child close; closing spare permits EOF. Buffered case reads
   only X before close, then Y after close and only then EOF.
6. Expected failure controls: invalid C-command returns 2 with exact diagnostic
   `unexpected close command\n`; missing acknowledgement triggers failure cleanup,
   registered direct child is killed/reaped with Python returncode -9; missing fixed
   executable is spawn failure with no launched child. These are failures of the
   operation, not successful EOF or child-completion observations.
7. Bash exact stdout: err-B, combined=out-A,err-A, stdout-only=out-B,
   allocated=alpha,beta, closed=yes, each newline terminated. Whole script status 0.
   The allocated report is read/write, so open-at-EOF is distinguished from close.
   Its expected immediate closed-descriptor read reports status 1 and a single
   bad-descriptor stderr line. Diagnostic path/line are source-bound, allocated
   descriptor integer is matched as digits, not assumed to be a particular number.

## Bounds, order and cleanup

Each control line is capped at 128 bytes; inspect JSON at 1024 bytes. Child
handshake/collection uses two-second normal safeguards; deliberately withheld
acknowledgement uses 0.1 seconds only to enter the failure-cleanup path. Bash fixed
script capture has a three-second safeguard. No sleep duration is a success
oracle: bytes, acknowledgements, EAGAIN/EOF, identity and actual wait status decide.
The regular file is immutable during the offset probes. The pipe requests one
positive byte at a time; zero-size reads are not EOF evidence.

Each acquisition is registered in the owned descriptor set, and each Popen/fork
child is tracked before handshakes. Every ordinary failure exits through closing
owned references and reaping the registered direct child. No process-name search,
unknown PID or group broadcast is used. A child stuck in kernel state can defeat
normal timeouts; these safeguards do not prove a hard wall-clock deadline,
SIGKILL/disk-fault cleanup, descendant supervision or general cancellation safety.

## Strict evidence and negative expectations

`contract.py` contains independent literal expected observations and exact
JSON-key/type checks. Wrong dup-as-reopen bytes, independent/shared flag reversal,
false retained-writer EOF, discarded buffered byte, wrong exec identity, wrong
status/reaping, booleans substituted for counts, floats and extra fields fail.
`test_descriptor_lab.py` checks native probes plus acquisition failure cleanup,
closed positive-read EBADF, paired Bash open-EOF/closed-diagnostic cases, and identity mismatch of two distinct owned files.

`check_descriptors.py` reserves a NEW output path before native work, binds a
fixed inventory of lesson/project/checker/probe/browser sources with SHA-256,
records exact Python/Bash/kernel/platform versions and test identities, and
validates every fixture. `--check` first rejects a changed source/runtime/receipt
shape, then runs the same trusted owned tests and requires the replay observations
to match. It is not a passive JSON viewer or a signed provenance service.
Output records never overwrite history. Failed initial Bash-redirection evidence
and original source .txt copies remain in the staged archive/evidence directories.

Browser state calculations have their own expected tests and runtime-bound
receipt. Only the default declared finite-file trace and explicit native fixture
matrix are compared with observed records; additional supported settings are
modeled cases, not new process executions or task/performance/mastery evidence.
Full mechanism and worked examples precede the controls. Desktop browser only.
