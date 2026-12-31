# Linux016 fixed session and job-control mechanism protocol

## Current gate and scope

The original staged PLAN (not included in public edition) SHA `f32774acd69402ca20823e73688d117b770660472863119622d0a9a55855448d` approved authorship, including a **process-local subreaper only in a fresh owned disposable supervisor**. Independent plan/API/signal-ownership review preceded execution. The source09 protocol amendment set the 24 KiB aggregate bound described below. At the staged checkpoint (2026-10-04), the staged finite suite passed 36 groups (9 normal fixtures and 22 named fault/control records) in one source-bound execution. Its independent native/report review accepted that staged scope. The separately executed desktop receipt covers 2 routes, 6 panels and 24 controls; independent teaching/browser review accepted that staged scope. Those receipts did not establish relocated/canonical execution. Current canonical source, native, desktop and publication status is recorded in REPORT (not included in public edition).

The lab exercises fixed processes on a new PTY and session. It will not implement `jobs`, `fg`, `bg`, arbitrary command execution, a terminal frontend, host supervision or containment. Native worker programs remain co-located in this lab; the checker is `linux/tools/check_job_control.py`. Staged observations and acceptance remain linked by REPORT (not included in public edition); at the staged checkpoint (2026-10-04), relocated execution was pending. Consult that report for current canonical status. No existing shell, PTY terminal, harness runner, Linux015 source or shared textbook file changes.

## Preconditions and topology

One fresh supervisor subprocess owns the fixture family and alone enables PR_SET_CHILD_SUBREAPER through a checked Linux libc call in a standard-library ctypes wrapper. This changes that disposable process's attribute, not the host or caller. One coordinator is launched with `start_new_session=True`; at most three fixed worker children are launched by it. Maximum five simultaneous lab processes including supervisor. Fixtures run sequentially, each with a fresh PTY.

The fixture processes are single-threaded, have default SIGCHLD without auto-reaping and use exclusive wait ownership. No other signal handler, thread or library may reap children. Native capability preflight must check Linux waitid, pidfd and subreaper behavior before any fixture action is released; no numeric-signal fallback or missing-reaper fallback is allowed. Parent CLI/runtime configuration and inherited credentials are never inspected or changed.

Only authored fixture modes, exact input bytes and explicit fixed argv/environment are accepted. `shell=False`, `close_fds=True` and minimal `pass_fds` apply. No caller-selected executable, file fixture, tty, PID/PGID/SID or signal destination. A checker may accept a selected JSON receipt path, validated strictly before any rerun.

## Acquiring the owned terminal

The coordinator starts as PID = PGID = SID with no controlling terminal. It creates an openpty pair, registers both descriptors immediately, and acquires only that new slave using TIOCSCTTY argument zero. It verifies the session/tty identity and foreground group. Never argument one, terminal stealing, `/dev/tty`, caller-stdin tty ioctls, everyday-terminal raw mode, parent setsid/setpgid or global setting changes.

Apply and read back the exact fixture attributes: VINTR byte `0x03`, ICANON/ECHO off, VMIN one, VTIME zero, ISIG explicitly on/off, NOFLSH explicitly set for interrupt cases, and TOSTOP explicitly clear/set. Freeze the full relevant transformation/flow-control policy and supported read-back representation with the implementation before accepted execution. A name such as raw does not replace this policy.

## Register before release

Each child and acquired descriptor enters an ownership registry under an immediate cleanup guard. Deferral covers successful spawn through process/pipe registration. Ordinary worker processes use `process_group=0` to create a group or the retained leader's PGID to join that owned same-session group. The foreign-session negative uses `start_new_session=True` with `process_group` unset: applying setpgid to the new session leader would fail EPERM. That fixed foreign child counts within the same three-worker/five-process maximum. Workers cannot create arbitrary descendants or regroup.

Before READY, workers install explicit declared dispositions and masks. In default SIGINT cases they install SIG_DFL: Python's usual KeyboardInterrupt handler is not the desired termination oracle. READY reports mode, PID, PPID, PGID, SID, controlling-tty identity, flags and signal policy. The owner verifies these against its acquired handle and current APIs.

The coordinator pins each worker with a pidfd while it remains its unreaped child. Before RUN permission the supervisor opens/pins the registered identity and acknowledges registration; the coordinator must not reap during that handshake. Failed or incomplete readiness blocks input and terminal transfer. If coordinator dies before registration completes, the subreaper uses actual adopted-child/wait ownership to establish identity before pidfd cleanup, never a bare untrusted PID message.

### Bootstrap on every creation edge

The control channel exists before each Popen and gates **all three** edges: caller to supervisor, supervisor to coordinator, coordinator to worker. The parent keeps the command writer and reply reader; the execed child gets only its command reader and reply writer. It first waits for the exact BOOT message or bounded ABORT/EOF path. Before BOOT it creates no descendant and performs no PTY action. The fresh supervisor does not enable its subreaper role until its own BOOT gate; the coordinator does not allocate/acquire a tty until its gate. Fixed worker preparation and actions likewise require release after parent pin/registration.

Each parent establishes exclusive unreaped Popen wait ownership immediately, acquires its child pidfd, and only then acknowledges BOOT. On spawn-to-pin failure, that parent holds/closes its preallocated writer (sending ABORT if usable); the still-pre-BOOT child exits cooperatively on ABORT, EOF or its bounded wait. That same parent observes and collects the actual terminal result while preserving the original acquisition failure. At the caller edge no supervisor descendants exist yet; at the supervisor edge no coordinator descendants or PTY actions exist yet; at the worker edge no worker action has started. No bare numeric-signal fallback at any edge. A missing collection is an explicit failure with no hard elapsed/hostile guarantee. Add real post-spawn pidfd-allocation fault controls at each edge to the eventual native test inventory.

After supervisor/coordinator BOOT, their registered owned handle remains pinned through lifetime/cleanup. Worker RUN still requires supervisor identity-registration acknowledgement. The supervisor's own control channel also carries owner cancellation; it must remain serviced while supervising the coordinator. Final ordinary-error evidence is delivered over bounded frames before the owner collects the supervisor. These gates are required implementation behavior, not observed results.

### Bootstrap allocation failure before RUN

Capability preflight does not guarantee a later pidfd allocation. Immediately after successful Popen, the coordinator already owns the unreaped direct child plus its command write end and reply read end. If pidfd_open fails, it never releases RUN or tty actions: send fixed ABORT if that channel is usable, then close the command writer so EOF also requests cooperative exit. The fixed pre-RUN worker only emits its bounded READY and waits on that command channel; it performs no tty read/write, ignore-TERM action or arbitrary work. Its bounded command wait or EOF leads to exit. Observe and collect the actual terminal result through exclusive child wait ownership, retaining the original pin error. No numeric signal fallback. A failure to observe/collect remains an explicit cleanup failure, not a claimed bounded universal guarantee.

If the supervisor cannot pin a registered worker, it sends a pin-refusal over the held coordinator channel instead of registration acknowledgement. The coordinator takes the same pre-RUN ABORT/EOF/actual-wait route. If the coordinator dies before registration, its command writers close and the worker gets EOF; the fresh subreaper adopts the child. The supervisor enumerates only its own direct adopted children, verifies current PPID and actual wait ownership with WNOWAIT, then acquires a pidfd before any direct signal. If that acquisition also fails, a pre-RUN fixed worker must still complete its EOF/deadline path and be actually collected without numeric signaling; record any missing collection as failure. After RUN, every released worker already has a supervisor-held pinned identity.

Session-leader death can send SIGHUP to the foreground group; orphaning a stopped group can send SIGHUP plus SIGCONT. Workers may therefore already have terminated or continued during coordinator death. Observe actual events and collected statuses; do not assume every adoptee is still alive for later SIGKILL. ESRCH on a pinned send is compatible with prior termination, not proof of collection.

Leader identity remains retained through intended group and tty actions. No Popen poll/wait may accidentally reap a leader while a later identity-dependent action remains. No unrelated reaper or arbitrary concurrent child launcher is supported.

### Adopted-child discovery and wait phases

The supervisor holds worker pidfds for signaling while the coordinator lives, but that does not grant wait ownership over those grandchildren. The coordinator alone consumes normal worker events. After coordinator death/adoption, only the supervisor collects its now-direct descendants. Read `/proc/self/task/<own-pid>/children` solely as optional kernel hints about the isolated supervisor's direct children; never scan unrelated process trees. This Linux channel can omit still-running children while others exit, so neither a nonempty nor a repeatedly empty list proves completeness. Verify the declared child metadata and an actual `waitid(P_PID, pid, WEXITED|WNOHANG|WNOWAIT)` ownership call. A no-event return proves an eligible child with no selected event under these exclusive no-auto-reap conditions; ECHILD refuses ownership. PPID alone is insufficient. `waitid(P_ALL,...WNOWAIT)` can discover a changed-state direct child but does not enumerate running children; no-event P_ALL is not an inventory. Completion requires actual exclusive P_ALL event observation/collection until final ECHILD, not an empty metadata list. Unknown pre-RUN adoptees follow EOF/deadline exit before collection; every post-RUN worker already has a registered pinned identity. Missing final ECHILD remains cleanup failure.

Consume and phase-track nonterminal stop/continue events immediately after recording them, so an old WNOWAIT stop cannot satisfy a later phase. Preserve terminal wait results unreaped through all intended identity/group/tty operations. Block SIGTTOU temporarily while reclaiming the coordinator foreground, restore the prior mask in finally, then restore tty attributes while foreground. Record actual SIGHUP, SIGINT, SIGTTIN, SIGTTOU and other declared dispositions/masks rather than assuming Popen restore_signals resets them all.

## Control and data channels

Dedicated per-worker control pipes carry bounded length-checked READY/ACTION/DONE messages with exact fixture ID and phase sequence. PTY bytes never serve as the control protocol. Partial frames, duplicates, unknown modes, unexpected bytes/order, missing required messages and early EOF fail.

A child waits for explicit actions; cooperative ABORT or control EOF initiates its owned exit. Parent writes/reads are partial-operation aware and selector multiplexed. A readiness notification is not complete I/O. Message limits are enforced before storage/dispatch. No sleep duration establishes successful synchronization.

## Foreground and signal authority

Only a verified nonempty declared group in the coordinator's session may be selected on this newly owned controlling slave. `tcgetpgrp` must confirm each handoff. Temporarily block SIGTTOU only around the coordinator's handoff and restore its old mask in `finally`; do not spawn a child under that temporary mask. Tty attributes are restored only through a similarly valid foreground/control context after worker actions end.

Explicit cleanup/continuation signals use registered individual pidfds. No arbitrary killpg, kill-zero, negative PID guesses, process-tree traversal or signaling after identity release. Terminal-generated group signals are tested only when every target group member is a declared fixed child and the terminal belongs to the fresh owned session.

## Predeclared cases and positive observations

| Case | Action and exact expected relation/event |
| --- | --- |
| Identity/handoff | Two workers in A and one in B, same parent/session. Select A then B. Current tcgetpgrp agrees; PPID/PGID/SID relations remain unchanged. |
| Interrupt foreground A | Explicit default unblocked SIGINT, ISIG on, VINTR `0x03`, A foreground. One master input byte yields both A terminal events CLD_KILLED/SIGINT. B subsequently acknowledges a control action. |
| Interrupt foreground B | Fresh fixed setup with B foreground. B has CLD_KILLED/SIGINT; other declared members complete subsequent control acknowledgements. |
| Interrupt byte control | ISIG off with same declared byte/settings. Foreground child reads exact `0x03`, acknowledges and exits normally. |
| Background read stop/resume | Non-orphaned B, default unblocked SIGTTIN, A foreground. B announces READ then CLD_STOPPED/SIGTTIN. Transfer B, pidfd SIGCONT, master X, exact X/DONE and normal exit. |
| Foreground read control | Fresh B-foreground case reads exact X/DONE and exits normally. |
| Background write allowed | TOSTOP clear, B background/default unblocked SIGTTOU. Exact W on master, DONE and normal exit. |
| Background write stop/resume | TOSTOP set, otherwise same case. CLD_STOPPED/SIGTTOU; transfer B/continue, exact W/DONE and normal exit. |
| Handoff rejection | Separately owned child group in another session: local guard refuses; separately declared owned kernel probe reports EPERM. An owned non-tty pipe fd reports ENOTTY. No unrelated group is used. |

These are proposed oracles, not observed outcomes. Numeric PIDs, SIDs, PGIDs and timing vary and are recorded as raw observations; exact relational predicates and fixed bytes are compared. Background responsiveness is a finite positive event, not universal proof of signal absence. A required stop uses an actual wait event, never silence.

CLD_STOPPED, CLD_CONTINUED, CLD_EXITED and CLD_KILLED are different event types. WNOWAIT does not consume a terminal result. A continued event may not be separately observed before quick exit; post-resume data/DONE is an additional positive observation. Only actual terminal-result collection discharges a child wait obligation.

## Bounds

| Resource/phase | Proposed limit |
| --- | --- |
| Worker children | At most three per fixture |
| Concurrent fixture family | At most five processes including supervisor |
| PTYs | One new pair per sequential fixture |
| Control frame | At most 1,024 bytes |
| Total observed data/control bytes | At most 24,576 (24 KiB) per fixture in this root-authorized replacement; original checkpoint06 was 16,384 |
| Setup threshold | Three monotonic seconds |
| Action threshold | Five monotonic seconds |
| TERM grace | 0.5 monotonic seconds |
| Supervisor threshold | Fifteen monotonic seconds |

Freeze an exact finite descriptor inventory for master/slave, worker command/reply pipes, supervisor channel and pidfds. Thresholds stop phase admission/waiting and start cleanup; they are not hard elapsed deadlines. Scheduling, kernel waits and final collection may exceed them. No hostile-code or rollback claim follows from finite inputs.

## Failure and cleanup policy

On ordinary exception, timeout, cancellation or KeyboardInterrupt, stop actions/admission and retain completed/partial observations. Request abort, continue stopped registered workers when necessary, TERM/grace/KILL through their pinned individual identities, and collect actual terminal results. If the coordinator exits, the isolated supervisor adopts and collects its descendants. An unregistered adopted child must be proven a waitable direct descendant in this isolated single-owner process before pidfd acquisition/signaling.

Close every owned descriptor despite one error. Remove each integer from the registry before close; Linux may have released it even when reporting an error, so do not blindly retry that integer. Preserve the original/first error and attach cleanup errors. Missing cleanup acknowledgement, an uncollected child, unexpected errno or unexpected byte is failure.

After worker completion, reclaim/restore the still-valid owned tty context, restore masks/attributes, close master/slave/control/pidfd handles and collect coordinator/supervisor. The everyday terminal never changed. SIGKILL of the supervisor, power loss, disk failure, repeated interruption, uninterruptible waits and hostile escape have no universal cleanup guarantee.

Required real fault controls after review clearance: allocation failure cleanup; failure after every successful launch; per-handle pidfd_open failure after real spawn and supervisor pin-refusal before RUN; coordinator death before registration acknowledgement; malformed/missing readiness; after-release close EIO with all remaining closes attempted once; live/stopped-worker error; coordinator death/adoption; ignored TERM escalation; phase timeout retaining partial evidence; and lost identity/membership refusing further effects. Independently check actual child collection and released descriptor inventory.

## Evidence and acceptance

Before accepted native execution, freeze current protocol, fixture policy, schema, source hashes, test names and hand-expected oracles. The strict standard-library checker reserves a distinct new output before launching anything, checkpoints partial ordinary failures, and never overwrites raw history. Exact fields/types/additive counts/policy/source identity/phase order/byte integrity/cleanup are validated; rehashed corruption must be rejected before rerun. No silent skip, automatic retry, alternate parameters or downgraded observation gate.

Record actual host/kernel/Python/API support and every named test. A sandbox denial is an access-boundary observation, preserved separately from host execution. Native review, teaching review, pure helper review and two-route desktop native-control/source-preservation evidence are separate gates. Browser calculations never count as process execution.

Relocation changes paths and source identities; parent coordinates new evidence, maps, navigation and canonical desktop binding. No receipt or REPORT is linked until it actually exists. Real shell background grammar/job table/launch barriers/SIGCHLD handling/group waits/terminal-mode policies/fg/bg remain future work.


## Fixed aggregate endpoint-observation accounting and codec

The preserved original PLAN/checkpoint06 bound was **16,384 observed data/control bytes per fixture in aggregate**. This root-authorized post-failure replacement uses **24,576 (24 KiB) in aggregate**, including both endpoints of each transfer and any repeated metadata serialized across distinct hops. It is not an independent allowance for each observer. The fixed allocation is caller 4,096; supervisor 7,168; coordinator 7,168; each of at most three workers 2,048. Their sum is 24,576. The original PLAN bytes and first receipt remain unchanged; the root granted this exact scoped amendment after reviewing the failed01 transport and sizing; the exact replacement sources still require the independent targeted gate before another execution. There is no borrowing, replenishment, reset, retry or discarded earlier observation to admit more traffic.

Every successful control `os.read`/`os.write` and PTY data `os.read`/`os.write` charges the calling process's single shared budget, including BOOT, READY, registration, ACTION/DONE, abort, partial writes and serialized final evidence. PTY input observed by the coordinator and worker is counted at both endpoints; output likewise. Every actual consumed byte is charged before validation or rejection. Each read requests at most the remaining allowance; an exhausted allowance refuses the read. A failed syscall transfers no positively reported bytes. Kernel identity/attribute queries and receipt-file storage are separate from the bounded fixture data/control stream. Process limits do not establish a universal host memory, CPU or elapsed-time bound.

Structured final evidence is losslessly serialized as strict JSON, zlib compressed, base64 encoded and sent in sequential 960-character chunks, each within the 1,024-byte wire-frame bound. The terminal frame predeclares `zlib-base64-v1`, exact plain-integer decoded length and SHA256. Decoding uses `decompressobj().decompress(..., max_length=16,385)` solely to detect a one-byte overflow beyond the 16,384 decoded-evidence bound. Missing stream EOF, unused/trailing/concatenated compressed bytes, unconsumed tails, bad base64, duplicate/nonfinite JSON, wrong length/hash or wrong chunk order fail. `flush(length)` is never used as an output cap. Raw received supervisor chunks and metadata remain in each caller record beside exact decoded observations; incomplete chunks remain preserved on failure. Compression is transport encoding, not a causal claim about job-control behavior.

A local evidence snapshot precedes the later bytes used to serialize itself; its upstream owner observes that complete serialization through EOF. Killed workers can leave unavailable final local counters. Such counters are not invented as zero. The fixed source-enforced allocations still bound their traffic; recorded observer counters describe the observations actually retained, not an exact global measurement when an endpoint died. All original READY/registration/terminal observations are retained rather than truncated to meet the cap.

After BOOT, the coordinator explicitly defaults and unblocks the declared signals except that it ignores SIGHUP so reclaiming foreground and closing its own PTY cannot destroy final evidence. Every worker explicitly reinstalls all declared defaults and unblocks them before READY. The supervisor handles SIGINT/SIGTERM/SIGHUP as cleanup requests, defaults the other declared signals and unblocks them. Raw records include actual owner policies; the ignored-TERM control includes its changed policy separately from READY. These are fixed fixture policies, not inherited universal shell behavior.

## Final pre-native fault and oracle inventory

The checker declares 36 named groups: 31 actual native controls, one pure typed-wire/codec/accounting group and four receipt-corruption groups. The latter first validate untouched actual fault observations, then corrupt independently selected fields and recompute lossless serialization metadata before requiring refusal. These groups were declared before checkpoint06 execution. The first actual attempt failed transport acceptance, as recorded below; no successful replacement execution is claimed.

In addition to the earlier fixed cases, supervisor worker-registration refusal must retain the attempted A1 identity and admit no RUN; coordinator death before registration acknowledgement pins A1 but never acknowledges RUN and exits 24; stopped-worker coordinator death records actual CLD_STOPPED/SIGTTIN before exit 25 and requires actual adoption/collection. SIGHUP/CONT cleanup transitions remain permitted observed outcomes, not assumed survivors. The fixed live-coordinator death control exits 23 after all three registrations.

Caller FD acquisition and Popen acquisition defer a pending SIGINT until every acquired reference/handle is registered without inheriting a blocked mask. Actual pipe-return and spawn-return interruption controls require the first KeyboardInterrupt retained, every reference released and every created child collected. Actual second-pipe EMFILE and after-release close EIO controls do not retry released integers. Abort-send failure, writer-close failure and child collection are independently attempted; exhausted abort allowance or after-release close error must not skip EOF or actual collection. Original and secondary failures remain visible.


The fixed partial-result control completes its owned actions/cleanup, sends only the first 256-character coordinator result chunk, omits the terminal frame, and closes the channel. Its oracle requires that exact observed inner chunk retained, no invented decoded coordinator result or encoding metadata, actual coordinator status zero/EOF, preserved earlier foreground observations and supervisor final ECHILD. Complete coordinator chunks/metadata are likewise retained and must decode exactly to the stored result. Supervisor registration refusal follows the reviewed held-channel `pin_refused` reply: the coordinator stops admission, aborts its pre-RUN A1, releases its writer and actually collects that child. No coordinator TERM/adoption substitute is claimed for this control; the original supervisor pin error remains recorded.

## First actual transport failure and bounded repair

The exact checkpoint06 first native attempt is preserved as `staging/systems/linux016/evidence/native_results_attempt01.json` with SHA256 `713e827e0b75049b5518583a006fbd8050e7c656efb8b4a4e4f62c56d1c63f5f`. All nine normal caller records exhausted their original 1,784-byte allowance before a complete supervisor record arrived. Completed encoded chunks remain intact. The additional 248 already-consumed wire bytes were not saved in those caller records; they cannot be reconstructed from that receipt. Parsed coordinator fragments from incomplete outer zlib prefixes are diagnostic only, without verified outer stream EOF/hash or full-family acceptance.

The replacement keeps the original aggregate accounting meaning and codec, assigns the fixed process budgets above, and increases full result chunk width to 960 to reduce framing overhead within the unchanged 1,024-byte frame limit. The declared partial-result fault still transmits exactly the first 256 encoded coordinator characters, without an end frame. There is no dynamic borrowing or omitted observation. Conservative numeric-width size calculations describe template arithmetic, not universal successful execution or compatibility. Actual transport still stops at each fixed allowance.

Each caller record now preserves `supervisor_buffer_hex`: the exact already-read bytes remaining in its supervisor channel buffer after the observed outcome and cleanup. Each supervisor record likewise preserves `coordinator_buffer_hex` before serialization. These can include an unfinished frame or complete prefetched frames that have not been dispatched; they are distinct from completed result chunks. Hex encoding is reversible receipt storage, not additional fixture I/O. All accepted predeclared successful/fault oracles require these buffers empty; an interrupted or exhausted transport record retains the actual nonempty buffer and remains a failed receipt. No backfill is applied to attempt01.

The root-authorized rounded 24 KiB replacement adds 8,192 bytes (50%) to the original fixture aggregate. The unexecuted 18,000 author candidate07 remains preserved as a historical source/diff/pure checkpoint; it was superseded by this explicit decision. It keeps both decoded structured evidence and received encoded result text at 16,384 bytes, preserves the original counting meaning and all fixture/control modes, and changes no process count, signal target policy, deadline/grace threshold, PTY setting, observation oracle or automatic retry policy. The sizing package covers all nine normal paths, all 22 fixed fault/control records and exact worker branches, with common, distinct and mixed coherent numeric templates, plus 1,128 permitted terminal-tail combinations. Largest sample totals are coordinator 5,557, supervisor 6,237, caller 2,653 and worker 715; positive remaining allowances are needed even to observe zero-byte EOF. These are sample arithmetic, not a proof that every possible same-width set of values compresses identically. Source-enforced budgets always apply; a future oversized transport remains a preserved failure.

Every accepted predeclared path has an empty undispatched buffer; the intentional partial-result path retains its complete first 256-character chunk. Unexpected transport failures preserve the caller's exact nonempty buffer in receipt storage. A supervisor's retained nonempty buffer is included in its serialized record; an unexpectedly oversized final record can itself stop at the fixed budget and remain an incomplete failed receipt. The protocol does not promise complete recovery of observations that never reached the caller, SIGKILL/disk-fault recovery or durable conversation resume.
