# SSH multiplexing, keepalives and owned cleanup

Source02 candidate. Prerequisites: [sessions](sessions_remote_commands_stdio.md), [configuration](client_configuration_proxyjump.md), [transfers](sftp_scp_rsync.md) and Linux015/016 reference/process ownership. Next: [book access and diagnosis](book_access_diagnostics.md), then NET-F. No master, socket, signal, deadline or cleanup action was executed.

## Objects and lifetime questions

A **master** owns one authenticated SSH transport plus a local **control socket** used to request shared sessions/forwarding. A **child session** can finish while the transport remains. ControlMaster=no can still attach to a selected existing master; it does not promise a fresh connection. ControlPath=none disables sharing. A control socket is an authority endpoint: use a privately owned directory and identities distinguishing host/user/port, or the supported%C equivalent, under a reviewed actual configuration.

**ControlPersist** determines selected idle reuse lifetime when combined with master operation. `no` is different from `yes` or0 (indefinite), and a positive time is an idle interval rather than a remote command deadline. **ServerAlive** probes concern an unresponsive SSH transport. **ConnectTimeout** concerns initial connection/exchange. An application total deadline, byte/framing bounds, cancellation and remote completion are separate supervisor contracts. A responsive transport can carry indefinitely slow work.

The multiplex control declares a privately owned background master with 60-second or indefinite persistence, registered attached clients and an idle interval. It supports attach, child completion, stop admission and exit actions. It excludes arbitrary initial-session/no-persist/fork races and does not delete files or send requests. An unsafe shared-writable path is refused. A stopped listener's exact later implementation timing is not universalized; collection/readback remains required.

## Worked cases

### SL-01 — Two sessions over one transport

A ready background master has two attached clients. One client closes normally: one remains, so the transport cannot be called collected. Closing the second can leave the master idle under Persist 60. A later attach before expiry reuses its host/user-authenticated transport; it does not create proof of a fresh handshake with changed config/key material.

| Ledger event | Attached clients | Remaining object |
| --- | ---: | --- |
|Before completion |2 |Master+two sessions |
|One completes |1 |Master+one session |
|Last completes |0 |Idle persistent master under model |
|Future attach before timeout |1 |Reused original transport |

Each process/descriptor can retain its own references. Removing a control pathname alone is not an owned master-exit request or proof sockets disappeared. Retain exact PID/socket/user/host/port and raw action status in a future lifecycle run.

### SL-02 — Idle expiration is not a work deadline

Declare no attached clients, Persist 60 and59 seconds idle: the model retains the master. At60 it expires under this selected background-idle contract. With an attached active client, the same elapsed value is not an idle interval; a slow remote operation can remain active. Indefinite persistence does not expire from this60-second comparison.

Now ServerAliveInterval15/CountMax3 provides an approximate unresponsive-transport probe scale45 seconds. It is not45 seconds from every operation start. ConnectTimeout covers connection/initial exchange, not the entire execution/response. A serving request needs its own supervised total lifetime and exact result/correlation; local timeout still leaves remote completion uncertain.

### SL-03 — Stop admission versus exit and partial failure

Hypothetical `ssh -S OWNED_CONTROL -O stop HOST` requests stopping new multiplex admission; `-O exit` requests termination. `-S` selects the owned control endpoint, and -O selects the control operation. Existing clients under the stop contract need separate collection. A failed control request cannot be relabeled successful because the pathname was removed afterward.

| Action | Intended object change | Actual evidence still required |
| --- | --- | --- |
|check |Inspect master availability |Raw control status/identity |
|stop |No new shared requests |Existing clients/transport retained state |
|exit |Owned master termination request |Child/socket collection/readback |
|Remove guessed path |No valid ownership proof |Can sever lookup while process survives |

Crash recovery may require externally destroying a disposable guest after collecting available evidence. No broad process-name kill or another session's control socket/agent operation belongs to this fixture.

### SL-04 — A standalone book tunnel has its own lifetime

Choose `-o ControlPath=none` for the book's -N -T forward. Even if an inherited configuration mentions a master, this explicitly disables sharing for that tunnel. Its terminal/process identity owns the forwarding lifetime instead of a possibly persistent shared transport. ControlMaster=no without this path setting would not establish that guarantee.

When the reader ends, close the owned tunnel; stop the owned book server only if this session started it. A preexisting server or other tunnel remains a different owner. Ctrl+C intent and process disappearance need actual collection/status under a future run; no success is inferred here. Browser notes and book files remain separate persistent objects, not deleted merely by closing a transport.

## Exercises and complete solutions

**P1:** Two clients, one finishes: master collected? **Solution:**no; one client and master remain. A child session exit is not a full reference-graph cleanup.

**P2:** Zero clients,60-second persistence, idle60: same as an active client at 60? **Solution:**no; only the declared idle master expires under that timer. Active work needs its own deadline.

**D1:** ControlMaster=no is taken as no reuse. **Solution:**a selected ready ControlPath can still reuse. ControlPath=none disables sharing in the standalone recipe; inspect actual effective config/owner for a real session.

**D2:** A failed exit request is hidden by successful unlink. **Solution:**unlink changes lookup state, not necessarily master/process/reference lifetime. Preserve the action failure and independently collect/read back exact owned actors.

**G1:** Design a private control identity. **Solution:**bind owned directory/user, host/port/account uniqueness and trusted master source/configuration; register clients and authority for every control action. Avoid accidental reuse across destinations or another session's socket.

**G2:** Design deadlines and cleanup for a transferred/serving response. **Solution:**separate connection, probe, inactivity, total operation and cleanup bounds; retain partials and unknown remote completion. Stop admission, collect owned requesters/channels/master/server in dependency order and preserve first plus secondary failures.

## Checkpoint

Draw master/child/control/reference ownership, derive59/60-second idle outcomes and explain why keepalive is not an application deadline. [ssh](https://man.openbsd.org/ssh.1) and [ssh_config](https://man.openbsd.org/ssh_config.5) define selected operations. The finite control models a declared ledger, not actual OpenSSH races or host cleanup.
