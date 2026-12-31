# Fixed process-group and controlling-terminal laboratory

At the staged checkpoint (2026-10-04), the staged finite suite passed 36 groups (9 normal fixtures and 22 named fault/control records) in one source-bound execution. Its independent native/report review accepted that staged scope. The separately executed desktop receipt covers 2 routes, 6 panels and 24 controls; independent teaching/browser review accepted that staged scope. Those receipts did not establish relocated/canonical execution. Current canonical source, native, desktop and publication status is recorded in REPORT (not included in public edition). Read the full [lesson](../../lessons/08_job_control/016_process_groups_sessions_and_terminal_ownership.md) and [protocol](PROTOCOL.md) before controls or code. REPORT (not included in public edition) preserves actual staged observations and history.

## Mechanism before controls

A process tree records parents, process groups collect members, sessions contain groups, and a controlling terminal selects one group as foreground. Stop/run/exit state is separate. In the fixed example A1/A2 are siblings in A, B1 is their sibling in B, all in session S. Selecting foreground B changes neither parent edges nor membership.

Define g(p) as process p's PGID and F(T) as terminal T's foreground PGID. For processes in T's associated session, foreground means g(p)=F(T). ISIG plus an enabled/non-disabled VINTR matching input generates SIGINT for that foreground group. ICANON off does not by itself turn ISIG off. Default unblocked SIGTTIN stops a non-orphaned background group on controlling-tty read; TOSTOP determines the analogous selected ordinary-write behavior under default unblocked SIGTTOU. Background tcsetpgrp has a separate SIGTTOU rule.

**Worked prediction:** foreground A plus byte three and ISIG on targets A1/A2. Fresh ISIG-off control returns byte three as read data. **Exercise:** does continuing background B transfer the tty? **Solution:** no; verified foreground selection and SIGCONT are distinct operations. **Worked read trace:** READ announcement, actual SIGTTIN stop, transfer B, continue, X acknowledgement, terminal result collection. Stop is not exit and an announcement is not a returned byte.

Three declared desktop panels expose graph/foreground relations, interrupt interpretation and background access/stop transitions. They perform declared browser calculations only; additional signal policies are visibly synthetic documented cases. Actual fixed PTY traces are recorded separately in the staged report. The browser never executes a process or changes a terminal.

## Owned scope

Only authored modes/bytes and newly owned session/PTY/process handles. No caller-selected executable/fixture/tty/group target, everyday-terminal change, model API, network server, install or configuration change. A selected receipt path may be accepted by the checker only after strict validation. The fresh disposable supervisor alone may enable its process-local subreaper attribute. No arbitrary group cleanup signals.

Authored implementation is [session_fixture.py](session_fixture.py), [worker_fixture.py](worker_fixture.py), [contract.py](contract.py), [native tests](test_job_control.py), [receipt controls](test_receipt.py) and the [checker](../../tools/check_job_control.py). At the staged checkpoint (2026-10-04), the staged source09 and actual attempt02 native/report gate had cleared; relocated source/native and canonical desktop evidence were pending. Consult REPORT (not included in public edition) for current canonical status. The [protocol](PROTOCOL.md) declares handshakes, limits, positive observations, negative/fault controls, ownership and acceptance; its design and finite observed execution evidence have distinct scope.
