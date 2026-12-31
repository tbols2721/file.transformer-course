# Linux016 primary-source clauses

Checked 2026-10-04 for the approved bounded design. These references describe interfaces; they are not Linux016 execution evidence. Observed planning runtime: Linux `example-gpu-host`, kernel `7.0.0-1019-nvidia`, aarch64, Python `3.12.3`. Fetched Python 3.12 maintenance documentation currently identifies 3.12.15; fetched Linux man-pages identify 6.19. This paragraph records the planning checkpoint. Subsequent finite staged probes and independent review are described in REPORT (not included in public edition); they do not establish broad compatibility or relocated execution.

| Primary source | Clause used |
| --- | --- |
| [setsid.2.html](https://man7.org/linux/man-pages/man2/setsid.2.html) | New session/group, leader restriction, no initial controlling tty, fork/exec SID. |
| [setpgid.2.html](https://man7.org/linux/man-pages/man2/setpgid.2.html) | Same-session membership, zero argument conventions, EACCES after child exec, EPERM restrictions, PGID inheritance. |
| [credentials.7.html](https://man7.org/linux/man-pages/man7/credentials.7.html) | Tree/group/session distinction, controlling tty association, foreground signal targets and background access. |
| [TIOCSCTTY.2const.html](https://man7.org/linux/man-pages/man2/TIOCSCTTY.2const.html) | Session leader without controlling tty, acquisition arg0; explicitly exclude stealing arg1. |
| [tcgetpgrp.3.html](https://man7.org/linux/man-pages/man3/tcgetpgrp.3.html) | Controlling tty, nonempty same-session group, backgroundSIGTTOU except blocked/ignored, ENOTTY/EPERM. |
| [termios.3.html](https://man7.org/linux/man-pages/man3/termios.3.html) | ISIG / VINTR, ICANON/ECHO, TOSTOP/NOFLSH, VMIN/VTIME, explicit attributes. |
| [read.2.html](https://man7.org/linux/man-pages/man2/read.2.html) | Short read and background tty EIO when SIGTTIN blocked/ignored or group orphaned. |
| [waitpid.2.html](https://man7.org/linux/man-pages/man2/waitpid.2.html) | Stop/continue/termination waits, WNOWAIT, waitable-child and reaping boundary. |
| [pidfd_open.2.html](https://man7.org/linux/man-pages/man2/pidfd_open.2.html) | Handle identity, unreaped-child acquisition, default SIGCHLD / no competing reaper prerequisites. |
| [pidfd_send_signal.2.html](https://man7.org/linux/man-pages/man2/pidfd_send_signal.2.html) | Direct process signaling through pidfd. |
| [PR_SET_CHILD_SUBREAPER.2const.html](https://man7.org/linux/man-pages/man2/PR_SET_CHILD_SUBREAPER.2const.html) | Calling-process attribute, orphan descendant adoption and collection by nearest ancestor subreaper. |
| [subprocess.html](https://docs.python.org/3.12/library/subprocess.html#subprocess.Popen) | start_new_session calls setsid; process_group calls setpgid before exec (added in 3.11); close_fds/pass_fds; avoid preexec_fn. |
| [os.html](https://docs.python.org/3.12/library/os.html) | openpty, group/session/tty APIs, waitid/pidfd_open; attribute presence versus actual support. |
| [signal.html](https://docs.python.org/3.12/library/signal.html) | Main-thread handlers, dispositions/masks/pending state, pidfd_send_signal. |
| [pty.html](https://docs.python.org/3.12/library/pty.html) | Unix PTY and controlling-terminal helper behavior/platform limits. |
| [termios.html](https://docs.python.org/3.12/library/termios.html) | Attribute structure and get/set interfaces on explicit owned descriptors. |

## Additional contract reasoning

Signal generation at VINTR is separate from a member’s default, blocked or ignored delivery policy. Background read with SIGTTIN blocked/ignored produces EIO rather than a usable read. Background writes/foreground-control operations with SIGTTOU blocked/ignored may proceed under the documented policy; a model must not report an actual generated SIGTTOU merely because the unblocked default case would stop.

A controlling terminal is session-associated; opening an endpoint or passing isatty is insufficient. Only a newly allocated PTY and argument-zero TIOCSCTTY acquisition is proposed. `tcsetpgrp` targets a nonempty same-session group and has a SIGTTOU rule independent of the ordinary TOSTOP write rule.

The disposable subreaper is a process-local test safety component, not an enforcement boundary. pidfds identify individual processes; no pidfd is treated as a process-group identity handle. Exclusive wait ownership and immediate registration remain necessary. Ordinary exception cleanup and finite observations do not prove recovery after supervisor SIGKILL, hard realtime bounds, hostile containment or Bash compatibility.

The GNU Bash Job-Control-Basics and Job-Control-Builtins page fetches timed out on 2026-10-04. Those pages were not verified; full builtin semantics remain outside this increment. The accepted earlier shell/terminal/runner scopes were inspected directly and are preserved.

At this pre-native source checkpoint no Linux016 native fixtures had executed. There are no measured signal outcomes, cost/performance results or runtime compatibility claims in this source list.

## Owned direct-child metadata channel

Linux [proc_pid_stat](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html) defines PID, PPID, group, session, tty and start-time fields. [proc_tid_children](https://man7.org/linux/man-pages/man5/proc_tid_children.5.html) describes the direct-child list and concurrent-lifetime qualifications. Checked 2026-10-04. The proposed isolated supervisor uses only its own single-threaded direct-child channel with exclusive no-auto-reap ownership; metadata plus actual wait eligibility is checked before pinning an adopted child. No arbitrary process-tree inventory or signal destination is accepted. A pidfd for a live grandchild does not make it waitable by that supervisor before adoption.
