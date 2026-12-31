# Linux015 primary contract checks

Checked 2026-10-04, Linux Codex CLI on verified `example-gpu-host`. Actual installed
Python 3.12.3/Bash 5.2.21/Linux 7.0.0-1019-nvidia/aarch64 are recorded by the checker;
web Python 3.12 documentation currently identifies maintenance 3.12.15. Documentation
availability/platform qualifiers do not establish observations on another runtime.

- [Linux open(2)](https://man7.org/linux/man-pages/man2/open.2.html): DESCRIPTION
  and Open file descriptions; table indices, new descriptions, offset/status
  sharing and pathname changes after open.
- [Linux dup(2)](https://man7.org/linux/man-pages/man2/dup.2.html): DESCRIPTION;
  duplicate offset/status sharing; descriptor flag independence; raw syscall
  duplicate close-on-exec default differs from Python wrapper default.
- [Linux close(2)](https://man7.org/linux/man-pages/man2/close.2.html): CAVEATS;
  Linux releases descriptor numbers before late close errors. No blind retry
  after release; attempt remaining owned closes and preserve the failure.
- [Linux fork(2)](https://man7.org/linux/man-pages/man2/fork.2.html): copied table
  entries share descriptions; child and parent return values. This is a
  single-threaded lab; not a design for arbitrary Python fork from threaded code.
- [Linux execve(2)](https://man7.org/linux/man-pages/man2/execve.2.html): successful
  image replacement, descriptors remain except close-on-exec. Only the descriptor
  clause is taught; the complete privilege/signal/process-attribute contract is
  larger and not tested here.
- [Linux fcntl(2)](https://man7.org/linux/man-pages/man2/fcntl.2.html): descriptor
  flags vs description status flags, F_GETFL/F_SETFL and duplicate operations.
- [Linux pipe(7)](https://man7.org/linux/man-pages/man7/pipe.7.html): I/O semantics;
  positive reads on empty pipes, nonblocking would-block, EOF after all writer
  references close; buffered bytes remain readable. No pipe-capacity claim used.
- [Python 3.12 os](https://docs.python.org/3.12/library/os.html#file-descriptor-operations):
  os.open/dup/read/write/lseek/pipe/set_blocking; new Python descriptors
  noninheritable; pure fork distinguished from Unix exec closure.
- [Python 3.12 subprocess.Popen](https://docs.python.org/3.12/library/subprocess.html#subprocess.Popen):
  POSIX close_fds and pass_fds. Only fixed child argv, explicit environment and
  explicit descriptors used. No shell-string parsing or preexec_fn.
- Installed GNU source `/usr/share/doc/bash/bashref.html`, sections 3.6/3.6.8:
  redirection order, allocated descriptor and explicit close. Online
  [GNU redirections](https://www.gnu.org/software/bash/manual/html_node/Redirections.html)
  fetch failed; the installed primary manual was read as fallback. No web-fetch
  failure was turned into evidence of a missing Bash feature.

The laboratory reads fixed owned bytes and child protocol acknowledgements. It
neither queries credentials nor installs anything, opens a network listener,
changes host configuration or executes arbitrary supplied commands.
