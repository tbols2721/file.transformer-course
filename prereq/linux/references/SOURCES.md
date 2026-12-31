# Primary sources and evidence

The lesson explanations, exercises, code, and synthetic inputs are authored for this course. Consult primary manuals for interface behavior and verify experiments on the recorded runtime. Sources do not replace the lesson's explanations or establish that a planned lab has run.

| Primary source | Role |
| --- | --- |
| [GNU Bash reference manual](https://www.gnu.org/software/bash/manual/html_node/index.html) | Parsing, expansion, arrays, execution, redirections, statuses, builtins, and shell options |
| Installed GNU Bash 5.2 manual and `help` builtin | Version-matched local evidence for the first lessons; some GNU web fetches timed out on 2026-10-04 |
| [GNU Coreutils manual](https://www.gnu.org/software/coreutils/manual/coreutils.html) | Interfaces of the external text/file utilities used by later labs |
| [GNU find filename output](https://www.gnu.org/software/findutils/manual/html_node/find_html/Unusual-Characters-in-File-Names.html) and [race discussion](https://www.gnu.org/software/findutils/manual/html_node/find_html/Race-Conditions-with-_002dprint-and-_002dprint0.html) | Exact filename framing versus the independent risk of namespace changes; checked through GNU search excerpts and installed findutils 4.9.0 manuals on 2026-10-04 after direct web fetches timed out |
| [GNU sort](https://www.gnu.org/software/coreutils/manual/html_node/sort-invocation.html) and [join options](https://www.gnu.org/software/coreutils/manual/html_node/General-options-in-join.html) | NUL records, comparator/equality choices, compatible join order, and failure status; local coreutils 9.4 executions and installed stat/find/sort manuals complement newer web documentation |
| [GNU awk field splitting](https://www.gnu.org/software/gawk/manual/html_node/Field-Splitting-Summary.html), [variable typing](https://www.gnu.org/software/gawk/manual/html_node/Variable-Typing.html), and [exit semantics](https://www.gnu.org/software/gawk/manual/html_node/Exit-Statement.html) | Fixed programs, literal data, narrow schemas, aggregation, and guarded END blocks in lesson 014 |
| [Linux manual pages](https://www.kernel.org/doc/man-pages/) | System-call and library contracts, errors, standards, and Linux-specific behavior |
| [System-call introduction](https://man7.org/linux/man-pages/man2/intro.2.html) | Difference between kernel entry points and C library wrappers; fetched 2026-10-04 |
| [GNU C Library manual](https://www.gnu.org/software/libc/manual/html_node/index.html) | Library interfaces for the planned C/Linux API track; introduction fetch timed out, so no unverified excerpt is used |
| [Linux kernel documentation](https://docs.kernel.org/) | Userspace APIs, kernel development, locking, testing, tracing, and architecture-specific material; index fetched 2026-10-04 |

Later stages will add exact subsystem/API source pages and version records as their implementations are delivered. Security exercises must cite a studied interface or specific disclosure when relevant, and distinguish an authored vulnerable fixture from a reproduction of a published vulnerability.
