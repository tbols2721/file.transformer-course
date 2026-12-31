# Linux engineering course map

**Status:** complete destination, partial implementation. Stages after the first Bash block are planned unless the [status](BUILD_STATUS.md) names delivered evidence. Bash has priority throughout: first as a language, then as the operational interface connecting programs, machines, and investigations.

Every stage contains instruction, worked failures, exercises and solutions, an implementation project, an operational drill, and a closed-book design/debugging gate. Concepts are cumulative; later tools do not excuse an untaught foundation.

## Initial implemented sequence

| Lesson | Focus |
| --- | --- |
| [001](lessons/01_bash/001_shell_commands_and_argument_vectors.md) | Commands, argv, environment, and execution boundaries |
| [002](lessons/01_bash/002_quoting_expansion_and_data_boundaries.md) | Quoting, expansion, arrays, filenames, and data versus source |
| [003](lessons/01_bash/003_status_tests_and_control_flow.md) | Status, predicates, arithmetic validation, branching, and loops |
| [004](lessons/01_bash/004_pipelines_redirections_and_process_state.md) | Pipes, descriptors, redirection order, and process state |
| [005](lessons/01_bash/005_functions_arrays_and_interfaces.md) | Functions, arrays, scope, output/status contracts, and options |
| [006](lessons/01_bash/006_robust_scripts_and_failure_design.md) | Explicit failure policy, traps, ownership, and checked publication |
| [007](lessons/02_build_shell/007_building_a_small_shell.md) | Build a lexer, parser, and real foreground pipeline executor |
| [008](lessons/03_build_terminal/008_building_a_pty_terminal.md) | Build a PTY connection, screen interpreter, and interactive frontend |
| [009](lessons/04_bash_data/009_parameter_expansion_and_patterns.md) | Setness, defaults, slicing, literal/pattern boundaries, regex, and optional argv |
| [010](lessons/04_bash_data/010_records_bytes_and_argument_parsing.md) | Byte/text records, NUL framing, read/mapfile, capture status, and option contracts |
| [011](lessons/05_processes/011_traps_signals_and_child_ownership.md) | Traps, signal semantics, child identity, writer ownership, and cooperative shutdown |
| [012](lessons/05_processes/012_waiting_and_bounded_concurrency.md) | Exact wait, wait -n limits, interrupted waits, and a bounded launch-order queue |
| [013](lessons/06_files/013_paths_traversal_and_race_windows.md) | Filename bytes, checked traversal, links, metadata, and deterministic lookup races |
| [014](lessons/06_files/014_text_processing_and_relational_streams.md) | Grep/sed/AWK languages, schema validation, sort/uniq/join, and report publication |
| [015](lessons/07_descriptors/015_descriptor_references_and_exec_inheritance.md) | Descriptor entries/open-file descriptions, shared offsets, fork/exec inheritance and pipe EOF |
| [016](lessons/08_job_control/016_process_groups_sessions_and_terminal_ownership.md) | Process groups, sessions, terminal ownership and line-discipline conditions |


The shell and terminal projects use Python prerequisites linked in their lessons. Their initial implementations teach the machinery now; full Bash compatibility, job control, a C port, and richer terminal rendering remain explicit later deliverables.

## 1. Bash execution and language foundations

The first block develops six lessons: commands and argument vectors; quoting and expansion; status and control flow; pipelines and descriptor redirection; functions and arrays; robust script contracts and failure handling. Learn source versus data, shell versus executable, environment inheritance, builtin state, subshells, line versus byte boundaries, status capture, and ownership of resources.

**Project:** a strict record-audit CLI, tested against spaces, empty fields, shell metacharacters, malformed records, size limits, and interrupted assumptions. **Gate:** predict actual arguments, descriptor destinations, parent state, stdout/stderr, and status before running an unfamiliar short script. Repair a defect without changing its intended interface.

## 2. Deep Bash and command-line program design

Develop advanced parameter expansion, arrays and associative arrays, `getopts`, configuration precedence, locale and Unicode boundaries, byte/NUL protocols, `read`/`mapfile`, functions and dynamic scope, namerefs, readonly contracts, arithmetic limits, regular expressions, glob options, traps, `set -e` contexts, command/process substitution, and startup modes. Separate Bash extensions from POSIX shell. Explain reserved words, builtins, functions, aliases, command lookup, hashing, and execution environments.

Lessons 009–010 now implement the parameter/pattern and record/argument-parsing portions with twenty exact examples and thirty worked exercises. The larger library, configuration, advanced scope, portability, and completion projects in this stage remain to build.

**Projects:** reusable argument parser; stable machine-readable CLI; Bash library with a public API; completion and interactive configuration in an isolated HOME. **Gate:** specify and test a contract across Bash versions, including expected failures and portability decisions.

## 3. Text, records, files, and safe traversal

Teach streams and record framing, `grep`, `sed`, `awk`, sort/join/comm, encodings, regex engines, escaping across interpreters, CSV/JSON limitations, NUL-delimited traversal, `find`, `xargs`, filename bytes, symlinks, hard links, permissions, ACLs, timestamps, atomic rename, and race windows. Explain why a pathname can change meaning between inspection and use.

Lessons 013–014 implement 26 exact examples and 36 worked exercises, with a [read-only inventory lab](labs/02_inventory/README.md) and additional schema/association contract checks. The inventory preserves filename bytes and checks producer completion while explicitly remaining a sequence of observations rather than a snapshot. Broader `xargs`/`comm` work, encodings, permissions/ACLs, rich format parsing, and the journaled batch transformer remain outstanding.

**Projects:** log-analysis pipeline with a schema; safe manifest builder; batch transformer with dry run, change journal, and rollback. **Gate:** handle spaces, newlines, leading hyphens, empty input, concurrent mutation, and failed writes without silently losing records.

## 4. Processes, sessions, signals, and job control

Study fork/exec/wait, process trees, zombies and reaping, signals and masks, foreground/background groups, sessions, controlling terminals, `jobs`, `fg`, `bg`, `wait`, pipeline status, pipe capacity, EOF, SIGPIPE, and cancellation. Separate shell job tables from kernel process state and explain PID reuse.

Lessons 011–012 now deliver nineteen exact examples and thirty solved exercises for traps, child/descriptor ownership, wait status, and a conservative bounded queue. Full job control, general cancellation-safe supervision, and richer scheduling remain to build.

**Projects:** bounded parallel task runner; cancellation-safe process supervisor; reproducible deadlock and pipe-EOF investigations. **Gate:** identify every live child and descriptor owner, recover after failure, and explain why signaling one PID may not stop a job.

## 5. Build your own shell

Start with an explicitly limited shell in Python to inspect tokenization, grammar, syntax trees, argv construction, builtin state, pipeline descriptor wiring, launch failure, exit status, and reaping. Add redirection and signal handling with tests. Then implement the core in C, using Linux APIs directly. Extend through environment and variable expansion, globbing, subshells, job control, history, and line editing. Compare each feature against a declared subset of Bash behavior; unsupported syntax must be rejected or documented precisely.

**Projects:** educational shell; C shell; differential behavior suite against Bash for the supported grammar. **Gate:** demonstrate EOF propagation, parent-only `cd`, coherent failed-launch cleanup, and foreground process-group ownership. A lexer is not a complete shell and a passing happy path is not job-control support.

## 6. Build your own terminal

Distinguish the shell from the emulator, terminal device, pseudo-terminal pair, line discipline, session, and controlling terminal. Study canonical/raw modes, echo, special characters, ioctl, window sizes, SIGWINCH, UTF-8 decoding, cursor motion, scrolling, erase operations, attributes, key encoding, alternate screens, and rendering. Start with a PTY-backed character-grid emulator with a declared escape-sequence subset; develop an interactive frontend and then a graphical renderer.

**Projects:** observable PTY experiment; small terminal emulator; shell-inside-terminal integration; escape parser fuzzing and resize/restore tests. **Gate:** trace a keystroke to input bytes and a program write to displayed cells. Explain every transformation and test parser limits. Do not treat arbitrary child output as shell source or assume a terminal is an execution sandbox.

## 7. C, compilation, machine representation, and debugging

Cover C types and conversions, arrays/pointers, lifetime and ownership, storage duration, structures, alignment, linkage, compilation/linking, headers, build systems, undefined behavior, error handling, allocation, integer overflow, sanitizers, unit/property tests, GDB, ELF, relocation, dynamic loading, and AArch64 calling conventions/assembly. Compare to Python memory/object semantics.

**Projects:** dynamic byte buffer, binary record parser, allocator experiments, a small library and CLI, C reimplementation of the shell core. **Gate:** diagnose use-after-free, bounds errors, ownership mistakes, and ABI mismatches using source, debugger, disassembly, and a reproducible failing input.

## 8. Linux system-call and library interfaces

Teach syscall versus libc wrapper, errno, feature macros, short I/O, EINTR, descriptor flags, open-file descriptions, `openat`, `dup`, `fcntl`, `stat`, directory traversal, mmap, pipes, FIFOs, Unix sockets, signals, timers, clocks, process creation, exec variants, wait APIs, credentials, and resource limits.

**Projects:** robust copy utility, atomic file replacement, descriptor-passing service, event-driven command runner. **Gate:** prove the partial-I/O loop invariant, identify inheritance across fork/exec, and validate cleanup on each failure edge. Test path races on a disposable tree.

## 9. Concurrency and asynchronous I/O

Develop threads, mutexes, condition variables, atomics and memory ordering, futex concepts, lock ordering, deadlock/livelock, cancellation, eventfd/signalfd/timerfd, select/poll/epoll, edge versus level triggers, bounded queues, backpressure, and io_uring with explicit kernel/version prerequisites.

**Projects:** thread pool, event loop, concurrent server, deterministic race reproduction. **Gate:** explain ownership and synchronization for every shared object; demonstrate shutdown, overload behavior, and race-test coverage rather than relying on one successful run.

## 10. Networking from packets to applications

Teach binary addressing, subnet arithmetic, Ethernet/ARP/NDP, routing, IPv4/IPv6, ICMP, UDP, TCP states and flow/congestion control, DNS, DHCP, sockets, byte order, framing, TLS identity, HTTP, proxies, connection pools, MTU, loss, latency, retransmission, and packet capture. Derive queueing and throughput relationships with explicit assumptions.

**Projects:** C TCP/UDP clients and servers, application protocol, DNS diagnostic tool, isolated namespace routing lab. **Gate:** explain a connection failure from application calls through sockets, routes, neighbor state, packets, and responses. Separate listening, reachability, transport success, TLS validation, and application correctness.

## 11. Network operations and security

Develop policy routing, bridges, VLANs, tunnels, nftables, connection tracking, NAT, network namespaces, DHCP/DNS administration, load balancing, VPN concepts, observability, and reversible firewall deployment. Teach control plane versus data plane and configuration versus effective rules.

**Projects:** isolated multi-host lab topology, firewall policy tests, failure injection and recovery. **Gate:** validate both allowed and denied paths with packet-level evidence and retain console recovery when changing remote access rules.

## 12. Filesystems, storage, boot, and machine lifecycle

Cover VFS, dentries/inodes, mounts, filesystem formats, page cache, writeback, durability and fsync, journaling, partitions, block devices, LVM/RAID, encryption, quotas, snapshots, backup restoration, bootloader/initramfs, firmware, init, device management, and package provenance. Use image files and disposable VMs for destructive experiments.

**Projects:** filesystem image lab, crash-consistent record store, boot diagnosis, backup-and-restore drill. **Gate:** distinguish a successful write from durable data, prove restore usability, and explain failure domains rather than equating RAID with backup.

## 13. Services and reliable operations

Teach systemd unit semantics, dependency versus ordering, environment and credentials, sockets/timers, journals, rotation, cgroups, limits, configuration management, release artifacts, least-privilege service identities, readiness/liveness, transactional deployment, rollback, and incident communication.

**Projects:** managed service, Bash deploy/rollback tool, capacity and recovery runbook, fault-injected incident. **Gate:** recover a service from source/configuration and backups; identify the causal evidence for a fix and preserve unrelated state.

## 14. Kernel architecture and development

Study syscall entry, tasks, scheduling, virtual memory/page tables, faults, reclaim, VFS, block and network stacks, interrupts, deferred work, synchronization, RCU concepts, modules, drivers, userspace ABI stability, kernel builds, tests, patch workflow, and upstream review. Start with source reading and a disposable virtual machine.

**Projects:** build and boot a kernel in a VM; instrument a syscall path; small device or module; regression bisect. **Gate:** locate enforcement and lifetime rules in code, reproduce a fault, and test a patch without experimenting on the everyday host's running kernel.

## 15. Observability and performance engineering

Develop strace, perf, sampling versus tracing, profiling overhead, flame graphs, eBPF concepts and verifier boundaries, hardware counters, CPU/cache/NUMA locality, memory pressure, disk/network queues, latency distributions, controlled benchmarking, and capacity models.

**Projects:** diagnose a slow pipeline/server; design and test competing optimization hypotheses; publish raw measurements and uncertainty. **Gate:** distinguish CPU saturation, waiting, contention, bandwidth, and measurement artifacts with controls and repeatable workloads.

## 16. Isolation and defensive architecture

Teach user/group credentials, DAC/ACLs, capabilities, privilege transitions, namespaces, cgroups, seccomp, LSMs, containers, virtual machines, supply-chain trust, secret lifetimes, audit trails, threat modeling, TCB, and policy verification. Distinguish capability discovery from allowed operations and runtime enforcement.

**Projects:** hardened service, process sandbox, container design review, explicit escape-resistance tests within an owned lab. **Gate:** demonstrate which component denies each operation and what remains trusted; preserve evidence when a policy is unavailable rather than silently disabling it.

## 17. Offensive analysis connected to repair

Study shell/argument injection, path traversal and symlink races, unsafe temporary files, environment/PATH influence, authorization mistakes, protocol/parser bugs, memory corruption, integer defects, ELF mitigations, and local privilege-boundary analysis using authored vulnerable targets. Build inputs that reproduce defects, trace the data path and authority, write fixes, and test both exploit rejection and preserved legitimate behavior.

**Projects:** vulnerable/repaired Bash and C pairs, parser fuzzing, memory-safety diagnosis in a debugger, isolated service assessment with a written scope. **Gate:** show a specific reachable effect with controls, identify limitations and counterevidence, and validate remediation. Real credentials, unrelated hosts, and the daily workstation are outside these lab targets.

## 18. Detection, incident response, and forensics

Develop baseline collection, log trust and gaps, process/network/file evidence, detection engineering, event correlation, timeline reconstruction, containment tradeoffs, persistence analysis in disposable images, triage, recovery, and post-incident improvements. Teach tamper resistance and the difference between an indicator and proof.

**Projects:** detect authored lab attacks, investigate a staged service incident, restore and validate operation. **Gate:** state what the evidence supports, preserve chain of custody for the exercise, and distinguish detection success from prevention or complete visibility.

## 19. Distributed systems and platform design

Teach failure models, retries/timeouts, idempotency, leases, clocks, consistency, replication, leader election concepts, scheduling, orchestration, service discovery, storage boundaries, observability, infrastructure-as-code, CI/CD, fleet changes, and budget control.

**Projects:** small job service, durable queue, reproducible multi-node lab, deployment pipeline. **Gate:** defend the design under partial failure, duplicate delivery, node loss, resource exhaustion, and upgrade/rollback. Connect algorithms to measured operational behavior.

## 20. Integrated engineering portfolio

Build and operate a service written in C with a Bash operational CLI, meaningful protocol, tests, profiling evidence, secure deployment, recovery process, and documented architecture. Use your own shell/terminal to investigate its behavior. Conduct a scoped security review, fix reproduced defects, and publish evidence for functional and nonfunctional requirements.

The [coding-agent harness course](../harness/COURSE_MAP.md) applies the same engineering standards to Python and LLM tools: explicit execution boundaries, process ownership, reliable recovery, and evaluation. The [mathematics/AI curriculum](../COURSE_MAP.md) supplies the numerical and modeling foundations. The capstone requires independent explanation and defense; automated course checks alone do not establish mastery.

The [descriptor laboratory](labs/03_descriptors/README.md) has accepted fixed owned-file/direct-child/pipe observations, relocated source-bound checks and independently accepted canonical desktop controls/source/navigation. At the Linux015 publication checkpoint, fifteen Linux lessons were delivered. This does not complete C wrappers, short-I/O loops, descriptor passing, job control, supervision or confinement.

## Accepted process-group and terminal-ownership lesson

[016 process groups, sessions and terminal ownership](lessons/08_job_control/016_process_groups_sessions_and_terminal_ownership.md) adds complete worked examples, fifteen exercises and reasoned solutions, and topic-specific browser controls. Its [owned fixtures](labs/04_job_control/README.md), [protocol](labs/04_job_control/PROTOCOL.md) and report (not included in public edition) have separately accepted relocated native and canonical desktop evidence (not included in public edition). Predict which group owns the terminal and which condition generates a signal before changing a control. Full shell job control and general supervision remain outside this fixed-fixture increment.
