# Linux course construction status

Updated 2026-10-04. Workspace: `/home/learner/file.oai/linux`. **In progress.**

## Required destination

The user's additive request is a full Linux course covering Bash, networking, the kernel, C, the Linux API, system construction, operation, design, defensive engineering, and offensive analysis. Bash has first priority. Building an educational shell and terminal is also explicit scope. The complete [course map](COURSE_MAP.md) retains these requirements. The mathematics/Python/AI and coding-agent harness tracks remain active alongside this one; see workspace scope (not included in public edition).

## Initial implemented material

Sixteen lessons now teach the first Bash block, construction of a small shell and terminal, and deeper Bash data handling. Six initial Bash lessons contain 71 worked exercises; shell lesson 007 adds fifteen and terminal lesson 008 adds twelve. Lessons [009](lessons/04_bash_data/009_parameter_expansion_and_patterns.md) and [010](lessons/04_bash_data/010_records_bytes_and_argument_parsing.md) add thirty worked exercises on parameter/pattern semantics, byte/text framing, and option contracts. Lessons [011](lessons/05_processes/011_traps_signals_and_child_ownership.md) and [012](lessons/05_processes/012_waiting_and_bounded_concurrency.md) add thirty solved exercises on traps, signals, child/descriptor ownership, waiting, and a bounded queue. Across the lesson files, 130 standalone Bash examples have reviewed exact outputs. Each executes in a fresh empty directory and controlled environment under GNU Bash 5.2.21. Temporary directories are not an execution sandbox.

The [record-audit CLI](labs/01_bash/README.md) implements a bounded ASCII record protocol, streaming validation, explicit failure statuses, and publication only after parser and producer success. Its independent contract checks include malformed and hostile input, maximum sizes, literal filenames, an unsafe arithmetic control, producer failure, and output failure. The lab report (not included in public edition) and actual record (not included in this public edition) specify the exact checked interpreter and source hashes. A twelve-problem assessment and worked solutions accompany the Bash block.

The [read-only inventory lab](labs/02_inventory/README.md) preserves exact filename bytes and emits NUL-framed path/size/device/inode observations only after checked traversal, sorting, validation, and metadata collection. Twenty-five contract tests cover unusual filenames, links, output separation, failed producer prefixes, metadata faults, acceptance limits, and actual output failure. A broken find-status control is rejected. A deterministic regular-file replacement is intentionally accepted as a later observation, exposing the no-snapshot limit. Its report (not included in public edition) and evidence (not included in this public edition) retain source/runtime coverage; cancellation-safe supervision, hostile-directory containment, and atomic/durable publication are not claimed.

The [mini-shell](projects/01_mini_shell/README.md) has an explicit limited lexer/grammar, direct argv execution, pipelines, cd/exit state, status collection, and owned-child cleanup. Its report (not included in public edition) and source-hashed record identify the exact tests. Independent review found a SIGINT race between spawn and child registration; the corrected implementation and synchronized regression are recorded there. Full Bash expansion, redirection, job control, descendant supervision, and a C port remain future work.

The [terminal](projects/02_terminal/README.md) has an actual PTY backend, bounded ASCII screen parser, snapshot output, and interactive curses frontend. Twenty tests exercise grids, fragmented controls, malformed/oversized input, actual PTY/session properties, deadlines and cleanup, keyboard input, Ctrl-C, local Ctrl-], external SIGTERM, and terminal restoration. Separate shell-inside-terminal evidence (not included in this public edition) checks the combined interactive session. Full VT/Unicode compatibility, graphical rendering, all live-resize behavior, and separate job-control groups remain unverified or unimplemented.

## Verification and independent review

Run these commands from the workspace root:

```console
python3 linux/tools/check_course.py
python3 linux/tools/test_course_checker.py
python3 linux/tools/check_bash_lab.py --check
python3 linux/tools/check_bash_data.py --check
python3 linux/tools/check_bash_files.py --check
python3 linux/labs/02_inventory/verify.py --check
python3 linux/projects/01_mini_shell/verify.py --check
python3 linux/projects/02_terminal/verify.py --check
```

The course checker validates exact lesson inventory and declared Bash-example counts, required files/headings, local links, syntax, stdout, stderr, and exit status. Twenty-four disposable-copy tests confirm rejection of missing/relabelled examples, malformed fences, missing artifacts/sections, invalid manifests, incorrect output/status, and an example timeout with a child process. Copies preserve cross-course links without modifying original files. The checker is for trusted authored examples, not untrusted code containment.

Separate agents reviewed Bash semantics and worked answers, lab contracts and assessment solutions, shell process/grammar behavior, terminal parser/lifetime behavior, and teaching clarity. Review produced real corrections and regression tests; agreement is not treated as a universal proof. Saved runtime/source checks must be replayed using their documented interpreter. A mismatch must be diagnosed before replacing evidence.

Lessons 009–010 received independent review of all thirty solutions and execution of all twenty examples. A separate [parser contract checker](tools/check_bash_data.py) extracts the taught functions and exercises twenty-two additional short/long parser cases, including empty/duplicate values, stop boundaries, source-looking strings, exact stdout/stderr/status, and absence of created files. Its saved evidence (not included in public edition) replays from an external directory and hashes both lesson 010 and the checker. This remains trusted course-code execution, not an untrusted-code sandbox.

Lessons 011–012 received independent review of all thirty solutions and execution of all nineteen examples. Twenty additional fresh runs checked the synchronized interrupted-wait example. The bounded queue uses exact waits in launch order; its stated head-of-line underutilization and lack of arbitrary-task cancellation are retained.

Lessons [013](lessons/06_files/013_paths_traversal_and_race_windows.md) and [014](lessons/06_files/014_text_processing_and_relational_streams.md) add 36 solved exercises and 26 freshly executed exact Bash examples on traversal, identity/race boundaries, text records, sorting, validated joins, and staged reports. The coordinating agent independently reviewed the worked solutions and selected mechanisms. An additional [report checker](tools/check_bash_files.py) extracts lesson 014's actual final AWK/sort/join function and tests 32 separately specified schema, arithmetic, association, and publication cases, including preserved previous output after rejection. A deliberately removed duplicate-account check is detected. Its evidence (not included in public edition) binds the run to lesson/checker sources. Parent technical/teaching review examined the inventory byte/status/race contracts; a separate execution review is pending the final freeze.

Recovered prior-thread review records dated 2026-10-04 at 14:44 UTC identify the lesson 013 and 014 authors (`01a1070f-8b03-7213-9542-81d1b038f928` and `01a1070f-6e72-7d62-addf-34b1f0784421`) independently checking each other's 18 solutions and 12/14 exact examples. The lesson 014 review also ran fifteen schema/association probes and prompted explicit account-table grammar. The resumed run re-executed all 130 course examples and added the independently specified persistent contract suites above. These overlapping reviews support the delivered block, not the full course's completion.

Daybreak Blue account access and the model alias were confirmed, but the separate read-only CLI review failed during app-server initialization with a read-only filesystem error. No Daybreak review is claimed. The existing agents performed the reviews described above.

## Remaining work

The delivered Bash blocks are only the beginning of the priority track. Reusable Bash libraries and configuration interfaces, broader text/encoding/format handling, `xargs`/`comm`, permissions/ACLs, descriptor-constrained filesystem access, journaled transformations, broader concurrency and signal supervision, full job control, tracing, deployment/recovery transactions, and operating automation still need deeper lessons and projects. C, Linux APIs, networking, storage, services, kernel development, performance, isolation, offensive/defensive security, incident response, distributed systems, and the integrated portfolio retain every deliverable and gate in the map. No course check proves learner mastery or completes those stages.

## Accepted Linux015 descriptor references

[015](lessons/07_descriptors/015_descriptor_references_and_exec_inheritance.md) and its 15 reasoned solutions connect descriptor-table entries to open-file descriptions, shared offsets/status flags, entry-local flags, fork/exec and buffered-pipe EOF eligibility. Relocated 24 native tests, strict exact replay and 12 JavaScript calculation tests passed in the actual relocation receipt (local/historical artifact omitted). Independent canonical desktop acceptance (not included in public edition) binds two routes, six panel instances, 26 native controls, exact native comparisons and the actual contents/014→015/lab/protocol/report/return journey. The separate 29-route systems regression (not included in public edition) covers all 42 panels, 182 controls and 56 complete source copies. Earlier failed browser fixtures and staged/native records remain preserved. This does not complete job control, supervision, confinement or the full Linux track. No accepted shell source or provider API was changed.

## Accepted Linux016 process groups and terminal ownership

[016](lessons/08_job_control/016_process_groups_sessions_and_terminal_ownership.md) connects process groups and sessions to foreground terminal ownership, line-discipline signal generation and background read/write conditions. Fifteen worked exercises and solutions link those relationships to the [owned job-control fixtures](labs/04_job_control/README.md). The relocated record (local/historical artifact omitted) passes its fixed 36 groups under the same system Python 3.12.3 used in the staged run. Independent combined desktop acceptance (not included in public edition) binds two routes, six panel instances and 24 completed controls, plus the separately completed report/Back/index navigation suffix. The first fixture's strict two-H1 report-locator failure remains preserved; it did not invalidate its completed control/source phases. The accepted historical report body stays intact. No repeated native/control sweep or fresh generic31-route claim is made. This is scoped teaching and owned-fixture evidence, not a complete job-control shell, general supervisor or full Linux-course acceptance.

## Networking browser publication — 2026-10-06

Read the [networking learning path](../linux/networking/README.md) from address bits and request/reply routes through sockets, DNS/DHCP/TLS, SSH sessions and forwarding, kernel policy/NAT, virtual networks, tunnel capacity and diagnosis. Its 10 separately numbered units and 7 complete SSH readings retain 166 worked cases and 147 solved exercises, plus the historical 12/24 companion. Twenty-six bounded mechanisms are reused in 36 reading placements; predictions and calculations send no packets or operate a host. Model/control code and all complete readings are linked. The two guest SSH/routing protocols remain future specifications, not observed network labs. Start at [address bits and prefixes](../linux/networking/units/01_address_bits_and_prefixes.md).
