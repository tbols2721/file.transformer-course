# Linux engineering and systems programming

Build, explain, operate, debug, secure, and improve Linux systems. **Bash is the first and deepest entry track.** The destination includes networking, C, the Linux programming interface, kernel internals, storage, performance, distributed operations, defensive engineering, and offensive analysis in controlled labs.

Start with [START_HERE.md](START_HERE.md). The [course map](COURSE_MAP.md) defines the entire destination and assessment gates; [BUILD_STATUS.md](BUILD_STATUS.md) distinguishes implemented material from planned work. This is a course under construction. A topic appearing in the map does not mean its lessons or experiments have been delivered.

Every concept is taught through a mental model, precise vocabulary, a worked example, a failure case, an exercise, and an explanation of the result. Progress means you can predict, build, break, diagnose, repair, and defend a design—not just recognize commands. Experienced engineers can use the closed-book gates to locate gaps before taking the full sequence.

## Study and execution

Run the authored examples in a disposable working directory. The first Bash lessons use no root privileges, network connection, service changes, or packages to install. Their checker executes each Bash example in a fresh temporary directory with controlled environment variables and compares exact output. A temporary directory and clean environment are **not** a security sandbox: only the inspected course examples belong in that checker.

From the workspace root:

```console
python3 linux/tools/check_course.py
bash linux/labs/01_bash/record_audit.sh --help
python3 linux/tools/check_bash_lab.py --check
python3 linux/tools/check_bash_data.py --check
python3 linux/tools/check_bash_files.py --check
python3 linux/labs/02_inventory/verify.py --check
python3 linux/projects/01_mini_shell/verify.py --check
python3 linux/projects/02_terminal/verify.py --check
```

The first build targets GNU Bash 5.2 on Linux. POSIX shell portability, different Bash versions, distribution differences, and AArch64 versus x86-64 behavior are taught explicitly where relevant. The environment record (not included in public edition) identifies the checked host and execution surface.

## Course materials

| Location | Purpose |
| --- | --- |
| [Bash lessons](lessons/01_bash) | Shell execution, arguments, expansion, statuses, descriptors, functions, and robust scripts |
| [Deeper Bash data handling](lessons/04_bash_data/009_parameter_expansion_and_patterns.md) | Parameter/pattern semantics, followed by record framing and short/long argument parsing |
| [Signals and child ownership](lessons/05_processes/011_traps_signals_and_child_ownership.md) | Traps, writer ownership, wait status, and a bounded concurrency queue |
| [Paths and text processing](lessons/06_files/013_paths_traversal_and_race_windows.md) | Byte-preserving traversal, links/races, then grep/sed/AWK and validated relational reports |
| [Read-only inventory lab](labs/02_inventory/README.md) | NUL-framed path and metadata observations with checked stage failures and explicit race limits |
| [Traversal and file identities](lessons/06_files/013_paths_traversal_and_race_windows.md) | NUL framing, checked producers, symlinks/hardlinks, and race limits |
| [Text processing and joins](lessons/06_files/014_text_processing_and_relational_streams.md) | Validated text pipelines, sort/uniq/join, and report publication |
| [First Bash lab](labs/01_bash/README.md) | A tested record-audit CLI with a strict input contract and hostile-input regression cases |
| [Build your own shell](lessons/02_build_shell/007_building_a_small_shell.md) | Lexer, parser, real pipelines, builtin state, EOF, status, and child ownership |
| [Build your own terminal](lessons/03_build_terminal/008_building_a_pty_terminal.md) | PTYs, line discipline, screen parsing, keyboard input, signals, and restoration |
| [Bash assessment](assessments/01_bash.md) | Explanation, prediction, construction, and debugging without copying answers |
| [Worked assessment solutions](assessments/01_bash_solutions.md) | Reasoning and remediation, not just expected output |
| [Teaching standard](references/TEACHING_STANDARD.md) | Required depth and evidence for every stage |
| [Sources](references/SOURCES.md) | Primary manuals and version-specific evidence |

The [math/Python and AI research course](../README.md) continues alongside this course. Its C, memory, and assembly prerequisites will link to this deeper Linux track as those modules are delivered. Neither course replaces the other's outstanding requirements.

The [Linux015 descriptor lesson](lessons/07_descriptors/015_descriptor_references_and_exec_inheritance.md) and [owned laboratory](labs/03_descriptors/README.md) connect entry/reference graphs to actual shared-offset and exec/pipe observations. Native evidence and canonical desktop controls/navigation are independently accepted.

## Networking browser publication — 2026-10-06

Read the [networking learning path](../linux/networking/README.md) from address bits and request/reply routes through sockets, DNS/DHCP/TLS, SSH sessions and forwarding, kernel policy/NAT, virtual networks, tunnel capacity and diagnosis. Its 10 separately numbered units and 7 complete SSH readings retain 166 worked cases and 147 solved exercises, plus the historical 12/24 companion. Twenty-six bounded mechanisms are reused in 36 reading placements; predictions and calculations send no packets or operate a host. Model/control code and all complete readings are linked. The two guest SSH/routing protocols remain future specifications, not observed network labs. Start at [address bits and prefixes](../linux/networking/units/01_address_bits_and_prefixes.md).
