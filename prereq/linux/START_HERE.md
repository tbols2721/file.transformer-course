# Start with the shell's actual execution model

Your first objective is to explain exactly what crosses the boundary from shell source text into a running program: executable, argument vector, environment, descriptors, working directory, and exit status. That explanation supports reliable automation, debugging, and security analysis throughout the course.

## The first study session

1. Read [lesson 001](lessons/01_bash/001_shell_commands_and_argument_vectors.md) in the Bash sequence. Say the difference between a terminal, a shell, a process, and the kernel aloud.
2. Predict each example's arguments and output before executing it. Copy a whole executable block into a fresh Bash process; do not combine examples into an existing interactive shell with unknown options.
3. Change one input: an empty string, a space, a wildcard, or an argument beginning with a hyphen. Explain each resulting change.
4. Write the exercise answers without looking at the solutions. Compare reasoning as well as output.
5. Continue in numerical order. Finish the first CLI lab and the assessment before treating this first block as learned.

From the workspace root, inspect `bash --version` and run `python3 linux/tools/check_course.py`. The verifier is a delivery check; its success is not your personal assessment result. No check records learner mastery automatically.

## Two reading routes

**Full route:** follow each lesson, all exercises, then the lab and assessment. Build a notebook containing predictions, observations, explanations, and remaining questions. Reproduce important results from a blank file several days later.

**Experienced engineer route:** attempt the assessment first. You must still justify argument boundaries, process ownership, redirection ordering, pipeline status, and error handling. A script that happens to work on convenient filenames is not sufficient evidence. Return to the corresponding lesson whenever you cannot predict an edge case or explain its cause.

## A useful engineering notebook

For each experiment record the question, model, command or source, expected result, actual stdout/stderr/status, environment, and explanation. Distinguish a specification from an observation. When something fails, preserve the input and exact command before changing it. Record which change fixed the issue and which possible explanations remain untested.

For later system experiments add configuration, privileges, target namespace/VM, kernel and tool versions, resource budget, measurement method, failure recovery, and cleanup evidence. An ordinary user's inability to observe a feature may be an execution boundary rather than evidence that the host lacks it.

## What to build toward

Bash grows into parsers, reusable command-line tools, test harnesses, bounded parallel job orchestration, service diagnostics, deployment transactions, and recovery automation. C and Linux APIs then make the processes, descriptors, buffers, signals, and scheduling behind those tools visible. Networking and kernel work connect the program to the full machine and to other systems. Security is a continuing analysis of who controls an input, which component interprets it, what authority that component has, and what evidence demonstrates containment or failure.

After lessons 011–012 on processes, continue to [013 on pathnames and traversal](lessons/06_files/013_paths_traversal_and_race_windows.md), complete the [inventory lab](labs/02_inventory/README.md), then work through [014 on text and relational streams](lessons/06_files/014_text_processing_and_relational_streams.md). Predict all byte boundaries, stage statuses, and hand-derived totals before running the checks. The lab adds acceptance bounds and a documented public interface to lesson 013's smaller teaching function; their guarantees are not interchangeable.

Read [the complete map](COURSE_MAP.md) before choosing a specialization. Its planned stages remain required work even while the first Bash block is being built.

After 014, the [descriptor reference lesson](lessons/07_descriptors/015_descriptor_references_and_exec_inheritance.md) connects duplication/reopening, fork/exec inheritance and pipe closure to the [owned laboratory](labs/03_descriptors/README.md). Predict the declared transitions before examining retained native observations. Its source/native gates and actual desktop controls/navigation are independently accepted.
