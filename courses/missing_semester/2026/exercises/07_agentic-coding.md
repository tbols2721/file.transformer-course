# 07: Agentic Coding — exercises and worked solutions

> [from docs] MIT Missing Semester, Anish Athalye, Jon Gjengset, Jose Javier Gonzalez Ortiz, 2026. CC BY-NC-SA 4.0. [Attribution and changes](../../README.md#attribution-and-licence).

**Program additions:** solutions, explanations, limitations and real run transcripts below. Source quotations preserve wording; link destinations are localised. Nested questions remain with their parent exercise.

[Lecture](../lectures/07_agentic-coding.md) · [Map](../../MAP.md)

## Exercise 1

> 1. Compare the experience of coding by hand, using AI autocomplete, inline chat, and agents by doing the same programming task four times. The best candidate is a small-sized feature from a project you're already working on. If you're looking for other ideas, you could consider completing "good first issue" style tasks in open-source projects on GitHub, or [Advent of Code](https://adventofcode.com/) or [LeetCode](https://leetcode.com/) problems.

**Program solution — limited.** The same task is specified for all four modes: count whitespace-separated words without case sensitivity and return sorted counts. Two independent examples define correctness. This agent wrote and tested the implementation; the timer covers verification only, not human authoring time. To complete the comparison, repeat with hand coding, editor autocomplete and inline chat, record elapsed authoring time and errors against these same tests.

**Limitation:** No editor autocomplete or inline-chat interface is available in this terminal; no four-mode timing claim is made.

[Runnable script](../solutions/07_agentic-coding/07-01.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/07_agentic-coding/07-01.py
```

[run here] Captured stdout (exit 0):

````text
Agent-authored feature: case-insensitive word histogram
{'ai': 2, 'shell': 1}
Correctness checks: 2 passed
Agent verification seconds: 2.4e-05
Four-mode comparison log: hand=not measured; autocomplete=unavailable; inline-chat=unavailable; agent=executed
````

## Exercise 2

> 1. Use an AI coding agent to navigate an unfamiliar codebase. This is best done in the context of wanting to debug or add a new feature to a project you actually care about. If you don't have any that come to mind, try using an AI agent to understand how security-related features work in the [opencode](https://github.com/anomalyco/opencode) agent.

**Program solution — solved.** This coding agent navigated the unfamiliar upstream Missing Semester source to find the regex task shared between two lectures, then derived a concrete change plan. The small Markdown-only codebase is an explicit choice permitted by the exercise; opencode is an optional suggestion.

[Runnable script](../solutions/07_agentic-coding/07-02.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/07_agentic-coding/07-02.py
```

[run here] Captured stdout (exit 0):

````text
09_code-quality.md sections: # 09: Code Quality, # Formatting, # Linting, # Testing, ## Code coverage, # Pre-commit hooks, # Continuous integration, ## Continuous deployment
07_agentic-coding.md sections: # 07: Agentic Coding, # How AI models and agents work, ## Privacy, # Use cases, # Advanced agents, # What to watch out for, # Recommended software, # Exercises
Navigation result: code-quality exercises cross-link agentic coding; regex replacement exercise is the shared task.
Change plan: preserve fenced code and change only Markdown bullet tokens outside fences; test idempotence and untouched hyphens.
````

## Exercise 3

> 1. Vibe code a small app from scratch. Do not write a single line of code by hand.

**Program solution — solved.** The requested small app is a command-line word counter. The coding agent generated its entire source and an acceptance check; the program reads stdin and writes sorted counts. No external service or graphical interface is required.

[Runnable script](../solutions/07_agentic-coding/07-03.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/07_agentic-coding/07-03.py
```

[run here] Captured stdout (exit 0):

````text
ai: 1
shell: 2
Agent-created CLI app: acceptance test passed; no human-authored application code.
````

## Exercise 4

> 1. For your coding agent of choice, create and test an `AGENTS.md` (or analogous for your agent of choice, such as `CLAUDE.md`), a skill (e.g., [skill in Claude Code](https://code.claude.com/docs/en/skills) or [skill in Codex](https://developers.openai.com/codex/skills/)), and a subagent (e.g., [subagent in Claude Code](https://code.claude.com/docs/en/sub-agents)). Think about when you'd want to use one of these versus another. Note that your coding agent of choice might not support some of these functionalities; you can either skip them, or try a different coding agent that has support.

**Program solution — limited.** Use AGENTS.md for persistent project constraints, a skill for an on-demand repeatable procedure, and a subagent for independently delegated review. The files below are concrete examples with content checks. This task itself is a delegated subagent run, but the sample skill and AGENTS.md are not installed or dynamically loaded by the running agent.

**Limitation:** Files and role definitions are validated locally; changing live agent configuration or invoking the sample skill is unavailable here.

[Runnable script](../solutions/07_agentic-coding/07-04.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/07_agentic-coding/07-04.py
```

[run here] Captured stdout (exit 0):

````text
AGENTS.md:
# Project rules
Use Python standard library only. Run tests before reporting completion. Never edit input data.
skills/check/SKILL.md:
---
name: check
description: Verify a word-count CLI.
---
Run the acceptance test with mixed case and empty input.
subagent.md:
Reviewer: independently check case folding, empty input, and sorted output; report defects without editing files.
Checks: rules contain standard-library constraint; skill has name/description; reviewer has bounded read-only role.
````

## Exercise 5

> 1. Use a coding agent to accomplish the same goal as in the Markdown bullet points regex exercise from the [Code Quality lecture](../lectures/09_code-quality.md). Does it complete the tasks via direct file edits? What are the downsides and limitations of an agent editing the file directly to complete such a task? Figure out how to prompt the agent such that it doesn't complete the task via direct file edits. Hint: ask the agent to use one of the command-line tools mentioned in the [first lecture](../lectures/01_course-shell.md).

**Program solution — solved.** The prompt used for this agent was: “Return and run a sed command that writes the transformed Markdown to stdout; do not edit the input.” Direct edits hide the reusable operation, can alter unrelated text, and make review harder. A stdout-producing command makes transformation and review explicit. This bounded fence-aware example preserves code and ordinary hyphens; a full CommonMark parser would be needed for every possible fence syntax.

[Runnable script](../solutions/07_agentic-coding/07-05.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/07_agentic-coding/07-05.py
```

[run here] Captured stdout (exit 0):

````text
* first
A hyphen-word stays.
  * nested
```bash
- not Markdown
```
sed command produced output; input file unchanged: True
````

## Exercise 6

> 1. Most coding agents support a form of "yolo mode" (e.g., in Claude Code, `--dangerously-skip-permissions`). It is not secure to use this mode directly, but it may be acceptable to run a coding agent in an isolated environment like a virtual machine or container and then enable autonomous operation. Get this setup running on your machine. Documentation such as [Claude Code devcontainers](https://code.claude.com/docs/en/devcontainer) or [Docker Sandboxes / Claude Code](https://docs.docker.com/ai/sandboxes/agents/claude-code/) may come in handy. There is more than one way to set this up.

**Program solution — limited.** A temporary directory provides cleanup, not adversarial isolation. Probe the available container and namespace mechanisms before attempting autonomous permissions. The command is a capability probe only; no bypass mode is enabled. A VM/container must be provisioned before running any agent permission-bypass option.

**Limitation:** No installs or host isolation reconfiguration allowed; the probe does not establish a running isolated coding-agent environment.

[Runnable script](../solutions/07_agentic-coding/07-06.py). Every run creates an isolated temporary workspace and removes it after completion.

[run here] From the repository root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python courses/missing_semester/2026/solutions/07_agentic-coding/07-06.py
```

[run here] Captured stdout (exit 0):

````text
docker /usr/bin/docker
podman not installed
bwrap /usr/bin/bwrap
unshare /usr/bin/unshare
user/network namespace probe exit: 0

Do not enable permission bypass in an ordinary temporary directory: it is not a security sandbox.
Completion command in a separately provisioned VM/container: run the agent only inside an ephemeral filesystem, with no credentials, no host mounts and explicit network policy.
````

