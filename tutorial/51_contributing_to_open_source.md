# Chapter 51: Contributing to open-source ML: PyTorch, vLLM, Hugging Face, llama.cpp, Triton

> **Level:** 301–401. Assumes Chapters 19, 27, 31–32, 36–37, and 50. You can already train a transformer; now you must make changes that other people can maintain.
> **Goal:** Find a suitable open issue, reproduce its contract, prepare a small reviewable change, and explain its evidence and limitations. Build an ongoing contribution practice rather than collect isolated PRs.
> **Code:** [`code/research/`](../code/research/): `ch51_fetch_issues.py`, `ch51_repro.py`, `ch51_bench.py`, `test_research_51.py`, contribution worksheets, and `oss_tracker.md`. Evidence: `runs/51/REPORT.md` (local/historical artifact omitted).

---

A pull request, or **PR**, proposes that another project incorporate your changes. You control the proposal. You do not control the project's priorities, its reviewers' available time, or whether the change belongs there. This distinction is central to both engineering and research: doing work is different from establishing that the work is useful.

This chapter prepares local examples without submitting them. The source build and experiments are **[run here]**, on the CPU workstation. Project policies and issue states are **[from docs]**, linked to fetched sources. Future procedures are **[expected]**, with untested parts marked **(unverified)**. No Spark job ran. The live issue snapshot is dated in its JSON records; do not treat this chapter as a permanent list of available assignments.

### 🧠 Think: the question behind this chapter

When a maintainer reruns the benchmark in your pull request, does your number come back? This is a live question in the field, not a courtesy. [Bouthillier et al. (2021)](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md) showed that a comparison measured once can be dominated by sources of variation the author never varied, and the [inference-systems case study](../paper/explainers/pope_efficiently_scaling_inference_2211.05102.md) shows how strongly latency depends on the workload shape. The tempting prior is that a speedup printed by a careful harness (seeded, warmed, paired, order-alternated) is a property of the code. It is also a property of one process on one machine at one moment, and of one tensor shape. Reviewers of performance PRs ask exactly this, and contributors who answer it before being asked earn trust.

§51.5 will print one paired-median speedup for a library softmax against a hand-written one, from a single run of the harness. Before you see it, predict what a reviewer would see.

Prediction: ____ (write it in your log before continuing). Write three things: (a) the **smallest** paired-median speedup you expect across **five fresh-process reruns** of that harness at its recorded shape, 256 × 512; (b) whether all five reruns will land within ±10% of the single published number; (c) whether rerunning at a very different shape (16 rows × 65,536 columns) changes the spread across reruns by more or less than a factor of two. The 🔬 block measures all three.

## 51.1 Why merged PRs are high-signal public work

> **Mental model**
>
> ```text
> contributor -> claim + diff + tests -> reviewer -> project users
>                   |                       |
>               evidence               future maintenance
> ```
>
> **Model:** A PR requests someone else's time; make it cheap to understand and safe to accept.
>
> **Replaces:** “More code proves more ability.”
>
> **Do now:** Open a change you wrote earlier and name the user-visible behavior it protects without describing its implementation.

**What actually happens, step by step.** A user encounters a limitation. Someone establishes the expected behavior. A contributor proposes a change. Automated checks inspect parts of that change. A reviewer evaluates whether it solves the right problem without creating unacceptable obligations. If accepted, the project inherits the code, documentation, tests, and future bug reports. The diff is only one artifact in that chain.

For demonstrating engineering ability, I would usually rank a substantive merged PR among your highest-signal public artifacts. This is an assessment, not a measured hiring rule. It exposes work to constraints you did not invent: existing interfaces, other contributors, supported environments, and review. A personal project can demonstrate deeper originality; an excellent rejected proposal can demonstrate judgment. A merged typo does not outweigh a careful reproduction simply because its status says “merged.”

Think about the questions a technical reader can answer from your contribution. Did you locate the failure? Did you understand the intended behavior? Could you distinguish a library bug from an environment problem? Did your test fail for the right reason? Did you revise your explanation when evidence changed? Did you respond constructively when a maintainer preferred another design? These are observable behaviors. A list of technology names is not.

The maintainer's problem is a constrained allocation problem. Reviewing your change competes with releases, user failures, existing commitments, and maintenance. A patch can be correct yet inappropriate: perhaps it adds a dependency for a rare case, expands a public interface unnecessarily, or optimizes a path the project intends to remove. The right question is not merely “does this work?” It is “does this belong here, and can this team keep it working?”

A useful informal model is:

$$
\text{review burden} = \text{understanding} + \text{verification} + \text{coordination} + \text{future support}.
$$

These terms are categories, not quantities measured in this chapter. Reducing line count helps only if it reduces those costs. A short clever expression may require more understanding than a longer straightforward one. A regression test adds lines while reducing verification and future support. A clear limitation can reduce coordination because a reviewer no longer needs to ask whether you tested an unavailable accelerator.

Our measured example makes this concrete. In §51.5, the ordinary tracer retains both relevant source lines in its raw metadata but displays neither in the readable output. Without that distinction, a reviewer has to discover whether the problem is data capture, metadata storage, or presentation. A small table separates those possibilities before anyone reads a proposed fix. The table is work you do so someone else does not have to.

| Artifact | What it lets someone verify | What it cannot establish alone |
|---|---|---|
| Minimal reproduction | The observed failure under stated conditions | Intended behavior across all supported cases |
| Regression test | A precise contract remains protected | Architectural suitability |
| Benchmark with raw samples | Performance under a specified workload | Universal speedup |
| Review discussion | How decisions changed with evidence | That every decision was optimal |
| Merged change | The project accepted this change at that time | Your general expertise or future employment |

Do not build a portfolio around the weakest column: status badges without context. Write a case study around the strongest evidence. Explain the original symptom, your reduction, the alternative you rejected, the test that distinguished them, and the final limitation. Link the actual review. Credit people whose diagnosis or implementation you used. The goal is to make your contribution inspectable, not to claim sole authorship over collaborative work.

This also changes how you use assistance. You remain responsible for verifying code and for understanding every public claim. An explanation you cannot defend without a tool is not yet your explanation. Before publication, close the assistant window and trace the changed call path from memory. If you cannot explain why the test fails before the patch, return to the reproduction.

## 51.2 How the projects work

> **Mental model**
>
> ```text
> shared Git mechanics
>        |
>        +-> local governance -> accepted scope -> tests -> release
>        +-> another project  -> different rules and hardware
> ```
>
> **Model:** Learn the project's contract before applying your preferred workflow.
>
> **Replaces:** “A GitHub PR works the same way everywhere.”
>
> **Do now:** Read the contribution guide and latest relevant merged change for one subsystem; write down the actual test command.

**What actually happens, step by step.** Identify where the behavior lives. Read that repository's contribution guide, local instructions, test conventions, and ownership information. Inspect nearby accepted changes. Determine whether the proposal needs design agreement before implementation. Establish what you can test locally and what requires another platform. Only then choose the patch scope.

**PyTorch.** **[from docs]** Its [contribution guide](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md) describes issue and PR workflows, local testing, CI, and `lintrunner`; the fetched guide also presents `spin` wrappers for development tasks. It mentions CLA checks only in passing, as PR administration that still runs; it gives no signing steps. Broader designs have a separate [RFC repository](https://github.com/pytorch/rfcs/blob/master/README.md). An **RFC**, or request for comments, is a design proposal intended to settle direction before a large implementation.

Your practical entry point is a subsystem, not “PyTorch” as a whole. An FX metadata problem and a distributed collective failure need different expertise. Locate the existing test class and its responsible module reviewers. Read file ownership and recent reviews; do not infer authority from the person with the most commits. If a test depends on a device you lack, separate a CPU regression from the untested device behavior. A successful CPU invocation is evidence about that invocation, not a substitute for the project's CI matrix.

**vLLM.** **[from docs]** The [contribution guide](https://docs.vllm.ai/en/latest/contributing/) links newcomer issues, documents `pre-commit`, pytest, DCO sign-off, and review labels. Its kernel guidance covers operator registration, metadata functions, and `torch.library.opcheck()`. The guide warns that some tests cannot pass on CPU. Use the issue labels to understand scope and the next actor, not as a difficulty guarantee.

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

A **kernel** executes an operation on a device; integrating it also requires dispatch, shapes, dtypes, and compiler-visible metadata. A faster isolated kernel can break graph capture or fail on an unsupported layout. For a performance claim, include benchmarks, correctness tests, and the affected workload. That is the evidence standard used in this chapter; do not mistake a passing registration check for numerical or performance coverage. Starting with configuration validation or a documentation example may be more tractable than changing a distributed serving path.

**Hugging Face Transformers.** **[from docs]** Its [contribution guide](https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md) covers editable installation, model additions, modular model files, and integration testing. At this fetch it asks first-time contributors not to use code agents to create issues or PRs and discourages small busywork submissions. Read that policy before turning local exercises into public work.

The frequently repeated command `make fixup` is not a reliable instruction for today's checkout. **[from docs]** The fetched [Makefile](https://github.com/huggingface/transformers/blob/main/Makefile) exposes `make fix-repo`, `make style`, and consistency checks; it contains no `fixup` target. Inspect the checkout instead of copying an old command. For model tests, read the current [testing guide](https://github.com/huggingface/transformers/blob/main/docs/source/en/testing.md); it does not cover documentation tests. The Makefile has no doctest target: `doctest_list` is one of the consistency checkers that `make check-repository-consistency` runs, so check that checker and the CI configuration for those. Executable snippets need their stated dependencies and model assets; a prose render does not validate their behavior.

A model addition is much broader than copying a forward pass. Think through configuration serialization, checkpoint mapping, tokenizer or processor behavior, generation, cache use, and test integration. Compare against a neighboring implementation and isolate the actual architectural difference. The [GQA explainer](../paper/explainers/ainslie_gqa_2305.13245.md) illustrates why checkpoint head layout is a semantic issue: an innocent-looking reshape can combine the wrong projection blocks. A CPU shape test is useful but does not replace checkpoint equivalence.

**llama.cpp.** **[from docs]** Its [CONTRIBUTING guide](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md) describes contributor roles, coding conventions, ownership, reproducible bugs, regression tests, and performance checks. Follow ggml's dimension and matrix-operation conventions rather than importing assumptions from a PyTorch tensor expression. The guide sends anyone who uses AI tools to the project's [agent instructions](https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md). On 2026-12-08 those require a truthful "AI usage disclosure" field in the PR, an `Assisted-by:` commit trailer (not `Co-authored-by:`), and a footer naming the assistant on any assistant-written public text; they tell fully autonomous agents not to contribute and call batch submissions spam. This policy has changed before, so read it on the day you contribute. Our local exercise is not a ready-to-post PR description.

For performance work, prepare a before/after table with identical model, quantization, workload, build configuration, and hardware. Explain whether you measured prompt processing or token generation. If the patch changes numerical behavior, include an appropriate quality check as well as operation-level correctness. A throughput improvement under a different thread count is not evidence that the code change caused the improvement. The source build below demonstrates a narrow CPU test path without model downloads.

**Triton.** **[from docs]** Its [CONTRIBUTING guide](https://github.com/triton-lang/triton/blob/main/CONTRIBUTING.md) distinguishes module and core maintenance and explicitly says contributors should not expect prompt review. It evaluates performance gains against complexity. The official [tutorials](https://triton-lang.org/main/getting-started/tutorials/index.html) are entry points for learning kernels and their checks.

Writing a tutorial kernel is not the same as modifying the compiler. A compiler regression often needs a minimized intermediate-representation test as well as a Python reproducer. **Intermediate representation**, or IR, is the compiler's internal program format between source and machine code. Ask which transformation should preserve which invariant. For kernel work, test masking, strides, boundary tiles, supported dtypes, and numerical error. Chapter [31.9–31.11](31_cuda_for_pytorch_users.md#319-triton-from-zero-the-programming-model-and-kernel-1) supplies a starting point, not proof that the same code works across devices.

The surrounding Hugging Face projects offer other entry points:

| Project | Fetched contribution source | A useful investigation for this reader |
|---|---|---|
| Datasets | **[from docs]** [CONTRIBUTING](https://github.com/huggingface/datasets/blob/main/CONTRIBUTING.md): issue workflow, editable setup, formatting | Reduce a schema, mapping, or serialization failure to tiny local data |
| PEFT | **[from docs]** [developer contribution guide](https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/contributing.md) | Test adapter save/load or parameter-selection behavior on a tiny model |
| TRL | **[from docs]** [CONTRIBUTING](https://github.com/huggingface/trl/blob/main/CONTRIBUTING.md): first-time contributors must get an issue assigned and fill the PR template; fully AI-generated first-time PRs are not reviewed | Check loss masking or data-to-trainer behavior without expensive training |

**[from docs]** PEFT’s [current guide](https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/contributing.md) requires discussion and explicit maintainer approval of the proposal before opening a PR, including a draft. This is a concrete example of why the Git mechanics are not the whole workflow.

These are proposed investigation areas, not claims that specific bugs exist. Connect adapter reasoning to the [QLoRA explainer](../paper/explainers/dettmers_qlora_2305.14314.md), but do not conclude that understanding a paper gives you knowledge of every library abstraction implementing it.

### Releases and waiting for review

A release cadence describes published versions; review latency describes a particular proposal's progress. They are different clocks. Merging before a release does not guarantee inclusion, and regular releases do not guarantee reviewer availability. Use official release tags and policies when planning a dependency upgrade. Never promise your own delivery based on an unassigned review.

The following are deliberately rough personal planning assumptions **(my estimate)**, not measured repository statistics or promises:

| Project | Release rhythm to budget around (my estimate) | Review allowance (my estimate) |
|---|---|---|
| PyTorch | Minor-version work on a multi-month scale; patches separately | Weeks, potentially much longer for design changes |
| vLLM | Frequent development and releases on a weeks-scale | Days to weeks after a suitable reviewer engages |
| Transformers | Frequent releases on a weeks-scale, with integration-driven exceptions | Weeks; congested or broad proposals may wait longer |
| llama.cpp | Rapid rolling changes and frequent build tags | Days to weeks, dependent on backend ownership |
| Triton | Compiler releases on a months-scale | Weeks to months for unfamiliar compiler changes |
| Datasets / PEFT / TRL | Separate weeks-to-months schedules | Days to weeks for bounded work; no guarantee |

**[from docs]** vLLM's [review section](https://docs.vllm.ai/en/latest/contributing/#what-to-expect-for-the-reviews) states a goal of updates every 2–3 days after assignment and permits a ping after 7 days without review. This is documented guidance, not a measurement of actual latency. For every other project here, use its current policy if it supersedes the estimates. Your tracker should record the next useful action, not count down to an assumed merge date.

## 51.3 Finding a first issue by reading like a maintainer

> **Mental model**
>
> ```text
> label -> candidate -> history -> minimal reproduction -> scope decision
>                         |                              |
>                   existing workers               proceed or defer
> ```
>
> **Model:** A first issue is a hypothesis about useful work, not an assignment.
>
> **Replaces:** “Good first issue means easy, current, and unclaimed.”
>
> **Do now:** Choose a candidate and write the observable failure before reading proposed fixes.

**What actually happens, step by step.** Filter issues by relevant subsystem and state. Read the full issue and recent comments. Search for linked or competing PRs. Check the proposed behavior against documentation and existing tests. Reproduce on a recorded revision. Reduce the example. Describe a bounded approach and, where agreement is needed, ask a focused question before building a large solution.

The API walk is reproducible. It uses public requests without authentication; neither a GitHub token nor an account is needed for these reads. **[run here]** From the tutorial root:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/ch51_fetch_issues.py \
  --out work/chapters/ch51/issues
```

The script invokes `curl --fail --silent --show-error --max-time 60` for each URL, preserves the query and retrieval time, and removes PR entries from the issues endpoint. Reference output:

```text
pytorch/pytorch: label='good first issue', open issues on first page=44
vllm-project/vllm: label='good first issue', open issues on first page=20
huggingface/transformers: label='Good First Issue', open issues on first page=0
ggml-org/llama.cpp: label='good first issue', open issues on first page=17
triton-lang/triton: label='good first issue', open issues on first page=0
huggingface/transformers: label='contributions-welcome', open issues on first page=4
triton-lang/triton: label='help wanted', open issues on first page=17
```

The exact lists and ten assessed candidates are in `candidates.md` (local/historical artifact omitted). These are fetched observations, not estimates. The first-page limit is explicit; if a later query fills its page, follow pagination before claiming a total. An empty list is meaningful. It does not justify inventing issues or silently calling a different label “good first issue.”

| Candidate | Assessment for this reader |
|---|---|
| **[from docs]** [PyTorch #130861](https://github.com/pytorch/pytorch/issues/130861), FX source traces | Strong CPU reproduction exercise; overlapping PRs mean coordinate before proposing another fix |
| **[from docs]** [PyTorch #121587](https://github.com/pytorch/pytorch/issues/121587), distributed-operation docs | Plausible documentation work, but understand autograd and collective semantics first |
| **[from docs]** [vLLM #41230](https://github.com/vllm-project/vllm/issues/41230), connector metrics | Trace how metrics aggregate before writing their meaning |
| **[from docs]** [vLLM #21948](https://github.com/vllm-project/vllm/issues/21948), sampling tests | Relevant background; test combinations and serving hardware increase scope |
| **[from docs]** [Transformers #43595](https://github.com/huggingface/transformers/issues/43595), Trainer feedback | Alternate label; discussion opportunity, not a bounded implementation ticket |
| **[from docs]** [Transformers #40170](https://github.com/huggingface/transformers/issues/40170), MXFP4 backward kernels | Alternate label; defer as a first contribution because numeric and hardware coverage are demanding |
| **[from docs]** [llama.cpp #17611](https://github.com/ggml-org/llama.cpp/issues/17611), benchmark threads | Read disputed expectations and existing workers; utilization alone does not determine optimal threads |
| **[from docs]** [llama.cpp #10732](https://github.com/ggml-org/llama.cpp/issues/10732), structured output | Reproduce the current server endpoint before interpreting an old report |
| **[from docs]** [Triton #932](https://github.com/triton-lang/triton/issues/932), attention tutorial test | `help wanted` alternative; good reading exercise, GPU confirmation still needed |
| **[from docs]** [Triton #8590](https://github.com/triton-lang/triton/issues/8590), profiler attribute error | `help wanted` alternative; isolate dependency versions before assuming compiler failure |

The fit judgments are mine. They do not imply maintainer endorsement. When re-fetched on 2026-10-06, vLLM #41230, vLLM #21948 and Triton #8590 were assigned to other contributors; check assignment before starting. Notice how rejecting candidates is part of the work. A broad model request may sound closer to your ambitions than a source-trace test, yet the test offers a clearer contract, cheaper reproduction, and a smaller review surface.

Read an issue as a maintainer would: what fact is missing before action becomes justified? “Crashes sometimes” lacks a reproducible input. “Too slow” lacks a workload and baseline. “Wrong threads” lacks an agreed objective: full CPU utilization, lowest latency, or highest throughput. A screenshot can suggest a problem without distinguishing these interpretations. Your contribution may be the experiment that makes the next decision possible.

For the source-trace issue, the crucial reduction preserves nested module calls and source text in a real Python file. Removing the nested module could remove the behavior under investigation. Running from standard input can change source availability and produce a misleading result. Minimal does not mean arbitrarily shortest. It means every retained element has a reason, and removing the rest preserves the failure.

Use [`ch51_issue_triage.md`](../code/research/ch51_issue_triage.md) to record the contract, reproduction, controls, related work, and next action. A focused scope question describes what you reproduced, the likely boundary, and the proposed test. A bare request for assignment contributes no evidence. Do not post the worksheet verbatim; write a short human explanation that respects the target project's policy.

**[from docs]** The source-trace issue's timeline references several PRs, including [PR #181465](https://github.com/pytorch/pytorch/pull/181465) (labelled `Stale`), [PR #198718](https://github.com/pytorch/pytorch/pull/198718), #188093 and #189005; all four were open and unmerged when re-fetched on 2026-10-06. That changes the action: inspect and test existing work instead of racing to produce a duplicate. We do not claim either PR's correctness or reserve the issue. The chapter's local plan is still useful for learning and can later inform an evidence-based review.

Before public contact, run your reproduction twice from a clean process and verify the import path. A library installed in editable mode can make you think you tested upstream when you actually tested an earlier experiment. Conversely, a stale wheel can hide your source changes. Record package version and source revision separately. If the failure disappears, investigate the difference; do not manipulate the environment until it agrees with your preferred story.

## 51.4 The mechanics: make the work reproducible and reviewable

> **Mental model**
>
> ```text
> upstream revision -> local branch -> build -> failing test -> small change
>                                                            |
> fork <- reviewed commits <- evidence <- passing relevant tests
> ```
>
> **Model:** Git records a proposal; the environment and tests establish what that proposal means.
>
> **Replaces:** “If it runs in my terminal, the branch is ready.”
>
> **Do now:** Record the base SHA and identify the executable or import that your test will actually use.

**What actually happens, step by step.** Create a working copy. Record its base commit. Build the relevant target or install the source package in editable mode. Run a baseline test before editing. Create a descriptive branch. Make one coherent change, inspect its diff, and rerun the relevant checks. Package the evidence so a reviewer can repeat the comparison without reconstructing your terminal history.

For object inspection, recovery, history repair and the full `gh` workflow, work through [Day 0: Git and GitHub for research](00_git_and_github_for_research.md) first. A **fork** is your hosted copy of a repository; GitHub calls the original the upstream repository **[from docs: [About forks](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/about-forks)]**. A **clone** is a local Git working copy. A **remote** is a named repository address. Conventionally, `origin` names your fork and `upstream` names the original project. These names have no special permission semantics. Verify their URLs before pushing. A local branch is enough for learning; you do not need to create a public fork merely to inspect or build code.

Our actual build used a direct, shallow upstream clone. **Shallow** means it fetched limited history, which reduces transfer but limits historical investigation. For a later `git bisect`, fetch the required history. A **commit SHA** identifies a source snapshot; record it rather than saying “latest.” **[run here]**:

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git work/chapters/ch51/llama.cpp
git -C work/chapters/ch51/llama.cpp rev-parse HEAD
```

```text
abeada335e2e78bd3fe63febafab7e900ce75810
```

The initial configure attempt failed because `cmake` was absent. We installed its Python-distributed executable under the run directory, leaving the shared interpreter's packages unchanged. **[run here]**:

```bash
UV_CACHE_DIR=work/chapters/ch51/uv-cache uv pip install --python .venv/bin/python \
  --target work/chapters/ch51/build-tools cmake
```

The install log records `cmake==4.4.4`. This was a build tool, not a replacement compiler. The machine's existing C++ compiler performed compilation. **[from docs]** The project's [CPU build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) use CMake; we selected only the targets needed for this exercise.

The following reproduces the successful configure, build, and test sequence. **[run here]** The actual authoring command wrapped these stages in a shared `timeout 780` shell; the failed attempt and recovery are recorded in the report. No GPU backend was enabled.

```bash
work/chapters/ch51/build-tools/cmake/data/bin/cmake \
  -S work/chapters/ch51/llama.cpp -B work/chapters/ch51/llama.cpp/build \
  -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_TOOLS=OFF
OMP_NUM_THREADS=4 work/chapters/ch51/build-tools/cmake/data/bin/cmake \
  --build work/chapters/ch51/llama.cpp/build \
  --target test-grammar-parser test-grammar-integration -j 4
OMP_NUM_THREADS=4 work/chapters/ch51/build-tools/cmake/data/bin/ctest \
  --test-dir work/chapters/ch51/llama.cpp/build \
  -R '^test-grammar-(parser|integration)$' --output-on-failure
```

Selected exact output from `upstream-tests.log` (local/historical artifact omitted):

```text
    Start 20: test-grammar-parser
1/2 Test #20: test-grammar-parser ..............   Passed    0.00 sec
    Start 21: test-grammar-integration
2/2 Test #21: test-grammar-integration .........   Passed    0.01 sec

100% tests passed out of 2
```

This establishes that the selected source targets built and their tests passed on this CPU checkout. It does not establish inference quality, server correctness, CUDA support, or that every upstream test passes. No model weights were needed. The clone-to-test log timestamps span less than the allotted fifteen-minute build window; the report preserves those timestamps rather than extrapolating a general build-speed claim.

For a Python project, an **editable install** points imports at your source tree so edits are used without rebuilding a wheel. **[from docs]** Transformers documents `pip install -e ".[dev]"` and narrower extras in its [setup section](https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md#set-up). We did not perform that installation here. If you choose that path later, verify `transformers.__file__` and dependencies before testing. An import that succeeds proves much less than a model test.

### Branches, commits, and checks

We created the local branch `docs/repetition-wording` for the documentation exercise. Choose names that describe behavior or scope: `fix/fx-source-attribution` is easier to remember than `changes`. The branch name is not evidence; the diff is. Keep generated builds and timing logs out of an upstream patch unless the project requests them.

An **atomic commit** contains one coherent change with its necessary tests or documentation. “Atomic” does not mean one line. A bug fix and its regression test belong together; an unrelated style rewrite does not. Before committing, inspect `git diff`, `git diff --check`, and the staged diff. Stage explicit paths. Large repositories contain generated files and incidental formatting changes that can escape notice when you stage everything.

A useful commit message states the changed behavior in its subject, then explains why if the reason is not obvious. Do not narrate how hard you worked. Do not claim “fix all tracing bugs” when you tested a particular attribution path. For llama.cpp, you must write any eventual commit message and public prose in accordance with its current policy. This chapter made no upstream commits or submissions.

**Pre-commit** is a hook runner: it applies configured checks before a commit. It may format files, flag errors, or prevent the commit until you fix them. It is not a universal command to install in every repository. **[from docs]** vLLM documents `pre-commit install` and `pre-commit run`; [Datasets](https://github.com/huggingface/datasets/blob/main/CONTRIBUTING.md) describes optional pre-commit use. PyTorch and Transformers have their own documented tooling. Inspect what a formatter changed before restaging it.

Run the smallest relevant test first because it provides fast feedback. Then run neighboring tests that exercise the same abstraction. Finally, run the repository's required checks within your available environment. If a check cannot run, state why and what remains unknown. “Not run: requires a GPU” is a limitation. “Should pass on GPU” is an unsupported claim.

### Rebasing and responding to review

A **rebase** replays your commits on a different base. It helps a reviewer see your change relative to newer upstream code, but changes commit identities. Before rebasing, ensure the worktree is clean and preserve a local backup branch if needed. Fetch the upstream branch, rebase onto it, resolve conflicts by understanding both behaviors, and rerun the affected tests. A conflict-free rebase can still change behavior through new dependencies or interfaces.

**[expected; not executed here]** In a contributor-owned fork, the sequence is `git fetch upstream`, then `git rebase upstream/main` or the actual default branch. llama.cpp uses `master` in this checkout. After rewriting an already-published personal branch, use `git push --force-with-lease` only when you understand whose commits could be affected. The lease checks that the remote has not moved unexpectedly: the push fails unless the remote branch still has the value your remote-tracking branch records **[from docs: [git-push](https://git-scm.com/docs/git-push)]**. It is not permission to overwrite collaborators' work. Avoid rewriting a shared branch without coordination.

A PR description should answer what changed, why it belongs, and how it was tested. The private scaffold is [`ch51_pr_template.md`](../code/research/ch51_pr_template.md). Fill every relevant field, remove irrelevant headings, and follow the upstream template. Put the result near the top. A benchmark table needs units and workload identifiers. A screenshot is useful for visible rendering or layout; text logs are better for errors people need to search and copy.

Every review comment needs either a change or an explanation. Track comments locally so none disappear during revisions. When you agree, describe the change and relevant verification. When you disagree, restate the concern, show the evidence, and propose an alternative. If a reviewer asks for a simpler approach, compare maintenance costs rather than defending effort already spent. Acknowledging a comment does not mean the underlying issue is resolved.

A **CLA**, or contributor license agreement, addresses contribution rights under the project's terms. A **DCO**, or developer certificate of origin, uses a certification such as a sign-off. They are different mechanisms. Read the project's requested agreement and complete it yourself if appropriate; a bot's green status is not a substitute for understanding what you certify. **[from docs]** PyTorch's [guide](https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md) mentions CLA checks in passing; vLLM's [DCO section](https://docs.vllm.ai/en/latest/contributing/#dco-and-signed-off-by) specifies its sign-off workflow. No agreement was signed for this exercise.

| Symptom | Likely missing distinction | Next diagnostic action |
|---|---|---|
| Source edit has no effect | Installed package versus checkout | Print import path or locate the exact executable |
| Build stops immediately | Toolchain availability versus code failure | Read first error; our missing CMake was such a case |
| Tests pass but issue remains | Numerical output versus metadata or API contract | Add an assertion for the reported behavior |
| CI is red only on another backend | Local coverage versus supported matrix | Inspect the failing job and make the platform gap explicit |
| Rebase passes but behavior changes | Textual merge versus semantic compatibility | Rerun regression and neighboring tests |
| Review is silent | Submission versus agreed scope and ownership | Recheck policy and state before one concise follow-up |

## 51.5 Three PR archetypes, prepared locally

> **Mental model**
>
> ```text
> docs: wording -> reader interpretation -> runnable meaning
> bug:  symptom -> contract -> failing assertion -> candidate correction
> perf: workload -> correct baseline -> paired measurements -> tradeoff
> ```
>
> **Model:** Each claim needs evidence matched to its type.
>
> **Replaces:** “A green test suite proves every kind of improvement.”
>
> **Do now:** Classify your proposed contribution and name the observation that would refute its central claim.

**What actually happens, step by step.** Choose the claim. Establish a baseline. Prepare the smallest artifact that can support or reject the claim. Run it. Interpret the result within its scope. Decide whether to revise the patch, gather another kind of evidence, join existing work, or stop. None of these examples was submitted.

### A documentation correction against a real file

The cloned `grammars/README.md` describes repetition operators using “precedent symbol.” The local diff changes that to “preceding symbol,” matching the neighboring explanation of `?`. This is a wording exercise, not a new grammar rule. The exact diff against the recorded base SHA is saved in `docs.patch` (local/historical artifact omitted). **[run here]**:

```diff
--- a/grammars/README.md
+++ b/grammars/README.md
@@ -62,10 +62,10 @@ Parentheses `()` can be used to group sequences, which allows for embedding alte
 - `*` after a symbol or sequence means that it can be repeated zero or more times (equivalent to `{0,}`).
 - `+` denotes that the symbol or sequence should appear one or more times (equivalent to `{1,}`).
 - `?` makes the preceding symbol or sequence optional (equivalent to `{0,1}`).
-- `{m}` repeats the precedent symbol or sequence exactly `m` times
-- `{m,}` repeats the precedent symbol or sequence at least `m` times
-- `{m,n}` repeats the precedent symbol or sequence at between `m` and `n` times (included)
-- `{0,n}` repeats the precedent symbol or sequence at most `n` times (included)
+- `{m}` repeats the preceding symbol or sequence exactly `m` times
+- `{m,}` repeats the preceding symbol or sequence at least `m` times
+- `{m,n}` repeats the preceding symbol or sequence at between `m` and `n` times (included)
+- `{0,n}` repeats the preceding symbol or sequence at most `n` times (included)
 
 ## Tokens
```

Why might this be too small to submit alone? Because review overhead can exceed the benefit. Keep it as a local exercise unless the project welcomes such corrections or it belongs in a useful related documentation change. Do not manufacture a large batch of cosmetic edits to make it seem substantial. A more valuable documentation contribution often identifies a command that fails, explains a confusing precondition, and verifies the corrected example.

The chapter tests check that the saved patch can reverse-apply to the edited worktree. That verifies the artifact corresponds to the actual edit. The grammar test subset establishes a working source environment, but cannot determine whether the English wording helps readers. Match your validation claim to what the check actually does.

### A bug diagnosis and test-addition plan

**[from docs]** [PyTorch #130861](https://github.com/pytorch/pytorch/issues/130861) reports missing useful source attribution in FX's readable graph. FX tracing records operations in a graph; nodes can carry metadata such as a stack trace. The graph's numerical execution and its human-readable presentation are separate behaviors.

Our [`ch51_repro.py`](../code/research/ch51_repro.py) creates nested modules with a tiny linear operation, traces them, and checks eager-versus-traced output. It also checks whether the relevant source lines occur in raw node stacks and in `print_readable()`. The package is the workstation's installed CPU build, not a PyTorch source build. Its version and build commit are recorded in [`ch51_bug_plan.md`](../code/research/ch51_bug_plan.md).

The important observation is localization. Source lines are captured, but they are not selected for presentation. Inspecting the installed source shows stack collection and filtering in `torch.fx.proxy`, then innermost-frame selection in `torch.fx.graph._parse_stack_trace`. The saved source extracts document what we inspected. This supports investigating the presentation boundary; it does not prove a globally correct patch.

We prepared a diagnostic intervention using the existing private forward-only flag. The proposed patch direction is to preserve raw stacks while choosing an appropriate user frame for the readable view. Changing a global tracing default would risk deleting metadata useful to other consumers. The plan calls for regression coverage of helper functions, nested modules, custom tracers, and unavailable source text before settling that design.

We also ran an explicit source-attribution assertion. **[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/ch51_repro.py --require-readable ordinary
OMP_NUM_THREADS=4 .venv/bin/python code/research/ch51_repro.py --require-readable prototype
```

The first command exits with status `1` and prints `FAIL: readable graph does not contain both source lines`; the second exits with status `0` and prints `PASS: readable graph contains both source lines`. Full JSON and exit codes are in `runs/51/assert-ordinary.log` and `runs/51/assert-prototype.log`. This is a failing behavioral assertion followed by a passing diagnostic intervention, not a claim that an upstream production patch passed CI.

Framed as a research result: the question was whether this defect lives in execution, in metadata capture, or in presentation. The measurement that answers it is the three-row table in the next subsection (recording off, ordinary recording, forward-only filtering), read with the two assertion exit codes above. Equal numerical output in all three rows rules out execution; two user lines in the raw stacks under ordinary recording rule out loss of source information; zero lines in the readable graph locate the failure at frame selection. What it does not show is which selection rule is right for helper functions or custom tracers, because none was tested. A diagnosis this narrow is the most useful thing a first-time contributor can attach to an old issue.

The local prototype restores this example's readable lines. It is **not** an upstream-ready fix. A private flag can change or behave differently across versions, and filtering only `forward` frames can discard useful helpers. The appropriate immediate contribution could be a regression test or reproduction evidence on an existing PR. The plan states the proposed test location at the subsystem level; its final class placement requires inspecting the current upstream test file.

### The FX experiment: three conditions

**Hypothesis:** a numerical-output test misses a source-attribution regression. **Design:** keep the nested model, input, CPU package, and seed fixed; vary trace recording and forward-only filtering. Recording disabled is the negative control. Ordinary recording is the reported behavior. Forward-only filtering is a diagnostic prototype, not an accepted fix. There is no training or performance comparison in this experiment, and it is deterministic: rerunning it gives the same three rows, so its evidence is the contrast between conditions, not a spread. Your copy goes in your dossier (§51.5 🔬 and 🛠); the author's is `runs/51/repro.json`.

**[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/ch51_repro.py \
  --out work/chapters/ch51/repro.json
```

Exact reference output:

```json
{
  "torch": "2.14.1+cpu",
  "device": "cpu",
  "seed": 0,
  "rows": [
    {
      "record_stack_traces": false,
      "forward_only_prototype": false,
      "numerical_equal": true,
      "user_lines_in_raw_stacks": 0,
      "user_lines_in_readable": 0
    },
    {
      "record_stack_traces": true,
      "forward_only_prototype": false,
      "numerical_equal": true,
      "user_lines_in_raw_stacks": 2,
      "user_lines_in_readable": 0
    },
    {
      "record_stack_traces": true,
      "forward_only_prototype": true,
      "numerical_equal": true,
      "user_lines_in_raw_stacks": 2,
      "user_lines_in_readable": 2
    }
  ]
}
```

Copy the result-table fields from [`ch51_experiment_table.md`](../code/research/ch51_experiment_table.md), then fill your own run. Ask: what does raw-stack success rule out? Why does numerical equality fail to distinguish conditions? What helper-function case could reject the prototype? A future version that displays the expected lines under ordinary recording would change the current-bug conclusion. A prototype that loses required source context would change the proposed direction. Neither result would make this experiment wasted effort.

### A performance proposal with a real harness rehearsal

The performance plan is [`ch51_performance_plan.md`](../code/research/ch51_performance_plan.md). The runnable harness compares a decomposed stable row softmax with the existing `torch.softmax`. This is deliberately a **harness rehearsal**, not a novel optimization or a benchmark of an upstream patch. There are no fabricated “before” and “after” Spark results.

Both functions compute normalized exponentials after handling the row maximum appropriately. The decomposed baseline materializes intermediate results; the candidate uses an existing library operation. The comparison demonstrates correctness gating, repeated timing, and evidence recording. It does not tell you that replacing code in any particular project is useful; that project may already use a better implementation or have different semantics.

**[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/ch51_bench.py \
  --out work/chapters/ch51/bench/first.json
```

The author's reference output (one run; raw pairs in `runs/51/bench.json`):

```text
device=cpu shape=[256, 512] threads=4
baseline_median_ms=0.040104
candidate_median_ms=0.011688
paired_speedup_median=3.361423
correctness=PASS
```

| Workload | Before: decomposed baseline | After: existing library candidate | Interpretation |
|---|---:|---:|---|
| CPU, float32, recorded shape | 0.040104 ms median | 0.011688 ms median | Local rehearsal; paired median speedup 3.361423 |
| Spark, proposed upstream kernel | Not measured | Not measured | **[expected] (unverified)**; requires actual implementations and device validation |

The ratio of the displayed medians need not equal the median of paired ratios. The harness calculates each pair's speedup and takes their median, while the latency columns summarize each implementation separately. Raw pairs live in `bench.json` (local/historical artifact omitted). That distinction matters when timing drifts during a run.

**The 🧠 question meets its first evidence here.** The question a reviewer asks is whether the candidate is faster on this workload. This table answers it for one process: the nine order-alternated pairs inside that run all favoured the library softmax, and their median ratio is 3.361423. That rules out a timing artefact of call order within the run and an incorrect candidate (both outputs passed the float64 check). It does not tell you how much of 3.361423 belongs to the code and how much to that process: thread scheduling, frequency scaling, and whatever else the machine was doing are fixed for all nine pairs, so the within-run pairs cannot measure them. Only fresh processes can. That is what the 🔬 block below measures, and what your PR description should report.

The script fixes its seed, checks both outputs against a float64 reference, warms both functions, alternates timing order, and records individual samples. On CUDA it synchronizes before and after the timed loop. Allocation remains inside the measured callable; say so when interpreting results. Compilation and cold-start cost are not part of this warm eager comparison. The correctness matrix is small and finite; extend it before claiming support for masks, infinities, unusual strides, or additional dtypes.

[Chapter 31.4](31_cuda_for_pytorch_users.md#314-how-a-pytorch-op-becomes-a-kernel-and-why-timetime-lies) explains asynchronous device timing. [Chapter 32](32_profiling_and_optimization.md) explains profiling before optimization. Use a profiler to establish that the proposed operation matters to your workload. Then run the upstream baseline and patch under the same configuration, retain regressions as well as wins, and measure end-to-end impact separately.

The [speculative-sampling explainer](../paper/explainers/chen_speculative_sampling_2302.01318.md) supplies a useful analogy: correctness of a distributional argument and usefulness of an execution strategy are separate obligations. An exact algorithm can be slower. A faster algorithm can implement the wrong distribution. Do not let a timing table substitute for a correctness argument.

**[expected; not run, unverified]** After copying the harness to the Spark under `~/file.transformer/code/research/`, inspect `uptime` and `nvidia-smi`. Defer if another workload uses the GPU. A bounded rehearsal command is:

```bash
cd "$HOME/file.transformer"
OMP_NUM_THREADS=4 flock -n .gpu.lock timeout 300 \
  .venv/bin/python code/research/ch51_bench.py --device cuda \
  --out work/chapters/ch51/spark-rehearsal.json
```

Use the shared venv. The nonblocking lock fails rather than competing for the GPU. Keep each job within the chapter's GPU limits and record total use. This command still compares the rehearsal functions; a real kernel proposal must substitute the actual base and patch, expand correctness cases, and document the Spark's architecture and software. CPU results cannot certify the GPU proposal.

### 🔬 Do: an experiment, end to end

**Research move: a replication with a stated tolerance.** You rerun a published performance number the way a reviewer would, in fresh processes, and decide in advance how far the reruns may drift before the number stops being reportable as a single value. A second workload shape tests whether the claim travels.

**Hypothesis.** The library softmax is at least 2× faster than the decomposed baseline at the recorded shape in every fresh-process rerun, and the single published median (3.361423) is reproducible to within ±10%. **Prediction.** Copy your three-part 🧠 prediction into `work/chapters/ch51/log.md` as a `Prediction:` line now, before you run anything; 📓 scores it against that line.

**Design.** Variable: the process (five fresh runs at 256 × 512, three at 16 × 65,536). Held fixed: code, seed, input tensor, nine order-alternated pairs of 20 calls each, four threads. Baseline: the hand-written softmax inside each run. Control for within-run noise: each run's own spread of pair ratios, printed beside the across-run spread. Close heavy programs first, and write down what else the machine is doing; it is part of the variance you are measuring.

**Run it** **[run here]** (CPU, about 10 s in total). Everything goes to `work/chapters/ch51/bench/`; the author's single run stays in `runs/51/bench.json`.

```bash
for r in 1 2 3 4 5; do
  OMP_NUM_THREADS=4 .venv/bin/python code/research/ch51_bench.py \
    --out work/chapters/ch51/bench/recorded_r$r.json > /dev/null
done
for r in 1 2 3; do
  OMP_NUM_THREADS=4 .venv/bin/python code/research/ch51_bench.py --rows 16 --cols 65536 \
    --out work/chapters/ch51/bench/wide_r$r.json > /dev/null
done
.venv/bin/python - <<'PY' | tee work/chapters/ch51/bench/summary.txt
import glob, json, statistics as st
PUBLISHED = 3.361423  # the single run printed in §51.5
for arm in ['recorded', 'wide']:
    runs = [json.load(open(f)) for f in sorted(glob.glob(f'work/chapters/ch51/bench/{arm}_r*.json'))]
    med = [r['paired_speedup_median'] for r in runs]
    within = st.mean(max(s['speedup'] for s in r['samples']) - min(s['speedup'] for s in r['samples']) for r in runs)
    print(f"{arm:8s} shape={runs[0]['shape']} reruns={len(med)} medians={','.join(f'{m:.3f}' for m in med)} "
          f"min={min(med):.3f} max={max(med):.3f} across_run_range={max(med)-min(med):.3f} mean_within_run_range={within:.3f}")
    if arm == 'recorded':
        inside = sum(abs(m / PUBLISHED - 1) <= 0.10 for m in med)
        print(f"recorded all_reruns_at_least_2x={min(med) >= 2.0} within_10pct_of_published={inside}/{len(med)}")
PY
```

**[run here]** Author's laptop output (x86, four threads, other jobs running on the machine), shown so you can check the format; your numbers will differ, and that is the point:

```text
recorded shape=[256, 512] reruns=5 medians=3.739,3.861,3.636,3.395,3.663 min=3.395 max=3.861 across_run_range=0.467 mean_within_run_range=0.477
recorded all_reruns_at_least_2x=True within_10pct_of_published=3/5
wide     shape=[16, 65536] reruns=3 medians=3.251,2.815,2.725 min=2.725 max=3.251 across_run_range=0.526 mean_within_run_range=0.934
```

An earlier session on the same laptop, quieter, gave five recorded-shape medians from 3.550 to 3.725 (4/5 within ±10%) and three wide-shape medians of 2.922, 3.937 and 2.747 (across-run range 1.189). Part (c) of the prediction therefore came out differently in two sessions on one machine: the wide shape's spread was over six times the recorded shape's in the first and about the same in the second.

**Metric:** the paired-median speedup per run (baseline time ÷ candidate time, median over nine pairs). **Error bar / variance source:** the across-run range over fresh processes, which captures process and machine-state variation; the mean within-run range of pair ratios, which captures only noise inside one process. Five reruns give a range, not a confidence interval; say so. **What would change your mind:** any recorded-shape rerun below 2.0× rejects the "at least 2× faster" sentence a PR would contain; fewer than 4 of 5 reruns within ±10% of 3.361423 means the published number is not reproducible as a single value and must be reported as a range with the machine state; a wide-shape minimum below 2.0× means the claim does not travel to that workload. **What this does not show:** that the speedup holds on another CPU, on a GPU, or inside a real model where softmax is a small fraction of the time (that needs the profiler of [Chapter 32](32_profiling_and_optimization.md)); and nothing about a real upstream patch, since both functions here are rehearsal stand-ins.

Fill this table in your log from `work/chapters/ch51/bench/summary.txt`, then add the deterministic correctness half of the dossier by running the §51.5 FX command into `work/chapters/ch51/repro.json`:

| Shape | Reruns | Min median | Max median | Across-run range | Mean within-run range | All ≥ 2×? | Within ±10% of 3.361423 |
|---|---:|---:|---:|---:|---:|---|---|

Is the across-run range larger or smaller than the within-run range at each shape, and what does that tell you about which number a reviewer will reproduce?

## 51.6 Etiquette and reputation: reliability is observable

> **Mental model**
>
> ```text
> small promise -> delivered evidence -> useful review -> sustained ownership
>        ^                                                    |
>        +---------------- honest limits ---------------------+
> ```
>
> **Model:** Reputation accumulates when other people can predict your follow-through.
>
> **Replaces:** “One clever patch makes me a trusted maintainer.”
>
> **Do now:** Find an unresolved comment on your own work and write the concrete next action needed to close it.

**What actually happens, step by step.** You make a bounded proposal. You deliver evidence consistent with that proposal. Review exposes an omission. You address it or narrow the claim. Later, a related failure appears and you help investigate. Other contributors learn what you understand and whether they can rely on you. This is a practical model of collaboration, not a formula guaranteeing a role.

Reliability includes stopping. If you cannot finish, say what you learned, which branch or reproduction remains usable, and what is still uncertain. Do not leave an issue looking actively owned when you have abandoned it. If another contributor solves it first, test their solution or move on. The project's objective is a resolved problem, not preserving your claim to the patch.

A reviewer notices useful specifics: a reproduction that removes a model download, a counterexample to a proposed optimization, a test that catches an API regression, or a clear explanation of why a change belongs in another layer. These actions reduce uncertainty. Repeatedly asking for updates, tagging unrelated people, or submitting speculative rewrites increases coordination cost without providing new evidence.

Becoming a reviewer starts before you have formal permissions. Reproduce a proposed change and report the exact command and result. Ask about a concrete edge case. Separate blocking correctness concerns from optional preferences. If you are unsure, phrase the uncertainty precisely: explain the condition you think might fail and how to test it. Do not copy a generic checklist into someone's PR and call that review.

To practise, take the local FX prototype. A useful review asks whether filtering discards helper-function attribution and requests a counterexample. A weak review says “needs more tests” without identifying the behavior at risk. A harmful review asserts that numerical equality proves the patch correct, because it ignores the reported metadata contract. Your job is to help the author and maintainer make a better decision.

A path toward maintenance is to keep understanding a subsystem after your own change lands. Help with regressions, read adjacent changes, explain interfaces, and maintain tests. Formal authority remains the project's decision. **[from docs]** [llama.cpp's contributor roles](https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md) and [Triton's governance](https://github.com/triton-lang/triton/blob/main/CONTRIBUTING.md) describe different structures. Do not assume a contribution count automatically grants permissions.

Red flags are behaviors, not personality types: claiming tests you did not run, hiding benchmark regressions, presenting generated work you cannot explain, ignoring existing contributors, and treating review as an obstacle to a résumé entry. Another is refusing to distinguish a local prototype from a validated fix. This chapter keeps that distinction visible even where the prototype's output looks satisfying.

When you disagree, make the disputed contract explicit. A maintainer may optimize for API stability while you optimize for a cleaner implementation. Both arguments can be internally reasonable but answer different questions. State the tradeoff, provide the smallest discriminating example, and accept that the project owns its design. If you need a different direction, maintain a clearly described fork rather than repeatedly reopening a settled discussion.

## 51.7 A six-month plan built around evidence

> **Mental model**
>
> ```text
> reproduce -> bounded contribution -> review -> deeper ownership
>      |                                            |
>      +-> monthly evidence review <- case study <--+
> ```
>
> **Model:** Plan the skills and artifacts you control; treat merges as externally decided outcomes.
>
> **Replaces:** “A fixed PR quota guarantees progress.”
>
> **Do now:** Choose one primary project and subsystem, then enter a reproducible first task in the tracker.

**What actually happens, step by step.** Select a project you genuinely use. Establish a local test path. Learn a subsystem through a bounded failure. Prepare a contribution and follow its review. Learn to review adjacent changes. Attempt a measurement-driven improvement once you understand the baseline. Periodically publish a concise case study that credits collaborators and distinguishes measured results from plans.

The proposed schedule lives in [`oss_tracker.md`](../code/research/oss_tracker.md). Its months are planning bins, not estimates of acceptance or promises about career outcomes. Move the gates if your available time changes. If source builds consume the entire period, reduce scope to a component with a workable local test path; do not silently skip reproducibility.

During the opening month, aim to explain a call path and reproduce an issue without assistance. In the next phase, prepare a small fix or regression test, then follow review rather than abandoning it for a new ticket. Use the middle of the plan to inspect neighboring work and provide an evidence-based review. Later, attempt performance work only after identifying the bottleneck and defining correctness. Finish by maintaining earlier changes and writing what you learned.

This is deliberately not a plan to contribute to every project in the title. Context switching has a cost: different build systems, abstractions, test matrices, and reviewer expectations. Choose another project when it supports a specific research question or removes a concrete blocker. Familiarity with a subsystem is more useful than shallow familiarity with many repository names.

Use [Chapter 36.1](36_experiments_one_gpu_to_many.md#the-run-directory-contract) for configurations and evidence storage, and [Chapter 37.1](37_capstone_training_runs.md#371-own-the-experiment-before-owning-the-result) for owning the run before interpreting it. Apply the same discipline to performance comparisons: distinguish timing samples from independent machines or training seeds. Repeating a microbenchmark does not create independent evidence about model quality. Keep that distinction when you later study evaluation statistics.

### 🛠 Build: the artefact

Keep a contribution dossier in `work/chapters/ch51/`: the issue snapshot and base revision you worked from; `repro.json` (the FX three-condition run); the `bench/` directory from the 🔬 block with its `summary.txt`; any exact diff or proposed test; a `README.md` with one line per artefact and the claim it supports; and your `log.md` and `abstract.md`. The README's last paragraph states the remaining uncertainty, including which proposed changes are unvalidated. Compare with the author's evidence in `runs/51/` (`REPORT.md`, `repro.json`, `bench.json`) — compare, do not copy; your files have different names on purpose. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import glob, json, pathlib, re
d = pathlib.Path('work/chapters/ch51')
runs = sorted(glob.glob(str(d / 'bench/recorded_r*.json')))   # absent until you run the 🔬 commands
assert len(runs) >= 5, f'need five fresh-process reruns at the recorded shape, found {len(runs)}'
assert len(glob.glob(str(d / 'bench/wide_r*.json'))) >= 3, 'need three reruns at 16 x 65536'
summary = (d / 'bench/summary.txt').read_text()
assert 'within_10pct_of_published=' in summary and 'across_run_range=' in summary, 'regenerate summary.txt'
rows = json.loads((d / 'repro.json').read_text())['rows']
assert len(rows) == 3, 'repro.json: run the §51.5 FX command into your dossier'
readme = (d / 'README.md').read_text().lower()
assert 'uncertain' in readme or 'unvalidated' in readme, 'README.md: state what remains unvalidated'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert 'We reran a published single-run speedup' not in abstract, 'write your own abstract; do not copy the reference'
print('Chapter 51 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 51 done-when: PASS`. On a fresh clone it fails at once, because `work/chapters/ch51/bench/` does not exist until you run the 🔬 block; it keeps failing until your log holds the prediction you wrote before running and its score, your abstract is your own (120–180 words), and the README names what is still unvalidated. Another person should then be able to reproduce your central observation from the directory alone. A public contribution is optional until that gate passes; the portfolio index (local/historical artifact omitted) collects the dossier for [Chapter 50](50_producing_public_work.md).

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — the library softmax was at least N× faster at the recorded shape in every fresh-process rerun, and the published single number was (or was not) reproducible to ±10%; **why** — the decomposed baseline launches several operations and materializes intermediates, so it does more work per call; **evidence** — your five medians, the across-run range against the within-run range, and the wide-shape reruns; **caveat** — one CPU, one machine state, a rehearsal function rather than an upstream patch, and five reruns giving a range rather than an interval. Fill it from `work/chapters/ch51/bench/summary.txt`, not from the author's numbers.

Whiteboard task: draw model source, tracer, graph nodes, raw stack metadata, readable printer, and numerical execution. Mark the observations that locate the FX failure and the boundary you would change next. Then, beside it and from memory, draw the two spreads from your 🔬 run (within-run and across-run) on one axis and label which one a reviewer reproduces.

Write a 150-word abstract of your own result in `work/chapters/ch51/abstract.md`: the precise claim, your numbers, and its hedge. The author's abstract, as a model of structure rather than text to copy:

> We reran a published single-run speedup the way a pull-request reviewer would. The harness compares a library softmax with a decomposed stable softmax on a float32 CPU tensor, checks both against a float64 reference, and reports the median of nine order-alternated paired timing ratios. The published run gave 3.361423. Five fresh-process reruns at the same 256 by 512 shape on an x86 laptop under background load gave medians from 3.395 to 3.861; all exceeded the pre-stated 2.0 threshold, but only three of five fell within ten percent of the published value. The spread across processes, 0.467, was about the size of the spread of pair ratios within one run, 0.477. At 16 by 65,536 columns, three reruns ranged from 2.725 to 3.251. The claim that the candidate is at least twice as fast survived every rerun; the published number should be reported as a range together with the machine state, not as a single value.

Research discussion:

- “Why not enable the FX prototype everywhere?” *It can discard useful non-forward context; this example does not establish compatibility.*
- “What would refute your FX diagnosis?” *Ordinary recording displaying the expected lines on the tested revision would refute the observed failure; a different metadata consumer failing under the prototype would reject its generalization.*
- “Why use an old issue?” *Its age does not establish validity; current reproduction and overlapping work determine the next action.*

**The senior-researcher follow-up** — the one question a maintainer asks after your two minutes: “Your across-run range at the wide shape changed several-fold between two sessions on the same laptop. What is your variance actually measuring?” *A good answer admits that five reruns sample the machine state of one afternoon, not the population of machines a library serves. It names the uncontrolled factors (background load, frequency scaling, thread placement, memory-bandwidth contention at 65,536 columns), proposes a cheap control (pin threads with `taskset`, rerun on an idle machine, interleave the two shapes so drift hits both), and keeps the reported claim at the level the evidence supports: "at least 2×", not "3.36×".*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch51/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before running), setup (command, torch version from any `bench/*.json`, machine and what else was running), result (both rows of your table, with a link to `bench/summary.txt`), surprise, decision and next. Record which evidence you generated and which came from an issue reporter, and state that no upstream PR was submitted.

**Score the prediction** on a `Prediction score:` line: **hit** if your predicted minimum speedup in (a) is within ±10% of your measured minimum *and* your call on (b) was right; **near** if only one of those holds; **miss** if neither. Score part (c) separately and say whether a second session would have given the same answer. Do not rewrite the prediction after seeing the table.

Open questions — real ones, each with a place to pursue it:

- Which frame-selection rule preserves helper-function context in FX readable graphs without discarding what other metadata consumers need? Pursue it as a scoped project in [Chapter 52](52_your_research_project.md).
- When does an isolated kernel speedup move end-to-end serving latency at all? See the [inference-systems explainer](../paper/explainers/pope_efficiently_scaling_inference_2211.05102.md) and the profiling discipline of [Chapter 32](32_profiling_and_optimization.md).
- How many fresh-process reruns, over which sources of variation, should a reviewer require before accepting a performance claim? [Bouthillier et al.](../paper/explainers/bouthillier_benchmark_variance_2103.03098.md) frame the question for training; [Chapter 59](59_evaluating_systems.md) treats systems measurement.
- Which numerical checks protect a distribution-preserving optimization? See the [speculative-sampling explainer](../paper/explainers/chen_speculative_sampling_2302.01318.md).

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch51/log.md ABSTRACT=work/chapters/ch51/abstract.md \
  RESULTS=work/chapters/ch51/bench/summary.txt RAW=work/chapters/ch51/bench/recorded_r1.json \
  > work/chapters/ch51/critique_prompt.txt
```

Ask the reviewer to distinguish a reproducible lower bound from an unsupported point claim, and a sound local diagnosis from a claim of upstream readiness. Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering).

### Chapter verification

**[run here]**:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest -q code/research/test_research_51.py
```

```text
.......                                                                  [100%]
7 passed in 1.23s
```

These checks exercise the CPU experiment, benchmark records and correctness, CLI help, template fields, and correspondence between the documentation patch and local worktree. They do not replace upstream CI or validate the proposed production patch. The report records sources, commands, limitations, and suggested cross-links.

## ✅ Check yourself

1. Why can a correct PR be rejected? *It may not fit the project's scope, compatibility obligations, or available maintenance capacity.*
2. What does a newcomer label fail to tell you? *Whether the issue is reproducible now, unclaimed, suitably scoped, or testable on your hardware.*
3. What should you record before editing? *The base revision, environment, actual import or executable path, and a baseline reproduction or relevant test.*
4. Why did numerical equality miss the FX defect? *The contract concerned readable source attribution, which can fail while execution remains correct.*
5. What distinguishes the forward-only prototype from a validated fix? *It restores this example but has not established compatibility for other frame patterns and metadata consumers.*
6. Why can paired median speedup differ from the ratio of median latencies? *Ratios are computed within pairs before taking their median; these operations do not generally commute.*
7. What makes an atomic commit useful? *It presents one coherent behavior change with the evidence needed to review it, without unrelated edits.*
8. What should happen when someone else already has an active fix? *Inspect their work, coordinate, and contribute useful tests or review instead of automatically opening a duplicate.*

## Sources

Accessed 2026-12-08. Contribution policies change often: re-read the project's guide on the day you contribute. The check notes are in `runs/review_20261208/aud-47-55/sources_checked_49_51.md`.

**Primary sources**

1. PyTorch, `CONTRIBUTING.md`, <https://github.com/pytorch/pytorch/blob/main/CONTRIBUTING.md>; RFC repository, <https://github.com/pytorch/rfcs/blob/master/README.md>. Used in §51.2 and §51.4.
2. vLLM, "Contributing to vLLM", <https://docs.vllm.ai/en/latest/contributing/> (source: `docs/contributing/README.md` in the repository). Used in §51.2 and §51.4.
3. Hugging Face Transformers, `CONTRIBUTING.md` <https://github.com/huggingface/transformers/blob/main/CONTRIBUTING.md>, `Makefile` <https://github.com/huggingface/transformers/blob/main/Makefile>, testing guide <https://github.com/huggingface/transformers/blob/main/docs/source/en/testing.md>. Used in §51.2 and §51.4.
4. llama.cpp, `CONTRIBUTING.md` <https://github.com/ggml-org/llama.cpp/blob/master/CONTRIBUTING.md>, `AGENTS.md` <https://github.com/ggml-org/llama.cpp/blob/master/AGENTS.md>, build guide <https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md>. Used in §51.2, §51.4 and §51.6.
5. Triton, `CONTRIBUTING.md` <https://github.com/triton-lang/triton/blob/main/CONTRIBUTING.md>; tutorials <https://triton-lang.org/main/getting-started/tutorials/index.html>. Used in §51.2 and §51.6.
6. Hugging Face Datasets `CONTRIBUTING.md` <https://github.com/huggingface/datasets/blob/main/CONTRIBUTING.md>, PEFT contribution guide <https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/contributing.md>, TRL `CONTRIBUTING.md` <https://github.com/huggingface/trl/blob/main/CONTRIBUTING.md>. Used in §51.2 and §51.4.
7. GitHub Docs, "About forks", <https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/working-with-forks/about-forks>. Used in §51.4.
8. Git, `git-push` manual, `--force-with-lease`, <https://git-scm.com/docs/git-push>. Used in §51.4.
9. The GitHub issues and pull requests listed in §51.3, linked there by number. Their states are a dated snapshot (2026-10-06); this audit did not re-fetch them.

**Secondary sources to expand with**

- Chacon and Straub, *Pro Git* (2nd edition), chapters on branching, rebasing and contributing to a project.
- GitHub Docs, "Contributing to a project" and the pull-request review pages: the hosted mechanics behind §51.4.
- The Developer Certificate of Origin text and the project's CLA, where one applies: what a sign-off certifies.
- Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks" (2021): the variance question behind the 🔬 block.

**Unverified claims**

- The issue and pull-request states in §51.3 (assignment, open or merged, labels) as of today.
- The release-rhythm and review-allowance table in §51.2 (already labelled as my estimate).

Previous: [Chapter 50: Producing public work: repos, write-ups, posts, talks ←](50_producing_public_work.md)

Next: [Chapter 52: Your first original research project: a 12-week plan →](52_your_research_project.md)
