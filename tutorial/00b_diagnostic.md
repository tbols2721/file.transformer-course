# Entry diagnostic: where to start, and how far you have come

> **Time:** 60–90 minutes, in one sitting. Take it before you start and again every three months.
> **You need:** paper and a pencil; the laptop repo with `.venv`; for part C, SSH access to the Spark (`learner@192.0.2.11`); a timer.
> **Code:** [`code/research/diagnostic_check.py`](../code/research/diagnostic_check.py) checks part B; the scoring table at the end maps your score to a path in [Chapter 38](38_study_guide.md) and to the [skills matrix](../code/research/skills_matrix.md).

This is not an exam you pass or fail. It is a measurement of where you are, taken the same way each time, so that in three months you can see what changed. Four parts, ten items each: **A** math by hand, **B** code from a blank terminal, **C** Linux and the GPU, **D** reading research. Answers for A, C and D sit in collapsed blocks under each item; part B is judged by a script.

**Rules.** Closed book: no chapters, no search, no AI assistant. Write every answer *before* you open its block. Give yourself 1 point only if the whole answer is right (a correct number with a wrong reason scores 0). Stop each part at its time box and score what you have; unfinished items score 0. Save everything under `work/diagnostic/YYYY-MM-DD/`.

**🧭 Mental model**

```
 you ──► 40 items (A math · B code · C machine · D research) ──► score per part (/10) and total (/40)
                                    │                                      │
                      B: your files ─► diagnostic_check.py ─► score.json    ▼
                                                        Chapter 38 path + first chapter + skills-matrix levels
                                    (every 3 months: same items, compare the four part scores)
```

- **The model:** four separate scores route you separately. A strong programmer with weak math gets a different first week from a mathematician who has never used SSH.
- **Misconception it replaces:** "I should start at Chapter 1 and see how it goes." Starting where your weakest skill needs you saves weeks of frustration later (Chapter 8 and Chapter 15 are the first walls).
- **Prove it** (the checker accepts correct code: its own reference solutions, written to a temporary folder) **[run here]**:

```bash
.venv/bin/python code/research/diagnostic_check.py --self-test | tail -3
```

```
PASS    c09 c09_numerical_grad.py        
PASS    c10 c10_adam.py                  
score 10/10
```

What happens when you check your own files: for each item the checker starts a *new* Python interpreter (`subprocess.run([sys.executable, …, "--_one", item, file])`), which loads your file with `importlib` (your file runs top to bottom once, exactly as `import` would), finds the required functions and runs that item's assertions; the child prints a one-line JSON verdict and exits. A crash, an infinite loop (10-second timeout) or a stray global in one file therefore cannot affect any other item. The parent collects ten verdicts, prints a table and writes `score.json`.

---

## Part A: math by hand (10 items, 25 minutes)

Pencil and paper only. Exact fractions or three significant figures.

**A1.** $q=(1,2,0)$, $k=(2,-1,3)$. Compute $q\cdot k$. If $Q$ is $5\times64$ and $K$ is $7\times64$, what is the shape of $QK^\top$?

<details><summary>Answer</summary>

$q\cdot k = 2-2+0 = 0$. $QK^\top$ is $5\times7$: one score for every (query, key) pair. Review: [Chapter 2 §2.3–2.6](02_math_from_zero.md); [Math Foundations 2](00_math_foundations_2_linear_algebra.md).
</details>

**A2.** Compute $\operatorname{softmax}(\ln 1, \ln 2, \ln 5)$. What happens to the result if you add 10 to every score? If you double every score?

<details><summary>Answer</summary>

$e^{\ln 1}, e^{\ln 2}, e^{\ln 5} = 1, 2, 5$, sum 8, so $(1/8, 2/8, 5/8) = (0.125, 0.25, 0.625)$. Adding a constant changes nothing (it cancels in the ratio). Doubling squares the unnormalised weights, $(1,4,25)/30$: the distribution sharpens. Review: [Chapter 2 §2.9](02_math_from_zero.md).
</details>

**A3.** The components of $q$ and $k\in\mathbb R^{d_k}$ are independent with mean 0 and variance 1. What are the mean and variance of $q\cdot k$? Why does the paper divide by $\sqrt{d_k}$?

<details><summary>Answer</summary>

Mean 0, variance $d_k$ (a sum of $d_k$ independent products, each of variance 1). For $d_k=64$ the standard deviation is 8, which pushes softmax into saturation where gradients vanish; dividing by $\sqrt{d_k}$ restores variance 1. Review: [Chapter 8 §8.2](08_math_deep_dive.md).
</details>

**A4.** Let $\sigma(x)=1/(1+e^{-x})$. Compute $\sigma'(0)$. Then compute $\frac{d}{dx}(3x+1)^2$ at $x=1$ with the chain rule.

<details><summary>Answer</summary>

$\sigma'(x)=\sigma(x)(1-\sigma(x))$, so $\sigma'(0)=\tfrac12\cdot\tfrac12=\tfrac14$. Chain rule: $2(3x+1)\cdot 3$ at $x=1$ is $2\cdot4\cdot3=24$. Review: [Chapter 2 §2.10](02_math_from_zero.md); [Math Foundations 3](00_math_foundations_3_calculus_optimization.md).
</details>

**A5.** A model outputs probabilities $p=(0.7, 0.2, 0.1)$ and the correct class is the first. What is the cross-entropy loss in nats? What is its gradient with respect to the logits?

<details><summary>Answer</summary>

$-\ln 0.7 \approx 0.357$ nats. Gradient $p-y=(0.7-1,\ 0.2,\ 0.1)=(-0.3,\ 0.2,\ 0.1)$. Review: [Chapter 2 §2.12](02_math_from_zero.md); [Chapter 8 §8.4](08_math_deep_dive.md).
</details>

**A6.** Compute $\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}0&1\\1&0\end{pmatrix}$. What is $(AB)^\top$ in terms of $A^\top$ and $B^\top$?

<details><summary>Answer</summary>

$\begin{pmatrix}2&1\\4&3\end{pmatrix}$ (the second matrix swaps columns). $(AB)^\top=B^\top A^\top$. Review: [Chapter 2 §2.6](02_math_from_zero.md).
</details>

**A7.** How many parameters (weights and biases) does a linear layer from 512 to 2048 features have? How many does the paper's position-wise feed-forward network (512 → 2048 → 512, with biases) have?

<details><summary>Answer</summary>

$512\cdot2048+2048 = 1{,}050{,}624$. FFN: $1{,}048{,}576+2{,}048+1{,}048{,}576+512 = 2{,}099{,}712$. Review: [Chapter 8 §8.12](08_math_deep_dive.md).
</details>

**A8.** A language model's validation loss is 2.0 nats per token. What is its perplexity? What is the loss in bits per token?

<details><summary>Answer</summary>

Perplexity $e^{2}\approx 7.39$. Bits: $2/\ln 2\approx 2.885$. Review: [Chapter 16 §16.7](16_probability_and_information_theory.md).
</details>

**A9.** What is the entropy, in bits, of a uniform distribution over 8 tokens? Of the distribution $(\tfrac12,\tfrac14,\tfrac14)$?

<details><summary>Answer</summary>

$\log_2 8 = 3$ bits. $\tfrac12\cdot1+\tfrac14\cdot2+\tfrac14\cdot2 = 1.5$ bits. Review: [Chapter 16 §16.5](16_probability_and_information_theory.md); [Math Foundations 4](00_math_foundations_4_probability_statistics_information.md).
</details>

**A10.** Use $C\approx 6ND$ for a model with $N=10^7$ parameters trained on $D=1.9\times10^8$ tokens. How long would that take at 98 TFLOPS with perfect utilisation? The Spark actually trains the 10M configuration at about 63.5K tokens/s; what utilisation does that imply?

<details><summary>Answer</summary>

$C = 6\cdot10^7\cdot1.9\times10^8 = 1.14\times10^{16}$ FLOPs; $1.14\times10^{16}/9.8\times10^{13}\approx 116$ s. At 63.5K tokens/s: $1.9\times10^8/6.35\times10^4\approx 2{,}992$ s (about 50 minutes), so utilisation $\approx 116/2992\approx 3.9\%$ with this round $N$. Chapter 28 §28.8 gets 4.6% with the exact parameter count. Review: [Chapter 22 §22.5](22_scaling_and_systems.md); [Chapter 28](28_dgx_spark_and_nvidia_platform.md).
</details>

---

## Part B: code from a blank terminal (10 items, 25 minutes)

Create the ten stub files, then fill them in **without** opening any chapter or other code. NumPy and plain Python only.

```bash
.venv/bin/python code/research/diagnostic_check.py --init work/diagnostic/YYYY-MM-DD
.venv/bin/python code/research/diagnostic_check.py --list          # the ten contracts
# … write your code in the ten files …
.venv/bin/python code/research/diagnostic_check.py work/diagnostic/YYYY-MM-DD
```

Each stub begins with its contract as a comment. `--init` never overwrites a file that exists.

| Item | File | Write | Where it is taught |
|---|---|---|---|
| B1 | `c01_char_vocab.py` | `char_vocab(text)` → `(stoi, itos)`; `encode`; `decode` | [Ch 4](04_coding_from_zero.md); [Ch 19](19_build_a_modern_gpt.md) |
| B2 | `c02_softmax.py` | numerically stable softmax over the last axis | [Ch 2 §2.9](02_math_from_zero.md) |
| B3 | `c03_causal_mask.py` | boolean $(T,T)$ causal mask | [Ch 6](06_attention_intuition.md) |
| B4 | `c04_attention.py` | scaled dot-product attention with an optional mask; masked weights exactly 0 | [Ch 6](06_attention_intuition.md); [Ch 9](09_build_it_yourself.md) |
| B5 | `c05_heads.py` | `split_heads` $(B,T,D)\to(B,h,T,D/h)$ and its inverse | [Ch 8 §8.8](08_math_deep_dive.md) |
| B6 | `c06_layer_norm.py` | LayerNorm over the last axis with $\gamma,\beta$ | [Ch 3](03_neural_networks_from_zero.md); [Ch 15 §15.5](15_backprop_by_hand.md) |
| B7 | `c07_positional_encoding.py` | the paper's sinusoidal encoding | [Ch 7](07_transformer_architecture.md); [Ch 8 §8.7](08_math_deep_dive.md) |
| B8 | `c08_cross_entropy.py` | mean cross-entropy from logits and its gradient | [Ch 8 §8.4](08_math_deep_dive.md) |
| B9 | `c09_numerical_grad.py` | central-difference gradient of a scalar function | [Ch 15 §15.10](15_backprop_by_hand.md) |
| B10 | `c10_adam.py` | one Adam step with bias correction | [Ch 10 §10.4](10_training_and_inference.md); [Ch 18 §18.3](18_optimization_deep_dive.md) |

Your score is the checker's `score N/10`. A `FAIL` line names the assertion that failed (for example "masked weights must be exactly 0"); fix nothing during the diagnostic, but copy the failures into your log: they are your first week's study list.

---

## Part C: Linux and the GPU (10 items, 15 minutes)

Run each command on the Spark (or on the machine named), compare the *shape* of your output with the expected one, and answer the question. One point when the command ran, the output had the expected shape, and your answer is right. The expected outputs are the transcripts the chapters recorded on `example-gpu-host` on 2026-10-06; your numbers (load, used memory, PIDs, dates) will differ. Items marked **[expected]** were not run by the chapters in exactly this form.

**C1.** `hostname; uname -m` — Expected **[run on the Spark; Day 0 GPU primer]**: `example-gpu-host` then `aarch64`. *Question:* what does `aarch64` mean for which PyTorch wheels you can install?

<details><summary>Answer</summary>

The CPU is 64-bit Arm; only wheels built for `aarch64` (manylinux `aarch64` tags) install, and CUDA builds must come from an index that publishes them (the `cu130` index). An x86 laptop's wheels or venv cannot be copied over. Review: [GPU primer](00_primer_gpu_quickstart.md); [Chapter 29](29_nvidia_dev_environment.md).
</details>

**C2.** `cd ~/file.transformer && source .venv/bin/activate && which python && echo $VIRTUAL_ENV` — Expected **[run on the Spark; Chapter 27]**: `/home/learner/file.transformer/.venv/bin/python` then `/home/learner/file.transformer/.venv`. *Question:* what did `activate` change?

<details><summary>Answer</summary>

It put `.venv/bin` at the front of `PATH` (and set `VIRTUAL_ENV` and the prompt) in the current shell only. Nothing is installed or started; a new shell or a `cron`/`systemd` job does not inherit it. Review: [Python/uv primer](00_primer_python_uv.md); [Chapter 27 §27.2](27_linux_and_ssh.md).
</details>

**C3.** `nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv` — Expected **[run on the Spark; Chapter 29 §29.2]**: a header line, then `NVIDIA GB10, 595.91.07, 12.1, [N/A]`. *Question:* why is `memory.total` `[N/A]`?

<details><summary>Answer</summary>

The GB10 has no separate GPU memory: CPU and GPU share one unified pool, so NVML does not report a dedicated framebuffer size. Use `free -g` and PyTorch's device properties instead. Review: [Chapter 28](28_dgx_spark_and_nvidia_platform.md).
</details>

**C4.** `.venv/bin/python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` — Expected **[expected; values from the Spark venv recorded in AUTHORING.md and the GPU primer]**: `2.14.1+cu130 13.0 True`. *Question:* `nvidia-smi` prints "CUDA Version: 13.2" and this prints 13.0. Which is wrong?

<details><summary>Answer</summary>

Neither. 13.2 is the newest CUDA driver API the driver supports (an upper bound); 13.0 is the runtime the PyTorch wheel was built with and carries with it. A runtime runs on any driver at least as new as it requires. Review: [Chapter 29 §29.2](29_nvidia_dev_environment.md).
</details>

**C5.** `free -g` — Expected **[run on the Spark; GPU primer]**: a `Mem:` line whose total is `121`. *Question:* why is this the number to watch before a large GPU job on the Spark?

<details><summary>Answer</summary>

Unified memory: the model, activations and the OS share this pool, so "available" here is the GPU job's real headroom. `free -g` reports GiB, rounded down. Review: [GPU primer](00_primer_gpu_quickstart.md); [Chapter 28](28_dgx_spark_and_nvidia_platform.md).
</details>

**C6.** `df -h /` — Expected **[run on the Spark; Chapter 27]**: a row `/dev/nvme0n1p2  3.7T  …  /`. *Question:* checkpoints filled the disk mid-run. Which two commands find the culprit?

<details><summary>Answer</summary>

`df -h` (which filesystem is full) and `du -sh ~/.cache/* runs/* | sort -h` (which directories are large); then delete old checkpoints or `uv cache clean`. Review: [Chapter 27](27_linux_and_ssh.md) troubleshooting table.
</details>

**C7.** `flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 .venv/bin/python code/day0/gpu_hello.py --mode info` — Expected **[run on the Spark; GPU primer]**: four lines, `torch=2.14.1+cu130 runtime_cuda=13.0`, `available=True count=1`, `name=NVIDIA GB10`, `capability=12.1 total_GiB=121.69`. *Question:* what do `flock` and `timeout` each do, and why is `flock` outside `timeout`?

<details><summary>Answer</summary>

`flock` waits for an advisory lock on the lock file's inode, so cooperating GPU jobs run one at a time; `timeout` kills the command if it runs too long. With `flock` outside, the time limit counts only the job's run, not the wait for the lock. The lock cannot stop a process that does not use it. Review: [`code/README.md`](../code/README.md); [Chapter 28b §28b.3](28b_spark_workstation_setup.md).
</details>

**C8.** `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` — Expected **[run on the Spark; Chapter 28b]**: only the header `pid, process_name, used_gpu_memory [MiB]` when the GPU is idle. *Question:* a row appears after you "killed" your run. What do you do?

<details><summary>Answer</summary>

The process (or a child) is still alive or exiting: read its PID from the row, check it is yours (`ps -o pid,user,cmd -p PID`), `kill PID`, and only then `kill -9`. Never kill a PID you have not identified. Review: [Chapter 27](27_linux_and_ssh.md) troubleshooting table.
</details>

**C9.** `tmux new -d -s diag 'sleep 120'; tmux ls; tmux kill-session -t diag` — Expected **[expected]**: `diag: 1 windows (created …)`. *Question:* why does a job inside tmux survive closing your laptop when a plain foreground job does not?

<details><summary>Answer</summary>

The job's terminal belongs to the tmux server on the Spark, not to your SSH session; when SSH disconnects, the kernel sends SIGHUP to the SSH session's processes, and the tmux server and its children are not among them. Review: [Chapter 27](27_linux_and_ssh.md); [Linux systems primer](00_primer_linux_systems.md).
</details>

**C10.** On the **laptop**: `ssh -f -N -L 8888:localhost:8888 learner@192.0.2.11; ss -tlnp | grep 8888` — Expected **[expected]**: a `LISTEN` row on `127.0.0.1:8888` owned by `ssh`. *Question:* which machine listens on 8888, and which machine interprets `localhost` in `localhost:8888`?

<details><summary>Answer</summary>

The laptop's `ssh` client listens on the laptop's loopback; the Spark's `sshd` opens the forwarded connection to *its own* `localhost:8888`. Review: [Chapter 27 §27.5](27_linux_and_ssh.md); [Chapter 27b](27b_networking_for_ml.md).
</details>

---

## Part D: reading research (10 items, 15 minutes)

Read two explainers, once each, then close them and answer: the [Chinchilla explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md) (about 10 minutes) for D1–D5 and the [Adam explainer](../paper/explainers/kingma_adam_1412.6980.md) (about 8 minutes) for D6–D10. Write each answer in one to three sentences. One point when your answer contains the reference's key element.

**D1.** State Chinchilla's main claim in one sentence, including the condition under which it holds.

<details><summary>Reference</summary>

At a fixed training-compute budget, the loss-minimising model grows parameters and training tokens in roughly equal proportion, for the studied recipe; "compute-optimal" means best predicted loss for that budget, not cheapest inference. Key element: *fixed compute* plus *roughly equal scaling of N and D*.
</details>

**D2.** What evidence supports the claim? Name two independent kinds.

<details><summary>Reference</summary>

Three estimation approaches agree (training-curve minima 0.50/0.50, IsoFLOP profiles 0.49/0.51, parametric fit 0.46/0.54, Table 2), against Kaplan's 0.73/0.27; and a direct test: 70B Chinchilla beats 280B Gopher at comparable compute (MMLU 67.6% versus 60.0%, Table 6).
</details>

**D3.** In an IsoFLOP comparison, what is held fixed, and what varies?

<details><summary>Reference</summary>

Training compute is fixed; model size varies, and token count varies inversely through $C\approx 6ND$.
</details>

**D4.** Name one gap or limitation the explainer gives.

<details><summary>Reference</summary>

Any of: few comparable experiments at the largest scale; a mostly single-pass data regime (repeated tokens differ); compute-optimal training ignores inference cost; 20 tokens per parameter is approximate and recipe-dependent.
</details>

**D5.** The abstract says 67.5% and Table 6 says 67.6%. What should a careful reader do?

<details><summary>Reference</summary>

Report the table's value, name the source, and note the discrepancy rather than silently picking one.
</details>

**D6.** State what Adam is, in one sentence, without calling it "better than SGD".

<details><summary>Reference</summary>

An update rule that keeps per-parameter running averages of the gradient and the squared gradient, corrects their zero-initialisation bias, and steps by the corrected mean divided by the square root of the corrected second moment.
</details>

**D7.** What kind of evidence does the paper present, and what can it not support?

<details><summary>Reference</summary>

Optimisation curves (logistic regression, MLPs, CNNs) against SGD, AdaGrad and RMSProp, plus a bias-correction ablation (§6.4); plotted curves rather than a headline table. It does not establish that Adam always converges or generalises better on non-convex problems.
</details>

**D8.** With $g=2$, $\beta_1=0.9$, $\beta_2=0.999$, $\alpha=0.001$, compute $m_1$, $v_1$, $\hat m_1$, $\hat v_1$ and the first update (ignore $\epsilon$).

<details><summary>Reference</summary>

$m_1=0.2$, $v_1=0.004$, $\hat m_1=2$, $\hat v_1=4$, update $-\alpha\cdot2/2=-0.001$.
</details>

**D9.** Name the explainer's warning about Adam's denominator.

<details><summary>Reference</summary>

The second moment is an average *raw* square, not a variance around the mean; and adding an L2 penalty to Adam's loss is not the same as decoupled weight decay (AdamW).
</details>

**D10.** Where in this program would you test a claim about Adam yourself, and with what?

<details><summary>Reference</summary>

[Chapter 18](18_optimization_deep_dive.md): `code/12_optimization_experiments.py` (toy surface comparing SGD, momentum and Adam; the L2-versus-decoupled-decay demonstration); or Chapter 10 §10.4 for the paper's settings.
</details>

---

## Scoring

Write your four part scores and the total in `work/diagnostic/YYYY-MM-DD/scores.md` next to the checker's `score.json`.

**Each part routes separately:**

| Part score | 0–4 | 5–7 | 8–10 |
|---|---|---|---|
| **A math** | [Track M](38_study_guide.md#track-m-math-prerequisites-10-weeks-in-parallel) from week 1: [math primer](00_primer_math.md), then [Math Foundations 1](00_math_foundations_1_numbers_algebra_functions.md) before Chapter 2 | Chapter 2 with Math Foundations 1–2 as reference; Track M weeks 3–8 alongside your path | Skim Chapter 2; go deep in Chapter 8 |
| **B code** | [Python primer](00_primer_python.md), [Python/uv primer](00_primer_python_uv.md) and [Chapter 4](04_coding_from_zero.md) before any lab | Chapter 4 quickly, then the [Chapter 9](09_build_it_yourself.md) lab | Straight to the labs (9, then 15 and 19) |
| **C machine** | [Linux/bash](00_primer_linux_bash.md) and [GPU](00_primer_gpu_quickstart.md) primers, then the [bash course](00_bash_fluency.md) levels 1–2 | [Chapter 27](27_linux_and_ssh.md) and [28b](28b_spark_workstation_setup.md); [Linux course](00_linux_mastery.md) levels 1–2 | Part III directly; take the "operate the machine" gate |
| **D research** | [Chapter 0](00_foundations_ai_ml_deep_learning.md) and [Chapter 1](01_the_big_picture.md); do every 🧠 and 📓 block carefully | Skim [Chapter 47](47_how_research_works.md) early for the vocabulary | You are ready for the research track once the core is done |

**The total picks the path and the first chapter** (paths are in [Chapter 38 §38.2](38_study_guide.md#382-choose-a-path)):

| Total /40 | Path | Start at |
|---|---|---|
| 0–15 | Path D (complete), from Day 0; add Track M if A ≤ 4 | [Linux/bash primer](00_primer_linux_bash.md), then [Chapter 0](00_foundations_ai_ml_deep_learning.md) |
| 16–27 | Path B (build) or Path D (complete) | Chapter 0 if D ≤ 4, else [Chapter 1](01_the_big_picture.md); apply the per-part rows above |
| 28–35 | Path A, B or C by goal | The first chapter your weakest part points to |
| 36–40 | Path C, or the research track | The gate of the Part before your target; any 🔬 blocks you have not done |

**Starting levels on the [skills matrix](../code/research/skills_matrix.md)** (the diagnostic can certify at most these; higher levels need the evidence the matrix describes):

| Skill | From | Starting level |
|---|---|---|
| Think | D | 0–3 → 1; 4–7 → 2; 8–10 → 3 |
| Do | C | 0–5 → 1; 6–10 → 2 |
| Build | B | 0–4 → 1; 5–10 → 2 |
| Speak | D, written quality of D1, D2, D6 (claim precise, evidence named, hedged) | 1, or 2 if all three are precise |
| Act | — | 1 (it is measured by your log, which starts now) |

**Every three months**, take the same four parts under the same rules, in a new dated folder, and compare part by part. A part that has not moved in three months is next quarter's focus. Bring both score files to the monthly mentor review ([MENTOR.md](../MENTOR.md)).

---

## Prerequisite gates (A to G)

The imported mathematics-and-Python course in [`prereq/`](../prereq/README.md) has seven assessments. They are deeper checks than part A above and route you to specific lessons. Use them when your part A or B score is below 8, or when a chapter's mathematics stops you. Chapter 38's [Track M](38_study_guide.md#track-m-math-prerequisites-10-weeks-in-parallel) schedules them.

<!-- BEGIN OAI PREREQUISITE GATES -->

Begin Chapters 0–1 without an exam. Use these gates when reaching the indicated mathematical or coding work. An experienced learner can attempt the assessment first; a beginner can follow the remediation sequence. The full calculus/probability assessments are substantial depth checks, not a short first-session quiz.

**Proposed integration scoring, not an original course claim:** award one point per numbered problem only when all requested parts, reasoning, units/domains and shapes are correct; otherwise zero. Count multipart problems once. Compare with the adjacent `_solutions.md` file only after a closed-book attempt. The routing threshold is **at least 80%, rounded up**, plus all essential checks below. This threshold is a curriculum choice, not a validated predictor of research ability. The original assessments demand repaired errors and transfer; a total score never overrides a conceptual error.

| Gate and destination | Assessment | Minimum | If below threshold, study first | Essential transfer check before continuing |
|---|---|---|---|---|
| A: arithmetic into Chapter 2 | [01 foundations](../prereq/assessments/01_foundations.md) | 16/20 | [001–008 foundations](../prereq/lessons/01_foundations) | Keep the denominator/base and units straight; distinguish pooled rates from averages of rates. |
| B: algebra into Chapters 2, 6–8 | [02 algebra](../prereq/assessments/02_algebra_core.md) | 15/18 | [009–020 algebra](../prereq/lessons/02_algebra) | Preserve a domain restriction, refute a false claim, and read a new sum's index bounds. |
| C: shapes into Chapters 6–9; depth into 17 | [03 linear algebra](../prereq/assessments/03_linear_algebra.md) | 13/16 | [021–030 linear algebra](../prereq/lessons/03_linear_algebra) | Derive a projection and a nonsquare product; explain why a shape-correct computation can still be wrong. |
| D: coding into Chapter 4 and lab 9 | [04 Python](../prereq/assessments/04_python_core.md) | 12/15 | [031–036 Python](../prereq/lessons/04_python) | Trace aliasing; implement a contract and test an invalid input; distinguish parsing from validation. |
| E: deeper derivatives into Chapters 8, 15 | [05 calculus core](../prereq/assessments/05_calculus_core.md) | 16/20 | [037–046 calculus](../prereq/lessons/05_calculus/037_real_numbers_sequences_and_completeness.md) | Independently redo changed versions of problems 17–20: JVP/VJP, shared nodes, loss denominator and regularization. |
| F: probability into Chapter 16; evaluation in 10/19/24 | [06 probability](../prereq/assessments/06_probability_core.md) | 20/24 | [051–058 probability](../prereq/lessons/06_probability) | State the conditioning event; retain covariance; explain why validation selection changes the evidence. |
| G: arrays into Chapters 9, 15, 19 | [07 scientific Python](../prereq/assessments/07_scientific_python.md) | 13/16 | [059–062 scientific Python](../prereq/lessons/07_scientific_python/059_iterators_generators_and_batching.md), then 063–064 for actual NumPy | Trace object ownership and derive the reverse sum for a broadcast; average the stated objective exactly once. |

If below the minimum, complete the listed lessons and their checkpoints before retrying the corresponding gate. If above the minimum but an essential check fails, remediate that concept and demonstrate a fresh example before advancing. Correct every missed assessment question; do not claim completion by memorizing its solution.

For targeted repair use the assessments' existing remediation lists: algebra problems 1–3 → 009–010, 4–6 → 011–013, 7–10 → 014–015, 11–13 → 016–018, 14–16 → 019–020; calculus 1–3 → 037–038, 4–7 → 039–042, 8–14 → 043–044, 15–20 → 045–046; probability 1–4 → 051–052, 5–7 → 053, 8–13 → 054–055, 14–17 → 056, 18–21 → 057, 22–24 → 058. The original solutions provide finer remediation for foundations, linear algebra and Python.

For Chapter 18 add the worked checkpoints in lessons 047–048; assessment 05 does **not** certify Hessians or optimization. For Chapter 17 use the later QR/SVD lessons as depth work after gate C; its score is not evidence of numerical-library mastery. Gate G covers the exact-array reference through 062, not all NumPy contracts or array AD.

Every gate includes the [language assessment](../prereq/assessments/01_language.md): read the notation aloud, translate a fresh example into code, name its assumptions and give a failure case. Save your attempt, error log, changed example, command/output and a two-minute explanation under your research log. Use [MENTOR.md](../MENTOR.md) for critique and retain your response. Record the gate evidence in the [skills matrix](../code/research/skills_matrix.md) (think and build rows).

Passing these gates prepares the next learning step; it does not establish mastery of Transformers, the entire prerequisite course, or research. There is no new global rule requiring all seven gates before the introductory chapters.

<!-- END OAI PREREQUISITE GATES -->

---

## Sources

The answer keys rest on the chapters they link to. The pages below were opened on 2026-12-08 for the claims that come from outside this repository.

**Primary sources**

1. Hoffmann et al., "Training Compute-Optimal Large Language Models", arXiv:2203.15556. <https://arxiv.org/abs/2203.15556>. The abstract gives 67.5% on MMLU and says model size and training tokens should be scaled equally (D1, D5).
2. Kingma and Ba, "Adam: A Method for Stochastic Optimization", arXiv:1412.6980. <https://arxiv.org/abs/1412.6980>. Adam uses adaptive estimates of lower-order moments (D6, D8).
3. OpenBSD manual, `ssh(1)`. <https://man.openbsd.org/ssh>. `-L` forwards a port on the local (client) host to a host and port on the remote side; `-N` runs no remote command; `-f` goes to the background (C10).
4. util-linux manual, `flock(1)`. <https://man7.org/linux/man-pages/man1/flock.1.html>. By default `flock` waits until the lock is available (C7).

**Secondary sources to expand with**

- The repository's own explainers for the two papers, linked in part D, and Chapters 27–29 for part C.

**Unverified claims**

Not checked against an official page in this review: the Table 2 and Table 6 values in D2 and the §6.4 reference in D7 (taken from the explainers, not from the paper PDFs); why NVML prints `[N/A]` (C3); the meaning of the two CUDA version numbers (C4); the SIGHUP explanation for tmux (C9).

---

Next: [Back to the hub →](00_START_HERE.md) · [Chapter 38: Study guide →](38_study_guide.md)
