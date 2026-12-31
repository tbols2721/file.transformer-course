# Chapter 37: Capstone: your training runs

> **Level:** 401. Assumes Chapters 17–19, 22–24, 27, 29, 32, 34 and 36.
> **Goal:** Execute, diagnose, measure and evaluate three training runs yourself: a GPT scaling study, the paper's WMT14 EN–DE base experiment, and pretrained-model adaptation with LoRA.
> **Code:** `code/capstone/` and the existing `code/lab_gpt/`, `code/wmt14/`, and `code/nvidia/` tools. · notebook: [notebooks/nb37_capstone_lora.ipynb](../notebooks/nb37_capstone_lora.ipynb)

Complete Chapter 34 §§34.6–8 once for cloud lifecycle and checkpoint backup, then use this chapter’s fixed run manifest and acceptance criteria.

---

### 🧠 Think: the question behind this chapter

Can you choose an optimizer setting before buying a longer run? Hoffmann and colleagues questioned allocating compute mainly to more parameters; [Chinchilla](../paper/explainers/hoffmann_chinchilla_2203.15556.md) makes training tokens and schedule part of the comparison. The tempting prior here is that a larger learning rate buys faster progress. Our narrower question holds the model and target budget fixed and asks whether that rate helps held-out predictions. This rehearsal uses the capstone's small model body, not its complete training budget. Every capstone run is also a timing measurement you will use to plan the next one, so the rehearsal records each arm's wall time too; comparing those times fairly is its own small research question, because arms run one after another in a single process.

Prediction: ____ (write it in your log before continuing). Commit to this test: At the fixed rehearsal budget, LR .003 will give lower validation loss than .0003 for every seed. Also predict: (a) which of the three rates (.0003, .001, .003) wins in each seed; (b) whether the first arm a process runs takes longer than the others, and if so by what factor ___×.

## 37.1 Own the experiment before owning the result

<div class="mental-model">

> **Mental model — what:**

```text
terminal -> Python executable -> venv packages -> repository files
```

> **Why:** A command has a machine, interpreter and working directory.
> **Misconception replaced:** A familiar filename means the same execution everywhere.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py identity
```

**[run locally on CPU]** Source: `runs/37/proof-identity.txt`; identity paths/architecture differ on the Spark.

```text
architecture: x86_64
venv: True
repository: /home/learner/Research/file.transformer
```

</div>

Your goal is to turn everything you have read into decisions you can explain. You execute every remote command in this chapter. The author ran only local CPU checks; no capstone GPU result exists yet. Blank cells in your notebook are deliberate: they are where your evidence belongs. A successful capstone includes failed predictions, provided you record the evidence and change the right variable.

**Local:** `/home/learner/Research/file.transformer` on x86. **Spark:** `$HOME/file.transformer` through `learner@192.0.2.11`. **Brev:** `$HOME/workspace/file.transformer`. Relative paths refer to the stated root; each terminal needs its own `cd`.

Start locally. These commands create a notebook only if one does not already exist and copy the new chapter helpers to the Spark without copying an incompatible virtual environment. `rsync` starts a sender locally and a receiver through SSH; they exchange file metadata, compare files and transfer changes. The destination slash denotes a directory. There is no deletion option here because deleting historical runs is not part of starting an experiment.

```bash
cd /home/learner/Research/file.transformer
mkdir -p runs/capstone
if [ ! -e runs/capstone/NOTES.md ]; then cp code/capstone/notes_template.md runs/capstone/NOTES.md; fi
rsync -az --exclude __pycache__ code/capstone/ learner@192.0.2.11:~/file.transformer/code/capstone/
ssh -o BatchMode=yes learner@192.0.2.11
```

The SSH request takes this path: your terminal passes characters to the local client; the client opens TCP port 22; the remote `sshd` authenticates your key and starts your user's shell. Interactive SSH gives you a remote terminal. Later, `ssh host 'command'` asks the remote shell to execute a command string, usually through its `-c` mechanism. That non-interactive shell does not necessarily read the same startup files as your interactive shell. This is why remote commands below specify a working directory and Python explicitly.

On the Spark, inspect the machine before selecting any GPU work. `nvidia-smi` reads driver information through NVIDIA's management library; its CUDA version describes driver capability, not the Python wheel you imported. `uptime` exposes load and `df` exposes available filesystem space. These are diagnostics, not training.

```bash
cd "$HOME/file.transformer"
mkdir -p runs/capstone
if [ ! -e runs/capstone/NOTES.md ]; then cp code/capstone/notes_template.md runs/capstone/NOTES.md; fi
uname -m
uptime
df -h .
nvidia-smi
```

**[expected from Chapter 36]** Source: `runs/36/REPORT.md`, identity checks; the prior GPU query returned:

```text
NVIDIA GB10, 595.91.07, [N/A], 0 %
```

Your full table differs in timestamp and process rows. If a GPU process belongs to another workload, defer training; an advisory lock cannot stop software that ignores it. Reserve the machine before Run B's Spark option. Put the date, host, paths, package versions and initial credit in the notebook. Budget about ten minutes **[expected, unverified]** for orientation, $0 rental cost. Download and electrical costs are outside the rental accounting used here.

## 37.2 Prove which Python and environment your job inherits

<div class="mental-model">

> **Mental model — what:**

```text
parent shell -> exported environ -> exec(child) -> Python getenv
```

> **Why:** Children inherit an environment snapshot when launched.
> **Misconception replaced:** Activation installs CUDA or retroactively changes running jobs.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py environment
```

**[run locally on CPU]** Source: `runs/37/proof-environment.txt`; identity paths/architecture differ on the Spark.

```text
None
parent
```

</div>

The goal is to know which interpreter executes the trainer. A virtual environment is a directory containing an interpreter entry point, installed packages and configuration pointing back to a base Python. Activation edits the current shell's `PATH` and sets `VIRTUAL_ENV`; it does not start a service, install a driver, or move your process onto a GPU. Calling `.venv/bin/python` directly already selects that interpreter.

On the Spark, use this diagnostic sequence before training. `command -v` resolves a name through the shell; `pyvenv.cfg` exposes the environment's base interpreter; importing torch reports the Python package and its bundled runtime version. The last command reads package metadata without installing anything.

```bash
cd "$HOME/file.transformer"
command -v python || true
source .venv/bin/activate
command -v python
cat .venv/pyvenv.cfg
.venv/bin/python -c 'import sys, torch; print(sys.executable); print(torch.__version__); print(torch.version.cuda)'
.venv/bin/python -c 'import importlib.metadata as m; print("peft present:", any(d.metadata["Name"].lower()=="peft" for d in m.distributions()))'
```

**[expected from Chapter 36]** Source: `runs/36/REPORT.md`, host identity; torch was:

```text
2.14.1+cu130
```

The prior Spark runtime was CUDA 13.0, while the driver advertised CUDA 13.2 (Chapter 29). Package versions may have changed. Record what you see, not what this chapter prints. If torch is a CPU build, stop and follow Chapter 29's environment procedure. If importing torch fails, capture the first exception before changing packages. A missing shared library is not a learning-rate problem.

What happens during import? Python searches its import path, locates torch's package and loads its extension modules. The dynamic loader resolves their shared-library dependencies. Pip's CUDA torch installation includes or depends on user-space NVIDIA runtime libraries; the actual driver library comes from the machine. `libcuda.so.1` ultimately talks to the kernel driver and device nodes. Setting `LD_LIBRARY_PATH` to an unrelated CUDA toolkit can override intended resolution. Do not copy that variable blindly from another machine. Chapter 29 explains the driver/runtime distinction; no toolkit recompilation is needed for this chapter's normal torch calls.

An environment variable follows a separate path. A shell assignment creates a shell variable. `export` marks it for inclusion in the environment copied when a child process starts. Python reads that copied value through `os.environ`. Changing the parent afterward does not rewrite an already-running child's environment. Set logging and cache variables before launching the job:

```bash
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/code"
export TORCHINDUCTOR_CACHE_DIR="$PWD/runs/capstone/inductor"
export TRITON_CACHE_DIR="$PWD/runs/capstone/triton"
```

These exports constrain CPU threads, flush logs promptly, allow module imports, and keep compilation caches inside the project. Each is a lever for process behavior; none changes the training objective. A tmux session created earlier may have inherited an older environment. Pass important settings in its launch command or its command file rather than trusting your current terminal.

In the notebook, record interpreter path, torch build, runtime, driver and any environment override. Also write one sentence explaining why an x86 venv cannot be rsynced onto an ARM Spark. This section needs no GPU training and costs $0; allow five minutes **[expected, unverified]**. Its stop condition is simple: do not proceed until the interpreter and repository paths are the intended ones.

## 37.3 Run A: make the small-model LR comparison fair

<div class="mental-model">

> **Mental model — what:**

```text
corpus windows -> B x T targets -> K backward passes -> one AdamW update
```

> **Why:** Accumulation changes memory scheduling while preserving target count.
> **Misconception replaced:** A smaller micro-batch necessarily means a smaller optimizer batch.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py batch
```

**[run locally on CPU]** Source: `runs/37/proof-batch.txt`; identity paths/architecture differ on the Spark.

```text
32 x 128 x 1 = 4096 tokens/update
8 x 512 x 1 = 4096 tokens/update
4 x 1024 x 1 = 4096 tokens/update
2 x 1024 x 2 = 4096 tokens/update
```

</div>

The goal is to compare three learning rates while holding everything else fixed. An optimizer update consumes a batch of training targets. With one process, batch size $B$, context length $T$ and accumulation count $K$, the nominal target exposures per update are $BTK$. A token exposure counts a character even if the model has seen that same character many times. It is not a count of unique training information.

Use 4,096 character targets per update throughout this scaling study. The small configuration uses $32\times128$; the medium uses $8\times512$; the large uses $4\times1024$. This holds the number of targets fixed while allowing the context length to match Chapter 19's size configurations. Context still changes the attention problem, so this is a controlled educational comparison, not a published scaling-law experiment. A stricter follow-up would also hold context fixed.

`code/nvidia/sweep.py` from Chapter 36 supports learning rates, seeds, steps and device, but fixes its model at 99,136 parameters and writes names already present in `runs/36`. You may inspect that interface without training:

```bash
PYTHONPATH=code .venv/bin/python -m nvidia.sweep --help
.venv/bin/python code/capstone/scaling.py --help
```

For this capstone, `scaling.py grid` implements the same sequential sweep pattern with the 1.1M configuration. It calls Chapter 36's `ExperimentConfig`, `run_experiment.train`, metrics logger and checkpoint code directly. Its output stays under the existing `runs/36` contract, using names beginning `capA-`. The notebook lives under `runs/capstone`; `plot` saves the figure and comparison table under `work/chapters/ch37`. Do not invent `--out` for the Chapter 36 runner: it has no such flag.

On the Spark, run the grid with the machine-wide lock. The outer lock covers all three children, which run sequentially. The timeout bounds the whole grid, not each update. If it expires, retain the existing artifacts and diagnose before resuming.

```bash
flock "$PWD/.gpu.lock" timeout 1800 .venv/bin/python code/capstone/scaling.py grid \
  --device cuda --steps 300 --tag paper-v1
```

The path of one update is now concrete. Python samples contiguous windows from the training partition. Each window becomes input characters and one-position-shifted target characters. CPU tensors move to CUDA; the torch dispatcher selects implementations; autocast chooses bf16 for eligible matrix operations; attention and feed-forward kernels execute on a CUDA stream. The causal mask prevents reading future targets. Cross-entropy compares predictions with the shifted labels. Backpropagation accumulates gradients, clipping bounds their norm, and AdamW changes the weights once. On the Spark CPU and GPU share physical memory capacity, but CUDA allocation, device placement and synchronization still exist.

**[expected from Chapter 36]** Source: Chapter 36 §36.5 (full records in `runs/36/sweep-launch.txt` on the Spark), its smaller 99K-model LR sweep, not measurements of this 1.1M grid:

```text
lr       seed best_val seconds
0.0003      0 3.2199 1.41
0.001       0 2.9058 1.47
0.003       0 3.0184 1.33
```

The lesson is that the largest LR did not win. Your grid prints JSON records and creates three separate runs; select the lowest validation loss at a comparable step, also noting the best loss over the trajectory. If every candidate has validation loss above 3.5 at step 300 **[expected diagnostic threshold, unverified]**, inspect corpus, vocabulary, warmup and train/validation split before increasing steps. If a candidate produces nonfinite loss, preserve its log and retry with a smaller LR and a fresh tag. Log all candidates, not only the winner. Run A reserves roughly one hour GPU time overall **[expected, unverified]**, with $0 rental cost; this grid's actual share comes from its timestamps.

## 37.4 Run A: grow the corpus before growing the model

<div class="mental-model">

> **Mental model — what:**

```text
unique text -> train/held-out split -> repeated windows -> train and validation loss
```

> **Why:** Repeated exposures are not new information.
> **Misconception replaced:** More optimizer steps on tiny text equal more language data.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py corpus
```

**[run locally on CPU]** Source: `runs/37/proof-corpus.txt`; identity paths/architecture differ on the Spark.

```text
paper characters: 61688
paper UTF-8 bytes: 61843
300-step token exposures: 1228800
```

</div>

The goal is to distinguish learning language from memorizing your input file. The raw paper contains 61,688 Unicode characters (61,843 UTF-8 bytes); the same source after the trainer’s whitespace collapse contains 39,652 characters, as Chapter 14 §14.1 distinguishes. This is not evidence that the source grew. Locally verified SHA256: raw UTF-8 `b217207e00a758cbb7f5d0cc18ad8ae4a7c52d74ca03d9273a143cdbfc9d4858`; normalized UTF-8 `b77ba33b6e65babb4bb848e69340e62f72c6975b2851034e490194af8749f229`. Compare losses only after matching preprocessing and the data hash.

Three hundred small-model updates expose 1,228,800 training characters. That already exceeds the entire paper many times, before accounting for its held-out partition. A 75M-parameter model can drive training loss down by learning peculiar sentences and notation. A falling training curve paired with a rising validation curve is overfitting: the optimizer is accomplishing its objective on the training partition while harming generalization. GPU utilization does not tell you this.

**[expected from Chapter 34]** Source: `runs/h100/session.log`, 10M lab GPT on the paper at batch 64, block 512; this is a different batch from this capstone:

```text
model: 9,482,112 parameters; 32,768 tokens per step
 step   train     val       lr   time
  100   0.621   2.691 7.83e-04     6s  *best
  200   0.034   3.853 1.00e-04    12s
```

Training nearly reached zero while validation got worse. That is the visual signature you seek in Chapter 19.9. The correct response is to keep the best-validation checkpoint, stop using the paper as evidence of broad language learning and supply more text. Lowering LR may postpone memorization, but it cannot create independent information.

For a free corpus, download Project Gutenberg's complete Shakespeare text on the Spark. `curl -fL` follows redirects and fails on HTTP errors; `--retry` handles transient failures. The download writes a source file. The one-line Python preparation reads UTF-8, normalizes line endings and writes the actual training file. Keep the source, including its license, and record provenance. Check the public-domain rules applicable where you live; [Project Gutenberg's ebook page](https://www.gutenberg.org/ebooks/100) identifies the edition (*The Complete Works of William Shakespeare*, "Public domain in the USA", a 5.4 MB plain-text file [from docs, 2026-12-08]) and download formats.

```bash
mkdir -p runs/capstone/data
curl -fL --retry 3 https://www.gutenberg.org/cache/epub/100/pg100.txt -o runs/capstone/data/shakespeare_source.txt
.venv/bin/python -c 'from pathlib import Path; p=Path("runs/capstone/data"); (p/"shakespeare.txt").write_text((p/"shakespeare_source.txt").read_text(encoding="utf-8-sig").replace("\r\n","\n"),encoding="utf-8")'
wc -c runs/capstone/data/shakespeare.txt
sha256sum paper/attention_is_all_you_need.txt runs/capstone/data/shakespeare.txt
```

Download commands are **[expected, unverified]**; inspect the text before training. Preserve source/license and checksum. A single author provides more data than the paper but insufficient diversity for full 100M pretraining.

For your own corpus, pass its UTF-8 text path through `--data` and record its provenance. Run all three sizes on the same larger file for comparable vocabulary and validation losses. On the paper, the character vocabulary had 104 entries; another corpus changes vocabulary and parameter count. The trainer makes a contiguous held-out tail. For a book corpus, that tail may be a different play or genre. Write the split interpretation in your notebook and inspect it before calling a validation improvement universal.

Chapter 18 recommends lower peak LR for larger models but specifies no universal exponent. Use $\eta_d=\eta_{128}\sqrt{128/d}$ as an explicit **[expected, unverified]** starting heuristic inspired by the paper's width scaling, then validate it.

## 37.5 Run A: scale, diagnose memory, and measure the speedup

<div class="mental-model">

> **Mental model — what:**

```text
Python -> dispatcher/autocast -> compiled or eager kernels -> CUDA stream -> GPU
```

> **Why:** Optimize how the same tensor operations execute, then measure them.
> **Misconception replaced:** Compile speedups automatically improve generalization.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py optimization
```

**[run locally on CPU]** Source: `runs/37/proof-optimization.txt`; identity paths/architecture differ on the Spark.

```text
CPU causal SDPA matches: True
score entries: 256
```

</div>

Carry your measured small LR into these commands. Set `BEST_SMALL_LR` to the winner in your notebook; 0.001 below is a starting example, not an instruction to ignore your result. Shell command substitution evaluates the Python arithmetic and places its printed value in a shell variable. Variables need not be exported when the shell substitutes them directly into command arguments.

```bash
BEST_SMALL_LR=0.001
MEDIUM_LR=$(.venv/bin/python -c "import math; print(float('$BEST_SMALL_LR')*math.sqrt(128/384))")
LARGE_LR=$(.venv/bin/python -c "import math; print(float('$BEST_SMALL_LR')*math.sqrt(128/768))")
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/capstone/scaling.py train \
  --size medium --device cuda --steps 300 --lr "$MEDIUM_LR" --tag bigger-v1 \
  --data runs/capstone/data/shakespeare.txt
flock "$PWD/.gpu.lock" timeout 1800 .venv/bin/python code/capstone/scaling.py train \
  --size large --device cuda --steps 300 --lr "$LARGE_LR" --tag bigger-v1 \
  --data runs/capstone/data/shakespeare.txt
```

The printed parameter count is authoritative: Chapter 19's “100M configuration” is 75,596,544 parameters with the paper vocabulary, and above 100M with a GPT-2-sized vocabulary.

If the large run reaches the timeout, keep its `last.pt`. Resume by adding `--resume` to the identical command, retaining steps, LR, tag, device and data. The helper reconstructs the same configuration and Chapter 36 checks it against the saved one. A timeout may leave metrics/checkpoints needing reconciliation if it interrupted a write. Read the first failure message instead of deleting the run. The checkpoint's SHA256 also prevents an accidental resume on changed data.

For an OOM, distinguish CUDA's allocated memory from total free unified memory. Use Chapter 32's bounded batch probe before escalating batch size:

```bash
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/nvidia/bench_optimizations.py sweep \
  --config 100M --batch 4 --block 1024 --batches 1,2,4 --steps 10 --warmup 2 --peak 98
```

The probe builds a fresh model and measures actual training steps at each candidate. It is not your training run and creates no evidence of convergence. If batch 4 fails, use the underlying configurable runner with batch 2 and accumulation 2, preserving 4,096 targets per update. The following is a fresh large-model alternative, with the same dimensions as the helper:

```bash
PYTHONPATH=code flock "$PWD/.gpu.lock" timeout 1800 .venv/bin/python -m nvidia.run_experiment \
  --name capA-large-oom-retry --device cuda --bf16 true --steps 300 --lr "$LARGE_LR" \
  --d-model 768 --layers 12 --heads 12 --kv-heads 4 --d-ff 2048 \
  --batch 2 --block 1024 --accum 2 --warmup 30 --data runs/capstone/data/shakespeare.txt
```

Now isolate the Chapter 32 optimization effect. The `fixes` command uses synchronized training-step timing with untimed warmup, rather than dividing a whole script's wall time by updates. It compares plain attention, SDPA and compiled variants at a fixed shape. The `--peak 98` argument chooses the Spark denominator measured in Chapter 28; it does not ask the GPU to run at that rate.

```bash
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/nvidia/bench_optimizations.py fixes \
  --config 10M --batch 64 --block 512 --steps 30 --warmup 5 --peak 98
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/capstone/scaling.py train \
  --size medium --device cuda --steps 300 --lr "$MEDIUM_LR" --tag bigger-sdpa-compiled-v1 \
  --sdpa --compile --data runs/capstone/data/shakespeare.txt
```

**[expected from Chapter 32]** Source: §32.9 and its optimization table; selected measured values, not a new capstone measurement:

```text
bf16 attention baseline: 511 ms/step
SDPA attention:          287 ms/step
SDPA + compile:          104 ms/step
```

The isolated compilation gain after SDPA is $287/104\approx2.76$, the cited 2–3× target. From the bf16 plain-attention baseline the combined gain is roughly 4.9×. Do not attribute 2.7× to the wrong denominator. Your batch-8 medium training comparison may differ from the batch-64 benchmark because shapes, logging and overhead differ. If the compiled variant is slower end to end, separate first-use compilation from steady state; if steady state is slower too, retain eager mode and explain the evidence. Notebook entries: every variant, timed shape, warmup, first-use time, memory peak and the exact speedup denominator. This section consumes the largest share of Run A's hour **[expected, unverified]**; stop at the reservation boundary rather than treating a short scaling study as full pretraining.

## 37.6 Run A: turn files into a defensible figure and throughput table

<div class="mental-model">

> **Mental model — what:**

```text
config + data hash -> trainer -> metrics/checkpoints -> plot and table
```

> **Why:** A result is an auditable chain of artifacts.
> **Misconception replaced:** A final loss copied into a notebook is enough to reproduce a run.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py artifacts
```

**[run locally on CPU]** Source: `runs/37/proof-artifacts.txt`; identity paths/architecture differ on the Spark.

```text
config round-trip: True
canonical output root: runs/36
```

</div>

Plotting is CPU work. Run it on the Spark after the GPU runs or copy the matching directories home and run locally. `MPLCONFIGDIR` keeps Matplotlib's cache under the project. The helper reads only `capA-*` directories under `runs/36`, writes `work/chapters/ch37/A_loss.png`, and writes a CSV table beside it (`--out` chooses another folder; the author's copies are in `runs/capstone/`). It does not overwrite the experiment metrics.

```bash
MPLCONFIGDIR="$PWD/runs/capstone/mpl" .venv/bin/python code/capstone/scaling.py plot
cat work/chapters/ch37/A_throughput.csv
```

**[run locally on CPU]** Source: `runs/37/cpu-scaling.txt`; two-step interface check, not a GPU prediction:

```text
run=capA-small-lr0.001-cpu-check device=cpu params=1120896 tokens/step=4096 start=0
```

The actual figure generated during your capstone contains your curves. Inspect it: a file existing is not proof that it plots the intended data. Each legend entry identifies a run name. Training and validation should be interpreted together; the provided figure plots validation while the JSONL retains training. Compare medium and large only when the corpus and vocabulary match. The paper grid can establish an LR starting point, but its validation values cannot be overlaid with Shakespeare as though they estimate the same distribution.

CSV throughput is cumulative targets/elapsed seconds, including evaluation/compilation but excluding some trailing checkpoint work; resume carries elapsed forward. It differs from isolated step timing. Record both definitions.

This table is where Run A's research question gets its answer: *how does a fixed recipe's quality and cost change as the model grows?* Each row is one measurement with a named timing definition, so a reader can tell a real throughput difference from a change of denominator. It rules out the most common capstone error, comparing a cumulative rate that includes compilation with a steady-state rate that does not. With one run per row it cannot give error bars; the 🔬 Do block shows how much a single arm's time can move when nothing but its position in the run changes.

MFU compares useful model arithmetic with a hardware reference. Chapter 28 §28.8 measured about 98 bf16 TFLOPS (97.65 at 8192³; the transcript `runs/28/bench_matmul.txt` is on the Spark only and is cited in `runs/36/REPORT.md`); use this rounded measured denominator, not marketing peak:

$$F_{\text{token}}\approx6N+12LTd,\qquad
\mathrm{MFU}=\frac{F_{\text{token}}\times\mathrm{tokens/s}}{98\times10^{12}}.$$

Here $N$ is parameter count, $L$ layer count, $T$ context length and $d$ model width. The 98 TFLOPS denominator is the rounded measured bf16 matmul reference from Chapter 28 §28.8, not a marketing peak. Call the result “MFU against the Chapter 28 measured 98-TFLOPS reference.” The helper counts tied embeddings once, includes the attention term and reports percent. An MFU calculated from cumulative throughput is conservative relative to a compute-only benchmark.

Fill this comparison in your notebook:

| Shape/data/implementation | Actual params | Targets/update | Timed definition | tok/s | MFU/reference | Best validation |
|---|---:|---:|---|---:|---:|---:|
| small / paper / eager | | 4,096 | cumulative | | | |
| medium / larger text / eager | | 4,096 | cumulative | | | |
| large / larger text / eager | | 4,096 | cumulative | | | |
| medium / larger text / SDPA+compile | | 4,096 | cumulative | | | |
| medium / benchmark / SDPA | | 32,768 | synchronized steady step | | | not evaluated |
| medium / benchmark / SDPA+compile | | 32,768 | synchronized steady step | | | not evaluated |

## 37.7 Run B: verify WMT14 data and run the Spark rehearsal

<div class="mental-model">

> **Mental model — what:**

```text
English -> encoder -> cross-attention
German shifted prefix -> causal decoder -> next German token loss
```

> **Why:** Training supplies correct prefixes; inference supplies generated prefixes.
> **Misconception replaced:** Translation training feeds the answer token into its own prediction.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py translation
```

**[run locally on CPU]** Source: `runs/37/proof-translation.txt`; identity paths/architecture differ on the Spark.

```text
encoder input: ['I', 'am', 'here']
decoder input: ['BOS', 'Ich', 'bin', 'hier']
decoder targets: ['Ich', 'bin', 'hier', 'EOS']
```

</div>

Your goal is to reproduce the paper's real task: English to German translation on WMT14, not the Multi30k captions used for CPU demonstrations. The encoder reads the English source. During training the decoder receives the correct German prefix, shifted right, and predicts the next German subword. This is teacher forcing. During evaluation it receives its own generated prefix. Good teacher-forced loss and fluent generated translations are related but different checks.

The prepared data should already be at `code/wmt14/data/wmt14` on the Spark, 2.0 GB (`du -sh` **[run on the Spark, read-only, 2026-10-06]**; all six files listed below are present). Verify that the directory contains tokenized tensors, text references and the same tokenizer used in training. `du` measures disk usage; `ls` checks named artifacts. Neither loads the full training tensor onto the GPU.

```bash
cd "$HOME/file.transformer"
du -sh code/wmt14/data/wmt14
ls -lh code/wmt14/data/wmt14/{train.pt,valid.pt,test.pt,spm.model,test.en,test.de}
sha256sum code/wmt14/data/wmt14/spm.model code/wmt14/data/wmt14/test.en code/wmt14/data/wmt14/test.de
```

If preparation is missing, run the Chapter 23 command. It downloads parallel text, writes splits, trains one shared SentencePiece tokenizer and serializes encoded sequences. This is CPU and storage work; a GPU lock is unnecessary. `--spm_sentences 2000000` bounds tokenizer-training input, not the translation training split.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/wmt14/prepare_data.py \
  --dataset wmt14 --vocab_size 37000 --spm_sentences 2000000
```

The existing preparation took **311 seconds** (`done in 311s` in `runs/wmt14/prep_and_time.log` on the Spark, 2026-10-06; that log is not in the local checkout). It is one run with a warm Hugging Face download cache, not a guarantee for yours. Record your actual elapsed time, output sizes and data provenance. If downloading fails, preserve the error and inspect cache/network state. Do not substitute Multi30k while keeping a WMT14 result label. `wmt/wmt14`, configuration `de-en`, supplies newstest2013 validation and newstest2014 test in this pipeline; inspect the preparation source and its output text when validating identity.

The paper recipe is six encoder/decoder layers, width 512, eight heads, FFN 2,048, dropout/label smoothing 0.1, Adam and Equation 3 warmup 4,000 (paper §5, Table 3; Chapter 23). CUDA bf16 is the modern execution difference.

Launch on the Spark with the existing remote launcher in `--here` mode. It creates a detached tmux session and a command file, activates the project venv, exports unbuffered logging, runs your command through bash and tees output to the log. `flock` sits inside the training command and holds the shared GPU reservation for the job's lifetime.

```bash
bash code/nvidia/remote_run.sh --here capstone/B-smoke \
  'OMP_NUM_THREADS=4 flock "$HOME/file.transformer/.gpu.lock" timeout 900 .venv/bin/python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 --steps 300 --warmup 4000 --eval_every 300 --ckpt_every 300 --keep 5 --bleu_sentences 100 --out runs/capstone/B-smoke'
tail -f work/chapters/capstone/B-smoke.log   # remote_run.sh writes work/chapters/NAME.log
```

Press Ctrl-C to stop following the log; that does not stop training. The launcher's final exit stamp matters because the tmux pipeline can otherwise make a finished pane look like a healthy run. If the session exists, attach with `tmux attach -t capstone-B-smoke` rather than starting a duplicate. A fresh smoke name is necessary after completion because the pane remains.

**[expected from Chapter 34]** Source: `runs/h100/session.log`, H100 rehearsal, not Spark speed:

```text
step    300 ep  1 train 9.049  val 8.034  nll 7.633 (ppl 2065.1)  greedy BLEU  0.03  lr 5.26e-05  43s
```

A near-zero early BLEU is normal here: step 300 is still far before warmup's peak. If your Spark validation smoothed loss remains above 9.5 at step 300 **[expected diagnostic threshold, unverified]**, inspect tokenization, source/target alignment, finite gradients and the reported LR. This threshold is a prompt to investigate, not proof of failure. Your smoke estimate includes evaluation; a small BLEU sample and 300-step interval differ from the earlier H100 session's exact overhead. Reserve up to the command's 15-minute cap **[expected ceiling]**, $0; notebook entries are the full command, successful exit, shapes, losses, step time and predicted complete-run duration. This rehearsal is also a measurement the book does not have: Chapter 34 records 0.143 s/step on an H100 but no matched Spark WMT14 step time. Your step time, divided by 0.143, is the Spark ÷ H100 ratio for the paper's own workload; compare it with Chapter 34's small-model ratio before you choose between §37.8 and §37.9, and budget the run from the ratio you measured, not from a GEMM benchmark.

## 37.8 Run B, choice one: an exclusive unattended Spark run

<div class="mental-model">

> **Mental model — what:**

```text
SSH client -> tmux server -> pane shell -> flock -> training process
```

> **Why:** Tmux owns the terminal; flock coordinates cooperating jobs.
> **Misconception replaced:** Disconnecting SSH must terminate training or reserve all GPU use.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py lifetime
```

**[run locally on CPU]** Source: `runs/37/proof-lifetime.txt`; identity paths/architecture differ on the Spark.

```text
second advisory-lock caller exit: 1
caller after release exit: 0
```

</div>

The goal is to make a long process survive your terminal while remaining observable and recoverable. A tmux server owns the pseudo-terminal running the job, so your SSH client can disconnect without taking that terminal away.

Estimate your duration from the completed smoke log. This command reads the saved JSON, divides elapsed seconds by completed updates and extrapolates. It performs arithmetic on CPU and prints the assumptions; it does not queue another run.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
rows=[json.loads(s) for s in Path('runs/capstone/B-smoke/log.jsonl').read_text().splitlines()]
r=rows[-1]
s=r['elapsed_s']/r['step']
print(f'smoke: {s:.3f} s/update; 100k extrapolation: {s*100000/3600:.2f} h')
PY
```

No measured Spark WMT14 step time exists, locally or on the Spark: `runs/wmt14/prep_and_time.log` stops right after launching its 300-step timing run, with no step line, and Chapter 23.11 gives no Spark estimate. Treat **20–40 hours (0.72–1.44 s/update × 100k) [expected, unverified, no measurement behind it]** as a placeholder until your own smoke replaces it. Long-run validation, disk writes and final averaging add overhead. If the extrapolation exceeds the time you can reserve the whole machine, choose Brev. If the smoke was contending with another process, repeat it under uncontended conditions before projecting a budget.

Only choose this option if the Spark will do nothing else substantial for the entire run. That includes inference services, other training, and memory-heavy CPU work competing for unified memory. You can choose this unattended training on your own machine; the author has not launched it. Use a new training directory rather than continuing the smoke. The smoke is disposable evidence; your full run needs the intended 100k-step horizon from the start.

```bash
bash code/nvidia/remote_run.sh --here capstone/B-full \
  'OMP_NUM_THREADS=4 flock "$HOME/file.transformer/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 --steps 100000 --warmup 4000 --eval_every 1000 --ckpt_every 1500 --keep 5 --bleu_sentences 500 --out runs/capstone/B-full'
```

Every day, and sooner during the first warmup hour, check the following on the Spark. `tail` reads the latest evaluation and launch status; `ls` shows modification times and checkpoint names; the process listing shows terminal/session relationships; the driver query checks whether training still has a GPU process. These checks answer separate questions: is Python alive, is it progressing, is it saving, and is it producing finite metrics?

```bash
tail -n 5 work/chapters/capstone/B-full.log
ls -lh runs/capstone/B-full/{last.pt,ckpt_*.pt,log.jsonl}
ps -eo pid,pgid,sid,tty,etime,args | rg 'train_translation|tmux'
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
```

**Decision:** if validation NLL is flat above 3.5 at step 4,000 or far above 2.0–2.2 at step 20,000, inspect alignment, LR and tokenizer before continuing. These Chapter 23 diagnostic ranges are **[expected, unverified]**, not pass/fail guarantees.

For interruption recovery, first confirm the old process is gone. Then inspect the checkpoint on CPU, trusting only your own saved file, and restart through a fresh launcher name:

```bash
.venv/bin/python -c 'import torch; c=torch.load("runs/capstone/B-full/last.pt",map_location="cpu",weights_only=False); print("saved step",c["step"])'
bash code/nvidia/remote_run.sh --here capstone/B-resume \
  'OMP_NUM_THREADS=4 flock "$HOME/file.transformer/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 --steps 100000 --warmup 4000 --eval_every 1000 --ckpt_every 1500 --keep 5 --bleu_sentences 500 --out runs/capstone/B-full --resume runs/capstone/B-full/last.pt'
```

This trainer restores model, Adam state, scheduler, step and prior log. It also restores the epoch and batch position and the CPU/CUDA RNG states (`loop_state`, `rng_cpu`, `rng_cuda` in `save_checkpoint`), and it refuses a resume that changes `max_tokens`, `accum`, `warmup` or the other batching/recipe flags (Chapter 23 §23.6). So batching continues where it stopped. Bitwise identity with an uninterrupted run is still **(unverified)**, because some GPU kernels are nondeterministic. Cost is $0 rental, time is your measured estimate. Notebook entries include reservation, daily checks, backup, interruption boundary and final exit.

## 37.9 Run B, recommended choice: provision an H100 deliberately

<div class="mental-model">

> **Mental model — what:**

```text
brev CLI -> API -> provider VM/cloud-init -> sshd -> training -> billing
```

> **Why:** You rent elapsed machine lifetime, including idle setup.
> **Misconception replaced:** The optimizer timer is the entire cloud bill.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py budget
```

**[run locally on CPU]** Source: `runs/37/proof-budget.txt`; identity paths/architecture differ on the Spark.

```text
H100 training hours: 3.972
H100 training dollars at historical rate: 20.46
60000 to 100000 additional dollars: 8.18
```

</div>

I recommend the H100: its measured 0.143 s/update implies 3.972 training hours and $20.46 at the historical $5.15/h, about four hours/$21. It frees the Spark while you supervise. Replace historical price and timing with your quote and smoke.

Chapter 34.5 includes setup, transfer, evaluation and retrieval in its larger estimate: about 4.9 billed hours, around $25, with several overhead terms themselves estimates. You have about **$40** of the original $50 credit left. Roughly $10.05 went on the three historical sessions: the H100 (≈1.2 h × $5.15 ≈ $6.18) and the two 4×L40S runs ($1.06 + $2.81 at $4.22/h for the whole instance) (Chapter 28c §28c.14.b). Those are the author's create-to-delete durations, not invoices, so read the real balance in the console **[balance unverified]**. A $21 training-only figure is not a $21 total bill. Write starting credit, current price and a maximum session budget before creation. With $40 and the ≈$25 session estimate, about $15 stays in reserve.

Use the Spark as your control machine because its prepared data is already there. Run the recorded exact instance-type dry run first. This reads the provider catalog without creating a VM. Then create only if its current quote and available credit fit your written budget. These are reader commands; none was run during authoring.

```bash
cd "$HOME/file.transformer"
export PATH="$HOME/.local/bin:$PATH"
brev ls                     # "logged out"? run: brev login --skip-browser (Chapter 34 §34.6 Step 1)
brev create capstone-h100 --type gpu_1x_h100_sxm5 --dry-run
echo "$(date -Is) approved capstone-h100 gpu_1x_h100_sxm5 rate=\$____/h cap=\$____" >> runs/capstone/BREV_APPROVED
timeout 1500 brev create capstone-h100 --type gpu_1x_h100_sxm5 --timeout 1200
brev ls
brev refresh
```

**[expected from Chapter 34]** Source: §34.6, previously verified H100 lifecycle; look for these status values, not a guaranteed boot duration:

```text
STATUS RUNNING
BUILD COMPLETED
SHELL READY
```

`brev create` sends an authenticated API request to Brev. Its control plane asks a provider for a VM of the selected type. The provider creates hardware allocation and disk, boots an image, and runs initialization, often through cloud-init. An SSH daemon becomes reachable after provisioning. `brev refresh` updates Brev's SSH configuration so the instance alias resolves to connection details. That is a control-plane path; your later training data travels over SSH directly to the machine. If creation errors, run `brev ls` before retrying so a timed-out client request does not lead you to create duplicate paid instances. Two of Chapter 28c's lessons are built into the block. First, the approval line records your own decision: type, the quoted rate from the dry run, and your cap. Fill in the blanks; an old marker is not permission for a new rental. Second, the outer `timeout 1500` bounds the client process, because the historical L40S create hung for about 13 minutes. `--timeout 1200` only bounds the CLI's own wait for the instance to become ready.

Prepare the remote directory and push the repository plus the data. The sync script excludes `.venv`, ordinary run outputs and checkpoint files on its first pass, then explicitly includes prepared WMT14 tensors on its data pass. The two `sha256sum` lines compare the remote and Spark copies before any paid GPU time; the first H100 session lost a run to a missing `train.pt` (Chapter 28c §28c.14.b). Bootstrap runs on the new VM and installs an architecture-compatible environment.

```bash
ssh -o RequestTTY=no capstone-h100 'mkdir -p "$HOME/workspace/file.transformer"'
bash code/nvidia/brev_sync.sh push capstone-h100 --data
ssh -o RequestTTY=no capstone-h100 'cd "$HOME/workspace/file.transformer" && ls -l code/wmt14/data/wmt14 && sha256sum code/wmt14/data/wmt14/{spm.model,train.pt}'
sha256sum code/wmt14/data/wmt14/{spm.model,train.pt}
ssh -t capstone-h100 'bash "$HOME/workspace/file.transformer/code/nvidia/brev_bootstrap.sh" --mode venv'
ssh -t capstone-h100
```

Inside the H100 shell, enter the project and load the bootstrap environment. The file changes this shell's path, working directory and Hugging Face cache location. The explicit interpreter avoids requiring an `accelerate` dependency or automatic device-map inference.

```bash
cd "$HOME/workspace/file.transformer"
source .brev_env.sh
.venv/bin/python -c 'import platform, torch; print(platform.machine()); print(torch.__version__); print(torch.version.cuda)'
nvidia-smi
```

**[expected from Chapter 34]** Source: `runs/h100/session.log`, historical environment:

```text
NVIDIA H100 80GB HBM3, 570.148.08, 81559 MiB, 9.0
torch 2.11.0+cu128 cuda 12.8 cudnn 91900 available True
```

Bootstrap selects a CUDA wheel index from driver capability. `uv` resolves ABI/platform/architecture wheel tags, downloads to cache, and installs links or copies into the venv. The historical H100 needed x86 cu128; Spark's ARM cu130 environment cannot be copied.

If torch cannot access CUDA, stop and diagnose while monitoring rental time. Record live quote, credit, actual environment and timestamps; availability and price are not guaranteed.

## 37.10 Run B on Brev: train, guard the budget, and copy home

<div class="mental-model">

> **Mental model — what:**

```text
cloud files -> rsync sender -> SSH channel -> Spark receiver -> verified copy
```

> **Why:** Recovery requires usable bytes independent of the rented disk.
> **Misconception replaced:** A sync exit message proves the latest checkpoint is safe.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py backup
```

**[run locally on CPU]** Source: `runs/37/proof-backup.txt`; identity paths/architecture differ on the Spark.

```text
independent files: True
content hashes agree: True
```

</div>

The goal is a full experiment whose latest usable state also exists off the rental disk. A checkpoint is recoverable only if its bytes can be read after the current process or machine disappears.

First run the same 300-step smoke on the H100 in an interactive tmux window. `tmux new` gives you an independent terminal; the training command runs in it; detach with Ctrl-b then d. Use the historical measured batch so the timing comparison has meaning. The elapsed number includes validation overhead and the exact BLEU subset differs slightly, so treat it as a rehearsal, not a precision hardware benchmark.

```bash
tmux new -s capstone-smoke
OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 flock "$PWD/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py \
  --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 \
  --steps 300 --warmup 4000 --eval_every 300 --ckpt_every 300 --bleu_sentences 100 \
  --out runs/capstone/B-smoke
```

**[run on the H100 PCIe]** 2026-10-06, Hyperstack `hyperstack_H100`, $3.00/hour, torch 2.11.0+cu128, driver 570.195.03. The command above completed all 300 updates and the final full-validation evaluations. Only the output directory was adapted; `/usr/bin/time -p` and an outer 20-minute process guard were added. Raw logs, checkpoints and command (local/historical artifact omitted):

```text
step    300 ep  1 train 9.049  val 8.034  nll 7.633 (ppl 2066.3)  greedy BLEU  0.03  lr 5.26e-05  53s
trained 300 steps in 0.9 min
last checkpoint       : val loss 8.034  nll 7.633 (ppl 2066.26)  greedy BLEU (full val) 0.01
average of last 1     : val loss 8.034  nll 7.633 (ppl 2066.26)  greedy BLEU (full val) 0.01
```

`log.jsonl` records **52.96840572357178 s** at step 300: **0.17656 s/step**, including the scheduled validation. The whole command took **310.90 s**, including data loading, checkpoint writing and final evaluation. These are distinct timing windows. The historical H100 SXM5 result remains **0.143 s/step** (`runs/h100/session.log`); this PCIe rental is a different GPU variant, not a revision of that canonical measurement. See the session report (local/historical artifact omitted) for provisioning, shared costs and deletion proof.

If your measured duration is much longer, check process contention, device selection, batch and environment. Recompute projected cost using your rate. A factor-of-two slowdown can consume most of the remaining credit; it is not a harmless discrepancy. Exit the completed smoke shell or detach, then create the full-run tmux session.

Use a two-stage budget guard: plan the correct 100k training horizon but pause after 60k before deciding whether to buy the final segment. `--minutes` is checked between updates and saves a checkpoint on budget exit; it is not an automatic cloud shutdown. The full trainer performs final evaluation/averaging after leaving the loop, so a time cap does not tightly cap its entire process duration.

```bash
tmux new -s capstone-full
OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 flock "$PWD/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py \
  --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 \
  --steps 60000 --warmup 4000 --eval_every 1000 --ckpt_every 1500 --keep 5 \
  --bleu_sentences 500 --minutes 180 --out runs/capstone/B-full
```

This translation schedule depends on actual update number and warmup, not total planned steps, so setting the first stage to 60,000 does not prematurely decay a cosine schedule. The wording “100k horizon” means the intended total target; the first command actually ends at 60k. Keep that distinction in your notebook. A stop before 60k due to `--minutes` is also resumable. Starting from about $40, expect about $25 left at 60k **[expected: ≈0.5 h bring-up + 60,000 × 0.143 s = 2.38 h, so ≈2.9 h × $5.15 ≈ $15]**. At 60k, stop if remaining credit is below $10. Above $10, check the current hourly rate and projected remaining duration: the historical remaining training cost is about $8.18, leaving little allowance for evaluation and retrieval at exactly $10. Skip cloud evaluation and do it on the Spark when the margin is narrow.

On a second Spark terminal, keep backups running in tmux. The explicit path pulls only this capstone directory rather than unrelated prior runs. This loop is the rsync-back pattern from `code/nvidia/checkpoint_to_remote.md`; it needs no inbound connection to the Spark from the cloud.

```bash
cd "$HOME/file.transformer"
tmux new -s capstone-backup
while true; do bash code/nvidia/brev_sync.sh pull capstone-h100 runs/capstone/B-full; sleep 600; done
```

The expected screen shows itemized changed files and progress. The loop's `sleep 600` is a reader-operated schedule, not a tool wait performed during authoring. The sync helper catches some retrieval errors and prints a warning, so a zero shell exit alone is insufficient evidence of backup success. Verify local files and the checkpoint's saved step. Training checkpoints are not atomically written by this WMT14 trainer; a pull can catch one during writing. Prefer numbered checkpoints already followed by a later evaluation, repeat failed copies, and do the final pull after training ends. Do not repeatedly overwrite a verified backup with a partial file without detecting the failure.

If the 60k guard permits completion, resume on the H100 after confirming no old job remains. Use the same batch and paper recipe, changing only total stop target and the new segment's time allowance:

```bash
OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 flock "$PWD/.gpu.lock" .venv/bin/python code/wmt14/train_translation.py \
  --data code/wmt14/data/wmt14 --base --device cuda --max_tokens 25000 --accum 1 \
  --steps 100000 --warmup 4000 --eval_every 1000 --ckpt_every 1500 --keep 5 \
  --bleu_sentences 500 --minutes 120 --out runs/capstone/B-full \
  --resume runs/capstone/B-full/last.pt
```

Finally, on the Spark, stop the backup loop with Ctrl-C, pull again and inspect your trusted checkpoint on CPU. This loading operation can use several GB RAM but uses no GPU. Compare `averaged_from` with five expected tail checkpoints and confirm all final files load before deleting the VM.

```bash
bash code/nvidia/brev_sync.sh pull capstone-h100 runs/capstone/B-full
.venv/bin/python - <<'PY'
from pathlib import Path
import torch
p=Path('runs/brev/capstone-h100/runs/capstone/B-full')
for name in ['last.pt','averaged.pt']:
    c=torch.load(p/name,map_location='cpu',weights_only=False)
    print(name,c['step'],c.get('averaged_from','optimizer resume checkpoint'))
for f in sorted(p.glob('ckpt_*.pt')):
    print(f.name,torch.load(f,map_location='cpu',weights_only=False)['step'])
PY
brev delete capstone-h100
brev ls
```

Deletion removes the paid instance and its attached content; retrieval must precede it. Answer the CLI's confirmation if it asks for one (`brev delete --help`, v0.6.326, documents none: **unverified**), then verify with `brev ls` that the instance is gone. If verification fails, keep the instance only while fixing retrieval, monitor cost, and preserve a known good earlier checkpoint. Record actual steps, credit, final bill, verified local paths and deletion time. A 60k run is an honest partial reproduction, not a 100k result. Historical training cost is ~$21; total session ~$25 **[expected extrapolation, unverified for your session]**.

## 37.11 Run B: average, decode, and score the actual test set

<div class="mental-model">

> **Mental model — what:**

```text
late weights -> arithmetic mean -> beam decoding -> text -> sacrebleu
```

> **Why:** Weights are averaged before generation; text is scored afterward.
> **Misconception replaced:** Averaging BLEU scores is checkpoint averaging.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py evaluation
```

**[run locally on CPU]** Source: `runs/37/proof-evaluation.txt`; identity paths/architecture differ on the Spark.

Document the finished model with a card: [Chapter 55 §55.6](55_safety_alignment_and_responsible_research.md#556-documentation-model-cards-datasheets-system-cards).

```text
toy last-five scalar weight average: 98.0
training optimizer included in average: False
```

</div>

The goal is one reproducible test score plus examples you can understand. Checkpoint averaging is an arithmetic mean of corresponding model weights.

Evaluate on the Spark to avoid paying for Python-bound beam search on the H100. Set the checkpoint according to the path you chose. For the Spark option, use `runs/capstone/B-full/averaged.pt`; for Brev, use the pulled path below. Explicit `--data` overrides the old remote data path embedded in the checkpoint. This is necessary when moving a checkpoint across filesystem roots.

```bash
cd "$HOME/file.transformer"
B_CKPT=runs/brev/capstone-h100/runs/capstone/B-full/averaged.pt
.venv/bin/python -c "import torch; c=torch.load('$B_CKPT',map_location='cpu',weights_only=False); print(c['step']); print(c['averaged_from'])"
flock "$PWD/.gpu.lock" .venv/bin/python code/wmt14/translate.py \
  --ckpt "$B_CKPT" --data code/wmt14/data/wmt14 --split test --device cuda \
  --mode beam --beam 4 --alpha 0.6 --show 5 --out runs/capstone/B-hyp.de
.venv/bin/sacrebleu code/wmt14/data/wmt14/test.de -i runs/capstone/B-hyp.de -m bleu -tok 13a
```

Beam width four retains four candidate prefixes at each step; length penalty 0.6 changes their ranking to avoid a bias toward prematurely short hypotheses (Chapter 10.7). The encoder processes each English sentence, decoder self-attention sees the generated German prefix, cross-attention reads the encoder states, and the output distribution supplies the next-token candidates. A stop token ends the sentence. SentencePiece decoding turns pieces back into text. Sacrebleu applies its scoring tokenizer to hypotheses and references, counts corpus n-gram overlap and applies a brevity penalty. This is why you must not feed raw subword pieces into the normal score.

**[expected from Chapter 23]** Source: §23.9, translation interface; your run prints this label with its measured value:

```text
BLEU (sacrebleu, 13a, detokenized) =
```

The final CLI emits a complete score/signature record. Save it with versions, casing and test identity. The paper's Table 2 base result is 27.3 BLEU on WMT14 EN–DE, while Table 3's development comparisons use a different setup and include 25.8. A plausible single-run target for this pipeline is **26–27.5 BLEU [expected, unverified]**, not a result already achieved here. Shared SentencePiece is not necessarily the authors' exact original BPE implementation; corpus variants, filtering, casing, scoring tokenization and checkpoint timing can change comparability. Chapter 23.9 explains those caveats. A difference of a few tenths alone cannot identify a training bug.

| Experiment | Updates | Decoder | Test/scoring convention | BLEU |
|---|---:|---|---|---:|
| Paper base, Table 2 | 100,000 | beam 4, length penalty 0.6 | authors' WMT14 EN–DE evaluation | 27.3 |
| Your single final checkpoint, optional comparison | | | newstest2014, case-sensitive 13a | |
| Your last-five average | | beam 4, alpha 0.6 | newstest2014, case-sensitive 13a; attach signature | |

If BLEU is below 20 at completion **[expected diagnostic threshold, unverified]**, first verify you scored test against test, used the matching tokenizer, loaded the right checkpoint and completed the intended updates. Inspect output length and repeated phrases. If validation NLL was healthy but BLEU poor, focus on generation and evaluation before rerunning expensive optimization. If both were poor, inspect recipe, data alignment and the training curve. Do not tune repeatedly on newstest2014; use validation for decisions, keeping test as the final assessment.

Read the five examples printed by `--show 5`. For each, paste source, hypothesis and reference into the notebook and annotate meaning preserved, omissions, agreement, word order and repetition. A reference is one valid translation, not the only valid one. Sentence BLEU on one example is unstable; your reading provides a different diagnostic, not a replacement for the corpus score. A model can produce grammatically fluent but incorrect content.

Beam evaluation was budgeted at roughly twenty minutes in Chapter 34 **[expected, unverified on your Spark]** because this implementation handles beam search sentence by sentence. Measure it rather than treating GPU arithmetic throughput as an inference estimate. Rental cost is $0 after cloud deletion. Save the score, hypotheses, checkpoint list and examples before considering Run B finished. Then fill the `___` rows in section 8 ("Quantitative analyses") of Chapter 55's Run B model card, `work/chapters/ch55/model_card_capstone_runB.md` (local/historical artifact omitted) (§55.6), and store the full sacrebleu signature as Chapter 58 §58.4 requires.

## 37.12 Run C: freeze a pretrained model and expose the adaptation path

<div class="mental-model">

> **Mental model — what:**

```text
frozen W(x) + learned B(A(x)) -> loss -> gradients into A/B only
```

> **Why:** LoRA learns a low-rank additive change to existing knowledge.
> **Misconception replaced:** Freezing weights removes the base network from computation.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py lora
```

**[run locally on CPU]** Source: `runs/37/proof-lora.txt`; identity paths/architecture differ on the Spark.

```text
base parameters: 204
adapter parameters: 224
initial outputs identical: True
```

</div>

Your goal is to see how a model can change while most of its learned weights remain fixed. Use Qwen2.5-0.5B-Instruct, previously cached in Chapter 33, with rank-eight adapters on query and value projections. This is a real pretrained instruction model, so your baseline already knows language and may already satisfy the task. A baseline that performs perfectly is valuable evidence: it tells you that this task leaves little room for adaptation.

The model card describes a 0.49B-parameter causal language model with 24 layers, GQA (14 query heads, 2 key/value heads), RoPE, RMSNorm and SwiGLU, familiar from Chapter 19 [from docs]. Use its chat template rather than inventing separators. The model and template details come from the [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct); the card's general benchmark claims are not capstone measurements.

For a linear map $y=xW^\top$, LoRA adds $xA^\top B^\top$, where $A$ has shape $(r,d_{in})$ and $B$ shape $(d_{out},r)$. The effective weight is $W+BA$, with rank of the update at most $r$. Chapter 17 derives this. Here $r=8$ and the scale $\alpha/r=1$. Initialize $A$ randomly and $B$ to zero, so the initial adapted model exactly matches the base ([Hu et al., 2021](https://arxiv.org/abs/2106.09685)). The first gradients change $B$; after it is nonzero, both factors can learn.

No `peft` dependency appears in `requirements.txt`, and no dependency is added here. The Spark venv does have peft 0.21.2 and trl 1.14.1 installed (checked 2026-10-06, for Chapter 46's `code/hf/peft_lora.py`), but this helper imports neither. `code/capstone/lora.py` implements the low-rank branch explicitly with existing torch and transformers. It freezes all base parameters, then wraps only `q_proj` and `v_proj` linear modules. Adapters stay fp32, as do master base weights in this educational helper; CUDA autocast uses bf16 for eligible forward computation. Loading fp32 costs more weight memory than bf16 but fits this small model comfortably in the Spark's surveyed memory **[expected, unverified for this new workload]**. No quantization, optimizer sharding or offloading is needed.

Check the cache on the Spark without deleting it. `hf cache --help` is a read-only interface check; listing cached revisions helps you identify the exact model revision. The training helper uses `local_files_only=True`, so missing artifacts produce an error rather than an unnoticed download during training. The author's Chapter 33 run cached the model under the project, in `runs/hf_cache`, not the default `~/.cache/huggingface`. Export `HF_HOME` first, in the same shell as every later `lora.py` command. Without it, `hf cache list` shows no Qwen and `lora.py` fails with `LocalEntryNotFoundError` (checked read-only on the Spark, 2026-10-06, with `HF_HOME="$PWD/runs/hf_cache"`). The block below uses your own cache folder, `work/scratch/hf_cache`. If `hf cache list` shows no Qwen there, either run the `hf download` line that follows or point `HF_HOME` at the folder that already holds the model.

```bash
cd "$HOME/file.transformer"
export HF_HOME="$PWD/work/scratch/hf_cache"
.venv/bin/hf cache --help
.venv/bin/hf cache list
.venv/bin/python code/capstone/lora.py --help
```

```bash
.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct
```

Use an immutable cached model commit when possible; record it and use the same revision throughout. `main` is a workable but mutable default, so it is weaker evidence of reproducibility.

```bash
MODEL_REVISION=main   # or the cached commit main pointed to on 2026-10-06: 7ae557604adf67be50417f59c2c2f167def9a775
.venv/bin/python code/capstone/lora.py data
```

**[run locally on CPU]** Source: `runs/37/cpu-data-check.txt`, same data-generation function:

```text
train=190 heldout=10
```

This builds a narrow instruction dataset in Chapter 24's `messages` format. System instruction requests a JSON object containing only `sum`; user asks for an integer addition; assistant supplies the JSON answer. The split is deterministic and holds out ten exact integer pairs. It tests format adaptation and compositional arithmetic on a tiny distribution, not general instruction following. Review examples before training. Build a separate larger dataset if your intended application is broader.

Write the model identity, frozen/learned paths, rank, scale and task limits in the notebook. Reserve roughly thirty minutes overall for Run C **[expected, unverified]**, mostly for inspection, baseline generation, training, comparison and merge; no prior measured LoRA duration supports a precise thirty-minute prediction. Rental cost is $0. A missing cache or wrong projection target is a stop condition, not a reason to quietly switch models.

## 37.13 Run C: mask the prompt, train, compare, and merge

<div class="mental-model">

> **Mental model — what:**

```text
chat template -> prompt/answer tokens -> ignored prompt labels -> answer loss
```

> **Why:** Mask loss positions, not the context that answers depend on.
> **Misconception replaced:** Ignored labels prevent attention or gradient flow through the prompt.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py mask
```

**[run locally on CPU]** Source: `runs/37/proof-mask.txt`; identity paths/architecture differ on the Spark.

```text
train rows: 190 held-out rows: 10
prompt overlap: 0
assistant-only loss: prompt labels must be -100
```

</div>

The goal is to change answer behavior and verify exactly what changed. Supervised fine-tuning should reward the assistant response rather than learning to reproduce user instructions as output. The helper serializes the conversation twice: once through the generation prefix and once with the completed assistant turn. It verifies that the prefix tokens match exactly. Prompt label positions become `-100`, torch's ignored-label value. The causal-LM loss shifts labels internally, so each answer token is predicted from its preceding context, including the user request.

This mask does not remove the prompt from attention. The full prompt still enters the forward pass, and its activations influence the assistant predictions. Ignoring a prompt label removes that position's direct loss term; it does not prevent gradients from flowing through the prompt's representations. Likewise freezing base weights removes their gradients and optimizer state, but does not allow you to skip the base network. Backward still traverses operations needed to reach adapters in earlier layers.

First generate on the held-out prompts with the untouched model. Generation is greedy, limited to 64 new tokens, and uses the same template as training. Its outputs become `before.jsonl`, with prompt, answer and reference. Then train one epoch and generate again on the same held-out set. Each command holds the Spark GPU lock.

```bash
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/capstone/lora.py before \
  --device cuda --revision "$MODEL_REVISION"
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/capstone/lora.py train \
  --device cuda --revision "$MODEL_REVISION" --epochs 1 --lr 0.0002
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/capstone/lora.py after \
  --device cuda --revision "$MODEL_REVISION"
```

The helper makes 190 updates per epoch and saves losses, supervised target exposures, trainable fraction, elapsed time and allocated/reserved CUDA memory in `train.json`. AdamW sees only adapter tensors. `adapter.pt` contains factors/identity for inference, not optimizer state for resume.

**[expected from Chapter 17]** Source: §17.10, its different DistilBERT LoRA experiment; the diagnostic demonstrates what “rank eight” means rather than predicting Qwen's loss:

```text
layer-0 q_lin update: rank(dW) = 8, ||dW||_F = 0.993, ||W||_F = 33.311
```

Your helper prints `trainable=... total_with_adapters=... fraction=...` followed by JSON epoch records. There is no pasted Qwen training result because this new GPU run is **unverified**. Divide trainable count by total including adapters and record that denominator explicitly. Base parameter count can be recovered as total minus trainable. Memory allocated measures live torch tensors; memory reserved includes the allocator's reusable blocks. Neither is the complete CPU/GPU shared-memory footprint on the Spark. Record process RAM or system memory alongside them if you need a whole-machine budget.

**Decision:** $2\times10^{-4}$ is an **[expected, unverified]** adapter LR proposal. If loss is nonfinite or behavior degrades, preserve the run and retry $5\times10^{-5}$ with identical data in a fresh directory. If validation rises while training falls, stop at one epoch.

For a planned two-epoch comparison, start a fresh run with identical data; the helper refuses to overwrite an existing adapter. This makes it clear that a second experiment starts from the base again, rather than silently pretending optimizer continuation happened.

```bash
mkdir -p work/chapters/ch37/C-two
cp work/chapters/ch37/C/{train.jsonl,heldout.jsonl} work/chapters/ch37/C-two/
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/capstone/lora.py train \
  --out work/chapters/ch37/C-two --device cuda --revision "$MODEL_REVISION" --epochs 2 --lr 0.0002
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/capstone/lora.py after \
  --out work/chapters/ch37/C-two --device cuda --revision "$MODEL_REVISION"
```

Choosing epochs on these ten examples makes them validation data; a later generalization claim needs new test prompts.

Score before and after on CPU. Parsing the entire stripped answer as JSON deliberately rejects prose or Markdown fences. Equality requires the expected object; record formatting failures separately from wrong sums. The score tests your stated format contract, not whether the text merely contains a correct number somewhere.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path('work/chapters/ch37/C')
for phase in ['before','after']:
    rows=[json.loads(s) for s in (p/f'{phase}.jsonl').read_text().splitlines()]
    correct=0
    for r in rows:
        try: ok=json.loads(r['answer'].strip())==json.loads(r['reference'])
        except (ValueError,TypeError): ok=False
        correct+=ok
        print(phase,r['prompt'],repr(r['answer']),ok)
    print(phase,'JSON exact answers',correct,'/',len(rows))
PY
```

Read all ten pairs. If the base scores ten of ten, report no measurable improvement. Formatting gains and arithmetic accuracy are separate; this narrow score says nothing about general factual accuracy.

Merge only the chosen adapter. Merging writes $W+BA$ into each frozen base projection and replaces the wrapper with an ordinary linear layer. It then compares logits before and after in fp32 on a held-out input, refusing export if the tolerance fails. The export contains a complete model, much larger than the adapter file. It is a new artifact rather than a modification of your cached original model.

```bash
flock "$PWD/.gpu.lock" timeout 600 .venv/bin/python code/capstone/lora.py merge \
  --device cuda --revision "$MODEL_REVISION"
```

Expected output is `merge_max_logit_difference=...` and exported model/tokenizer files under `work/chapters/ch37/C/merged` **[expected, unverified GPU merge]**. A tolerance failure stops export; do not apply an adapter again to already merged weights. Record score, fraction, memory, elapsed time and merge error.

Ten held-out rows cannot show whether adaptation harmed anything else. Score the base and merged models on Chapter 58's 200-item arithmetic task with its harness ([§58.5–58.6](58_building_evals_from_scratch.md); `harness.py` accepts a local model directory). Its prompt format differs from your JSON contract, so this measures transfer or regression, not the trained format. The `--dry-run` form was checked on the Spark (it validates the 200 items and loads no model); the GPU runs are **[expected, unverified]**:

```bash
.venv/bin/python code/evals/harness.py --task arithmetic --dry-run --model work/chapters/ch37/C/merged
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/evals/harness.py --task arithmetic \
  --model Qwen/Qwen2.5-0.5B-Instruct --revision "$MODEL_REVISION" --device cuda \
  --out work/chapters/ch37/C-eval/base --cache work/chapters/ch37/C-eval/cache-base
flock "$PWD/.gpu.lock" timeout 900 .venv/bin/python code/evals/harness.py --task arithmetic \
  --model work/chapters/ch37/C/merged --device cuda \
  --out work/chapters/ch37/C-eval/merged --cache work/chapters/ch37/C-eval/cache-merged
```

Report both with Chapter 58 §58.6's paired uncertainty, and add the result to a model card made from Chapter 55's template (`code/research/model_card_template.md`, §55.6) before you share the merged weights.

## 37.14 Wrap up: account for the runs and choose one next question

<div class="mental-model">

> **Mental model — what:**

```text
question -> config/data -> execution -> checkpoint -> evaluation -> notebook
```

> **Why:** A conclusion is only as strong as its recorded measurement contract.
> **Misconception replaced:** Every token count or loss value is comparable across models.
> **How to prove it:** Run this CPU-only inspection; it changes no GPU/cloud state.

```bash
.venv/bin/python code/capstone/proofs.py reflection
```

**[run locally on CPU]** Source: `runs/37/proof-reflection.txt`; identity paths/architecture differ on the Spark.

```text
A token unit: Unicode character
B token unit: shared SentencePiece subword
C token unit: pretrained tokenizer subword; assistant targets only
raw loss values directly comparable across A/B/C: False
```

</div>

Collect the Spark notebook and capstone artifacts locally. The scaling runs live separately under `runs/36`; the second rsync copies only their `capA-*` directories. The wildcard is quoted so the remote side expands it. The third rsync brings the figure, the table and your Run C files. All transfers use SSH and exclude no needed optimizer files; ensure local disk capacity before bringing several large checkpoints home.

```bash
cd /home/learner/Research/file.transformer
rsync -az learner@192.0.2.11:~/file.transformer/runs/capstone/ runs/capstone/
rsync -az 'learner@192.0.2.11:~/file.transformer/runs/36/capA-*' runs/36/
rsync -az learner@192.0.2.11:~/file.transformer/work/chapters/ch37/ work/chapters/ch37/
```

Verify local notes, figure and metrics. Brev checkpoints remain under `runs/brev/capstone-h100`; copy that directory separately if local x86 is your archive. Inspect disk usage before transferring large files.

Fill the final table with observations. “Tokens” needs a unit and a counting rule. A uses character target exposures, B uses actual non-padding target subword exposures, and C uses supervised assistant subwords. For B, 25k is a padded batching budget based on sequence lengths, not an exact count of non-padding prediction targets; this trainer does not persist a total target-token counter. Report nominal budget and actual token total as “not recorded” unless you instrument it in a future experiment. Do not claim $100000\times25000$ measured target tokens.

| Run | Actual parameters | Training exposures/unit | Updates | Wall time | Rental cost | Final metric |
|---|---:|---|---:|---|---|---|
| A small LR winner | | characters; 4,096/update | | | $0 | validation CE |
| A medium | | characters; 4,096/update | | | $0 | validation CE |
| A large | | characters; 4,096/update | | | $0 | validation CE |
| B WMT14 base | | nominal 25k padded budget; actual targets not recorded | | | | newstest2014 BLEU + signature |
| C Qwen LoRA | | assistant subwords from train.json | | | $0 | exact JSON /10; held-out CE |

Record full session time and actual bill, including setup, idle diagnosis and retrieval. Replace the expected one-hour A and thirty-minute C reservations with observations.

Use this reflection checklist to connect actions back to concepts:

- Chapters 2, 3 and 15: can I explain how cross-entropy and the chain rule produced the gradient used in one update?
- Chapters 6–9: did I trace Q, K and V through causal attention, encoder attention and encoder–decoder attention in the right runs?
- Chapters 10 and 18: did I choose warmup, a schedule, clipping and checkpoint averaging for reasons I can state? Which choices actually match the paper?
- Chapters 14, 16 and 19: did I identify the token unit, shifted labels and held-out distribution before comparing losses?
- Chapters 22 and 32: did I distinguish parameter-state memory, activations, bandwidth, kernel launch overhead and useful model arithmetic?
- Chapters 27 and 29: did I know which shell, interpreter, environment and process lifetime controlled the job?
- Chapters 23 and 34: did I evaluate the real WMT14 test set, capture the BLEU signature, budget the full rental and retrieve checkpoints before deletion?
- Chapters 17 and 24: did I freeze the base, supervise only assistant targets, verify the initial adapter's zero effect and inspect before/after behavior?
- Chapter 36: did every change get a run name, configuration, seed, metrics and recoverable artifact rather than a recollection?

What the paper did that you now did is specific: you trained an encoder–decoder Transformer with teacher forcing on parallel text, used its base architecture and Adam schedule, applied dropout and label smoothing, averaged late weights, and decoded with beam search. What differs is equally specific: shared SentencePiece details, a single modern GPU, bf16 execution, implementation and evaluation conventions, plus any interrupted resume or budget-shortened duration. Run A and Run C extend the paper's ideas; they are not components of the original 2017 experiment.

Choose one next experiment, not three simultaneous escalations. For multi-GPU work, read Chapter 36's `code/nvidia/multi_gpu_session.sh` and its approval/budget gate before reserving a compatible Brev machine. The completed `runs/multigpu/session.log` records cumulative weak-scaling rates of 29,913 / 50,682 / 39,556 target tok/s at 1 / 2 / 4 L40S ranks; see Chapter 36 §36.8 for the workload and limits. The historical quote was $4.22/h for the whole `massedcompute_L40Sx4` instance, not per GPU. Get a fresh quote before you rent. The second L40S session lost paid time when the rendezvous server tried a provider hostname that would not resolve. Run `getent hosts "$(hostname)"` before launching ranks. If the name does not resolve, Chapter 28c §28c.14.b (run 3) suggests an explicit loopback rendezvous endpoint; that repair is **(unverified)**, because the logs do not record which fix worked. Run the one-GPU baseline at the same global batch first; otherwise “four GPUs are faster” can hide four times as much work per update.

For larger models, grow the corpus too. For DPO/RLHF, use Chapter 24 on your SFT model with independent preferences and evaluation; this JSON exercise is not preference data. Write one hypothesis, budget and stop condition. Wrap-up: ten minutes **[expected, unverified]**, $0.

### 🔬 Do: an experiment, end to end

**Research move: a preregistered selection over paired seeds, plus a timing audit for an order confound.** You committed to a directional test in the 🧠 block before seeing any row; the paired seeds make each comparison within-seed; and the timing audit asks whether an arm's wall time measures the arm or merely its position in the run.

**Question and hypotheses.** Can you choose a learning rate before buying a longer run, and can you trust per-arm timings when planning it? (H1, preregistered) LR .003 gives lower validation loss than .0003 for every seed. (H2) The same rate wins in all three seeds. (H3, systems) Learning rate does not change throughput: every arm after the first runs within ±15 % of the median arm time, while the first arm in each process is at least 1.5× slower because it pays CUDA start-up and kernel loading.

**Design.** The driver reuses `code/capstone/scaling.py`'s small shape and the Chapter 36 trainer it calls, redirecting only the trainer's run directories. It compares peak LRs .0003, .001 and .003 at seeds 0, 1 and 2; within a seed it holds initialization, corpus, sampled windows, cosine horizon, clipping and validation windows fixed. B4/T32, 40 updates, four warm-up updates: deliberately smaller than Run A. Resetting the sampler matches examples; it does not make seeds independent corpora. Final validation loss, not the last training batch, chooses the candidate. You run the driver **twice** (two processes) so the timing audit has a repeat. **Metrics:** validation and training nats per arm; per-arm targets/s = 5,120 targets ÷ the arm's `seconds` in `results.json`. **Variance source:** three paired seeds for the selection; two processes and nine arms each for the timing. **Reference:** the author's run in `runs/research/reference/ch37/` (below); for scale, Chapter 28's canonical eager rate for the 10M configuration is 63.5K tok/s, a much larger batch, so this tiny rehearsal's rate is not comparable to it.

From `~/file.transformer` on the Spark. The author's run lives in `runs/research/reference/ch37/`. The driver refuses an existing `results.json`, so save your two runs in separate subdirectories:

```bash
for r in 1 2; do
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 flock ~/file.transformer/.gpu.lock timeout 300 \
    .venv/bin/python code/research/experiments/ch37_lr_rehearsal.py --device cuda --out work/chapters/ch37/repeat0$r
done
cat work/chapters/ch37/repeat0*/raw.txt
.venv/bin/python -c "
import json
for r in ('repeat01', 'repeat02'):
    rows = json.load(open(f'work/chapters/ch37/{r}/results.json'))['rows']
    print(r, [(x['seed'], x['lr'], round(x['targets'] / x['seconds'])) for x in rows])"
```

Stop after this bounded comparison; retain failures before changing the design. Results-table template: `seed / LR / target exposures / training CE / validation CE / targets/s / decision`, one row per arm per run.

**[run on the Spark]** CUDA reference from this driver (`runs/research/reference/ch37/raw.txt`; full records in `runs/research/reference/ch37/`):

```text
seed lr targets train_nats val_nats
0 0.0003 5120 3.468089 3.520493
0 0.0010 5120 3.011392 3.088266
0 0.0030 5120 3.174162 3.160830
1 0.0003 5120 3.486217 3.563332
1 0.0010 5120 2.944988 3.056486
1 0.0030 5120 2.964634 3.095248
2 0.0003 5120 3.701075 3.495072
2 0.0010 5120 3.266587 3.139160
2 0.0030 5120 3.345376 3.167828
```

Per-arm targets/s from the same run's `results.json`, in run order: 5,903 for the first arm (seed 0, LR .0003, 0.867 s), then 11,231, 11,201, 11,245, 11,841, 11,337, 13,404, 11,185 and 11,139. The first arm took about twice as long as the others; LR made no visible difference. Read what that means for a careless comparison: ranked by speed, LR .0003 would look half as fast, purely because it ran first.

**What would change your mind.** H1, as preregistered, fails if any seed has .003 no better than .0003; the reference passes it although .003 did not *win*. H2 fails if the winning rate differs between seeds. H3 fails if an arm after the first lies outside ±15 % of the median arm time, or if the first arm is *not* slower; then timing depends on something other than position, and per-arm times need their own repeats. A fresh held-out slice reversing the ranking would change the LR choice; a longer budget reversing it would limit this short-budget claim. **What this does not show:** a scaling law, a Brev cost estimate, or full-run throughput (40 tiny updates are dominated by overhead).

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.2627 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
37-trial1 (exit 0):
seed lr targets train_nats val_nats
0 0.0003 5120 3.468089 3.520493
0 0.0010 5120 3.011392 3.088266
0 0.0030 5120 3.174162 3.160830
1 0.0003 5120 3.486217 3.563332
1 0.0010 5120 2.944988 3.056486
1 0.0030 5120 2.964634 3.095248
2 0.0003 5120 3.701075 3.495072
2 0.0010 5120 3.266587 3.139160
2 0.0030 5120 3.345376 3.167828
37-trial2 (exit 0):
seed lr targets train_nats val_nats
0 0.0003 5120 3.468089 3.520493
0 0.0010 5120 3.011392 3.088266
0 0.0030 5120 3.174162 3.160830
1 0.0003 5120 3.486217 3.563332
1 0.0010 5120 2.944988 3.056486
1 0.0030 5120 2.964634 3.095248
2 0.0003 5120 3.701075 3.495072
2 0.0010 5120 3.266587 3.139160
2 0.0030 5120 3.345376 3.167828
trial1 targets/s in arm order: 5335, 13507, 13440, 10998, 9719, 11124, 13500, 13383, 13481
trial2 targets/s in arm order: 5618, 9483, 13365, 13292, 13488, 9199, 11089, 10943, 10964
```

### 🛠 Build: the artefact

Your artefact is the **measurement table** `work/chapters/ch37/results.md` plus a **candidate-selection memo** `work/chapters/ch37/memo.md`, written from your own runs; the author's `raw.txt`, `results.json` and `arms/` live under `runs/research/reference/ch37/`. The table has all nine arms of each run (`repeat01`, `repeat02`) with validation and training nats and targets/s, the within-seed winner, and a timing column marking the first arm of each process; a reference column cites the author's run. The memo cites every validation row before choosing the rate for Run A and states the timing rule you will follow when comparing arms (discard or repeat the first arm, or warm up before timing). Keep the saved configs, metrics and checkpoints the driver writes in each `repeatNN/arms/`. Compare with the author's run in `runs/research/reference/ch37/` itself (its `arms/`, `raw.txt`, `results.json`); do not copy it.

**Done when** this prints `ch37 done` (it fails on a fresh clone, which holds only the author's run at the top of `runs/research/reference/ch37/`):

```bash
test -f work/chapters/ch37/repeat02/results.json && test "$(ls work/chapters/ch37/repeat01/arms/*/done.json 2>/dev/null | wc -l)" -eq 9 \
  && grep -qi "targets/s" work/chapters/ch37/results.md && grep -qi "validation" work/chapters/ch37/memo.md \
  && grep -Eq "^Prediction score: (hit|near|miss)" work/chapters/ch37/log.md && echo "ch37 done"
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation using this skeleton:

- **Claim:** “At this budget and shape, LR ___ gave the lowest validation loss in ___ of 3 seeds; the preregistered test (.003 better than .0003 everywhere) ___.”
- **Why:** “Update size changes the trajectory: too small learns slowly in 40 updates, too large overshoots.”
- **Evidence:** “Matched seed rows: ___; and per-arm timings show the first arm ___× slower, so position, not LR, explains the only timing difference.”
- **Caveat:** “A short paper-text rehearsal with a reduced batch; the strongest unsupported extension of my claim would be ___.”

**Whiteboard task:** draw batch → accumulated derivative → AdamW update → fixed validation windows; label which randomness must be reset between LR arms; then draw a time axis of one process with the nine arms and shade the start-up cost the first arm absorbs. Do it from memory before reopening the code.

**150-word abstract:** write your own after your run. Reference abstract:

> We compared three peak learning rates for the capstone small GPT body on paper-text character prediction using identical initialization and sampled windows within each seed. Each arm processed 5,120 target exposures over forty updates on the Spark GPU. Validation loss was lowest at learning rate 0.001 for all three seeds, with values 3.088266, 3.056486 and 3.139160 nats. The larger rate, 0.003, improved on 0.0003 but did not win this comparison. This supports selecting 0.001 for a subsequent matched rehearsal rather than assuming the largest tested update is best. The experiment used reduced batch and context settings, fixed validation windows, and a short schedule. It therefore neither reproduces the complete capstone nor establishes a scaling law. Sampling variation across seeds does not measure uncertainty across corpora. A longer matched horizon and an independently reserved text slice would test whether the observed ordering survives a changed training budget and held-out evaluation distribution.

**The senior researcher's follow-up question:** “Your three seeds agree on .001. How much would you bet that it is still best at 100× the updates, and what is the cheapest experiment that would change your bet?” *A good answer separates the evidence (agreement across seeds at one short budget) from the extrapolation (optimal LR often shifts with budget and model size), names the cheapest discriminating check (rerun the two best rates at a longer horizon on the same seeds, with a stated stopping rule), and says what result would make it switch.* Two more: “Why pair seeds across learning rates?” *It isolates LR within a seed; it does not remove seed variation or corpus bias.* “Would equal wall time be fairer?” *Only for a wall-time decision; equal updates isolate LR, and timing is recorded separately.*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) for `work/chapters/ch37/log.md`: **date/timezone; question; prediction; setup** (hashes, seeds, budget, command); **result** (all arms of both runs, raw-file links); **interpretation; surprise; prediction score; decision; next**.

**Score the prediction** on its own line: `Prediction score: hit — ...`, `near — ...` or `miss — ...`. Criterion: **hit** if the preregistered test came out as you said *and* you named the winning rate in all three seeds; **near** if the preregistered test was right but you picked the wrong winner (for example .003), or you predicted the first-arm timing effect but not the winner; **miss** otherwise. Do not rewrite the criterion after reading the table. Choose one discriminating next experiment with a cost ceiling and a stopping rule: the longer-horizon rerun above, one locked five-minute job.

For spaced practice, repeat the whiteboard task tomorrow and next week without notes; add it to your Anki practice with `code/research/anki_export.py`. Re-score the five skills monthly using your artefacts as evidence.

Open questions:

- [Does the chosen rate survive more diverse data?](39_data_engineering.md)
- [How should the budget grow with model capacity?](../paper/explainers/hoffmann_chinchilla_2203.15556.md)
- How large is the first-arm timing effect inside a long run, and should every timing table in [Chapter 36](36_experiments_one_gpu_to_many.md) discard its first measurement?

**Submit for critique:** render the fixed prompt with your files and paste it, with [the rubric](../code/research/rubric.md), into Claude or Codex using [the fixed critique prompt](../code/research/critique_prompt.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch37/log.md ABSTRACT=work/chapters/ch37/abstract.md \
  RESULTS=work/chapters/ch37/results.md RAW=work/chapters/ch37/repeat01/raw.txt \
  > work/chapters/ch37/critique_prompt.txt
```

Record the critique verbatim, then your three-line response (agree / disagree with evidence / next step) in `work/chapters/ch37/log.md`.

## ✅ Check yourself

1. Why can two models use different batch sizes while consuming the same number of targets per update? *(Targets are batch × context × accumulation; 32×128, 8×512 and 4×1024 each give 4,096, although context changes the task.)*
2. Why does nearly zero paper-text training loss not establish a good language model? *(Repeated exposure to a tiny corpus permits memorization; the held-out loss and larger independent corpus test generalization.)*
3. What denominator gives Chapter 32's roughly 2.7× compilation gain? *(The SDPA eager time, 287 ms, divided by SDPA compiled time, 104 ms; combined improvement from plain attention uses a different denominator.)*
4. What survives an SSH disconnect, and what does the GPU lock protect? *(Tmux's server owns the job terminal; flock coordinates callers using the same lock inode, but cannot prevent unrelated noncooperating GPU processes.)*
5. Why can you move WMT14 checkpoints but not the Spark venv to the H100? *(Serialized tensors are portable when the code/configuration matches; compiled Python libraries and executables depend on architecture and runtime compatibility.)*
6. Why is a 60k-step run not a failed capstone? *(It is a valid budget-bounded partial experiment if reported accurately; it cannot be presented as the paper's 100k reproduction.)*
7. Does prompt-loss masking stop the model attending to the prompt? *(No. It removes direct supervised loss on prompt positions while preserving their contextual contribution and relevant gradient paths.)*
8. Why must a merged model not receive its adapter again? *(The merged projection already contains BA; adding the adapter applies the learned update twice.)*
9. What proves a cloud checkpoint is safe before deletion? *(A verified independent copy of the required files, with readable state and expected saved steps, rather than a successful-looking sync log alone.)*
10. Can you compare A's character loss directly with B's subword NLL or C's masked assistant loss? *(No. Token units, distributions, objectives and scored positions differ.)*

## Sources

Checked on 2026-12-08. Every price in this chapter is a dated record, not a quote: $5.15/h (H100 SXM5) and $4.22/h (4×L40S) are the author's 2026-10-06 instance records, and $3.00/h (Hyperstack H100 PCIe) is from the 2026-10-06 session in `runs/brev_runs2/`. Read the live price in `brev create … --dry-run` before you rent.

**Primary sources**

1. Vaswani et al., *Attention Is All You Need*, 2017 (arXiv v7, 2023). https://arxiv.org/abs/1706.03762; the text is in this repository as `paper/attention_is_all_you_need.txt`. Checked there: about 25,000 source and 25,000 target tokens per batch, 100,000 steps for the base model, `warmup_steps = 4000`, label smoothing 0.1, average of the last 5 checkpoints, beam 4 with α = 0.6, Table 2 base 27.3 BLEU (EN–DE), Table 3 base 25.8 on the development set (§37.7, §37.11).
2. *Qwen2.5-0.5B-Instruct* model card, Alibaba Cloud (Hugging Face). https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct. 0.49B parameters, 24 layers, 14 query and 2 key/value heads, RoPE, SwiGLU, RMSNorm, Apache-2.0 (§37.12).
3. Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. https://arxiv.org/abs/2106.09685. Frozen pretrained weights and trainable rank-decomposition matrices (§37.12). Only the abstract was read today; the $A$-random, $B$-zero initialization is from the paper's §4.1 and from Chapter 17.
4. *The Complete Works of William Shakespeare*, Project Gutenberg ebook 100. https://www.gutenberg.org/ebooks/100 (§37.4). The download command itself was not run.
5. Hoffmann et al., *Training Compute-Optimal Large Language Models*, 2022. https://arxiv.org/abs/2203.15556 (the 🧠 block; in-repo [explainer](../paper/explainers/hoffmann_chinchilla_2203.15556.md)). Not re-read for this check.
6. Brev documentation and CLI: see the Sources section of [Chapter 34](34_brev_cloud_gpus.md) (portable overview), which holds the checked pages for `brev create`, `brev ls`, `brev refresh` and `brev delete` (§37.9, §37.10).
7. PyTorch documentation for the Chapter 32 and Chapter 36 tools this chapter reuses: see [Chapter 32](32_profiling_and_optimization.md#sources) and [Chapter 36](36_experiments_one_gpu_to_many.md#sources).

**Secondary sources to expand with**

- Post, *A Call for Clarity in Reporting BLEU Scores* (2018): why §37.11 stores the sacrebleu signature.
- Popel and Bojar, *Training Tips for the Transformer Model* (2018): batch size, warmup and checkpoint averaging for WMT runs.
- Mitchell et al., *Model Cards for Model Reporting* (2019): the card §37.11 and §37.13 ask for.
- Hugging Face PEFT documentation: the library form of the LoRA helper in §37.12.

**Unverified claims**

- Every item the chapter already labels **[expected, unverified]**: durations, diagnostic thresholds, the 26–27.5 BLEU target, the Spark WMT14 step time, the Qwen LoRA run and merge.
- §37.11: the `sacrebleu` flags (`-i`, `-m bleu`, `-tok 13a`) were checked against the tracked help text `runs/37/help-sacrebleu.txt`, not against the project's documentation.
- §37.9: the remaining Brev credit and the historical prices (author's records; no invoice).

Previous: [Chapter 36: Running your own experiments: one GPU to many ←](36_experiments_one_gpu_to_many.md)

Next: [Chapter 38: Study guide: how to learn all of this →](38_study_guide.md)
