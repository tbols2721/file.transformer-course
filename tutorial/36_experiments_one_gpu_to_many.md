# Chapter 36: Running your own experiments: one GPU to many

**Sampler version (2026-10-09).** The retained baseline, sweep, plots and gradient transcripts below are historical v1 evidence. The shared GPT sampler and its CPU/device/distributed adapters now include the last legal shifted window. Fresh 300-step baseline seeds and 200-step LR rows, separated by CPU/fp32 and Spark/bf16, are in the v2 validation record (local/historical artifact omitted). Both training and validation windows change. The runner records the sampler recipe and rejects an absent or different recipe on resume; use the historical code for old continuation, or start a fresh run with a new name. Do not reuse archived sweep directories for new measurements.

> **Level:** 201–301. Assumes Chapters 19 (the lab GPT), 22 (scaling and systems), 27–29 (Linux, the Spark and its development environment), 33 (NVIDIA frameworks) and 34 (Brev).
> **Goal:** Design, launch, track and compare your own experiments; drive the same training code from IPython, a Python module or a shell; and prepare a checked path from one GPU to DDP and FSDP on a rented multi-GPU machine.
> **Code:** `code/nvidia/experiment.py`, `run_experiment.py`, `ipython_experiment.py`, `sweep.py`, `plot_experiments.py`, `bench_experiment.py`, `multigpu_train.py`, `compare_gradients.py`, `evidence_math.py`, `multi_gpu_session.sh`, `multi_gpu_session_big.sh`, `plot_multigpu.py` and `test_experiment.py`. · notebook: [notebooks/nb36_experiments_one_gpu_to_many.ipynb](../notebooks/nb36_experiments_one_gpu_to_many.ipynb)

---

You have built a modern GPT. Now learn to choose experiments and preserve evidence that explains their results.

Spark results below are **[run on the Spark]**, on `example-gpu-host`, using the shared `.venv`. Files from these runs live in `runs/36/`. The repository keeps each run's `config.json` and `metrics.jsonl` and the job report `runs/36/REPORT.md`. The launch transcripts (`ipython-launch.txt`, `sweep-launch.txt`, `nccl-one.txt`), `sweep_summary.json`, the `done.json` markers, the checkpoints and the notebook stayed on the Spark; they are not in the repository. **[expected]** identifies a procedure or illustrative calculation whose outcome has not been measured. **[from docs]** identifies an external product claim and gives its source. The two completed four-L40S cloud sessions are archived in `runs/multigpu/session.log` and `runs/multigpu2/session.log` and integrated in §36.8 as historical evidence.

The Spark has one GPU. Two-process CPU demonstrations exercise real distributed training without pretending there are two GPUs. GPU commands put `flock` outside `timeout`: waiting for another owner of the lock does not consume the job's execution allowance. The authoring limit is `timeout 600` per GPU job. Do not remove the lock file, bypass it, or stop another person's process.

### 🧠 Think: the question behind this chapter

When does rearranging work preserve the update we intend to study? Goyal and colleagues asked how larger batches affect training in [their scaling study](../paper/explainers/goyal_linear_scaling_rule_1706.02677.md). Equal token counts alone are an inadequate prior: examples, weights and reduction normalization must also match. This experiment isolates that prerequisite before introducing distributed communication or claiming a speedup from more devices. Its systems twin is the question §36.6 asks before any scaling: is one GPU even busy? If a tiny model's step time barely changes when the batch grows, the GPU is waiting on overhead, and more GPUs would only add communication.

Prediction: ____ (write it in your log before continuing): (a) relative L2 error between accumulated and full-batch gradients, roughly, in fp32 = 1e-___ and in bf16 = 1e-___; (b) for the tiny benchmark model of §36.6, training tokens/s at batch 128 ÷ tokens/s at batch 8 = ___× (16× would mean the step time did not grow at all).

## 36.1 An experiment starts with a question

An **experiment** answers a question through controlled observations. “Does changing the maximum learning rate improve held-out cross-entropy at a fixed budget?” specifies a change, a comparison and a measurement.

Write the question before the command. Choose a **baseline**, the reference configuration that you compare a change against. Choose one **independent variable**, the setting you deliberately change. Choose a **metric**, a numerical measure of the outcome. Choose the training budget and the evaluation procedure before seeing the results. Otherwise it is easy to favor the run you already want to win.

Our question is about the maximum learning rate. Our baseline is the Chapter 19 model implementation, made smaller for short repetitions. We keep its character tokenizer, the paper text, the contiguous training/validation split, AdamW parameter groups, warmup, cosine decay and gradient clipping. We vary only the maximum learning rate in the sweep. The minimum learning rate remains a fixed fraction of it; therefore the variable is the scale of the whole learning-rate schedule, rather than an isolated constant update size.

A **seed** is an integer used to initialize a pseudorandom number generator. The generator produces a repeatable sequence of draws. Here the draws choose initial weights and training windows. Changing the seed tests whether your conclusion depends on that particular sequence. A single good run could have received unusually helpful batches or a favorable initialization. Three seeds expose some of that variability; they do not establish a universal law or replace a proper statistical study.

The three baseline seed runs produced this output. The command to reproduce the arithmetic reads their completed run records (`runs/36/seed-*/done.json`). Those markers are on the Spark only. On a clone the command takes the minimum `val_loss` in the tracked `runs/36/seed-*/metrics.jsonl` instead, which is the same number, and prints the same two seed lines **[run here]**:

```bash
.venv/bin/python code/nvidia/evidence_math.py
```

**[run on the Spark]** (seed lines; other lines appear below)
```
seed validation losses: 2.7297, 2.7294, 2.7122
mean=2.7238 sample_std=0.0100
```

The **mean** averages the observed losses. The **sample standard deviation** describes their spread, using the sample formula from the math chapters:

$$
\bar\ell=\frac{1}{S}\sum_{s=1}^{S}\ell_s,
\qquad
s_\ell=\sqrt{\frac{\sum_{s=1}^{S}(\ell_s-\bar\ell)^2}{S-1}}.
$$

Here $S$ counts seeds, not training steps. A lower mean is promising, but compare a proposed improvement with the spread as well. These are the best validation values observed at the fixed evaluation points. If another experiment evaluates more frequently, its minimum has more chances to look good. Keep the evaluation frequency constant or compare the final validation value instead.

### The run directory contract

A **run directory contract** is an agreement about where an experiment saves its configuration, observations and restart state. It makes a run understandable without the notebook or terminal that launched it.

| File or directory | Meaning |
|---|---|
| `config.json` | Resolved settings, after defaults and command-line overrides |
| `log.txt` | Human-readable metric lines, also printed to the terminal |
| `metrics.jsonl` | Machine-readable observations, one JSON object per line |
| `ckpt/` | `last.pt` for continuation and `best.pt` for the best observed validation loss |
| `env.txt` | Host, interpreter, PyTorch, CUDA, driver, package inventory hash and Git information |
| `done.json` | Completion marker written only after the planned final step |

**JSON** is a text representation of dictionaries, lists, strings and numbers. **JSONL**, JSON Lines, stores a separate JSON object on each line. You can append an observation without reading and rewriting the previous ones. A **checkpoint** stores the state needed to continue training; model weights alone are insufficient because AdamW also maintains moment estimates.

Use informative names such as `sweep-lr0.001-s0`, backed by complete records. Our helper refuses to overwrite an existing run directory, protecting its configuration/result association.

“One change at a time” means keeping a comparison interpretable. Changing batch size, sequence length and precision together might improve speed, but it cannot tell you which caused the improvement. Later you can study interactions deliberately. First establish individual comparisons. Also distinguish an optimization experiment from a systems experiment: lower loss at the same step count and more tokens per second answer different questions.

## 36.2 Three ways to drive the same code

An interface should change how you interact with an experiment, not what the experiment computes. We put the training function in `nvidia.run_experiment.train`. IPython calls that function, `python -m` calls that function, and the shell launches that module. All use the same lab GPT and the same configuration.

Turn this run contract into your own capstone manifest with [Chapter 37 §37.2](37_capstone_training_runs.md#372-prove-which-python-and-environment-your-job-inherits).

For these demonstrations the planned budget is `300` optimizer steps. The recorded model has `99,136` parameters, with batch `8`, block length `64`, and `512` tokens per optimizer step. These are deliberate small defaults in `ExperimentConfig`, not Chapter 19's larger default model. The maximum learning rate is `0.001`; the seed is `0`. CUDA bf16 is explicitly enabled. A command requesting CUDA fails if CUDA is unavailable, rather than silently becoming a CPU experiment.

### (a) IPython and Jupyter: ask questions while the program is alive

**IPython** is an interactive Python interpreter with extra commands for running files, measuring time and inspecting objects. An IPython **magic** begins with `%`; it is an interpreter command, not normal Python syntax. `%run` executes a file, `%time` measures one execution, and `%timeit` repeats a small operation to estimate its timing variation.

Our cell file is `code/nvidia/ipython_experiment.py`. `# %%` separates cells for editors that understand the convention. The file runs through IPython even when no browser is open. We executed it with this bounded command:

```bash
IPYTHONDIR="$PWD/work/chapters/ch36/ipython" MPLCONFIGDIR="$PWD/work/chapters/ch36/mpl" \
OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/ipython -c "%run code/nvidia/ipython_experiment.py"
```

**[run on the Spark]** (selected exact lines; the full output, `runs/36/ipython-launch.txt`, is on the Spark only)
```
run=ipython-300 device=cuda params=99136 tokens/step=512 start=0
{"lr": 0.00010003046139830702, "seconds": 2.2510927179991995, "step": 300, "tokens_per_second": 68233.5288865941, "train_loss": 2.5954749584198, "val_loss": 2.729664981365204}
CPU times: user 2.48 s, sys: 309 ms, total: 2.79 s
Wall time: 3.03 s
saved runs/36/ipython_loss.png
input (2, 8) logits (2, 8, 104) dtype torch.float32
470 μs ± 106 μs per loop (mean ± std. dev. of 3 runs, 10 loops each)
```

The run names in this section (`ipython-300`, `notebook-300`, `script-300`, `shell-300`) are the author's; their folders already exist in `runs/36/`, and the runner refuses an existing run folder. For your own runs, put `EXPERIMENT_ROOT=work/chapters/ch36` in front of each command. The runner then writes `work/chapters/ch36/<name>/` and the names are free **[run here: CPU, `--name script-300`]**.

`IPYTHONDIR` and `MPLCONFIGDIR` keep interpreter and plotting caches in this project's run area. `OMP_NUM_THREADS` bounds CPU worker threads. These settings concern the runtime environment; they do not substitute for the experiment configuration.

Open the cell file and follow its imports. `sys.path.insert` adds the repository's `code/` directory to Python's module search path. Then `from nvidia.experiment import ExperimentConfig` imports the settings class and `from nvidia.run_experiment import train` imports the shared training function. `from lab_gpt.my_gpt import GPT, GPTConfig` imports the model directly for inspection. Importing a class does not construct or train a model.

The file calls `%load_ext autoreload` and `%autoreload 2`. **Autoreload** asks IPython to refresh imported modules after you edit their source. It is convenient while fixing a function. It is not a guarantee that an already constructed model now has the intended weights or optimizer state. Restart and rerun the construction cells after structural changes. A research result should record which code was loaded when the run began.

The timed line constructs an `ExperimentConfig` and passes it to `train`. This is exactly the script's code path. `%time` reports both CPU time and wall time. CPU time accounts for work done by the process's CPU threads; **wall time** is elapsed clock time. GPU work is asynchronous, so a naive timer around a tensor operation can measure submission rather than completion. The training function synchronizes CUDA before reporting its elapsed training time. The short `%timeit` example here is deliberately a CPU forward pass, avoiding that ambiguity.

The inspection cell builds a separate CPU GPT under `torch.no_grad()`, which avoids retaining a backward graph. Inputs are `(B,T)` character IDs; outputs are `(B,T,V)` logits, the scores before softmax (Chapter 3).

The plotting cell reads `metrics.jsonl`, extracts each recorded `step` and `val_loss`, and plots loss against optimizer steps. In a notebook, use `%matplotlib inline` to place the figure below its cell. An **inline** figure lives in the notebook output rather than a separate GUI window. Our saved notebook also displays the generated loss image, so it remains visible when opened later.

Use the existing `tutorial` kernel from Chapter 29.7. A Jupyter **kernel** is the Python process executing a notebook's cells; the browser is its interface. We verified that the shared venv exposes both `python3` and `tutorial`. We also executed the same cell file through `tutorial`. The author's `experiment.ipynb` was generated with `nbformat` and was not kept. Make yours first; this snippet writes the same one-cell notebook **[run here: it writes a valid notebook; executing it needs CUDA]**:

```bash
mkdir -p work/chapters/ch36 && .venv/bin/python - <<'PY'
import nbformat
nb = nbformat.v4.new_notebook()
nb.cells.append(nbformat.v4.new_code_cell(
    "import os; os.chdir('../../..')   # nbconvert starts in the notebook's folder; go to the repository root\n"
    "%matplotlib inline\n"
    "run_name = 'notebook-mine'        # a name no existing run folder has\n"
    "%run -i code/nvidia/ipython_experiment.py"))
nbformat.write(nb, 'work/chapters/ch36/experiment.ipynb')
PY
```

Then execute it:

```bash
IPYTHONDIR="$PWD/work/chapters/ch36/ipython" JUPYTER_CONFIG_DIR="$PWD/work/chapters/ch36/jupyter-config" \
JUPYTER_RUNTIME_DIR="$PWD/work/chapters/ch36/jupyter-runtime" MPLCONFIGDIR="$PWD/work/chapters/ch36/mpl" \
OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python -m jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=tutorial --ExecutePreprocessor.timeout=120 \
  --output executed --output-dir work/chapters/ch36 work/chapters/ch36/experiment.ipynb
```

**[run on the Spark]**
```
[NbConvertApp] Converting notebook runs/36/experiment.ipynb to notebook
[IPKernelApp] WARNING | Kernel is running over TCP without encryption. All communication (including code and outputs) is sent in plain text and is susceptible to eavesdropping. Use IPC transport or launch with kernel manager-provisioned CurveZMQ keys to enable transport encryption.
[NbConvertApp] Writing 69841 bytes to runs/36/executed.ipynb
```

`nbconvert --execute` runs the cells and saves their outputs. The author's executed artifact was `runs/36/executed.ipynb` (on the Spark; not in the repository); its first cell changes to the repository root and chooses the fresh name `notebook-300`. Selecting the right kernel matters more than selecting the right browser. If a terminal can import PyTorch and a notebook cannot, inspect `sys.executable` in the notebook before changing packages (Chapter 29.11).

### Why notebook memory surprises you

A long-lived kernel keeps everything still referenced by Python: models, optimizer states, tensor lists, outputs from old cells and sometimes computation graphs. Assigning a new model to one variable does not remove references held elsewhere. IPython's output history can also hold tensors.

Our memory cell demonstrates the distinction between live tensors and the allocator's reusable cache:

**[run on the Spark]**
```
allocated before 67108864
allocated live 67112960
allocated after empty_cache with live reference 67112960
allocated after del 67108864
```

`torch.cuda.memory_allocated()` counts live tensor storage managed by PyTorch. It does not describe all device memory, and the persistent baseline is not itself proof of a leak. `torch.cuda.empty_cache()` releases unused cached blocks; it cannot free `probe` while `probe` still refers to its tensor. `del probe` removes that reference. Garbage collection can then release unreachable objects. Inspect `memory_reserved()` as well when diagnosing allocator behavior, and use Chapter 32 for fuller profiling.

A **kernel restart** ends the process and its references. It is often the cleanest boundary before a fresh experiment. Save code and results first: restarting discards unsaved in-memory state. Leave the notebook for a script when the run needs unattended launching, repeated seeds, a sweep, reliable continuation, or multiple processes. Keep the notebook for inspecting the saved results. You do not need to choose one interface forever.

### (b) Python modules: a fresh process and a resolved configuration

A **dataclass** is a Python class whose annotated fields define its stored values. Python generates an initializer and other routine methods. Our settings live in one dataclass. `argparse`, Python's command-line parser, converts requested overrides to the appropriate types. `--lr 0.003` becomes a float; `--batch 8` becomes an integer; `--bf16 true` becomes a Boolean.

We ran:

```bash
PYTHONPATH=code OMP_NUM_THREADS=4 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python -m nvidia.run_experiment \
  --name script-300 --device cuda --bf16 true
```

**[run on the Spark]** (first and last lines)
```
run=script-300 device=cuda params=99136 tokens/step=512 start=0
{"lr": 0.00010003046139830702, "seconds": 2.002606123000078, "step": 300, "tokens_per_second": 76700.05511113381, "train_loss": 2.5954749584198, "val_loss": 2.729664981365204}
```

`PYTHONPATH=code` makes the `nvidia` package discoverable without installing the repository. `python -m nvidia.run_experiment` runs a module, preserving its package context; this is why its relative import `.experiment` works. Running the file by filename is a different import arrangement. Use the documented module command.

The parser starts from dataclass defaults, optionally loads `--config path.json`, then applies explicit flags. The saved `config.json` contains the resulting values, not only the arguments you happened to type. Later, an experiment can be reconstructed without guessing the defaults that existed that day.

`--resume` points to this run's `ckpt/last.pt`. It restores parameters, optimizer moments, step count and random-generator states. It also checks the data hash and the saved configuration. `--stop-after` is a planned interruption for demonstrations: the total `--steps` remains unchanged, so the cosine schedule remains unchanged. Extending `--steps` would define another schedule, not exact continuation of the original experiment. The CPU test in §36.3 verifies the restart behavior.

### (c) The shell: launch the same module with operational controls

A **launcher** prepares environment variables, chooses paths and starts a process. It should not duplicate the training algorithm. Our shell demonstration was:

```bash
PYTHONPATH=code OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python -m nvidia.run_experiment \
  --name shell-300 --device cuda --bf16 true
```

**[run on the Spark]** (first and last lines)
```
run=shell-300 device=cuda params=99136 tokens/step=512 start=0
{"lr": 0.00010003046139830702, "seconds": 2.6940460489986435, "step": 300, "tokens_per_second": 57014.6156399561, "train_loss": 2.5954749584198, "val_loss": 2.729664981365204}
```

Compare `train_loss` and `val_loss` across the three interfaces: they agree in the pasted records. Compare elapsed times: they differ. The interface is not a controlled throughput comparison; process initialization and shared-host scheduling vary. Matching losses is the check that the interfaces drove the same experiment.

For detached work, reuse Chapter 27.6's `remote_run.sh` and tmux. A **tmux session** keeps a terminal and its process alive after SSH disconnects. The launcher writes the command and terminal output to `work/chapters/NAME.cmd` and `work/chapters/NAME.log`. This example is **[expected; unverified here]**, using the already tested Chapter 27 launcher:

```bash
bash code/nvidia/remote_run.sh --here ch36/detached \
  'EXPERIMENT_ROOT=work/chapters/ch36 PYTHONPATH=code OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 600 .venv/bin/python -m nvidia.run_experiment --name detached-300 --device cuda --bf16 true'
```

**[expected]** A tmux session named `ch36-detached`, a command file at `work/chapters/ch36/detached.cmd`, and a terminal log at `work/chapters/ch36/detached.log`; numerical records belong to `work/chapters/ch36/detached-300/`. The launcher is not itself a GPU lock. Keep the lock in the command it launches. Chapter 27.8 covers environment knobs, shell sweeps and cron. **Cron** is a scheduler that launches commands at configured times; no cron entry was installed for this chapter.

## 36.3 Configuration and reproducibility: a small module you can understand

Read [`experiment.py`](../code/nvidia/experiment.py) in full. It is a small standard-library module. Its torch helpers import PyTorch only when called; the module itself adds no dependency to a program that merely parses a configuration. Here is the path through its code.

`ROOT = Path(__file__).resolve().parents[2]` locates the repository from the module's own filename. It does not assume the launching terminal happens to be inside `code/nvidia`. The default data path and output root follow from that location. The default run area is `runs/36`; tests can pass an isolated root.

`@dataclass` declares the settings record. The fields `name` and `seed` identify a repetition. `steps`, `batch`, `block` and `accum` determine its training budget and effective batch. The architecture fields become a `GPTConfig`. `lr` and `warmup` configure Chapter 19's schedule. Evaluation fields determine when and how often validation windows are scored. `device`, `bf16` and `compile` describe execution choices. `resume` and `stop_after` control continuation without changing the planned schedule.

`validate()` rejects invalid sizes and learning rates before allocating a model. It checks GQA/RoPE head divisibility (Chapter 19) and forbids run names that escape the run root.

`to_json(path)` converts the dataclass to a dictionary with `asdict` and saves indented JSON. `from_json(path)` reconstructs the class and validates it. Unknown keys fail instead of silently disappearing. This is useful when you mistype a parameter name: a configuration loader should expose the mistake, not run a baseline while calling it a new experiment.

`from_cli()` loads `--config` first, then creates a flag per field. `eval_every` becomes `--eval-every`. Explicit flags override the file. Its Boolean parser accepts `true` or `false`, avoiding Python’s truthy interpretation of the string `"false"`.

`make_run_dir()` creates the run once. The `exist_ok=False` behavior rejects a collision. On resume, it compares the configuration with the original, allowing only the continuation fields to differ. It requires the checkpoint to be the run's own `last.pt`. Moving an unrelated checkpoint into a run name would otherwise make the saved story false.

`set_seed()` seeds Python's generator and PyTorch's generator; CUDA seeding is requested explicitly for a CUDA experiment. The training-window generator is separately created and checkpointed by the runner. A separate generator prevents an unrelated random inspection from silently changing which training windows arrive next.

A seed does not guarantee equality across architectures or library versions. Use Chapter 29.8’s tested deterministic-algorithm and cuBLAS workspace procedure when bitwise reproduction matters. Our matching interface losses establish only this comparison.

`MetricsLogger.log()` makes one JSON object, appends it to `metrics.jsonl` and `log.txt`, then prints it with flushing enabled. `allow_nan=False` rejects infinity and NaN instead of writing invalid scientific evidence. **NaN**, “not a number,” often indicates an invalid arithmetic result. Logging the metric fails loudly in that case. The launcher capture also preserves tracebacks and other terminal messages; `log.txt` itself is the metric transcript, not a complete copy of stderr.

`log_env()` records the interpreter and package environment. **SHA-256** is a content hash: changing the input bytes almost certainly changes its fixed-size digest. The package listing makes its hash inspectable. The runner also hashes the raw data file in its checkpoints. A path alone is not a dataset identity, because somebody could replace the file at that path.

This repository copy has no Git metadata, so the Git fields honestly contain an “unavailable” result. They do not invent a commit. The package inventory falls back to installed-distribution metadata if `python -m pip freeze` is unavailable in the uv-created venv. Neither a package hash nor a Git commit captures unsaved notebook edits; save the cell file and archive the configuration with your result.

### The training loop, in reading order

The new runner reuses `CharTokenizer`, `load_text`, `split_data`, `get_batch`, `lr_at` and `make_optimizer` from `lab_gpt/train_gpt.py`. It reuses the actual `GPT` class, rather than implementing another Transformer. Follow these lines in [`run_experiment.py`](../code/nvidia/run_experiment.py):

1. Resolve the run and seed, load and normalize the paper, build the tokenizer, then split its token stream. Training and validation stay disjoint at the stream boundary.
2. Construct `GPTConfig`, move the model to the requested device, and create AdamW with Chapter 19's decay/no-decay groups.
3. Restore checkpoint state if requested. Restore the window generator before drawing the next batch.
4. Optionally wrap the model with `torch.compile`. Keep `raw` for saving ordinary state dictionaries and evaluation.
5. At an optimizer step, set the scheduled learning rate and clear gradients. Draw `(B,T)` inputs and shifted `(B,T)` targets.
6. Run the model to obtain `(B,T,V)` logits. Flatten the first dimensions to score next-character cross-entropy. Autocast surrounds the forward computation; the logits are converted to float for loss calculation.
7. Divide each micro-batch loss by `accum`, call backward, then clip once after all micro-batches and call `opt.step()` once. This uses Chapter 22.7's result, without re-deriving it.
8. Evaluate under `no_grad` on fixed validation windows, restore training mode, synchronize CUDA, save a checkpoint and log the observation.

The checkpoint first goes to `last.tmp` and then replaces `last.pt`. This reduces the risk of a reader opening a partly written `last.pt`; it is not a guarantee against every filesystem or power failure. Metrics extending beyond the restored checkpoint cause a refusal to resume. Preserve those files and reconcile them instead of appending contradictory steps. This teaching logger is for one writer per run; distributed workers must not all append to it.

Run the CPU tests:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/nvidia/test_experiment.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**[run on the Spark]**
```
..........                                                               [100%]
10 passed in 1.48s
```

The tests check JSON/CLI overrides, invalid settings, collision protection, append behavior, seed repetition, the canonical distributed batch partition, and exact CPU checkpoint continuation. The continuation test compares saved parameter tensors after uninterrupted training with tensors after an interrupted/resumed run. It checks the behavior we need, not just whether a checkpoint file exists.

## 36.4 Track observations, then compare like with like

A terminal log answers “what happened while I watched?” A structured metric file answers “what happened across all the runs?” The latter supports comparison without relying on screen scrollback.

**Pandas** is a Python library for tabular data. A pandas **DataFrame** holds named columns and indexed rows. Our plotting module reads each JSONL file with `pd.read_json(..., lines=True)`: the result has columns such as `step`, `val_loss` and `lr`. **Matplotlib** draws the axes and curves. No training is required to regenerate the figure. The module reads `sweep-lr*-s*` in the run area: the author's `runs/36`, or the folder that `EXPERIMENT_ROOT` names. It writes the figure to `work/chapters/ch36/36_lr_sweep.png` (`--figure` names another file) and, with `--tensorboard`, event files to `work/chapters/ch36/tb/` (`--tb-dir` names another folder). It changes no tracked file. On a clone the command below draws the author's three sweep runs and prints `plotted 12 observations -> work/chapters/ch36/36_lr_sweep.png` **[run here: output folders redirected to a scratch folder]**. The recorded output shows the older paths: the author's script wrote the tracked figure and `runs/36/sweep-*/tb`.

```bash
MPLCONFIGDIR="$PWD/work/chapters/ch36/mpl" PYTHONPATH=code \
  .venv/bin/python -m nvidia.plot_experiments --tensorboard
```

**[run on the Spark]**
```
plotted 12 observations -> tutorial/figures/36_lr_sweep.png
TensorBoard scalars written under runs/36/sweep-*/tb
```

![Held-out cross-entropy for the three learning-rate runs](figures/36_lr_sweep.png)

The horizontal axis is optimizer steps. The vertical axis is held-out character cross-entropy, in nats per character (Chapter 16). The marker positions are actual evaluation points; the connecting lines are only visual guides. They do not imply that validation was measured between markers. Here the middle learning rate has the best final result. The largest one improves rapidly at first but finishes above it. The smallest one is still learning more slowly within this budget.

A comparison requires a common budget. At a fixed number of steps, changing the batch changes how many tokens were processed. At a fixed number of tokens, changing model size changes total compute. At a fixed wall time, initialization and evaluation overhead can matter. State which budget answers your question. Do not sort unlike runs by one scalar and call the first row “best.”

### TensorBoard without an external account

**TensorBoard** is a local dashboard that reads event files and plots scalar values over steps. PyTorch's `SummaryWriter` writes those files. Our export loop calls `add_scalar('loss/validation', value, step)` for each saved row; it also writes training loss and learning rate. `close`, provided by the context manager, flushes the pending event data. The original JSONL remains the source of evidence. [from docs: [PyTorch TensorBoard integration](https://docs.pytorch.org/docs/stable/tensorboard.html)]

Only TensorBoard was deliberately added to the venv for this chapter; its required dependencies were resolved alongside it. The installation used the authorized command `uv pip install --python .venv/bin/python tensorboard`, with the cache directed into `runs/36/`.

We tested a bounded local server:

```bash
IPYTHONDIR="$PWD/work/chapters/ch36/ipython" timeout 15 \
  .venv/bin/python -m tensorboard.main \
  --logdir runs/36 --port 6006 --host 127.0.0.1
```

**[run on the Spark]**
```
TensorFlow installation not found - running with reduced feature set.
TensorBoard 2.21.0 at http://127.0.0.1:6006/ (Press CTRL+C to quit)
TensorBoard caught SIGTERM; exiting...
```

The timeout ends this demonstration server; its exit is expected. TensorFlow is not required for these PyTorch scalar plots. For your own event files, use `--logdir work/chapters/ch36/tb`, the folder the plotting module now writes. For interactive use, the equivalent command is **[expected]** `.venv/bin/tensorboard --logdir work/chapters/ch36/tb --port 6006 --host 127.0.0.1`; it stays running until you stop it. The visible output should announce the local URL. Forward that port using Chapter 27.5's SSH tunnel, then open the forwarded localhost address in your browser. Browser/tunnel interaction was not verified in this chapter. Binding localhost keeps access tied to that tunnel.

### Weights & Biases: optional, described only

**Weights & Biases**, often shortened to W&B, is a tracking service with a Python client. Its documented pattern starts a run with `wandb.init(config=...)` and records observations with `run.log(...)`. Configuration and metrics can then be compared in its dashboard. [from docs: [W&B logging guide](https://docs.wandb.ai/guides/track/log/); on 2026-12-08 this address redirected to `docs.coreweave.com` and the page was not read, so the pattern is **(unverified)**]

No W&B package, account, login or upload was used here. If you adopt it later, pass the resolved configuration and the same metric names rather than inventing a second experiment schema. Keep a local artifact you can read without the service. Whether you need shared dashboards is a workflow choice; it is not a prerequisite for learning to compare experiments.

## 36.5 Sweeps: systematic repetitions, not bigger guesses

A **sweep** runs a family of configurations. A **grid search** tries every combination from selected lists of values. A **random search** samples configurations from selected distributions. A grid is easy to inspect when only one setting changes. Random sampling can explore a wider space when several settings matter, but the sampling ranges themselves are part of the experiment.

For learning rates, consider multiplicative ranges: uniform sampling of their logarithms covers ratios evenly. Record the sampling seed and sampled configurations. Our executable sweep uses an explicit LR grid.

Read [`sweep.py`](../code/nvidia/sweep.py). It loops over seeds and learning rates. For each combination it creates a stable name and constructs the expected configuration. If the directory already exists, the saved configuration must match. A `done.json` marker means skip the completed run. An incomplete run with a valid `last.pt` gets `--resume`. An incomplete directory without a checkpoint is preserved and reported, rather than deleted automatically.

Each launch is a **subprocess**, a fresh operating-system process started by the sweep driver. The driver passes a list of arguments to `subprocess.run`; it does not build a shell string from settings. That keeps argument boundaries explicit. CUDA children receive `flock`, then `timeout 600`, then the Python command. Runs execute sequentially. A sweep does not acquire the lock around the whole loop, so another agent can use the GPU between repetitions.

We executed:

```bash
PYTHONPATH=code OMP_NUM_THREADS=4 \
  .venv/bin/python -m nvidia.sweep --device cuda
```

**[run on the Spark]** (summary; the full per-evaluation records, `runs/36/sweep-launch.txt`, are on the Spark only)
```
lr       seed best_val seconds
0.0003      0 3.2199 1.41
0.001       0 2.9058 1.47
0.003       0 3.0184 1.33
```

Each child trained for `200` steps on the paper and completed well below the requested minute of GPU work. `seconds` measures the recorded training/evaluation loop, not environment inventory, Python startup or waiting for the GPU lock. Do not interpret the tiny differences between those durations as stable LR-dependent performance effects.

The driver saves `sweep_summary.json` in the run area (the author's `runs/36/sweep_summary.json` is on the Spark only). `sweep.py` reads `EXPERIMENT_ROOT` as the runner does; unset, the run area is `runs/36`. On a clone the three `runs/36/sweep-*` folders exist with their metrics but without `done.json` or a checkpoint, so the driver without `EXPERIMENT_ROOT` stops with `incomplete with no checkpoint; preserve and inspect` (read from `sweep.py`; not run here). For a sweep of your own, put `EXPERIMENT_ROOT=work/chapters/ch36` in front of the command: the driver then writes `work/chapters/ch36/sweep-lr*-s0/` and `work/chapters/ch36/sweep_summary.json`, and the plotting module with the same variable draws them **[run here: CPU, `--device cpu --steps 4`, into a scratch folder]**. Re-running the same command on the Spark gave:

**[run on the Spark]**
```
skip complete sweep-lr0.0003-s0
skip complete sweep-lr0.001-s0
skip complete sweep-lr0.003-s0
lr       seed best_val seconds
0.0003      0 3.2199 1.41
0.001       0 2.9058 1.47
0.003       0 3.0184 1.33
```

That is **resumability** at the experiment-family level: already completed work does not repeat. Checkpoint continuation handles an individual interrupted child. The summary includes successful runs; failed subprocesses print their exit code and cause the driver to finish unsuccessfully. A missing row must not be mistaken for an untested configuration that performed badly.

The short sweep uses one seed to screen candidates cheaply. The separate baseline seed repetitions in §36.1 demonstrate variability. They are not three-seed confirmations of every LR candidate. Before promoting the winning LR to a larger run, repeat the relevant candidates with multiple seeds and a longer common budget. Avoid touching the final test set while selecting settings: the validation set guides choices; a final test set evaluates the chosen procedure.

Chapter 27.8's `sweep_lr.sh` shows the same control flow in Bash. We reuse its operational pattern, but use the new Python driver for JSON configuration checks and structured summaries. Its outputs all remain under `runs/36`; invoking the older shell sweep unchanged would write into Chapter 27's run area.

## 36.6 Use one GPU well before asking for many

First establish that one GPU is doing useful work. A small model can spend more time launching operations than multiplying matrices. Adding devices to that workload can add communication without curing the underlying overhead.

### Finding a batch that fits

An **out-of-memory error**, OOM, means the allocator could not satisfy a memory request. For a fixed model and sequence length, increase batch size in a bounded search. After a successful complete training step, record peak allocated memory. If a step fails with `torch.cuda.OutOfMemoryError`, release the failed objects, clear unused cached blocks, and return to a previously successful size. A forward-only success is insufficient: backward and optimizer-state creation also need memory.

Our executable probe in `bench_experiment.py` includes forward, backward and AdamW. It catches CUDA OOM specifically rather than swallowing unrelated exceptions. It limits the candidate list and stops if little free memory remains. On the Spark, unified memory also serves the operating system and CPU processes. Deliberately exhausting all RAM to discover a physical maximum would be a poor experiment on a shared machine.

We therefore measured a **bounded** search, not the largest physically possible batch. The script stopped at its configured cap and did not encounter OOM. The command also measures fixed-shape eager and compiled steps:

```bash
TORCHINDUCTOR_CACHE_DIR="$PWD/work/chapters/ch36/inductor" \
TRITON_CACHE_DIR="$PWD/work/chapters/ch36/triton" OMP_NUM_THREADS=4 \
flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python code/nvidia/bench_experiment.py
```

**[run on the Spark]**
```
bounded batch search: upper bound 128; never search all unified RAM
B=8 bf16=True compile=False warmup_s=0.384 ms=5.466 tok/s=93678 peak_MiB=71.38 achieved_TFLOPS=0.0649 MFU_vs_Ch28_98=0.0663%
B=16 bf16=True compile=False warmup_s=0.022 ms=5.619 tok/s=182243 peak_MiB=77.42 achieved_TFLOPS=0.1263 MFU_vs_Ch28_98=0.1289%
B=32 bf16=True compile=False warmup_s=0.026 ms=5.635 tok/s=363446 peak_MiB=89.50 achieved_TFLOPS=0.2519 MFU_vs_Ch28_98=0.2571%
B=64 bf16=True compile=False warmup_s=0.033 ms=6.177 tok/s=663120 peak_MiB=115.92 achieved_TFLOPS=0.4596 MFU_vs_Ch28_98=0.4690%
B=128 bf16=True compile=False warmup_s=0.026 ms=6.082 tok/s=1346923 peak_MiB=163.50 achieved_TFLOPS=0.9336 MFU_vs_Ch28_98=0.9526%
fixed-shape timing B=32: eager fp32, eager bf16, inductor bf16
B=32 bf16=False compile=False warmup_s=0.202 ms=4.545 tok/s=450587 peak_MiB=96.97 achieved_TFLOPS=0.3123 MFU_vs_Ch28_98=0.3187%
B=32 bf16=True compile=False warmup_s=0.019 ms=5.059 tok/s=404802 peak_MiB=89.50 achieved_TFLOPS=0.2806 MFU_vs_Ch28_98=0.2863%
W1006 11:55:25.923000 220249 torch/_inductor/utils.py:1806] [0/0] Not enough SMs to use max_autotune_gemm mode
B=32 bf16=True compile=True warmup_s=8.170 ms=2.384 tok/s=859167 peak_MiB=109.82 achieved_TFLOPS=0.5955 MFU_vs_Ch28_98=0.6077%
compile cache stays under runs/36
```

The last line is the recorded one. The script now prints the folder that `TORCHINDUCTOR_CACHE_DIR` names; with the command above that is `compile cache: <repo>/work/chapters/ch36/inductor` (read from `bench_experiment.py`; the timing part needs CUDA).

The batch probe repeats only a few steps, so treat its throughput as a quick capacity/timing screen. Read against the 🧠 question, it answers "is one GPU busy?" with *no*: from batch 8 to 128 the step grew from 5.466 to 6.082 ms while throughput grew 14.4×, and MFU against the 98-TFLOPS reference stayed under 1 %. That rules out scaling this model to more GPUs as a way to make it faster; it does not say where the time goes (Chapter 32's profiler does), and it is one run, which the 🔬 Do block repeats. The fixed-shape comparisons repeat more steps after warmup. The largest tested batch fit comfortably in this probe; that does not certify the largest safe batch for another model, a longer sequence or a notebook holding old tensors.

### Accumulation targets an update, not an allocation

Chapter 22.7 proved how gradient accumulation recovers a larger effective batch. Use that result rather than another derivation. Suppose you want a target token budget per optimizer update and cannot allocate it in one micro-batch. Divide target tokens by tokens in the micro-batch, and choose an integer accumulation count. Our arithmetic helper reports:

**[run on the Spark]**
```
target_accum = 4096 // (8 * 64) = 8
```

That is an arithmetic planning example, not an additional accumulation training measurement. If division leaves a remainder, choose the actual achievable effective budget and record it. Padding or silently rounding changes what you are claiming to compare. Accumulation does not make each micro-batch bigger, so it may preserve optimization behavior without filling the GPU as efficiently as a larger physical batch.

### bf16 and compile: measure the whole step

**bf16 autocast** selects bfloat16 for eligible operations while keeping operations that need greater precision in suitable types. The runner keeps ordinary model parameters and AdamW state in their normal types and evaluates cross-entropy from float logits. This is the mixed-precision recipe already explained in Chapters 18 and 19, not a promise that every tensor becomes bf16.

Here eager fp32 was faster than eager bf16 for the tiny model at the tested batch. That is a useful result: narrower matmul inputs do not automatically accelerate a step dominated by overhead and elementwise operations. Keep the precision choice in the configuration and examine both speed and loss when changing it.

Chapter 22.8 explains `torch.compile`, graph capture and graph breaks. Our real Inductor run paid its initialization cost in the printed `warmup_s`, then measured later steps separately. Its steady-state timing improved in this measurement. A short experiment still pays the warmup bill. Compare total duration for short jobs and steady-state throughput for long ones. The warning about SMs describes a backend tuning decision, not a failed compilation.

### Tokens per second and MFU

A **throughput** counts completed work per time. Training tokens per second counts the target positions processed across all ranks and micro-batches. It is not generation tokens per second. Our benchmark synchronizes CUDA before stopping its timer and uses known token counts; the experiment logger includes validation overhead, while the benchmark excludes validation and checkpointing. Their throughput columns therefore answer different questions.

Use Chapter 22.5's formula directly:

$$
F_{\text{token}} = 6N + 12LTd,
\qquad
\text{MFU} = \frac{R F_{\text{token}}}{P}.
$$

$N$ is parameter count, $L$ layer count, $T$ context length, $d$ model width, $R$ training tokens per second, and $P$ the comparison compute rate in FLOPs per second. **MFU**, model FLOPs utilization, estimates the fraction of that rate consumed by useful model work. The formula is an approximation to model compute, not a measurement of every executed kernel.

We use Chapter 28's measured bf16 matmul rate rounded to `98 TFLOPS`, as requested for this Spark comparison. Chapter 28 §28.8's table records `97.65 TFLOPS` at matrix size `8192` (the transcript `runs/28/bench_matmul.txt` is on the Spark only); we read that evidence rather than treating the headline low-precision marketing rate as bf16. The benchmark prints `MFU_vs_Ch28_98` to identify its denominator. This is utilization relative to a measured matmul reference, not a freshly measured theoretical hardware peak.

The printed utilization is small for this tiny model, even after compilation. Do not respond by assuming distributed training will multiply it into a well-utilized workload. Increase useful work per step, profile overhead using Chapter 32, and then consider scaling a workload large enough to benefit.

## 36.7 Many GPUs: processes, data and synchronized updates

For the mean-gradient proof and ring all-reduce byte count, see Chapter 22 §22.9; here we apply those results to launch and recovery checks.

Chapter 22.9 derived DDP and verified its gradients. Chapter 22.10 explained FSDP, tensor parallelism and pipeline parallelism. Here we turn that knowledge into launch procedures and checks, without repeating the derivations.

**`torchrun`** is PyTorch's process launcher. In these commands it is invoked as `.venv/bin/python -m torch.distributed.run`, ensuring the shared venv is used. `--nproc_per_node` selects how many worker processes run on each machine, called a **node**. The launcher's page states the equivalence with `python -m torch.distributed.run` and defines the variables in the table below [from docs: [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)]. For GPU training use one worker per GPU. Two workers on a one-GPU Spark do not create a second GPU or a useful multi-GPU comparison.

| Environment variable | Meaning |
|---|---|
| `RANK` | This worker's index across the complete job |
| `LOCAL_RANK` | This worker's index on its own node; used to select its GPU |
| `WORLD_SIZE` | Number of workers in the complete job |
| `MASTER_ADDR` | Address used to establish the worker group |
| `MASTER_PORT` | Port used for that establishment |

A **process group** is the set of workers that participate in collective operations. `dist.init_process_group` initializes it. A **collective** is an operation that participating workers execute together. **NCCL** is the GPU communication backend used here; **gloo** is the CPU backend. These names identify communication implementations, not different training objectives. [from docs: [PyTorch distributed overview](https://docs.pytorch.org/docs/stable/distributed.html)]

In `train_gpu.py`, the setup routine checks for `RANK`, initializes the backend and selects the device from `LOCAL_RANK`. On a multi-GPU job, each rank then constructs the same initial model. DDP, `DistributedDataParallel`, wraps that model and synchronizes gradients during backward. An **all-reduce** combines values across ranks and makes the result available to all participants. Chapter 22.9 explains why averaging their gradients gives the intended global mean gradient.

### Data must be different across ranks, but matched across comparisons

**Data sharding** assigns each worker its share of the examples. A `DistributedSampler` partitions an indexed dataset. When its ordering is shuffled, call `sampler.set_epoch(epoch)` so a new epoch gets the intended new ordering [from docs: [torch.utils.data](https://docs.pytorch.org/docs/stable/data.html)]. The lab uses random windows in a token stream instead of an indexed dataset, so its trainer shards sampled window starts directly.

The original trainer generates a `world * batch` group of starts for each micro-step. This is suitable for its Chapter 22.9 comparison against one process with a doubled physical batch. It does **not** automatically match one process with doubled accumulation, because that process draws separate groups using separate micro-step seeds. Equal effective batch counts alone do not mean equal examples.

The new `multigpu_train.py` adapter creates a **canonical batch**, an ordered list of window starts for the complete optimizer update. Its length is `world * batch * accum`. Each rank and micro-batch takes its assigned slice. A generator seeded by the optimizer-update index creates the same complete list for either arrangement. Read `canonical_batch` line by line: `divmod(step, accum)` recovers update and micro indices; `torch.randint` constructs the complete start list; the offset selects this rank's slice; stacking constructs `(B,T)` inputs and targets.

The adapter also fixes the loss-reporting reduction for GPU jobs. NCCL needs its reduction tensor on CUDA; the inherited helper created it on CPU when this adapter was written (`train_gpu.py`'s `all_reduce_mean` has since received the same fix, so the override is now redundant but harmless). `mean_loss` selects the current CUDA device for NCCL and CPU for gloo, then reduces and divides by the world size. The existing trainer is preserved; the adapter replaces these two helper functions at runtime before calling its `main`.

### The effective batch, explicitly

For equal-length sequences:

$$
B_{\text{effective}}=B_{\text{per GPU}}\,W\,A,
\qquad
D_{\text{update}}=B_{\text{effective}}T.
$$

$W$ is world size and $A$ accumulation count. The first expression counts sequences; the second counts target tokens. Our arithmetic helper reports:

**[run on the Spark; arithmetic only]**
```
effective_sequences = 8 * 4 * 2 = 64
tokens_per_step = 8 * 4 * 2 * 64 = 4096
```

If sequences contain padding or masked targets, count contributing targets rather than all allocated positions. If ranks contribute different token counts, blindly averaging local mean losses is not the same as a global token-weighted mean. This chapter's equality checks use equal-sized, unpadded character windows.

### Read the adapter's reporting collective

```python
device = torch.device('cuda', torch.cuda.current_device()) if dist.get_backend() == 'nccl' else 'cpu'
t = torch.tensor([value], dtype=torch.float64, device=device)  # (1,)
dist.all_reduce(t)
return t.item() / world
```

The first line selects compatible storage. The second constructs the scalar container. The third sums every rank's contribution. The last extracts the average for reporting. Every rank executes these lines; only rank zero prints. The code is exercised by the CPU checks below and a real one-rank NCCL smoke run (`runs/36/nccl-one.txt`, on the Spark only). It does not replace DDP's gradient reduction.

### Real gradient checks on the Spark CPU

First we reran the inherited Chapter 22.9 check with the original trainer: two ranks at batch `4`, versus one process at batch `8`, block `32`. The saved-gradient comparison was:

**[run on the Spark]**
```
tensors=56 max_abs_grad_diff=6.70552254e-08 loss_diff=4.76837158e-07
gradient equivalence PASS
```

Then we checked the requested accumulation arrangement with the adapter:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 code/nvidia/multigpu_train.py \
  --device cpu --steps 1 --batch 4 --block 32 --dump-grad work/chapters/ch36/ddp.pt
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/multigpu_train.py \
  --device cpu --steps 1 --batch 4 --accum 2 --block 32 \
  --dump-grad work/chapters/ch36/accum.pt
.venv/bin/python code/nvidia/compare_gradients.py work/chapters/ch36/accum.pt work/chapters/ch36/ddp.pt
```

**[run on the Spark]**
```
world 2, device cpu, matmul dtype float32, DDP; 1,120,896 params; 256 tokens/step (2 ranks x 4 x 32 x accum 1)
saved all-reduced gradient of step 0 (56 tensors) to runs/36/ddp.pt
world 1, device cpu, matmul dtype float32, single process; 1,120,896 params; 256 tokens/step (1 ranks x 4 x 32 x accum 2)
saved all-reduced gradient of step 0 (56 tensors) to runs/36/accum.pt
tensors=56 max_abs_grad_diff=0 loss_diff=0
gradient equivalence PASS
```

`--dump-grad` saves gradients before clipping or an optimizer update. The comparison checks every named parameter tensor, not only the scalar loss. Exact equality happened in the adapter CPU measurement; it is not a promise of bitwise equality for other reduction trees or GPU arithmetic. The inherited big-batch comparison had a small floating-point difference and still passed its explicit tolerance.

### Logging, checkpoints and barriers

Only rank zero should write shared metric files or an ordinary replicated-model checkpoint. Other ranks still participate in every required collective. A **barrier**, `dist.barrier()`, waits until all group members reach it. It can make workers wait for a shared rank-zero artifact, but it cannot repair workers taking different collective paths.

A common mistake puts a collective inside `if rank == 0`. Rank zero waits for peers that never enter it. Our reporting helper runs on every rank even though only rank zero prints the result. Likewise, gathering a sharded checkpoint can require every rank, even if only rank zero writes the resulting file. Do not infer “rank-zero saving” means “rank-zero participation in gathering.”

After a finite run, the inherited trainer calls `destroy_process_group`. On an exception, the launcher must terminate the remaining workers and preserve each traceback. A worker dying with OOM can make another worker appear to hang in communication; inspect the earliest failure across all rank logs.

### FSDP2: shard training state when replication does not fit

**FSDP2** is the composable fully sharded data-parallel implementation exposed by `torch.distributed.fsdp.fully_shard`. The inherited trainer calls `fully_shard` on each lab GPT block and then on the root model, before constructing the optimizer. Parameters become distributed tensors with shards on the ranks. The full parameters are gathered when needed for computation; gradients and optimizer state are distributed. [from docs: [FSDP2 API](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)]

**All-gather** reconstructs data from the participants' pieces; **reduce-scatter** combines contributions and distributes pieces of the result. These operations implement the state-sharing idea explained in Chapter 22.10. FSDP does not eliminate activations or the temporary memory needed while full parameters are in use.

Use Chapter 22.2's rough full-training state estimate, `16` bytes per parameter. The arithmetic helper produced:

**[run on the Spark; planning arithmetic]**
```
training_state_GB = 7e9 * 16 / 1e9 = 112.0
state_per_rank_GB at world4 = 28.0
```

Those are decimal GB of estimated state, not measured peak allocations of a trained model. Activation memory, buffers and gathered parameters still need room. DDP replicates the state on every GPU. FSDP divides it across ranks at additional communication cost. For the tiny lab model, FSDP is a learning exercise; replication already fits.

We ran FSDP2 on two CPU processes:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 code/nvidia/multigpu_train.py \
  --device cpu --steps 3 --batch 4 --block 32 --fsdp
```

**[run on the Spark]**
```
world 2, device cpu, matmul dtype float32, FSDP; 1,120,896 params; 256 tokens/step (2 ranks x 4 x 32 x accum 1)
step     3 loss 4.3069 lr 3.00e-04 |g|  5.140    0.4s      2078 tok/s   0.01 TFLOPS achieved
```

A separate one-step FSDP gradient dump compared with the DDP dump and produced:

**[run on the Spark]**
```
tensors=56 max_abs_grad_diff=0 loss_diff=0
gradient equivalence PASS
```

This verifies the CPU implementation on the installed PyTorch version. It does not measure GPU FSDP performance. The trainer's `--out` branch deliberately excludes FSDP, so it is not a ready sharded-checkpoint/resume implementation. The cloud exercise measures short FSDP training, not recovery of a large sharded run. Add distributed checkpointing before depending on such a run for capstone work.

### More than one node

**Rendezvous** is the meeting procedure by which workers discover the job group. `--standalone` handles one node. A multi-node launch specifies the node count, workers per node and a shared rendezvous endpoint. For already configured nodes, the outline is **[expected; unverified]**:

```bash
# Same arguments on both nodes; substitute a reachable address and a shared job ID.
OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 600 \
  .venv/bin/python -m torch.distributed.run --nnodes=2 --nproc_per_node=1 \
  --rdzv_backend=c10d --rdzv_endpoint=FIRST_NODE:29400 --rdzv_id=ch36 \
  code/nvidia/multigpu_train.py --device cuda --steps 20
```

**[expected]** Both nodes join one job with two total workers and different global ranks. This placeholder address is not executable as written. The same code and data must exist on both nodes. Each Spark locks its own GPU; a lock file on one machine does not lock the other machine.

For two Sparks over the QSFP link, follow Chapter 33.10 and NVIDIA's [Spark clustering guide](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html) **[from docs]**. Network configuration and link verification belong to that procedure. No second Spark, cable or cross-node collective was tested here. Do not infer RDMA is active merely because rendezvous over the management network succeeds.

For debugging, `NCCL_DEBUG=INFO` prints GPU communication details. `TORCH_DISTRIBUTED_DEBUG=DETAIL` adds distributed checks and diagnostics. Set them in the environment of every worker launch, then return to normal verbosity once the failure is understood. Use finite process-group timeouts in production code, and retain the outer job timeout for these exercises. A timeout preserves the machine from a stuck job; it does not identify the failed collective by itself.

## 36.8 A gated multi-GPU session on Brev

For catalog selection, bootstrap, transfer, backup and ending billing, see Chapter 34 §§34.2–8; this session begins on the prepared instance.

To present a measurement like this one, see [Chapter 54 §54.2](54_communicating_like_a_researcher.md#542-explaining-one-result-three-lengths-four-listeners) (one result at three lengths) and [§54.6](54_communicating_like_a_researcher.md#546-writing-for-other-researchers) (writing for other researchers).

Two completed sessions now replace the plan with evidence. **[run on the 4×L40S instance]** The archived environment is four NVIDIA L40S 48 GB GPUs, driver `580.126.09`, torch `2.14.1+cu130`, CUDA wheel runtime `13.0`. The author's instance record identifies massedcompute `L40Sx4`, Ada compute capability 8.9, at $4.22/hour for the whole instance. This integration reads historical logs; it launches no cloud job.

`multi_gpu_session.sh` (not included in public edition) logs the environment, bootstraps compatible wheels without sudo/apt/Docker, and launches bounded jobs. It refuses `example-gpu-host` and requires `MULTIGPU_SESSION_APPROVED=1`, set after approval. Never sync the Spark's Arm venv to an x86 instance (Chapter 34.6). The adapter [`multigpu_train.py`](../code/nvidia/multigpu_train.py) supplies canonical data windows and NCCL-compatible scalar reduction. Each job wraps its workers in one `flock ... timeout 600`.

Each scaling run holds model shape and **per-GPU** batch constant. This is **weak scaling**: total work grows with GPU count. Strong scaling keeps total work fixed. Neither table establishes time to a target validation loss, because changing the global batch changes the optimization experiment.

For aggregate rates $R_1,R_W$, speedup is $R_W/R_1$ and efficiency is $R_W/(W R_1)$. Ideal efficiency is one. **[run on the 4×L40S instance]** Run 1 used the 9,482,112-parameter lab GPT, `--batch 8 --block 128`, or $8\times128=1,024$ tokens/GPU/step, for 100 steps:

| World size | Aggregate tokens/s | Speedup | Efficiency | Achieved TFLOPS (aggregate) |
|---|---:|---:|---:|---:|
| 1 | 29,913 | 1.000× | 1.000 | 1.81 |
| 2 | 50,682 | 1.694× | 0.847 | 3.06 |
| 4 | 39,556 | 1.322× | 0.331 | 2.39 |

**[run on the 4×L40S instance]** Run 2 kept the model and used `--batch 32 --block 512`, or $32\times512=16,384$ tokens/GPU/step, for 60 steps:

| World size | Aggregate tokens/s | Speedup | Efficiency | Achieved TFLOPS (aggregate) |
|---|---:|---:|---:|---:|
| 1 | 197,956 | 1.000× | 1.000 | 14.06 |
| 2 | 358,191 | 1.809× | 0.905 | 25.45 |
| 4 | 416,601 | 2.105× | 0.526 | 29.60 |

Thus the rounded rates are 29.9k/50.7k/39.6k and 198k/358k/417k. Dividing the rounded run-2 values gives 2.11× at four GPUs; dividing the actual logged integers gives 2.104513× (2.10× to two decimals). Keep full precision until the final rounding.

These are final **cumulative** rates: total tokens divided by elapsed training-loop time, including early kernel/optimizer warmup, data handling and synchronization, but excluding installation and rendezvous before the loop. They are not steady-state kernel timings. “Achieved TFLOPS” is the trainer's modeled work rate, $R(6P+12LTd)/10^{12}$, with $P=9,482,112$, $L=6$, $d=384$ and sequence length $T$; it is not a hardware counter. The attention term changes with sequence length, so simply using $6P$ would not reproduce the logs.

![Measured throughput and efficiency for two per-GPU workloads](figures/36_ddp_scaling.png)

**[run on the 4×L40S instance]** Figure data are the archived measurements; plotting and arithmetic run here on CPU:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nvidia/plot_multigpu.py
```

The script reads all DDP JSON logs and validates final step/loss against `session.log`. JSON contains step, loss, learning rate and gradient norm, **not timings**; rates therefore come from the matching terminal records. Sources are `runs/multigpu/` and `runs/multigpu2/`. The script saves your copy of the figure as `work/chapters/ch36/36_ddp_scaling.png`. It rewrites the tracked `tutorial/figures/36_ddp_scaling.png` only when you pass that path with `--figure`.

### Why four GPUs lost to two: work versus communication

A GPU computes gradients for its local examples. DDP must then combine gradients so every replica takes the same update. Autocast uses bf16 for selected operations, but this trainer keeps parameters and their gradients in fp32. One gradient payload is therefore $S=9,482,112\times4=37,928,448$ bytes = **37.928448 decimal MB per step**, regardless of batch size.

For a ring all-reduce, reduce-scatter and all-gather each move $(W-1)S/W$ bytes per GPU. Count bytes **sent** (with an equal receive volume), not send plus receive again: $V_W=2(W-1)S/W$. This gives 37.928448 MB at two GPUs and 56.892672 MB at four. This is a ring traffic model, not proof that the recorded NCCL job selected a particular ring algorithm.

Let $K$ be tokens/GPU/step. Recover average step time from throughput as $t_W=WK/R_W$. Use the one-GPU time $C=K/R_1$ as a local-compute **proxy**, and attribute the extra time to exposed overhead $H_W=t_W-C$. **[run on the 4×L40S instance]** Derived from the rates above:

| Tokens/GPU/step | World | Step time (ms) | One-GPU proxy C (ms) | Extra H (ms) | Ring-equivalent V/H (GB/s) |
|---|---:|---:|---:|---:|---:|
| 1,024 | 1 | 34.233 | 34.233 | 0 | — |
| 1,024 | 2 | 40.409 | 34.233 | 6.176 | 6.141 |
| 1,024 | 4 | 103.549 | 34.233 | 69.317 | 0.821 |
| 16,384 | 1 | 82.766 | 82.766 | 0 | — |
| 16,384 | 2 | 91.482 | 82.766 | 8.716 | 4.352 |
| 16,384 | 4 | 157.311 | 82.766 | 74.545 | 0.763 |

For example, run 1 at four GPUs gives $t_4=4096/39556=0.103549$ s, $H_4=0.103549-0.034233=0.069317$ s, and $V_4/H_4=0.056892672/0.069317=0.821$ GB/s. At two GPUs it is $0.037928448/(0.040409-0.034233)=6.141$ GB/s. Run 2 similarly yields 4.352 and 0.763 GB/s.

These are **inferred ring-equivalent bandwidths**, not measured PCIe or socket line rates. The residual also contains CPU scheduling, scalar loss all-reduces, different warmup fractions and any changes in compute/communication overlap. No profiler separated them. In particular, the two-to-four collapse cannot be explained by the 1.5× increase in ring bytes alone: contention, transport and other overhead grow too. Their exact shares are **(unverified)**.

### Mental-model box: the path of one gradient byte

**[run on the 4×L40S instance]** Exact topology/NCCL excerpts from `runs/multigpu2/session.log`:

```text
GPU0	 X 	PHB	PHB	PHB	0-45	0-1		N/A
GPU1	PHB	 X 	PHB	PHB	0-45	0-1		N/A
GPU2	PHB	PHB	 X 	PHB	0-45	0-1		N/A
GPU3	PHB	PHB	PHB	 X 	0-45	0-1		N/A
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
brev-gtfli79fl:21822:21822 [0] NCCL INFO Using network Socket
brev-gtfli79fl:21822:21822 [0] NCCL INFO NET/Socket : GPU Direct RDMA Disabled for HCA 0 'eth0'
brev-gtfli79fl:21823:21823 [1] NCCL INFO P2P is disabled between connected GPUs 1 and 0. You can repress this message with NCCL_IGNORE_DISABLED_P2P=1.
```

> **PHB** describes the physical route through a PCIe host bridge; it does not by itself tell us whether direct access works. **P2P disabled** says NCCL cannot use GPU peer-to-peer access for the reported pair. **GPU Direct RDMA Disabled** says the network adapter cannot directly transfer this GPU's memory through that backend; RDMA means remote direct memory access, and HCA names the network adapter. **Using network Socket** identifies NCCL's selected network backend as sockets, not an RDMA fabric. The host-staged mental model is: GPU gradient buffer → PCIe → host RAM → host transport → host RAM → PCIe → receiving GPU, where values are reduced and eventually distributed. A same-host socket need not send bytes out onto an external cable. NCCL can also choose shared-memory paths for local channels; these excerpts do not trace each byte or prove that every collective channel used sockets. In NCCL's design the selected network backend (here sockets) carries traffic *between nodes*; within one node, when P2P is unavailable, NCCL normally falls back to its SHM transport, which stages data through host shared memory and matches the host-staged picture without any socket. The script's `grep ... | head -16` cut the log before any channel/transport lines, so which transport these channels used is **(unverified: no channel-level NCCL lines were captured)**. The absence of NVLink and reported disabled P2P remove the direct fast GPU path; the exact channel routing is **(unverified)**.

**[from docs]** NVIDIA specifies L40S as PCIe Gen4 x16, 64 GB/s bidirectional, with **no NVLink** ([L40S specifications](https://www.nvidia.com/en-us/data-center/l40s/)). NVIDIA lists H100 SXM NVLink at 900 GB/s and H100 NVL at 600 GB/s ([H100 specifications](https://www.nvidia.com/en-us/data-center/h100/)). These are interconnect specifications, not application all-reduce rates. Even interpreting 900 GB/s aggregate as an illustrative 450 GB/s per direction gives a very different scale from our inferred 0.8–6.1 GB/s. Host staging, shared paths and synchronization prevent equating a PCIe headline with collective throughput.

### Predict the second run before looking at its multi-GPU rows

For fixed model, dtype and world size, the gradient bytes per step stay fixed while per-GPU computation grows with batch. The useful first model is $t=C+H$ and $E=C/(C+H)$. Communication time is approximately fixed **only while transport, overlap and contention stay similar**. Bigger batches amortize it. Compute time need not grow linearly: larger matrix operations use the GPU better, and changing block length also changes attention work.

Use run 1's overheads and only run 2's **one-GPU** baseline: $C_\text{big}=16384/197956=82.766$ ms. Predict $R_W=WK/(C_\text{big}+H_{W,\text{small}})$. **[run on the 4×L40S instance]** Arithmetic from those measurements:

| World | Predicted run-2 tok/s | Observed | Prediction error |
|---|---:|---:|---:|
| 2 | 368,420 | 358,191 | +2.86% |
| 4 | 430,924 | 416,601 | +3.44% |

The predictions are 1.861× and 2.177× speedup. They are useful despite the model's simplifications. This is the chapter's research move in one table: a model fitted on run 1, a prediction written down before run 2's multi-GPU rows were read, and the error stated (+2.86 % and +3.44 %). The prediction could have failed; a model that cannot fail explains nothing. A blind 16× multiplication of the small one-GPU step time would miss the improved utilization: measured compute proxy rises from 34.233 to 82.766 ms, not sixteenfold. At small batch four GPUs spend about 69 ms of extra time around 34 ms of local work; at large batch roughly 75 ms surrounds 83 ms. That explains the efficiency change from 0.331 to 0.526 without pretending four GPUs give four times the speed.

### What the orchestrator ran on the approved instance

```bash
MULTIGPU_SESSION_APPROVED=1 bash code/nvidia/multi_gpu_session.sh
```

The run-2 log records the larger arguments above. Run 2 used `multi_gpu_session_big.sh` (not included in public edition), which differs from the run-1 script only in its `COMMON` arguments (`--steps 60 --batch 32 --block 512 --log-every 20`), its `big-` file names and an added topology/NCCL probe. The Spark-side orchestrator `runs/brev/orchestrate_l40s.sh` is in the repository; `orchestrate_l40s2.sh` survives only in the Spark's copy of `runs/brev/`. The tracked one does not record the hostname repair below (the other was not read), so that fix remains **(unverified)**. The completed session logs and per-step JSON are present. **[run on the 4×L40S instance]** Both successful logs end with:

```text
:: done ===
```

**[run on the 4×L40S instance]** Both fp32 gradient probes report:

```text
tensors=56 max_abs_grad_diff=0 loss_diff=0
gradient equivalence PASS
```

This separate probe uses a **1,120,896-parameter** model, not the scaling model: one GPU accumulates two microbatches of four sequences of length 32, versus two DDP ranks each processing one such microbatch. The canonical adapter makes these the same 256 target tokens. All 56 saved gradient tensors, before clipping or updating, matched bitwise for this fp32 probe. It verifies batch partitioning, accumulation normalization and DDP gradient averaging for this case. It does not verify every model shape, later optimizer steps, checkpoint recovery or convergence. bf16 should not be expected to match bitwise: rounding in lower-precision operations and different accumulation/reduction orders can produce differences because floating-point addition is not associative. Even fp32 zero difference here is an observation, not a universal guarantee.

**[run on the 4×L40S instance]** Two-GPU FSDP2 finished 20 steps at 16,384 tok/s in run 1 and **198,240 tok/s in run 2**. The latter is 55.3% of DDP's 358,191 tok/s at the same per-GPU batch, or 1.807× as much time per token. But DDP ran 60 steps: its matching 20-step cumulative rate is 291,174 tok/s, making FSDP 68.1% of that rate. Warmup and different schedules confound the full-run comparison; this is a training smoke test, not an isolated sharding benchmark or recovery test.

FSDP2 shards parameters, gradients and optimizer state, gathering parameters for computation and reduce-scattering gradients. These extra transfers buy memory capacity. For fp32 parameters/gradients and two fp32 Adam moments, persistent state is $P(4+4+4+4)=16P$ bytes, excluding activations, buffers and temporary gathered parameters. Our model needs only **151.714 MB**, so sharding saves little relative to 48 GB. An illustrative **4-billion-parameter** model needs **64 GB**, which cannot fit on one 48 GB GPU even before activations; two shards reduce persistent state to **32 GB per GPU**, leaving nominal room for the rest. Whether it actually fits depends on activations and transient gathers **(unverified)**. Sharding is worth its communication cost when it enables a model/batch that replication cannot hold.

### Two failures that happened before useful training

**Missing training text. [run on the 4×L40S instance]** `runs/multigpu/session.log.failed1` contains:

```text
[rank0]: FileNotFoundError: [Errno 2] No such file or directory: '/home/shadeform/file.transformer/paper/attention_is_all_you_need.txt'
```

Read the first worker traceback rather than only torchrun's final launcher failure: it identifies an input path, not a CUDA problem. The investigation traced it to rsync `--exclude paper`, which removed the training corpus along with the PDFs. Sync the needed text explicitly and check `test -s paper/attention_is_all_you_need.txt` in the remote working directory before launching ranks. A successful code sync does not prove data dependencies arrived.

**Rendezvous hang. [run on the 4×L40S instance]** Exact excerpts from `runs/multigpu2/session.log.failed_rendezvous`:

```text
[W1006 17:48:38.820219264 socket.cpp:764] [c10d] The IPv6 network addresses of (avail-genfinancial.msp.origix.net, 45037) cannot be retrieved (gai error: -2 - Name or service not known).
[E1006 17:53:22.320928027 socket.cpp:1028] [c10d] The client socket has timed out after 300000ms while trying to connect to (avail-genfinancial.msp.origix.net, 45037).
```

The author's session account records about 20 minutes lost. `torchrun --standalone` creates a local c10d rendezvous, selects a free port and forms a worker group; the TCPStore is a small TCP key/value service used to exchange startup information. Local workers still need to resolve/connect to the address advertised for that store. An unresolvable fully qualified domain name (FQDN) can therefore stall a one-machine job before its first training step. The warning's word “IPv6” does not establish that disabling IPv6 is the remedy: the concrete evidence is name lookup failure and a TCPStore timeout.

Check the actual name Python advertises, on the instance:

```bash
.venv/bin/python -c 'import socket; n=socket.getfqdn(); print(n); print(socket.getaddrinfo(n, None))'
```

The reported repair made `socket.getfqdn()` resolvable through `/etc/hosts`; on this single-node host a mapping such as `127.0.0.1 avail-genfinancial.msp.origix.net` supplies a local answer. The edit itself is not preserved in the supplied log **(unverified)**. Do not use a loopback mapping for peers on different nodes. An alternative for a single-node **static** rendezvous is:

```bash
MASTER_ADDR=127.0.0.1 MASTER_PORT=29500 .venv/bin/python -m torch.distributed.run \
  --nnodes=1 --node_rank=0 --nproc_per_node=4 \
  --master_addr=127.0.0.1 --master_port=29500 code/nvidia/multigpu_train.py \
  --device cuda --steps 60 --batch 32 --block 512 --d-model 384 \
  --layers 6 --heads 6 --kv-heads 2 --d-ff 1024
```

This alternative is **(unverified)** here. Omit `--standalone`: merely exporting `MASTER_ADDR=127.0.0.1` while retaining standalone need not override its dynamically advertised endpoint. Choose an unused port and apply the same approval/lock/timeout procedure before a future run.

### Cost arithmetic before the meter starts

The author's historical instance record gives run 1 roughly 15 minutes: $4.22\times15/60=\$1.055$, about **$1**. Run 2 was up **12:40–13:21**, about 40 minutes (41 by the clock): $4.22\times40/60=\$2.813$, or $2.884 for 41 minutes, about **$3**. Total Brev spend so far was approximately **$10 of $50**, including earlier sessions. These are author-supplied duration/budget records, not a reconstructed invoice **(unverified)**; billing boundaries can differ from training timestamps. The rate is per instance, not per GPU.

The cost of the **information** matters. About $1 established that a small workload can get slower with four GPUs and verified one exact-gradient case. About $3 tested the larger-workload prediction, exposed topology/transport limitations, exercised FSDP and taught a rendezvous repair. Most paid time was provisioning, debugging and idle time rather than these seconds-long training loops. Check data and hostname resolution before starting the meter; collect evidence and end billing promptly using Chapter 34's lifecycle procedure. A future rental still requires approval and a refreshed quote.

## 36.9 Multi-GPU inference is a different experiment

Training parallelism and serving parallelism share vocabulary but optimize different work. **Tensor-parallel inference** splits one model's computations across GPUs so one request can use their combined capacity. The documented vLLM command shape is **[from docs; unverified here]** `vllm serve MODEL --tensor-parallel-size 2`; the expected result is one server using a model split across two GPUs, subject to model and hardware compatibility ([vLLM parallelism and scaling](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/), which returned HTTP 429 on 2026-12-08, so the flag is **(unverified)** today; Chapter 33.5). No server was launched here. If the whole model and its required KV cache already fit on each GPU, independent replicas can instead handle separate requests: **data-parallel inference**. That can improve aggregate request throughput while avoiding per-layer communication between replicas. It does not make a single request use both GPUs. Choose based on model capacity, concurrency, latency and measured throughput; training MFU is not the right serving metric. Chapter 33 develops the inference measurements and frameworks.

## 36.10 Troubleshooting and a run checklist

| Symptom | What to inspect | Action |
|---|---|---|
| Notebook cannot import a package that the terminal imports | `sys.executable`, selected kernel | Select the Chapter 29 `tutorial` kernel |
| Notebook GPU memory stays high | Live references, output history, allocated versus reserved memory | Delete unused tensors and graphs; restart after saving |
| Existing run name is refused | Its `config.json`, checkpoint and completion marker | Resume the matching run or choose a new name |
| Resume config differs | Architecture, schedule, precision, data path | Keep the original experiment or explicitly create a new family |
| JSONL extends beyond checkpoint | Last recorded step versus checkpoint step | Preserve evidence and reconcile before appending |
| CPU comparison matches counts but not gradients | Actual example IDs and their ordering | Use the canonical batch adapter, then check pre-clipping gradients |
| NCCL rejects a CPU tensor | Device of the reduction tensor | Use the adapter's CUDA-aware scalar reduction |
| A barrier hangs | Earlier rank tracebacks and collective order | Find the missing or failed participant; all ranks enter collectives |
| “Address already in use” | Rendezvous or dashboard port and owning process | Choose another unused port; do not kill somebody else's listener |
| One rank OOMs and others wait | Per-rank batch/device and first traceback | Reduce the per-rank batch and relaunch the whole job |
| Adding GPUs gives poor efficiency | Work per rank, topology, communication and startup | Compare a useful larger workload and profile it |
| Compile seems slower | Compile warmup versus subsequent steps | Report both durations; compare the appropriate budget |
| Git fields say unavailable | Whether the synced copy includes `.git` | Preserve the failure and archive source identity separately |
| CUDA is false only in a restricted tool surface | Host access versus interpreter/package state | Verify permitted host execution before changing drivers |

The last row occurred during authoring. In the restricted surface, PyTorch reported no CUDA device and `nvidia-smi` could not reach the driver. The permitted host execution reported CUDA available and `NVIDIA GB10`. No driver or system configuration changed. The GPU measurements above used that host execution, with the same shared venv and GPU lock. Diagnose the surface before concluding the machine is broken.

### Run it

1. Write one sentence naming your question, independent variable, baseline, metric and budget. Choose the comparison before running it.
2. Start with the small CPU tests and read the configuration parser. Confirm that a saved config reconstructs the intended run.
3. Run one bounded baseline through the interface you prefer. Inspect the directory contract, not just the terminal's final line.
4. Execute a small sweep sequentially. Inspect failures and incomplete directories before making a summary table.
5. Plot saved validation observations and repeat promising settings with multiple seeds. Keep evaluation conditions identical.
6. Measure one-GPU memory and complete-step timing with warmup and synchronization. Keep capacity searches bounded on unified memory.
7. Run the CPU DDP/accumulation gradient check before introducing GPU communication. Read the adapter and identify its matched examples.
8. Use future cloud sessions only through the approved operator. Preserve logs and cost records; distinguish measured results from the remaining unverified claims in §36.8.



---

### 🔬 Do: an experiment, end to end

**Research move: a correctness gate with declared tolerances, then a repeated throughput measurement with a threshold.** Before any speed claim about rearranged work, prove the rearrangement computes the intended update (with a negative control that must fail); then measure whether one GPU is busy before asking for more.

**Question and hypotheses.** When does rearranging work preserve the update we intend to study, and is one GPU worth scaling out yet? (H1, gate) Canonical examples and normalized micro-batch losses reproduce the full-batch gradient: relative L2 error below `2e-5` in fp32 and below `0.03` in bf16 for every seed, while the wrong-sum control is off by the accumulation factor. (H2, throughput) The tiny benchmark model is overhead-bound: from batch 8 to batch 128 its tokens/s rises at least 10× (the step time grows less than 1.6×) in every repeat.

**Design.**

- **(A) Gate.** The driver reuses `multigpu_train.canonical_batch` and the GPT/data components of `run_experiment`: three seeds compare one full batch with four micro-batches (each B4/T64) in a 751,744-parameter model, after asserting identical ordered inputs and targets. Weights, data and loss are fixed; both fp32 and bf16 autocast run on one GPU. Gradients are compared **before** clipping or updating, by relative L2 and maximum absolute error. The negative control sums micro-batch means without dividing by the accumulation count. The thresholds are choices for this probe, not universal tolerances.
- **(B) Throughput.** `code/nvidia/bench_experiment.py` times forward, backward and AdamW for a 2-layer, 64-wide model at batches 8–128 (bf16, three timed steps each), then fixed-shape eager and compiled steps. Three repeats, each its own locked job. **Metrics:** tokens/s and step ms at B8 and B128, their ratio, and `MFU_vs_Ch28_98` (utilization against Chapter 28's canonical 98 TFLOPS). **Variance source:** the spread of the three repeats (the batch probe itself times only three steps, so expect noise). **Reference:** §36.6's run, quoted below.

Check `nvidia-smi` and `uptime`; wait if another GPU job is active. From the repository root on the Spark:

```bash
# (A) gate: three seeds x two dtypes (seconds of GPU)
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 flock ~/file.transformer/.gpu.lock timeout 300 \
  .venv/bin/python code/research/experiments/ch36_accumulation.py --device cuda --out work/chapters/ch36/gate
# (B) throughput: three repeats (about half a minute each; the first compile is the slow part)
for r in 1 2 3; do
  TORCHINDUCTOR_CACHE_DIR="$PWD/work/chapters/ch36/inductor" TRITON_CACHE_DIR="$PWD/work/chapters/ch36/triton" \
  OMP_NUM_THREADS=4 flock ~/file.transformer/.gpu.lock timeout 600 \
    .venv/bin/python code/nvidia/bench_experiment.py > work/chapters/ch36/bench_repeat0$r.txt 2>&1
done
grep -H "^B=8 \|^B=128 " work/chapters/ch36/bench_repeat0*.txt
```

The gate needs a new directory each time (its default holds the author's reference). For CPU practice of (A), add `--smoke` and an `--out` under `work/chapters/ch36/extra/`; see the [driver guide](../code/research/experiments/README.md). (B) needs CUDA.

| Part | Row | Observation | Threshold | Pass? |
|---|---|---|---|---|
| A | seed 0–2, fp32 / bf16 | relative L2 ___ / ___; wrong-sum ratio ___ | `2e-5` / `0.03`; ratio 4.000 | ___ |
| B | repeat01–03 | B8 ___ tok/s, ___ ms; B128 ___ tok/s, ___ ms; ratio ___× | ratio ≥ 10× | ___ |
| B | median (range) | ratio ___× (___–___); MFU at B128 ___ % | | |

**[run on the Spark]** Author's reference for (A), 2026-10-06, `example-gpu-host`; NVIDIA GB10, torch 2.14.1+cu130 (`runs/research/reference/ch36/reference/raw.txt`):

```text
device=cuda params=751744 micro=4 accum=4 T=64 matched_examples=True
seed dtype relative_L2_error max_abs_error wrong_sum_norm_ratio
0 fp32 1.339e-07 3.166e-08 4.000
0 bf16 1.921e-03 6.104e-04 4.000
1 fp32 1.405e-07 4.470e-08 4.000
1 bf16 1.957e-03 4.890e-04 4.000
2 fp32 1.201e-07 5.960e-08 4.000
2 bf16 1.913e-03 5.391e-04 4.000
```

**[run on the Spark]** Reference for (B), §36.6's batch-sweep lines (one run):

```text
B=8 bf16=True compile=False warmup_s=0.384 ms=5.466 tok/s=93678 peak_MiB=71.38 achieved_TFLOPS=0.0649 MFU_vs_Ch28_98=0.0663%
B=128 bf16=True compile=False warmup_s=0.026 ms=6.082 tok/s=1346923 peak_MiB=163.50 achieved_TFLOPS=0.9336 MFU_vs_Ch28_98=0.9526%
```

Derived: 1,346,923 ÷ 93,678 = 14.4× more tokens/s for a step only 1.11× longer.

**What would change your mind.** H1 fails if examples mismatch, if any error exceeds its declared threshold, or if the wrong-sum control does *not* show the factor 4: then accumulation is not equivalent in this code and every later scaling comparison is suspect. H2 fails if any repeat gives a B128 ÷ B8 ratio below 10×: then the GPU is already busy at small batch, and the "overhead-bound" diagnosis is wrong for your setup. **What this does not show:** collective communication or multi-GPU throughput (A is single-process; §36.8 is the multi-GPU evidence), later optimizer trajectories, or where the overhead time goes (Chapter 32).

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.4277 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
36-trial1 (exit 0):
device=cuda params=751744 micro=4 accum=4 T=64 matched_examples=True
seed dtype relative_L2_error max_abs_error wrong_sum_norm_ratio
0 fp32 1.339e-07 3.166e-08 4.000
0 bf16 1.921e-03 6.104e-04 4.000
1 fp32 1.405e-07 4.470e-08 4.000
1 bf16 1.957e-03 4.890e-04 4.000
2 fp32 1.201e-07 5.960e-08 4.000
2 bf16 1.913e-03 5.391e-04 4.000
36-bench1 (exit 0):
B=8 bf16=True compile=False warmup_s=0.400 ms=5.023 tok/s=101921 peak_MiB=71.38 achieved_TFLOPS=0.0706 MFU_vs_Ch28_98=0.0721%
B=128 bf16=True compile=False warmup_s=0.028 ms=6.370 tok/s=1286037 peak_MiB=163.50 achieved_TFLOPS=0.8914 MFU_vs_Ch28_98=0.9096%
36-bench2 (exit 0):
B=8 bf16=True compile=False warmup_s=0.402 ms=5.366 tok/s=95423 peak_MiB=71.38 achieved_TFLOPS=0.0661 MFU_vs_Ch28_98=0.0675%
B=128 bf16=True compile=False warmup_s=0.027 ms=6.076 tok/s=1348184 peak_MiB=163.50 achieved_TFLOPS=0.9345 MFU_vs_Ch28_98=0.9535%
36-bench3 (exit 0):
B=8 bf16=True compile=False warmup_s=0.436 ms=13.162 tok/s=38899 peak_MiB=71.38 achieved_TFLOPS=0.0270 MFU_vs_Ch28_98=0.0275%
B=128 bf16=True compile=False warmup_s=0.052 ms=13.695 tok/s=598187 peak_MiB=163.50 achieved_TFLOPS=0.4146 MFU_vs_Ch28_98=0.4231%
36-bench1 B128/B8 targets/s=12.618x
36-bench2 B128/B8 targets/s=14.129x
36-bench3 B128/B8 targets/s=15.378x
```

### 🛠 Build: the artefact

Your artefact is the **measurement table** `work/chapters/ch36/results.md`: the six gate rows from `gate/raw.txt` with their thresholds and pass marks; the three throughput rows (`repeat01`–`repeat03`) with B8 and B128 tokens/s, step ms, the ratio and MFU against 98 TFLOPS; a median-and-range row; and a reference column (the author's gate run and §36.6's sweep). Add the source and data hashes from `gate/result.json`, a canonical-batch partition diagram, and the next distributed check written as a *proposed* experiment with a matched global batch, clearly separate from completed evidence. Compare with `runs/research/reference/ch36/reference/` (local/historical artifact omitted); do not copy it.

**Done when** this prints `ch36 done` (it fails on a fresh clone, which contains only the author's `reference/` and the README):

```bash
test -f work/chapters/ch36/gate/result.json && test -s work/chapters/ch36/bench_repeat03.txt \
  && grep -q "repeat03" work/chapters/ch36/results.md && grep -q "MFU" work/chapters/ch36/results.md \
  && grep -Eq "^Prediction score: (hit|near|miss)" work/chapters/ch36/log.md && echo "ch36 done"
```

### 🗣 Speak: explain it out loud

Record two minutes from this skeleton:

- **Claim:** “Accumulating four normalized micro-batches reproduced the full-batch gradient to ___ in fp32 and ___ in bf16; and this tiny model's single GPU is far from busy, so more GPUs would not help it.”
- **Why:** “Each micro-batch loss must be divided by the number of micro-batches; and a step this small is dominated by launches, not arithmetic.”
- **Evidence:** “Three seeds under the thresholds, the wrong-sum control at exactly 4.000; tokens/s rose ___× from batch 8 to 128 while MFU stayed at ___ %.”
- **Caveat:** “One process, before any update; communication and convergence are untested.”

**Whiteboard:** draw one global update partitioned into micro-batches and ranks, derive the weighting for equal-length targets, then show what changes when valid target counts differ; beside it, sketch step time against batch for an overhead-bound and a busy GPU.

**Model abstract (150 words):** use this measured reference to check scope; write your own abstract, adding your throughput result, before requesting feedback.

We compared full-batch and accumulated gradients using the chapter's canonical data-window sampler and lab GPT on an NVIDIA GB10. The model contained 751744 parameters. Four micro-batches of four sequences at length sixty-four contained exactly the same ordered examples as the full batch. Across three seeds, fp32 relative gradient errors ranged from 1.201e-07 to 1.405e-07. With bf16 autocast, they ranged from 1.913e-03 to 1.957e-03. These measurements were taken before clipping or optimizer updates. A negative control that omitted division by the accumulation count produced a gradient norm ratio of 4.000 relative to correctly normalized accumulation in every row. The result verifies example partitioning and normalization for this single-process probe while exposing precision-dependent differences. It does not establish bitwise equivalence, later optimization trajectories, distributed collective correctness or scaling efficiency. A subsequent distributed check should preserve these examples and compare gradients before interpreting throughput or convergence differences as consequences of parallel execution alone.

**The senior researcher's follow-up question:** “Your GPU runs this model at under 1 % MFU. Someone proposes four GPUs to make it faster. What do you say, with numbers?” *A good answer uses your measured ratio to show the GPU is overhead-bound, cites §36.8's measured four-L40S result (two GPUs 1.69×, four 1.32× at the small batch) as evidence that communication swamps small steps, and proposes the cheaper fix first: a bigger batch or model, `torch.compile`, then a re-measurement.* Two more: “Why not compare losses only?” *A scalar can agree while some gradients are wrong; compare the full vector.* “Why not demand identical bf16 bits?” *Different reduction orders round differently; declare a tolerance.*

### 📓 Act: the researcher's log

Create `work/chapters/ch36/log.md` from the [research log template](../code/research/research_log_template.md): **date / question / prediction / setup / result / interpretation / surprise / prediction score / decision / next experiment**. Link `gate/raw.txt`, the three bench files, your table, abstract and recording.

**Score the prediction** on its own line: `Prediction score: hit — ...`, `near — ...` or `miss — ...`. Criterion: **hit** if both error magnitudes in (a) are within one power of ten of the measured ones *and* your ratio (b) is within 25 % of the measured median; **near** if (a) was right in order (bf16 error larger than fp32) and one magnitude matched; **miss** otherwise. Explain without rewriting the prediction. State one next experiment with a stopping condition.

**Spaced practice:** redraw the whiteboard tomorrow and next week without notes; revisit your weakest critique dimension when re-scoring the five skills monthly ([mentor loop](../MENTOR.md)).

**Open questions:**

- How should unequal valid-token counts weight accumulation? [Chapter 37](37_capstone_training_runs.md).
- Which precision errors actually change optimization? [Chapter 40](40_numerics_and_mixed_precision.md).
- What evidence makes a multi-GPU scaling claim reproducible? [Chapter 49](49_reproducing_papers.md).

**Submit for critique:** render the fixed prompt with your files and paste it, with the [rubric](../code/research/rubric.md), into Claude or Codex; include the raw evidence:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch36/log.md ABSTRACT=work/chapters/ch36/abstract.md \
  RESULTS=work/chapters/ch36/results.md RAW=work/chapters/ch36/gate/raw.txt \
  > work/chapters/ch36/critique_prompt.txt
```

Save the critique in your log. After the protocol's reflection interval, record **agree / disagree with evidence / next step**, then revise the weakest part.

## ✅ Check yourself

1. What makes a run an experiment rather than just training? *(A stated question, a controlled change, a baseline, a fixed comparison budget and a metric whose evaluation procedure is chosen in advance.)*
2. Why do three seeds tell you more than one favorable loss? *(They expose some dependence on initialization and sampled data. Their mean and spread help judge a proposed improvement; they do not prove universality.)*
3. Why does `empty_cache()` fail to free a tensor still stored in `probe`? *(The allocation is live, not an unused cache block. Remove all references, or restart the kernel after saving work.)*
4. Why save resolved `config.json` rather than only the command? *(Defaults and file-loaded settings affect the run too. The resolved configuration records the complete choices that were actually used.)*
5. What must a checkpoint preserve for exact continuation? *(Weights, optimizer state, step/schedule position, data identity and relevant random-generator states. The runner also preserves tokenizer characters and checks configuration compatibility.)*
6. Does equal effective batch imply that DDP and accumulation gradients match? *(Only when examples, weights, loss weighting and other conditions also match. The adapter partitions one canonical global batch; the original trainer's accumulation sampling alone does not establish that identity.)*
7. Why use FSDP when DDP already distributes examples? *(DDP replicates training state on every GPU. FSDP shards it to reduce per-rank state memory, at the cost of additional communication and temporary gathers.)*
8. Why did four L40S GPUs improve from 0.331 to 0.526 efficiency at the larger batch? *(More local compute amortized a similar exposed communication/overhead cost per step; this is weak scaling, not a same-global-batch or equal-loss comparison.)*

## Sources

Checked on 2026-12-08. The PyTorch `stable` links resolved to the 2.15 documentation on that day; the recorded runs used torch 2.14.1.

**Primary sources**

1. *torchrun (Elastic Launch)*, PyTorch documentation. https://docs.pytorch.org/docs/stable/elastic/run.html. `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`; equivalence with `python -m torch.distributed.run`; the c10d rendezvous flags (§36.7, §36.8). The page spells flags with hyphens (`--nproc-per-node`); the underscore spelling used here ran on torch 2.15 **[run here]**.
2. *Distributed communication package (torch.distributed)*, PyTorch documentation. https://docs.pytorch.org/docs/stable/distributed.html. NCCL for CUDA, Gloo for CPU; `NCCL_DEBUG=INFO`; `init_process_group` timeouts (§36.7). The `TORCH_DISTRIBUTED_DEBUG` section lay beyond the part of the page that was read.
3. *torch.distributed.fsdp.fully_shard*, PyTorch documentation. https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html. Sharded parameters, gradients and optimizer state; all-gather and reduce-scatter; apply to each layer, then the root (§36.7).
4. *torch.utils.data*, PyTorch documentation. https://docs.pytorch.org/docs/stable/data.html. `DistributedSampler.set_epoch` (§36.7).
5. *torch.utils.tensorboard*, PyTorch documentation. https://docs.pytorch.org/docs/stable/tensorboard.html (§36.4). Cited by the lesson; not re-read for this check.
6. *NVIDIA L40S*, NVIDIA. https://www.nvidia.com/en-us/data-center/l40s/. 48 GB, "PCIe Gen4 x16: 64GB/s bidirectional", NVLink support "No" (§36.8).
7. *NVIDIA H100*, NVIDIA. https://www.nvidia.com/en-us/data-center/h100/. NVLink 900 GB/s (SXM) and 600 GB/s (NVL) (§36.8).
8. *DGX Spark User Guide: ConnectX-7 Networking*, NVIDIA. https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html. Two Sparks joined by QSFP cables (§36.7).
9. Goyal et al., *Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour*, 2017. https://arxiv.org/abs/1706.02677 (the 🧠 block; in-repo [explainer](../paper/explainers/goyal_linear_scaling_rule_1706.02677.md)). Not re-read for this check.

**Secondary sources to expand with**

- PyTorch tutorials, "Distributed Data Parallel in PyTorch" series: DDP, `torchrun`, fault tolerance.
- NCCL user guide (docs.nvidia.com/deeplearning/nccl): transports, `NCCL_DEBUG`, peer-to-peer and shared-memory paths.
- Zhao et al., *PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel* (2023).
- Bergstra and Bengio, *Random Search for Hyper-Parameter Optimization* (JMLR 2012): §36.5's grid versus random search.

**Unverified claims**

- §36.4: the W&B `wandb.init(config=...)` / `run.log(...)` pattern (the cited address redirected; not read).
- §36.9: vLLM's `--tensor-parallel-size` flag (the page refused the request on the check date).
- §36.7: `TORCH_DISTRIBUTED_DEBUG=DETAIL` (not reached on the page).
- §36.8: the price $4.22/hour and "massedcompute `L40Sx4`" come from the author's instance record, dated 2026-10-06; no tracked receipt states them. Get a fresh quote.
- §36.8: which NCCL transport carried the gradients, the hostname repair, and the cost durations (already labelled).

Previous: [Chapter 35: After the paper II: reasoning, agents, retrieval, and mixture-of-experts ←](35_reasoning_agents_rag_moe.md)

Next: [Chapter 37: Capstone: your training runs →](37_capstone_training_runs.md)
