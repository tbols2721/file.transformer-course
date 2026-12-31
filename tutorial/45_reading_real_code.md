# Chapter 45: Reading real code: nanoGPT, Hugging Face's Llama, and llama.cpp, mapped to what you built

> **Level:** 301. Part V: Going deeper. Assumes Chapters 7–8, 19, 22.9, 25, 31, and 33.
> **Goal:** Open a real Transformer implementation, trace a request from token IDs to logits, and distinguish model mathematics from loading, training, caching, and backend machinery.
> **Code:** `code/reading/map_nanogpt.md`, `hf_llama_tour.py`, `gguf_reader.py`, `load_gpt2_into_lab.py`, `test_reading.py`, and `evidence.py` in that directory. · notebook: [notebooks/nb45_reading_real_code.ipynb](../notebooks/nb45_reading_real_code.ipynb)

---

You already built the important mathematical pieces. Production code makes them harder to recognise because it must also handle files, devices, optional kernels, distributed processes, and older checkpoints. The way through is to trace one request, write down its tensor shapes, and ask who owns each piece of state. A class name alone cannot tell you whether a model matches your model.

Everything executed in §§45.1–45.6 ran on the author's CPU workstation using the existing `.venv`; the 🔬 Do reference run was later executed on the Spark's CPU and is labelled **[run on the Spark]**. **[run here]** means measured here; **[from docs]** means a linked source description; **[expected] (unverified)** means an execution we did not perform. No packages were installed. No Spark job, CUDA benchmark, container, or cloud instance was launched. Source inspection is evidence about what code says, not a benchmark of that code.

The source-tour helpers live in `code/reading/`. All commands below start at the repository root unless they say otherwise.

### 🧠 Think: the question behind this chapter

How do you prove an implementation reuses history without changing predictions? [Ainslie and colleagues](../paper/explainers/ainslie_gqa_2305.13245.md) sought a cache-size and quality compromise through grouped-query attention. This code-reading exercise tests a prerequisite: cache semantics in the chapter's tiny GQA Llama. A familiar class or backend name is weak evidence. Trace actual forwarded positions and compare logits against an independent full-prefix computation before turning a source description into a performance claim.

Prediction: ____ (write it in your log before continuing). With prefixes of 4, 8 and 16 tokens and three tokens appended one at a time, write how many positions the embedding layer will process in total with the cache, and without it (each step re-running the whole prefix). Then write the largest logit difference you expect between the two paths, as an order of magnitude.

## 45.1 How to read a codebase without getting lost

> **Mental model — what / why / how**
>
> ```text
> command or application
>   -> entry point -> configuration -> model construction / weight loading
>   -> token IDs -> forward -> logits -> loss OR sampler
>                         -> dispatcher -> backend -> CPU/GPU operations
> ```
>
> **What:** A model lives inside a larger program; trace the call that actually runs it.
>
> **Why:** This replaces the misconception that reading the architecture class tells you everything about training or serving.
>
> **How:** The experiment below identifies the installed Python source, its contents, and the cloned revisions. Python's import path determines which implementation you execute; Git's commit identifies which source you are reading.

Run this to anchor the tour to real files. It imports the installed packages, hashes the Llama source, and asks Git for the checked-out commits. It does not construct a large model.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/reading/evidence.py map
```

**[run here]**

```text
torch 2.14.1+cpu transformers 5.18.0 CUDA available False
installed Llama: .venv/lib/python3.13/site-packages/transformers/models/llama/modeling_llama.py
Llama source SHA256: 0108c9ddea94cadf55de878eb0e78bba0a8cf26349b3253f6d2f0c63d1805dd0
nanoGPT 3adf61e154c3fe3fca428ad6bc3818b27a3b8291
llama.cpp abeada335e2e78bd3fe63febafab7e900ce75810
cached GPT-2 revision: 607a30d783dfa663caf39e06633721c8d4cfcd7e
```

A **revision** is a particular saved state of a repository. A **commit hash** names that state. A **SHA256 digest** is a fingerprint of file bytes; it helps detect source changes, but does not replace a package version or prove the file is trustworthy. The installed Transformers distribution has no repository commit available here, so we record its package version and source digest. The cached GPT-2 weight revision is separately recorded because library code and model weights have different version histories.

`git clone` downloads source into a working tree; it installs no packages and builds no binaries. These are disposable reading copies.

```bash
# Use fresh reading directories; stop if one exists so local work is preserved.
if [ -e work/chapters/ch45/nanoGPT ] || [ -e work/chapters/ch45/llama.cpp ]; then
  echo "Reading directory exists; inspect it or choose fresh paths before continuing."
else
  git clone https://github.com/karpathy/nanoGPT.git work/chapters/ch45/nanoGPT &&
  git -C work/chapters/ch45/nanoGPT checkout --detach 3adf61e154c3fe3fca428ad6bc3818b27a3b8291
  git clone https://github.com/ggml-org/llama.cpp.git work/chapters/ch45/llama.cpp &&
  git -C work/chapters/ch45/llama.cpp checkout --detach abeada335e2e78bd3fe63febafab7e900ce75810
fi
```

**[run here]**

```text
Cloning into 'runs/45/nanoGPT'...
Cloning into 'runs/45/llama.cpp'...
```

The author cloned into `runs/45/`; your copies go to `work/chapters/ch45/`. The `evidence.py` commands below look in `work/chapters/ch45/` first and fall back to `runs/45/`.

Here is the one-screen map to keep beside your editor. An **entry point** is the first application function or script entered for a task. A **backend** is the implementation that executes tensor operations on a particular device.

| Codebase | Request path and files to open |
|---|---|
| nanoGPT | `train.py` → `configurator.py` → `data/<dataset>/{train.bin,val.bin,meta.pkl}` → `model.py:GPT.forward` → cross-entropy → backward → AdamW → checkpoint. `sample.py` → checkpoint → character/BPE encoding → `GPT.generate` → text. |
| Installed Transformers | `models/llama/configuration_llama.py` → `modeling_llama.py:LlamaForCausalLM` → `LlamaModel` → decoder layers → attention dispatch. Loading is inherited from `modeling_utils.py`; generation from `generation/utils.py`; cache from `cache_utils.py`; mask from `masking_utils.py`; frequencies from `modeling_rope_utils.py`. |
| llama.cpp | An application such as `examples/simple/simple.cpp` → public API in `include/llama.h` → model loader → `src/llama-model.cpp` → architecture in `src/models/llama.cpp` → graph helpers in `src/llama-graph.cpp` → backend scheduler → `ggml/src/ggml-cpu/` or `ggml/src/ggml-cuda/`. Context/cache and `src/llama-sampler.cpp` surround that path. |

Start with a concrete question: “Which function projects keys?” is tractable; “How does this repository work?” is not. Use `rg` to find a symbol, open its definition, then inspect its caller. For Python, search a class name and its `forward`; for C++, search the public API name and then the helper it calls. Search filenames with `rg --files` before guessing old paths. Section 45.4 demonstrates why that matters.

Read tests as executable contracts: inspect assertions and controlled inputs (fixtures). Check causality, cache equivalence, output axes, and floating-point tolerances. Our tests use tiny random models and cached pretrained GPT-2.

**What actually happens when you run the experiment:** Bash sets `OMP_NUM_THREADS` in the child's environment, then starts the venv interpreter. Python imports `torch` and `transformers` from its module search path. The script derives Llama's path from the imported distribution rather than from a guessed checkout. Reading that file asks the operating system for its bytes. The script runs Git as child processes to obtain revisions, prints the results, and exits. No attention operation is required to discover source. This is the first useful separation: locating code, constructing a model, and executing a model are distinct actions.

## 45.2 nanoGPT: follow the tensors, then follow the trainer

> **Mental model — what / why / how**
>
> ```text
> train.bin -> random windows X,Y
> X -> token + learned-position embeddings
>   -> [LayerNorm -> causal attention -> add -> LayerNorm -> MLP -> add]
>   -> final LayerNorm -> tied head -> logits -> loss -> backward -> optimizer
> prompt -> same forward -> final-position logits -> sample -> append -> repeat
> ```
>
> **What:** The model computes logits; the trainer decides which examples, loss, and updates surround it.
>
> **Why:** This replaces the misconception that nanoGPT's `flash` flag proves a FlashAttention GPU kernel ran, or that its generation loop has a KV cache.
>
> **How:** Compare training and inference output shapes and inspect the actual device. The same CPU model enters its SDPA branch while returning different numbers of logit positions.

The following command builds a small model, runs both forward paths under `no_grad`, and checks whether its token embedding and output head share a parameter. It changes no weights.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/reading/evidence.py nano
```

**[run here]**

```text
number of parameters: 0.10M
SDPA API branch True device cpu
inference logits (1, 1, 65) training logits (1, 4, 65)
embedding/head same object True
tokens per update 256
tiktoken installed False
```

### Attention, statement by statement

Open `work/chapters/ch45/nanoGPT/model.py`. `CausalSelfAttention.__init__` first asserts that the embedding width divides into equal heads. Its `c_attn` linear layer emits concatenated query, key, and value projections. **Packed projection** means those separate mathematical maps occupy slices of one parameter tensor and are evaluated by one larger linear operation. It is not a different attention equation.

In `forward`, `B, T, C = x.size()` names the input axes; `C` is our $D$. `self.c_attn(x).split(self.n_embd, dim=2)` makes the separate projections. Each is reshaped to expose heads and transposed so head precedes time. Splitting changes the view of the data; it does not randomly assign features. The head slices are fixed by the learned matrix layout. The transpose changes strides, the steps through memory needed to move along each axis.

The SDPA call implements scaled dot-product attention. **Dispatch** means selecting an implementation for an operation based on inputs, device, and backend settings. nanoGPT's `self.flash` checks whether PyTorch exposes `scaled_dot_product_attention`; it does not inspect the selected CUDA kernel. Our output proves that distinction: the branch is true on CPU. On a supported GPU, dispatch may choose an efficient kernel, but that execution is **[expected] (unverified)** here; see [PyTorch SDPA documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

The SDPA call sets `is_causal=True` and explicitly disables attention dropout during evaluation. Its fallback implements score scaling, masking, softmax, dropout, and value mixing, as in Chapters 7–8 and 19.

The final transpose restores time before head; `contiguous()` gives a suitable memory layout and `view` joins heads. `c_proj` mixes them back into the residual stream, the tensor carried between sublayers.

### MLP, Block, GPT, and differences that change the function

`MLP` expands through `c_fc`, applies GELU, contracts through `c_proj`, then applies dropout. **GELU** is the Gaussian error linear unit, an activation that gates a value smoothly based on its magnitude. nanoGPT uses PyTorch's default `nn.GELU`; HF GPT-2 uses its `gelu_new` tanh approximation. That distinction matters when promising matching pretrained logits. Similar names are not a proof of identical functions.

`Block.forward` normalises before each sublayer and adds its update back: this is **pre-norm**, already implemented in Chapter 19 Step 5. The label `ln_2` does not refer to a later time position; it is the block's other normalisation module. Read the residual additions literally. Their order determines the next sublayer's input.

`GPT` creates token and position embeddings, a list of blocks, final normalisation, and an output head. Learned position embeddings are parameter rows looked up by absolute position; RoPE rotates queries and keys instead. In `forward`, `arange` creates positions for the current window. The embedding sum becomes the residual stream. With targets, the head computes logits at every position and cross-entropy flattens batch/time into examples. Without targets, nanoGPT projects only the final hidden position. That is why our inference output has a shorter time axis. Earlier hidden states were still computed; only the output projection is saved.

| nanoGPT: equivalent and difference | Chapter 19 `my_gpt.py`: equivalent and difference |
|---|---|
| `LayerNorm`, `ln_1`, `ln_2`, `ln_f`: centre, rescale, learned gain and optional bias. | `RMSNorm`, `attn_norm`, `ffn_norm`, `norm`: rescale by root mean square without centring; no normalisation bias. |
| `wte` + learned `wpe`: position information enters the residual stream directly. | `embed` + `rope_cache` / `apply_rope`: position changes attention queries and keys; no learned position table. |
| `c_attn`: packed Q/K/V with the same head count: multi-head attention, MHA. | `wq`, `wk`, `wv`: separate maps; fewer KV heads can share among query heads: grouped-query attention, GQA. |
| SDPA or explicit attention; no cache argument in this model's forward. | Explicit attention, diagnostic weights, a mutable per-layer KV dictionary, and a cache-offset causal mask. |
| `MLP.c_fc` → GELU → `c_proj`; linear biases optional. | `SwiGLU.w1` gate and `w3` content → product → `w2`; no biases. |
| `Block`: pre-norm residual additions. | `Block`: the same outside composition, with different inside functions. |
| `wte.weight` and `lm_head.weight` share one parameter. | `embed.weight` and `head.weight` share one parameter. Both count tied weights once in parameter iteration. |
| Matrix initialisation is normal; residual `c_proj` weights receive depth scaling. | Matrix initialisation is normal; `wo` and `w2` receive analogous depth scaling. Read actual names before adding a new projection. |
| `GPT.generate`: reruns the cropped prefix; multinomial sampling and top-k. | Module-level `generate`: optional cache and top-p as well as top-k; resets a window when context fills. |
| `configure_optimizers`: decay all matrices, including embeddings. | `train_gpt.make_optimizer`: deliberately excludes `embed.weight` from decay. Same optimizer family, different parameter grouping. |

### Optimizer and MFU: where architecture meets measurement

`configure_optimizers` filters frozen parameters, groups matrices/vectors for AdamW, and chooses fused updates only on supported CUDA. Fused means related operations execute together. See Chapters 18 and 31.

`estimate_mfu` estimates **model FLOPs utilisation**, MFU: useful model arithmetic per second divided by a chosen peak arithmetic rate. A **FLOP** is a floating-point arithmetic operation; it is not a byte transferred or an instruction count. nanoGPT estimates training FLOPs per token as

$$f = 6N + 12LHQ T.$$

Here $N$ is the counted parameters, $L$ the number of blocks, $H$ query heads, $Q$ head width, and $T$ sequence length. The coefficients and approximation come from nanoGPT's implementation, referring to [PaLM Appendix B](https://arxiv.org/abs/2204.02311). Since $HQ=D$, our exercise writes the attention term using model width. These coefficients are an approximate training accounting convention, not a measurement of every dispatched operation.

For $S$ sequences processed per optimizer iteration, measured iteration time $\Delta t$, and supplied peak rate $P$, its estimate is

$$\mathrm{MFU}=\frac{f T S}{\Delta t P}.$$

Section 45.6 runs a complete numeric substitution and defines the denominator explicitly. nanoGPT hard-codes an A100 denominator in this method. Therefore its printed CPU percentage is an A100-relative arithmetic ratio, not this workstation's utilisation, and not the Spark's utilisation. Do not carry that denominator to another device. Count actual tokens and measure time consistently; evaluation and checkpoint work can distort an iteration time.

### The trainer: process state, batches, and an update

Read `train.py` in execution order, not alphabetical class order. It defines defaults, executes `configurator.py`, then snapshots the resulting primitive settings into `config`. The configurator executes a supplied Python config before applying flag overrides. **Execute** is literal: a config file here is code, not a passive JSON document. Use the trusted cloned config, and read it before running it.

DDP is **distributed data parallelism**: cooperating processes hold model replicas, calculate gradients on their local data, and exchange gradients so the replicas stay aligned. Chapter 22.9 explains the all-reduce. nanoGPT detects DDP from the environment's `RANK`, initialises the process group, chooses `cuda:LOCAL_RANK`, and lets the master rank handle logs and checkpoints. In this source, the DDP branch assumes CUDA. Changing `backend` to `gloo` alone does not make it a CPU DDP trainer. Our CPU run takes the ordinary single-process branch.

The **world size** is the total participating process count. A **microbatch** is one forward/backward batch before an optimizer update. nanoGPT divides configured accumulation by world size; each rank accumulates fewer microbatches so the requested global token count stays stable. Its count is $A W B T$: local accumulation $A$, world size $W$, microbatch examples $B$, context $T$. Our printed substitution uses the actual flags and yields the logged tokens per iteration. At the last microstep, DDP synchronises accumulated gradients; earlier microsteps disable that synchronization. The code uses an internal DDP flag; when writing new trainers prefer the documented `no_sync` context.

The loader reopens `np.memmap` in read-only mode for each batch. A **memory map** lets file bytes appear as an array without eagerly copying the entire file into Python RAM. The operating system supplies pages when accessed. nanoGPT samples window starts, slices inputs and next-position targets, converts the stored unsigned token IDs to signed integer indices, and stacks tensors. On CPU it stops there; the CUDA branch pins host arrays and requests nonblocking transfers. Connect this to [Chapter 39](39_data_engineering.md): storage layout, token dtype, split boundaries, and tokenizer metadata are part of the model's reproducible input contract.

`torch.compile` wraps the model before DDP in this trainer. It can capture tensor computation and generate optimised code; it does not train a separate architecture. Our flag disables it to keep CPU startup predictable. Chapter 22.8 and Chapter 31.12 cover compilation. The checkpoint-prefix cleanup handles `_orig_mod.` names produced by the wrapped module; that prefix is serialization machinery, not another layer.

In the loop, the learning-rate schedule updates optimizer groups first. Evaluation temporarily switches to `eval`, runs without gradients, then restores `train`. Each training loss is divided by accumulation before backward so an accumulation of mean losses approximates the larger batch's mean gradient. The trainer prefetches the next batch before backward, clips after unscaling when required, steps AdamW, updates the scaler, and clears gradients. **Gradient scaling** is the fp16 mechanism that multiplies loss before backward and compensates before the update to reduce underflow. We explicitly use float32; the scaler is disabled.

### A bounded Shakespeare run

This preparation command downloads the character corpus, builds its vocabulary, and writes binary token arrays and metadata inside the reading clone. It uses the upstream script unchanged.

```bash
OMP_NUM_THREADS=4 .venv/bin/python work/chapters/ch45/nanoGPT/data/shakespeare_char/prepare.py
```

**[run here]**

```text
length of dataset in characters: 1,115,394
all the unique characters: 
 !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
vocab size: 65
train has 1,003,854 tokens
val has 111,540 tokens
```

The next command loads `train_shakespeare_char.py` and overrides costly defaults. We ran it from `work/chapters/ch45/nanoGPT`, because this trainer resolves config and data paths against the current directory. The interpreter path remains absolute. The outer environment limits CPU thread use; `timeout` stops only this job after the requested two-minute bound. Output redirection saves the complete log for review.

```bash
OMP_NUM_THREADS=4 timeout 120 /home/learner/Research/file.transformer/.venv/bin/python -u train.py config/train_shakespeare_char.py --device=cpu --dtype=float32 --compile=False --batch_size=4 --block_size=64 --n_layer=2 --n_head=4 --n_embd=64 --eval_iters=2 --eval_interval=500 --log_interval=500 --max_iters=100000 --out_dir=../nanogpt-out --always_save_checkpoint=True > ../train.log 2>&1
```

**[run here]** Selected complete log lines, in their original order; omitted lines are in `runs/45/train.log`. The shell command exited with timeout status `124`, rather than trainer success.

```text
tokens per iteration will be: 256
found vocab_size = 65 (inside data/shakespeare_char/meta.pkl)
Initializing a new model from scratch
number of parameters: 0.10M
num decayed parameter tensors: 10, with 106,560 parameters
num non-decayed parameter tensors: 5, with 320 parameters
using fused AdamW: False
step 0: train loss 4.1869, val loss 4.1851
iter 0: loss 4.1781, time 9.22ms, mfu -100.00%
step 40000: train loss 2.0302, val loss 2.0888
iter 40000: loss 2.2279, time 6.46ms, mfu 0.01%
```

**What actually happens when the training command runs:** the shell starts `timeout`, which starts Python and tracks its lifetime. Python reads the trusted config and overrides, maps token files, allocates CPU parameters, and constructs AdamW. For each window, Python calls Torch modules; Torch's dispatcher invokes CPU tensor operations. Autograd records dependencies, then backward uses them to accumulate parameter gradients. AdamW updates the same parameter storage. Serialization writes a checkpoint containing model state, optimizer state, architecture arguments, iteration, validation value, and config. When the timer expires, `timeout` signals its child. We inspect the last completed checkpoint; we do not assume an interrupted write would be valid. No CUDA stream or GPU kernel appears in this actual path.

Read the two loss lines as an answer to a question you should ask of any unfamiliar trainer: does it optimize the objective you think it does? A model that knows nothing should start near the loss of a uniform guess over 65 characters, ln 65 ≈ 4.174 nats; the measured step-0 losses are 4.1869 (train) and 4.1851 (validation). That sanity check rules out a broken objective or label shift at initialization. By step 40,000 validation loss is 2.0888 and train loss 2.0302, a small gap at this size. Nothing here compares nanoGPT with the lab trainer: the configuration, data and budget differ, so matching curves would need a controlled run.

### Sampling: the checkpoint needs its tokenizer

`sample.py` loads architecture arguments, constructs the model, removes any compile prefix, restores weights, selects the tokenizer, encodes a prompt, then repeatedly calls `generate`. The character metadata must agree with training. A vocabulary size alone cannot prove that agreement: permuting the character-to-ID map would preserve shapes while changing the meaning of every embedding row.

Upstream `sample.py` imports `tiktoken` unconditionally, and that package is absent here. Its resume loading also predates the newer Torch default for restricted checkpoint loading. We did not edit upstream code or install anything. The equivalent character sampling experiment below uses the checkpoint we just created, explicitly permits its pickle content, and decodes with its matching `meta.pkl`. This is a checked replacement for this character checkpoint, not a claim that upstream `sample.py` ran unchanged.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/reading/evidence.py sample
```

**[run here]**

```text
number of parameters: 0.10M
checkpoint iteration 40000
sample repr '\nSit with my sto mand sunde aw it'
```

nanoGPT's generation reruns a cropped prefix on each step. It scales final logits by temperature, optionally masks values outside top-k, applies softmax, samples an ID, and appends it. Cropping restarts learned position indices within the window. That is a design choice; it is not identical to retaining all past keys at their original positions. Chapter 19's cached generation has a different window-reset policy. Read those branches before comparing long continuations.

## 45.3 Hugging Face Llama: the same model inside a reusable library

> **Mental model — what / why / how**
>
> ```text
> config + weights -> LlamaForCausalLM
> IDs -> LlamaModel -> embedding + positions + causal mask + DynamicCache
>                    -> decoder layers -> final RMSNorm -> lm_head -> logits
> labels -> loss helper                 generate -> repeated forward + sampling
> attention module -> interface registry -> eager / SDPA / optional Flash backend
> ```
>
> **What:** Model mathematics stays local, while reusable loading, output, cache, and generation policy live in shared library code.
>
> **Why:** This replaces the misconception that `generate` must be defined in `modeling_llama.py`, or that setting an attention name installs its kernel.
>
> **How:** Hooks print actual module outputs, then generation records the token lengths seen by the embedding with and without cache. The script also saves and reloads its own tiny safetensors checkpoint.

A hook observes module execution through a callback. The script attaches forward hooks, removes them after the labelled pass, and separately records generation lengths. Random weights and direct token IDs avoid any Llama download.

```bash
OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python code/reading/hf_llama_tour.py
```

**[run here]**

```text
model.embed_tokens (1, 4, 16)
model.rotary_emb [(1, 4, 4), (1, 4, 4)]
model.layers.0.input_layernorm (1, 4, 16)
model.layers.0.self_attn.q_proj (1, 4, 16)
model.layers.0.self_attn.k_proj (1, 4, 8)
model.layers.0.self_attn.v_proj (1, 4, 8)
attention layer 0 Q (1, 4, 4, 4) K (1, 2, 4, 4) V (1, 2, 4, 4) mask (1, 1, 4, 4)
model.layers.0.self_attn.o_proj (1, 4, 16)
model.layers.0.self_attn [(1, 4, 16), (1, 4, 4, 4)]
model.layers.0.post_attention_layernorm (1, 4, 16)
model.layers.0.mlp.gate_proj (1, 4, 32)
model.layers.0.mlp.act_fn (1, 4, 32)
model.layers.0.mlp.up_proj (1, 4, 32)
model.layers.0.mlp.down_proj (1, 4, 16)
model.layers.0.mlp (1, 4, 16)
model.layers.0 (1, 4, 16)
model.layers.1.input_layernorm (1, 4, 16)
model.layers.1.self_attn.q_proj (1, 4, 16)
model.layers.1.self_attn.k_proj (1, 4, 8)
model.layers.1.self_attn.v_proj (1, 4, 8)
attention layer 1 Q (1, 4, 4, 4) K (1, 2, 4, 4) V (1, 2, 4, 4) mask (1, 1, 4, 4)
model.layers.1.self_attn.o_proj (1, 4, 16)
model.layers.1.self_attn [(1, 4, 16), (1, 4, 4, 4)]
model.layers.1.post_attention_layernorm (1, 4, 16)
model.layers.1.mlp.gate_proj (1, 4, 32)
model.layers.1.mlp.act_fn (1, 4, 32)
model.layers.1.mlp.up_proj (1, 4, 32)
model.layers.1.mlp.down_proj (1, 4, 16)
model.layers.1.mlp (1, 4, 16)
model.layers.1 (1, 4, 16)
model.norm (1, 4, 16)
lm_head (1, 4, 32)
logits (1, 4, 32) loss 3.449246
cache (1, 2, 4, 4)
incremental max error 0.000000030
eager cache True input lengths [4, 1, 1] ids [[1, 4, 7, 9, 16, 19, 24]]
eager cache False input lengths [4, 5, 6] ids [[1, 4, 7, 9, 16, 19, 24]]
sdpa cache True input lengths [4, 1, 1] ids [[1, 4, 7, 9, 16, 19, 24]]
sdpa cache False input lengths [4, 5, 6] ids [[1, 4, 7, 9, 16, 19, 24]]
safetensors reload equal True
```

The 🧠 question — how do you prove an implementation reuses history without changing predictions? — gets its first evidence in the last lines of this trace. With the cache, the model received inputs of lengths `[4, 1, 1]`; without it, `[4, 5, 6]`, for the same token IDs, and the largest incremental difference was `0.000000030`. That rules out "the cached call quietly re-runs the prefix" and a gross cache bug in this model. It does not establish equivalence across prefix lengths, backends or pretrained weights; one short prefix is one data point, and the 🔬 block extends it to three prefixes and two backends with a tolerance fixed in advance.

### Configuration is the architecture contract

Open the installed `configuration_llama.py` first. Its vocabulary size, hidden width, intermediate width, block count, query-head count, KV-head count, maximum positions, norm epsilon, and activation define what tensors can exist. `head_dim` can be explicit in this version. When absent, it is inferred from hidden width and query heads. The config also carries policies such as cache use and embedding tying. Defaults are not a promise about every checkpoint called “Llama.” A checkpoint's config is authoritative for reconstructing its tensor layout.

Our tiny configuration gives the measured shapes above. In the script, `vocab_size` determines embedding rows and logit columns; `hidden_size` determines residual width; `intermediate_size` determines MLP expansion; the head settings determine projection widths. `bos_token_id` is the beginning-of-sequence ID, `eos_token_id` is the end-of-sequence ID, and `pad_token_id` marks padding. We disable EOS stopping here to obtain a fixed-length comparison from random weights. The chosen IDs have no text meaning in this experiment.

`LlamaRMSNorm` casts to float32, computes the mean squared last-axis values, multiplies by their reciprocal square root with epsilon, casts back, and applies a learned gain. **Epsilon** is a small positive stabiliser that avoids division by zero. **Reciprocal square root** means the inverse of a square root. It is the same normalisation model as Chapter 19 Step 1. Decorators above a class can enable optional library integrations; they are not additional mathematical layers.

Here is a measured worked example shared with the other formulas in this chapter. The command calculates normalisation, head and cache arithmetic, the nanoGPT schedule endpoints, and an alignment example. It uses tiny tensors and writes no files.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/reading/evidence.py numbers
```

**[run here]**

```text
RMS example 3.535534 [0.8485280871391296, 1.1313707828521729]
LayerNorm example [-0.9999979734420776, 0.9999979734420776]
head dimension 4 KV repeats 2 KV scalars per layer 64
warmup LR 9.900990099009901e-06 cosine endpoint 0.0001
alignment example 1312
```

For input $x=(3,4)$, root mean square is $r=\sqrt{(3^2+4^2)/2+\epsilon}$ with $\epsilon=10^{-6}$. The output with unit gain is $x/r$, giving the printed values. Every symbol refers to this example: $x$ is the feature vector, $r$ its stabilised RMS, and $\epsilon$ the stabiliser. LayerNorm instead subtracts the feature mean before rescaling, giving the second printed vector. Thus these norms cannot be substituted while expecting unchanged logits from the same weights.

For query heads, $d_h=D/H$: our measured width and head count yield the printed head dimension. GQA shares each KV head among $H/H_{kv}$ query heads, the printed repeat factor. For a per-layer cache, the scalar count is $2BH_{kv}Td_h$; the leading factor counts both keys and values. Substituting the shape in the tour gives the printed cache scalar count. The cache keeps unrepeated KV heads. Repeat-expanded attention tensors are temporary computational views, not additional independent stored histories.

The schedule lines evaluate nanoGPT's warmup rule $\eta_i=\eta_{max}(i+1)/(w+1)$ at the first iteration. Here $\eta_i$ is current learning rate, $\eta_{max}$ the configured maximum, $i$ the iteration index, and $w$ the warmup length. Its decay is $\eta_{min}+(\eta_{max}-\eta_{min})(1+\cos(\pi u))/2$, where $u$ is progress through decay and $\eta_{min}$ is the endpoint. Evaluating at the endpoint gives the printed minimum. Chapter 19's denominator differs slightly in warmup; copy the actual schedule when reproducing a run.

### RoPE: locate the frequency calculation and coordinate convention

`LlamaRotaryEmbedding` reads `config.rope_parameters`. This installed version uses that field, rather than the older field name many blog snippets show. It selects the default frequency computation or an entry in `ROPE_INIT_FUNCTIONS`, stores frequencies as nonpersistent buffers, and creates cosines and sines from actual position IDs. A **buffer** is module state that moves with the module but is not optimized as a parameter. **Nonpersistent** means it is omitted from the serialized state dictionary because it can be reconstructed.

HF's `rotate_half` pairs features from opposite halves; Chapter 19's `apply_rope` pairs adjacent even/odd features. Both express planar rotations, but their coordinate layouts differ. Matching Llama weights to the lab therefore requires matching the projection-coordinate convention as well as names and shapes. Never assume a cache equivalence test between two independent implementations can pass after weight copying alone.

For longer contexts, inspect `modeling_rope_utils.py`. In the installed source, the registry contains `linear`, `dynamic`, `yarn`, `longrope`, `llama3`, and `proportional` (the last is not described below). These choose or modify frequencies and sometimes an attention-scaling factor; they are not separate decoder architectures. Linear scaling stretches position usage, dynamic NTK changes frequency scaling as context grows, YaRN combines scaling rules, LongRoPE supplies frequency-dependent factors, and Llama-specific scaling uses wavelength-dependent treatment. Chapter 25.7 gives the underlying intuition. The exact config requirements differ; do not pick a name without its accompanying parameters. These variants were inspected, but longer-context quality and runtime were **[expected] (unverified)**, not tested here; see [HF RoPE utilities](https://huggingface.co/docs/transformers/main/en/internal/rope_utils).

### Attention: a wrapper around a chosen operation

`LlamaAttention` stores layer index, head width, KV group count, scale, and projection modules. `q_proj`, `k_proj`, and `v_proj` are the Chapter 19 `wq`, `wk`, and `wv`; `o_proj` is `wo`. The hooks show projection outputs before reshaping; the temporary attention wrapper also prints rotated Q/K/V and the causal mask at dispatch. It restores the original function immediately afterward. The key/value widths are smaller than query width because fewer KV heads are projected. Internally the view and transpose expose batch, head, time, and head width. RoPE then modifies Q and K, and a provided cache appends or updates stored K/V for this layer.

After that state update, `ALL_ATTENTION_FUNCTIONS.get_interface` selects the attention function using `config._attn_implementation`, with eager attention as its supplied fallback. **Eager** here means the explicit Torch operation sequence visible in this file. **SDPA** calls PyTorch's attention interface and lets Torch dispatch further. A Flash attention interface calls an optional efficient implementation when its requirements are satisfied. The selector is a function lookup, not a magical change to model weights.

The eager function repeats KV heads as required, computes scaled scores, adds the supplied additive mask, softmaxes in float32, applies training-dependent dropout, mixes values, and transposes the output. Attention outputs are then reshaped and projected back to residual width. Backend interfaces have an output-layout contract; that contract is why the surrounding model need not know each kernel's internal tiling strategy. Chapter 25.2–25.4 explains the tiled computation, and Chapter 31.4 explains the dispatch-to-kernel boundary.

### MLP and decoder composition

`LlamaMLP` maps `gate_proj` to lab `w1`, `up_proj` to `w3`, and `down_proj` to `w2`. The gate activation is selected through the config's activation name; our config uses SiLU, the sigmoid linear unit. The gate and content branches multiply elementwise before projecting down. That is the SwiGLU composition from Chapter 19 Step 4. A large gate intermediate is not another attention head; it is a feature expansion for each token independently.

`LlamaDecoderLayer` stores `input_layernorm`, self-attention, `post_attention_layernorm`, and MLP. Despite that latter name, the normalisation still precedes the MLP. Follow the code: save residual; normalise; attend; add residual; save residual again; normalise; run MLP; add. “Post attention” describes its placement relative to attention, not a post-norm architecture. This is a good example of why reading names without data flow creates the wrong mental model.

`LlamaModel` owns token embedding, decoder layers, final RMSNorm, and shared rotary computation. It accepts either token IDs or input embeddings, creates a `DynamicCache` when requested, obtains past length, computes missing position IDs, and calls `create_causal_mask`. **DynamicCache** is library-managed mutable history that can grow as tokens arrive. It replaces the lab's list of dictionaries with a shared cache interface usable by multiple architectures and generation strategies.

### CausalLM, inherited machinery, and generation

`LlamaForCausalLM` adds `lm_head`, selects logit positions if requested, and invokes shared loss with labels. Causal language modelling predicts the following token from a prefix; `labels=ids` is shifted internally. Its output object packages logits, loss, cache, and diagnostics.

`PreTrainedModel` provides construction conventions, initialization, configuration association, save/load methods, and hooks for device placement and supported attention backends. `post_init` completes initialization and library bookkeeping. `from_pretrained` reads configuration and weight files, reconstructs the modules, validates or adapts state keys, and fills their parameters. The model's class forward remains the request path after loading. **Safetensors** is a tensor serialization format carrying tensor descriptions and byte ranges without arbitrary Python pickle objects. It does not encode the forward algorithm; configuration and source still define that algorithm.

Our script calls `save_pretrained` to write its random tiny model and config under `work/chapters/ch45/tiny-llama`, then loads that directory with `local_files_only=True`. That option forbids a network fallback. The equality print verifies this local round trip. It is not a test of downloading a gated model or of sharded multi-device loading.

`generate` comes from `GenerationMixin`, explicitly inherited by this class. It prepares inputs, manages cache, repeatedly calls forward, applies token-selection policy, and checks stopping conditions. **Prefill** processes the initial prompt; **decode** processes subsequent generated positions. Our embedding hook proves the distinction: with cache, later calls process only the new token; without cache, they process the growing prefix. Both produce the same greedy IDs in this controlled experiment. The final generated token is appended after the last forward, so it has not necessarily been entered into the returned model cache yet.

**What actually happens when the tour command runs:** Python constructs tiny CPU tensors with a fixed seed and attaches callbacks. Forward embeds IDs, computes positions and cos/sin, creates a causal mask and cache, and passes residual tensors through the modules. Hooks print their actual outputs after each call; they do not print individual fused kernel internals. The head produces logits and the shared loss aligns labels. A cached incremental call mutates stored history, which is why the comparison uses a separate full-prefix call without cache. Generation starts fresh runs for each backend/cache choice. Finally safetensors serialization writes weight bytes and configuration, and reload reconstructs the modules for the equality check. All tensor dispatch remains on CPU.

## 45.4 llama.cpp: recognise a graph even if you do not read C++

> **Mental model — what / why / how**
>
> ```text
> GGUF bytes -> metadata + tensor directory -> model loader -> weight buffers
> token batch + positions + cache slots -> architecture graph builder
>   -> ggml operation nodes -> backend scheduler -> compute -> logits
>   -> sampler chain -> token ID -> next decode batch
> ```
>
> **What:** The architecture builder describes a tensor computation; a later scheduler executes it using available backends.
>
> **Why:** This replaces the misconception that encountering `ggml_mul_mat` in a graph builder means the multiplication has already run on CUDA.
>
> **How:** A file-location experiment finds the actual architecture/sampler paths and prints header bytes from our own GGUF. This proves source and storage boundaries; it does not execute llama.cpp.

First create the tiny fixture with the command below; Section 45.6 explains its reader. Then inspect source paths and header bytes. No C++ build is needed. The fixture creation writes only under `work/chapters/ch45/`.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/reading/gguf_reader.py
```

**[run here]**

```text
metadata {'general.name': 'Chapter 19 tensor fixture', 'general.alignment': 32}
tensors 20 data start 1312 file bytes 22112
first tensor ('embed.weight', (16, 32), 0, 0)
first F32 -0.040597513
```

The source-inspection command only reads files:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/reading/evidence.py cpp
```

**[run here]**

```text
src/llama-model.cpp exists True
src/models/llama.cpp exists True
src/llama-sampling.cpp exists False
src/llama-sampler.cpp exists True
build_arch_graph lines [94]
LLM_NORM_RMS lines [134, 186, 200, 233]
ggml_rope_ext lines [146, 152]
LLM_FFN_SILU lines [194, 210]
ggml_build_forward_expand lines [246]
GGUF magic/version/header hex 47 47 55 46 03 00 00 00 14 00 00 00 00 00 00 00 02 00 00 00 00 00 00 00
```

### GGUF: a container before it is a model

**GGUF** is the file format used to store metadata and named tensors for GGML-based applications. A **header** identifies the format and gives counts; a **tensor directory** describes tensor names, dimensions, types, and offsets; a **payload** contains the tensor bytes. **Metadata** is key/value information such as architecture, tokenizer settings, or alignment. These parts answer different questions. A valid header does not prove that a complete model's required tensors are present.

Our fixture begins with the ASCII magic `GGUF`, then a little-endian version and counts. **Magic** is an identifying byte sequence. **Little-endian** means the least significant byte of a multibyte integer comes first. The printed hex is decoded by the reader in Section 45.6 into the observed version, tensor count, and metadata count. It contains the tutorial model's parameters, not a ready-to-run llama.cpp checkpoint. We deliberately omit architecture/tokenizer conversion to keep this a format exercise.

Offsets are relative to the tensor data region, not to the file beginning. **Alignment** requires selected addresses or offsets to be multiples of an alignment unit. It makes storage compatible with the format and downstream memory access expectations. Our fixture's alignment calculation is measured in the numbers experiment. Formally, for directory end byte $e$ and positive alignment $a$, data begins at $a\lceil e/a\rceil$. The worked example uses $e=1300$ and $a=32$, yielding the printed start. That is an illustrative arithmetic example; the fixture's actual directory end and aligned start come from its reader output.

### A C++ recognition kit

Read expressions before reading template infrastructure. `ggml_tensor * cur` means a variable containing a pointer to a tensor descriptor. A **pointer** refers to an object rather than holding its full value inline. `model.layers[il]` selects a layer; `hparams` stores architecture hyperparameters; `cparams` stores context/runtime settings. `nullptr` means no pointer is supplied for an optional argument. `for (...)` repeats construction across layers. `auto` asks the compiler to infer the type; it is not a dynamically typed Python variable.

The old advice “find `build_llama` in `llama-model.cpp`” does not match this revision. Model-wide orchestration remains there, while `llama_model_llama::build_arch_graph` lives in `src/models/llama.cpp`. Likewise the sampler file is now `llama-sampler.cpp`. Source revisions matter because both paths and abstractions evolve.

The following excerpts are literal local source quotations, each kept short. Attribution: [llama.cpp at the inspected revision](https://github.com/ggml-org/llama.cpp/tree/abeada335e2e78bd3fe63febafab7e900ce75810), maintained by ggml-org and contributors. **[run here]** Source inspected; no C++ execution is implied.

```cpp
        ggml_tensor * inpSA = inpL;

        // norm
        cur = build_norm(inpL,
                model.layers[il].attn_norm, NULL,
                LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
```

`inpSA` saves the residual before attention. `build_norm` creates the RMS-normalisation operation using that layer's gain. `cb` is a graph callback/tagging hook; the string helps locate the intermediate in diagnostics. Compare the saved residual and norm to `Block.forward` from Chapter 19, rather than trying to translate every C++ declaration into Python.

```cpp
            Qcur = ggml_rope_ext(
                    ctx0, Qcur, inp_pos, rope_factors,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );

            Kcur = ggml_rope_ext(
                    ctx0, Kcur, inp_pos, rope_factors,
                    n_rot, rope_type, n_ctx_orig, freq_base, freq_scale,
                    ext_factor, attn_factor, beta_fast, beta_slow
                    );
```

`Qcur` and `Kcur` already represent projections. The RoPE helper adds nodes with positions and frequency settings; its return descriptor replaces the current pointer. `Vcur` is not rotated. The many scalar arguments expose runtime context-extension policy that the lab hid inside a precomputed cos/sin table. That is added configuration around familiar mathematics.

```cpp
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        // feed-forward network (non-MoE)
        if (model.layers[il].ffn_gate_inp == nullptr) {

            cur = build_norm(ffn_inp,
                    model.layers[il].ffn_norm, NULL,
                    LLM_NORM_RMS, il);
```

The attention output joins its saved residual. The next norm prepares the feed-forward input. Later `build_ffn` uses `LLM_FFN_SILU` and parallel gate/content branches, which you can map to SwiGLU. A later `ggml_add` merges that result into the feed-forward residual. Final normalisation and output projection appear after the layer loop, followed by graph expansion from the result. The code also supports optional variants; read the selected architecture/config branch before treating every branch as part of ordinary Llama.

### Graph construction, storage, and execution are separate

**GGML** is the tensor/operation library used underneath this application. A **compute graph** is a dependency description: nodes represent operations and edges identify the tensors they need. `ggml_mul_mat`, `ggml_add`, and `ggml_rope_ext` describe familiar arithmetic at construction time. A tensor descriptor can record dimensions, element type, inputs, and the operation that produces its values. A **view** may reinterpret existing storage rather than allocate and copy all its values.

In `src/llama-context.cpp`, execution crosses the scheduler boundary:

```cpp
    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }
```

A scheduler orders dependencies across backends. CUDA support/registration lives in `ggml/src/ggml-cuda/ggml-cuda.cu`, while CPU has its own backend. Build support, discovery, compatible buffers, and node support all matter. CUDA execution is **[expected] (unverified)** here; see [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/abeada335e2e78bd3fe63febafab7e900ce75810/docs/build.md).

### Cache and sampler belong to the context path

`src/llama-kv-cache.cpp` manages cache buffers and positions associated with sequences. **Sequence ID** identifies a continuation among requests; it is separate from vocabulary token ID. A **slot** is a place in cache storage used for some sequence position. The graph needs both current positions for RoPE and storage locations for newly produced keys/values. Cache capacity, active positions, and batch token count are different quantities.

The sampler reads logits or backend-produced candidate information and returns an ID. **Sampler chain** means ordered transformations/selection rules, such as temperature and top-k, applied around token choice. Order matters because one transformation changes the candidates available to the next. The source contains constructors for temperature and top-k plus other policies; start with those and their `apply` functions, then inspect how the application constructs its chain.

```cpp
    // If a backend sampler has already sampled a token, return it.
    if (sampled_token != LLAMA_TOKEN_NULL) {
        LLAMA_LOG_DEBUG("%s: Backend sampler selected token for idx %d. Skipping CPU samplers\n", __func__, idx);
        llama_sampler_accept(smpl, sampled_token);
        return sampled_token;
    }
```

**What actually happens in our central command:** Python checks filesystem paths, scans source lines for symbols, reads fixture bytes, and prints them. It does not link native libraries, construct a C++ context, or dispatch a graph. In an actual llama.cpp decode call, the application supplies tokens/positions, context assigns cache inputs, architecture code describes the forward graph, the scheduler allocates and dispatches operations, computed outputs become available, and sampling selects the next ID. That latter path is a source-derived walkthrough, **[from docs/source]**, not a measured runtime result in this chapter. Keeping this distinction is how a source reader avoids turning a code tour into an invented performance claim.

## 45.5 Three more implementations worth a look

> **Mental model — what / why / how**
>
> ```text
> request history -> logical token positions -> physical KV blocks -> attention
> attention call -> Python extension boundary -> forward/backward kernels
> linear layer -> output-feature shards -> local matmuls -> optional gather
> ```
>
> **What:** Storage layout, kernel implementation, and parameter partitioning are separate axes of implementation design.
>
> **Why:** This replaces the misconception that every large repository introduces a new attention equation.
>
> **How:** A small CPU experiment performs page-table lookup and concatenates output-feature matmuls. It proves the indexing and partitioning ideas, without pretending to execute the three external packages.

Run this to inspect those ideas using ordinary Python indexing and Torch CPU matmul. The numbers are illustrative inputs chosen in the script; the outputs were computed here.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/reading/evidence.py extras
```

**[run here]**

```text
illustrative paging: token 9 logical block 2 offset 1 physical block 5
full linear [[11.0, 14.0, 17.0, 20.0]] concatenated shards [[11.0, 14.0, 17.0, 20.0]]
```

**vLLM:** Open `vllm/v1/attention/ops/paged_attn.py` in the current source; the older path lacking `v1` no longer resolves. **PagedAttention** manages KV history in fixed-size physical blocks, using tables/mappings to locate a request's logical positions. “Paged” here describes application storage organization, not automatic swapping of weights by the operating system. The small wrapper shows cache layout splitting and a call using `slot_mapping`; follow that into the custom operation and request/block management. Our lookup uses block size $b$, token position $t$, logical block $\lfloor t/b\rfloor$, and offset $t\bmod b$. The printed substitution maps through the chosen table to a physical block. This isolates storage addressing from attention semantics. Connect to Chapter 33.5. **[from docs/source]** [vLLM cache wrapper](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/paged_attn.py); serving behavior was not executed here.

**FlashAttention:** Open `flash_attn/flash_attn_interface.py`. An **extension boundary** is the call from Python into compiled implementation code. Follow public attention functions into autograd wrappers and extension calls; inspect how forward outputs and saved state support backward. The tensor contract is your anchor: query/key/value axes, dtype/device requirements, lengths, causal mode, and dropout. A Python wrapper can be large because it supports many calling layouts without changing the central mathematics. Chapter 25 explains tiling and recomputation; Chapter 31 explains what a GPU kernel executes. We inspected the interface and did not install or run its kernels. **[from docs/source]** [FlashAttention interface](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py).

**Megatron-LM:** Open `megatron/core/tensor_parallel/layers.py`, find `ColumnParallelLinear`, and follow its forward, communication, and checkpoint metadata. **Tensor parallelism** partitions a model operation/parameter tensor among cooperating ranks. “Column” refers to dividing the mathematical output-feature axis; Torch's stored weight orientation must still be checked. Our printed toy splits $W$'s output columns, computes $xW_j$ on each piece, and concatenates them to obtain $xW$. Here $x$ is the input row, $W$ the whole weight matrix, and $W_j$ an output-column shard. The local computation alone is not a distributed program: real code manages process groups, synchronization, gradients, and optional gathering. Connect to Chapter 22.10 and Chapter 33.9. **[from docs/source]** [Megatron tensor-parallel layers](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/layers.py).

**What actually happens in the experiment:** Python divides a token index into block number and offset, then uses a list as a page table. Torch slices a small matrix into column shards, performs independent CPU multiplications, and concatenates their results. No process group or networking is created. These are the minimal operations hidden under the larger runtimes; the untested parts are allocation policy, compiled kernels, distributed transport, and workload performance.

## 45.6 Exercises: prove a mapping, not just a resemblance

> **Mental model — what / why / how**
>
> ```text
> model config + state keys + layouts + operations
>    -> explicit compatibility adapter -> independent logits comparison
> model parameters -> GGUF writer -> bytes -> reader -> recovered directory
> model dimensions + timed workload + declared peak -> arithmetic MFU estimate
> ```
>
> **What:** A correct port preserves the operation and storage contracts, not merely the labels attached to tensors.
>
> **Why:** This replaces the misconception that shape-compatible weight copies establish model equivalence.
>
> **How:** Run the weight-mapping and GGUF experiments below, then the CPU test suite. They compare independent forwards and recover actual tensor bytes, not only key names.

### Exercise: port MFU into the lab's naming style

`load_gpt2_into_lab.py` contains `estimate_mfu(model, sequences, seconds, peak_flops)`. The function validates positive workload/time/peak inputs, obtains `model.cfg`, uses `model.num_params()`, substitutes $D$ for $HQ$, then scales per-token arithmetic by sequence length and sequence count. The peak denominator is an argument so an A100 assumption cannot silently travel to a different machine. No existing lab file is modified. This is the executed helper:

```python
def estimate_mfu(model, sequences, seconds, peak_flops):
    """nanoGPT-style estimate; denominator must describe the measured device."""
    if seconds <= 0 or peak_flops <= 0 or sequences <= 0:
        raise ValueError('Positive time, peak FLOPS, and sequence count required')
    c = model.cfg
    flops_per_token = 6*model.num_params() + 12*c.n_layers*c.d_model*c.max_seq_len
    return flops_per_token*c.max_seq_len*sequences/seconds/peak_flops
```

Line by line: validate units and positivity; fetch configuration; estimate arithmetic per token; multiply by tokens processed; divide by elapsed time and peak rate. The command below exercises it.

The following command also performs the pretrained GPT-2 comparison described next. It loads only locally cached weights and prints the MFU arithmetic afterward. We disable progress bars solely to keep the pasted output readable.

```bash
OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python code/reading/load_gpt2_into_lab.py
```

**[run here]**

```text
HF GPT-2 pretrained parameters 124439808
mapped keys 197
logits (1, 5, 50257) max absolute error 0.000045776
argmax equal True
MFU arithmetic inputs: params 5200 L 2 D 16 T 8 sequences 2 seconds 1 hypothetical peak 1000000
estimated FLOPs 34272
illustrative MFU 0.548352
```

Substitute the measured tiny lab configuration into the earlier formula: $N=5200$, $L=2$, $D=16$, $T=8$, and $S=2$. The script computes $f=6N+12LDT=34272$ estimated FLOPs per token. For illustrative $\Delta t=1$ second and hypothetical $P=1000000$ FLOPs per second, it obtains $fTS/(\Delta t P)=0.548352$. Those denominator values are chosen arithmetic inputs, not workstation measurements or vendor peak claims. Thus the result demonstrates the port and units; it is not a reported hardware MFU. The test verifies sequence/time scaling and rejects invalid input.

### Exercise: load HF GPT-2 weights into the lab's class shape

The literal unchanged Chapter 19 class cannot reproduce GPT-2: it has RMSNorm instead of LayerNorm, RoPE instead of learned positions, no linear biases, and SwiGLU instead of GPT-2's MLP. Changing a checkpoint key changes where bytes are copied; it does not change these operations. That incompatibility is the central lesson of this exercise.

We therefore write `GPT2CompatibleLab`, a subclass with the lab's outside names—`embed`, `blocks`, `attn_norm`, `ffn_norm`, `norm`, and `head`—and an explicit GPT-2 forward. It restores learned positions, biased projections, LayerNorm, MHA, and `gelu_new` via tanh-approximate GELU. It inherits the parameter-count interface, while documenting that the lab's cache/generation interfaces are unsupported. This is an architecture adapter under new files, not a claim to have loaded GPT-2 into the original modern model unchanged.

Open `map_gpt2_keys`. First it maps token, position, and final norm tensors. For each layer it maps both norm gains/biases. HF's historically named `Conv1D` is a dense projection here, not a temporal convolution: its stored weight axes are input then output, unlike `nn.Linear`'s output then input. The packed attention weight is split across its output axis into Q/K/V; each slice is transposed into the lab's separate linear weight layout. Packed bias is split without transpose. Attention output and MLP weights are transposed, and their biases copied directly.

`load_state_dict(..., strict=True)` checks missing/unexpected keys and shapes. **Strict loading** is necessary but insufficient: it cannot detect an accidental transpose of a square matrix or a wrong activation. The independent forward comparison is what tests semantics. We explicitly select HF's eager attention, set both models to evaluation, run identical IDs under `no_grad`, and compare every logit position against the reference with stated tolerances. The printed maximum difference and equal argmax values are real results from pretrained cached GPT-2 weights, not a random-only demonstration.

**What actually happens in the weight command:** `from_pretrained` reads cached config and safetensors weights without a network fallback, creates the HF CPU model, and restores parameters. The adapter allocates its own modules, transforms state keys/layouts, and copies values through strict loading. The two forwards then independently compute logits through separate attention/MLP code. The final assertion checks floating-point proximity; parameter identity checks tying. A successful comparison is evidence for this supported path and inputs, not a proof for every optional GPT-2 mode.

### Exercise: a short GGUF reader and a fixture from your own weights

`gguf_reader.py` provides a compact directory reader plus a separate fixture writer and command-line experiment. The reader's core is thirty lines, with a separate checked string helper and metadata-type table, short enough to follow in an editor without bringing in a GGUF package. It reads primitive fields with `struct`, checks the magic/version, decodes metadata, scans tensor descriptors, and calculates data-region start. The full file adds fixture creation and printing; those are not part of the reader.

`struct` is Python's binary packing/unpacking module. Its format describes the integer/float widths and byte order. `read(fmt)` insists the requested bytes exist. `string()` reads a length then UTF-8 bytes. `value(kind)` decodes scalar metadata types or recursively reads an array. Metadata keys are read before their values: even evaluation order matters in a binary parser. Once you lose the stream position, every later “field” may be meaningless.

For tensors, read name, rank, dimensions, type, and relative offset. **Rank** is the number of tensor axes. The reader preserves GGML's fastest-changing-first dimension order; a Torch matrix's printed dimensions therefore appear reversed in the GGUF descriptor. It checks alignment, offset bounds, and F32 payload length. It does not dequantize or fully validate the payload lengths of every quantized type. For general files, use the production parser; this exercise promises a little-endian format tour with checked F32 fixture data.

The writer serializes the seeded lab's named parameters as aligned F32 payloads, storing tied parameters once. A runnable architecture conversion additionally needs matching tensor names, metadata, and coordinate layouts.

Run this to create and inspect the file. It writes only `work/chapters/ch45/lab-weights.gguf` and prints what it actually parsed.

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/reading/gguf_reader.py
```

**[run here]**

```text
metadata {'general.name': 'Chapter 19 tensor fixture', 'general.alignment': 32}
tensors 20 data start 1312 file bytes 22112
first tensor ('embed.weight', (16, 32), 0, 0)
first F32 -0.040597513
```

**What actually happens:** Python allocates the tiny lab's CPU parameters, serializes metadata/descriptors using explicit little-endian widths, pads the directory to alignment, and writes each payload with padding. It reopens the resulting file, advances through the fields with checked lengths, calculates the aligned data start, seeks to the first tensor's absolute byte address, and decodes a float. No tokenizer, inference context, CUDA library, or quantization kernel participates. The fixture proves storage interpretation, not successful llama.cpp inference.

### Tests and troubleshooting

Run pytest to verify the independent forward, causal behavior, cache behavior, tied parameters, MFU scaling, tensor-byte round trip, and rejection of malformed input. The pretrained test deliberately requires this workstation's already-cached GPT-2; on a machine without those files, loading fails rather than silently downloading weights. All tests execute on CPU.

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```bash
OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1 .venv/bin/python -m pytest code/reading/test_reading.py -q
```

**[run here]**

```text
.........                                                                [100%]
9 passed in 1.98s
```

| Symptom | What it usually means | Right inspection or correction |
|---|---|---|
| nanoGPT cannot find config/data | Working directory differs from its relative-path assumptions. | Run its trainer in the clone; retain the absolute venv interpreter. |
| `sample.py` reports absent `tiktoken` | An unconditional import executes before character metadata selection. | Use the checked character wrapper here, or install `tiktoken` deliberately. |
| New Torch rejects an old checkpoint | Restricted loading cannot deserialize all upstream metadata objects. | Inspect provenance; our wrapper explicitly opts in only for our own generated checkpoint. |
| DDP CPU run still touches CUDA | This nanoGPT revision's DDP branch hard-codes device setup. | Read the whole branch; use Chapter 22's CPU-capable trainer for CPU DDP. |
| State loading succeeds but logits differ | Names/shapes matched while layout or operations did not. | Check Conv1D transpose, Q/K/V split, GELU variant, norm, positions, and evaluation mode. |
| Cached logits differ from full prefix | Position offset, mask, or history lifecycle is wrong. | Inspect past length and new positions; start a fresh cache for unrelated prompts. |
| Flash backend selection fails | Optional backend dependencies or device/dtype requirements are unmet. | Use eager/SDPA for this CPU tour; a selector does not install a backend. |
| GGUF header parses but model load fails | A tensor container is missing architecture-required names/metadata. | Distinguish the fixture from a converted inference checkpoint. |
| MFU seems implausible | Denominator or timing includes different work. | State the peak source and count/timing convention before interpreting the ratio. |

### 🔬 Do: an experiment, end to end

**Research move: an equivalence test against an independent reference, with the tolerance written down before running.** A full-prefix forward that shares no cache state is the reference; the cached path must match it within 1e-6 at every tested length, and its position counts must match a formula you can derive in advance.

**Hypothesis.** cache reuse changes the work submitted (positions forwarded) while keeping the next-token logits within 1e-6, for both attention backends and every tested prefix length. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch45/log.md` as a `Prediction:` line now, before you run anything; 📓 scores it against that line.

**Design.** Reuse `code/reading/hf_llama_tour.py:tiny_model`, fixed initialization seed zero, CPU fp32 and evaluation mode. Compare eager and SDPA at prefixes 4, 8 and 16, adding three fixed tokens at each length. Token generators are seeded by prefix length, giving identical inputs across backends. Start a fresh cache per arm. An embedding hook counts positions actually forwarded; the uncached total includes the common initial prefill. At every added token, compare cached logits with a separate full-prefix call. No generation sampling, downloads, tokenizer or optimizer participates. `--smoke` keeps one prefix; the full run broadens the contract across lengths.

**Run it** **[run here]** (CPU, a few seconds; a random tiny model, no download). Your output goes to `work/chapters/ch45/mine/`. The tracked files directly under `runs/research/reference/ch45/` (`raw.txt`, `results.json`, `environment.json`) are the author's reference run; the driver refuses any directory that already holds a `results.json`, so the reference cannot be overwritten.

```bash
OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' \
  .venv/bin/python code/research/experiments/ch45_cache_contract.py --out work/chapters/ch45/mine
```

**[run on the Spark]** — CPU reference summary from this driver; full records in `runs/research/reference/ch45/`.

```text
backend prefix cached_positions full_positions max_logit_error stored_KV_heads
eager 4 7 22 0.000000000 2
eager 8 11 38 0.000000015 2
eager 16 19 70 0.000000015 2
sdpa 4 7 22 0.000000000 2
sdpa 8 11 38 0.000000030 2
sdpa 16 19 70 0.000000030 2
```

**[run here]** On an x86 laptop the position counts were identical and the largest error was again 0.000000030, though individual rows differed (eager at prefix 4 gave 0.000000030 here and 0.000000000 on the Spark). These errors are rounding noise around zero: their exact values do not replicate across machines, but the verdict against the tolerance does.

**Metric:** positions forwarded with and without the cache (embedding-hook counts), and the maximum absolute logit difference between cached and full-prefix calls. **Error bar / variance source:** across the six arms (two backends × three prefix lengths) and across machines; the reference errors range from 0 to 3.0e-8. The counts are exact integers: for prefix p and three appended tokens, cached = p + 3 and full = 4p + 6. **What would change your mind:** any error at or above 1e-6, or any count that misses the formula, overturns the equivalence claim. Inspect position offsets, causal masks, cache reuse across arms and backend selection before touching the tolerance; loosening it after seeing the result is exactly the move this test exists to prevent. **What this does not show:** a speedup (fewer forwarded positions still read the whole stored history), pretrained or long-context behavior, or a CUDA kernel.

Fill this table in your log from `work/chapters/ch45/mine/raw.txt` (one row per arm; keep the reference as separate rows, never overwrite it):

| Backend | Prefix p | Cached positions | Full positions | Formula p + 3 / 4p + 6 | Max logit error | Below 1e-6? |
|---|---:|---:|---:|---|---:|---|

Why can fewer forwarded positions coexist with no speedup claim? Account for the growing KV reads even when only one new embedding is computed.

### 🛠 Build: the artefact

Keep in `work/chapters/ch45/`: the driver output in `mine/`; a `callmap.md` source-to-runtime call map from `LlamaForCausalLM.forward` through attention to the cache update, with the file and line references you found in §45.3, your measured table, and one sentence distinguishing the two stored KV heads from their temporary expansion to query heads; and your `log.md` and `abstract.md`. Compare with the author's reference files directly under `runs/research/reference/ch45/` — compare, do not copy; your files stay under the names above in your chapter folder. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, math, pathlib, re
d = pathlib.Path('work/chapters/ch45')
r = json.loads((d / 'mine/results.json').read_text())  # absent until you run the 🔬 command
assert not r['smoke'], 'run the full driver, not --smoke'
assert len(r['rows']) == 6 and all(x['max_error'] < 1e-6 and x['stored_kv_heads'] == 2 for x in r['rows'])
assert all(x['cached_positions'] == x['prefix'] + 3 and x['uncached_positions'] == 4 * x['prefix'] + 6 for x in r['rows'])
note = (d / 'callmap.md').read_text().lower()
assert 'query' in note and 'kv' in note, 'callmap.md: stored KV heads versus query-head expansion'
log = (d / 'log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'log.md needs a scored prediction'
abstract = (d / 'abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'abstract.md should be about 150 words'
assert "We tested cache equivalence in the chapter" not in abstract, 'write your own abstract; do not copy the reference'
print('Chapter 45 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 45 done-when: PASS`. On a fresh clone it fails at its first line, because `mine/results.json` does not exist until you run the 🔬 command; it keeps failing until your log holds the prediction you wrote before running and its score, your abstract is your own (120–180 words), and `callmap.md` distinguishes stored KV heads from query-head expansion. The portfolio index (local/historical artifact omitted) collects it for Chapter 50.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* run using this skeleton: **claim** — the cache reuses history without changing the tested logits; **why** — past keys and values are stored, and only the new position is embedded; **evidence** — your hook counts against p + 3 and 4p + 6, and your largest error against 1e-6; **caveat** — random weights, short prefixes, CPU fp32. Fill the transitions with your own numbers from `work/chapters/ch45/mine/raw.txt`, then name the strongest extension of the claim that your evidence does not support.

Whiteboard task: draw prefill and three cache updates, label query versus KV head axes, and derive the offset causal mask for a newly appended token. Do it from memory before reopening the code.

Write a 150-word abstract of your own result in `work/chapters/ch45/abstract.md`: the precise claim, your numbers, and its hedge. The author's abstract, as a model of structure rather than text to copy:

> We tested cache equivalence in the chapter's randomly initialized tiny Llama using CPU fp32 execution. Eager and SDPA attention each processed prefixes of four, eight and sixteen tokens, followed by three fixed continuations. Embedding hooks counted seven, eleven and nineteen forwarded positions with caching, compared with twenty-two, thirty-eight and seventy including the corresponding uncached prefill and repeated prefixes. Maximum observed logit differences were at most 0.000000030, below the prespecified tolerance. Cached tensors retained two key/value heads. These observations support semantic agreement for the tested short inputs while showing where history reuse removes repeated model input work. They do not measure runtime speedup, and reduced forwarded positions do not eliminate attention reads over stored history. The experiment uses random weights, no tokenizer, no generation sampling and no GPU kernels. A pretrained longer-context test with cache lifecycle checks would extend the semantic claim; synchronized timing would establish a separate workload-specific performance claim.

Research discussion:

- “Why not compare generated text alone?” *Greedy choices can agree despite incorrect logits. Comparing every vocabulary score is a stricter local test.*
- “Could identical shapes conceal a cache bug?” *Yes. Wrong positions or history from another request can preserve shape while changing meaning; independent-prefix logits expose that here.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Your errors are around 3e-8. Would the same test pass in bf16 on the GPU, and what tolerance would you write down first?” *A good answer derives the tolerance from the format rather than from the observed result: bf16 keeps between two and three significant decimal digits (an 8-bit significand; Chapter 40 covers the format), so a 1e-6 threshold would fail for reasons unrelated to cache semantics. It proposes comparing cached and full-prefix logits in the same precision, with the threshold fixed before running.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch45/log.md` with the fields of [the research-log template](../code/research/research_log_template.md): date and timezone, question, prediction (the line you wrote before running), setup (command, source hashes from `work/chapters/ch45/mine/environment.json`), result (every arm, with a link to `work/chapters/ch45/mine/raw.txt`), surprise, decision and next. **Score the prediction** on a `Prediction score:` line: **hit** if your predicted counts were exact for all three prefixes and your error was the right order of magnitude (far below 1e-6), **near** if the counts were right but you expected errors at or above 1e-6, or the reverse, **miss** if you predicted that the cache forwards the whole prefix at each step. Do not rewrite the prediction after seeing the table; a miss you can explain teaches more than a hit you edited into existence.

For spaced practice, repeat the whiteboard task tomorrow and next week without notes; `code/research/anki_export.py` turns it into a card. Re-score the five skills monthly using your artefacts as evidence.

Open questions:

- [Which library boundary prepares generation state?](46_huggingface_ecosystem.md)
- [How do cache blocks affect serving without changing attention?](../paper/explainers/kwon_vllm_pagedattention_2309.06180.md)
- [How does a slot-based serving cache (§45.4, Chapter 56) change what a cache bug looks like?](56_running_local_llms.md)

**Submit for critique.** Render the fixed prompt with your own files, then paste it into Claude or Codex together with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch45/log.md ABSTRACT=work/chapters/ch45/abstract.md \
  RESULTS=work/chapters/ch45/callmap.md RAW=work/chapters/ch45/mine/raw.txt \
  > work/chapters/ch45/critique_prompt.txt
```

Record the critique verbatim in the log, then your three-line response: agree / disagree with evidence / next step ([`critique_prompt.md`](../code/research/critique_prompt.md) explains why to wait before answering).

## ✅ Check yourself

1. Why record both a Transformers version and a source hash? *The version names the distribution; the hash identifies the bytes actually inspected.*
2. Does nanoGPT's `flash=True` prove a CUDA FlashAttention kernel ran? *No. It checks SDPA API availability; our true branch ran on CPU.*
3. Why can nanoGPT inference return fewer logit positions than training? *It still computes prefix hidden states but projects only the last one when no targets are supplied.*
4. Why cannot GPT-2 weights reproduce GPT-2 in unchanged Chapter 19 code? *The norms, positions, biases, attention layout, and MLP operations differ; renaming keys does not change them.*
5. What does the Llama generation input-length trace prove? *The cached path reuses past computations and forwards only new tokens after prefill; the uncached path recomputes the growing prefix.*
6. Does a GGML graph-building operation imply its CUDA kernel already ran? *No. Graph construction describes dependencies; allocation and backend scheduling precede execution.*
7. What is a GGUF tensor offset relative to? *The aligned tensor data region, not the beginning of the file.*
8. What makes an MFU estimate interpretable on another device? *An explicit applicable peak denominator, workload count, consistent timing, and a stated FLOP approximation.*

## Sources

All URLs were opened on 2026-12-08. The table of claims, pages and supporting phrases is in `runs/review_20261208/cite-f/sources_checked_ch45_reading_code.md` (local/historical artifact omitted). For nanoGPT and llama.cpp the source files were read at the two commits the chapter pins, so the line-level claims refer to those revisions and not to the current branches. The Transformers claims were checked against the installed package on the laptop (5.27.0; the chapter's runs used 5.18.0). The chapter's own outputs were not re-checked.

**Primary sources**

1. Andrej Karpathy, *nanoGPT*, at commit [`3adf61e`](https://github.com/karpathy/nanoGPT/tree/3adf61e154c3fe3fca428ad6bc3818b27a3b8291): [`model.py`](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/model.py) (the `flash` flag tests only for the SDPA function; `is_causal=True`; `nn.GELU()`; last-position logits without targets; the scaled `c_proj` init; decay for every tensor of two or more dimensions; `estimate_mfu` with `6*N + 12*L*H*Q*T` and the A100 figure; the cropped-prefix `generate`), [`train.py`](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py) (the executed configurator, the `RANK` test, `cuda:{ddp_local_rank}`, accumulation divided by world size, `require_backward_grad_sync`, the `np.memmap` re-created per batch, the warmup and cosine rules, `_orig_mod.`) and [`sample.py`](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/sample.py) (`import tiktoken` at the top) (§45.2, §45.6). Accessed 2026-12-08.
2. Aakanksha Chowdhery and co-authors, “PaLM: Scaling Language Modeling with Pathways”, arXiv:2204.02311, 2022, <https://arxiv.org/abs/2204.02311>, §4.1 and Appendix B: model FLOPs utilization as “the ratio of the observed throughput (tokens-per-second) relative to the theoretical maximum throughput of a system operating at peak FLOPs”, and the per-token count 6N + 12LHQT (§45.2, §45.6). Accessed 2026-12-08.
3. Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón and Sumit Sanghai, “GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints”, EMNLP 2023, arXiv:2305.13245, <https://arxiv.org/abs/2305.13245>: grouped-query attention uses “an intermediate (more than one, less than number of query heads) number of key-value heads” (🧠 Think, §45.2, §45.3). Accessed 2026-12-08.
4. *Transformers* source and documentation, Hugging Face. Installed source, `models/llama/modeling_llama.py`, `modeling_rope_utils.py`, `pytorch_utils.py` and `models/gpt2/configuration_gpt2.py`: `rope_parameters`, the six entries of `ROPE_INIT_FUNCTIONS`, `ALL_ATTENTION_FUNCTIONS.get_interface`, `rotate_half`, `class LlamaForCausalLM(LlamaPreTrainedModel, GenerationMixin)`, `Conv1D` with a weight of shape (input, output), GPT-2's default `gelu_new` (§45.3, §45.6). Documentation: [RoPE utilities](https://huggingface.co/docs/transformers/main/en/internal/rope_utils) (the scaled variants), [Generation](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation) (`generate` is implemented in `GenerationMixin`) and [Caching](https://huggingface.co/docs/transformers/main/en/kv_cache) (`DynamicCache` is the default cache and grows as generation proceeds) (§45.3). Accessed 2026-12-08.
5. *Safetensors documentation*, Hugging Face, <https://huggingface.co/docs/safetensors/index>: “a new simple format for storing tensors safely (as opposed to pickle)” (§45.3). Accessed 2026-12-08.
6. *GGUF specification*, ggml-org, <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>: the magic number, the `uint32` version, the `uint64` tensor and metadata counts, little-endian by default, `general.alignment`, and tensor offsets “relative to `tensor_data`, not to the start of the file” (§45.4, §45.6, ✅ 7). Accessed 2026-12-08.
7. ggml-org and contributors, *llama.cpp*, at commit [`abeada3`](https://github.com/ggml-org/llama.cpp/tree/abeada335e2e78bd3fe63febafab7e900ce75810): `src/models/llama.cpp` (`llama_model_llama::build_arch_graph`, the quoted norm, RoPE and residual lines), `src/llama-context.cpp` (the scheduler call), `src/llama-sampler.cpp` (the quoted backend-sampler branch; there is no `src/llama-sampling.cpp` at this commit), `src/llama-kv-cache.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu` and `docs/build.md` (§45.4). Accessed 2026-12-08.
8. *PyTorch 2.15 documentation*, PyTorch Foundation: [`scaled_dot_product_attention`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) (§45.2), [`torch.load`](https://docs.pytorch.org/docs/2.15/generated/torch.load.html) and its `weights_only` restriction (§45.2; the default was confirmed by running), and [`DistributedDataParallel.no_sync`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html) (“Context manager to disable gradient synchronizations across DDP processes”; §45.2). Accessed 2026-12-08.
9. Source files named in §45.5, each confirmed to exist on its main branch today: vLLM [`vllm/v1/attention/ops/paged_attn.py`](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/paged_attn.py) (the path without `v1` returns 404), FlashAttention [`flash_attn/flash_attn_interface.py`](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/flash_attn_interface.py) and Megatron-LM [`megatron/core/tensor_parallel/layers.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/layers.py). Only their presence was checked, not their contents. Accessed 2026-12-08.
10. Woosuk Kwon and 8 co-authors, “Efficient Memory Management for Large Language Model Serving with PagedAttention”, SOSP 2023, arXiv:2309.06180, <https://arxiv.org/abs/2309.06180>: PagedAttention is “inspired by the classical virtual memory and paging techniques in operating systems” (§45.5; abstract only). Accessed 2026-12-08.

**Secondary sources to expand with**

- The program's explainers for [GQA](../paper/explainers/ainslie_gqa_2305.13245.md) and [vLLM and PagedAttention](../paper/explainers/kwon_vllm_pagedattention_2309.06180.md): a guided reading of sources 3 and 10.
- The nanoGPT [repository page](https://github.com/karpathy/nanoGPT) and its README: the author's own account of what the two files are for, and the route to the current branch once you have finished with the pinned commit.
- The [llama.cpp build documentation](https://github.com/ggml-org/llama.cpp/blob/abeada335e2e78bd3fe63febafab7e900ce75810/docs/build.md) at the pinned commit: the place to start when you want to turn §45.4's reading into a build with a CUDA backend.

**Unverified claims**

- What the vLLM, FlashAttention and Megatron-LM files contain (§45.5: `slot_mapping`, the autograd wrappers, `ColumnParallelLinear`): the files exist, but they were not read line by line today, and `main` moves.
- The data-flow descriptions of `LlamaRMSNorm`, the eager attention function and `LlamaDecoderLayer` (§45.3) were checked only by the presence of the named symbols in the installed 5.27.0 source, not statement by statement.
- “bf16 keeps between two and three significant decimal digits” (🗣 Speak): bfloat16 has an 8-bit significand (`torch.finfo(torch.bfloat16).eps` is 2⁻⁷), which is log₁₀(2⁸) ≈ 2.4 decimal digits, so the sentence, which said “about three”, was corrected to “between two and three” on 2026-12-08.
- The A100 peak of 312 TFLOPS in nanoGPT's `estimate_mfu` (§45.2): the number is in nanoGPT's source; NVIDIA's own specification was not opened.
- The statements the chapter itself labels **[expected] (unverified)** remain so.

Previous: [Chapter 44: Debugging training runs: a bug gallery with reproductions ←](44_debugging_training_runs.md)

Next: [Chapter 46: The Hugging Face ecosystem end to end: hub, datasets, tokenizers, transformers, accelerate, peft, trl →](46_huggingface_ecosystem.md)
