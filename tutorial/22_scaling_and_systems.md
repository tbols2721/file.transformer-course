# Chapter 22: Scaling and systems: memory, compute, parallelism, and training on your DGX Spark

> **Level:** 301–401. Assumes Chapters 8 (parameter counts, complexity, $6ND$), 10 (training loop, batching, KV cache), 18 (mixed precision) and 19 (the lab GPT and its training script).
> **Goal:** Predict a training run's memory and time with pencil and paper, verify the prediction by measurement, understand every parallelism strategy and systems trick used to train real LLMs, and run a correct multi-process training script. Every formula is worked for the machine you will do all your coding on, an NVIDIA DGX Spark with 128 GB of unified memory, and for the three lab-GPT sizes of Chapter 19 (1.1M, 10M, 100M).
> **Code:** `code/15_systems_memory_and_flops.py` (measurements and figures, ~1.5 min on CPU), `code/train_gpu.py` (device-agnostic, DDP/FSDP-capable trainer; `--device auto`), `code/test_systems.py`. · notebook: [notebooks/nb22_scaling_and_systems.ipynb](../notebooks/nb22_scaling_and_systems.ipynb)

---

Everything so far ran in minutes on a CPU. Real models need days on hundreds of GPUs, and the reasons are arithmetic: how many bytes a training step keeps alive, how many floating-point operations it performs, and how fast the hardware does them. This chapter does that arithmetic, checks it against PyTorch, and then turns it into a plan for your Spark.

The CPU derivations were verified locally; Spark installation and properties were later measured in Chapter 29 §29.4 and Chapter 28 §§28.3–5. CPU timing and activation-byte measurements below apply to their recorded recipes, not every CUDA backend.

Run the measurement script once and keep its output next to you. Block letters (A–J) refer to its sections.

```bash
OMP_NUM_THREADS=4 python code/15_systems_memory_and_flops.py
```

### 🧠 Think: the question behind this chapter

Why can a fixed token budget consume more memory when sequences get longer? [Chen and colleagues](../paper/explainers/chen_activation_checkpointing_1604.06174.md) investigated trading recomputation for stored activations. Counting parameters alone misses tensors retained for backward. This chapter replaces “the weights fit” with explicit accounting of what is alive and why. Predict the direction of saved-byte growth as context increases while batch times context stays fixed.

Prediction: ____ (write it in your log before continuing)

---

## 22.1 Your machine: the DGX Spark

**What it is (vendor-published specifications; measured properties in Chapter 28).** A desktop machine built around the GB10 Grace Blackwell superchip: a 20-core Arm CPU and a Blackwell GPU on one package, sharing **128 GB of LPDDR5x unified memory** at about **273 GB/s**, with NVIDIA quoting about **1 PFLOP of FP4 AI performance** (with sparsity). Use Chapter 28’s measurements below for planning; hardware specifications alone do not predict a training step.

**What unified memory changes.** On a data-centre GPU, "does it fit" is about the GPU's own memory (80 GB on an H100) and the host RAM is separate. On the Spark the model state, activations, KV caches, your Python process and the operating system all draw from the same 128 GB, and `torch.cuda.get_device_properties(0).total_memory` reports 121.7 GiB (Chapter 28 §28.3). So the memory tables in §22.2–22.4 are read against 128 GB, with perhaps 110 GB usable. The price is **bandwidth**: 273 GB/s is about a twelfth of an H100's (Chapter 28 §28.7; Chapter 34 §34.7 measured 2,767 GB/s copy on an H100 against the Spark's 246). §22.11 shows why that caps inference speed, and §22.5 why training is less affected.

> **Verified on the reader's DGX Spark (2026-10-06), after this chapter was written.** `nvidia-smi`: NVIDIA GB10, driver 595.91.07, CUDA 13.2; toolkit 13.0 in `/usr/local/cuda-13.0`; `torch.cuda.get_device_properties(0)`: 48 SMs, `total_memory` 121.7 GiB (130.7 GB), compute capability 12.1; `free -g` reports 121 GB; `torch.cuda.mem_get_info()` showed 110 GB free at idle. The install below worked as `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130` and resolved to `torch 2.14.1+cu130` (aarch64 wheel; CUDA runtime 13.0, cuDNN 9.24). Chapter 28 §28.8 measured 97.65 TFLOPS at 8192³ and 83.6 at 4096³; use **98 TFLOPS** as the canonical large-GEMM reference. The full test suite (`pytest code/ -q`) passed on the Spark: 169 passed, 1 skipped, in 33 s (an early snapshot, before Part III added tests; Chapter 29 §29.6 records a later run). Chapters 27–33 are the full guide to the machine.
> **Tests:** how to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

Chapter 28.7–28.8 measures achievable bf16 at 98 TFLOPS for 8192³ (a 125 TFLOPS peak is consistent with the 2554 MHz clock), fp8 at 192 TFLOPS, and bandwidth at 262 GB/s read (sum test) / 246 GB/s copy (read+write counted).

**Installing PyTorch: aarch64 first.** The Spark's CPU is Arm (aarch64) Linux, not x86, and its GPU is Blackwell (compute capability 12.x). The tutorial's own setup (Chapter 4.2, `README.md`, `requirements.txt`) installs the **CPU** build from `https://download.pytorch.org/whl/cpu`; that is for the x86 CPU machine the tutorial was verified on. On the Spark install the CUDA build. Chapter 29 §29.4 verified a `linux_aarch64` CUDA 13.0 wheel (torch 2.14.1+cu130):

The aarch64-wheel installation is verified in Chapter 29.4.

```bash
# route 1 (preferred): the CUDA-13 wheel index, which has aarch64 wheels from torch 2.9
python3 -m venv ~/venv && source ~/venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install numpy matplotlib pytest transformers sentencepiece sacremoses
# route 2 (fallback, NVIDIA's supported path on DGX systems): the NGC PyTorch container
docker run --gpus all -it --rm -v $PWD:/work -w /work nvcr.io/nvidia/pytorch:<yy.mm>-py3
```

If `pip` reports no matching wheel, the index does not (yet) have one for your Python version; use the container, whose tag `<yy.mm>` is the newest listed on ngc.nvidia.com.

**Verify, in this order.**

```bash
nvidia-smi                                                  # the driver sees the GPU; shows memory in use
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_properties(0))"
python code/train_gpu.py --bench-matmul                     # fp32 and bf16 matmul TFLOPS on the device picked by --device auto
```

The second line was verified to print `True`, GB10 and 121.7 GiB in Chapter 29 §29.4. The third measures 4096³ GEMM. Record its shape alongside utilization; the canonical large-GEMM reference is 98 TFLOPS at 8192³ (Chapter 28 §28.8). The inferred dense hardware peak of about 125 TFLOPS is a different quantity.

### Porting the tutorial's CPU scripts to the GPU

Every script in this tutorial runs unchanged on the Spark, on the CPU. To use the GPU, the pattern is three lines, and it is already in several scripts:

```python
device = "cuda" if torch.cuda.is_available() else "cpu"     # 1. pick the device
model = Model(cfg).to(device)                               # 2. move the model, and every batch:
x, y = x.to(device), y.to(device)                           #    (a tensor on the CPU cannot meet one on the GPU)
with torch.autocast("cuda", dtype=torch.bfloat16):          # 3. matmuls in bf16 (Chapter 18.9)
    logits = model(x)
```

Already device-aware: `code/02_train_reverse_task.py` and `code/03_train_tiny_gpt.py` (they pick `cuda` automatically and print `device: cuda`), `code/lab_gpt/train_gpt.py` (`--device auto` is its default; it prints `device: cuda` and turns on bf16 autocast through `autocast_context`), and this chapter's `code/train_gpu.py` (`--device auto`, prints `torch.cuda.get_device_properties` and the matmul dtype). The other scripts (the NumPy chapters, the Hugging Face walkthroughs, the measurement scripts) are CPU-only by design or already handle their own device.

What you will see that differs from the printed numbers in this tutorial: (1) everything is **much faster**; (2) the losses differ from the chapter's printed values in the third or fourth decimal, and two identical GPU runs may differ from each other: cuBLAS and the attention kernels sum in a different order than the CPU kernels, bf16 autocast rounds differently, and some CUDA kernels are nondeterministic by default (`torch.use_deterministic_algorithms(True)` makes them deterministic at some speed cost); (3) the first step of any run is slow (CUDA context creation, kernel loading); time from the second step onward. If a script prints `device: cpu` on the Spark, the wheel is the CPU build: go back to the install step.

GPU nondeterminism is measured in Chapter 29.8.


---

## 22.2 Where the bytes go: weights, gradients, optimizer state

A training step keeps four kinds of tensors per parameter:

| tensor | fp32 training | fp32-parameter bf16 autocast (Chapter 19) |
|---|---|---|
| persistent weight | 4 B | 4 B (matmuls use transient bf16 copies) |
| gradient | 4 B | 4 B |
| Adam first moment $m$ | 4 B | 4 B |
| Adam second moment $v$ | 4 B | 4 B |
| separate fp32 master weight | none | none (persistent weight already fp32) |
| **total per parameter** | **16 B** | **16 B** |

This fp32-parameter AdamW recipe keeps 16 B/parameter persistently (weights, gradients and two moments), plus transient casts and workspaces. A persistent-bf16/master-weight recipe has different accounting. Autocast does not uniformly halve activations; Chapter 32 §32.8 measures the actual CUDA peaks.

Block A applies this to four shapes used throughout: the Chapter 19 lab GPT (exact count 1,120,896), the paper's base model (63,082,496, Chapter 8.12), and two decoder-only shapes computed from Chapter 19 Step 6's formula $N = Vd(\times2\text{ if untied}) + L(2d^2 + 2dd_{kv} + 3dd_\text{ff} + 2d) + d$: a 7B (Llama-2-7B's shape: $d=4096$, $L=32$, $H=H_{kv}=32$, $d_\text{ff}=11008$, $V=32000$, untied) and a 70B ($d=8192$, $L=80$, $H=64$, $H_{kv}=8$, $d_\text{ff}=28672$). The formula gives 6,738,415,616 and 68,976,648,192, the published parameter counts of those models.

```
  regime                                   B/param        lab      paper         7B        70B
  inference bf16                              2         0.00 GB     0.13 GB    13.48 GB   137.95 GB
  inference fp32                              4         0.00 GB     0.25 GB    26.95 GB   275.91 GB
  train fp32 + Adam                          16         0.02 GB     1.01 GB   107.81 GB  1103.63 GB
  train bf16 mixed + Adam (fp32 master)      16         0.02 GB     1.01 GB   107.81 GB  1103.63 GB
  train bf16 mixed + 8-bit Adam              10         0.01 GB     0.63 GB    67.38 GB   689.77 GB
```

**On the Spark (block J).** The three Chapter 19 Step 11 configs with the character vocabulary: the 1.1M model's state is 0.018 GB, the 10M model's (9,482,112 parameters) 0.152 GB, the 100M model's (75,596,544) 1.21 GB. State is never the problem for the lab models; §22.3 shows what is. A 7B model's state (108 GB) is below 128 GB on paper but does not fit in practice once the OS, CUDA context and activations need room (Chapter 28 §28.12), and a 70B's (1.1 TB) does not fit on any single machine, which is the reason §22.10's parallelism strategies exist.

---

## 22.3 Activation memory, derived and then measured

**Plain words.** Backward needs the inputs of every operation (Chapter 15: $dW = X^\top dY$ needs $X$). Autograd keeps those tensors alive from the forward pass until the backward pass has used them. They are the "activations", and unlike weights they scale with the batch: every token of every sequence stores its own copy.

**Which tensors, exactly.** `torch.autograd.graph.saved_tensors_hooks` shows every tensor autograd saves. The `SavedBytes` helper in the script records each saved tensor's storage once (several ops can save the same tensor) and ignores parameters and buffers. Here is the count for one block of the lab GPT (Chapter 19 Step 5: RMSNorm → GQA with RoPE → RMSNorm → SwiGLU), per token, in fp32 numbers, with $d=128$, $d_\text{ff}=352$, $H=4$:

| saved by | what | numbers per token |
|---|---|---|
| RMSNorm (×2) | input $x$, normalized $x$, rms | $2(2d+1)$ |
| `wq`, `wk`, `wv` | their shared input (the norm output) | $d$ |
| `q @ k.transpose` | rotated $q$, repeated rotated $k$ | $2d$ |
| softmax | the attention rows $A$ | $H\cdot T$ |
| `A @ v` | repeated $v$ | $d$ |
| `wo` | merged heads | $d$ |
| `w1`, `w3` | shared input (norm output) | $d$ |
| `silu`, the gate product, `w2` | $w_1x$, $\text{silu}(w_1x)$, $w_3x$, gate$\cdot$content | $4d_\text{ff}$ |
| **one block** | | $10d + 4d_\text{ff} + HT + 2$ |

Two things the table teaches that the code hides. RoPE saves **nothing**: `x1 * cos` only needs `cos` in backward (it has no gradient of its own), so the un-rotated $q$ and $k$ are dropped. And `repeat_interleave` keeps the *repeated* $k, v$ (size $d$), not the small GQA ones ($d_{kv}$). Compare Chapter 15.13's count for the paper's block, $8d + 2d_\text{ff} + HT + 2$: the same structure, with $A$ as the only term that grows with $T$.

Outside the blocks: the final norm $2d+1$, the head's input $d$, the log-softmax output $V$ (cross-entropy saves it), plus 8 bytes each for the int64 token ids and targets, and one boolean $T\times T$ mask per layer. The whole prediction, in bytes:

$$\text{bytes} = BT\Big[4\big(L(10d + 4d_\text{ff} + HT + 2) + 3d + 1 + V\big) + 16\Big] + LT^2 + 4.$$

For the lab model at $T=128$: $L(10d+4d_\text{ff}+HT+2) = 6\times3202 = 19{,}212$ numbers, plus $489$, times 4 bytes, plus 16: **78,820 bytes per token**.

**Measured (block B).** `activation_bytes_formula` against `SavedBytes` for ten $(B,T)$ combinations:

```
    B    T    B*T     measured      formula  ratio  per token attn share
    4   64    256    18.630 MB    18.630 MB  1.000   72.77 KB      8.4%
    8   64    512    37.235 MB    37.235 MB  1.000   72.72 KB      8.4%
   16   64   1024    74.445 MB    74.445 MB  1.000   72.70 KB      8.5%
    4  128    512    40.454 MB    40.454 MB  1.000   79.01 KB     15.6%
    8  128   1024    80.810 MB    80.810 MB  1.000   78.92 KB     15.6%
   16  128   2048   161.522 MB   161.522 MB  1.000   78.87 KB     15.6%
   32  128   4096   322.945 MB   322.945 MB  1.000   78.84 KB     15.6%
    4  256   1024    93.688 MB    93.688 MB  1.000   91.49 KB     26.9%
    8  256   2048   186.982 MB   186.982 MB  1.000   91.30 KB     26.9%
    4  512   2048   238.494 MB   238.494 MB  1.000  116.45 KB     42.2%
```

The formula is exact to the byte (`test_saved_bytes_formula_within_10_percent` asserts both the 10 % tolerance the chapter promised and equality). Read the table two ways:

- **Linear in $B\cdot T$** at fixed $T$: 40.5 → 80.8 → 161.5 → 322.9 MB as $B$ doubles (left panel of the figure).
- **Per token, linear in $T$**, so per sequence **quadratic in $T$**: 72.8 KB at $T=64$, 116.5 KB at $T=512$. The growth is entirely the softmax rows, $4LHT$ bytes per token: 8 % of the total at $T=64$, 42 % at $T=512$. `test_activation_memory_scales_with_batch_and_quadratically_in_T` checks that doubling $T$ at fixed $B\cdot T$ adds exactly the extra $A$ and mask bytes and nothing else.

**What this table answers.** The 🧠 question asked why a fixed token budget can use more memory when sequences get longer. The answering rows are the three with $B\cdot T = 1024$: 72.70 KB per token at $T=64$, 78.92 at $T=128$ and 91.49 at $T=256$. Same tokens, more bytes, and the attention-share column says where the extra goes. That rules out "activation memory depends only on the number of tokens" for this implementation, which stores the attention rows. It does not tell you about CUDA peak memory, allocator overhead, or kernels such as FlashAttention that never store those rows (Chapter 25).

![Activation memory: linear in B·T, and the per-token cost grows with T](figures/sys_activation_memory.png)

Under bf16 autocast the same $B=32$, $T=128$ forward saves 210.9 MB instead of 322.9 MB (0.65×, not 0.5×: the norms run in fp32 and autocast keeps fp32 copies of some inputs). Block J historically used this CPU factor for forecasts; it is not a CUDA capacity rule. Chapter 32 §32.8 measures about 99 GB at B64/T1024 with naive attention and 69.7 GB at B128 with SDPA for the 100M configuration.

**Historical CPU-factor forecast (block J; superseded for Spark capacity by Chapter 32 §32.8).**

| config | $T$ | KB/token fp32 | KB/token bf16 | batch 32 | batch 64 | batch 128 | batch 256 |
|---|---|---|---|---|---|---|---|
| 1.1M ($d$=128, $L$=6) | 128 | 80 | 52 | 0.21 GB | 0.43 GB | 0.85 GB | 1.70 GB |
| 10M ($d$=384, $L$=6) | 512 | 272 | 178 | 2.91 GB | 5.83 GB | 11.66 GB | 23.31 GB |
| 100M ($d$=768, $L$=12) | 1024 | 1,374 | 897 | 29.39 GB | 58.79 GB | 117.58 GB | 235.16 GB |

These historical CPU-based numbers do not establish which CUDA batches fit. Start with a small batch and the intended attention backend, measure peak memory, then increase cautiously; Chapter 32 §32.8 gives the measured naive/SDPA comparison. For a 7B model at $T=4096$ the same formula gives $10d + 4d_\text{ff} + HT + 2 = 216{,}066$ numbers per token per layer, 61 % of them attention rows: 13.8 MB per token in 2-byte precision, **57 GB for one 4,096-token sequence**. Two tools cut it: FlashAttention (Chapter 12.8) never materializes $A$ and drops the $HT$ term (5.4 MB per token), and activation checkpointing (§22.6) keeps only the block inputs (262 KB per token).

---

## 22.4 The KV cache

At inference every layer keeps the keys and values of every past token (Chapter 10.8, implemented in Chapter 19 Step 3). Per token,

$$\text{KV numbers per token} = 2 \cdot L \cdot H_{kv} \cdot D_k,$$

independent of the batch and of how the model was trained. Block C:

```
  model                      numbers/token bytes/token    8K ctx  128K ctx  (bf16 for the big ones)
  lab GPT (Ch. 19)                     768     3,072 B   0.025 GB    0.40 GB
  paper base (Ch. 7)                 6,144    24,576 B   0.201 GB    3.22 GB
  7B (Llama-2-7B shape)            262,144   524,288 B   4.295 GB   68.72 GB
  70B (Llama-2-70B shape)          163,840   327,680 B   2.684 GB   42.95 GB
```

The paper's row counts its six decoder layers' self-attention (cross-attention K, V are computed once per source sentence and do not grow). The 70B model has a *smaller* cache per token than the 7B one: grouped-query attention with $H_{kv}=8$ instead of 32 (Chapter 12.7) is worth 4×, and that is why it exists. At 128K context a single 7B sequence's cache (69 GB) is five times the weights (13.5 GB); the crossover is at 25,705 tokens for the 7B shape and 421,000 for the 70B shape. The cache is per sequence, so a server holding 16 conversations of 8K tokens on a 7B model needs $16\times4.3 = 69$ GB for caches alone. On the Spark the lab models' caches are small (block J, bf16): 1.5 KB, 3.1 KB and 12.3 KB per token for the 1.1M, 10M and 100M configs, i.e. 12.6 MB for the 100M model's full 1,024-token window; a 7B chat model at 8K context costs 4.3 GB per conversation out of the 128 GB.

**Measured.** Block C runs a 100-token prompt through the lab model with `cache=model.new_cache()` and sums the cache tensors: `k` has shape `(1, 2, 100, 32)` = (B, H_kv, T, D_k) per layer, 307,200 bytes in total = 3,072 B/token, which is $768\times4$. `test_kv_cache_formula_matches_tensors` repeats it with $B=3$.

---

## 22.5 Compute: FLOPs per token, MFU, and "how long will this take"

**FLOPs per token.** A matmul of a $(T, d_\text{in})$ input by a $(d_\text{in}, d_\text{out})$ weight costs $2\,d_\text{in}d_\text{out}$ FLOPs per token (one multiply and one add per weight). So the forward pass costs $2N$ per token over all weight matrices and the backward $4N$ (two matmuls per weight matrix, one for the input gradient and one for the weight gradient, Chapter 15.13), hence Chapter 8.14's $C \approx 6ND$. The attention scores and the weighted sum touch no weights and are missing from $6N$: $QK^\top$ costs $2\cdot T\cdot d$ per token per layer (each of $H$ heads: $T$ keys $\times D_k$), $AV$ the same, so

[Chapter 0 §0.8](00_foundations_ai_ml_deep_learning.md#08-compute-the-other-quiet-half) introduced compute as the other quiet half of deep learning.

For how a large run was actually orchestrated, see PaLM in [Chapter 35 §35.13](35_reasoning_agents_rag_moe.md#3513-palm-the-training-orchestration-masterclass).

$$\text{FLOPs per token (training)} = 6N + 12\,L\,T\,d \quad(\text{forward } 4LTd,\ \text{backward } 8LTd).$$

Block D reproduces Chapter 8.14: the paper's own estimate $12\text{ h}\times3600\times8\times9.5\cdot10^{12} = 3.28\cdot10^{18}$ (Table 2: $3.3\cdot10^{18}$), big $2.30\cdot10^{19}$, and $6ND = 6\times63{,}082{,}496\times5\cdot10^9 = 1.89\cdot10^{18}$ (`test_flop_formulas_reproduce_chapter_8_14`). For the 7B shape the attention term is 0.5 % of $6N$ at $T=128$, 4 % at 1,024, 32 % at 8,192 and 5.1× at 131,072: the $O(T^2)$ of Chapter 8.13, now in FLOPs. For the lab model at $T=128$: $6N = 6{,}725{,}376$ plus $12LTd = 1{,}179{,}648$, **7,905,024 FLOPs per token**, 32.4 GFLOP per 4,096-token step. The 10M config at $T=512$ costs 71 MFLOP per token and the 100M config at $T=1024$ 567 MFLOP (block J).

**MFU.** *Model FLOPs utilization* is the ratio of the FLOPs the model needs (the formula above, times tokens per second) to the hardware's peak matmul rate. It counts only useful work; recomputation from checkpointing (§22.6) is not credited. Published training runs report roughly 20–50 %: [PaLM's Table 3](https://arxiv.org/abs/2204.02311) lists 21.3 % (GPT-3, V100 GPUs), 30.2 % (Megatron-Turing NLG, A100 GPUs), 32.5 % (Gopher, TPU v3) and 46.2 % (PaLM, TPU v4). What lowers it: small matmuls that cannot fill the chip (a $128^3$ matmul on this CPU ran at 0.138 TFLOPS versus 0.179 for $2048^3$), memory-bound element-wise ops (softmax, norms, activations: many bytes, few FLOPs), the Python interpreter and kernel-launch overhead between ops, and communication waits (§22.9). On the Spark the 1.1M model will sit below that range: its matrices are $128\times128$, and a GPU cannot be filled by them.

**This CPU (block D, 4 threads, a shared machine).** A $2048^3$ matmul took 95.8 ms in fp32 = **0.179 TFLOPS** and 13.2 ms in bf16 = **1.304 TFLOPS** (this Zen 5 CPU has bf16 vector instructions; in the quietest run of the day the same numbers were 0.396 and 2.350). A full training step of the lab GPT ($B=32$, $T=128$: forward, loss, backward, clipping, AdamW):

```
  lab GPT step (B=32, T=128, fp32         ):  333.6 ms/step,    12278 tok/s,   97.1 GFLOPS achieved = 54.1% of the 0.18 TFLOPS matmul rate
  lab GPT step (B=32, T=128, bf16 autocast):  179.4 ms/step,    22835 tok/s,  180.5 GFLOPS achieved = 13.8% of the 1.30 TFLOPS matmul rate
```

The fp32 step reaches 54 % of the matmul rate. The bf16 step reaches only 14 %: the matmuls got 7× faster, the element-wise work (fp32 norms, softmax, the fp32 loss, AdamW's updates) did not, and it now dominates. That is the GPU story in miniature: the faster the matmul unit, the more everything else matters.

**How long will this run take?** Multiply: tokens × FLOPs per token ÷ achieved FLOPS. Block D predicts 200 bf16 steps from its measured step time, then runs them immediately:

```
  prediction: 200 bf16 steps x 179.4 ms/step = 35.9 s; now running them ...
  measured: 32.1 s for 200 steps = 160.4 ms/step (ratio measured/predicted 0.89)
```

Within 11 % on a machine whose load changes minute to minute. For a planned run the recipe has one more factor: `tokens × (6N + 12LTd) / (MFU × peak)`.

**Historical forecasts (block J; 125-TFLOPS assumption, superseded by the canonical 98-TFLOPS measurement and measured throughput below).**

| config | MFLOP/token | tokens/s at 5 % | tokens/s at 30 % | 20 tokens/param | time for that |
|---|---|---|---|---|---|
| 1.1M, $T$=128 | 8 | 790K | 4.7M | 22M | 0.1–0.5 min |
| 10M, $T$=512 | 71 | 88K | 528K | 190M | 6–36 min |
| 100M, $T$=1024 | 567 | 11K | 66K | 1.5B | 6–38 h |

Measured on the Spark in Chapter 28.8: 1.1M → 240K tok/s, 10M → 63.5K tok/s.

Read the 1.1M row as "overhead-bound": at 4.7M tokens/s a 4,096-token step would take under a millisecond, which no Python training loop achieves; expect the low end or below, and expect `tok/s` to barely change when you double the batch. The 100M row is the one where the arithmetic starts to rule. Use 98 TFLOPS as the canonical measured reference, or report your shape-specific benchmark explicitly. Achieved TFLOPS divided by measured GEMM throughput is reference utilization, not utilization of a theoretical peak.

---

## 22.6 Activation checkpointing: trade compute for memory

**Plain words.** Don't store a block's internals; store only its input, and when backward reaches the block, run its forward again to rebuild them. Memory per block drops from $10d + 4d_\text{ff} + HT$ to $d$ numbers per token; compute rises by one extra forward, from $2+4$ to $2+2+4$ units: **1.33×** in theory.

`torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False)` does it for any function. `CheckpointedGPT` in the script overrides `GPT.forward` with one changed line:

```python
for block in self.blocks:
    x = checkpoint(block, x, cos, sin, use_reentrant=False)   # (B, T, d): only x is kept
```

Block E, $B=16$, $T=128$, same weights in both models:

```
  plain        :  161.522 MB saved in forward, fwd+bwd  124.4 ms
  checkpointed :   10.330 MB saved in forward, fwd+bwd  199.3 ms
  ratio saved: 15.64x less memory; time 1.60x; max |grad diff| 0.0e+00
  checkpointed = block inputs 6.291 MB + embedding ids + final norm/head/log-softmax
```

The 10.3 MB is the six block inputs (6.29 MB) plus the ids and the head/log-softmax tensors, as predicted. During backward each block's internals exist again, one block at a time, so the peak is "one block's activations + all block inputs" instead of "all blocks". The gradients are bit-identical. The time overhead was 1.60× in this run and 1.18–1.42× in three others on this loaded machine; the 1.33× is what GPU practitioners report **(unverified here)**. `test_checkpointing_same_gradients_less_memory` checks a 5× reduction and equal gradients. On the Spark it is the tool that turns the 100M model's 118 GB at batch 128 (§22.3) into 4.8 GB of block inputs ($131{,}072$ tokens $\times\,12\times768\times4$ B) plus one block's internals, at a third more compute; whether it is needed depends on the measured CUDA peak and attention backend (Chapter 32 §32.8).

---

## 22.7 Gradient accumulation and the effective batch

**Claim.** Splitting a batch of $kB$ sequences into $k$ micro-batches and calling `(loss_i / k).backward()` on each gives the same gradient as one `loss.backward()` on the whole batch.

**Proof.** The batch loss is a mean over sequences, $\mathcal L = \frac{1}{kB}\sum_{j=1}^{kB}\ell_j = \frac1k\sum_{i=1}^{k}\Big(\frac1B\sum_{j\in\text{micro}_i}\ell_j\Big) = \frac1k\sum_i \mathcal L_i$. Gradients are linear, so $\nabla\mathcal L = \frac1k\sum_i\nabla\mathcal L_i$, and `backward()` *adds* into `.grad`, which is exactly that sum. The proof needs each $\ell_j$ to depend only on its own sequence. Nothing in the model couples sequences: LayerNorm/RMSNorm normalize within a token, dropout masks are drawn per element, attention is within a sequence. (BatchNorm would break it; Transformers do not use it.) The one real interaction is with *weight-dependent* post-processing: clip **after** accumulating, because clipping is non-linear.

Block F, in float64, $k=4$ micro-batches of $B=4$ against one batch of 16:

```
  max |grad(big batch) - sum_i grad(micro_i)/k| = 2.78e-17  (k=4, B=4, T=32, float64)
  accumulated gradient norm 1.1308 -> clipped to 0.5000; clipping each micro-batch instead gives norm 0.2544 (a different direction, not just a different scale)
```

`test_gradient_accumulation_equals_big_batch` asserts the equality at $10^{-6}$. The second line is the caveat made visible: clipping each micro-batch to $c/k$ and summing gives a vector of norm 0.254, not 0.5, and the pieces are scaled by different factors, so it is a different direction. Chapter 19's loop (`(loss / args.accum).backward()` inside the micro-batch loop, `clip_grad_norm_` once outside it) is the correct order; weight decay happens inside `opt.step()`, once, so it needs no care. On the Spark, `--accum` reduces the micro-batch memory needed for a 131K-token effective batch; measure the backend-specific peak (Chapter 32 §32.8).

---

## 22.8 `torch.compile`

**What it does.** `torch.compile(model)` runs the model once with a tracer (TorchDynamo) that records the sequence of tensor operations as a graph instead of executing them one by one, hands the graph to a backend ("inductor" by default) that fuses chains of element-wise ops into single kernels and generates C++ (CPU) or Triton (GPU) code for them, and caches the result. On later calls with the same shapes the Python interpreter runs none of the per-op dispatch. RMSNorm, RoPE and SwiGLU are chains of small ops, Chapter 32 §32.9 measures SDPA plus compile on the Spark; the gain depends on shape and workload.

**Pitfalls.** (1) *Graph breaks*: code the tracer cannot capture (printing a tensor, data-dependent Python control flow, `.item()`) splits the graph; each piece is compiled separately and the gaps run eagerly. `torch._dynamo.explain(model)(x)` lists them. (2) *Dynamic shapes*: a compiled graph is specialized to its input shapes. With the default `dynamic=None` the first new shape triggers one recompile into a more dynamic kernel ([torch.compile](https://docs.pytorch.org/docs/2.15/generated/torch.compile.html)); with `dynamic=False`, or when an operation forces specialization, every new shape recompiles; `torch.compile(model, dynamic=True)` asks for the dynamic kernel up front; a generation loop that grows the sequence by one token every step is the classic trap. (3) *Compile time*: tens of seconds to minutes, paid once per process; fine for a training run, not for a 30-second script.

**On this machine (block G).** The forward of the lab GPT captures as **1 graph, 0 graph breaks, 480 nodes**, so the model is compile-friendly. The inductor backend then failed: its generated C++ includes `Python.h`, and this machine has no `python3-dev` headers (`CppCompileError ... fatal error: Python.h: No such file or directory`); we did not install system packages. With the `aot_eager` backend, which captures the graph and runs it without generating fused kernels:

```
  fp32         : eager  290.3 ms/step
      backend=inductor : FAILED (CppCompileError: C++ compile error; Python.h (python3-dev headers) not found on this machine)
      backend=aot_eager: compiled  281.6 ms/step (1.03x eager), first step (capture + compile) 2.7 s
  bf16 autocast: eager  115.0 ms/step
      backend=inductor : FAILED (...)
      backend=aot_eager: compiled   79.5 ms/step (1.45x eager), first step (capture + compile) 2.2 s
```

The honest summary: graph capture alone gave 1.03× in fp32; the bf16 number ranged from 0.5× to 1.45× across three runs on this shared machine, and we do not claim a speedup. Chapter 32 §32.9 subsequently measured GPU Inductor with SDPA (about 315K tok/s for the 10M configuration). On the Spark, inductor uses Triton for the GPU and needs no Python headers; run `python code/train_gpu.py --compile --steps 200 --d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024 --block 512 --batch 64` and compare its steady-state rate with the run without `--compile`. The printed `tok/s` is cumulative from step 0, so every line includes the compile time; compute the steady state from two later lines, `tokens/step` × Δsteps ÷ Δtime.

---

## 22.9 Data parallelism: DDP, derived and run

For the maintained launch path, matched DDP-versus-accumulation examples and NCCL-compatible metric reduction, see Chapter 36 §36.7. Use `code/nvidia/multigpu_train.py` for matched accumulation; FSDP checkpoint recovery is not implemented.

**The idea.** Give every process ("rank") a full copy of the model and a different slice of each batch. Each rank computes the gradient of *its* slice's mean loss, $g_r$. The gradient of the global batch's mean loss is the mean of the slices' gradients (§22.7's proof with $k=$ world size), so after an **all-reduce** that replaces every $g_r$ by $\frac1n\sum_r g_r$, every rank holds the same global gradient, applies the same AdamW step and stays in sync. No rank ever sees another rank's data.

**Ring all-reduce.** $n$ ranks in a ring, each holding a gradient vector of $S$ bytes cut into $n$ chunks. *Reduce-scatter*: in each of $n-1$ steps every rank sends one chunk to its right neighbour and adds the chunk it receives into its own; after $n-1$ steps chunk $i$ is fully summed on rank $i$. *All-gather*: $n-1$ more steps pass the finished chunks around. Each rank sends $2(n-1)$ chunks of $S/n$ bytes:

$$\text{bytes sent per rank} = \frac{2(n-1)}{n}\,S \;<\; 2S,$$

independent of $n$ for large $n$. That is why data parallelism scales to thousands of GPUs: the per-rank cost is bounded by twice the gradient size. Block I: for a 7B model's bf16 gradients ($S = 13.5$ GB), 23.6 GB per rank per step at $n=8$ (`test_ring_allreduce_volume`). At 25 GB/s (PCIe-class) that is 0.94 s; at 900 GB/s (H100 SXM NVLink, a vendor aggregate figure [from docs], Chapter 36 §36.8) 0.03 s; the step's compute for 32K tokens per rank at 100 TFLOPS achieved is 15.4 s (FLOPs per token $6N + 12LTd$ at $T=4096$). DDP overlaps the all-reduce with backward (it launches the reduction of each parameter bucket as soon as that bucket's gradient is ready), so on a fast interconnect the communication is hidden. On a slow one it is not: Chapter 36 §36.8 inferred only 0.8–6.1 GB/s of ring-equivalent bandwidth on four PCIe L40S GPUs with peer-to-peer disabled.

**`code/train_gpu.py`.** A trainer for the Chapter 19 model (imported from `code/lab_gpt`) that runs unchanged as one process or under `torchrun`, on CPU (gloo backend) or CUDA (nccl backend). `--device auto` (the default) resolves to `cuda` when `torch.cuda.is_available()`; `--bf16 auto` turns autocast on for cuda and off for cpu (so the CPU comparisons below are exact). The parts that differ from Chapter 19 Step 9:

```python
def setup_distributed(device):
    if "RANK" not in os.environ:                    # plain `python train_gpu.py`
        return 0, 1, 0, False
    dist.init_process_group(backend="nccl" if device == "cuda" else "gloo")
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0))
    if device == "cuda":
        torch.cuda.set_device(local)                # one GPU per process
    return rank, world, local, True
```

`torchrun` starts `nproc_per_node` copies of the script and sets `RANK`, `WORLD_SIZE`, `LOCAL_RANK` and the rendezvous address in each one's environment; `init_process_group` reads them. `torch.manual_seed(args.seed)` before building the model gives every rank the same initial weights.

```python
model = DDP(model, device_ids=[local_rank] if args.device == "cuda" else None)
...
(loss / args.accum).backward()                      # DDP all-reduces grads inside backward
gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)   # after accumulation + all-reduce
opt.step()
```

`DistributedDataParallel` registers hooks on every parameter; `backward()` triggers the all-reduces. By the time it returns, `.grad` on every rank is the global mean, so clipping and the optimizer step are the single-process code.

**Data sharding for a token stream.** `torch.utils.data.DistributedSampler` gives rank $r$ every $n$-th index of a dataset. Our data is one long token tensor with random windows (Chapter 19 Step 8), so the script does the equivalent by hand and makes it *deterministic*:

```python
def get_sharded_batch(data, block, batch, step, seed, rank, world):
    """Rank r gets windows [r*batch, (r+1)*batch) of the world*batch windows drawn for this step."""
    g = torch.Generator().manual_seed(seed * 1_000_003 + step)
    ix = torch.randint(len(data) - block, (world * batch,), generator=g)   # (world*B,) the global batch
    ix = ix[rank * batch:(rank + 1) * batch]                                   # (B,) this rank's shard
    x = torch.stack([data[i:i + block] for i in ix])                           # (B, T)
    y = torch.stack([data[i + 1:i + block + 1] for i in ix])                   # (B, T)
    return x, y
```

**Sampler v2 (2026-10-09).** A shifted window consumes `block + 1` tokens, so legal starts are `0` through `len(data)-block-1` and the exclusive bound is `len(data)-block`. The listing above matches production; the numerical training transcripts retained below are historical v1 evidence. The lesson parity checks (local/historical artifact omitted) protect this listing.

Every rank draws the *same* `world × batch` window starts for step `s` and keeps its own slice, so "2 ranks × batch 16" sees exactly the 32 windows that "1 rank × batch 32" sees, in the same order (`test_sharded_batches_tile_the_global_batch`). That turns "the curves should match within noise" into "the curves must match".

**Run it: two processes on CPU versus one.**

```bash
OMP_NUM_THREADS=4 python code/train_gpu.py --device cpu --steps 50 --batch 32
OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=2 code/train_gpu.py --device cpu --steps 50 --batch 16
OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=2 code/train_gpu.py --device cpu --steps 50 --batch 16 --fsdp
```
```
world 1, device cpu, matmul dtype float32, single process; 1,120,896 params; 4,096 tokens/step (1 ranks x 32 x 128 x accum 1)
step    10 loss 3.6820 lr 1.00e-03 |g|  1.582    1.9s     21966 tok/s   0.17 TFLOPS achieved
step    20 loss 3.0814 lr 8.92e-04 |g|  0.903    3.6s     22812 tok/s   0.18 TFLOPS achieved
step    30 loss 2.9299 lr 5.85e-04 |g|  0.961    5.4s     22609 tok/s   0.18 TFLOPS achieved
step    40 loss 2.7790 lr 2.58e-04 |g|  0.588    7.2s     22780 tok/s   0.18 TFLOPS achieved
step    50 loss 2.8348 lr 1.01e-04 |g|  0.511    9.0s     22763 tok/s   0.18 TFLOPS achieved
world 2, device cpu, matmul dtype float32, DDP; 1,120,896 params; 4,096 tokens/step (2 ranks x 16 x 128 x accum 1)
step    10 loss 3.6820 lr 1.00e-03 |g|  1.582    1.4s     28723 tok/s   0.23 TFLOPS achieved
step    20 loss 3.0814 lr 8.92e-04 |g|  0.903    2.8s     29065 tok/s   0.23 TFLOPS achieved
step    30 loss 2.9299 lr 5.85e-04 |g|  0.961    4.1s     29981 tok/s   0.24 TFLOPS achieved
step    40 loss 2.7790 lr 2.58e-04 |g|  0.588    5.2s     31628 tok/s   0.25 TFLOPS achieved
step    50 loss 2.8348 lr 1.01e-04 |g|  0.511    6.2s     33150 tok/s   0.26 TFLOPS achieved
world 2, device cpu, matmul dtype float32, FSDP; 1,120,896 params; 4,096 tokens/step (2 ranks x 16 x 128 x accum 1)
step    10 loss 3.6820 lr 1.00e-03 |g|  1.582    1.6s     25931 tok/s   0.20 TFLOPS achieved
...
step    50 loss 2.8348 lr 1.01e-04 |g|  0.511    7.4s     27730 tok/s   0.22 TFLOPS achieved
```

Same losses and gradient norms to every printed digit; the largest per-step loss difference over 50 steps is $7.2\cdot10^{-7}$ (DDP) and $4.8\cdot10^{-7}$ (FSDP, next section): summation order in fp32. Two processes with 4 threads each were 1.46× faster than one (33,150 vs 22,763 tok/s), not 2×: the all-reduce of 4.5 MB of gradients per step and the second process's own overheads take the rest, which is an honest preview of why small models scale poorly (Chapter 36 §36.8 measured it on GPUs: four L40S were slower than two at 1,024 tokens per GPU). The same single-process run with `--bf16 on` reached 52,597 tok/s and a final loss of 2.8349 (maximum difference from fp32 over 50 steps: 0.014; the curves overlay in the figure).

![DDP, FSDP and single-process training give the same curve](figures/sys_ddp_loss_curves.png)

**The exact test.** `--dump-grad` runs one step and saves the (all-reduced) gradient before clipping. `test_two_process_gradient_equals_single_big_batch` launches `torchrun --nproc_per_node=2 ... --batch 4 --dump-grad` from `subprocess`, then `python train_gpu.py --batch 8 --dump-grad`, and compares all 56 gradient tensors at `atol=1e-6` (measured maximum difference $3.7\cdot10^{-8}$, relative $4.4\cdot10^{-7}$; identical loss 4.680402). It skips if `torch.distributed` or gloo is unavailable or `torchrun` fails to start.

**On the Spark.** It has one GPU, so `torchrun --nproc_per_node=1` exercises the DDP code path without a second rank; it is still worth running once, because that is the command shape for any multi-GPU box later. Two Sparks can be connected through their QSFP network ports ([NVIDIA documents the cabling and network setup](https://build.nvidia.com/spark/connect-two-sparks) [from docs]) for a 2-rank run (`--nnodes 2`; the run itself is **(unverified)** here); the gradient test above is then the first thing to run across them.

---

## 22.10 Beyond data parallelism: ZeRO/FSDP, tensor, pipeline, expert

Data parallelism replicates the 16 B/param state on every rank. §22.2 said a 7B model's state is 108 GB and a 70B's is 1.1 TB, so for anything large the state itself must be split. Four ways, each sharding a different thing:

```
 DATA PARALLEL (DDP)           ZeRO-3 / FSDP                  TENSOR PARALLEL            PIPELINE PARALLEL
 rank0 [W G M V | batch a]     rank0 [W0 G0 M0 V0 | batch a]  rank0 [W[:, :d/2] | batch] rank0 [layers 0-7  | batch]
 rank1 [W G M V | batch b]     rank1 [W1 G1 M1 V1 | batch b]  rank1 [W[:, d/2:] | batch] rank1 [layers 8-15 | batch]
 all-reduce grads (2S/rank)    all-gather W per layer in fwd  all-reduce activations     send activations forward,
                               and bwd, reduce-scatter grads  after each attn/FFN        gradients backward
 memory/rank: 16 B/param       16 B/param / n                 16 B/param / n             16 B/param / n
```

**ZeRO / FSDP (shard the state).** ([ZeRO](../paper/explainers/rajbhandari_zero_1910.02054.md).) Each rank owns $1/n$ of every parameter, gradient and optimizer moment. Before a layer's forward, the ranks **all-gather** that layer's full weights (temporarily materializing them), run the layer, and free the gathered copy; the same happens again in backward, followed by a **reduce-scatter** of the layer's gradients so each rank gets its own shard summed. The communication is 3 passes over the weights per step ($\approx 3S$ per rank versus DDP's $2S$) in exchange for dividing the 16 B/param by $n$. ZeRO stage 1 shards only the optimizer moments (8 of the 16 bytes), stage 2 adds gradients, stage 3 adds weights. In PyTorch, FSDP2 is one call per module:

```python
from torch.distributed.fsdp import fully_shard
for block in model.blocks:
    fully_shard(block)        # each block's params become sharded DTensors, gathered on demand
fully_shard(model)            # the rest (embedding, final norm)
```

This runs on CPU with gloo in torch 2.14: the `--fsdp` run above gave the same losses as DDP (and `test_two_process_gradient_equals_single_big_batch[fsdp]` the same gradient to $3.7\cdot10^{-8}$), and after sharding `model.blocks[0].attn.wq.weight` is a `DTensor` of which each rank stores half. It was 16 % slower than DDP here (27,730 vs 33,150 tok/s): the all-gathers of a 1.1M-parameter model are pure overhead. The older class `torch.distributed.fsdp.FullyShardedDataParallel(model)` also ran on CPU in our probe (each rank reported 191,296 of a 2-layer model's 382,592 parameters). On GPUs, Chapter 36 §36.8 later ran two-GPU FSDP2 on L40S at 198,240 tok/s against DDP's 358,191 (a 20-step smoke test, not an isolated benchmark); GPU memory savings remain **(unverified: not measured)**. A single-GPU Spark can only exercise the code path (`torchrun --nproc_per_node=1 ... --fsdp`).

**Tensor parallelism (shard the matmuls).** ([Megatron-LM](../paper/explainers/shoeybi_megatron_lm_1909.08053.md).) Split each weight matrix across ranks: $W_1$ of the FFN by columns (each rank computes its $d_\text{ff}/n$ hidden units, no communication), $W_2$ by rows (each rank's partial product is all-reduced). Attention splits by heads. Two all-reduces of a $(B, T, d)$ activation per layer, every layer, so it needs the fastest interconnect (within one node, NVLink) and is typically limited to $n \le 8$.

**Pipeline parallelism (shard the layers).** Rank $k$ holds layers $kL/n \ldots (k+1)L/n - 1$; activations flow forward, gradients backward, point to point. Only the $(B, T, d)$ activation crosses the boundary: cheap, and fine across nodes. The problem is the **bubble**: while rank 0 processes micro-batch 1, ranks 1..n−1 idle. With $m$ micro-batches in flight the idle fraction is $(n-1)/(m+n-1)$, so $m \gg n$ is needed ([GPipe](../paper/explainers/huang_gpipe_1811.06965.md), 1F1B schedules).

**Expert parallelism (shard the experts).** In a Mixture-of-Experts layer (Chapter 12.10) each rank holds some experts; tokens are routed to the rank that holds their expert with an **all-to-all** before and after the FFN. The weights per rank stay bounded while total parameters grow with the number of experts.

**When you need which.** With $n$ GPUs of $M$ GB and a model of $N$ parameters:

| memory per GPU for state | DDP | FSDP ($n$ ranks) | + TP within node | + PP across nodes |
|---|---|---|---|---|
| 1B (16 GB) | 1 × 24 GB GPU, or your Spark | not needed | | |
| 7B (108 GB) | does not fit on 80 GB; below 128 GB on paper, but not in practice on the Spark (Chapter 28 §28.12) | 2 × 80 GB (54 GB each) | | |
| 70B (1.1 TB) | no | 16 × 80 GB (69 GB each, no room for activations) | TP 8 × FSDP: common | |
| 400B+ | no | hundreds of ranks; all-gathers dominate | TP 8 | PP 8–16, FSDP across replicas |

Real runs combine them ("3D parallelism"): TP inside a node, PP across a few nodes, DDP/FSDP across replicas of that. The order of preference is the cheapest communication first: DDP, then FSDP, then PP, then TP.

Chapter 36 §36.8 runs DDP/FSDP for real on 4×L40S (weak-scaling efficiency 0.905 at two GPUs and 0.526 at four, at 16,384 tokens per GPU); NeMo/Megatron expose the same ideas as `tensor_model_parallel_size` etc. (Chapter 33.9); NCCL is the all-reduce (Chapter 33.10).

Expert parallelism's model side, the MoE layer and its router, is built and measured in [Chapter 35 §§35.2](35_reasoning_agents_rag_moe.md#352-mixture-of-experts-the-ffn-as-a-memory-you-can-enlarge-for-free)–35.4.


---

## 22.11 Inference systems

**Where the time goes at inference.** Generating one token at batch 1 multiplies a single vector by every weight matrix: $2N$ FLOPs, but also $2N$ bytes read (bf16). Arithmetic intensity is 1 FLOP per byte; GPUs do hundreds of FLOPs per byte of bandwidth. So decoding is **memory-bandwidth bound**: the time per token is "all weights ÷ bandwidth", and the achieved FLOPs are a small fraction of peak. On the Spark use the canonical 262 GB/s read ceiling (Chapter 28 §28.12): 14 GB of 7B bf16 weights gives at most **18.7 tok/s**, 3.5 GB of int4 weights gives **74.9 tok/s**, and 35 GB of 70B int4 weights gives **7.5 tok/s** at batch 1, ignoring cache traffic and overhead. Two consequences: (1) the KV cache (§22.4), which is also read every token, matters as much as the weights at long context; (2) **batching** many sequences costs almost nothing extra per token until the arithmetic catches up with the bandwidth, which is why servers batch.

[Chapter 57 §57.3](57_nemotron.md#573-formats-and-execution-on-gb10) explains why bandwidth ÷ checkpoint size mispredicts a sparse, speculative decoder.

Chapter 33.4 verifies the bandwidth bound on the Spark: 153.5 tok/s measured vs a 249 tok/s bound for Qwen2.5-0.5B; Chapter 28.12 recomputes the ceilings with the measured 262 GB/s.

**Continuous batching.** Sequences in a batch finish at different times. Static batching waits for the longest; continuous batching ([Orca](../paper/explainers/yu_orca_web.md), 2022, which calls it iteration-level scheduling) swaps a finished sequence for a waiting request at every decode step, so the batch stays full.

**Paged attention.** A KV cache allocated as one contiguous $(B, H_{kv}, T_\text{max}, D_k)$ tensor per layer wastes everything between the sequence's current length and $T_\text{max}$, and cannot grow. [vLLM](../paper/explainers/kwon_vllm_pagedattention_2309.06180.md) (2023) stores the cache in fixed-size *pages* (e.g. 16 tokens) with a per-sequence page table, exactly like virtual memory: no up-front reservation, waste limited to the last partly filled page of each sequence, and prefixes shared between sequences (a system prompt) are stored once. Our Chapter 19 cache, which `torch.cat`s a new slice every step, is the opposite: it re-allocates and copies the whole cache per token.

**Speculative decoding** (pointer). A small draft model proposes $k$ tokens; the big model scores all $k$ in one forward pass (which, being bandwidth-bound, costs about the same as scoring one) and accepts the longest prefix it agrees with (that is the greedy case; when sampling, each draft token is accepted with probability $\min(1, p/q)$, which keeps the big model's distribution exactly: [Leviathan and colleagues](../paper/explainers/leviathan_speculative_decoding_2211.17192.md)). Chapter 19 Challenge 5 sketches it; Chapter 25 implements it.

**Quantization: int8 weights, implemented.** Store each weight in 8 bits with one fp32 scale per output channel (row): $s = \max_j|W_{ij}|/127$, $q_{ij} = \text{round}(W_{ij}/s_i) \in [-127, 127]$, $\hat W_{ij} = q_{ij}s_i$. Symmetric (no zero point), absmax, per channel. The error is bounded by rounding: $|W_{ij} - \hat W_{ij}| \le s_i/2 = \max_j|W_{ij}|/254$.

```python
def quantize_absmax(w, bits=8):
    qmax = 2 ** (bits - 1) - 1                                     # 127 for int8, 7 for int4
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / qmax   # (out, 1)
    q = torch.round(w / scale).clamp(-qmax, qmax).to(torch.int8)
    return q, scale
```

Block H quantizes every matrix of the lab GPT trained in block D (200 bf16 steps, validation loss 2.3585) and re-evaluates it (`quantize_model_` writes $\hat W$ back, so the forward is the fp32 code with quantized values):

```
  fp32 val loss 2.3585
  int8: val loss 2.3583 (-0.0002), weights 4.477 MB -> 1.149 MB (3.90x), max |w - w_hat| / (scale/2) = 1.000, mean |logit change| 0.0066, top-1 agreement 99.0%
  int4: val loss 2.3708 (+0.0123), weights 4.477 MB -> 0.589 MB (7.60x), max |w - w_hat| / (scale/2) = 1.000, mean |logit change| 0.1105, top-1 agreement 93.4%
```

int8 is free: the loss moves by 0.0002, the weights take 3.90× less (4× minus the scales), the greedy token agrees on 99.0 % of positions, and the rounding bound is met exactly (`test_int8_absmax_roundtrip_error_bound` checks the bound on every row and that int4 is coarser). Naive int4 with the same recipe costs 0.012 nats here and changes 7 % of the greedy tokens. Production int4 methods keep the memory win while recovering the loss: [**GPTQ**](../paper/explainers/frantar_gptq_2210.17323.md) rounds weights one column at a time and adjusts the remaining columns to compensate for the error on calibration data (an application of the Hessian of the layer's reconstruction error); [**AWQ**](../paper/explainers/lin_awq_2306.00978.md) notices that the weights multiplying large-magnitude activation channels matter most and scales those channels up before rounding; both can use small groups (e.g. 128 weights per scale: AWQ's reported setting, an optional refinement in GPTQ) instead of a whole row. [**QLoRA**](../paper/explainers/dettmers_qlora_2305.14314.md) (Chapter 17.11) is the training-side use: a 4-bit frozen base plus 16-bit LoRA adapters, which is what makes a 70B fine-tune fit in §22.12's table. Activation quantization (int8 or fp8 for the matmul inputs, not just the weights) is what turns the memory win into a speed win on hardware with int8/fp8 tensor cores; it is harder because activations have outlier channels.

---

## 22.12 Your first hour on the Spark: the plan

Before executing the Spark plan, see Chapter 27 §§27.5–6 for SSH and persistent sessions, Chapter 28 §§28.4–5 for unified-memory limits, and Chapter 29 §§29.4–6 for installation and verification.

You have installed and verified PyTorch (§22.1) and written down your bf16 matmul TFLOPS. Now, in order:

Treat this plan as a sequence of predictions, which is how a researcher uses a new machine. Each step below states a number, or lets you compute one, before you run it: a validation loss within a few hundredths of the CPU's, a state size, a throughput. Write each prediction in your log first. A step whose measurement misses its prediction is where you learn something about the machine. The one prediction you cannot carry over unchanged is the CPU byte count of the 🔬 Do block, because saved storage is not CUDA peak memory.

**Step 1: the Chapter 19 lab run, on the GPU.** The default 1.1M model, exactly as Chapter 19 Step 9 ran it on the CPU (300 steps, best validation loss 2.277 there). `--device auto` picks the GPU; the script prints `device: cuda`.

```bash
cd code/lab_gpt
python train_gpt.py --steps 300
```

Expect the same validation losses to within a few hundredths (different kernels, bf16 rounding; §22.1) and a run far shorter than the CPU's 19 s, but not 1000× shorter: at 4,096 tokens per step this model is overhead-bound (§22.5's 1.1M row) and `tok/s` will be far below the arithmetic ceiling.

**Step 2: the 10M model, sized from the formulas.** `--d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024 --block 512` (9,482,112 parameters). State 0.15 GB (§22.2); activations 178 KB per token in bf16 by §22.3's CPU factor, so batch 64 × 512 = 32,768 tokens costs 5.8 GB (Chapter 32 §32.8 measured 257 KB/token on the GPU: an 8.6 GB peak at this batch); 71 MFLOP per token. Anything fits; choose the batch for the optimizer, not the memory:

```bash
python train_gpt.py --d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024 \
    --block 512 --batch 64 --steps 1000 --warmup 100 --lr 6e-4 --eval-every 100 --data big_corpus.txt
```

Measured: **63.5K target tok/s** eager bf16 for this configuration (Chapter 28 §28.8), and about **315K** with SDPA+compile (Chapter 32 §32.9, excluding compilation from steady-state timing). Compute achieved FLOPS as tokens/s × FLOPs/token. The character vocabulary matters: these rates do not transfer directly to a large BPE vocabulary. See Chapter 37 §37.4 for a larger-text rehearsal and planned Chapter 39 for corpus engineering.

**Step 3: the 100M model.** `--d-model 768 --layers 12 --heads 12 --kv-heads 4 --d-ff 2048 --block 1024` (75,596,544 parameters with the character vocabulary; 114M with GPT-2’s). State is about 1.2 GB. Discard the CPU-factor capacity forecast: Chapter 32 §32.8 measured about 99 GB at B64 with naive attention versus 69.7 GB at B128 with SDPA. Rehearse a small batch with your exact backend before scaling.

```bash
python train_gpt.py --d-model 768 --layers 12 --heads 12 --kv-heads 4 --d-ff 2048 \
    --block 1024 --batch 32 --accum 4 --steps 12000 --warmup 1000 --lr 6e-4 --eval-every 500 --data big_corpus.txt
```

If memory runs out, halve `--batch` and double `--accum` (same update, §22.7), or add checkpointing (§22.6).

**Step 4: `train_gpu.py`.** Same model flags; it prints `torch.cuda.get_device_properties`, the matmul dtype, `tok/s` and `TFLOPS achieved` every 10 steps. Single process first, then under `torchrun` to exercise the DDP path, then with `--compile` (§22.8):

```bash
cd ../..
python code/train_gpu.py --steps 200 --batch 64 --block 512 --d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024
torchrun --standalone --nproc_per_node=1 code/train_gpu.py --steps 200 --batch 64 --block 512 --d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024
python code/train_gpu.py --compile --steps 200 --batch 64 --block 512 --d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024
```

`TFLOPS achieved` ÷ your `--bench-matmul` bf16 number is utilization versus that measured reference; record its shape.

By §22.2 the base implementation has about 1 GB of state. No canonical Spark WMT14 step time has been measured in the available evidence; do a matched short rehearsal. Chapter 34 §34.7 measured 0.143 s/update on H100 over 300 updates; four hours for 100K updates is an extrapolation, not a completed training run. The translation batching budget is not actual target-token throughput; see Chapter 37 §37.14.

**What fits in 128 GB** (block J; state only, activations on top; LoRA counts a bf16 base plus 1 % adapter weights at 2 B, QLoRA only a 4-bit base at about 0.56 B/param including scales. Neither column counts the adapters' gradients and Adam moments, about 16 B per trainable parameter: +1.1 GB at 7B and +11.2 GB at 70B with 1 % trainable, which changes no verdict):

```
   params   full FT bf16+Adam (16 B)    LoRA (bf16 base, 2 B)  QLoRA (4-bit base, ~0.56 B)
       1B                16.0 GB ok                2.0 GB ok                    0.6 GB ok
       7B               112.0 GB ok               14.1 GB ok                    3.9 GB ok
      13B               208.0 GB NO               26.3 GB ok                    7.3 GB ok
      70B              1120.0 GB NO              141.4 GB NO                   39.2 GB ok
```

A full 7B fine-tune needs 112 GB of state before activations and is not established to fit the usable Spark pool (Chapter 28 §28.12). LoRA on 13B (Chapter 17.10's `LoRALinear` applies) and QLoRA on 70B are the practical ceilings of this machine; for inference, the bandwidth ceilings of §22.11 apply.

---

## 22.13 Run it

```bash
OMP_NUM_THREADS=4 python code/15_systems_memory_and_flops.py          # blocks A-J, 78-83 s here
OMP_NUM_THREADS=4 python code/train_gpu.py --device cpu --steps 50 --batch 32
OMP_NUM_THREADS=4 torchrun --standalone --nproc_per_node=2 code/train_gpu.py --device cpu --steps 50 --batch 16
OMP_NUM_THREADS=4 python -m pytest code/test_systems.py -q
```
```
14 passed in 9.24s
```

The tests: the activation formula within 10 % (and exact) at two configs, scaling in $B$ and $T$, the KV-cache formula against the cache tensors, the 16 B/param rule for the 7B shape, Chapter 8.14's FLOP numbers, ring all-reduce volume, gradient accumulation at $10^{-6}$, checkpointing (same gradients, 5× less memory), the int8 rounding bound, the quantized model's memory ratio and loss change, the 2-process DDP and FSDP gradients against the single-process gradient (launching `torchrun` via `subprocess`), and the tiling of sharded batches. On the Spark, run the same four commands with `--device cpu` removed; the tests themselves pin `--device cpu` so that they remain exact.

---

### 🔬 Do: an experiment, end to end

**Research move: a prediction with zero tolerance, inside a controlled sweep.** The number of tokens is held fixed while context length changes, so any change in saved bytes comes from context length alone. And because §22.3 gives an exact formula, you can predict every row to the byte *before* measuring. A theory that predicts exactly can fail on a single byte.

**Hypothesis:** equal tokens do not imply equal saved activations. **Prediction:** the direction you wrote in 🧠, plus one number: before you look at the reference output below, compute the formula's prediction for the $(B, T) = (2, 128)$ row by hand from §22.3, with $V=104$, $d=64$, $L=2$, $H=4$, $d_\text{ff}=176$. Write both in `work/chapters/ch22/log.md`.

**Design.** Reuse `SavedBytes`, `activation_bytes_formula` and `fwd_loss` from `15_systems_memory_and_flops.py`. Use the lab GPT in fp32, vocabulary 104, width 64, two layers, four query/two KV heads and FFN 176. Fix 256 tokens; sweep (batch, context) through (16,16), (8,32), (4,64), (2,128), seed 0. The baseline is the shortest context. Compare independently counted saved storage with the formula. Backward runs after each measurement. Storage shared by multiple saved tensors is counted once; parameters and buffers are excluded.

**Metrics:** measured saved bytes, formula bytes, and their difference (`gap_bytes`); then the ratio of the longest-context row to the baseline. **Error bar and variance source:** none. Saved-tensor sizes depend on shapes, not on the random token values, so the count is deterministic and a repeat must be identical (the second command checks it). The tolerance is therefore zero bytes, and any nonzero gap is a finding.

**[run here]** on your CPU (under a second). This is a CPU measurement by design: CUDA peak memory is a different quantity (see the 🛠 plan). Author evidence lives in `runs/research/reference/ch22/reference/`; your run goes to `my_run/`:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch22_saved_memory.py --out work/chapters/ch22/my_run
OMP_NUM_THREADS=4 .venv/bin/python code/research/experiments/ch22_saved_memory.py | diff - work/chapters/ch22/my_run/raw.txt && echo "repeat identical"
```

Reference output **[run here]**: x86 CPU, four threads; complete rows (`runs/research/reference/ch22/reference/raw.txt`):

```text
batch | context | tokens | saved_bytes | formula_bytes | gap_bytes
16 | 16 | 256 | 3196420 | 3196420 | 0
8 | 32 | 256 | 3329028 | 3329028 | 0
4 | 64 | 256 | 3597316 | 3597316 | 0
2 | 128 | 256 | 4146180 | 4146180 | 0
```

Use this results-table template: `arm/seed | prediction | measured value (units) | baseline difference | interpretation`. Keep the driver's full table and manifest beside your filled table; `--smoke` is a code check, not reference evidence. Subtract consecutive rows and identify the attention-row and mask terms that grow. Why is the growth not quadratic when tokens, rather than batch size, are fixed?

**What would change your mind:** a nonzero `gap_bytes` in any row refutes the accounting (the formula misses or double-counts a saved tensor), and you would inspect saved tensor shapes before trusting §22.3 again. Saved bytes that stayed flat as context grew would refute the hypothesis itself. If your hand computation for $(2,128)$ disagreed with the measured row, check your arithmetic against the formula before blaming either. **What this does not show:** allocator peak, process memory, CUDA behaviour or Spark capacity. The bytes are a property of this CPU eager implementation, which stores full attention rows; carry the method, not the bytes, into a CUDA rehearsal.

### 🛠 Build: the artefact

Keep a fixed-token memory table with a component accounting and a CUDA measurement plan in `work/chapters/ch22/my_run/`: the driver's `raw.txt`, `results.json` and `manifest.json`, plus `results.md` (the table, the consecutive-row differences attributed to formula terms, and a sentence that distinguishes saved storage from peak memory), `abstract.md`, and `cuda_plan.md`. The plan is a protocol, not a run: it names the quantity (`torch.cuda.max_memory_allocated()` after `torch.cuda.reset_peak_memory_stats()`), the same four shapes, bf16 and fp32, the attention backend, three repeats (allocator behaviour can vary), and the command shape you will use on the Spark, `flock ~/file.transformer/.gpu.lock timeout 600 .venv/bin/python <your script>`. It also states, in advance, what result would show the CPU formula does *not* transfer. Link the driver rather than copying code; compare with `runs/research/reference/ch22/reference/`, which is author evidence, not your completed portfolio. Your log stays at `work/chapters/ch22/log.md`.

**Done when** this prints `ok` (it fails on a fresh clone, and passes only after your own run, write-up, plan and scored log):

```bash
d=work/chapters/ch22; test -f $d/my_run/results.json && grep -q '"smoke": false' $d/my_run/manifest.json \
  && .venv/bin/python -c "import json;r=json.load(open('$d/my_run/results.json'));assert len(r)==4 and all(x['gap_bytes']==0 for x in r) and len({x['tokens'] for x in r})==1" \
  && grep -qi 'peak' $d/my_run/results.md && grep -q 'max_memory_allocated' $d/my_run/cuda_plan.md && grep -q 'flock' $d/my_run/cuda_plan.md \
  && test "$(wc -w < $d/my_run/abstract.md)" -ge 120 \
  && grep -Eqi '^Prediction score[^:]*: *(hit|near|miss)' $d/log.md && echo ok
```

### 🗣 Speak: explain it out loud

Record a two-minute explanation of **your** measurement, filling this skeleton: **claim**: "at a fixed 256 tokens, raising context from 16 to 128 raised saved activation storage by ___% in this model, and the formula predicted every row to the byte." **Why**: each query's attention row holds one entry per earlier position, so per-token storage grows with context even when the token count does not. **Evidence**: your four rows and their consecutive differences. **Caveat**: CPU, fp32, explicit attention matrices; saved storage, not peak.

**Whiteboard, from memory:** draw forward lifetimes and backward consumption for one attention matrix, then show which lifetime checkpointing removes. Redraw it tomorrow and a week later; keep a prompt/answer card for the spaced-practice deck.

**Write your own 150-word abstract** (130–170 words) in `work/chapters/ch22/my_run/abstract.md` from your rows. The author's paper-voice abstract below shows the structure; use it for structure, not text:

We measured saved activation storage in the chapter’s lab GPT while keeping the number of input tokens fixed. The model used two layers, width 64, fp32 arithmetic and explicit attention matrices. Increasing context from 16 to 128 while reducing batch size from 16 to two raised saved storage from 3,196,420 to 4,146,180 bytes. Intermediate contexts of 32 and 64 required 3,329,028 and 3,597,316 bytes. Every measured count matched the chapter’s formula exactly. The result shows that a fixed token budget does not fix activation storage: attention rows retain more keys per query as context grows. These counts exclude model state and do not measure allocator or device peak memory. They validate this CPU implementation’s accounting, not a Spark capacity forecast. A backend-specific peak-memory rehearsal is required before using the calculation to select a GPU batch. The measurement boundary should remain explicit whenever these results are used to plan larger experiments.

- “Why can the measured formula match while a process still uses more memory?” *Weights, optimizer state, temporary workspaces, Python and the allocator are outside this saved-storage count.*
- “Can these bytes establish a safe Spark batch size?” *No. The device, precision, backend and peak-lifetime measurement must match the intended run.*

**The senior-researcher follow-up question:** “Which terms of your formula would disappear with a fused attention kernel such as FlashAttention, and what would your fixed-token sweep look like then?” *A good answer names the $H\cdot T$ attention-row term and the $L T^2$ mask term: a fused kernel recomputes the rows in backward and keeps only a small per-row statistic, so per-token storage becomes nearly independent of context and the sweep goes almost flat. It then says how to test that (measure CUDA peak with SDPA's flash backend on the same four shapes, Chapter 32 §32.8), rather than assuming it (Chapter 25 explains the recomputation).*

### 📓 Act: the researcher's log

Use [the research-log template](../code/research/research_log_template.md) in `work/chapters/ch22/log.md`: date/timezone; question above; prediction (direction and your hand-computed bytes) recorded before execution; setup (command, hashes, shapes); result linked to raw rows; surprise; prediction score; decision; next test, cost ceiling and stopping rule. Separate your observation from its explanation.

**Score the prediction** you wrote in 🧠 and your hand computation. Keep the template's `Prediction score` line and start the answer with one word: **hit** if you predicted growth with context *and* your hand-computed $(2,128)$ bytes equal the measured row; **near** if the direction was right but your arithmetic was off (say which term you mis-sized); **miss** if you predicted that equal tokens would mean equal storage. Add one sentence on why.

Open questions (real ones; the chapter does not settle them):

- [Which saved tensors disappear with tiled attention?](../paper/explainers/dao_flashattention_2205.14135.md)
- [How does saved storage relate to measured CUDA peak?](32_profiling_and_optimization.md)
- [At what context length does recomputation (checkpointing) cost more time than the memory it saves is worth?](../paper/explainers/chen_activation_checkpointing_1604.06174.md)

**Submit for critique:** render the fixed prompt with your files, then paste it into Claude or Codex with [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md LOG_ENTRY=work/chapters/ch22/log.md ABSTRACT=work/chapters/ch22/my_run/abstract.md RESULTS=work/chapters/ch22/my_run/results.md RAW=work/chapters/ch22/my_run/raw.txt > work/chapters/ch22/critique_prompt.txt
```

Ask for evidence-based scores, not praise ([critique_prompt.md](../code/research/critique_prompt.md) explains the protocol); keep the critique and a three-line response (agree / disagree with evidence / next step) in `work/chapters/ch22/log.md`, following [MENTOR.md](../MENTOR.md). At the weekly review, put this artefact in the portfolio index; at the monthly review, use it as evidence for your skills self-score.

## ✅ Check yourself

1. How much persistent state does fp32-parameter bf16 autocast AdamW need for a 7B model? *(4 B weights + 4 B gradients + 4 B first moment + 4 B second moment = 16 B/parameter, or 112 GB, before casts, activations and workspaces. That is not established to fit the Spark’s usable pool; see Chapter 28 §28.12.)*
2. How big is the KV cache of a model with $L=32$, $H_{kv}=8$, $D_k=128$ in bf16 for a batch of 4 sequences of 32K tokens? *($2\cdot32\cdot8\cdot128 = 65{,}536$ numbers = 128 KB per token; $4\times32{,}768\times131{,}072$ B = 17.2 GB (16 GiB).)*
3. A training step of the lab GPT at $B=32$, $T=128$ saved 322.9 MB. Without changing the batch, what does $T=256$, $B=16$ save, and why is it more? *($BT$ is unchanged, so only the $4LHT$ bytes per token of softmax rows (and the $LT^2$ mask bytes) grow: per token from 78.8 KB to about 91.3 KB (block B's $T=256$ rows), i.e. about 374 MB. The attention rows are quadratic per sequence.)*
4. How can you reduce the 100M configuration’s peak memory? *(Reduce micro-batch and accumulate, checkpoint activations, or use SDPA. Measure each backend: Chapter 32 §32.8 records about 99 GB at B64 naive attention and 69.7 GB at B128 SDPA. The old 118-GB CPU-factor forecast is not a CUDA measurement.)*
5. Four micro-batches with `(loss/4).backward()` each, then one `clip_grad_norm_` and one `opt.step()`: is the update identical to one batch of 4× the size? What if you clip after each micro-batch? *(Identical, by linearity of the gradient of a mean (block F: $2.8\cdot10^{-17}$ in float64). Clipping each micro-batch scales the pieces by different factors and changes the direction, not just the norm: 0.254 instead of 0.5 in block F.)*
6. With 64 ranks and a 70B model's bf16 gradients, how many bytes does each rank send per step in a ring all-reduce? *($S = 138$ GB; $2(n-1)/n \cdot S = 2\cdot63/64\cdot138 = 272$ GB per rank, regardless of how many more ranks you add.)*
7. Why does `torch.compile` recompile when you run `generate()` with a KV cache, and what is the fix? *(The input and cache shapes change every token, and a compiled graph is specialized to its shapes; mark the sequence dimension dynamic (`dynamic=True`; the default `dynamic=None` reaches a dynamic kernel after one recompile, when no operation forces specialization) or pre-allocate a fixed-size cache and index into it.)*
8. At the canonical 262 GB/s read bandwidth, what is the batch-1 ceiling for a 13B bf16 model, and for int8 weights? *(26 GB/token gives about 10.1 tok/s; 13 GB/token gives about 20.2 tok/s. These ignore cache/overhead. Quantized-model quality must be measured; the toy result does not guarantee it.)*

## Sources

All URLs were opened on 2026-12-08; the sentence or table behind each claim is recorded in the evidence file (local/historical artifact omitted). Library behaviour was also confirmed by running PyTorch 2.15.0 on the laptop where the evidence file says so. The chapter's own measurements (`[run here]`, the Spark and Brev numbers) are not external claims and are not listed.

**Primary sources**

1. NVIDIA, *DGX Spark* product page, <https://www.nvidia.com/en-us/products/workstations/dgx-spark/>: GB10 Grace Blackwell superchip, 20-core Arm CPU, 128 GB LPDDR5x unified memory, 273 GB/s, “Up to 1 PFLOP FP4” with the sparsity footnote (§22.1). NVIDIA, *Connect Multiple DGX Sparks for Distributed Workloads*, <https://build.nvidia.com/spark/connect-two-sparks>: QSFP cabling of two or more Sparks (§22.9).
2. NVIDIA, *H100 GPU* product page, <https://www.nvidia.com/en-us/data-center/h100/>: H100 SXM with 80 GB, 3.35 TB/s memory bandwidth (12.3 times the Spark's 273 GB/s) and NVLink at 900 GB/s (§22.1, §22.9).
3. PyTorch wheel index for CUDA 13.0, <https://download.pytorch.org/whl/cu130/torch/>: the first `+cu130` `aarch64` wheels are torch 2.9.0 (§22.1).
4. *PyTorch 2.15 documentation*, PyTorch Foundation: [torch.compile](https://docs.pytorch.org/docs/2.15/generated/torch.compile.html) (TorchDynamo, `inductor` as the default backend, the three settings of `dynamic`; §22.8, Check yourself 7); [torch.compiler](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/torch.compiler.html) (TorchInductor uses Triton on GPUs; §22.8); [torch.utils.checkpoint](https://docs.pytorch.org/docs/2.15/checkpoint.html) (trades compute for memory, recomputes in backward, pass `use_reentrant` explicitly; §22.6); [Distributed Data Parallel notes](https://docs.pytorch.org/docs/2.15/notes/ddp.html) (one hook per parameter, gradient buckets, asynchronous all-reduce per bucket, averaged gradients written to `.grad`; §22.9); [torchrun](https://docs.pytorch.org/docs/2.15/elastic/run.html) (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`; §22.9); [torch.distributed](https://docs.pytorch.org/docs/2.15/distributed.html) (NCCL for CUDA GPUs, Gloo for CPU; §22.9); [fully_shard](https://docs.pytorch.org/docs/2.15/distributed.fsdp.fully_shard.html) (FSDP2: sharded `DTensor` parameters, all-gather before forward and backward, reduce-scatter of gradients, apply to each layer before the root; §22.10); [torch.utils.data](https://docs.pytorch.org/docs/2.15/data.html) (`DistributedSampler`; §22.9); [automatic mixed precision](https://docs.pytorch.org/docs/2.15/amp.html) (op-specific dtypes; norms, softmax and cross-entropy stay in float32 under CUDA autocast; §22.1–22.3); [autograd](https://docs.pytorch.org/docs/2.15/autograd.html) (`saved_tensors_hooks`; §22.3); [torch.use_deterministic_algorithms](https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html) and [Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html) (CPU and GPU results may differ; deterministic operations are often slower; §22.1); [scaled_dot_product_attention](https://docs.pytorch.org/docs/2.15/generated/torch.nn.functional.scaled_dot_product_attention.html) (may call a FlashAttention-2 kernel on CUDA; §22.3, 🗣).
5. T. Chen, B. Xu, C. Zhang and C. Guestrin, “Training Deep Nets with Sublinear Memory Cost”, 2016, <https://arxiv.org/abs/1604.06174>: trading computation for memory at “the computational cost of an extra forward pass per mini-batch” (🧠, §22.6).
6. A. Vaswani and colleagues, “Attention Is All You Need”, 2017, <https://arxiv.org/abs/1706.03762>: 8 P100 GPUs, 0.4 s per step, 100,000 steps or 12 hours for the base model, 3.5 days for the big one, 9.5 TFLOPS for a P100, training cost $3.3\cdot10^{18}$ and $2.3\cdot10^{19}$ FLOPs in Table 2 (§22.5, §22.12).
7. J. Kaplan, S. McCandlish and colleagues, “Scaling Laws for Neural Language Models”, 2020, <https://arxiv.org/abs/2001.08361>: $C \approx 6NBS$ and the forward count $2N + 2n_\text{layer}n_\text{ctx}d_\text{model}$ per token (§22.5). The paper's context term is half this chapter's $4LTd$, which counts both $QK^\top$ and $AV$ over the full $T\times T$ matrix, as the lab implementation computes them.
8. J. Hoffmann and colleagues, “Training Compute-Optimal Large Language Models”, 2022, <https://arxiv.org/abs/2203.15556>: parameters and tokens scaled in equal proportions; Table 3 pairs 1 billion parameters with 20.2 billion tokens (the “20 tokens/param” column of §22.5).
9. A. Chowdhery and colleagues, “PaLM: Scaling Language Modeling with Pathways”, 2022, <https://arxiv.org/abs/2204.02311>: the definition of model FLOPs utilization, which excludes rematerialization, and Table 3's 21.3 %, 30.2 %, 32.5 % and 46.2 % (§22.5).
10. S. Narang, P. Micikevicius and colleagues, “Mixed Precision Training”, ICLR 2018, <https://arxiv.org/abs/1710.03740>: the FP32 master copy of the weights and loss scaling (§22.2).
11. T. Dao, D. Y. Fu, S. Ermon, A. Rudra and C. Ré, “FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness”, 2022, <https://arxiv.org/abs/2205.14135>: tiling avoids materializing the $N\times N$ attention matrix; backward recomputes it from the output and the softmax normalization statistics (§22.3, 🗣, 📓).
12. A. Sergeev and M. Del Balso, “Horovod: fast and easy distributed deep learning in TensorFlow”, 2018, <https://arxiv.org/abs/1802.05799>: ring all-reduce, each of $N$ nodes communicating $2(N-1)$ times, the first $N-1$ adding and the second $N-1$ replacing (§22.9). It credits Patarasuk and Yuan for the bandwidth-optimality result; that paper was not opened.
13. S. Li and colleagues, “PyTorch Distributed: Experiences on Accelerating Data Parallel Training”, 2020, <https://arxiv.org/abs/2006.15704>: gradient bucketing and overlapping communication with backward in DDP (§22.9).
14. S. Rajbhandari, J. Rasley, O. Ruwase and Y. He, “ZeRO: Memory Optimizations Toward Training Trillion Parameter Models”, 2019, <https://arxiv.org/abs/1910.02054>: the three stages (optimizer state, then gradients, then parameters), $16\Psi$ bytes of model state for mixed-precision Adam, and 1.5 times the communication volume of data parallelism for stage 3 (§22.10). The paper splits the 16 bytes as 2 + 2 + 12 (fp16 weights and gradients, fp32 copies and moments); this chapter's fp32-parameter recipe splits them 4 + 4 + 8, so “8 of the 16 bytes” is this chapter's accounting, not the paper's.
15. M. Shoeybi and colleagues, “Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism”, 2019, <https://arxiv.org/abs/1909.08053>, and D. Narayanan and colleagues, “Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM”, 2021, <https://arxiv.org/abs/2104.04473>: first FFN matrix split by columns and the second by rows, attention split by heads, two all-reduces forward and two backward per layer; tensor parallelism up to the number of GPUs in a server, pipeline parallelism across servers; bubble fraction $(p-1)/m$ of the ideal time; the 1F1B schedule; 52 % of theoretical peak per A100 (§22.10).
16. Y. Huang and colleagues, “GPipe: Easy Scaling with Micro-Batch Pipeline Parallelism”, 2018, <https://arxiv.org/abs/1811.06965>: bubble overhead $O\big(\frac{K-1}{M+K-1}\big)$, negligible when $M \ge 4K$ (§22.10).
17. S. Rajbhandari and colleagues, “DeepSpeed-MoE: Advancing Mixture-of-Experts Inference and Training to Power Next-Generation AI Scale”, 2022, <https://arxiv.org/abs/2201.05596>: “Expert parallelism requires all-to-all communication between all expert parallel devices” (§22.10).
18. H. Touvron and colleagues, “Llama 2: Open Foundation and Fine-Tuned Chat Models”, 2023, <https://arxiv.org/abs/2307.09288>: grouped-query attention in the 34B and 70B models (§22.2, §22.4). Hugging Face model metadata for [Llama-2-7b-hf](https://huggingface.co/api/models/meta-llama/Llama-2-7b-hf) and [Llama-2-70b-hf](https://huggingface.co/api/models/meta-llama/Llama-2-70b-hf): 6,738,415,616 and 68,976,648,192 half-precision parameters (§22.2). [GPT-2 configuration](https://huggingface.co/openai-community/gpt2/raw/main/config.json): vocabulary 50,257 (§22.12).
19. J. Ainslie and colleagues, “GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints”, 2023, <https://arxiv.org/abs/2305.13245>: fewer key and value heads to cut the memory-bandwidth cost of decoding (§22.4).
20. G.-I. Yu, J. S. Jeong, G.-W. Kim, S. Kim and B.-G. Chun, “Orca: A Distributed Serving System for Transformer-Based Generative Models”, OSDI 2022, <https://www.usenix.org/conference/osdi22/presentation/yu>: iteration-level scheduling, the mechanism this chapter calls continuous batching (§22.11).
21. W. Kwon and colleagues, “Efficient Memory Management for Large Language Model Serving with PagedAttention”, 2023, <https://arxiv.org/abs/2309.06180>: KV cache in fixed-size blocks inspired by virtual memory and paging, block size 16 in practice, shared prefixes (§22.11).
22. Y. Leviathan, M. Kalman and Y. Matias, “Fast Inference from Transformers via Speculative Decoding”, 2022, <https://arxiv.org/abs/2211.17192>, and C. Chen and colleagues, “Accelerating Large Language Model Decoding with Speculative Sampling”, 2023, <https://arxiv.org/abs/2302.01318>: the draft-then-score scheme and the acceptance rule that preserves the target distribution (§22.11).
23. E. Frantar, S. Ashkboos, T. Hoefler and D. Alistarh, “GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers”, ICLR 2023, <https://arxiv.org/abs/2210.17323>: column-by-column quantization with inverse-Hessian updates of the remaining weights, 128 calibration segments, optional grouping at 1024 or 128 (§22.11).
24. J. Lin and colleagues, “AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration”, 2023, <https://arxiv.org/abs/2306.00978>: salient channels found from activation magnitude and scaled up before quantization; group size 128 (§22.11).
25. T. Dettmers, A. Pagnoni, A. Holtzman and L. Zettlemoyer, “QLoRA: Efficient Finetuning of Quantized LLMs”, 2023, <https://arxiv.org/abs/2305.14314>: 4-bit storage with BFloat16 computation, a 65B model fine-tuned within 48 GB (§22.11, §22.12). E. Hu and colleagues, “LoRA: Low-Rank Adaptation of Large Language Models”, 2021, <https://arxiv.org/abs/2106.09685>: frozen base weights plus trainable low-rank matrices (§22.12).

**Secondary sources to expand with**

These were opened as the program's local explainers, not as the papers themselves.

- The program's own explainers under `paper/explainers/` for the papers above ([ZeRO](../paper/explainers/rajbhandari_zero_1910.02054.md), [Megatron-LM](../paper/explainers/shoeybi_megatron_lm_1909.08053.md), [GPipe](../paper/explainers/huang_gpipe_1811.06965.md), [PaLM](../paper/explainers/chowdhery_palm_2204.02311.md), [mixed precision](../paper/explainers/micikevicius_mixed_precision_1710.03740.md)): each walks one paper's argument and numbers.
- R. Pope and colleagues, “Efficiently Scaling Transformer Inference” ([explainer](../paper/explainers/pope_efficiently_scaling_inference_2211.05102.md)): an analytical model of latency against throughput for multi-device decoding, the next step after §22.11.
- S. McCandlish and colleagues, “An Empirical Model of Large-Batch Training” ([explainer](../paper/explainers/mccandlish_gradient_noise_scale_1812.06162.md)), and P. Goyal and colleagues on the linear scaling rule ([explainer](../paper/explainers/goyal_linear_scaling_rule_1706.02677.md)): how to choose the batch size that §22.7 and §22.9 make possible.
- T. Dao, “FlashAttention-2” ([explainer](../paper/explainers/dao_flashattention2_2307.08691.md)): the kernel PyTorch's SDPA calls on CUDA.

**Unverified claims**

- The Llama-2 layer shapes ($d$, $L$, heads, $d_\text{ff}$, $H_{kv}=8$ for 70B; §22.2, §22.4): Meta's `config.json` files are access-gated and returned 401. The published parameter totals were opened and the chapter's formula reproduces both exactly with these shapes; the paper confirms grouped-query attention for 70B but not the group count.
- The 1.33× checkpointing overhead as “what GPU practitioners report” (§22.6): already labelled (unverified here). Chen and colleagues support the one-extra-forward cost; no measured GPU figure was opened.
- The NGC PyTorch container tag format and the advice to take the newest tag (§22.1): ngc.nvidia.com was not opened.
- The “8-bit Adam” row of block A (10 B/param; §22.2): no source was opened for 8-bit optimizers.
- 25 GB/s as “PCIe-class” (§22.9), “GPUs do hundreds of FLOPs per byte of bandwidth” and “hardware with int8/fp8 tensor cores” (§22.11): no vendor page was opened. The second agrees with this program's own Spark measurements (98 TFLOPS over 262 GB/s is about 370).
- “Typically limited to $n \le 8$” for tensor parallelism and the order of preference DDP, FSDP, PP, TP (§22.10): teaching summaries. Narayanan and colleagues support the first for 8-GPU servers and say pipeline communication is cheaper than tensor-parallel all-reduce; they do not rank FSDP.
- “3D parallelism” as a name (§22.10): the Megatron paper calls the combination PTD-P; no source was opened for the other name.
- “That is why it exists” for grouped-query attention (§22.4): Ainslie and colleagues motivate it by memory bandwidth and quality at inference, not by KV-cache size alone.
- Inductor generating C++ for CPU (§22.8): the opened page names Triton for GPUs only; the C++ path is shown by this chapter's own recorded `CppCompileError`.

Next: [Chapter 23: Reproducing the paper: English→German translation end to end →](23_reproducing_the_paper.md)
