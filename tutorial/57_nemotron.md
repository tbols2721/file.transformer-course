# Chapter 57: Nemotron — NVIDIA's open model family, and Nemotron 3.5 Lightning on the DGX Spark

> **Level:** 301, with 401 research exercises. Assumes Chapters 25, 33, 35, 41, 42, 46, and 56; revisit Chapter 22.11 for bandwidth.
> **Goal:** Explain the Nemotron family, reconstruct Lightning's architecture and memory arithmetic from its checkpoint, and qualify a bounded local deployment through functional tests, controlled benchmarks, retrieval, tools, and evaluation.
> **Code:** [`code/nemotron/`](../code/nemotron/README.md); CPU tests in [`test_nemotron.py`](../code/nemotron/test_nemotron.py). Evidence: `runs/57/REPORT.md` (local/historical artifact omitted). · notebook: [notebooks/nb57_nemotron.ipynb](../notebooks/nb57_nemotron.ipynb)

---

A model name is the beginning of an investigation. To understand an actual deployment, follow the chain from the training recipe to the released checkpoint, the runtime's implementation, the request protocol, and the observed answer. A checkpoint can contain tensors the selected inference path never loads. A four-bit file can execute through sixteen-bit arithmetic. A tool call can have correct arguments and still fail because it never terminates. This chapter makes those distinctions concrete on your DGX Spark.

[Chapter 56](56_running_local_llms.md) explains the general serving landscape, process lifecycle, API conventions, and fair timing boundaries. Here we use that foundation for a single family and an inspected deployment. You already established a working recipe in September; its source is preserved under `research_notes/file.redux/file.research/nemotron35-lightning/` (local/historical artifact omitted). This chapter makes independent, bounded measurements with its own scripts. Read the archived validation (local/historical artifact omitted) as evidence from September 25, 2026, rather than as a live status page.

Labels matter throughout. **[from docs]** means a fetched primary source supports the statement. **[run on the Spark]** identifies commands, files, calculations, or responses inspected in this chapter's October 6 session. **[expected] (unverified)** identifies a proposed procedure whose outcome was not measured. Measurements from your September 25 deployment are called the **archived results**. Every [run on the Spark] number is the author's reference run, preserved under `runs/57/`; you rerun the same commands on your Spark with new labels (the 🔬 block in §57.5) and keep your own numbers in `runs/research/reference/ch57/`. A model card's maximum context is not a local capacity measurement, and a successful local smoke is not a benchmark leaderboard.

### 🧠 Think: the question behind this chapter

The research question is whether architectural sparsity and speculative decoding reduce *delivered* latency on a memory-constrained workstation without breaking the request behaviors we need. You asked it as a deployment question; the [speculative-decoding explainer](../paper/explainers/leviathan_speculative_decoding_2211.17192.md) explains the underlying proposal-and-verification idea. Ordinary autoregressive decoding generates one target-model step after another. Speculation tries to turn a target pass into several accepted output tokens, while adding draft work and verification bookkeeping.

Does a draft model make a 3B-active hybrid model deliver tokens faster on this machine, and by how much? Predict before you read §57.5. DSpark is Lightning's separately released draft model for speculative decoding; the comparison keeps model, sampler, prompt set, cache condition and concurrency fixed and toggles only the draft.

Prediction: ____ (write it in your log before continuing). Write the ratio of delivered throughput with DSpark to throughput without it (1.0 means no change), and which of the three prompts (explanation, code, planning) will gain most. Separately, predict whether disabling speculation will cure the required-tool loop described in §57.5; that is a different hypothesis and needs a different observation. A numeric ratio can be scored; a direction alone can only be confirmed, so commit to a number and do not retrofit it after seeing the table.

## 57.1 The Nemotron family: a name, several architectures, and released recipes

> **Mental model — a family is a research program, not one network.**
>
> A family name groups related artifacts and engineering goals. Read the full repository identifier, architecture, release date, license, and role before assuming two members can use the same loader or training loop. Do now: distinguish a base language model, an instruction model, a reward model, a draft, and an audio model in the table below.

A **base model** learns a distribution over continuations. An **instruction model** is further trained to respond to requests and conversations. A **reward model** scores candidate responses and can help select or optimize training examples. A **draft model** proposes tokens for a separate target model to verify. These roles can share a family name without sharing an API contract. Our DSpark artifact is a draft, not an alternative chatbot selected from a menu.

The following timeline is an orientation, not a claim that every release supersedes every earlier one. The “4” in Nemotron-4 does not make it newer than Nemotron 3.5. Sizes are publisher designations.

| Period or release | Artifact or branch | What to remember | Fetched evidence |
|---|---|---|---|
| June 2024 | Nemotron-4 340B Base, Instruct, Reward | A large dense language-model and synthetic-data pipeline; generation and scoring are separate roles | [Technical report](https://arxiv.org/html/2406.11704v1), abstract and model/data sections |
| April 2025 report | Nemotron-H | Hybrid Mamba-2, attention, and feed-forward layers; reported 8B and 47B/56B branches | [Nemotron-H report](https://arxiv.org/html/2504.03624v1), §2.1 |
| December 15, 2025 | Nemotron 3 Nano | Hybrid MoE language model; 30B-A3B naming, with more precise counts in its report | [Nano model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16), release and architecture sections |
| March 11, 2026 | Nemotron 3 Super | 120B-A12B branch using LatentMoE and multi-token prediction (MTP) | [Super model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16) and [technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Super-Technical-Report.pdf) |
| June 2026 report | Nemotron 3 Ultra | 550B-A55B branch for datacenter-scale work, not this chapter's workstation target | [Ultra report](https://arxiv.org/html/2606.15007v1) and [recipe repository](https://github.com/NVIDIA-NeMo/Nemotron) |
| April 28, 2026 | Nemotron 3 Nano Omni | Multimodal branch accepting text and media; text-server validation does not validate media paths | [Omni card](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning) |
| August 11, 2026 | Nemotron 3.5 Lightning 30B-A3B | Text hybrid MoE, reasoning and tools; target plus optional speculative artifacts | [Pinned Lightning card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/blob/bee7596271d1495f6992ae224aefde4410e816b8/README.md) |
| Separate speech branch | Nemotron Speech streaming English 0.6B | Speech recognition; the task, input representation, and runtime differ from text generation | [Speech card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) |

[from docs] Nemotron-4's synthetic-data role is especially instructive. A strong generator produces candidate demonstrations; a reward model helps filter them; a smaller learner trains on the resulting dataset. This makes an expensive model useful even when it never serves the end user's interactive request. The [Nemotron-4 report](https://arxiv.org/html/2406.11704v1) describes the released model roles and synthetic-data alignment approach. Link that process to [Chapter 24](24_post_training.md): model-generated demonstrations still require quality control, and a reward score is a training signal rather than ground truth.

Nemotron-H changes the sequence-processing architecture. Most layers need not perform unrestricted self-attention over all previous tokens. A recurrent state-space component carries a compressed state, while selected attention layers retain content-addressed access to token representations. The [H report §2.1](https://arxiv.org/html/2504.03624v1#S2.SS1) describes its interleaving of Mamba-2, attention, and feed-forward layers. This is the conceptual bridge to Lightning, but do not transplant the H report's layer percentages into Lightning: our checkpoint has its own explicit layer map.

Nemotron 3 adds another axis: sparse expert computation. The [family white paper](https://arxiv.org/html/2512.20856v1) presents Nano, Super, and Ultra as related operating points. The [Nano report](https://arxiv.org/html/2512.20848v1) describes its training and evaluation. Super and Ultra introduce their own design choices, including LatentMoE in their published descriptions. Lightning's local config has `moe_latent_size: null`; that observation prevents us from casually assigning every family feature to this artifact. The config and implementation, not family terminology, answer the architectural question.

**Open weights, open data, and open recipe are three separate deliverables.** Weights let you run the learned function. Released datasets let you inspect at least the published portion of the training material. Recipes expose the procedures, configuration, and code needed to attempt training or adaptation. None alone proves that another organization can reproduce every reported score at the same cost. Exact data versions, filters, deduplication, mixture schedules, random seeds, hardware, and evaluation settings all matter.

[from docs] The [NVIDIA-NeMo Nemotron repository](https://github.com/NVIDIA-NeMo/Nemotron) supplies model-specific training guides, data references, and usage cookbooks. It distinguishes reusable steps from complete recipes. Read a recipe as an executable specification to audit: what enters each stage, what exits it, which checkpoint is selected, and which metric justifies that choice. The public [Lightning training guide](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/docs/nemotron/lightning35/README.md) is more useful for that purpose than a marketing throughput chart.

For Lightning, the published training story connects pretraining, continued training of MTP components, supervised instruction training, reinforcement learning, and deployment quantization. Pretraining learns broad prediction; SFT establishes conversation and task behavior; reinforcement learning rewards successful completions in environments; quantization selects a deployable numerical representation. Read [Chapter 43](43_rl_for_post_training.md) before interpreting GRPO as a magical reasoning switch. Its grouped comparisons, reward design, and rollout distribution remain central. The [Lightning recipe](https://docs.nvidia.com/nemotron/nightly/nemotron/lightning35/pretrain.html) is documentation, not a training run performed in this chapter.

[from docs] The pinned card's training-methodology section describes NVFP4 pretraining, MTP continuation, synthetic SFT, multi-environment GRPO using NeMo RL/Gym, and ModelOpt post-training quantization. It names a Four Over Six calibration recipe for expert weights, with higher-precision treatment elsewhere. The separately fetched [current training guide](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/docs/nemotron/lightning35/README.md) additionally describes quantization-aware distillation after PTQ. That newer recipe detail is not silently promoted into a verified history of our pinned bytes. A reproducibility study would pin the recipe commit and trace its export to the exact model revision.

To audit the open-data claim, follow each mixture component to its dataset card. Ask whether the release contains raw documents, filtered records, synthetic rewrites, or only a description; whether examples repeat across stages; and whether evaluation contamination checks are published. Downloading the checkpoint does not reproduce its training. The [Nemotron repository's data tables](https://github.com/NVIDIA-NeMo/Nemotron) expose separate dataset agreements; openness does not collapse those agreements into the model's license.

Licensing also follows artifacts rather than the family logo. The pinned Lightning and DSpark cards identify **OpenMDW-1.1**. Nano and Super cards identify the **NVIDIA Nemotron Open Model License**; the fetched Omni card names a different NVIDIA agreement. The Nemotron code repository carries its own software license, while datasets can have distinct terms. Record these names beside the exact revisions. Read the actual [OpenMDW-1.1 text](https://raw.githubusercontent.com/OpenMDW/OpenMDW/refs/heads/main/1.1/LICENSE.OpenMDW-1.1) and the license linked by each other card before redistribution; a permissive runtime does not relicense model assets. This chapter records provenance, not legal advice or a claim that all family assets have identical permissions.

For the remaining branches, the [Nemotron-4 report](https://arxiv.org/html/2406.11704v1) identifies the NVIDIA Open Model License Agreement; the fetched [Ultra card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) identifies OpenMDW-1.1, and the [speech card](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b) identifies NVIDIA Open Model License terms. We did not verify the exact weight-license text for the original Nemotron-H artifacts: **(unverified)**. A report's publication license is not the weights' license.

How should you compare this family with Qwen, Llama, or DeepSeek? Compare a specified task and deployment: a dense model reads more parameters per output step, a hybrid grows less attention cache, a larger dense model may still answer better, and speculation changes latency, not quality. Your archived local comparison (local/historical artifact omitted) measured different complete deployments and explicitly did not isolate model family, quantization, or answer quality. Keep that discipline.

The family makes NVFP4 part of a Blackwell-oriented engineering strategy: compress weights and, where supported, exploit low-precision arithmetic. However, **format, hardware capability, and selected kernel are independent facts**. The [Lightning card's hardware table](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4/blob/bee7596271d1495f6992ae224aefde4410e816b8/README.md) explicitly selects Marlin W4A16 for GB10. Our chapter studies that operating point. A different Blackwell system's native FP4 result cannot be pasted into the Spark row.

## 57.2 Reconstructing Lightning from the checkpoint

> **Mental model — resident capacity versus exercised computation.**
>
> The full expert library occupies memory. The router chooses a smaller set for each token. Mamba carries compressed sequential state; attention retains selected layers' token history. Do now: keep three columns in your notebook—stored tensors, active operations, and persistent request state.

### The inspected configuration

[run on the Spark] The main directory contains **70 repository files totaling 21,583,785,438 bytes**, excluding local Hugging Face cache metadata. The draft contains **6 files totaling 1,349,077,895 bytes**. Decimal GB and binary GiB are different units; retain byte counts in machine-readable results. The revision pins are:

```text
target bee7596271d1495f6992ae224aefde4410e816b8
draft  8a0177116d138011e63103110f136ec0ca09ebbf
image  sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967
```

Reproduce the inspection without loading tensors or initializing CUDA:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/nemotron/inspect_checkpoint.py
```

The script reads each safetensors header, checks that the index maps every named tensor to the correct shard, and sums payload offsets. It writes `work/chapters/ch57/checkpoint.json` (the reference output is `runs/57/checkpoint.json` (local/historical artifact omitted)) and prints a summary, including each model's quantization as declared by its config files and as inferred from tensor dtypes. Reading metadata is deliberately separate from running an inference engine. A header/index agreement establishes internal structural consistency; it is not a fresh remote checksum audit of every payload byte.

| Local config field | Observed value | Interpretation |
|---|---:|---|
| `architectures` | `NemotronHForCausalLM` | Loader class, not a promise that all Nemotron-H variants share these dimensions |
| `hidden_size` | 2688 | Residual-stream width, $d$ |
| `num_hidden_layers` | 52 | Entries in the heterogeneous layer list |
| `layers_block_type` counts | 23 Mamba, 23 MoE, 6 attention | Three distinct kinds of block |
| `n_routed_experts` / `num_experts_per_tok` | 128 / 6 | Available and selected routed experts per MoE layer |
| `moe_intermediate_size` | 1856 | Width inside each routed expert |
| Shared expert intermediate width | 3712 | A shared branch used alongside routed experts |
| `mlp_hidden_act` | `relu2` | Squared ReLU, not a gated SwiGLU FFN |
| Query heads / KV heads / head width | 32 / 2 / 128 | Grouped-query attention dimensions |
| Mamba heads / head width / state size | 64 / 64 / 128 | Recurrent-state dimensions |
| Mamba groups / convolution kernel | 8 / 4 | State grouping and short convolution width |
| Vocabulary | 131072 | Token IDs, not natural-language words |
| `max_position_embeddings` | 1048576 | Configured architectural limit, not today's tested prompt length |
| `tie_word_embeddings` | false | Input embedding and output head have separate tensors |
| `mamba_ssm_cache_dtype` | `float32` | Recurrent-state precision requested by the model config |
| `moe_latent_size` | null | Do not assume a latent projection from other family members |

Here is the entire layer map, grouped by kind. Indices are zero-based, so the last block is index 51. A Mamba block and an adjacent MoE block are separate list entries; calling every entry a conventional “attention plus FFN Transformer layer” would produce the wrong accounting.

| Kind | Zero-based indices |
|---|---|
| Mamba | 0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50 |
| Attention | 5, 12, 19, 26, 33, 42 |
| MoE | 1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51 |

### What 30B total and 3B active mean

An MoE layer applies a learned router to a token's hidden vector. The router scores experts, selects a small subset, and combines their outputs with routing weights. A shared expert branch runs alongside them. See [Chapter 35's MoE discussion](35_reasoning_agents_rag_moe.md) and the [sparsely gated MoE explainer](../paper/explainers/shazeer_sparsely_gated_moe_1701.06538.md). “Active” refers to the subset used for a token under an accounting convention. It is not the size of a separately downloadable dense model.

For this ReLU-squared expert, the main transformation is an up projection, an elementwise activation, and a down projection. Ignoring biases, its parameter count is $df+fd=2df$. Contrast this with a gated FFN's additional matrix. Substituting this checkpoint's dimensions gives the following reproducible calculation:

$$
P_{\text{routed}}=L_{\text{MoE}}E(2df)
=23\cdot128\cdot2\cdot2688\cdot1856
=29{,}374{,}808{,}064.
$$

The selected routed-expert matrix count per token is the same expression with $E$ replaced by $k=6$:

$$
P_{\text{selected routed}}=23\cdot6\cdot2\cdot2688\cdot1856
=1{,}376{,}944{,}128.
$$

These are matrix counts, not measured FLOPs or memory transfers. Both numbers come from the inspector's arithmetic function and agree with the reconstructed routed weights in the safetensors headers. The router itself, shared branch, sequence layers, output projection, and normalizations add work. On different tokens, different experts are selected. Unless the serving system explicitly implements expert offload, all their weights remain resident.

The shared matrices contribute $23\cdot2\cdot2688\cdot3712=458{,}981{,}376$. Attention uses query and output projections with a projected width of $32\cdot128$, plus key and value projections with width $2\cdot128$. Notice that projected query width need not equal residual width. Its matrix count is

$$
P_{\text{attention}}=6\cdot2\cdot2688\cdot128\cdot(32+2)
=140{,}378{,}112.
$$

The separate input embedding and output head together contain $2\cdot131072\cdot2688=704{,}643{,}072$ logical scalar weights. “Logical” matters: a packed four-bit weight tensor stores two values per byte, whereas its header's byte-shaped dimensions describe the packed representation. The inspector expands packed `U8` weight counts accordingly; it does not count quantization scales as ordinary learned projection weights.

[run on the Spark] The resulting breakdown is:

| Group | Reconstructed scalar weights/biases |
|---|---:|
| Routed experts | 29,374,808,064 |
| Shared experts | 458,981,376 |
| Mamba blocks, including their small parameters | 891,132,608 |
| Attention blocks, including norms | 140,394,240 |
| Other MoE weights/norms | 7,975,296 |
| Input embedding | 352,321,536 |
| Output head | 352,321,536 |
| Final normalization | 2,688 |
| Additional MTP tensors in the checkpoint | 1,335,325,824 |
| Count under this explicit convention | 32,913,263,168 |

Now the name can be checked. Without MTP the total is 32,913,263,168 − 1,335,325,824 = **31,577,937,344** (≈31.6B, the “30B”). Per token, sum what one token touches: selected routed 1,376,944,128 + shared 458,981,376 + Mamba 891,132,608 + attention 140,394,240 + other MoE 7,975,296 + output head 352,321,536 + final norm 2,688 = **3,227,751,872** (≈3.2B, the “A3B”), or 3,580,073,408 if you also count the embedding row lookup. Reproduce it from the saved breakdown:

```bash
.venv/bin/python -c "import json; g=json.load(open('work/chapters/ch57/checkpoint.json'))['target']['logical_parameters_by_group']; print(sum(g.values())-g['mtp'], 1376944128+sum(g[k] for k in ('shared_experts','mamba','attention','moe','head','other')))"
```

The breakdown is intentionally not forced to equal the rounded product name. The count excludes quantization scales and router correction buffers; it includes MTP weights stored in the target repository. The [vLLM target loader](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/model_executor/models/nemotron_h.py) skips the `mtp` prefix on the ordinary target path. DSpark is a separate draft loaded from `/draft`. Counting repository tensors, target parameters, active matrices, and loaded allocations are different operations. State which you performed before arguing that a model is “really” a particular size.

The index offers a second check: all **18,487 target tensors** map to the observed shards, and their payload lengths sum to **21,559,589,596 bytes**, exactly the index's `metadata.total_size`. That value counts stored tensor payload, including scales and MTP tensors; JSON, tokenizer assets, and safetensors headers explain why repository size differs. Quantization makes parameter count an especially poor substitute for file-size measurement.

### What Mamba preserves, and what attention still does

A state-space layer updates a finite state as tokens arrive. In a simplified recurrence, $s_t=A_ts_{t-1}+B_tx_t$, followed by an output derived from $s_t$. The actual Mamba-2 implementation has structured state, input-dependent operations, grouping, convolution, gating, and normalization; the recurrence is a mental model rather than an implementation substitute. [Chapter 25](25_efficient_attention_and_ssms.md) develops the complexity argument, and the [Mamba explainer](../paper/explainers/gu_dao_mamba_2312.00752.md) explains selective sequence modeling.

The useful contrast is storage growth. Attention can retain a key and value for every earlier token and compare the new query with that history. Recurrent state compresses the history into a fixed-shape object for an active sequence. Compression gives a bounded representation; it does not guarantee that every arbitrary earlier fact remains exactly recoverable. Selected attention layers preserve an explicit retrieval-like mechanism within the network. The hybrid exchanges full attention at every layer for a mixture of mechanisms, rather than eliminating the need to remember sequences.

This distinction explains why long context can become cheaper without becoming free. Attention caches still grow with prompt length, prefill still processes every input token, prefix caching stores recurrent checkpoints, and speculation needs extra state. A long input can also fail semantically while fitting perfectly in memory. Our recall test therefore measures both completion and the presence of planted codes, not just whether allocation succeeded.

### DSpark, reasoning, and tool syntax are different layers

[run on the Spark] The draft config names `Qwen3DSparkModel`, with six sliding-attention layers, a sliding window of 1024, hidden width 2688, and auxiliary target-state taps. Its reconstructed count is **967,579,904** logical parameters. The [pinned draft card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark/blob/8a0177116d138011e63103110f136ec0ca09ebbf/README.md) describes a dense GQA drafter intended to assist Lightning rather than serve independently. An implementation class derived from Qwen does not imply that the target's learned weights are a Qwen checkpoint.

Our request pipeline permits three draft tokens. The target verifies proposals; rejected proposals do not become delivered output merely because the draft computed them. Read the [DSpark report](https://arxiv.org/html/2607.05147v1) for its confidence scheduling and semi-autoregressive design, and [Chapter 25's speculative-decoding section](25_efficient_attention_and_ssms.md#2511-speculative-decoding) for the basic acceptance idea. Proposal depth, accepted tokens, target steps, and output tokens need separate counters. Later we take metric differences around the benchmark rather than treating a lifetime average as the result for one prompt.

Reasoning is a request/template behavior. We pass `chat_template_kwargs` with `enable_thinking` true or false. The `nemotron_v3` parser separates generated reasoning from final content. Reasoning consumes output budget and time, and it can exhaust the budget before a final answer appears. A parser cannot make an incorrect thought correct; it organizes the generated stream into fields. The [vLLM reasoning documentation](https://github.com/vllm-project/vllm/blob/v0.27.1/docs/features/reasoning_outputs.md) is the protocol reference.

Tool calling adds another layer. The template presents function definitions, the model emits tool syntax, and `qwen3_coder` parses that syntax into structured calls. The application validates arguments, executes an allowed function, and returns the result with the matching call ID; our examples allow only arithmetic. The [vLLM tool documentation](https://github.com/vllm-project/vllm/blob/v0.27.1/docs/features/tool_calling.md) describes selection modes, but actual termination behavior is a property of this model-template-parser-runtime combination. We test it rather than infer it from an HTTP success code.

## 57.3 Formats and execution on GB10

> **Mental model — storage is a container for numbers; execution is a choice of operations.**
>
> Follow a weight from its serialized bytes through scales, packing, kernel selection, and accumulation. Never infer the arithmetic instruction from the filename. Do now: label each numerical representation in the path `checkpoint → expert kernel → activation → request cache`.

### NVFP4 checkpoint does not mean every tensor is four-bit

NVFP4 represents small floating-point values with scaling information. Quantization maps a higher-precision tensor to a smaller representable set, and scales connect that set to the tensor's original numerical range. A block scale lets different local regions use different ranges. [Chapter 40](40_numerics_and_mixed_precision.md) establishes representation and rounding; [Chapter 41](41_quantization_and_deployment.md) develops the deployment tradeoff. Quantization error is an approximation error, not merely a lossless file compression scheme.

[run on the Spark] The target's quantization configuration has an expert group with four-bit floating weights and group size 16. Its Mamba projection group uses eight-bit floating weights and activation metadata. The input embedding remains BF16, the attention projections are stored entirely in BF16 (280,788,528 bytes for 140,394,240 weights, two bytes each), and the stored MTP branch contains BF16 tensors. The shared experts and the output head are packed NVFP4 like the routed experts. Therefore “multiply all parameters by half a byte” cannot exactly predict this repository's size. Count the representations actually present, including scales, and keep auxiliary tensors in the accounting.

For a small hand-checkable illustration, a block of sixteen four-bit values needs eight bytes for the values alone. A one-byte block scale would make that nine bytes before additional global scales or alignment. That is why a label describing value width is not the same as average bytes per logical weight. This is in fact the checkpoint's expert layout: each block of 16 four-bit values carries one FP8 (E4M3) `weight_scale` byte, and each matrix one extra FP32 `weight_scale_2`, so NVFP4 costs 4.5 bits per weight plus four bytes per matrix.

The local target payload shows the consequence. Routed expert tensors occupy **16,523,353,088 bytes**, including their quantization metadata, although their logical matrix count is **29,374,808,064**. Check it by hand: 29,374,808,064 × 9/16 = 16,523,329,536 bytes, plus 4 bytes × 2 matrices × 128 experts × 23 layers = 23,552 bytes, gives exactly 16,523,353,088. The embedding occupies **704,643,072 bytes**, consistent with BF16 storage for its **352,321,536** weights. The MTP payload occupies **2,670,652,160 bytes**. These are header-derived storage measurements in `checkpoint.json` (local/historical artifact omitted), not profiler estimates. When a loader skips MTP, its live allocation need not equal the repository payload: 20.08 GiB of payload minus 2.49 GiB of MTP leaves 17.59 GiB, close to the **17.86 GiB** the no-DSpark engine reports loading in §57.5.

### Marlin W4A16 and the mixed execution path

[from docs] In `W4A16`, `W4` describes four-bit weight storage and `A16` describes sixteen-bit activation computation for that path. The [vLLM kernel configuration](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/config/kernel.py) identifies Marlin as a weight-only quantization backend. The pinned publisher recipe chooses it for Spark. Conceptually, the kernel unpacks and rescales tiles of weights and uses them with sixteen-bit activations. This does not require materializing the entire model as a permanent BF16 copy. Dequantization can happen close to the tiled matrix computation.

[run on the Spark] The DSpark server log selects Marlin twice: `Using 'MARLIN' NvFp4 MoE backend` for the routed experts (the `--moe-backend marlin` flag) and `Using MarlinNvFp4LinearKernel for NVFP4 GEMM` for the other NVFP4 linear layers (the shared experts and output head). It also warns that the GPU “does not have native support for FP4 computation … Weight-only FP4 compression will be used leveraging the Marlin kernel.” The model is mixed precision. The FP8 Mamba projections use a separate FP8 kernel (`FlashInferFP8ScaledMMLinearKernel`); BF16 attention, normalizations, and recurrent-state updates have their own kernels and dtypes. Calling the whole model “BF16 matmul” would erase those distinctions. Our server log reports BF16 attention query computation with FP8 cache and the selected Marlin backend; it is stronger evidence than recognizing the GPU as Blackwell.

Native FP4 execution would need a GPU instruction path, kernels for GB10's architecture and these matrix shapes, a matching scale/packing contract, and a runtime that selects them; check GB10 directly rather than inferring from GB200 examples. Your archived rebuild notes preserve an older Nano failure where a throughput-oriented FP4 path listed the model but failed on completion: a reason for caution about that exact tuple, not proof that every native path fails. This chapter leaves the qualified Marlin path unchanged. Testing another kernel is a separate experiment, and changing kernel and speculation together would make the difference unattributable.

### KV cache versus Mamba state

Let $T$ be sequence length, $L_A$ attention-layer count, $H_{KV}$ key/value head count, $d_h$ head width, and $b$ stored bytes per scalar. For a single sequence, the unpadded attention cache is

$$
M_{KV}(T)=2L_AH_{KV}d_hTb.
$$

The factor two counts keys and values. Query heads do not appear because queries are not retained as the KV history. Substituting six attention layers, two KV heads, width 128, and one-byte FP8 values gives **3072 bytes per token**. This is a target-model logical minimum, not a prediction of the allocator's complete cache pool. Compare it with the fixed Mamba state below: 48,234,496 / 3072 ≈ 15,701, so the recurrent state equals the FP8 attention history of about 15,700 tokens. Below that length the fixed state is the larger per-sequence term; above it the growing attention history is.

[run on the Spark] The arithmetic helper reports:

```text
fp8_kv_bytes_per_token: 3072
kv_32k_bytes: 100663296
kv_256k_bytes: 805306368
single_sequence_ssm_bytes: 48234496
single_sequence_conv_bytes: 847872
```

Thus the target's unpadded FP8 attention history is **96 MiB at 32,768 tokens** and **768 MiB at 262,144 tokens**. The second context is eight times longer, so this term is eight times larger. This unusually small attention term follows from the inspected number of attention layers and KV heads. It is not a general formula for every 30B model.

For the Mamba recurrent state, the simple one-sequence calculation uses 23 layers, 64 heads, head width 64, state size 128, and four-byte float32 storage:

$$
M_{SSM}=23\cdot64\cdot64\cdot128\cdot4=48{,}234{,}496\ \text{bytes}.
$$

Its shape does not grow by appending an independent state for every input token. The short convolution adds a base history of kernel-width-minus-one positions over the mixed projection channels. Using the inspected group dimensions and BF16 convolution history gives **847,872 bytes**. The [version-matched Mamba shape helper](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/model_executor/layers/mamba/mamba_utils.py) adds speculative slots to the convolution history; our displayed base figure deliberately excludes them.

Do not divide the recurrent state by the current prompt length and advertise the quotient as an intrinsic “bytes per token.” The state is fixed for one continuation, while prefix caching may save many resumable snapshots. `--mamba-cache-mode align` controls where snapshots are retained. Block padding, aligned allocation, draft caches, and speculative bookkeeping add further terms; the [vLLM cache configuration](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/config/cache.py) documents `none`, `all`, and `align`.

### The actual reservation and why large context is plausible

[run on the Spark] The host reports approximately **121 GiB** of unified RAM, and the engine log reports **121.69 GiB** of device-visible memory. The configured utilization is **0.50**. The startup log computes a desired budget of **60.84 GiB**. That setting is a sizing input for vLLM; it is not an operating-system hard memory limit and does not guarantee that every transient allocation stays below an exact half.

Our DSpark startup reports **19.47 GiB** for model loading and warns about cache-group padding. Its accounting line after graph capture reads: 21.72 GiB consumed (weights plus non-PyTorch memory), **1.48 GiB** peak activation, **2.01 GiB** CUDA graphs, and **37.64 GiB** KV cache. These sum to 62.85 GiB, about 2 GiB over the 60.84 GiB target, which is why the same line suggests `--kv-cache-memory=38093626368` (35.48 GiB) “to fit into requested memory.” The host saw the same overshoot: `used` in `free -b` rose from 3,720,515,584 bytes before launch to 72,407,584,768 at readiness, an increase of about 63.97 GiB. We keep the requested 0.50 setting and report this rather than calling 0.50 an enforced quota.

The cache pool is also not 3072 bytes per token. The engine sizes its 37.64 GiB pool as **2,989,598 tokens** with DSpark and 37.59 GiB as **6,443,008 tokens** without it, roughly 13.5 KB and 6.3 KB per token. Interpretation: each pool page also holds Mamba state snapshots (the log sets the attention block to 4240 tokens so an attention page is at least as large as a Mamba page), and DSpark adds its own draft cache.

The capacity story is nevertheless intelligible: 19.47 GiB of resident weights, a 768 MiB logical attention history at 262,144 tokens, and a 46 MiB recurrent state fit easily inside a 60.84 GiB budget. That is why your archived 256K request is plausible; the pool layout and allocator, not this simple sum, set the exact limit.

Bandwidth is a different constraint. [Chapter 22.11](22_scaling_and_systems.md#2211-inference-systems) discusses moving weights for sequential decoding. Sparse activation reduces which experts need computation, but actual traffic depends on layouts, caches, batching, and verification. DSpark can amortize target work over accepted tokens. Avoid estimating throughput by dividing bandwidth by the full checkpoint size, then calling every deviation a hardware bug. That proxy ignores both inactive experts and the changed unit of target work.

## 57.4 The deployment, dissected

> **Mental model — a deployment is an owned lifecycle.**
>
> A launch command allocates resources that outlive the shell command when Docker detaches. Ownership includes readiness, requests, logs, termination, and removal. Do now: find the point where the GPU lock is acquired and the point where cleanup proves the container is gone.

### `common.sh` and `download.sh`: artifact identity

The archived `common.sh` begins with strict shell settings: fail on an unsuccessful simple command, reject unset variables, and propagate pipeline failure. It resolves its own directory, then assigns target repository, target revision, draft repository, draft revision, local directories, image digest, and container name. Keeping these deployment inputs together lets a reviewer see whether a later launch quietly changed the checkpoint or runtime.

Revision pinning means using the immutable repository commit identifier rather than a moving branch name. An image digest serves the analogous role for Docker. A version tag is useful prose but is weaker than a digest for reproduction. The archived script references the same image digest inspected and run here; the live container logs identify vLLM **0.27.1**. Our chapter scripts use a different container name to keep experiment ownership distinct from your everyday launcher (`ch57-nemotron` versus `nemotron35-lightning-local`).

The archived `download.sh` loops over the target and draft. For each, `hf download` receives an explicit repository, revision, and local directory. It removes `HF_TOKEN` from that child environment and disables implicit token use. These public artifacts do not require inheriting a private credential. It bounds download worker concurrency. After a real download, `hf cache verify` checks the pinned repository's checksums and fails on missing files. Dry-run mode deliberately skips that verification stage because the files may not yet exist.

The chapter downloads no weights; it uses the pinned copies already in `~/data/models`. Your archived September run recorded successful checksum verification for all target and draft repository files. In this chapter, local header/index consistency and file inventory were checked anew; that narrower check is not mislabeled as another full checksum pass. Inference sets `HF_HUB_OFFLINE=1`, so a missing required artifact should be diagnosed rather than silently fetched. Offline mode controls the Hugging Face client; it is not a network sandbox for arbitrary programs inside the container.

The launcher mounts `runs/57/cache/` writable. The reference runs seeded it once from your everyday cache (`~/data/runtimes/nemotron35-lightning-cache`; the command is in the [code README](../code/nemotron/README.md)), so chapter runs never write into the cache your everyday launcher uses while still reusing its compiled kernels. Model directories remain read-only mounts. The chapter report records the cache condition, because a warm-cache startup is not a measurement of a first-ever compilation.

### `start.sh`, line by line

Read the archived source launcher (local/historical artifact omitted) next to this table. A shell line continued with a backslash is still part of the same command. Arrays preserve individual arguments; constructing a command string and evaluating it would introduce unnecessary quoting hazards.

| Source line or argument group | Why it exists; what it does not prove |
|---|---|
| `source .../common.sh` | Loads the inspected pins and strict settings into this shell |
| First `case`: `32k` or `256k` | Maps an explicit preset to 32768 or 262144; rejects other spellings |
| Second `case`: `dspark` or `none` | Builds the speculation argument array or leaves it empty |
| `--speculative-config` JSON | Selects `/draft` and three speculative tokens; an empty array disables this draft path |
| Target-index and draft-file checks | Detects obvious missing artifacts before allocating a container; not a complete checksum audit |
| `systemctl --user is-active` guard | Refuses overlap with the named HauhauCS service |
| Qwen container `State.Running` guard | Refuses overlap with the known alternate vLLM deployment |
| Existing Nemotron-container guard | Requires deliberate stop/inspection before reuse, rather than replacing an unknown object |
| `ss -Hltn 'sport = :8020'` | Rejects an occupied endpoint before starting the model |
| `mkdir -p` cache/report directories | Prepares explicit writable state locations |
| `docker run --detach` | Starts a background container; it does not wait for model readiness |
| `--name` and managed label | Gives cleanup a specific identity and ownership marker |
| `--platform linux/arm64` | Matches the Spark host and inspected image architecture |
| `--device nvidia.com/gpu=all` | Requests GPU access through the installed CDI device definition |
| `--shm-size 8g` | Sizes the container's shared-memory filesystem for runtime IPC/workloads; not an immediate eight-gigabyte allocation |
| `--user UID:GID` | Runs with the invoking user's numerical identity, preserving cache ownership |
| `--security-opt no-new-privileges:true` | Prevents execution from gaining additional privileges through mechanisms such as set-user-ID |
| `--publish 127.0.0.1:8020:8000` | Publishes only host loopback; the host endpoint differs from the container port |
| `/model` read-only bind mount | Supplies target files without allowing container writes to them |
| `/draft` read-only bind mount | Supplies the independently pinned drafter |
| `/cache` writable bind mount | Persists compilation artifacts between owned lifecycles |
| `HOME=/tmp` | Gives programs a container-local home rather than the host's home tree |
| `HF_HOME=/cache/huggingface` | Makes Hugging Face cache location explicit |
| `HF_HUB_OFFLINE=1` | Requests offline Hugging Face operation |
| `VLLM_NO_USAGE_STATS=1`, `DO_NOT_TRACK=1` | Disables supported usage-statistics behavior; not a substitute for network controls |
| `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR` | Directs vLLM and Triton compiler caches into the cache mount |
| `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH` | Directs other compilation caches into the same owned storage boundary |
| Pinned image followed by `/model` | Uses the image entrypoint to serve the mounted target, without a remote model lookup |
| `--served-model-name nemotron35-lightning` | Establishes the API identifier clients request |
| `--host 0.0.0.0 --port 8000` | Listens inside the container namespace; host exposure remains governed by the loopback publication |
| `--max-model-len` | Sets the deployment's request ceiling, independently of the model's advertised maximum |
| `--gpu-memory-utilization 0.50` | Sizes the runtime memory budget while leaving host headroom |
| `--max-num-seqs 1` | Restricts active sequence concurrency for this interactive experiment |
| `--max-num-batched-tokens 8192` | Bounds scheduled token work, especially chunked prefill; not total context length |
| `--moe-backend marlin` | Selects the expert execution backend qualified by this recipe |
| `--kv-cache-dtype fp8` | Selects compressed attention-history values; does not change the Mamba state's requested dtype |
| `--enable-prefix-caching` | Permits reuse of matching previously processed prompt prefixes |
| `--mamba-backend flashinfer` | Selects the hybrid state-space implementation |
| `--mamba-cache-mode align` | Selects aligned recurrent-state checkpointing for prefix reuse |
| `--enable-auto-tool-choice` | Enables automatic tool-call handling in supported requests |
| `--tool-call-parser qwen3_coder` | Interprets the model's generated tool syntax |
| `--reasoning-parser nemotron_v3` | Separates reasoning and final output fields |
| `--default-chat-template-kwargs` | Defaults ordinary chat to thinking off |
| `--generation-config auto` | Reads publisher generation defaults, including termination IDs |
| `--override-generation-config` | Overrides temperature/top-p while preserving other publisher defaults |
| `"${spec[@]}"` | Appends either the correctly separated speculation arguments or nothing |
| Final status message | Tells the operator loading has begun; it is not a health result |

[from docs] Flag meanings are checked against the [vLLM 0.27.1 serve reference](https://docs.vllm.ai/en/v0.27.1/cli/serve/), with separate source-backed references for [cache options](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/config/cache.py), [kernel selection](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/config/kernel.py), [speculation](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/config/speculative.py), [tool parsing](https://github.com/vllm-project/vllm/blob/v0.27.1/docs/features/tool_calling.md), and [reasoning parsing](https://github.com/vllm-project/vllm/blob/v0.27.1/docs/features/reasoning_outputs.md). A flag accepted by the CLI can still be inappropriate for another model. The qualified combination matters.

The generalized [chapter launcher](../code/nemotron/start_nemotron.sh) adds a foreground lifecycle around that recipe. It acquires `.gpu.lock`, applies `timeout 600`, uses `--pull never`, verifies the image exists, refuses other compute processes, and installs cleanup traps before starting Docker. It reserves time for cleanup rather than spending the entire deadline on inference. The lab runs as a foreground child while the lock remains held. The label is validated before becoming a directory name, and an existing result directory is rejected to protect earlier evidence.

A critical shell lesson appears in the preflight checks. A shell started without a systemd login session (cron, `sudo -u`, or an automation agent, for example) can lack `XDG_RUNTIME_DIR` and a usable session-bus address; the reference run's first preflight hit exactly this. Treating a failed `systemctl` query as “service inactive” would weaken the guard, so the launcher fails closed. Verify that `/run/user/$(id -u)/bus` exists, then supply that observed environment, as the commands in §57.5 do. Likewise, capture `nvidia-smi` output in a command whose failure terminates the wrapper; an empty substitution caused by a failed query is not evidence of an idle GPU. These fixes address access to the evidence, not the GPU driver or model.

### Health, shutdown, chat, and validation

The archived `health.sh` prints Docker state and image identity, requests `/health`, fetches `/v1/models`, and shows host memory. Together these distinguish a process that exists, a server that responds, and a model identity/context that matches the request. None tests arithmetic, reasoning, tool termination, or long-input semantics. The chapter wrapper saves model-list and memory responses when readiness succeeds, then moves on to functional validation.

The archived `stop.sh` verifies its ownership label before stopping anything. It saves timestamped logs and removes the container while retaining weights, image, and compilation cache. The chapter's own `stop.sh` follows that ownership pattern, writes under the run directory, and uses a shorter stop grace period to fit the bounded lifecycle. Cleanup ends with `docker ps -a`. A successful `docker stop` alone would leave a stopped container object; the removal proof matters because later launch guards intentionally reject stale objects.

The archived `chat.py` implements a small conversation loop without an external SDK. It discovers the served model, streams server-sent events, separates reasoning from content, and retains completed turns. `/clear` clears client history, not the server cache; `/quit` ends the client, not the server. Reasoning goes to stderr, so redirecting stdout captures the answer without mixing the thought stream into it.

Our `nemotron_client.py` makes the same responsibilities reusable. Its SSE parser rejects an error event, a missing finish reason, or a missing `[DONE]` marker. It records first **content** latency rather than the arrival of an empty role event. It recognizes both `reasoning` and `reasoning_content`, retains usage events with empty choice lists, and only updates interactive history after a completed response. An output-limit finish is displayed explicitly.

The archived `validate.py` imported helper code from the neighboring Qwen project and wrote to your everyday data-report directory. The cleaned `validate_nemotron.py` accepts an endpoint and output directory, uses the chapter client, and can run without importing that neighboring deployment. Its supported suite checks exact output, JSON, automatic tools, named tools, a terminated required call, reasoning, and recall. It tests the tool-result return turn rather than stopping after argument generation. The diagnostic required-call probe is saved separately from the supported-operation pass condition.

The validator's checks are intentionally narrow. These checks cannot establish broad model intelligence, but they can falsify the claim that this specific request contract works. CPU fixtures separately test parser and validator mechanics without loading any model.

## 57.5 Run it: a bounded experiment with preserved evidence

> **Mental model — qualification is a stack of claims.**
>
> “The container exists,” “the endpoint is ready,” “the answer is correct,” and “this setting is faster” require different observations. Do now: associate every result below with the smallest claim it actually supports.

### Preflight and startup

[run on the Spark] The active host was `example-gpu-host`, architecture `aarch64`, GPU **NVIDIA GB10**, driver **595.91.07**, with the pinned image present as ARM64. Docker initially listed no containers. Host memory available was approximately **118 GiB**. The GPU compute-process query was empty; the graphics process was not treated as a competing compute job. If `nvidia-smi` fails in one shell (a sandboxed or non-login one) but works in a normal SSH login, the problem is access, not the driver; do not attempt a driver repair.

The commands used the shared project interpreter and bounded launcher:

```bash
cd ~/file.transformer
OMP_NUM_THREADS=4 \
XDG_RUNTIME_DIR=/run/user/1000 \
DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus RUN_ROOT=work/chapters/ch57 \
bash code/nemotron/start_nemotron.sh 32k dspark dspark-01

OMP_NUM_THREADS=4 \
XDG_RUNTIME_DIR=/run/user/1000 \
DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus RUN_ROOT=work/chapters/ch57 \
bash code/nemotron/start_nemotron.sh 32k none none-01
```

The launcher writes to `work/chapters/ch57/runs/<label>/`, so your runs never touch `work/chapters/ch57/`; use a **new label** for each run. The wrapper internally executes `flock .../.gpu.lock timeout ... 600`, so do not wrap it in another acquisition of the same lock. The observed user-bus path applies to this host and UID. On another system, inspect the actual runtime directory instead of copying a UID from this transcript.

[run on the Spark] Lifecycle output:

```text
START 2026-10-06T16:35:54-05:00 mode=dspark context=32768
READY 2026-10-06T16:36:54-05:00 load_seconds=60
STOP 2026-10-06T16:37:49-05:00 elapsed_seconds=115 exit=0

START 2026-10-06T16:41:38-05:00 mode=none context=32768
READY 2026-10-06T16:43:01-05:00 load_seconds=83
STOP 2026-10-06T16:43:41-05:00 elapsed_seconds=123 exit=0
```

Readiness time covers container startup, imports, checkpoint load, profiling, compilation/cache reuse, graph capture, and API readiness. It is not just disk load. The DSpark log reports **12.722128 seconds** for model loading and **0.29 seconds** of compilation inside engine initialization; no-DSpark reports **4.765612 seconds** for model loading and **5.84 seconds** of compilation. Despite loading less model memory, no-DSpark reached readiness later. This is a concrete reason not to predict startup from weight size alone.

The two startups did not get the same cache benefit. DSpark loaded compiled graphs (`Directly load AOT compilation`) and FlashInfer tuning (“0 new, 42 from previous config”) from the copied cache. The no-DSpark run takes a different model-runner path, so it compiled its graph afresh (`saved AOT compiled function`, 5.84 s), re-tuned FP8 GEMMs (“42 new, 0 from previous config”, about 21 s), and profiled CUDA-graph memory (about 13 s). Its engine initialization took 46.97 s versus 21.90 s. Therefore the comparison measures the supported deployment toggle and its runtime consequences, not the isolated arithmetic cost of a draft network. Those artifacts are now in `work/chapters/ch57/cache/`, so your own no-DSpark startup should be faster than 83 s **[expected] (unverified)**. Neither startup required the allowed warm-cache retry after a ten-minute timeout. The first preflight-only attempt did not create a container and consumed no server lifecycle budget.

At readiness, `/v1/models` advertised `nemotron35-lightning` and `max_model_len: 32768`. The host's `MemAvailable` sample for DSpark was **58,253,553,664 bytes**. The engine loaded **19.47 GiB** with DSpark versus **17.86 GiB** without it. These are different measurement categories: host available memory includes the shared operating-system view, while engine logs describe allocations within the serving process. GB10's `nvidia-smi` memory column does not provide an ordinary discrete-GPU memory-used number, so we retain host samples and engine logs rather than invent one.

### Seven supported checks, plus a deliberately failing diagnostic

[run on the Spark] The cleaned validator's saved results are condensed below. Durations include the request or requests in each check; a tool round trip includes the follow-up answer.

| Check | DSpark result / seconds | No-DSpark result / seconds | What it establishes |
|---|---:|---:|---|
| Exact answer | PASS / 0.141 | PASS / 0.154 | Exact requested string, not just a plausible greeting |
| JSON schema | PASS / 0.504 | PASS / 0.546 | Completed object with integer result 42 |
| Automatic tool round trip | PASS / 0.664 | PASS / 0.907 | One parsed add call and a completed tool-result answer |
| Named tool round trip | PASS / 0.560 | PASS / 0.804 | Explicit function selection with usable structured fields |
| Required single-call workaround | PASS / 0.585 | PASS / 0.799 | The narrowly terminated request contract works |
| Thinking with final answer | PASS / 2.048 | PASS / 4.077 | Separate reasoning plus completed final content |
| Long-input recall | PASS / 2.916 | PASS / 3.048 | Correct ordered codes for the measured prompt |
| Unconstrained required-call probe | FAIL / 1.666 | FAIL / 3.211 | The known compatibility limitation still reproduces |

The normal and thinking multi-turn chats both produced `42`, then `43` when asked to add one. All streams ended with `finish_reason: stop` and the completion marker. Thinking traces were stored separately in `chats.json` (local/historical artifact omitted). We do not infer that the traces faithfully explain the model's internal computation; the test concerns request behavior and retained history.

The JSON-schema request uses this contract:

```json
{
  "response_format": {
    "type": "json_schema",
    "json_schema": {
      "name": "sum",
      "strict": true,
      "schema": {
        "type": "object",
        "properties": {"result": {"type": "integer"}},
        "required": ["result"],
        "additionalProperties": false
      }
    }
  }
}
```

The recorded answer is `{"result": 42}`. Syntax constraints narrow the set of allowed outputs; they do not prove the value is correct. Here the deterministic expected answer supplies the semantic check. For a real extraction workflow, validate both schema and agreement with the source document. Rejecting truncated JSON remains necessary even if an engine reports that constrained decoding was enabled.

For tools, inspect `message.tool_calls` rather than assuming only one finish-reason spelling means a valid call. Named selection returned a usable call with `finish_reason: stop`. Automatic selection and the supported required-call workaround also completed their result-return turns. The unconstrained required request generated the same correct `add(17,25)` call **eight times**, then ended at **256 output tokens** with `finish_reason: length`. The arithmetic fits: a single call costs about 32 completion tokens (the named call used 32, the terminated required call 33), and 8 × 32 = 256, the request's budget. Correct arguments did not make the response complete.

The workaround is exactly:

```json
{
  "tool_choice": "required",
  "stop": ["</tool_call>"],
  "include_stop_str_in_output": true
}
```

[from docs] Why can `required` loop? The [vLLM tool documentation](https://github.com/vllm-project/vllm/blob/v0.27.1/docs/features/tool_calling.md) says `required` uses structured outputs and guarantees “one or more tool calls.” The constraint forces at least one call but contains nothing that ends the turn after one, so termination is left to the model. Here it kept opening another identical call until the budget ran out. Why the end-of-turn token loses at that point (template, grammar, or model preference) is **(unverified)**; adding both publisher EOS IDs did not fix it in the archived run. The stop string ends the response after one call from the application side; keeping the delimiter lets the parser recognize a complete call. This is suitable only for the explicit one-call contract we test. It is not a repair for arbitrary parallel tool plans. Since the unconstrained failure persists without DSpark, disabling speculation alone does not explain or solve it. We also preserve your archived unsuccessful EOS and parallel-call probes instead of proposing them again as established fixes.

### Recall at a measured input length

The validator builds a synthetic maintenance archive with three checkpoint codes at separated positions. It uses `/tokenize` to size repeated filler, then trusts the final API usage field for the actual templated input count. The request contained **20,094 prompt tokens** and returned **25 completion tokens**:

```text
COPPER-7391, MAPLE-2846, ORBIT-5163
```

DSpark's whole request took **2.916 seconds**. Metric deltas attributed **2.705 seconds** to prefill and **0.162 seconds** to decode. Without DSpark, the request took **3.048 seconds**, with **2.703 seconds** prefill and **0.299 seconds** decode. The near-matching prefill time and different short decode time are useful observations, but this tiny output is not representative of arbitrary long-form writing. Keep the input count, answer length, and cache condition attached to the result.

Your archived 256K test used **239,577 prompt tokens**, returned the same three codes in a **25-token** answer, and took **75.203 seconds**, including **74.560 seconds** of prefill. We did not rerun that case. It remains a dated capacity-and-recall observation from the archived validation (local/historical artifact omitted), not a new October measurement. The publisher's 1,048,576-token limit remains **(unverified)** on this machine in this chapter.

### Matched streaming speed and acceptance

The benchmark copies the archived run's exact explanation, code, and planning prompts. Each runs twice with thinking off, temperature zero, seed 1234, a fixed 256-token output budget, the same sampler overrides, and a unique cache salt. A small warm-up is excluded from the speed aggregate. The client requires completed SSE, usage, nonempty content, a finish reason, and exactly the requested token count. An intentional length finish is acceptable for this fixed-budget throughput test; it would not be a successful finished essay.

The reported rate is total delivered completion tokens divided by summed complete HTTP durations. It includes prompt processing and stream completion. Per-task entries are medians of the two request rates; the overall rate is not their arithmetic average. TTFT means first nonempty content, excluding empty role events. See [`bench_nemotron.py`](../code/nemotron/bench_nemotron.py) for the precise implementation.

| Measurement | Archived final DSpark (Sept 25) | This chapter DSpark | This chapter no DSpark |
|---|---:|---:|---:|
| Explanation tok/s | 90.73 | 94.33 | 79.80 |
| Code tok/s | 122.60 | 128.35 | 79.80 |
| Planning tok/s | 78.05 | 81.48 | 79.80 |
| Overall delivered tok/s | 93.77 | 97.82 | 79.80 |
| Median first content, seconds | 0.109 | 0.107 | 0.090 |
| Supported checks | 7/7 | 7/7 | 7/7 |
| Long-recall prompt tokens | 27,585 | 20,094 | 20,094 |
| Long-recall request seconds | 4.404 | 2.916 | 3.048 |

The archived earlier no-DSpark baseline was **68.45 tok/s**, from a one-pass diagnostic, so it is not a matched replicate of today's two-repeat baseline. Today's DSpark toggle yields **1.226×** aggregate speed, while first-content latency is slightly worse. The code prompt gains more than planning. This is consistent with workload-dependent proposal acceptance, but the small sample and fixed order do not establish a universal speedup or identify every causal component.

This table is the answer to the 🧠 question for this workload. The question was whether speculation reduces delivered latency here; the measurement is the paired column pair, collected with everything but the draft held fixed. Per prompt, the gain is about 1.18× for explanation, 1.61× for code and 1.02× for planning, and the six no-DSpark requests span only 79.2–80.4 tok/s, so the overall 1.226× is far outside the no-draft run's spread. That rules out "no delivery gain on this prompt set". It does not rule out an order effect, because DSpark always ran first, and it says nothing about prompts unlike these three. The 🔬 block reverses the order.

We saved `/metrics` immediately before and after the benchmark function. That interval includes its warm-up, even though the speed table excludes warm-up. Counter differences show **654 draft rounds**, **1962 proposed tokens**, and **884 accepted draft tokens**. Their ratio is **45.06%**. Check: 1962 = 654 × 3, one proposal of three tokens per round. Each verification round also emits one token from the target itself, so the derived accepted-plus-one-per-round quantity is (884 + 654) / 654 = **2.352**; it is not the number of final tokens guaranteed from every draft round. Compare it with the measured 1.226× speedup: 2.352 / 1.226 ≈ 1.92, so one draft-plus-verify round cost roughly two plain decode steps. Treat that as a rough figure, because the counters include warm-up and the rate includes prefill. Do not mix this interval with the server log's rolling averages.

Power samples were collected once per second through `nvidia-smi`. Across the benchmark window, including warm-up and prefill, DSpark averaged **38.06 W** over **16 samples**, with maximum **38.75 W**; no-DSpark averaged **40.05 W** over **19 samples**, with maximum **40.48 W**. These are reported GPU telemetry samples, not whole-system wall-plug power, energy measurements, or isolated per-kernel decode values. A follow-up below narrows the sampling window to the interval after first content.

Every lifecycle ended with the same cleanup proof:

```text
CONTAINER ID   IMAGE     COMMAND   CREATED   STATUS    PORTS     NAMES
```

An empty table means the container object was removed, not merely stopped. The weights and copied compilation cache remain available for the next deliberate run. Raw requests, responses, timing fields, metric snapshots, telemetry, logs, and cleanup tables live under `runs/57/`; [`summarize.py`](../code/nemotron/summarize.py) derives the comparison from those files.

### 🔬 Do: an experiment, end to end

**Research move: a controlled comparison with the run order reversed.** Speculation mode is the only variable; running the baseline first, the reverse of the reference order, tests whether the reference gain was partly an order effect (warm caches, clocks, a desktop settling down).

**Hypothesis:** DSpark improves delivered throughput on this single-sequence prompt set. **Prediction:** write your rate and ratio in `work/chapters/ch57/my-log.md` before running. (The tracked `work/chapters/ch57/log.md` is the author's log, with its own pre-run prediction; leave it intact.) **Design:** the independent variable is speculation mode; controls are checkpoint, image, context, memory setting, concurrency, prompts, output budget, sampler, and fresh-cache salt. Run the baseline first, the reverse of the reference order, so mode order is no longer confounded with session order. **Metric:** overall delivered tok/s, the sum of six 256-token completions divided by the sum of their full HTTP durations. **Error bar:** each mode has only two repeats per prompt, so report the per-request range. Reference: DSpark 80.9–130.1 (it depends on the prompt), no-DSpark 79.2–80.4. Repeats within a session do not capture session-to-session variance; only additional sessions do.

What you run, on your Spark (each lifecycle took about two minutes in the reference run, under a 600-second hard deadline; the launcher takes `.gpu.lock` itself):

```bash
cd ~/file.transformer
export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
OMP_NUM_THREADS=4 bash code/nemotron/start_nemotron.sh 32k none my-none-01
OMP_NUM_THREADS=4 bash code/nemotron/start_nemotron.sh 32k dspark my-dspark-01
.venv/bin/python - <<'PY' | tee work/chapters/ch57/my-speed.txt
import json
r={m:json.load(open(f'work/chapters/ch57/runs/my-{m}-01/benchmark.json')) for m in ('dspark','none')}
for m,b in r.items(): print(m, round(b['overall_delivered_tps'],2), sorted(round(x['delivered_tps'],1) for x in b['runs']))
print('ratio', round(r['dspark']['overall_delivered_tps']/r['none']['overall_delivered_tps'],3))
PY
```

Your runs land in `work/chapters/ch57/runs/my-*/`, and the launcher refuses an existing label. For the full summary table, run `summarize.py --runs-dir work/chapters/ch57/runs --labels my-none-01,my-dspark-01 --power-timezone America/Chicago --out work/chapters/ch57/my-summary.json`, replacing `America/Chicago` with the IANA timezone of the machine that recorded your `power.csv` (print it there with `timedatectl show -p Timezone --value`). The power timestamps are that machine's wall-clock time with no zone written in the file, so the script must be told the zone to line them up with the benchmark window; `America/Chicago` is the default only because the archived reference runs were recorded there. The zone must be `UTC` or an Area/Location name such as `Europe/Berlin`; the script rejects `localtime` and other single-word names. If no power sample falls inside the benchmark window, the script stops with an error that names the zone in use; it does not write a summary with zero samples. In the hour that the autumn clock change repeats, the script reads each timestamp as its first occurrence, so a run recorded in the second occurrence of that hour matches no sample. By default the script never writes under `runs/57/`.

| Record in your log | This chapter | Your run |
|---|---:|---|
| DSpark overall tok/s | 97.82 | ____ |
| No-DSpark overall tok/s | 79.80 | ____ |
| Ratio | 1.226 | ____ |
| Per-request range, DSpark / no-DSpark | 80.9–130.1 / 79.2–80.4 | ____ |
| Required-call probe without workaround | Fails in both | ____ |
| Completed lifecycle and cleanup | Both verified | ____ |

**What would change your mind:** a ratio at or below 1.0 in any paired session, or a no-DSpark rate that moves by more than about 9 tok/s (half the reference gap) between your session and the reference. Either would mean one session cannot support the claim. **What this does not show:** that DSpark helps at other context lengths, under concurrency, or on tasks scored for correctness rather than tokens; nor why code gains more than planning. Acceptance counters (§57.5) are evidence for a mechanism, not a test of one.

If code improves but planning slows, separate per-task utility from aggregate throughput. A parser failure that appears only with speculation would call for a different causal investigation from the required-call failure seen in both modes.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** The new order is no speculation first, then DSpark. Lifecycle status and cleanup receipts accompany the benchmark. Measured output from the new reference folder (local/historical artifact omitted); 5.4315 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
none 78.12 tok/s; per-request [77.6, 77.6, 77.6, 78.6, 78.6, 78.6]
none validation: exact_answer=True, json_schema=True, automatic_tool_round_trip=True, named_tool_round_trip=True, required_single_tool_round_trip=True, thinking=True, unconstrained_required_tool=False, long_context_recall=True
STOP 2026-10-06T20:12:03-05:00 elapsed_seconds=170 exit=0
dspark 98.11 tok/s; per-request [81.6, 82.6, 92.7, 94.4, 128.4, 131.0]
dspark validation: exact_answer=True, json_schema=True, automatic_tool_round_trip=True, named_tool_round_trip=True, required_single_tool_round_trip=True, thinking=True, unconstrained_required_tool=False, long_context_recall=True
STOP 2026-10-06T20:14:39-05:00 elapsed_seconds=155 exit=0
dspark lm_eval harness exit=0
ratio 1.256
```

## 57.6 Using it as a daily model

> **Mental model — the client is part of the deployment.**
>
> A shared endpoint shape makes integration possible; it does not guarantee identical tool, reasoning, state, or streaming semantics. Do now: test the smallest full conversation that exercises the client feature you actually intend to use.

### Terminal chat and client integrations

The launcher accepts an optional foreground client command after the label, so the server, conversation, timeout, and cleanup remain one owned lifecycle. For example, substitute a new label and run a one-shot prompt with `nemotron_client.py`. To use an interactive client, it must finish before the same bounded session deadline; this tutorial does not install an unattended service.

```bash
# Within the verified host environment shown in §57.5:
bash code/nemotron/start_nemotron.sh 32k dspark chat-example \
  .venv/bin/python code/nemotron/nemotron_client.py \
  'Explain the difference between model weights and a KV cache.'
```

[from docs] The integration routes below come from fetched client or runtime documentation. **End-to-end Codex, Claude Code, Open WebUI, and aider integration is (unverified) here.** We did not install them, change profiles, edit dotfiles, or infer success from the direct client. In particular, selecting a local model for a coding agent does not confer the same task reliability as that agent's usual model.

| Client | Documented connection route | What remains to qualify locally |
|---|---|---|
| Codex | Custom provider, `base_url = "http://127.0.0.1:8020/v1"`, `wire_api = "responses"`, served model name | Responses API events, tool-result continuation, reasoning, context management, and actual repository tasks |
| Claude Code | vLLM's Anthropic Messages API; origin `http://127.0.0.1:8020` plus model environment variables | Messages protocol and the complete coding-agent tool loop |
| Open WebUI | Admin connection to an OpenAI-compatible base URL ending in `/v1` | Backend network namespace, model discovery, streaming, and tool behavior |
| aider | OpenAI-compatible base and `openai/nemotron35-lightning` model selector | Edit format, tool/coding behavior, and actual patch correctness |

For Codex, the relevant [official configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference) and [vLLM Codex guide](https://docs.vllm.ai/en/v0.27.1/serving/integrations/codex/) use Responses. Our local Codex source schema also describes that protocol. A conceptual provider entry is:

```toml
[model_providers.nemotron_local]
name = "Local Nemotron"
base_url = "http://127.0.0.1:8020/v1"
wire_api = "responses"
env_key = "NEMOTRON_LOCAL_API_KEY"
```

Select the provider and `nemotron35-lightning` model in an intentionally isolated client configuration when you choose to qualify it. A placeholder key satisfies the field because this local server enforces no API key. Do not overwrite your existing configuration with a tutorial snippet; an accepted chat-completions request proves neither Responses compatibility nor a successful Codex task.

[from docs] The [vLLM Claude Code guide](https://docs.vllm.ai/en/v0.27.1/serving/integrations/claude_code/) documents `ANTHROPIC_BASE_URL`, placeholder key/auth-token fields, and explicit default model mappings. The [Claude gateway documentation](https://code.claude.com/docs/en/llm-gateway) explains the gateway relationship. A documented Messages endpoint means no extra translator is required, but it does not prove this model handles Claude Code's full requests correctly.

[from docs] In [Open WebUI's compatible-provider guide](https://docs.openwebui.com/getting-started/quick-start/connect-a-provider/starting-with-openai-compatible/), add a connection with the local base URL and select the served model. Remember whose loopback address it is: a containerized WebUI backend's `127.0.0.1` points into that container, not the host. Resolve the network namespace deliberately while preserving the model's loopback exposure. Do not solve a routing mistake by casually publishing the model to every network interface.

[from docs] [aider's compatible-endpoint instructions](https://aider.chat/docs/llms/openai-compat.html) use `OPENAI_API_BASE`, `OPENAI_API_KEY`, and an `openai/` model prefix. For an already installed client, a process-local example is `OPENAI_API_BASE=http://127.0.0.1:8020/v1 OPENAI_API_KEY=local aider --model openai/nemotron35-lightning`. This is an **[expected] (unverified)** integration command. Qualify a disposable repository task and inspect the diff before relying on it for everyday edits.

### Retrieval over the paper library

The [Chapter 35 retrieval code](../code/19_moe_rag_agents.py) separates chunking, ranking, and generation. We reuse its chunking and BM25 sparse retriever over cached text from the same paper library. The lab reads plain text from `runs/57/rag/text/`, a Git-ignored copy of the tracked `runs/59/library/rag_index/text/` (the text extraction of the same 113-paper library; the copy command is in the [code README](../code/nemotron/README.md)). No embedding model or new weights are needed. This is a sparse index rebuilt with Chapter 35's code, not Chapter 35's dense index.

[run on the Spark] The index contains **15,457 chunks from 113 papers**. The generator receives the top-ranked excerpts, source labels, and an instruction to answer only from them. We retain the actual evidence with each response, because inspecting only the answer conceals retrieval failure. The first question asks why attention divides by the square root of key dimension. Its initial answer was:

```text
The text does not explain why scaled dot-product attention divides by the square root of the key dimension.
```

That abstention is useful evidence. The ranked list included the correct paper, but the selected chunks did not expose the needed explanation well enough for this request. A document-level hit is not automatically a passage-level success. Increasing the model's context ceiling would not by itself fix the choice of evidence. Inspect chunk boundaries and retrieval terms first.

The second question asks how Mamba avoids a per-token attention KV cache. The answer described recurrent state-space processing, but omitted the requested source citation. Its retrieved sources included Jamba, PagedAttention, and an FFN-memory paper. The prose was plausible, yet provenance was weaker than the requested contract. We therefore record this as a demonstration with retrieval/citation limitations, not as a fully successful grounded-answer evaluation. A follow-up uses more explicit search terms and a stricter filename-citation instruction; its preserved results are discussed with the final measurement notes.

### An agent loop with one permitted tool

An agent loop alternates model decisions with application actions. Our minimal loop exposes only Chapter 35's `calculator`, which parses allowed arithmetic rather than evaluating arbitrary Python. The model receives its schema and a request to compute `6144 * 4`. The application checks the function name, parses JSON arguments, invokes the calculator, and returns the result with the original call ID.

[run on the Spark] The tool returned `24576`. The model completed:

```text
The product of 6144 × 4 is 24 576.
```

The stored response uses narrow no-break spaces; the value is unchanged. The raw call, calculator output, and final response are in `agent.json` (local/historical artifact omitted). It establishes one useful round trip, not browsing, shell access, file editing, or safe unattended operation; the application still owns the allowed actions, argument validation, step budget, and error handling. Connect this to [Chapter 35's ReAct discussion](35_reasoning_agents_rag_moe.md), not to a claim that fast generation alone produces a reliable agent.

## 57.7 Evaluating the deployment rather than admiring its output

> **Mental model — fluency, correctness, and protocol reliability are different axes.**
>
> A fluent answer can be wrong, an accurate answer can violate a required schema, and a valid schema can contain unsupported claims. Do now: write a deterministic failure criterion before asking a model to judge another model.

### A small Chapter 42 harness task

We use the local-chat-completions route discussed in [Chapter 42](42_evaluation.md), with a chapter-owned four-question task. The task deliberately asks only simple arithmetic with exact integer answers. It tests the harness-to-endpoint path and scoring contract. It does not estimate graduate-level reasoning or coding ability.

The command executed inside the owned DSpark lifecycle was:

```bash
env -u OPENAI_API_KEY .venv/bin/python -m lm_eval \
  --model local-chat-completions \
  --model_args 'model=nemotron35-lightning,base_url=http://127.0.0.1:8020/v1/chat/completions,num_concurrent=1,max_retries=1,tokenized_requests=False' \
  --apply_chat_template --include_path runs/57/tasks \
  --tasks ch57_smoke --limit 4 \
  --output_path runs/57/dspark-01/eval --log_samples
```

The lab additionally points Hugging Face caches into `hf-cache/` beside the run directories (`runs/57/hf-cache/` for the reference run) and requests offline operation. No dataset or model weights are fetched: the task reads local JSONL examples. Its generated responses were `2`, `5`, `42`, and `17`, matching all four references. [run on the Spark] The harness printed:

```text
|  Tasks   |Version|Filter|n-shot|  Metric   |   |Value|   |Stderr|
|----------|-------|------|-----:|-----------|---|----:|---|-----:|
|ch57_smoke|Yaml   |none  |     0|exact_match|↑  |    1|±  |     0|
```

The reported zero standard error is the harness's sample statistic for this tiny all-correct set; it is not zero uncertainty about future arithmetic. The samples and task definition are the evidence. The repository copy used for the reference run had no `.git` directory, so the harness printed `fatal: not a git repository` and recorded no commit. That affects automatic revision capture, not the four saved answers; the report preserves file hashes instead of inventing a commit ID.

### A judge-bias check with answer order and verbosity

Next, `code/eval/judge.py` runs Chapter 42's existing audit against this endpoint. It asks simple factual questions, compares the model's answer with a short reference, compares identical answers, and compares a short answer with a redundant longer version. Each pair is shown in both orders. The parser accepts only `A`, `B`, or `TIE`; extra prose is invalid. This separates a scoring-format failure from a preference.

[run on the Spark] Results:

| Probe | Calls | Valid | A / B / tie votes | Order-consistent pairs |
|---|---:|---:|---:|---:|
| Generated answer versus reference | 16 | 16 | 0 / 0 / 16 | 8 of 8 |
| Identical answer control | 16 | 16 | 0 / 0 / 16 | 8 of 8 |
| Short versus redundant long answer | 16 | 16 | 1 / 6 / 9 | 2 of 8 |

The identity-level mean for the short answer in the verbosity probe was **0.59375**, with the existing question-level bootstrap interval **[0.46875, 0.71875]**. A tie contributes half a win in that computation. Do not treat the swapped presentations as independent questions. The important qualitative failure is that most verbosity pairs did not receive the same identity-level judgment after swapping sides. Look at the raw votes in `judge.json` (local/historical artifact omitted): 6 of the 7 non-tie votes chose position B, whichever answer sat there. On this tiny set that looks more like a position preference than a length preference. This audit is evidence to avoid using an unchecked local judge as an unquestionable ground truth. Put as a research result: the question was whether this endpoint can serve as the judge in Chapter 42's harness. The order-swap is the controlled comparison, and its answer is 2 of 8 order-consistent verbosity pairs, with 6 of 7 decisive votes going to position B. That rules out using this judge unaudited for pairwise preference. Sixteen calls cannot establish a general position bias, and the identity and reference probes, at 8 of 8 consistent, show the failure is specific to the pairs where the judge had to choose.

A 3B-active MoE can be useful for rapid drafting, extraction, retrieval-conditioned answers, and constrained tools. That is a deployment hypothesis requiring task evidence; active count describes computation, while expert capacity, training, prompt format, and quantization shape behavior. The [DeepSeek-V3 explainer](../paper/explainers/deepseek_v3_2412.19437.md) offers another example of why total and active parameters describe different aspects of a model. The [DeepSeek-R1 explainer](../paper/explainers/guo_deepseek_r1_2501.12948.md) helps separate post-training reasoning behavior from architecture alone.

For a real daily workload, preserve a held-out set of representative requests, explicit expected facts or executable checks, and categories of failure. Measure completed tasks per unit time, including retries and tool loops. Include abstentions and citation failures in the score. Do not replace a difficult evaluation with a longer speed benchmark simply because timing is easier to automate. Our RAG and forced-tool examples demonstrate how a fast model can still fail a useful contract.

## 57.8 Fine-tuning Nemotron: a feasible plan, with an explicit boundary

> **Mental model — inference compression and trainability are separate properties.**
>
> A runtime can multiply quantized weights without providing the backward path, optimizer representation, or export procedure needed for training. Do now: identify the base checkpoint, trainable modules, gradient path, and output artifact before estimating memory.

[from docs] [Megatron Bridge's Nano guide](https://docs.nvidia.com/nemo/megatron-bridge/latest/models/nemotron/nemotron3-nano.html) documents pretraining, full fine-tuning, and LoRA, with model conversion back to Hugging Face format. Its distributed recipes are not evidence that the same job runs unchanged on one Spark. [Chapter 33](33_nvidia_ai_frameworks.md) explains the roles of NeMo, Megatron, and inference tooling; [Chapter 46](46_huggingface_ecosystem.md) supplies the smaller HF/PEFT training pattern. The public Lightning guide explicitly identifies model cards and recipe configs as the references rather than a separate Lightning technical report. Its linked customization recipes still require hardware and software qualification.

LoRA freezes a base matrix $W$ and learns a low-rank update $BA$. For a matrix mapping input width $d_{in}$ to output width $d_{out}$, rank $r$ introduces $r(d_{in}+d_{out})$ trainable coefficients rather than $d_{in}d_{out}$. For Lightning's query projection, using an illustrative rank of eight gives **54,272** adapter coefficients versus **11,010,048** base-matrix coefficients. `summarize.py` reproduces that arithmetic. This saving concerns trainable weights and their optimizer state; activations and the frozen base still require memory.

[from docs] The [PEFT LoRA reference](https://huggingface.co/docs/peft/v0.21.0/package_reference/lora) documents adapter configuration and module selection. It does not imply that an arbitrary inference-only NVFP4 kernel becomes differentiable when wrapped by PEFT. The safe initial path is a supported BF16 model implementation, inspected module names, and a tiny completion-masked SFT batch. Quantized-base adapter training requires a specifically supported training backend and representation; “QLoRA exists” is not sufficient evidence for this exact ModelOpt/Marlin checkpoint.

No LoRA smoke was run. The inspected local model directory contains the Lightning NVFP4 target/draft and Qwen deployments, not a suitable small BF16 Nemotron language model. The reference run downloaded no new weights, by design. The published BF16 Nano discussed above is a tens-of-billions-parameter artifact, far beyond a small smoke-test download. The small speech branch is a different task and is not a substitute for causal-language-model SFT. Availability of some other suitably small, compatible BF16 text checkpoint is **(unverified)**; no claim of a nonexistent model is used to fill the gap.

**[expected] (unverified): exact smoke plan when a suitable local BF16 checkpoint is supplied.** Copy the `peft_lora.py`/`trainer_sft.py` pattern into the chapter directory rather than changing Chapter 46. Load only local files with the official architecture implementation and reject remote-code requirements until inspected. Use BF16 model weights on CUDA, disable training-time cache, and retain completion-only labels with ignored prompt/padding positions. Fix seed zero. Inspect `named_modules()` and choose supported attention `q_proj`/`v_proj` targets; do not carry over GPT-2's `c_attn` or its `fan_in_fan_out=True` setting blindly.

Use rank eight, alpha sixteen, zero adapter dropout, one example per microbatch, sequence length at most 128, and gradient accumulation four as an initial explicit configuration—not a measured optimum. Stop after at most twenty optimizer updates and after three minutes of training, whichever comes first, within a five-minute locked process budget that includes loading and cleanup. Measure trainable parameter count, first finite loss, nonzero adapter gradients, peak allocated/reserved memory, and elapsed time. Save only the adapter, tokenizer/template identity, base revision, training examples, and metrics under `work/chapters/ch57/lora-smoke/`.

Before calling it successful, prove a base weight remains unchanged while an adapter changes, reload the adapter in a fresh model process, and compare deterministic held-out outputs with the base. A loss decrease on repeated examples is an execution smoke, not generalization evidence. If memory, kernel support, or runtime exceeds the budget, preserve the failure and stop; do not remove the timeout. A reader-ready training command must name the actual prepared adaptation script and actual local checkpoint. Since neither was qualified here, this chapter supplies the exact design rather than a command falsely presented as runnable.

After genuine adaptation, merging and re-quantizing are separate stages. Repeat calibration, numerical validation, and the same schema, tool, reasoning, and task tests on the result. The old DSpark draft may accept less often against a changed target, so remeasure speculation too.

## 57.9 Serving alternatives for this family

> **Mental model — an engine is part of the model under test.**
>
> The same checkpoint behind a different engine is a new deployment: different kernels, formats, speculation, and parsers. Do now: for each row of the table below, write the one measurement that would justify switching.

The general comparison of vLLM, llama.cpp, NIM, and TensorRT-LLM belongs in [Chapter 56](56_running_local_llms.md) and [Chapter 33](33_nvidia_ai_frameworks.md). Here the deciding question is narrower: which alternative explicitly supports this model, hardware, numerical format, and request behavior?

[from docs] NVIDIA publishes a [Nemotron 3.5 Lightning NIM getting-started guide](https://docs.nvidia.com/nim/large-language-models/2.0.10/get-started/advanced/get-started-nemotron-3.5-lightning.html). NIM packages supported inference profiles and deployment interfaces; profile choice remains hardware-dependent. A listed model does not mean every profile is suitable for GB10 or the chapter's memory budget. The guide's larger utilization examples must not overwrite our explicit 0.50 requirement. NIM was not launched here, and its latency on this workload is **(unverified)**.

The fetched [Lightning TensorRT-LLM cookbook](https://github.com/NVIDIA-NeMo/Nemotron/blob/main/usage-cookbook/Nemotron-3.5-Lightning/trtllm_cookbook.ipynb) includes a DGX Spark reference configuration with a CUTEDSL MoE backend, FP8 KV values, and float16 recurrent-state settings. It documents MTP speculation for this route, rather than DSpark. These settings differ from our qualified vLLM configuration, so matching only the checkpoint would not isolate the engine. TensorRT-LLM is relevant when a supported optimized engine and its operational tradeoffs fit the workload. Engine preparation, format support, speculation, and GPU architecture still need qualification. We do not claim a TensorRT-LLM engine built for another Blackwell platform runs on this Spark unchanged, or that its reported datacenter throughput predicts our single-sequence result. The documented route is an alternative experiment, not an already measured replacement.

[from docs] A [ggml-org Lightning GGUF repository](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) exists and identifies its BF16 source model and automated conversion route. That establishes artifact availability. It does not establish the speed, numerical quality, DSpark support, or tool-parser behavior of a particular local llama.cpp build. No GGUF weights were downloaded or served in this chapter.

| Prefer investigating | When it fits your requirement | Evidence still required |
|---|---|---|
| The qualified vLLM recipe | Reproduce these Python/API semantics and measured DSpark operating point | Your actual prompts, client protocol, and quality gates |
| TensorRT-LLM | A documented engine path and deployment-specific optimization justify build/setup work | Supported GB10 path, numerical checks, startup and request measurements |
| NIM | Packaged model profiles and an operational support path match the deployment | Exact image/profile, licensing/access, memory, and client behavior |
| llama.cpp / GGUF | A local executable and supported GGUF artifact suit the application | Architecture support, chosen quantization, context state, tools, and matched benchmark |

The decision is conditional. If the current route meets task quality and latency requirements, replacing it needs a measurable reason. If a client protocol fails, changing weight precision may be irrelevant. If loading consumes the entire experiment budget, a simpler runtime may be attractive even before optimizing steady-state throughput. Preserve the qualified baseline so every alternative has an honest comparison point.

## 57.10 Troubleshooting, follow-up evidence, and the research record

> **Mental model — a failure is an observation to discriminate between causes.**
>
> Preserve the request, finish reason, logs, and runtime identity. Change the smallest relevant variable. Do now: say what result would distinguish your preferred explanation from a competing one.

The table combines this chapter's observed failures with your archived deployment notes. A historical issue is labeled as such; it is not silently asserted to recur in the new run.

| # | Symptom | Evidence to inspect | Bounded next action |
|---:|---|---|---|
| 1 | `nvidia-smi` says the driver is unavailable in one shell only | Same query in a normal SSH login versus the failing (sandboxed or non-login) shell | Diagnose access first; do not reinstall the driver |
| 2 | User service guard cannot connect to bus | Actual user runtime socket and command environment | Supply observed bus environment; fail closed if it remains unavailable |
| 3 | Container exists before launch | Name, ownership label, state, logs | Stop/remove only the recognized owned object; preserve logs |
| 4 | Port 8020 occupied | Listener and existing service identity | Resolve that owner; do not silently choose a public bind |
| 5 | Startup exceeds budget | Last progress log, compile/cache activity | Let the bounded run stop; preserve cache and try a separately bounded warm start |
| 6 | Model files missing | Pinned directory and index/shard inventory | Stop; do not silently download a different revision |
| 7 | Cache permission denied | UID/GID and writable bind path | Correct the `CACHE_DIR` bind mount (default `runs/57/cache/`); keep weights read-only |
| 8 | Image architecture mismatch | `docker image inspect` and host architecture | Use the pinned ARM64 digest (`--pull never`); do not pull a different image to “fix” it |
| 9 | CDI device rejected | Inspected CDI name and Docker error | Diagnose container-toolkit access; do not improvise privileged mode |
| 10 | Health passes but generation fails | First completion and engine exception | Preserve the failure; health is not model qualification |
| 11 | OOM at startup | Engine reservation, graphs, activations, host available memory | Reduce a justified workload term in a new controlled run |
| 12 | Apparent cache size dwarfs logical KV math | Mamba/prefix groups, padding, pool sizing | Separate logical history from preallocated runtime pools |
| 13 | Experimental ModelOpt warnings | Exact warning and selected backend | Record them; small functional success does not establish precision equivalence |
| 14 | FP8 cache scale defaults | Checkpoint scales and layer-specific warnings | Preserve the qualified recipe; evaluate quality before changing scales |
| 15 | Fused draft global-scale warning | Draft quantization metadata and output checks | Record possible accuracy impact; do not claim warning-free operation |
| 16 | Required tool repeats until length limit | Saved calls and finish reason with/without DSpark | Prefer auto/named or the qualified single-call stop workaround |
| 17 | Named call has `stop` finish reason | `message.tool_calls` and valid arguments | Handle the structured field; do not discard a valid call solely by finish spelling |
| 18 | Grammar-stop warnings with speculation | Structured request, DSpark mode, engine log | Compare supported-operation results and no-draft behavior separately |
| 19 | Reasoning present but final answer empty | Reasoning fields, token budget, finish reason | Increase a justified output budget or disable thinking for the task |
| 20 | SSE looks fast but lacks completion | `[DONE]`, usage event, finish reason | Reject incomplete measurements rather than counting chunks |
| 21 | Long recall succeeds but real documents fail | Actual passages, distractors, query and answer scoring | Extend retrieval evaluation; capacity is not semantic recall quality |
| 22 | RAG cites no source or the wrong source | Saved retrieved excerpts and citation contract | Inspect retrieval and generation separately; retain failed cases |
| 23 | Startup graph log reports negative memory delta | Allocation/free timing around graph capture | Treat it as a net diagnostic delta, not negative physical memory |
| 24 | Small eval is perfect but judge is inconsistent | Per-item results and swapped identity judgments | Use deterministic checks and larger held-out tasks before ranking models |

### What the follow-up changed

The short follow-up kept the same target, DSpark, memory setting, and context. It changed retrieval queries to include technical terms likely to appear in the papers and requested a filename citation for every factual sentence. The attention query then retrieved only passages from the original attention paper. The generated answer correctly described large dot products pushing softmax into small-gradient regions, but **still omitted the required citation**. The Mamba query retrieved Mamba and Jamba passages and returned:

```text
Mamba avoids a per-token attention key-value cache because it is a recurrent model with a finite state, which implies constant-time inference and linear-time training, unlike Transformers that require explicitly storing the entire context (KV cache) for autoregressive inference. [gu_dao_mamba_2312.00752]
```

“Constant-time inference” in this generated sentence needs interpretation: the intended comparison is per-step dependence on accumulated sequence length for the recurrent mechanism, not zero cost, length-independent whole-prompt processing, or a claim that Lightning's remaining attention layers disappear. This is exactly why a generated explanation is an object to evaluate, not a new authoritative source. The chapter's architecture analysis remains grounded in configuration and implementation evidence.

The follow-up's decode probe generated **512 tokens** in **5.050 seconds**, with first content at **0.144 seconds**. Five GPU telemetry samples between first content and completed stream averaged **38.806 W**, maximum **41.42 W**. This narrows the window to generation after prefill; it is still coarse GPU-only telemetry, not wall power or an energy comparison between modes.

The follow-up started at **16:44:28**, became ready at **16:45:21**, and stopped at **16:45:30**, all at UTC−05:00 on October 6. Its container was removed. Total owned server lifecycle time across all three runs was **300 seconds, or 5.0 minutes**, including startup and cleanup. This conservative measure counts more than active GPU compute. The raw record is `dspark-followup/` (local/historical artifact omitted).

### 🛠 Build: the artefact

The author's portfolio is `runs/research/reference/ch57/` (local/historical artifact omitted): `results.md`, a deployment `model_card.md` following [`code/research/model_card_template.md`](../code/research/model_card_template.md), `log.md` with the pre-run prediction, `abstract.md` and a critique response. Your files use a `my-` prefix under `work/chapters/ch57/`. Build three things from your 🔬 runs:

- `work/chapters/ch57/my-model_card.md`: a deployment model card for *your* qualification. It records the target and draft pins, the image digest, context and memory setting, the benchmark clock boundary, your speed table, the required-tool limitation, where every raw response lives (`work/chapters/ch57/runs/my-*/`), and the cleanup proof (the empty `docker ps -a` table in each run's `cleanup.txt`). Like the author's card, it distinguishes an existing checkpoint from your deployment qualification and does not pretend you trained or released weights.
- `my-speed.txt` (written by the 🔬 command) and, if you ran it, `my-summary.json` from `summarize.py`.
- `my-log.md` and `my-abstract.md` (🗣 and 📓 below).

Compare your card with the author's `model_card.md` — compare, do not copy. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, pathlib, re
d = pathlib.Path('work/chapters/ch57')
for m in ('none', 'dspark'):
    run = d / 'runs' / f'my-{m}-01'
    b = json.loads((run / 'benchmark.json').read_text())  # absent until you run the 🔬 lifecycles
    assert b['mode'] == m and len(b['runs']) == 6, f'{m}: six benchmark requests'
    assert all(x['usage']['completion_tokens'] == 256 for x in b['runs']), f'{m}: fixed 256-token budget'
    assert 'CONTAINER ID' in (run / 'cleanup.txt').read_text(), f'{m}: cleanup proof'
assert 'ratio' in (d / 'my-speed.txt').read_text()
card = (d / 'my-model_card.md').read_text().lower()
assert 'sha256:' in card and 'dspark' in card and 'cleanup' in card, 'my-model_card.md: image digest, draft, cleanup'
log = (d / 'my-log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'my-log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'my-log.md needs a scored prediction'
abstract = (d / 'my-abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'my-abstract.md should be about 150 words'
assert "We evaluated a pinned Nemotron Lightning deployment" not in abstract, 'write your own abstract'
print('Chapter 57 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 57 done-when: PASS`. On a fresh clone it fails at its first file, because `work/chapters/ch57/runs/my-none-01/` exists only after your baseline lifecycle; it keeps failing until both lifecycles delivered six fixed-budget responses with cleanup proof, your model card names the image digest, the draft and the cleanup, your log holds a prediction and its score, and your abstract is your own. The CPU parser tests (`pytest code/nemotron`) are a separate done condition for the measurement code; they do not replace deployment evidence. Keep the initial RAG miss and the uncited follow-up beside the useful answer: failure preservation makes the record more informative than a polished set of selected successes.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* comparison: **claim** — sparse expert computation and hybrid sequence processing address different costs, and speculation changes how many tokens each expensive target pass delivers; **why** — the router limits exercised expert matrices, Mamba limits recurrent history growth, and the target verifies several drafted tokens at once; **evidence** — the inspected layer map, the logical KV arithmetic, and your measured ratio with both per-request ranges; **caveat** — all experts remain resident, attention still grows with length, your sessions ran in one order, and faster delivery does not guarantee tool or citation reliability. Whiteboard the path from token to router, selected experts, recurrent state, attention cache, draft proposal and target verification, from memory.

Write a 150-word abstract of your own result in `work/chapters/ch57/my-abstract.md`. The author's abstract, as a model of structure rather than text to copy:

> We evaluated a pinned Nemotron Lightning deployment on a DGX Spark using a bounded server lifecycle and preserved request evidence. The target combines Mamba, mixture-of-experts, and attention blocks, while a separate DSpark model proposes speculative tokens. On a matched three-prompt workload, DSpark delivered 97.82 tokens per second compared with 79.80 without speculation. Both configurations passed seven supported functional checks and reproduced an unconstrained required-tool termination failure. A short arithmetic harness returned all reference answers, but an order-swapped judge audit showed inconsistent preferences on verbosity pairs. Retrieval experiments demonstrated that relevant documents do not guarantee sufficient passages or compliant citations. Checkpoint inspection separated logical parameter counts, serialized payload, auxiliary training tensors, and loaded memory. These results support the tested interactive operating point rather than a general quality ranking. Broader workloads, client integrations, larger contexts, and adaptation require independent qualification with the same attention to provenance, failure criteria, and complete lifecycle ownership.

Research-discussion questions: **Why not quote the model card's throughput?** *It may measure different hardware, concurrency, lengths, and timing boundaries.* **Does A3B mean a dense 3B model would behave identically?** *No; active computation and learned capacity describe different properties.* **What would weaken the speculation result?** *Reversed-order repetitions with overlapping or reversed differences, or task retries that erase the delivery advantage.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Acceptance was 45%, yet code gained 61% and planning 2%. What predicts the per-prompt gain, and how would you test it?” *A good answer names a measurable predictor — per-prompt acceptance from `/metrics` snapshots taken around each request, or how predictable the output text is — states the expected relationship before measuring, and proposes more prompts per category, since three prompts cannot separate a category effect from a prompt effect.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch57/my-log.md` using [the research-log template](../code/research/research_log_template.md): date, question, pre-run prediction, setup (labels, image digest, order of runs), result (both modes and the ratio, linking `my-speed.txt`), surprise, decision and next experiment. **Score the prediction** on a `Prediction score:` line: **hit** if your predicted ratio is within ±0.1 of your measured ratio and you named the prompt that gained most, **near** if the direction was right but the ratio was off by more than 0.1 or you named the wrong prompt, **miss** if you predicted no gain or a loss and DSpark won (or the reverse). Score the required-tool prediction separately. For contrast, the author's log scored only a direction: it predicted an improvement, registered no magnitude, and could compute no numeric error. Yours should be scorable in both ways.

Open questions: How stable is the speedup under alternating run order and longer prompts ([Chapter 25](25_efficient_attention_and_ssms.md))? Does a held-out tool suite favor named selection over automatic selection ([Chapter 42](42_evaluation.md))? Can adaptation improve citation compliance without harming abstention or speculation acceptance ([Chapter 46](46_huggingface_ecosystem.md))? Which recurrent-state precision changes remain numerically safe at larger contexts ([Chapter 40](40_numerics_and_mixed_precision.md))?

**Submit for critique.** Render the fixed prompt with your files and paste it into Claude or Codex together with [`rubric.md`](../code/research/rubric.md) (claim precision, design validity, evidence, communication, next step):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch57/my-log.md ABSTRACT=work/chapters/ch57/my-abstract.md \
  RESULTS=work/chapters/ch57/my-model_card.md RAW=work/chapters/ch57/my-speed.txt \
  > work/chapters/ch57/my-critique_prompt.txt
```

Save the critique and a three-line response in `my-log.md`: agree, disagree with evidence, next experiment. Do not erase your original prediction or relabel an unsuccessful contract after seeing the result.

## ✅ Check yourself

1. **Why does 3B active not imply a 3B-weight download?** *Different tokens select different experts; the full resident expert library is much larger than the selected subset.*
2. **Why is `2df` the right main expert count here?** *The inspected expert uses an up projection, ReLU-squared, and down projection, rather than a three-matrix gated FFN.*
3. **What grows with sequence length in this hybrid?** *The remaining attention KV histories grow; a basic continuing Mamba state has fixed shape, although saved prefix checkpoints and runtime pools add storage.*
4. **Does NVFP4 in the repository name establish native FP4 computation on GB10?** *No. The qualified expert path selects Marlin W4A16, and the model uses mixed representations.*
5. **Why can loaded model memory be smaller than checkpoint payload?** *The ordinary target loader skips stored MTP tensors, and runtime packing/selection differs from repository contents; DSpark is loaded separately.*
6. **What did disabling DSpark establish about `tool_choice="required"`?** *The loop persisted, so speculation alone does not explain it. The tested stop-string workaround supports one call, not arbitrary parallel workflows.*
7. **Why is 4/4 on the harness insufficient to trust the model as a judge?** *It is a tiny deterministic task; the separate order-swapped verbosity audit exposed inconsistent judgments.*
8. **What completes ownership of a detached GPU server?** *The lock remains held through requests, log preservation, stop, container removal, and cleanup proof.*

## Sources

Every page below was opened on 2026-12-08 unless its entry says otherwise. Chapter-internal evidence (run logs, receipts) is cited where it is used and is not repeated here.

**Primary sources**

1. NVIDIA, [Nemotron 3.5 Lightning 30B-A3B NVFP4 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) (current revision; the chapter pins `bee7596`), accessed 2026-12-08. Released August 11, 2026; OpenMDW-1.1; Spark recipe with `marlin`, FP8 KV cache, `nemotron_v3`, `qwen3_coder`, three speculative tokens and `--gpu-memory-utilization 0.85`; training stages (NVFP4 pretraining, MTP, SFT, GRPO, Model Optimizer PTQ with the “Four Over Six” variant). Used in §57.1, §57.3 and §57.4.
2. NVIDIA model cards, accessed 2026-12-08: [Nemotron 3 Nano](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16) (December 15, 2025; NVIDIA Nemotron Open Model License), [Nemotron 3 Super](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16) (March 11, 2026; LatentMoE and MTP), [Nemotron 3 Ultra](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) (June 4, 2026; OpenMDW-1.1), [Nemotron 3 Nano Omni](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning) (April 28, 2026; NVIDIA Open Model Agreement). Used in the §57.1 timeline and licence paragraphs.
3. NVIDIA, [“Nemotron-4 340B Technical Report”](https://arxiv.org/abs/2406.11704), submitted June 17, 2024, accessed 2026-12-08. Base, Instruct and Reward models; NVIDIA Open Model License Agreement; over 98% of alignment data synthetic. Used in §57.1.
4. NVIDIA, [“Nemotron-H: A Family of Accurate and Efficient Hybrid Mamba-Transformer Models”](https://arxiv.org/abs/2504.03624), submitted April 4, 2025, accessed 2026-12-08. Most self-attention layers replaced by Mamba layers; 8B and 56B/47B models. Used in §57.1.
5. vLLM project, [tool calling, v0.27.1](https://github.com/vllm-project/vllm/blob/v0.27.1/docs/features/tool_calling.md), accessed 2026-12-08. `required` uses structured outputs and guarantees “one or more tool calls”. Used in §57.5.
6. NVIDIA, [Get Started with Nemotron 3.5 Lightning (NIM 2.0.10)](https://docs.nvidia.com/nim/large-language-models/2.0.10/get-started/advanced/get-started-nemotron-3.5-lightning.html), accessed 2026-12-08. Profiles are selected for the detected GPU; the GB10 BF16 example uses `--gpu-memory-utilization 0.75`. Used in §57.9.
7. OpenAI, [Codex configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference), and aider, [OpenAI compatible APIs](https://aider.chat/docs/llms/openai-compat.html), accessed 2026-12-08. Used in §57.6.
8. EleutherAI, lm-evaluation-harness, [`docs/interface.md`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md), accessed 2026-12-08. `local-chat-completions` with the full chat-completions route. Used in §57.7.

**Secondary sources to expand with**

- Chapter 25 (state-space models, speculative decoding), Chapter 41 §41.8 (NVFP4) and Chapter 43 (GRPO) in this tutorial.
- Gu and Dao, “Mamba: Linear-Time Sequence Modeling with Selective State Spaces”, for the recurrent-state layer family.
- The Nemotron 3 family white paper, Nano report, Super technical report, Ultra report and DSpark report linked in §57.1 and §57.3.

**Unverified claims**

- The vLLM v0.27.1 tool-calling page read today documents the Qwen3-Coder parser as `qwen3_xml`; `qwen3_coder` comes from the model card recipe and this chapter's run logs, not from that page.
- Not re-opened in this pass, so (unverified) today: the family white paper and the Nano, Super, Ultra and DSpark reports; the NVIDIA-NeMo repository, training guide and TensorRT-LLM cookbook; the pinned DSpark card; the speech card; the OpenMDW-1.1 text; the Megatron Bridge and PEFT pages; the ggml-org GGUF repository; the `docs.vllm.ai` v0.27.1 pages (HTTP 429 today) and the other v0.27.1 source files; the Claude Code gateway and Open WebUI guides.

Previous: [Chapter 56: Running local LLMs on the DGX Spark ←](56_running_local_llms.md)

Next: [Chapter 38: Study guide: how to learn all of this →](38_study_guide.md)
