# Chapter 56: Running local LLMs on the DGX Spark

> **Level:** 301. Assumes Chapters 22 §22.11, 25 §25.11, 30, 33 and 41; use Chapter 27b for networking and Chapter 28b for Linux services.
> **Goal:** Explain, launch, measure and stop a local language-model service; choose its memory, format, runtime and API settings from evidence.
> **Code:** [`code/local_llms/`](../code/local_llms/README.md), with CPU tests, a small client, a streaming benchmark, a bounded launcher and a serving profile. Evidence: `runs/56/REPORT.md` (local/historical artifact omitted). · notebook: [notebooks/nb56_running_local_llms.ipynb](../notebooks/nb56_running_local_llms.ipynb)

---

## 56.1 Why run models locally, and what are you running?

> **Mental model**
>
> `files → tensors in memory → repeated forward passes → tokens → HTTP events`
>
> **Model:** A local LLM service keeps weights resident and translates requests into decoder work.
> **Replace:** “Installing a chat application installs intelligence” with “the application chooses a checkpoint, executes it, and presents its output.”
> **Do now:** Identify which of those four arrows you could test independently.

Running locally gives you control over the model files, prompt handling, runtime, network exposure and experiment schedule. You can inspect raw output, select a quantization, compare speculative decoding with a baseline, and retain the complete configuration that produced an answer. Those controls are especially useful for a researcher. A hosted endpoint rarely exposes the kernel choice or lets you replace the serving scheduler.

Local execution also makes a bounded offline workflow possible. Once weights, tokenizer, configuration and runtime are present, a loopback server can process requests without fetching the model again. That does not make every surrounding application offline: a browser interface, agent tool, telemetry client or model downloader can still contact external systems. State the boundary precisely. In this chapter, the inference endpoint is loopback-bound and the Docker model loader uses Hugging Face offline mode. We did not perform a packet-capture audit of every process on the workstation.

There are costs. You become responsible for fitting the model, startup failures, compatibility, updates and evaluation. A larger local model may be slower than a hosted service; a smaller one may fail tasks the hosted service solves. Electricity and machine occupancy replace some per-request charges, but your time remains a cost. The useful question is therefore: *which local deployment gives the required behavior at an acceptable latency and operating burden?*

The author's earlier experiments are our starting evidence. The retained comparison report (local/historical artifact omitted) describes the following **archived measurements from 2026-09-25 on this Spark**, not today's measurements:

| Deployment | What executes | Overall delivered tok/s | Median first content, seconds |
|---|---|---:|---:|
| Qwen3.8 Unsloth mixed NVFP4/FP8 | vLLM, MTP depth 4 | 17.00 | 0.176 |
| HauhauCS Qwen3.8 Q6_K_P | Patched llama.cpp, FastMTP depth 3 | 14.44 | 0.473 |
| HauhauCS Qwen3.8 Q8_K_P | Same runtime, different quantization | 13.38 | 0.496 |
| Nemotron 3.5 Lightning | vLLM, DSpark depth 3 | 93.77 | 0.109 |

The protocol used three prompts twice, each delivering 256 tokens, with one active request and thinking disabled. Rates include the full HTTP request. These are complete deployments with different model weights and, for Nemotron, a different architecture. They do not establish a quantization-only speedup or a quality ranking. We reproduce the Qwen and Q6 rows later.

A **checkpoint** is the saved learned tensor values plus the configuration needed to interpret them. A **tokenizer** maps text to integer IDs and back. A **chat template** encodes roles, message boundaries, tools and generation markers as a token sequence. A **runtime** loads the tensors and executes supported operations. A **server** adds request validation, scheduling, streaming, metrics and lifecycle management. A **client** sends messages and decides what to do with the result. Keep those nouns distinct while debugging.

The underlying autoregressive loop is familiar from Chapter 19. Encode the prompt; run **prefill**, processing its tokens and creating reusable state; obtain the next-token distribution; choose a token; run another forward pass conditioned on the extended sequence; stop at an end marker or output budget. During inference the model is not training itself on your question. The checkpoint generally remains unchanged. Conversation history is request state, and the KV cache is a computational shortcut, not permanent learning.

An OpenAI-compatible API supplies a common *wire contract*: named routes, JSON fields, response objects and streaming conventions. “Compatible” has a scope. A server can support ordinary Chat Completions while lacking Responses, a particular tool-choice form, multimodal input or a structured-output feature. A health endpoint proves readiness according to that server; it does not prove that a client’s full protocol works. Chapter 35 §35.10 separates a model proposing a function call from the application executing it. The same separation matters here.

Read the history as an investigation rather than a setup script. The rebuild guide (local/historical artifact omitted) records a cleanup, later deletion of `~/Research`, and older deployment recipes. Its statements are dated. The later deployment plan records reconstruction, then validation. Neither “deleted in September” nor “left running after validation” describes the present machine without inspection. The retained guide contains 556 lines.

The source collection also includes broad AI reading notes and an English usage sheet for “analyze.” Those provide context, not serving benchmarks. The technically decisive records are the launcher arguments, immutable artifact identities, raw validation logic and comparison protocol. Distinguishing a plan, an observation and an interpretation is already research practice.

### 🧠 Think: the question behind this chapter

This chapter asks how the working local deployments operate and how to generalize them. The research question is: **can weight-traffic arithmetic explain the broad latency differences, and where does the serving implementation change that prediction?** Start with the bandwidth argument in [Chapter 22 §22.11](22_scaling_and_systems.md#2211-inference-systems) and the verification idea in [Chapter 25 §25.11](25_efficient_attention_and_ssms.md#2511-speculative-decoding). The [speculative-decoding explainer](../paper/explainers/leviathan_speculative_decoding_2211.17192.md) provides paper context if present in your checkout.

A deliberately crude proxy divides the archived 262 GB/s read bandwidth by approximately 23.4 GB of checkpoint files, yielding 11.20 token steps/s. It ignores which tensors are read, kernel overhead, KV traffic and accepted speculative tokens. The table in §56.1 also shows an archived 17.00 tok/s for Qwen from September 25. Does a speed measured once on this machine predict the next session? Predict three things for a fresh session today: its delivered rate; whether four-token MTP places it above the proxy; and whether two sessions run back to back will differ by more or less than two repeats of one prompt inside a session.

Prediction: ____ tok/s, because ____; the between-session gap will be larger / smaller than the within-session repeat gap (write it in your log before continuing).

## 56.2 The memory and bandwidth arithmetic for this box

> **Mental model**
>
> `capacity: all resident bytes ≤ memory budget`  
> `latency: bytes read per step ÷ sustainable bytes/s`
>
> **Model:** Capacity decides whether a model can run; traffic and computation decide how fast a request progresses.
> **Replace:** “It fits, so it will be fast” with two separate budgets.
> **Do now:** Write separate estimates for weights, growing request state and runtime overhead.

Linux reports this machine's usable memory in binary units. `free -g` means GiB, although the hardware is often described with decimal GB. One GiB is $2^{30}$ bytes; one GB is $10^9$ bytes. Do not combine a GiB allocation and decimal GB/s bandwidth without converting. CPU, GPU, desktop and filesystem cache share the physical memory system. This is not an ordinary discrete GPU with an independent pool of host RAM that can be added to “VRAM.”

[run on the Spark] The initial host snapshot, assembled from two of the authoring session's first commands (both retained in `runs/56/codex.log`; the per-session logs record later `free -g` samples with slightly different free/cache columns):

```bash
hostname
uname -m
free -g
```

```text
example-gpu-host
aarch64
               total        used        free      shared  buff/cache   available
Mem:             121           3         101           0          18         118
Swap:             15           0          15
```

The **available** column estimates memory that applications can use without swapping, including reclaimable cache. The **free** column excludes cached pages and is therefore not the same operating signal. A large model read may leave page cache behind after serving stops. If available memory returns while free memory stays lower, that alone is not a GPU leak.

For $P$ parameters stored at $b_w$ bytes per parameter, the ideal weight payload is $P b_w$. BF16 uses two bytes, FP8 one, and a packed four-bit value half a byte. Actual files also contain scales, higher-precision tensors, metadata, padding and sometimes a draft model. A mixed NVFP4/FP8 checkpoint cannot be sized exactly by multiplying every advertised parameter by half a byte. Conversely, a Hub file viewer's count of packed tensor elements is not necessarily the original learned parameter count.

For ordinary full-attention layers, storing keys and values for $T$ tokens and $B$ active sequences costs

$$M_{KV}=2BLH_{KV}d_hTb_{KV}.$$

Here $L$ counts attention layers, $H_{KV}$ is the number of key/value heads, $d_h$ their dimension, and $b_{KV}$ bytes per cache element. The leading two counts K and V. Query heads do not all require independent cached keys when grouped-query attention shares them. This is why using the query-head count can badly overestimate a GQA cache. See [Chapter 22 §22.4](22_scaling_and_systems.md#224-the-kv-cache) and [Chapter 41 §41.7](41_quantization_and_deployment.md#417-kv-cache-quantization-a-separate-growing-memory-bill).

Consider an illustrative model with 32 attention layers, eight KV heads, head dimension 128 and BF16 cache. It needs $2\cdot32\cdot8\cdot128\cdot2=131072$ bytes per token. At 32,768 tokens, one sequence requires 4 GiB of K/V; at 262,144, 32 GiB. FP8 halves those payload numbers before scales and allocation overhead. This is an architecture example, not a universal “8B cache size.”

Qwen3.8's documented layout has 16 full-attention layers interleaved with linear-attention blocks, four KV heads and head dimension 256. Its full-attention KV component therefore differs from applying the formula to all 64 blocks. Recurrent-state allocations and speculative state remain additional terms. [from docs: model layout](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4). Hybrid models require a sum over layer types, not one full-attention formula copied blindly. Chapter 25 §25.9 explains why a state-space model can retain a fixed-size recurrent state instead of every past key and value.

For a single sequence, short-context, non-speculative decode, a useful weight-only roofline is

$$r_{\mathrm{ideal}}=\frac{262\times10^9}{P_{\mathrm{active}}b_w}\quad\text{tokens/s}.$$

The numerator is the tutorial's **archived measured read bandwidth**, rounded from 261.9 GB/s. It is not the hardware marketing peak, and we did not rerun the memory benchmark here. The denominator approximates weights read for one token step. Dense models activate essentially all decoder blocks; a mixture-of-experts model selects only some experts. All expert weights generally still have to fit, so **total** parameters govern weight capacity while **active** parameters are a rough traffic proxy. Routing, shared parameters, uneven expert access and caches make that proxy imperfect.

[run on the Spark] Reproduce all arithmetic with CPU Python:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/local_llms/arithmetic.py
```

```text
3B       bf16 weights=  6.0 GB (  5.6 GiB) ideal= 43.67 tok/s
3B       fp8  weights=  3.0 GB (  2.8 GiB) ideal= 87.33 tok/s
3B       int4 weights=  1.5 GB (  1.4 GiB) ideal=174.67 tok/s
8B       bf16 weights= 16.0 GB ( 14.9 GiB) ideal= 16.38 tok/s
8B       fp8  weights=  8.0 GB (  7.5 GiB) ideal= 32.75 tok/s
8B       int4 weights=  4.0 GB (  3.7 GiB) ideal= 65.50 tok/s
30B-A3B  bf16 weights= 60.0 GB ( 55.9 GiB) ideal= 43.67 tok/s
30B-A3B  fp8  weights= 30.0 GB ( 27.9 GiB) ideal= 87.33 tok/s
30B-A3B  int4 weights= 15.0 GB ( 14.0 GiB) ideal=174.67 tok/s
70B      bf16 weights=140.0 GB (130.4 GiB) ideal=  1.87 tok/s
70B      fp8  weights= 70.0 GB ( 65.2 GiB) ideal=  3.74 tok/s
70B      int4 weights= 35.0 GB ( 32.6 GiB) ideal=  7.49 tok/s
```

**What fits, and how fast, on the Spark?** Interpret the computed table with this capacity table; speed entries above are idealized ceilings under stated assumptions, not measured model results.

| Model family | BF16 capacity judgment | FP8 capacity judgment | Packed int4 capacity judgment |
|---|---|---|---|
| 3B dense | Ample weight headroom | Ample | Ample; kernel overhead may dominate |
| 8B dense | Weight payload comfortably fits | More request-state headroom | More headroom; evaluate quality |
| 30B-A3B MoE | Weight payload fits physical RAM; tight under a half-memory server budget | Easier under that budget | Easiest payload; scales and mixed tensors matter |
| 70B dense | Weight payload exceeds usable RAM | Physically plausible, exceeds this chapter's half-memory server allocation | Payload fits; KV, runtime and speed still constrain use |

A half-memory vLLM setting is an execution budget, not permission to consume all remaining host memory in a second service. The 30B BF16 example has very little room within that reservation for graphs, activations or cache even though the machine's total physical memory is larger. “Fits” here never means “this exact checkpoint/runtime/context combination has been validated.”

Batching changes the arithmetic. If one matrix operation serves several sequences, the same loaded weights contribute to several output tokens. Aggregate tok/s can increase even while each user waits longer. Speculative decoding changes the unit of work differently: the target verifies several proposed positions together, potentially delivering multiple accepted tokens per expensive target pass. A result above a one-token-per-weight-read proxy is not a violation of memory bandwidth. It is evidence that the proxy does not describe the actual work unit. Treat the roofline as a prediction you can lose, not a fact: the 🧠 question asks whether this arithmetic explains the measured latencies. For Qwen it predicts 11.20 token steps/s; §56.5 measures 22.09 delivered tok/s, about twice that. That rules out the one-token-per-full-weight-read model as a description of this deployment. It does not say which omitted term — speculative acceptance, the subset of tensors actually read, or file bytes that never enter decode — accounts for the factor of two; the chapter has no measurement that separates them.

Long prompts add two more terms. Prefill processes many input tokens, often with compute-efficient matrix multiplication. Subsequent attention reads accumulated KV state. Thus a short-prompt decode roofline cannot predict a nearly full context window's time to first token. Chapter 33 §33.4's batch sweep and `bench_decode.py` show this distinction experimentally. Always say whether you measured prompt processing, output decoding, total request time or aggregate throughput.

## 56.3 Formats and quantization in practice

> **Mental model**
>
> `container format → quantized tensor representation → selected execution kernel`
>
> **Model:** A weight file describes stored values; the runtime chooses how hardware computes with them.
> **Replace:** “NVFP4 file means native FP4 execution everywhere” with an inspected kernel path.
> **Do now:** Pair every format label with a runtime and a startup-log observation.

**Safetensors** is a tensor container format, not a numeric precision. A safetensors checkpoint may contain BF16 arrays, FP8 arrays, packed quantized values and scale tensors. The architecture configuration says what those tensors mean. Quantization metadata says how packed representations should be interpreted. Tokenizer files and the chat template determine how user messages reach the network. A directory with only one weight shard is therefore not necessarily a runnable model.

BF16 retains a wide exponent range with fewer fraction bits than FP32. FP8 represents fewer values and normally needs suitable scaling. Four-bit schemes make the representable set smaller again. A simple uniform integer quantizer stores an integer plus scale and possibly zero point; NVFP4 uses a floating codebook and hierarchical scaling. Chapter 41 §§41.2–41.4 derives error and calibration; §41.8 explains NVFP4. Here the practical lesson is to inspect the precise quantizer configuration rather than infer it from a filename.

A **weight-only** path keeps the weights compressed but computes with higher-precision activations. `W4A16` means four-bit weight representation and sixteen-bit activations. It does not mean every intermediate is four-bit, nor that the accelerator must execute native FP4 matrix multiplication. The Nemotron README explicitly identifies Marlin W4A16 on GB10. NVIDIA's model card independently lists the Spark recipe's MoE backend as `marlin` and its native FP4 tensor-core path as absent for that recipe. [from docs: deployment table](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4).

Do not generalize that observation to every operation on GB10. Our Qwen startup log contains a FlashInfer `fp4_gemm` runner, whereas the cited Nemotron statement describes its selected MoE implementation. Architecture, tensor shape, quantization layout, hardware capability and runtime version jointly choose the kernel. The honest explanation names that tuple. It does not turn one compatibility recipe into a claim that the entire GPU can or cannot perform an operation.

**GGUF** packages tensors and metadata used by llama.cpp. Labels such as Q4_K_M and Q8_0 name particular block quantization schemes; their average stored bytes are not exactly the bare bit count once scales and mixed treatment are included. A higher-bit file generally spends more storage preserving values, but task accuracy must still be evaluated. The author’s HauhauCS files are **Q6_K_P and Q8_K_P**, publisher-specific variants, not the generic Q4_K_M/Q8_0 examples. Keep those names exact when reproducing the run. [from docs: llama.cpp formats and runtime](https://github.com/ggml-org/llama.cpp). For scale, llama.cpp's own [quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) [from docs] measures 4.89, 6.56 and 8.50 bits per weight for Q4_K_M, Q6_K and Q8_0 on Llama-3.1-8B.

GGUF supports a useful operational pattern: one executable loads a selected quantization and places supported layers on CPU, GPU or both. “GPU offload” means assigning layer computation and associated data to the GPU backend. On a unified-memory system this still changes which processor executes kernels and how memory is accessed. Shared physical memory does not erase kernel placement, allocation or synchronization costs. Partial offload is a possible recovery strategy, but it is a different performance configuration from our all-layer GPU run.

**AWQ** and **GPTQ** are quantization methods supported through particular runtime implementations. AWQ uses activation-informed scaling to protect important channels. GPTQ uses an approximate curvature-informed procedure to compensate weight errors. They are not interchangeable synonyms for “int4.” A checkpoint also has group sizes, packing conventions and architecture requirements. vLLM's [quantization support documentation](https://docs.vllm.ai/en/latest/features/quantization/) is the starting compatibility check, followed by a model-specific recipe and the exact installed version. [from docs]. No AWQ/GPTQ GPU performance was measured for this chapter.

A useful provenance record contains original model ID, original revision, quantized uploader, quantized revision, quantization recipe, calibration data description, relevant licenses, file checksums and runtime revision. A checksum proves the bytes match an expected artifact; it does not prove model quality or publisher trust. A signature adds evidence about who signed a manifest only if you independently establish the signing key's identity. HauhauCS's original download and verification scripts preserve that distinction by checking hashes, a fingerprint and manifest signatures.

When a quantization fails, separate three failures. The loader might not recognize the tensor layout. The runtime might recognize it but select an unsupported kernel. Or it might execute successfully and degrade task behavior. The corresponding evidence is a load error, a kernel/runtime error, or an evaluation result. Re-downloading the same bytes addresses only corruption; it cannot repair an unsupported layout or restore information removed by quantization.

## 56.4 The serving landscape

> **Mental model**
>
> `model executor + request scheduler + API adapter + user interface`
>
> **Model:** Products combine different subsets of these layers.
> **Replace:** “Which app is fastest?” with a comparison at the same model, workload and measurement boundary.
> **Do now:** Mark which table entries were actually exercised on this machine.

vLLM is a serving engine with a scheduler designed to use accelerators efficiently. **Paged attention** manages KV storage in blocks rather than reserving one large contiguous region per request. **Continuous batching** lets requests enter and leave an active batch as generation proceeds. **Prefix caching** reuses previously computed state for matching input prefixes. These mechanisms address different costs: allocation waste, scheduling utilization and repeated prefill. They are not three names for faster single-token arithmetic. [from docs: vLLM engine arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/) and [prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/).

Speculative decoding adds a proposer and verifier. An MTP head or draft model suggests tokens; the target verifies them; accepted output is delivered. Acceptance rate depends on prompt and output distribution, explaining why the same deployment can be faster on code than planning prose. A parser is another distinct layer: it converts model-specific generated delimiters into API fields such as reasoning or function calls. Selecting the wrong parser can make a capable model appear unable to use tools.

llama.cpp provides a compact native runtime and `llama-server`. It is a natural choice for GGUF and explicit CPU/GPU placement. Building from source gives access to a pinned commit and model-specific patch, which mattered for HauhauCS FastMTP. That does not make source builds mandatory for every ARM64 deployment. A compatible published binary or container can be simpler; this case used source to control exactly what ran.

SGLang also targets efficient model serving, structured generation and reuse of prefix state. TensorRT-LLM supplies NVIDIA-focused optimized execution and serving components. NIM packages supported inference paths behind a service interface. Those descriptions do not establish support for every newly uploaded checkpoint. Check architecture, dtype, hardware and release together. We did not install or benchmark those alternatives. [from docs: SGLang](https://docs.sglang.io/), [TensorRT-LLM Linux installation](https://nvidia.github.io/TensorRT-LLM/installation/linux.html), [NVIDIA NIM documentation](https://docs.nvidia.com/nim/large-language-models/latest/support-matrix.html).

Ollama combines model distribution, lifecycle management and API access; its compatibility API is explicitly a subset of the OpenAI API. LM Studio provides a desktop-oriented way to select and serve local models. These applications can wrap underlying execution backends, so their convenience does not remove the format/kernel questions. Open WebUI is primarily a client interface: connecting it to vLLM does not create a second inference engine unless separately configured to do so. [from docs: Ollama API](https://docs.ollama.com/api/openai-compatibility), [LM Studio requirements](https://lmstudio.ai/docs/app/system-requirements), [Open WebUI with vLLM](https://docs.vllm.ai/en/latest/deployment/frameworks/open-webui/).

| Stack | Throughput / latency evidence here | Formats and features | ARM64/Spark status | Operational effort |
|---|---|---|---|---|
| vLLM | Fresh Qwen measurement in §56.5 | HF checkpoints; supported quantizers; batching, parsers, metrics | Pinned ARM64 image executed | Moderate: match model, kernel and flags |
| llama-server | Fresh Q6 measurement in §56.6 | GGUF; CPU/GPU placement; API, metrics, speculation | Native CUDA binary executed | Moderate; patch provenance adds work |
| SGLang | Unmeasured; no numeric rank | HF model serving, prefix reuse, structured output | Exact model/build unverified here | Moderate; validate installation matrix |
| TensorRT-LLM | Unmeasured; no numeric rank | Supported architectures and optimized NVIDIA paths | Linux aarch64 listed in the [support matrix](https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html); exact recipe unverified | Higher recipe/build specificity |
| NIM | Unmeasured; no numeric rank | Packaged supported inference profiles | Profile-specific; exact local combination unverified | Simpler supported path, less arbitrary flexibility |
| Ollama | Unmeasured | Managed models and local API; backend-dependent features | Linux ARM64 distribution [documented](https://docs.ollama.com/linux) | Low initial setup; inspect model settings |
| LM Studio | Unmeasured | GUI model management and local serving | Current requirements list Linux ARM64; not installed/tested | Low initial GUI burden |
| Open WebUI | Inherits server inference latency | Browser conversations over configured APIs | Client/service deployment not tested here | Adds another network and data-storage layer |

The ARM64 entries intentionally separate a distributable product from a validated GB10 model recipe. A wheel can install on ARM64 while lacking the kernel your architecture needs. A generic Linux GUI can launch while its accelerator backend is unsuitable. NVIDIA's [Spark vLLM playbook](https://github.com/NVIDIA/dgx-spark-playbooks/tree/main/nvidia/vllm) and [llama.cpp playbook](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/llama-cpp/README.md) narrow the platform question, but our pinned source and runtime logs decide this reproduction.

Choose the smallest stack that lets you ask your experimental question. If you are studying chat templates, the transparent Python server from Chapter 33 is easier to inspect. If you need efficient repeated API requests, use a serving engine. If you need a specific GGUF and publisher patch, use the native path. A browser interface can follow after the API works. Adding it first creates another place where timeouts, history formatting and model names can be wrong.

## 56.5 Case study A: Qwen NVFP4 with vLLM in Docker

> **Mental model**
>
> `host driver + CDI → container runtime → read-only checkpoint + writable cache → API`
>
> **Model:** Docker packages userspace; it does not replace the host GPU driver or own all machine memory.
> **Replace:** “A detached container is a bounded experiment” with “the owner process must retain the GPU lock through cleanup.”
> **Do now:** Locate the trap that removes the container before the lock is released.

The original Qwen launcher (local/historical artifact omitted) is short enough to audit. Read it alongside `common.sh`; variables hide important choices. The checkpoint revision is `f0b7c9e722f5565102fff8481c99e4d86ae099c7`. The image is pinned by digest, and the runtime identifies itself as vLLM 0.27.1. The selected model alias is `qwen38-unsloth-nvfp4`. An alias is an API name, not proof of the artifact behind it: record both.

Before launching, the script validates a context preset and a speculation mode. `32k` maps to 32,768 total context tokens; `256k` maps to 262,144. The default MTP configuration proposes four tokens. `none` removes the speculative configuration, providing a useful diagnostic baseline. It verifies the main and MTP files exist, refuses overlap with the named Nemotron container or HauhauCS service, refuses an existing managed container, and checks the host port. These guards improve the user experience; the shared lock provides serialization among cooperating jobs.

The chapter harness copies the launchers into `runs/56/`, redirects reports there and copies the existing compilation cache into the workspace. Model files remain read-only in their original location. The benchmark copy changes only the output directory. All original files under `research_notes/` remain untouched. This matters because the original helpers intentionally write to `~/data/reports`, outside the chapter's work boundary.

The Docker portion, flag by flag:

| Original option | What it does and why it appears |
|---|---|
| `--detach` | Starts the server in the background; the harness remains responsible for its lifetime |
| `--name qwen38-nvfp4-local` | Gives inspection and cleanup a precise object name |
| `--label local.qwen38.managed=nvfp4` | Lets the original stop script refuse an unrelated container |
| `--platform linux/arm64` | Selects the host-compatible image architecture |
| `--device nvidia.com/gpu=all` | Requests the NVIDIA CDI device definition and required GPU access |
| `--shm-size 8g` | Sets shared-memory filesystem capacity; this is not an immediate extra GPU allocation |
| `--user UID:GID` | Makes cache writes belong to the host user rather than root |
| `--security-opt no-new-privileges:true` | Prevents gaining privileges through executable privilege transitions |
| `--publish 127.0.0.1:8019:8000` | Publishes container port 8000 only on host loopback port 8019 |
| `/model` bind, `readonly` | Exposes the pinned checkpoint without permitting runtime edits |
| `/cache` writable bind | Persists compilation artifacts across runs |
| image digest | Selects immutable image content rather than a moving tag |

CDI means **Container Device Interface**: a named device description supplies the device nodes and associated configuration a container needs. It is the mechanism configured on this host, rather than an assumption that every Docker installation uses identical GPU flags. Chapter 30 §§30.2–30.6 explains the host-driver/container-userspace boundary and [Docker/CDI inspection](30_containers_and_ngc.md#304-what-is-on-your-spark-docker-29-the-toolkit-and-cdi).

The environment variables also have distinct jobs. `HOME=/tmp` gives libraries a writable home inside the container. `HF_HOME=/cache/huggingface` selects Hugging Face cache placement; `HF_HUB_OFFLINE=1` prevents implicit Hub fetching through that library. `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR` and `CUDA_CACHE_PATH` separate caches owned by different compilation layers. `VLLM_NO_USAGE_STATS=1` and `DO_NOT_TRACK=1` request the corresponding telemetry behavior; neither is a network firewall. Cache directories are disposable acceleration artifacts, but we preserve them to reproduce warm-start behavior.

After the image, arguments go to vLLM rather than Docker:

| vLLM option | Meaning in this deployment |
|---|---|
| `/model` | Filesystem checkpoint path inside the container |
| `--served-model-name` | Model ID clients put in request bodies |
| `--host 0.0.0.0 --port 8000` | Listen in the container's network namespace; host publication remains loopback |
| `--max-model-len 32768` | Upper bound on combined input and generated context |
| `--gpu-memory-utilization 0.50` | Sets the engine memory-planning fraction; not GPU compute utilization |
| `--max-num-seqs 1` | Bounds concurrent active sequences for this single-user measurement |
| `--max-num-batched-tokens 8192` | Bounds tokens scheduled per iteration, including prefill chunks |
| `--language-model-only` | Disables the multimodal execution path for this text experiment |
| `--no-enable-prefix-caching` | Explicitly disables prefix reuse in the qualified Qwen configuration |
| `--no-async-scheduling` | Uses the recorded synchronous scheduling path |
| `--enable-auto-tool-choice` | Allows the tool parser to expose automatic model-selected calls |
| `--tool-call-parser qwen3_coder` | Interprets the model's tool-call representation |
| `--reasoning-parser qwen3` | Separates supported reasoning delimiters from final content |
| `--default-chat-template-kwargs` | Makes thinking disabled unless a request deliberately changes it |
| `--generation-config vllm` | Starts from vLLM defaults rather than publisher generation settings |
| `--override-generation-config` | Sets normal-chat temperature, nucleus/top-k filtering and penalties |
| `--speculative-config` | Enables the four-token MTP proposal/verification path |

An easy transcription error would be adding `--enable-prefix-caching` or `--kv-cache-dtype fp8` because they appear in the Nemotron recipe. **Neither appears in this Qwen launcher.** Its README says checkpoint metadata supplies quantization and FP8 cache settings. The fresh log resolves `kv_cache_dtype=torch.float8_e4m3fn` and names `FlashInferCutlassNvFp4LinearKernel` for NVFP4 GEMM, giving direct evidence beyond the file label. `--kv-cache-dtype fp8`, when explicitly used by a supported configuration, changes cached K/V representation, not weight precision. `--enable-prefix-caching` enables reuse of matching prefix state, not a larger context limit. The requested concepts matter, but the chapter must teach the flags that actually ran.

`--max-num-batched-tokens` is often confused with `--max-model-len`. A long prompt may be processed in several scheduled chunks, so the iteration budget can be smaller than the request's total context. `--max-num-seqs` is another axis: limiting it reduces concurrency without necessarily shrinking an individual request. Start with the recorded values; change one dimension while tracking memory, latency and correctness. Current option semantics are documented in [vLLM's engine reference](https://docs.vllm.ai/en/latest/configuration/engine_args/) [from docs]; our logs establish the pinned version's accepted command.

[run on the Spark] The full lifecycle command was:

```bash
flock ~/file.transformer/.gpu.lock timeout --signal=TERM 600 \
  bash runs/56/session.sh qwen
```

Selected real output, with complete stdout retained in `runs/56/qwen/session.log`:

```text
START 2026-10-06T15:55:51-05:00
Loading and compiling; check ./health.sh or docker logs -f qwen38-nvfp4-local
READY 2026-10-06T15:56:59-05:00 load_seconds=68
pid, process_name, used_gpu_memory [MiB]
650009, VLLM::EngineCore, 59120 MiB
STOP 2026-10-06T15:58:10-05:00 elapsed_seconds=139
CONTAINER ID   IMAGE     COMMAND   CREATED   STATUS    PORTS     NAMES
pid, process_name, used_gpu_memory [MiB]
```

An empty compute-app table after the final header means no compute application was reported. Desktop graphics are a separate category. The harness also records all user units; the ordinary desktop services remain, while no model service is active. “No user services active” would have been inaccurate: PipeWire and other desktop services were running before our work.

| Qwen observation [run on the Spark] | Result |
|---|---:|
| Readiness after launch | 68 seconds |
| Host available before / ready / after benchmark / stopped | 118 / 55 / 54 / 118 GiB, rounded by `free -g` |
| Compute allocation at readiness | 59,120 MiB reported by NVIDIA |
| Exact-answer request | `SPARK_READY`, finish `stop` |
| Stream | Content received, usage received, `[DONE]` present |
| Explanation median | 23.79 delivered tok/s |
| Code median | 26.29 delivered tok/s |
| Planning median | 17.95 delivered tok/s |
| Overall six-request rate | 22.09 delivered tok/s |

The exact-answer response counted 19 prompt tokens and four completion tokens. Notice that the compute allocation greatly exceeds the checkpoint file payload. vLLM reserved capacity for state and runtime work. At the same time, NVIDIA's process allocation and Linux's available-memory delta are not identical accounting systems; do not subtract them and call the difference unexplained weight memory.

The whole session took 139 seconds, including startup, requests, monitoring and removal. The lock remained held for that lifecycle. Wrapping only `docker run -d` in `flock` would release the lock immediately while inference continued. Likewise, timing out a `docker logs -f` process does not stop a detached server. The harness installs cleanup before launching and explicitly stops/removes the named container. This is a lifecycle property, not a cosmetic shell convention.

## 56.6 Case study B: HauhauCS and a systemd user service

> **Mental model**
>
> `pinned source + pinned patch → native binary → transient user unit → llama-server`
>
> **Model:** systemd owns the process lifetime and logs; llama.cpp owns model execution.
> **Replace:** “A service must be installed permanently” with a manually started transient unit.
> **Do now:** Identify the binary, GGUF, draft sidecar and unit as four separate artifacts.

The HauhauCS build script (local/historical artifact omitted) pins llama.cpp commit `4df29be4f4c3673f428170fda944a5b19f743bb8`. It first preserves unpatched baseline executables, then verifies and applies the publisher FastMTP patch and preserves the patched executables separately. This allows a meaningful fallback without rebuilding the entire CUDA codebase. The main and sidecar artifacts use Hub revision `993a5971fda8f30dd1b7eb2654792ba4415c7460`.

The source build's CMake options explain what was produced. `-G Ninja` selects the build executor. `CMAKE_BUILD_TYPE=Release` requests an optimized build. `GGML_CUDA=ON` enables the CUDA backend. `CMAKE_CUDA_ARCHITECTURES=121-real` selects machine code for the GB10 architecture rather than assuming an x86-oriented prebuilt package. `BUILD_SHARED_LIBS=OFF` helps the preserved executables retain their matching llama/ggml implementation. It does not make CUDA, the C library and every OS dependency disappear. `LLAMA_BUILD_UI=OFF` and `LLAMA_BUILD_TESTS=OFF` avoid those local build targets; the validation notes warn that this historical build still bundled upstream UI assets.

These are inspected build settings, **not a fresh compilation in this chapter**. Rebuilding was unnecessary because the existing binary ran. Architecture alone was not the sole reason for compiling: the exact publisher patch was also required. [from docs: NVIDIA native Spark recipe](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/llama-cpp/README.md). The source artifacts explain the more specific historical choices.

The `serve.sh` script maps `q6` to Q6_K_P and `q8` to Q8_K_P. Its `none` mode selects the baseline binary; `fastmtp` selects the patched binary and a separate draft GGUF. The sidecar's “32K” names its vocabulary size, not its context capacity. Confusing those two counts would lead you to invent a context limitation that the filename does not express.

| llama-server setting | Purpose |
|---|---|
| `--model`, `--alias` | Selects the GGUF and separately names its API identity |
| `--host 127.0.0.1 --port 8018` | Native process listens only on host loopback |
| `--ctx-size 32768 --parallel 1` | Explicit context budget and one request slot |
| `--n-gpu-layers all --split-mode none` | Offloads supported layers to the single GPU |
| `--flash-attn on` | Selects the supported efficient attention path |
| `--fit off --no-context-shift` | Prevents automatic fitting or silent sliding away of earlier context |
| `--cache-type-k f16 --cache-type-v f16` | Keeps the K and V caches at sixteen-bit precision |
| `--batch-size 2048 --ubatch-size 512` | Separates logical batch capacity from physical processing chunks |
| `--load-mode none` | Follows the publisher's no-mmap choice: “no special loading mode” instead of the default `auto` (mmap where supported) |
| `--threads 10` | Sets CPU worker participation; it does not describe GPU parallelism |
| `--jinja --metrics` | Enables the embedded template and metrics endpoint |
| reasoning flags and template kwargs | Select parser/output behavior while defaulting thinking off |
| sampler flags | Set normal-chat defaults; benchmark requests override them explicitly |
| `--spec-type draft-mtp` and draft options | Load the sidecar, offload its layers, propose up to depth 3 |

The service launcher uses `systemd-run --user --unit=... --collect --property=Type=exec`. This creates a transient unit in the user's service manager. `Type=exec` makes process-execution failure distinguishable from merely accepting a start job. `TimeoutStopSec=30` bounds the unit's normal stop grace period. `WorkingDirectory` points at the copied project. `--collect` permits the unit to disappear after it stops. We did not install a unit file into dotfiles or enable boot startup.

An equivalent conceptual unit has `[Service]`, `Type=exec`, `WorkingDirectory=...`, `ExecStart=.../serve.sh q6 32k fastmtp` and `TimeoutStopSec=30`. Treat that as a description of the transient properties, not a second unit to install. **Linger** controls whether a user's manager may continue independently of login sessions; it is unnecessary for this bounded experiment and was not changed. Chapter 28b §28b.10 explains user services and session lifetime.

Our execution surface initially lacked the user-bus environment. The observed socket existed at `/run/user/1000/bus`; setting `XDG_RUNTIME_DIR` and `DBUS_SESSION_BUS_ADDRESS` for the command made inspection work. This was an shell environment issue, not proof that systemd was broken. On another host, derive the actual UID and runtime directory rather than blindly copying `1000`.

[run on the Spark] The bounded reproduction:

```bash
flock ~/file.transformer/.gpu.lock timeout --signal=TERM 600 \
  bash runs/56/session.sh llama
```

Selected actual output:

```text
START 2026-10-06T15:58:30-05:00
Running as unit: qwen38-hauhaucs-local.service; invocation ID: d1f89a923fd442c690667661abe25ede
READY 2026-10-06T15:58:54-05:00 load_seconds=24
pid, process_name, used_gpu_memory [MiB]
652454, /home/learner/data/runtimes/llama.cpp-hauhaucs/fastmtp/bin/llama-server, 27325 MiB
STOP 2026-10-06T16:00:24-05:00 elapsed_seconds=114
CONTAINER ID   IMAGE     COMMAND   CREATED   STATUS    PORTS     NAMES
pid, process_name, used_gpu_memory [MiB]
```

The service returned `{"status":"ok"}`, reported context 32,768 and produced `SPARK_READY`. Its stream completed. The matched benchmark delivered 17.65 tok/s overall; explanation/code/planning medians were 18.31, 22.14 and 14.27. Host available memory was 118 GiB before launch, 89 at readiness, 85 after the benchmark and 117 immediately after stop. These are rounded samples, not peak-memory measurements.

The archived engine-only Q6 result of 15.94 tok/s used a different timing boundary and prompt protocol. Compare today's 17.65 with the archived **14.44 whole-request** row instead. Different fine-tunes, precision, runtime and speculation all confound a Qwen-vLLM versus HauhauCS comparison. The result helps choose between complete deployments; it does not identify which single implementation choice caused the difference.

## 56.7 Case study C: Nemotron 3.5 Lightning

> **Mental model**
>
> `all experts resident → selected experts + recurrent/attention state → DSpark verification`
>
> **Model:** Sparse activation can reduce per-token work without reducing total resident weights to the active count.
> **Replace:** “30B means the same decode traffic in every architecture” with total-versus-active accounting.
> **Do now:** Explain why A3B affects the traffic estimate but not the full checkpoint capacity estimate.

Nemotron is the third operating example, with the detailed family and runtime treatment reserved for [Chapter 57](57_nemotron.md). The deployment README (local/historical artifact omitted) records a 30B-total, approximately 3B-active hybrid model. The main revision is `bee7596271d1495f6992ae224aefde4410e816b8`; the DSpark draft revision is `8a0177116d138011e63103110f136ec0ca09ebbf`. The same pinned ARM64 vLLM image serves it on loopback port 8020.

[Chapter 57](57_nemotron.md) applies this serving lifecycle to one model family and measures a speculative-decoding toggle: 97.82 versus 79.80 tokens per second ([§57.5](57_nemotron.md#575-run-it-a-bounded-experiment-with-preserved-evidence)).

Its recipe differs materially from Qwen. It explicitly selects `--moe-backend marlin`, `--kv-cache-dtype fp8`, prefix caching, the FlashInfer Mamba backend, aligned Mamba cache mode, the `nemotron_v3` reasoning parser and three speculative tokens. Publisher generation configuration is retained, with normal sampling overrides. That retains the publisher EOS IDs rather than treating Qwen's generation settings as universal. [from docs: NVIDIA checkpoint and Spark recipe](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4).

The archived matched result was 93.77 delivered tok/s and 0.109-second median first content. A one-pass no-DSpark baseline was 68.45 tok/s. The difference motivates controlled experiments; it is not a universal speculative speedup because repetition, generation settings and run conditions were not fully isolated. The archived loaded target/draft allocation was approximately 19.47 GiB before additional cache and runtime allocations. NVFP4 storage did not mean native FP4 execution for the selected Marlin MoE path.

Archived long-context checks returned three embedded codes from 27,585 input tokens in 4.404 seconds and 239,577 input tokens in 75.203 seconds. The publisher advertises a larger native limit, but those are the local tested inputs. A successful synthetic recall case establishes neither perfect document understanding nor useful latency at the advertised maximum. The long-context task and tokens differ slightly from Qwen because the tokenizer differs.

We inspected the scripts and existing files but **did not start Nemotron in this chapter**. Its performance and functional numbers here remain explicitly archived; a fresh Chapter 57 run must carry its own date, workload and cleanup evidence. Most importantly, the archived unconstrained `tool_choice:"required"` problem is still a compatibility limitation until retested. Section 56.8 explains the recorded single-call workaround and why disabling speculation did not fix the original symptom.

## 56.8 The API in practice

> **Mental model**
>
> `messages → template → tokens → generated deltas → content / reasoning / tool calls`
>
> **Model:** The client consumes structured protocol events, not just text appearing in a terminal.
> **Replace:** “HTTP 200 means success” with “the requested operation completed under its contract.”
> **Do now:** Find the finish reason, usage object and stream terminator in a saved response.

A Chat Completions request identifies a model and supplies a list of messages. The roles distinguish instructions, user input, assistant output and tool results. The server applies the model's template; the request is not normally a raw concatenation of strings. If you manually insert special role tokens and also ask the server to apply a template, you can accidentally template twice. That can change behavior while leaving the HTTP request syntactically valid.

[run on the Spark, inside the bounded Qwen session] The exact-answer call was equivalent to:

```bash
curl --noproxy '*' -fsS --max-time 20 \
  http://127.0.0.1:8019/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-unsloth-nvfp4","messages":[{"role":"user","content":"Reply with exactly: SPARK_READY"}],"max_tokens":32,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}'
```

The response's actual content and accounting fields, extracted without rewriting their values:

```json
{"role":"assistant","content":"SPARK_READY","refusal":null,"annotations":null,"audio":null,"function_call":null,"reasoning":null}
{"prompt_tokens":19,"total_tokens":23,"completion_tokens":4,"prompt_tokens_details":null}
```

`usage` counts tokens according to the served tokenizer and runtime protocol. It is not a count of words or SSE chunks. Template and tool-definition tokens can contribute to the input. Reasoning can consume output budget even when the final answer is short. Model-specific fields may expose more detailed accounting, but never infer them from an application's visual display.

The [30-line Python client](../code/local_llms/client.py) implements the same non-streaming boundary with the standard library. It creates a JSON body, adds an optional bearer key from `LOCAL_LLM_API_KEY`, bypasses ambient HTTP proxies for the explicit endpoint, sets a timeout and parses the response. `content()` extracts text while `chat()` returns the complete object. A tool-only response may have null content; retaining the object prevents the application from confusing that with a complete empty answer. The client is intentionally small; retries, conversation persistence and tool execution belong in an explicit application layer.

**Server-sent events**, or SSE, frame a stream as textual event records separated by blank lines. A Chat Completions stream often begins with a role-only delta, then content fragments, then a finish reason and a usage event, followed by `[DONE]`. A fragment is not guaranteed to equal one token. Network buffering can combine output from several tokens, and empty role events must not count as time to first content.

[run on the Spark, inside the same session] The streaming request added `stream:true`, `stream_options:{"include_usage":true}` and curl's `-N` option, which disables curl's output buffering:

```bash
curl --noproxy '*' -fsSN --max-time 20 \
  http://127.0.0.1:8019/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen38-unsloth-nvfp4","messages":[{"role":"user","content":"Reply exactly STREAM_READY"}],"max_tokens":16,"stream":true,"stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":false}}'
```

Actual final frames from `runs/56/qwen/stream.txt`:

```text
data: {"id":"chatcmpl-872cd960367c1de3","object":"chat.completion.chunk","created":1791320219,"model":"qwen38-unsloth-nvfp4","choices":[],"usage":{"prompt_tokens":16,"total_tokens":19,"completion_tokens":3},"system_fingerprint":"vllm-0.27.1-040f2134"}

data: [DONE]
```

A stream that ends after some text but before its termination event is incomplete. The benchmark rejects it rather than publishing an inflated tokens-per-second result. It also rejects unexpected reasoning or tool deltas because this particular benchmark measures text-only generation. An agent client should instead assemble those deltas by their indices and IDs, preserving argument strings until the complete call can be parsed.

For **JSON-schema output**, send `response_format` with type `json_schema`, a schema name, the schema and the supported strictness setting. The original validator asks for an object with integer property `result`, requires that property and disallows extra properties. It then parses the answer and expects `{"result":42}` for an addition task. Schema-constrained generation can enforce syntax; it does not prove that the selected integer is mathematically correct. Check both structure and semantic value. [from docs: vLLM structured output and API fields](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/).

A later [run on the Spark] exercised the delivered generalized launcher with the
same Qwen profile, then the new client, a short benchmark and `api_probe.py`:

```bash
MODEL_DIR=/home/learner/data/models/qwen38-unsloth-nvfp4/f0b7c9e722f5565102fff8481c99e4d86ae099c7 \
MODEL_NAME=qwen38-unsloth-nvfp4 PROFILE=qwen38 CONTEXT=32768 \
XDG_RUNTIME_DIR=/run/user/1000 \
DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus \
  bash code/local_llms/serve_vllm.sh bash runs/56/qwen_general_client.sh
```

Selected actual output:

```text
START 2026-10-06T16:12:59-05:00
READY
JSON schema: PASS
Tool round trip: PASS
2026-10-06T16:14:01-05:00
CONTAINER ID   IMAGE     COMMAND   CREATED   STATUS    PORTS     NAMES
```

The schema response parsed to the expected sum and finished naturally. The
function proposal supplied `a=17,b=25`; the probe added them in Python,
returned `42` with the matching call ID and checked the final answer. Raw
responses are retained in `runs/56/qwen-schema.json` and the two tool JSON
files. This is fresh evidence for these cases, not a comprehensive schema or
agent reliability evaluation.

A tool call has a similar separation. The application sends a function name, description and argument schema. The model proposes a call. The client checks the name, parses and validates arguments, executes an allowed function, then appends a `tool` message with the matching `tool_call_id`. The following model turn uses the returned result. Our source validators choose a harmless integer-add function; they do not execute arbitrary shell text emitted by the model. Chapter 35 §35.10 develops this loop, and §35.7 explains how retrieval can be another tool rather than a new inference engine.

The archived Nemotron limitation is instructive. With unconstrained `tool_choice:"required"`, it repeated calls until the output budget. This happened with DSpark both enabled and disabled. Therefore “turn off speculation” was a useful control but not a sufficient fix. Automatic selection and named selection completed. Named selection could return `finish_reason:"stop"` while still containing `message.tool_calls`, so inspect both fields.

For the validated **single required call**, the original request added:

```json
{
  "tool_choice": "required",
  "stop": ["</tool_call>"],
  "include_stop_str_in_output": true
}
```

[expected from archived validation; not rerun here] Retaining the closing tag allows the parser to finish one call. The client then sends the tool result in a new turn. This restricts the response to one call; it is not a repair for arbitrary parallel required-tool workflows. Preserve the failing unconstrained case as a regression probe. Removing it from the “supported operation” suite should not erase its existence.

For reasoning, the source helpers send `chat_template_kwargs:{"enable_thinking":true}` and reserve more output tokens. That field is a runtime extension, not a universally portable OpenAI parameter. Normal chat defaults to thinking off in these launchers. A reasoning parser can expose a separate `reasoning` or `reasoning_content` field; a client that reads only `content` can appear stalled while reasoning tokens are arriving. Keep final-answer latency and first-any-output latency distinct when comparing modes.

Sampling settings also need explicit interpretation. Temperature controls the distribution's sharpness; top-p keeps a probability-mass prefix; top-k restricts candidate count; repetition and presence penalties discourage selected repeated behavior. Temperature zero is used for a greedy comparison, not as a claim that all floating-point kernels, runtimes and speculative paths produce bit-identical answers. `max_tokens` limits generated output; `max_model_len` limits total context. A long history leaves less output headroom. Reject context overflow deliberately rather than assuming the server will summarize for you.

Connecting applications adds another compatibility test:

| Client | Endpoint/configuration pattern [from docs] | Required qualification |
|---|---|---|
| Codex CLI | Custom `model_providers` entry with `base_url`, alias, `wire_api="responses"` | Completed Responses stream and a harmless full tool round trip |
| Claude Code | `ANTHROPIC_BASE_URL` set to server origin; model aliases mapped to served name | Working Anthropic Messages endpoint, not merely Chat Completions |
| aider | `OPENAI_API_BASE` set to the server's OpenAI-compatible base (for vLLM, ending in `/v1`); model is `openai/<served-name>` | Correct editing protocol, context settings and a small reviewed task |
| Open WebUI | Configure an OpenAI-compatible connection to the server's `/v1` base | URL reachable from the WebUI process and correct model discovery |

The [official Codex configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference) documents Responses as the provider wire protocol. A candidate provider definition would name `local_spark`, use `http://127.0.0.1:8019/v1`, select `qwen38-unsloth-nvfp4`, set `requires_openai_auth=false` for this unauthenticated loopback service, and disable WebSockets unless tested. Keep it in a deliberately selected user-level profile appropriate to the installed CLI. This chapter neither changes the author's normal Codex configuration nor claims a fresh Codex integration test. Older source notes describe other profiles and ports; they are not a current compatibility certificate.

The [vLLM Claude Code guide](https://docs.vllm.ai/en/latest/serving/integrations/claude_code/) documents its Messages adapter and the `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_SONNET_MODEL` and `ANTHROPIC_DEFAULT_HAIKU_MODEL` mappings. The [aider guide](https://aider.chat/docs/llms/openai-compat.html) documents `OPENAI_API_BASE=<endpoint>` and the `openai/` model prefix; the `/v1` suffix is our inference from vLLM's route layout, not text on that page. These integrations are **unverified locally**. They are configuration references, not commands with invented successful output.

For Open WebUI in a container, `127.0.0.1` refers to that container, not the host. Do not “fix” this by exposing the unauthenticated model on every host interface. Choose a deliberate private network arrangement from Chapter 27b §27b.8, or run the client in a namespace that can access the host loopback endpoint. The [vLLM integration page](https://docs.vllm.ai/en/latest/deployment/frameworks/open-webui/) establishes API support; it does not override the network boundary of this lab.

## 56.9 Operating it

> **Mental model**
>
> `inspect → acquire lock → launch → prove readiness → use → preserve logs → stop → verify`
>
> **Model:** A reliable service is a lifecycle with evidence, not a command remembered from last month.
> **Replace:** “The port closed, so everything is cleaned up” with process, container, unit and memory checks.
> **Do now:** Name which process will stop the server if your client fails.

The chapter's generalized `serve_vllm.sh` owns this lifecycle. It acquires the shared lock, re-executes under a ten-minute timeout, checks for existing containers, GPU compute processes, the HauhauCS service and an occupied port, then starts one labeled container. It checks readiness for at most eight minutes. It accepts an optional client command to run after readiness; when that command exits, cleanup stops and removes the container. Without a client command it waits for the container until the bounded session ends.

The generic profile does not guess a model's reasoning parser, quantization or speculative method. The Qwen-specific profile reproduces those choices explicitly. Parameters include `MODEL_DIR`, `MODEL_NAME`, `CONTEXT`, `PORT`, `UTIL` and `IMAGE`; utilization is validated to remain positive and at most 0.5. The image must be an inspected vLLM digest and `--pull never` prevents an implicit image download. The generic helper is a teaching launcher, not a universal auto-detection system for every model architecture.

There are two coordination mechanisms. Named-service guards catch known conflicts and explain them. The `flock` lock serializes participating GPU jobs across this repository. Neither prevents an unrelated application that ignores the lock from starting later. We also inspect NVIDIA compute processes before launch; if another researcher is using the GPU, wait rather than stopping their work. The timeout is the final runtime bound, with cleanup installed inside it. A server restarted by an independent service manager could outlive an unrelated client timeout, which is why ownership must remain explicit.

Loopback binding narrows who can directly connect, but it is not user authentication against other local processes. On the host, the Docker port mapping is `127.0.0.1:8019:8000`; inside the container, vLLM listens on all container interfaces so Docker can forward to it. The native server binds host loopback directly. Chapter 27b §27b.3 explains address/port pairs and §27b.7 explains SSH forwarding.

For a laptop client, the documented pattern is an SSH local forward from a chosen laptop loopback port to the Spark's `127.0.0.1:8019`. Use a preconfigured SSH host alias and `ExitOnForwardFailure=yes`; keep the tunnel process owned by the terminal session. Then point the laptop client at its own forwarded port. This tunnel was **not run here**, so there is no fabricated transcript. Do not paste a private SSH endpoint into published configuration examples.

Logs answer different questions. `docker logs` captures the container's stdout/stderr, including loader and compilation messages. `journalctl --user -u` shows the transient unit's records and termination. A model API error may be present in one while an application hides it in a generic “request failed” message. Preserve startup and shutdown logs before removing runtime objects. Original stop helpers save logs and remove only labeled containers; our evidence harness does the equivalent under the workspace boundary.

Metrics provide aggregate evidence. Prometheus exposition contains named counters, gauges and histogram components. A counter accumulates events; a gauge describes current state; histogram `_sum` and `_count` permit a mean over an interval, but not a percentile by themselves. Compare counter deltas around a workload rather than attributing a whole service lifetime to the last request.

[run on the Spark, while Qwen was healthy] The harness fetched:

```bash
curl --noproxy '*' -fsS http://127.0.0.1:8019/metrics
```

Selected exact metric lines:

```text
vllm:generation_tokens_total{engine="0",model_name="qwen38-unsloth-nvfp4"} 1545.0
vllm:request_success_total{engine="0",finished_reason="stop",model_name="qwen38-unsloth-nvfp4"} 3.0
vllm:request_success_total{engine="0",finished_reason="length",model_name="qwen38-unsloth-nvfp4"} 6.0
vllm:request_success_total{engine="0",finished_reason="error",model_name="qwen38-unsloth-nvfp4"} 0.0
vllm:request_prefill_time_seconds_sum{engine="0",model_name="qwen38-unsloth-nvfp4"} 1.2975356970018765
vllm:request_decode_time_seconds_sum{engine="0",model_name="qwen38-unsloth-nvfp4"} 69.14567461900151
```

Those totals include smoke requests and warm-up as well as benchmark requests. The six `length` completions correspond to the fixed output budgets; hitting that limit is expected in this speed test, but would fail an exact structured answer that needed to finish naturally. The metrics snapshot is retained verbatim for readers to inspect labels and units.

Memory reservation should leave room for desktop use and temporary allocations. Decreasing context reduces requested state capacity; decreasing scheduled tokens can reduce prefill working memory; lowering the utilization budget can reduce reserved cache capacity. These are not interchangeable fixes. On a shared-memory workstation, swapping is not an attractive inference acceleration strategy. Record `MemAvailable` and swap occupancy over time; our rounded snapshots establish recovery but cannot prove the maximum allocation between samples.

Upgrades should produce a new tuple: image digest, checkpoint revision, runtime flags, template/parser and test results. Keep the old working tuple until the candidate passes the same tests. A tag like `latest` is a lookup name, not a reproducibility identifier. Offline mode prevents an implicit model refresh but does not itself pin a directory's contents. Record hashes and revisions. Compilation caches may be invalidated by changed code or architecture; a cold start must not be compared with a cached start without disclosure.

Back up small configuration, source patches, artifact manifests, schemas, benchmark scripts and raw reports. If you choose not to back up weights, preserve enough provenance and licensing information to reacquire the exact artifact, while accepting that future availability is not guaranteed. A cache is an optimization; personal prompts, annotations and evaluation labels are research data. The historical cleanup guide is valuable precisely because it distinguishes reproducible downloads from irreplaceable local content.

Electricity needs a measured boundary too. [run on the Spark] The harness sampled:

```bash
nvidia-smi --query-gpu=power.draw --format=csv
```

Actual pre-Qwen sample:

```text
power.draw [W]
5.32 W
```

During benchmark requests it sampled the same field with timestamps once per second into `power.csv`. This is GPU-reported power, not wall-socket energy for the entire Spark. A warm post-run “idle” sample can differ from a cold idle sample. To estimate whole-system cost, use a wall meter, integrate power over the actual duty cycle, convert watt-hours to kWh, then multiply by your tariff. The CPU arithmetic script's illustrative 60 W for eight hours gives 0.480 kWh; that is an example, not this machine's measured daily bill.

## 56.10 Validation and benchmarking

> **Mental model**
>
> `readiness ≠ protocol completion ≠ task correctness ≠ general model quality`
>
> **Model:** Every test supports a bounded claim, and the report must preserve that boundary.
> **Replace:** “The model passed validation” with a named suite, workload and failure definition.
> **Do now:** Write one claim your speed table cannot support.

The original `validate.py` scripts provide a good progression. First discover model identity and advertised context. Next require an exact answer. Then check a complete stream, structured JSON, a tool-result round trip, thinking mode and long-input recall. Memory samples accompany the tests. This sequence helps locate failure: a port can be open before loading finishes; a model can generate text while its parser mishandles tools; a short request can work while long context exhausts state capacity.

Read assertions critically. In the shared HauhauCS validator, the JSON case parses the answer and compares the value, but does not make every finish-condition check that the later Nemotron version adds. The thinking check verifies a final answer and stop reason, while the later Nemotron test additionally requires a separate reasoning field. A substring check for `42` is weaker than parsing a uniquely structured final answer. These are useful smoke tests, not a comprehensive proof of semantic reliability.

The long-input test constructs repeated archive text and places known codes near its beginning, middle and later portion. It tokenizes the repeated unit, sizes the document, verifies the actual prompt count and asks for the codes in order. This tests context capacity and retrieval on that construction. It does not test contradictory documents, paraphrased evidence, distracting near-matches or realistic document distributions. Extend it with randomized marker positions and held-out content before making broader claims. Chapter 42 §§42.1–42.4 explains sampling uncertainty and benchmark contamination.

The original `compare_local_models.py` is deliberately different from that functional suite. It sends one excluded warm-up, then explanation, code and planning prompts twice. It fixes the seed, requests greedy non-thinking output and requires exactly 256 generated tokens. The vLLM path adds a unique `cache_salt`; the llama.cpp path disables prompt-cache reuse. The primary rate is

$$r_{\mathrm{delivered}}=\frac{\sum_i N_i}{\sum_i t_i},$$

where $t_i$ begins before the HTTP request and ends after stream completion. The arithmetic mean of per-request rates generally differs. Summing tokens and time answers “how much output did this serial workload deliver per elapsed request second?” It includes prefill and protocol overhead, but excludes model startup and the excluded warm-up.

**TTFT** here means time to first nonempty content delta measured by the client. It includes connection/request overhead, queuing, tokenization, prefill and any buffering before that content arrives. It is not the server's kernel-only prefill time. We use a monotonic clock so wall-clock adjustments do not corrupt durations. Absolute timestamps remain useful for matching logs across processes.

The cleaned `bench_local.py` preserves the source prompts and engine-specific controls, but adds generic mode, a selectable output path, configurable budgets, authentication through an environment variable and stronger SSE framing. Generic mode sends common Chat Completions fields only and labels cache conditions **uncontrolled**. It does not pretend that every OpenAI-compatible endpoint accepts `top_k`, a cache salt or thinking kwargs. `--require-full-budget` turns early EOS into a failed fixed-budget comparison; without it, the actual token count remains valid for an ordinary latency sample.

| Deployment and date | Explanation | Code | Planning | Overall tok/s | Median TTFT s | Evidence |
|---|---:|---:|---:|---:|---:|---|
| Qwen NVFP4, archived 2026-09-25 | 18.32 | 20.24 | 13.79 | 17.00 | 0.176 | Archived comparison |
| Qwen NVFP4, 2026-10-06 | 23.79 | 26.29 | 17.95 | 22.09 | 0.140 | Fresh six-request run |
| HauhauCS Q6, archived 2026-09-25 | 14.82 | 18.15 | 11.74 | 14.44 | 0.473 | Archived comparison |
| HauhauCS Q6, 2026-10-06 | 18.31 | 22.14 | 14.27 | 17.65 | 0.387 | Fresh six-request run |
| HauhauCS Q8, archived only | 13.71 | 16.19 | 11.16 | 13.38 | 0.496 | Not rerun |
| Nemotron DSpark, archived only | 90.73 | 122.60 | 78.05 | 93.77 | 0.109 | Chapter 57 follow-up |

The fresh measurements reproduce the protocol rather than the exact historical speeds. A quieter desktop, clock behavior, thermal state, cache state, output differences and other environmental changes are candidate explanations. We did not isolate them. Two repetitions per prompt are insufficient to characterize a broad latency distribution, and this serial test says nothing about concurrent-user saturation throughput. Preserve raw responses so a later analysis can compare token counts and content rather than speculating from rounded means.

Read this table as a replication question: did the fresh session reproduce the archived rate? The measurement says no, not within any tolerance you would accept: Qwen moved from 17.00 to 22.09 tok/s and Q6 from 14.44 to 17.65, both by about 22–30%. The raw file adds the decisive comparison. Inside the October session, the two repeats of each Qwen prompt differ by at most 0.01 tok/s (**[run here]**, recomputed from `work/chapters/ch56/comparison/qwen.json`: 17.95/17.95, 23.78/23.79, 26.29/26.30). Variation between sessions is therefore hundreds of times larger than variation within one. That rules out using within-session repeats as the error bar for any cross-day comparison, including deployment rankings built from runs on different days. It does not identify the cause of the drift; the 🔬 block measures how much of it appears between two sessions on the same day.

The observed GPU-power samples averaged 34.61 W during Qwen's benchmark and 55.99 W during Q6's benchmark. The recorded ranges were 22.59–35.91 W and 44.36–58.12 W, respectively. There were 70 and 88 samples. Those are sampled NVIDIA GPU power readings over different-duration workloads, not calibrated whole-system energy measurements or an energy-efficiency ranking across model quality.

For model evaluation, the [lm-evaluation-harness API guide](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/API_guide.md) documents `local-chat-completions` [from docs]. Its base URL is the complete Chat Completions route (the chat example is in the harness's `docs/interface.md`), unlike a client's `/v1` base. That page now writes commands as `lm-eval run --model …`; the older `lm_eval --model …` form used below still works because the tool inserts `run` [from docs]. The API guide gives the defaults `max_retries=3` and `tokenized_requests=True`, which the command below overrides. Chat-only APIs do not generally expose the token likelihoods required by log-likelihood tasks. Choose a generation task and explicitly apply chat formatting. A multiple-choice accuracy task implemented through likelihoods is not automatically interchangeable with asking the model to print a letter.

Our optional tiny task uses two local arithmetic examples, exact-match scoring and a short output limit. It exercises the client/harness/server connection, not the model's broad mathematical ability. It avoids an external dataset download and keeps the sample definitions under `runs/56/tasks/`. Section 56.12 retains the small-model runtime failure and its follow-up. Do not relabel this smoke task as a standard benchmark. Chapter 42 §42.6 provides the larger evaluation context.

[run on the Spark; CPU only] The chapter's protocol tests use a local stub HTTP server. They check canned-response parsing, real HTTP transport, SSE comments and multiline frames, missing usage, truncated streams, backend controls, overwrite refusal and shell syntax:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/local_llms/test_local_llms.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```text
..........                                                               [100%]
10 passed in 2.08s
```

The stub sends synthetic events; its very high throughput is not model performance and is never placed in the model-results table. CPU tests prove that our measurement software handles its tested contracts. A live model run is still needed to verify the server's implementation of those contracts.

### A small model, from files to a checked endpoint

The introductory lab reuses the cached `Qwen/Qwen2.5-0.5B-Instruct` revision
`7ae557604adf67be50417f59c2c2f167def9a775`. No weights were downloaded. The two
vLLM attempts failed before readiness, including the eager diagnostic; their
logs remain under `runs/56/general-20261006T160419-665536/` and
`runs/56/general-20261006T160704-670513/`. A smaller checkpoint does not
necessarily exercise the same supported kernels as the successful large one.

For a transparent fallback, `small_lab.sh` starts Chapter 33's
`serve_hf_model.py`. That server loads the tokenizer and causal LM, applies the
chat template, serializes `generate()` calls with a thread lock and converts
output into Chat Completions responses. It deliberately lacks the sophisticated
scheduler and state-management machinery of vLLM. Reading this small server
shows what the API adapter contributes separately from the model's forward
passes. Its timeout and cleanup wrapper keep the GPU experiment bounded.

[run on the Spark] This final lab command ran the health helper, 30-line client,
generic streaming benchmark and local evaluation task:

```bash
CH56_LABEL=small-final bash code/local_llms/small_lab.sh
```

The script saves its server log, benchmark JSON and evaluation output under
`work/chapters/ch56/` (set `CH56_OUT` to choose another folder). The recorded
files from this run are `runs/56/small-final-*`.

Selected real output:

```text
START 2026-10-06T16:12:17-05:00
READY 2026-10-06T16:12:21-05:00 load_seconds=4
{"status": "ok"}
{"object": "list", "data": [{"id": "Qwen/Qwen2.5-0.5B-Instruct", "object": "model"}]}
Ready! Ready to assist you with any questions or tasks you may have. How can I help today?
STOP 2026-10-06T16:12:27-05:00 elapsed_seconds=10
pid, process_name, used_gpu_memory [MiB]
```

The client requested exactly `READY`, but the model added words. Transport and
response parsing worked; exact instruction following did not. This is why a
health helper and a successful HTTP call cannot replace task checks. The three
32-token speed requests completed at 138.92 delivered tok/s overall and
0.019-second median first content. These are a different model, shorter output
budget and uncontrolled prefix condition, so they do not belong in the matched
Qwen3.8 comparison table.

The wrapper's actual harness command, after the server was ready, was:

```bash
env -u OPENAI_API_KEY .venv/bin/python -m lm_eval \
  --model local-chat-completions \
  --model_args 'model=Qwen/Qwen2.5-0.5B-Instruct,base_url=http://127.0.0.1:8019/v1/chat/completions,num_concurrent=1,max_retries=1,tokenized_requests=False' \
  --apply_chat_template --include_path runs/56/tasks --tasks ch56_smoke \
  --limit 2 --output_path runs/56/eval --log_samples
```

[run on the Spark] Actual result:

```text
|  Tasks   |Version|Filter|n-shot|  Metric   |   |Value|   |Stderr|
|----------|-------|------|-----:|-----------|---|----:|---|-----:|
|ch56_smoke|Yaml   |none  |     0|exact_match|↑  |  0.5|±  |   0.5|
```

The saved samples contain `2` for “1 plus 1” and `7` for “2 plus 3,” whose
reference answer was `5`. The latter is a wrong answer, not merely a formatting
mismatch. Preserve it. With two samples, the score and reported uncertainty are
pipeline diagnostics, not a useful estimate of general arithmetic accuracy.
The harness also warns that tokenized requests are disabled, so it does not
check context plus generation length locally; the serving layer remains
responsible for enforcing its own limit.

The initial harness attempt stopped before evaluation because `tenacity` was
missing. We installed `tenacity==9.1.4` in the shared project venv and repeated
the bounded lab. No other package was installed. For your own rerun choose a
new `CH56_LABEL`, because the benchmark refuses to overwrite existing output.
To rebuild the lab on another machine, first obtain the same small checkpoint
through Chapter 46's pinned-download workflow, then keep offline mode for the
measurement. The script intentionally fails if the required cached files are
absent rather than silently downloading an unknown revision.

## 56.11 Choosing a model for a job

> **Mental model**
>
> `task requirements → minimum capability → runtime compatibility → measured operating point`
>
> **Model:** A good choice is a qualified deployment for a workload, not the largest downloadable file.
> **Replace:** “More parameters always win” with a task-quality and latency comparison.
> **Do now:** Define an acceptable answer and a latency limit before selecting a checkpoint.

Start with the job. Extraction from a short document may need strict JSON more than free-form reasoning. A coding assistant needs reliable tool and edit protocols. A long-document question needs evidence retrieval and enough context for the selected evidence. A private notebook assistant may value easy offline restarts. Each changes what “best” means. A model with higher raw output speed can still take longer to solve the task if it loops, needs retries or produces invalid output.

| Job | Initial size/format/runtime direction | Context and behavior to validate | Decision evidence |
|---|---|---|---|
| Learn the serving stack | Cached small instruct model, plain HF weights | Short chat and complete stream | Easy-to-inspect failure and recovery |
| Interactive local chat | Qualified Qwen NVFP4 or Q6 deployment | Modest window, thinking off by default | Actual answer preference plus TTFT |
| High-rate drafting | Sparse-active model such as the archived Nemotron recipe | Speculation acceptance and final-answer quality | Delivered throughput on your prompts |
| Structured extraction | Model with a qualified schema/parser combination | Natural completion, exact schema and values | Invalid-output rate on held-out records |
| Coding agent | Model with a tested tool protocol | Call termination, argument validity, follow-up turn | Completed tasks under constrained permissions |
| Repeated large reference text | Runtime with validated prefix reuse | Prefix identity and cache eviction | Cold versus repeated-document latency |
| Long independent documents | Appropriate context or retrieval pipeline | Actual input count, recall, prefill latency | Full-document task accuracy and cost |
| Quantization research | Same base revision across candidate formats | Matched prompts, quality harness, cache controls | Paired quality and speed differences |

The table gives starting hypotheses, not unconditional product recommendations. The two Qwen deployments differ in fine-tuning as well as quantization. If you want to estimate quantization damage, compare quantizations of the same checkpoint with the same tokenizer/template and an appropriate reference. If you want the most useful local assistant, comparing complete deployments is legitimate, provided you say that is your question.

Hugging Face model repositories offer model cards, files, revisions and licenses. NGC provides NVIDIA containers and model-related artifacts; Chapter 30 §30.5 explains its catalog roles. A familiar repository name does not guarantee the quantized upload came from the original model author. Read the uploader's description, source-model lineage, revision, quantizer settings and evaluation evidence. Download explicit artifacts rather than every variant in a large repository. Our chapter downloaded no new weights.

Licensing has several layers: original weights, a fine-tune, tokenizer or auxiliary assets, runtime code and publisher patches may have distinct terms. Record the actual licenses and any use conditions with the chosen revisions. A permissive runtime license does not grant additional rights to arbitrary weights. An “uncensored” name describes an uploader's positioning; it is not evidence of quality, freedom from harmful behavior or suitability for an unattended agent. Test the behaviors relevant to your application.

A practical acceptance record asks whether the artifact is complete and checksum-verified, the model architecture is recognized, the GPU path is supported, the intended context fits with margin, ordinary and structured requests finish, tool loops terminate, and the chosen client actually works. Then write down the rollback. A known-good smaller deployment is often a better research baseline than a larger one whose parser, template and precision all changed together.

Avoid choosing a huge context window simply because it is advertised. A context limit is a capacity claim; a useful context is a workload result. If only a small fraction of a document answers the question, Chapter 35 §35.8's retrieval pipeline may offer a clearer latency/quality tradeoff. Measure retrieval failures as well as generation failures. Moving text out of the prompt does not make the evidence-selection problem disappear.

## 56.12 Troubleshooting and the research loop

> **Mental model**
>
> `symptom → failing layer → smallest discriminating test → preserved evidence`
>
> **Model:** Change one causal hypothesis at a time and keep the failed case reproducible.
> **Replace:** “Try a newer image and more memory” with a diagnosis tied to logs and workload.
> **Do now:** Choose the first table row matching your evidence, not merely your guess.

| # | Symptom | First discriminating check | Bounded response |
|---:|---|---|---|
| 1 | OOM while loading | Weight payload versus actual memory budget; loader log | Smaller format/model or supported loading path; preserve failed log |
| 2 | OOM during prefill | Prompt size and scheduled-token working set | Reduce batched tokens/context, then repeat the same request |
| 3 | OOM after several clients | Active sequences and KV usage | Reduce concurrency; measure queuing separately |
| 4 | Slow first startup | Compilation and autotune progress | Distinguish cold compile from deadlock; stop at the load deadline |
| 5 | Startup CUDA illegal access | First exception, selected backend, graph capture | Fresh process with one documented diagnostic change |
| 6 | Wrong tool parser | Raw generated delimiters versus configured parser | Use the model's qualified parser and tiny function test |
| 7 | Required-tool loop | Auto/named/required comparison | Preserve failing case; use recorded single-call workaround only where qualified |
| 8 | JSON stops halfway | Finish reason and output budget | Increase output headroom or simplify schema; validate complete object |
| 9 | Grammar-stop warnings | Same request with speculation disabled | Compare completion and warning behavior separately |
| 10 | Port already in use | Listener owner and service identity | Choose another approved port or stop only your known service |
| 11 | CDI device error | Docker/CDI installation and device name | Read Chapter 30; do not substitute random runtime flags |
| 12 | NVIDIA inaccessible in the shell | Host-access read-only check | Separate sandbox access from driver health |
| 13 | User bus unavailable | Runtime directory and actual bus socket | Supply observed command environment; do not install a new service manager |
| 14 | No ARM64 wheel | Package/platform matrix | Use a supported ARM64 image or a justified pinned source build |
| 15 | Executable format error | Binary/image architecture | Replace the architecture mismatch, not the checkpoint |
| 16 | Bad GGUF or shard missing | Manifest, sizes and hashes | Reacquire only damaged/missing authorized artifacts |
| 17 | Unsupported architecture | Config model type and runtime commit | Select a runtime with explicit model support |
| 18 | Mamba backend failure | Model-specific state/backend options | Restore the qualified recipe; transformer-only defaults may not apply |
| 19 | Context overflow | Templated prompt plus output allowance | Shorten history, retrieve evidence or select a validated larger preset |
| 20 | Empty final answer | Reasoning/tool fields and finish reason | Handle structured fields; inspect truncation before retrying |
| 21 | Stream hangs or truncates | `[DONE]`, finish and server log | Reject incomplete measurement; keep partial evidence |
| 22 | Suspiciously fast repeated prompt | Prefix-cache hit/reused-token counters | Salt or disable reuse for a fresh-input comparison |
| 23 | Stale compile cache suspicion | Runtime change and cache-key/log evidence | Try a separate workspace cache; preserve original cache |
| 24 | Cache permission denied | UID/GID and writable mount | Correct ownership/mount selection within your authorized workspace |
| 25 | WebUI cannot connect | URL from WebUI's network namespace | Fix namespace routing while preserving host loopback exposure |

Our small-model attempt supplies a real row-5 example. The pinned vLLM image loaded Qwen2.5-0.5B but failed during the compiled graph path with `CUDA error: an illegal memory access was encountered`. The traceback itself warns that asynchronous CUDA errors can surface at a later call; the visible `empty_cache()` frame is not proof that freeing cache caused the fault. The failed container was removed and its log retained. The next experiment selected eager execution while keeping model and utilization unchanged. It also failed with an illegal memory access during kernel warm-up. Thus disabling graphs did not resolve this configuration. We switched the small lab to the already available Chapter 33 Transformers server; the underlying vLLM failure remains unresolved. Neither a driver change nor a model redownload was justified by these results.

### 🔬 Do: an experiment, end to end

**Research move: replication with a stated tolerance, at two levels of variation.** §56.10's table holds a warning. The same Qwen protocol measured 17.00 tok/s on September 25 and 22.09 on October 6, while the two repeats of each prompt inside the October session agree to 0.01 tok/s. Repeats inside one session therefore cannot serve as the error bar for a comparison across sessions. You measure both spreads yourself, and you set the tolerance before you run.

**Hypothesis.** (1) With one sequence and short prompts, speculative Qwen delivery exceeds the crude 11.20 token-steps/s traffic proxy from 🧠. (2) Two back-to-back sessions on one machine agree within ±10% of their mean, so the session-to-session spread is small next to the gap between the archived and fresh rows. **Prediction.** Copy your 🧠 prediction into `work/chapters/ch56/my-log.md` as a `Prediction:` line before running. (The tracked `work/chapters/ch56/log.md` is the author's evidence log; leave it alone.)

**Design.** Pinned Qwen NVFP4 revision `f0b7c9e722f5565102fff8481c99e4d86ae099c7`; the chapter's bounded launcher with the `qwen38` profile, which reproduces §56.5's flags (32K context, utilization 0.50, one active sequence, MTP proposing four tokens, thinking off by default); `bench_local.py --engine vllm --require-full-budget`, which sends one excluded warm-up, then three prompts twice with seed 1234, greedy sampling, a fresh cache salt per request and exactly 256 output tokens. The independent variable is the session: two complete lifecycles, stopped and restarted. Everything else is held fixed. The baseline for hypothesis (1) is the arithmetic proxy, not a measured no-MTP run: the launcher has no switch for speculation, and the archived no-MTP check (8.84 tok/s, range 8.81–8.88) ran under a 65% memory setting, so it is context, not a matched control.

**Run it** **[run on the Spark]**. Each lifecycle takes `.gpu.lock` itself and stops itself, under a 600-second hard deadline; the reference lifecycle took 139 seconds. Do not wrap the launcher in another `flock`: it would deadlock on its own lock.

```bash
cd ~/file.transformer
export XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus
for s in 1 2; do
  MODEL_DIR=$HOME/data/models/qwen38-unsloth-nvfp4/f0b7c9e722f5565102fff8481c99e4d86ae099c7 \
  MODEL_NAME=qwen38-unsloth-nvfp4 PROFILE=qwen38 CONTEXT=32768 \
    bash code/local_llms/serve_vllm.sh \
    .venv/bin/python code/local_llms/bench_local.py --url http://127.0.0.1:8019 \
      --engine vllm --require-full-budget --output work/chapters/ch56/my-qwen-s$s.json
done
.venv/bin/python - <<'PY' | tee work/chapters/ch56/my-speed.txt
import json, statistics
rates = {}
for s in (1, 2):
    rows = json.load(open(f'work/chapters/ch56/my-qwen-s{s}.json'))['runs']
    rates[s] = sum(x['completion_tokens'] for x in rows) / sum(x['elapsed_s'] for x in rows)
    gap = max(abs(a['delivered_tps'] - b['delivered_tps']) for a in rows for b in rows
              if a['prompt'] == b['prompt'] and a['repeat'] < b['repeat'])
    tps = [x['delivered_tps'] for x in rows]
    print(f"session {s}: overall {rates[s]:.2f} tok/s; per-request {min(tps):.2f}-{max(tps):.2f}; "
          f"largest same-prompt repeat gap {gap:.2f}; median TTFT {statistics.median(x['ttft_s'] for x in rows):.3f} s")
mean = (rates[1] + rates[2]) / 2
print(f"between-session gap {abs(rates[1] - rates[2]):.2f} tok/s ({100 * abs(rates[1] - rates[2]) / mean:.1f}% of mean); "
      f"vs proxy 11.20: {mean / 11.20:.2f}x")
PY
```

`bench_local.py` refuses to overwrite an existing output, so a repeated label fails rather than replacing your first session. The launcher saves each session's server log under a new `runs/56/general-<timestamp>-<pid>/` directory, never over the reference files; copy that path into your log.

**Reference** **[run here]**, the same analysis applied to the archived October 6 session (`runs/56/comparison/qwen.json`, used as both "sessions", so the between-session line is zero by construction):

```text
session 1: overall 22.09 tok/s; per-request 17.95-26.30; largest same-prompt repeat gap 0.01; median TTFT 0.140 s
```

**Metric:** overall delivered tok/s, total completion tokens divided by total full-HTTP seconds over six requests (§56.10), plus median time to first content. **Error bar / variance source:** two levels. Within a session, the largest gap between two repeats of the same prompt (0.01 tok/s in the reference). Between sessions, the gap between your two overall rates. The per-request range (17.95–26.30 in the reference) is mostly the prompt effect, not noise; do not report it as an error bar. **What would change your mind:** an overall rate at or below 11.20 in either session refutes hypothesis (1) for your machine. A between-session gap above 10% of the mean refutes hypothesis (2): it means even back-to-back sessions disagree, so the archived-versus-fresh difference in §56.10 cannot be attributed to anything in particular. If both sessions agree with each other but sit more than 10% from 22.09, your environment differs from the reference's; find out how (image digest, memory setting, desktop load, clocks) before comparing. **What this does not show:** why MTP helps (no matched no-MTP control), task quality, concurrent throughput or long-context behavior.

| Field to record | Reference | Your session 1 | Your session 2 |
|---|---:|---:|---:|
| File-traffic proxy | 11.20 token steps/s | ____ | ____ |
| Overall delivered rate | 22.09 tok/s | ____ | ____ |
| Largest same-prompt repeat gap | 0.01 tok/s | ____ | ____ |
| Median first content | 0.140 s | ____ | ____ |
| Complete fixed-budget requests | 6 | ____ | ____ |
| Between-session gap, % of mean | n/a | ____ | |

Explain why the first two rows rest on different assumptions. A correct prediction with an incorrect mechanism is not a successful explanation: if your rate beats the proxy, say which of its omissions (exact tensors read, kernel overhead, KV traffic, accepted speculative tokens) you think accounts for the difference, and what single run would test it.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** These are two distinct server lifecycles, with the original fixed-budget client protocol. Server logs and compilation caches were routed into this reference folder. Measured output from the new reference folder (local/historical artifact omitted); 7.0343 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
session 1: overall 22.94 tok/s; per-request 19.60-28.75; largest same-prompt repeat gap 0.13; median TTFT 0.166 s; requests=6
session 2: overall 22.81 tok/s; per-request 19.50-28.55; largest same-prompt repeat gap 0.02; median TTFT 0.167 s; requests=6
between-session gap 0.13 tok/s (0.6% of mean); vs proxy 11.20: 2.04x
```

### 🛠 Build: the artefact

Keep `code/local_llms/serve_profile.md` as the reusable experiment specification, and fill a copy of its fields for *your* runs in `work/chapters/ch56/my-results.md`: weight revision, image digest, context, cache precision, speculation, concurrency, sampler, prompt set, clock boundary, failure definition, cleanup proof (the empty `docker ps -a` table) and your filled table above. Beside it keep `my-qwen-s1.json`, `my-qwen-s2.json`, `my-speed.txt`, `my-log.md` and `my-abstract.md`. Compare with the author's portfolio files in `runs/research/reference/ch56/` (`results.md`, `log.md`) and the raw evidence in `runs/56/` — compare, do not copy. Check your work:

```bash
.venv/bin/python - <<'PY'  # the done-when check
import json, pathlib, re
d = pathlib.Path('work/chapters/ch56')
for s in (1, 2):
    rows = json.loads((d / f'my-qwen-s{s}.json').read_text())['runs']  # absent until you run the 🔬 sessions
    assert len(rows) == 6 and all(x['completion_tokens'] == 256 for x in rows), f'session {s}: six full-budget requests'
assert 'between-session gap' in (d / 'my-speed.txt').read_text()
card = (d / 'my-results.md').read_text().lower()
assert 'sha256:' in card and 'f0b7c9e7' in card and 'docker ps' in card, 'my-results.md: image digest, revision, cleanup proof'
log = (d / 'my-log.md').read_text()
assert re.search(r'^Prediction:[ \t]*[^_\s]', log, re.M), 'my-log.md needs the prediction you wrote before running'
assert re.search(r'^Prediction score:.*\b(hit|near|miss)\b', log, re.M | re.I), 'my-log.md needs a scored prediction'
abstract = (d / 'my-abstract.md').read_text()
assert 120 <= len(abstract.split()) <= 180, 'my-abstract.md should be about 150 words'
assert "We reproduced two local language model deployments" not in abstract, 'write your own abstract'
print('Chapter 56 done-when: PASS')
PY
```

**Done when:** that command prints `Chapter 56 done-when: PASS`. On a fresh clone it fails at its first file, because `my-qwen-s1.json` exists only after your first session; it keeps failing until both sessions completed six full-budget requests, your results card names the image digest, the weight revision and the cleanup proof, your log holds a prediction and its score, and your abstract is your own. A reader of `my-results.md` should then be able to identify every input to your number without asking what "tok/s" means.

The code's CPU tests are a separate done condition for measurement mechanics. A green test suite does not replace deployment evidence. Conversely, a working model does not prove the benchmark rejects truncated streams; the stub tests establish that specific behavior.

### 🗣 Speak: explain it out loud

Record a two-minute explanation of *your* sessions using this skeleton: **claim** — single-sequence decode on this box is limited by reading weights, and speculation changes how many delivered tokens each read buys; **why** — every target pass reads most of the active weights again, with little reuse inside one sequence; **evidence** — the 262 GB/s reference, the 11.20 proxy, your two delivered rates and the gap between them; **caveat** — batching, speculative verification, hybrid state and runtime overhead change the simple bound, and two sessions are a small sample of sessions. Finish by distinguishing memory capacity from bandwidth. Whiteboard task: derive $2BLH_{KV}d_hTb_{KV}$ from memory, then draw where prefill, decode and HTTP timing begin and end.

Write a 150-word abstract of your result in `work/chapters/ch56/my-abstract.md`. The author's abstract below covers both deployments; use it as a model of structure, not text to copy:

> We reproduced two local language model deployments on a DGX Spark using pinned artifacts and bounded service lifecycles. A matched client issued three prompts twice, disabled thinking, requested fixed output budgets, and measured complete streaming responses. Qwen NVFP4 delivered 22.09 tokens per second overall, while HauhauCS Q6 delivered 17.65. Median first content latencies were 0.140 and 0.387 seconds, respectively. Both deployments completed exact answer and streaming checks, and cleanup removed their runtime objects. These observations exceed their archived workload rates, but the experiment does not isolate the reason for that difference. The deployments differ in checkpoint, quantization, runtime and speculative implementation, preventing a quantization only interpretation. Weight traffic arithmetic explains useful capacity and latency constraints, while speculative verification changes the relationship between target passes and delivered tokens. Broader task quality, concurrent throughput, and long context behavior require separate evaluation before selecting either deployment for an unattended application in this environment.

Research-discussion questions: **Why not compare only decode kernel time?** *Because the user experiences prefill, queuing and transport too; retain both boundaries when available.* **Does the faster model solve more tasks?** *Unknown from this suite; score held-out tasks and retries.* **What breaks your bandwidth explanation?** *A compute-bound prefill, long-cache traffic, CPU bottleneck or batched/speculative work unit can invalidate the simple proxy.*

**The senior-researcher follow-up** — the one question a senior colleague asks after your two minutes: “Your two sessions agree. Why should I believe the September-to-October difference of 5 tok/s is not just a third session?” *A good answer admits that two back-to-back sessions bound only same-day variation; proposes interleaving sessions across days and machine states (cold boot, desktop load, a long-idle GPU) with the clock state logged; and refuses to attribute the 17.00-to-22.09 change to any cause until the between-day spread is measured.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch56/my-log.md` using the fields of [the research-log template](../code/research/research_log_template.md): date and timezone; question; prediction (the line you wrote before running); setup (revision, image digest, launcher command, server-log directories); result (both sessions, linking `my-speed.txt` and the two JSON files); surprise; decision; next. **Score the prediction** on a `Prediction score:` line: **hit** if your predicted rate is within ±10% of your session-1 rate *and* you called correctly whether the between-session gap would exceed the within-session repeat gap; **near** if the rate was within ±25% or only the spread call was right; **miss** otherwise. Score the mechanism separately: did you predict a rate above the proxy for the right reason? Record one statement the evidence supports and one tempting statement it does not. Keep failure logs beside successful runs, including the small-model graph-capture failure if you reproduce it.

Open questions: Does MTP improve this workload under a controlled paired rerun ([Chapter 25 §25.11](25_efficient_attention_and_ssms.md#2511-speculative-decoding))? How large is the between-day spread, and does it explain the 17.00-to-22.09 change ([Chapter 64](64_ai_research_as_science.md))? How do quality and retries change the speed choice ([Chapter 42 §42.6](42_evaluation.md#426-chat-models-and-llm-as-judge))? Which hybrid-state and draft effects explain Nemotron's operating point ([Chapter 57](57_nemotron.md))?

**Submit for critique.** Render the fixed prompt with your files and paste it into Claude or Codex together with [`rubric.md`](../code/research/rubric.md) (claim precision, design validity, evidence, communication, next step):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch56/my-log.md ABSTRACT=work/chapters/ch56/my-abstract.md \
  RESULTS=work/chapters/ch56/my-results.md RAW=work/chapters/ch56/my-speed.txt \
  > work/chapters/ch56/my-critique_prompt.txt
```

Save the critique and your three-line response (agree / disagree with evidence / next experiment) in `my-log.md`. Do not replace a failed prediction after seeing the answer.

## ✅ Check yourself

1. **Why can weights fit while a service still fails to load?** *State caches, activations, graphs, draft weights and runtime overhead also need memory; the configured budget may be smaller than physical RAM.*
2. **Why does A3B not mean only 3B parameters need storage?** *The active subset changes with tokens; the full expert set generally remains resident.*
3. **Does NVFP4 storage prove native FP4 compute?** *No. Nemotron's Spark recipe selects Marlin W4A16; inspect the model/backend/hardware tuple.*
4. **Why hold the lock after a detached Docker start returns?** *The server still uses the GPU. Ownership must extend through requests and verified cleanup.*
5. **Can you calculate token throughput by counting SSE events?** *No. Events may be empty or carry multiple token fragments; use the reported token count and a defined clock boundary.*
6. **What did disabling DSpark establish about the required-tool loop?** *The failure persisted, so speculation alone did not explain it; the single-call stop workaround has narrower supported behavior.*
7. **Why do the Qwen and Q6 rows not isolate quantization?** *Their checkpoints, runtimes and speculative implementations also differ.*
8. **What does a two-example exact-match harness result establish?** *That those samples traversed the tested pipeline and met its checks, not broad model accuracy or agent reliability.*

## Sources

Every page below was opened on 2026-12-08 unless its entry says otherwise. Chapter-internal evidence (run logs, receipts) is cited where it is used and is not repeated here.

**Primary sources**

1. NVIDIA, [Nemotron 3.5 Lightning 30B-A3B NVFP4 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4), accessed 2026-12-08. DGX Spark row: MoE backend `marlin` (W4A16), no native FP4 tensor-core path; recipe flags `--kv-cache-dtype fp8`, `--mamba-cache-mode align`, `--reasoning-parser nemotron_v3`, three speculative tokens. Used in §56.3 and §56.7.
2. Unsloth, [Qwen3.8-27B-NVFP4 model card](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4), accessed 2026-12-08. Layout 16 × (3 Gated DeltaNet + 1 Gated Attention); 4 KV heads; head dimension 256. Used in §56.2.
3. ggml-org, llama.cpp [README](https://github.com/ggml-org/llama.cpp), [build guide](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) (`-DGGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES`, `-DBUILD_SHARED_LIBS=OFF`) and [quantize README](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) (bits per weight by type), accessed 2026-12-08. Used in §56.3 and §56.6.
4. vLLM project, [quantization overview](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/README.md) and [automatic prefix caching](https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md), read from the repository source of the documentation, accessed 2026-12-08. AWQ, GPTQ, GGUF, FP8 and NVIDIA Model Optimizer checkpoints are listed; prefix caching “caches the KV cache of existing queries”. Used in §56.3 and §56.4.
5. Ollama, [OpenAI compatibility](https://docs.ollama.com/api/openai-compatibility), accessed 2026-12-08. “Ollama supports a subset of the OpenAI API.” Used in §56.4.
6. EleutherAI, lm-evaluation-harness, [`docs/API_guide.md`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/API_guide.md) and [`docs/interface.md`](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md), accessed 2026-12-08. `local-chat-completions`; full chat-completions route as `base_url`; log-likelihood tasks only on completion endpoints. Used in §56.10.
7. OpenAI, [Codex configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference), accessed 2026-12-08. `wire_api`: `responses` is the only supported value; `requires_openai_auth` defaults to false. Used in §56.8.
8. aider, [OpenAI compatible APIs](https://aider.chat/docs/llms/openai-compat.html), accessed 2026-12-08. `OPENAI_API_BASE`, `OPENAI_API_KEY`, `openai/` model prefix. Used in §56.8.

**Secondary sources to expand with**

- Chapter 41 (quantization and deployment) and Chapter 22 §22.4 (KV cache) in this tutorial, for the derivations this chapter uses.
- Kwon et al., “Efficient Memory Management for Large Language Model Serving with PagedAttention” (SOSP 2023): the vLLM paper.
- Lin et al., “AWQ: Activation-aware Weight Quantization” and Frantar et al., “GPTQ”: the two quantization methods named in §56.3.
- NVIDIA DGX Spark playbooks for vLLM and llama.cpp (linked in §56.4 and §56.6).

**Unverified claims**

- The `docs.vllm.ai` pages linked in this chapter (engine arguments, OpenAI-compatible server, Claude Code and Open WebUI integrations) returned HTTP 429 on 2026-12-08 and were not re-read. The flag semantics in §56.5 and the client table in §56.8 rest on the earlier retrieval and on the run logs: (unverified) today.
- The SGLang, TensorRT-LLM, NIM support-matrix, LM Studio and Ollama Linux pages linked in §56.4 were not re-opened in this pass: (unverified) today.

Previous: [Chapter 35: After the paper II: reasoning, agents, retrieval, and mixture-of-experts ←](35_reasoning_agents_rag_moe.md)

Next: [Chapter 57: Nemotron — NVIDIA's open model family, and Nemotron 3.5 Lightning on the DGX Spark →](57_nemotron.md)
