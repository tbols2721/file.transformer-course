# Chapter 33: NVIDIA's AI frameworks and the inference stack: NeMo, TensorRT-LLM, Triton Inference Server, NIM, vLLM, NCCL

> **Level:** 301. Assumes Chapters 11 (Hugging Face), 19 (the lab GPT and its KV cache), 22 (memory, parallelism, inference systems), 24 (post-training) and 30 (containers and NGC).
> **Goal:** Know what each NVIDIA framework is for and when to use it instead of Hugging Face, vLLM or plain PyTorch; run a real local LLM server on your Spark and measure its throughput against the bandwidth bound of Chapter 22.11; and follow cited instructions to go further (TensorRT-LLM, NIM, NeMo, a two-Spark NCCL cluster).
> **Code:** `code/nvidia/serve_hf_model.py` (an OpenAI-compatible server in plain `transformers` + the standard library), `code/nvidia/bench_decode.py` (batch-size sweep and the bandwidth arithmetic), `code/nvidia/export_notes.md` (the exact documented commands for TensorRT-LLM, NIM, NeMo, vLLM and NCCL on this machine), `code/nvidia/test_serve_hf_model.py`.

---

Chapters 27–32 gave you the machine, the environment, containers, CUDA and the profiler. This chapter is about the software NVIDIA ships *on top* of CUDA for the three jobs you already understand from the tutorial: training a Transformer (Chapters 10, 22), fine-tuning one (Chapters 17, 24) and generating from one (Chapters 10.8, 22.11). None of it is new mathematics. Every product below is an engineering answer to a question this tutorial has already asked: how to split a model across GPUs (Chapter 22.10), how to make decoding stop re-reading the whole KV cache (Chapter 22.11), how to run attention without materializing $T\times T$ scores (Chapter 25.2), how to average gradients across machines (Chapter 22.9).

Two labels run through the chapter. **[run on the Spark]** marks what was executed on the reader's DGX Spark (hostname `example-gpu-host`, NVIDIA GB10, driver 595.91.07, CUDA 13.0, `torch 2.14.1+cu130`, `transformers 5.18.0`) on 2026-10-06, with the real output pasted. **[from docs]** marks commands and facts taken from NVIDIA's or a project's documentation and *not* run here, each with its URL. The tutorial's rules allow no container to be pulled or run without the author's approval of that specific image, and no approval existed while this chapter was written, so every container command in this chapter is **[from docs]**.

---

### 🧠 Think: the question behind this chapter

Can batching improve aggregate generation throughput without an equally large increase in per-sequence latency? Kwon and colleagues studied serving throughput and KV-memory management in [PagedAttention](../paper/explainers/kwon_vllm_pagedattention_2309.06180.md). A single-client token rate does not answer that systems question. Before adding a serving product, measure the chapter's plain-transformers baseline and distinguish a fixed batch from a scheduler handling arriving requests. Chapter 22.11 gives the physical limit to predict against: at batch 1 every decode step must read every weight once, so tokens per second cannot exceed memory bandwidth ÷ weight bytes. For the 0.5B model used here (about 988 MB of bf16 weights) and Chapter 28's measured read bandwidth, work that bound out before reading on.

Prediction: ____ (write it in your log before continuing): (a) batch-1 decoding reaches ___ tokens/s, i.e. ___ % of the bound you computed; (b) total throughput at batch 16 ÷ total throughput at batch 1 = ___× (16× would mean batching is completely free).

## 33.1 Why there are so many products

Plain words first. A GPU program for a Transformer has four layers, and NVIDIA sells software at each:

1. **Libraries** that do one thing fast: matrix multiplies (cuBLAS), convolutions (cuDNN), collectives across GPUs (NCCL), fused Transformer layers in 8-bit (Transformer Engine). You met cuBLAS and cuDNN in Chapter 31; PyTorch calls them for you.
2. **Frameworks** that assemble a training or inference loop from those libraries: NeMo and Megatron-Core for training, TensorRT-LLM for inference. These replace the Python loop you wrote in Chapter 19 Step 9 or Chapter 10.8's `generate`.
3. **Servers** that put a framework behind a network port with batching, queues and metrics: Triton Inference Server, and the OpenAI-compatible servers inside TensorRT-LLM and vLLM.
4. **Packaged microservices** that bundle a model, a framework and a server into one container with a version number: NIM.

The further up you go, the less code you write and the less you can change. The further down, the more it is "just PyTorch". Chapter 33.11's decision table is this list read backwards.

---

## 33.2 The map

Every row names the job, what the product replaces or accelerates in this tutorial's terms, its documented status on this machine (aarch64 CPU, Blackwell GB10, compute capability 12.1), and one sentence on when to reach for it. "Status" is what the product's own support matrix says, read on 2026-10-06; sources are numbered and listed after the table. Where a document names DGX Spark explicitly it says so; where it only says "Blackwell" or "arm64" the status is an inference from that, and where nothing is documented the cell says so. The NIM row and the release numbers in §33.5–33.10 were re-read on 2026-12-08. By then the playbook pages under `build.nvidia.com/spark` had been rewritten; details that no longer appear on them are marked **(unverified)** and listed under [Sources](#sources).

| Product | Job | Replaces / accelerates (in this tutorial) | Status on aarch64 + GB10 (cited) | Use it when |
|---|---|---|---|---|
| **NeMo** (Megatron Bridge, AutoModel, NeMo-RL) | training, fine-tuning, RL post-training | Chapter 19's `train_gpt.py`, Chapter 17's LoRA, Chapter 24's SFT/DPO/GRPO, at multi-node scale | Containers `nvcr.io/nvidia/nemo:26.08` and `nemo-automodel:26.08` are multi-arch with linux/arm64 layers [1]; the NeMo docs never mention DGX Spark or GB10; the official DGX Spark fine-tuning playbook uses AutoModel [2] | you need Chapter 22.10's parallelisms on many GPUs, or a tested recipe for a 70B model |
| **Megatron-Core** | the parallelism library under NeMo | implements Chapter 22.10's TP, PP, sequence/context, expert parallelism and FSDP as GPU-optimized building blocks [3] | same containers as NeMo; no DGX Spark statement | you are building your own training framework and want TP/PP/EP without writing them |
| **Transformer Engine** | FP8/MXFP8/NVFP4 Transformer layers | Chapter 18.9's bf16 autocast, one step further: 8-bit (and 4-bit) matmuls on tensor cores | "FP8 precision on Hopper, Ada, and Blackwell GPUs ... On Blackwell GPUs, TE also supports MXFP8 ... and NVFP4" [4]; install prerequisites list "Linux x86_64" only [5]; ships inside the arm64 NGC PyTorch/NeMo containers (26.09 PyTorch container: TE v2.19, "Multi arch support: x86, Arm SBSA") [6] | your training is matmul-bound at bf16 and you want the 2× of FP8 |
| **NCCL** | collectives between GPUs | Chapter 22.9's all-reduce (and all-gather, reduce-scatter, broadcast, send/recv) [7] | in the venv: `nvidia-nccl-cu13 2.30.7`, `torch.cuda.nccl.version() == (2, 30, 7)` [run on the Spark, §33.10]; the DGX Spark NCCL playbook builds it for `sm_121` [8] | automatically, whenever `torch.distributed` runs on CUDA; explicitly for two Sparks |
| **DALI** | GPU data loading / augmentation | Chapter 26's image pipelines; the CPU `DataLoader` | support matrix has a "linux aarch64 SBSA" row with Blackwell, CUDA 13.0, SM 7.5+ [9]; `pip install --extra-index-url https://pypi.nvidia.com nvidia-dali-cuda130` [10] (not attempted) | the input pipeline (JPEG decode, resize) is slower than the model |
| **TensorRT** | compile any network for inference | the per-layer kernel selection and fusion you did by hand in Chapter 32 | support matrix lists "12.1 (DGX Spark)" in its GPU selector and "Ubuntu 24.04 SBSA"; "TensorRT supports NVIDIA hardware with compute capability SM 7.5 or higher" [11]; TensorRT 11.3.0 release notes have a DGX Spark known issue [12] | a fixed-shape network (ViT, CNN, encoder) that must run at minimum latency |
| **TensorRT-LLM** | LLM inference engine | Chapter 25's fused attention kernels + Chapter 22.11's paged KV cache, continuous batching, quantization | "NVIDIA Blackwell: B200, GB200, B300, GB300, DGX Spark" [13]; release 1.2: "DGX Spark Support (Beta): Added beta support for single-node DGX Spark" with a list of validated models [14]; `linux_aarch64` wheels and multi-arch `release:` containers [15] | you serve one model hard and want the fastest NVIDIA-tuned path, FP8/NVFP4 included |
| **Triton Inference Server** | general model server | the HTTP server you build in §33.3, plus versioning, many models, dynamic batching, Prometheus metrics [16] | `nvcr.io/nvidia/tritonserver:26.09-py3` is multi-arch (amd64 + arm64); "Release 26.09 supports CUDA compute capability 7.5 and later ... Blackwell" [17]; no DGX Spark statement | you serve several models (or non-LLM models) behind one endpoint with SLAs |
| **NIM** | prebuilt, versioned LLM microservice | §33.3's server + vLLM or SGLang + a tested model, in one container | support matrix row "NVIDIA-GB10 \| 128 GB (unified memory) \| TP1 profiles (BF16, W4A16, and NVFP4); set NIM_KVCACHE_PERCENT=0.75 on GB10"; NIM 1.14.0 "Added support for DGX Spark hardware" with `-dgx-spark` images [18] | you want a supported, OpenAI-compatible endpoint in one `docker run` and do not need to change anything inside |
| **Dynamo** | multi-node inference orchestration | nothing in this tutorial; it sits *above* vLLM/TensorRT-LLM: disaggregated prefill/decode, KV-aware routing [19] | runs on Kubernetes/Slurm; "If you're running a single model on a single GPU, your inference engine alone is probably sufficient" [19] | a fleet of GPUs serves one model and prefill and decode should scale separately |
| **vLLM** (not NVIDIA's; the author's image) | open-source LLM server | same slot as TensorRT-LLM: PagedAttention, continuous batching | "compute capability 7.5 or higher"; aarch64 wheels in the install docs; no SM 12.x statement [20]; the DGX Spark playbook uses NVIDIA's own `nvcr.io/nvidia/vllm:26.05.post1-py3` build [21] | the default open server; the image is already on this machine (§33.5) |
| **RAPIDS cuDF** | GPU DataFrames | pandas preprocessing of a dataset | "compute capability 7.0+", CUDA 13 with driver 580+; Docker images "multiarch (x86_64 and ARM)" [22]; the DGX Spark porting guide lists cuDF/cuML/cuGraph/XGBoost in its stack [23] | tabular preprocessing is the bottleneck |
| **Nsight Systems / Compute** | profilers | Chapter 32 | "The x86_64 and Arm SBSA target versions of Nsight Systems are also available in the CUDA Toolkit" [24]; Nsight Compute hosts and targets "Linux (aarch64 sbsa)" [25] | always, before optimizing |
| **CUDA Toolkit** | compiler, libraries, headers | Chapter 31 | 13.0 at `/usr/local/cuda-13.0` on this machine [run on the Spark, Chapter 29] | writing kernels or building anything from source |
| **AI Workbench** | project/environment manager (containers, Git, remote GPUs) | Chapter 30's Dockerfiles, by hand | "AI Workbench has no inherent dependencies on GPUs, drivers, or CUDA versions"; no arm64 statement in its support matrix; a DGX Spark playbook installs it on the Spark [26] | you want a GUI over the container workflow |
| **Isaac** | robotics | — | "simulation and robot learning frameworks, CUDA-accelerated libraries, AI models" [27] | robots |
| **Omniverse** | simulation worlds | — | "Tools for developers and AI agents to build simulation-ready worlds for physical AI" [28] | synthetic data, digital twins |
| **Riva** | speech | Chapter 26's Whisper, as a service | "GPU-accelerated SDK for building Speech AI applications" [29] | ASR/TTS at production latency |
| **Clara** | healthcare | — | "AI applications and accelerated frameworks for healthcare developers" [30] | medical imaging, genomics, drug discovery |

**Sources.** [1] https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo/tags and https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo-automodel · [2] https://build.nvidia.com/spark/nemo-fine-tune · [3] https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html · [4] https://docs.nvidia.com/deeplearning/transformer-engine/index.html · [5] https://docs.nvidia.com/deeplearning/transformer-engine/installation.html · [6] https://docs.nvidia.com/deeplearning/frameworks/support-matrix/index.html · [7] https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html · [8] https://build.nvidia.com/spark/nccl · [9] https://docs.nvidia.com/deeplearning/dali/user-guide/docs/support_matrix.html · [10] https://docs.nvidia.com/deeplearning/dali/user-guide/docs/installation.html · [11] https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html · [12] https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/release-notes-11/11.3.0.html · [13] https://nvidia.github.io/TensorRT-LLM/supported-hardware.html · [14] https://nvidia.github.io/TensorRT-LLM/release-notes.html · [15] https://pypi.nvidia.com/tensorrt-llm/ and the `nvcr.io/nvidia/tensorrt-llm/release` manifest · [16] https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html · [17] https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-09.html · [18] https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html and https://docs.nvidia.com/nim/large-language-models/1.14.0/release-notes.html · [19] https://github.com/ai-dynamo/dynamo and https://docs.nvidia.com/dynamo/latest/index.html · [20] https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html · [21] https://build.nvidia.com/spark/vllm · [22] https://docs.nvidia.com/datascience/install/ · [23] https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/software-requirements.html · [24] https://docs.nvidia.com/nsight-systems/InstallationGuide/index.html · [25] https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html · [26] https://docs.nvidia.com/ai-workbench/user-guide/latest/reference/support-matrix.html and https://build.nvidia.com/spark/rag-ai-workbench · [27] https://developer.nvidia.com/isaac · [28] https://developer.nvidia.com/omniverse · [29] https://docs.nvidia.com/deeplearning/riva/user-guide/docs/overview.html · [30] https://docs.nvidia.com/clara/

**How the map lands on this tutorial.** NeMo and Megatron-Core *are* Chapter 22.10: `tensor_model_parallel_size`, `pipeline_model_parallel_size`, `context_parallel_size` and `expert_model_parallel_size` are literally the four ways of cutting the model drawn in that section's diagram, as configuration fields (§33.9). TensorRT-LLM *is* Chapter 25.2's tiled attention and Chapter 22.11's paged KV cache and continuous batching, compiled by NVIDIA for its own tensor cores, with the FP8 and FP4 quantization that Chapter 22.11 ended on. NCCL *is* Chapter 22.9's ring all-reduce; the `2(n-1)S/n` bytes per rank you derived there are what NCCL moves. Nothing in this chapter changes a loss function.

---

## 33.3 Serving a model locally, for real [run on the Spark]

Before any NVIDIA product, the baseline: Chapter 11's three-step pattern (tokenize → model → decode) behind an HTTP port, with nothing but `transformers` and Python's standard library. It is the thing every server in §33.5–33.8 improves on, and you cannot judge the improvement without its number.

**The model.** `Qwen/Qwen2.5-0.5B-Instruct`: a decoder-only chat model, Apache-2.0, "Number of Parameters: 0.49B", "Number of Layers: 24", "Number of Attention Heads (GQA): 14 for Q and 2 for KV", 32K context (https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). In Chapter 19's letters: $d_\text{model}=896$, $L=24$, $H=14$, $H_{kv}=2$, $D_k=64$, $d_\text{ff}=4864$, $V=151{,}936$, tied embeddings, RoPE with $\theta=10^6$ (its `config.json`). Download it into a cache that lives under the project, not in your home directory's default:

```bash
export HF_HOME=~/file.transformer/work/scratch/hf_cache
~/file.transformer/.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct
```
```
✓ Downloaded
  path: /home/learner/file.transformer/runs/hf_cache/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775
real	0m13.615s
-r--r--r-- 1 learner learner 988097824 Oct  6 11:06 .../model.safetensors
```

The recorded path says `runs/hf_cache` because the cache lived there when this ran. With the `HF_HOME` above, yours is under `work/scratch/hf_cache`.

988,097,824 bytes of `model.safetensors` (942 MiB; `huggingface_hub` stores it as a content-addressed blob in the model's own `blobs/` directory (`models--Qwen--Qwen2.5-0.5B-Instruct/blobs/fdf756fa…`) and the snapshot directory holds symlinks, so `du` on the snapshot alone reports only the symlinks, 12K when re-checked read-only on the Spark). That is $494{,}032{,}768$ parameters $\times$ 2 bytes $= 988{,}065{,}536$, plus the file's 32,288-byte header (length prefix + JSON tensor index): the bf16 row of Chapter 11.7's table.

**The server.** `code/nvidia/serve_hf_model.py` has three parts: `load_model` (Chapter 11.3 with `dtype=torch.bfloat16`, the transformers-5 name for what older code called `torch_dtype`), an `Engine` that turns OpenAI-style `messages` into tokens through the model's chat template (Chapter 11.6) and runs `generate` under a lock, and a `ThreadingHTTPServer` with three routes: `GET /v1/models`, `GET /health`, `POST /v1/chat/completions`. The response is the OpenAI shape (`choices[0].message.content`, `usage.prompt_tokens`, `usage.completion_tokens`) plus a `timing` block the real servers do not send. The lock is the point: this server generates **one request at a time**. Everything a production server adds is about removing that lock.

```python
def chat(self, body):
    inputs = self.encode(body["messages"])                       # input_ids (1, T), attention_mask (1, T)
    n_prompt = inputs["input_ids"].shape[1]
    with self.lock, torch.inference_mode():                      # one generate() at a time
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = self.model.generate(**inputs, **self.gen_kwargs(body))   # (1, T + n_new)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
    new = out[0, n_prompt:]                                      # (n_new,)
    text = self.tok.decode(new, skip_special_tokens=True)
    return self.response(body, text, n_prompt, int(new.numel()), dt, finish)
```

Run it on the GPU, under the machine-wide lock of Chapter 27, with the server in the background and `curl` in the foreground (the transcript below came from a longer driver script, `serve_demo.sh`, which also sent requests 2–4 and queried `nvidia-smi`; that script was not kept in the repository, so the command here reproduces the server start and request 1 only):

```bash
cd ~/file.transformer && export HF_HOME=~/file.transformer/work/scratch/hf_cache
flock .gpu.lock bash -c '
  mkdir -p work/chapters/ch33
  .venv/bin/python code/nvidia/serve_hf_model.py --model Qwen/Qwen2.5-0.5B-Instruct --port 8033 > work/chapters/ch33/server.log 2>&1 &
  until curl -s http://127.0.0.1:8033/health >/dev/null; do sleep 1; done
  curl -s http://127.0.0.1:8033/v1/chat/completions -H "Content-Type: application/json" -d "{
    \"model\": \"Qwen/Qwen2.5-0.5B-Instruct\", \"temperature\": 0, \"max_tokens\": 128,
    \"messages\": [{\"role\": \"user\", \"content\": \"Why is the sky blue? Answer in two sentences.\"}]}"
  kill %1'
```
```
loaded Qwen/Qwen2.5-0.5B-Instruct in 0.9s: 494.0M params, 942 MiB of weights in torch.bfloat16, device cuda
torch.cuda.memory_allocated = 950 MiB
serving Qwen/Qwen2.5-0.5B-Instruct at http://127.0.0.1:8033/v1/chat/completions
== server up after ~5s (pid 98794)
== GET /v1/models
{"object": "list", "data": [{"id": "Qwen/Qwen2.5-0.5B-Instruct", "object": "model"}]}
== request 1 (greedy, 128 max tokens)
{
    "id": "chatcmpl-bc21166d8a8f",
    "object": "chat.completion",
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "The sky appears blue because it reflects sunlight directly from the Earth's surface, which scatters and disperses light into various colors, including blue. This scattering of light causes the blue color to appear as we see it on the horizon."}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 40, "completion_tokens": 48, "total_tokens": 88},
    "timing": {"seconds": 0.3261, "tokens_per_s": 147.2}
}
== request 2 (greedy, 256 max tokens, longer answer)
{"usage": {"prompt_tokens": 47, "completion_tokens": 256, "total_tokens": 303}, "timing": {"seconds": 1.7249, "tokens_per_s": 148.42}}
A KVM (Key-Value Memory) cache is a data structure used in machine learning models, ...
== GPU memory while serving
pid, process_name, used_gpu_memory [MiB]
98794, .venv/bin/python, 1289 MiB
== request 3 (streaming, first 3 events)
data: {"id": "chatcmpl-6ab9b8344419", "object": "chat.completion.chunk", ..., "choices": [{"index": 0, "delta": {"content": "Sure! "}, "finish_reason": null}]}
data: {"id": "chatcmpl-6ab9b8344419", ..., "delta": {"content": "Here's "}, ...}
data: {"id": "chatcmpl-6ab9b8344419", ..., "delta": {"content": "the "}, ...}
== request 4: three concurrent clients (the lock serializes them)
39 tok {'seconds': 0.264, 'tokens_per_s': 147.75}
58 tok {'seconds': 0.4369, 'tokens_per_s': 132.77}
10 tok {'seconds': 0.1135, 'tokens_per_s': 88.07}
```

Read it line by line, because each line is a number you will compare against a product:

- **Load: 0.9 s, 942 MiB of weights, 950 MiB allocated** right after loading, before the warm-up request (`load_model` prints it; the few extra MiB are non-parameter buffers and allocator rounding). `nvidia-smi` charges the process **1,289 MiB**: the extra ~340 MiB is the CUDA context, cuBLAS workspaces and the caching allocator's reserve (Chapter 31). On this machine `nvidia-smi` shows "N/A" for total memory use because the GPU has no framebuffer of its own, which the DGX Spark known-issues page documents (https://docs.nvidia.com/dgx/dgx-spark/known-issues.html); per-process numbers still work.
- **Single-stream speed: 147–148 tokens/s** for a 48-token and a 256-token answer. The two agree because the prompt is short: prefill of 40–47 tokens is one forward pass, a few milliseconds, and the rest is one decode step per token. §33.4 shows the decode step alone at 6.5 ms = 153.5 tokens/s; the server's number is slightly lower because it includes prefill and the sampling bookkeeping of `generate`.
- **The 10-token answer ran at 88 tokens/s.** Same model, same step time; the fixed cost of the prefill (32 prompt tokens, `server.log`) is spread over fewer generated tokens. "Tokens per second" is a function of the answer length. Servers quote *time to first token* (the prefill) and *inter-token latency* (the decode step) separately for this reason.
- **Concurrency did not help.** Three clients arrived together and were served one after another; each got full single-stream speed and the third waited for the first two. Total throughput was 147 tokens/s however many clients connect. §33.4 shows that the GPU could have served all three in one batch at almost the same per-step time. This is the first evidence for the 🧠 question: three concurrent clients raised total throughput by nothing, which rules out concurrency *alone* as a throughput lever for this server; only batching the clients into one decode step can share the weight reads.
- **Streaming works** (`"stream": true` yields server-sent events with `delta.content`, the OpenAI format), and is independent of speed: it changes when the client sees tokens, not how fast they are made.
- **The answer to "what is a KV cache" is wrong** ("KVM (Key-Value Memory) cache"). A 0.5B model served fast is still a 0.5B model. Nothing in this chapter makes a model smarter; Chapters 22.12 and 33.9 are about what size you can afford.

---

## 33.4 The batch sweep and the bandwidth bound [run on the Spark]

Chapter 22.11 made an argument: at batch 1, each decode step must read every weight once, so the step cannot take less than (weight bytes ÷ memory bandwidth), and extra sequences in the batch are almost free until the arithmetic catches up. The earlier argument used the vendor’s 273 GB/s and estimated 19.5 tokens/s for a 7B model; the canonical 262-GB/s read ceiling gives 18.7 tok/s (Chapter 28 §28.12). This section retains its separate measured copy proxy for the historical Qwen comparison. Here it is tested on a model that fits.

**By hand first.** Weights: $494{,}032{,}768 \times 2 = 988{,}065{,}536$ bytes. KV cache per token (Chapter 22.4): $2 \cdot L \cdot H_{kv} \cdot D_k \cdot 2 = 2 \cdot 24 \cdot 2 \cdot 64 \cdot 2 = 12{,}288$ bytes. A decode step at batch 1 with a 46-token prompt reads, on average over 128 generated tokens, the weights plus the cache of $46 + 64 = 110$ tokens: $988{,}065{,}536 + 110 \times 12{,}288 = 989{,}417{,}216$ bytes. The bandwidth bound needs a bandwidth; `bench_decode.py` measures one at the start with a 1 GiB device-to-device copy (counting the read and the write), the same kind of number Chapter 28 measures with a dedicated script:

$$t_\text{step} \ge \frac{989{,}417{,}216\ \text{B}}{246.8\ \text{GB/s}} = 4.01\ \text{ms} \quad\Rightarrow\quad \le 249\ \text{tokens/s at } B=1.$$

**Measured.** `bench_decode.py` sends $B$ identical chat prompts (left-padded, as decoder-only models need: https://huggingface.co/docs/transformers/main/en/llm_tutorial), times one prefill forward alone, then `generate` with `min_new_tokens = max_new_tokens = 128` so every sequence produces exactly 128 tokens, and divides the difference by 128 to get the per-step decode time.

```bash
flock .gpu.lock .venv/bin/python code/nvidia/bench_decode.py --batches 1,4,16,64,256 --new-tokens 128 --out work/chapters/ch33/bench_decode.json
```
```
device cuda: copy bandwidth 246.8 GB/s (1 GiB device-to-device copy, read+write)
Qwen/Qwen2.5-0.5B-Instruct: 494.0M params, 988 MB weights (torch.bfloat16), KV cache 12288 B/token, tied embeddings = True
B=   1  prompt 46 tok  prefill    18.2 ms  step   6.51 ms     153.5 tok/s total ( 153.5 per sequence)  reads    989 MB/step ->  151.9 GB/s implied  bound    249.4 tok/s  peak mem 988 MiB
B=   4  prompt 46 tok  prefill     9.3 ms  step   6.72 ms     595.0 tok/s total ( 148.7 per sequence)  reads    993 MB/step ->  147.8 GB/s implied  bound    993.7 tok/s  peak mem 1030 MiB
B=  16  prompt 46 tok  prefill    15.8 ms  step   7.59 ms    2108.7 tok/s total ( 131.8 per sequence)  reads   1010 MB/step ->  133.1 GB/s implied  bound   3910.8 tok/s  peak mem 1198 MiB
B=  64  prompt 46 tok  prefill    71.1 ms  step  10.79 ms    5933.9 tok/s total (  92.7 per sequence)  reads   1075 MB/step ->   99.6 GB/s implied  bound  14698.6 tok/s  peak mem 1867 MiB
B= 256  prompt 46 tok  prefill   333.9 ms  step  22.71 ms   11275.0 tok/s total (  44.0 per sequence)  reads   1334 MB/step ->   58.8 GB/s implied  bound  47357.2 tok/s  peak mem 4545 MiB
```

| $B$ | step (ms) | tokens/s, all sequences | per sequence | bytes read per step | bound (tokens/s) | measured ÷ bound | peak allocated |
|---|---|---|---|---|---|---|---|
| 1 | 6.51 | 153.5 | 153.5 | 989 MB | 249 | 62 % | 988 MiB |
| 4 | 6.72 | 595.0 | 148.7 | 993 MB | 994 | 60 % | 1,030 MiB |
| 16 | 7.59 | 2,108.7 | 131.8 | 1,010 MB | 3,911 | 54 % | 1,198 MiB |
| 64 | 10.79 | 5,933.9 | 92.7 | 1,075 MB | 14,699 | 40 % | 1,867 MiB |
| 256 | 22.71 | 11,275.0 | 44.0 | 1,334 MB | 47,357 | 24 % | 4,545 MiB |

![decode tokens/s and ms per step versus batch size on the GB10](figures/nv_decode_batch.png)

**What the numbers say.**

1. **The bound holds and is close.** At $B=1$ the step took 6.51 ms against a 4.01 ms floor: 62 % of the bandwidth bound, or an "implied" 152 GB/s of weight traffic. The missing 2.5 ms is per-step overhead: 24 layers of about a dozen kernel launches each from eager PyTorch, plus `generate`'s Python between steps (Chapter 32 is where you would see it on a timeline). Nobody beats 249 tokens/s for this model in bf16 on this machine without reading fewer bytes.
2. **Batching is almost free, as predicted.** From $B=1$ to $B=16$ the step grew from 6.51 to 7.59 ms (1.17×) while throughput grew 13.7× (153.5 → 2,108.7 tokens/s). The weights are read once per step regardless of $B$; the 16 sequences share that read. This is the whole economic case for a server: §33.3's three concurrent clients, served as one batch of 3, would each have had close to full speed.
3. **It stops being free around $B=64$.** 64 → 256 quadrupled the batch for 1.9× the throughput; the step reached 22.7 ms. The bytes did not explain it (1,334 MB would take 5.4 ms) and neither did the matmul FLOPs ($2 \times 494\text{M} \times 256 = 253$ GFLOP per step, i.e. 11 TFLOPS, far below the bf16 peak Chapter 28 measures with `bench_matmul.py`). The step is now dominated by work that scales with $B$ but runs below peak: the attention over $B$ separate caches, the $(256, 151{,}936)$ logits (78 MB in bf16, re-cast to fp32 by `generate` for sampling), and $B$-fold sampling bookkeeping. This is the regime where kernel quality, not bandwidth, decides: exactly what TensorRT-LLM and vLLM sell.
4. **The KV cache is small here and would not be at length.** At $B=256$ the caches read per step were 346 MB, a third of the weights, at only 110 tokens of context. Chapter 22.4's crossover: cache reads equal weight reads when the total context across the batch reaches $988{,}065{,}536 / 12{,}288 \approx 80{,}400$ tokens, e.g. 32 conversations of 2.5K tokens. Beyond that, decode speed is set by the cache, which is why the servers below spend so much engineering on how it is stored.
5. **Memory grew from 988 MiB to 4.5 GiB** across the sweep (`torch.cuda.max_memory_allocated`): caches, the fp32 logits buffer and the allocator's reserve. Against 121 GB of unified memory it is nothing; against a 7B model's 13.5 GB of weights, the same sweep would be worth doing again.

**Projection to the models you care about [expected; using this run’s copy-bandwidth proxy, not the canonical 262-GB/s read ceiling].** With the measured 246.8 GB/s and the 62 % efficiency of eager `transformers` at $B=1$: a 7B model in bf16 (13.5 GB) is bounded at 18.3 tokens/s and would run at about 11; in 4-bit (about 3.8 GB with scales, Chapter 22.12's 0.56 B/param) the bound is about 65 tokens/s. A 70B model in 4-bit (39 GB) is bounded at 6.3 tokens/s. Those are the numbers to verify after the next model download, with the same script and `--model`.

**What vLLM and TensorRT-LLM change**, in the terms of this table:

| mechanism | what it fixes in `serve_hf_model.py` | where defined |
|---|---|---|
| **continuous batching** | the lock: requests are batched at every decode step and a finished sequence's slot is refilled immediately, so throughput is the $B=16$–$64$ row, not the $B=1$ row, while each client still sees its own stream | Chapter 22.11; https://huggingface.co/docs/transformers/main/en/continuous_batching |
| **paged KV cache** | `transformers`' per-request cache, which grows by concatenation; vLLM stores it in fixed-size blocks with a per-sequence table and shares identical prefixes (the system prompt) between sequences | Chapter 22.11; https://docs.vllm.ai/en/latest/design/paged_attention.html; Kwon et al. 2023, arXiv:2309.06180 |
| **fused kernels** | the dozen launches per layer: attention (Chapter 25.2's tiling), RMSNorm + residual, RoPE and the SwiGLU gate are each one kernel | Chapter 25.4, Chapter 32 |
| **CUDA graphs / compilation** | the Python between steps: the whole decode step is captured once and replayed | Chapter 31 |
| **quantization** | the 988 MB read per step: FP8 halves it, NVFP4 quarters it, and on Blackwell both run on the tensor cores rather than being unpacked first | Chapter 22.11; §33.6 |
| **speculative decoding** | the one-token-per-step rule | Chapter 25.11 |

None of these change the 249 tokens/s bound at $B=1$ in bf16. They raise the achieved fraction from 62 % towards 90 %, and they move the "free batching" region far to the right. Quantization is the only item that moves the bound itself.

**The question, the evidence, and what it rules out.** The 🧠 question was whether batching raises aggregate throughput without an equal rise in per-sequence latency. The sweep answers it for this model and a fixed batch: up to $B=16$ the step grew 1.17× while total throughput grew 13.7×, so batching was nearly free; by $B=256$ each sequence ran at under a third of its batch-1 speed. It rules out treating the batch-1 rate as the GPU's capacity, and it rules out quoting the $B=16$ total as one user's speed. It does not measure requests that arrive at different times (that needs a scheduler, i.e. continuous batching), and each row is one sweep; the 🔬 Do block repeats three sweeps to put a range on these numbers.

---

## 33.5 vLLM: the author's image, and the command [from docs]

vLLM (Kwon et al. 2023) is the open-source server that introduced PagedAttention and is one of the two open-source engines inside NIM (NIM "packages the open source inference engines vLLM and SGLang with NVIDIA optimizations", https://docs.nvidia.com/nim/large-language-models/latest/about-nim-llm/overview.html). Its docs require "compute capability 7.5 or higher" and ship aarch64 wheels named `vllm-${VLLM_VERSION}+cu${CUDA_VERSION}-cp38-abi3-manylinux_2_28_aarch64.whl` (https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html); they do not mention SM 12.x or DGX Spark. NVIDIA's DGX Spark playbook sidesteps the question by using NVIDIA's own build, `nvcr.io/nvidia/vllm:26.05.post1-py3`, and its troubleshooting table lists "Container startup fails | Missing ARM64 image | Rebuild vLLM image following ARM64 instructions" (https://build.nvidia.com/spark/vllm, as read on 2026-10-06; **(unverified)** on 2026-12-08, when the page's landing text names no image and shows no such table).

**The image already on this machine [run on the Spark, inspect only].** `docker images` shows `vllm/vllm-openai@sha256:0a51ea5b4ae2…` (untagged, 33.3 GB on disk, 10.5 GB of content). `docker image inspect` says `arm64 linux`, built 2026-08-11, `CUDA_VERSION=13.0.2`, `TORCH_CUDA_ARCH_LIST=8.0 8.7 8.9 9.0 10.0 11.0 12.0`, entrypoint `["vllm","serve"]`. So it is a native arm64 build with CUDA 13 and sm_120 kernels; the GB10 is 12.1, and sm_120 binaries are expected to run on it under CUDA's same-major binary compatibility, but that was not tested here **(unverified)**. The tutorial's rules forbid running it without the author's approval; the command, from the vLLM Docker page (https://docs.vllm.ai/en/latest/deployment/docker.html), adapted to the cache you filled in §33.3:

```bash
# [from docs] do not run without the system administrator's approval of this image
docker run --gpus all \
    -v ~/file.transformer/work/scratch/hf_cache:/root/.cache/huggingface \
    --env "HF_TOKEN=$HF_TOKEN" \
    -p 8000:8000 \
    --ipc=host \
    vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967 \
    --model Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.75
```

Everything after the image name is an argument to `vllm serve`. `--ipc=host` is required because "vLLM uses PyTorch, which uses shared memory to share data between processes" (same page). `--gpu-memory-utilization` is a fraction of the GPU's total memory (https://docs.vllm.ai/en/latest/configuration/engine_args.html). Its default is no longer one number: on vLLM's main branch on 2026-12-08, an unset value becomes "1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise", and the same help text says to set it for "unified-memory devices whose memory the CPU also uses" [from docs](https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/cache.py). The August image above may behave differently, so pass the flag explicitly, as the command does. On a unified-memory machine the total is the whole 121 GB shared with the CPU, which is why NIM's support matrix caps the KV-cache share at 0.75 on GB10 (§33.8). The endpoint is the same `/v1/chat/completions` you used in §33.3, so the `curl` is identical; vLLM's own quickstart example is at https://docs.vllm.ai/en/latest/getting_started/quickstart.html. If it runs, repeat §33.3's four-request experiment: the three concurrent clients should now finish together. The `docs.vllm.ai` pages cited in this section returned HTTP 429 on 2026-12-08, so their quotes stand as read on 2026-10-06 **(unverified)**.

---

## 33.6 TensorRT and TensorRT-LLM

**TensorRT, and what an engine is.** TensorRT is a compiler for inference: "A build phase in which a builder compiles your network and selects the fastest available kernel (a low-level GPU function) for each layer on your target GPU. The output is a serialized binary called an engine (also referred to as a plan file). A runtime phase in which a runtime loads the engine into your application and executes it on the GPU" (https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html). An engine is therefore ahead-of-time: the graph is fused, every layer has had its kernel chosen by timing candidates on *this* GPU, precisions are fixed, and the result is "not portable across different GPU architectures" unless built in a compatibility mode (https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html). Triton's model-repository docs say the same from the other side: "A TensorRT Plan is specific to a GPU's CUDA Compute Capability". The support matrix lists "12.1 (DGX Spark)" and SBSA Linux among its targets, with TensorRT 11.3.0 built against CUDA 13.4 (https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/release-notes-11/11.3.0.html); the same release notes carry a DGX Spark-specific known issue ("some networks may show higher GPU compute time in TensorRT 11.3.0 than in TensorRT 11.2.1"), which is good evidence the platform is tested. For a fixed-shape network (a ViT from Chapter 26, an encoder) this is the fastest path. For an LLM, with its variable sequence lengths and growing cache, engines were always awkward, and the next paragraph is the consequence.

**TensorRT-LLM today: no engines.** Until release 1.1 the workflow was convert checkpoint → `trtllm-build` an engine for a maximum batch and sequence length → run it. Release 1.2 removed that: "The TensorRT engine backend has been removed. PyTorch is now the sole execution backend for TensorRT LLM"; `trtllm-build`, `trtllm-refit`, `trtllm-prune`, the per-model `convert_checkpoint.py` scripts and `LLM(backend="tensorrt")` are gone and "HuggingFace checkpoints load directly" (https://nvidia.github.io/TensorRT-LLM/legacy/tensorrt-backend-removal.html; https://nvidia.github.io/TensorRT-LLM/release-notes.html). What remains is a PyTorch-based runtime with NVIDIA's hand-written kernels, paged KV cache, in-flight (continuous) batching, CUDA graphs and quantized formats: the right-hand column of §33.4's table, as a library. The name is historical.

**The workflow now [from docs]** (https://nvidia.github.io/TensorRT-LLM/quick-start-guide.html):

```python
from tensorrt_llm import LLM, SamplingParams
llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")          # HF name, local path, or a ModelOpt-quantized checkpoint
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
for output in llm.generate(["Hello, my name is", "The capital of France is"], sampling_params):
    print(output.prompt, output.outputs[0].text)
```

```bash
trtllm-serve "TinyLlama/TinyLlama-1.1B-Chat-v1.0"                 # OpenAI-compatible: /v1/models /v1/completions /v1/chat/completions /metrics
trtllm-serve "nvidia/Qwen3-8B-FP8"                                # a pre-quantized checkpoint; "Ensure your GPU supports FP8"
```

Flags you will recognize: `--tp_size`, `--pp_size`, `--ep_size` are Chapter 22.10's tensor, pipeline and expert parallelism for serving; `--max_batch_size`, `--max_num_tokens`, `--max_seq_len` bound the scheduler; `--kv_cache_free_gpu_memory_fraction` plays the role of vLLM's `--gpu-memory-utilization` (https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/trtllm-serve.html).

**Support for this machine.** The hardware page lists "NVIDIA Blackwell: B200, GB200, B300, GB300, DGX Spark" (https://nvidia.github.io/TensorRT-LLM/supported-hardware.html). Release 1.2's notes: "DGX Spark Support (Beta): Added beta support for single-node DGX Spark", validated for GPT-OSS-20B/120B (MXFP4), Llama-3.1-8B-Instruct (FP16/FP8/NVFP4), Llama-3.3-70B-Instruct (FP8/NVFP4), Qwen3-8B/14B/32B/30B-A3B, Nemotron-Nano-9B-v2 (FP4), Phi-4 variants (https://nvidia.github.io/TensorRT-LLM/release-notes.html). Wheels exist for `linux_aarch64` (https://pypi.nvidia.com/tensorrt-llm/) and the NGC `release:` containers are multi-arch; on 2026-10-06 the DGX Spark playbook pinned `nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc13` and served with `trtllm-serve … --port 8355` **(unverified: on 2026-12-08 https://build.nvidia.com/spark/trt-llm redirects to the GitHub repository)**. On 2026-12-08 GitHub marks v1.3.0 as the latest release, with `1.4.0rcN` pre-releases [from docs](https://github.com/NVIDIA/TensorRT-LLM/releases); on 2026-10-06 the latest stable was 1.2.1. `code/nvidia/export_notes.md` §1 has the container and pip commands verbatim; the pip route wanted the CUDA 13.2 toolkit and `torch==2.14.0+cu132` when read on 2026-10-06 **(unverified for 1.3.0)**, which is not what the shared venv has, so use a throwaway venv if you try it.

**Quantization on Blackwell.** The docs' hardware matrix (https://nvidia.github.io/TensorRT-LLM/features/quantization.html) lists, for the row nearest this GPU, "Blackwell(sm120)": NVFP4 ✓, MXFP4 ✓, FP8 per-tensor ✓, FP8 KV cache ✓; FP8 block scaling, FP8 rowwise, NVFP4 KV cache, and the W4A16/W4A8 AWQ and GPTQ formats ✗ (all of these except FP8 rowwise are ✓ on the data-centre sm100/sm103 parts; the matrix marks rowwise for Hopper only). sm121 is not listed separately **(unverified whether GB10 differs from sm120)**. NVFP4 is the 4-bit floating format with per-16-element scales that Chapter 22.11's int4 discussion did not have; on Blackwell it is a tensor-core input type, which is why "FP4" is the headline number in Chapter 28's spec sheet. Pre-quantized checkpoints come from NVIDIA Model Optimizer (`LLM(model='nvidia/Llama-3.1-8B-Instruct-FP8')`), or you quantize your own with its `llm_ptq` example; for this model's bytes, FP8 would cut §33.4's 988 MB per step to 494 MB and NVFP4 to roughly 280 MB, moving the $B=1$ bound from 249 to about 500 and 880 tokens/s **[expected, not measured]**.

**Speedups, cited not measured.** NVIDIA's launch post reported GPT-J-6B at "8x total increase" on H100 with TensorRT-LLM versus A100 without it, and Llama-2-70B at 4.6× (https://developer.nvidia.com/blog/nvidia-tensorrt-llm-supercharges-large-language-model-inference-on-nvidia-h100-gpus/); the Blackwell DeepSeek-R1 post claims "over 3x more inference throughput than DGX H200" with FP4 (https://developer.nvidia.com/blog/nvidia-blackwell-delivers-world-record-deepseek-r1-inference-performance/). The performance overview page publishes tokens/s per GPU for H100/H200/B200/GB200/RTX PRO 6000 and says of itself "It should not be considered as the peak performance" (https://nvidia.github.io/TensorRT-LLM/developer-guide/perf-overview.html); it has no DGX Spark row. Those figures mix hardware generations with software; the honest comparison for you is §33.4's table against the same script run through `trtllm-serve` on the same GPU, which is the first thing to do once the image is approved.

---

## 33.7 Triton Inference Server

Triton is the general server: many models, many frameworks, one endpoint. Its unit is the **model repository**, a directory tree (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html):

```
<model-repository-path>/
  <model-name>/
    config.pbtxt
    1/
      model.plan        # TensorRT engine; or model.onnx, model.pt, model.py, ...
    2/
      ...
```

"Each version is stored in its own, numerically named, subdirectory". The file's type picks the **backend**: TensorRT, ONNX Runtime, PyTorch ("TorchScript and PyTorch 2.0 formats"), OpenVINO, Python ("write your model logic in Python"), DALI, FIL (tree models), TensorRT-LLM and vLLM (https://github.com/triton-inference-server/backend). The two LLM backends mean that a TensorRT-LLM or vLLM engine can sit inside Triton next to a ViT and a tokenizer model, which is the case for Triton over the engines' own servers.

`config.pbtxt` declares inputs, outputs and the scheduler. **Dynamic batching** is Chapter 22.11's batching at the server level, for any model: "Dynamic batching is a feature of Triton that allows inference requests to be combined by the server, so that a batch is created dynamically" (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html):

```
platform: "tensorrt_plan"
max_batch_size: 8
input  [ { name: "input0"  data_type: TYPE_FP32 dims: [ 16 ] } ]
output [ { name: "output0" data_type: TYPE_FP32 dims: [ 16 ] } ]
dynamic_batching { preferred_batch_size: [ 4, 8 ]  max_queue_delay_microseconds: 100 }
```

`max_queue_delay_microseconds` is the knob §33.4 priced: wait up to 100 µs for more requests so the step can be $B=8$ instead of $B=1$. For an LLM, Triton's dynamic batcher batches *requests*, and the in-flight batching inside the TensorRT-LLM backend batches *decode steps*; both are needed.

**Ports and metrics.** HTTP on 8000, gRPC on 8001, Prometheus metrics on 8002 ("By default, these metrics are available at http://localhost:8002/metrics"; https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html); readiness at `GET /v2/health/ready`. Note that Triton's native inference API (`/v2/models/<name>/infer`) is *not* OpenAI's; the OpenAI shape comes from the TensorRT-LLM/vLLM backends' frontends or from NIM.

**Running it [from docs]** (https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/quickstart.html): `docker run --gpus=1 --rm -p8000:8000 -p8001:8001 -p8002:8002 -v /path/to/model_repository:/models nvcr.io/nvidia/tritonserver:<xx.yy>-py3 tritonserver --model-repository=/models`. On 2026-10-06 the current release was 2.73.0 = container `26.09` (Ubuntu 24.04, CUDA 13.4.1, TensorRT 11.3, vLLM 0.29.0 in the `-vllm-python-py3` variant), "supports CUDA compute capability 7.5 and later ... Blackwell" (https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-09.html), and `26.09-py3` is a multi-arch image with a linux/arm64 layer. By 2026-12-08 the current release is 2.75.0 = container `26.11` (CUDA 13.5.0.25, TensorRT 11.5.0.61, vLLM 0.33), and "Release 26.11 supports CUDA compute capability 7.5 and later" [from docs](https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html). The product is still named Triton Inference Server in those notes and in its repository README [from docs](https://github.com/triton-inference-server/server). The Triton docs name DGX Spark only in a 26.11 known issue about Valgrind leak reports; they make no support statement for it. There has been no `-trtllm-python-py3` tag since 26.07; the Frameworks support matrix pins "TensorRT-LLM version release/1.2.1" for 26.09's Triton stack (https://docs.nvidia.com/deeplearning/frameworks/support-matrix/index.html).

---

## 33.8 NIM, and Dynamo

**NIM** is the top of the stack: "NIM LLM and VLM is a production-ready way to run large language models and vision language models", with "native OpenAI-compatible API endpoints"; it "packages the open source inference engines vLLM and SGLang with NVIDIA optimizations", one engine per container (https://docs.nvidia.com/nim/large-language-models/latest/about-nim-llm/overview.html, version 2.1.7 on 2026-12-08). One container = one model + a chosen engine "profile" (precision, parallelism) for your GPU, picked automatically at start. You give up the choice of model and kernels; you get a versioned artifact that NVIDIA tested.

**Support for this machine** is explicit. The support matrix's Blackwell table has the row "NVIDIA-GB10 | 128 GB (unified memory) | TP1 profiles (BF16, W4A16, and NVFP4); set NIM_KVCACHE_PERCENT=0.75 on GB10" (the 2.1.7 wording on 2026-12-08; on 2026-10-06 the row read "All profiles; use --gpu-memory-utilization 0.75 on GB10"), and states "generic NVFP4 profiles require Streaming Multiprocessor (SM) 10.0+ (Blackwell) ... BF16 and W4A16 run on any Ampere-class or newer GPU (SM 8.0+)" (https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html). NIM 1.14.0 "Added support for DGX Spark hardware" with dedicated images (`llama-3.1-8b-instruct-dgx-spark`, `nvidia-nemotron-nano-9b-v2-dgx-spark`, `qwen3-32b-dgx-spark`) and notes "INT4/INT8 quantized profiles are not supported for Blackwell GPUs" (https://docs.nvidia.com/nim/large-language-models/1.14.0/release-notes.html, which now redirects to `archive.docs.nvidia.com`). The NGC page for the Spark Llama image says "Multi-Arch Support: Yes", 9.2 GB compressed (https://catalog.ngc.nvidia.com/orgs/nim/teams/meta/containers/llama-3.1-8b-instruct-dgx-spark).

**The run form [from docs]** (DGX Spark playbook https://build.nvidia.com/spark/nim-llm as read on 2026-10-06; generic quickstart https://docs.nvidia.com/nim/large-language-models/latest/get-started/quickstart.html). On 2026-12-08 the playbook page no longer shows a run command, so this exact form is **(unverified)**; the quickstart's current form uses a versioned image tag and adds `-e NIM_SERVED_MODEL_NAME=...`. Compare before you run it:

```bash
export NGC_API_KEY="<YOUR_NGC_API_KEY>"                                   # https://ngc.nvidia.com/setup/api-key
echo "$NGC_API_KEY" | docker login nvcr.io --username '$oauthtoken' --password-stdin
export IMG_NAME="nvcr.io/nim/meta/llama-3.1-8b-instruct-dgx-spark:latest"
export LOCAL_NIM_CACHE=~/.cache/nim && mkdir -p "$LOCAL_NIM_CACHE"
docker run -it --rm --name=nim-llm --gpus all --shm-size=16GB \
  -e NGC_API_KEY=$NGC_API_KEY -v "$LOCAL_NIM_CACHE:/opt/nim/.cache" -p 8000:8000 $IMG_NAME
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "meta/llama-3.1-8b-instruct", "messages": [{"role": "user", "content": "Hello! How are you?"}], "max_tokens": 100}'
```

The key: "An NGC API key is only required to download Production Branch (PB) models or NIMs released prior to NIM LLM and VLM version 2.0.10"; for eligible public NIMs "NGC_API_KEY and Docker login are optional" (quickstart page). Developer Program members get free access "for development, testing, and research on up to two nodes or 16 GPUs" (https://developer.nvidia.com/blog/access-to-nvidia-nim-now-available-free-to-developer-program-members). The playbook's unified-memory caveat ("you may encounter memory issues even when within the memory capacity of DGX Spark", read on 2026-10-06; no longer on the page on 2026-12-08, **(unverified)**) is the same one vLLM's `--gpu-memory-utilization` addresses. A Llama-3.1-8B NIM in bf16 reads 16 GB per decode step: by §33.4's arithmetic, at most 15 tokens/s at $B=1$ on this bandwidth, and an NVFP4 profile about four times that **[expected]**.

**Dynamo**, in one paragraph. When one model is served by many GPUs, the prefill (compute-bound, Chapter 22.11) and the decode (bandwidth-bound) want different hardware ratios and different batch sizes; running them on the same GPU makes each wait for the other. Dynamo is "the orchestration layer above inference engines — it doesn't replace SGLang, TensorRT-LLM, or vLLM, it turns them into a coordinated multi-node inference system" with "Disaggregated serving, intelligent routing, multi-tier KV caching, and automatic scaling" (https://github.com/ai-dynamo/dynamo; docs https://docs.nvidia.com/dynamo/latest/index.html, v1.7.1 on 2026-12-08). Disaggregation means prefill workers compute a request's KV cache and ship it to decode workers; KV-aware routing sends a request to the worker that already holds its prefix. Its own README is the verdict for a Spark: "If you're running a single model on a single GPU, your inference engine alone is probably sufficient."

---

## 33.9 NeMo for training and fine-tuning

**What NeMo is now.** "NVIDIA NeMo Framework is a scalable and cloud-native generative AI framework built for researchers and developers working on Large Language Models, Multimodal, and Speech AI" (https://docs.nvidia.com/nemo-framework/user-guide/latest/index.html). Two generations matter for reading code. **NeMo 2.0** (2024–25) replaced YAML with Python configuration: "NeMo 2.0 shifts to a Python-based configuration", built on PyTorch Lightning, scaled with NeMo-Run (https://docs.nvidia.com/nemo-framework/user-guide/25.09/nemo-2.0/index.html). The current changelog says "NeMo 2 will be deprecated starting 25.11" (https://docs.nvidia.com/nemo-framework/user-guide/latest/changelog.html) in favour of two PyTorch-native successors: **Megatron Bridge** ("provides pretraining, SFT and LoRA" on Megatron-Core, https://docs.nvidia.com/nemo/megatron-bridge/latest/index.html) and **NeMo AutoModel** ("Load any Hugging Face model, point at your data, and start training; no checkpoint conversion and no boilerplate", built on FSDP2 and DTensor, https://docs.nvidia.com/nemo-framework/user-guide/latest/automodel/index.html). **NeMo-RL** is the post-training library: "designed to streamline and scale reinforcement learning methods", with GRPO, PPO, SFT and DPO (https://docs.nvidia.com/nemo/rl/latest/index.html); it is Chapter 24 at scale.

**A recipe is a configured training run.** NeMo 2.0's unit, kept by Megatron Bridge, is a Python function returning a full configuration: model, data, optimizer, parallelism, checkpointing. The documented LoRA fine-tune of an 8B model is four lines plus overrides [from docs] (https://docs.nvidia.com/nemo-framework/user-guide/25.09/llms/llama3.html, https://docs.nvidia.com/nemo-framework/user-guide/25.09/sft_peft/peft_nemo2.html):

```python
from nemo.collections import llm
recipe = llm.llama3_8b.finetune_recipe(name="llama3_8b_finetuning", dir="/path/to/checkpoints",
                                       num_nodes=1, num_gpus_per_node=8, peft_scheme='lora')   # 'lora', 'dora', 'none'
recipe.peft.target_modules = ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]   # Chapter 17.10: which matrices get A·B
recipe.peft.dim = 16                                                                       # the rank r
recipe.peft.alpha = 32                                                                     # the scale α/r
recipe.trainer.strategy.tensor_model_parallel_size = 1     # Chapter 22.10, each as one integer:
recipe.trainer.strategy.pipeline_model_parallel_size = 1   #   TP, PP,
recipe.trainer.strategy.context_parallel_size = 1          #   CP (split the sequence across GPUs),
recipe.trainer.strategy.expert_model_parallel_size = 1     #   EP (MoE experts across GPUs)
```

Under it, `nl.MegatronStrategy(tensor_model_parallel_size=…, pipeline_model_parallel_size=…, context_parallel_size=…, sequence_parallel=…, expert_model_parallel_size=…)` "enables distributed training of large language models using NVIDIA's Megatron Core library ... by implementing various forms of model parallelism" (https://docs.nvidia.com/nemo-framework/user-guide/25.09/nemo-2.0/features/megatron.html). The names are Chapter 22.10's, and the definitions on NeMo's parallelism page match that section word for word in substance: "Tensor Parallelism (TP) ... distributes the parameter tensor of an individual layer across GPUs", "Pipeline Parallelism (PP) ... assigns consecutive layers or segments of a neural network to different GPUs" (https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/features/parallelisms.html). `linear_qkv` and `linear_proj` are Megatron's fused names for Chapter 19's `wq/wk/wv` and `wo`; `linear_fc1/fc2` are the SwiGLU's two matrices. `target_modules`, `dim`, `alpha` are exactly the arguments of Chapter 17's `LoRALinear`.

**Containers and this machine.** The NeMo container is `nvcr.io/nvidia/nemo:<yy.mm>`; the docs' newest changelog entry is 26.02, NGC's latest tag is 26.08 with linux/amd64 and linux/arm64 layers (18.7 GB for arm64), and `nvcr.io/nvidia/nemo-automodel` is likewise multi-arch (https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo/tags). The NeMo documentation itself never mentions DGX Spark or GB10 **(NOT FOUND)**; the only official instructions are the DGX Spark playbook, which uses AutoModel with `nvcr.io/nvidia/nemo-automodel:26.08` (on 2026-12-08; it was `26.02` on 2026-10-06) and offers "memory-efficient recipes from a single GPU through distributed setups" with "Spark-specific LoRA and QLoRA recipes" (https://build.nvidia.com/spark/nemo-fine-tune). The recipe file read in October, `qwen3_8b_squad_spark.yaml`, is not named on the current landing page **(unverified)**. Its LoRA command is in `export_notes.md` §3.

**Transformer Engine and FP8.** The FP8 that NeMo turns on with one flag comes from Transformer Engine: "accelerating Transformer models on NVIDIA GPUs, including using 8-bit floating point (FP8) precision on Hopper, Ada, and Blackwell GPUs ... On Blackwell GPUs, TE also supports MXFP8 (Microscaling FP8) and NVFP4 formats" (https://docs.nvidia.com/deeplearning/transformer-engine/index.html; the 2.21.0 page on 2026-12-08 words it "FP8 training on NVIDIA Hopper, Ada, Blackwell, and Rubin GPUs" and "MXFP8 and NVFP4 training on NVIDIA Blackwell GPUs"). The usage is Chapter 18.9's autocast with a *recipe* that says how the per-tensor scales are tracked [from docs] (https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html):

```python
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Format, DelayedScaling
recipe = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=16, amax_compute_algo="max")   # E4M3 forward, E5M2 backward
layer = te.Linear(768, 768, bias=True)
with te.autocast(enabled=True, recipe=recipe):
    out = layer(inp)
```

FP8 has 3 (E4M3) or 2 (E5M2) mantissa bits, so the scale must be re-estimated from recent maxima: that is what `amax_history_len` and "delayed scaling" are, and the whole reason FP8 training is a library and not a `dtype`. TE's install prerequisites list "Linux x86_64" only (https://docs.nvidia.com/deeplearning/transformer-engine/installation.html); on the Spark it comes inside the arm64 NGC PyTorch container (26.09: TransformerEngine v2.19), and TE was subsequently installed and benchmarked in this venv in Chapter 31 §31.14.

**An honest take: when plain PyTorch + `peft` is enough on one Spark.** Chapter 22.12's table is the arithmetic: on 128 GB, a 7B full fine-tune already needs about 112 GB of state before activations, so it is not established to fit. LoRA/QLoRA reduce trainable state but still require a context- and backend-specific memory rehearsal (Chapter 28 §28.12): TP, PP, CP and EP are answers to "the model does not fit on one GPU", and on one Spark nothing you can run needs them. What NeMo/AutoModel adds on one GPU is kernels and recipes (fused attention, FP8, packed sequences, tested hyperparameters), which is real but incremental; what it costs is a 19 GB container, a second copy of every dependency, and configuration you cannot step through in a debugger. The rule this tutorial suggests: prototype in the venv with Hugging Face `transformers` + `peft` (Chapter 17's LoRA is 40 lines; `peft` is the same thing with a config) and Chapter 24's trainers; move to AutoModel when you want its Spark recipes, and to Megatron Bridge/NeMo when a second machine, or a 70B full fine-tune on a rented cluster, enters the picture. The two-Spark cluster of §33.10 is the first step that makes the parallelism fields non-trivial, and even then DDP (Chapter 22.9) and FSDP (22.10) in plain `torch.distributed` cover a 2-rank job.

---

## 33.10 NCCL and multi-GPU, multi-node

**What NCCL is.** "The NVIDIA Collective Communications Library (NCCL, pronounced "Nickel") is a library providing inter-GPU communication primitives that are topology-aware and can be easily integrated into applications": AllReduce, Broadcast, Reduce, AllGather, ReduceScatter, plus point-to-point send/receive (https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html; the current page also lists AlltoAll, Gather and Scatter). Chapter 22.9's `dist.all_reduce` on CUDA tensors is an NCCL call; DDP's bucketed gradient all-reduce and FSDP's all-gather/reduce-scatter (Chapter 22.10) are NCCL calls; tensor parallelism's two all-reduces per layer are NCCL calls. PyTorch bundles it:

```bash
~/file.transformer/.venv/bin/python -c "import torch; print(torch.cuda.nccl.version(), torch.distributed.is_nccl_available())"
```
```
(2, 30, 7) True
```

That is `nvidia-nccl-cu13 2.30.7` from the venv's package list [run on the Spark]; NCCL's own latest release on 2026-12-08 is 2.32.7 (https://docs.nvidia.com/deeplearning/nccl/release-notes/index.html), and NCCL ships for "x86_64, ppc64le, or sbsa" (https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html), sbsa being the Arm server architecture of this machine.

**Seeing it work.** `NCCL_DEBUG=INFO` "Prints debug information" (https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html). Chapter 22's trainer under `torchrun` with one process on the GPU initializes a real NCCL communicator of size 1 [run on the Spark]:

```bash
NCCL_DEBUG=INFO flock .gpu.lock .venv/bin/torchrun --standalone --nproc_per_node=1 code/train_gpu.py --device cuda --steps 20 --batch 16
```
```
cuda: _CudaDeviceProperties(name='NVIDIA GB10', major=12, minor=1, total_memory=124608MB, multi_processor_count=48, ...)
world 1, device cuda:0, matmul dtype bfloat16 (autocast), DDP; 1,120,896 params; 2,048 tokens/step (1 ranks x 16 x 128 x accum 1)
example-gpu-host:143577:143577 [0] NCCL INFO Bootstrap: Using enP7s7:192.0.2.11<0>
example-gpu-host:143577:143577 [0] NCCL INFO NCCL version 2.30.7+cuda13.3
example-gpu-host:143577:143577 [0] NCCL INFO NET/IB : No device found.
example-gpu-host:143577:143577 [0] NCCL INFO NET/Socket : Using [0]enP7s7:192.0.2.11<0>
example-gpu-host:143577:143577 [0] NCCL INFO Using network Socket
example-gpu-host:143577:143577 [0] NCCL INFO comm 0xfd6f600 rank 0 nRanks 1 nNodes 1 localRanks 1 localRank 0 MNNVL 0
example-gpu-host:143577:143577 [0] NCCL INFO ncclCommInitRankConfig comm 0xfd6f600 rank 0 nranks 1 cudaDev 0 ... - Init COMPLETE
step    10 loss 3.6818 lr 1.00e-03 |g|  1.684    0.5s     38383 tok/s   0.30 TFLOPS achieved
step    20 loss 3.2164 lr 1.22e-04 |g|  1.167    0.7s     61907 tok/s   0.49 TFLOPS achieved
```

Three things to read off the 118-line log. (1) **Bootstrap** went over `enP7s7`, the 10 GbE management interface: NCCL finds its peers over ordinary TCP first. (2) **`NET/IB : No device found`**: the ConnectX-7's RoCE devices, which NCCL would use for the actual data between machines, are not visible; on this machine `ip -br link` lists only `enP7s7`, `wlP9s9` and `docker0`, and `/sys/class/infiniband` is empty, so no QSFP link is up. NCCL fell back to `Using network Socket`. (3) **`nRanks 1`**: with one process every collective is a no-op copy, which is why the DDP path costs nothing here and why Chapter 22.9's test of it is still meaningful. The two training lines show the 1.1M model at 38–62K tokens/s and 0.3–0.5 TFLOPS: overhead-bound at 2,048 tokens per step, exactly as Chapter 22.12 predicted for this size.

**The two-Spark cluster [from docs].** "Each DGX Spark has two QSFP ports (sometimes called "ConnectX-7 ports") on the back of the device. Each port provides up to 200 Gigabits per second (Gb/s)"; "The QSFP ports support Ethernet configuration only"; each port appears as two Linux interfaces with matching RoCE devices (`ibdev2netdev` → `rocep1s0f1 port 1 ==> enp1s0f1np1 (Up)`) (https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html). The playbook: one cable between the same physical port on each machine ("Full bandwidth can be achieved with just one QSFP cable"), static addresses on the CX-7 interfaces (192.168.100.10/24 and .11/24, via netplan or `ip addr add`), SSH keys between the two (https://build.nvidia.com/spark/connect-two-sparks, as read on 2026-10-06; **(unverified)** on 2026-12-08, when the rewritten page shows neither the quoted sentence nor these addresses and points to NVIDIA Sync or a `setup-cluster.sh` helper). All of that is root work for the system administrator. The NCCL playbook then builds `nccl-tests` for `sm_121` and runs `all_gather_perf -b 16G -e 16G` over MPI, with `NCCL_SOCKET_IFNAME=enP7s7` pointing the *bootstrap* at the management NIC while "the collective data auto-routes over the CX-7 RoCE ports (NCCL discovers them)" (https://build.nvidia.com/spark/nccl, as read on 2026-10-06). On 2026-12-08 that page still says "Build NCCL from source (`v2.31.2-1`, Blackwell `sm_121`)" and that `-b` and `-e` "are both 16G"; the `NCCL_SOCKET_IFNAME` line and the routing sentence are no longer on it **(unverified)**. `NCCL_SOCKET_IFNAME` "specifies which IP interfaces to use for communication", `NCCL_IB_HCA` picks the RDMA devices, and `NCCL_IB_DISABLE=1` forces the socket path when RoCE misbehaves (env.html above). 200 Gb/s is 25 GB/s: Chapter 22.9's "PCIe-class" row, so a 7B model's DDP all-reduce (23.6 GB per rank per step at $n=8$; at $n=2$ it is $S$ = 13.5 GB) would take about half a second per step, hidden behind a backward pass that takes longer; for the 10M lab model (19 MB of bf16 gradients) it is under a millisecond.

**Launching `code/train_gpu.py` across two nodes [expected].** `torchrun`'s multi-node form, run with the same command on both machines (https://docs.pytorch.org/docs/2.14/elastic/run.html): "Multi-node multi-worker: Start torchrun with the same arguments on all the nodes participating in training", with `--rdzv-endpoint` naming one node's address and the c10d rendezvous assigning ranks:

```bash
# on both Sparks, after the CX-7 link is up; 192.168.100.10 is node 1's CX-7 address
export NCCL_SOCKET_IFNAME=enp1s0f1np1 GLOO_SOCKET_IFNAME=enp1s0f1np1 NCCL_DEBUG=INFO
~/file.transformer/.venv/bin/torchrun --nnodes=2 --nproc-per-node=1 --rdzv-id=ch33 --rdzv-backend=c10d \
    --rdzv-endpoint=192.168.100.10:29400 code/train_gpu.py --device cuda --steps 200 --batch 64 --block 512 \
    --d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024
```

The script needs no change: `setup_distributed` reads `RANK`, `WORLD_SIZE` and `LOCAL_RANK` from torchrun, picks `nccl` on CUDA and calls `torch.cuda.set_device(LOCAL_RANK)` (Chapter 22.9). Expect `world 2` in the banner, the `NCCL INFO` lines to show `nRanks 2 nNodes 2` and `NET/IB` finding a `roce…` device instead of "No device found", and the same loss curve as one process at batch 128 (Chapter 22.9's sharding guarantee), at close to twice the tokens/s. If the log says `Using network Socket` on a two-node run, the data is going over the 10 GbE path and the step time will show it.

---

## 33.11 Choosing

| You want to… | Use | Not | Because |
|---|---|---|---|
| try a model, write a prototype, read a paper's code | Hugging Face `transformers` + PyTorch in the venv (Chapters 11, 19) | any container | it is 20 lines, you can step through it, and §33.3 shows it serves at 60 % of the bandwidth bound |
| serve one model locally to a few clients | vLLM (the image is here) or TensorRT-LLM's `trtllm-serve` | `serve_hf_model.py` | continuous batching turns §33.4's $B=16$ row into throughput for everyone; paged KV at long context |
| serve a supported model with zero tuning | NIM (`-dgx-spark` images) | building your own | tested profile for GB10, OpenAI API, one `docker run`; costs flexibility |
| serve several models / non-LLM models behind one endpoint | Triton | per-model servers | model repository, versions, dynamic batching, metrics |
| fine-tune ≤ 13B with LoRA on one Spark | `peft` + Chapter 24's loop, or NeMo AutoModel for its Spark recipes | Megatron Bridge | no parallelism needed; Chapter 22.12's table |
| full fine-tune or pretrain > 7B, or anything on > 2 machines | NeMo / Megatron Bridge (TP/PP/CP/EP) | hand-written FSDP | Chapter 22.10's parallelisms, tested recipes, FP8 via Transformer Engine |
| make training faster at the kernel level | Transformer Engine FP8 (inside the NGC PyTorch container) | more GPUs | FP8 doubles tensor-core throughput; the data-centre numbers in Chapter 28's spec sheet assume it |
| know why it is slow | Nsight Systems, then Nsight Compute (Chapter 32) | guessing | the only way to tell overhead-bound from bandwidth-bound from compute-bound (§33.4 point 3) |
| run on two Sparks | NCCL via `torchrun --nnodes=2` (§33.10) | Dynamo, Ray | DDP covers a 2-rank job; Dynamo is for fleets |

**What a single Spark is good for**, from this chapter's and Chapter 28's measurements: 121 GB holds any model up to about 60B in bf16 or 200B+ in 4-bit for *inference*, with canonical measured bandwidth of 246 GB/s copy / 262 GB/s read (Chapter 28); this section’s forecasts used its separate 246.8-GB/s copy proxy, so expect roughly 11 tokens/s from a 7B model in bf16, and at most about 65 from it in 4-bit and 6 from a 70B in 4-bit at batch 1 (bandwidth bounds, not expected speeds; §33.4's projections, to be measured). For *throughput* it is a different machine: §33.4 reached 11,000 tokens/s from the 0.5B model at $B=256$, and the same free-batching region exists for every model until the KV reads catch up. For *training*, the unified memory is the asset: LoRA of 13B fits without sharding, and a full 7B fine-tune's ~112 GB of state is at the edge (§33.9: not established to fit; Chapter 22.12), more room than a single 80 GB data-centre GPU offers, at the price of tensor-core throughput Chapter 28 measured against the spec sheet. It is a development machine for everything in this chapter and a production server for small models; for a 70B at interactive speed, you want FP4 through TensorRT-LLM or NIM, and the cited beta support says that is now a documented path.

---

## 33.12 Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `hf download` is slow or rate-limited ("unauthenticated requests") | no token | `export HF_TOKEN=…` (free account); gated models (Llama) require accepting the licence on the Hub |
| the model loads on the CPU (`device cpu` in the server's banner) | wrong wheel in the venv | `python -c "import torch; print(torch.cuda.is_available())"`; Chapter 29's install |
| `from_pretrained(..., torch_dtype=...)` warning or error | transformers 5 renamed it | `dtype=torch.bfloat16` (https://github.com/huggingface/transformers/releases/tag/v4.56.0) |
| batched `generate` gives garbage for short prompts | right padding | `tokenizer(..., padding_side="left")` (https://huggingface.co/docs/transformers/main/en/llm_tutorial) |
| `nvidia-smi` shows `N/A` for memory | unified memory, documented | use `--query-compute-apps=used_memory` or `torch.cuda.memory_allocated()` (https://docs.nvidia.com/dgx/dgx-spark/known-issues.html) |
| vLLM/NIM dies at start with an out-of-memory or allocates "all" memory | `--gpu-memory-utilization` sees the whole unified pool | pass `--gpu-memory-utilization 0.75` to vLLM (NIM's GB10 row sets `NIM_KVCACHE_PERCENT=0.75`); `--max-model-len` smaller |
| vLLM container: "exec format error" or CUDA errors at start | x86 image on arm64, or kernels not built for sm_12x | `docker image inspect --format '{{.Architecture}}'`; check `TORCH_CUDA_ARCH_LIST`; use NVIDIA's `nvcr.io/nvidia/vllm` build from the playbook |
| `trtllm-build: command not found` in a current container | removed in TensorRT-LLM 1.2 | `trtllm-serve <hf_model>` or `LLM(model=...)` directly (§33.6) |
| TensorRT-LLM refuses a W4A16 AWQ checkpoint | not supported on sm120 | use an FP8 or NVFP4 checkpoint (§33.6 matrix) |
| NIM pull fails with 401 | no/old key, or a PB model | `docker login nvcr.io` with `$oauthtoken`; newer public NIMs need no key |
| NCCL log: `NET/IB : No device found`, `Using network Socket` on a two-node run | CX-7 link not up or RoCE devices missing | `ibdev2netdev`, `ip -br link`; the clustering playbook (root work for the system administrator) |
| `torchrun --nnodes=2` hangs at rendezvous | endpoint unreachable, firewall, or different `--rdzv-id` | same command on both nodes; `nc -z host 29400`; `GLOO_SOCKET_IFNAME` |
| `TypeError: ... __call__() got an unexpected keyword 'padding_side'` | old transformers | the venv's 5.18 accepts it; upgrade |
| server `tokens_per_s` much lower for short answers | prefill amortized over few tokens (§33.3) | report time-to-first-token and inter-token latency separately |

---

## 33.13 Run it

```bash
# on the Spark, under the GPU lock (Chapter 27); HF_HOME keeps the cache inside the project
export HF_HOME=~/file.transformer/work/scratch/hf_cache
~/file.transformer/.venv/bin/hf download Qwen/Qwen2.5-0.5B-Instruct
flock .gpu.lock timeout 600 .venv/bin/python code/nvidia/bench_decode.py --batches 1,4,16,64 --new-tokens 128 --out work/chapters/ch33/bench_decode.json
flock .gpu.lock timeout 600 .venv/bin/python code/nvidia/serve_hf_model.py --selftest        # starts, queries itself, exits
.venv/bin/python code/nvidia/bench_decode.py --plot work/chapters/ch33/bench_decode.json                 # -> work/chapters/ch33/nv_decode_batch.png
# anywhere (CPU, no download; a tiny random Qwen2-shaped model and a BPE trained on three sentences):
OMP_NUM_THREADS=4 python -m pytest code/nvidia/test_serve_hf_model.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```
4 passed in 2.21s
```

The tests: the KV-bytes formula against the config, greedy determinism and token accounting through `Engine.chat`, a full HTTP round trip including streaming (the concatenated deltas equal the non-streaming text) and a 400 on a bad request, and `generate` with `min_new_tokens == max_new_tokens` returning exactly `(B, T + new)` with identical rows for identical prompts.

---

### 🔬 Do: an experiment, end to end

**Research move: a measurement against a physical bound, with repeats.** The bandwidth bound turns "fast" into a fraction you can predict and check; repeated sweeps turn one table into a range.

**Question and hypotheses.** Can batching raise aggregate generation throughput without an equally large rise in per-sequence latency? (H1) Batching is nearly free up to batch 16: total throughput at B16 is at least 8× the B1 rate in every sweep (that is, the step time less than doubles). (H2) Batch-1 decoding is bandwidth-limited but not at the bound: it reaches 50–80 % of weights ÷ bandwidth.

**Design.** The driver reuses `bench_decode.run` unchanged on the locally cached Qwen2.5-0.5B-Instruct snapshot. It varies batch (1, 4, 16) and holds fixed seed 0, bf16 weights, greedy decoding, identical prompts and exactly thirty-two generated tokens per sequence. Each run performs three sweeps, the middle one in reverse batch order. The script warms generation up, synchronizes CUDA, and *estimates* the decode step by subtracting a separately timed prefill from total generation time and dividing by the output count; that is not a direct timestamp of each decode interval, so keep the convention when comparing rows. You run the driver **twice**, as separate locked jobs. **Metrics:** total tokens/s, per-sequence tokens/s, estimated step ms; derived: B16 ÷ B1 throughput and B1 ÷ bound. **Variance source:** min–max over the three sweeps within a run, and the difference between the two runs. **Reference:** the author's run below; the bound at B1 is 989 MB per step ÷ 262 GB/s (Chapter 28's canonical read bandwidth) = 3.78 ms, i.e. about 265 tokens/s (§33.4 used its own 246.8 GB/s copy measurement and got 249).

The driver never downloads. Its default `--model` is your snapshot under `work/scratch/hf_cache/`, where §33.13's `hf download` puts it. The first line below finds that snapshot folder and the command names it with `--model`, so the log shows which snapshot ran. If that line prints nothing, run §33.13's `hf download` first; the driver then stops with `no local Hugging Face snapshot` before it creates the `--out` folder. Record the snapshot hash (the last folder name). The driver refuses an `--out` folder that already exists: if a run stops early, remove its `repeat0N` folder before you retry. Check `nvidia-smi` and `uptime`; then, from the repository root on the Spark (well under a minute of GPU per run):

```bash
SNAP=$(ls -d work/scratch/hf_cache/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/* | head -n 1); echo "$SNAP"
for r in 1 2; do
  OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    flock ~/file.transformer/.gpu.lock timeout 300 \
    .venv/bin/python code/research/experiments/ch33_decode.py --device cuda --model "$SNAP" --out work/chapters/ch33/repeat0$r
done
cat work/chapters/ch33/repeat0*/raw.txt
```

Each run directory keeps `repeat0.json`–`repeat2.json` (one per sweep), their transcripts, `raw.txt` and `result.json`. For CPU practice, add `--smoke` and an `--out` under `work/chapters/ch33/extra/`; see the [driver guide](../code/research/experiments/README.md).

| Run | B | Estimated step ms | Total tok/s median (min–max) | Per-sequence tok/s | B16 ÷ B1 | B1 ÷ bound |
|---|---|---|---|---|---|---|
| repeat01 / repeat02 | 1 / 4 / 16 | ___ | ___ | ___ | ___× | ___ % |

**[run on the Spark]** Author's reference, 2026-10-06, `example-gpu-host`; NVIDIA GB10, torch 2.14.1+cu130 (`runs/research/reference/ch33/reference/raw.txt`):

```text
device=cuda Qwen2.5-0.5B-Instruct fixed_new_tokens=32 repeats=3 seed=0
B estimated_step_ms median_total_tok_s min_total_tok_s max_total_tok_s
1 6.719 148.8 143.7 156.6
4 7.373 542.5 537.7 558.4
16 7.429 2153.6 2042.0 2173.9
```

Derived from it: B16 ÷ B1 = 2153.6 ÷ 148.8 = 14.5×; per-sequence rate at B16 = 2153.6 ÷ 16 = 134.6 tok/s, against 148.8 alone; B1 ÷ bound = 148.8 ÷ 265 = 56 % (60 % against §33.4's 249).

**What would change your mind.** H1 fails if any sweep gives B16 ÷ B1 below 8×: then something that scales with batch (attention over separate caches, sampling, the logits) already dominates at B16 on your setup. H2 fails if B1 exceeds about 80 % of the bound (the eager overhead of §33.4 has gone, so find out why) or falls below 50 % (something else is slow: another GPU job, a CPU-bound loop). A short-output artefact of the prefill subtraction would instead require repairing the timer before interpreting anything: rerun §33.13's `bench_decode.py --batches 1,4,16 --new-tokens 128` (under the lock, with `--out work/chapters/ch33/longer.json`) and see whether the step estimate moves. **What this does not show:** requests that arrive at different times (continuous batching), prompts of different lengths, network queues, or answer quality.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.2730 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
33-trial1 (exit 0):
device=cuda Qwen2.5-0.5B-Instruct fixed_new_tokens=32 repeats=3 seed=0
B estimated_step_ms median_total_tok_s min_total_tok_s max_total_tok_s
1 6.616 151.1 151.0 155.8
4 6.745 593.0 581.2 593.6
16 7.170 2231.4 2196.1 2244.0
33-trial2 (exit 0):
device=cuda Qwen2.5-0.5B-Instruct fixed_new_tokens=32 repeats=3 seed=0
B estimated_step_ms median_total_tok_s min_total_tok_s max_total_tok_s
1 6.615 151.2 150.8 158.2
4 6.717 595.5 577.7 597.4
16 7.311 2188.6 2165.6 2245.7
```

### 🛠 Build: the artefact

Your artefact is the **measurement table** `work/chapters/ch33/results.md`: for each run (`repeat01`, `repeat02`) and batch, the estimated step, total and per-sequence tokens/s with sweep ranges; the two derived ratios; a reference column (the author's run and the 265 tokens/s bound, with its arithmetic); the model snapshot hash; and two sentences describing exactly what the timer measures. Verify from the sweep JSON that every sequence produced exactly thirty-two tokens. Compare with `runs/research/reference/ch33/reference/` (local/historical artifact omitted); do not copy it, and do not treat generated prose as a quality evaluation.

**Done when** this prints `ch33 done` (it fails on a fresh clone, where `work/chapters/ch33/` does not exist yet, and on a copy of the author's reference folder):

```bash
test -f work/chapters/ch33/repeat02/result.json && grep -q "repeat02" work/chapters/ch33/results.md \
  && grep -qi "per-sequence" work/chapters/ch33/results.md \
  && grep -Eq "^Prediction score: (hit|near|miss)" work/chapters/ch33/log.md && echo "ch33 done"
```

### 🗣 Speak: explain it out loud

Record two minutes from this skeleton:

- **Claim:** “For this 0.5B model on the Spark, batching sixteen sequences raised total throughput ___× while each sequence slowed only to ___ tokens/s.”
- **Why:** “Each decode step reads all the weights once, whatever the batch; sixteen sequences share that read.”
- **Evidence:** “Two runs of three sweeps: B1 ___ tok/s (___ % of the 265 tokens/s bound), B16 ___ tok/s total.”
- **Caveat:** “A fixed batch of identical prompts; arriving requests need a scheduler, and the step time is an estimate.”

**Whiteboard:** draw a prefill followed by cached decode steps for a fixed batch; mark when the first output token appears and where this benchmark starts and stops its clocks; then write the bound as bytes per step ÷ bandwidth and evaluate it.

**Model abstract (150 words):** use this measured reference to check scope; write your own abstract from your runs before requesting feedback.

We repeated the chapter's plain-transformers decoding benchmark on a Qwen2.5-0.5B-Instruct model using an NVIDIA GB10 and bf16 weights. Three sweeps compared identical prompts at batch sizes one, four and sixteen, with greedy generation fixed to thirty-two new tokens per sequence. Median throughput increased from 148.8 to 542.5 to 2153.6 tokens per second. The corresponding estimated step latencies were 6.719, 7.373 and 7.429 milliseconds. Batch order was reversed in the middle repetition, and all raw measurements were retained. The pattern supports amortizing shared step costs across concurrent sequences in this fixed-batch workload. Timing subtracts a separately measured prefill from generation duration and divides by the output count, so the step estimate is not direct inter-token latency. This experiment neither measures continuous batching nor includes network queues, heterogeneous prompts or answer quality. Those limits matter when translating throughput into a serving claim; a request-arrival experiment would be needed before choosing deployment settings.

**The senior researcher's follow-up question:** “Your batch-1 rate is about half the bandwidth bound. Where does the other half go, and how would you prove it?” *A good answer names the candidates (kernel launches between the dozen operations per layer, `generate`'s Python between steps, sampling and the logits) and proposes a measurement that separates them: a profiler timeline of one decode step (Chapter 32), or the same step captured in a CUDA graph to remove launch gaps; it predicts which change should move the fraction toward 90 % (§33.4's table of serving mechanisms).* Two more: “Why not advertise the B16 rate to one user?” *It sums sixteen streams; one stream gets its own tokens only.* “Does the copy-based ceiling explain all remaining time?” *No; it is a traffic model, and launches, sampling and cache work need separate attribution.*

### 📓 Act: the researcher's log

Create `work/chapters/ch33/log.md` from the [research log template](../code/research/research_log_template.md): **date / question / prediction / setup / result / interpretation / surprise / prediction score / decision / next experiment**. Record the snapshot hash and link both runs' `raw.txt`, your table, abstract and recording.

**Score the prediction** on its own line: `Prediction score: hit — ...`, `near — ...` or `miss — ...`. Criterion: **hit** if your B1 rate (a) is within 15 % of the measured median *and* your B16 ÷ B1 ratio (b) within 25 %; **near** if you predicted that batching helps a lot (b ≥ 8×) but missed a magnitude; **miss** if you predicted throughput would fall, or rise only in proportion to step time. Explain without rewriting the prediction. State one next experiment with a stopping condition.

**Spaced practice:** redraw the whiteboard tomorrow and next week without notes; revisit your weakest critique dimension when re-scoring the five skills monthly ([mentor loop](../MENTOR.md)).

**Open questions:**

- When do paged cache blocks improve serving utilization? [PagedAttention](../paper/explainers/kwon_vllm_pagedattention_2309.06180.md).
- How should throughput be paired with output quality? [Chapter 42](42_evaluation.md).
- Does a production server on the same Spark reach a higher fraction of the bound for a larger model? [Chapter 57](57_nemotron.md) measured 97.82 tok/s with DSpark speculative decoding and 79.80 without, for Nemotron 3.5 Lightning, a single sequence at 32K context.

**Submit for critique:** render the fixed prompt with your files and paste it, with the [rubric](../code/research/rubric.md), into Claude or Codex; include the raw evidence:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch33/log.md ABSTRACT=work/chapters/ch33/abstract.md \
  RESULTS=work/chapters/ch33/results.md RAW=work/chapters/ch33/repeat01/raw.txt \
  > work/chapters/ch33/critique_prompt.txt
```

Save the critique in your log. After the protocol's reflection interval, record **agree / disagree with evidence / next step**, then revise the weakest part.

## ✅ Check yourself

1. Why did the three concurrent clients in §33.3 get 147, 133 and 88 tokens/s and *no* more total throughput than one client? *(The server holds a lock around `generate`, so they ran one after another at single-stream speed; the 10-token answer looks slowest because its prefill is amortized over few tokens. A batched server would have run all three in one step at nearly the $B=1$ step time: §33.4's table.)*
2. Compute the bandwidth bound for this model at $B=1$ and compare it with the measurement. *(988,065,536 B of weights + 110 × 12,288 B of cache = 989.4 MB per step; at the measured 246.8 GB/s that is 4.01 ms, so ≤ 249 tokens/s. Measured 6.51 ms = 153.5 tokens/s, 62 % of the bound; the rest is kernel-launch and Python overhead.)*
3. Between $B=1$ and $B=16$ the step time rose 17 % and the throughput 13.7×. Why, and when does this stop? *(Every step reads all the weights once regardless of $B$, so sequences share the read. It stops when per-sequence work (attention over each cache, the $(B, V)$ logits, sampling) and the KV reads grow to match: here by $B=64$–$256$, with the step at 22.7 ms and only 24 % of the bound.)*
4. What did TensorRT-LLM 1.2 remove, and what does the product consist of now? *(The TensorRT engine backend: `trtllm-build`, checkpoint conversion, `LLM(backend="tensorrt")`. It is now a PyTorch-based runtime with NVIDIA's kernels, paged KV cache, in-flight batching, CUDA graphs and FP8/NVFP4 support, loading Hugging Face checkpoints directly, served by `trtllm-serve`.)*
5. Which quantized formats does the docs' matrix give for sm120-class Blackwell, and which not? *(NVFP4, MXFP4, FP8 per-tensor and FP8 KV cache yes; FP8 block-scaling and rowwise, NVFP4 KV cache, W4A16/W4A8 AWQ and GPTQ no. sm121 is not listed separately.)*
6. Which two NVIDIA documents name the DGX Spark explicitly as a supported inference target, and which product's docs do not mention it at all? *(TensorRT-LLM's supported-hardware page and release-1.2 notes ("DGX Spark Support (Beta)"), and NIM's support matrix ("NVIDIA-GB10 … set NIM_KVCACHE_PERCENT=0.75 on GB10") and 1.14.0 release notes; NeMo's docs never mention it; only the DGX Spark playbook (AutoModel) does.)*
7. In NeMo's recipe, what are `tensor_model_parallel_size`, `pipeline_model_parallel_size`, `context_parallel_size` and `expert_model_parallel_size`, and why are they all 1 on one Spark? *(Chapter 22.10's four ways to cut a model: by matrix columns/rows, by layers, by sequence position, by MoE expert. They exist to fit a model across GPUs; one Spark has one GPU, and 128 GB holds anything you can train on it without cutting.)*
8. On the single-Spark `NCCL_DEBUG=INFO` log, what do `Bootstrap: Using enP7s7`, `NET/IB : No device found` and `nRanks 1` each tell you, and what should change on a correctly cabled two-Spark run? *(Peers are found over the 10 GbE management interface; no ConnectX-7 RoCE device was visible so data would go over TCP sockets; one rank makes every collective a no-op. Two nodes should show `nRanks 2 nNodes 2`, a `roce…` NET/IB device, and the same loss as one process at twice the batch.)*

## Sources

All pages below were opened on 2026-12-08 unless a line says otherwise. The numbered list after the map in §33.2 keeps its own numbering and its 2026-10-06 reading date.

**Primary sources**

1. *Triton Inference Server Release 26.11* and *Release 26.09* release notes, NVIDIA. https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-11.html and https://docs.nvidia.com/deeplearning/triton-inference-server/release-notes/rel-26-09.html. Accessed 2026-12-08. Used in §33.2 (Triton row), §33.7.
2. *Triton Inference Server* README, NVIDIA (GitHub). https://github.com/triton-inference-server/server. Accessed 2026-12-08. Current release and product name, §33.7.
3. *Triton Inference Server User Guide*: model repository, dynamic batcher, metrics, quickstart, NVIDIA. https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_repository.html, https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html, https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/metrics.html, https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/getting_started/quickstart.html. Accessed 2026-12-08. §33.6 (plan portability), §33.7.
4. *Triton backends* README, NVIDIA (GitHub). https://github.com/triton-inference-server/backend. Accessed 2026-12-08. Backend list, §33.7.
5. *TensorRT-LLM* release notes, backend-removal note, supported hardware, quantization matrix, `trtllm-serve` reference, NVIDIA. https://nvidia.github.io/TensorRT-LLM/release-notes.html, https://nvidia.github.io/TensorRT-LLM/legacy/tensorrt-backend-removal.html, https://nvidia.github.io/TensorRT-LLM/supported-hardware.html, https://nvidia.github.io/TensorRT-LLM/features/quantization.html, https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/trtllm-serve.html. Accessed 2026-12-08. §33.2, §33.6, §33.12, Check yourself 4–6.
6. *TensorRT-LLM releases*, NVIDIA (GitHub). https://github.com/NVIDIA/TensorRT-LLM/releases. Accessed 2026-12-08. Latest release, §33.6.
7. *TensorRT* documentation: how TensorRT works, support matrix, 11.3.0 release notes, NVIDIA. https://docs.nvidia.com/deeplearning/tensorrt/latest/architecture/how-trt-works.html, https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html, https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/release-notes-11/11.3.0.html. Accessed 2026-12-08 (the support matrix is now for TensorRT 11.5.0). §33.2, §33.6.
8. *NVIDIA NIM for LLMs* overview, support matrix, quickstart (version 2.1.7) and 1.14.0 release notes, NVIDIA. https://docs.nvidia.com/nim/large-language-models/latest/about-nim-llm/overview.html, https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html, https://docs.nvidia.com/nim/large-language-models/latest/get-started/quickstart.html, https://archive.docs.nvidia.com/nim/large-language-models/1.14.0/release-notes.html. Accessed 2026-12-08. §33.2, §33.5, §33.8, §33.12, Check yourself 6.
9. *vLLM* cache configuration source (`gpu_memory_utilization`), vLLM project (GitHub). https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/config/cache.py. Accessed 2026-12-08. §33.5.
10. *NVIDIA Dynamo* README and documentation (v1.7.1), NVIDIA. https://github.com/ai-dynamo/dynamo and https://docs.nvidia.com/dynamo/latest/index.html. Accessed 2026-12-08. §33.2, §33.8.
11. *NeMo Framework User Guide* (index, changelog, AutoModel), *Megatron Bridge* and *NeMo RL* documentation, NVIDIA. https://docs.nvidia.com/nemo-framework/user-guide/latest/index.html, https://docs.nvidia.com/nemo-framework/user-guide/latest/changelog.html, https://docs.nvidia.com/nemo-framework/user-guide/latest/automodel/index.html, https://docs.nvidia.com/nemo/megatron-bridge/latest/index.html, https://docs.nvidia.com/nemo/rl/latest/index.html. Accessed 2026-12-08. §33.9.
12. *Transformer Engine* documentation (2.21.0): index and installation, NVIDIA. https://docs.nvidia.com/deeplearning/transformer-engine/index.html and https://docs.nvidia.com/deeplearning/transformer-engine/installation.html. Accessed 2026-12-08. §33.2, §33.9.
13. *NCCL* user guide (overview, environment variables), installation guide and release-notes index, NVIDIA. https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/overview.html, https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html, https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html, https://docs.nvidia.com/deeplearning/nccl/release-notes/index.html. Accessed 2026-12-08. §33.10.
14. *DGX Spark User Guide: Spark clustering*, NVIDIA. https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html. Accessed 2026-12-08. §33.10.
15. *DGX Spark playbooks*: NCCL, NeMo fine-tune, vLLM, connect two Sparks, NIM, NVIDIA. https://build.nvidia.com/spark/nccl, https://build.nvidia.com/spark/nemo-fine-tune, https://build.nvidia.com/spark/vllm, https://build.nvidia.com/spark/connect-two-sparks, https://build.nvidia.com/spark/nim-llm. Accessed 2026-12-08 (landing pages only; rewritten since 2026-10-06). §33.5, §33.8, §33.9, §33.10.
16. *torchrun (Elastic Launch)*, PyTorch 2.14 documentation. https://docs.pytorch.org/docs/2.14/elastic/run.html. Accessed 2026-12-08. §33.10.
17. *Text generation* guide, Hugging Face Transformers documentation. https://huggingface.co/docs/transformers/main/en/llm_tutorial. Accessed 2026-12-08. Left padding, §33.4, §33.12.
18. *DALI support matrix* and *RAPIDS installation guide*, NVIDIA. https://docs.nvidia.com/deeplearning/dali/user-guide/docs/support_matrix.html and https://docs.nvidia.com/datascience/install/. Accessed 2026-12-08. §33.2 (DALI and cuDF rows).
19. Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, arXiv:2309.06180. Read through the repository's [explainer](../paper/explainers/kwon_vllm_pagedattention_2309.06180.md), not re-opened on arXiv. 🧠 Think, §33.4, §33.5.

**Secondary sources to expand with**

- Chip Huyen, *Designing Machine Learning Systems* (O'Reilly, 2022): serving, batching and latency–throughput trade-offs.
- Stanford CS336, *Language Modeling from Scratch*: the inference and systems lectures cover KV caching and decode throughput.
- Miao et al., *Towards Efficient Generative Large Language Model Serving: A Survey from Algorithms to Systems*: a survey of the mechanisms in §33.4's table.
- NVIDIA GTC session recordings on TensorRT-LLM, Triton and NIM: vendor talks that walk through the products in §33.6–33.8.

These four are suggestions; none was opened for this check.

**Unverified claims**

- §33.5: the vLLM quotes from `docs.vllm.ai` (compute capability 7.5, the aarch64 wheel name, `--ipc=host`, the Docker command). The site returned HTTP 429 on 2026-12-08.
- §33.5 and §33.2 row [21]: the playbook's `nvcr.io/nvidia/vllm:26.05.post1-py3` image and its troubleshooting row. Not on the current landing page.
- §33.5: that sm_120 binaries run on the GB10 (sm_121). Not tested.
- §33.6: the playbook's `release:1.3.0rc13` tag and port 8355 (the URL now redirects to GitHub); the pip route's CUDA 13.2 and `torch==2.14.0+cu132` requirement for the current release; whether GB10 differs from the sm120 row of the quantization matrix.
- §33.8: the playbook's `docker run` form and its unified-memory sentence. Not on the current page.
- §33.9: the recipe file name `qwen3_8b_squad_spark.yaml`. Not on the current landing page.
- §33.10: the playbooks' one-cable sentence, the static addresses, `NCCL_SOCKET_IFNAME=enP7s7` and the routing sentence. Not on the current landing pages.
- Not re-opened on 2026-12-08, so standing as read on 2026-10-06: the NGC catalog pages (container tags, sizes, architectures), the NVIDIA blog posts quoted in §33.6 and §33.8, the TensorRT-LLM quick-start and performance-overview pages, the NeMo 25.09 pages behind §33.9's recipe, the Megatron-Core, Transformer Engine FP8-primer, Nsight, AI Workbench, Isaac, Omniverse, Riva and Clara pages in §33.2, the DGX Spark known-issues and porting-guide pages, the Hugging Face model card, and the `transformers` v4.56.0 release note in §33.12.

Previous: [Chapter 32: Profiling and optimizing training and inference on the GPU ←](32_profiling_and_optimization.md)

Next: [Chapter 34: Cloud GPUs with NVIDIA Brev: renting an H200 for the big runs →](34_brev_cloud_gpus.md)
