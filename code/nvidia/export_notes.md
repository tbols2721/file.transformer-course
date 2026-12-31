# Export and deployment notes: TensorRT-LLM, NIM, NeMo, vLLM, NCCL on the DGX Spark (aarch64 + Blackwell GB10)

Companion to Chapter 33. Everything here is **[from docs]** unless marked **[run on the Spark]**. Versions and
support statements were read on 2026-10-06 from the URLs given; re-check them before you rely on them, because
these products release weekly. Nothing in this file was executed on the Spark: the tutorial's rules forbid
pulling or running containers unless the owner approves a specific image, and no approval marker existed when this
chapter was written (`~/file.transformer/runs/NGC_PULL_APPROVED` was absent).

Machine facts used below **[run on the Spark]**: `NVIDIA GB10`, compute capability 12.1 (`torch.cuda.get_device_properties(0)`),
driver 595.91.07, CUDA 13.0 toolkit, aarch64, Docker with the NVIDIA Container Toolkit, 121 GB unified memory
reported by `free -g`. The venv has `torch 2.14.1+cu130`, `transformers 5.18.0`, `nvidia-nccl-cu13 2.30.7`.

---

## 1. TensorRT-LLM

**Support status.** The current docs list the machine by name: "NVIDIA Blackwell: B200, GB200, B300, GB300, DGX Spark"
(https://nvidia.github.io/TensorRT-LLM/supported-hardware.html). Release 1.2's notes call it "DGX Spark Support (Beta):
Added beta support for single-node DGX Spark" and list validated models and precisions (GPT-OSS-20B/120B MXFP4;
Llama-3.1-8B-Instruct FP16/FP8/NVFP4; Llama-3.3-70B-Instruct FP8/NVFP4; Qwen3-8B/14B FP16/FP8/NVFP4; Qwen3-32B
FP16/NVFP4; Qwen3-30B-A3B; Nemotron-Nano-9B-v2 FP4; Phi-4 variants) (https://nvidia.github.io/TensorRT-LLM/release-notes.html).
The older page https://nvidia.github.io/TensorRT-LLM/reference/support-matrix.html is stale (it still describes the
0.x layout) but does say "TensorRT-LLM requires Linux x86_64 or Linux aarch64". NVIDIA's wheel index publishes
`tensorrt_llm-1.2.1-cp312-cp312-linux_aarch64.whl` (https://pypi.nvidia.com/tensorrt-llm/), and the NGC image
`nvcr.io/nvidia/tensorrt-llm/release:1.2.1` is a multi-arch manifest (linux/amd64 + linux/arm64).

**Versions (2026-10-06).** Latest stable release `v1.2.1` (2026-04-20); weekly pre-releases up to `v1.3.0rc29`
(2026-09-29) (https://github.com/NVIDIA/TensorRT-LLM/releases). The DGX Spark playbook pins
`nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc13` (https://build.nvidia.com/spark/trt-llm).

**The big change: no engine build any more.** Since release 1.2: "The TensorRT engine backend has been removed.
PyTorch is now the sole execution backend for TensorRT LLM." `trtllm-build`, `trtllm-refit`, `trtllm-prune`, the
per-model `convert_checkpoint.py` scripts and `LLM(backend="tensorrt")` are gone; "HuggingFace checkpoints load
directly" (https://nvidia.github.io/TensorRT-LLM/legacy/tensorrt-backend-removal.html,
https://nvidia.github.io/TensorRT-LLM/release-notes.html). Chapter 33.6 explains what an engine was and why the
design moved.

**Container route (the documented one for DGX Spark).** Needs the owner's approval of the image first.

```bash
# [from docs] https://nvidia.github.io/TensorRT-LLM/installation/installation-guide.html
docker pull nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc29
docker run --rm -it --ipc host --gpus all --ulimit memlock=-1 --ulimit stack=67108864 -p 8000:8000 \
    nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc29
# [from docs] DGX Spark playbook form, https://build.nvidia.com/spark/trt-llm (image 1.3.0rc13 there):
docker run --name trtllm_llm_server --rm -it --gpus all --ipc host --network host -e HF_TOKEN=$HF_TOKEN \
    nvcr.io/nvidia/tensorrt-llm/release:1.3.0rc13
# inside the container, an OpenAI-compatible server (the playbook uses --port 8355):
trtllm-serve "Qwen/Qwen2.5-0.5B-Instruct" --port 8355
```

**pip route.** The docs' tested path is Ubuntu 24.04 with the CUDA 13.2 toolkit and `torch==2.14.0` from the cu132
index, then `pip3 install tensorrt_llm` (https://nvidia.github.io/TensorRT-LLM/installation/installation-guide.html).
Our venv has torch 2.14.1+cu130 and the Spark has the 13.0 toolkit, so this would pull a second torch and may not
match; do it in a throwaway venv, not the shared one. Also needs `libopenmpi-dev` (apt, i.e. the owner).

```bash
# [from docs] same URL
pip3 install torch==2.14.0 torchvision --index-url https://download.pytorch.org/whl/cu132
pip3 install --ignore-installed pip setuptools wheel && pip3 install tensorrt_llm
python3 -c "import tensorrt_llm"
# nightlies: pip3 install "tensorrt_llm==<version>" --extra-index-url https://pypi.nvidia.com/trtllm_nightly/
```

**Python LLM API and server** (https://nvidia.github.io/TensorRT-LLM/quick-start-guide.html):

```python
# [from docs]
from tensorrt_llm import LLM, SamplingParams
llm = LLM(model="TinyLlama/TinyLlama-1.1B-Chat-v1.0")       # HF name, local path, or a ModelOpt-quantized checkpoint
prompts = ["Hello, my name is", "The capital of France is", "The future of AI is"]
sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
for output in llm.generate(prompts, sampling_params):
    print(f"Prompt: {output.prompt!r}, Generated text: {output.outputs[0].text!r}")
```

```bash
# [from docs] OpenAI-compatible server: /v1/models /v1/completions /v1/chat/completions /health /metrics
trtllm-serve "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
trtllm-serve "nvidia/Qwen3-8B-FP8"          # pre-quantized checkpoint; "Ensure your GPU supports FP8"
# flags: --tp_size --pp_size --ep_size --host --port --max_batch_size --max_num_tokens --max_seq_len
#        --kv_cache_free_gpu_memory_fraction --kv_cache_dtype --extra_llm_api_options
# https://nvidia.github.io/TensorRT-LLM/commands/trtllm-serve/trtllm-serve.html
curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "messages":[{"role":"user","content":"Where is New York? Tell me in a single sentence."}], "max_tokens": 32, "temperature": 0}'
```

**Quantization on this GPU** (https://nvidia.github.io/TensorRT-LLM/features/quantization.html). The docs' hardware
matrix row nearest to GB10 is "Blackwell(sm120)": NVFP4 yes, MXFP4 yes, FP8 per-tensor yes, FP8 KV cache yes; FP8
block scaling, FP8 rowwise, NVFP4 KV cache, W4A8/W4A16 AWQ and GPTQ **not** supported on sm120 (they are on
sm100/sm103). sm121 is not listed separately (unverified whether GB10 differs from sm120). Pre-quantized checkpoints
come from NVIDIA Model Optimizer: `LLM(model='nvidia/Llama-3.1-8B-Instruct-FP8')`; to make your own,
`git clone https://github.com/NVIDIA/Model-Optimizer.git && cd Model-Optimizer/examples/llm_ptq && scripts/huggingface_example.sh --model <hf_model> --quant fp8`.
The Spark playbook's model table uses NVFP4 checkpoints such as `nvidia/Llama-3.1-8B-Instruct-FP4` and notes
"not all model architectures are supported for NVFP4 quantization".

**Known GB10 caveats from the issue tracker** (https://github.com/NVIDIA/TensorRT-LLM/issues/15793 and release notes
v1.3.0rc26): "NVFP4 W4A16 mixture-of-experts models are unsupported on SM120 Blackwell GPUs"; MLA models (DeepSeek)
"may hang or crash during generation on SM120"; a redundant KV host-cache tier on unified-memory systems (fix PR #12301).

---

## 2. NVIDIA NIM

**What it is.** "NVIDIA NIM for Large Language Models (LLM) and Vision Language Models (VLM) is a production-ready way
to run large language models and vision language models with NVIDIA inference microservices (NIMs)"; it "provides
native OpenAI-compatible API endpoints" and is "built on vLLM" (https://docs.nvidia.com/nim/large-language-models/latest/about-nim-llm/overview.html).

**Support status for this machine.** The support matrix's Blackwell table has a row "NVIDIA-GB10 | 128 GB (unified
memory) | All profiles; use --gpu-memory-utilization 0.75 on GB10" and the rule "generic NVFP4 profiles require
Streaming Multiprocessor (SM) 10.0+ (Blackwell) ... BF16 and W4A16 run on any Ampere-class or newer GPU (SM 8.0+)"
(https://docs.nvidia.com/nim/large-language-models/latest/reference/support-matrix.html). NIM 1.14.0 "Added support
for DGX Spark hardware" with dedicated images `llama-3.1-8b-instruct-dgx-spark`, `nvidia-nemotron-nano-9b-v2-dgx-spark`,
`qwen3-32b-dgx-spark`; "INT4/INT8 quantized profiles are not supported for Blackwell GPUs"
(https://docs.nvidia.com/nim/large-language-models/1.14.0/release-notes.html). The NGC entry for the Spark image says
"Multi-Arch Support: Yes", 9.2 GB compressed, multinode not supported
(https://catalog.ngc.nvidia.com/orgs/nim/teams/meta/containers/llama-3.1-8b-instruct-dgx-spark). The docs do not
use the word "aarch64" anywhere (unverified beyond the multi-arch flag).

**API key.** Get one at https://ngc.nvidia.com/setup/api-key. "An NGC API key is only required to download Production
Branch (PB) models or NIMs released prior to NIM LLM and VLM version 2.0.10"; "For eligible public-catalog NIMs,
NGC_API_KEY and Docker login are optional" (https://docs.nvidia.com/nim/large-language-models/latest/get-started/quickstart.html).
Developer Program members get free access for development on up to two nodes or 16 GPUs
(https://developer.nvidia.com/blog/access-to-nvidia-nim-now-available-free-to-developer-program-members).

```bash
# [from docs] DGX Spark NIM playbook, https://build.nvidia.com/spark/nim-llm
export NGC_API_KEY="<YOUR_NGC_API_KEY>"
echo "$NGC_API_KEY" | docker login nvcr.io --username '$oauthtoken' --password-stdin
export IMG_NAME="nvcr.io/nim/meta/llama-3.1-8b-instruct-dgx-spark:latest"
export LOCAL_NIM_CACHE=~/.cache/nim; mkdir -p "$LOCAL_NIM_CACHE"
docker run -it --rm --name=nim-llm \
  --gpus all --shm-size=16GB \
  -e NGC_API_KEY=$NGC_API_KEY \
  -v "$LOCAL_NIM_CACHE:/opt/nim/.cache" \
  -p 8000:8000 \
  $IMG_NAME
# generic quickstart form (https://docs.nvidia.com/nim/large-language-models/latest/get-started/quickstart.html):
export NIM_LLM_IMAGE=nvcr.io/nim/meta/llama-3.1-8b-instruct:2.0.13
docker run --gpus=all -e NGC_API_KEY=$NGC_API_KEY -v "$LOCAL_NIM_CACHE:/opt/nim/.cache" -p 8000:8000 ${NIM_LLM_IMAGE}
# query (same endpoints as Chapter 33.3's server):
curl -s http://localhost:8000/v1/models
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "meta/llama-3.1-8b-instruct", "messages": [{"role": "user", "content": "Hello! How are you?"}], "max_tokens": 100}'
```

Playbook caveat on unified memory: "you may encounter memory issues even when within the memory capacity of DGX
Spark"; the suggested cache flush (`sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`) needs root, so it is the
owner's call.

---

## 3. NeMo (fine-tuning)

**Which NeMo.** The NeMo Framework docs' changelog says "NeMo 2 will be deprecated starting 25.11" in favour of two
successors: **Megatron Bridge** ("a PyTorch-native library within the NeMo Framework that provides pretraining, SFT
and LoRA", Megatron-Core underneath; https://docs.nvidia.com/nemo/megatron-bridge/latest/index.html) and **NeMo
AutoModel** ("Load any Hugging Face model, point at your data, and start training; no checkpoint conversion";
https://docs.nvidia.com/nemo-framework/user-guide/latest/automodel/index.html)
(https://docs.nvidia.com/nemo-framework/user-guide/latest/changelog.html). NeMo 2.0 pages now live under versioned
URLs, e.g. https://docs.nvidia.com/nemo-framework/user-guide/25.09/nemo-2.0/index.html.

**Containers.** `nvcr.io/nvidia/nemo:<yy.mm>`; the docs' newest changelog entry is 26.02, the NGC catalog shows
latest tag 26.08 with "Multi-Arch Support: Yes" and separate linux/amd64 and linux/arm64 layers for 26.08.01
(https://catalog.ngc.nvidia.com/orgs/nvidia/containers/nemo/tags). `nvcr.io/nvidia/nemo-automodel:<tag>` likewise
(latest 26.08, multi-arch). The NeMo docs themselves never mention DGX Spark or GB10 (NOT FOUND); the only official
DGX Spark fine-tuning instructions are the playbook below, which uses AutoModel.

```bash
# [from docs] DGX Spark playbook "Fine-Tune with NVIDIA NeMo", https://build.nvidia.com/spark/nemo-fine-tune
docker pull nvcr.io/nvidia/nemo-automodel:26.02          # the GitHub README says 26.02; the web page said 26.08
docker run --gpus all --ulimit memlock=-1 -it --ulimit stack=67108864 --entrypoint /usr/bin/bash --rm \
    nvcr.io/nvidia/nemo-automodel:26.02
# inside: LoRA on Llama-3.1-8B (needs HF_TOKEN for the gated model)
python3 examples/llm_finetune/finetune.py -c examples/llm_finetune/llama3_2/llama3_2_1b_squad_peft.yaml \
    --model.pretrained_model_name_or_path meta-llama/Llama-3.1-8B \
    --packed_sequence.packed_sequence_size 1024 --step_scheduler.max_steps 20
# a Spark-specific full-SFT recipe exists: examples/llm_finetune/qwen/qwen3_8b_squad_spark.yaml
```

**NeMo 2.0 recipe form** (for reading other people's code; https://docs.nvidia.com/nemo-framework/user-guide/25.09/llms/llama3.html,
https://docs.nvidia.com/nemo-framework/user-guide/25.09/sft_peft/peft_nemo2.html):

```python
# [from docs]
from nemo.collections import llm
recipe = llm.llama3_8b.finetune_recipe(name="llama3_8b_finetuning", dir="/path/to/checkpoints",
                                       num_nodes=1, num_gpus_per_node=8, peft_scheme='lora')   # 'lora', 'dora', 'none'
recipe.peft.target_modules = ["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"]
recipe.peft.dim = 16
recipe.peft.alpha = 32
recipe.trainer.strategy.tensor_model_parallel_size = 1      # Chapter 22.10's TP
recipe.trainer.strategy.pipeline_model_parallel_size = 1    # PP
recipe.trainer.strategy.context_parallel_size = 1           # CP (split the sequence)
recipe.trainer.strategy.expert_model_parallel_size = 1      # EP (MoE)
```

**Megatron Bridge successor form** (https://docs.nvidia.com/nemo-framework/user-guide/latest/nemo-2.0/features/peft.html):

```python
# [from docs]
from megatron.bridge.peft.lora import LoRA
lora_config = LoRA(target_modules=["linear_qkv", "linear_proj", "linear_fc1", "linear_fc2"], dim=16, alpha=32, dropout=0.1)
```

**Transformer Engine (FP8).** "Transformer Engine (TE) is a library for accelerating Transformer models on NVIDIA GPUs,
including using 8-bit floating point (FP8) precision on Hopper, Ada, and Blackwell GPUs ... On Blackwell GPUs, TE also
supports MXFP8 (Microscaling FP8) and NVFP4 formats" (https://docs.nvidia.com/deeplearning/transformer-engine/index.html).
Installation prerequisites list "Linux x86_64" only; on the Spark TE arrives inside the arm64 NGC PyTorch/NeMo
containers (the 26.09 PyTorch container ships TransformerEngine v2.19 with "Multi arch support: x86, Arm SBSA",
https://docs.nvidia.com/deeplearning/frameworks/support-matrix/index.html). Whether `pip install transformer_engine`
builds on this aarch64 venv is unverified (not attempted).

```python
# [from docs] https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Format, DelayedScaling, MXFP8BlockScaling, NVFP4BlockScaling
fp8_recipe = DelayedScaling(fp8_format=Format.HYBRID, amax_history_len=16, amax_compute_algo="max")  # E4M3 fwd, E5M2 bwd
my_linear = te.Linear(768, 768, bias=True)
with te.autocast(enabled=True, recipe=fp8_recipe):       # or recipe=MXFP8BlockScaling(...) / NVFP4BlockScaling() on Blackwell
    out = my_linear(inp)
```

---

## 4. vLLM (the owner's existing image)

**Status for this machine.** vLLM's GPU requirements: "GPU: compute capability 7.5 or higher"; "NVIDIA Blackwell GPUs
(B200, GB200) require a minimum of CUDA 12.8"; wheels exist for aarch64:
`vllm-${VLLM_VERSION}+cu${CUDA_VERSION}-cp38-abi3-manylinux_2_28_${CPU_ARCH}.whl` with `CPU_ARCH=$(uname -m)`
(https://docs.vllm.ai/en/latest/getting_started/installation/gpu.html). The docs do not mention SM 12.x or DGX Spark
(NOT FOUND). The DGX Spark playbook uses NVIDIA's own build `nvcr.io/nvidia/vllm:26.05.post1-py3` and warns
"Container startup fails | Missing ARM64 image | Rebuild vLLM image following ARM64 instructions"
(https://build.nvidia.com/spark/vllm). vLLM 0.31.0 was current on 2026-10-05 (https://pypi.org/project/vllm/).

**The image on the Spark [run on the Spark, inspect only].** `docker images` lists `vllm/vllm-openai@sha256:0a51ea5b4ae2...`
(no tag, 33.3 GB on disk); `docker image inspect` reports `arm64 linux`, created 2026-08-11, `CUDA_VERSION=13.0.2`,
`TORCH_CUDA_ARCH_LIST=8.0 8.7 8.9 9.0 10.0 11.0 12.0`, entrypoint `["vllm","serve"]`. The arch list has 12.0, not 12.1;
sm_120 binaries are expected to run on a 12.1 device by CUDA's same-major binary-compatibility rule (unverified here).

```bash
# [from docs] https://docs.vllm.ai/en/latest/deployment/docker.html  -- DO NOT RUN without the owner's approval
docker run --runtime nvidia --gpus all \
    -v ~/file.transformer/work/scratch/hf_cache:/root/.cache/huggingface \
    --env "HF_TOKEN=$HF_TOKEN" \
    -p 8000:8000 \
    --ipc=host \
    vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967 \
    --model Qwen/Qwen2.5-0.5B-Instruct --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization 0.75
# the entrypoint is `vllm serve`, so everything after the image is `vllm serve` arguments. Flags (engine_args docs):
#   --dtype auto|bfloat16|half  --max-model-len N  --gpu-memory-utilization 0.92 (default; NIM's GB10 row suggests 0.75)
#   --quantization fp8|awq|gptq|...  --tensor-parallel-size 1
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model": "Qwen/Qwen2.5-0.5B-Instruct", "messages": [{"role": "user", "content": "Why is the sky blue?"}]}'
```

Note on the cache mount: the Hugging Face cache layout used by `huggingface_hub` 1.x on the Spark
(`hub/blobs/<2-char>/<sha>` plus `hub/models--*/snapshots`) is what `/root/.cache/huggingface` inside the container
expects, so the 942 MiB download from Chapter 33.3 is reused. Unified-memory caveat from the playbook as for NIM.

---

## 5. NCCL across two Sparks

**Hardware and cabling** (https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html): "Each DGX Spark has two QSFP
ports (sometimes called "ConnectX-7 ports") on the back of the device. Each port provides up to 200 Gigabits per
second (Gb/s)"; "The QSFP ports support Ethernet configuration only"; each port appears as two Linux interfaces, each
with a RoCE device (`ibdev2netdev` shows e.g. `rocep1s0f1 port 1 ==> enp1s0f1np1 (Up)`). The playbook
(https://build.nvidia.com/spark/connect-two-sparks): "Full bandwidth can be achieved with just one QSFP cable"; use
the same physical port on both machines; static IPs via `/etc/netplan/40-cx7.yaml` (192.168.100.10/24 on node 1,
.11 on node 2) or `sudo ip addr add ...` (lost on reboot). All of that is root work for the owner.

**[run on the Spark]** On this machine `ip -br link` shows only `enP7s7` (10 GbE), `wlP9s9` and `docker0`;
`/sys/class/infiniband` is empty and `ibdev2netdev` prints nothing, so no CX-7 link is up; NCCL accordingly logged
`NET/IB : No device found` and `Using network Socket` (Chapter 33.10).

```bash
# [from docs] https://build.nvidia.com/spark/nccl  (needs apt + sudo: owner)
sudo apt-get update && sudo apt-get install -y libopenmpi-dev
git clone -b v2.30.7-1 https://github.com/NVIDIA/nccl.git ~/nccl/ && cd ~/nccl/
make -j src.build NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"     # the GB10 is sm_121
export CUDA_HOME=/usr/local/cuda MPI_HOME=/usr/lib/aarch64-linux-gnu/openmpi NCCL_HOME=$HOME/nccl/build/
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/lib64/:$MPI_HOME/lib:$LD_LIBRARY_PATH"
git clone https://github.com/NVIDIA/nccl-tests.git ~/nccl-tests/ && cd ~/nccl-tests/ && make MPI=1
export UCX_NET_DEVICES=enP7s7 NCCL_SOCKET_IFNAME=enP7s7 OMPI_MCA_btl_tcp_if_include=enP7s7   # management NIC for bootstrap
mpirun -np 2 -H <mgmt IP node 1>:1,<mgmt IP node 2>:1 \
  --mca plm_rsh_agent "ssh -o UserKnownHostsFile=/dev/null -o StrictHostKeyChecking=no" \
  -x LD_LIBRARY_PATH=$LD_LIBRARY_PATH \
  $HOME/nccl-tests/build/all_gather_perf -b 16G -e 16G -f 2
# playbook comment: bootstrap runs over enP7s7; the collective data auto-routes over the CX-7 RoCE ports.
```

The venv's `torch` bundles its own NCCL (`nvidia-nccl-cu13 2.30.7`, `torch.cuda.nccl.version() == (2, 30, 7)`
[run on the Spark]), so for PyTorch you do not need the source build above; it is for `nccl-tests`.

**`code/train_gpu.py` on two Sparks [expected]** (torchrun form from https://docs.pytorch.org/docs/2.14/elastic/run.html):

```bash
# on BOTH machines, same command; node 1's CX-7 address hosts the rendezvous
export NCCL_SOCKET_IFNAME=enp1s0f1np1 GLOO_SOCKET_IFNAME=enp1s0f1np1 NCCL_DEBUG=INFO
~/file.transformer/.venv/bin/torchrun --nnodes=2 --nproc-per-node=1 --rdzv-id=ch33 --rdzv-backend=c10d \
    --rdzv-endpoint=192.168.100.10:29400 code/train_gpu.py --device cuda --steps 200 --batch 64 --block 512 \
    --d-model 384 --layers 6 --heads 6 --kv-heads 2 --d-ff 1024
```

`train_gpu.py` needs no change: `setup_distributed` reads `RANK`/`WORLD_SIZE`/`LOCAL_RANK` from torchrun, picks the
`nccl` backend on cuda and `torch.cuda.set_device(LOCAL_RANK)` (Chapter 22.9). Expect `world 2` in its banner, half
the windows per rank, and the DDP all-reduce of the 10M model's 19 MB of bf16 gradients per step over 200 Gb/s
(~25 GB/s): under a millisecond if the link is the only cost, which the backward pass hides (Chapter 22.9).
