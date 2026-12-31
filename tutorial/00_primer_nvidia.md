# Day 0 primer: the NVIDIA ecosystem

> **Time:** ~90 min · **You need:** your laptop terminal, access to the Spark, `~/file.transformer`, the shared `.venv`, and a browser for documentation. · **Deep dive:** Chapters 28, 29, 30, 33, and 34; Chapter 32 §32.7 for profiling tools.

NVIDIA's hardware, libraries, frameworks, and services do different jobs. Today you will record their **versions**, identifying each component's release, and **dependencies**, components your program relies on. Spend forty minutes reading, thirty making an inventory and checking a matrix multiplication, then twenty measuring startup and answering the questions.

**[run here]** means laptop; **[run on the Spark]** means Spark; **[expected]** marks checks; **[from docs]** marks documentation. All pasted outputs came from Linux `aarch64` host `example-gpu-host`, 2026-10-06; the author's evidence is tracked in runs/day0/p0g/ (local/historical artifact omitted). Package absence refers only to this `.venv`.

## 1. Mental model

> ```text
> Hardware: GB10 GPU + Arm CPU, in DGX Spark
>   ↓
> Driver: communicates with GPU, manages device execution
>   ↓
> CUDA toolkit: nvcc compiler, headers, runtime, developer libraries
>   ↓
> Libraries: cuBLAS · cuDNN · NCCL · cuSPARSE · CUTLASS · TensorRT
>   ↓
> Frameworks: PyTorch · JAX · TensorRT-LLM · vLLM · NeMo · Megatron
>             Transformer Engine · DALI · RAPIDS
>   ↓
> Containers/catalog/services: NGC · NIM
>   ↓
> Tools: Nsight Systems/Compute · nvidia-smi · DCGM
>   ↓
> Platforms: DGX Spark/Station/Cloud · Brev · AI Enterprise
> ```
>
> **One-sentence model:** the framework chooses work, libraries implement it, the driver reaches the hardware, and containers and platforms package or operate that stack.
>
> **Misconception:** every CUDA-related version number must match. The driver, installed compiler, and Python package runtime are separately released components.
>
> **One-command proof:** ask the active PyTorch environment what it uses.

[run on the Spark]

```bash
flock ~/file.transformer/.gpu.lock timeout 300 .venv/bin/python -c 'import torch; print(torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.nccl.version())'
```

[run on the Spark — real output, 2026-10-06]

```text
13.0 92400 (2, 30, 7)
```


The arrows show reading order. Containers enclose application software; tools observe several layers; platforms provide a place to run it. An **API**, application programming interface, is the calls a component exposes to another.

The **driver** submits work to the GPU. The **toolkit** provides compilers and headers. **Libraries** supply reusable code; **frameworks** organize programs. A **container image** packages software; a running **container** uses it with operating-system isolation. NGC distributes packages; NIM packages model services. **Inference** computes model answers rather than updating the model through training. [from docs: CUDA toolkit overview](https://docs.nvidia.com/cuda/llms.txt), [NIM overview](https://developer.nvidia.com/nim); go deeper: Chapter 28 §28.10 and Chapter 30 §§30.1–30.2.

## 2. The 20 things you will use every day

These are environment checks. Each output is a real excerpt. PyTorch CUDA queries and calculations take the shared GPU lock.

1. **Name your execution surface.** Read host, CPU architecture, and working directory.  
    [run on the Spark] `hostname; uname -m; pwd`  
    [run on the Spark — real output, excerpt] `example-gpu-host`  
    **Gotcha:** A laptop or sandboxed shell can have different hardware access.

2. **Read driver support.** Observe the driver-reported CUDA support number.  
    [run on the Spark] `nvidia-smi`  
    [run on the Spark — real output, excerpt] `| NVIDIA-SMI 595.91.07              Driver Version: 595.91.07      CUDA Version: 13.2     |`  
    **Gotcha:** The support number is not the compiler version.

3. **Read the installed compiler.** Inspect the exact nvcc selected by path.  
    [run on the Spark] `/usr/local/cuda/bin/nvcc --version`  
    [run on the Spark — real output, excerpt] `Cuda compilation tools, release 13.0, V13.0.88`  
    **Gotcha:** A bare `nvcc` is on `PATH` only in login shells. DGX OS's `/etc/profile.d/nv_paths.sh` (`export PATH=/usr/local/cuda/bin:/opt/bin/:$PATH`) runs from `/etc/profile` in every login shell: an interactive `ssh spark` and every tmux window. One-shot `ssh spark '…'` commands, cron and services do not run it.  
    [run on the Spark] in an interactive `ssh spark` login: `type -a nvcc` → `nvcc is /usr/local/cuda/bin/nvcc`  
    [run on the Spark] as a one-shot: `ssh spark 'type -a nvcc'` → `bash: line 1: type: nvcc: not found`  
    Use the full path above, or `bash -lc`, in scripts (Chapter 27.2).

4. **Locate toolkit directories.** See the installed CUDA directory names.  
    [run on the Spark] `ls -d /usr/local/cuda*`  
    [run on the Spark — real output, excerpt] `/usr/local/cuda`  
    **Gotcha:** Directory aliases are not independent toolkit versions.

5. **Read wheel runtime versions.** Ask this interpreter for CUDA, cuDNN, and NCCL.  
    [run on the Spark] `flock ~/file.transformer/.gpu.lock timeout 300 .venv/bin/python -c 'import torch; print(torch.version.cuda, torch.backends.cudnn.version(), torch.cuda.nccl.version())'`  
    [run on the Spark — real output, excerpt] `13.0 92400 (2, 30, 7)`  
    **Gotcha:** These belong to the selected PyTorch environment.

6. **Find cuBLAS packaging.** List the framework environment’s NVIDIA packages.  
    [run on the Spark] `.venv/bin/python -m pip list | grep -i nvidia`  
    [run on the Spark — real output, excerpt] `nvidia-cublas                13.1.1.3`  
    **Gotcha:** A wheel version does not establish the toolkit library version.

7. **Find cuDNN packaging.** Read the deep-learning library distribution release.  
    [run on the Spark] `.venv/bin/python -m pip list | grep -i nvidia`  
    [run on the Spark — real output, excerpt] `nvidia-cudnn-cu13            9.24.0.43`  
    **Gotcha:** The cuDNN number is separate from CUDA’s release.

8. **Find NCCL packaging.** Read the GPU communication library release.  
    [run on the Spark] `.venv/bin/python -m pip list | grep -i nvidia`  
    [run on the Spark — real output, excerpt] `nvidia-nccl-cu13             2.30.7`  
    **Gotcha:** Installed NCCL does not prove a multi-node network works.

9. **Find cuSPARSE packaging.** Identify the sparse linear algebra component.  
    [run on the Spark] `.venv/bin/python -m pip list | grep -i nvidia`  
    [run on the Spark — real output, excerpt] `nvidia-cusparse              12.6.3.3`  
    **Gotcha:** A library can be installed without your experiment using it.

10. **Identify CUTLASS DSL.** Read its Python distribution version.  
    [run on the Spark] `.venv/bin/python -m pip list | grep -i nvidia`  
    [run on the Spark — real output, excerpt] `nvidia-cutlass-dsl           4.8.0`  
    **Gotcha:** This is not a version claim about a separate C++ checkout.

11. **Check PyTorch CUDA hardware.** Read the framework’s device metadata.  
    [run on the Spark] `flock ~/file.transformer/.gpu.lock timeout 300 .venv/bin/python code/day0/nvidia_inventory.py metadata`  
    [run on the Spark — real output, excerpt] `device=NVIDIA GB10 capability=12.1 SMs=48 warp=32 max_block=1024`  
    **Gotcha:** Querying CUDA is GPU work too; keep the lock.

12. **Inventory optional frameworks.** Query versions without importing every framework.  
    [run on the Spark] `.venv/bin/python code/day0/nvidia_inventory.py packages`  
    [run on the Spark — real output, excerpt] `jax: not installed in this venv`  
    **Gotcha:** Absence is scoped to this venv.

13. **Locate TensorRT-LLM packaging.** Check for a separate Large language model inference framework.  
    [run on the Spark] `.venv/bin/python code/day0/nvidia_inventory.py packages`  
    [run on the Spark — real output, excerpt] `tensorrt_llm: not installed in this venv`  
    **Gotcha:** A missing wheel does not survey all containers.

14. **Locate Transformer Engine packaging.** Record the precision-aware layer distribution.  
    [run on the Spark] `.venv/bin/python code/day0/nvidia_inventory.py packages`  
    [run on the Spark — real output, excerpt] `transformer-engine: 2.20.2`  
    **Gotcha:** Distribution presence does not prove import or GPU compatibility.

15. **Read the local image catalog.** List images without launching or deleting them.  
    [run on the Spark] `docker images`  
    [run on the Spark — real output, excerpt] `nvcr.io/nvidia/pytorch:26.09-py3                                                           6e8ccc607fc2       38.5GB         12.3GB        `  
    **Gotcha:** Tags identify image releases, not host packages.

16. **Read GPU container integration.** Check the Container Toolkit command version.  
    [run on the Spark] `nvidia-ctk --version`  
    [run on the Spark — real output, excerpt] `NVIDIA Container Toolkit CLI version 1.20.1`  
    **Gotcha:** Its version is separate from both Docker and CUDA.

17. **Read the timeline profiler version.** Inspect the explicit toolkit nsys path.  
    [run on the Spark] `/usr/local/cuda/bin/nsys --version; /usr/local/cuda/bin/ncu --version`  
    [run on the Spark — real output, excerpt] `NVIDIA Nsight Systems version 2025.3.2.474-253236389321v0`  
    **Gotcha:** A profiler installed elsewhere may have another release.

18. **Read the kernel profiler version.** Inspect the explicit toolkit ncu path.  
    [run on the Spark] `/usr/local/cuda/bin/nsys --version; /usr/local/cuda/bin/ncu --version`  
    [run on the Spark — real output, excerpt] `Version 2025.3.1.0 (build 36398880) (public-release)`  
    **Gotcha:** Successful version output does not grant counter access.

19. **Locate monitoring and cloud commands.** Query command paths without installing services.  
    [run on the Spark] `.venv/bin/python code/day0/nvidia_inventory.py tools`  
    [run on the Spark — real output, excerpt] `dcgmi: not on PATH`  
    **Gotcha:** Not on PATH does not always mean absent from the system.

20. **Measure startup.** Compare a fresh process with repeated warm calls.  
    [run on the Spark] `flock ~/file.transformer/.gpu.lock timeout 300 timeout 120 .venv/bin/python code/day0/nvidia_startup.py`  
    [run on the Spark — real output, excerpt] `process_cold import_s=0.535267 first_cuda_s=0.059403`  
    **Gotcha:** Process-cold is not the same as a rebooted machine.



### The version table for this Spark

A Python **wheel** is a packaged distribution installed into an environment. Its libraries may differ from the C++ toolkit's. Record the environment with each version. "Not probed" means unknown, not unsupported.

| Component | What it is | What you would use it for | Version or state on this Spark | Chapter |
|---|---|---|---|---|
| GB10 / DGX Spark | CPU/GPU desktop system | Local experiments with shared physical memory | `NVIDIA GB10`; capability 12.1, 48 SMs | 28 §§28.1–28.5 |
| NVIDIA driver | Host GPU interface | Run CUDA applications | `595.91.07`; nvidia-smi CUDA support `13.2` | 29 §29.2 |
| CUDA toolkit | Compiler, headers, developer libraries | Build your `.cu` programs | nvcc `13.0.88`, `/usr/local/cuda-13.0` | 29 §29.2 |
| CUDA runtime | Application-side CUDA API | Allocate memory and launch work | torch CUDA `13.0`; wheel `13.0.96` | 29 §29.2 |
| cuBLAS | Dense linear algebra library | Matrix multiplication | venv `nvidia-cublas 13.1.1.3`; toolkit library also present | 31 §31.14 |
| cuDNN | Deep-learning operation library | Supported convolution/attention execution | API integer `92400`; wheel `9.24.0.43` | 31 §31.14 |
| NCCL | GPU communication library | Synchronize gradients between GPUs | `(2, 30, 7)` through torch; wheel `2.30.7` | 33 §33.10 |
| cuSPARSE | Sparse linear algebra library | Calculations on sparse matrices | venv `nvidia-cusparse 12.6.3.3` | 28 §28.10 |
| CUTLASS | Matrix-kernel building tools | Build specialized tiled kernels | CUTLASS DSL wheel `4.8.0`; C++ checkout version not probed | 31 §31.14 |
| TensorRT | Inference optimization runtime | Optimize a supported network for deployment | Venv absent; system version not probed | 33 §33.6 |
| PyTorch | Tensor and training framework | Build and train the tutorial models | `2.14.1+cu130` | 29 §29.4 |
| JAX | Array/autodifferentiation framework | Alternative research programs | Venv absent | 28 §28.10 |
| TensorRT-LLM | Large language model inference framework | Serve supported language models | Venv absent | 33 §33.6 |
| vLLM | Language-model serving engine | Batch generation requests | Python package absent here; existing image digest recorded | 33 §33.5 |
| NeMo | Model training/customization ecosystem | Larger training and fine-tuning recipes | Queried distribution absent; ecosystem not probed | 33 §33.9 |
| Megatron-Core | Parallel training building blocks | Split large training work across GPUs | Venv absent | 33 §33.9 |
| Transformer Engine | Precision-aware Transformer layer library | Use supported low-precision kernels | distribution `2.20.2`; import/runtime support not tested | 28 §28.9; 33 §33.2 |
| DALI | Accelerated data pipeline library | Decode/transform training inputs | Queried distribution absent | 33 §33.2 |
| RAPIDS | GPU data-science libraries | Dataframes and analytics | Queried cuDF absent; others not probed | 28 §28.10 |
| NGC | NVIDIA catalog and registry | Find containers, models, resources | PyTorch image tag `26.09-py3` present; catalog has no local version | 30 §30.5 |
| NIM | Packaged model inference services | Operate a selected model API | No image identified; entitlement unverified | 33 §33.8 |
| Docker / Container Toolkit | Container engine / GPU integration | Package an application with GPU access | `29.6.2` / `1.20.1` | 30 §30.4 |
| Nsight Systems | Application timeline profiler | Find launch, transfer, CPU delays | toolkit path reports `2025.3.2.474` | 32 §32.7 |
| Nsight Compute | Kernel profiler | Examine a selected kernel's limits | toolkit path reports `2025.3.1.0` | 32 §32.7 |
| nvidia-smi | Driver status command | Observe GPU name, activity, processes | `595.91.07` | 28 §28.11 |
| DCGM | Data Center GPU Manager | Monitor supported GPU fleets | Not on PATH; installation unverified | 28 §28.10 |
| DGX Station / DGX Cloud | Workstation / managed cloud platforms | Larger hardware or remote infrastructure | Not local; not used | 28 §28.1 |
| Brev | GPU sandbox provisioning service | Rent a remote GPU for later runs | CLI not on PATH; no session | 34 §34.1 |
| AI Enterprise | Supported enterprise software offering | Production lifecycle and support | Local license/entitlement **(unverified)** | 28 §28.10; 33 §33.8 |

Toolkit cuBLAS/cuSPARSE paths were checked, not their versions. Do not substitute wheel versions. Likewise, `nvidia-cutlass-dsl` does not version every CUTLASS artifact.

### How the pieces talk

A common CUDA matmul route is **Python → ATen → cuBLAS/cuBLASLt → kernel → driver → GPU**. **ATen** is PyTorch’s tensor machinery; it dispatches by device, shape, and numerical type. cuBLAS supplies matrix algorithms; **cuBLASLt** provides flexible layouts and algorithm selection. A **kernel** runs on GPU threads. This is a conceptual route, not today’s captured backend trace. Chapter 31 §§31.4, 31.14. [cuBLAS interfaces](https://docs.nvidia.com/cuda/cublas/index.html).

[run on the Spark]

```bash
flock ~/file.transformer/.gpu.lock timeout 300 timeout 120 .venv/bin/python code/day0/nvidia_inventory.py matmul
```

[run on the Spark — real output, 2026-10-06]

```text
matmul device=cuda:0 shape=(2, 2) result=[[3.0, 3.0], [12.0, 12.0]]
```


`shape=(2, 2)` means two rows and columns. `.tolist()` returns Python-readable values after synchronization. This verifies the answer, not speed or a backend trace. Chapter 32 establishes actual dispatch; many other operations use framework kernels.

NCCL provides **collectives**, group communication such as summing gradients. cuSPARSE handles compactly stored mostly-zero matrices. CUTLASS helps build specialized matrix kernels. None requires a new installation today. [from docs: NCCL overview](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html); Chapter 33 §33.10 and Chapter 31 §31.14.

### Which version numbers matter

`nvidia-smi` gives driver CUDA support; `nvcc --version` gives compiler toolkit; `torch.version.cuda` gives the PyTorch build’s CUDA version. Here those are 13.2, 13.0, and 13.0. They need compatibility, not equality. A recent driver can run compatible older-runtime applications; requirements depend on release, hardware, and features. [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/); Chapter 29 §29.2.

A **support matrix** lists tested combinations. The CPU architectures Arm `aarch64` and `x86_64`, and GPU capability 12.1, describe different things. An Arm wheel plus generic Blackwell support does not prove Spark support. Chapter 33 §33.2 checks platforms; today's table records presence.

### What is free and what is licensed

[from docs, checked 2026-10-06] NVIDIA offers development/prototyping downloads, with free Developer Program membership required for selected microservices. AI Enterprise adds production lifecycle and support and offers a production trial. Its bundle mixes open-source and proprietary components; download access does not imply unrestricted production use. [AI Enterprise access and support](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/get-started/).

NIM packages inference containers and APIs, potentially using TensorRT-LLM or vLLM. Check each NIM’s support and terms, plus model licenses. Developer and production licensing routes differ. Your account entitlement is **(unverified)**; today’s local demos need no NIM purchase. [NIM overview](https://developer.nvidia.com/nim), [enterprise terms](https://www.nvidia.com/content/dam/en-zz/Solutions/license-agreements/enterprise-software/product-specific-terms-ai-products-omniverse-16042026.pdf).

### Where to get things and where Spark sits

Get images, models, and resources from [NGC Catalog](https://catalog.ngc.nvidia.com/), developer downloads from [developer.nvidia.com](https://developer.nvidia.com/), and references from [docs.nvidia.com](https://docs.nvidia.com/). Check the release's support matrix and release notes before installation.

DGX Spark is the GB10 desktop system with shared CPU/GPU memory. DGX Station is a larger workstation; DGX Cloud is a cloud offering. Their bandwidth and compute capabilities differ. Model capacity alone does not predict training speed. [from docs: DGX Spark](https://www.nvidia.com/en-us/products/workstations/dgx-spark/), [DGX Station](https://www.nvidia.com/en-us/products/workstations/dgx-station/); go deeper: Chapter 28 §§28.1, 28.7–28.12.

**Brev in three lines:**

- Brev provides GPU sandboxes for remote experiments.
- Your local code still needs recorded dependencies and saved outputs on the remote machine.
- Renting hardware is later work in Chapter 34; this primer does not create an instance or incur a cloud charge.

[from docs: Brev documentation map](https://docs.nvidia.com/brev/llms.txt).

## 3. Do it now: fill a version inventory for your own machine

**Minutes 0–5: connect and name the environment.** On the laptop, **[run here; laptop connection (unverified)]**:

```bash
ssh -o BatchMode=yes learner@192.0.2.11
```

[expected] A Spark shell; skip SSH if already there. **[run on the Spark]**: `cd ~/file.transformer`. Copy the table to `work/day0/p0g/my_versions.md`, add date/hostname/interpreter, and fill it from your commands. Keep unknowns explicit.

**Minutes 5–12: separate driver from compiler.** Read GPU status and load before any computation. The full status output is saved in smi.txt (local/historical artifact omitted); this excerpt retains the driver and GPU identity.

[run on the Spark]

```bash
nvidia-smi
```

[run on the Spark — real output, excerpt, 2026-10-06]

```text
| NVIDIA-SMI 595.91.07              Driver Version: 595.91.07      CUDA Version: 13.2     |
|   0  NVIDIA GB10                    On  |   0000000F:01:00.0 Off |                  N/A |
```


[run on the Spark]

```bash
/usr/local/cuda/bin/nvcc --version
```

[run on the Spark — real output, 2026-10-06]

```text
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Wed_Aug_20_01:57:39_PM_PDT_2025
Cuda compilation tools, release 13.0, V13.0.88
Build cuda_13.0.r13.0/compiler.36424714_0
```


[run on the Spark]

```bash
ls -d /usr/local/cuda*
```

[run on the Spark — real output, 2026-10-06]

```text
/usr/local/cuda
/usr/local/cuda-13
/usr/local/cuda-13.0
```


`ls -d` lists directories, not their contents; paths can alias one installation. `PATH` is the list of directories searched for command names. An explicit compiler path avoids selecting another toolkit.

**Minutes 12–20: inspect the actual Python environment.** Use the interpreter path directly. Setting a small thread limit keeps CPU work modest; the shared lock prevents competing tutorial GPU jobs. The timeout bounds execution after the lock is acquired.

```bash
export OMP_NUM_THREADS=4
```

Run the one-command proof from §1, then inspect the full metadata and NVIDIA package list:

[run on the Spark]

```bash
flock ~/file.transformer/.gpu.lock timeout 300 .venv/bin/python code/day0/nvidia_inventory.py metadata
```

[run on the Spark — real output, 2026-10-06]

```text
torch=2.14.1+cu130 wheel_cuda=13.0 cudnn=92400 nccl=(2, 30, 7)
device=NVIDIA GB10 capability=12.1 SMs=48 warp=32 max_block=1024
```


[run on the Spark]

```bash
.venv/bin/python -m pip list | grep -i nvidia
```

[run on the Spark — real output, 2026-10-06]

```text
nvidia-cublas                13.1.1.3
nvidia-cuda-cupti            13.0.85
nvidia-cuda-nvrtc            13.0.88
nvidia-cuda-runtime          13.0.96
nvidia-cudnn-cu13            9.24.0.43
nvidia-cudnn-frontend        1.30.0
nvidia-cufft                 12.0.0.61
nvidia-cufile                1.15.1.6
nvidia-curand                10.4.0.35
nvidia-cusolver              12.0.4.66
nvidia-cusparse              12.6.3.3
nvidia-cusparselt-cu13       0.8.1
nvidia-cutlass-dsl           4.8.0
nvidia-cutlass-dsl-libs-base 4.8.0
nvidia-cutlass-dsl-libs-core 4.8.0
nvidia-cutlass-dsl-libs-cu12 4.8.0
nvidia-cutlass-dsl-libs-cu13 4.8.0
nvidia-nccl-cu13             2.30.7
nvidia-nvjitlink             13.3.33
nvidia-nvshmem-cu13          3.4.5
nvidia-nvtx                  13.0.85
```


`python -m pip` runs that interpreter's package manager. `|` sends output to the `grep` text filter; `-i` ignores case. Record cuDNN's encoded API integer and NCCL's version tuple literally. Library versions remain separate from CUDA.

**Minutes 20–25: inventory images and optional frameworks.** Read only; do not run or remove the author's images. `docker images` asks the existing container engine for its local image inventory. The displayed size columns describe image storage, not GPU memory.

[run on the Spark]

```bash
docker images
```

[run on the Spark — real output, 2026-10-06]

```text
IMAGE                                                                                      ID             DISK USAGE   CONTENT SIZE   EXTRA
alpine:3                                                                                   294b683cb724       13.6MB         4.28MB        
nvcr.io/nvidia/pytorch:26.09-py3                                                           6e8ccc607fc2       38.5GB         12.3GB        
python:3.12-slim                                                                           05cda9777409        205MB         45.7MB        
transformer-tutorial:ngc                                                                   0554b386215d       38.6GB         12.3GB        
vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967   0a51ea5b4ae2       33.3GB         10.5GB
```


The vLLM image exists although its package is absent from this venv. Run entry 12 to fill optional-framework rows, then entry 19 for tool paths. Unknowns and absences are acceptable. `ncu` is outside PATH but present under the toolkit.

**Minutes 25–30: prove the stack computes.** Run the earlier matmul command. Add its result and command below your table: "This result used interpreter ____, driver ____, and PyTorch build ____." Keep missing optional frameworks absent today. The inventory is the evidence for a question every later measurement depends on: *which* stack produced this number? A result recorded without its driver, toolkit and PyTorch build cannot be reproduced or compared, which is why the 🔬 log entry below asks for all three before any timing.

## 4. Research practice

### 🔬 Do: measure process-cold and warm startup

**Question.** Does one-time startup dominate a tiny first CUDA operation, and is the cold-to-warm gap stable from one fresh process to the next?

**Research move: a replication across fresh processes.** The script measures one cold start and three warm repeats inside a single process. That shows a gap but not whether the cold number itself is stable. Running the script in three separate processes gives three cold measurements, so you can tell a consistent startup cost from one slow launch.

**Hypothesis and prediction (write both in your log before running).** Predict the fresh `import torch` time in seconds and the first CUDA call time, and predict yes/no with a threshold: "in all three processes, the fresh import is at least 100× the slowest warm import, and the first CUDA call is at least 10× the slowest warm CUDA call."

**Design.** Held fixed: interpreter, tensor size (256 elements), host, operation (`torch.ones` on the GPU plus a synchronize). The script times the import in a fresh process, then tensor creation plus synchronization, then three repeated imports and allocations in the same process. **Process-cold** means a fresh Python process, not rebooted hardware or an empty file cache; **warm** means another call in that process. We change no caches or services.

**Metric.** Seconds for the fresh import, the first CUDA call, and each warm import and call.

**Variance source (the error bar).** The range of each measurement across the three processes, and within a process across the three warm repeats.

**Command [run on the Spark]** (about 10 seconds under the lock, almost all of it the three fresh imports):

```bash
mkdir -p work/day0/nvidia
flock ~/file.transformer/.gpu.lock timeout 120 bash -c \
  'for i in 1 2 3; do echo "process=$i"; .venv/bin/python code/day0/nvidia_startup.py; done' \
  | tee work/day0/nvidia/startup_3runs.txt
grep process_cold work/day0/nvidia/startup_3runs.txt
```

| Process | Fresh import s | First CUDA s | Slowest warm import s | Slowest warm CUDA s | Both ratios past threshold? |
|---|---|---|---|---|---|
| 1 | | | | | |
| 2 | | | | | |
| 3 | | | | | |

<details><summary>Author's reference output (open after you have written your prediction and run yours)</summary>

One process on the Spark, 2026-10-06 **[run on the Spark — real output]**:

```text
process_cold import_s=0.535267 first_cuda_s=0.059403
warm_1 import_s=0.000003 cuda_s=0.000066
warm_2 import_s=0.000000 cuda_s=0.000017
warm_3 import_s=0.000000 cuda_s=0.000010
```

In that process the fresh import took about 178,000 times the slowest warm import (0.535267 / 0.000003; the warm imports sit at the printed resolution of a microsecond, so treat that ratio as "more than 100,000"), and the first CUDA call about 900 times the slowest warm call (0.059403 / 0.000066). The new three-process replication is pasted below.

</details>

**Analysis questions.** How much did the fresh import vary across processes, in percent? A **module** is imported Python code; why is the second `import torch` nearly free? The first CUDA call initialises device access and **lazy** state (created when first needed): which of your warm calls still shows some leftover cost?

**What would change your mind.** Fresh and warm durations within a factor of 10 of each other in any process would contradict the "startup dominates" prediction. A fresh import that varies by more than 2× across processes means one cold number is not a property of the machine, and you should report the range.

**What this does not show.** Which library inside the import takes the time (identifying each loaded component requires Chapter 32's profiler), first-use costs of other operations (matmul may add its own), or model throughput. These durations do not attribute time to individual libraries.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.0440 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
day0-nvidia1 (exit 0):
process_cold import_s=0.547397 first_cuda_s=0.063188
warm_1 import_s=0.000003 cuda_s=0.000062
warm_2 import_s=0.000000 cuda_s=0.000015
warm_3 import_s=0.000000 cuda_s=0.000010
day0-nvidia2 (exit 0):
process_cold import_s=0.566541 first_cuda_s=0.064044
warm_1 import_s=0.000003 cuda_s=0.000061
warm_2 import_s=0.000000 cuda_s=0.000015
warm_3 import_s=0.000000 cuda_s=0.000010
day0-nvidia3 (exit 0):
process_cold import_s=0.572663 first_cuda_s=0.065085
warm_1 import_s=0.000003 cuda_s=0.000067
warm_2 import_s=0.000000 cuda_s=0.000015
warm_3 import_s=0.000000 cuda_s=0.000009
```

### 📓 Act: the researcher's log

Append an entry to your one Day 0 log, `work/day0/log.md` on the laptop, in the [research log format](../code/research/research_log_template.md). Bring the Spark files home first: `rsync -ai learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/from-spark/`.

```text
### Day 0: NVIDIA, cold and warm startup
Date (with timezone), host, driver / toolkit / torch CUDA versions:
Question: does one-time startup dominate a tiny first CUDA call, consistently across fresh processes?
Prediction (written before running): fresh import ____ s; first CUDA ____ s; both ratios past threshold in 3/3 processes: yes / no
Result: fresh imports ____ s; first CUDA ____ s; slowest warm import ____ s; slowest warm CUDA ____ s; raw: work/day0/from-spark/nvidia/startup_3runs.txt
Surprise:
Prediction score (hit = both numbers within a factor of 2 and yes/no right; near = yes/no right only; miss = yes/no wrong): ____
Next (one test or unresolved question, e.g. time the first matmul as well as the first allocation):
Critique and my response:
```

**Score the prediction** against what you wrote before running.

**Open questions** (one line each):

1. Which part of the fresh import is CUDA library loading and which is Python? [Chapter 32](32_profiling_and_optimization.md)'s profiler separates them.
2. What does the first CUDA call initialise (context, memory pool, kernels)? [Chapter 31 §31.1–31.2](31_cuda_for_pytorch_users.md).
3. For a serving process that starts once and answers many requests, does startup matter at all? Chapter 33 §33.3 serves a model and measures it.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5; ask it to check your startup claim against its environment scope:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: NVIDIA/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/from-spark/nvidia/startup_3runs.txt > work/day0/nvidia_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry. Follow [MENTOR.md](../MENTOR.md)'s prediction/evidence habit.

**Done when** this prints `ok` on the laptop (it fails on a fresh clone):

```bash
test "$(grep -sc process_cold work/day0/from-spark/nvidia/startup_3runs.txt)" -ge 3 2>/dev/null \
  && test -s work/day0/nvidia_critique_prompt.txt \
  && sed -n '/^### Day 0: NVIDIA/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | Likely explanation | First useful action |
|---|---|---|
| `nvidia-smi` cannot reach driver | Wrong execution surface or host driver problem. | Confirm hostname and host terminal; retain the error before following Chapter 29 §29.9. |
| `nvcc` not found | Toolkit binary is outside PATH. | Use `/usr/local/cuda/bin/nvcc --version`; Chapter 29 §29.2. |
| `import torch` fails | Different interpreter or missing package. | Use `.venv/bin/python` explicitly; Chapter 29 §29.4. |
| Import works, CUDA call fails | Driver/runtime/hardware access differs from import success. | Capture the first CUDA error and all three version scopes; Chapter 29 §29.9. |
| CUDA version numbers differ | You compared driver support, toolkit, and wheel labels. | Apply the compatibility rules in Chapter 29 §29.2, rather than reinstalling by string equality. |
| Spark memory usage says `Not Supported` | Integrated GPU has no separate framebuffer counter. | Read system memory and framework allocations; Chapter 28 §28.5. |
| Image exists, package import fails | Container packages are separate from the venv. | Record both environments; Chapter 30 §§30.2, 30.7. |
| Profiler cannot access counters | Hardware-counter permission is restricted. | Save the error and use Chapter 32 §32.7; do not change host permissions here. |

## 6. Go deeper

| Need | Course destination |
|---|---|
| Understand the machine and family | [Chapter 28 §§28.1–28.12](28_dgx_spark_and_nvidia_platform.md) |
| Understand versions and the venv | [Chapter 29 §§29.2–29.4](29_nvidia_dev_environment.md) |
| Inspect images, NGC, and GPU containers | [Chapter 30 §§30.2–30.7](30_containers_and_ngc.md) |
| Understand library dispatch | [Chapter 31 §§31.4, 31.14](31_cuda_for_pytorch_users.md) |
| Inspect timelines and kernel counters | [Chapter 32 §32.7](32_profiling_and_optimization.md) |
| Choose a training or inference framework | [Chapter 33 §§33.2, 33.5–33.10](33_nvidia_ai_frameworks.md) |
| Rent and manage a remote GPU later | [Chapter 34 §§34.1–34.6](34_brev_cloud_gpus.md) |

### The NVIDIA documentation map: ten links you will actually use

1. [DGX Spark user guide](https://docs.nvidia.com/dgx/dgx-spark/) — hardware, software, and known limitations; Chapter 28.
2. [CUDA 13.0 programming guide](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) — the installed toolkit's programming rules; Chapter 31.
3. [CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/) — driver/runtime requirements; Chapter 29 §29.2.
4. [cuBLAS reference](https://docs.nvidia.com/cuda/cublas/index.html) — matrix APIs and numerical types; Chapter 31 §31.14.
5. [cuDNN documentation](https://docs.nvidia.com/deeplearning/cudnn/) — deep-learning operations and support matrices; Chapter 31 §31.14.
6. [NCCL user guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) — collectives and communication diagnostics; Chapter 33 §33.10.
7. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/) — container GPU integration; Chapter 30 §30.4.
8. [NGC Catalog](https://catalog.ngc.nvidia.com/) — release-specific image and model cards; Chapter 30 §30.5.
9. [Nsight Systems](https://docs.nvidia.com/nsight-systems/) — application timeline capture and reading; Chapter 32 §32.7.
10. [TensorRT-LLM documentation](https://nvidia.github.io/TensorRT-LLM/) — model serving, releases, and supported hardware; Chapter 33 §33.6.

Select the release matching your installed component: `latest` can change. Chapters supply worked examples; docs supply interface contracts.

### Thirty NVIDIA acronyms, names, and architecture tokens

Some entries are names, not abbreviations; details can wait.

| Token | Plain meaning | Chapter |
|---|---|---|
| GPU | Graphics processing unit, used here for parallel computation. | 28 §28.3 |
| CPU | Central processing unit, runs the host program. | 28 §28.2 |
| CUDA | NVIDIA's parallel programming platform and APIs. | 31 §31.1 |
| NVCC | CUDA compiler driver; compiles host/device source. | 29 §29.2 |
| SM | Streaming multiprocessor, a GPU execution unit. | 31 §31.1 |
| SIMT | Single instruction, multiple threads, CUDA's execution model. | 31 §31.1 |
| NVLink | NVIDIA interconnect for supported chip/GPU communication. | 28 §28.1 |
| NVSwitch | Switch technology connecting supported NVLink devices. | 28 §28.1 |
| CDI | Container Device Interface, describes devices for container runtimes. | 30 §30.4 |
| MIG | Multi-Instance GPU, partitioning on supported hardware, not assumed on GB10. | 28 §28.12 |
| GB10 | Grace Blackwell chip used in this Spark. | 28 §28.1 |
| SBSA | Server Base System Architecture, an Arm platform specification. | 29 §29.1 |
| CC 12.1 | Compute capability 12.1, this GPU's feature/architecture identifier. | 28 §28.3 |
| sm_121 | Compiler code target for capability 12.1. | 31 §31.13 |
| PTX | Parallel Thread Execution, CUDA's virtual instruction representation. | 31 §31.13 |
| cubin | CUDA binary containing compiled device code. | 31 §31.13 |
| NVFP4 | NVIDIA low-precision four-bit floating-point format with scaling. | 28 §28.9 |
| TF32 | TensorFloat-32, a tensor-core arithmetic format. | 31 §31.8 |
| TE | Transformer Engine, precision-aware Transformer layers. | 33 §33.2 |
| DCGM | Data Center GPU Manager, fleet monitoring tooling. | 28 §28.10 |
| NGC | NVIDIA's catalog and registry for containers, models, and resources. | 30 §30.5 |
| NIM | NVIDIA Inference Microservices, packaged model-serving services. | 33 §33.8 |
| NCCL | NVIDIA Collective Communication Library, GPU group communication. | 33 §33.10 |
| cuBLAS | CUDA implementation of Basic Linear Algebra Subprograms. | 31 §31.14 |
| cuDNN | CUDA Deep Neural Network library. | 31 §31.14 |
| CUTLASS | CUDA Templates for Linear Algebra Subroutines and related tooling. | 31 §31.14 |
| TensorRT | NVIDIA runtime and optimization toolkit for inference. | 33 §33.6 |
| DALI | Data Loading Library, accelerated input processing. | 33 §33.2 |
| RAPIDS | GPU data-science library ecosystem, not a single package. | 28 §28.10 |
| DGX | NVIDIA AI system/platform family, not one GPU model. | 28 §28.1 |

## 7. ✅ Check yourself

1. **What three CUDA-related versions should you distinguish?** *Driver CUDA support from nvidia-smi, compiler toolkit from nvcc, and the PyTorch build's CUDA version. Compatibility matters, not equal strings.*
2. **Does a vLLM image make `import vllm` work in the venv?** *No. The container image and the selected Python environment contain separate packages.*
3. **What does a completed small PyTorch matmul establish?** *That this selected environment can calculate this result on CUDA. It does not prove a particular library path or large-model performance.*
4. **Why is the first GPU call slower here?** *It includes initialization and other first-use work. The experiment measures their combined duration; it does not isolate every loaded library or use a machine-cold cache.*
5. **Must you learn or install every framework before Chapter 0?** *No. Record what your current path uses, keep unknowns honest, and follow the deep chapter when a specific task needs another component.*

## Sources

Every link below was checked to load on 2026-12-08. A quoted phrase means the page was read that day and the phrase is on it; an entry without a quoted phrase was checked to load but not re-read line by line. Version strings in this primer are the author's Spark captures from 2026-10-06; the sources below support the statements about what each component is and how versions relate.

**Primary sources**

1. NVIDIA, [CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/). Minor-version compatibility "allows applications built within the same major CUDA release family to run on a sufficiently new driver"; forward-compatibility packages (§2 "Which version numbers matter").
2. NVIDIA, [CUDA C++ Programming Guide 13.0](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html) and the [CUDA documentation index](https://docs.nvidia.com/cuda/llms.txt) (§1; acronym table).
3. NVIDIA, [cuBLAS](https://docs.nvidia.com/cuda/cublas/index.html), [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/) and [NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/index.html) documentation (§2 version table; "How the pieces talk").
4. NVIDIA, [Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/) documentation, including CDI support (§2 entry 16; acronym table).
5. NVIDIA, [DGX Spark user guide](https://docs.nvidia.com/dgx/dgx-spark/) and [known issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html). `Memory-Usage: Not Supported` on integrated GPUs (§5).
6. NVIDIA, [NIM](https://developer.nvidia.com/nim), [AI Enterprise: get started](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/get-started/), [NGC Catalog](https://catalog.ngc.nvidia.com/), [Brev documentation](https://docs.nvidia.com/brev/llms.txt) (§2 licensing, where to get things, Brev).
7. NVIDIA, [Nsight Systems](https://docs.nvidia.com/nsight-systems/) documentation; [TensorRT-LLM documentation](https://nvidia.github.io/TensorRT-LLM/) (§2; documentation map).

**Secondary sources to expand with**

- PyTorch, "Get started" install matrix (pytorch.org/get-started/locally): which CUDA runtime each wheel bundles.
- NVIDIA, CUDA Toolkit release notes: the component versions inside each toolkit release.
- Chapters 28, 29, 30 and 33 of this program.

**Unverified claims**

- Licensing statements in "What is free and what is licensed" were checked by the author on 2026-10-06. On 2026-12-08 the linked pages still load, but their terms were not re-read line by line; check the current terms before relying on them.
- Your own account's NIM and AI Enterprise entitlement is labelled (unverified) in place.
- No Spark output was re-run on 2026-12-08. The arithmetic in §4 (178,000× and 900×) and the done-when check were recomputed on the laptop.
