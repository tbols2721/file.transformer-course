# Chapter 30: Containers: Docker, the NVIDIA Container Toolkit, and the NGC catalog

> **Level:** 201. Assumes Chapters 4 (terminal, venv, pip), 27 (SSH, tunnels, tmux), 28 (the Spark's hardware and driver), 29 (the venv on the Spark).
> **Goal:** Understand why DGX systems are container-first; run NVIDIA's NGC PyTorch container on the Spark with GPU access, your code and data mounted, Jupyter and the test suite inside; build your own image on top of it; and know how the NGC catalog, its CLI and API key fit together with the container runtime.
> **Code:** `code/nvidia/Dockerfile` (NGC image + the tutorial's extras), `code/nvidia/Dockerfile.cpu` (small CPU image, built and tested for real), `code/nvidia/run_container.sh` (the annotated `docker run`), `code/nvidia/docker-compose.yml`, `code/nvidia/devcontainer.json`, `code/nvidia/.dockerignore`, `code/nvidia/ch30_spark_runs.sh` (every in-container command of §30.7 and §30.10, as run on the Spark), `code/nvidia/test_containers.py`, `code/nvidia/make_ch30_figure.py`. · notebook: [notebooks/nb30_containers_and_ngc.ipynb](../notebooks/nb30_containers_and_ngc.ipynb)

---

Chapter 29 gave you a working virtual environment on the Spark: one `python` with a CUDA build of PyTorch. That is enough for this tutorial. This chapter is about the *other* way NVIDIA expects you to run software on a DGX machine, which is also the way almost every paper's "reproduce our results" instructions, every NVIDIA framework, and every GPU cluster work: inside a **container**.

A note on what was and was not run. Everything marked **[run on the Spark]** was executed on your Spark on 2026-10-06 and the output is pasted verbatim; that includes pulling the 11.4 GiB NGC PyTorch image (you approved exactly one tag, §30.5) and every command inside it. Everything marked **[run here]** was executed on the x86 authoring machine, which has Docker but no GPU. The few things marked **[expected]** or **[from docs]** were not run, for the reason given each time, and carry the documentation they come from.

### 🧠 Think: the question behind this chapter

Our question as experiment owners: which execution conditions does a container launcher actually request? A tempting prior treats “same image” as “same run.” Researchers sharing a [Transformer reproduction](../paper/explainers/attention_is_all_you_need_1706.03762.md) also need the runtime arguments governing devices, shared memory, identity and environment. This is our reproducibility audit, not a container claim from the paper. It leads to a measurable systems question: the NGC container brings its own CUDA user space (a newer CUDA than the venv's) on top of the same host driver and GPU, so does running inside it change the throughput you measure? Chapter 29's smoke test gives you the venv's number; this chapter's 🔬 Do block measures both, alternately, under the same lock.

Prediction: ____ (write it in your log before continuing): (a) container ÷ venv smoke-test throughput (bf16 2048³) = ___; (b) will the container's fp32-versus-CPU check pass, as it did in the venv (yes/no)?

## 30.1 Why DGX systems are container-first

**Simple version.** A *container* is a process (or a few) started from an *image*: a frozen snapshot of a whole Linux user space, meaning a root filesystem with its own `/usr/lib`, its own Python, its own `pip` packages, down to the C library. The process sees that filesystem instead of yours, and the kernel keeps it in its own *namespaces* (its own view of the process table, network, mount points) and *cgroups* (resource accounting). The one thing a container does **not** bring is a kernel: it runs on the host's kernel, and therefore on the host's GPU driver, which is a kernel module.

Why this matters for GPU work is reproducibility of a very specific kind. A PyTorch GPU build depends on an exact CUDA toolkit, an exact cuDNN, an exact NCCL, an exact cuBLAS, compiled for specific GPU architectures. NVIDIA tests one combination of all of these per month and publishes it as one image. If a result was obtained in `pytorch:26.09-py3`, anyone with that image reproduces the entire user space to the byte, on any Linux machine whose driver is new enough (§30.2). A `pip install` on a different day resolves to different wheels.

Three facts set the tone for the DGX line:

1. The NGC catalog page for PyTorch says the prerequisites are "Docker Engine, NVIDIA GPU Drivers, NVIDIA Container Toolkit" and, notably, "It is not necessary to install the NVIDIA CUDA Toolkit" ([catalog page](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)). The CUDA toolkit lives in the image.
2. The DGX Spark documentation states: "The NVIDIA Container Toolkit is preinstalled and configured on DGX Spark systems. This includes: NVIDIA Container Runtime, Docker integration, GPU device access configuration, CUDA library management" ([NVIDIA Container Runtime for Docker](https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html)). We confirm this in §30.4.
3. The NGC catalog labels the PyTorch repository "DGX Spark Supported" (the `ngc` CLI output in §30.5 shows it).

**What an NGC container adds over `pip install torch`.** The 26.09 release notes list what is inside beyond PyTorch itself: CUDA 13.4.1, TensorRT 11.3, Torch-TensorRT 2.14, NVIDIA DALI 2.3.0 (a GPU data-loading library), JupyterLab 4.6.3, Transformer Engine 2.19 (FP8/MXFP8 Transformer layers), cuBLASMp 0.10.0, TensorRT Model Optimizer 0.46, nvImageCodec 0.9.0, MAGMA 2.6.1; the "Key Features" for 26.09 include "FlashAttention 4 beta (4.0.0b24) integration alongside FlashAttention 2" and "Initial support for NVIDIA Rubin GPU architecture" ([PyTorch Release 26.09](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/rel-26-08.html); note the page is titled "PyTorch Release 26.09" although its URL ends in `rel-26-08`; the [index](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/index.html) links it that way). The PyTorch inside is not a release wheel but a nightly commit (`2.14.0a0+b2c75dd`, from the image's own metadata below) built by NVIDIA with its optimizations. The pip wheel you installed in Chapter 29 (`torch 2.14.1+cu130`) has CUDA 13.0 libraries bundled and none of the rest.

![Host/container layer split on the Spark](figures/30_container_layers.png)

For the no-aarch64-wheel fallback that motivates an NGC container, see Chapter 29.4.

## 30.2 The one rule: driver outside, CUDA inside

The figure's dashed line is the whole compatibility story. The kernel-mode driver (`nvidia.ko`, version 595.91.07 on your Spark, Chapter 28) and the user-mode driver library `libcuda.so` that matches it stay on the host. The CUDA *toolkit* (`libcudart`, `cublas`, `cudnn`, `nvcc`) is in the container. The NVIDIA Container Toolkit's job (§30.4) is to inject the host's `libcuda.so` and `/dev/nvidia*` device nodes into the container at start time, so the container's CUDA 13.4 runtime talks to the host's 13.2 driver.

When is that allowed? NVIDIA's CUDA Compatibility guide defines **minor version compatibility**: "applications built within the same major CUDA release family" run "on a sufficiently new driver, with some feature limitations" ([CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/)). The table on the [minor-version page](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) gives the thresholds:

| Applications built with | need a Linux driver |
|---|---|
| CUDA 13.x | ≥ 580 |
| CUDA 12.x | ≥ 525 (and < 580 for full support) |
| CUDA 11.x | ≥ 450 |

The page's own example is the one we need: "upgrading to CUDA 13.4 is now possible on older drivers from within the same major release family such as 580.65.06 that was released with CUDA 13.0". Two limitations are stated: "Applications that compile device code to PTX will not work on older drivers" (PTX is GPU assembly that the driver compiles just in time, Chapter 31), and an application that calls an API added after the driver was released fails with `cudaErrorCallRequiresNewerDriver`.

**Worked example (our numbers).** From the 26.09 image metadata (§30.3): `CUDA_VERSION=13.4.1.012` and `CUDA_DRIVER_VERSION=615.71.09`, i.e. the image was built against driver 615. Your Spark has driver 595.91.07. The rule asks: same major (13 = 13)? Yes. Driver ≥ 580? $595.91 \ge 580$, yes. So the container may run. The release notes themselves only say "Release 26.09 is based on CUDA 13.4.1. For comprehensive and up-to-date driver compatibility information, please refer to the NVIDIA CUDA Compatibility Guide"; the framework [support matrix](https://docs.nvidia.com/deeplearning/frameworks/support-matrix/index.html) for 26.09 lists "Ubuntu 24.04", CUDA 13.4.1, cuDNN 9.26.0, NCCL 2.31 and "Multi arch support: x86 & ARM SBSA".

**What actually happened [run on the Spark].** The first thing the container printed, before any command of ours, was this note from its entrypoint:

```
NOTE: CUDA Forward Compatibility mode ENABLED.
  Using CUDA 13.4 driver version 615.71.09 with kernel driver version 595.91.07.
  See https://docs.nvidia.com/deploy/cuda-compatibility/ for details.
```

So the picture is one notch more subtle than "driver outside, CUDA inside". The *kernel-mode* driver (595) is outside and cannot be replaced. The *user-mode* driver library, `libcuda.so`, exists in two copies: the host's 595 one, which the toolkit injects, and a 615 one that NVIDIA ships inside the image under `/usr/local/cuda/compat/` (the "forward-compatibility package"; the page's table pairs CUDA 13.4 with driver branch "615+", and its current worked example reads "the `cuda-compat-13-5` package is built using the NVIDIA driver libraries version 620", [forward compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html), accessed 2026-12-08). The entrypoint script `/opt/nvidia/entrypoint.d/52-gpu-driver-version-check.sh` compares the two numbers and, because 615 > 595, prepends `/usr/local/cuda/compat/lib.real` to `LD_LIBRARY_PATH` (we printed it inside: the image config's `LD_LIBRARY_PATH` lacks that entry; the running shell's starts with it). Inside the container, `nvidia-smi` then reports driver `595.91.07` next to `CUDA Version: 13.4`, and `torch.version.cuda` is `13.4`; outside, Chapter 28's `nvidia-smi` shows 13.2 for the same driver. Both are true at once. The forward-compatibility page lists the products the package supports ("NVIDIA Data Center GPUs", "Select NGC Server Ready SKUs of RTX cards", "Jetson boards"); the GB10 is not named, so we state only what we measured: every command in this chapter (the test suite, a Chapter 9 training run, 2048³ matmuls at 89 TFLOPS in Chapter 29's smoke test) ran in this mode; the smoke test's fp32-versus-CPU check failed, for a TF32 reason unrelated to this mode (§30.7). We did not test every CUDA 13.4 feature, and the toolkit's own config has a knob for this path (`cuda-compat-mode = "ldconfig"` under `[nvidia-container-runtime.modes.legacy]` in `/etc/nvidia-container-runtime/config.toml`).

**The arm64 question.** The Spark is aarch64 (Chapter 28), so the image you pull must be built for `linux/arm64`. The image config we fetched lists `TORCH_CUDA_ARCH_LIST=8.0 8.6 9.0 10.0 11.0 12.0+PTX` for arm64 (`7.5 8.0 8.6 9.0 10.0 12.0+PTX` for amd64). The GB10 is compute capability 12.1; sm_120 binaries run on it: later devices with the same major compute capability keep the earlier baseline features, and the guide's family table lists the `compute_120f` target as compatible with capabilities 12.0 and 12.1 ([CUDA Programming Guide, "Compute Capabilities"](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html), accessed 2026-12-08; the older "CUDA C++ Programming Guide" link now redirects to this guide, and its "Binary Compatibility" section with the minor-revision rule was not found there, so that rule's wording is (unverified)), and the `+PTX` suffix means the image also carries PTX that the driver can compile for 12.1. Chapter 31 returns to this.

## 30.3 Images, tags, digests, manifests: reading what you are about to download

Vocabulary, once. A **registry** is a server that stores images (`nvcr.io` is NVIDIA's; `docker.io` is Docker Hub). A **repository** is a name inside it (`nvidia/pytorch`, `library/python`). A **tag** is a mutable label on a repository (`26.09-py3`, `3.12-slim`). A **digest** is the SHA-256 of an image's manifest, immutable: `nvidia/pytorch@sha256:…` always means the same bytes. A **manifest** is the JSON list of an image's layers (compressed tar files stacked to form the root filesystem) plus a pointer to its **config** (environment variables, entrypoint, labels). For multi-platform images the tag points at an **index** (also called a manifest list) that names one manifest per platform; Docker's documentation: "Multi-platform images contain a manifest list, pointing to multiple manifests, each of which points to a different configuration and set of layers" ([multi-platform builds](https://docs.docker.com/build/building/multi-platform/)). The client picks the manifest matching its CPU architecture, so the same `docker pull` command fetches arm64 layers on the Spark and amd64 layers on a PC.

None of this requires downloading layers. `docker manifest inspect` fetches only the index. **[run on the Spark]**:

```bash
docker manifest inspect nvcr.io/nvidia/pytorch:26.09-py3 | grep -E '"architecture"|"os"'
```
```
            "architecture": "amd64",
            "os": "linux"
            "architecture": "arm64",
            "os": "linux"
```

`docker buildx imagetools inspect` prints the same thing with the digests:

```bash
docker buildx imagetools inspect nvcr.io/nvidia/pytorch:26.09-py3
```
```
Name:      nvcr.io/nvidia/pytorch:26.09-py3
MediaType: application/vnd.oci.image.index.v1+json
Digest:    sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6

Manifests:
  Name:      nvcr.io/nvidia/pytorch:26.09-py3@sha256:f71fd67f6d71f685e0bd08ce6c8df48807624cc5d48886370d3471bc4f89d81d
  MediaType: application/vnd.oci.image.manifest.v1+json
  Platform:  linux/amd64

  Name:      nvcr.io/nvidia/pytorch:26.09-py3@sha256:307c449df7dabed6b36e017a2b2f2e45bdec9dc203b81507111315f1e971de6e
  MediaType: application/vnd.oci.image.manifest.v1+json
  Platform:  linux/arm64
```

So the tag is an OCI index with exactly two platforms, and the Spark takes the `arm64` one (confirmed in §30.7). The index digest `sha256:6e8c…` is what you write after `@` to pin an image harder than a tag (tags can be re-pushed; digests cannot). The small base image we use for the CPU practice image in §30.11 is also multi-platform, with more entries:

```bash
docker manifest inspect python:3.12-slim | grep '"architecture"' | sort | uniq -c
```
```
      1             "architecture": "386",
      1             "architecture": "amd64",
      2             "architecture": "arm",
      1             "architecture": "arm64",
      1             "architecture": "ppc64le",
      1             "architecture": "riscv64",
      1             "architecture": "s390x",
      8             "architecture": "unknown",
```

(The eight `unknown/unknown` entries are attestation records that Docker Hub attaches to each platform, not runnable images.)

**How big is it, really?** **[run here]** From the authoring machine we fetched the two per-platform manifests and configs with plain HTTPS against the registry API (`https://nvcr.io/v2/nvidia/pytorch/manifests/<digest>`, metadata only, no layers) and summed the layer sizes:

```
== arm64: 68 layers, compressed total 12.27 GB (12273449215 bytes)
arch: arm64 os: linux created: 2026-09-16T19:46:16.737015305Z
== amd64: 68 layers, compressed total 11.67 GB (11674893482 bytes)
arch: amd64 os: linux created: 2026-09-23T18:51:26.343957824Z
```

Check by hand: $12{,}273{,}449{,}215 / 2^{30} = 11.43$, and the NGC CLI in §30.5 reports "Image Size: 11.43 GB" for arm64 and "10.87 GB" for amd64 ($11{,}674{,}893{,}482/2^{30} = 10.87$). NGC's "GB" are GiB. That is the *download*; on disk the layers are unpacked. After the pull (§30.5) `docker images` on the Spark shows the arm64 image at "CONTENT SIZE 12.3GB, DISK USAGE 38.5GB", a $3.1\times$ unpacking ratio (the author's `vllm/vllm-openai` image sits at $3.2\times$, the CPU image of §30.11 at $4.6\times$). 38.5 GB of the NVMe's 3.2 TB (Chapter 28).

The same metadata fetch returned the image **config**, where NVIDIA records every version as an environment variable. The lines that matter (arm64):

```
CUDA_VERSION=13.4.1.012          CUDA_DRIVER_VERSION=615.71.09
CUDNN_VERSION=9.26.0.51          NCCL_VERSION=2.31.2
CUBLAS_VERSION=13.8.0.4          TRT_VERSION=11.3.0.99
PYTORCH_VERSION=2.14.0a0+b2c75dd NVIDIA_PYTORCH_VERSION=26.09
TRANSFORMER_ENGINE_VERSION=2.19  DALI_VERSION=2.3.0
NSIGHT_SYSTEMS_VERSION=2026.5.1.161   NSIGHT_COMPUTE_VERSION=2026.3.0.13
NVIDIA_VISIBLE_DEVICES=all       NVIDIA_DRIVER_CAPABILITIES=compute,utility,video
JUPYTER_PORT=8888                TORCH_CUDA_ARCH_LIST=8.0 8.6 9.0 10.0 11.0 12.0+PTX
workdir: /workspace   entrypoint: ['/opt/nvidia/nvidia_entrypoint.sh']   exposed ports: 6006/tcp, 8888/tcp
label org.opencontainers.image.version: 24.04
```

Once the image is on your machine, `docker inspect nvcr.io/nvidia/pytorch:26.09-py3` prints the same config, and inside the container `env | grep VERSION` does too. We will use `NVIDIA_VISIBLE_DEVICES` and `NVIDIA_DRIVER_CAPABILITIES` in §30.4 and `JUPYTER_PORT` in §30.7.

## 30.4 What is on your Spark: Docker 29, the toolkit, and CDI

Everything in this section is **[run on the Spark]** (2026-10-06, as user `learner`).

```bash
docker version
```
```
Client: Docker Engine - Community
 Version:           29.6.2
 API version:       1.55
 OS/Arch:           linux/arm64
Server: Docker Engine - Community
 Engine:
  Version:          29.6.2
 containerd:
  Version:          v2.2.5
 runc:
  Version:          1.3.6
```

(trimmed; the full output also lists Go versions and git commits). Three programs, three jobs: the `docker` CLI talks to the **daemon** `dockerd`; `dockerd` delegates image storage and container lifecycle to **containerd**; containerd starts each container with **runc**, the reference implementation of the OCI runtime spec, which creates the namespaces and cgroups and `exec`s your process. You never call runc; you should know it exists because the NVIDIA hook plugs in next to it.

```bash
docker info
```
```
Client:
 Plugins:
  buildx: Docker Buildx (Docker Inc.)   Version: v0.35.0
  compose: Docker Compose (Docker Inc.) Version: v5.2.0
Server:
 Containers: 0
 Images: 1
 Server Version: 29.6.2
 Storage Driver: overlayfs
  driver-type: io.containerd.snapshotter.v1
 Cgroup Driver: systemd
 Cgroup Version: 2
 CDI spec directories:
  /etc/cdi
  /run/cdi
 Discovered Devices:
  cdi: nvidia.com/gpu=0
  cdi: nvidia.com/gpu=GPU-00000000-0000-0000-0000-000000000000
  cdi: nvidia.com/gpu=all
 Runtimes: io.containerd.runc.v2 runc
 Default Runtime: runc
 Kernel Version: 7.0.0-1019-nvidia
 Operating System: Ubuntu 24.04.5 LTS
 Architecture: aarch64
 CPUs: 20
 Total Memory: 121.7GiB
 Name: example-gpu-host
 Docker Root Dir: /var/lib/docker
```

Read the two lines that decide how the GPU gets into a container. **`Runtimes: io.containerd.runc.v2 runc` / `Default Runtime: runc`**: there is *no* `nvidia` runtime registered. The toolkit's install guide ends with `sudo nvidia-ctk runtime configure --runtime=docker` followed by `sudo systemctl restart docker` ([install guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)), which would write `/etc/docker/daemon.json` and add a runtime named `nvidia`; on your Spark `/etc/docker/daemon.json` does not exist (`cat` says "No such file or directory"). That is fine, because of the other line. **`Discovered Devices: cdi: nvidia.com/gpu=all`**: Docker found a **CDI** specification.

CDI, the Container Device Interface, is defined by the toolkit docs as "an open specification for container runtimes that abstracts what *access* to a device, such as an NVIDIA GPU, means, and standardizes access across container runtimes" ([CDI support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)). Instead of a hook that runs arbitrary code at container start, the toolkit writes a YAML file saying, for each device name, exactly which device nodes, library files and symlinks must appear in the container. Docker then does the injection itself. Docker's daemon reference says "CDI is currently only supported for Linux containers and is enabled by default since Docker Engine 28.3.0" with spec directories `/etc/cdi/` (static) and `/var/run/cdi` (generated) ([dockerd reference](https://docs.docker.com/reference/cli/dockerd/)); the 28.2.0 release notes already say "CDI is now enabled by default" and "Show discovered CDI devices in `docker info`" ([Engine 28 release notes](https://docs.docker.com/engine/release-notes/28/)), and the 29.2.0 notes add "Handle `--gpus` requests for NVIDIA devices using CDI if possible" ([Engine 29 release notes](https://docs.docker.com/engine/release-notes/29/)). Your 29.6.2 is past all three.

The spec file and the tool that writes it:

```bash
nvidia-ctk --version
nvidia-ctk cdi list
ls -la /var/run/cdi; head -8 /var/run/cdi/nvidia.yaml
```
```
NVIDIA Container Toolkit CLI version 1.20.1
commit: dffc40b4f820ce5c512633bac9e0418d0e05a2ee
INFO[0000] Found 3 CDI devices
nvidia.com/gpu=0
nvidia.com/gpu=GPU-00000000-0000-0000-0000-000000000000
nvidia.com/gpu=all
-rw-r--r-- 1 root root 24972 Oct  6 08:16 nvidia.yaml
---
cdiVersion: 0.7.0
kind: nvidia.com/gpu
devices:
    - name: "0"
      containerEdits:
        deviceNodes:
            - path: /dev/nvidia0
```

The file is 25 KB and names 56 host paths to mount (`grep -c hostPath` gave 56): `libcuda.so`, `libnvidia-ml.so`, the `nvidia-smi` binary, `/dev/nvidia0`, `/dev/nvidiactl`, `/dev/nvidia-uvm`, and the DRM nodes. It is regenerated by a systemd unit, `nvidia-cdi-refresh.service` (`ExecStart=/usr/bin/nvidia-ctk cdi generate`, output `/var/run/cdi/nvidia.yaml`), triggered by `nvidia-cdi-refresh.path`, which `systemctl list-units` shows `active waiting` with the description "Trigger CDI refresh on NVIDIA driver or toolkit install / upgrade events". The docs: the service regenerates the spec when "The NVIDIA Container Toolkit is installed or upgraded" or "The NVIDIA GPU drivers are installed or upgraded", which "ensures that the CDI specifications are up to date for the current driver and device configuration" ([CDI support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)). The practical consequence: after a driver update, if `--gpus` stops working, `nvidia-ctk cdi list` is the first thing to check (§30.13).

**The older path, for completeness.** Before CDI, Docker's `--gpus` flag worked by adding the toolkit's `nvidia-container-runtime-hook` as an OCI *prestart hook*: "runC invokes this script after a container is created but before it starts, and gives it access to the `config.json`"; the hook calls `nvidia-container-cli` from `libnvidia-container`, which "automatically configure[s] GNU/Linux containers that use NVIDIA GPUs" by mounting the driver files in ([architecture overview](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/arch-overview.html)). Both binaries are installed on your Spark (`/usr/bin/nvidia-container-runtime-hook`, `/usr/bin/nvidia-container-cli`, from packages `nvidia-container-toolkit 1.20.1-1` and `libnvidia-container1 1.20.1-1`), and the runtime config `/etc/nvidia-container-runtime/config.toml` has `mode = "auto"` with the CDI mode's `spec-dirs = ["/etc/cdi", "/var/run/cdi"]`. Which path Docker 29.6.2 took for `--gpus all` on this box is visible in §30.7: the container's root process had supplementary groups `44` and `993`, which are the `additionalGids` the CDI spec attaches to its devices (the file lists `additionalGids:` with `44` and `993` for the DRM nodes, past the eight lines shown above), so the injection went through CDI, as the 29.2.0 release note ("if possible") predicts. Either way the command you type is the same.

DGX OS adds two small packages: `nv-docker-options` installs a drop-in `docker.service.d/docker-override.conf` that only orders Docker after `nvidia-gpu-reset.target`, and `nv-docker-gpus` ("Configure NVIDIA Docker to only use Compute GPUs") is `inactive dead` on a one-GPU machine.

**Running `docker` without `sudo`.** `id` shows you in group `988(docker)`, and `getent group docker` gives `docker:x:988:learner`, so the socket `/var/run/docker.sock` is yours to use. That is what the DGX Spark page sets up with `sudo usermod -aG docker $USER` then `newgrp docker`, and it calls the step optional ([NVIDIA Container Runtime for Docker](https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html)). Know the cost: Docker's own documentation warns "The `docker` group grants root-level privileges to the user" ([post-install](https://docs.docker.com/engine/install/linux-postinstall/)), because anyone who can start a container with `-v /:/host` can read and write any file on the machine. Chapter 27's rules about SSH keys apply doubly to this account.

**Images already present.** Do not touch the first one; it is your pre-existing image from before this tutorial:

```bash
docker images
```
```
IMAGE                                                                                      ID             DISK USAGE   CONTENT SIZE   EXTRA
vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967   0a51ea5b4ae2       33.3GB         10.5GB
```

Docker 29 lists it by digest and shows both the compressed "content" size and the unpacked disk usage, which is where the $3.2\times$ ratio of §30.3 comes from. (`Storage Driver: overlayfs` with `driver-type: io.containerd.snapshotter.v1` is the containerd image store, "the default for fresh installs" since 29.0.0 per the release notes; the `docker images` columns are the new format it brings.)

## 30.5 The NGC catalog: containers, models, resources, Helm charts, and the CLI

**What NGC is.** NVIDIA GPU Cloud is a catalog at `catalog.ngc.nvidia.com` plus a registry at `nvcr.io`. The catalog user guide lists what it holds: **containers** ("Deep learning frameworks, machine learning, HPC, and visualization applications"), **models** ("Pretrained models for a wide range of common AI tasks optimized for NVIDIA Tensor Core GPUs"), **resources** ("documentation, code samples, and other assets such as Jupyter Notebooks"), **Helm charts** (packaged Kubernetes deployments) and SDKs ([NGC catalog user guide](https://docs.nvidia.com/ngc/gpu-cloud/ngc-catalog-user-guide/index.html)). The same guide defines three access levels: *guests* "can view all publicly available software" but "cannot download entitled content"; *registered users* can "view and download all publicly available software"; *subscribers* also get entitled and exclusive content.

**Do you need an account to pull `nvidia/pytorch`?** No. Everything in this chapter that touched `nvcr.io` (manifest inspection from two machines, the registry API, the `ngc` CLI below) ran anonymously. You need an **API key** for private registries, for NVIDIA AI Enterprise / NIM content, and for the CLI to act on your own org. The key is created in the web UI under your account's **Setup → API Keys → Generate API Key**; "NGC does not save your key, so store it securely", it is shown once, and you may hold "up to 32 personal keys" ([NGC user guide](https://docs.nvidia.com/ngc/gpu-cloud/ngc-user-guide/index.html)). Docker logs in with a fixed username:

```bash
docker login nvcr.io --username '$oauthtoken'      # password: the API key
```

"For the username, enter `'$oauthtoken'` exactly as shown. It is a special name that indicates that you authenticate with an API key." (same guide). Quote it in single quotes or the shell expands `$oauthtoken` to nothing.

**Reading a container's page.** The PyTorch page shows the latest tag, the pull command `docker run --gpus all -it --rm nvcr.io/nvidia/pytorch:xx.xx-py3`, "Compressed Size: 11.43 GB", "Multi-Arch Support: Yes", and "Signed" images with malware scanning ([catalog page](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch)). The **Tags** tab lists every `yy.mm-py3` tag; the catalog user guide says to look there for the "Signed badge". Each tag links to its release notes, which are the pages we quoted in §30.1. Tags ending in `-igpu` (e.g. `26.02-py3-igpu`) are for Jetson/integrated-GPU boards, not for the Spark. **[run here]** The registry API confirms the full list: `GET https://nvcr.io/v2/nvidia/pytorch/tags/list` returned 646 tags, of which the newest eight `yy.mm-py3` are `26.02-py3 … 26.09-py3`.

**The `ngc` CLI.** It is a single zip with a self-contained binary, so it can live in your home directory. **[run on the Spark]**, installed under `~/file.transformer/work/chapters/ch30/ngc/`, version 4.36.6 (the newest on the installer page, released 2026-09-04; the download URL pattern comes from the NGC resource API, which lists `ngccli_arm64.zip` at 58,231,473 bytes):

```bash
cd ~/file.transformer/work/chapters/ch30 && mkdir -p ngc && cd ngc
curl -L -o ngccli_arm64.zip https://api.ngc.nvidia.com/v2/resources/nvidia/ngc-apps/ngc_cli/versions/4.36.6/files/ngccli_arm64.zip
unzip -q ngccli_arm64.zip && chmod u+x ngc-cli/ngc
./ngc-cli/ngc --version
```
```
NGC CLI 4.36.6
```

The zip also contains `ngc-cli.md5` for `md5sum -c`. Without any `ngc config set` (so as a guest) the registry is readable:

```bash
./ngc-cli/ngc registry image info nvidia/pytorch
```
```
 Image Repository Information
   Name: pytorch
   Display Name: PyTorch
   Built By: NVIDIA
   Publisher: NVIDIA
   Multinode Support: True
   Multi-Arch Support: True
   Labels: DGX Cloud Supported, DGX Spark Supported, DLFW, ...
   Public: Yes
   Last Updated: Sep 28, 2026
   Latest Image Size: 11.43 GB
   Signed Tag?: True
   Latest Tag: 26.09-py3
   Tags:
       26.09-py3
       26.08-py3
       26.07-py3
       ...
```
```bash
./ngc-cli/ngc registry image info nvidia/pytorch:26.09-py3
```
```
 Image Information
   Name: nvidia/pytorch:26.09-py3
   Architecture: arm64
     Image Size: 11.43 GB
     Digest: sha256:307c449df7dabed6b36e017a2b2f2e45bdec9dc203b81507111315f1e971de6e
   Architecture: amd64
     Image Size: 10.87 GB
     Digest: sha256:f71fd67f6d71f685e0bd08ce6c8df48807624cc5d48886370d3471bc4f89d81d
   Schema Version: 2
   Signed?: True
   Last Updated: Sep 28, 2026
   Malware Scan Status: CLEAN
```

The two digests are exactly the ones `docker buildx imagetools inspect` printed in §30.3: three independent tools, one registry. To use the CLI with your own org, run `ngc config set` and paste the API key at the `API_KEY` prompt ([NGC CLI docs](https://docs.ngc.nvidia.com/cli/cmd.html)); the key is then stored under `~/.ngc/`. The commands you will meet: `ngc registry image list 'nvidia/*'`, `ngc registry model list`, `ngc registry model download-version <org>/<model>:<version>`, `ngc registry resource download-version …` ([catalog user guide](https://docs.nvidia.com/ngc/gpu-cloud/ngc-catalog-user-guide/index.html)). Add `~/file.transformer/work/chapters/ch30/ngc/ngc-cli` to your `PATH` in `~/.bashrc` if you want `ngc` everywhere (Chapter 27).

**Models from NGC vs Hugging Face.** Chapter 11 downloaded GPT-2 and DistilBERT from the Hugging Face Hub with `transformers`, which caches under `~/.cache/huggingface` (`HF_HOME` moves the whole cache; the Hub docs: "The default `<CACHE_DIR>` is `~/.cache/huggingface/hub`. However, it is customizable … by specifying either `HF_HOME` or `HF_HUB_CACHE`" ([Hub cache guide](https://huggingface.co/docs/huggingface_hub/guides/manage-cache))). NGC models are different in kind: they are NVIDIA's own checkpoints (NeMo `.nemo` files, TensorRT engines, Riva/Nemotron models) in NVIDIA's formats, downloaded with `ngc registry model download-version` or from the catalog page, and often gated behind the registered or subscriber tiers. For this tutorial, Hugging Face is where the models live; NGC is where the *container* lives. Chapter 33 uses both.

**The pull.** The recorded run pulled one approved image, the newest `yy.mm-py3` tag at the time, which is the one everything above points at. **[run on the Spark]**:

```bash
docker pull nvcr.io/nvidia/pytorch:26.09-py3
```
```
...
d19ef530ff6c: Pull complete
Digest: sha256:6e8ccc607fc2a51e3741667b86316a0889418ba8b78ed0ba96e8d282b648a7a6
Status: Downloaded newer image for nvcr.io/nvidia/pytorch:26.09-py3
nvcr.io/nvidia/pytorch:26.09-py3
0.47user 0.28system 3:51.26elapsed
```
```bash
docker images
```
```
IMAGE                                                                                      ID             DISK USAGE   CONTENT SIZE   EXTRA
nvcr.io/nvidia/pytorch:26.09-py3                                                           6e8ccc607fc2       38.5GB         12.3GB
vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967   0a51ea5b4ae2       33.3GB         10.5GB
```

Three minutes fifty-one seconds for 12.3 GB, and the reported digest is the index digest from §30.3, `sha256:6e8c…`: the registry, the NGC CLI and your Docker agree on what you downloaded. (`docker pull` ran under `nohup` with its output in `work/chapters/ch30/pull.log`, the Chapter 27 habit for anything that outlives an SSH session.)

## 30.6 The complete `docker run` for this tutorial

For bridge DNS, host/container bind addresses and a multi-service Compose lab, see Chapter 27b §§27b.8–9.

`code/nvidia/run_container.sh` builds the command. It never runs anything with `--dry-run`, which is how every line below was produced. **[run on the Spark]**:

```bash
bash ~/file.transformer/code/nvidia/run_container.sh --dry-run
```
```
docker run --rm --name tutorial --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 -v /home/learner/file.transformer:/workspace -w /workspace -v /home/learner/.cache/huggingface:/hf_cache -e HF_HOME=/hf_cache -p 127.0.0.1:8888:8888 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false nvcr.io/nvidia/pytorch:26.09-py3 bash
```

(`-it` is added only when the script has a terminal; the dry-run above was captured through a pipe. `bash -n code/nvidia/run_container.sh` reports clean syntax on both machines.) Flag by flag, with the documentation each comes from ([`docker run` reference](https://docs.docker.com/reference/cli/docker/container/run/) unless stated):

| Flag | Meaning | Why here |
|---|---|---|
| `--rm` | "Automatically remove the container and its associated anonymous volumes when it exits" | a container is disposable; your work lives in the bind mounts |
| `-it` | `-i` keeps "STDIN open even if not attached", `-t` allocates a pseudo-TTY | you want a shell |
| `--name tutorial` | "Assign a name to the container" | `docker exec -it tutorial bash` from a second terminal (§30.7) |
| `--gpus all` | "GPU devices to add to the container ('all' to pass all GPUs)" | the GPU; `device=0` or `device=GPU-406a…` select one ([GPU access](https://docs.docker.com/engine/containers/gpu/)) |
| `--ipc=host` | "Use the host system's IPC namespace" | shared memory for DataLoader workers; see below |
| `--ulimit memlock=-1 --ulimit stack=67108864` | "Ulimit options", `<type>=<soft>[:<hard>]` | unlimited pinned (page-locked) memory and a 64 MB thread stack; NVIDIA's NeMo and other framework-container pages put these two on their `docker run` lines (**unverified**: we did not fetch a page that shows them; they are harmless for this tutorial and you may drop them) |
| `-v …/file.transformer:/workspace` | "Bind mount a volume" | the repo appears at `/workspace`, read-write, same files |
| `-w /workspace` | working directory | `python code/…` works unchanged |
| `-v ~/.cache/huggingface:/hf_cache -e HF_HOME=/hf_cache` | second bind mount + env var | Chapter 11's model downloads are shared with the venv and survive `--rm` |
| `-p 127.0.0.1:8888:8888` | "Publish a container's port(s) to the host", host-IP form | Jupyter reachable only on the Spark's loopback; you reach it through Chapter 27's SSH tunnel |
| `-e OMP_NUM_THREADS=8` | "Set environment variables" | keep CPU-side matmuls to 8 of 20 cores |
| image, then `bash` | the image's `ENTRYPOINT` runs first, then this command | the NGC entrypoint `/opt/nvidia/nvidia_entrypoint.sh` prints a banner and then runs `bash` |

**Bind mounts vs volumes.** Docker's storage docs: a bind mount mounts "a file or directory on the host machine … into a container", while for a *volume* "a new directory is created within Docker's storage directory on the host machine" ([bind mounts](https://docs.docker.com/engine/storage/bind-mounts/)). For a code repository you want the bind mount: you edit with your laptop's editor over SSH, the container sees the change instantly, and nothing is hidden inside `/var/lib/docker`. Two warnings from the same page: "the pre-existing files are obscured by the mount" when you mount over a non-empty container directory (mounting over `/workspace` is safe, it is empty in the NGC image; mounting over `/usr/local` is not), and "`--mount` is preferred" over `-v` for being explicit; `-v` is kept here because it is what every tutorial and every NGC page uses. Add `:ro` to make a mount read-only.

**`--ipc=host` versus `--shm-size`.** This is the flag beginners omit and then lose an afternoon to. PyTorch's README states it plainly: "PyTorch uses shared memory to share data between processes, so if torch multiprocessing is used (e.g. for multithreaded data loaders) the default shared memory segment size that container runs with is not enough, and you should increase shared memory size either with `--ipc=host` or `--shm-size` command line options" ([pytorch/pytorch README, "Docker Image"](https://github.com/pytorch/pytorch#docker-image)); NVIDIA's "Running PyTorch" page says the same for the NGC container ([running.html](https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/running.html)). The mechanism: `DataLoader(num_workers=k)` forks $k$ worker processes; each worker builds a batch and hands it to the main process by moving the tensor's storage into shared memory (`torch.multiprocessing`'s `file_descriptor` strategy: "a file descriptor obtained from `shm_open` is cached with the object, and when it's going to be sent to other processes, the file descriptor will be transferred", [torch.multiprocessing docs](https://docs.pytorch.org/docs/2.14/multiprocessing.html)). Shared memory is the tmpfs at `/dev/shm`, and Docker's default for a container is 64 MB (`--shm-size`, "Size of `/dev/shm`", default `64m`, [running containers](https://docs.docker.com/engine/containers/run/)).

Worked example, by hand. An image batch of $64 \times 3 \times 224 \times 224$ float32 is $64 \cdot 150{,}528 \cdot 4 = 38{,}535{,}168$ bytes $= 36.75$ MiB. With `num_workers=4` and the default `prefetch_factor=2`, up to $4 \times 2 = 8$ batches are in flight: $294$ MiB, against a $64$ MiB `/dev/shm`. The worker dies with `SIGBUS` and PyTorch prints the hint compiled into `libtorch_python.so` (we extracted it from the Chapter 4 venv with `strings`): "It is possible that dataloader's workers are out of shared memory. Please try to raise your shared memory limit." For this tutorial's text data the batches are tiny ($64 \times 1024$ int64 token ids $= 512$ KiB, $4$ MiB for eight in flight), so you would not hit it until Chapter 26's images; set the flag anyway. The two cures: `--ipc=host` makes the container share the host's IPC namespace, so `/dev/shm` *is* the host's (`df -h /dev/shm` on the Spark: `tmpfs 61G`, half of the 121.7 GiB RAM); `--shm-size=16g` keeps a private namespace with a bigger tmpfs. `--ipc=host` is simpler and is what NVIDIA's pages use; `--shm-size` is the choice when you run several containers that must not see each other's shared memory. The script takes `SHM=16g` to switch:

```bash
SHM=16g bash code/nvidia/run_container.sh --dry-run -- python -m pytest code/test_transformer.py -q
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```
docker run --rm --name tutorial --gpus all --shm-size 16g --ulimit memlock=-1 --ulimit stack=67108864 -v /home/learner/file.transformer:/workspace -w /workspace -v /home/learner/.cache/huggingface:/hf_cache -e HF_HOME=/hf_cache -p 127.0.0.1:8888:8888 -e OMP_NUM_THREADS=8 -e TOKENIZERS_PARALLELISM=false nvcr.io/nvidia/pytorch:26.09-py3 python -m pytest code/test_transformer.py -q
```

Everything after `--` replaces `bash` as the command, which is how you run one script without an interactive shell.

**The NVIDIA environment variables.** `--gpus` is sugar for two variables that the toolkit reads ([specialized configurations](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)): `NVIDIA_VISIBLE_DEVICES` (`all`; "a comma-separated list of GPU UUID(s) or index(es)"; `none` gives "No GPU is accessible, but driver capabilities are enabled"; `void` or unset means "the same behavior as runc") and `NVIDIA_DRIVER_CAPABILITIES` (`compute` "required for CUDA and OpenCL applications", `utility` "required for using nvidia-smi and NVML", plus `graphics`, `video`, `display`; the default when unset is `utility, compute`; the variable "replaces the default capabilities rather than adding to them"). The NGC image bakes in `NVIDIA_VISIBLE_DEVICES=all` and `NVIDIA_DRIVER_CAPABILITIES=compute,utility,video` (§30.3), and the docs say that "If you set the environment variables inside the Dockerfile, you do not need to set them on the `docker run` command line". The third, `NVIDIA_REQUIRE_CUDA` (`cuda>=9.0` in this image), is the constraint under which "the container does not start" if the driver is too old; NVIDIA sets it loosely and relies on the entrypoint banner for warnings. With CDI you can also skip `--gpus` and write `--device nvidia.com/gpu=all` ("reference a CDI device with the `--device` flag using the fully-qualified name", `docker run` reference); it does the same thing on this box.

**Compose, for the same thing declared once.** `code/nvidia/docker-compose.yml` is the script as a file; `docker compose -f code/nvidia/docker-compose.yml config` resolves it without running anything. **[run on the Spark]** it lists two services, `tutorial` and `jupyter`, and expands the GPU reservation to Compose's form ([GPU support in Compose](https://docs.docker.com/compose/how-tos/gpu-support/): `driver: nvidia`, `count: all` ("the number of GPU devices that should be reserved"; `all` becomes `-1` in the resolved output), `capabilities: [gpu]`, which "You must set"):

```yaml
    deploy:
      resources:
        reservations:
          devices:
            - capabilities: [gpu]
              driver: nvidia
              count: -1
    ipc: host
    ports:
      - mode: ingress
        host_ip: 127.0.0.1
        target: 8888
        published: "8888"
```

`docker compose -f code/nvidia/docker-compose.yml run --rm tutorial` is then the whole §30.6 in one line.

## 30.7 Working inside the container

Everything here is **[run on the Spark]**; `code/nvidia/ch30_spark_runs.sh` is the exact sequence, with every GPU-touching command under `flock ~/file.transformer/.gpu.lock` (Chapter 29's one-job-at-a-time rule; `nvidia-smi` showed the GPU at 96 % for someone else's job just before, so the lock mattered).

[Chapter 40 §40.5](40_numerics_and_mixed_precision.md#405-tf32-changing-arithmetic-without-changing-storage) explains what TF32 changes in the arithmetic and when it matters.

**The first shell.** `bash code/nvidia/run_container.sh` drops you at `root@<id>:/workspace#` after the entrypoint banner (`NVIDIA Release 26.09 (build 442529826)`, `PyTorch Version 2.14.0a0+b2c75dd`, the licence terms, and the forward-compatibility note of §30.2). We ran the three-layer check non-interactively through the script's `--` form:

```bash
bash code/nvidia/run_container.sh -- bash -c 'nvidia-smi --query-gpu=name,driver_version --format=csv;
  python -c "import torch; print(torch.cuda.is_available(), torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))";
  env | grep -E "^(NVIDIA_PYTORCH_VERSION|CUDA_VERSION|CUDNN_VERSION|NCCL_VERSION|JUPYTER_PORT|HF_HOME)=";
  id; ls /workspace | head; df -h /dev/shm | tail -1; python -c "import platform; print(platform.machine())"'
```
```
name, driver_version
NVIDIA GB10, 595.91.07
True 2.14.0a0+b2c75dd062.nv26.09 13.4 NVIDIA GB10
NCCL_VERSION=2.31.2
CUDA_VERSION=13.4.1.012
HF_HOME=/hf_cache
CUDNN_VERSION=9.26.0.51
JUPYTER_PORT=8888
NVIDIA_PYTORCH_VERSION=26.09
uid=0(root) gid=0(root) groups=0(root),44(video),993
AUTHORING.md
README.md
code
notebooks
paper
requirements.txt
runs
spark_setup.log
spark_setup.sh
tutorial
tmpfs            61G     0   61G   0% /dev/shm
aarch64
```

(`work/chapters/ch30/spark_runs.log`, step 1, after the entrypoint banner.) Line by line: the host's driver seen through the injected `nvidia-smi`; CUDA available, NVIDIA's torch build (`+b2c75dd062.nv26.09`), CUDA 13.4 *inside*, the GB10; the image's version variables of §30.3 plus the script's `HF_HOME`; **root**, with two extra groups, 44 and 993, which are exactly the `additionalGids` the CDI spec of §30.4 lists for the DRM nodes, so this container was set up by CDI injection; your repo at `/workspace`; `/dev/shm` is the host's 61 GiB because of `--ipc=host`; and an aarch64 user space, i.e. the arm64 manifest was the one pulled.

**The tests, and a surprise.** The repo is at `/workspace`, so every earlier command works verbatim, minus the venv activation. The first attempt at the test suite did not:

```bash
bash code/nvidia/run_container.sh --user -- python -m pytest code/test_transformer.py -q
```
```
/usr/bin/python: No module named pytest
```

The NGC image has PyTorch, JupyterLab and NVIDIA's libraries, but not `pytest`, and not `transformers`, `datasets`, `sacrebleu`, `sentencepiece` or `sacremoses` either. Chapter 29's `verify_env.py` ran and listed them:

```bash
bash code/nvidia/run_container.sh --user -- python code/nvidia/verify_env.py
```
```
python                        3.12.3
python_exe                    /usr/bin/python
machine                       aarch64
numpy                         2.1.0
torch                         2.14.0a0+b2c75dd062.nv26.09
torchvision                   0.29.0a0+0fba2e84.nv26.09
triton                        3.8.0
transformers                  not installed (ModuleNotFoundError)
driver (nvidia-smi)           595.91.07
cuda driver API (nvidia-smi)  13.4
torch.version.cuda            13.4
cudnn                         92600
cuda available                True
gpu                           NVIDIA GB10
capability                    12.1
SMs                           48
total_memory GiB              121.7
arch list in wheel            sm_80 sm_86 sm_90 sm_100 sm_110 sm_120 compute_120
nccl                          2.31.2
smoke test: 6239 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 89.4 TFLOPS; fp32 result matches CPU: False
FAIL: GPU matmul does not match CPU
```

Compare with the same table from the venv in Chapter 29: numpy 2.1.0 instead of 2.5.2, a nightly torch instead of 2.14.1, cuDNN 9.26 instead of 9.24, and the last line, which *failed*. The GPU was not wrong; the container had changed a default under us. The image sets `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` (it is in the config we fetched in §30.3, and `env` inside confirms it), which makes PyTorch run float32 matmuls in **TF32**, a 10-bit-mantissa format on the tensor cores (Chapter 18.10 on numerics). We measured the effect on a $2048^3$ matmul against the CPU (unverified: no transcript of this measurement survives in `runs/ch30/`):

```
allow_tf32 (matmul): True   float32_matmul_precision: high
precision=highest  max|GPU-CPU| = 2.213e-04  allclose(atol=1e-2): True
precision=high     max|GPU-CPU| = 7.149e-02  allclose(atol=1e-2): False
```

A pip-installed torch starts at `highest` (true fp32); the NGC container starts at `high`. For training this is what you want (that is why NVIDIA sets it); for a bit-level comparison with a CPU, or for Chapter 15's gradient checks, call `torch.set_float32_matmul_precision("highest")` or unset the variable (`-e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`). Our `test_transformer.py` does its sensitive checks in float64, so it is unaffected, as §30.10 shows.

**What the smoke line answers, and what it does not.** The 🧠 question was whether the container changes what you measure. The throughput half of this line, 89.4 TFLOPS, sits between the venv's two runs in Chapter 29 (87.8 and 90.1): it rules out a large container penalty for a GPU-bound matmul, which is expected, since the kernel runs on the same driver and GPU. The correctness half *did* change, through an environment default rather than any hardware difference. One run per arm, taken hours apart, cannot resolve a difference of a few percent; the 🔬 Do block alternates the two arms three times.

Two ways to get the missing packages: `pip install pytest transformers datasets sacrebleu sentencepiece sacremoses` inside a running container, which vanishes with `--rm`; or bake them in, which is §30.10, after which the suite passes (`18 passed in 4.78s`, run in that image). Do **not** `pip install torch` in an NGC container: pip would replace NVIDIA's build with the PyPI wheel and its own CUDA libraries.

**A training run on the GPU.** Chapter 9's `02_train_reverse_task.py` picks up CUDA on its own:

```bash
bash code/nvidia/run_container.sh --user -- python code/02_train_reverse_task.py | tail -8
```
```
        in1  in2  in3  in4  in5  in6
out  6: 0.00  0.00  0.00  0.00  0.00  1.00
out  5: 0.00  0.00  0.00  0.01  0.99  0.00
out  4: 0.00  0.00  0.04  0.95  0.00  0.00
out  3: 0.00  0.02  0.98  0.00  0.00  0.00
out  2: 0.00  0.99  0.00  0.00  0.00  0.00
out  1: 1.00  0.00  0.00  0.00  0.00  0.00
Output 6 looks at input 6, output 5 at input 5, ... -> an anti-diagonal.
```

The same anti-diagonal cross-attention Chapter 9 printed on the CPU, trained inside a container on the GPU. The script writes no checkpoint; anything it did write on the bind mount would be owned by uid 1000 because of `--user`.

**Jupyter.** JupyterLab 4.6.3 is in the image (release notes), `JUPYTER_PORT=8888` is set and port 8888 is exposed (§30.3). The script's `--jupyter` mode runs it bound to all container interfaces, which `-p 127.0.0.1:8888:8888` then exposes only on the Spark's loopback. We started it detached (`-d` instead of the script's foreground), probed it from the Spark's own shell, and stopped it:

```bash
docker run -d --rm --name tutorial-jupyter --gpus all --ipc=host -v ~/file.transformer:/workspace -w /workspace \
   -v ~/.cache/huggingface:/hf_cache -e HF_HOME=/hf_cache -p 127.0.0.1:8888:8888 --user "$(id -u):$(id -g)" -e HOME=/tmp \
   nvcr.io/nvidia/pytorch:26.09-py3 jupyter lab --ip 0.0.0.0 --port 8888 --no-browser --notebook-dir /workspace
curl -s http://127.0.0.1:8888/api; echo
curl -s -o /dev/null -w "HTTP %{http_code}\n" http://127.0.0.1:8888/lab
docker logs tutorial-jupyter 2>&1 | grep -E "http://|token" | head -3
docker ps --format "{{.Names}} {{.Image}} {{.Ports}} {{.Status}}"
docker stop tutorial-jupyter
```
```
db07bd8282f4dc357d85843a954813ab4f4231f4d2909a06cb23713facbd5d79
{"version": "2.21.1"}
HTTP 302
[I 2026-10-06 16:38:35.417 ServerApp] http://hostname:8888/lab?token=<REDACTED>
[I 2026-10-06 16:38:35.417 ServerApp]     http://127.0.0.1:8888/lab?token=<REDACTED>
        http://db07bd8282f4:8888/lab?token=<REDACTED>
tutorial-jupyter nvcr.io/nvidia/pytorch:26.09-py3 6006/tcp, 127.0.0.1:8888->8888/tcp Up 2 seconds
tutorial-jupyter
```

`/api` answers with the server version (2.21.1 is `jupyter_server`, the HTTP layer under JupyterLab 4.6.3); `/lab` answers 302 because it redirects to the login page until you supply the token; `docker logs` has the token URL; `docker ps` shows the port published on `127.0.0.1` only. `--ip 0.0.0.0` is required: inside the container, "localhost" is the container's own loopback, which Docker's port publishing does not reach. On your laptop, `ssh -L 8888:localhost:8888 spark` (Chapter 27) and open the `127.0.0.1:8888/lab?token=…` URL. A second terminal into a running container is `docker exec -it tutorial bash`.

**Keeping it running.** `--rm` removes a container after its main process exits; it does not itself decide what an SSH disconnect does. An attached process may receive a signal or lose its terminal, while a detached container can keep running. Start it inside `tmux` on the Spark (Chapter 27.6, `code/nvidia/remote_run.sh`), or drop `--rm` and use `docker start/stop`. For a long training run the Chapter 22 habit holds: `nohup`/`tmux` on the Spark, logs to `work/chapters/ch30/`, which is inside the bind mount and therefore survives.

## 30.8 VS Code Dev Containers

The Dev Containers extension lets you "use a container as a full-featured development environment": VS Code starts the container from a `devcontainer.json`, installs its own server inside, and your editor, terminal and debugger run against the container's Python ([VS Code docs](https://code.visualstudio.com/docs/devcontainers/containers)). Combined with Remote-SSH it works on the Spark: "You do not even need to have a Docker client installed locally"; connect with Remote-SSH, open `~/file.transformer`, and run **Reopen in Container**. The file is looked for at `.devcontainer/devcontainer.json` or `.devcontainer.json` in the project root (same page); ours is at `code/nvidia/devcontainer.json`, so copy it there:

```bash
mkdir -p ~/file.transformer/.devcontainer && cp ~/file.transformer/code/nvidia/devcontainer.json ~/file.transformer/.devcontainer/
```

and fix the two relative paths inside (`"dockerfile": "../code/nvidia/Dockerfile"`, `"context": ".."`). The keys, with their definitions from the [specification](https://containers.dev/implementors/json_reference/): `build.dockerfile` ("The location of a Dockerfile that defines the contents of the container. The path is relative to the devcontainer.json file"), `build.context`, `build.args`; `runArgs` ("An array of Docker CLI arguments that should be used when running the container"), which is where `--gpus all` and `--ipc=host` go; `workspaceMount` and `workspaceFolder` (mount the repo at `/workspace`, open it); `mounts` (the HF cache); `containerEnv` (`HF_HOME`); `forwardPorts: [8888]`; `hostRequirements.gpu: "optional"` ("a GPU is used when available, but is not required"); `postCreateCommand` (we print `torch.__version__` and `torch.cuda.is_available()` once the container is built). The file parses (`python3 -c 'json.load(...)'` reports 11 top-level keys, **[run on the Spark]**) and `test_containers.py` checks the mounts. Building through VS Code is **[expected]** here.

## 30.9 The file-ownership gotcha and `--user`

NGC containers run as **root** (the config has `user: None`). Anything your process creates on a bind mount, checkpoints, `__pycache__`, figures, is created by uid 0 on the host too. **[run here]**, with the CPU image of §30.11:

```bash
docker run --rm -v "$PWD/code/nvidia":/w -w /w transformer-tutorial:cpu sh -c 'touch made_by_root.txt; ls -ln made_by_root.txt'
ls -ln code/nvidia/made_by_root.txt
```
```
-rw-r--r-- 1 0 0 0 Oct  6 16:12 made_by_root.txt
-rw-r--r-- 1 0 0 0 Oct  6 11:12 code/nvidia/made_by_root.txt
```

Same file, owner `0 0` on both sides (the two timestamps differ because the container's clock is UTC and the host prints local time; both are the same instant). You can delete it, and `rsync` (Chapter 27's `sync.sh`) can replace it, because both only need the *directory* to be yours (rsync writes a new file and renames it over the old one); but you cannot edit it in place, and a directory the container creates as root is worse: you cannot add, rename or delete anything inside it. Two fixes. The clean one is `--user "$(id -u):$(id -g)"` ("Username or UID (format: `<name|uid>[:<group|gid>]`)", `docker run` reference), which the script adds with `--user`:

```bash
docker run --rm -v "$PWD":/workspace -w /workspace --user "$(id -u):$(id -g)" -e HOME=/tmp transformer-tutorial:cpu sh -c 'id; ls -ln code/transformer.py'
```
```
uid=1000 gid=1000 groups=1000
-rw-rw-r-- 1 1000 1000 19152 Oct  6 14:38 code/transformer.py
```

The uid has no name inside the container and no home directory, hence `-e HOME=/tmp` (pip, Jupyter and Hugging Face all want to write under `$HOME`); `apt-get` and anything else that needs root is then unavailable in that shell, which is correct for running, not for building. The other fix, after the fact, is `sudo chown -R $USER:$USER ~/file.transformer` on the Spark; the chapter's rules forbid `sudo` to the authoring agent, so this is **[from docs]**, not run. One more trap the script avoids: if the host path of a bind mount does not exist, Docker creates it, as root; the script runs `mkdir -p "$HF_CACHE"` as you before starting.

## 30.10 Building your own image: `code/nvidia/Dockerfile`, line by line

A Dockerfile is a recipe: each instruction creates a layer on top of the previous one, and the result is an image you can run, tag and push. Ours puts the tutorial's missing packages on top of NGC's image so §30.7's `pip install` is never needed again.

```dockerfile
# check=error=true
ARG NGC_TAG=26.09-py3
FROM nvcr.io/nvidia/pytorch:${NGC_TAG}
ARG NGC_TAG
LABEL org.opencontainers.image.title="transformer-tutorial" \
      org.opencontainers.image.description="NGC PyTorch ${NGC_TAG} plus the tutorial's Chapter 11/23/26 requirements"
ENV HF_HOME=/hf_cache PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt /tmp/requirements.txt
RUN set -eux; \
    python -c "import importlib, importlib.util; \
        [print(f'{n}=={importlib.import_module(n).__version__}') \
         for n in ('torch', 'torchvision', 'numpy') if importlib.util.find_spec(n)]" \
        > /tmp/constraints.txt; \
    cat /tmp/constraints.txt; \
    grep -vE '^[[:space:]]*(torch|torchvision)([<>=!~ ]|$)' /tmp/requirements.txt > /tmp/req.txt; \
    pip install -c /tmp/constraints.txt -r /tmp/req.txt; \
    python -c "import torch, transformers, datasets, sacrebleu, sentencepiece; print('torch', torch.__version__, 'transformers', transformers.__version__)"
WORKDIR /workspace
CMD ["bash"]
```

- `# check=error=true`: a *build check* directive; checks "validate your build configuration" before building, and this line makes any warning "error out … before the actual build gets executed" ([build checks](https://docs.docker.com/build/checks/)). It needs Buildx ≥ 0.15; the Spark has 0.35.0.
- `ARG NGC_TAG=26.09-py3` / `FROM nvcr.io/nvidia/pytorch:${NGC_TAG}`: the base image, pinned by tag, overridable with `--build-arg NGC_TAG=26.08-py3`. The comment in the file records the digest for pinning harder.
- `ARG NGC_TAG` again: an `ARG` before `FROM` is visible *only* to `FROM`. The first version of this file lacked the second line, and `docker build --check` caught it, **[run on the Spark]**:

```
Check complete, 1 warning has been found!
WARNING: UndefinedVar - https://docs.docker.com/go/dockerfile/rule/undefined-var/
Usage of undefined variable '$NGC_TAG'
code/nvidia/Dockerfile:24
```

  After the fix, on both machines: `Check complete, no warnings found.`
- `LABEL`: OCI metadata, visible in `docker inspect`; NVIDIA's own labels (`com.nvidia.cudnn.version` and friends, §30.3) are the same mechanism.
- `ENV`: `HF_HOME` so the cache mount works even when you forget `-e`; `PIP_NO_CACHE_DIR` and `PYTHONDONTWRITEBYTECODE` keep the layer small.
- `COPY requirements.txt`: the only file taken from the build context. That is why `.dockerignore` matters (next).
- `RUN`: one layer, four steps. (1) Write a pip **constraints** file pinning `torch`, `torchvision` and `numpy` to whatever versions the base image has; a constraint is a version pin that applies *if* the package is touched, and pip will refuse to replace NVIDIA's torch with a PyPI one. (2) Strip the `torch`/`torchvision` lines from `requirements.txt` (they would point pip at the CPU wheels the x86 authoring machine uses). (3) Install the rest under the constraints. (4) Prove the imports and print the torch version so the build log shows it is still NVIDIA's.
- `WORKDIR /workspace`, `CMD ["bash"]`: the NGC entrypoint is inherited; the default command is a shell, which `run_container.sh` and Compose override.

**The build, for real [run on the Spark].** With the base image pulled, from a context directory holding `requirements.txt` and the `.dockerignore`:

```bash
mkdir -p work/chapters/ch30/ctx && cp requirements.txt work/chapters/ch30/ctx/ \
  && cp code/nvidia/.dockerignore work/chapters/ch30/ctx/.dockerignore
time docker build -f code/nvidia/Dockerfile -t transformer-tutorial:ngc work/chapters/ch30/ctx
```
```
#7 3.280 Downloading transformers-5.18.0-py3-none-any.whl (12.6 MB)
#7 3.422 Downloading sentencepiece-0.2.2-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl (1.3 MB)
...
#7 3.812 Installing collected packages: shellingham, sentencepiece, portalocker, pluggy, lxml, joblib, iniconfig, colorama, annotated-doc, sacremoses, sacrebleu, pytest, typer, transformers
#7 7.700 Successfully installed annotated-doc-0.0.5 colorama-0.4.6 iniconfig-2.3.0 joblib-1.6.0 lxml-6.1.3 pluggy-1.6.0 portalocker-4.4.0 pytest-9.1.1 sacrebleu-2.6.0 sacremoses-0.2.0 sentencepiece-0.2.2 shellingham-1.5.4 transformers-5.18.0 typer-0.27.2
#7 11.18 torch 2.14.0a0+b2c75dd062.nv26.09 transformers 5.18.0
#9 naming to docker.io/library/transformer-tutorial:ngc done
real    0m21.504s
```

Twenty-one seconds: pip pulled aarch64 wheels, `torch` was never touched (the constraints line printed `torch==2.14.0a0+b2c75dd062.nv26.09` first), and the final `python -c` proves the imports. `datasets` was already in the base image (4.7.0), so it does not appear in the install list. The new image is one layer bigger:

```
IMAGE                               ID             DISK USAGE   CONTENT SIZE
nvcr.io/nvidia/pytorch:26.09-py3    6e8ccc607fc2       38.5GB         12.3GB
transformer-tutorial:ngc            0554b386215d       38.6GB         12.3GB
```

and the §30.7 commands that failed now pass, run through the same script with `IMAGE=` overridden:

```bash
IMAGE=transformer-tutorial:ngc bash code/nvidia/run_container.sh --user -- \
    python -c "import torch, transformers, datasets, sacrebleu, sentencepiece; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, datasets.__version__)"
IMAGE=transformer-tutorial:ngc bash code/nvidia/run_container.sh --user -- python -m pytest code/test_transformer.py -q
```
```
2.14.0a0+b2c75dd062.nv26.09 True 5.18.0 4.7.0
..................                                                       [100%]
18 passed in 4.78s
```

The tests build CPU tensors, so this is the suite on the Spark's 20 Arm cores inside the container (4.78 s versus 3.85 s on the x86 CPU image in §30.11; different CPUs, so the pair shows that the suite passes in both images, not which is faster); the GPU is proved by the `True` on the line above and by the training run of §30.7. Before the base image was available the same `RUN` recipe had been executed inside the CPU image of §30.11 with `requirements.txt` mounted, **[run here]**, printing `torch==2.14.1+cpu` for the constraint and `torch 2.14.1+cpu transformers 5.18.0` at the end: the same logic, the other architecture. `test_containers.py` checks that the Dockerfile, the script, Compose and `devcontainer.json` all name the same tag.

**`.dockerignore`.** `docker build … .` first uploads the *context* (the directory you name) to the builder. The repo with its `.venv` is gigabytes; `code/nvidia/.dockerignore` excludes `.venv/`, `__pycache__/`, `runs/`, `code/wmt14/`, checkpoints and the PDF, after which the context is 815 bytes of `requirements.txt` (`#3 transferring context: 815B` in the build logs). It must sit in the context root (or next to the Dockerfile as `Dockerfile.dockerignore`), hence the `cp`.

**Multi-arch builds.** You build on the Spark, so your image is arm64. To publish one tag that also runs on x86 you use Buildx: `docker buildx build --platform linux/amd64,linux/arm64 .`, with the three strategies Docker documents, QEMU emulation ("the easiest way to get started"), "multiple native nodes" ("better performance") or cross-compilation; and "Multi-platform images require an image store that supports manifest lists", either the containerd store (which your Spark already uses) or a `docker-container` builder ([multi-platform builds](https://docs.docker.com/build/building/multi-platform/)). For an NGC-based image the base exists for both platforms (§30.3), so it works; the pip layer would be built twice, the amd64 half under emulation at a fraction of native speed.

**Tagging and pushing (optional).** `docker tag transformer-tutorial:ngc <registry>/<user>/transformer-tutorial:26.09` then `docker push …` after `docker login`. `nvcr.io` accepts pushes only into a private registry tied to an NGC org with an API key; Docker Hub or GitHub's `ghcr.io` are the usual places for a personal image.

## 30.11 The CPU practice image, built and tested for real

Before spending 11 GiB, prove the workflow with a small image: the same bind mount, the same `--user`, the same tests. `code/nvidia/Dockerfile.cpu`:

```dockerfile
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
RUN pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
        "torch>=2.1" "numpy>=1.24" "matplotlib>=3.7" "pytest>=7"
WORKDIR /workspace
CMD ["python", "-m", "pytest", "code/test_transformer.py", "-q"]
```

`python:3.12-slim` is the multi-platform base from §30.3; the PyTorch CPU index has `linux_aarch64` wheels too, so this should build on the Spark as well (**[expected]**; it was built only here). **[run here]**, x86, Docker 29.8.2:

```bash
docker build -f code/nvidia/Dockerfile.cpu -t transformer-tutorial:cpu code/nvidia
```
```
#5 [2/3] RUN pip install --index-url https://download.pytorch.org/whl/cpu ...
#5 1.186   Downloading https://download-r2.pytorch.org/whl/cpu/torch-2.14.1%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl.metadata (37 kB)
#5 1.558   Downloading numpy-2.5.3-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (6.6 kB)
...
real    0m44.040s
BUILD EXIT 0
```
```bash
docker images transformer-tutorial:cpu
```
```
IMAGE                      ID             DISK USAGE   CONTENT SIZE   EXTRA
transformer-tutorial:cpu   c929131cbb63       1.59GB          342MB
```

Then the tests, with the repo bind-mounted and running as me:

```bash
docker run --rm -v "$PWD":/workspace -w /workspace --user "$(id -u):$(id -g)" -e HOME=/tmp transformer-tutorial:cpu
```
```
..................                                                       [100%]
18 passed in 3.85s
```

and the sanity line, `python -c "import torch, numpy, platform; print(platform.machine(), torch.__version__, numpy.__version__, torch.cuda.is_available())"` inside, printed `x86_64 2.14.1+cpu 2.5.3 False`: an x86 CPU torch, as intended. `docker build --check -f code/nvidia/Dockerfile.cpu code/nvidia` reports `Check complete, no warnings found.` This is the whole container workflow, minus the GPU, in under a minute.

## 30.12 Alternatives: Podman, Enroot and Pyxis, Apptainer, AI Workbench, NVIDIA Sync

**Podman.** A daemonless, rootless Docker-compatible engine (`alias docker=podman` works for most commands). It consumes CDI specs directly: the toolkit's CDI page documents `podman run --device nvidia.com/gpu=all …`, and because there is no daemon the container runs as your user with your uid, which makes §30.9's ownership problem disappear ([CDI support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html)). Not installed on the Spark; if you add it, the same `/var/run/cdi/nvidia.yaml` serves it.

**Enroot and Pyxis (Slurm clusters).** When you move from one Spark to a GPU cluster, the scheduler is usually Slurm, and NVIDIA's container tools there are Enroot, "A simple, yet powerful tool to turn traditional container/OS images into unprivileged sandboxes", "Standalone (no daemon)", "Fully unprivileged", with "Fast Docker image import" and "Built-in GPU support with libnvidia-container" ([NVIDIA/enroot](https://github.com/NVIDIA/enroot)); and Pyxis, "a SPANK plugin for the Slurm Workload Manager. It allows unprivileged cluster users to run containerized tasks through the `srun` command", e.g. `srun --container-image=nvcr.io#nvidia/pytorch:26.09-py3 --container-mounts=$HOME/file.transformer:/workspace python code/train_gpu.py` ([NVIDIA/pyxis](https://github.com/NVIDIA/pyxis)). The image is the same NGC image; the `#` replaces the `/` after the registry in Enroot's URI syntax.

**Apptainer (formerly Singularity).** The HPC-centre standard: `apptainer pull docker://nvcr.io/nvidia/pytorch:26.09-py3` converts the image into a single `.sif` file you can copy anywhere; `apptainer run --nv pytorch_26.09-py3.sif python …` gives GPU access, where `--nv` will "Locate and bind the basic CUDA libraries from the host into the container" and "Set the `LD_LIBRARY_PATH`", or `--nvccli` to let `nvidia-container-cli` do it ([Apptainer GPU support](https://apptainer.org/docs/user/latest/gpu.html)). Files are owned by you, since the container runs as you.

**NVIDIA AI Workbench.** "a free platform for working in local and remote GPU environments from your laptop": a desktop app that treats a project as "A Git repository under management by AI Workbench" with a `.project/spec.yaml` describing the container, and that "manages NVIDIA drivers, container toolkit, builds and runtimes automatically"; JupyterLab and VS Code attach to the project container ([AI Workbench docs](https://docs.nvidia.com/ai-workbench/user-guide/latest/overview/introduction.html)). It is the GUI equivalent of §30.6–30.8, built on Docker or Podman on the remote machine.

**NVIDIA Sync (DGX Spark).** Not a container engine but the piece NVIDIA ships for exactly the Jupyter-tunnel problem of §30.7: "a system tray utility for Windows, Mac, and Ubuntu that simplifies launching applications and containers on remote Linux systems", whose "Custom Application feature … handles connection details, such as port forwarding, so that you can run web applications or containers on the remote device" and open them locally; it supports "DGX Spark, GB10, DGX Station, or other SSH-accessible Linux hosts" and "does not support connections through jump or bastion servers" ([NVIDIA Sync](https://docs.nvidia.com/sync/latest/index.html)). The DGX Spark software page lists it next to "Container Runtime for Docker", "NGC" and the "DGX Dashboard" as the stack's four user-facing pieces ([DGX Spark software](https://docs.nvidia.com/dgx/dgx-spark/software.html)). It does with clicks what Chapter 27 did with `ssh -L`.

## 30.13 Troubleshooting

| Symptom | Cause | Fix | Source |
|---|---|---|---|
| `docker: permission denied while trying to connect to the Docker daemon socket` | you are not in group `docker` (or the new membership has not taken effect) | `sudo usermod -aG docker $USER && newgrp docker`, or log out and in; verify with `id` | [DGX Spark](https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html), [Docker post-install](https://docs.docker.com/engine/install/linux-postinstall/) |
| `--gpus all` fails with `could not select device driver "" with capabilities: [[gpu]]` | Docker found neither a CDI spec nor the toolkit hook | `nvidia-ctk cdi list` must list `nvidia.com/gpu=all`; if not, `sudo nvidia-ctk cdi generate --output=/var/run/cdi/nvidia.yaml`; confirm `docker info` shows "Discovered Devices" | [CDI support](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html) |
| GPU vanished after a driver update | the CDI spec describes the old driver's files | wait for / trigger `nvidia-cdi-refresh.service`, or regenerate as above | same |
| `Failed to initialize NVML: Unknown Error` inside a container that worked earlier | cgroup changes after `systemctl daemon-reload` removed device access when using the hook path | use CDI injection (Docker ≥ 28), or `"exec-opts": ["native.cgroupdriver=cgroupfs"]` in `daemon.json` | [toolkit troubleshooting](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/troubleshooting.html) |
| `cudaErrorCallRequiresNewerDriver`, or a PTX JIT error, in a container newer than the driver | minor-version compatibility limit | use an older container tag whose `CUDA_DRIVER_VERSION` ≤ your driver, or update the driver | [minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html) |
| `DataLoader worker (pid N) is killed by signal: Bus error` + "out of shared memory" | 64 MB `/dev/shm` | `--ipc=host` or `--shm-size=16g` | [PyTorch README](https://github.com/pytorch/pytorch#docker-image), §30.6 |
| `the input device is not a TTY` (older Docker), or `cannot attach stdin to a TTY-enabled container because stdin is not a terminal` (Docker 29.10.1 **[run here]**) | `-it` without a terminal (cron, pipe, `ssh host cmd`) | drop `-it`; the script adds `-it` only when `[[ -t 0 ]]` | `docker run` reference |
| files in the repo owned by root; editing them fails, and writes into root-created directories fail | container ran as root on a bind mount | `--user "$(id -u):$(id -g)" -e HOME=/tmp`, or `chown -R` afterwards | §30.9 |
| Jupyter URL unreachable from the laptop | container bound to its own localhost, or port published on 0.0.0.0 but no tunnel | `--ip 0.0.0.0` inside, `-p 127.0.0.1:8888:8888` outside, `ssh -L 8888:localhost:8888` on the laptop | §30.7, Chapter 27 |
| `/usr/bin/python: No module named pytest` (or `transformers`) in the NGC image | the image ships PyTorch and NVIDIA's libraries, not the tutorial's extras | `pip install pytest …` for one session, or the built image of §30.10 | §30.7 |
| GPU fp32 results differ from the CPU's by $\sim 10^{-2}$ in the NGC container but by $\sim 10^{-4}$ in the venv | `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` in the image: fp32 matmuls run in TF32 (`float32_matmul_precision = "high"`) | `torch.set_float32_matmul_precision("highest")`, or `-e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0` | §30.7 |
| `pip install` inside the container "upgraded" torch and CUDA broke | PyPI wheel replaced NVIDIA's build | never install `torch` in an NGC image; use a constraints file as in §30.10; `docker run --rm` again to discard the damage | §30.10 |
| `docker build` sends gigabytes of context | no `.dockerignore` at the context root | `cp code/nvidia/.dockerignore .` | §30.10 |
| `docker build --check`: `UndefinedVar` | `ARG` before `FROM` used after it | re-declare `ARG` after `FROM` | [build checks](https://docs.docker.com/build/checks/), §30.10 |
| image pull is slow or disk fills | 11.43 GiB download, 38.5 GB unpacked | check `df -h /var/lib/docker` (3.2 TB free on this Spark); never `docker system prune` on a shared machine without asking: it deletes other people's images | §30.3 |

### 🔬 Do: an experiment, end to end

**Research move: specify the arms, then a controlled, alternated comparison with a tolerance.** A comparison between "venv" and "container" means nothing until you have written down exactly what each arm launches; then the two arms alternate under one lock so drift in clock or load hits both, and you decide in advance how close counts as "the same".

**Question and hypotheses.** Does the container change what you measure? (H0, the specification) the launcher's switches for GPU, shared memory and user vary independently while loopback publication and its explicit `OMP_NUM_THREADS=8` stay fixed. (H1) For a GPU-bound bf16 2048³ matmul, the container's median smoke-test throughput is within ±5 % of the venv's (ratio 0.95–1.05), because both use the same driver and GPU. (H2) The container's fp32-versus-CPU check behaves differently from the venv's.

**Design.**

- **(A) Arm specification, CPU, no container started.** The driver runs `code/nvidia/run_container.sh --dry-run` for all eight combinations of GPU request, private shared memory and explicit user, parses every generated command, and records what each requests. No seed is needed.
- **(B) Measurement, Spark GPU.** Run Chapter 29's `verify_env.py` in the venv and, through `run_container.sh --user`, inside `nvcr.io/nvidia/pytorch:26.09-py3`, alternating venv and container three times; each invocation is its own locked job. **Metric:** the smoke-test line's TFLOPS (bf16 2048³ multiplies counted for about one second after warm-up) and its `fp32 result matches CPU` flag. **Variance source:** three alternated repeats per arm; report medians and ranges and the ratio of medians. **Reference:** venv 90.1 and 87.8 TFLOPS (Chapter 29 §29.6 and §29.5), container 89.4 (§30.7), each a single run; the canonical large-GEMM figure is 98 TFLOPS at 8192³ (Chapter 28), a different shape.

Confirm the image is already on the Spark; if this prints nothing, stop: pulling 11 GiB is a separate decision (§30.5), and `docker run` would otherwise pull it silently.

```bash
docker image inspect nvcr.io/nvidia/pytorch:26.09-py3 > /dev/null && echo "image present"
```

Then, from `~/file.transformer` on the Spark, with `nvidia-smi` showing an idle GPU:

```bash
# (A) the arm specification (CPU; prints commands only)
env OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 .venv/bin/python \
  code/research/experiments/ch30_launch_contract.py --out work/chapters/ch30/contract
# (B) venv versus container, alternated, three repeats (a few seconds of GPU each)
mkdir -p work/chapters/ch30/throughput
for r in 1 2 3; do
  flock ~/file.transformer/.gpu.lock timeout 120 .venv/bin/python code/nvidia/verify_env.py \
    > work/chapters/ch30/throughput/venv_repeat0$r.txt
  NAME=ch30-bench JUPYTER_PORT=18830 flock ~/file.transformer/.gpu.lock timeout 300 \
    bash code/nvidia/run_container.sh --user -- python code/nvidia/verify_env.py \
    < /dev/null > work/chapters/ch30/throughput/container_repeat0$r.txt
done
grep -H "^smoke test" work/chapters/ch30/throughput/*.txt | sort
```

`NAME` and `JUPYTER_PORT` avoid colliding with a `tutorial` container or a Jupyter you may have left on port 8888; `< /dev/null` stops the script from requesting a terminal (`-it`), which would put carriage returns in the saved file. The container's `verify_env.py` may exit with status 2 when its fp32 check fails; the output is still saved, and that failure is data for H2.

| Arm | TFLOPS repeat01–03 | Median (range) | fp32 matches CPU? | Reference |
|---|---|---|---|---|
| venv | ___ | ___ (___–___) | ___ | 90.1, 87.8 |
| container | ___ | ___ (___–___) | ___ | 89.4 |
| container ÷ venv | | ___ | | |

[run on the Spark] Author reference for (A), dry-run command construction (`runs/research/reference/ch30/raw.txt`); no container was started:

```text
gpu_request private_shm explicit_user loopback omp_threads
False False False True 8
False False True True 8
False True False True 8
False True True True 8
True False False True 8
True False True True 8
True True False True 8
True True True True 8
```

[run on the Spark] References for (B), single historical runs: venv `smoke test: 6279 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 90.1 TFLOPS; fp32 result matches CPU: True` (§29.6); container `smoke test: 6239 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 89.4 TFLOPS; fp32 result matches CPU: False` (§30.7). Their ratio, 89.4 ÷ 90.1 = 0.992, is the number your three repeats either support or overturn.

**What would change your mind.** H0 fails if any switch changes another column or loopback binding is lost. H1 fails if the ratio of medians falls outside 0.95–1.05 *and* the two arms' ranges do not overlap: then something in the container's software path (its CUDA 13.4 libraries, the forward-compatibility driver library of §30.2, a different cuBLAS) changes GPU throughput, and that would be worth a profiler trace. H2 fails if the container's fp32 check passes; then look for what changed `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` in your image. **What this does not show:** container start-up time, file I/O through the bind mount, CPU-bound work, or any feature beyond a dense matmul; a dry-run row shows what was *requested*, never what the runtime enforced.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** The container smoke check exited 2 in all three repeats because its fp32 result failed the CPU comparison; those observed failures are retained alongside throughput. An author-only path adapter redirects the unchanged driver into the reference tree; the reader command above is unchanged. Measured output from the new reference folder (local/historical artifact omitted); 0.4378 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
30-venv1 (exit 0):
smoke test: 6332 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 91.0 TFLOPS; fp32 result matches CPU: True
30-container1 (exit 2):
smoke test: 6271 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 89.9 TFLOPS; fp32 result matches CPU: False
FAIL: GPU matmul does not match CPU
30-venv2 (exit 0):
smoke test: 6310 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 90.6 TFLOPS; fp32 result matches CPU: True
30-container2 (exit 2):
smoke test: 6234 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 89.3 TFLOPS; fp32 result matches CPU: False
FAIL: GPU matmul does not match CPU
30-venv3 (exit 0):
smoke test: 6323 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 90.8 TFLOPS; fp32 result matches CPU: True
30-container3 (exit 2):
smoke test: 6288 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 90.2 TFLOPS; fp32 result matches CPU: False
FAIL: GPU matmul does not match CPU
30-trial1 (exit 0):
gpu_request private_shm explicit_user loopback omp_threads
False False False True 8
False False True True 8
False True False True 8
False True True True 8
True False False True 8
True False True True 8
True True False True 8
True True True True 8
```

### 🛠 Build: the artefact

Your artefact is the **measurement table** `work/chapters/ch30/results.md`: the two-arm throughput table above filled from your own `throughput/` files (`repeat01`–`repeat03` for each arm, medians, ranges, the ratio, the fp32 flag), a reference column, and below it the eight-row arm specification from `contract/raw.txt`, with each requested condition paired with the observation that would verify it at runtime (marked **(unverified)** until you run that check). Compare with `runs/research/reference/ch30/` (local/historical artifact omitted); do not copy it.

**Done when** this prints `ch30 done` (it fails on a fresh clone; these files exist only after your runs):

```bash
test -f work/chapters/ch30/contract/results.json && test -s work/chapters/ch30/throughput/container_repeat03.txt \
  && grep -q "repeat03" work/chapters/ch30/results.md \
  && grep -Eq "^Prediction score: (hit|near|miss)" work/chapters/ch30/log.md && echo "ch30 done"
```

### 🗣 Speak: explain it out loud

Record two minutes from this skeleton:

- **Claim:** “For a GPU-bound bf16 matmul, the NGC container measured ___ of the venv's throughput; what it changed was ___.”
- **Why:** “A container brings its own user-space libraries but uses the host's ___, so the GPU kernel ___; defaults travel with the image, e.g. ___.”
- **Evidence:** “Three alternated repeats per arm: medians ___ and ___ TFLOPS, ranges ___ and ___; fp32 check ___ in the container.”
- **Caveat:** “One kernel, one shape, about one second each; start-up, I/O and CPU work were not measured.”

**Whiteboard task:** draw the host driver and GPU at the bottom, then two stacks above it (venv: torch + CUDA 13.0 wheel libraries; container: torch + CUDA 13.4 + compat library), with the image's environment variables and the launcher's runtime arguments as separate arrows into the container process; circle the layer your measurement exercised.

**150-word abstract:** write your own from your table. Model (measured references; single historical runs):

We compared a one-second bf16 matrix-multiplication smoke test on the DGX Spark inside NVIDIA's PyTorch 26.09 container and in the project's virtual environment. The container brings CUDA 13.4 user-space libraries on the same host driver and GB10 GPU; the environment uses the CUDA 13.0 PyTorch wheel. Two earlier environment runs measured 90.1 and 87.8 TFLOPS for 2048-sided multiplications; one container run measured 89.4, a ratio of 0.992 to the faster environment run. Throughput therefore showed no detectable container penalty for this GPU-bound kernel. The container's float32 comparison with the CPU failed, however, because the image enables TF32 matrix multiplication by default. Each value is a single run taken at a different time, so differences of a few percent are unresolved. The measurement does not cover start-up, input and output, CPU work or other kernels. Alternated repeats under one lock would test whether the equivalence holds.

**The senior researcher's follow-up question:** “Your container matched the venv within a few percent. So containers are free?” *A good answer says the measurement covered only a GPU-bound kernel, which was expected to match because the driver and hardware are shared; it names where container costs do appear (start-up seconds, image size and pull time, bind-mount I/O, different library defaults such as TF32) and proposes the one measurement that matters for your workload, e.g. a full training step in both arms.* Two more: “Why not claim identical environments from identical image tags?” *Tags can be re-pushed and runtime arguments differ; record the digest and the launch command.* “Would the GPU flag make the dry run a GPU benchmark?” *No; the driver only constructs text.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch30/log.md` with [the log template](../code/research/research_log_template.md): date with timezone; question; your predictions (a) and (b) from the 🧠 block; setup (both commands, the image digest from `docker image inspect --format '{{index .RepoDigests 0}}' nvcr.io/nvidia/pytorch:26.09-py3`, three alternated repeats, GPU idle or not); result (link the six `throughput/` files, `contract/raw.txt` and `results.md`); interpretation; surprise; prediction score; decision; next.

**Score the prediction** on its own line: `Prediction score: hit — ...`, `near — ...` or `miss — ...`. Criterion: **hit** if your ratio (a) is within 0.03 of the measured ratio of medians and (b) was right; **near** if one of the two was right; **miss** if neither. One sentence of reason.

Next-step candidate: time a complete training step (Chapter 32's 10M configuration, ten timed steps) in both arms with the same alternation, two locked minutes per arm; stop if the container needs packages it lacks (§30.7) rather than installing them into the base image. Revisit the whiteboard weekly (`code/research/anki_export.py`); re-score the five skills monthly (`code/research/skills_matrix.md`).

Open questions:

- What proves CUDA work ran on the intended device, and which kernel it was? [Chapter 31](31_cuda_for_pytorch_users.md).
- Does the TF32 default change any result in this book beyond the smoke test's fp32 check? [Chapter 40](40_numerics_and_mixed_precision.md) on numerics.
- Which records (digest, launch command, environment) belong in a public reproduction? [Chapter 50](50_producing_public_work.md).

**Submit for critique:** render the fixed prompt with your files and paste it, with [rubric.md](../code/research/rubric.md), into Claude or Codex ([MENTOR.md](../MENTOR.md)):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch30/log.md ABSTRACT=work/chapters/ch30/abstract.md \
  RESULTS=work/chapters/ch30/results.md RAW=work/chapters/ch30/throughput/container_repeat01.txt \
  > work/chapters/ch30/critique_prompt.txt
```

Keep the critique (model and date) in the log, then three lines: agree; disagree, with evidence; next step.

## ✅ Check yourself

1. Your Spark's driver reports CUDA 13.2 and the 26.09 container ships CUDA 13.4.1 built against driver 615. Why does it run, and what did the container actually do about the gap? *(The rule: same major (13), kernel driver 595.91 ≥ 580, the minimum for CUDA 13.x. What happened: the entrypoint printed "CUDA Forward Compatibility mode ENABLED" and put the image's own 615 user-mode `libcuda` (`/usr/local/cuda/compat/lib.real`) ahead on `LD_LIBRARY_PATH`, so inside the container `nvidia-smi` shows driver 595.91.07 with "CUDA Version: 13.4". Without that, minor-version compatibility would still apply, minus APIs that need a ≥ 615 driver (`cudaErrorCallRequiresNewerDriver`) and PTX-only kernels.)*
2. `docker info` on the Spark shows `Default Runtime: runc` and no `nvidia` runtime. How does `--gpus all` work anyway? *(Through CDI: the toolkit's `nvidia-ctk cdi generate` wrote `/var/run/cdi/nvidia.yaml` listing the 56 device nodes and driver files to inject; Docker ≥ 28 reads CDI specs by default and 29.2+ routes NVIDIA `--gpus` requests through it, and `docker info` lists the discovered `nvidia.com/gpu=all`. The older prestart-hook path is also installed.)*
3. How many bytes of `/dev/shm` does a container get by default, and how many does `--ipc=host` give it on this Spark? *(64 MB by default; with `--ipc=host` the container uses the host's `/dev/shm`, a 61 GiB tmpfs, half of the 121.7 GiB RAM.)*
4. A DataLoader with `num_workers=4` and `prefetch_factor=2` moves batches of $64\times3\times224\times224$ float32. Does it fit in the default shared memory? *(One batch is $64\cdot150{,}528\cdot4 = 38{,}535{,}168$ B = 36.75 MiB; up to 8 in flight = 294 MiB > 64 MiB. No; the worker dies with SIGBUS.)*
5. Why is `docker manifest inspect` safe to run on a machine where pulling is not allowed, and what did it show for `pytorch:26.09-py3`? *(It fetches only the index JSON, no layers. The tag is an OCI index with two manifests, `linux/amd64` (`sha256:f71f…`) and `linux/arm64` (`sha256:307c…`); the Spark pulled the arm64 one, 11.43 GiB compressed, as `platform.machine()` = `aarch64` inside confirmed.)*
6. NGC says the image is "11.43 GB"; the registry says 12,273,449,215 bytes. Reconcile. *($12{,}273{,}449{,}215/2^{30} = 11.43$: NGC reports GiB and labels them GB. Decimal, it is 12.27 GB.)*
7. You ran a training script in the container as root and now, as yourself on the Spark, you cannot edit `runs/exp/ckpt.pt` or add files to `runs/exp/`. What happened and what are the two fixes? *(The file and its directory are owned by uid 0 on the host because the container's root created them on the bind mount. Fix: run with `--user "$(id -u):$(id -g)" -e HOME=/tmp` (the script's `--user`), or `sudo chown -R $USER:$USER` on the Spark.)*
8. Why does the tutorial's Dockerfile write a constraints file before `pip install -r requirements.txt`, and why does it also strip the `torch` lines? *(The constraints pin `torch`/`torchvision`/`numpy` to the versions NVIDIA built into the image, so pip cannot replace them with PyPI wheels and their own CUDA libraries. The `torch` lines in `requirements.txt` point at the CPU wheels used on the x86 authoring machine; stripping them is belt-and-braces.)*

## Sources

Accessed 2026-12-08. The inline links above carry the exact page for each quotation; this list groups them.

**Primary sources**

1. *CUDA Compatibility* (overview, minor-version compatibility, forward compatibility), NVIDIA. <https://docs.nvidia.com/deploy/cuda-compatibility/>, <https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html>, <https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html>. Used in §30.2, §30.13, Check yourself 1. Reopened 2026-12-08; two quotations were corrected to the page's wording.
2. *Docker Engine reference: `dockerd`*, Docker. <https://docs.docker.com/reference/cli/dockerd/>. Used in §30.4 (CDI on by default since 28.3.0; spec directories). Reopened 2026-12-08.
3. *Docker Engine 28 and 29 release notes*, Docker. <https://docs.docker.com/engine/release-notes/28/>, <https://docs.docker.com/engine/release-notes/29/>. Used in §30.4 (28.2.0 CDI lines; 29.0.0 containerd image store; 29.2.0 `--gpus` through CDI). Reopened 2026-12-08.
4. *Running containers* and the *`docker run` reference*, Docker. <https://docs.docker.com/engine/containers/run/>, <https://docs.docker.com/reference/cli/docker/container/run/>. Used in §30.6 (flag table; `/dev/shm` default `64m`), §30.9, §30.13. The first was reopened 2026-12-08.
5. *Specialized Configurations with Docker*, NVIDIA Container Toolkit. <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html>. Used in §30.6 (`NVIDIA_VISIBLE_DEVICES`, `NVIDIA_DRIVER_CAPABILITIES`). Reopened 2026-12-08.
6. *Support for Container Device Interface*, *Installing the NVIDIA Container Toolkit*, *Architecture Overview*, *Troubleshooting*, NVIDIA Container Toolkit. <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html> and the sibling pages linked in §30.4 and §30.13.
7. *Running PyTorch*, NVIDIA deep learning frameworks documentation. <https://docs.nvidia.com/deeplearning/frameworks/pytorch-release-notes/running.html>. Used in §30.6 (`--ipc=host` or `--shm-size`). Reopened 2026-12-08: the page shows no `--ulimit` flags.
8. *PyTorch Release 26.09* and the *Frameworks Support Matrix*, NVIDIA. Links in §30.1 and §30.2.
9. *NVIDIA Container Runtime for Docker* and *Software*, DGX Spark User Guide, NVIDIA. <https://docs.nvidia.com/dgx/dgx-spark/nvidia-container-runtime-for-docker.html>, <https://docs.nvidia.com/dgx/dgx-spark/software.html>. Used in §30.1, §30.4, §30.12, §30.13.
10. *NGC Catalog User Guide*, *NGC User Guide*, *NGC CLI documentation*, and the PyTorch catalog page, NVIDIA. Links in §30.1 and §30.5.
11. *CUDA Programming Guide*, "Compute Capabilities", NVIDIA. <https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html>. Used in §30.2 (the arm64 question). Opened 2026-12-08.
12. *Multi-platform builds*, *Build checks*, *Bind mounts*, *GPU access*, *GPU support in Compose*, *Linux post-installation steps*, Docker. Links in §30.3, §30.4, §30.6, §30.10.
13. PyTorch README, "Docker Image", and *Multiprocessing best practices*, PyTorch. Links in §30.6.
14. *Developing inside a Container*, Visual Studio Code, and the *Dev Container metadata reference*, containers.dev. Links in §30.8.
15. NVIDIA/enroot and NVIDIA/pyxis READMEs; *Apptainer GPU support*; *AI Workbench* introduction; *NVIDIA Sync*. Links in §30.12.
16. Hugging Face Hub, *Manage your cache*. Link in §30.5.

Items 6 and 8–10 and 12–16 were cited by the lesson when it was written (2026-10-06) and were not reopened on 2026-12-08.

**Secondary sources to expand with**

- Open Container Initiative, *Image Format Specification* and *Runtime Specification* (opencontainers.org): the formal definitions of manifest, index, config and runtime behind §30.3 and §30.4.
- Container Device Interface specification (github.com/cncf-tags/container-device-interface): the CDI file format read in §30.4.
- Liz Rice, *Container Security* (O'Reilly, 2020): namespaces, cgroups and why the `docker` group is root-equivalent.
- Nigel Poulton, *Docker Deep Dive*: images, layers, registries and Compose at book length.
- Kurtzer, Sochat and Bauer, "Singularity: Scientific containers for mobility of compute", PLoS ONE 12(5), 2017: the HPC container model behind Apptainer (§30.12).

**Unverified claims**

- §30.6: that NVIDIA framework pages recommend `--ulimit memlock=-1 --ulimit stack=67108864`. The "Running PyTorch" page opened on 2026-12-08 does not show these flags.
- §30.2: the minor-revision binary-compatibility rule, as worded in the older CUDA C++ Programming Guide; that section was not found in the current guide.
- §30.7: the TF32 error measurement table has no surviving transcript (the lesson says so in place).

Previous: [Chapter 29: The NVIDIA development environment on the DGX Spark ←](29_nvidia_dev_environment.md)

Next: [Chapter 31: CUDA for PyTorch users: what the GPU actually does, and writing your own kernels with Triton →](31_cuda_for_pytorch_users.md)
