# Chapter 29: The NVIDIA development environment on the DGX Spark

> **Level:** 201. Assumes Chapters 4 (terminal, venv, pip, PyTorch basics), 27 (SSH, tmux, moving files) and 28 (what the Spark is: GB10, unified memory, driver and CUDA versions).
> **Goal:** Starting from a fresh DGX Spark, end with a reproducible PyTorch-CUDA environment in a project venv, the tutorial installed with its tests passing on the GPU, Jupyter and VS Code attached to that venv, and the habit of diagnosing the usual environment failures from their error messages.
> **Code:** `code/nvidia/setup_spark.sh` (idempotent setup), `code/nvidia/verify_env.py` (versions table + 1-second GPU smoke test), `code/nvidia/determinism_check.py` (two runs, bit for bit), `code/nvidia/requirements-spark.txt` (the exact versions we installed).

Everything marked **[run on the Spark]** was executed over SSH on the reader's machine (`example-gpu-host`, DGX OS, 2026-10-06) and the output is pasted unedited. **[run here]** is the x86 CPU machine the rest of the tutorial was verified on. **[from docs]** is a product fact we did not measure, with its source.

---

### 🧠 Think: the question behind this chapter

Our reproduction question: does a fixed seed establish repeatability for every operation in a run? A common prior treats “same seed” as a complete guarantee. The researcher comparing implementations of [the Transformer](../paper/explainers/attention_is_all_you_need_1706.03762.md) needs to separate sampled inputs from execution order and distinguish a repeated scalar from a repeated model. This operational question belongs to us, not the paper's reported experiments. Determinism is also a systems trade: a deterministic kernel must fix the order of its additions, which can cost time. You will measure both sides in the 🔬 Do block.

Prediction: ____ (write it in your log before continuing): (a) does strict mode make both the scatter result and the tiny GPT's final loss identical across repeats (yes/no for each)? (b) strict-mode scatter time ÷ default scatter time = ___×.

## 29.1 The lay of the land on DGX OS

Before installing anything, look at what is already there. Four commands tell you most of it.

**The operating system.** DGX OS is NVIDIA's customized Ubuntu: "a customized Linux distribution that provides a stable, tested, and supported operating system foundation" with "pre-configured drivers and system settings for NVIDIA hardware" [from docs: [DGX OS, DGX Spark User Guide](https://docs.nvidia.com/dgx/dgx-spark/dgx-os.html)]. Underneath it is plain Ubuntu 24.04 with an NVIDIA kernel:

```bash
cat /etc/os-release | head -4
uname -r        # kernel version
uname -m        # CPU architecture
```

**[run on the Spark]**
```
PRETTY_NAME="Ubuntu 24.04.5 LTS"
NAME="Ubuntu"
VERSION_ID="24.04"
VERSION="24.04.5 LTS (Noble Numbat)"
7.0.0-1019-nvidia
aarch64
```

Three things to read off this. `24.04.5` is an LTS ("long-term support") Ubuntu, so `apt` package names and paths are those of any Ubuntu 24.04 machine. The kernel's `-nvidia` suffix means it is NVIDIA's build, with the GPU driver's kernel modules matched to it; you do not install a driver yourself. And `aarch64` (also called ARM64 or `arm64`) says the CPU is a 64-bit Arm, not the `x86_64` of a typical PC: every binary you install, including every Python wheel, must be built for this architecture. §29.4 is about that.

**The NVIDIA packages.** Everything NVIDIA added arrives as ordinary Debian packages:

```bash
dpkg -l | grep -i nvidia | wc -l
dpkg -l | grep -i nvidia | head -9
```

**[run on the Spark]**
```
142
ii  cuda-nsight-compute-13-0                         13.0.3-1                                                arm64        NVIDIA Nsight Compute
ii  cuda-nsight-systems-13-0                         13.0.3-1                                                arm64        NVIDIA Nsight Systems
ii  cuda-nvtx-13-0                                   13.0.85-1                                               arm64        NVIDIA Tools Extension
ii  dgx-dashboard                                    0.29.2-2                                                arm64        NVIDIA DGX Dashboard
ii  dgx-oobe                                         0.25.1                                                  arm64        NVIDIA DGX OOBE Core Services
ii  dgx-spark-oobe-customize                         0.19.4                                                  arm64        NVIDIA DGX Spark OOBE Customizations
ii  hpc-sdk-repo                                     25.10-2                                                 arm64        NVIDIA HPC SDK repository configuration files
ii  libnvidia-cfg1-595:arm64                         595.91.07-0ubuntu0.24.04.1                              arm64        NVIDIA binary OpenGL/GLX configuration library
ii  libnvidia-common-595                             595.91.07-0ubuntu0.24.04.1                              arm64        Shared files used by the NVIDIA libraries
```

`ii` means installed. The number in the driver packages' names (`595`) is the driver branch; `595.91.07` is the exact driver. The `cuda-*-13-0` packages are pieces of the CUDA **toolkit** 13.0 (the profilers Nsight Compute and Nsight Systems, used in Chapter 32, are among them). Two lines you may also see are `rc  libnvidia-compute-580` and `-590`: `rc` means "removed, config files remain", the trace of two earlier driver branches this machine was updated through.

**Where CUDA lives.**

```bash
ls -la /usr/local/ | grep cuda
ls -la /etc/alternatives/cuda
head -5 /usr/local/cuda/version.json
```

**[run on the Spark]**
```
lrwxrwxrwx  1 root root   22 Feb 24  2026 cuda -> /etc/alternatives/cuda
lrwxrwxrwx  1 root root   25 Feb 24  2026 cuda-13 -> /etc/alternatives/cuda-13
drwxr-xr-x 12 root root 4096 Apr 13 18:31 cuda-13.0
lrwxrwxrwx 1 root root 20 Feb 24  2026 /etc/alternatives/cuda -> /usr/local/cuda-13.0
{
   "cuda" : {
      "name" : "CUDA SDK",
      "version" : "13.0.3"
   },
```

The real directory is `/usr/local/cuda-13.0`. `/usr/local/cuda` is a symlink to it through Debian's "alternatives" system, so that several toolkits can coexist and `/usr/local/cuda` points at the chosen one. NVIDIA's installation guide: "The `/usr/local/cuda` symbolic link points to the location where the CUDA Toolkit was installed. This link allows projects to use the latest CUDA Toolkit without any configuration file update" [from docs: [CUDA Installation Guide for Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)].

**Where `nvcc` is on your PATH.** `nvcc` is the CUDA C++ compiler. It is installed, but whether the toolkit's `bin` directory is on `PATH` depends on the kind of shell (Chapter 27.2 has the measured table). In a one-shot `ssh spark '…'`, the shell this block ran in, it is not:

```bash
which nvcc; echo "exit $?"
echo $PATH
/usr/local/cuda/bin/nvcc --version | tail -2
```

**[run on the Spark]**
```
exit 1
/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin
Cuda compilation tools, release 13.0, V13.0.88
Build cuda_13.0.r13.0/compiler.36424714_0
```

In an interactive `ssh spark` login or a tmux window, `type -a nvcc` prints `nvcc is /usr/local/cuda/bin/nvcc` instead **[run on the Spark]**: DGX OS ships `/etc/profile.d/nv_paths.sh` (`export PATH=/usr/local/cuda/bin:/opt/bin/:$PATH`), and `/etc/profile` runs it in every login shell. One-shots, cron and services do not run it.

You will not need `nvcc` for this tutorial (PyTorch wheels ship their own compiled kernels, and Triton in Chapter 31 compiles without it), but when a package's `pip install` builds a CUDA extension it looks for `nvcc` through `CUDA_HOME` or `PATH`. Logins already have the `PATH` part; none of the shells has `CUDA_HOME`. Add both **for your user only**, not system-wide, and pick the file by which shells must see them. On this Spark, appending to `~/.bashrc` would change nothing for `ssh spark` or tmux, because `~/.bash_profile` exists and does not source `~/.bashrc` (Chapter 27.2). So either put the two lines in `~/.bash_profile`, or first add `[ -f ~/.bashrc ] && . ~/.bashrc` as the last line of `~/.bash_profile` and then use `~/.bashrc`. For a build started from a one-shot `ssh spark '…'` or cron, put them at the top of the build script itself, since no start-up file runs there:

```bash
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
```

This is exactly the installation guide's post-install step ("The `PATH` variable needs to include `export PATH=/usr/local/cuda-13.5/bin${PATH:+:${PATH}}`", with your version in place of 13.5) [from docs: same guide]. We did **not** add it on the Spark, because the author's dotfiles are theirs; the chapter's commands use the full path when they need it.

**The four environment variables that matter.**

| variable | what reads it | on the Spark today **[run on the Spark]** | set it? |
|---|---|---|---|
| `PATH` | the shell, to find `nvcc`, `nsys`, `ncu` | `/usr/local/cuda/bin` first in login shells and tmux (`nv_paths.sh`); not included in one-shots and cron | only in the build script, if a non-login shell builds CUDA extensions |
| `CUDA_HOME` | build tools (`setup.py` of CUDA extensions, Triton) | unset | same |
| `LD_LIBRARY_PATH` | the dynamic loader, for `.so` libraries outside the standard directories | unset | **no** for PyTorch wheels: they bundle their own CUDA libraries and find them by relative path; a stray `LD_LIBRARY_PATH` pointing at the system toolkit is a classic cause of version mismatches (§29.9) |
| `CUDA_VISIBLE_DEVICES` | the CUDA driver, which GPUs a process may see | unset | one GPU here; `CUDA_VISIBLE_DEVICES=""` is a quick way to force a script onto the CPU |

The driver library itself does not need any of these: it lives in the system library path, where the loader finds it without help:

```bash
ldconfig -p | grep -E "libcuda\.so|libnvidia-ml"
lsmod | grep -E "^nvidia"
```

**[run on the Spark]**
```
	libnvidia-ml.so.1 (libc6,AArch64) => /lib/aarch64-linux-gnu/libnvidia-ml.so.1
	libnvidia-ml.so (libc6,AArch64) => /lib/aarch64-linux-gnu/libnvidia-ml.so
	libcuda.so.1 (libc6,AArch64) => /lib/aarch64-linux-gnu/libcuda.so.1
	libcuda.so (libc6,AArch64) => /lib/aarch64-linux-gnu/libcuda.so
nvidia_uvm           1753088  0
nvidia_drm            139264  2
nvidia_modeset       1548288  4 nvidia_drm
nvidia              100200448  41 nvidia_uvm,nvidia_drm,nvidia_modeset
```

`libcuda.so` is the user-space half of the driver; `nvidia` and `nvidia_uvm` (unified virtual memory, the part that lets the GPU share the Spark's memory with the CPU) are the kernel half. `libnvidia-ml.so` (NVML, the management library) is what `nvidia-smi` talks to; PyTorch's `torch.cuda.mem_get_info` goes through the CUDA runtime and `libcuda.so` instead.

---

## 29.2 Driver, toolkit, runtime: three version numbers that are not the same

This confuses everyone once. `nvidia-smi` prints "CUDA Version: 13.2", the toolkit is 13.0, and PyTorch says `torch.version.cuda == '13.0'`. All three are correct and they mean different things.

```bash
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv
nvidia-smi | head -4 | tail -2
```

**[run on the Spark]**
```
name, driver_version, compute_cap, memory.total [MiB]
NVIDIA GB10, 595.91.07, 12.1, [N/A]
| NVIDIA-SMI 595.91.07              Driver Version: 595.91.07      CUDA Version: 13.2     |
```

- **The driver** (`595.91.07`) is the kernel module plus `libcuda.so`. The "CUDA Version: 13.2" next to it is the newest CUDA *driver API* this driver implements: an upper bound on what can run, not something installed.
- **The toolkit** (`13.0.3` in `/usr/local/cuda-13.0`) is the development kit: `nvcc`, headers, the profilers, and a copy of the libraries. You use it when you *compile* CUDA code.
- **The runtime** (`libcudart`, plus cuBLAS, cuDNN, NCCL, ...) is what a compiled application *links against*. A PyTorch wheel carries its own copies, which is why `torch.version.cuda` reports the version the wheel was built with (13.0), whatever the system toolkit is. The runtime does not need to match the toolkit; it does need a driver new enough for it, which within one major version means at least that version's minimum driver (next paragraph).

NVIDIA's compatibility guide states the rule: an application needs "the NVIDIA driver that is compatible with the CUDA Toolkit that was used to build the application itself", and within a major version "minor version compatibility" lets a 13.x runtime run on any driver ≥ 580: the CUDA toolkit release notes' table "CUDA Toolkit and Minimum Required Driver Version for CUDA Minor Version Compatibility" lists `13.x: >= 580` [from docs: [CUDA Compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/), [CUDA Toolkit Release Notes, Table 3](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html)]. Driver 595 ≥ 580, so any CUDA 13.x wheel runs here, and a future 13.3 wheel would too. A CUDA 14 wheel would not until the driver is updated. The error you get when the rule is broken is §29.9's "CUDA driver version is insufficient for CUDA runtime version".

**Compute capability 12.1** is the GPU's *architecture* version (Blackwell, consumer/edge variant; Chapter 28.3), a fourth number independent of the three above. A wheel must contain kernels compiled for it, or a PTX it can JIT-compile; §29.4 checks that.

**DGX OS update policy [from docs].** The DGX Spark User Guide's *OS and Component Update Guide* says "We strongly recommend using the DGX Dashboard for all system updates", and that the manual route (`sudo apt update && sudo apt dist-upgrade`, then `fwupdmgr` for firmware, then reboot) "will work" [from docs: [OS and Component Update Guide](https://docs.nvidia.com/dgx/dgx-spark/os-and-component-update.html)]. What this means for you, the *owner* of the machine (none of it was done in this chapter; we never run `apt` on the Spark):

- Do take the updates the Dashboard offers: they move the driver, kernel and CUDA packages together, tested as a set. The *Known Issues* page: "The CUDA version on your DGX Spark device has been verified to work with your system hardware at the time of software update release" [from docs: [Known Issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html)].
- Do not `apt install` a driver or CUDA package from another repository (the generic Ubuntu `nvidia-driver-*` packages, or a `.run` installer from nvidia.com): the kernel is NVIDIA's own build, and a mismatched driver leaves you without a GPU, or without a desktop, until recovery.
- Do not change the Ubuntu release (`do-release-upgrade`). The update guide does not mention it; DGX OS is tied to its Ubuntu base.
- What you *can* freely change is everything below the system layer: your venvs (this chapter), containers (Chapter 30), and your own files. Keep it that way, and a broken experiment is never a broken machine.

Chapter 28.10 maps these driver, toolkit and runtime layers onto the Spark platform.


---

## 29.3 Python on the Spark: four options, one recommendation

```bash
which python3; python3 --version
ls -la /snap/bin/uv; /snap/bin/uv --version
```

**[run on the Spark]**
```
/usr/bin/python3
Python 3.12.3
lrwxrwxrwx 1 root root 12 Oct  5 15:47 /snap/bin/uv -> astral-uv.uv
uv 0.12.21 (7af826859 2026-09-29 aarch64-unknown-linux-gnu)
```

| option | what it is | aarch64 | verdict |
|---|---|---|---|
| system Python 3.12.3 (`/usr/bin/python3`) | Ubuntu's own interpreter, used by system tools | yes | use as the *base* for venvs; never `pip install` into it (Ubuntu refuses: "externally-managed-environment") |
| `python3 -m venv .venv` + `pip` | the standard library's venv (Chapter 4.2) | yes | works; slower installs than uv, and `pip` resolves indexes differently (§29.4) |
| **`uv`** (`/snap/bin/uv`) | a Rust reimplementation of venv + pip + pip-tools, "10-100x faster than pip" [from docs: [uv](https://docs.astral.sh/uv/)], with a global wheel cache | yes | **recommended**, and what the setup used |
| conda / Miniforge | its own package manager and its own Python builds; `conda-forge` has aarch64 builds ("Miniforge3-Linux-aarch64.sh" is provided) [from docs: [Miniforge README](https://github.com/conda-forge/miniforge)] | yes | fine if you already live in conda; PyTorch's CUDA 13 builds are distributed as wheels, so you would `pip install` inside conda anyway, gaining little |

**A paragraph on snaps,** since `uv` is one. A snap is "a bundle of an app and its dependencies that works without modification across Linux distributions", installed by `snap install`, kept up to date automatically by the `snapd` background service, and placed under `/snap/<name>/` with a launcher symlink in `/snap/bin` [from docs: [snapcraft.io/about](https://snapcraft.io/about)]. Most snaps run sandboxed; `astral-uv` is installed in *classic* confinement (`snap list` shows `classic` in its Notes column **[run on the Spark]**), which means it can see your whole home directory, as a package manager must. Two consequences: `/snap/bin` must be on `PATH` (on DGX OS it is, through `/etc/environment`, which PAM applies to every SSH session, including a bare `ssh spark 'uv ...'`; other launchers such as cron set their own `PATH`, which is why `setup_spark.sh` adds it), and the snap updates itself, so `uv --version` may change under you. If you prefer control, `curl -LsSf https://astral.sh/uv/install.sh | sh` installs uv into `~/.local/bin` without sudo and without auto-updates.

**Why uv's cache matters here.** `uv` keeps every downloaded wheel unpacked in `~/.cache/uv` and *hard-links* files from there into each venv, so a second venv with the same torch costs seconds and almost no disk; "For best performance, locate the cache directory on the same file system as the Python environment uv is operating on" [from docs: [uv cache](https://docs.astral.sh/uv/concepts/cache/)]. On the Spark both are on the one 3.7 TB NVMe, so this just works. The cache is also why `du` of the cache alone looks large (§29.9).

---

## 29.4 The install, exactly as it was done

The environment this chapter (and Chapters 30–33) runs in was created on 2026-10-06 by a short script (25 lines, most of them a Python check), `~/file.transformer/spark_setup.sh`, whose log we have. `code/nvidia/setup_spark.sh` is its cleaned-up, re-runnable version (§29.5). Here is what it did and what each line means.

**Step 1: the venv.**

```bash
cd ~/file.transformer
uv venv .venv --python 3.12 --seed
```

`--python 3.12` asks for a 3.12 interpreter; uv found the system one (`.venv/pyvenv.cfg` records `home = /usr/bin`, `version_info = 3.12.3`, `uv = 0.12.21` **[run on the Spark]**). `--seed` installs `pip` into the venv (plus `setuptools` and `wheel` for Pythons older than 3.12; here `setuptools` arrived later as a torch dependency), which plain `uv venv` skips; we want `python -m pip` available for `pip debug` and `pip download` below.

**Step 2: PyTorch from the CUDA 13 index.**

```bash
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

**[run on the Spark, from `spark_setup.log`]** (abridged: the 32 packages it resolved, with the sizes it downloaded)
```
Resolved 32 packages in 957ms
Downloading triton (214.8MiB)
Downloading torch (433.0MiB)
Downloading nvidia-cublas (517.7MiB)
Downloading nvidia-cudnn-cu13 (620.8MiB)
Downloading nvidia-nccl-cu13 (206.0MiB)
Downloading nvidia-cusparselt-cu13 (210.8MiB)
Downloading nvidia-cufft (204.1MiB)
Downloading nvidia-cusolver (213.1MiB)
...
Prepared 32 packages in 29.65s
Installed 32 packages in 121ms
 + cuda-bindings==13.3.1
 + cuda-toolkit==13.0.3.0
 + numpy==2.5.2
 + nvidia-cublas==13.1.1.3
 + nvidia-cuda-runtime==13.0.96
 + nvidia-cudnn-cu13==9.24.0.43
 + nvidia-nccl-cu13==2.30.7
 + torch==2.14.1+cu130
 + torchvision==0.29.1+cu130
 + triton==3.8.0
```

Read it line by line:

- `--index-url` **replaces** PyPI for this command. uv's resolver uses a "first-index" strategy: "it will limit its candidate versions to those present in the first index that contains the package" [from docs: [uv pip compatibility](https://docs.astral.sh/uv/pip/compatibility/)]. With only the cu130 index given, a CPU wheel from PyPI cannot sneak in. (pip "will combine the candidate versions from all indexes", so with `--extra-index-url` pip may pick PyPI's newer CPU build; that is the trap behind `device: cpu` on a GPU machine.)
- **`torch==2.14.1+cu130`**: no version was asked for, so uv took the newest wheel the index had for `cp312` on `linux_aarch64`. The `+cu130` local-version suffix is how PyTorch names the CUDA 13.0 build (`+cpu` is the CPU build you have on the x86 machine). The index has had Linux aarch64 CUDA wheels since PyTorch 2.9 ("Enablement of Linux aarch64 binary wheel builds across all supported CUDA versions", "Enable CUDA 12.6, 12.8 and 13.0 support for Linux ARM64 CD builds") [from docs: [PyTorch 2.9.0 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.9.0)]; that is the fact Chapter 22.1 marked (unverified), now verified.
- The `nvidia-*` packages are the **runtime** of §29.2, as wheels: cuBLAS 13.1, cuDNN 9.24, NCCL 2.30, cuSPARSELt, cuFFT, cuSOLVER... about 2.3 GB of them, all private to this venv. Nothing from `/usr/local/cuda-13.0` is used at run time.
- `triton==3.8.0` is the JIT compiler behind `torch.compile` on GPUs (and Chapter 31's kernels); it ships as an aarch64 wheel too.
- 30 seconds to download about 3 GB (the `Downloading` lines sum to 3,026 MiB), 121 ms to install: that is the hard-link trick of §29.3.

**Wheel tags: how pip and uv know a wheel fits.** Every wheel's filename ends in `{python}-{abi}-{platform}`; the installer accepts a wheel only if all three match a tag it supports [from docs: [Platform compatibility tags](https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/)]. The torch wheel's own metadata says which it is:

```bash
cat .venv/lib/python3.12/site-packages/torch-2.14.1+cu130.dist-info/WHEEL
.venv/bin/python -m pip debug --verbose | grep -c aarch64
.venv/bin/python -m pip debug --verbose | grep aarch64 | head -3
```

**[run on the Spark]**
```
Wheel-Version: 1.0
Generator: scikit-build-core 1.1.0
Root-Is-Purelib: false
Tag: cp312-cp312-manylinux_2_28_aarch64
675
  cp312-cp312-manylinux_2_39_aarch64
  cp312-cp312-manylinux_2_38_aarch64
  cp312-cp312-manylinux_2_37_aarch64
```

`cp312-cp312`: CPython 3.12, its ABI. `manylinux_2_28_aarch64`: compiled for Arm Linux against glibc ≥ 2.28 ("`manylinux_2_24_xxx` should work on any distro using glibc 2.24+" [from docs: same spec]); the Spark's glibc is 2.39 (`verify_env.py` prints it in the `os` line), so it fits. `pip debug` lists the 675 tags this interpreter accepts, from `manylinux_2_39_aarch64` down to `manylinux_2_17_aarch64` and `linux_aarch64`, plus the `py3-none-any` tags of pure-Python wheels. A wheel tagged `x86_64` is not in that list, and that is the whole aarch64 story: a package you want either has an `aarch64` (or `any`) wheel on the index, or it has a source distribution you must compile, or you cannot install it.

**Which popular packages have Arm wheels?** We asked PyPI directly, with `pip download --only-binary=:all:` (download a wheel, refuse to build from source, install nothing), from `~/file.transformer/work/chapters/ch29`:

```bash
for p in flash-attn xformers onnxruntime-gpu vllm bitsandbytes deepspeed tensorrt sentencepiece; do
  echo "=== $p"; .venv/bin/python -m pip download --no-deps --only-binary=:all: --dest wheels "$p" 2>&1 | tail -2
done
```

**[run on the Spark]** (one line per package; (unverified: neither this transcript nor the `wheels/` directory survives in `runs/ch29/`))
```
=== flash-attn       ERROR: No matching distribution found for flash-attn
=== xformers         Saved ./wheels/xformers-0.0.35.dev1146-py3-none-any.whl
=== onnxruntime-gpu  Saved ./wheels/onnxruntime_gpu-1.30.0-cp312-cp312-manylinux_2_34_aarch64.whl
=== vllm             Saved ./wheels/vllm-0.31.0-cp38-abi3-manylinux_2_28_aarch64.whl
=== bitsandbytes     Saved ./wheels/bitsandbytes-0.50.2-py3-none-manylinux_2_24_aarch64.whl
=== deepspeed        Saved ./wheels/deepspeed-0.3.1.dev5-py3-none-any.whl
=== tensorrt         ERROR: No matching distribution found for tensorrt
=== sentencepiece    Saved ./wheels/sentencepiece-0.2.2-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl
```

Read with care: a wheel downloaded is not a package that works. `flash-attn` has **no** wheel for this platform (PyPI only has a source distribution, which needs `nvcc`, CUDA headers and an hour of compiling; and the sm_121 GPU is not in its supported list, so expect trouble). `tensorrt` on PyPI is a stub for an x86 index (unverified: we only observed that no aarch64 wheel matched) (the real packages come from NVIDIA's own index or NGC containers, Chapter 33). `xformers` and `deepspeed` gave us tiny `py3-none-any` wheels, which means pip fell back to a *very old* pure-Python version (`deepspeed-0.3.1`, from 2020): the current versions are source-only for aarch64, and `--only-binary` quietly selected an ancient one. That is a trap in itself: always read the version in the filename. `vllm`, `onnxruntime-gpu` and `bitsandbytes` ship real aarch64 wheels (whether `vllm`'s wheel supports a 12.1 GPU is a Chapter 33 question; the recorded deployment uses NVIDIA's container). The reliable rule on an Arm GPU box: **PyTorch and its ecosystem from the PyTorch index, NVIDIA's libraries from `pypi.nvidia.com` or containers, and check the filename of anything else.**

**Step 3: the tutorial's requirements.**

```bash
uv pip install --python .venv/bin/python numpy matplotlib pytest transformers sentencepiece sacremoses datasets sacrebleu
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

**[run on the Spark, from `spark_setup.log`]** (abridged)
```
Resolved 62 packages in 437ms
Installed 57 packages in 36ms
 + datasets==5.1.0
 + matplotlib==3.11.2
 + pytest==9.1.1
 + sacrebleu==2.6.0
 + sacremoses==0.2.0
 + sentencepiece==0.2.2
 + transformers==5.18.0
```

This is `requirements.txt` without its `torch>=2.1` and `torchvision>=0.20` lines. §29.5's script instead installs `requirements.txt` itself, and relies on the fact that uv does not touch an already-satisfied requirement unless you pass `-U`: torch 2.14.1+cu130 satisfies `torch>=2.1`, so PyPI is never consulted for it. The dry-run in §29.5 proves it.

**Step 4: verify.** The setup script's own check **[run on the Spark, from `spark_setup.log`]**:

```
torch 2.14.1+cu130 | torchvision 0.29.1+cu130 | numpy 2.5.2 | transformers 5.18.0
cuda available: True | cuda 13.0 | cudnn 92400
device: NVIDIA GB10 | SMs 48 | total_memory GB 121.7 | capability 12 1
bf16 4096^3 matmul: 27.47 ms = 5.0 TFLOPS
```

(That last number is wrong by a factor of 18, and it is a lesson: the script timed the matmul **without a warm-up**, so the 27 ms includes loading cuBLAS and the kernel. `verify_env.py` below warms up first and measures 90 TFLOPS. Chapter 22.1's "time from the second step onward" is not optional.)

The five checks you should be able to recite, and their answers today:

```python
import torch, triton
torch.cuda.is_available()           # True: the driver is reachable and a device exists
torch.version.cuda                  # '13.0': the runtime the wheel was built with (not the driver's 13.2)
torch.backends.cudnn.version()      # 92400 = cuDNN 9.24.0
torch.cuda.nccl.version()           # (2, 30, 7)
triton.__version__                  # '3.8.0'
torch.cuda.get_device_capability(0) # (12, 1)
torch.cuda.get_arch_list()          # ['sm_80', 'sm_90', 'sm_100', 'sm_110', 'sm_120']
```

**[run on the Spark]**
```
torch 2.14.1+cu130 cuda 13.0 cudnn 92400 nccl (2, 30, 7) triton 3.8.0
cuda available True NVIDIA GB10 (12, 1) ['sm_80', 'sm_90', 'sm_100', 'sm_110', 'sm_120']
```

The arch list is the important one and the subtle one. The wheel carries compiled kernels ("SASS") for `sm_80` (A100), `sm_90` (H100), `sm_100` (B200), `sm_110`, and `sm_120`, and the GB10 is `sm_121`. There is no `sm_121` entry; the kernels run because `sm_120` and `sm_121` are the same architecture family and the 12.0 binaries are compatible with 12.1 **(a common interpretation; we observed only that every test and training run in §29.6 works)**. A wheel whose list stopped at `sm_90` would fail with §29.9's "no kernel image is available for execution on the device".

**Pinning.** The install took "the newest", which is right for a fresh start and wrong for reproducing a result six months later. Pin by version; the index keeps old wheels:

```bash
uv pip install --python .venv/bin/python --dry-run "torch==2.9.1" --index-url https://download.pytorch.org/whl/cu130 | tail -6
```

**[run on the Spark]**
```
 - nvidia-nvtx==13.0.85
 + nvidia-nvtx==13.0.39
 - torch==2.14.1+cu130
 + torch==2.9.1+cu130
 - triton==3.8.0
 + triton==3.5.1
```

`--dry-run` resolves and prints what it *would* change (`-` remove, `+` add) and changes nothing; 2.9.1, from the first aarch64 CUDA-13 series (2.9.0 is also on the index), is still there, with the matching older Triton and NVIDIA libraries. The complete, exact state of the venv is one command away, and we saved it into the repository as `code/nvidia/requirements-spark.txt`. The two commands below are the author's; do not repeat them as written, because the redirect would overwrite that tracked file with your venv's state (the version for you follows the output):

```bash
uv pip freeze --python .venv/bin/python > code/nvidia/requirements-spark.txt
wc -l code/nvidia/requirements-spark.txt; grep -E "^(torch|torchvision|triton|nvidia-cudnn-cu13|nvidia-nccl-cu13|jupyterlab)==" code/nvidia/requirements-spark.txt
```

**[run on the Spark]** (the freeze in the morning, right after the install, had 90 lines; by the time §29.5's script wrote the saved file, this chapter's JupyterLab and the other Part III chapters' packages had joined it)
```
165 code/nvidia/requirements-spark.txt
jupyterlab==4.6.4
nvidia-cudnn-cu13==9.24.0.43
nvidia-nccl-cu13==2.30.7
torch==2.14.1+cu130
torchvision==0.29.1+cu130
triton==3.8.0
```

Your own freeze goes in your lesson folder, and `diff` shows how your venv differs from the author's:

```bash
mkdir -p work/chapters/ch29
uv pip freeze --python .venv/bin/python > work/chapters/ch29/requirements-spark.txt
diff code/nvidia/requirements-spark.txt work/chapters/ch29/requirements-spark.txt
```

To rebuild this exact environment on another Spark: `uv venv .venv --python 3.12 --seed && uv pip install --python .venv/bin/python -r code/nvidia/requirements-spark.txt --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match`. (The `+cu130` versions exist only on that index, hence the extra index. uv normally takes each package only from the first index that has it, and the PyTorch index also carries older copies of common packages such as `certifi`, so the pinned PyPI versions would not be found; `--index-strategy unsafe-best-match` lets uv take each pin from whichever index has it.) A freeze is a snapshot of a venv, not a wish list: it pins packages you did not ask for, which is exactly what makes it reproducible and exactly why you regenerate it after every deliberate change.

When no aarch64 wheel exists, Chapter 30.1–30.3 explains the NGC container fallback.


---

## 29.5 `setup_spark.sh`: the same install, re-runnable

A setup script you can only run once is a trap: the day you need it again (new machine, broken venv, a colleague) it has to work. `code/nvidia/setup_spark.sh` is the §29.4 install made **idempotent**: running it on an already-set-up project changes nothing, and running it on an empty one does the whole install. The rules it follows:

1. `set -euo pipefail` at the top: stop at the first failing command, treat unset variables as errors, and do not let a pipeline hide a failure.
2. `cd` to the project root computed from the script's own location, so it works from any directory.
3. Find `uv` on `/snap/bin` or `~/.local/bin`, and print how to install it if missing (no sudo required).
4. **Never recreate an existing `.venv`.** `uv venv` on an existing directory would either refuse or, with `--clear`, wipe it. The script only creates when `.venv/bin/python` is missing.
5. Install torch/torchvision from the CUDA index (newest, or `--torch 2.9.1` to pin), then `-r requirements.txt` from PyPI. Both are no-ops when satisfied.
6. Verify with `verify_env.py`, and optionally `--freeze FILE` the result.
7. `--dry-run` passes `--dry-run` to every `uv pip install`, so you see the resolution without any change.

```bash
bash -n code/nvidia/setup_spark.sh && echo syntax ok     # [run here]: syntax ok
bash code/nvidia/setup_spark.sh --dry-run
```

**[run on the Spark]** (on the existing venv)
```
== project: /home/learner/file.transformer
== uv: /snap/bin/uv (uv 0.12.21 (7af826859 2026-09-29 aarch64-unknown-linux-gnu))
== .venv exists: Python 3.12.3 (kept)
== PyTorch from https://download.pytorch.org/whl/cu130 (torch, newest)
+ uv pip install --python .venv/bin/python --dry-run torch torchvision --index-url https://download.pytorch.org/whl/cu130
Resolved 32 packages in 471ms
Would uninstall 1 package
Would install 1 package
 ~ nvidia-cusparselt-cu13==0.8.1
== tutorial requirements (PyPI)
+ uv pip install --python .venv/bin/python --dry-run -r requirements.txt
Resolved 89 packages in 219ms
Would uninstall 1 package
Would install 1 package
 ~ nvidia-cusparselt-cu13==0.8.1
== dry run: nothing was installed
```

Two things to notice. First, `-r requirements.txt` resolved 89 packages and would change *nothing about torch*: the CUDA build stays, as promised. Second, the one `~` line, uv's symbol for "reinstall the same version". Then the real run, with the GPU lock held for the verify step:

```bash
flock .gpu.lock bash code/nvidia/setup_spark.sh --freeze code/nvidia/requirements-spark.txt
```

**[run on the Spark]** (the author's run, which refreshed the tracked file; yours should use `--freeze work/chapters/ch29/requirements-spark.txt`, after `mkdir -p work/chapters/ch29`. The verify table is identical to §29.6's and omitted)
```
== .venv exists: Python 3.12.3 (kept)
== PyTorch from https://download.pytorch.org/whl/cu130 (torch, newest)
+ uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu130
Resolved 32 packages in 595ms
Uninstalled 1 package in 1ms
Installed 1 package in 3ms
 ~ nvidia-cusparselt-cu13==0.8.1
== tutorial requirements (PyPI)
+ uv pip install --python .venv/bin/python -r requirements.txt
Resolved 89 packages in 182ms
Uninstalled 1 package in 0.83ms
Installed 1 package in 2ms
 ~ nvidia-cusparselt-cu13==0.8.1
== verify
...
smoke test: 6147 bf16 2048^3 matmuls in ~1 s, 0.20 ms each = 87.8 TFLOPS; fp32 result matches CPU: True
== wrote 165 pinned packages to code/nvidia/requirements-spark.txt
== done. Activate with: source /home/learner/file.transformer/.venv/bin/activate
```

Upgrade-safe: torch, torchvision and every other package except the one `~` line were left alone, and the GPU still works. But the `~` line is back in both steps, and a second `--dry-run` afterwards **[run on the Spark]** still predicts it. So this is not the one-time fix we first assumed, and it is worth understanding, because it is the kind of thing that makes people distrust their tools. We asked uv (`-v`) and it said `Platform tags mismatch for installed nvidia-cusparselt-cu13==0.8.1`. Then we looked at the wheel itself:

```bash
grep Tag .venv/lib/python3.12/site-packages/nvidia_cusparselt_cu13-0.8.1.dist-info/WHEEL
curl -s https://pypi.org/simple/nvidia-cusparselt-cu13/ | grep -o "nvidia_cusparselt_cu13-0.8.1[^\"#]*" | sort -u | head -1
```

**[run on the Spark]**
```
Tag: py3-none-manylinux2014_sbsa
nvidia_cusparselt_cu13-0.8.1-py3-none-manylinux2014_aarch64.whl
```

The wheel's **filename** says `manylinux2014_aarch64`, a tag pip and uv accept. The `WHEEL` metadata file **inside** it says `manylinux2014_sbsa` ("server base system architecture", NVIDIA's own name for Arm servers), which is not one of the 675 tags this interpreter supports. Installers choose wheels by filename, so it installs; uv additionally checks the *installed* package's recorded tag against the environment when deciding whether a requirement is satisfied, finds `sbsa`, concludes "not a wheel I would have installed", and reinstalls it (from its cache, 3 ms, the same bytes). Both copies in `~/.cache/uv` carry the same internal tag, and both PyPI and NVIDIA's index serve this one file, so there is no "right" wheel to switch to. `pip install --dry-run torch torchvision --index-url .../cu130` reports every requirement as `Requirement already satisfied` **[run on the Spark]**: pip never looks at the installed tag. Verdict: a packaging defect in that one NVIDIA wheel, a harmless 3 ms side effect in uv, and nothing you should "fix" by pinning or by hand. We left it in the script's output rather than suppress it, so that you recognize it when you see it.

---
## 29.6 Running the tutorial on the Spark

The environment is only proven by the tutorial's own code. First bring the Spark's copy of the repository up to date: from the laptop, `code/nvidia/sync.sh --dry-run`, then `code/nvidia/sync.sh` (Chapter 27.5); a stale mirror fails in confusing ways (tests that import files the Spark does not have yet). Then work on the Spark, in `~/file.transformer`. Everything below is **[run on the Spark]** inside `flock .gpu.lock` with the venv's own interpreter, `.venv/bin/python`, exactly as the commands are written (one GPU job at a time; the `WALL` times were measured around `flock`, so they include any wait for the lock).

**The versions table and smoke test** (`code/nvidia/verify_env.py`; it exits 0 on a machine without a GPU and prints `no CUDA device: skipping smoke test`, which is what it does on the x86 machine **[run here]**):

```bash
flock .gpu.lock timeout 300 .venv/bin/python code/nvidia/verify_env.py
```

```
python                        3.12.3
python_exe                    /home/learner/file.transformer/.venv/bin/python
machine                       aarch64
os                            Linux-7.0.0-1019-nvidia-aarch64-with-glibc2.39
numpy                         2.5.2
torch                         2.14.1+cu130
torchvision                   0.29.1+cu130
triton                        3.8.0
transformers                  5.18.0
driver (nvidia-smi)           595.91.07
cuda driver API (nvidia-smi)  13.2
torch.version.cuda            13.0
cudnn                         92400
cuda available                True
gpu                           NVIDIA GB10
capability                    12.1
SMs                           48
total_memory GiB              121.7
arch list in wheel            sm_80 sm_90 sm_100 sm_110 sm_120
nccl                          2.30.7
smoke test: 6279 bf16 2048^3 matmuls in ~1 s, 0.19 ms each = 90.1 TFLOPS; fp32 result matches CPU: True
```

The smoke test multiplies two $2048\times2048$ bf16 matrices as many times as fit in one second after a warm-up ($2n^3 = 1.7\cdot10^{10}$ FLOP each), and checks a 64-row slice of the fp32 product against the CPU with `torch.allclose(rtol=1e-3, atol=1e-2)`. 90 TFLOPS is this earlier 2048³ smoke result; the canonical large-GEMM figure is 98 TFLOPS at 8192³, Chapter 28 §28.8; the second run in §29.5 gave 87.8, so expect a few percent of noise. Read it as a measurement with a threshold, not a pass/fail light: the question it answers is "is this environment using the GPU's fast path?", and two runs at 87.8 and 90.1 rule out a CPU fallback or a broken CUDA install (either would be orders of magnitude slower). They do not rule out a hot or shared GPU running a few percent slow, and a single 1-second run cannot detect that.

**The test suite.**

```bash
flock .gpu.lock timeout 600 .venv/bin/python -m pytest code/nvidia -q     # this Part's scripts and environment
flock .gpu.lock timeout 600 .venv/bin/python -m pytest code/ -q           # everything; a few minutes
```

There is no fixed expected count: the suite grows with the repository (228 tests when this chapter was written, about 1,700 by walkthrough 3), so read the summary line rather than matching a number. An `error ... during collection` that names a missing `tutorial/...` or `code/...` file means the Spark's copy is stale: sync again. Failures in the tests for the chapter you are working on are yours to investigate. While the repository is being edited, failures elsewhere can come from the repository's state rather than your environment: run the same test file on the laptop, and if it fails there too, it is not the Spark. Some tests are explicitly CPU-pinned and do not automatically select CUDA (Chapters 22 and 32).

**The Chapter 19 lab, on the GPU.**

```bash
flock .gpu.lock timeout 300 .venv/bin/python code/lab_gpt/train_gpt.py --out work/chapters/ch29/gpt_run/ckpt
```

(The author ran it as `cd runs/ch29/gpt_run && python ../../../code/lab_gpt/train_gpt.py --out ckpt`; the printout does not depend on the directory, and the form above keeps your checkpoints out of the author's `runs/ch29/` and works from any directory depth.)

```
device: cuda
39,652 characters, vocab 104; train 35,686 / val 3,966 tokens
model: 1,120,896 parameters; 4,096 tokens per step
 step   train     val       lr   time
   50   3.058   3.141 5.00e-04     1s  *best
  100   2.385   2.655 1.00e-03     2s  *best
  150   1.880   2.416 8.73e-04     2s  *best
  200   1.331   2.289 5.57e-04     3s  *best
  250   1.219   2.289 2.37e-04     4s  *best
  300   1.032   2.338 1.00e-04     5s
best val loss 2.289 (perplexity 9.9) at step 250
```

`device: cuda` with no flag: the script's `--device auto` found the GPU and turned on bf16 autocast (Chapter 19 Step 9). 300 steps in 5 s, i.e. about $300\times4096/5 \approx 250$K tokens/s, against 26 s **[run here]** on 4 CPU threads (Chapter 19 printed 16 s on a quieter day). The best validation loss is **2.289 vs the chapter's 2.277**: the same recipe, the same data split, a different number in the third decimal. Steps 50 and 100 agree to three decimals (3.058/3.141, 2.385/2.655 vs 2.384/2.655), then the runs drift apart. That is Chapter 22.1's prediction, now observed: the GPU sums in a different order, bf16 autocast rounds differently, and over 300 steps those last-bit differences compound into a visibly different (not worse) model. §29.8 shows how far "the same" can be pushed.

**The two Part I scripts, on the GPU** (both print `device: cuda` with no flag):

```bash
flock .gpu.lock timeout 300 .venv/bin/python code/02_train_reverse_task.py
flock .gpu.lock timeout 300 .venv/bin/python code/03_train_tiny_gpt.py --steps 300
```

```
device: cuda
model: 234,304 parameters
step   250  loss 1.190  lr 3.92e-03  exact-match  41.8%  (3s)
step  2500  loss 0.601  lr 2.50e-03  exact-match 100.0%  (21s)
```
```
device: cuda
model: 806,656 parameters
step     1  train 7.380  val 8.158  (perplexity 3490.0)  0s  *best
step   100  train 2.672  val 2.839  (perplexity  17.1)  1s  *best
step   200  train 2.506  val 2.794  (perplexity  16.3)  3s  *best
step   300  train 2.483  val 2.792  (perplexity  16.3)  4s  *best
restored best checkpoint: val loss 2.792
```

**Chapter 22's device-agnostic script.**

```bash
flock .gpu.lock timeout 300 .venv/bin/python code/train_gpu.py --steps 50
```

```
cuda: _CudaDeviceProperties(name='NVIDIA GB10', major=12, minor=1, total_memory=124608MB, multi_processor_count=48, uuid=406acb4e-ef50-eaf1-1eac-b139b367dbee, pci_bus_id=1, pci_device_id=0, pci_domain_id=15, L2_cache_size=24MB)
world 1, device cuda:0, matmul dtype bfloat16 (autocast), single process; 1,120,896 params; 2,048 tokens/step (1 ranks x 16 x 128 x accum 1)
step    10 loss 3.6818 lr 1.00e-03 |g|  1.684    0.6s     37016 tok/s   0.29 TFLOPS achieved
step    20 loss 3.1527 lr 8.92e-04 |g|  1.282    0.7s     60842 tok/s   0.48 TFLOPS achieved
step    30 loss 3.0437 lr 5.85e-04 |g|  1.096    0.8s     77430 tok/s   0.61 TFLOPS achieved
step    40 loss 2.8427 lr 2.58e-04 |g|  0.783    0.9s     89665 tok/s   0.71 TFLOPS achieved
step    50 loss 2.8804 lr 1.01e-04 |g|  0.616    1.0s     99135 tok/s   0.78 TFLOPS achieved
```

Read the `tok/s` column: it climbs from 37K to 99K because the cumulative average still includes the slow first steps (context creation, kernel loading). The steady-state rate is higher, and 0.78 TFLOPS "achieved" against the 90 TFLOPS the smoke test measured is under 1 % utilization: Chapter 22.5's "overhead-bound" prediction for the 1.1M model, in numbers. The loss at step 50, 2.8804, is within 0.001 of the CPU run's 2.8810 **[run on the Spark vs run here]**.

**CPU (chapter) vs Spark GPU.** The CPU columns are measured on the x86 machine.

| script | CPU, chapter text | CPU **[run here]** (4 threads) | Spark GPU **[run on the Spark]** |
|---|---|---|---|
| `lab_gpt/train_gpt.py` (300 steps) | 16 s, best val 2.277 (Ch. 19) | 27.5 s wall, best val 2.277 | 70 s wall, about 60 s of it waiting for the GPU lock, **5 s** of training, best val **2.289** |
| `02_train_reverse_task.py` (2500 steps) | 34 s to step 2500, exact-match 99.6 % (Ch. 10.10) | 50.6 s wall, loss 0.601, exact-match 100 % | **21 s** to step 2500, loss 0.601, exact-match 100 % (235 s wall: the lock wait is included in this one) |
| `03_train_tiny_gpt.py --steps 300` | (Ch. 10.10 runs 1000 steps: best val 2.431 at step 900) | 68.8 s wall, best val 2.791 at step 200 | **4 s** of training (33 s wall), best val 2.792 at step 300 |
| `train_gpu.py --steps 50` | 9.0 s, 22,763 tok/s, loss 2.8348 (Ch. 22.9, batch 32) | 5.6 s wall, 25,587 tok/s, loss 2.8810 (default batch 16) | **1.0 s**, 99,135 tok/s (cumulative), loss 2.8804 (batch 16, bf16 autocast) |

Why the numbers differ, in three layers. **Wall time**: the GPU runs are dominated by fixed costs at this model size (CUDA context creation and kernel loading take about a second; `train_gpt.py`'s 70 s wall against 5 s of training is mostly waiting for the GPU lock: the §29.5 setup run held it until 11:22:28 and this run finished at 11:22:39 (`runs/ch29/progress.log` on the Spark, a file this repository does not track; both checkpoints are stamped 11:22), so the process itself took about 10 s, the other 5 s being start-up, validation passes, checkpoint writes and the sampling at the end). Chapter 22.5 predicted exactly this for the 1.1M model: "overhead-bound". **Losses**: fp32 on the CPU vs bf16 autocast on the GPU, different summation order in cuBLAS, nondeterministic kernels; differences in the third decimal after a few hundred steps are expected and not a bug. **CPU-vs-CPU**: our x86 run of `02_train_reverse_task.py` printed loss 1.091 at step 250 where Chapter 10 printed 1.062; that run was on a different torch version, and the CPU is also not bit-stable across versions. The invariant to check is not the digits but the behaviour: exact-match reaches ~100 %, the GPT's validation loss bottoms near 2.28–2.29 at step 250 and rises after (overfitting), and the attention printout is the anti-diagonal.

---

## 29.7 Jupyter and the IDE, attached to the venv

The rule is the same for every tool: **the kernel or interpreter must be the venv's `python`**, otherwise `import torch` gives you a different torch (or none), and `device: cpu` on a GPU machine is the usual symptom. SSH itself, tunnels for Jupyter's port, and tmux are Chapter 27.5–27.7; here is only the venv side.

**JupyterLab, installed into the venv with uv:**

```bash
uv pip install --python .venv/bin/python jupyterlab ipykernel
```

**[run on the Spark]**
```
Checked 2 packages in 6ms
```

That is uv's way of saying both were already installed: another chapter's work had put JupyterLab into this venv earlier the same day (`uv pip show jupyterlab ipykernel` reports jupyterlab 4.6.4 and ipykernel 7.4.0 **[run on the Spark]**). Had they been missing, this line would read `Installed N packages` with the list; either way the command is safe to repeat, which is the property that lets `setup_spark.sh` be re-run.

**Register the venv as a named kernel.** Jupyter finds kernels through *kernelspec* directories: per user in `~/.local/share/jupyter/kernels`, per environment in `{sys.prefix}/share/jupyter/kernels`, and system-wide in `/usr/local/share/jupyter/kernels`; "the user location takes priority over the system locations" [from docs: [Jupyter kernelspecs](https://jupyter-client.readthedocs.io/en/stable/kernels.html)]. `ipykernel install` writes one:

```bash
.venv/bin/python -m ipykernel install --user --name tutorial --display-name "Python (file.transformer .venv)"
```

`--user` puts it in `~/.local/share/jupyter/kernels/tutorial/`, visible to *any* Jupyter you start, including one from another venv or from VS Code. We used `--sys-prefix` instead on the Spark (it writes into `.venv/share/jupyter/kernels/`, keeping everything inside the project directory, the rule for this chapter's runs); it is only visible to the Jupyter installed in the same venv, which is the one we just installed.

```bash
.venv/bin/python -m ipykernel install --sys-prefix --name tutorial --display-name "Python (file.transformer .venv)"
.venv/bin/jupyter kernelspec list
cat .venv/share/jupyter/kernels/tutorial/kernel.json | head -4
```

**[run on the Spark]**
```
Installed kernelspec tutorial in /home/learner/file.transformer/.venv/share/jupyter/kernels/tutorial
Available kernels:
  python3     /home/learner/file.transformer/.venv/share/jupyter/kernels/python3
  tutorial    /home/learner/file.transformer/.venv/share/jupyter/kernels/tutorial
{
 "argv": [
  "/home/learner/file.transformer/.venv/bin/python",
  "-Xfrozen_modules=off",
```

A kernelspec is just this JSON: the `argv` Jupyter runs to start a kernel. The first element is the whole point: an absolute path to the venv's interpreter. (The `python3` entry is ipykernel's default spec, which also points into this venv; the named one is for when you have several venvs and need to tell them apart in the kernel menu.)

Then, from your laptop (Chapter 27.5's tunnel): `ssh -L 8888:localhost:8888 spark-batch` and on the Spark `.venv/bin/jupyter lab --no-browser --port 8888`, inside `tmux` so it survives a dropped connection. In the notebook, pick the kernel named "Python (file.transformer .venv)", and run `import torch; torch.cuda.is_available()` as the first cell, every time.

**VS Code [from docs].** The Remote-SSH extension installs a "VS Code Server" on the Spark and runs the editor's language features there: "most extensions will reside on the SSH host", and Arm hosts are supported ("ARMv8l (AArch64) Ubuntu 18.04+") with the caveat that "some extensions installed on these devices may not work due to the use of x86 native code" [from docs: [VS Code Remote-SSH](https://code.visualstudio.com/docs/remote/ssh)]. Once connected, open the `file.transformer` folder, then **Python: Select Interpreter** from the command palette (or click the Python version in the status bar) and choose `.venv/bin/python`; the extension discovers venvs in workspace folders automatically ("Discovery runs automatically when the extension activates") [from docs: [VS Code Python environments](https://code.visualstudio.com/docs/python/environments)]. The same choice sets the kernel for `.ipynb` files opened in VS Code. We did not run VS Code against the Spark; this paragraph is from the documentation.

For SSH keys, tmux sessions and port-forwarding tunnels, see Chapter 27.5–27.7.


---

## 29.8 Project hygiene for ML experiments

A working environment is the start. What keeps it working for months is a handful of habits about where things go, what a run leaves behind, and what two runs with the same seed owe each other.

**Layout.** One project directory, four kinds of content, and the rule that only one of them is precious:

```
~/file.transformer/
  code/        the scripts (in version control; the only thing you cannot regenerate)
  paper/       inputs that never change
  data/        downloaded datasets (regenerable: Chapter 23's Multi30k/WMT14 downloads go here)
  runs/        one directory per experiment: config + log + checkpoints (regenerable, but slow)
  ckpt/        default checkpoint dir of the Chapter 19 scripts (regenerable)
  .venv/       the environment (regenerable from requirements-spark.txt in two minutes)
```

The Part III agents' convention, which you should copy: every run on the Spark writes under `runs/<name>/` and nowhere else (this chapter's outputs are in `work/chapters/ch29/`). `lab_gpt/train_gpt.py` already does the right thing inside its `--out` directory: `best.pt` and `last.pt` each store the model weights, the optimizer state, the step, the best validation loss *and the config* (`GPTConfig` as a dict) and the tokenizer's vocabulary, so a checkpoint is self-describing; `--resume` rebuilds everything from it (Chapter 19 Step 9c). Add the command line and the stdout log to the same directory (`python ... 2>&1 | tee runs/<name>/log.txt`) and the run is reproducible without your memory.

**Seeds and determinism.** Every script fixes `torch.manual_seed(0)` (Chapter 4.9). On the CPU that makes a run bit-for-bit repeatable. On the GPU it does not, by itself: PyTorch's reproducibility notes say "Completely reproducible results are not guaranteed across PyTorch releases, individual commits, or different platforms. Furthermore, results may not be reproducible between CPU and GPU executions, even when using identical seeds", and some CUDA kernels are nondeterministic *between two runs on the same GPU* because they add floating-point numbers in a thread-timing-dependent order (atomic adds in `scatter_add_`, `index_add_`, embedding backward, some cuDNN convolutions) [from docs: [PyTorch Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html); the operations are named in the list under [`torch.use_deterministic_algorithms`](https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html)]. The two switches: `torch.use_deterministic_algorithms(True)`, which makes those operations use a deterministic (slower) kernel *or raise an error* if none exists ("index_add_cuda_ does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True)'" is the documented message), and the environment variable `CUBLAS_WORKSPACE_CONFIG=:4096:8` (or `:16:8`), which cuBLAS needs so that matmuls on several streams reuse workspace deterministically [from docs: [cuBLAS, Results Reproducibility](https://docs.nvidia.com/cuda/cublas/index.html): "Any of those settings will allow for deterministic behavior even with multiple concurrent streams"]; it must be set **before** CUDA is initialized (unverified: the PyTorch 2.15 pages above no longer mention this variable). `torch.backends.cudnn.benchmark = False` additionally stops cuDNN from choosing convolution algorithms by timing them ("the benchmark may select different algorithms on subsequent runs, even on the same machine").

`code/nvidia/determinism_check.py` runs two experiments twice each from the same seed and compares bit for bit: (A) `scatter_add_` of 2,000,000 random fp32 values into 64 bins (an atomic-add kernel), and (B) 30 fp32 training steps of a 2-layer lab GPT (Chapter 19) on random tokens.

```bash
.venv/bin/python code/nvidia/determinism_check.py                   # default kernels
.venv/bin/python code/nvidia/determinism_check.py --deterministic   # strict mode
```

**[run here]** (x86 CPU, both modes)
```
device: cpu  deterministic: False  CUBLAS_WORKSPACE_CONFIG=(unset)
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: identical   max |diff| = 0.000e+00   (8.7 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.19 s)
```

On the CPU both experiments are bit-identical in both modes, as expected. On the GPU, default kernels:

**[run on the Spark]**
```
device: cuda  deterministic: False  CUBLAS_WORKSPACE_CONFIG=(unset)
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: DIFFER   max |diff| = 9.766e-04   (15.6 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.13 s)
```

Experiment A **differs** between two runs of the same code with the same seed: the 64 bin sums (each about 31,000 fp32 values, magnitude ~180) disagree by up to $9.8\cdot10^{-4}$, which is tens of units in the last place of fp32 at that magnitude (one unit between 128 and 256 is $2^{-16}\approx1.5\cdot10^{-5}$): rounding errors of ~31,000 atomic adds, accumulated in a different order. Experiment B came out identical here: on a single stream the cuBLAS matmuls are deterministic, and the only atomic kernel in that tiny model (the embedding backward) did not happen to collide (unverified: we did not inspect which kernels ran). Identical twice is not a guarantee; it is a kernel that *may* differ not having differed. Note also the interesting detail that B's final loss is bit-identical to the CPU's (4.167296886444092 in both): at 30 steps the fp32 CPU and GPU paths agree to the last bit for this model, while the 300-step bf16 runs of §29.6 did not.

The strict run (`torch.use_deterministic_algorithms(True)` + `CUBLAS_WORKSPACE_CONFIG=:4096:8`):

**[run on the Spark]**
```
device: cuda  deterministic: True  CUBLAS_WORKSPACE_CONFIG=:4096:8
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: identical   max |diff| = 0.000e+00   (20.9 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.15 s)
WALL 242.483 s
```

Both experiments are bit-identical in strict mode; `scatter_add_` takes 20.9 ms versus 15.6 ms with default kernels, the "some speed cost" of Chapter 22.1. The WALL 242.483 s includes waiting for the GPU lock; it is not the experiment runtime.

**What this answers, and what it does not.** The 🧠 question was whether a fixed seed guarantees repeatability. Experiment A answers *no* for an atomic-add reduction under default kernels and *yes* under strict mode; it rules out "same seed, same numbers" as a rule for GPU work. Experiment B's identical losses do not rule the other way: one matching scalar is weak evidence about every weight. And the cost side rests on one pair of timings, 20.9 versus 15.6 ms (1.34×); one pair cannot tell a real penalty from run-to-run noise, which is why the 🔬 Do block repeats it.

**Caches: where the gigabytes go.** Three tools keep caches in your home directory, and none of them cleans up by itself:

```bash
du -sh ~/.cache/uv ~/.cache/huggingface ~/.cache/pip; du -sh ~/.cache
```

**[run on the Spark]**
```
20G	/home/learner/.cache/uv
533M	/home/learner/.cache/huggingface
151M	/home/learner/.cache/pip
29G	/home/learner/.cache
```

- `~/.cache/uv`: every wheel uv ever downloaded, unpacked. 20 GB after one day with several venvs on this machine. `uv cache prune` "removes all unused cache entries"; `uv cache clean` removes everything (the next install re-downloads) [from docs: [uv cache](https://docs.astral.sh/uv/concepts/cache/)]. Because the venv's files are hard links into this cache, deleting the cache does not break the venv (the links keep the data alive), and `du` of the two together counts each file once.
- `~/.cache/huggingface`: models and datasets from the Hub (Chapters 11, 20, 23). `hf cache ls` shows what is there and `hf cache rm model/<name>` deletes one; the location is set by `HF_HOME` (or `HF_HUB_CACHE` for the hub part only) [from docs: [Manage the Hub cache](https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache)]. On the Spark `/home` is on the same 3.7 TB NVMe as everything else (`df -h` below), so there is no "move it to the big disk" to do here; on a machine with a small system disk, put `export HF_HOME=/data/hf` in `.bashrc` **before** the first download. A 7B model in bf16 is 14 GB; this cache grows fastest.
- `~/.cache/pip`: pip's download cache, 151 MB here; `pip cache purge` empties it.

```bash
df -h /home
```

**[run on the Spark]**
```
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p2  3.7T  322G  3.2T  10% /
```

One partition for everything, 3.2 TB free. Disk is not the constraint on this machine; forgetting what is on it is.

**Cleaning up after a chapter.** `runs/<name>/ckpt/*.pt` are the big files (each of the Chapter 19 `best.pt` and `last.pt` is 13.5 MB for the 1.1M model, 27 MB the pair, because Adam's two moments add 8 bytes per parameter to the 4 of the weights; a 100M model's file with optimizer state is 1.2 GB, 2.4 GB the pair). Keep `best.pt`, delete `last.pt` when the run is finished, and delete the whole directory when the chapter is. `du -sh runs/*` once a week tells you where you stand.

---

## 29.9 Troubleshooting: the usual environment failures

Each row: the symptom, what it means, the one command that confirms it, the fix. All of them are things that happened to us or to the documentation's authors; none was observed on the Spark today, where everything worked, so the "message" column quotes the documentation or PyTorch's source messages rather than a run.

| symptom | meaning | confirm with | fix |
|---|---|---|---|
| `torch.cuda.is_available()` is `False` | (a) you installed the CPU wheel (`torch.__version__` ends in `+cpu`), (b) the driver is not loaded, (c) the wrong Python (system, another venv, a wrong Jupyter kernel) | `python -c "import torch; print(torch.__version__, torch.version.cuda)"`; `nvidia-smi`; `which python` | (a) `uv pip install torch --index-url .../cu130` with `--index-url`, not `--extra-index-url`; (b) reboot / update via the Dashboard, §29.2; (c) `.venv/bin/python` explicitly |
| `CUDA driver version is insufficient for CUDA runtime version` (`cudaErrorInsufficientDriver`) | the wheel's runtime is newer than the driver allows (§29.2): e.g. a future `+cu140` wheel on driver 595 | `nvidia-smi` top line ("CUDA Version: 13.2") vs `torch.version.cuda` | update the driver through the DGX Dashboard, or pin an older wheel (`--torch 2.14.1`); the rule: `13.x` needs driver ≥ 580 [from docs: CUDA release notes, Table 3] |
| `no kernel image is available for execution on the device` | the wheel has no SASS for your compute capability and no PTX it can JIT: a wheel built for `sm_90` at most, or an old `TORCH_CUDA_ARCH_LIST` when you compiled something yourself | `torch.cuda.get_arch_list()` must contain `sm_120` or `sm_121` for a 12.1 GPU (SASS for a newer major version does not run on it); `torch.cuda.get_device_capability(0)` | use a CUDA-13 wheel (§29.4); for extensions you compile, `TORCH_CUDA_ARCH_LIST="12.1"` (or `"12.0+PTX"`) before `pip install` |
| `torch.OutOfMemoryError: CUDA out of memory` | you asked for more than the allocator can get. On the Spark the GPU's pool **is** the system RAM (Chapter 28.4): "GPU memory" fills while `free -g` empties, and other processes (the desktop, vLLM, another agent's job) compete | `nvidia-smi` (per-process usage; the total shows "Not Supported" on this integrated GPU [from docs: Known Issues]), `free -g`, `torch.cuda.memory_summary()` | smaller batch or `--accum` (Chapter 22.7); `torch.cuda.empty_cache()` only releases *cached* blocks ("the occupied GPU memory by tensors will not be freed"); `PYTORCH_ALLOC_CONF=expandable_segments:True` helps fragmentation with changing shapes [from docs: [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html)]; the Known Issues page also warns that `cudaMemGetInfo` under-reports on the Spark because it ignores memory reclaimable from swap |
| `No matching distribution found for <pkg>` / `is not a supported wheel on this platform` | no `aarch64` (or `any`) wheel for your Python; or only a source distribution | `pip download --only-binary=:all: <pkg>` (§29.4); `pip debug --verbose \| grep aarch64` | a different version that has a wheel; NVIDIA's index (`--extra-index-url https://pypi.nvidia.com`) or an NGC container (Chapter 30); last resort: build from source with `nvcc` on `PATH` |
| cuDNN / NCCL "version mismatch", `undefined symbol`, or `libcudnn.so.X: cannot open shared object file` | two CUDA runtimes are mixed: an `LD_LIBRARY_PATH` pointing at `/usr/local/cuda/lib64` overrides the wheel's bundled libraries, or you `pip install`ed `nvidia-cudnn-cu12` next to a `cu13` torch | `echo $LD_LIBRARY_PATH`; `uv pip list \| grep nvidia`; `python -c "import torch; print(torch.backends.cudnn.version())"` | `unset LD_LIBRARY_PATH`; keep all `nvidia-*-cu13` packages at the versions the torch wheel pinned (`requirements-spark.txt`); do not install `nvidia-*` packages by hand |
| Jupyter: `ModuleNotFoundError: No module named 'torch'` or `device: cpu` in a notebook, while the terminal works | the notebook runs a different kernel (the system Python's, or another venv's) | in a cell: `import sys; sys.executable` | select the "Python (file.transformer .venv)" kernel (§29.7); if it is missing, re-run `ipykernel install` |
| `nvidia-smi` works for root but your script says no device; or `Permission denied` on `/dev/nvidia0` | device-node permissions, or a container without `--gpus` | `ls -la /dev/nvidia*` (on the Spark they are `crw-rw-rw-`, world-accessible **[run on the Spark]**) | you should not need to be in a `video` group here; in Docker, `--gpus all` (Chapter 30) |
| `uv` or `pip` hangs or fails with `ConnectTimeout`, `SSL`, or `Could not connect to proxy` | the network needs a proxy, or the download cache is on a full / slow disk | `env \| grep -i proxy`; `df -h ~/.cache`; `uv pip install -v ...` | set `HTTPS_PROXY`/`HTTP_PROXY` (uv and pip both honor them); `uv cache prune` or move the cache with `UV_CACHE_DIR`; `--no-cache` for a one-off; on a flaky link `uv` retries, pip wants `--retries 10 --timeout 60` |

One habit prevents most rows: **run `.venv/bin/python code/nvidia/verify_env.py` first.** Its table shows in one screen which Python, which torch build, which driver, and whether a matmul actually runs on the GPU. Keep its output in `runs/<name>/env.txt` next to every experiment; six months later it answers "which versions was that?".

Chapter 28.13 covers the corresponding Spark hardware and platform troubleshooting.


---

### 🔬 Do: an experiment, end to end

**Research move: a paired comparison with repeats and a cost threshold.** Each run measures both policies back to back in fresh processes (paired), and you repeat the pair three times so the cost estimate has a spread, not just a value.

**Question and hypotheses.** Does a fixed seed establish repeatability, and what does strict determinism cost? (H1) Under strict mode both observables, the scatter sums and the GPT's final loss, are bitwise identical across the two runs inside each process. (H2) Strict mode makes the scatter measurably slower: strict ÷ default time of at least 1.2 in every repeat (the chapter's two single pairs gave 1.34 and 1.43).

**Design.** The driver runs this chapter's `code/nvidia/determinism_check.py` twice per repeat in fresh processes, default then strict, after clearing any inherited `CUBLAS_WORKSPACE_CONFIG` and TF32 override. Each process resets seed 0 and compares two runs of (A) a `scatter_add_` of 2,000,000 fp32 values into 64 bins and (B) thirty fp32 updates of a small lab GPT (batch 8, length 64). Strict mode sets deterministic algorithms, disables cuDNN benchmarking and configures cuBLAS together: this tests a policy bundle, not each flag. **Metrics:** bitwise equality and maximum absolute difference for each observable; the scatter's milliseconds in each policy, and their ratio. **Variance source:** three repeats, each its own locked GPU job; report the median ratio and its range. **Reference:** the author's driver run (below) and §29.8's run (15.6 versus 20.9 ms).

Check `nvidia-smi` and `uptime`; wait for an idle GPU. From the repository root on the Spark (seconds of GPU time per repeat):

```bash
for r in 1 2 3; do
  flock ~/file.transformer/.gpu.lock timeout 300 env OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 \
    .venv/bin/python code/research/experiments/ch29_repeatability.py --device cuda --out work/chapters/ch29/repeat0$r
done
grep -H "deterministic:\|scatter_add_\|lab GPT" work/chapters/ch29/repeat0*/raw.txt
```

Each repeat writes `raw.txt` (both transcripts) and `results.json` (parsed equality and losses); the timings are in `raw.txt`. CPU practice: `--smoke --out work/chapters/ch29/practice` checks the code path with one update; it cannot show GPU behaviour.

| Repeat | Default: scatter equal? max diff / ms | Strict: scatter equal? max diff / ms | Strict ÷ default | Loss equal? default / strict |
|---|---|---|---|---|
| repeat01–03 | ___ | ___ | ___× | ___ |
| median (range) | | | ___× (___–___) | |

[run on the Spark] Author reference (`runs/research/reference/ch29/raw.txt`, one repeat):

```text
device: cuda  deterministic: False  CUBLAS_WORKSPACE_CONFIG=(unset)
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: DIFFER   max |diff| = 9.766e-04   (14.8 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.11 s)
device: cuda  deterministic: True  CUBLAS_WORKSPACE_CONFIG=:4096:8
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: identical   max |diff| = 0.000e+00   (21.1 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.16 s)
```

Ratio for this repeat: 21.1 ÷ 14.8 = 1.43. Default scatter differs while the GPT's final scalar matches: the supported claim depends on which observable you compare.

**What would change your mind.** H1 fails if strict mode disagrees on either observable in any repeat; that would be a bug report, not noise. H2 fails if any repeat's ratio is below 1.2 or the default arm is ever slower than strict: then the cost is too small or too unstable to state, and you report "no consistent penalty measured". A default-mode match proves nothing general: it is a kernel that *may* differ not having differed. **What this does not show:** equality of model weights (only a final scalar loss is compared), which strict-mode setting matters (they change together), behaviour on other GPUs or software versions, or the cost in a real training step, where scatter is a small share of the time.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** An author-only path adapter redirects the unchanged driver into the reference tree; the reader command above is unchanged. Measured output from the new reference folder (local/historical artifact omitted); 0.2260 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
29-trial1 (exit 0):
device: cuda  deterministic: False  CUBLAS_WORKSPACE_CONFIG=(unset)
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: DIFFER   max |diff| = 9.003e-04   (14.6 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.12 s)
device: cuda  deterministic: True  CUBLAS_WORKSPACE_CONFIG=:4096:8
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: identical   max |diff| = 0.000e+00   (20.2 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.17 s)
29-trial2 (exit 0):
device: cuda  deterministic: False  CUBLAS_WORKSPACE_CONFIG=(unset)
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: DIFFER   max |diff| = 9.174e-04   (14.5 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.14 s)
device: cuda  deterministic: True  CUBLAS_WORKSPACE_CONFIG=:4096:8
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: identical   max |diff| = 0.000e+00   (20.5 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.16 s)
29-trial3 (exit 0):
device: cuda  deterministic: False  CUBLAS_WORKSPACE_CONFIG=(unset)
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: DIFFER   max |diff| = 8.545e-04   (14.7 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.15 s)
device: cuda  deterministic: True  CUBLAS_WORKSPACE_CONFIG=:4096:8
A scatter_add_ (2M values -> 64 bins): run1 == run2 bitwise: identical   max |diff| = 0.000e+00   (21.1 ms)
B lab GPT, 30 fp32 steps, same seed: final loss run1 4.167296886444092 run2 4.167296886444092: identical   (0.16 s)
```

### 🛠 Build: the artefact

Your artefact is the **measurement table** `work/chapters/ch29/results.md`: one row per repeat (`repeat01`–`repeat03`) with equality, maximum difference and milliseconds for both policies, the strict ÷ default ratio, a median-and-range row, a reference column (the author's 14.8/21.1 ms and §29.8's 15.6/20.9 ms), and a column naming what was *not* compared (weights, optimizer state). Compare with `runs/research/reference/ch29/` (local/historical artifact omitted); do not copy it.

**Done when** this prints `ch29 done` (it fails on a fresh clone; the repeats and table exist only after your work):

```bash
test -f work/chapters/ch29/repeat03/results.json && grep -q "repeat03" work/chapters/ch29/results.md \
  && grep -qi "ratio" work/chapters/ch29/results.md \
  && grep -Eq "^Prediction score: (hit|near|miss)" work/chapters/ch29/log.md && echo "ch29 done"
```

Check by eye: the report keeps the default scatter mismatch (or says plainly that your default run matched) and limits the GPT claim to its final scalar loss.

### 🗣 Speak: explain it out loud

Record two minutes from this skeleton:

- **Claim:** “A fixed seed fixes the inputs, not the order of additions: default scatter differed by ___ while strict mode matched, at a cost of ___× in time.”
- **Why:** “Atomic adds finish in an order set by thread timing; floating-point addition is not associative, so ___.”
- **Evidence:** “Three paired repeats: ratios ___, ___, ___; the GPT's final loss matched in ___.”
- **Caveat:** “One scalar loss is not every weight; the strict bundle changes several settings at once.”

**Whiteboard task:** draw seed → inputs → operation order → output for the scatter; then show, with three numbers of very different size, why $(a+b)+c$ and $a+(b+c)$ can round differently in fp32.

**150-word abstract:** write your own from your table. Model (measured reference, one repeat):

We evaluated repeatability on the DGX Spark using the chapter's scatter reduction and GPT training checks under default and strict execution policies. Each workload was repeated from seed zero. Default scatter outputs differed by a maximum absolute value of 9.766e-04, while strict mode produced equal outputs. Both policies yielded identical repeated final losses of 4.167296886444092 after thirty fp32 training updates. The disagreement between these observables shows why repeatability claims must identify the quantity compared. Matching final losses do not establish equality of every model weight, and a repeated match cannot guarantee behavior across hardware or software versions. Strict mode changed several execution settings together, so this comparison does not identify which individual setting caused the scatter result. The recorded times describe these particular repeats rather than a general performance cost. Further investigation should compare model states and record the software environment before extending the claim to longer training or reproduction.

**The senior researcher's follow-up question:** “Strict mode costs you ___× on a scatter. Should we turn it on for every training run?” *A good answer separates the micro-benchmark from the training step (measure the whole step under both policies before deciding), states when bitwise repeatability is worth paying for (debugging, regression tests, a reproduction package) and when a declared tolerance is enough (Chapter 40), and notes that strict mode can also raise an error for operations that have no deterministic kernel.* Two more: “Why not call default mode reproducible because the loss matched?” *Scatter is a counterexample, and a final loss is a many-to-one summary of the model.* “Which setting caused the difference?” *Unknown; it needs an ablation of the bundle.*

### 📓 Act: the researcher's log

Write the entry in `work/chapters/ch29/log.md` with [the log template](../code/research/research_log_template.md): date with timezone; question; your predictions (a) and (b) from the 🧠 block; setup (the loop, the `determinism_check.py` hash from `results.json`, three repeats, GPU idle or not); result (link the three `raw.txt` files and `results.md`); interpretation; surprise; prediction score; decision; next.

**Score the prediction** on its own line: `Prediction score: hit — ...`, `near — ...` or `miss — ...`. Criterion: **hit** if your equality predictions (a) were right for both observables and your ratio (b) is within 20 % of the measured median; **near** if (a) was right but (b) missed by more, or (b) was right but you expected default mode to match on scatter; **miss** otherwise. One sentence of reason.

Next-step candidate: compare every model tensor (not just the loss) after a bounded repeat under both policies, recording equality and the maximum difference; budget two locked minutes; stop and report if strict mode raises an error for an operation. Revisit the whiteboard weekly (`code/research/anki_export.py`); re-score the five skills monthly (`code/research/skills_matrix.md`).

Open questions:

- When should a declared numerical tolerance replace bitwise equality? [Chapter 40](40_numerics_and_mixed_precision.md).
- What does strict mode cost for a whole training step rather than one kernel? Chapter 32's step timer can measure it: [Chapter 32 §32.9](32_profiling_and_optimization.md#329-the-fixes-measured-on-the-10m-model).
- Which differences matter when reproducing a published result? [Chapter 49](49_reproducing_papers.md).

**Submit for critique:** render the fixed prompt with your files and paste it, with [rubric.md](../code/research/rubric.md), into Claude or Codex ([MENTOR.md](../MENTOR.md)):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY=work/chapters/ch29/log.md ABSTRACT=work/chapters/ch29/abstract.md \
  RESULTS=work/chapters/ch29/results.md RAW=work/chapters/ch29/repeat01/raw.txt \
  > work/chapters/ch29/critique_prompt.txt
```

Keep the critique (model and date) in the log, then three lines: agree; disagree, with evidence; next step.

## ✅ Check yourself

1. `nvidia-smi` says "CUDA Version: 13.2", `torch.version.cuda` says `13.0`, and `/usr/local/cuda` points at 13.0. Which one is the toolkit, which the runtime, which the driver? *(The driver implements the 13.2 driver API; the wheel bundles the 13.0 runtime it was built with; `/usr/local/cuda-13.0` is the toolkit, used only to compile. They need not match; the driver must be ≥ the runtime's minimum, 580 for 13.x.)*
2. Why did the first install take `torch==2.14.1+cu130` rather than `2.9.1`, and how do you make it take 2.9.1? *(No version was given, so uv chose the newest wheel the cu130 index had for cp312/aarch64; `uv pip install "torch==2.9.1" --index-url .../cu130`, and `--dry-run` shows the plan first.)*
3. What is wrong with `pip install torch --extra-index-url https://download.pytorch.org/whl/cu130` on a GPU machine? *(pip merges candidates from PyPI and the extra index and may pick PyPI's CPU build; use `--index-url`, which uv treats as the only index.)*
4. A wheel is named `foo-1.0-cp312-cp312-manylinux_2_28_aarch64.whl`. On which machines does it install? *(CPython 3.12, Arm 64-bit Linux with glibc ≥ 2.28. Not on the x86 machine, not on Python 3.13.)*
5. `uv pip install -r requirements.txt` lists `torch>=2.1` with no index. Why does it not replace the CUDA build with PyPI's? *(An installed `torch==2.14.1+cu130` already satisfies `>=2.1`; uv does not upgrade or replace a satisfied requirement without `-U`. The dry-run in §29.5 showed "would change nothing about torch".)*
6. Two runs of `train_gpt.py` with the same seed give the same loss on the CPU but not on the GPU. Name two causes and the two switches. *(Atomic-add kernels (`scatter_add_`, embedding backward) sum in timing-dependent order; cuBLAS workspace reuse across streams. `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` set before CUDA initializes; §29.8 measured the result and the cost.)*
7. Your notebook says `ModuleNotFoundError: No module named 'torch'` but `python -c "import torch"` works in the terminal. What is the first cell you run? *(`import sys; sys.executable`: the kernel is a different Python. Register the venv with `ipykernel install` and select it.)*
8. You run out of GPU memory on the Spark while `nvidia-smi` shows "Memory-Usage: Not Supported". Where do you look instead? *(`free -g`: GPU and CPU share the 121 GB; and the per-process column of `nvidia-smi`, since another process (vLLM, a desktop) may hold memory. Then smaller batch or gradient accumulation.)*

## Sources

Every page below was opened on 2026-12-08 and compared with the sentence that cites it.

**Primary sources**

1. NVIDIA, *DGX Spark User Guide*: [DGX OS](https://docs.nvidia.com/dgx/dgx-spark/dgx-os.html), [OS and Component Update Guide](https://docs.nvidia.com/dgx/dgx-spark/os-and-component-update.html), [Known Issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html) (accessed 2026-12-08). Used in §29.1, §29.2, §29.9.
2. NVIDIA, *CUDA Installation Guide for Linux*. <https://docs.nvidia.com/cuda/cuda-installation-guide-linux/> (accessed 2026-12-08). The `/usr/local/cuda` link and the `PATH` post-install step. Used in §29.1.
3. NVIDIA, *CUDA Compatibility: Minor Version Compatibility* and *CUDA Toolkit Release Notes*, Table 3. <https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html>, <https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html> (accessed 2026-12-08). CUDA 13.x needs driver ≥ 580. Used in §29.2, §29.9.
4. NVIDIA, *cuBLAS: Results Reproducibility*. <https://docs.nvidia.com/cuda/cublas/index.html> (accessed 2026-12-08). `CUBLAS_WORKSPACE_CONFIG` values `:16:8` and `:4096:8`. Used in §29.8.
5. Astral, *uv* documentation: [overview](https://docs.astral.sh/uv/), [compatibility with pip](https://docs.astral.sh/uv/pip/compatibility/), [caching](https://docs.astral.sh/uv/concepts/cache/), [CLI reference](https://docs.astral.sh/uv/reference/cli/) (accessed 2026-12-08). First-index resolution, `--index-strategy unsafe-best-match`, cache location, `uv cache prune` and `clean`. Used in §29.3, §29.4, §29.8.
6. PyPA, *Platform compatibility tags*. <https://packaging.python.org/en/latest/specifications/platform-compatibility-tags/> (accessed 2026-12-08). The tag triple and the manylinux glibc rule. Used in §29.4.
7. PyTorch, *v2.9.0 release notes*. <https://github.com/pytorch/pytorch/releases/tag/v2.9.0> (accessed 2026-12-08). Linux aarch64 CUDA wheels. Used in §29.4.
8. PyTorch, *Reproducibility*, *torch.use_deterministic_algorithms* and *CUDA semantics*. <https://docs.pytorch.org/docs/2.15/notes/randomness.html>, <https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html>, <https://docs.pytorch.org/docs/2.15/notes/cuda.html> (accessed 2026-12-08). Used in §29.8, §29.9.
9. Jupyter, *Making kernels for Jupyter: kernel specs*. <https://jupyter-client.readthedocs.io/en/stable/kernels.html> (accessed 2026-12-08). Used in §29.7.
10. Microsoft, *VS Code Remote Development using SSH* and *Python environments in VS Code*. <https://code.visualstudio.com/docs/remote/ssh>, <https://code.visualstudio.com/docs/python/environments> (accessed 2026-12-08). Used in §29.7.
11. Hugging Face, *Understand caching* (huggingface_hub). <https://huggingface.co/docs/huggingface_hub/en/guides/manage-cache> (accessed 2026-12-08). `hf cache ls`, `hf cache rm`, `HF_HOME`, `HF_HUB_CACHE`. Used in §29.8.
12. Canonical, *About snaps*. <https://snapcraft.io/about> (accessed 2026-12-08); conda-forge, *Miniforge* README. <https://github.com/conda-forge/miniforge> (accessed 2026-12-08). Used in §29.3.
13. Vaswani et al., "Attention Is All You Need", arXiv:1706.03762 ([explainer](../paper/explainers/attention_is_all_you_need_1706.03762.md)). Used in the 🧠 block.

**Secondary sources to expand with**

- Python Packaging User Guide (packaging.python.org): wheels, indexes, virtual environments.
- Goldberg, "What Every Computer Scientist Should Know About Floating-Point Arithmetic" (1991): why the order of additions changes the sum.
- Pineau et al., "Improving Reproducibility in Machine Learning Research" (JMLR 2021): what a reproduction should record.
- The Missing Semester of Your CS Education (MIT): shells, environments and tooling.
- NVIDIA, *CUDA C++ Programming Guide*: driver, runtime and toolkit layers.

**Unverified claims**

- `uv venv --seed` installing `setuptools` and `wheel` only for Pythons older than 3.12 (§29.4): the CLI reference page was too long to reach that section.
- `CUBLAS_WORKSPACE_CONFIG` must be set before CUDA initializes (§29.8): the PyTorch 2.15 pages no longer mention the variable; the cuBLAS page documents the values only.
- "Ubuntu refuses: externally-managed-environment" (§29.3), the `TORCH_CUDA_ARCH_LIST` advice and the pip `--retries`/`--timeout` advice (§29.9) were not checked against their documentation in this pass.
- The `sm_120` binaries running on a 12.1 GPU by family compatibility (§29.4): observed, not documented.
- The PyPI wheel survey (§29.4) is a 2026-10-06 snapshot and was not rerun.

Previous: [Chapter 28c: Spark command patterns and the three Brev runs ←](28c_spark_command_patterns.md)

Next: [Chapter 30: Containers: Docker, the NVIDIA Container Toolkit, and the NGC catalog →](30_containers_and_ngc.md)
