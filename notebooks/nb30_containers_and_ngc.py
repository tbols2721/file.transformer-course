# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 30: containers and NGC, from Python
#
# Companion to [Chapter 30: Containers: Docker, the NVIDIA Container Toolkit, and the NGC catalog](../tutorial/30_containers_and_ngc.md).
# The chapter runs NVIDIA's 11 GiB PyTorch container on the DGX Spark. This laptop has no GPU and should not download
# that image, so the notebook teaches the same ideas with Python you can poke:
#
# - image **references** (registry, repository, tag, digest) split apart by a small parser;
# - what a **digest** is, by hashing a toy manifest yourself;
# - **layer sizes**, compressed versus unpacked, computed from the chapter's recorded numbers;
# - the CUDA **compatibility rule** ("driver outside, CUDA inside") as a function;
# - the chapter's `docker run` command, produced live by the chapter's own `code/nvidia/run_container.sh --dry-run`
#   and taken apart **flag by flag** by a Python function;
# - `--gpus`, CDI and the NVIDIA runtime, read from the chapter's recorded Spark transcripts;
# - the shared-memory arithmetic behind `--ipc=host`;
# - **bind mounts versus volumes**, demonstrated with real throwaway containers if Docker answers here.
#
# **Two paths.** If the Docker daemon answers and the tiny `alpine:3` image is already present, a few cells inspect it
# and start throwaway containers (unique `nb30-…` names, `--rm`, `--pull=never`, no network) and one throwaway volume,
# then prove that nothing is left. Otherwise those cells print the chapter's recorded output and say so. No `sudo`, no
# pulls, no builds, and nothing that this notebook did not create is touched.
#
# **What you can tinker with**
# - `FORCE_RECORDED` to see the recorded path; any image reference in the parser cell
# - the toy manifest (change one byte, watch the digest change)
# - the driver and CUDA versions in the compatibility check
# - the `docker run` line fed to `explain_run` (paste one from a paper's README)
# - the launcher's switches (`--no-gpu`, `SHM=16g`, `--user`) and the batch shape in the shared-memory example
#
# **Run time:** a few seconds.

# %% [markdown]
# ## 0. Setup
#
# Imports, the chapter file, a scratch folder, and the same `sh(...)` helper as the Day 0 Docker notebook: it prints a
# command as you would type it, runs it with a timeout, and prints its output and exit code.
#
# The helper `block_after(marker)` reads the chapter's markdown and returns the first fenced code block that starts after
# `marker`. That is how this notebook quotes the chapter's recorded Spark output without retyping it.
#
# **Say it aloud:** "The notebook reads its evidence from the chapter file, so if the chapter changes, the notebook shows
# the new numbers."
#
# **Predict first:** does reading the chapter file need the network?

# %%
import hashlib
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, ".")
from nbhelpers import CODE

ROOT = CODE.parent
CHAPTER = ROOT / "tutorial" / "30_containers_and_ngc.md"
TEXT = CHAPTER.read_text(encoding="utf-8")
SCRATCH = Path(tempfile.mkdtemp(prefix="nb30_"))
print("chapter:", CHAPTER.relative_to(ROOT), f"({len(TEXT.splitlines())} lines)")
print("scratch:", SCRATCH)


def sh(cmd, timeout=20, env=None):
    print("$", shlex.join(cmd))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        print("  (failed:", type(e).__name__, ")")
        return None
    for line in (r.stdout + r.stderr).rstrip().splitlines():
        print("  " + line)
    print(f"  [exit code {r.returncode}]")
    return r


def block_after(marker, text=TEXT):
    """The first ``` fenced block that starts after `marker` in the chapter."""
    pos = text.index(marker)
    for m in re.finditer(r"```[a-z]*\n(.*?)```", text, re.S):
        if m.start() > pos:
            return m.group(1).rstrip("\n")
    raise ValueError(marker)


# %% [markdown]
# **What to notice.** Everything recorded comes from the chapter file on disk; nothing here needs the network.

# %% [markdown]
# ## 1. Does Docker answer here?
#
# Same test as the Day 0 notebook: ask for both client and server versions with a short timeout, then list local images
# to see whether `alpine:3` is already present. No pull is ever attempted.
#
# **Say it aloud:** "LIVE means: the daemon answered, the tiny image is already here, and I did not force the recorded
# path."
#
# **Predict first:** on the Spark, which images would `docker image ls` show? (The chapter lists them in §30.4–§30.5.)

# %%
FORCE_RECORDED = False   # <- edit me
TINY_IMAGE = "alpine:3"

v = sh(["docker", "version", "--format", "{{.Client.Version}} / {{.Server.Version}}"], timeout=8) if shutil.which("docker") else None
daemon_ok = bool(v and v.returncode == 0 and v.stdout.split("/")[-1].strip())
images = []
if daemon_ok:
    r = subprocess.run(["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"], capture_output=True, text=True, timeout=8)
    images = r.stdout.split()
LIVE = daemon_ok and TINY_IMAGE in images and not FORCE_RECORDED
print("\ndaemon answered:", daemon_ok, "| alpine:3 present:", TINY_IMAGE in images, "| FORCE_RECORDED:", FORCE_RECORDED)
print("=> path taken:", "LIVE" if LIVE else "RECORDED (the chapter's Spark transcripts)")
print("\nrecorded on the Spark (§30.4-§30.5, `docker images`):")
spark_images = re.findall(r"^(\S+:\S+|\S+@sha256:\S+)\s+([0-9a-f]{12})\s+([\d.]+GB)\s+([\d.]+GB)", TEXT, re.M)
for ref, short_id, disk, content in dict.fromkeys(spark_images):
    print(f"  {ref[:60]:60s} id {short_id}  disk {disk:7s} content {content}")

# %% [markdown]
# **What to notice.** The Spark's image list has two columns of size: **content** (what the registry sends, compressed)
# and **disk usage** (unpacked layers). Section 3 turns those into a ratio.

# %% [markdown]
# ## 2. Image references: registry / repository : tag @ digest
#
# An image **reference** packs up to four parts into one string. Docker fills in defaults for missing parts:
# no registry means `docker.io` (Docker Hub); a one-word repository on Docker Hub gets the prefix `library/`; no tag and
# no digest means tag `latest`. A **tag** is a movable label. A **digest** (`@sha256:...`) is the hash of the content,
# so it can never point at different bytes.
#
# The parser below follows Docker's rule for the registry: the first path component is a registry only if it contains a
# `.` or a `:` or is `localhost`.
#
# **Say it aloud:** "`nvcr.io/nvidia/pytorch:26.09-py3` is registry `nvcr.io`, repository `nvidia/pytorch`, tag
# `26.09-py3`, no digest, so it can change under me."
#
# **Predict first:** what are the four parts of `python:3.12-slim`? Of `hello-world`?

# %%
def parse_ref(ref):
    digest = None
    if "@" in ref:
        ref, digest = ref.split("@", 1)
    first, _, rest = ref.partition("/")
    if rest and ("." in first or ":" in first or first == "localhost"):
        registry, path = first, rest
    else:
        registry, path = "docker.io", ref
    tag = None
    if ":" in path.rsplit("/", 1)[-1]:
        path, tag = path.rsplit(":", 1)
    if registry == "docker.io" and "/" not in path:
        path = "library/" + path
    if tag is None and digest is None:
        tag = "latest"
    return {"registry": registry, "repository": path, "tag": tag, "digest": digest}


refs = ["nvcr.io/nvidia/pytorch:26.09-py3", "python:3.12-slim", "hello-world", "alpine:3",
        "vllm/vllm-openai@sha256:0a51ea5b4ae2dc5d81890e5173f54203d2a3ae0cfffe51b8fd2afd4391bfd967",
        "localhost:5000/myteam/train:v2"]                                  # <- edit me: add your own
for ref in refs:
    p = parse_ref(ref)
    pinned = "PINNED by digest" if p["digest"] else "movable tag"
    print(f"{ref[:44]:44s} -> {p['registry']:12s} {p['repository']:22s} tag={p['tag']!s:10s} {pinned}")

# %% [markdown]
# **What to notice.** `hello-world` silently becomes `docker.io/library/hello-world:latest`. "latest" is just a tag name;
# it does not mean "newest". Only the digest form is a promise about bytes.

# %% [markdown]
# ## 3. A digest is a hash you can compute yourself
#
# A **manifest** is a small JSON document listing an image's layers (each by its own digest and size) and its config.
# The image's digest is the SHA-256 of the manifest's exact bytes. A multi-platform tag points at an **index**: a JSON
# list with one manifest per CPU architecture; your Docker picks the entry matching your machine.
#
# Below we build a toy manifest and a toy index, hash them, and pick the platform for *this* machine. Then we read the
# chapter's real index for the NGC image.
#
# **Say it aloud:** "digest = sha256(manifest bytes); change one byte anywhere and the digest changes completely."
#
# **Predict first:** if you change one layer's size from 100 to 101, how many of the 64 hex digits of the digest change?

# %%
def sha256(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


layer_a, layer_b = b"files of the base OS", b"files of python"                  # <- edit me
manifest = {"layers": [{"digest": sha256(layer_a), "size": len(layer_a)},
                       {"digest": sha256(layer_b), "size": len(layer_b)}],
            "config": {"digest": sha256(b'{"Env": ["PATH=/usr/bin"]}')}}
m_bytes = json.dumps(manifest, sort_keys=True).encode()
d1 = sha256(m_bytes)
manifest["layers"][1]["size"] += 1                                              # one tiny change
d2 = sha256(json.dumps(manifest, sort_keys=True).encode())
print("manifest digest      :", d1)
print("after a 1-byte change:", d2)
print("hex digits that differ:", sum(a != b for a, b in zip(d1[7:], d2[7:])), "of", len(d1) - 7)

arch = {"x86_64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(platform.machine(), platform.machine())
index = {"manifests": [{"platform": "linux/amd64", "digest": d1}, {"platform": "linux/arm64", "digest": d2}]}
chosen = next(m for m in index["manifests"] if m["platform"].endswith(arch))
print(f"\nthis machine is {platform.machine()} -> Docker would pull the linux/{arch} entry: {chosen['digest'][:19]}...")

recorded_index = block_after("docker buildx imagetools inspect nvcr.io/nvidia/pytorch:26.09-py3\n")
print("\nrecorded on the Spark (§30.3): the NGC tag is an index of")
for name, plat in re.findall(r"Name:\s+(\S+@sha256:\S+)\s+MediaType: \S+\s+Platform:\s+(\S+)", recorded_index):
    print(f"  {plat:12s} {name.split('@')[1][:23]}...")
print("  index digest:", re.search(r"Digest:\s+(\S+)", recorded_index).group(1)[:23] + "...")

# %% [markdown]
# **What to notice.** Nearly every hex digit changes after a one-byte edit (the count is printed): a hash gives no partial
# credit, which is what makes it a good identity. The Spark (arm64) and a PC (amd64) pull *different* manifests from the
# *same* tag, and the index digest above is the one `docker pull` printed on the Spark.

# %% [markdown]
# ### On the live path: the real digest and layers of `alpine:3`
#
# `docker image inspect` reads the local image's metadata (no network): `RepoDigests` is the registry digest it was
# pulled by, `RootFS.Layers` lists the *uncompressed* layer digests, and `docker history` shows which Dockerfile line made
# each layer and how big it is.
#
# **Say it aloud:** "`ADD alpine-minirootfs...` made the only layer with files; `CMD` made a zero-byte entry, a setting."
#
# **Predict first:** how many filesystem layers does `alpine:3` have?

# %%
if LIVE:
    r = subprocess.run(["docker", "image", "inspect", TINY_IMAGE], capture_output=True, text=True, timeout=10)
    info = json.loads(r.stdout)[0]
    print("$ docker image inspect alpine:3   (selected fields)")
    print("  RepoDigests :", info["RepoDigests"])
    print("  Architecture:", info["Architecture"], "| Os:", info["Os"])
    print("  Layers      :", len(info["RootFS"]["Layers"]), [l[:19] + "..." for l in info["RootFS"]["Layers"]])
    print()
    sh(["docker", "history", TINY_IMAGE, "--format", "{{.Size}}\t{{.CreatedBy}}"])
else:
    print("RECORDED PATH: the chapter's image config for the NGC image (§30.3):")
    print(block_after("The lines that matter (arm64)"))

# %% [markdown]
# **What to notice.** One file layer, one setting. The NGC image has 68 layers (next section): same mechanism, more
# lines in its Dockerfile.

# %% [markdown]
# ## 4. How big is it, really? Compressed versus unpacked
#
# The chapter fetched the NGC manifests (metadata only) and summed the layer sizes. NGC reports sizes in "GB" that are
# really **GiB** (2^30 bytes). After the pull, `docker images` showed content size and disk usage. We read the
# chapter's numbers and redo the arithmetic.
#
# **Say it aloud:** "GiB = bytes / 2^30; unpack ratio = disk usage / content size."
#
# **Predict first:** is a compressed 12 GB image closer to 15 GB or 40 GB on disk?

# %%
for arch_name, n_layers, nbytes in re.findall(r"== (\w+): (\d+) layers, compressed total [\d.]+ GB \((\d+) bytes\)", TEXT):
    nbytes = int(nbytes)
    print(f"{arch_name}: {n_layers} layers, {nbytes:,} bytes = {nbytes / 1e9:.2f} GB (10^9) = {nbytes / 2**30:.2f} GiB (2^30)")
for ref, _, disk, content in dict.fromkeys(spark_images):
    ratio = float(disk[:-2]) / float(content[:-2])
    print(f"{ref[:40]:40s} unpacked/compressed = {disk} / {content} = {ratio:.1f}x")

# %% [markdown]
# **What to notice.** The GiB numbers match the NGC CLI's "Image Size" lines quoted in §30.5. The unpack ratio is about
# three: plan disk space for the unpacked size, not the download.

# %% [markdown]
# ## 5. Driver outside, CUDA inside: the compatibility rule as a function
#
# The host keeps the **kernel driver**; the container brings the **CUDA toolkit**. NVIDIA's minor-version
# compatibility rule (the table in §30.2) says an application built with CUDA major version *M* runs on a driver at or
# above a threshold for *M*. We read the table from the chapter, then check the chapter's worked example: image built
# with CUDA 13.4.1, Spark driver 595.91.07.
#
# **Say it aloud:** "Same major version, and driver at least the threshold for that major: the container may run."
#
# **Predict first:** would a CUDA 12.x image run on the Spark's 595 driver according to this table?

# %%
table = {int(m): float(t) for m, t in re.findall(r"^\| CUDA (\d+)\.x \| ≥ (\d+)", TEXT, re.M)}
print("thresholds from the chapter's table (CUDA major -> minimum driver):", table)


def may_run(image_cuda, host_driver):
    major = int(image_cuda.split(".")[0])
    drv = float(".".join(host_driver.split(".")[:2]))
    need = table.get(major)
    ok = need is not None and drv >= need
    return ok, f"CUDA {image_cuda} needs driver >= {need}; host has {host_driver} -> {'may run' if ok else 'NOT supported'}"


banner = block_after("before any command of ours, was this note from its entrypoint")
image_cuda = re.search(r"Using CUDA ([\d.]+) driver", banner).group(1)
host_driver = re.search(r"kernel driver version ([\d.]+\d)", banner).group(1)
print("recorded entrypoint banner:\n" + banner + "\n")
for cuda_v, drv in [(image_cuda, host_driver), ("12.8", host_driver), ("13.0", "575.51.03")]:   # <- edit me
    print(may_run(cuda_v, drv)[1])

# %% [markdown]
# **What to notice.** The Spark's 595 driver satisfies the CUDA 13 threshold, so the 13.4 container runs; the banner shows
# the image then also uses its own newer user-mode library (forward compatibility, §30.2). For CUDA 12.x the chapter's
# table also says "< 580 for full support", a condition the simple function above does not encode: try adding it.

# %% [markdown]
# ## 6. The chapter's `docker run`, produced by the chapter's own script
#
# `code/nvidia/run_container.sh --dry-run` builds the full command and prints it without running anything. We call it
# here with `bash`, pointing `REPO` and `HF_CACHE` at scratch paths, and compare with the line recorded on the Spark.
#
# **Say it aloud:** "`--dry-run` prints the command; nothing starts; the same script with no flag would `exec` it."
#
# **Predict first:** which flags will differ between this laptop's dry run and the Spark's? (Think: paths.)

# %%
script = CODE / "nvidia" / "run_container.sh"
env = dict(os.environ, REPO=str(SCRATCH / "file.transformer"), HF_CACHE=str(SCRATCH / "hf_cache"))
r = subprocess.run(["bash", str(script), "--dry-run"], capture_output=True, text=True, timeout=10, env=env, stdin=subprocess.DEVNULL)
here_cmd = r.stdout.strip()
spark_cmd = block_after("bash ~/file.transformer/code/nvidia/run_container.sh --dry-run\n").strip()
print("here :", here_cmd)
print("spark:", spark_cmd)
a, b = shlex.split(here_cmd), shlex.split(spark_cmd)
print("\nwords that differ:", [(x, y) for x, y in zip(a, b) if x != y], "| same length:", len(a) == len(b))

# %% [markdown]
# **What to notice.** Only the two host paths differ; every flag is identical. (`-it` is absent in both because neither
# ran from a terminal: the script adds it only when standard input is a terminal.)

# %% [markdown]
# ### Flag by flag
#
# `explain_run` splits a command line the way the shell does (`shlex.split`), then walks the words. A word starting with
# `-` is a flag; some flags take a value (the next word, or after `=`); combined short flags like `-it` are split into
# `-i` and `-t`. The first word that is not a flag is the **image**; everything after it is the **command** run inside.
#
# **Say it aloud:** "Flags before the image configure the container; words after the image are the program and its
# arguments."
#
# **Predict first:** in `... nvcr.io/nvidia/pytorch:26.09-py3 python -m pytest -q`, is `-q` a Docker flag?

# %%
FLAGS = {  # flag: (takes a value?, meaning)
    "--rm": (False, "remove the container (and its anonymous volumes) when it exits"),
    "-i": (False, "keep standard input open"),
    "-t": (False, "allocate a pseudo-terminal (with -i: an interactive shell)"),
    "-d": (False, "detached: return the terminal while the container runs"),
    "--name": (True, "the container's name, for exec/logs/stop"),
    "--gpus": (True, "GPU devices to add ('all' or device=0); handled by the NVIDIA toolkit, via CDI on the Spark"),
    "--device": (True, "add a device; with CDI a full name like nvidia.com/gpu=all"),
    "--ipc": (True, "IPC namespace; 'host' shares the host's /dev/shm (DataLoader workers)"),
    "--shm-size": (True, "size of a private /dev/shm instead of --ipc=host (default 64m)"),
    "--ulimit": (True, "resource limit <type>=<soft>[:<hard>]"),
    "-v": (True, "mount: host-path:container-path[:ro] is a bind mount; name:path is a named volume"),
    "--mount": (True, "explicit mount syntax (type=bind|volume,source=...,target=...)"),
    "-w": (True, "working directory inside the container"),
    "-e": (True, "set an environment variable inside the container"),
    "-p": (True, "publish a port: [host-ip:]host-port:container-port"),
    "--user": (True, "run as uid:gid (files written to bind mounts get your ownership)"),
    "--network": (True, "which network to join ('none' = no network)"),
    "--pull": (True, "when to pull: always | missing (default) | never"),
    "--entrypoint": (True, "replace the image's ENTRYPOINT"),
}


def explain_run(line):
    words = shlex.split(line)
    assert words[:2] == ["docker", "run"], "expects a 'docker run ...' line"
    i, rows = 2, []
    while i < len(words):
        w = words[i]
        if not w.startswith("-"):
            rows.append(("IMAGE", w, "the image; " + ", ".join(f"{k}={v}" for k, v in parse_ref(w).items() if v)))
            if words[i + 1:]:
                rows.append(("COMMAND", shlex.join(words[i + 1:]), "runs inside the container (after the image's ENTRYPOINT)"))
            break
        flag, _, inline = w.partition("=")
        if not flag.startswith("--") and len(flag) > 2:            # -it -> -i -t
            words[i:i + 1] = [f"-{c}" for c in flag[1:]]
            continue
        takes, meaning = FLAGS.get(flag, (False, "(not in this table: look it up in `docker run --help`)"))
        value = inline if inline else (words[i + 1] if takes else "")
        i += 1 if inline or not takes else 2
        if flag == "-p":
            parts = value.split(":")
            meaning += f" -> container {parts[-1]} on host {parts[-2]}" + (f", only on {parts[0]}" if len(parts) == 3 else ", ALL addresses")
        if flag == "--ulimit":
            kind_, _, lim = value.partition("=")
            meaning += f" -> {kind_}: " + ("unlimited (-1)" if lim == "-1" else f"{int(lim):,} bytes = {int(lim) / 2**20:g} MiB")
        if flag == "-v":
            parts = value.split(":")
            kind = "bind mount" if parts[0].startswith(("/", ".", "~")) else "named volume"
            meaning = f"{kind}: {parts[0]} -> {parts[1]}" + (" (read-only)" if parts[2:] == ["ro"] else " (read-write)")
        rows.append((flag, value, meaning))
    for flag, value, meaning in rows:
        print(f"{flag:11s} {value[:34]:34s} {meaning}")
    return rows


rows = explain_run(spark_cmd)

# %% [markdown]
# **What to notice.** The table reproduces the chapter's §30.6 flag table from the command itself. Two `-v` flags are
# bind mounts (the repository and the Hugging Face cache), the port is published only on loopback, and `bash` is the
# command handed to the NGC entrypoint.

# %% [markdown]
# ### The launcher's switches, compared
#
# The chapter's 🔬 Do (part A) runs the launcher for several switch combinations and checks what each requests. Here
# is the small version: three variants, each dissected, showing only the words that changed against the default.
#
# **Say it aloud:** "`--no-gpu` removes `--gpus all`; `SHM=16g` swaps `--ipc=host` for `--shm-size 16g`; `--user` adds my
# uid:gid and a writable HOME."
#
# **Predict first:** how many words does `--user` add?

# %%
def dry(*args, **extra_env):
    e = dict(env, **extra_env)
    return subprocess.run(["bash", str(script), "--dry-run", *args], capture_output=True, text=True,
                          timeout=10, env=e, stdin=subprocess.DEVNULL).stdout.strip()


from collections import Counter

base_words = Counter(shlex.split(dry()))
for label, line in [("--no-gpu", dry("--no-gpu")), ("SHM=16g", dry(SHM="16g")), ("--user", dry("--user"))]:  # <- edit me
    w = Counter(shlex.split(line))
    removed, added = list((base_words - w).elements()), list((w - base_words).elements())
    print(f"{label:9s} removed {removed}  added {added} ({len(added)} words)")

# %% [markdown]
# **What to notice.** Each switch changes exactly the words it promises and nothing else; that is the "arm
# specification" the chapter asks you to write down before comparing venv and container.

# %% [markdown]
# ## 7. `--gpus`, CDI and the NVIDIA runtime
#
# How does a GPU get into a container? On the Spark, Docker found a **CDI** specification: a YAML file that says, for a
# device name like `nvidia.com/gpu=all`, which host device files (`/dev/nvidia0`, ...) and driver libraries
# (`libcuda.so`, ...) to make visible inside the container. Docker performs those "container edits" itself when you pass
# `--gpus all` (or `--device nvidia.com/gpu=all`). No separate `nvidia` runtime is registered.
#
# We print the recorded `docker info` lines that decide this, then ask *this* machine's daemon the same questions.
# Then a pure-Python model of CDI: injecting a device is just adding host paths to the container's view.
#
# **Say it aloud:** "`--gpus` does not install CUDA; it mounts the host's driver files and device nodes into a container
# whose image already has CUDA."
#
# **Predict first:** what will `Discovered Devices` show on a laptop without an NVIDIA GPU?

# %%
spark_info = block_after("```bash\ndocker info\n")
print("recorded on the Spark (§30.4), the decisive lines:")
for line in spark_info.splitlines():
    if re.search(r"Runtimes|Default Runtime|CDI spec|/cdi$|cdi:|Architecture", line):
        print("  " + line.strip())

if LIVE:
    r = subprocess.run(["docker", "info", "--format", "{{json .}}"], capture_output=True, text=True, timeout=10)
    info = json.loads(r.stdout)
    print("\nthis machine (docker info, parsed in Python):")
    print("  Runtimes        :", sorted(info.get("Runtimes", {})))
    print("  Default Runtime :", info.get("DefaultRuntime"))
    print("  CDI spec dirs   :", info.get("CDISpecDirs"))
    print("  Discovered devs :", [d.get("ID") for d in (info.get("DiscoveredDevices") or [])] or "none")
    print("  Architecture    :", info.get("Architecture"))
else:
    print("\nRECORDED PATH: this machine's daemon was not queried.")

try:
    import torch
    print("\ntorch.cuda.is_available() here:", torch.cuda.is_available())
except ImportError:
    print("\ntorch not installed here")
inside = block_after("env | grep -E")
print("recorded inside the NGC container on the Spark:", inside.splitlines()[2])

# %% [markdown]
# **What to notice.** Both machines use plain `runc` as the default runtime. The difference is the CDI device list: the
# Spark has `nvidia.com/gpu=all`, a laptop without an NVIDIA GPU has none, so `--gpus all` here would fail rather than
# give you a GPU.

# %%
spec = {"nvidia.com/gpu=all": {"deviceNodes": ["/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-uvm"],
                               "mounts": ["/usr/lib/aarch64-linux-gnu/libcuda.so.1", "/usr/bin/nvidia-smi"],
                               "additionalGids": [44, 993]}}          # a tiny excerpt-shaped model, not the real file
image_view = {"/usr/local/cuda/lib64/libcudart.so": "CUDA runtime (in the image)", "/usr/bin/python": "python"}


def start_container(image_view, devices=()):
    view = dict(image_view)
    groups = [0]
    for d in devices:
        edits = spec[d]
        for p in edits["deviceNodes"] + edits["mounts"]:
            view[p] = "from the HOST"
        groups += edits["additionalGids"]
    return view, groups


for devices in [(), ("nvidia.com/gpu=all",)]:
    view, groups = start_container(image_view, devices)
    has_driver = any("libcuda.so" in p for p in view)
    print(f"devices={str(list(devices) or 'none'):24}  sees libcuda: {has_driver!s:5}  groups {groups}  files {len(view)}")

# %% [markdown]
# **What to notice.** Without the device the container has the CUDA *runtime* (from the image) but no `libcuda` (the
# driver library), so `torch.cuda.is_available()` would be `False`. With it, host files appear, plus groups 44 and 993:
# the chapter used exactly those extra groups in the container's `id` output to prove the injection went through CDI.

# %% [markdown]
# ## 8. Shared memory: why `--ipc=host`
#
# DataLoader workers hand batches to the main process through shared memory, `/dev/shm`, which is 64 MiB by default in
# a container. The chapter's worked example: image batches of 64 x 3 x 224 x 224 float32, 4 workers, prefetch factor 2.
#
# **Say it aloud:** "bytes in flight = batch elements x 4 bytes x workers x prefetch factor; compare with 64 MiB."
#
# **Predict first:** is that more or less than 64 MiB? What about this tutorial's text batches, 64 x 1024 int64?

# %%
def in_flight_mib(shape, bytes_per_elem, workers=4, prefetch=2):
    n = 1
    for s in shape:
        n *= s
    return n * bytes_per_elem * workers * prefetch / 2**20


SHM_DEFAULT_MIB = 64
for label, shape, bpe in [("images 64x3x224x224 fp32", (64, 3, 224, 224), 4),       # <- edit me
                          ("tokens 64x1024 int64", (64, 1024), 8)]:
    mib = in_flight_mib(shape, bpe)
    print(f"{label:26s}: {mib:7.2f} MiB in flight vs {SHM_DEFAULT_MIB} MiB /dev/shm -> {'SIGBUS risk' if mib > SHM_DEFAULT_MIB else 'fits'}")

# %% [markdown]
# **What to notice.** Images overflow the default by a wide margin; token batches fit easily. The chapter sets
# `--ipc=host` anyway, so Chapter 26's image work does not hit it.

# %% [markdown]
# ## 9. Bind mounts versus volumes, for real
#
# A **bind mount** shows a host folder you chose; a **named volume** is storage that Docker creates and manages under
# its own directory. Three experiments, each a throwaway container:
#
# 1. a read-only bind mount (`:ro`) refuses a write;
# 2. mounting an empty folder over a non-empty container directory **hides** what the image had there (the chapter's
#    warning: "the pre-existing files are obscured by the mount");
# 3. a named volume keeps data between two containers, and lives under Docker's directory, not yours. We create one with
#    a unique name and remove it at the end.
#
# **Say it aloud:** "A bind mount is my folder; a volume is Docker's folder; both outlive `--rm`; neither is in the image."
#
# **Predict first:** after mounting an empty folder at `/etc/apk`, how many files does `ls /etc/apk` show?

# %%
TAG = "nb30-" + uuid.uuid4().hex[:8]
VOLUME = f"{TAG}-vol"
mine = []


def snapshot():
    q = lambda *a: set(subprocess.run(["docker", *a], capture_output=True, text=True, timeout=10).stdout.split())
    return q("ps", "-aq", "--no-trunc"), q("image", "ls", "-q", "--no-trunc"), q("volume", "ls", "-q")


def run_mine(suffix, args, command):
    name = f"{TAG}-{suffix}"
    mine.append(name)
    try:
        return sh(["docker", "run", "--rm", "--pull=never", "--network", "none", "--name", name, *args, TINY_IMAGE, *command])
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)


host_dir, empty_dir = SCRATCH / "code", SCRATCH / "empty"
host_dir.mkdir(); empty_dir.mkdir()
(host_dir / "train.py").write_text("print('hi')\n")

if LIVE:
    before = snapshot()
    print("1) read-only bind mount")
    run_mine("ro", ["-v", f"{host_dir}:/workspace:ro"], ["sh", "-c", "cat /workspace/train.py; echo x > /workspace/new.txt"])
    print("\n2) an empty folder mounted over /etc/apk hides the image's files there")
    run_mine("plain", [], ["sh", "-c", "ls /etc/apk | wc -l"])
    run_mine("obscured", ["-v", f"{empty_dir}:/etc/apk:ro"], ["sh", "-c", "ls /etc/apk | wc -l"])
    print("\n3) a named volume outlives the container that wrote it")
    try:
        sh(["docker", "volume", "create", VOLUME])
        run_mine("vol-write", ["-v", f"{VOLUME}:/data"], ["sh", "-c", "echo checkpoint-42 > /data/ckpt.txt"])
        run_mine("vol-read", ["-v", f"{VOLUME}:/data"], ["cat", "/data/ckpt.txt"])
        sh(["docker", "volume", "inspect", VOLUME, "--format", "{{.Mountpoint}}"])
    finally:
        sh(["docker", "volume", "rm", VOLUME])
else:
    print("RECORDED PATH: the chapter's flag table rows for the two bind mounts (§30.6):")
    for flag, value, meaning in rows:
        if flag == "-v":
            print(f"  -v {value:45s} {meaning}")

# %% [markdown]
# **What to notice.** (1) `cat` works and the write fails with "Read-only file system", a non-zero exit code.
# (2) The plain container counts the image's files in `/etc/apk`; the mounted one counts zero: the files are still in the
# image, just covered. That is why you mount the repository over the *empty* `/workspace`, never over `/usr/local`.
# (3) The second container reads what the first wrote, and the volume's mountpoint is under Docker's root directory
# (`/var/lib/docker/...`), which you cannot browse without root: one reason the chapter prefers a bind mount for code.

# %% [markdown]
# ## 10. Prove the cleanup
#
# Compare containers, images and volumes with the snapshot, and filter by our unique prefix. Then delete the scratch
# folder.
#
# **Say it aloud:** "No new container, image or volume, and nothing with my prefix: the machine is as I found it."
#
# **Predict first:** would anything be left if a cell had raised an error halfway? (Look at the `finally:` blocks.)

# %%
if LIVE:
    sh(["docker", "ps", "-a", "--filter", f"name={TAG}", "--format", "{{.Names}}"])
    sh(["docker", "volume", "ls", "--filter", f"name={TAG}", "--format", "{{.Name}}"])
    after = snapshot()
    for what, b, a in zip(["containers", "images", "volumes"], before, after):
        print(f"new {what:10s} since the snapshot: {sorted(a - b) or 'none'}   (pre-existing kept: {b <= a})")
    print(f"containers this notebook started: {len(mine)}")
else:
    print("RECORDED PATH: nothing was started on this machine.")
shutil.rmtree(SCRATCH)
print("scratch folder removed:", not SCRATCH.exists())

# %% [markdown]
# **What to notice.** Every container used `--rm` and a `finally: docker rm -f <exact name>`; the volume had its own
# `finally: docker volume rm`. Cleanup is designed in, then inspected.

# %% [markdown]
# ## Try it
#
# 1. **Pin it.** Turn `nvcr.io/nvidia/pytorch:26.09-py3` into a digest-pinned reference for the Spark using the
#    recorded arm64 manifest digest, and parse it.
# 2. **Compatibility.** Extend `may_run` with the "< 580 for full support" condition for CUDA 12.x and test a 12.8 image
#    on the 595 driver.
# 3. **Dissect a new line.** Feed `explain_run` the line
#    `docker run --rm -it --gpus device=0 --shm-size=16g -v data:/data -p 8080:80 myimg:1 python train.py --lr 3e-4`.
#    Which words are Docker flags and which belong to `train.py`?
# 4. **Shared memory.** With images 64x3x224x224 fp32 and prefetch 2, what is the largest `workers` that fits in 64 MiB?

# %% [markdown]
# **Answer 1.** The digest replaces the tag as the promise; the registry and repository stay.

# %%
arm = re.search(r"(\S+@sha256:\S+)\s+MediaType: \S+\s+Platform:\s+linux/arm64", recorded_index).group(1)
print(arm)
pinned = "nvcr.io/nvidia/pytorch@" + arm.split("@")[1]
print(parse_ref(pinned))

# %% [markdown]
# **Answer 2.**

# %%
def may_run_full(image_cuda, host_driver):
    ok, msg = may_run(image_cuda, host_driver)
    major, drv = int(image_cuda.split(".")[0]), float(".".join(host_driver.split(".")[:2]))
    if ok and major == 12 and drv >= 580:
        return True, msg + " (but outside FULL support: driver >= 580)"
    return ok, msg


print(may_run_full("12.8", host_driver)[1])
print(may_run_full(image_cuda, host_driver)[1])

# %% [markdown]
# **Answer 3.** Everything after the image `myimg:1` is the command: `--lr 3e-4` belongs to `train.py`, not Docker.

# %%
_ = explain_run("docker run --rm -it --gpus device=0 --shm-size=16g -v data:/data -p 8080:80 myimg:1 python train.py --lr 3e-4")

# %% [markdown]
# **Answer 4.** Zero workers in flight is the only fit: even one worker with prefetch 2 needs two batches.

# %%
for w in range(0, 5):
    mib = in_flight_mib((64, 3, 224, 224), 4, workers=w)
    print(f"workers={w}: {mib:7.2f} MiB {'fits' if mib <= SHM_DEFAULT_MIB else 'too big'}")
