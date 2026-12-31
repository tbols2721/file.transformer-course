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
# # Notebook 0p-docker: Docker and Compose, taken apart in Python
#
# Companion to [Day 0 primer: Docker and Compose](../tutorial/00_primer_docker_compose.md).
# The lesson runs Docker on the DGX Spark. This notebook teaches the same ideas from Python, so that you can see every
# moving part: it reads the lesson's own `code/day0/compose/Dockerfile` and `compose.yaml`, takes them apart line by
# line, and builds small pure-Python models of layers, the build cache, containers, volumes and networks.
#
# **Two paths.** A cell near the top asks the Docker daemon on *this* machine whether it answers.
# - If it answers **and** the tiny `alpine:3` image is already on this machine, the notebook starts a few throwaway
#   containers (each with `--rm`, a unique `nb00p-docker-…` name, no network, and `--pull=never` so nothing downloads),
#   then proves with `docker ps -a` and `docker image ls` that it left nothing behind.
# - Otherwise it prints the lesson's recorded Spark transcript and says so. Every other cell is pure Python and runs
#   the same on every machine.
#
# The notebook never uses `sudo`, never pulls or builds an image, and never touches a container or image it did not
# create. Scratch files go to a temporary directory that is deleted at the end.
#
# **What you can tinker with**
# - `FORCE_RECORDED`: set it to `True` to see the recorded-transcript path even when Docker works here
# - the web page text in the build context: watch which build steps lose their cache
# - the order of instructions in a Dockerfile: count cache hits before and after
# - the layers of the toy image: add a file, delete a file, and see what the container sees and what the image weighs
# - the compose file: add a port or a volume and read the new line aloud
# - the number of startup samples in the timing cell
#
# **Run time:** a few seconds (each container start costs well under a second).

# %% [markdown]
# ## 0. Setup: imports, a scratch folder, and a helper that reads each command aloud
#
# This cell imports the standard tools, finds the lesson's files under `code/day0/compose/`, and creates a temporary
# folder for everything the notebook writes. It also defines `sh(...)`, a small helper that prints a command the way
# you would type it, runs it with `subprocess.run`, and prints its output and its **exit code** (0 means success).
#
# We use `subprocess.run` instead of a `!docker ...` shell escape so that the paired `.py` file stays plain Python.
#
# **Say it aloud:** "`subprocess.run(cmd, capture_output=True, text=True, timeout=...)` starts one program, waits for it
# at most `timeout` seconds, and hands me back its output as text and its exit code."
#
# **Predict first:** where on disk will the scratch folder be? (Hint: Python asks the operating system for a temporary
# directory.)

# %%
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import yaml  # PyYAML: reads YAML files such as compose.yaml

sys.path.insert(0, ".")
from nbhelpers import CODE  # the repository's code/ folder

ROOT = CODE.parent
COMPOSE_DIR = CODE / "day0" / "compose"
LESSON = ROOT / "tutorial" / "00_primer_docker_compose.md"
SCRATCH = Path(tempfile.mkdtemp(prefix="nb00p_docker_"))
print("lesson files :", COMPOSE_DIR.relative_to(ROOT), sorted(p.name for p in COMPOSE_DIR.iterdir()))
print("scratch dir  :", SCRATCH)


def sh(cmd, timeout=20, cwd=None, show=True):
    """Run one command (a list of words), print it as you would type it, then its output and exit code."""
    if show:
        print("$", shlex.join(cmd))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except FileNotFoundError:
        print("  (program not found)")
        return None
    except subprocess.TimeoutExpired:
        print(f"  (no answer within {timeout} s)")
        return None
    if show:
        for line in (r.stdout + r.stderr).rstrip().splitlines():
            print("  " + line)
        print(f"  [exit code {r.returncode}]")
    return r


# %% [markdown]
# **What to notice.** The scratch folder lives under your system's temporary directory, not in the repository. Nothing
# this notebook writes lands in `work/`, `runs/` or `tutorial/`.

# %% [markdown]
# ## 1. Does Docker answer on this machine?
#
# Docker has two halves. The **client** is the `docker` program you type. The **daemon** is a background service that
# actually creates containers. The client can exist while the daemon is stopped, or while you lack permission to talk
# to it (the daemon listens on a socket file, `/var/run/docker.sock`, that only members of the `docker` group may open).
#
# So we ask both halves, with a short timeout so a missing daemon cannot hang the notebook:
# 1. `docker version --format '{{.Client.Version}} / {{.Server.Version}}'` prints both version numbers only if the
#    daemon answered (lesson entry 1);
# 2. `docker image ls` lists the images already stored here, so we can check for `alpine:3` **without** pulling it.
#
# **Say it aloud:** "The client printing a version proves only that the client exists. The *server* version proves the
# daemon answered me."
#
# **Predict first:** on a laptop without the `docker` group, which of the two lines fails?

# %%
FORCE_RECORDED = False   # <- edit me: True shows the recorded Spark path even if Docker works here
TINY_IMAGE = "alpine:3"  # the only image this notebook will run; it must already be present

docker_path = shutil.which("docker")
print("docker client program:", docker_path)
version = sh(["docker", "version", "--format", "{{.Client.Version}} / {{.Server.Version}}"], timeout=8) if docker_path else None
daemon_ok = bool(version and version.returncode == 0 and "/" in version.stdout and version.stdout.split("/")[1].strip())

images = []
if daemon_ok:
    listing = sh(["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"], timeout=8)
    images = listing.stdout.split() if listing and listing.returncode == 0 else []

LIVE = daemon_ok and TINY_IMAGE in images and not FORCE_RECORDED
print()
print("daemon answered        :", daemon_ok)
print(f"{TINY_IMAGE} already here :", TINY_IMAGE in images)
print("FORCE_RECORDED         :", FORCE_RECORDED)
print("=> path taken          :", "LIVE (real containers on this machine)" if LIVE
      else "RECORDED (the lesson's Spark transcript)")

# %% [markdown]
# **What to notice.** The decision `LIVE` needs three things at once: a daemon that answers, the tiny image already on
# disk, and you not asking for the recorded path. If any one fails, every later Docker cell prints the lesson's recorded
# output instead, and still runs without an error. Read the `[exit code ...]` line: a non-zero code from `docker version`
# usually reads "permission denied ... docker.sock" or "Cannot connect to the Docker daemon".

# %% [markdown]
# ## 2. The lesson's recorded commands, read back from the lesson itself
#
# The lesson's section 2 lists twenty everyday commands, each with the output the author captured on the Spark. Rather
# than retype them, this cell reads `tutorial/00_primer_docker_compose.md`, finds each `### N. title` entry, and pulls out
# the command and the recorded output. Later cells use `recorded(n)` whenever Docker is not available here.
#
# **Say it aloud:** "A regular expression finds the backticked command after `[run on the Spark]` and the text after
# `Output`."
#
# **Predict first:** which entries print "none"? (Think about commands that succeed silently.)

# %%
def lesson_entries(path=LESSON):
    """Return {n: (title, command, output)} for the twenty '### N. title' entries of the primer's section 2."""
    text = path.read_text(encoding="utf-8")
    sec = text.split("## 2. The 20 things", 1)[1].split("## 3. Do it now", 1)[0]
    out = {}
    for block in re.split(r"\n### ", sec)[1:]:
        head, _, body = block.partition("\n")
        n, title = head.split(". ", 1)
        cmd = re.search(r"\*\*\[run on the Spark\]\*\* `(.+?)`\s*$", body, re.M)
        res = re.search(r"\*\*(?:Output|Observed)[^*]*\*\*\s*(.+?)\s*$", body, re.M)
        out[int(n)] = (title, cmd.group(1) if cmd else "", res.group(1).strip("` ") if res else "")
    return out


ENTRIES = lesson_entries()


def recorded(n):
    title, cmd, output = ENTRIES[n]
    print(f"[recorded on the Spark, lesson entry {n}: {title}]")
    print("$", cmd)
    print(" ", output)


print(f"found {len(ENTRIES)} entries in the lesson")
for n in (1, 2, 4, 7, 8, 9, 10, 11, 12):
    recorded(n)

# %% [markdown]
# **What to notice.** Entries 7 to 12 are one story: start a detached container (the output is only a long ID, a
# receipt), list it, read its log, run a second process inside it, stop it, remove it. "Stopped" and "removed" are two
# different states; only `rm` (or `--rm` at start) deletes the container's private files.

# %% [markdown]
# ## 3. The four nouns: image, container, volume, network
#
# Before any Dockerfile, fix the vocabulary with a model you can poke. We represent:
#
# - a **layer** as a Python `dict` that maps a file path to its content;
# - an **image** as a *list* of layers, read from bottom (first) to top (last), plus some settings (`config`);
# - a **container** as that image's layers plus one more, private, **writable** layer on top, plus a running process;
# - a **volume** as a separate `dict` that lives outside every container, mounted at a path;
# - a **network** as a small phone book from service names to addresses.
#
# The rule that makes layers work is the **overlay**: to read a path, look in the top layer first, then the one below,
# and so on. The first layer that has the path wins. A special marker, a **whiteout**, in a higher layer means "this
# file is deleted from here up".
#
# **Say it aloud:** "The merged view is the layers overlaid in order; a later layer hides an earlier file with the same
# path."
#
# **Predict first:** if layer 0 has `/app/index.html = "v1"` and layer 2 has `/app/index.html = "v2"`, what does a
# process in the container read?

# %%
WHITEOUT = object()   # marker: "deleted in this layer"


def merged_view(layers):
    """Overlay the layers bottom to top; return {path: content} as a process inside the container would see it."""
    view = {}
    for layer in layers:                      # bottom first, so later layers overwrite earlier ones
        for path, content in layer.items():
            if content is WHITEOUT:
                view.pop(path, None)
            else:
                view[path] = content
    return view


def stored_bytes(layers):
    """What the image weighs on disk: every layer is kept, even content that a later layer hides or deletes."""
    return sum(len(c) for layer in layers for c in layer.values() if c is not WHITEOUT)


base = {"/etc/os-release": "Alpine Linux", "/bin/sh": "x" * 800, "/tmp/build-cache.bin": "y" * 5000}  # <- edit me
app_v1 = {"/app/index.html": "<h1>v1</h1>"}                                                           # <- edit me
app_v2 = {"/app/index.html": "<h1>v2</h1>", "/tmp/build-cache.bin": WHITEOUT}                         # <- edit me
image = [base, app_v1, app_v2]

for path, content in sorted(merged_view(image).items()):
    print(f"{path:22s} -> {content[:30]!r}{' ...' if len(content) > 30 else ''}")
print("\nbytes a process can see :", sum(len(c) for c in merged_view(image).values()))
print("bytes the image stores  :", stored_bytes(image))

# %% [markdown]
# **What to notice.** `/app/index.html` reads `v2`: the top layer hides the earlier copy. `/tmp/build-cache.bin` has
# vanished from the view, yet the image still *stores* it, because layer 0 is unchanged and kept. That is why deleting a
# big file in a later `RUN` line never makes an image smaller; you must avoid creating it in the same layer instead.

# %% [markdown]
# ### A container is the image plus one writable layer
#
# Now start a "container": copy nothing, just put a new empty dict on top. Writes go only into that dict. Removing the
# container throws the dict away; the image layers below are never modified. A volume is a separate dict that we
# "mount" at `/data`: writes under `/data` go there, and it survives the container.
#
# **Say it aloud:** "A container writes into its own top layer; the image is read-only; a volume lives outside both."
#
# **Predict first:** after `container_rm`, does a second container see `/app/notes.txt`? Does it see `/data/result.txt`?

# %%
volume = {}                                  # a named volume: lives outside every container


def container_create(image):
    return {"layers": image, "writable": {}}


def container_write(c, path, content):
    if path.startswith("/data/"):
        volume[path] = content               # the mount sends this write to the volume
    else:
        c["writable"][path] = content        # everything else lands in the private top layer


def container_read(c):
    view = merged_view(c["layers"] + [c["writable"]])
    view.update(volume)                      # the mounted volume appears at /data
    return view


c1 = container_create(image)
container_write(c1, "/app/notes.txt", "written inside container 1")
container_write(c1, "/data/result.txt", "accuracy=0.91")
print("container 1 sees:", sorted(container_read(c1)))
c1 = None                                    # container_rm: its writable layer is gone
c2 = container_create(image)
print("container 2 sees:", sorted(container_read(c2)))
print("image layers changed? ", merged_view(image) != merged_view([base, app_v1, app_v2]))

# %% [markdown]
# **What to notice.** Container 2 sees `/data/result.txt` (the volume survived) but not `/app/notes.txt` (it died with
# container 1's writable layer). The image is identical before and after. This is the lesson's misconception box in
# code: stopping or removing a container never changes its image.
#
# A **bind mount** is the same idea as the volume, except the "dict" is a real folder on the host that you chose
# (`-v "$PWD:/workspace:ro"` in the lesson). A **network** is the phone book that lets one container find another by a
# name; section 6 builds it from the compose file.

# %% [markdown]
# ## 4. The Dockerfile, instruction by instruction
#
# A **Dockerfile** is a recipe for an image. Each line starts with an **instruction** word (`FROM`, `COPY`, `CMD`, ...)
# followed by its arguments. We copy the lesson's real Dockerfile and its `site/` folder (the **build context**: the
# files a `COPY` may read) into the scratch folder, then parse it with a dozen lines of Python.
#
# **Say it aloud:** "Each instruction either adds a filesystem layer (`FROM` brings the base layers, `RUN`, `COPY` and
# `ADD` add new ones) or only records a setting in the image's configuration."
#
# **Predict first:** of the ten lines, how many add a layer of files?

# %%
ctx = SCRATCH / "context"
shutil.copytree(COMPOSE_DIR, ctx)            # Dockerfile, compose.yaml, client.sh, site/index.html
dockerfile_text = (ctx / "Dockerfile").read_text()
print(dockerfile_text)


def parse_dockerfile(text):
    """Return a list of (INSTRUCTION, arguments) pairs; joins '\\' continuations and skips comments."""
    joined = re.sub(r"\\\n", " ", text)
    steps = []
    for line in joined.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            word, _, args = line.partition(" ")
            steps.append((word.upper(), args.strip()))
    return steps


MEANING = {
    "FROM": ("base layers", "start from this image's layers; everything after builds on top"),
    "RUN": ("NEW LAYER", "run a shell command at build time; the files it changes become a layer"),
    "COPY": ("NEW LAYER", "copy files from the build context into the image"),
    "ADD": ("NEW LAYER", "like COPY, plus URL download and archive unpacking (prefer COPY)"),
    "WORKDIR": ("setting", "the directory later instructions and the process start in (created if missing)"),
    "ENV": ("setting", "a default environment variable for build steps and for the process"),
    "LABEL": ("setting", "descriptive metadata; changes no file"),
    "EXPOSE": ("setting", "documents the listening port; it does NOT publish a host port"),
    "USER": ("setting", "the user (here numeric UID:GID) the process runs as"),
    "STOPSIGNAL": ("setting", "the signal `docker stop` sends first"),
    "CMD": ("setting", "the default command when the container starts"),
    "ENTRYPOINT": ("setting", "the fixed program; CMD becomes its default arguments"),
    "ARG": ("setting", "a build-time variable"),
    "HEALTHCHECK": ("setting", "a command Docker runs to judge the process healthy"),
}

steps = parse_dockerfile(dockerfile_text)
for i, (word, args) in enumerate(steps, 1):
    kind, meaning = MEANING.get(word, ("?", "not in this table"))
    form = ""
    if word in ("CMD", "ENTRYPOINT"):
        form = "  [exec form: a JSON list, no shell in between]" if args.startswith("[") else "  [shell form: run by /bin/sh -c]"
    print(f"{i:2d}. {word:11s} {kind:11s} {args}")
    print(f"    {'':11s} {'':11s} -> {meaning}{form}")
n_layers = sum(MEANING.get(w, ("",))[0] == "NEW LAYER" for w, _ in steps)
print(f"\ninstructions: {len(steps)}; new file layers on top of the base: {n_layers}")

# %% [markdown]
# **What to notice.** Only `COPY site/index.html /app/index.html` adds files; the rest are settings stored in the
# image's configuration (the lesson's `docker image inspect ... '{{.Config.User}} {{.Config.WorkingDir}}'` reads two of
# them back: `65534:65534 /app`). `CMD [...]` is the **exec form**: Docker starts `python` directly, so `docker stop`'s
# signal reaches Python rather than an intermediate shell.

# %% [markdown]
# ## 5. Why the build cache hits or misses
#
# `docker build` remembers each finished step. Before running a step it computes a **cache key** from three things:
# the key of the step before it (its *parent*), the instruction text, and, for `COPY`/`ADD`, a checksum of the files
# copied. If an identical key is in the cache, the step is skipped and its stored layer reused ("CACHED" in the build
# output). Because each key includes its parent's key, **one miss forces every later step to miss too**.
#
# **Say it aloud:** "key = hash(parent key, instruction, checksum of copied files); a miss at step k invalidates steps k
# onward."
#
# **Predict first:** after you change one word in `site/index.html`, which of the ten steps miss?

# %%
def files_for(word, args, context):
    """The checksum input for COPY/ADD: the content of every matched source file in the context."""
    if word not in ("COPY", "ADD"):
        return ""
    sources = args.split()[:-1]                      # last word is the destination
    blob = ""
    for src in sources:
        for p in sorted(context.glob(src if src != "." else "**/*")):
            if p.is_file():
                blob += f"{p.relative_to(context)}:{p.read_text()}"
    return blob


def build(steps, context, cache, costs=None):
    """Simulate a build: return a list of (step, HIT/miss) and the total seconds spent on misses."""
    parent, report, spent = "", [], 0.0
    for word, args in steps:
        key = hashlib.sha256((parent + word + args + files_for(word, args, context)).encode()).hexdigest()[:12]
        hit = key in cache
        cache.add(key)
        cost = (costs or {}).get(word, 0.0)
        spent += 0 if hit else cost
        report.append((f"{word} {args}"[:58], "HIT " if hit else "miss", key))
        parent = key
    return report, spent


def show(report, label):
    print(label)
    for text, status, key in report:
        print(f"   {status}  {key}  {text}")
    print(f"   -> {sum(s == 'HIT ' for _, s, _ in report)} of {len(report)} steps came from the cache\n")


cache = set()
show(build(steps, ctx, cache)[0], "build 1 (empty cache):")
show(build(steps, ctx, cache)[0], "build 2 (nothing changed):")
(ctx / "site" / "index.html").write_text("<h1>Day 0: I changed this page.</h1>\n")   # <- edit me
show(build(steps, ctx, cache)[0], "build 3 (index.html edited):")

# %% [markdown]
# **What to notice.** Build 2 is all hits. In build 3 the first five steps still hit, `COPY` misses because the
# checksum of `index.html` changed, and every step after it misses because its parent key changed, even though their
# text is identical. Here those later steps are only settings, so the misses cost almost nothing. The next cell shows a
# case where they cost a lot.

# %% [markdown]
# ### Reordering instructions changes the cache hits
#
# A typical Python project image installs packages (slow) and copies your code (changes every few minutes). Below are
# two orders of the same instructions. The costs are **made-up seconds** you can edit; they only say "installing
# packages is slow, everything else is quick". We build each order once, edit `train.py`, and build again.
#
# **Say it aloud:** "Put what changes rarely (the package list) above what changes often (my code), so an edit to my code
# misses only the steps after the code copy."
#
# **Predict first:** after editing `train.py`, which order re-runs `pip install`?

# %%
proj = SCRATCH / "project"
proj.mkdir()
(proj / "requirements.txt").write_text("numpy\n")
(proj / "train.py").write_text("print('epoch 1')\n")
costs = {"RUN": 40.0, "COPY": 0.5, "FROM": 0.0}                                       # <- edit me (made-up seconds)

slow_order = parse_dockerfile("""FROM python:3.12-slim
WORKDIR /app
COPY . /app
RUN pip install -r requirements.txt
CMD ["python", "train.py"]""")
fast_order = parse_dockerfile("""FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt /app/
RUN pip install -r requirements.txt
COPY . /app
CMD ["python", "train.py"]""")

results = {}
for name, order in [("code copied first", slow_order), ("requirements first", fast_order)]:
    cache = set()
    build(order, proj, cache, costs)                                                  # first build fills the cache
    (proj / "train.py").write_text("print('epoch 1'); print('epoch 2')\n")            # <- edit me: your code edit
    report, spent = build(order, proj, cache, costs)
    show(report, f"{name}: rebuild after editing train.py")
    results[name] = spent
    (proj / "train.py").write_text("print('epoch 1')\n")                              # reset for the next order
for name, spent in results.items():
    print(f"{name:20s}: {spent:5.1f} made-up seconds spent on cache misses")

# %% [markdown]
# **What to notice.** With the code copied first, `COPY . /app` misses (its files changed) and drags `RUN pip install`
# down with it. With the requirements copied first, the install step's parent is the `requirements.txt` copy, whose
# checksum did not change, so the install is a hit and only the final copy re-runs. Same instructions, different order,
# very different rebuild time. Chapter 30 §30.11 uses exactly this pattern.

# %% [markdown]
# ## 6. The compose file, read aloud
#
# **Compose** describes several containers (called **services**) and how they connect, in one YAML file. **YAML** is an
# indentation-based format; PyYAML turns it into ordinary Python dicts and lists. We load the lesson's
# `compose.yaml` and print each service in plain words.
#
# Three spellings to decode:
# - a port `'127.0.0.1:8765:8000'` is *host address : host port : container port*;
# - a volume `./site:/site:ro` is *source : target : mode*; a source starting with `.` or `/` is a **bind mount** of a
#   host path (relative paths are relative to the compose file's folder); a bare name would be a named **volume**;
# - `depends_on: {web: {condition: service_healthy}}` means "start me only after `web` passes its healthcheck".
#
# **Say it aloud:** "`127.0.0.1:8765:8000` publishes container port 8000 on host port 8765, reachable only from the host
# itself."
#
# **Predict first:** what does a bare `'8765:8000'` (two parts) change?

# %%
compose = yaml.safe_load((ctx / "compose.yaml").read_text())
project = compose.get("name", ctx.name)


def read_port(spec):
    parts = str(spec).split(":")
    if len(parts) == 3:
        ip, host, cont = parts
        where = ("only from this host (loopback)" if ip.startswith("127.")
                 else "on ALL host addresses (0.0.0.0 means every address)" if ip == "0.0.0.0"
                 else f"on host address {ip}")
        return f"container port {cont} -> host port {host}, reachable {where}"
    if len(parts) == 2:
        return f"container port {parts[1]} -> host port {parts[0]} on ALL host addresses (other machines may connect)"
    return f"container port {parts[0]} -> a random free host port"


def read_volume(spec):
    parts = spec.split(":")
    src, dst = parts[0], parts[1]
    mode = "read-only" if parts[2:] == ["ro"] else "read-write"
    if src.startswith((".", "/")):
        host = (ctx / src).resolve() if src.startswith(".") else Path(src)
        return f"bind mount: host {host.relative_to(ctx.resolve()) if src.startswith('.') else host} -> {dst} ({mode})"
    return f"named volume '{src}' -> {dst} ({mode})"


print(f"project name: {project}  (Compose prefixes networks with it: {project}_default)\n")
for svc, spec in compose["services"].items():
    print(f"service '{svc}':")
    print(f"  runs image {spec['image']} as container '{spec.get('container_name', project + '-' + svc + '-1')}'")
    if "command" in spec:
        print(f"  starts: {shlex.join(map(str, spec['command']))}")
    if "working_dir" in spec:
        print(f"  starting directory: {spec['working_dir']}")
    for p in spec.get("ports", []):
        print(f"  port   {p!r:22s} = {read_port(p)}")
    for v in spec.get("volumes", []):
        print(f"  volume {v!r:22s} = {read_volume(v)}")
    for dep, cond in spec.get("depends_on", {}).items():
        print(f"  waits for '{dep}' until: {cond.get('condition')}")
    if "healthcheck" in spec:
        hc = spec["healthcheck"]
        print(f"  healthcheck every {hc['interval']}, timeout {hc['timeout']}, up to {hc['retries']} retries")
    print()
print("try the two-part spelling:", read_port("8765:8000"))

# %% [markdown]
# **What to notice.** The lesson's `docker compose config --services` printed `web` then `client`; the same two names
# come out of the dict. The web server binds `0.0.0.0` *inside* its container (so the client can reach it), while the
# published port is limited to `127.0.0.1` *on the host*. Those are two different machines' addresses.

# %% [markdown]
# ### The network: why the client asks for `web:8000`
#
# Compose puts both services on one network named `<project>_default` and runs a small name server on it. Each service
# name resolves to that container's address *on that network*. `127.0.0.1` inside a container means **that container
# itself**. The model below is a phone book; the addresses are invented, only the lookup rule matters.
#
# **Say it aloud:** "Inside the client, `web` resolves to the web container; `127.0.0.1` resolves to the client."
#
# **Predict first:** what does the host's `curl http://web:8000/` resolve to?

# %%
network = {"name": f"{project}_default",
           "dns": {svc: f"172.18.0.{i + 2}" for i, svc in enumerate(compose["services"])}}  # invented addresses


def resolve(name, asked_from):
    if name in ("127.0.0.1", "localhost"):
        return f"{asked_from} itself"
    if asked_from == "host":
        return "unknown name (the host is not on the compose network's name server)"
    return network["dns"].get(name, "unknown name")


print("network:", network["name"], network["dns"])
for name, who in [("web", "client"), ("127.0.0.1", "client"), ("web", "host"), ("127.0.0.1", "host")]:
    print(f"from {who:6s}: {name:10s} -> {resolve(name, who)}")

# %% [markdown]
# **What to notice.** The host reaches the page through the *published* port `127.0.0.1:8765`; the client reaches it
# through the *service name and container port* `web:8000`. That is the lesson's check-yourself question 2.

# %% [markdown]
# ## 7. A real container, if this machine allows it
#
# Now the live part. First we record what already exists (`docker ps -a` lists every container, running or stopped;
# `docker image ls` every image), so that at the end we can prove we added nothing. Our containers get a unique name
# `nb00p-docker-<random>`, so they can never collide with someone else's.
#
# The run below uses these flags, read aloud:
# - `--rm`: remove the container when its process exits;
# - `--pull=never`: fail rather than download if the image is missing;
# - `--network none`: no network at all (this demo needs none);
# - `--name ...`: our unique name;
# - `alpine:3`: the image; everything after it is the command to run inside.
#
# Inside, the command prints the lesson's line, the **kernel** version (`uname -r`) and the distribution name. We also
# print the host's kernel version from Python.
#
# **Say it aloud:** "If a container were a separate computer, it would report its own kernel. A container is a process
# on the host's kernel, so `uname -r` must match the host."
#
# **Predict first:** will the two kernel strings match? Will the distribution names match?

# %%
TAG = "nb00p-docker-" + uuid.uuid4().hex[:8]
mine = []                                        # names of containers this notebook starts


def snapshot():
    ps = subprocess.run(["docker", "ps", "-aq", "--no-trunc"], capture_output=True, text=True, timeout=10).stdout.split()
    im = subprocess.run(["docker", "image", "ls", "-q", "--no-trunc"], capture_output=True, text=True, timeout=10).stdout.split()
    return set(ps), set(im)


def run_mine(suffix, args, command, timeout=30):
    """docker run --rm --pull=never --network none --name <unique> [args] alpine:3 <command>; always clean up."""
    name = f"{TAG}-{suffix}"
    mine.append(name)
    try:
        return sh(["docker", "run", "--rm", "--pull=never", "--network", "none", "--name", name, *args, TINY_IMAGE, *command],
                  timeout=timeout)
    finally:  # if the client timed out, the daemon may still hold the container: remove only our exact name
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)


if LIVE:
    before = snapshot()
    print(f"before: {len(before[0])} containers, {len(before[1])} image IDs on this machine (not ours; untouched)\n")
    run_mine("hello", [], ["sh", "-c", 'printf "alpine shell ready\\n"; echo "kernel: $(uname -r)"; '
                                       'grep PRETTY_NAME /etc/os-release'])
    print("\nhost kernel:", os.uname().release)
    host_os = Path("/etc/os-release").read_text() if Path("/etc/os-release").exists() else ""
    print("host", next((l for l in host_os.splitlines() if l.startswith("PRETTY_NAME")), "PRETTY_NAME unknown"))
else:
    print("RECORDED PATH: Docker is not usable here (or FORCE_RECORDED is True), so this is the lesson's Spark transcript.\n")
    print("$ docker run --rm --name day0-shell alpine:3 sh -c 'printf \"alpine shell ready\\n\"'")
    text = LESSON.read_text()
    print(" ", re.search(r"\*\*Observed output:\*\* `(.+?)`", text).group(1))
    print("\nhost kernel here:", os.uname().release, "(a container started here would report this same string)")

# %% [markdown]
# **What to notice.** On the live path the kernel line from inside the container equals the host's, while the
# distribution name differs (Alpine inside, your host's Linux outside). The image supplied the *files*; the host
# supplied the *kernel*. That is the lesson's one-sentence model, demonstrated.

# %% [markdown]
# ### Bind mount, ownership, and the private writable layer
#
# Three facts in one cell:
# 1. A **bind mount** `-v <host folder>:/data` shows a host folder inside the container. We write `hello.txt` from
#    Python, and the container reads it.
# 2. `--user <uid>:<gid>` makes the container write as *you*, so the file it creates on the host is owned by you, not
#    by root (lesson entry 14). We check the owner's numeric ID from Python with `os.stat`.
# 3. A file written *outside* the mount goes into that container's private writable layer. A second container from
#    the same image does not see it.
#
# **Say it aloud:** "Writes under the mount reach the host; writes anywhere else die with the container."
#
# **Predict first:** what exit code does the second container's `cat /tmp/private.txt` return?

# %%
shared = SCRATCH / "shared"
shared.mkdir()
(shared / "hello.txt").write_text("written by the host, read by the container\n")
uid, gid = os.getuid(), os.getgid()

if LIVE:
    run_mine("mount", ["--user", f"{uid}:{gid}", "-v", f"{shared}:/data"],
             ["sh", "-c", "cat /data/hello.txt; echo from-container > /data/out.txt; echo private > /tmp/private.txt; "
                          "echo wrote both"])
    out = shared / "out.txt"
    print(f"\nhost sees out.txt: {out.exists()}; owner uid {out.stat().st_uid} (you are uid {uid})")
    print("\nA second container, same image, looks for the first one's private file:")
    r = run_mine("second", [], ["cat", "/tmp/private.txt"])
else:
    print("RECORDED PATH (lesson entries 13 and 14):")
    recorded(13)
    recorded(14)
    print(f"\n(this machine's uid:gid would be {uid}:{gid})")

# %% [markdown]
# **What to notice.** The host file came back owned by your own UID because of `--user`. Without it the container
# would have run as UID 0 and left a root-owned file in your folder. The second container's `cat` fails with a non-zero
# exit code: `/tmp/private.txt` lived only in the first container's writable layer, which `--rm` deleted. The volume model
# of section 3 predicted all three outcomes.

# %% [markdown]
# ## 8. How long does a container take to start?
#
# The lesson's 🔬 measurement compares starting a no-op Python inside a cached container with starting the venv's Python
# directly. Here we print the lesson's recorded Spark numbers (read from the reference run's `summary.txt`), then, on the
# live path, take a small measurement on this machine. The payload differs: `python:3.12-slim` is not on this laptop,
# so we time `alpine:3` running `true` (a program that does nothing) against `.venv/bin/python -c pass`. Treat it as a
# sanity check of the order of magnitude, not a replication.
#
# **Say it aloud:** "ratio = median container start / median venv start; the median ignores one odd sample, a mean would
# not."
#
# **Predict first:** is this laptop's ratio closer to 2x, 20x or 200x?

# %%
summary = (ROOT / "runs/research/reference/ch00/primer_docker_compose/summary.txt").read_text()
ratios = [float(x) for x in re.findall(r"container_over_venv=([\d.]+)x", summary)]
mid = statistics.median(ratios)
print("recorded on the Spark (three runs):", ratios)
print(f"all within +-20% of the middle value {mid}: {all(abs(r - mid) / mid <= 0.20 for r in ratios)}")

N_SAMPLES = 3   # <- edit me


def timed(cmd):
    t = time.perf_counter()
    subprocess.run(cmd, check=True, capture_output=True, timeout=30)
    return (time.perf_counter() - t) * 1000


if LIVE:
    venv_cmd = [str(ROOT / ".venv/bin/python"), "-c", "pass"]
    name = f"{TAG}-timing"
    mine.append(name)
    box_cmd = ["docker", "run", "--rm", "--pull=never", "--network", "none", "--name", name, TINY_IMAGE, "true"]
    try:
        timed(venv_cmd); timed(box_cmd)                       # one untimed warm-up each
        v = [timed(venv_cmd) for _ in range(N_SAMPLES)]
        c = [timed(box_cmd) for _ in range(N_SAMPLES)]
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
    print(f"\nthis machine, venv python -c pass : median {statistics.median(v):7.1f} ms  samples {[round(x, 1) for x in v]}")
    print(f"this machine, alpine:3 true       : median {statistics.median(c):7.1f} ms  samples {[round(x, 1) for x in c]}")
    print(f"ratio here: {statistics.median(c) / statistics.median(v):.1f}x  (different payload and machine: not comparable 1:1)")
else:
    print("\nRECORDED PATH: no measurement on this machine; the Spark numbers above are the lesson's evidence.")

# %% [markdown]
# **What to notice.** The Spark's three ratios agree closely, so a single run's ratio was quotable there. On the live
# path your laptop's ratio is also "tens of times", a few hundred milliseconds per start, which is nothing next to an
# hour of training and a lot next to a thousand tiny evaluation jobs.

# %% [markdown]
# ## 9. Prove the cleanup
#
# The lesson's rule: never assume cleanup, inspect it. We compare the container and image lists with the snapshot from
# section 7, and we filter `docker ps -a` by our unique name prefix. Both must come back empty. Then we delete the
# scratch folder.
#
# **Say it aloud:** "`docker ps -a --filter name=<my prefix>` printing nothing, and no new image ID, is the evidence that I
# left the machine as I found it."
#
# **Predict first:** would `docker image ls` show a new image? (Did we pull or build anything?)

# %%
if LIVE:
    sh(["docker", "ps", "-a", "--filter", f"name={TAG}", "--format", "{{.Names}}"])
    after = snapshot()
    new_containers = after[0] - before[0]
    new_images = after[1] - before[1]
    print(f"\ncontainers this notebook started: {len(mine)} ({', '.join(m.removeprefix(TAG + '-') for m in mine)})")
    print("new containers since the snapshot:", sorted(new_containers) or "none")
    print("new images since the snapshot    :", sorted(new_images) or "none")
    print("others' containers untouched     :", before[0] <= after[0])
else:
    print("RECORDED PATH: the lesson's cleanup proof (entry 20 and section 3, minutes 25-30):")
    recorded(20)
    print("then `docker ps -a --filter name=day0- --format '{{.Names}}'` printed no output, exit 0")
shutil.rmtree(SCRATCH)
print("scratch folder removed:", not SCRATCH.exists())

# %% [markdown]
# **What to notice.** "none" twice, and the earlier containers are still there: we removed only our own exact names. If
# another program on the machine started a container during these few seconds it would appear under "new containers";
# the name filter line is the check that is about *us*.

# %% [markdown]
# ## Try it
#
# Each exercise says what to change. Predict the result in one sentence first, then run the answer cell below it.
#
# 1. **Layer order.** In section 3, swap `app_v1` and `app_v2` in the `image` list. What does `/app/index.html` read, and
#    does `/tmp/build-cache.bin` come back?
# 2. **Cache.** In the simple Dockerfile, insert `RUN echo hello` right after `FROM`. On a rebuild after editing
#    `index.html`, how many steps hit?
# 3. **Ports.** Read aloud `'0.0.0.0:8080:80'`, `'9000:9000'` and `'5000'`.
# 4. **Image weight.** Add a 10 000-character file in one layer and a whiteout for it in the next. How much does the
#    stored size grow, and how much does the visible size grow?
# 5. **Volumes vs bind mounts.** Classify `data:/data`, `./out:/out` and `/scratch:/scratch:ro`.

# %% [markdown]
# **Answer 1.** Now `app_v1` is on top: the page reads `v1`, and the whiteout in `app_v2` is *below* nothing that
# re-adds the file, so the cache file stays deleted. Order matters only for paths that more than one layer touches.

# %%
for path, content in sorted(merged_view([base, app_v2, app_v1]).items()):
    print(f"{path:22s} -> {content[:30]!r}")

# %% [markdown]
# **Answer 2.** The extra `RUN` sits above `COPY` and its text never changes, so it hits; the misses still start at `COPY`.

# %%
ctx2 = Path(tempfile.mkdtemp(prefix="nb00p_docker_try_"))
(ctx2 / "site").mkdir()
(ctx2 / "site" / "index.html").write_text("v1")
steps2 = [steps[0], ("RUN", "echo hello")] + steps[1:]
cache2 = set()
build(steps2, ctx2, cache2)
(ctx2 / "site" / "index.html").write_text("v2")
show(build(steps2, ctx2, cache2)[0], "rebuild after the edit:")
shutil.rmtree(ctx2)

# %% [markdown]
# **Answer 3.**

# %%
for p in ["0.0.0.0:8080:80", "9000:9000", "5000"]:
    print(f"{p!r:18s} {read_port(p)}")

# %% [markdown]
# **Answer 4.** The stored size grows by the full file; the visible size does not grow at all.

# %%
big = {"/tmp/big.bin": "z" * 10_000}
gone = {"/tmp/big.bin": WHITEOUT}
before_layers, after_layers = image, image + [big, gone]
print("stored  grows by", stored_bytes(after_layers) - stored_bytes(before_layers))
print("visible grows by", sum(map(len, merged_view(after_layers).values())) - sum(map(len, merged_view(before_layers).values())))

# %% [markdown]
# **Answer 5.** `ctx` is gone (section 9 deleted the scratch folder), so we only classify the spellings; a source that
# starts with `.` or `/` is a host path (bind mount), a bare name is a Docker-managed volume.

# %%
for v in ["data:/data", "./out:/out", "/scratch:/scratch:ro"]:
    src, dst, *mode = v.split(":")
    kind = "bind mount of a host path" if src.startswith((".", "/")) else "named volume (Docker manages its storage)"
    print(f"{v!r:24s} {kind}, target {dst}, {'read-only' if mode == ['ro'] else 'read-write'}")
