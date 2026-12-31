# Day 0 primer: Docker and Compose

> **Time:** ~90 min · **You need:** a laptop terminal, SSH access to `learner@192.0.2.11`, the Spark's existing Docker installation, and `~/file.transformer` · **Deep dive:** Chapter 30; Chapter 27b §27b.8–§27b.9. · notebook: [notebooks/nb00p_docker_compose.ipynb](../notebooks/nb00p_docker_compose.ipynb)

Your goal today is concrete: run a small program in a container, let that program see the tutorial files, make two containers exchange a web request, and remove your demo containers afterward. You do not need to install Docker, change the Spark's configuration, or start a training run. Leave the existing machine setup alone.

A **terminal** is the window where you type commands and read results. A **shell** is the program interpreting those commands; on the Spark you normally use Bash. A **host** is the machine running a container. Here the host is the Spark, even when your fingers are on the laptop. **SSH**, Secure Shell, connects your laptop terminal to a shell on that host. Once connected, commands run remotely until you type `exit`.

Read the model and scan the twenty entries, then spend roughly thirty minutes on “Do it now.” Use the remaining time for the experiment, recovery table, and questions. You can return to the entries as a reference; they are not twenty unrelated exercises. Some require a container started by an earlier entry, and the guided sequence supplies that order.

All captured results below are **[run on the Spark]**, dated 2026-10-06. Long results explicitly marked “excerpt” omit lines but preserve the shown text. Full commands, standard output, error output, and exit codes live in runs/day0 (local/historical artifact omitted). Your identifiers, durations, and package-download messages will differ. A **standard output** stream carries a program's normal messages; an **error output** stream carries diagnostics. Some successful tools print progress to error output.

## 1. Mental model

> ```text
> registry (image store) ── pull ──> image on Spark
>                                    │ docker run
>                                    v
>                         container = running process
>                         own files + own network view
>                                    │ bind mount
>                         ~/file.transformer on Spark
> ```
> **One-sentence model:** an image supplies a program's filesystem; a container is a process started from that image, using the host's Linux kernel.
> **Misconception:** stopping a container deletes the image or saves the files written inside it into the image. Neither follows: the image remains reusable and unchanged; a stopped container keeps its private files only until that container is removed.
> **One-command proof [run on the Spark]:** `docker run --rm --name day0-shell alpine:3 sh -c 'printf "alpine shell ready\n"'`
> **Observed output:** `alpine shell ready`

An **image** is a packaged filesystem and startup settings. A **container** adds a writable layer and a process to that image. A **process** is a running program. The **kernel** is Linux's core, which manages memory, files, and devices. Containers share the host kernel; they are not complete independent computers with their own kernels. That sentence is a testable claim: if a container were a whole computer, starting one would take as long as booting one (tens of seconds); if it is a process with extra bookkeeping, it should cost a fraction of a second more than starting Python directly. Section 4 measures which. You can start several containers from one image without copying your whole machine.

A **registry** stores downloadable images. A **tag** selects a named image version: `python:3.12-slim` means repository `python`, tag `3.12-slim`. Tags can later point to changed bytes. A **digest**, a content hash, identifies specific image content. Today use the approved tags; Chapter 30 §30.3 explains how to record digests for repeatable research.

Docker has a command-line client and a **daemon**, the background service that starts containers. The client's success proves it reached the daemon, not that your program worked. The program's output and exit code are the next evidence. An **exit code** is a small completion status: zero normally means success; other values need interpretation.

## 2. The 20 things you will use every day

These compact entries show actual commands and captured outputs. Run them in the guided order below. “No output” means an empty captured stream with successful completion; it is not a line printed by Docker.

### 1. Check both Docker versions

The client speaks to the daemon; check both ends before debugging a program.  
**[run on the Spark]** `docker version --format '{{.Client.Version}} / {{.Server.Version}}'`  
**Output:** `29.6.2 / 29.6.2`  
**Gotcha:** `docker --version` alone checks only the client executable.

### 2. List images

Images are reusable packages; listing them starts no process.  
**[run on the Spark]** `docker images --format '{{.Repository}}:{{.Tag}}'`  
**Output excerpt:** `nvcr.io/nvidia/pytorch:26.09-py3`  
**Gotcha:** a visible image is not evidence of a running container.

### 3. Pull an approved image

**Pull** means download image content into Docker's store.  
**[run on the Spark]** `docker pull hello-world`  
**Output excerpt:** `Status: Downloaded newer image for hello-world:latest`  
**Gotcha:** pulling may take time and disk space; `hello-world` defaults to tag `latest`.

### 4. Start a program

`run` creates a new container and starts its main process.  
**[run on the Spark]** `docker run --rm --name day0-hello hello-world`  
**Output excerpt:** `Hello from Docker!`  
**Gotcha:** every `run` creates a new container; it does not reenter an old one.

### 5. Open an interactive shell

`-i` keeps input open; `-t` supplies a terminal interface, together `-it`.  
**[run on the Spark]** `docker run --rm -it --name day0-shell alpine:3 sh`  
**Observed session excerpt, after typing `printf 'alpine shell ready\n'`:** `alpine shell ready`  
**Gotcha:** `sh` is Alpine's small shell, not Bash; type `exit` to leave it.

### 6. Let a temporary container remove itself

`--rm` removes that container after its main process exits ([from docs](https://docs.docker.com/reference/cli/docker/container/run/): "Automatically remove the container and its associated anonymous volumes when it exits").  
**[run on the Spark]** `docker ps -a --filter name=day0-ngc --format "{{.Names}}"`  
**Output:** none, exit zero, after the `--rm` GPU check below.  
**Gotcha:** this removes the container, not an image or files in a host bind mount.

### 7. Keep a short process in the background

**Detached** (`-d`) means return your terminal while the process runs.  
**[run on the Spark]** `docker run -d --name day0-sleeper alpine:3 sh -c 'echo day0-ready; exec sleep 90'`  
**Output:** `db7ff5f9c85b1f6b198c7797662dea763c3f868da90aad168f16bdd826cbf2c7`  
**Gotcha:** that generated container ID is a receipt, not your program's output.

### 8. See running containers

`ps` lists active containers; `-a` includes stopped ones.  
**[run on the Spark]** `docker ps --filter name=day0-sleeper --format '{{.Names}} {{.Image}}'`  
**Output:** `day0-sleeper alpine:3`  
**Gotcha:** a finished `hello-world` container with `--rm` will not appear.

### 9. Read the main process's messages

`logs` retrieves its captured output streams.  
**[run on the Spark]** `docker logs day0-sleeper`  
**Output:** `day0-ready`  
**Gotcha:** a silent program can be healthy; logs are not an automatic health test.

### 10. Start another process inside a running container

`exec` uses an existing container's environment and filesystem.  
**[run on the Spark]** `docker exec day0-sleeper sh -c 'printf "second process\n"'`  
**Output:** `second process`  
**Gotcha:** it requires a running container; use its name, not its image tag.

### 11. Stop the main process

`stop` requests termination and waits before forcing it if necessary: the main process receives `SIGTERM`, then `SIGKILL` after a grace period, 10 seconds by default on Linux ([from docs](https://docs.docker.com/reference/cli/docker/container/stop/)).  
**[run on the Spark]** `docker stop day0-sleeper`  
**Output:** `day0-sleeper`  
**Gotcha:** stopping preserves a container unless it was started with `--rm`.

### 12. Remove a stopped container

`rm` deletes the container's private writable filesystem.  
**[run on the Spark]** `docker rm day0-sleeper`  
**Output:** `day0-sleeper`  
**Gotcha:** inspect the exact name first; this lesson never removes someone else's container.

### 13. Bind the repo into Python

A **bind mount** makes a host path visible at a container path; `:ro` means read-only, and without it the mount is writable ([from docs](https://docs.docker.com/engine/storage/bind-mounts/)).  
**[run on the Spark]** `docker run --rm --name day0-python -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/workspace:ro" -w /workspace python:3.12-slim python code/day0/container_probe.py`  
**Output excerpt:** `Ran 2 tests in 0.000s` followed by `OK`.  
**Gotcha:** run from the repo root; `$PWD` is the shell's current directory.

### 14. Match file ownership

`--user` chooses numeric user ID and group ID (**UID:GID**) inside the container.  
**[run on the Spark]** `stat -c '%U:%G %n' work/day0/owner.txt`  
**Output:** `learner:learner runs/day0/owner.txt` (the author's capture wrote under `runs/day0`; with the command above your line ends in `work/day0/owner.txt`, because `%n` prints the path you typed).  
**Gotcha:** writable mounts used as container root can produce root-owned host files; the guided command prevents that.

### 15. Verify a loopback-published port

A **port** identifies a network service; **loopback**, `127.0.0.1`, means this machine.  
**[run on the Spark]** `curl --fail --silent --show-error http://127.0.0.1:8765/`  
**Output:** `<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 0</title><h1>Day 0: two containers talked.</h1></html>`  
**Gotcha:** the laptop's loopback is different; use an SSH tunnel to reach Spark loopback.

### 16. Build your own image

A **Dockerfile** is a recipe; `build` assembles it into a tagged image.  
**[run on the Spark]** `BUILDX_CONFIG="$PWD/work/day0/buildx" docker build --pull=false -t day0-python:primer code/day0/compose`  
**Output excerpt:** `#8 naming to docker.io/library/day0-python:primer done`  
**Gotcha:** the last path is the build context, the directory available to `COPY`. `BUILDX_CONFIG` moves the build tool's small state directory (default `~/.docker/buildx`); the author needed it only because the authoring sandbox made that home directory read-only, so plain `docker build` normally works in your own login.

### 17. Verify the approved NVIDIA image's GPU access

`--gpus all` requests GPU access; the full locked command appears below.  
**[run on the Spark]** `flock ~/file.transformer/.gpu.lock timeout 300 timeout 90 docker run --rm --pull=never --name day0-ngc --gpus all nvcr.io/nvidia/pytorch:26.09-py3 python -c "import torch;print(torch.cuda.is_available())"`  
**Output excerpt:** `True`  
**Gotcha:** ordinary `python:3.12-slim` has no PyTorch; a device flag does not install software.

### 18. Validate a Compose file

**Compose** reads a YAML file describing services; **YAML** is an indentation-based configuration format.  
**[run on the Spark]** `docker compose -f code/day0/compose/compose.yaml config --services`  
**Output:** `web` then `client` on separate lines.  
**Gotcha:** use spaces for indentation; a file that parses can still start a failing program.

### 19. Inspect service state

A **service** is a named application role in Compose, such as the web server.  
**[run on the Spark]** `docker compose -f code/day0/compose/compose.yaml ps --format '{{.Name}} {{.Service}} {{.State}}'`  
**Output:** `day0-client client running` then `day0-web web running`.  
**Gotcha:** “running” alone says the process is alive, not that HTTP succeeded; check the client log.

### 20. Shut down your Compose project

`down` stops and removes that project's containers and default network ([from docs](https://docs.docker.com/reference/cli/docker/compose/down/)); it keeps images and named volumes unless you add `--rmi` or `--volumes`.  
**[run on the Spark]** `docker compose -f code/day0/compose/compose.yaml down`  
**Output excerpt:** ` Network day0-compose_default Removed `  
**Gotcha:** it leaves base images and host files; inspect cleanup rather than assuming it.

## 3. Do it now

### Minutes 0–5: get onto the right machine

**[expected: laptop action; this laptop session is unverified]** Open a laptop terminal and type:

```bash
ssh -o BatchMode=yes learner@192.0.2.11
cd ~/file.transformer
mkdir -p work/day0
hostname
```

The first command uses the existing key-based login. `BatchMode=yes` makes a missing login setup fail instead of waiting for a password. If you have never connected, use Chapter 27 §27.5 to verify the host key and set up your own key before this lesson. Do not treat an unfamiliar host-key warning as something to dismiss.

**[run on the Spark: host identity]** The author ran `hostname` directly on the host and obtained:

```text
example-gpu-host
```

Do not type displayed output as commands. Keep this terminal on the Spark. Before starting, list existing demo names with `docker ps -a --filter name=day0-`. If a name from this primer already exists, inspect it and establish who owns it. Do not overwrite another learner's active demo.

### Minutes 5–10: prove the engine works, then enter Alpine

**[run on the Spark]**

```bash
docker pull hello-world
docker run --rm --name day0-hello hello-world
```

**Captured output excerpt:**

```text
Hello from Docker!
This message shows that your installation appears to be working correctly.
```

The message mentions other images you could try; this lesson uses only its approved images. Now open the tiny Alpine Linux user environment:

```bash
docker run --rm -it --name day0-shell alpine:3 sh
```

**[run on the Spark: interactive session]** Type the following inside the container, then leave:

```sh
printf 'alpine shell ready\n'
exit
```

**Captured session excerpt:**

```text
alpine shell ready
/ # exit
```

The `/ #` prompt came from the container. The host prompt returns when you exit. This is the moment to say the distinction aloud: “I started a shell process with a different filesystem, then returned to the host shell.” Nothing here installs Alpine on the Spark.

Practice lifecycle inspection with entries 7–12 now: create `day0-sleeper`, read its logs, run the second process, stop it, then remove it. `docker ps -a --filter name=day0-sleeper --format '{{.Names}} {{.State}}'` between stopping and removing printed **[run on the Spark]** `day0-sleeper exited`. This proves that stopped and removed are different states.

### Minutes 10–15: run a repo test in container Python

**[run on the Spark]**

```bash
docker run --rm --name day0-python \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$PWD:/workspace:ro" -w /workspace \
  python:3.12-slim python code/day0/container_probe.py
```

**[run on the Spark: captured output]**

```text
..
----------------------------------------------------------------------
Ran 2 tests in 0.000s

OK
```

The host path expands before Docker starts the container. `/workspace` is the container's view of that same directory. `-w` chooses the process's starting directory. `-e` sets an **environment variable**, a named setting a child program reads. `PYTHONDONTWRITEBYTECODE=1` prevents Python writing compiled import-cache files next to the code.

The test uses Python's **standard library**, the modules supplied with Python. It verifies both that repo files exist inside the mount and that a small calculation works. It does not install pytest or pretend that this small image contains the tutorial's GPU dependencies. Keep the host `.venv` on the host: a **virtual environment** selects host Python packages; it is not a portable container environment.

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

Demonstrate safe writing into a separate output directory:

```bash
docker run --rm --name day0-owner \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/work/day0:/out" \
  python:3.12-slim python -c \
  "from pathlib import Path; Path('/out/owner.txt').write_text('host-owned\n')"
stat -c '%U:%G %n' work/day0/owner.txt
```

**[run on the Spark]** The write produced no output; `stat` printed:

```text
learner:learner runs/day0/owner.txt
```

The author's capture wrote under `runs/day0`. Your `stat` line ends in `work/day0/owner.txt`, the path you typed.

`$(...)` means command substitution: Bash runs `id`, then inserts the returned numbers. The measured UID and GID were both `1000`. Linux ownership uses these numeric identities, even if a container lacks the name `learner`. The source mount is read-only; the deliberately selected `/out` mount is writable. If a previous experiment made a root-owned file, do not “fix” it with system-wide permission changes. Inspect that exact file and use Chapter 30 §30.9.

### Minutes 15–25: connect two services

Open [compose.yaml](../code/day0/compose/compose.yaml). Its complete content is:

```yaml
name: day0-compose
services:
  web:
    image: python:3.12-slim
    container_name: day0-web
    working_dir: /site
    command: [python, -u, -m, http.server, '8000', --bind, 0.0.0.0]
    volumes:
      - ./site:/site:ro
    ports:
      - '127.0.0.1:8765:8000'
    healthcheck:
      test: [CMD, python, -c, "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/', timeout=2).read()"]
      interval: 2s
      timeout: 3s
      retries: 10
  client:
    image: alpine:3
    container_name: day0-client
    depends_on:
      web:
        condition: service_healthy
    volumes:
      - ./client.sh:/client.sh:ro
    command: [sh, /client.sh]
```

`web` runs Python's tiny **HTTP server**, a program answering web requests. **HTTP** is the request/response protocol used here. Its files come from `site`, not from the whole repo. The client uses **curl**, a command-line HTTP client. The provided `client.sh` installs curl with Alpine's `apk` package manager inside the disposable container, fetches `http://web:8000/`, then waits briefly so you can inspect it. It requires internet access for that package download. It changes no host packages and uses neither `sudo` nor `apt`.

The **healthcheck** makes an actual request before declaring the server ready. `depends_on` with `service_healthy` makes the client wait for that condition ([from docs](https://docs.docker.com/compose/how-tos/startup-order/)). A **network** connects the two containers; Compose provides name lookup so `web` resolves to the server container. Inside the client, `127.0.0.1` would mean the client itself. Use `web:8000` there.

The server binds `0.0.0.0` *inside* its container so the client can connect. The published port is separately restricted to `127.0.0.1` *on the Spark*. `-p 127.0.0.1:8765:8000` is the equivalent `docker run` spelling: host address, host port, container port. A bare `-p 8765:8000` would publish on all of the host's addresses by default, so other machines on the network may be able to connect. Keep the explicit loopback address. See [Docker's port-publishing documentation](https://docs.docker.com/engine/network/port-publishing/) for the full semantics.

**[run on the Spark]**

```bash
docker compose -f code/day0/compose/compose.yaml config --services
docker compose -f code/day0/compose/compose.yaml up -d --wait
docker compose -f code/day0/compose/compose.yaml ps
docker compose -f code/day0/compose/compose.yaml logs --no-log-prefix client
```

`up` creates and starts resources; `-d` detaches; `--wait` waits until services are running or healthy ([from docs](https://docs.docker.com/reference/cli/docker/compose/up/)). The client can still be downloading curl when the server first becomes healthy. Retry the logs briefly until the page appears. The bounded author-side readiness check and full startup transcript are recorded under `runs/day0/`.

**[run on the Spark: captured output]**

```text
<!doctype html><html lang="en"><meta charset="utf-8"><title>Day 0</title><h1>Day 0: two containers talked.</h1></html>
```

Also verify from the Spark host:

```bash
curl --fail --silent --show-error http://127.0.0.1:8765/
docker compose -f code/day0/compose/compose.yaml exec -T web python -c "import os; print(os.getcwd())"
docker compose -f code/day0/compose/compose.yaml logs --no-log-prefix web
```

**[run on the Spark]** `exec` printed `/site`. `-T` disables terminal allocation for this noninteractive command. The web log contains successful requests with status `200`, HTTP's success code. Reading logs tells you whether the client asked for the page, while seeing the page proves what content came back.

For a laptop browser, keep the Spark session open and open a second laptop terminal. **[expected: unverified laptop action]**:

```bash
ssh -o BatchMode=yes -N -L 127.0.0.1:8765:127.0.0.1:8765 learner@192.0.2.11
```

Visit `http://127.0.0.1:8765/` on the laptop. An SSH **tunnel** forwards that laptop port to Spark loopback. `-N` opens no remote shell. Close this tunnel with Ctrl-C after viewing the page. The host and container HTTP requests were verified; this particular laptop/browser path was **(unverified)** by the author. Chapter 27b §27b.7 explains the two loopback addresses.

### Minutes 25–30: clean up and prove it

**[run on the Spark]**

```bash
docker compose -f code/day0/compose/compose.yaml down
docker ps -a --filter name=day0- --format '{{.Names}}'
docker network ls --filter name=day0-compose --format '{{.Name}}'
```

The two inspections returned **no output**, exit zero, after cleanup. The output page and `owner.txt` are your visible results; their containers and project network are gone. Base images remain available. Remove `hello-world:latest` only if you pulled it for this lesson and have established nobody else needs that tag. The author recorded the starting image inventory and removed that newly introduced image. Never use broad image or system pruning as a shortcut.

### Optional finishing practice: a Dockerfile in ten lines

The supplied [Dockerfile](../code/day0/compose/Dockerfile) is short enough to read fully:

```dockerfile
FROM python:3.12-slim
LABEL purpose="day0-cpu-demo"
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
COPY site/index.html /app/index.html
EXPOSE 8000
USER 65534:65534
STOPSIGNAL SIGTERM
CMD ["python", "-m", "http.server", "8000", "--bind", "0.0.0.0"]
```

`FROM` chooses the base image. `LABEL` stores descriptive metadata. `WORKDIR` chooses a directory; `ENV` stores default settings. `COPY` includes the page in the image. `EXPOSE` documents the listening port; it does not publish a host port ([from docs](https://docs.docker.com/reference/dockerfile/#expose)). `USER` chooses an unprivileged numeric identity. `STOPSIGNAL` names the signal Docker sends on stop. `CMD` supplies the default process. Build it with entry 16, then inspect and remove only your new tag:

```bash
docker image inspect day0-python:primer --format '{{.Config.User}} {{.Config.WorkingDir}}'
docker image rm day0-python:primer
```

**[run on the Spark]** Inspection printed `65534:65534 /app`; removal untagged the demo image. This primer builds and inspects that derived image; its executed CPU containers use the approved base images. Build caching can retain intermediate data for faster future builds; removing the demo tag is not a claim that every cached byte vanished. No broad cache cleanup was performed.

On the Spark, **CDI**, Container Device Interface, supplies a device description Docker can use to attach NVIDIA device files and libraries. Live `docker info` showed default runtime `runc`, CDI directories `/etc/cdi` and `/run/cdi`, and discovered devices `nvidia.com/gpu=0`, `nvidia.com/gpu=<GPU UUID>` and `nvidia.com/gpu=all`. The NGC image from entry 17 was already present; `--pull=never` ensured this check did not download it. **NGC** is NVIDIA's catalog of GPU software. Run that entry only under the shared lock, and keep this check below two minutes. It returned `True` after NVIDIA's startup banner. The image's Python/packages differ from the host venv's; a successful CUDA check does not prove arbitrary training code. For CDI mechanics see [NVIDIA's documentation](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html) and Chapter 30 §30.4.

## 4. A tiny measurement and a log

### 🔬 Do: container startup versus venv Python startup

**Question.** How many times longer does a cached container take to start the same no-op Python payload than the project's venv interpreter, and is that ratio stable enough to quote?

**Research move: a replication with a stated tolerance.** The script already takes five samples per route. Running the whole script three times adds the variation a single run cannot show: a different daemon state, a different moment, a fresh warm-up. You decide *before* running how much the ratio may move between runs and still count as "the same".

**Hypothesis and prediction (write both in your log before running).** Predict the container/venv ratio as a number, and predict yes/no: "all three ratios fall within ±20% of their middle value."

**Design.** A **baseline** is the comparison condition; here it is the already installed venv interpreter. The variable is the launch route. Held fixed: host, payload `python -c 'pass'` (`pass` performs no application work), one untimed warm-up per route, five timed trials, and `--pull=never` so that no image download is timed. The container route includes daemon communication, process setup, teardown and client overhead; the baseline includes interpreter startup. The two Python builds differ, which is a **confound**: a difference that could affect the comparison besides the one you meant to change.

**Metric.** Median milliseconds per route per run, and the ratio `container_over_venv`.

**Variance source (the error bar).** Within a run, the five samples per route (look at the minimum and maximum, not only the median). Across runs, the range of the three ratios.

**Command [run on the Spark]** (about 15 seconds; each run overwrites your `work/day0/startup.json` and leaves the author's `runs/day0/startup.json` alone; the `tee` copies keep all three runs):

```bash
mkdir -p work/day0/docker
for i in 1 2 3; do
  OMP_NUM_THREADS=4 timeout 120 .venv/bin/python code/day0/startup_bench.py \
    | tee work/day0/docker/startup_run$i.txt
done
grep -h container_over_venv work/day0/docker/startup_run*.txt
```

**Results table** (copy into your log):

| Run | venv median ms (min–max) | container median ms (min–max) | Ratio |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

<details><summary>Author's reference output (open after you have written your prediction and run yours)</summary>

One run on the Spark, 2026-10-06 **[run on the Spark: captured output]**; the saved startup.json (local/historical artifact omitted) preserves every duration:

```text
venv: median_ms=15.51 samples=15.60,15.60,15.51,15.46,15.48
container: median_ms=365.01 samples=364.20,365.07,365.01,365.18,314.81
container_over_venv=23.54x
```

Four container samples sit within 1 ms of each other and one is 50 ms *faster*. The **median** (the middle sorted value) ignores that one; a mean would not. The new three-run replication is pasted below.

</details>

**Analysis questions.** Is the spread inside a run smaller or larger than the spread between runs? Why might one container start be 50 ms faster than the others? If the venv took 15 ms and the container 365 ms, what fraction of a one-hour training job is container startup?

**What would change your mind.** Ratios that differ by more than ±20% between runs mean a single-run ratio is not quotable; report the range instead. A ratio below about 5× would mean the container's extra machinery is cheaper than the mental model in section 1 suggests.

**What this does not show.** Training speed inside a container (startup is a one-time cost), first-pull time, GPU containers (the NGC image is far larger), or Docker on any other machine. Do not convert one ratio into a universal Docker penalty. The script removes its own exact `day0-startup` container even if the client times out.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.0000 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
day0-docker1 (exit 0):
venv: median_ms=15.50 samples=16.40,15.50,15.50,15.49,15.49
container: median_ms=364.64 samples=364.98,364.64,314.39,364.62,365.29
container_over_venv=23.53x
day0-docker2 (exit 0):
venv: median_ms=15.45 samples=15.60,15.49,15.45,15.45,15.45
container: median_ms=364.41 samples=364.38,364.88,365.02,364.41,314.44
container_over_venv=23.59x
day0-docker3 (exit 0):
venv: median_ms=15.39 samples=15.55,15.39,15.39,15.42,15.37
container: median_ms=364.99 samples=364.99,365.80,364.99,364.86,364.75
container_over_venv=23.72x
```

### 📓 Act: the researcher's log

Append an entry to your one Day 0 log, `work/day0/log.md` on the laptop (`mkdir -p work/day0` first), in the [research log format](../code/research/research_log_template.md). Bring the Spark files home first: `rsync -ai learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/from-spark/`.

```text
### Day 0: Docker, container versus venv startup
Date (with timezone):
Question: how many times slower is a cached container start than a venv start, and is the ratio stable across runs?
Prediction (written before running): ratio about ____x ; three ratios within ±20%: yes / no
Result: ratios ____ , ____ , ____ ; venv medians ____ ms; container medians ____ ms; raw: work/day0/from-spark/docker/startup_run{1,2,3}.txt
Surprise:
Prediction score (hit = ratio within a factor of 2 and yes/no right; near = one of the two; miss = neither): ____
Next (one controlled change, e.g. the same payload with the image's own Python in the venv route, to remove the build confound):
Critique and my response:
```

**Score the prediction** against what you wrote before running. A filled reference could use the captured medians above; do not pass them off as your measurements.

**Open questions** (one line each):

1. How much of the 365 ms is the Docker daemon and how much is the container's process setup? Chapter 30 §30.4 describes the layers a container start passes through.
2. Does a GPU container (entry 17's NGC image under CDI) add a further startup cost, and is it worth measuring under the lock? [Chapter 31](31_cuda_for_pytorch_users.md) explains what the first CUDA call initialises.
3. When does startup cost matter for research at all (many short evaluation jobs versus one long run)? [Chapter 36](36_experiments_one_gpu_to_many.md) designs sweeps of short jobs.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: Docker/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW="$(cat work/day0/from-spark/docker/startup_run*.txt)" > work/day0/docker_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test -s work/day0/from-spark/docker/startup_run3.txt && test -s work/day0/docker_critique_prompt.txt \
  && sed -n '/^### Day 0: Docker/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | What it usually means | Small next action |
|---|---|---|
| Cannot connect to Docker daemon | Wrong host or unavailable socket/service | Check `hostname` and `docker version`; coordinate service changes with the system administrator. |
| Container name already in use | A prior or another learner's container exists | Inspect its exact name with `docker ps -a`; establish ownership before stopping it. |
| `exec` says container is not running | Main process finished or failed | Read `docker logs` and `docker ps -a`; restart only your demo. |
| Mounted repo file is missing | `$PWD` was the wrong directory | `cd ~/file.transformer`; repeat the read-only mount test. |
| Host output file is root-owned | Container wrote as UID zero | Inspect `stat`; use numeric `--user` for your next write; see §30.9. |
| Port already allocated | Another process owns Spark port 8765 | Inspect with `ss -ltn`; do not kill it; choose another reviewed loopback port. |
| Client logs never show the page | Server failed or curl download failed | Read both service logs; check internet access and `web` health. |
| Buildx says read-only filesystem | Builder tried to write outside your allowed area | Use the shown `BUILDX_CONFIG` under `work/day0`; do not edit home configuration. |

Use the table to narrow a failure, then test one explanation. Copy the actual command, exit code, and first useful diagnostic into your notes. Running the same command repeatedly without inspecting its error does not create new evidence.

## 6. Go deeper

| Need | Continue at |
|---|---|
| Image tags, digests, and architecture | [Chapter 30 §30.3](30_containers_and_ngc.md#303-images-tags-digests-manifests-reading-what-you-are-about-to-download) |
| NVIDIA runtime and CDI | Chapter 30 §30.4 |
| Full GPU launcher and in-container work | Chapter 30 §30.6–§30.7 |
| File ownership and building images | Chapter 30 §30.9–§30.11 |
| Container networks and Compose | [Chapter 27b §27b.8–§27b.9](27b_networking_for_ml.md) |
| SSH tunnels for a laptop browser | Chapter 27 §27.5; Chapter 27b §27b.7 |

These chapters supply the configuration and networking depth. Today's milestone is smaller: you can name the process, its image, its file view, its network address, and its cleanup command.

## 7. ✅ Check yourself

1. **What survives `docker run --rm`?** *The image and any deliberately mounted host files survive. The exited container's private writable files are removed.*
2. **Why does the client request `web:8000`, while Spark curl requests `127.0.0.1:8765`?** *The client uses Compose's internal service name and container port. The host uses its published loopback port.*
3. **Does `EXPOSE 8000` let your laptop reach the page?** *No. Publication and, here, an SSH tunnel provide that route.*
4. **Why pass `--user "$(id -u):$(id -g)"` for a writable bind mount?** *Linux records numeric ownership on the same host files; matching your identity prevents new root-owned output.*
5. **What evidence completes this lesson?** *A successful repo test, the page in the client log, a host HTTP response, a startup measurement, and empty inspections for your removed containers/network. A running process alone is insufficient.*

## Sources

Every page below was read on 2026-12-08. The Spark outputs in this primer are the author's own captures; the pages below support the statements about how Docker and Compose behave.

**Primary sources**

1. Docker, [`docker container run` reference](https://docs.docker.com/reference/cli/docker/container/run/). `--rm`, `-d`, `-i`, `-t`, `--pull=never`, `--user`, `-w`, `-e`, `-v`, `--gpus` (§1, §2 entries 4–7, 13, 14, 17; §3).
2. Docker, [`docker container stop` reference](https://docs.docker.com/reference/cli/docker/container/stop/). `SIGTERM`, then `SIGKILL` after the grace period; 10 seconds by default on Linux (§2 entry 11).
3. Docker, [Bind mounts](https://docs.docker.com/engine/storage/bind-mounts/). Host path mounted into the container; `ro` option; write access by default (§2 entry 13; §3 minutes 10–15).
4. Docker, [Port publishing and mapping](https://docs.docker.com/engine/network/port-publishing/). A publish without a host address binds all host addresses; `127.0.0.1` restricts it to the host (§3 minutes 15–25).
5. Docker, [`docker compose up` reference](https://docs.docker.com/reference/cli/docker/compose/up/) and [`docker compose down` reference](https://docs.docker.com/reference/cli/docker/compose/down/). `--wait`, `-d`; `down` removes the project's containers and networks, not images or named volumes (§2 entries 19–20; §3).
6. Docker, [Control startup and shutdown order in Compose](https://docs.docker.com/compose/how-tos/startup-order/). `depends_on` with `condition: service_healthy` and `healthcheck` (§3 minutes 15–25).
7. Docker, [Dockerfile reference](https://docs.docker.com/reference/dockerfile/). `FROM`, `LABEL`, `WORKDIR`, `ENV`, `COPY`, `EXPOSE` ("doesn't actually publish the port"), `USER`, `STOPSIGNAL`, `CMD` (§3 optional practice).
8. NVIDIA, [Container Toolkit: Support for Container Device Interface](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/cdi-support.html). CDI specification directories and the `nvidia.com/gpu=all` and `nvidia.com/gpu=0` device names (§3 last paragraph).

**Secondary sources to expand with**

- Docker, "Get started" guide (docs.docker.com/get-started/): a longer guided tour of images, containers, volumes and Compose.
- Open Container Initiative, image and runtime specifications (opencontainers.org): what an image and a container are, independent of Docker.
- Michael Kerrisk, *The Linux Programming Interface* (No Starch, 2010) and the `namespaces(7)` and `cgroups(7)` manual pages: the kernel features containers use.
- Chapter 30 and Chapter 27b of this program for the Spark-specific depth.

**Unverified claims**

- The laptop SSH login and the laptop browser tunnel in §3 are labelled (unverified) in place; the author did not run them.
- The container lifecycle commands (entries 1, 4–12, 14, 18–20 in shape) were re-run on the laptop on 2026-12-08 with the local `alpine:3` and `hello-world` images only. The `python:3.12-slim` steps, the Compose page, the build and the GPU check were not re-run; their outputs remain the 2026-10-06 Spark captures.

