# Day 0 primer: clusters and cloud

> **Time:** ~90 min · **You need:** the laptop repo, `.venv/bin/python`, SSH access to `learner@192.0.2.11`; no cloud account needed today · **Deep dive:** Chapters 34, 36 and 27b.

A cluster is a group of computers managed as a shared resource. Cloud computing means renting computing and storage from a provider. Your Spark is a computer you already own; it does not become a cluster because you connect over SSH. Today you will learn how to recognize where commands run, read a job description, plan a rental, and leave with a cost worksheet and two job templates. You will not create an instance, submit a cluster job or incur a charge.

**Evidence contract:** local commands below have real pasted outputs marked [run here]. The Spark identity check has real remote output. Slurm, Kubernetes and cloud command catalogs are [from docs], with fetched sources. There is no accessible cluster here, and those clients are not installed. Their execution and site-specific success remain **(unverified)**. We deliberately do not invent queue listings, pod logs or upload receipts. For each daily entry, a real local proof accompanies the concept; it is not a simulation of the cluster command.

## 1. Mental model

> **Model:** describe resources and work, then let the resource owner decide where and when that work runs.
>
> `laptop → SSH → login node → scheduler → compute node → saved results`
>
> `cloud account → priced instance + storage → SSH or scheduler → saved results`
>
> **Misconception:** logging into a cluster gives you permission to train on the login node.
>
> **One-command proof [run here]:** `.venv/bin/python code/day0/cloud_inventory.py 11`
>
> **Output [run here]:** `no Slurm allocation`

A login node is the shared front door for editing, transfers and job submission. A compute node is a machine assigned to execute substantial work. A scheduler allocates resources and queues requests when they cannot run immediately. An allocation is your temporary reservation of resources. A shared filesystem presents the same files to multiple machines; a node's local scratch disk is temporary working storage that other nodes may not see. An output file surviving a job is different from a process surviving an SSH disconnect.

These are general cluster concepts, not a claim about a particular lab. Slurm organizes nodes into partitions, logical groups with limits and policies. Kubernetes instead schedules container workloads onto nodes through its control plane, the services managing cluster state. A container packages a process environment; the Docker primer introduces that idea. Neither scheduler copies your repository automatically merely because a job mentions its filename. [Slurm quick start](https://slurm.schedmd.com/quickstart.html), [Kubernetes Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/).

## 2. The 20 things you will use every day

Run these local checks from `/home/learner/Research/file.transformer`. Each is a local command. The script keeps checks reproducible. Production commands follow with explicit docs-only labels.

### 1. Name the machine

A hostname is a machine’s network name. Establish it before interpreting a path or log.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 1`
Output **[run here]**:
```text
example-gpu-host
```
Gotcha: A terminal tab title can be stale; ask the operating system.

### 2. Check architecture

Architecture means the processor instruction family. The laptop and Spark require compatible binaries for their different architectures.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 2`
Output **[run here]**:
```text
x86_64
```
Gotcha: An x86 wheel or executable may not run on aarch64.

### 3. Locate the repository

The working directory is the base used to resolve relative filenames.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 3`
Output **[run here]**:
```text
/home/learner/Research/file.transformer
```
Gotcha: A remote shell has its own working directory.

### 4. Find run storage

A directory is a collection of filenames; check it before writing a job output path.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 4`
Output **[run here]**:
```text
True
```
Gotcha: The existence of runs does not prove it is shared across cluster nodes.

### 5. Find project Python

The project environment contains the interpreter and packages used by this repo.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 5`
Output **[run here]**:
```text
True
```
Gotcha: A laptop virtual environment should not be copied blindly to a remote architecture.

### 6. Identify Slurm submission

sbatch submits a batch script: a stored sequence of commands. This check asks whether its client exists here.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 6`
Output **[run here]**:
```text
sbatch: not installed
```
Gotcha: Missing sbatch is not fixed by typing the command on the Spark.

### 7. Identify Slurm execution

srun launches a job step, the actual process within an allocation, or requests an allocation according to site policy.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 7`
Output **[run here]**:
```text
srun: not installed
```
Gotcha: Running Python directly on a login node may violate lab policy.

### 8. Identify Kubernetes access

kubectl is Kubernetes’ command-line client. A context selects the cluster and account.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 8`
Output **[run here]**:
```text
kubectl: not installed
```
Gotcha: Installing a client does not create a cluster or grant credentials.

### 9. Identify AWS access

AWS is Amazon Web Services; its CLI is the aws program.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 9`
Output **[run here]**:
```text
aws: not installed
```
If the client is installed, this check prints its path instead (on 2026-12-08 this laptop printed `/home/learner/.local/bin/aws`).
Gotcha: A working client can still point at the wrong account.

### 10. Identify GCP access

GCP is Google Cloud Platform; its CLI is gcloud.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 10`
Output **[run here]**:
```text
gcloud: not installed
```
Gotcha: A selected project determines where resources and bills belong.

### 11. Confirm an allocation

An environment variable is a named value inherited by processes. Slurm supplies job identity inside allocated work.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 11`
Output **[run here]**:
```text
no Slurm allocation
```
Gotcha: Absence here proves only that this process has no supplied Slurm job ID.

### 12. Understand GPU visibility

CUDA_VISIBLE_DEVICES can restrict which graphics processors a process sees. CUDA is NVIDIA’s computing platform.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 12`
Output **[run here]**:
```text
CUDA_VISIBLE_DEVICES unset (not a GPU availability test)
```
Gotcha: An unset variable is not proof of no GPU; this primer remains CPU only.

### 13. Read resource requests

The Slurm directives request GPU, CPU, memory and a time limit before the shell body runs.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 13`
Output **[run here]**:
```text
#SBATCH --job-name=day0-proof
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=00:02:00
#SBATCH --output=work/day0/slurm-%A_%a.out
```
Gotcha: The partition gpu is a placeholder; your lab may use another name.

### 14. Read a GPU limit

A Kubernetes resource limit caps or requests the resource described in the template.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 14`
Output **[run here]**:
```text
nvidia.com/gpu: 1 # Requires administrator-installed NVIDIA device plugin.
```
Gotcha: nvidia.com/gpu needs a device plugin installed by the cluster administrator.

### 15. Keep local evidence

The output directory contains measurements and worksheets for this primer.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 15`
Output **[run here]**:
```text
local outputs: True
```
Gotcha: A cloud disk may vanish with the instance; retrieve evidence before deletion.

### 16. Recognize previous distributed logs

The repo already has recorded multi-GPU JSON results; those are evidence to inspect on CPU.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 16`
Output **[run here]**:
```text
multigpu log files: 4
```
Gotcha: Multiple log files do not prove their GPUs were used efficiently.

### 17. Estimate duration

An extrapolation predicts a longer run from a measured short-run rate.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 17`
Output **[run here]**:
```text
training_hours=3.972
```
Gotcha: This uses Chapter 34’s historical H100 rate, not a fresh provider benchmark.

### 18. Price a complete configuration

A configurable provider may charge CPU and memory separately from its GPU line.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 18`
Output **[run here]**:
```text
CoreWeave configured_rate=5.24
```
Gotcha: A GPU-component price is not a whole-machine price.

### 19. Check the shell interpreter

The first script line names the interpreter that understands its commands.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 19`
Output **[run here]**:
```text
template shell=#!/usr/bin/env bash
```
Gotcha: bash -n checks syntax, not cluster permissions or resource availability.

### 20. Choose the next action

Today’s finished result is preparation and a worksheet, with no provisioning.
Command **[run here]**: `.venv/bin/python code/day0/cloud_inventory.py 20`
Output **[run here]**:
```text
decision: CPU preparation here; no cloud provisioned
```
Gotcha: Do not confuse a correct plan with an already completed training run.

## 3. Do it now: a 30-minute preparation

**Opening ten minutes: identify both machines.** Run the first five inventory checks on the laptop. Your laptop repo is at `/home/learner/Research/file.transformer`; the remote repo is `~/file.transformer`. SSH expands the remote home directory after connecting. This read-only check was executed:

```bash
# [run here; output run on the Spark]
ssh -F /dev/null -o BatchMode=yes learner@192.0.2.11 'cd ~/file.transformer && hostname && uname -m && test -d runs && echo runs-present'
```

Output **[run on the Spark]**:
```text
example-gpu-host
aarch64
runs-present
```

The requested ordinary form, `ssh -o BatchMode=yes learner@192.0.2.11`, failed before connection here with `Bad owner or permissions on /etc/ssh/ssh_config.d/20-systemd-ssh-proxy.conf`. The bypass uses an empty local configuration, not a change to that system file. Use the ordinary form when it works; a custom identity or proxy can require your normal configuration. See Chapter 27 §27.5 for SSH practice and Chapter 27b §27b.6 for transfers. A cloud box has its own username and hostname supplied by its provider; the Spark address is not a cloud address.

**Middle ten minutes: review the templates.** Open `code/day0/slurm_job_template.sh` and `code/day0/k8s_job_template.yaml`. Run inventory checks thirteen and fourteen and compare the result with the resource descriptions. A GPU request reserves scarce hardware even when the proof command itself uses only CPU. For a first lab test, ask whether a CPU-only partition or removal of the GPU limit is preferred. The template shows where a future GPU request belongs; do not waste an allocation merely to print a hostname.

The Slurm template uses the submission directory, caps threads, and launches a CPU identity check with srun. Its output directory must exist before submission, because Slurm opens the log before the shell can create directories (unverified in the `sbatch` manual; see Sources). Its array output names include job and task identifiers to prevent concurrent tasks overwriting the same file. The Kubernetes template uses a short-lived Job with no retry, a deadline, and delayed cleanup. It deliberately has no training data mount and no training dependencies. `python:3.12-slim` is a CPU proof image; adding a GPU resource request does not install PyTorch or CUDA inside it.

**Final ten minutes: create the visible worksheet.** Execute the arithmetic-only cost script:

```bash
# [run here]
.venv/bin/python code/day0/cloud_costs.py
```

The real output appears in the experiment below. Treat it as the answer to a narrow question (what would 100,000 updates cost at each advertised rate *if every provider ran at the one measured H100 speed*) and notice what that rules out: nothing about which provider is faster. Section 4 asks how wrong the equal-speed assumption could be before the choice changes. Open `work/day0/p0i/costs.json`. Each row includes the provider, price, source URL and timing assumption. Write your intended choice and maximum session budget in a new note under `work/day0/`. The visible result today is a cost table, not a running cloud machine. Read the command catalogs next as preparation for the day you receive a lab account or explicitly approve a rental.

### Slurm in fifteen commands [from docs; execution unverified]

A job is a request for work and resources. A batch job can wait without an open terminal. A task is a process; a node is a computer. A job array repeats a similar job using different integer task indices. A module is a site-provided environment package that adjusts paths to selected software. These commands are future lab examples, not laptop commands. Replace `JOB_ID` with your own returned identifier and the partition with your lab's actual name.

| Command | Purpose and first gotcha |
|---|---|
| `sinfo` | List partitions and node state; choose an allowed partition |
| `sinfo -p gpu` | Inspect one partition; gpu is site-specific |
| `squeue -u "$USER"` | See your queued work; pending need not mean failure |
| `sbatch code/day0/slurm_job_template.sh` | Submit the reviewed script; receipt is not completion |
| `srun --partition=gpu --gres=gpu:1 --time=00:02:00 hostname` | Short resource proof; consumes an allocation |
| `salloc --partition=gpu --gres=gpu:1 --time=00:02:00` | Request an interactive allocation; exit releases it |
| `srun hostname` | Launch a step inside an allocation; outside it may request one |
| `scontrol show job JOB_ID` | Inspect a specific job; read the pending reason |
| `sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode` | Inspect accounting after exit; records can lag |
| `scancel JOB_ID` | Cancel only your identified job; save evidence first |
| `sbatch --array=0-2%1 code/day0/slurm_job_template.sh` | Repeat tasks with a concurrency cap; output must be unique |
| `squeue -r -u "$USER"` | Expand array tasks; avoid rapid polling |
| `module avail` | Discover site software; output can be lengthy |
| `module load python` | Select a site module; python is a placeholder name |
| `module list` | Record selected software; still record Python package versions |

The queue gives pending reasons such as waiting for resources or priority. Fair share means recent resource use can affect future priority under the site's policy. Requesting more memory, GPUs or time than needed may make a job harder to place. A wall-time limit measures elapsed reservation time, not CPU effort. The scheduler ends work when the limit expires: each task receives `SIGTERM`, then `SIGKILL` ([from docs](https://slurm.schedmd.com/sbatch.html), `--time`). A checkpoint is saved training state from which work can resume; it must include the state your trainer actually needs, not just a model filename. [Slurm command guide](https://slurm.schedmd.com/quickstart.html), [sbatch reference](https://slurm.schedmd.com/sbatch.html), [module reference](https://modules.readthedocs.io/en/latest/module.html).

Use array indices for separate seeds or configurations after a successful single-job rehearsal. The provided template only prints its array index; it does not perform a sweep. Configure distinct run paths before replacing the proof command with training. Avoid launching a background process and letting the allocation exit; the scheduler can terminate processes when their reservation ends. Ask your lab how to request early termination signals if your trainer supports checkpointing on signals. Chapter 36 §36.5 supplies the experiment structure, while §36.7 explains distributed process counts.

### Kubernetes in one page [from docs; execution unverified]

A pod is Kubernetes' unit of execution: one or more containers sharing a local environment. A Job manages pods until the requested work completes. A namespace divides objects into named groups, often separating teams. A context selects cluster, user and default namespace in a local configuration file. Laboratories use Kubernetes when they want reproducible container environments and shared infrastructure for training and services. The exact lab policy and queue integration are **(unverified)** here.

The template requests CPU and memory and sets an NVIDIA GPU limit. The NVIDIA device plugin advertises GPUs as schedulable resources; administrators must provide it and suitable drivers. Kubernetes expects a GPU count under `limits`; it then uses the limit as the request. A Job does not automatically provide persistent storage. A persistent volume is storage managed beyond a pod's lifetime. Your lab must supply the approved mount and access rules before you run training. [GPU scheduling](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/), [Job behavior](https://kubernetes.io/docs/concepts/workloads/controllers/job/).

| Eight kubectl commands | What to inspect |
|---|---|
| `kubectl config current-context` | Confirm the intended cluster before every mutation |
| `kubectl get nodes` | See permitted node information; access can be restricted |
| `kubectl -n LAB get jobs` | Your namespace's workload status |
| `kubectl -n LAB apply --dry-run=client -f code/day0/k8s_job_template.yaml` | Client inspection; not proof the server can schedule it |
| `kubectl -n LAB apply -f code/day0/k8s_job_template.yaml` | Submit only to your approved lab namespace |
| `kubectl -n LAB describe job day0-proof` | Examine status and events; follow pod events when needed |
| `kubectl -n LAB logs job/day0-proof` | Retrieve proof output before cleanup |
| `kubectl -n LAB delete job day0-proof` | Remove only this reviewed job after preserving evidence |

Replace LAB with the assigned namespace. Permission errors mean your account lacks the requested action; they do not justify switching to someone else's namespace. A pending pod can reflect missing GPUs, quota or incompatible node requirements. A quota is a team resource ceiling. A restarting pod can hide the first failure, so the template disables automatic retries for the initial proof. Client dry-run is only preparation: server policy, image access and scheduling still need a real lab check. [kubectl quick reference](https://kubernetes.io/docs/reference/kubectl/quick-reference/).

### AWS and GCP: the minimum vocabulary [from docs]

An instance is a rented virtual or physical machine configuration. A region is a geographic provider location; a zone is a subdivision used for placement and availability. A vCPU is a provider's CPU allocation unit. GPU memory holds model state and activations; system RAM holds CPU data and other process memory. Instance names encode families, not universal performance rankings. Check the whole machine's GPU count, memory, CPU, storage and architecture before pricing.

AWS EC2 offers accelerated computing families including P-series training configurations and G-series graphics or inference configurations; the exact card depends on the type. Google Compute Engine offers GPU machine families such as A-series accelerator configurations and other supported GPU arrangements. Availability, quotas and regional prices vary. Use the official type tables rather than guessing a card from a family letter. [AWS accelerated instances](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html), [GCP GPU machine types](https://cloud.google.com/compute/docs/gpus).

IAM, identity and access management, controls who may act on which resources. Authentication establishes identity; authorization grants actions. A service account or role is an identity used by software. An access key is a credential, not a project name. Prefer temporary credentials or attached roles and the least permissions needed. Never put secret keys into git, job scripts or screenshots. A budget alert informs you of spending; do not assume it automatically stops a running machine. [AWS IAM practice](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html), [GCP service-account practice](https://docs.cloud.google.com/iam/docs/best-practices-service-accounts).

On-demand means paying for available resources without a long reservation commitment. Spot uses spare capacity at a different price and can be interrupted. An interrupted run needs durable checkpoints and a tested resume path. Discount percentage alone does not tell you cost per completed result: interruptions, lost updates and resumption overhead matter. Reserved commitments trade flexibility for a contract; they are unsuitable for a casual first rehearsal unless you already have that agreement. [AWS Spot](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances.html), [GCP Spot](https://cloud.google.com/compute/docs/instances/spot).

### Object storage versus block storage

Object storage saves named objects in buckets. A bucket is a top-level storage container; an object key is its name, often written with slashes to resemble folders. S3 is AWS object storage; GCS is Google Cloud Storage. Block storage presents a disk-like device that a machine can format and mount as a filesystem. Use a mounted working filesystem for frequent training checkpoint writes; use object storage for durable transfer and archive after saving a complete checkpoint.

Uploading a half-written file can preserve an unusable checkpoint. A checksum is a digest computed from bytes to detect changes; compare it when verifying transfers. An object listing proves a name exists, not that the content resumes training. Keep a manifest, a small record of filenames and their identities. Download training data once to local working storage when repeated remote reads would bottleneck the loader. Chapter 27b §27b.6 explains byte verification and §27b.10 explains the separate communication path used between training processes.

### Six aws s3 commands [from docs; execution unverified]

Use only a bucket and prefix you own. A prefix selects names beginning with the supplied text. These transfer examples are for the reader's future account and were not executed. Uploading and downloading can have storage, request or transfer charges. The dry-run example previews a sync, but individual cp examples are real transfers when executed.

```bash
aws s3 ls s3://YOUR_BUCKET/day0/
aws s3 cp work/day0/p0i/costs.json s3://YOUR_BUCKET/day0/costs.json
aws s3 cp s3://YOUR_BUCKET/day0/costs.json work/day0/downloaded-costs.json
aws s3 sync work/day0/p0i/ s3://YOUR_BUCKET/day0/ --dryrun
aws s3 ls s3://YOUR_BUCKET/day0/ --recursive --summarize
aws s3 cp s3://YOUR_BUCKET/day0/costs.json -
```

The final dash sends downloaded bytes to standard output, the terminal stream. Do not use that form on secret data. Sync compares source and destination using its rules; it is not a substitute for an application-level checkpoint check. These examples omit deletion options. [AWS s3 CLI reference](https://docs.aws.amazon.com/cli/latest/reference/s3/).

### Six gcloud storage commands [from docs; execution unverified]

```bash
gcloud storage ls gs://YOUR_BUCKET/day0/
gcloud storage cp work/day0/p0i/costs.json gs://YOUR_BUCKET/day0/costs.json
gcloud storage cp gs://YOUR_BUCKET/day0/costs.json work/day0/gcs-costs.json
gcloud storage rsync work/day0/p0i/ gs://YOUR_BUCKET/day0/ --recursive --dry-run
gcloud storage objects describe gs://YOUR_BUCKET/day0/costs.json
gcloud storage cat gs://YOUR_BUCKET/day0/costs.json
```

`gs://` identifies a GCS bucket path, not an SSH hostname. The describe command inspects metadata, information about the object rather than just its content. Confirm your selected account and project before transferring. A permission failure could reflect bucket policy even when project login succeeds. [gcloud storage reference](https://cloud.google.com/sdk/gcloud/reference/storage).

### Brev and the decision you actually need

Brev supplies a simpler entry point to GPU rentals and SSH access across its catalog. Use Chapter 34 §34.3 for its installed CLI and §34.6 for environment bring-up. `brev search` and `brev ls` inspect catalog or account state; `brev create` starts a potentially billed resource and is not part of today's work. We fetched [NVIDIA Brev documentation](https://docs.nvidia.com/brev/latest/) but did not create, stop or delete any existing machine. A wrapper does not remove the need to check provider billing and durable storage.

| Place | Choose when | Check before starting |
|---|---|---|
| Owned Spark | Small supervised experiments and environment practice | Other users, architecture, available time and checkpoint path |
| Brev rental | A larger card will shorten a bounded run | Current quote, whole-instance GPU count, retrieval and deletion plan |
| Research cluster | You have a lab account and shared allocation | Login policy, partition, fair share, storage quota and modules |
| Direct AWS/GCP | You need their storage or managed infrastructure | IAM, region, quota, network and complete price estimate |

Research etiquette is practical engineering. Prepare and test CPU code before reserving GPUs. Request what the smoke run demonstrates you need. Avoid using a login node for heavy data preprocessing unless the lab permits it. Do not poll the scheduler in a tight loop. Make each array task write to a unique directory. Keep scratch usage bounded, retrieve completed evidence, and release idle allocations. Record failures without hiding them by resubmitting a large sweep. A short successful rehearsal is cheaper for everyone than discovering a pathname error across many GPUs.

## 4. Research practice

### 🔬 Do: price the capstone WMT14 run on four providers

**Question.** The cheapest hourly rate is the obvious way to choose a provider. How much slower could the cheapest-per-hour offer run before it stops being the cheapest *result*?

**Research move: a sensitivity analysis with a break-even threshold.** When an input is unmeasured (here, each provider's real seconds per update), you do not guess it; you compute how wrong it would have to be to change the decision, then ask whether a difference that large is plausible.

**Prediction (write it in your log before running).** Pick one: the cheapest-per-hour offer stays cheapest unless its steps are more than about 5% / 15% / 30% / 50% slower than the next cheapest, at the 0.9-hour overhead assumption.

**Design and inputs.** WMT14 is the translation dataset used in the capstone's English-to-German experiment. Chapter 34 §34.7 records a historical H100 rehearsal at 0.143 seconds per update. We reuse that rate for 100,000 updates, then add an explicitly assumed 0.9 hours of setup and retrieval. **Performance and overhead on all four providers are (unverified).** This experiment measures arithmetic sensitivity, not GPU performance or a bill.

Published rates fetched 2026-10-06: Lambda's single H100 SXM instance is $4.29/hour; Runpod's H100 SXM pod listing is $3.49/hour; DigitalOcean's single HGX H100 on-demand option is $4.41/hour. CoreWeave Classic lists a $4.76/hour HGX H100 GPU component, plus CPU at $0.01/hour per vCPU and RAM at $0.005/hour per GB. We choose 16 vCPUs and 64 GB RAM as worksheet assumptions, yielding $5.24/hour before disk. These are advertised configurations, not guaranteed available offers. [Lambda prices](https://lambda.ai/pricing), [Runpod prices](https://www.runpod.io/pricing), [DigitalOcean prices](https://www.digitalocean.com/pricing/gpu-droplets), [CoreWeave Classic prices](https://www.coreweave.com/pricing/classic).

The baseline worksheet, from section 3's command `.venv/bin/python code/day0/cloud_costs.py`, output **[run here]**:

```text
Lambda 1x H100 SXM: rate=$4.29/h training_h=3.972 training_cost=$17.04 plus_0.9h=$20.90
Runpod H100 SXM: rate=$3.49/h training_h=3.972 training_cost=$13.86 plus_0.9h=$17.00
DigitalOcean 1x HGX H100: rate=$4.41/h training_h=3.972 training_cost=$17.52 plus_0.9h=$21.49
CoreWeave Classic HGX H100 + 16 vCPU + 64 GB RAM: rate=$5.24/h training_h=3.972 training_cost=$20.81 plus_0.9h=$25.53
```

At *equal* runtime the ranking simply follows the hourly rate, so that table cannot surprise you. The experiment relaxes the equal-runtime assumption.

**Metric.** The break-even slowdown: the percentage by which the cheapest-per-hour offer's steps may be slower before its total (training plus overhead) equals the next cheapest offer's.

**Variance source (the error bar).** The overhead hours are an assumption, so the script sweeps them over 0.5, 0.9, 2 and 3 hours and reports the break-even as a range. The 0.143 s/update itself is a single historical measurement on one provider; treat it as the largest unquantified uncertainty.

**Command [run here]** (under a second, CPU only):

```bash
mkdir -p work/day0/clusters
.venv/bin/python - <<'EOF' | tee work/day0/clusters/sensitivity.txt
import sys
sys.path.insert(0, "code/day0")
from cloud_costs import RATES, estimate
rates = sorted((rate, name.split()[0]) for name, rate, _ in RATES)
(cheap, cheap_name), (second, second_name) = rates[0], rates[1]
train_h = estimate(1.0, 0.143, 100_000, 0.0)[0]          # 3.972 h at the reused H100 rate
for overhead in (0.5, 0.9, 2.0, 3.0):
    # slowdown f at which (train_h*f + overhead)*cheap equals (train_h + overhead)*second
    f = ((train_h + overhead) * second / cheap - overhead) / train_h
    print(f"overhead_h={overhead}: {cheap_name} ${cheap:.2f}/h stays cheaper than {second_name} ${second:.2f}/h "
          f"unless its steps are more than {100 * (f - 1):.1f}% slower")
EOF
```

<details><summary>Author's reference output (open after you have written your prediction and run yours)</summary>

**[run here]**, 2026-10-06:

```text
overhead_h=0.5: Runpod $3.49/h stays cheaper than Lambda $4.29/h unless its steps are more than 25.8% slower
overhead_h=0.9: Runpod $3.49/h stays cheaper than Lambda $4.29/h unless its steps are more than 28.1% slower
overhead_h=2.0: Runpod $3.49/h stays cheaper than Lambda $4.29/h unless its steps are more than 34.5% slower
overhead_h=3.0: Runpod $3.49/h stays cheaper than Lambda $4.29/h unless its steps are more than 40.2% slower
```

The break-even range is 25.8–40.2%. Larger overhead *widens* the margin, because overhead hours are billed at the cheaper rate too.

</details>

**Analysis questions.** Why does more overhead make the cheaper offer *more* robust? Is a 26% step-time difference between two "H100 SXM" offers plausible (same chip, different host CPU, storage, network, driver)? What single measurement would replace the assumption?

**What would change your mind.** If the break-even fell below about 10% anywhere in the overhead range, an unmeasured step-time difference could flip the choice, and "pick the lowest hourly rate" would not be a safe rule: you would need a matched short smoke run on both providers first. A margin of 25% or more means the rate is a reasonable first filter, *not* that the offers perform equally.

**What this does not show.** Any provider's real step time, availability, storage or egress charges, interruptions, or a bill. The price table below lists what each row omits.

| Extension to Chapter 34's table | Pricing status | What the arithmetic omits |
|---|---|---|
| Historical Brev H100 SXM $5.15/h | Chapter 34's past catalog quote | Requote before rental |
| Lambda single H100 SXM $4.29/h | Fetched direct published rate | Taxes and offer-specific extras |
| Runpod H100 SXM $3.49/h | Fetched pod listing | Storage, transfer and offer conditions |
| DigitalOcean single H100 $4.41/h | Fetched on-demand rate | Applicable taxes and extras |
| CoreWeave configured $5.24/h | Classic GPU + assumed CPU/RAM | Required root disk and storage |
| AWS or GCP direct | Region/configuration quote required | Whole-node GPU count and storage/network |

This extends Chapter 34's price table without presenting historical AWS/GCP catalog quotes as current prices. Some catalog rows price a whole multi-GPU node while direct pages may price one GPU; always multiply by the number you must rent. No current AWS/GCP numeric quote is claimed here. Do not compare the worksheet totals as complete bills, especially where storage is excluded. The useful quantity is cost per completed, evaluated result. Billing includes environment installation, idle diagnosis and retrieval as well as training. DigitalOcean explicitly says powered-off GPU droplets remain billed until destroyed; “stop” is therefore not a universal billing off switch. Verify the provider-specific lifecycle before any paid session.

### 📓 Act: the researcher's log

Append an entry to your one Day 0 log, `work/day0/log.md` on the laptop, in the [research log format](../code/research/research_log_template.md):

```text
### Day 0: clusters and cloud, break-even slowdown
Date (with timezone):
Question: how much slower can the cheapest-per-hour H100 offer be before it stops being cheapest?
Prediction (written before running): break-even about ____% at 0.9 h overhead
Result: break-even ____% (0.5 h) to ____% (3 h); raw: work/day0/clusters/sensitivity.txt; prices fetched ____
Surprise:
Prediction score (hit = your bucket contains the 0.9 h value; near = the adjacent bucket; miss = further): ____
Next (one action, e.g. the matched smoke run you would buy first, and its budget ceiling):
Critique and my response:
```

**Score the prediction** against the line you wrote before running. Most people guess the margin is small; if you did, write down why.

**Open questions** (one line each):

1. What is the smallest paid smoke run that would measure seconds per update well enough to replace the assumption? [Chapter 34 §34.5–34.8](34_brev_cloud_gpus.md) budgets exactly this.
2. When does a multi-GPU node beat one GPU on cost per *result*, given imperfect scaling? [Chapter 36 §36.7–36.8](36_experiments_one_gpu_to_many.md).
3. Which hidden line item (storage, egress, idle) would most change your total? Chapter 34 §34.3's workflow lists them.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: clusters and cloud/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/clusters/sensitivity.txt > work/day0/clusters_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test -s work/day0/clusters/sensitivity.txt && test -s work/day0/clusters_critique_prompt.txt \
  && sed -n '/^### Day 0: clusters and cloud/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | Likely cause | First action |
|---|---|---|
| sbatch missing locally | This is not a configured Slurm client | Connect to the lab's documented login endpoint |
| Job stays pending | Priority, unavailable resources or constraints | Read squeue reason and site policy |
| Log path cannot open | Directory absent before submission | Create the approved output directory first |
| module name missing | Site-specific software naming | Inspect module avail and lab instructions |
| Kubernetes pod pending | GPU plugin, quota or placement mismatch | Inspect job/pod events; ask the administrator |
| Storage access denied | Wrong account or insufficient IAM permissions | Confirm identity and allowed bucket prefix |
| SSH fails before connection | Local configuration permission error | Use the tested bypass only if appropriate |
| Costs continue after stopping | Provider reserves billable resources | Check lifecycle rules; retrieve before approved destruction |

## 6. Go deeper

| Need | Pointer |
|---|---|
| SSH and persistent remote sessions | [Chapter 27 §27.5](27_linux_and_ssh.md) |
| Data transfer and checksum checks | [Chapter 27b §27b.6](27b_networking_for_ml.md) |
| Distributed-network requirements | Chapter 27b §27b.10 |
| Brev workflow and complete budgeting | [Chapter 34 §34.3, §34.5–34.8](34_brev_cloud_gpus.md) |
| Reproducible experiment directories and sweeps | [Chapter 36 §36.1–36.5](36_experiments_one_gpu_to_many.md) |
| Multi-GPU training and real rental sessions | Chapter 36 §36.7–36.8 |

## 7. ✅ Check yourself

1. May you train on a login node just because SSH works? **Only if the site's policy explicitly permits that work. Normally request compute resources.**
2. Does sbatch success mean training succeeded? **No; it means submission succeeded. Check state, exit code and saved evidence.**
3. Does a Kubernetes GPU limit install CUDA? **No; the image, drivers and device plugin must be appropriate.**
4. Is object storage the same as a mounted training disk? **No; use named-object transfers deliberately and verify complete checkpoints.**
5. Does the cheapest hourly quote guarantee the cheapest capstone? **No; runtime, whole-instance resources, interruptions and overhead determine the result cost.**

## Sources

Every link below was checked to load on 2026-12-08. A quoted phrase means the page was read that day and the phrase is on it; an entry without a quoted phrase was checked to load but not re-read line by line. No cluster or cloud command in this primer was executed; the sources below are what each command catalog relies on.

**Primary sources**

1. SchedMD, [Slurm quick start user guide](https://slurm.schedmd.com/quickstart.html). "sinfo reports the state of partitions and nodes"; "squeue reports the state of jobs or job steps"; "sbatch is used to submit a job script for later execution"; `srun`, `salloc`, `scancel`, `scontrol`, `sacct` (§1; §3 "Slurm in fifteen commands").
2. SchedMD, [`sbatch` manual](https://slurm.schedmd.com/sbatch.html). "sbatch exits immediately after the script is successfully transferred to the Slurm controller and assigned a Slurm job ID"; `%A` and `%a` in `--output`; `--array` with the `%` limit on simultaneously running tasks; at the `--time` limit "each task in each job step is sent SIGTERM followed by SIGKILL"; `SLURM_SUBMIT_DIR`, `SLURM_ARRAY_TASK_ID` (§2 entry 13; §3).
3. Environment Modules, [`module` reference](https://modules.readthedocs.io/en/latest/module.html). `module avail`, `load`, `list` (§3).
4. Kubernetes, [Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/) and [Job v1 API reference](https://kubernetes.io/docs/reference/kubernetes-api/batch/job-v1/). "A Job creates one or more Pods and will continue to retry execution of the Pods until a specified number of them successfully terminate"; `backoffLimit` (default 6), `activeDeadlineSeconds` (§3 "Kubernetes in one page").
5. Kubernetes, [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/). Administrators install vendor drivers and the device plugin; "GPUs are only supposed to be specified in the `limits` section" (§2 entry 14; §3).
6. Kubernetes, [kubectl quick reference](https://kubernetes.io/docs/reference/kubectl/quick-reference/) (§3 kubectl table).
7. AWS, [accelerated computing instances](https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html), [IAM best practices](https://docs.aws.amazon.com/IAM/latest/UserGuide/best-practices.html), [Spot Instances](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/using-spot-instances.html), [`aws s3` CLI reference](https://docs.aws.amazon.com/cli/latest/reference/s3/) (§3). The `--dryrun`, `--recursive` and `--summarize` flags were also checked in the installed CLI's `aws s3 sync help` and `aws s3 ls help`.
8. Google Cloud, [GPU machine types](https://cloud.google.com/compute/docs/gpus), [service-account best practices](https://docs.cloud.google.com/iam/docs/best-practices-service-accounts), [Spot VMs](https://cloud.google.com/compute/docs/instances/spot), [`gcloud storage` reference](https://cloud.google.com/sdk/gcloud/reference/storage) (§3).
9. DigitalOcean, [GPU Droplet pricing](https://www.digitalocean.com/pricing/gpu-droplets). On 2026-12-08 the page still lists "$4.41/GPU/hour" for the on-demand H100 and states "When you power off your GPU Droplet, you are still billed for it" (§4).
10. [Lambda](https://lambda.ai/pricing), [Runpod](https://www.runpod.io/pricing) and [CoreWeave Classic](https://www.coreweave.com/pricing/classic) pricing pages, as fetched by the author on 2026-10-06 (§4).
11. NVIDIA, [Brev documentation](https://docs.nvidia.com/brev/latest/) (§3 "Brev and the decision you actually need").

**Secondary sources to expand with**

- SchedMD, Slurm job array and accounting guides (slurm.schedmd.com/job_array.html, sacct.html): array semantics and exit codes in depth.
- Kubernetes documentation, "Concepts" section: pods, namespaces, persistent volumes.
- Your own lab's cluster handbook: partition names, storage quotas and login-node policy override every general statement here.
- Chapters 34 and 36 of this program for a real rental and a real sweep.

**Unverified claims**

- The sentence "Slurm opens the log before the shell can create directories" (the output directory must exist before submission) is common site guidance; the `sbatch` manual pages opened on 2026-12-08 do not state it (unverified).
- The Lambda, Runpod and CoreWeave rates are the author's 2026-10-06 readings and were not re-read on 2026-12-08; prices change, so requote before any rental.
- Execution of every Slurm, kubectl, `aws s3` and `gcloud storage` command is labelled (unverified) in place.
