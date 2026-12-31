# Chapter 28c: Spark command patterns and the three Brev runs

> **Level:** Beginner → confident remote operator. Assumes Chapters 27, 27b, 28 and 28b.
> **Goal:** Complete the Chapter 28b configuration reference with the orchestrator patterns, historical cloud walkthroughs, checklist and self-check.
> **Code:** `code/nvidia/{wait_for.sh,gpuq,preview_old_logs.sh}` and the Chapter 28b setup files.

**Brev** is NVIDIA’s cloud-GPU provisioning service ([Chapter 34](34_brev_cloud_gpus.md)); **Codex** is the coding agent used by the [recorded launcher](00_cheat_sheet.md#2-commands).

This is the continuation of [Chapter 28b](28b_spark_workstation_setup.md). Section numbers 14–15 continue that reference; headings use 28c so links identify the containing file. Read the labels carefully: **[run on the Spark]** is authoring-time evidence; **[historical cloud output]** comes from the preserved earlier rentals; **[expected]** is a replay/reference, not a new execution. All update/privileged/cloud lifecycle commands remain reference-only here.

## 28c.14 The orchestrator's command log, explained and expanded

> **Mental model — what/why/how:** orchestration coordinates processes and evidence across machines; a printed completion message is not itself proof of successful work.

Before the local demonstrations, run `mkdir -p work/chapters/ch28c`; your new outputs belong there, while historical excerpts retain their recorded paths and author copies are indexed in `runs/research/reference/ch28c/`.

```text
laptop: source + approval → Spark controller: launch/wait/sync
                                             ↓ SSH/API
                                     cloud: bootstrap → job → sentinel
                                             ↓ results pull + verification
                                     controller → deliberate instance deletion
```

**The model:** every arrow has authentication, exit status, timeout and data requirements. (A *sentinel* is a fixed marker line, such as `:: done ===`, that a worker prints at the end so a watcher can grep for it; §28c.14.5.) **Misconception replaced:** a working one-liner is a reliable workflow. `runs/28b_session_commands.md` records 245 numbered entries, including compound commands, from the earlier coordinator. They are starting points for twelve general skills, not a list to execute blindly. Historical command excerpts below are real, sometimes shortened at marked boundaries; they are not newly executed remote/cloud mutations. Replay outputs are **[expected]** unless a preserved log or safe local experiment supplies them.

Prove the process/descriptor part of the model with the owned-process experiment; its exact observed PID is ephemeral, not a future target to kill.

**[run on the Spark]**

```bash
sleep 30 & owned_pid=$!      # start a process you own; $! is its PID
ps -o pid,ppid,pgid,sid,tty,stat,comm -p "$owned_pid"
kill "$owned_pid"            # clean up exactly that PID, never a pattern
```

```text
    PID    PPID    PGID     SID TT       STAT COMMAND
 343708  343600  343598  343598 ?        S    sleep
```

Your PIDs will differ, and in a terminal `TT` shows `pts/N`; the author's harness ran without one, hence `?`.

### 28c.14.1 SSH one-shots and the boundary between three shells

Historical log #91 tested reachability/key login; #93 performed a broad survey; #143 nested SSH from the Spark to the cloud. Representative excerpts are:

```bash
# Historical #91, exact command component
ssh -o BatchMode=yes -o ConnectTimeout=5 learner@192.0.2.11 'echo ok'
# Historical #145, exact command component
ssh -o BatchMode=yes learner@192.0.2.11 'ssh -F ~/.brev/ssh_config -o StrictHostKeyChecking=no tutorial-h100 "tail -12 ~/file.transformer/runs/h100/session.log | cut -c1-150" 2>&1 | grep -v Pseudo'
# Historical #143: remote payload excerpt, not the entire outer command
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader
```
```text
[expected replay] key-authenticated command output, bounded log excerpt, CSV device row
[run on the Spark] authoring runner's SSH attempt instead returned:
Permission denied (publickey,password).
(unverified: no transcript of this attempt is preserved in runs/28b/)
```

**Why.** One-shots inspect remote state without leaving an interactive terminal open. `BatchMode=yes` prevents a password/confirmation prompt from hanging automation; `ConnectTimeout=5` bounds connection establishment, not total command runtime. `-F` selects the generated Brev client config. `cut -c1-150` limits displayed characters, not remote computation. `2>&1` sends stderr into stdout before grep; `grep -v Pseudo` removed a familiar warning but can conceal diagnostic evidence. Preserve an unfiltered log and pipeline statuses.

**How.** Prefer `ssh -T -o BatchMode=yes HOST 'absolute command'`, or ship a script with `ssh HOST bash -s < local.sh`. `-T` explicitly disables terminal allocation; `-t` requests a pseudo-terminal when an interactive program needs one. Historical `StrictHostKeyChecking=no` was expedient but is not the recommended general pattern: verify/pin the instance host key through the available trusted channel. Use `ssh -n` for commands that need no input, particularly inside loops, so SSH cannot consume the loop's stdin. Do not combine `-n` with a script deliberately supplied on stdin.

**Teach.** Keystrokes reach the local shell, which expands quotes/variables and starts the SSH client. It connects over TCP to sshd, negotiates encryption and authenticates the user, then requests a command channel. The server starts the account shell with `-c`; for a command this is generally noninteractive and **not** a login-shell session. Bash's remote-startup exception/Ubuntu return guard (§28b.3) explains PATH surprises. The shell resolves nvidia-smi, which uses NVML, the driver libraries and device nodes to query the kernel/device; output returns over the same encrypted channel. There isn't a new SSH connection for stderr: streams are channel data with distinct handling.

Three quoting levels arise in the nested example: laptop shell, Spark shell, cloud shell. A dollar sign inside outer double quotes may expand before it reaches the intended machine. Single-quote remote code when remote expansion is intended, and reduce nested commands by putting a script on the controller/worker. `%q` is useful for Bash-compatible argument re-quoting, but it isn't a cross-language universal serialization scheme. SSH returns the remote exit status; transport/auth failure commonly returns 255. A pipeline's last grep can obscure that status unless pipefail or explicit status capture is used.

Pseudo-terminal warnings arise when config asks for a TTY but stdin isn't a terminal. A TTY also changes buffering, carriage returns and interactive program behavior. Filtering the warning is less clear than selecting `-T` for batch work. An SSH control master can reuse authentication/TCP setup across many command channels. The author's historical note describes roughly 300 ms versus 3 ms; its measurement log was absent from this mirror, so those values remain **(unverified)** here. Measure on your path using Chapter 27b.7's procedure. Reuse can speed one-shots, but a remote orchestrator script ultimately avoids repeated round trips and nested quoting entirely; this session's `orchestrate.sh` ran on the Spark.

### 28c.14.2 Remote scripts, heredocs and intentional expansion

Log #96 wrote the initial Spark setup script through SSH; #150 wrote the WMT14 repair script; #227 used a Python heredoc to build the larger-batch session. Two real entry lines were:

```bash
# Historical #96: shortened after this real command prefix
ssh -o BatchMode=yes learner@192.0.2.11 'cd ~/file.transformer && ls | head -20 && du -sh . && cat > spark_setup.sh <<"EOF"
# Historical #227: real prefix; body is in the raw log
ssh -o BatchMode=yes learner@192.0.2.11 'cd ~/file.transformer && python3 - <<"EOF"
```
```text
[expected replay] these prefixes require their original body, EOF and closing quote;
they are evidence excerpts, not standalone commands
```

**Why.** A heredoc gives a program multiline stdin while keeping the whole task readable. Writing a worker script removes repeated quoting and makes bootstrap reviewable. **How.** Quote the delimiter when you want literal content. With `<<'EOF'` the shell processing that heredoc doesn't expand variables, backticks or command substitutions; with `<<EOF` it does. In #96 the local outer single quote protected the payload and the remote quoted delimiter protected the file body. Those are two separate protections.

**Teach.** A heredoc isn't a remote-file protocol: it is shell redirection. For `cat > file`, cat copies its stdin into a file opened by the shell. For `python3 -`, Python parses stdin as source. For `ssh host bash -s`, SSH transports stdin and Bash reads it as a script. The quoted delimiter determines when expansion happens; the interpreter receiving those bytes still executes them normally. Avoid embedding a desired secret in either version.

A reusable safer form is to create and syntax-check a local script, copy it, and execute the explicit path. If the script must be generated, write to a temporary path, validate, then atomically rename on the destination. Don't publish a half-written bootstrap that another watcher could start. Record source checksums or Git commit so a later result identifies exactly which script ran. The installer in §28b.3 uses this same “review, validate, replace” principle.

### 28c.14.3 Background jobs, nohup, sessions and all three descriptors

The original Spark setup (#96) ended with a background job; Brev login (#129) used setsid and descriptor closure; the H100 launch (#144) used the corrected form (it had no lock or timeout; the improved replay in §28c.14.b adds both). The worker script `runs/brev/h100_session.sh` stayed on the Spark and is not in this repository (`git ls-files runs/brev` lists only `orchestrate_l40s.sh`), so read #144 as a record and do not run it:

```bash
# Historical #96, command component
nohup ./spark_setup.sh > spark_setup.log 2>&1 &
# Historical #144, exact remote command component (run on the cloud instance)
(setsid nohup bash runs/brev/h100_session.sh > runs/h100/nohup.out 2>&1 < /dev/null &)
# Historical #170, actual launcher tail
-o "$OUT/codex_last_message.md" - < "$PROMPT" > "$OUT/codex.log" 2>&1 &
```
```text
[expected replay] child starts; launcher's $! identifies the most recent background job
```

**Why.** The coordinator encountered an SSH launch that didn't return because a background server retained connection-associated descriptors. `< /dev/null` became an important explicit input-closure habit. **How.** Redirect stdout, stderr **and** stdin. Nohup ignores SIGHUP, but doesn't create a daemon manager or guarantee closure of non-terminal streams. The local pipe experiment reproduces the relevant open-channel mechanism without authenticating a new SSH session:

**[run on the Spark]**

```bash
sleep 2 & echo parent-exited
```

```text
parent-exited
pipe EOF after 2.002s
```

The `pipe EOF after …` line is not printed by the command. The harness (`runs/28b/experiments.py`) ran each command with `bash -c`, captured its stdout through a pipe, and printed how long it took until that pipe reached end-of-file. In the first case the background `sleep` inherited the pipe's write end, so EOF waited about 2 s for it to exit.

**[run on the Spark]**

```bash
nohup sleep 2 > work/chapters/ch28c/nohup-demo.log 2>&1 < /dev/null & echo detached
```

```text
detached
pipe EOF after 0.002s
```

Same harness: here `sleep` writes to a file and reads `/dev/null`, so nothing holds the pipe open and EOF arrives as soon as the shell exits.

**Teach.** A process has PID, parent, process group, session and possibly a controlling terminal. `&` asks Bash not to wait immediately; it doesn't remove those relationships. Nohup changes hangup handling and conditionally redirects terminal-associated descriptors; setsid creates a session without the previous controlling terminal; disown changes the shell's job bookkeeping/hangup behavior. None supplies restart policy, log rotation or successful-job verification. A child holding stdout can delay pipe/SSH EOF even after the launching shell exits; stdin also needs deliberate ownership. We reproduced **descriptor retention locally**, not an authenticated end-to-end SSH hang, and do not claim stdin alone was the isolated historical cause.

`$!` belongs to the launching shell and names the last background job, often a wrapper rather than the Python leaf. `wait "$pid"` collects its exit status when it is your child. `kill -0` checks process existence/permission but not useful progress or identity after PID reuse. A zombie has exited but its parent hasn't reaped it; it can't be “fixed” by sending another kill. An orphan is a still-running child whose parent exited, adopted by an appropriate reaper. Use explicit PID/status files and a unique run directory, not generic process-name guesses.

| Launcher | Survives disconnect? | Attachable? | Logs | Resource/restart policy |
|---|---|---|---|---|
| plain `cmd &` | Not guaranteed | Shell job only | Inherited streams | None |
| nohup + all redirections | Usually, absent other lifecycle restrictions | No | Explicit file | None |
| tmux | Normally yes | Yes | Capture/tee | No automatic restart |
| systemd user service/transient unit | Manager-policy dependent | Journal/optional pipe | Journal/configured file | Cgroups/restarts available |

Make reruns idempotent: unique run directory, no silent overwriting, check input manifests, record completion status, and refuse a duplicate active job. Restarting a bootstrap is safer when it checks the venv rather than recreating it. Restarting training must explicitly distinguish resume from a fresh seed.

### 28c.14.4 flock outside timeout, and why inode identity matters

Historical Part III commands used the shared lock; the recurring real form appears in #101/#105 and the worker scripts:

```bash
# Real worker function from multi_gpu_session.sh
job() { flock "$HOME/file.transformer/.gpu.lock" timeout 600 "$@"; }
# [run on the Spark] safe demonstration uses a separate owned lock
flock work/chapters/ch28c/demo.lock sleep 2 &
flock -n work/chapters/ch28c/demo.lock true
```
**[run on the Spark]**

```bash
flock work/chapters/ch28c/demo.lock sleep 2 &
flock -n work/chapters/ch28c/demo.lock true; echo second-exit=$?
lslocks -o COMMAND,PID,TYPE,PATH
```

```text
second-exit=1
COMMAND            PID  TYPE PATH
flock           343710 FLOCK /home/learner/file.transformer/runs/28b/demo.lock
(lslocks output filtered by the harness to the header and demo.lock rows)
```

The author's harness kept its lock in `runs/28b/`, so the recorded `PATH` shows that folder. Your run shows your `work/chapters/ch28c/demo.lock`.

**Why.** Concurrent kernels/jobs can corrupt timing and compete for shared memory. **How.** Every GPU job uses the **same absolute lock path**, flock outside timeout. `-n` refuses immediately; `-w SECONDS` bounds waiting; an exit code distinguishes lock failure from a command's own result. Outer waiting is not charged to the runtime budget. Reverse it to `timeout 600 flock LOCK cmd`, and queue waiting consumes the same deadline, potentially leaving no execution time.

**Teach.** Flock requests an advisory kernel lock on an opened file description/inode. Cooperating callers trying that same inode wait or fail; unrelated software can ignore it. The lock survives as long as an appropriate descriptor remains open. Deleting/recreating the pathname while another process holds the old inode creates two lock objects and breaks mutual exclusion. The file can remain on disk when nobody holds it; existence isn't proof of active work. `lslocks` in our experiment proves actual ownership, and the second caller's exit 1 proves contention.

If timeout terminates a wrapper, consider its process group and detached descendants. A worker that deliberately daemonizes can outlive the wrapper; don't build training scripts that do that. GPUq stores trusted command scripts and takes a separate runner lock, then takes the GPU lock for exactly one job. Its first version is intentionally small: no distributed fairness, automatic retries or preemption. Submission isn't permission to leave a long unattended run; the timeout and owner policy still apply.

### 28c.14.5 polling, sentinels and bounded reusable watchers

Historical #98 watched setup; #137 watched orchestration; #184 fixed a regex interpretation mistake. Real excerpts:

```bash
# Historical #98, complete command
until ssh -o BatchMode=yes learner@192.0.2.11 'grep -q "TFLOPS\|rror\|Traceback" ~/file.transformer/spark_setup.log 2>/dev/null'; do sleep 15; done; ssh -o BatchMode=yes learner@192.0.2.11 'tail -15 ~/file.transformer/spark_setup.log'
# Historical #184, loop component
until ssh -o BatchMode=yes learner@192.0.2.11 'test -f ~/file.transformer/runs/27b/REPORT.md || ! pgrep -f "codex_ch27b|runs/27b" >/dev/null'; do sleep 180; done
```
```text
[expected replay] periodic remote checks; stops when its condition is true
```

**Why.** Polling at a sensible interval avoids burning CPU/network and repeated authentication. **How.** Bound the whole loop, each SSH connection, and any API call; use the delivered `wait_for.sh LOG LITERAL_PATTERN TIMEOUT_SECONDS` for local fixed-string waiting. Separate success, failure and “still running” status; a missing success line is not automatically a hang. **Teach.** A watcher evaluates a condition, sleeps, then evaluates again. Its worst detection latency is roughly its poll interval plus command time. Backoff is useful during provisioning, but a maximum deadline remains necessary. Event-driven `inotifywait` helps for local filesystem events; a local watcher cannot magically receive remote events without transport.

`tail -f | grep -m1` can watch a stream, but an outer timeout and pipeline lifecycle cleanup are still needed. Watcher regexes are particularly treacherous: grep default BRE uses `\|` as GNU alternation; pgrep uses ERE where `|` is alternation and `\|` is a literal bar. The incorrectly escaped pgrep pattern (#181: `pgrep -f "codex_ch27b\|codex exec"`) matched nothing, so `! pgrep` was true at once and the watcher exited early. The "fixed" #184 pattern has the opposite flaw: the remote `bash -c '… pgrep -f "codex_ch27b|runs/27b" …'` that sshd starts has that pattern text in its own command line, so pgrep always finds at least that shell and the liveness branch can never report "gone"; only the `test -f REPORT.md` branch could end the loop. A read-only reproduction on the Spark (`ssh spark 'test -f /nonexistent_zz || ! pgrep -f "zzq_marker|runs/zzq" >/dev/null'`) exits 1 although no such process exists; writing the pattern as `"[z]zq_marker|runs/[z]zq"` (the bracket stops the pattern from matching its own text) exits 0. Test your match against the actual process lines before using it as a liveness predicate.

```text
approved instance → launch worker → poll unique success/failure status
      ↓ failure/timeout                    ↓ success
 preserve diagnostics                pull results + verify manifest
      └──────────────────────────────→ deliberate delete → confirm absent
```

The historical sentinel was `:: done ===`. A crash before that line left the watcher waiting; a stale sentinel from an earlier run could falsely indicate success. Better scripts write a unique run-ID status file atomically after all required steps succeed, and an EXIT trap writes failure status. Timed-out polling should trigger diagnosis/owner-budget handling, not blindly delete before results are recovered. A queue replaces repeated polling when several local experiments contend for one GPU.

### 28c.14.6 process hygiene, regexes and the self-kill failure

Log #220 used `pkill -f orchestrate_l40s.sh`; the next command (#221) replaced it with an anchored pattern after the fixing shell killed itself. Two real components plus a process-tree inspection were:

```bash
# Historical #220, DO NOT replay broadly
pkill -f orchestrate_l40s.sh
# Historical #221, inspection component
P=$(pgrep -f "^bash \./orchestrate_l40s\.sh")
# Historical #244, tree component
ps --forest -o pid,etime,cmd --ppid $P | cut -c1-110
```
```text
[expected replay] broad full-command match includes enclosing shell text;
anchored pattern narrows to bash ./orchestrate_l40s.sh; tree shows direct children
```

**Why.** The enclosing `bash -c`/SSH command line literally contained the pattern, so `pkill -f` could target the controller itself. The author reports this happened twice; the retained log shows the broad-to-anchored repair sequence, not two timestamped kernel signal traces. **How.** Inspect with `pgrep -af` first; use owned PID records plus identity checking; quote anchors/escaped dots; stop only the job you own. Never use this chapter to kill other agents. `-f` matches full command lines, `-x` requires a full match, and pgrep/pkill use ERE.

**Teach.** Process name and command line are different fields. A shell may contain its child's intended command text without being that child. Anchoring at `^bash ./...` distinguishes that specific startup form, but fails if a different launcher uses an absolute path or `exec`; it isn't universal. PID reuse means a recorded number still needs command/start-time verification. Signals express requests: TERM usually terminates, INT commonly becomes Python KeyboardInterrupt, HUP often indicates session loss, KILL cannot be caught. A TERM trap can checkpoint/clean up; KILL cannot run it.

`ps --forest --ppid` selects direct children, not necessarily every descendant; pstree or a full filtered tree helps. `/proc/PID/status` shows state/resources, `fd` shows open descriptors, and `environ` can explain launch settings but contains secrets—filter/redact, never publish wholesale. `fuser -v /dev/nvidia*` and `nvidia-smi --query-compute-apps` help identify GPU users, not authorize stopping them. A D-state process waits in uninterruptible kernel I/O, possibly NFS/storage; even KILL may wait for that kernel operation. Diagnose the dependency before adding stronger signals.

### 28c.14.7 rsync/scp, direction, filters and data contracts

The log's initial mirror (#96), selective source pull (#211), and WMT14 repair (#150) used different transfer contracts. Real representative components are:

```bash
# Historical #96, initial mirror component
rsync -az --delete --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'ckpt' --exclude '*.pt' ./ learner@192.0.2.11:~/file.transformer/
# Historical #211, selective code pull component
rsync -az --include '*/' --include '*.py' --include '*.sh' --include '*.yaml' --include '*.yml' --include '*.md' --include '*.example' --include '.env.example' --exclude '*' learner@192.0.2.11:~/file.transformer/code/nvidia/ code/nvidia/
# Historical #221, exact recovery copy component
scp -q -F ~/.brev/ssh_config ~/file.transformer/paper/attention_is_all_you_need.txt tutorial-l40s:~/file.transformer/paper/
```

How to run the tests, on a laptop or on the Spark under the GPU lock: [`code/README.md`](../code/README.md).

```text
[expected replay] source mirror; selected source files; explicit training text copy
[historical actual failure] excluding *.pt omitted required WMT14 train.pt;
excluding paper/ omitted the GPT training text
```

**Why.** A source-only mirror should omit venvs/checkpoints, but the cloud job needs explicit data inputs. **How.** `-a` recursively preserves common file metadata/symlinks; `-z` compresses transfer data; `--delete` removes destination entries absent from the source according to filtering rules. `--include '*/'` allows directory traversal before later matching source suffixes; first matching filter wins. `--exclude '*'` rejects remaining files. `--relative` preserves indicated relative path components when syncing selected paths from a common root. `scp -q` suppresses progress; `-F` uses Brev aliases. None validates data completeness by itself.

**Teach.** Rsync runs a process at each end, commonly with SSH transporting its protocol. It builds a file list, compares metadata, and can reuse matching destination blocks with its delta algorithm rather than sending every byte ([§27b.6](27b_networking_for_ml.md) (portable overview)). Compression helps text; already compressed weights can gain little while consuming CPU. A trailing source `/` copies directory contents; absent slash includes the directory itself. Filter rules affect traversal and transfer selection; a trailing `/` targets directories and `**` can match across path components. Excluded destination content is generally protected from deletion unless you choose options changing that behavior.

The first H100 job got FileNotFoundError for `train.pt`. The script was present and torch worked; the loader couldn't open its input. The broad `*.pt` filter treated serialized training pairs as if they were disposable model checkpoints. The L40S job similarly had code and a GPU but no paper text because `paper/` had been omitted. Both failures require a data manifest rather than a more permissive system package installation. Include precise essential inputs, keep checkpoints excluded where appropriate, and test readability/size/hash remotely **before launch**.

For repeatable orchestration, keep three contracts: laptop→Spark source mirror excludes generated runs; Spark→cloud source plus named input manifest; cloud→Spark selected results/checkpoints. The original blanket runs exclusion also omitted `runs/brev/h100_session.sh`, requiring a separate scp. Don't put a mandatory worker script only inside a directory your mirror excludes. Prefer source-controlled `code/` scripts.

```bash
# [expected] audit before any real delete-enabled sync
rsync -azn --itemize-changes --exclude .venv --exclude runs/ ./ spark-batch:~/file.transformer/
# Explicit required data, separate from checkpoint policy:
rsync -a --partial -e 'ssh -F ~/.brev/ssh_config' \
  code/wmt14/data/wmt14/train.pt tutorial-h100:~/file.transformer/code/wmt14/data/wmt14/
```
```text
[expected] itemized proposed source changes; partial transfer retained for resume
(unverified: no new cloud transfers during this chapter)
```

`--partial` can retain incomplete destination data for retry; immutable-file verification still matters. Scp is fine for a few known files and simpler when delta/filter machinery isn't needed. Audit deletions with `--dry-run -i`, compare destination identity/marker, and pull back artefacts before destroying ephemeral disks. A successful transfer exit status plus a manifest/hash check is stronger evidence than “the directory has files.”

### 28c.14.8 cloud lifecycle, hang handling and a real budget boundary

Historical #131/#134/#245 cover selection, creation and a hang repair:

```bash
# Historical #131, actual read-only component
timeout 90 $B search --gpu-name H200
# Historical #134, exact creation component, costs money; not replayed
setsid nohup ~/.local/bin/brev create tutorial-h100 --type gpu_1x_h100_sxm5 --timeout 1200 >> create.log 2>&1 < /dev/null &
# Historical #245, exact bounded retry component, not replayed
timeout 240 ~/.local/bin/brev create tutorial-l40s2 --type massedcompute_L40Sx4
```
```text
[historical actual] H200 catalog had no match; H100 selected instead;
initial API request had TLS handshake timeout; retry created an instance
[historical] second L40S create (#227) blocked about 13 minutes before the bounded retry:
approval marker appended 12:30:03 CDT, controller started only after the killed create, 12:43:25
(the session account said roughly 25 minutes; the file timestamps do not support that)
```

**Why.** A provisioning API can hang or return uncertain status while a billable instance already exists. **How.** Authenticate intentionally (`brev login --skip-browser` prints the login URL instead of opening a browser; you complete the approval in a browser yourself), search the live catalog, record type/rate/approval, create once with a deadline, then check `brev ls` before retrying. `--type` fixes the chosen catalog SKU ("Comma-separated instance types to try (fallback chain)"); `--timeout` is the CLI's own waiting bound ("Seconds to wait for ready (default: 300)") [from docs: [Brev CLI, instance creation](https://docs.nvidia.com/brev/cli/instance-creation)], while outer `timeout` bounds the process. They are not equivalent controls on provider resources. `brev refresh` updates client SSH configuration; `ssh -F ~/.brev/ssh_config NAME` consumes it. Delete only the named approved instance after verified recovery of results.

**Teach.** `brev create` requests a control-plane operation, which asks a provider for a VM/container and attached GPU. Cloud-init/bootstrap prepares the environment; sshd can be reachable before that completes. “RUNNING, BUILDING, NOT READY” therefore distinguishes infrastructure state from development readiness. Killing/timing out the client does not cancel every server-side request. A TLS handshake timeout is a transport/control-plane failure, not proof the GPU type lacks capacity. Query state before repeating create to avoid duplicate cost.

Budget from before create through confirmed deletion, including waiting/bootstrap/debugging, rather than charging only kernel time. The historical approval marker `runs/BREV_MULTIGPU_APPROVED` recorded the chosen type, rate and session cap. Its existence in an old log isn't permission for a new rental. A robust controller records instance ID and start/deletion timestamps, periodically compares elapsed budget, and checks results before cleanup. Don't embed a broad delete-all command in a failure trap; a connection failure shouldn't destroy another user's resource.

The lifecycle is search→create→wait RUNNING/ready→refresh→SSH→bootstrap→input sync/preflight→launch→wait status→sync/verify results→delete→confirm absent. Some historical scripts synchronized source before bootstrap; either order works if architecture checks and input preflight finish before the workload. §28c.14.b explains the three actual runs. **[from docs]** [Brev guide](https://docs.nvidia.com/brev/), [GPU instances](https://docs.nvidia.com/brev/latest/concepts/gpu-instances) (running instances are billed hourly; a deleted instance loses its data), [CLI reference](https://docs.nvidia.com/brev/cli/cli-overview), [search flags](https://docs.nvidia.com/brev/cli/search-discovery); refresh CLI help/catalog before using historical flags or prices. The CLI reference does not list `--skip-browser`; that flag comes from the installed `brev login --help` (unverified against the web pages).

### 28c.14.9 read logs as byte streams before believing appearances

Log #216 inspected the “empty” orchestrator log; #217 viewed a range; #219 found the traceback. The logs `runs/brev/orchestrate_l40s.log` and `orchestrate_l40s.log.1` stayed on the Spark and are not in this repository, so on a clone these commands print `No such file or directory`; read them with their recorded output. Real components:

```bash
# Historical #216
head -c 700 ~/file.transformer/runs/brev/orchestrate_l40s.log | cat -A | cut -c1-160 | head -12
# Historical #217
sed -n 12,91p ~/file.transformer/runs/brev/orchestrate_l40s.log | tr -d "\r" | cut -c1-150 | grep -v "^$" | tail -40
# Historical #219, remote command component
grep -n -B2 -A12 "^Traceback" runs/multigpu/session.log | head -60 | cut -c1-170
```
**[run on the Spark]**

```bash
tail -c 600 runs/brev/orchestrate_l40s.log.1 | cat -A
```

```text
=============================================$
Pseudo-terminal will not be allocated because stdin is not a terminal.^M$
Pseudo-terminal will not be allocated because stdin is not a terminal.^M$
Pseudo-terminal will not be allocated because stdin is not a terminal.^M$
============================================================$
Pseudo-terminal will not be allocated because stdin is not a terminal.^M$
Pseudo-terminal will not be allocated because stdin is not a terminal.^M$
Pseudo-terminal will not be allocated because stdin is not a terminal.^M$
============================================================$
```

(Re-run read-only during review; the file is 6,437 bytes and 99 lines, not empty. The first line is a partial separator because `tail -c 600` starts mid-line. `^M` is a carriage return: the SSH warning lines end in `\r\n`.)

**Why.** A nonempty file can appear blank in a short tail if separator/status rows dominate it. **How.** Check bytes/lines, visible control characters, relevant ranges, then matched context. `head/tail -c N` select bytes; `tail -f` follows growth; `grep -n` adds line numbers, `-A/-B` adds after/before context, `-c` counts matching lines, `-o` prints matching fragments. `sed -n 'a,bp'` suppresses other lines and prints the range. `tr -d '\r'` removes carriage returns for reading, not necessarily for archival preservation. `cat -A` shows line ends/control characters.

**Teach.** stdout and stderr are separate streams until redirection combines them. Progress bars commonly rewrite one terminal line with carriage returns; reading them as newline records produces misleading output. Python may buffer file/pipe output; `-u`/PYTHONUNBUFFERED makes debugging timely. A sentinel marks a state only if its placement/uniqueness is correct. “ORCHESTRATION COMPLETE” in the H100 log did not mean sync succeeded: the script lacked fail-closed handling and printed it after an rsync error.

Use `tee -a` to append a readable transcript and separate `metrics.jsonl` for one structured numeric record per event. `jq` can parse JSON, while awk selects numeric columns from stable whitespace formats. `ls -la | awk '{print $5,$9}'` is useful interactively but not a robust filename parser when names contain spaces. `less -R +F` follows colored logs and lets you interrupt into navigation. Preserve raw output; normalize only a reading copy so carriage-return behavior and errors aren't lost.

A 5 KB file and a quiet tail are not evidence of stalled GPU work. Pair logs with the owned process tree and a meaningful progress metric, then identify whether silence is buffering, waiting, repeated separators or a crash. The excerpt above is the real tail of the historical log; an earlier draft showed only separator rows picked out of the file, which hid the warning lines and their carriage returns.

### 28c.14.10 inspection one-liners as models, not spells

The survey (#94), large-file review (#172) and firewall probe (#242) used these real command components:

```bash
# Historical #172
du -sh paper runs tutorial/figures code notebooks 2>/dev/null
find . -path ./.venv -prune -o -type f -size +20M -print | head
# Historical #242
nc -zv -w3 192.0.2.11 8299 2>&1 | tail -1
# Historical #94
nvidia-smi --query-gpu=name,memory.total,memory.used,compute_cap,driver_version --format=csv
```
```text
[expected replay] directory block totals; selected large files; TCP probe; device CSV
[run on the Spark] this chapter's actual sizes/telemetry are in §§28b.5/8/12
```

**Why.** Inspection narrows the failing layer before changing anything. **How.** `du -sh` summarizes human-readable allocated blocks; `df -h` reports filesystem space. `find -prune -o` avoids venv traversal then applies file/size predicates; `+20M` is a chosen threshold, not a claim a matching file is disposable. `stat -c` selects metadata fields such as size/modification time; use birth/change times only with their actual semantics. `nc -z` probes without transferring payload, `-v` explains result, `-w3` bounds its wait.

**Teach.** A successful nc connection proves that address/port accepted TCP at that moment, not application correctness, TLS or authorization. This session used it to show a firewall wasn't the explanation for that particular reachability stall; it didn't certify every port. `ss -ltnp` lists listening TCP sockets numerically with process information where permitted. Local address describes binding; peer `*` doesn't mean a client is connected. `Recv-Q/Send-Q` mean different queues for listening versus established sockets, so interpret the socket state first.

Nvidia-smi query CSV is a scriptable telemetry interface; selecting fields avoids parsing a decorated table. For Spark memory.total/used can be `[N/A]`; `free -g` is the shared-pool companion. H100/L40S expose discrete-device memory counters, so preserve platform differences. `uptime` load average counts runnable/uninterruptible demand, not percent CPU usage. A load near one on twenty CPUs doesn't imply one-twentieth GPU load, and high load can include stuck I/O. Numbers need units, denominator and observation interval before they are conclusions.

### 28c.14.11 Python inside Bash, safe edits, tests and thread budgets

Log #7 edited multiline Python source; #17 ran pytest; #235 installed to an explicit interpreter. Representative real command components are:

```bash
# Historical #17
../.venv/bin/python -m pytest -q 2>&1 | tail -15
# Historical #68, exact test component
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/test_numpy_backprop.py -q 2>&1 | tail -1
# Historical #235, exact install component
/snap/bin/uv pip install --python .venv/bin/python lm_eval trl peft accelerate torchao gguf datasketch
```
```text
[expected replay] test summary; explicit-target package resolution/installation
[historical H100 result] 234 passed, 2 skipped in 74.94s
```

**Why.** Sed substitutions become fragile with replacement delimiters, multiline boundaries and escaping. The big-batch edit (#226) mixed `|` delimiters with a replacement pipeline, and the next step (#227) used Python. **How.** `python3 - <<'EOF'` reads literal source on stdin; `python -c` is for short code; use explicit `.venv/bin/python` when package imports matter. Assert the old text occurs exactly once before replacing it, parse JSON with json instead of regex, and atomically write after validation. The controlled sed reproduction and Python fix are actual:

**[run on the Spark]**

```bash
printf '%s\n' old | sed 's|old|left|right|'
```

```text
sed: -e expression #1, char 12: unknown option to `s'
```

**[run on the Spark]**

```bash
python3 -c 'print("old".replace("old","left|right"))'
```

```text
left|right
```

**Teach.** Bash parses quoting/redirection first; Python then parses the resulting source bytes. Quoting a heredoc protects shell expansion, not the semantics of Python code. Python edits can still be wrong, so inspect a diff and use parser/tests afterward. A program returns a status to its parent; `set -e` reacts only in its defined contexts, including exceptions around conditions. Pipefail prevents `tail` success hiding pytest failure. For larger edits, a real source-control patch is clearer than repeated string replacements.

`-m pytest` runs the selected interpreter's module; `-q` reduces noise, `-x` stops at the first failure, `-k` selects tests by expression. OMP_NUM_THREADS=4 applies to that command's child environment, not permanently to the shell. On GB10, measured 4/10/20 CPU matmul times differed ([§28b.12](28b_spark_workstation_setup.md) (portable overview)), so “all cores” isn't a default speedup. `uv pip --python` avoids confusion about whichever pip script happens to lead PATH, but indexes still determine CUDA builds (§28b.6). The large historical preinstall command coordinated package installation instead of several agents mutating the same venv concurrently; reuse that ownership lesson, not its package list blindly.

### 28c.14.12 Git snapshots and long-command launchers

The orchestrator initialized source Git (#173), excluded other writers' unfinished paths from a snapshot (#215), and wrapped a long Codex command (#170). Real representative components:

```bash
# Historical #173
git init -q -b main
# Historical #215, exact index exclusion component
git reset -q code/19_moe_rag_agents.py tutorial/figures/rag_recall.png 2>/dev/null
# Historical #170, real launcher form with model subsequently corrected in #176
nohup "$CODEX" exec --skip-git-repo-check -m sol-6.1 --sandbox workspace-write \
  -c sandbox_workspace_write.network_access=true \
  -o "$OUT/codex_last_message.md" - < "$PROMPT" > "$OUT/codex.log" 2>&1 &
```
```text
[historical] sol-6.1 was rejected; launcher changed to gpt-6.1-sol
[expected replay] initializes branch; unstages selected paths; writes agent log/last answer
(unverified as current model/account compatibility; historical outcome only)
```

**Why.** A snapshot makes an agent's delivery reviewable, but `git add -A` can include other agents' half-written files. **How.** Establish file ownership, inspect status/diff, then stage exact paths. The historical `git add -A && git reset -q <wip paths>` (#195; #215 staged explicit paths and then reset two of them) excluded known unfinished paths from the **index** without deleting them. Repo-local `git config user.name/user.email` avoided changing global identity. `git commit -q -m` recorded a multiline message; for longer bodies use a temporary file/heredoc and `git commit -F FILE`. No Git history was initialized or committed in this mirror during our authoring.

**Teach.** Working tree, index and commit are separate states. Resetting named index paths doesn't remove working files. `git diff --stat` shows unstaged changes; `git diff --cached` shows staged changes; `git diff HEAD~1 HEAD --stat` compares two accepted snapshots (with only `HEAD~1`, `git diff` compares that commit with your working tree, uncommitted edits included). `git log --oneline` is navigation and `git show --stat` summarizes a commit. Review content, not just file counts. Git won't preserve external model/data objects simply because the script references their path.

The author's daily workflow is a branch for code/config changes, a unique run directory per experiment, and tags for accepted capstone configurations/results pointers. A branch isn't mandatory for every seed trial; avoid branch proliferation without code changes. Stash preserves your own uncommitted changes but can conceal others' work in a shared tree, so prefer isolated checkouts or exact staging. LFS, DVC or HF Hub can track large artefacts/revisions; ordinary Git should retain manifests and provenance. **[from docs]** [DVC](https://dvc.org/doc/start), [Git documentation](https://git-scm.com/docs).

A launcher turns an error-prone long command into a case-table choice with known prompt/log/output paths, printed PID and immediate return. `--skip-git-repo-check` allowed the earlier mirror workflow, `--sandbox workspace-write` selected write scope, `-c` supplied a configuration override, `-o` selected final-answer output, and trailing `-` read prompt stdin. These are historical CLI flags, not proof of today's account/model availability; inspect installed help when adapting. Keep sandbox/network changes task-scoped rather than copying them into global config. Nothing here changes Codex config/auth/plugins.

The corrected generic lesson is to parameterize the verified model/tool version, test the foreground invocation once, then background it with an explicit input file, all output redirections and status evidence. Immediately tail the log and verify the owned PID/command. The model-name failure proves that successful process creation isn't successful tool startup. The same pattern applies to training/evaluation: select a config in a case table, use a unique run ID, write the exact command and status, and let the launcher return without leaving SSH streams open.

### 28c.14.b The three Brev runs, taught step by step

> **Mental model — what/why/how:** provisioning, connectivity, computation and billing are four different state machines.

```text
owner approves price + duration → Brev API → provider allocates VM → cloud-init
                                                       ↓              ↓
                                              billing clock       install/SSH
Spark source mirror → rsync → cloud venv → worker → sentinel + exit status
                                               ↓
                                     pull + verify result bundle
                                               ↓
                                    approved deletion → billing stops
```

**The model:** the remote GPU is rented time; successful SSH is only the beginning of the experiment. **Misconception replaced:** `RUNNING`, `launched`, or an orchestrator's “COMPLETE” means the scientific task passed. The following read-only experiment was run on the Spark against the copied cloud logs, not against a new paid instance. It checks the actual worker success evidence before trusting a controller headline.

For the interconnect arithmetic behind these multi-GPU throughput numbers, see [Chapter 36 §36.8](36_experiments_one_gpu_to_many.md#368-a-gated-multi-gpu-session-on-brev).

**[run on the Spark; historical cloud outputs]**

```bash
rg 'FileNotFoundError|gradient equivalence PASS|:: done ===' \
  runs/h100/session.log runs/multigpu/session.log runs/multigpu2/session.log
```

```text
runs/h100/session.log:FileNotFoundError: ... 'code/wmt14/data/wmt14/train.pt'
runs/h100/session.log::: done ===
runs/multigpu/session.log:gradient equivalence PASS
runs/multigpu/session.log::: done ===
runs/multigpu2/session.log:gradient equivalence PASS
runs/multigpu2/session.log::: done ===
(excerpts; the H100 file includes an explicitly appended successful rerun record)
```

**Why.** An old failure and a later success can coexist in an appended log. **How.** Preserve failed attempts under distinct names and associate each success with its worker command, timestamp and output directory. **Teach.** A sentinel is an application-level assertion, not a magic kernel state. Read the work immediately before it and check the worker's exit status. A controller that ignores an rsync error can claim completion with no results. The H100 controller did exactly that after the instance disappeared: its last failed synchronization was followed by “ORCHESTRATION COMPLETE.” That controller timestamp is not a deletion timestamp and must not become a fabricated rental bill.

The following walkthroughs are a repeatable recipe for **an owner-approved future session**, using the historical names/types to make the correspondence clear. None of the provisioning, authentication, synchronization to cloud, or deletion commands was executed during this chapter's authoring. Existing logs were read only. Prices are the earlier search quotes in [§34.3](34_brev_cloud_gpus.md), not today's guaranteed availability. Check a fresh quote and budget before ordering. Preserve normal SSH host-key checking; the historical controllers disabled it, but their convenience is not a reason to bypass identity checking in your own workflow.

#### Run 1 — H100 SXM5: distinguish a fast GPU from a complete training experiment

**Why this instance?** The goal was to time dense math, verify the tutorial suite, and obtain short GPT and WMT14 timings rather than train a final model. The historical search offered one H100 SXM5 at Lambda for **$5.15 per hour**. Its dedicated HBM is a useful comparison with the Spark's unified-memory bandwidth. One GPU avoids introducing distributed synchronization into this first timing test. The machine was x86_64; copying the Spark's Arm `.venv` would have been wrong even if the directory looked identical.

**How — reserve and connect, in order.** Login's `--skip-browser` prints the login URL instead of opening a browser (`brev login --help`); it does not bypass authentication. Search describes inventory; create starts the paid lifecycle. `--type` identifies the provider offering rather than merely the marketing GPU name. `timeout 240` bounds the local client's wait; it does **not** prove that a timed-out API request created no VM. After any timeout, inspect the account inventory before retrying the same name.

**[expected replay; based on historical commands #129–144]**

```bash
brev login --skip-browser
brev search --gpu-name H100 --wide
timeout 240 brev create tutorial-h100 --type gpu_1x_h100_sxm5
brev ls
brev refresh
ssh -T -F ~/.brev/ssh_config -o ConnectTimeout=20 tutorial-h100 \
  'hostname; uname -m; nvidia-smi'
```

```text
[expected] authenticate → inspect quoted offering → request VM
[historical] tutorial-h100 became RUNNING; SSH reached an x86_64 H100 SXM5
[historical] driver 570.148.08; nvidia-smi "CUDA Version" 12.8 (newest CUDA the driver supports; compute capability is 9.0)
(unverified replay: confirm the exact current type string from brev search)
```

The historical type must be confirmed against the search result rather than assumed to remain orderable. `-F` selects Brev's generated SSH configuration, including provider connection details. `-T` disables terminal allocation for a script. `ConnectTimeout=20` bounds connection establishment, not training. First wait for `RUNNING`, then refresh, then retry a harmless SSH identity command with a deadline. `RUNNING BUILDING NOT READY` means a VM exists while bootstrap is still progressing. Do not launch package installation merely because TCP 22 accepts a connection.

**How — synchronize code and required data separately.** This is the improved version of the historical rsync, retaining the lesson of the failure. The trailing source `/` copies directory contents. `-a` preserves ordinary attributes recursively; `-z` compresses transfer data. `-e` selects SSH and its config. `--dry-run -i` previews itemized changes. Excluding `.venv` prevents architecture contamination; excluding `runs/` prevents uploading caches/results and is intentional. Data files are a positive, audited transfer rather than casualties of a global weight-file exclusion.

The worker script `runs/brev/h100_session.sh` is not in this repository, so the `scp` line below fails on a clone; write your own worker script at that path first, or name your script in its place.

**[expected replay]**

```bash
cloud=tutorial-h100
transport="ssh -T -F $HOME/.brev/ssh_config -o ConnectTimeout=20"
rsync -az --dry-run -i -e "$transport" --exclude .venv --exclude runs \
  --exclude __pycache__ --exclude 'paper/*.pdf' ./ "$cloud:~/file.transformer/"
# After inspecting that preview, use the same command without --dry-run -i.
rsync -a --dry-run -i -e "$transport" \
  code/wmt14/data/wmt14/{train.pt,valid.pt,test.pt} \
  "$cloud:~/file.transformer/code/wmt14/data/wmt14/"
scp -q -F ~/.brev/ssh_config runs/brev/h100_session.sh \
  "$cloud:~/file.transformer/runs/brev/h100_session.sh"
```

```text
[expected] previews identify code, paper text and three tokenized data splits
[expected] -q suppresses scp's progress meter; scp transfers the omitted worker
(unverified replay: create destination runs/brev first; copy tokenizer model/vocab too)
```

Create the destination `runs/brev` via SSH before that scp. The original controller excluded `runs`, then tried to launch a worker living under `runs/brev`; the orchestrator separately copied the worker to repair that omission. Its `--exclude '*.pt'` also removed `train.pt`, despite saying “repo + WMT14 data” in its log. An English headline cannot override rsync's rules. Inventory the dataset directory on both sides, including tokenizer `.model` and `.vocab` files, and compare checksums/size before spending GPU time. §28c.14 pattern 7 supplies the audit habit.

**How — bootstrap on the cloud, not on the Spark.** The recorded worker selected `cu128` from the driver's reported CUDA version (nvidia-smi's "CUDA Version: 12.8", not the GPU's compute capability 9.0), created a Python 3.12 venv, and installed torch/torchvision from that index. It installed numpy, matplotlib, pytest, transformers, sentencepiece, sacremoses, datasets and sacrebleu from the normal index in a separate command. The resulting runtime was **torch 2.11.0+cu128**, CUDA runtime 12.8, cuDNN **91900**, CUDA available. The provider's system Python was 3.10.12; it did not determine the venv's Python version.

**[expected replay; central historical worker lines]**

```bash
uv venv .venv --python 3.12 --seed
uv pip install --python .venv/bin/python torch torchvision \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python numpy matplotlib pytest transformers \
  sentencepiece sacremoses datasets sacrebleu
```

```text
[historical] Python 3.12 environment; torch 2.11.0+cu128; CUDA available True
[expected replay] actual versions depend on pins/index contents; record them
```

**Teach.** Driver capability constrains which CUDA runtime can work; it is not proof that the same toolkit exists on PATH. uv resolves a wheel matching Python ABI, CPU architecture and platform tags, downloads into its cache, and populates the venv. The CUDA runtime and cuBLAS packaged with torch remain distinct from the host driver's `libcuda`. Freeze or lock the actual dependencies before comparing machines. The old H100 script's unknown-version fallback to `cu128` is too optimistic; the later L40S script rejects an unsupported case explicitly. Prefer that failure to an unexplained import error.

**How — launch, observe, retrieve, close.** All three standard streams matter. The improved replay wraps the worker in the node's lock and 600-second runtime bound. Worker stdout/stderr go to a known file and stdin closes, so the SSH session can return. The SSH command's `$!` is a remote worker PID, not a local SSH PID; save it remotely when implementing a reusable launcher. The historical worker emits a dated `:: done ===` at the end. A bounded watcher must also detect nonzero completion, because `set -e` can stop before the sentinel.

The launch line below runs the same missing `runs/brev/h100_session.sh`; it works only after the previous step has put a worker script of yours at that path on the instance.

**[expected replay]**

```bash
ssh -T -F ~/.brev/ssh_config tutorial-h100 \
 'cd ~/file.transformer && mkdir -p runs/h100 && nohup flock ~/file.transformer/.gpu.lock timeout 600 bash runs/brev/h100_session.sh > runs/h100/nohup.out 2>&1 < /dev/null &'
timeout 3600 bash -c 'until ssh -T -F "$HOME/.brev/ssh_config" tutorial-h100 \
  "grep -q \":: done ===\" ~/file.transformer/runs/h100/session.log"; do sleep 30; done'
rsync -az -e "ssh -T -F $HOME/.brev/ssh_config" --exclude '*.pt' \
  tutorial-h100:~/file.transformer/runs/h100/ work/chapters/ch28c/h100_results/
# Only after validating the copied evidence and saving needed checkpoints:
brev delete tutorial-h100
```

```text
[expected] launcher returns; watcher waits; result files arrive; deletion closes rental
[historical] initial worker failed on train.pt; a separate rerun succeeded
(unverified replay; excludes checkpoints intentionally, so retrieve wanted weights separately)
```

**What the numbers mean.** These are historical cloud measurements from `runs/h100/session.log`, not new measurements on the Spark:

| Work | H100 result | Interpretation |
|---|---:|---|
| N=4096 matmul, fp32 / TF32 / bf16 / fp16 | 51.7 / 406.3 / 802.1 / 773.3 TFLOPS | Same `2N³/time` convention; TF32 permits tensor-core math on fp32 inputs |
| N=8192, same order | 51.8 / 370.2 / 742.5 / 712.1 TFLOPS | Shape/kernel choice changes achieved rate; not a model tokens/s claim |
| 4 GB clone, read+write | 2,767 GB/s | Numerator counts both reads and writes; do not double-count again |
| Test suite | 234 passed, 2 skipped, 74.94 s | Skips are not passes; these historical tests differ from this chapter's setup tests |
| “10M” GPT, actual 9,482,112 parameters | 200 steps, 12 s, 32,768 tokens/step | Rough cumulative 546k tokens/s from rounded time; startup/evaluation included |
| “100M” GPT, actual 75,596,544 parameters | 100 steps, 38 s, 32,768 tokens/step | Nickname is not parameter count; rough cumulative 86k tokens/s |

The Spark's current [§28b.12](28b_spark_workstation_setup.md) (portable overview) N=8192 bf16 measurement was **80.82 TFLOPS** and clone bandwidth **228.0 GB/s**. Ratios 742.5/80.82 ≈ **9.19** and 2767/228 ≈ **12.14** compare these specific implementations and runs. Against the tutorial's canonical Spark summary values (98 TFLOPS bf16 at 8192³, 246 GB/s copy; AUTHORING.md) the same H100 rows give 742.5/98 ≈ **7.6** and 2767/246 ≈ **11.2**; the spread is itself a reminder that one Spark run is not the Spark. They are not promised speedups for attention, data loading, or training. Different torch/driver versions, precision settings, warmup and clock/thermal states constrain the comparison. A benchmark is a question about a defined workload, not a scalar ranking of every capability.

The smaller GPT's training loss fell to **0.034**, while validation rose from its best **2.691** at step 100 to **3.853** at step 200. This is overfitting to a tiny paper-text corpus, not improved general language understanding. The larger configuration ended at training **1.590**, validation **2.690**; a 100-step sample cannot establish model quality. “Fast” and “useful” are separate observations.

**WMT14 failure and rerun.** The Python exception named `code/wmt14/data/wmt14/train.pt` exactly. The fix was to transfer the missing splits and tokenizer files, confirm the remote directory, then rerun the training command rather than rerun every benchmark. Read `runs/brev/wmt14_fix.log` as the primary raw rerun evidence; the short projection later appended to `runs/h100/session.log` was a derived annotation.

**[historical cloud output; raw rerun excerpt]**

```text
data: 4,468,939 train pairs, 3,000 valid, vocab 37000
model: 63,082,496 parameters  (d_model 512, 6 layers, 8 heads, d_ff 2048)
recipe: Adam(0.9,0.98,1e-9), Eq.3 warmup 4000 (peak lr 6.99e-04), label smoothing 0.1, dropout 0.1, 25000 tokens x 1 accum per step, device cuda, bf16 autocast
step    300 ep  1 train 9.049  val 8.034  nll 7.633 (ppl 2065.1)  greedy BLEU  0.03  lr 5.26e-05  43s
trained 300 steps in 0.7 min
last checkpoint       : val loss 8.034  nll 7.633 (ppl 2065.07)  greedy BLEU (full val) 0.01
(excerpt of runs/brev/wmt14_fix.log on the Spark: SSH warning, checkpoint-average and save lines omitted)
```

The model has encoder and decoder parameters; “base” means the stated dimensions, not a guarantee of reproducing every paper detail. Step 300 is still inside the 4,000-step warmup: learning rate **5.26×10⁻⁵** is far below the peak. NLL **7.633** gives perplexity `exp(7.633) ≈ 2065`, an untrained-quality signal. BLEU **0.03** on the short greedy subset and **0.01** on full validation are different evaluation sets, not contradictory measurements.

The timing arithmetic is `43/300 = 0.143333 s/step`; 100,000 steps would take **3.9815 hours**, costing **$20.50** at $5.15/hour **if that average remained unchanged**. This excludes provisioning, transfer, checkpointing changes, full evaluations, interruptions and any provider billing minimum. `25,000 / 0.143333 ≈ 174,419` is a nominal batch-budget token rate, not a measured count of nonpadding tokens. A 300-step timing run does not demonstrate final BLEU, convergence or paper reproducibility. Record a projection as a projection.

#### Run 2 — four L40S GPUs: why adding GPUs can reduce throughput

**Why this instance?** The next question was whether this tutorial's DDP/FSDP adapter behaved correctly and how a small model scaled across 1, 2 and 4 GPUs. The quote was **massedcompute_L40Sx4, $4.22/hour for the whole instance**. Multiplying the quoted hourly rate by four would overcharge the estimate. The goal was a bounded comparison and gradient-equivalence check, not buying a long distributed training run.

**How — the ordered lifecycle.** Use the same authenticated CLI and fresh search as run 1, but a different name/type. Wait for RUNNING with a deadline, refresh the config, then perform a harmless identity/GPU-count check. These central commands correspond to historical #199–224; output below comes from the preserved controller/worker logs.

**[expected replay]**

```bash
brev login --skip-browser
brev search --gpu-name L40S --wide
timeout 240 brev create tutorial-l40s --type massedcompute_L40Sx4
brev ls
brev refresh
ssh -T -F ~/.brev/ssh_config tutorial-l40s 'hostname; nvidia-smi -L'
rsync -az --dry-run -i -e "ssh -T -F $HOME/.brev/ssh_config" \
  --exclude .venv --exclude runs --exclude __pycache__ \
  --exclude code/wmt14/data --exclude 'paper/*.pdf' --exclude 'paper/0*' \
  ./ tutorial-l40s:~/file.transformer/
```

```text
[historical] 12:15:21 CDT RUNNING BUILDING NOT READY
[historical] four NVIDIA L40S devices; driver 580.126.09; nvidia-smi "CUDA Version" 13.0 (compute capability 8.9)
[historical retry] 12:25:58 CDT RUNNING COMPLETED READY
[expected] inspect preview, then repeat the transfer without --dry-run -i
```

This worker lives under `code/nvidia`, so excluding `runs` no longer omits it. Its bootstrap installs uv into a project-local target only if missing, uses Python 3.12, selects `cu130` for this driver, then installs torch and numpy. It refuses to execute on `example-gpu-host` and requires `MULTIGPU_SESSION_APPROVED=1`. That marker expresses authorization already granted for the historical run; copying the marker into another session is not fresh owner approval. Its lock and timeout cover all ranks of each cloud job.

**[expected replay; after data audit and owner approval]**

```bash
ssh -T -F ~/.brev/ssh_config tutorial-l40s \
 'cd ~/file.transformer && mkdir -p runs/multigpu && MULTIGPU_SESSION_APPROVED=1 nohup bash code/nvidia/multi_gpu_session.sh > runs/multigpu/nohup.out 2>&1 < /dev/null &'
timeout 3600 bash -c 'until ssh -T -F "$HOME/.brev/ssh_config" tutorial-l40s \
  "grep -q \":: done ===\" ~/file.transformer/runs/multigpu/session.log"; do sleep 30; done'
rsync -az -e "ssh -T -F $HOME/.brev/ssh_config" --exclude '*.pt' \
  --exclude uv-cache --exclude inductor --exclude triton \
  tutorial-l40s:~/file.transformer/runs/multigpu/ work/chapters/ch28c/multigpu_results/
# Verify logs, JSON and the gradient PASS before closing the paid instance:
brev delete tutorial-l40s
```

```text
[historical] corrected worker launched at 12:26:05 CDT
[historical] session done; results copied 12:27:49; controller complete 12:27:50
[expected] deletion is a separate API action; verify inventory after deletion
```

**What went wrong?** The first rsync excluded **all of `paper/`**, while the training code opens its paper text as the corpus. Each rank received working Python code and a GPU, but no training text. The failed attempt remains `runs/multigpu/session.log.failed1`. The fix narrowed the exclusions to PDFs and numbered paper artefacts, preserved `paper/attention_is_all_you_need.txt`, and relaunched. This is the same class of defect as H100's missing `train.pt`: payload dependencies are part of the run contract.

During repair a broad `pkill -f` matched the SSH shell's own command line and killed the fixing session. Pattern 6 explains the anchored `pgrep -f '^bash \./orchestrate_l40s\.sh'` correction. Do not replay its kill against today's processes. The apparent “empty” controller log was also diagnostic distraction: repeated separator rows dominated the tail. `cat -A`, worker-log inspection and file sizes distinguished “no useful recent lines” from “no file contents.” Preserve these failures; deleting them would remove the lesson that a working GPU cannot rescue a missing input.

**[historical cloud measurements; final 100-step cumulative rows]**

| GPUs | Tokens per update | Tokens/s | Speedup vs 1 | Efficiency = speedup/GPUs |
|---:|---:|---:|---:|---:|
| 1 | 1,024 | 29,913 | 1.000 | 1.000 |
| 2 | 2,048 | 50,682 | 1.694 | 0.847 |
| 4 | 4,096 | 39,556 | 1.322 | 0.331 |

Each GPU processes batch 8 × block 128 = **1,024 tokens**. Holding per-GPU work fixed while increasing total work is **weak scaling**, not a fixed global-batch speed test. One hundred steps took rounded **3.4, 4.0 and 10.4 seconds**; the reported cumulative rates use more precise internal timers and include startup. Don't reconstruct exact rates from the rounded display seconds. Four GPUs produced more aggregate work per update but spent so long coordinating that aggregate throughput was lower than two.

**Teach — do the communication arithmetic.** There are **9,482,112 parameters** in the throughput model. With fp32 gradient storage, the payload is `9,482,112 × 4 = 37,928,448 bytes`, or **37.93 MB / 36.17 MiB**. Ideal ring all-reduce (the collective that sums every rank's gradients and returns the sum to every rank; Chapter 22) transfers `2(p−1)/p × S` bytes per rank: **37.93 MB** at two ranks and **56.89 MB** at four. Four ranks together move about **227.57 MB** per step under this simplified model. Bucketing, protocol, overlap and topology alter actual traffic/timing. No measured effective collective bandwidth here justifies converting that byte count into a precise all-reduce time.

A small model and 1,024-token microbatch issue many short kernels. Python dispatch, kernel launches and collective synchronization can consume a large fraction of each step. L40S has PCIe connectivity rather than H100-style NVLink; the later topology check shows PHB paths and NCCL's disabled GPU P2P messages. Communication/startup costs are therefore a plausible explanation for the curve, but this is not a profiler-isolated attribution. The correct next experiment changes compute per synchronization and measures again — run 3 does that.

**Correctness is a separate result.** The fp32 equivalence test used a **different, 1,120,896-parameter model**, batch 4 × block 32, one step. One process accumulated two microbatches; two DDP ranks each handled one. Both had effective **256 tokens**. The canonical data adapter aligned examples and the gradient comparison covered **56 tensors**.

```text
[historical] tensors=56 max_abs_grad_diff=0 loss_diff=0
gradient equivalence PASS
```

Zero maximum absolute difference proves equality of the **saved tested gradients** under that seed, data ordering, dtype and reduction implementation. It doesn't prove every gradient under bf16, every future step, dropout configuration, or optimizer trajectory will be bitwise equal. Without matching examples/effective batch, comparison would test a different loss instead of the distributed implementation. The two-GPU FSDP2 demonstration also completed: at step 20, loss **2.8400**, gradient norm **1.096**, rounded **2.5 s**, **16,384 tokens/s**. FSDP shards state to fit larger models; this small demonstration does not promise higher speed than DDP.

#### Run 3 — four L40S GPUs again, with sixteen times more work per GPU

**Why repeat the rental?** Run 2 suggests overhead dominates the tiny microbatch. A useful follow-up holds the throughput model at **9,482,112 parameters** and increases per-GPU tokens from `8×128=1,024` to `32×512=16,384`, exactly **16×**. Sequence length also changes attention cost, so this isn't a pure batch-only experiment. The approved second session used the same provider offering and **$4.22/hour**, with `multi_gpu_session_big.sh`. During authoring the bundle initially was absent; it arrived before final review and is included here from `runs/multigpu2/` and `runs/multigpu_results2/`.

**How — order and recovery.** Login/search precede a separately approved create. The historical `brev create` (#227) stalled for about **13 minutes**: the approval marker it appended just before `brev create` is stamped 12:30:03 CDT, and the controller, which #227 starts only after that create returns, logged its start at 12:43:25 CDT, right after #245 killed the hung client and bounded a retry with `timeout 240`. (The session account said about 25 minutes; the file timestamps do not support that.) That duration isn't a measured invoice line. The preserved TLS handshake timeout belongs to the H100 create (`runs/brev/create.log`, 11:25 CDT); no such error is preserved for this run. Either way, inventory inspection before retry prevents accidental duplicate rentals. Use the same RUNNING → refresh → SSH → audited rsync sequence, changing the instance name and worker.

**[expected replay]**

```bash
brev login --skip-browser
brev search --gpu-name L40S --wide
timeout 240 brev create tutorial-l40s2 --type massedcompute_L40Sx4
brev ls
brev refresh
ssh -T -F ~/.brev/ssh_config tutorial-l40s2 'hostname; nvidia-smi -L'
rsync -az --dry-run -i -e "ssh -T -F $HOME/.brev/ssh_config" \
  --exclude .venv --exclude runs --exclude __pycache__ \
  --exclude code/wmt14/data --exclude 'paper/*.pdf' --exclude 'paper/0*' \
  ./ tutorial-l40s2:~/file.transformer/
```

```text
[historical] 12:43:53 CDT STARTING BUILDING NOT READY
[historical] 12:48:05 CDT RUNNING BUILDING NOT READY; SSH then succeeded
[historical] 12:48:12 CDT first worker launch
[expected] repeat inspected rsync without preview flags, then bootstrap/launch
```

The bootstrap again selected cu130 and torch **2.14.1+cu130** on four GPUs. It reused the project venv and checked CPU architecture before trusting it. Its worker loop runs `python -m torch.distributed.run --standalone --nproc_per_node=N` for N=1,2,4. `--nproc_per_node` launches one training process per GPU, not extra data-loader workers. The rendezvous exchanges rank/connection information before training, so a failure there can leave the GPU idle while the paid clock continues.

The first attempt failed before useful training: the TCPStore (the small key-value server through which the ranks rendezvous) tried a provider hostname that could not resolve, repeatedly warning about IPv6 lookup and eventually timing out after **300,000 ms**. The preserved file is `session.log.failed_rendezvous`. This error concerns rendezvous addressing; it does not demonstrate a broken CUDA kernel. The later successful attempt began at **18:18:57 UTC** (13:18:57 CDT) and completed at **18:20:18 UTC**. The available logs do not retain the exact repair command, so we cannot claim which mutation fixed it. The general single-node repair is an explicit loopback rendezvous endpoint, verified before relaunching; do not alter global network settings to fix an intra-node rendezvous blindly.

**[expected diagnostic/repair; not asserted as the historical fix]**

```bash
getent hosts "$(hostname)"
.venv/bin/python -m torch.distributed.run --nnodes=1 --nproc_per_node=2 \
  --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0 \
  code/nvidia/multigpu_train.py --device cuda --steps 2 --batch 4 --block 32
```

```text
[expected] hostname lookup is visible; port 0 requests a free local rendezvous port
[expected] two local ranks complete a short approved smoke test
(unverified replay; run under the cloud node's GPU lock and timeout)
```

Avoid combining `--standalone` with an endpoint override without checking the installed launcher's semantics; standalone chooses its own rendezvous defaults. Read the c10d warning before setting `NCCL_SOCKET_IFNAME`: NCCL's collective interface selection and the rendezvous server's advertised hostname are different layers. The old controller also searched `multi_gpu_session.sh` while the launched worker was `multi_gpu_session_big.sh`; full-command matching can include the checker's shell and hide that mismatch. Prefer a saved PID plus exit-status file, not a substring guess.

**[expected replay; after a successful smoke test]**

```bash
ssh -T -F ~/.brev/ssh_config tutorial-l40s2 \
 'cd ~/file.transformer && mkdir -p runs/multigpu && MULTIGPU_SESSION_APPROVED=1 nohup bash code/nvidia/multi_gpu_session_big.sh > runs/multigpu/nohup.out 2>&1 < /dev/null &'
timeout 3600 bash -c 'until ssh -T -F "$HOME/.brev/ssh_config" tutorial-l40s2 \
  "grep -q \":: done ===\" ~/file.transformer/runs/multigpu/session.log"; do sleep 30; done'
rsync -az -e "ssh -T -F $HOME/.brev/ssh_config" --exclude '*.pt' \
  --exclude uv-cache --exclude inductor --exclude triton \
  tutorial-l40s2:~/file.transformer/runs/multigpu/ work/chapters/ch28c/multigpu_results2/
# Validate the result bundle before the approved shutdown:
brev delete tutorial-l40s2
```

```text
[historical] controller copied results and printed COMPLETE at 13:20:49 CDT
[historical] worker ended with :: done ===; gradient-equivalence PASS
[expected] deletion remains a separate confirmed action
```

**What changed, number by number?** The final 60-step cumulative throughput rows are:

| GPUs | Global tokens/update | Tokens/s | Speedup | Efficiency |
|---:|---:|---:|---:|---:|
| 1 | 16,384 | 197,956 | 1.000 | 1.000 |
| 2 | 32,768 | 358,191 | 1.809 | 0.905 |
| 4 | 65,536 | 416,601 | 2.105 | 0.526 |

Four GPUs now beat two in aggregate throughput, though the extra two GPUs still deliver diminishing returns. At fixed 60 updates, elapsed rounded times are **5.0, 5.5, 9.4 s**; increasing world size increases total tokens trained, so do not read the 9.4 s as “slower to do the same work.” Model-estimated achieved FLOPS at the last rows are **14.06, 25.45 and 29.60 TFLOPS**, a training-work estimate rather than the standalone matmul benchmark. Losses **2.3172, 2.3027, 2.3109** do not establish a quality ranking because the global batches differ.

The fp32 equivalence test again reported **56 tensors, max_abs_grad_diff=0, loss_diff=0, PASS**, with the smaller correctness model. FSDP2 on two GPUs reported **198,240 tokens/s**, loss **2.7632**, gradient norm **0.503**, rounded **3.3 seconds** at 20 steps. It is a state-sharding demonstration with a shorter observation window; compare memory footprint and matching workloads before deciding it is the faster method.

The topology matrix reports **PHB** between every pair, meaning paths through a PCIe host bridge, not NVLink. NCCL reports **P2P disabled between connected GPUs**, a missing optional `libnccl-net.so`, and socket interface selection. The optional plugin warning alone isn't a failed job; the worker completed. Socket selection in initialization doesn't by itself measure every intra-node payload path. Profile actual collectives before claiming a precise transport bottleneck. This evidence supports the practical rule: amortize synchronization with sufficient useful work, then measure speedup and cost per token rather than count GPUs.

#### Costs: what the timestamps can and cannot establish

**Why.** A credit balance is money, so an invented deletion time is worse than an incomplete estimate. **How.** Record provider create/billing-start/deletion timestamps or invoice rows next time. These copied logs contain work times and controller times but not confirmed billing endpoints for every rental. **Teach.** A run's compute duration is smaller than its paid lifetime. Idle bootstrap, failed rendezvous and waiting for a controller consume paid time too. A timeout stops your client, not necessarily the provider VM. Convert UTC and CDT consistently before subtracting times.

**[derived from historical timestamps/work durations; not invoices]**

| Run | Observable interval or work | Arithmetic at quoted rate | Meaning |
|---|---|---|---|
| H100 | 74.94 s tests + 12 s GPT + 38 s GPT + 43 s WMT14 | 167.94/3600 × $5.15 = **$0.240** | Lower bound for those recorded tasks only; provisioning/other work omitted |
| L40S small | RUNNING 12:15:21 → controller complete 12:27:50 CDT | 749/3600 × $4.22 = **$0.878** | Observed running window; billing could start earlier/end later |
| L40S big | RUNNING 12:48:05 → controller complete 13:20:49 CDT | 1964/3600 × $4.22 = **$2.302** | Includes failed rendezvous/wait; not a confirmed invoice |
| Observed subtotal | Above lower-bound/window estimates | **$3.420** | Not the actual total deducted from the $50 credit |

The author's account of the paid lifetimes (create to delete; not invoices) is roughly H100 **≈1.2 h** → 1.2 × $5.15 ≈ **$6.18**, first L40S **≈15 min** → 0.25 × $4.22 ≈ **$1.06**, second L40S **≈40 min** → (40/60) × $4.22 ≈ **$2.81**, about **$10.05** in all. These durations are consistent with the logs (H100 create began 11:25:15 CDT in `runs/brev/create.log`; the second L40S existed from 12:43:53 to at least 13:20:49 CDT), and they are larger than the observed windows in the table, as they should be. The exact total and exact remaining credit are **unverified**. The source session's rough budget notes (for example “H100 ≈ $6”) are estimates, not provider accounting, and cannot resolve the gap. Use `remaining = $50 − confirmed charges`; do not assert `$46.580 remaining` from the table. If the lower-bound windows were all billed at those prices, they would consume at least the stated amounts before omitted time/fees; pricing/billing policies must still be checked. The hypothetical 100k-step WMT14 projection of **$20.50** is a separate future expense, not part of the short H100 session's bill.

Apply this checklist to your Chapter 37 first cloud run: obtain a fresh quote and explicit budget; choose a unique name; bound create/wait/bootstrap; check inventory after timeout; verify SSH host identity; exclude architecture-specific venvs; positively inventory all data/worker files; smoke-test CUDA and rendezvous; record dependency/runtime versions; launch with closed stdin and explicit logs; require status plus sentinel; pull and validate results before deletion; verify deletion/invoice; preserve failures and label projections. A complete cloud experiment ends with both scientific evidence and a closed rental lifecycle.

### Commands I should know by heart

This is a recall table, not an invitation to execute every command. Operands are placeholders; destructive or administrative commands remain previews until deliberately authorized. The referenced sections provide command/output pairs and the explanation.

| Command | What it does / right lever | Section |
|---|---|---|
| `hostname; id` | Identify host and process authority | 28b.1 |
| `hostnamectl` | Read kernel/host/platform identity | 28b.1 |
| `timedatectl` | Check zone and synchronization | 28b.13 |
| `type -a uv` | Find every shell resolution candidate | 28b.3 |
| `command -v python` | Identify current interpreter selection | 28b.6 |
| `readlink -f PATH` | Resolve symlink chain | 28b.5 |
| `printenv NAME` | Check exported value only | 28b.4 |
| `source .venv/bin/activate` | Edit this shell's PATH | 28b.6 |
| `uv venv --python 3.12` | Create project interpreter environment | 28b.6 |
| `uv pip install --python .venv/bin/python …` | Target an explicit environment | 28b.6 |
| `uv pip freeze --python .venv/bin/python` | Record installed distributions | 28c.14 |
| `uv lock --dry-run` | Preview dependency resolution | 28b.6 |
| `uv cache dir` | Locate uv's cache | 28b.5 |
| `bash -n SCRIPT` | Parse without executing | 28b.13 |
| `ssh -T -o BatchMode=yes HOST CMD` | Bounded unattended authentication pattern | 28c.14.1 |
| `ssh HOST bash -s < local.sh` | Send a script as remote stdin | 28c.14.2 |
| `nohup CMD > log 2>&1 < /dev/null &` | Detach streams and ignore HUP | 28c.14.3 |
| `ps -o pid,ppid,pgid,sid,tty,stat,cmd` | Inspect process/session relationships | 28c.14.6 |
| `pgrep -af '^exact-pattern'` | Inspect matching full command lines | 28c.14.6 |
| `kill -0 PID` | Probe existence/permission, not success | 28c.14.6 |
| `kill -TERM PID` | Request owned process termination | 28c.14.6 |
| `wait "$pid"` | Reap own child and get status | 28c.14.3 |
| `flock FILE timeout 600 CMD` | Queue, then bound runtime | 28c.14.4 |
| `flock -n FILE CMD` | Fail immediately if lock is busy | 28c.14.4 |
| `tail -f LOG` | Follow newly appended bytes | 28c.14.9 |
| `grep -n -A3 -B3 PATTERN LOG` | Match with line numbers/context | 28c.14.9 |
| `cat -A LOG` | Reveal carriage returns/hidden structure | 28c.14.9 |
| `sed -n '20,40p' LOG` | Print a line interval | 28c.14.9 |
| `df -h; du -sh DIR` | Filesystem space vs named-file usage | 28c.14.10 |
| `find DIR -type f -size +1G` | Locate large regular files | 28c.14.10 |
| `ss -ltnp` | Read listening TCP endpoints/owners | 28b.7 |
| `nc -zv -w3 HOST PORT` | Probe TCP connectivity without app protocol | 28c.14.10 |
| `rsync -az --dry-run -i SRC/ DST/` | Audit transfer direction and selection | 28c.14.7 |
| `scp -q -F CONFIG FILE HOST:PATH` | Simple file copy with selected SSH config | 28c.14.7 |
| `brev search --gpu-name NAME --wide` | Inspect offerings before ordering | 28c.14.8 |
| `timeout 240 brev create …` | Bound client wait; inspect inventory afterward | 28c.14.8 |
| `brev ls; brev refresh` | Inventory then refresh connection config | 28c.14.8 |
| `python3 - <<'PY'` | Run quoted multiline Python stdin | 28c.14.11 |
| `.venv/bin/python -m pytest -q` | Test with the selected interpreter | 28c.14.11 |
| `git diff --cached` | Review what will be committed | 28c.14.12 |
| `git show --stat` | Inspect accepted snapshot summary | 28c.14.12 |
| `journalctl --user -u UNIT` | Read user-service logs | 28b.10 |

### Five exercises, with solution sketches

1. **Wait safely.** Write a watcher for a fixed line `TRAINING_DONE` in a log, with a 120-second deadline. Explain why the worker's failure status must also be checked. **Solution:** use `bash code/nvidia/wait_for.sh LOG TRAINING_DONE 120`; missing success returns 124 at timeout. Poll a separate owned status file to report failure early; do not accept a stale sentinel from an old run.
2. **Stop only your worker.** Start your own `sleep` child, save `$!`, inspect its `/proc/PID/status`/command, signal TERM, then wait. Explain why `pkill -f sleep` is unsafe in a shared machine. **Solution:** a saved child PID plus identity checks limits scope; a broad full-command regex also matches other users' work or the caller's command line. `wait` obtains the child's status and prevents a zombie.
3. **Audit a mirror.** Preview source→destination with `--dry-run --itemize-changes`; include paper text but exclude PDFs/venv/cache. Explain what adding `--delete` would remove. **Solution:** inspect both direction and unmatched destination files; use a dedicated mirror destination, not a directory mixing original data and generated outputs. Confirm tokenizer/data dependencies before transfer.
4. **Explain scaling.** Calculate big-batch four-GPU speedup/efficiency from 416,601 and 197,956 tokens/s. Why isn't it four? **Solution:** 2.105×, 52.6%; larger compute amortizes overhead but PCIe/collectives, startup and attention workload still limit scaling. These are weak-scaling cumulative measurements, not fixed-work speedups.
5. **Close the rental.** Design launch→status/sentinel→pull→verify→delete with a timeout on each transition and a maximum-cost deadline. What happens if SSH fails during result pull? **Solution:** retain the VM only within the approved cap, retry boundedly, alert the account administrator, preserve a cloud checkpoint if possible, and follow the preapproved timeout/deletion policy. Never claim local success or silently extend a paid budget.

## 28c.15 The configuration checklist and troubleshooting

> **Mental model — what/why/how:** configuration is only useful when the actual process sees it and the resulting operation succeeds.

```text
file setting → startup/launcher → process environment + permissions → operation
      ↑                                ↓                                  ↓
 deliberate change ← evidence comparison ← check interpreter/host ← measured result
```

**The model:** test the consuming process, not just the configuration file. **Misconception replaced:** writing an export or enabling a service proves the environment works. This final experiment parses shell scripts, exercises installer preservation in temporary homes, checks redaction and validates the service/project syntax. It neither trains nor installs system packages.

**[run on the Spark]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/nvidia/test_workstation_setup.py -q
```

```text
.......                                                                  [100%]
7 passed in 1.16s
```

**Why.** A reference becomes reliable through explicit acceptance checks. **How.** Complete this checklist after re-image or a deliberate configuration change. **Teach.** Different checks prove different layers: unit syntax isn't service startup, CUDA import isn't workload correctness, a returned SSH command isn't a finished worker. Record what was observed and what remains expected. Keep the known-good manifest with your code/run results; revisit one layer at a time when behavior changes.

- ✅ Identify `example-gpu-host`, aarch64, the intended UID/groups and execution surface (§28b.1).
- ✅ Record DGX OS OTA history, running kernel, driver/runtime/toolkit and known-good versions before updates (§28b.2; §29.2).
- ✅ Inspect startup files; preview backed-up dotfile installation; keep interactive behavior out of automation (§28b.3; §27.2).
- ✅ Use the environment table; export only purposeful values; keep secrets out of dumps (§28b.4, §28b.13).
- ✅ Confirm CUDA/uv/Python resolution and free disk/cache locations (§28b.5).
- ✅ Keep explicit Python/torch pins and an architecture-specific venv; select its notebook/IDE interpreter (§28b.6; §29.4/29.7).
- ✅ Reserve DHCP address, verify DNS/time/SSH and bind applications to loopback; tunnel to them (§28b.7; §27b.3–5).
- ✅ Inspect Docker/CDI/image provenance, mount ownership and shared memory before a container run (§28b.8; §30.4/30.9).
- ✅ Prefer user/project-local tools; inspect checksum/version; do not overwrite installed tools blindly (§28b.9).
- ✅ Verify a service's endpoint/logs and know how to stop/disable it; this chapter's demo was removed (§28b.10).
- ✅ Place datasets/results/caches deliberately; preview backups and test restoration (§28b.11; §27b.6).
- ✅ Sample temperature, power and clocks beside the workload; use the common GPU lock ([§28b.12](28b_spark_workstation_setup.md) (portable overview)).
- ✅ Check limits, unified-memory headroom, thread count, encoding, file permissions and cleanup scope (§28b.13).
- ✅ Record command/config/data revision/seed/dependencies/driver and exit status for every run (§28c.14; §36).
- ✅ Require explicit cloud price/budget, input audit, verified results and confirmed deletion (§28c.14.b; §34; §37).

### Troubleshooting: observe before changing

| Symptom | Why / evidence | How / scoped remedy | Teach / reference |
|---|---|---|---|
| Desktop login loop after driver update | GUI session failure can coexist with working SSH; inspect installed pair and session journal | Preserve work via SSH; follow release-specific NVIDIA recovery guidance; don't blindly reinstall CUDA | (unverified: the [Known issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html) page had no entry for this symptom on 2026-12-08; the guide's contents list System Repair and System Recovery pages, which were not opened), §28b.2; not reproduced here |
| Held packages / upgrade mismatch | Held package or managed platform repository may block a coordinated update | Read `apt-mark showhold` and package policy; inspect Dashboard guidance; administrator decides changes | **[expected]** output depends on host; §28b.2 |
| Disk full despite deleting one file | Cache/images/open deleted files or another filesystem still consume space | Compare `df`, `du`, Docker df and owned open descriptors; preview targeted cleanup | §28b.5/11; never blanket-prune shared caches |
| TLS/token “not yet valid” / expired | Clock or certificate/auth issue; don't assume firewall | Check NTP/time first, then endpoint/certificate and token validity without printing token | §28b.13 time; synchronization affects TLS validation |
| Locale warnings / decode error | Unsupported locale or inherited LC override | Inspect `locale`; use installed C.UTF-8 and explicit encoding for files | §28b.13, reproduced ASCII decode failure |
| uv snap works in terminal but not shell | PATH/mount/namespace differs; snap wrapper isn't a standalone ELF | Compare `type -a`, `readlink`, host surface; use installed host snap through intended launcher | §28b.3/6; observed restricted-surface failure |
| User service cannot connect to bus | Shell lacks access to user's runtime/bus, or manager isn't available | Verify `/run/user/UID/bus` and login surface; do not invent another user's UID | §28b.10; observed initial verifier failure, corrected host invocation |
| User service fails or chooses wrong Python | `%h`, unit WorkingDirectory/ExecStart and permissions disagree | Inspect `systemctl --user status` and journal, verify exact venv binary; daemon-reload after editing | §28b.10; no PATH-dependent interpreter |
| Non-login shell cannot find nvcc/uv | Interactive-only exports aren't universal; startup rules differ (this Spark: `/usr/local/cuda/bin` comes only from login shells via `/etc/profile.d/nv_paths.sh`; Chapter 27.2) | Use explicit paths or a controlled launcher; compare child environment | §28b.3/4; don't source an entire interactive rc in scripts |
| torch import fails after global LD change | Loader selected conflicting CUDA/cuDNN libraries | Test a fresh process with `env -u LD_LIBRARY_PATH`; inspect loaded mappings | §28b.6 loader experiment; undo the narrow override rather than reinstall everything |
| GPU memory total shows N/A | GB10 unified memory isn't dedicated VRAM accounting | Monitor `free` plus torch allocations and other processes | [§28b.12](28b_spark_workstation_setup.md) (portable overview)/13; N/A is not “no GPU memory” |
| DDP idle while clock keeps billing | Rendezvous/name resolution failure precedes training | Read c10d address/timeout; single-node explicit loopback smoke test; bounded retries | §28c.14.b run 3; do not hide the failure with a sentinel |
| Watcher ends with no result | Wrong regex, stale sentinel or controller ignored child error | Save PID/status; unique run dir; require validated output; report nonzero transfer | §28c.14.5/6 and H100 controller failure |

### ✅ Check yourself

**1. Where does an interactive alias belong, and why doesn't it configure a service?** In `.bashrc`/`.bash_aliases`, provided your login file sources `.bashrc`: on this Spark `~/.bash_profile` does not, so `ssh spark` and tmux windows ignore it until you add `[ -f ~/.bashrc ] && . ~/.bashrc` (Chapter 27.2). systemd starts ExecStart directly with its unit environment, not your interactive shell.

**2. Does activating a venv start another Python process?** No. Sourcing activation edits the current shell's PATH/VIRTUAL_ENV/prompt; the next Python executable then uses the venv's `pyvenv.cfg`.

**3. Why is global LD_LIBRARY_PATH usually wrong for pip torch?** It can override the wheel's tested runtime libraries with toolkit/system versions; the host driver library and pip runtime libraries have different jobs.

**4. What does the common GPU lock guarantee?** Cooperative jobs using the same inode/path queue instead of running concurrently. It is advisory, doesn't constrain nonparticipants, and should wrap timeout so waiting doesn't consume execution time.

**5. Why use loopback Jupyter plus an SSH tunnel?** The application is reachable through authenticated SSH without opening an unauthenticated LAN service. Keep Jupyter's token/authentication too; network binding and app authentication are separate controls.

**6. Why can GPU allocation threaten CPU processes on the Spark?** CPU and GPU share the unified physical-memory budget. Keep headroom, bound workloads/cgroups and watch `free`; a torch allocator cap doesn't bound all host/native memory.

**7. What did zero gradient difference prove in the L40S test?** Those 56 fp32 gradient tensors and tested loss matched for a controlled one-step/effective-batch comparison. It doesn't prove arbitrary precision, data order or long-training equivalence.

**8. Is a create timeout or controller COMPLETE enough to close a cloud run?** No. Check inventory after create timeout; validate copied scientific results, explicitly delete within the approved budget, and verify billing endpoints/charges. The historical logs cannot establish exact remaining credit.

## Sources

Manual pages are the ones installed on the laptop (Debian 13) and were read on 2026-12-08 with `man`. Web pages were opened the same day.

**Primary sources**

1. OpenSSH, `ssh(1)` and `ssh_config(5)` manual pages. `-T` "Disable pseudo-terminal allocation"; `-t` "Force pseudo-terminal allocation"; `-n` "Redirects stdin from /dev/null"; `BatchMode` disables "password prompts and host key confirmation requests"; `ConnectTimeout` covers connecting and the initial handshake. Used in §28c.14.1.
2. GNU Bash, `bash(1)`, "Here Documents": "If any part of word is quoted ... the lines in the here-document are not expanded." Used in §28c.14.2.
3. GNU coreutils, `nohup(1)` and `timeout(1)`: nohup redirects only streams that are terminals; `timeout` exits 124 when the command times out. util-linux, `setsid(1)`: "runs a program in a new session". Used in §28c.14.3–5.
4. util-linux, `flock(1)`: `-n` "Fail rather than wait"; `-w` "Fail if the lock cannot be acquired within seconds"; conflict exit status 1 by default. Used in §28c.14.4.
5. procps-ng, `pgrep(1)`: the pattern is an Extended Regular Expression; `-f` matches the full command line; `-x` requires an exact match. GNU `grep(1)`, "Basic vs Extended Regular Expressions". Used in §28c.14.5–6.
6. rsync, `rsync(1)`: `-a` "archive mode is -rlptgoD", `-z`, `--delete`, `--partial`, `--dry-run`, `--itemize-changes`, the trailing-slash rule. Used in §28c.14.7.
7. Nmap project, `ncat(1)`: `-z` "Zero-I/O mode, report connection status only"; `-w` connect timeout. Used in §28c.14.10.
8. NVIDIA, *Brev documentation*: [overview](https://docs.nvidia.com/brev/), [GPU instances](https://docs.nvidia.com/brev/latest/concepts/gpu-instances), [CLI reference](https://docs.nvidia.com/brev/cli/cli-overview), [instance creation](https://docs.nvidia.com/brev/cli/instance-creation), [search](https://docs.nvidia.com/brev/cli/search-discovery) (accessed 2026-12-08). `brev create --type` and `--timeout`, `brev search --gpu-name --wide`, `brev ls`, `brev refresh`, `brev delete`; billing by state. Used in §28c.14.8, §28c.14.b.
9. NVIDIA, *DGX Spark User Guide: Known Issues*. <https://docs.nvidia.com/dgx/dgx-spark/known-issues.html> (accessed 2026-12-08). Used in §28c.15.
10. NVIDIA, *CUDA GPU Compute Capability*. <https://developer.nvidia.com/cuda/gpus> (accessed 2026-12-08). H100 9.0, L40S 8.9. Used in §28c.14.b.
11. This repository's own receipts: `runs/28b_session_commands.md`, `runs/h100/session.log`, `runs/multigpu/`, `runs/multigpu2/`. Every historical number in §28c.14.b was compared with them on 2026-12-08.

**Secondary sources to expand with**

- Kerrisk, *The Linux Programming Interface*: processes, sessions, signals, file locks, pipes.
- Stevens and Rago, *Advanced Programming in the UNIX Environment*: process groups, controlling terminals, daemons.
- Barrett and Silverman, *SSH, The Secure Shell: The Definitive Guide*.
- Tridgell and Mackerras, "The rsync algorithm" (technical report, 1996): the delta transfer.
- PyTorch, *Distributed communication* and `torchrun` documentation: rendezvous, `--standalone`, DDP and FSDP.
- Pro Git (Chacon and Straub): working tree, index and commits.

**Unverified claims**

- `brev login --skip-browser`: not listed on the CLI reference page; taken from the installed `brev login --help`.
- The `torch.distributed.run` flags in the run 3 repair (`--rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:0`) and the NCCL messages were not checked against PyTorch or NCCL documentation in this pass.
- The Codex CLI flags in §28c.14.12, the [DVC](https://dvc.org/doc/start) and [Git](https://git-scm.com/docs) links (not reopened), and the systemd rows of the launcher table.
- The 300 ms versus 3 ms SSH control-master figures (§28c.14.1) and the cloud prices and paid lifetimes, which the text already labels.

Previous: [Chapter 28b: The working development environment: configuring the DGX Spark from first boot ←](28b_spark_workstation_setup.md)

Next: [Chapter 29: The NVIDIA development environment on the DGX Spark →](29_nvidia_dev_environment.md)
