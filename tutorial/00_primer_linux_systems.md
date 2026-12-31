# Day 0 primer: Linux systems programming

> **Time:** ~90 min · **You need:** laptop SSH access to `learner@192.0.2.11`, the Spark repo at `~/file.transformer`, its `.venv`, Bash, `ps`, `strace`, and `lsof` · **Deep dive:** Chapter 27 §§27.3–27.4, Chapter 28b §§28b.4 and 28b.12, Chapter 30 §30.6, Chapter 31 §§31.2 and 31.6, Chapter 36 §36.7.

**Systems programming** means working with OS interfaces and resources. Today you will inspect what Linux does beneath Python and PyTorch, stop your own processes, and explain memory and files. No training or system-setting changes are needed.

Read for 40 minutes, follow the guided lab for 30, then finish the experiment and questions. Demos use CPU. **[run on the Spark]** marks real `example-gpu-host`, aarch64 output on 2026-10-06 from a restricted terminal with its own process view. PIDs and `?` terminal fields will differ in SSH. Laptop **[run here] [expected] (unverified)** steps were not executed here.

Helpers live in `code/day0/`; evidence lives in `work/day0/p0h/`. Create that folder once with `mkdir -p work/day0/p0h`; entries 4 and 10 redirect into it, and a redirection into a missing folder fails with `No such file or directory`. A **process identifier**, PID, is temporary. Never copy a printed PID into `kill`. Our helpers create and collect only their own children.

## 1. Mental model

> ```text
> user space: Bash → Python/PyTorch → shared libraries
>                           │ system calls
>                           ▼
> kernel: processes / virtual memory / files / sockets / scheduling
>                           │
> hardware: CPU / RAM / storage / network / GPU driver interfaces
> ```
>
> **One-sentence model:** your program runs in user space and requests protected services from the kernel through system calls.
>
> **Misconception:** “Python owns RAM and disk directly.” It requests memory mappings and file operations; Linux manages the underlying resources and access rules.
>
> **One-command proof [run on the Spark]:**
>
> `OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' strace -f -e trace=openat,execve,mmap,read,write -c .venv/bin/python -c 'import torch'`

An **operating system**, OS, manages hardware. Its protected **kernel** serves ordinary programs in **user space**. A **system call**, **syscall**, enters a kernel service. A **library** supplies reusable code and can make several syscalls or none; arithmetic need not call the kernel.

“Everything is a process or a file” is shorthand: processes execute, and many resources use file-like handles. Threads, mappings, signals, and namespaces need additional distinctions.

`strace` records syscall activity for a program it launches. `-f` follows its children and threads; `-e trace=...` selects calls; `-c` summarizes rather than printing every call. We traced only our own fresh interpreter. **[run on the Spark] measured count table, after attachment notices:**

```text
% time     seconds  usecs/call     calls    errors syscall
------ ----------- ----------- --------- --------- ----------------
 39.71    0.005573           2      2610           read
 37.55    0.005270           2      2118       622 openat
 18.67    0.002620           2      1025           mmap
  3.58    0.000502         167         3           execve
  0.49    0.000069           2        30           write
------ ----------- ----------- --------- --------- ----------------
100.00    0.014034           2      5786       622 total
```

The 2,118 `openat` attempts include module searches, metadata reads, and compiled-library loading. The 622 errors include failed probes; the import succeeded. Remove `-c` to inspect specific error codes before diagnosing them. Go deeper: Chapter 27 §27.4 and the descriptor lab.

## 2. The 20 things you will use every day

A command's **standard output** carries normal results; **standard error** carries diagnostics. Both can be redirected. A **descriptor** is a small integer in one process's table referring to an open resource. Descriptor values are local to the process; another process's descriptor with the same number need not refer to the same object.

### 1. Follow a process family

`ps` lists process state. **PPID** is parent PID; **PGID** is process-group ID; **SID** is session ID. A process group supports job control, and a session groups related jobs. **TTY** identifies an associated terminal. The trailing `; :` (`:` is Bash's do-nothing command) only stops this one-command shell from replacing its shell with `ps`, which would make `$$` name `ps` itself; in an interactive shell it changes nothing.

```bash
ps -o pid,ppid,pgid,sid,tty,comm -p $$; :
```

**[run on the Spark] output; exit status 0**

```text
    PID    PPID    PGID     SID TT       COMMAND
      8       4       1       1 ?        bash
```

**Gotcha:** A process tree, process group, session, and terminal are different relationships.

### 2. Create, replace, and collect a child

**fork** creates a child; **exec** replaces that child's program image; **wait** collects its termination status. The demo prints identity before and after exec, then the parent reports completion.

```bash
.venv/bin/python code/day0/fork_exec.py
```

**[run on the Spark] output; exit status 0**

```text
parent: 50
child before exec: 51 ppid: 50
child after exec: 51
wait collected: 51
exit code: 0
parent still: 50
```

**Gotcha:** Do this before importing threaded numerical libraries. Forking a multithreaded process has additional restrictions: until it calls exec, the child may safely call only async-signal-safe functions ([fork(2)](https://man7.org/linux/man-pages/man2/fork.2.html) [from docs]).

### 3. Inspect descriptors under `/proc`

`/proc` is a virtual filesystem exposing kernel information. `$$` expands to the current Bash PID; `fd` lists its open descriptors. `0`, `1`, and `2` conventionally represent standard input, output, and error.

```bash
ls -l /proc/$$/fd; :
```

**[run on the Spark] output; exit status 0**

```text
total 0
lr-x------ 1 learner learner 64 Oct  6 14:06 0 -> /dev/null
l-wx------ 1 learner learner 64 Oct  6 14:06 1 -> pipe:[1202733]
l-wx------ 1 learner learner 64 Oct  6 14:06 2 -> pipe:[1202734]
```

**Gotcha:** In this shell stdin is `/dev/null` and output uses pipes. An interactive terminal usually shows terminal-device paths.

### 4. Redirect deliberately

`>` makes standard output refer to an opened file; `2>&1` makes standard error refer to standard output's current destination. The shell prepares descriptors before starting the command. Our file therefore contains both lines.

```bash
bash -c 'printf "out\n"; printf "err\n" >&2' > work/day0/p0h/both.txt 2>&1; cat work/day0/p0h/both.txt
```

**[run on the Spark] output; exit status 0**

```text
out
err
```

**Gotcha:** Order matters: `2>&1 >file` leaves error at the old output destination.

### 5. Ask `lsof` which resource is open

`lsof` lists open files and file-like resources. `-p` selects a PID; `-d` selects descriptor numbers; `-a` combines filters. `r` and `w` after a descriptor indicate its read or write access.

```bash
lsof -a -p $$ -d 0,1,2; :
```

**[run on the Spark] excerpt; exit status 0**

```text
COMMAND PID     USER   FD   TYPE DEVICE SIZE/OFF    NODE NAME
bash     12 learner    0r   CHR    1,3      0t0       6 /dev/null
bash     12 learner    1w  FIFO   0,16      0t0 1197920 pipe
bash     12 learner    2w  FIFO   0,16      0t0 1197921 pipe
```

**Gotcha:** Warnings about inaccessible mounts limit visibility; they are not proof that your file is missing.

### 6. Observe virtual and resident memory

**Virtual memory** is the address space visible to a process. **Resident memory** currently occupies physical RAM. `VmSize` and `VmRSS` expose approximate totals. Mapping space does not imply filling that space with RAM immediately.

```bash
.venv/bin/python -c 'from pathlib import Path; print("\n".join(x for x in Path("/proc/self/status").read_text().splitlines() if x.startswith(("VmSize:","VmRSS:"))))'
```

**[run on the Spark] output; exit status 0**

```text
VmSize:	   32664 kB
VmRSS:	   10660 kB
```

**Gotcha:** Resident figures can include shared pages; summing process RSS can double-count memory.

### 7. Read system memory without panic

`free -g` reports memory totals in GiB, binary-sized gigabytes, rounded down to whole numbers (the Spark's 121.7 GiB prints as 121, and its just-under-16-GiB swap as 15). **Page cache** holds file contents in RAM for reuse. `buff/cache` includes caches; `available` estimates memory usable without swapping under current conditions.

```bash
free -g
```

**[run on the Spark] output; exit status 0**

```text
               total        used        free      shared  buff/cache   available
Mem:             121           8          97           0          16         113
Swap:             15           0          15
```

**Gotcha:** Small “free” alone does not imply exhaustion. Inspect available memory and your actual workload.

### 8. Map a file as an array

**mmap**, memory mapping, associates a virtual address range with file or anonymous storage. `np.memmap` presents a file as a NumPy array without an explicit whole-file read into another array. This demo creates and reopens its own file.

```bash
.venv/bin/python code/day0/systems.py mmap
```

**[run on the Spark] output; exit status 0**

```text
file bytes: 4096
slice: [10, 11, 12, 13, 14]
sum: 523776
VmSize:	  233956 kB
VmRSS:	   28064 kB
reopened last: 1023
```

**Gotcha:** Mapping is not loading every page, and flushing is not a complete power-loss durability protocol.

### 9. Limit numerical-library threads

A **thread** is an execution path sharing a process's address space. `OMP_NUM_THREADS` controls participating OpenMP libraries' thread settings; OpenMP is a framework for native parallel computation. Here PyTorch reports its CPU thread setting.

```bash
OMP_NUM_THREADS=2 .venv/bin/python -c 'import torch; print("torch CPU threads:", torch.get_num_threads())'
```

**[run on the Spark] output; exit status 0**

```text
torch CPU threads: 2
```

**Gotcha:** Each worker may start threads. More workers times more threads can oversubscribe the CPU.

### 10. See individual threads

`top -H` shows threads rather than only processes. `-b -n 1` produces one noninteractive snapshot; `-p` selects the owned Python child. We initialize CPU PyTorch and leave it briefly idle to inspect its thread view.

```bash
OMP_NUM_THREADS=2 .venv/bin/python -c 'import torch,time; x=torch.ones(8); time.sleep(3)' > work/day0/p0h/thread-worker.txt 2>&1 & child=$!; sleep 2; top -H -b -n 1 -p "$child" | head -12; wait "$child"
```

**[run on the Spark] excerpt; exit status 0**

```text
top - 14:06:40 up  5:50,  3 users,  load average: 0.85, 0.68, 0.52
Threads:   2 total,   0 running,   2 sleeping,   0 stopped,   0 zombie
```

**Gotcha:** Multiple visible threads do not prove Python bytecode is executing in parallel.

### 11. Request termination and wait

A **signal** is a notification delivered to a process. **SIGTERM** requests termination and can be handled. This shell records the PID of its own background `sleep`, sends TERM to that child, and waits for it.

```bash
bash -c 'sleep 30 & child=$!; kill -TERM "$child"; wait "$child"; printf "wait status=%s\n" "$?"'
```

**[run on the Spark] output; exit status 0**

```text
wait status=143
```

143 is 128 + 15: Bash reports a child ended by signal number 15, SIGTERM, as 128 plus the signal number.

**Gotcha:** A successful signal send is not proof of completion. The wait result establishes collection.

### 12. Run a signal handler with `trap`

`trap` sets a Bash action for a signal or shell event. This disposable shell handles its own TERM and exits normally. An interactive Python **KeyboardInterrupt** commonly follows SIGINT, the interrupt signal from Ctrl-C.

```bash
bash -c 'trap '"'"'printf "owned shell received TERM\n"; exit 0'"'"' TERM; kill -TERM $$'
```

**[run on the Spark] output; exit status 0**

```text
owned shell received TERM
```

**Gotcha:** A trap cannot catch SIGKILL ([signal(7)](https://man7.org/linux/man-pages/man7/signal.7.html) [from docs]: SIGKILL and SIGSTOP cannot be caught, blocked or ignored) or guarantee recovery after power loss or every repeated interruption.

### 13. Pass bytes through a pipe

A **pipe** joins one process's output to another's input. The `|` operator arranges that connection. `wc -l` counts newline characters; it does not understand what those lines mean.

```bash
printf 'alpha\nbeta\n' | wc -l
```

**[run on the Spark] output; exit status 0**

```text
2
```

**Gotcha:** End of file arrives after buffered bytes drain and every writer reference closes ([pipe(7)](https://man7.org/linux/man-pages/man7/pipe.7.html) [from docs]).

### 14. Exchange bytes through a socket

A **socket** is a communication endpoint. This TCP demo opens a new loopback listener with a kernel-selected port, sends one newline-terminated message from a client thread, reads a complete line, and closes both sides.

```bash
.venv/bin/python code/day0/socket_pair.py
```

**[run on the Spark] output; exit status 0**

```text
hello
```

**Gotcha:** TCP does not preserve send boundaries; use a delimiter or explicit length to reconstruct messages.

### 15. Inspect a listening socket

`ss -tnp` selects TCP sockets, numeric endpoints, and available process metadata; adding `-l` selects listeners. This measured listener belonged to our CPU chat server while its driver was active.

```bash
ss -ltnp '( sport = :8033 )'
```

**[run on the Spark] output; exit status 0**

```text
State  Recv-Q Send-Q Local Address:Port Peer Address:PortProcess
LISTEN 0      5          127.0.0.1:8033      0.0.0.0:*    users:(("python",pid=5,fd=26))
```

**Gotcha:** An empty established-socket list after a short request is normal; inspect while the connection exists.

### 16. Start a low-priority CPU task

`nice` changes the scheduling niceness of a new task. **Scheduling** chooses runnable work for CPU time. A larger niceness value ordinarily lowers preference within the applicable scheduler; it does not set a precise speed.

```bash
nice -n 5 .venv/bin/python -c 'import os; print("nice:", os.getpriority(os.PRIO_PROCESS,0))'
```

**[run on the Spark] output; exit status 0**

```text
nice: 5
```

**Gotcha:** Niceness does not limit memory, control GPU scheduling, or override cgroup CPU quotas.

### 17. Read load average in context

**Load average** summarizes runnable and uninterruptible tasks over recent intervals. **Uninterruptible** often means a task is waiting inside the kernel for an operation such as storage I/O. `uptime` displays these averages for the past 1, 5 and 15 minutes ([proc_loadavg(5)](https://man7.org/linux/man-pages/man5/proc_loadavg.5.html) [from docs]).

```bash
uptime
```

**[run on the Spark] output; exit status 0**

```text
 14:05:14 up  5:48,  3 users,  load average: 0.90, 0.57, 0.46
```

**Gotcha:** Load is not CPU utilization percentage. Check CPU count, I/O waits, and actual program progress.

### 18. Give a disposable child a memory ceiling

A **cgroup**, control group, accounts for and limits a group of processes. `systemd-run --user` asks your user service manager to create a transient unit. `MemoryMax` sets its memory ceiling; `--wait --pipe --collect` returns output and collects the finished unit ([systemd-run(1)](https://www.freedesktop.org/software/systemd/man/latest/systemd-run.html) [from docs]).

```bash
XDG_RUNTIME_DIR=/run/user/1000 systemd-run --user --wait --pipe --collect --unit=day0-p0h-memory -p MemoryMax=64M /usr/bin/python3 -c 'print("bounded CPU child")'
```

**[run on the Spark] standard output; exit status 0** (`systemd-run` also printed its unit name and resource summary on standard error)

```text
bounded CPU child
```

**Gotcha:** This requires a reachable user manager. Our first attempt lacked its runtime-directory environment.

### 19. Read the kernel's live views

`/proc/cpuinfo` describes CPUs; `/proc/meminfo` describes system memory. `/sys` is another virtual filesystem showing devices and kernel objects. `/sys/class/net` lists network interfaces, including software interfaces.

```bash
head -5 /proc/cpuinfo; head -3 /proc/meminfo; ls /sys/class/net
```

**[run on the Spark] excerpt; exit status 0**

```text
processor	: 0
BogoMIPS	: 2000.00
```

**Gotcha:** These are observations, not ordinary editable settings files. Do not write to them in this primer.

### 20. Inspect dynamic library dependencies

**Dynamic linking** loads compiled shared libraries at execution or import time. `ldd` lists dependencies for this trusted installed PyTorch library. `libtorch_cuda.so` is the CUDA part; examining its dependencies does not run a GPU computation.

```bash
ldd .venv/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so | head -12
```

**[run on the Spark] excerpt; exit status 0**

```text
	linux-vdso.so.1 (0x0000ffcd138ae000)
	libtorch_nvshmem.so => /home/learner/file.transformer/.venv/lib/python3.12/site-packages/torch/lib/libtorch_nvshmem.so (0x0000ffcd13490000)
	libc10_cuda.so => /home/learner/file.transformer/.venv/lib/python3.12/site-packages/torch/lib/libc10_cuda.so (0x0000ffcd133c0000)
	libcudart.so.13 => /home/learner/file.transformer/.venv/lib/python3.12/site-packages/torch/lib/../../nvidia/cu13/lib/libcudart.so.13 (0x0000ffcd13300000)
	libcusparse.so.12 => /home/learner/file.transformer/.venv/lib/python3.12/site-packages/torch/lib/../../nvidia/cu13/lib/libcusparse.so.12 (0x0000ffcd08c00000)
```

**Gotcha:** Do not “fix” dependency issues by blindly exporting `LD_LIBRARY_PATH`; it can override intended libraries.

### Read the mechanics behind the observations

The fifteen-line [demo](../code/day0/fork_exec.py) uses Python's `os` interfaces. Fork separates branches; exec replaces the program without changing PID. `waitpid` collects status, converted to an **exit code**, conventionally zero for success. A **zombie** is an exited, uncollected child.

```python
import os
import sys
print("parent:", os.getpid(), flush=True)
child = os.fork()
if child == 0:
    print("child before exec:", os.getpid(), "ppid:", os.getppid(), flush=True)
    os.execv(sys.executable, [sys.executable, "-c",
             "import os; print('child after exec:', os.getpid(), flush=True)"])
else:
    pid, status = os.waitpid(child, 0)
    print("wait collected:", pid)
    print("exit code:", os.waitstatus_to_exitcode(status))
    print("parent still:", os.getpid())
# exec replaces the child; wait collects its termination status.
# Run before importing threaded numerical libraries.
```

Fork creates a logically separate address space with **copy on write**, deferring page copies until modifications require them. Inherited descriptors can refer to the same open description and **file offset**, the current byte position. Closing one reference does not close every inherited reference. See [Python OS interfaces](https://docs.python.org/3.12/library/os.html).

Adapted from `prereq/linux/labs/03_descriptors/PROTOCOL.md`, item 1: duplicates share offsets; separate opens do not. Its fixed-byte lab also distinguishes waiting from **EOF**, end of file after all writers close. Our pipe shows normal completion only.

A **page** is a virtual-memory block. A **page fault** asks the kernel to establish a translation or load bytes, not necessarily reporting a crash. Mappings reuse cache and defer copies; I/O remains. **safetensors**, a tensor-storage format, supports compatible mapped loading. CPU mappings do not prepare GPU tensors. See [mmap](https://man7.org/linux/man-pages/man2/mmap.2.html).

Our mmap array uses `int32`, a fixed-size integer type. Writing, flushing, and reopening show persistent indexed bytes, not a speed result. The same process reports its virtual and resident counters; both are approximate according to [proc_pid_status](https://man7.org/linux/man-pages/man5/proc_pid_status.5.html).

On the Spark, CPU and GPU share a unified physical-memory pool. This does not make pointers, allocation APIs, or synchronization interchangeable. CPU arrays and CUDA tensors still have distinct semantics. Today's CPU demo establishes neither a GPU allocation limit nor transfer speed. Go deeper: Chapter 31 §§31.2 and 31.6 for measured GPU memory behavior.

Processes ordinarily have separate address spaces; threads share data and descriptors. Standard CPython 3.12's **GIL**, global interpreter lock, normally permits one bytecode-executing thread per process ([Python glossary](https://docs.python.org/3.12/glossary.html#term-global-interpreter-lock) [from docs]). Native code can release it for parallel computation. Processes cooperate through communication. See [Python threading](https://docs.python.org/3.12/library/threading.html).

Ctrl-C normally sends **SIGINT** to the foreground group; Python usually raises `KeyboardInterrupt`. SIGTERM defaults to termination; cleanup needs suitable handling. SIGKILL cannot be caught. Adapted from `prereq/linux/labs/04_job_control/PROTOCOL.md`: parentage and foreground membership differ; establish ownership before signaling. We never alter terminal modes.

The socket helper is exactly ten lines:

```python
import socket, threading
with socket.socket() as server:
    server.bind(("127.0.0.1", 0)); server.listen(1); server.settimeout(5)
    def send():
        with socket.create_connection(server.getsockname(), timeout=5) as client:
            client.sendall(b"hello\n")
    thread = threading.Thread(target=send); thread.start()
    connection, _ = server.accept()
    with connection, connection.makefile("rb") as stream: connection.settimeout(5); print(stream.readline().decode().strip())
    thread.join(timeout=5)
```

`bind` selects an endpoint; `listen` admits connections; `connect` starts one; `accept` obtains a separate socket. `sendall` handles short writes; `readline` assembles a newline-terminated message. General protocols need byte limits and truncation checks. Go deeper: imported unit 03 and Chapter 27b §27b.3.

A container consists of ordinary processes calling the host kernel under selected **namespaces**, which scope resource views, and cgroups, which govern resource usage, plus runtime-selected filesystems and permissions. It does not gain a separate kernel. Syscalls remain recognizable, while paths, PIDs, and authority can differ. Go deeper: Chapter 30 §30.6. No container is started here.

### The ten syscall families to recognize

Names vary by architecture and wrapper; on aarch64 you often see `openat`, `clone`, and `wait4` instead of the simplest teaching names. Learn the purpose before treating a spelling difference as a missing feature.

| Family | What to recognize in a trace |
| --- | --- |
| `openat` | Obtain a file descriptor using a pathname and directory context. |
| `read` | Receive bytes; a short positive read is not an entire application message. |
| `write` | Send bytes; a short write requires continuing from the accepted offset. |
| `close` | Release one descriptor reference; another reference may retain the object. |
| `mmap` / `munmap` | Add or remove an address-space mapping. |
| `clone` / `clone3` / fork wrapper | Create a task with selected resource-sharing relationships. |
| `execve` | Replace the calling task's executable program image. |
| `wait4` / `waitid` / wait wrapper | Observe or collect child state according to the chosen interface. |
| `socket` / `connect` / `accept` | Create and establish communication endpoints. |
| `futex` | Coordinate waiting/waking around shared-memory synchronization. |

The cgroup entry succeeded after supplying its runtime directory. The first `Failed to connect to bus: No medium found` reflected client environment. `MemoryMax=64M` is a ceiling, not a reservation ([cgroup v2 `memory.max`](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html) [from docs]: the usage hard limit); out-of-memory enforcement in this primer's run remains **(unverified)**. See [cgroups](https://man7.org/linux/man-pages/man7/cgroups.7.html).

`LD_LIBRARY_PATH` adds loader search locations and can select incompatible libraries. Inspect trusted dependencies and package provenance before editing it. A listed CUDA dependency does not establish GPU execution. Go deeper: Chapter 28b §28b.4 and Chapter 31 §31.14.

## 3. Do it now — inspect a real CPU process family

**Minutes 0–5: connect and identify the workspace.** From the laptop:

```bash
# [run here] [expected] (unverified)
ssh -o BatchMode=yes learner@192.0.2.11
```

On the Spark, run `hostname`, `cd ~/file.transformer`, and `mkdir -p work/day0/p0h`. Select the shared interpreter. `OMP_NUM_THREADS=4` caps participating threads; `CUDA_VISIBLE_DEVICES=''` prevents GPU selection. Preserve missing-tool diagnostics and revisit the setup chapter rather than replacing the venv.

**Minutes 5–10: count syscall activity.** Run the mental-model proof, saving standard error where strace writes its summary:

```bash
# [run on the Spark]
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' strace -f -e trace=openat,execve,mmap,read,write -c .venv/bin/python -c 'import torch' > work/day0/p0h/strace-torch-stdout.txt 2> work/day0/p0h/strace-torch.txt
```

Read the saved table. Find `openat`, `mmap`, and `read`; explain each in a sentence. The selected-call total is not the total of every syscall made. Read the table as the answer to a research question: what does Python ask the kernel to do when it imports a large library? The evidence is the per-call counts. It rules out the picture of an import as pure work inside the interpreter (2,118 file-open attempts and 1,025 memory maps in the table at the top say otherwise) and leaves open how stable those counts are from run to run, which section 4 measures. The measured table near the beginning is the real output of this exact command. The absence of Python standard output is normal: importing a library need not print anything.

**Minutes 10–20: inspect two workers while they exist.** Run:

```bash
# [run on the Spark]
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 .venv/bin/python code/day0/systems.py tree
```

The helper invokes `.venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 code/day0/systems.py worker --device cpu --seconds 20`. **torchrun** launches processes; **rank** identifies a worker. `--device cpu` belongs to our script. Both workers import PyTorch, announce readiness, and sleep for 20 seconds without training.

The helper waits for both readiness messages, inspects only its launcher and direct children with `ps --forest`, then collects completion. Indentation shows the **process tree**, parent-child relationships. **[run on the Spark] output:**

```text
    PID    PPID    PGID     SID TT       COMMAND         COMMAND
      4       3       1       1 ?        pt_elastic      /home/learner/file.transformer/.venv/bin/python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 /home/learner/file.transformer/code/day0/systems.py worker --device cpu --seconds 20
     20       4      20      20 ?         \_ python       \_ /home/learner/file.transformer/.venv/bin/python -u /home/learner/file.transformer/code/day0/systems.py worker --device cpu --seconds 20
     21       4      21      21 ?         \_ python       \_ /home/learner/file.transformer/.venv/bin/python -u /home/learner/file.transformer/code/day0/systems.py worker --device cpu --seconds 20
rank=0 pid=20 ppid=4 device=cpu
rank=1 pid=21 ppid=4 device=cpu
```

Find the common parent and separate workers. Their groups and sessions differ from the launcher's here. Save fresh output as `work/day0/p0h/tree-reader.txt`. Go deeper: Chapter 36 §36.7 for actual distributed training.

**Minutes 20–25: follow the descriptors.** Run `ls -l /proc/$$/fd` in your Spark shell, then `lsof -a -p $$ -d 0,1,2`. Read each destination: terminal, pipe, file, or `/dev/null`. Then run entry 4 and open `work/day0/p0h/both.txt`; both normal and diagnostic lines should be visible. Predict how reversing redirection order would change that file before trying it in an owned exercise file.

**Minutes 25–30: map bytes and keep the result.** Run:

```bash
# [run on the Spark]
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' .venv/bin/python code/day0/systems.py mmap
```

Entry 8 gives real output. `mapped.bin` is a **binary file**, encoded bytes rather than readable prose. The slice and reopened last element show retained bytes. **Done when:** explain your syscall table, worker tree, descriptors, and reopened array; none measures GPU speed.

## 4. Research practice

### 🔬 Do: compare interpreter startup with two imports

**Question.** How much kernel activity accompanies `import torch` and `import transformers`, and which of two measures of it is stable enough to compare: the number of system calls, or the elapsed time?

**Research move: test the measurement before trusting the comparison.** Before you compare conditions, repeat each one and check which metric holds still. A metric that moves 30% between identical runs cannot detect a 10% difference between conditions. Counts of system calls should be nearly deterministic for the same program; times should not.

**Hypothesis and prediction (write all three in your log before running).** Predict the direction of change from `pass` to each import for syscall count and elapsed time; predict which import makes more calls; and predict yes/no: "across three repeats, each condition's syscall count varies by less than 5%, while its wall time varies by more than its syscall count does."

**Design.** A fresh process for each condition: `pass`, `import torch`, `import transformers`. **pass** is Python's do-nothing statement; it leaves interpreter startup as a **baseline**, the condition used for comparison, not a zero-cost program. Held fixed: interpreter, host, CPU-only environment (`CUDA_VISIBLE_DEVICES=''`), thread cap, tracer. The statement varies. Three repeats per condition, run in rotation (pass, torch, transformers, then again) so that no condition always runs first. Runs are sequential after earlier imports warmed the page cache; a fresh interpreter is not a cold cache. Do not flush host caches.

**Metric.** Total syscall calls and errors from `strace -c`'s `total` row, and wall seconds from the shell's `time`.

**Variance source (the error bar).** The range of each metric over the three repeats, expressed as a percentage of its median.

**Commands [run on the Spark]** (about 15 seconds; `strace` slows the traced program):

```bash
mkdir -p work/day0/linux_systems
TIMEFORMAT='wall_s=%R'
for i in 1 2 3; do
  for stmt in 'pass' 'import torch' 'import transformers'; do
    tag=$(printf '%s' "$stmt" | tr -dc 'a-z')
    printf '%s run=%s ' "$tag" "$i"
    { time OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES='' timeout 120 strace -f -c \
        -o work/day0/linux_systems/$tag-$i.strace .venv/bin/python -c "$stmt" ; } 2>&1
  done
done | tee work/day0/linux_systems/wall.txt
awk '$NF=="total"{print FILENAME, "calls=" $4, "errors=" (NF==6 ? $5 : 0)}' work/day0/linux_systems/*.strace \
  | tee work/day0/linux_systems/calls.txt
```

| Condition | Calls (3 repeats) | Calls range % | Wall s (3 repeats) | Wall range % |
|---|---|---|---|---|
| `pass` | | | | |
| `import torch` | | | | |
| `import transformers` | | | | |

<details><summary>Author's reference (open after you have written your predictions and run yours)</summary>

The author ran each condition once, without the repeat loop, saving to `runs/day0/p0h/experiment-*.strace` **[run on the Spark]**, 2026-10-06. The table combines the real strace total rows with elapsed wall time measured by the author's driver around the launched command:

| Fresh process | Syscall calls | Errors | strace syscall seconds | Wall seconds |
| --- | ---: | ---: | ---: | ---: |
| `pass` | 523 | 69 | 0.001463 | 0.0292 |
| `import torch` | 32426 | 2451 | 0.422361 | 1.5462 |
| `import transformers` | 63202 | 3034 | 0.862731 | 1.6823 |

Wall time is time on a clock; strace's syscall seconds account for the traced calls, with tracer overhead. [strace(1)](https://man7.org/linux/man-pages/man1/strace.1.html) [from docs] says `-c` summarises system CPU time by default (`-w` switches to wall-clock), so whether the large `futex` rows include sleeping is **(unverified: they look like waits, which contradicts the documented default)**. They are different quantities. The new three-repeat stability measurement is pasted below.

</details>

**Analysis questions.** Which metric varied less across repeats, in percent? Does `transformers` make about twice the calls of `torch` but take only slightly longer, and what does that say about where the time goes? Compare `futex` waiting with file access (`openat`, `read`, `newfstatat`) in one `.strace` file.

**What would change your mind.** If syscall counts vary by 5% or more between identical runs, the count is not a stable fingerprint of an import, and differences smaller than that variation between conditions are not evidence. If wall time turns out as stable as the counts, the warmed page cache is doing more to make runs identical than you expected.

**What this does not show.** Cold-cache startup, which library inside `torch` causes the calls (that needs the per-syscall rows or a profiler, Chapter 32), or the cost of loading a model: Transformers can initialise lazily, so importing it does not load every model. Order, cache state and versions affect results. Go deeper: Chapter 36 §36.4.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.0000 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
day0-syscalls (exit 0):
pass run=1 wall_s=0.024
importtorch run=1 wall_s=2.151
importtransformers run=1 wall_s=1.890
pass run=2 wall_s=0.023
importtorch run=2 wall_s=1.641
importtransformers run=2 wall_s=2.026
pass run=3 wall_s=0.016
importtorch run=3 wall_s=1.452
importtransformers run=3 wall_s=2.073
runs/research/reference/ch00/primer_linux_systems/importtorch-1.strace calls=32476 errors=2456
runs/research/reference/ch00/primer_linux_systems/importtorch-2.strace calls=32474 errors=2456
runs/research/reference/ch00/primer_linux_systems/importtorch-3.strace calls=32481 errors=2456
runs/research/reference/ch00/primer_linux_systems/importtransformers-1.strace calls=63677 errors=3057
runs/research/reference/ch00/primer_linux_systems/importtransformers-2.strace calls=63677 errors=3058
runs/research/reference/ch00/primer_linux_systems/importtransformers-3.strace calls=63676 errors=3057
runs/research/reference/ch00/primer_linux_systems/pass-1.strace calls=541 errors=69
runs/research/reference/ch00/primer_linux_systems/pass-2.strace calls=541 errors=69
runs/research/reference/ch00/primer_linux_systems/pass-3.strace calls=541 errors=69
```

### 📓 Act: the researcher's log

Append an entry to your one Day 0 log, `work/day0/log.md` on the laptop, in the [research log format](../code/research/research_log_template.md). Bring the Spark files home first: `rsync -ai learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/from-spark/`.

```text
### Day 0: Linux systems, syscalls of an import
Date (with timezone), host:
Question: which import adds more syscall work, and is the syscall count more stable across repeats than wall time?
Prediction (written before running): more calls ____ ; counts vary < 5%: yes / no ; wall varies more than counts: yes / no
Result: calls pass ____ / torch ____ / transformers ____ (ranges ____%); wall ____ s (ranges ____%); raw: work/day0/from-spark/linux_systems/
Surprise:
Prediction score (hit = all three parts right; near = two right; miss = one or none): ____
Next (one observation that separates loading from synchronization, e.g. strace -e trace=openat on one import):
Critique and my response:
```

**Score the prediction** against what you wrote before running.

**Open questions** (one line each):

1. What are the `futex` calls waiting for during an import? [Chapter 32](32_profiling_and_optimization.md)'s profilers attribute time to threads.
2. How many files does `import torch` open, and from which directories? [Chapter 27 §27.4](27_linux_and_ssh.md) (portable overview) and Chapter 36 §36.4 show how to record an environment so this is reproducible.
3. Would a cold page cache change the counts, the times, or both? Answer before measuring; the [Linux mastery course](00_linux_mastery.md) section L.11 covers storage and caching.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5; ask the mentor to identify one overclaim about timing:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: Linux systems/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW="$(cat work/day0/from-spark/linux_systems/calls.txt work/day0/from-spark/linux_systems/wall.txt)" \
  > work/day0/linux_systems_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry. Following [MENTOR.md](../MENTOR.md), honest lines are enough for this Day 0 exercise.

**Done when** this prints `ok` on the laptop (it fails on a fresh clone):

```bash
test "$(grep -sc 'calls=' work/day0/from-spark/linux_systems/calls.txt)" -ge 9 2>/dev/null \
  && test -s work/day0/linux_systems_critique_prompt.txt \
  && sed -n '/^### Day 0: Linux systems/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | Meaning to investigate | Next scoped action |
| --- | --- | --- |
| `strace: command not found` | Tool absent in this shell | Record the failure; use `ps` and `/proc` now; revisit Chapter 28b §28b.9. |
| Trace says operation not permitted | Tracing boundary | Trace only your own new child; distinguish access denial from program failure. |
| `torchrun` not found | PATH selection | Use `.venv/bin/python -m torch.distributed.run`; keep `--device cpu` after the script. |
| FD path says no such file | Process exited or wrong view | Inspect a currently owned PID in the same process namespace. |
| Pipe reader waits forever | Writer reference or missing boundary | Identify every owned writer; close your copies and check framing. |
| User-service bus unavailable | Environment/session context | Check `/run/user/1000/bus`; the measured retry supplied `XDG_RUNTIME_DIR`. |
| Memory looks enormous | Virtual/resident confusion | Compare `VmSize`, `VmRSS`, and system `available`; inspect mappings before concluding exhaustion. |
| Shared library is missing | Loader/package mismatch | Read the exact `ldd`/import error; inspect intended venv and architecture before changing paths. |

The imported labs preserve the first failure and secondary cleanup failures. Apply that habit to your own runs: the later successful user-service command does not erase the earlier environment failure.

## 6. Go deeper

| Need | Next reading |
| --- | --- |
| Files, permissions, jobs, safe remote operation | [Chapter 27 §§27.3–27.6](27_linux_and_ssh.md) (portable overview) |
| Environment, tool setup, health and monitoring | [Chapter 28b §§28b.4, 28b.9, 28b.12](28b_spark_workstation_setup.md) |
| Container flags and isolation choices | [Chapter 30 §30.6](30_containers_and_ngc.md#306-the-complete-docker-run-for-this-tutorial) |
| GPU memory, synchronization, native libraries | [Chapter 31 §§31.2, 31.6, 31.14](31_cuda_for_pytorch_users.md) |
| Worker ranks and distributed training | [Chapter 36 §36.7](36_experiments_one_gpu_to_many.md#367-many-gpus-processes-data-and-synchronized-updates) |
| Offset sharing, descriptor inheritance, pipe EOF | [prereq/linux/labs/03_descriptors/README.md](../prereq/linux/labs/03_descriptors/README.md), its [PROTOCOL](../prereq/linux/labs/03_descriptors/PROTOCOL.md) and [PRIMARY_SOURCES](../prereq/linux/labs/03_descriptors/PRIMARY_SOURCES.md) |
| Terminal groups, sessions, signal ownership | [prereq/linux/labs/04_job_control/README.md](../prereq/linux/labs/04_job_control/README.md), its [PROTOCOL](../prereq/linux/labs/04_job_control/PROTOCOL.md) and [PRIMARY_SOURCES](../prereq/linux/labs/04_job_control/PRIMARY_SOURCES.md) |

Those imported labs are deeper than this primer about duplicated versus reopened descriptions, fork/exec inheritance policy, retained-writer EOF, terminal foreground handoffs, stopped children, and cleanup evidence. Their reports identify their own execution scope. Our small demos do not inherit their acceptance evidence simply by linking to them.

### Sources

Accessed 2026-12-08. Local `man` pages on the laptop (procps-ng `free`, `top`, `uptime`; iproute2 `ss`; `lsof`; GNU coreutils `nice`, `timeout`; systemd `systemd-run`, `systemd.resource-control`) were read for every option this primer uses.

**Primary sources**

1. strace(1), Linux man-pages project, <https://man7.org/linux/man-pages/man1/strace.1.html>. `-f`, `-e trace=`, `-c` (system CPU time), `-w`. Sections 1, 3, 4.
2. fork(2), <https://man7.org/linux/man-pages/man2/fork.2.html>. Copy-on-write, inherited descriptors that share one open file description, the multithreaded restriction. Section 2 entry 2 and "Read the mechanics".
3. execve(2), <https://man7.org/linux/man-pages/man2/execve.2.html>. Exec replaces the program image and keeps the PID. Entry 2, check 1.
4. signal(7), <https://man7.org/linux/man-pages/man7/signal.7.html>. SIGTERM is 15 and terminates by default; SIGKILL and SIGSTOP cannot be caught. Entries 11 and 12.
5. pipe(7), <https://man7.org/linux/man-pages/man7/pipe.7.html>. End of file after every write-end descriptor closes. Entry 13, check 3.
6. mmap(2), <https://man7.org/linux/man-pages/man2/mmap.2.html>. Mappings in the virtual address space. Entry 8.
7. proc_pid_status(5), <https://man7.org/linux/man-pages/man5/proc_pid_status.5.html>. `VmSize`, `VmRSS` ("This value is inaccurate"). Entries 6 and 8.
8. proc_loadavg(5), <https://man7.org/linux/man-pages/man5/proc_loadavg.5.html>. Load average counts runnable (R) and disk-wait (D) jobs. Entry 17.
9. cgroups(7), <https://man7.org/linux/man-pages/man7/cgroups.7.html>, and Control Group v2, Linux kernel documentation, <https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html>. `memory.max` is the hard limit; the OOM killer runs in the cgroup when usage cannot be reduced. Entry 18.
10. systemd-run(1), systemd project, <https://www.freedesktop.org/software/systemd/man/latest/systemd-run.html>. `--user`, `--wait`, `--pipe`, `--collect`, `-p`. Entry 18.
11. bash(1), GNU Bash 5.2 manual page (local `man bash`, "Simple Commands"): the return value is the exit status, "or 128+n if the command is terminated by signal n". Entry 11.
12. Python 3.12 documentation, glossary entry "global interpreter lock", <https://docs.python.org/3.12/glossary.html#term-global-interpreter-lock>: one thread executes bytecode at a time; extension modules can release the lock. "Read the mechanics". The lesson's existing links to the `os` and `threading` pages were not re-read in full in this check.

**Secondary sources to expand with**

- Michael Kerrisk, *The Linux Programming Interface* (No Starch Press, 2010): processes, signals, file I/O, memory mappings, sockets.
- W. Richard Stevens and Stephen Rago, *Advanced Programming in the UNIX Environment*, 3rd edition.
- Remzi and Andrea Arpaci-Dusseau, *Operating Systems: Three Easy Pieces* (free online): virtual memory, concurrency, persistence.
- Brendan Gregg, *Systems Performance*, 2nd edition: load average, `strace` overhead, observability tools.
- MIT 6.1810 (xv6) and CS:APP (Bryant and O'Hallaron) chapters 8–10: exceptional control flow, virtual memory, system-level I/O.

**Unverified claims**

- Whether the large `futex` rows in the author's `strace -c` tables include sleeping time (section 4); the documented default is system CPU time.
- Out-of-memory enforcement for the 64 MiB `systemd-run` child (entry 18); the child never allocated enough to test it.
- The `os.fork` multi-thread `DeprecationWarning` wording in Python 3.12 was not read on the page (the page was too long for the fetch); the fork(2) restriction is the cited source.

## 7. ✅ Check yourself

1. Does exec create another child PID? **Answer:** no. In our output, the child's PID is unchanged across exec; its program image is replaced.
2. What does `2>&1` do after `>file`? **Answer:** it makes stderr refer to stdout's current file destination. Reversing the operations changes the result.
3. Why can a pipe remain open after one writer exits? **Answer:** another writer reference can retain it; buffered bytes must also drain before EOF. Adapted from imported descriptor protocol item 5.
4. Can a process tree tell you the terminal's foreground group? **Answer:** no. Parentage, group membership, session identity, and terminal foreground selection are separate. Adapted from the imported job-control identity/handoff assessment.
5. Did the startup experiment measure GPU speed or pure library computation time? **Answer:** neither. It measured traced startup/import activity and wall time under a stated CPU-only environment, cache history, and tracer overhead.
