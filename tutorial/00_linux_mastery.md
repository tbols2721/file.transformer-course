# Day 0 course: Linux mastery

> **Level:** 101 → 301. Assumes [the Linux/Bash primer](00_primer_linux_bash.md): commands, quoting, redirection and exit status.
> **Goal:** Operate, configure, diagnose, automate and explain the Linux system underneath your research. Predict what a command will do; collect evidence; repair only the faulty state; verify in the original context.
> **Code:** [Linux laboratory and report](../code/day0/linux/), [60 drills](../code/day0/linux/drills/), [tests](../code/day0/linux/test_linux_course.py), execution report (local/historical artifact omitted).
> **Time:** ~20 hours over four weeks, followed by spaced practice during real ML work.

Mastery means explaining failed ML launches through identities, names, references, processes and resource policies. Predict, measure, repair and retest. These twenty hours establish a practice; they do not finish systems engineering.

Measurements are dated **2026-10-06**, on **example-gpu-host**, through the Linux CLI. **[run on the Spark]** labels actual captured output; **[expected]** labels documented, unexecuted behaviour. Host probes use the host process view, with systemd as PID 1. The authoring sandbox instead sees `codex` as PID 1.

Commands run from `~/file.transformer`. Scripts create only owned fixtures under `work/day0/linux/`, then clean them up. No sudo, apt invocation, installation, `/etc` modification, reboot, container launch or real dotfile edit occurred. Transient user units are explicitly started, stopped and unloaded; systemd manages their runtime representation. GPU telemetry takes the repository lock and a timeout. Never substitute a real dataset, process or block device for an owned fixture while learning.

## L.1 What Linux is and how to master it

> **Mental model:** `application → library → syscall → kernel → hardware`.
> Linux is the kernel; the distribution supplies a coordinated userland around it.
> **Replace:** “Ubuntu, Bash and Linux are the same program.”
> **One-command proof:** run the identity probe below; the kernel release, distribution release and PID 1 are different observations.

The **kernel** schedules threads, manages memory and implements device/filesystem/network services. **Userland** includes shells, libraries, Python and utilities. A **distribution** integrates these with packages and policy. DGX OS combines Ubuntu with NVIDIA integration; its kernel version does not identify a particular program’s CUDA runtime.

**[run on the Spark]** Exact output: identity.json (local/historical artifact omitted).

```bash
hostname; uname -srm; cat /etc/os-release | head -6; ps -p 1 -o pid,ppid,comm; id
```

```output
example-gpu-host
Linux 7.0.0-1019-nvidia aarch64
PRETTY_NAME="Ubuntu 24.04.5 LTS"
NAME="Ubuntu"
VERSION_ID="24.04"
VERSION="24.04.5 LTS (Noble Numbat)"
VERSION_CODENAME=noble
ID=ubuntu
    PID    PPID COMMAND
      1       0 systemd
uid=1000(learner) gid=1000(learner) groups=1000(learner),4(adm),27(sudo),29(audio),30(dip),46(plugdev),100(users),122(lpadmin),988(docker)
```

Recorded command status: `0`.

This Spark is ARM64 (`aarch64`): x86-64 executables and wheels are not interchangeable with ARM64 builds. Identify host, execution surface, directory and interpreter before diagnosing an unfamiliar shell.

Three models explain much daily work. First, **many resources are accessed through file descriptors**. A file descriptor is a small process-local integer referring to an open resource. Standard input, output and error conventionally occupy 0, 1 and 2. Regular files, pipes, sockets, devices and many kernel interfaces share operations such as read, write and close. “Everything is a file” is useful shorthand, but not literal: a socket need not have a filesystem pathname; not every descriptor supports seeking; memory mappings and process-control operations are not ordinary file reads. A pathname is a name used to obtain a reference, not the reference itself.

Second, **processes have relationships**. A process is an executing program with credentials, address space, open descriptors and other state. Ordinary user processes are created by existing processes. Their parent relationship helps explain inheritance and exit collection. PID 1 is a special root of the userspace tree; kernel threads and PID namespaces complicate “everything has an ordinary parent.” A process can outlive its creator and be reparented to an appropriate reaper. A service manager deliberately manages these lifetimes.

Third, **the kernel mediates operations that require kernel services through system calls**. A syscall enters the kernel; [systems primer §2](00_primer_linux_systems.md#2-the-20-things-you-will-use-every-day) owns the C-level mechanics. Do not interpret this as every CPU instruction or every memory load making a syscall: most computations execute directly in userspace, with hardware enforcing memory protection. Here `cat` opens `/dev/null`, then a positive-size read returns zero bytes, meaning EOF. Library loading also appears because starting a dynamically linked program requires preparation.

**[run on the Spark]** Exact output: demo_trace.json (local/historical artifact omitted).

```bash
bash code/day0/linux/demo.sh trace
```

```output
openat(AT_FDCWD, "/lib/aarch64-linux-gnu/libc.so.6", O_RDONLY|O_CLOEXEC) = 3
read(3, "\177ELF\2\1\1\3\0\0\0\0\0\0\0\0\3\0\267\0\1\0\0\0\360\206\2\0\0\0\0\0"..., 832) = 832
openat(AT_FDCWD, "/dev/null", O_RDONLY) = 3
read(3, "", 131072)                     = 0
```

Recorded command status: `0`.

For deeper reference/offset/exec/EOF experiments, follow [the imported descriptor protocol](../prereq/linux/labs/03_descriptors/PROTOCOL.md), from the OpenAI-built course. Its discipline is reused here: own fixtures, predict observations, distinguish bytes from status, and preserve failures.

| Level | What mastery looks like | Failure to avoid |
|---|---|---|
| Operate | Navigate, inspect, launch and stop your own work | Copying commands without predicting effects |
| Configure | Choose explicit paths, identities, permissions and lifetimes | Editing every startup file until something works |
| Diagnose | Separate symptom from mechanism with a discriminating observation | Treating every failure as a reinstall request |
| Automate | Encode a contract, cleanup and meaningful checks | Treating a success message as evidence |
| Explain | Defend the mechanism, evidence and limitations | Repeating slogans without counterexamples |

Practice **predict → execute → observe → explain → vary one condition → restore**. Keep command, directory, relevant variable names, output and status. Retest repairs through the original launcher. Revisit drills days later without solutions.

| Material | Responsibility and route |
|---|---|
| This course | Linux identities, filesystem semantics, environments, lifetimes, diagnosis and bounded practice |
| [Chapter 27 §§27.2–27.8](27_linux_and_ssh.md) (portable overview) | Shell operation, SSH, tmux, rsync and practical remote work |
| [Chapter 27b §§27b.1–27b.10](27b_networking_for_ml.md) (portable overview) | Networking and Docker network operations |
| [Chapter 28b §§28b.3–28b.13](28b_spark_workstation_setup.md) (portable overview) | Actual workstation configuration reference, paths, uv, services and recovery |
| [Chapter 30 §30.9](30_containers_and_ngc.md#309-the-file-ownership-gotcha-and---user) | Container/host file ownership |
| [Linux/Bash primer](00_primer_linux_bash.md), [Bash fluency](00_bash_fluency.md) | Prerequisite command operation, followed by scripting, quoting and the text toolkit |
| [Linux systems primer](00_primer_linux_systems.md) | C-level process, syscall and descriptor mechanisms; this course handles daily operation |
| [Imported Linux map](../prereq/linux/COURSE_MAP.md), [build status](../prereq/linux/BUILD_STATUS.md) | The existing `file.oai` curriculum, including its delivered-versus-planned boundaries |

The import is not forgotten or replaced. Its [Bash audit lab](../prereq/linux/labs/01_bash/README.md) goes deeper on input contracts and publication after successful validation. Its [inventory lab](../prereq/linux/labs/02_inventory/README.md) goes deeper on exact filename bytes, failed producers and non-snapshot observations. Its [mini-shell](../prereq/linux/projects/01_mini_shell/README.md) and [terminal](../prereq/linux/projects/02_terminal/README.md) turn process and PTY models into implementations. Do those projects after reaching this course's explanation gate; they are not exercises to replace with another shell one-liner.

### 🧠 Think: the question behind this chapter

The question behind this course: “Can I explain and control the platform beneath each ML job?” Predict the immediate entry count under `/proc/$$`, including directories and symlinks. **Prediction: ____ (write it in your log before continuing).** Separately predict whether it equals open-descriptor count. L.7 tests that distinction; kernel/version and counting rules matter.

**Drills:** 01 identity, 02 layers, 03 syscall evidence, 04 limits of a passing check. All tasks, checks and solutions live in [the drill set](../code/day0/linux/drills/catalog.json).

## L.2 The filesystem, properly

> **Mental model:** `pathname → directory entries → inode → data / device operation`.
> A pathname locates an object within a mount namespace; it is not the object itself.
> **Replace:** “A filename uniquely and permanently identifies the bytes.”
> **One-command proof:** run `bash code/day0/linux/demo.sh files`; two names have one inode, while the symlink has another.

A **filesystem** organizes names, metadata and storage; a **mount** attaches it to the directory tree. The FHS defines directory conventions ([hier(7)](https://man7.org/linux/man-pages/man7/hier.7.html) [from docs] summarises them). Containers can expose different mount namespaces, so their `/` need not show the host tree.

**[run on the Spark]** Exact output: root.json (local/historical artifact omitted).

```bash
ls /; ls -ld /bin /sbin /lib /tmp /dev /proc /sys /run; findmnt -T /tmp -o TARGET,SOURCE,FSTYPE,OPTIONS
```

```output
bin
bin.usr-is-merged
boot
cdrom
data
dev
etc
home
lib
lib.usr-is-merged
lost+found
media
mnt
opt
proc
raid
root
run
sbin
sbin.usr-is-merged
snap
srv
swap.img
sys
tmp
usr
var
lrwxrwxrwx   1 root root      7 Apr 22  2024 /bin -> usr/bin
drwxr-xr-x  19 root root   5160 Oct  6 08:16 /dev
lrwxrwxrwx   1 root root      7 Apr 22  2024 /lib -> usr/lib
dr-xr-xr-x 604 root root      0 Oct  6 08:16 /proc
drwxr-xr-x  56 root root   1540 Oct  6 14:03 /run
lrwxrwxrwx   1 root root      8 Apr 22  2024 /sbin -> usr/sbin
dr-xr-xr-x  13 root root      0 Oct  6 08:16 /sys
drwxrwxrwt  95 root root 315392 Oct  6 14:03 /tmp
TARGET SOURCE         FSTYPE OPTIONS
/      /dev/nvme0n1p2 ext4   rw,relatime,errors=remount-ro
```

Recorded command status: `0`.


| Directory or entry | Meaning on this machine; what to ask |
|---|---|
| `/bin`, `/sbin`, `/lib` | Compatibility symlinks into `/usr`; merged-userland layout |
| `/usr/bin`, `/usr/lib`, `/usr/share` | Packaged programs, libraries and architecture-independent data |
| `/usr/local` | Locally administered software; CUDA's selected toolkit link lives here |
| `/etc` | System configuration; inspect authorized files, do not edit in this course |
| `/home` | Ordinary users' home directories |
| `/root` | Root account's home, distinct from filesystem root `/` |
| `/var` | Changing persistent data: logs, package state, spools and caches |
| `/boot` | Boot files; `/boot/efi` is a separate firmware-related mount |
| `/dev` | Device nodes and device-related runtime interfaces, mostly devtmpfs |
| `/proc` | Kernel-generated process and system information, not a stored text archive |
| `/sys` | Kernel object/device interfaces; many writable entries change kernel state |
| `/run` | Volatile runtime state, sockets and manager files; not persistent configuration |
| `/tmp` | Temporary names; here on the root ext4 filesystem, **not tmpfs** |
| `/media`, `/mnt` | Conventional removable and temporary mount locations |
| `/opt`, `/srv` | Optional application trees and service data conventions |
| `/snap` | Mounted Snap revisions; many loop devices correspond to their images |
| `/data`, `/raid`, `/cdrom` | Present local names; names alone do not prove independent disks or RAID |
| `/lost+found`, `/swap.img`, `*.usr-is-merged` | Filesystem recovery directory, swap backing file, and distribution migration markers |

An **absolute** pathname begins at `/`. A **relative** pathname begins at the process's current working directory. `.` denotes the current directory and `..` its parent during resolution; symlinks make logical shell paths differ from physical paths, so compare `pwd -L` and `pwd -P` when this matters. An unquoted leading `~` is expanded by the shell to a home directory; the kernel does not give tilde special path meaning. Quoted `"~/data"` is ordinarily a literal tilde-containing string. Hidden files are simply names beginning with a dot; that convention changes ordinary glob/list behaviour, not access control.

An **inode** stores metadata for an object within one filesystem. Its number is unique in that filesystem while allocated, not across all disks and all time. Combine device and inode for a useful current identity observation. A **hard link** is another directory entry for the same inode. It cannot cross filesystems, and Linux refuses new hard links to directories, even for root (`ln` reports `hard link not allowed for directory`). A **symbolic link** stores a target pathname: it can cross filesystems and can dangle. A relative symlink target is resolved relative to the link's containing directory, not your shell's current directory.

**[run on the Spark]** Exact output: demo_files.json (local/historical artifact omitted).

```bash
bash code/day0/linux/demo.sh files
```

```output
6702705 hard
6702705 original
6702706 soft
original type=regular file links=2 bytes=6
hard type=regular file links=2 bytes=6
soft type=symbolic link links=1 bytes=8
4096	original
4096	original
4096	hard
original: ASCII text, with no line terminators
soft:     symbolic link to original
./two words 0
hard
original
./.hidden
```

Recorded command status: `0`.


Here `original` and `hard` share an inode and link count. `soft` has its own inode and stores the eight-character target `original`. The first `du` invocation counts the shared allocation once; `du -l` counts each hard-linked name. These are allocated bytes, not the six-byte logical payload. This explains the [uv cache/venv accounting example in §27.3](27_linux_and_ssh.md) (portable overview): hard-linked environments can make naive sums misleading. Never delete or rewrite cache-linked files merely because their names differ.

| First `ls -l` character | Type | Important distinction |
|---|---|---|
| `-` | Regular file | Data format still requires inspection |
| `d` | Directory | Contains name-to-object associations |
| `l` | Symlink | Metadata shown may describe link rather than target |
| `c` | Character device | Driver-defined operations, not ordinary stored bytes |
| `b` | Block device | Device interface underlying many filesystems |
| `p` | FIFO | Named pipe; opens and reads can block |
| `s` | Unix-domain socket | Local IPC endpoint |

`file` inspects signatures heuristically; a suffix does not prove content or safety. `stat` separates size, allocation, mode and timestamps. `mtime` tracks content modification; `ctime` tracks inode status changes, not creation. Concurrent changes can stale any observation.

`find` evaluates predicates and actions while walking a tree. Start with a bounded owned root. `-name` matches a basename pattern, `-type f` regular files, `-size +1M` a rounded-unit size condition, `-mtime +7` age in completed-day buckets, and `-newer reference` a timestamp comparison. Use the `c` (bytes) suffix, for example `-size +1048576c`, when the question is exact byte size; `-size +0c` means simply non-empty. Parenthesize alternatives so `-o` does not change which action applies. `-exec command {} +` batches names as arguments without serializing them through whitespace. `-print0 | xargs -0` preserves spaces and newlines; `xargs -r` avoids an empty invocation. These solve framing, not concurrent replacement races.

Preview `find` selection with `-print` before `-delete`, which implies depth-first traversal and complicates pruning (find(1): "The -delete action also implies -depth"). A preview cannot prevent replacement races. Drill 07 adapts the imported inventory protocol’s byte framing. **[expected]** administrator `updatedb` normally refreshes silently; `locate PATTERN` prints indexed matches, potentially stale or access-filtered.

**[run on the Spark]** Exact output: short_storage.json (local/historical artifact omitted).

```bash
lsblk -e 7 -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINTS; findmnt -T /tmp -o TARGET,FSTYPE,OPTIONS; swapon --show; systemctl status fstrim.timer --no-pager | head -8
```

```output
NAME         SIZE TYPE FSTYPE MOUNTPOINTS
nvme0n1      3.7T disk        
|-nvme0n1p1  298M part vfat   /boot/efi
`-nvme0n1p2  3.7T part ext4   /
TARGET FSTYPE OPTIONS
/      ext4   rw,relatime,errors=remount-ro
NAME      TYPE SIZE USED PRIO
/swap.img file  16G 178M   -1
* fstrim.timer - Discard unused filesystem blocks once a week
     Loaded: loaded (/usr/lib/systemd/system/fstrim.timer; enabled; preset: enabled)
     Active: active (waiting) since Tue 2026-10-06 08:16:35 CDT; 5h 52min ago
    Trigger: Mon 2026-10-12 01:17:50 CDT; 5 days left
   Triggers: * fstrim.service
       Docs: man:fstrim

Oct 06 08:16:35 example-gpu-host systemd[1]: Started fstrim.timer - Discard unused filesystem blocks once a week.
```

Recorded command status: `0`.


`df` asks the filesystem about space; `du` walks reachable objects. `lsblk` describes block devices; `findmnt` explains which mounted filesystem supplies a path; `/proc/mounts` exposes the calling process's mount view. The actual root is an NVMe ext4 partition, with `relatime`. `noatime` would suppress ordinary access-time updates, but it is **not** the observed option. The `fstrim` timer schedules discard of unused extents to supporting storage; its scheduled presence is different evidence from measuring completed trimming. Do not run a trim or change mount options for this lab.

Inspect one filesystem with `du -xh --max-depth=1 | sort -h`, then narrow the largest branch. **[expected]** `ncdu -x .` opens an interactive disk browser, including mutation controls. Permission-denied subtrees and deleted-open files can explain missing allocation.

**Drills:** 05 links, 06 hidden names, 07 NUL inventory, 08 unlink lifetime.

## L.3 Permissions and ownership, completely

> **Mental model:** `credentials + object mode/ACL + path traversal + policy → allow or deny`.
> Permission checks apply to a particular operation on particular objects.
> **Replace:** “Read-only file means nobody can delete its pathname.”
> **One-command proof:** run `bash code/day0/linux/demo.sh perms`; it unlinks an owned read-only file through a writable parent.

A process normally has real, effective and saved user/group IDs plus supplementary groups. For everyday discretionary access checks, effective filesystem credentials and the object's ownership matter. Start with owner, group and other permission classes, then include ACLs and additional security policy. It is not “try owner, then fall back to more generous other bits”: an owner cannot evade restrictive owner bits by belonging to a permissive group ([path_resolution(7)](https://man7.org/linux/man-pages/man7/path_resolution.7.html) [from docs]: one set of three bits applies). Capabilities, mounts and security modules can alter the outcome; ordinary mode arithmetic is the starting model, not the entire security system.

The nine familiar bits are read, write and execute for each of those three classes. Octal represents each group with `r=4`, `w=2`, `x=1`. Thus `rw-` is 6, `r-x` is 5 and `---` is 0. Mode 640 is owner read/write, group read and no others. `chmod 640 file` assigns an exact mode; `chmod u=rw,g=r,o= file` says the same symbolically. `chmod u+x file` adds one bit without removing other owner bits. Unqualified symbolic operations can interact with umask, so specify classes when teaching a precise change.

| Permission | Regular file | Directory |
|---|---|---|
| `r` | Read content through an allowed open | List entry names |
| `w` | Modify content through an allowed open | Create/remove/rename entries, normally with search permission |
| `x` | Permit execution subject to format, interpreter and mount policy | Search/traverse known names and enter the directory |

A directory can let you list names without accessing those names' objects. Conversely, search without read allows access to a known filename without enumerating the directory. Every ancestor requires search permission. To diagnose `Permission denied`, inspect the whole path, not only the final file. A writable checkpoint file inside an unsearchable parent is still unreachable by pathname.

**[run on the Spark]** Exact output: demo_perms.json (local/historical artifact omitted).

```bash
bash code/day0/linux/demo.sh perms
```

```output
-rw-r--r-- 1 learner learner 0 Oct  6 14:04 a
-rw------- 1 learner learner 0 Oct  6 14:04 b
700 private
cat: traverse/item: Permission denied
visible
ls: cannot open directory 'traverse': Permission denied
read-only file unlinked
640 learner learner a
user::rw-
user:nobody:r--
group::r--
mask::r--
other::---

```

Recorded command status: `0`.

Umask removes bits: `requested_mode & ~umask`, not octal subtraction. Ordinary files request 666; directories request 777. Masks 022/077 produce file modes 644/600 and the latter directory mode 700. Applications can request less. Default ACLs alter the simple model. Changes affect future creation only; isolate experiments in subshells.

Three special bits add another octal digit. **Setuid** (`4000`) on an appropriate executable changes its effective user identity on execution; **setgid** (`2000`) on an executable similarly concerns group identity. On directories, setgid makes new children inherit the directory's group and new subdirectories normally retain setgid. **Sticky** (`1000`) on a writable shared directory restricts who may remove or rename entries: generally file owner, directory owner or appropriately privileged process. Lowercase `s`/`t` means the corresponding execute bit is also set; uppercase `S`/`T` means it is absent. A mode such as 2770 expresses group inheritance without giving everyone access.

**[run on the Spark]** Exact output: permissions.json (local/historical artifact omitted).

```bash
ls -l /usr/bin/passwd /dev/nvidia*; getcap /usr/bin/ping; getent group docker video render
```

```output
crw-rw-rw- 1 root root 195, 254 Oct  6 08:16 /dev/nvidia-modeset
crw-rw-rw- 1 root root 499,   0 Oct  6 08:16 /dev/nvidia-uvm
crw-rw-rw- 1 root root 499,   1 Oct  6 08:16 /dev/nvidia-uvm-tools
crw-rw-rw- 1 root root 195,   0 Oct  6 08:16 /dev/nvidia0
crw-rw-rw- 1 root root 195, 255 Oct  6 08:16 /dev/nvidiactl
-rwsr-xr-x 1 root root    72056 May 30  2024 /usr/bin/passwd

/dev/nvidia-caps:
total 0
cr-------- 1 root root 502, 1 Oct  6 08:16 nvidia-cap1
cr--r--r-- 1 root root 502, 2 Oct  6 08:16 nvidia-cap2
/usr/bin/ping cap_net_raw=ep
docker:x:988:learner
video:x:44:
render:x:993:
```

Recorded command status: `0`.

`passwd` uses privileged operations without giving the caller a root shell. Linux ignores setuid and setgid on scripts ([execve(2)](https://man7.org/linux/man-pages/man2/execve.2.html) [from docs]). Sticky `/tmp` restricts removal, not observation or every race; use private owned fixture directories.

Owners can change modes and normally select a group they belong to. Giving files to another UID generally requires privilege. **[expected]** unauthorized `chown otheruser file` reports an operation-not-permitted error. Avoid recursive ownership changes before locating the fault.

An **ACL** adds named-user/group entries. The fixture grants `nobody` read access without switching identity. Its **mask** bounds named-user and group-class effective bits. Inspect with `getfacl`; modify with `setfacl -m`. Directory default ACLs affect inheritance. Preserve ACLs explicitly when backups require them.

**Capabilities** divide traditional root authority into distinct kernel privileges. Our `getcap` observation shows `ping` has `cap_net_raw=ep`, allowing a specific raw-network operation through its file capability policy. That does not make every other privileged action available. Capability sets, executable transitions, namespaces and `no_new_privs` make the full model deeper; use [capabilities(7)](https://man7.org/linux/man-pages/man7/capabilities.7.html) when diagnosing one precise operation.

On a shared GPU box, choose personal accounts and project groups; avoid a shared unrestricted login. Membership in `video` or `render` can matter for graphics device nodes, but the inspected `/dev/nvidia0` and related nodes here are world read/write and owned by root. Do not infer this host requires `video` membership for every CUDA operation. The restricted capability devices differ. Access to a **rootful Docker daemon** is ordinarily root-equivalent because it can arrange privileged host access; membership in `docker` is a substantial authority grant, not merely permission to download images. See [Docker's security guidance](https://docs.docker.com/engine/install/linux-postinstall/) and [§30.9](30_containers_and_ngc.md#309-the-file-ownership-gotcha-and---user) for numeric UID/GID effects on bind mounts.

SSH's conservative private layout is directory 700, private key 600 and `authorized_keys` 600, owned by the intended user. These are reliable defaults, not a claim that public keys need secrecy or that all other modes always fail. Client private-key rejection can include `WARNING: UNPROTECTED PRIVATE KEY FILE!` and `This private key will be ignored.` Server StrictModes failures can include `Authentication refused: bad ownership or modes for directory ...`. These are **[expected]** diagnostic forms from OpenSSH, not messages produced by damaging the author's keys. The client may show only `Permission denied (publickey).`; inspect the server-side cause before replacing keys.

`sudo` asks a policy-controlled service to execute as another identity. `/etc/sudoers` and included policy specify who may run what, as whom, with which environment rules. **[expected, not executed]** `sudo -l` lists allowed commands or prompts according to policy; `sudo -n -l` refuses an interactive prompt and may report `sudo: a password is required`. Cached authentication timestamps avoid repeated prompts for a policy-defined interval; they are not a permanent authorization grant. `sudo -i` requests a target login environment. No sudo command is run here. **[expected]** `chattr +i file` sets immutability when privileged and supported; subsequent writes/unlinks fail even when ordinary bits appear permissive. Do not test it on a daily-driver file.

Ten permission puzzles: answer before reading the right column.

| Puzzle | Answer and mechanism |
|---|---|
| Can list directory names but cannot read known files? | Directory read without search; add only justified traversal authority |
| Can open a known child but cannot `ls` its parent? | Search without directory read allows known-name traversal |
| Can read a file but cannot `cd`? | `cd` needs a directory and search permission on the path |
| Can `rm` a read-only file? | Removing the name checks parent write/search and sticky restrictions |
| Cannot rename own file in another user's sticky directory? | Check ownership of both entries, parent and destination restrictions |
| Mode 777 still fails on execution? | Mount `noexec`, format/interpreter, security policy or inaccessible ancestor may intervene |
| ACL says write but write fails? | ACL mask can remove effective write; inspect all path components too |
| Added to a group but shell still denied? | Existing process group credentials have not automatically refreshed |
| Container writes a root-owned checkpoint? | The host sees numeric credentials of the writer; names inside differ |
| Mask 077 applied but an old file remains 644? | Umask governs creation, not retroactive permission repair |

**Drills:** 09 private creation, 10 symbolic modes, 11 unlink authority, 12 shared directory.

## L.4 Users, groups, sessions

> **Mental model:** `account database → login credentials → process credentials → access checks`.
> Account records describe identities; existing processes carry snapshots of their credentials.
> **Replace:** “Changing the account database instantly changes every running process.”
> **One-command proof:** the users probe prints numeric identity, an NSS account record and the user-manager linger property separately.

UID and GID are numeric identities; names are mappings. Files store numeric ownership. `id` reports current credentials; `getent` uses NSS, the configured name-service switch, including sources beyond local `/etc/passwd`.

**[run on the Spark]** Exact output: users.json (local/historical artifact omitted).

```bash
id; getent passwd "$(id -un)"; getent passwd nobody; who | cut -c1-45; w -h | awk '{print $1,$2,$4,$5,$6,$7}'; last -n 2 -w | cut -c1-45; loginctl show-user "$(id -u)" -p Linger -p State -p Sessions
```

```output
uid=1000(learner) gid=1000(learner) groups=1000(learner),4(adm),27(sudo),29(audio),30(dip),46(plugdev),100(users),122(lpadmin),988(docker)
learner:x:1000:1000:learner,,,:/home/learner:/bin/bash
nobody:x:65534:65534:nobody:/nonexistent:/usr/sbin/nologin
lightdm - 2:59m 0.00s ? lightdm
learner pts/0        192.168.1.192    Tue Oc
learner pts/1        tmux(94000).%2   Tue Oc

wtmp begins Tue Oct  6 00:30:42 2026
State=closing
Sessions=1499 1454
Linger=no
```

Recorded command status: `0`.


A passwd record has colon-separated name, password placeholder, UID, primary GID, comment, home and shell. The `x` field is not a password: it indicates separate shadow-password storage. `/etc/group` similarly records group names, IDs and members, but primary-group membership need not appear in its explicit member list. **[expected, not read]** `/etc/shadow` contains password hashes and account/password aging fields and is restricted. You do not need its contents to explain your current UID. Never place authentication hashes into course evidence.

Kernel process sessions and logind login sessions are related but distinct. `who` reads login accounting, `w` adds activity and `last` reads history. Here `who` was empty while other views had records: accounting absence does not prove nobody is connected.

`loginctl` exposes logind's user/session state. The observed user has `Linger=no`. **Lingering** permits the user manager to start without an interactive login and persist after the final session ends. Without it, user services may stop when the manager's lifetime ends, subject to logind policy and timing. A closed terminal is not necessarily the final session. This course did not log the user out, so “service died on logout” remains a plausible mechanism, not an observed incident. [§28b.10](28b_spark_workstation_setup.md) (portable overview) owns the persistent service configuration decision.

`su user` changes identity through its authentication mechanism; `su - user` requests a login environment. `sudo -i` obtains one through sudo policy. **[expected]** authorized use starts the target shell; exact environment and denial diagnostics depend on policy.

XDG separates configuration (`~/.config`), data (`~/.local/share`), cache (`~/.cache`), state (`~/.local/state`) and volatile runtime files, commonly `/run/user/UID` ([XDG Base Directory Specification](https://specifications.freedesktop.org/basedir/latest/) [from docs]). Overrides can relocate them. Cache is reconstructible, not automatically safe to delete during a run.

**[expected, administrator only]** `adduser researcher` creates an account with policy-dependent prompts. Service accounts often use `nologin` and restricted access. The observed `nobody` is an example, not a recommendation to share one identity across unrelated services.

**Drills:** 13 numeric identity, 14 NSS shell, 15 credential refresh, 16 service identity.

## L.5 PATH and command resolution

> **Mental model:** `shell parses source → resolves command → execs pathname`.
> PATH selects an executable only after shell-language and builtin/function decisions.
> **Replace:** “The first result from which is necessarily what this shell runs.”
> **One-command proof:** run `bash code/day0/linux/demo.sh resolution`; a function named printf wins over the builtin until removed.

The mnemonic “alias → keyword → function → builtin → hash → PATH” is useful if you remember that it combines **different phases**. Aliases are expansions while parsing, and reserved words such as `if` are recognized in grammatical positions. They are not ordinary executable candidates searched in a single runtime list. After expansion, a simple command without `/` normally checks shell functions, builtins, then external execution through remembered locations and PATH. Aliases normally do not expand in noninteractive Bash unless enabled. A command containing `/` identifies a path directly. These distinctions explain why a copied interactive command can behave differently in a script. See [Bash's command search specification](https://www.gnu.org/software/bash/manual/html_node/Command-Search-and-Execution.html).

The research question behind this section is a debugging one: when a job says `nvcc: command not found` but your terminal finds it, which part of the launch differs? The demo below answers the first half (resolution order inside one shell); the 🔬 experiment answers the second, by measuring PATH in five launch contexts.

**[run on the Spark]** Exact output: demo_resolution.json (local/historical artifact omitted).

```bash
bash code/day0/linux/demo.sh resolution
```

```output
cd is a shell builtin
printf is a shell builtin
printf is /usr/bin/printf
printf is /bin/printf
function wins
printf
keyword
owned executable
/home/learner/file.transformer/runs/day0_linux/demo.ORqR0oLy/bin/coursecmd
```

Recorded command status: `0`.

`type -a` reports shell interpretations; `command -v` reports selected resolution, including builtins. External `which` cannot reconstruct shell functions or parsing. `hash -r` clears cached executable paths. Use absolute interpreters in automation when lookup adds no value.

PATH is ordered and colon-separated. Prepending `~/.local/bin` permits shadowing later tools; appending preserves earlier selections. Empty components or `.` include the current directory, allowing untrusted project executables to impersonate tools. Installation and discoverability are separate.

**[run on the Spark]** Exact output: path.json (local/historical artifact omitted).

```bash
printf '%s\n' "$PATH"; type -a python python3 uv nvcc; command -v python3; hash -r; env -i PATH=/usr/bin:/bin /bin/bash --noprofile --norc -c 'command -v python3; command -v nvcc || printf "nvcc absent from PATH\n"'; /usr/local/cuda/bin/nvcc --version | tail -4
```

```output
/home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/home/learner/.cargo/bin:/usr/local/cuda/bin:/opt/bin/:/home/learner/.codex/tmp/arg0/codex-arg05d75Cv:/home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:/home/learner/ngc-cli/ngc-cli:/home/learner/ngc-cli
/bin/bash: line 1: type: python: not found
python3 is /usr/bin/python3
python3 is /bin/python3
uv is /snap/bin/uv
nvcc is /usr/local/cuda/bin/nvcc
/usr/bin/python3
/usr/bin/python3
nvcc absent from PATH
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Wed_Aug_20_01:57:39_PM_PDT_2025
Cuda compilation tools, release 13.0, V13.0.88
Build cuda_13.0.r13.0/compiler.36424714_0
```

Recorded command status: `0`.


The author's shell currently finds `nvcc` through `/usr/local/cuda/bin`, `uv` through `/snap/bin`, and `python3` through `/usr/bin`; unqualified `python` is missing. This corrects an older snapshot in which CUDA was not on PATH. A venv activation prepends its `bin` directory, making `python` resolve differently within that shell and its children. The explicit project interpreter is `~/file.transformer/.venv/bin/python`; [§28b.6](28b_spark_workstation_setup.md) (portable overview) explains uv and environment ownership. A different PATH does not imply a different file when `/bin` and `/usr/bin` are merged aliases.

Login profiles configure login environments; `.bashrc` configures interactive Bash. Supported user managers read `~/.config/environment.d/*.conf` using its own format. **[expected]** `systemctl --user import-environment PATH` imports PATH silently for later manager children, not running services. Avoid importing secrets or the whole incidental shell environment.

We measured several launch contexts without editing the author's dotfiles or tmux server. Full paths, exact commands and the SSH failure are retained in contexts.json (local/historical artifact omitted). The table describes observations, not defaults for every Ubuntu host.

| Context measured | CUDA path | Other observed distinction |
|---|---|---|
| Shell’s noninteractive child | Present | Inherits shell entries |
| Actual login Bash | Present | Profile prepends CUDA and adds repeated entries |
| Actual interactive non-login Bash | Present | Adds `.local/bin`, Node and editor-related paths |
| New private tmux server/session | Present | Inherits its launching environment; existing personal server untouched |
| Actual transient user timer | Absent | User-manager path includes system directories and Snap |
| Empty-environment cron-like control | Absent | Explicitly `/usr/bin:/bin`; **not an actual cron run** |
| Localhost SSH | **Unverified** | Host-key check first failed; verified local public key then reached authentication denial |

Both SSH attempts used batch mode and strict verification. The second supplied a repository-only file containing the local public host key. Authentication still failed; no real-home trust or authentication state changed.

**[run on the Spark]** Exact output: ssh_path.json (local/historical artifact omitted).

```bash
awk '{print "localhost " $1 " " $2}' /etc/ssh/ssh_host_ed25519_key.pub > work/day0/linux/known_hosts; ssh -F /dev/null -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile=work/day0/linux/known_hosts -o ConnectTimeout=3 localhost 'printf "%s\n" "$PATH"; command -v nvcc || true'
```

```output
learner@localhost: Permission denied (publickey,password).
```

Recorded command status: `255`.


`ldconfig` and `LD_LIBRARY_PATH` concern **shared-library** discovery rather than command discovery. The dynamic loader uses recorded dependencies, embedded search paths, environment rules and its configured cache. **[expected, read-only inspection]** `ldconfig -p` lists cached library names and locations; running bare `ldconfig` to change the cache is an administrator operation and is not performed here. A global `LD_LIBRARY_PATH` can make unrelated applications load incompatible libraries, complicate security and hide packaging errors. Use a narrow documented wrapper only when a particular workload requires it. Finding `nvcc` and loading the correct CUDA libraries are different proofs.

**Drills:** 17 owned command, 18 builtin lookup, 19 hash invalidation, 20 PATH injection.

## L.6 Environment variables, completely

> **Mental model:** `parent state --export/exec--> child environment snapshot`.
> An environment is a set of strings supplied at program execution, not a shared global dictionary.
> **Replace:** “Changing a variable in one terminal updates every process.”
> **One-command proof:** run `bash code/day0/linux/demo.sh env`; the unexported shell variable disappears in the child.

A **shell variable** is Bash state. An **environment variable** is a name/value string available to executed programs. `export` marks a shell variable for inclusion in environments Bash constructs for later commands. Fork copies a process's address-space state; exec replaces the program and supplies an environment vector. This is why a shell's local variable can exist in a forked shell context yet be absent from an independently executed child program. Changes inside a child cannot update the parent shell's variables.

**[run on the Spark]** Exact output: demo_env.json (local/historical artifact omitted).

```bash
bash code/day0/linux/demo.sh env
```

```output
shell_only=unset exported=child
one
child
fixture
COURSE_MARKER=owned
PATH=/usr/bin:/bin
unset
```

Recorded command status: `0`.


The sequence demonstrates four boundaries. The child sees exported `COURSE_EXPORTED`, not unexported `shell_only`. A one-command assignment changes the child's value to `one` while the shell retains `child`. A reviewed `.env` fixture is sourced under `set -a`, causing assignments to be exported. An explicitly clean environment exposes only an owned marker and PATH through `/proc/$$/environ`. Finally `unset` removes the shell variable and its exported value.

`env` prints the environment or launches a command with modifications. `printenv NAME` selects a name. Bash `set` without arguments exposes shell variables and functions; `declare -x` shows exported declarations. These broader displays can expose credentials. The course intentionally uses allowlisted synthetic names instead of pasting real whole-environment dumps. **Never treat a shell-debug transcript as automatically safe to publish.** `env -i` begins with an empty environment for the child, but it does not clear open descriptors, filesystem access, credentials or kernel namespaces. It is a diagnostic control, not a security sandbox.

`/proc/PID/environ` is NUL-separated and access-controlled. It represents the environment memory region established at execution, as documented in [proc_pid_environ(5)](https://man7.org/linux/man-pages/man5/proc_pid_environ.5.html); it is not guaranteed to show every later `setenv` change. Read only your own deliberately sanitized child for teaching. Similarly, `/proc/PID/cmdline` may contain credential-bearing arguments and can be modified by the process. Avoid assuming either file is a universally complete or secret-free audit channel.

A `.env` file has no universal semantics. Bash sourcing executes arbitrary shell code: use only trusted reviewed input. `set -a; source .env; set +a` exports fixture assignments. Systemd `EnvironmentFile=` and dotenv libraries use different parsers; test spaces/quoting with the actual consumer.

| Variable family | What it controls; what it does not prove |
|---|---|
| `PATH` | Executable search, not dynamic-library or Python-import search |
| `HOME`, `USER`, `SHELL` | Conventional identity/location hints; kernel credentials remain authoritative |
| `TERM` | Terminal capability name; does not create a terminal |
| `LANG`, `LC_*` | Locale defaults and category overrides; `LC_ALL` overrides categories |
| `TZ` | Timezone interpretation for cooperating programs; UTC logs aid comparison |
| `EDITOR` | Preferred editor for programs that consult it |
| `TMPDIR` | Preferred temporary-file location for cooperating software |
| `XDG_*` | Config/data/cache/state/runtime conventions and overrides |
| `CUDA_VISIBLE_DEVICES` and other `CUDA_*` | Runtime/device selection and related settings; not universal GPU-access isolation |
| `HF_HOME` | Hugging Face cache/data root; check the library's actual behaviour |
| `OMP_NUM_THREADS` | OpenMP thread guidance; not a universal limit on every thread pool |
| `PYTHONUNBUFFERED` | Python output buffering behaviour; useful for timely service logs |

Use [§28b.4](28b_spark_workstation_setup.md) (portable overview) for the full ML table. Variables affect only programs that interpret them; setting a name does not create kernel enforcement.

Where can values originate? Login/session infrastructure may construct an environment using PAM (Pluggable Authentication Modules, the configurable login/authentication stack) policy, system configuration and a login shell. **[expected]** PAM environment handling depends on the configured modules; no PAM file is edited here. Bash startup files can then modify values. SSH can forward selected names only when client `SendEnv` and server `AcceptEnv` policy agree; a local export alone is insufficient. tmux keeps a server/session environment with selected updates on attach, so a months-old server can start a shell with old values. Existing panes do not retroactively change. Cron supplies a restricted environment and often invokes `/bin/sh`; systemd units receive manager state plus explicit unit properties. Sudo commonly filters or resets the environment under policy.

Compare executable/interpreter, absolute working directory, UID/groups, selected variables, umask and limits. Identify shell mode or absence of a shell. Capture stderr/status; change only the demonstrated dependency, then retest through the original launcher. Do not copy the entire interactive environment into a service.

Keep tokens out of arguments, blanket environment logs, shell traces and committed files. Mode 600 limits other users, not processes sharing your UID or host root. Use application-supported credential storage and synthetic markers for inheritance tests.

**Drills:** 21 export boundary, 22 scoped assignment, 23 reviewed dotenv, 24 proc environment limits.

## L.7 Processes, deeply

> **Mental model:** `parent tree ≠ process-group membership ≠ session ≠ foreground terminal group`.
> Process state, identity, resource ownership and terminal control are separate dimensions.
> **Replace:** “A background job is just a detached service.”
> **One-command proof:** run the process fixture below; observe a zombie, reap it, then observe and terminate an owned stopped child.

`ps -ef --forest` and `pstree -p` show ancestry; thread displays and namespaces matter. Our capture limits fields to avoid arbitrary arguments. A PID is reusable, so retain owned child handles rather than signaling a number from an old snapshot.

| Identifier | Meaning | Example question |
|---|---|---|
| PID | Process ID in the current PID namespace | Which current process is being observed? |
| PPID | Parent process ID | Who creates or reaps this child? |
| PGID | Process group ID | Which group receives a terminal-generated signal? |
| SID | Kernel session ID | Which groups share a session relationship? |
| TTY | Controlling terminal association, if any | Which terminal can govern foreground/background interaction? |

**[run on the Spark]** Host process relationships, excerpt from process.json (local/historical artifact omitted):

```bash
pstree -p 1 | head -8
```

```output
systemd(1)-+-ModemManager(2420)-+-{ModemManager}(2469)
           |                    |-{ModemManager}(2471)
           |                    `-{ModemManager}(2473)
           |-NetworkManager(2286)-+-{NetworkManager}(2401)
           |                      |-{NetworkManager}(2405)
           |                      `-{NetworkManager}(2409)
           |-accounts-daemon(2098)-+-{accounts-daemon}(2200)
           |                       |-{accounts-daemon}(2201)
```

When interactive job control is active, Bash puts each job (a whole pipeline) into its own process group. Foreground is a property of a group relative to a terminal, not a synonym for “has the smallest PID.” `Ctrl-C` is usually interpreted by the terminal line discipline and generates SIGINT for its foreground group. `Ctrl-Z` usually requests stop. `bg`, `fg` and `jobs` belong to [Bash §B.8](00_bash_fluency.md#b8-subshells-groups-jobs-signals) and [§27.6](27_linux_and_ssh.md) (portable overview). For detailed handoff, background-read and signal protocols, take [prereq/linux/labs/04_job_control](../prereq/linux/labs/04_job_control/README.md), the OpenAI-built course. It is deliberately deeper than this recap.

| State | Interpretation | Mistaken response to avoid |
|---|---|---|
| R | Running or runnable | Assuming every R thread is executing simultaneously |
| S | Interruptible sleep, often waiting for an event | Assuming sleeping means broken |
| D | Uninterruptible kernel wait, often I/O-related | Assuming SIGKILL immediately resolves a stuck kernel wait |
| Z | Terminated child awaiting collection | Trying to kill it instead of fixing reaping |
| T | Stopped by job-control signal | Treating stop as successful completion |
| t | Tracing stop | Confusing debugger control with ordinary job control |

**[run on the Spark]** Exact output: demo_process.json (local/historical artifact omitted).

```bash
.venv/bin/python code/day0/linux/process_demo.py
```

```output
State:	Z (zombie)
reaped exit=7
proc entry after reap=False
State:	T (stopped)
terminated returncode=-15
```

Recorded command status: `0`.

The fixture observes termination with `waitid(..., WNOWAIT)` before reading zombie state, then reaps exit status 7 with `waitpid`. It similarly verifies stop before continuing/terminating its second child. No D-state disk stall is manufactured; SIGKILL need not resolve one immediately.

`/proc/PID` is a structured window into process state. `status` gives selected identifiers, credentials, memory summaries and allowed CPU sets. `cmdline` is NUL-separated arguments. `environ` has the inheritance caveat from L.6. `fd` exposes links for open descriptors; `maps` describes virtual address mappings, permissions and backing files; `limits` reports resource limits; `cgroup` locates the process in control-group hierarchies. Permissions and process exit can prevent reads. A descriptor number is local to its process and may be reused after close.

**[run on the Spark]** Exact output: proc.json (local/historical artifact omitted).

```bash
printf 'direct proc entries='; find /proc/$$ -mindepth 1 -maxdepth 1 -printf x | wc -c; head -8 /proc/$$/status; tr '\0' ' ' < /proc/$$/cmdline; printf '\n'; ls -l /proc/$$/fd; head -3 /proc/$$/maps; head -5 /proc/$$/limits
```

```output
direct proc entries=55
Name:	bash
Umask:	0002
State:	S (sleeping)
Tgid:	465541
Ngid:	0
Pid:	465541
PPid:	465493
TracerPid:	0
/bin/bash --noprofile --norc -c printf 'direct proc entries='; find /proc/$$ -mindepth 1 -maxdepth 1 -printf x | wc -c; head -8 /proc/$$/status; tr '\0' ' ' < /proc/$$/cmdline; printf '\n'; ls -l /proc/$$/fd; head -3 /proc/$$/maps; head -5 /proc/$$/limits 
total 0
lr-x------ 1 learner learner 64 Oct  6 14:03 0 -> /dev/null
l-wx------ 1 learner learner 64 Oct  6 14:03 1 -> pipe:[1147288]
l-wx------ 1 learner learner 64 Oct  6 14:03 2 -> pipe:[1147288]
b47e6e1f0000-b47e6e354000 r-xp 00000000 103:02 1837116                   /usr/bin/bash
b47e6e36b000-b47e6e370000 r--p 0016b000 103:02 1837116                   /usr/bin/bash
b47e6e370000-b47e6e379000 rw-p 00170000 103:02 1837116                   /usr/bin/bash
Limit                     Soft Limit           Hard Limit           Units     
Max cpu time              unlimited            unlimited            seconds   
Max file size             unlimited            unlimited            bytes     
Max data size             unlimited            unlimited            bytes     
Max stack size            8388608              unlimited            bytes     
```

Recorded command status: `0`.

Compare your prediction with the count of **immediate entries**, including directories and symlinks. This differs from open-descriptor count. `/proc` traversal is not a snapshot; processes can exit during inspection.

`top` summarizes CPU, memory and state; `top -H` exposes threads, and `htop` adds interaction. `VIRT` is virtual space, `RES` resident memory; shared mappings complicate sums. CPU percentages depend on display mode. `nice`/`renice` adjust priority; unprivileged users normally can increase niceness. `ionice` effectiveness depends on scheduler/device.

**[run on the Spark]** Exact output: demo_limits.json (local/historical artifact omitted).

```bash
bash code/day0/linux/demo.sh limits
```

```output
timeout status=124
second lock refused
 NI COMMAND
  5 ps
idle
```

Recorded command status: `0`.


A shell resource limit is inherited by children. `ulimit -Sn` and `ulimit -Hn` distinguish soft and hard open-file limits. The observed shell had both at 500000; that is evidence for this launch, not every service. **[expected]** PAM limits may be configured through `/etc/security/limits.conf` and included files; systemd units can instead set their own `LimitNOFILE=`. Editing a file does not retroactively update existing processes. For memory failures, distinguish address-space limits, cgroup accounting and host capacity.

| Signal | Typical purpose | Important boundary |
|---|---|---|
| TERM | Request orderly termination | Program can catch or ignore it |
| INT | Interactive interruption | Often sent to a terminal foreground group |
| HUP | Terminal/session hangup; some daemons reload | Application-specific handling |
| KILL | Uncatchable termination request ([signal(7)](https://man7.org/linux/man-pages/man7/signal.7.html) [from docs]) | No application cleanup handler runs |
| STOP | Uncatchable stop | Does not terminate or release all resources |
| CONT | Continue a stopped process | Does not transfer terminal foreground ownership |
| USR1/USR2 | Application-defined actions | Never assume a standard meaning |

Prefer `kill -TERM` on an owned, verified PID, followed by actual exit collection and only justified escalation. `pgrep -a -x NAME` anchors a process-name search; `pgrep -f '^...$'` matches a full command line and requires even more care. `pkill` applies signals to matches; `killall` targets matching command names on this Linux implementation. Never paste broad `pkill -f python`: it can match unrelated research, command wrappers or the shell performing the match. Discovery is not authorization, and a regex is not an identity pin.

A **daemon** is a background service-style process; a **service** is a managed unit of work with an explicit lifecycle. `nohup` changes hangup handling and default output routing; `disown` changes shell job bookkeeping; `setsid` creates a new session when permitted. None supplies full supervision, restart policy, resource isolation or durable logs. `timeout` bounds a command's ordinary runtime, and `flock` coordinates cooperating users of an advisory lock. Processes ignoring the lock are not constrained by it. Use [§27.6](27_linux_and_ssh.md) (portable overview) for interactive tmux operations and L.10 for supervised services.

`strace -f` follows child creation; `strace -p PID` attaches where tracing policy permits. **[expected]** an authorized attach prints syscall events; denied attachment can report `Operation not permitted`. Trace only owned, non-secret fixtures first. `lsof` associates processes with open files and sockets; `fuser` identifies processes using a named file or socket. Read-only discovery is safer than `fuser -k`, which sends signals. Tracing changes timing and can produce huge outputs, so bound duration and filters.

The Spark shares physical memory between CPU and GPU use. `/proc/meminfo` and `free -g` describe host memory; `MemAvailable` estimates reclaimable capacity more usefully than `MemFree` alone. Unified memory does not make allocation unlimited or mean every API reports identical accounting. The OOM (out-of-memory) killer selects victims under the relevant memory policy. **[expected]** privileged `dmesg` or kernel journal access may reveal OOM records; no kernel log privilege is acquired here. A killed process alone does not prove host OOM: cgroup OOM and other SIGKILL sources are alternatives.

L.10's fixture sets cgroups v2 `MemoryMax=512M` and zero swap allowance. Before allocating, the child verifies its actual `memory.max` is 536870912. Only then does it request 768 MiB, producing a confined OOM kill. A [cgroup](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html) groups resources for control/accounting; it is not the same as process ancestry. `/proc/self/cgroup` shows the path. CPU affinity limits where a thread can run; `taskset` inspects or changes that allowed set. The observed allowed CPUs were 0–19. GB10's heterogeneous cores need workload measurements; repeated `CORE` numbers in `lscpu -e` are not by themselves proof of conventional x86 SMT. Follow [§28b.13](28b_spark_workstation_setup.md) (portable overview) before choosing affinity.

**Drills:** 25 zombie collection, 26 terminal ownership, 27 timeout, 28 lock exclusion.

## L.8 Shells, startup files and terminals

> **Mental model:** `launcher → shell mode → selected startup files → command`.
> Interactive and login are independent properties; neither means “has a graphical terminal.”
> **Replace:** “Every Bash reads .bashrc, so that is the universal configuration file.”
> **One-command proof:** run `bash code/day0/linux/startup.sh`; strace records different startup-file opens for each mode.

A shell interprets commands; a terminal emulator handles input/display through a PTY (pseudo-terminal: a kernel-provided master/slave device pair that behaves like a hardware terminal to the program on the slave side). The kernel terminal driver supplies line discipline and foreground-group interaction. `tty` inspects the input attachment; changing `TERM` does not allocate a terminal.

| Bash invocation | Typical startup selection | Why it matters |
|---|---|---|
| Login, interactive or `--login` | `/etc/profile`, then first readable `.bash_profile`, `.bash_login`, `.profile` | Creating `.bash_profile` can suppress automatic `.profile` reading |
| Interactive non-login | System integration such as Ubuntu `/etc/bash.bashrc`, then `.bashrc` | Aliases, prompts and interactive tools belong here |
| Ordinary noninteractive | File named by `BASH_ENV`, when applicable | A supposedly clean script can inherit startup code |
| SSH remote-command special case | Bash may detect remote execution and read `.bashrc` | An early noninteractive return can prevent later PATH additions |
| Explicit `--noprofile --norc` | Suppresses those profile/rc reads | Does not itself clear `BASH_ENV` |

Startup files can source other files, so the matrix is an entry rule rather than an exhaustive executed-code list. Invocation as `sh`, POSIX mode and privileged execution have additional rules. The [Bash startup reference](https://www.gnu.org/software/bash/manual/html_node/Bash-Startup-Files.html) is the authority for those cases. This course tests ordinary installed Bash and reports observed opens; it does not infer all application launches from a single table.

**[run on the Spark]** Exact output: startup.json (local/historical artifact omitted).

```bash
bash code/day0/linux/startup.sh
```

```output
login startup opens:
openat(AT_FDCWD, "/etc/profile", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/", O_RDONLY|O_NONBLOCK|O_CLOEXEC|O_DIRECTORY) = 3
openat(AT_FDCWD, "/etc/profile.d/01-locale-fix.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/Z97-byobu.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/Z99-cloud-locale-test.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/Z99-cloudinit-warnings.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/apps-bin-path.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/bash_completion.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/cedilla-portuguese.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/debuginfod.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/gawk.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/gnome-session_gnomerc.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/nv_paths.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/vte-2.91.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/etc/profile.d/xdg_dirs_desktop_session.sh", O_RDONLY) = 3
openat(AT_FDCWD, "/home/learner/.bash_profile", O_RDONLY) = 3
interactive startup opens:
openat(AT_FDCWD, "/etc/bash.bashrc", O_RDONLY) = 3
openat(AT_FDCWD, "/home/learner/.bashrc", O_RDONLY) = 3
plain startup opens:
BASH_ENV read
executor tty: not a tty
/dev/pts/0
0 0
ANSI_X3.4-1968
```

Recorded command status: `0`.

The recording predates a rename: the script now labels the tty line `calling shell tty:`.

**On this Spark, measured** (2026-10-06, by real logins rather than the fixture). The login trace above opens `/home/learner/.bash_profile` and neither `~/.profile` nor `~/.bashrc`: that file exists (it adds the NGC CLI and `cargo` to `PATH`) and sources neither `~/.profile` nor `~/.bashrc`, so bash never reads those two in a login shell. `/etc/profile.d/nv_paths.sh` (`export PATH=/usr/local/cuda/bin:/opt/bin/:$PATH`) is what puts `nvcc` on `PATH`, and only login shells run it. Typing `echo "$(shopt -q login_shell && echo login || echo non-login) ll=$(type -t ll || echo none) nvcc=$(command -v nvcc || echo none)"` gave **[run on the Spark]**: interactive `ssh spark` → `login ll=none nvcc=/usr/local/cuda/bin/nvcc`; a new tmux window → the same (tmux starts login shells); `ssh spark '<that line>'` → `non-login ll=none nvcc=none`; a cron-like `env -i HOME="$HOME" PATH=/usr/bin:/bin /bin/sh -c …` → `nvcc=none`. The `.bashrc` alias `ll` is missing everywhere except a desktop terminal. Fix: add `[ -f ~/.bashrc ] && . ~/.bashrc` to the end of `~/.bash_profile`, or put exports in `~/.bash_profile` itself; one-shots and cron still need absolute paths or `bash -lc`. Chapter 27.2 has the full table.


| Launcher | What actually determines startup | Evidence status here |
|---|---|---|
| Local interactive terminal | Configured shell and login option | Actual interactive Bash traced |
| Login shell | Login mode plus files that source one another | Actual login Bash traced |
| SSH one-shot | sshd environment, account shell and remote-shell rules | Fixture authentication denied; measured by a real one-shot in the paragraph above |
| tmux | Server/session environment and default-command/default-shell settings | New isolated tmux server measured |
| VS Code terminal | Terminal profile, remote extension and environment inheritance | Not launched; expected configuration-dependent behaviour |
| Cron | Crontab environment and configured shell, commonly `/bin/sh` | Clean control only; no crontab installed |
| systemd service | Explicit executable and unit environment | Actual transient units measured; no shell unless specified |

`TERM` names capabilities, while locale and terminal encoding must agree for UTF-8. `stty` controls the terminal driver. **[expected]** `stty sane` usually restores conventional settings silently; `reset` emits display reinitialization. Neither was applied to the author’s terminal. Use the imported owned-PTY project for deeper experiments.

`script` can allocate a PTY and record a session; our fixture observes tty/size/locale without recording a private session. Transcripts can contain secrets. screen and tmux preserve terminal sessions, not service supervision. zsh/fish have distinct languages and startup files; Bash configuration is not interchangeable.

For persistent dotfiles use [§28b.3](28b_spark_workstation_setup.md) (portable overview): stage, inspect, apply scoped changes and test fresh shells. This course edits none. The imported terminal and mini-shell projects implement these mechanisms in depth.

**Drills:** 29 BASH_ENV, 30 PTYs, 31 persistent cd, 32 locale control.

## L.9 Packages and software

> **Mental model:** `package manager owns files + dependencies + update provenance`.
> Software location, package ownership and command selection are separate questions.
> **Replace:** “If a program runs, I know how it was installed and updated.”
> **One-command proof:** the package probe pairs `dpkg -S /usr/bin/bash` with `ldd /usr/bin/printf`.

APT resolves repository versions and dependencies; dpkg tracks and installs Debian-format packages locally. Repository metadata identifies available versions, while the installed package database records local state. **[expected, not run because this authoring task forbids apt invocations]** `apt list --installed` prints installed package/version entries. We use `dpkg-query` for actual installed versions, `dpkg -L` for owned paths, `dpkg -S` for pathname ownership, `apt-cache policy` for candidates and origins, and `apt-mark showhold` for holds. These are inspection operations; no package transaction occurred.

**[run on the Spark]** Selected complete lines; full command/output: packages.json (local/historical artifact omitted).

```bash
dpkg-query -W bash systemd coreutils openssh-client; dpkg -S /usr/bin/bash; dpkg -L bash | head -8; apt-cache policy bash | head -10; apt-mark showhold; snap list | head -8; ls /etc/apt/sources.list.d; ldd /usr/bin/printf; command -v locate updatedb ncdu iostat pidstat perf sar smartctl zstd
```

```output
bash	5.2.21-2ubuntu4
coreutils	9.4-3ubuntu6.3
openssh-client	1:9.6p1-3ubuntu13.19
systemd	255.4-1ubuntu8.17
bash: /usr/bin/bash
/.
/etc
/etc/bash.bashrc
/etc/skel
/etc/skel/.bash_logout
/etc/skel/.bashrc
/etc/skel/.profile
/usr
bash:
  Installed: 5.2.21-2ubuntu4
  Candidate: 5.2.21-2ubuntu4
  Version table:
	linux-vdso.so.1 (0x0000e93148636000)
	libc.so.6 => /lib/aarch64-linux-gnu/libc.so.6 (0x0000e931483e0000)
	/lib/ld-linux-aarch64.so.1 (0x0000e931485f0000)
/usr/bin/locate
/usr/bin/updatedb
/usr/bin/iostat
/usr/bin/pidstat
/usr/bin/perf
/usr/bin/sar
/usr/sbin/smartctl
/usr/bin/zstd
```

Recorded command status: `0`.

NVIDIA repository definitions are present; filenames alone prove neither current reachability nor trust. Package policy identifies origins; holds explain some update omissions. **[expected]** future authorized installations produce actual transaction/download/configuration logs, whose versions must be recorded then.

Snap has separate packages, revision lifetimes and confinement rules. `snap list` shows installed revisions; `/snap/bin` exposes launchers. The loop devices that L.2's `lsblk -e 7` hides (major number 7 is the loop driver, [kernel device list](https://www.kernel.org/doc/html/latest/admin-guide/devices.html) [from docs]; the unfiltered listing is in disk.json (local/historical artifact omitted)) are consistent with mounted immutable Snap images, not dozens of physical drives. A Snap command and a `/usr/bin` command with similar names may differ in filesystem visibility, dependencies and updates. Use `type -a`, package inventory and version output together.

APT owns distribution Python; the project venv owns research dependencies. Never overwrite system packages with privileged pip. Use the explicit project interpreter in automation and [§28b.6](28b_spark_workstation_setup.md) (portable overview) for the Spark uv/PyTorch recipe.

**[expected, project-dependent, not built here]** an Autotools project may accept `./configure --prefix="$HOME/.local"`, then `make` and `make install`; a CMake project may accept `cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$HOME/.local"`, followed by build/install operations. Their outputs are project-specific configuration and build logs, not a universal success transcript. Inspect the build instructions first: dependencies, generated code and install scripts still execute with your authority. An explicit prefix avoids root but does not make untrusted source safe.

A reviewed static ARM64 binary can live in `~/.local/bin`; check provenance, mode and resolution. Static still means kernel dependencies. Use `ldd` only on trusted executables; static metadata inspection such as `readelf` avoids potentially executing an untrusted program.

`sha256sum -c` verifies bytes against a digest, not an independently trusted publisher. **[expected]** `gpg --verify release.sig release.tar` reports signature validity and possibly trust warnings. Establish the expected signing fingerprint separately; an arbitrary key’s good signature is insufficient. No release was installed.

**Drills:** 33 package owner, 34 checksum, 35 Python ownership, 36 architecture.

## L.10 systemd, services, logs, timers

> **Mental model:** `manager → unit definition → tracked processes + dependencies + resource policy`.
> A service has a lifecycle the manager can observe independently of your terminal.
> **Replace:** “Appending & creates a reliable service.”
> **One-command proof:** run the service fixture below; it observes active state, stops the toy and verifies transient cleanup.

A **unit** is systemd's managed object. Services run workloads; timers activate units on time rules; sockets can activate services on demand; targets group dependencies and synchronization points. System and user managers have different authorities and configuration locations. `systemctl status` summarizes a unit, `list-units` reports loaded runtime units, and `list-unit-files` concerns installed definitions. Enabling a unit arranges future dependency activation; starting it changes current runtime state. One does not imply the other.

Boot targets express dependency/ordering relationships rather than a sequential script. `systemd-analyze` reports systemd startup timing, not readiness of every desktop application. Captured boot and unit observations are in systemd.json (local/historical artifact omitted).

Our authoring shell initially lacked the environment required to reach the existing user bus (the per-user D-Bus message socket through which `systemctl --user` talks to the user manager). A one-command scoped repair supplied `XDG_RUNTIME_DIR=/run/user/1000` and `DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus`; the manager then reported `running`. We did not start a second manager or globally import environment state. Use the current UID on another machine. A nonexistent runtime directory or bus needs a different diagnosis; do not fabricate its socket path.

The [fixture](../code/day0/linux/service_demo.sh) creates real transient user services through `systemd-run --user`, then stops/resets its uniquely named units and checks removal. No persistent unit is installed. It includes a timer and bounded OOM experiment; consult [systemd-run](https://www.freedesktop.org/software/systemd/man/systemd-run.html) and the installed manual for property semantics.

**[run on the Spark]** Exact output: service_demo.json (local/historical artifact omitted).

```bash
bash code/day0/linux/service_demo.sh
```

```output
Running as unit: day0-linux-demo-472456.service; invocation ID: ab4fab10a1f54f45b2dd10e73777e6a0
Environment=COURSE_TOY=hello
ActiveState=active
SubState=running
FragmentPath=/run/user/1000/systemd/transient/day0-linux-demo-472456.service
service stopped
Running timer as unit: day0-linux-demo-472456-path.timer
Will run service as unit: day0-linux-demo-472456-path.service
/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:/snap/bin
Running as unit: day0-linux-demo-472456-oom.service; invocation ID: 11e3be0b24864bff97074b6582b851c9
memory.max=536870912
requesting 768 MiB inside bounded cgroup
Finished with result: oom-kill
Main processes terminated with: code=killed/status=KILL
Service runtime: 125ms
CPU time consumed: 125ms
Memory peak: 512.0M
Memory swap peak: 0B
bounded OOM command status=1
cleanup complete; matching loaded units listed above (none required)
```

Recorded command status: `0`.


A persistent unit has `[Unit]`, `[Service]` and optionally `[Install]` sections. Drill 37 writes a reviewed toy definition into its own workspace, without installing it. `ExecStart=` is an executable and arguments, not automatically a shell command line. `Environment=` adds values; `EnvironmentFile=` reads its specified format. `WorkingDirectory=` makes relative paths intentional. `Restart=on-failure` can restart failed work, but a restart loop does not repair a bad interpreter or missing file. `WantedBy=default.target` in a user unit tells enablement which target should want it; it does not create a dependency until the enable operation arranges it.

`journalctl --user` inspects the user journal view; `-u UNIT` narrows to a unit, `-b` to a boot, `--since` to a time range, and `-p err` to error-priority entries. `-f` follows new records and requires a deliberate stop or timeout in automation. Use the narrowest unit and time range that answers the question, then preserve the relevant records before repeated restarts. Empty output can mean no matching records, insufficient access, rotation or the wrong manager/unit filter. It does not automatically mean no failure occurred.

Timers add declared scheduling, unit identity and journal integration. Calendar and monotonic triggers differ; the fixture uses `--on-active=1s`. Cron has separate shell/environment rules. Neither inherits interactive venv activation automatically. No crontab was installed.

`/var/log` holds text, journal and service-specific logs. **[expected]** protected reads can fail with permission diagnostics. Rotation can rename/compress/remove files while a writer retains an old inode. Inspect retention and reopen behaviour rather than deleting unfamiliar logs.

**Drills:** 37 unit specification, 38 user bus, 39 timer activation, 40 linger.

## L.11 Storage and data

> **Mental model:** `device → partition → filesystem → mount → pathname → open reference`.
> Capacity, allocation and reachable names are distinct quantities.
> **Replace:** “A file's displayed size is exactly the disk space it consumes.”
> **One-command proof:** run `bash code/day0/linux/demo.sh storage`; equal logical sizes occupy different block counts.

A **block device** supplies addressable storage blocks. Partitions divide a device's address range; a filesystem organizes an assigned region. The observed Spark root is ext4 on the large NVMe partition; the EFI partition uses vfat. ext4 and XFS are persistent Linux filesystems with different implementation choices, not interchangeable formatting labels. tmpfs stores file contents through memory and swap accounting; it is not free storage. Docker overlayfs combines lower layers with an upper writable layer and copy-up semantics; host backing-filesystem space and container-visible paths require separate inspection. [Chapter 30](30_containers_and_ngc.md#301-why-dgx-systems-are-container-first) owns container image/layer operations.

**[run on the Spark]** Exact output: demo_storage.json (local/historical artifact omitted).

```bash
bash code/day0/linux/demo.sh storage
```

```output
sparse logical=1048576 blocks=0
allocated logical=1048576 blocks=2048
checkpoint: OK
>f+++++++++ checkpoint
copy equal
source/
source/checkpoint
shard.tar.zst       : 10240 bytes 
```

Recorded command status: `0`.

The sparse file has 1048576 logical bytes and zero allocated blocks; preallocation gives 2048 reported 512-byte blocks. Holes read as zeros without data extents. `truncate` can create holes; `fallocate` reserves extents. Copy/archive options must preserve sparsity deliberately.

**[expected, not executed]** `mount /dev/DEVICE /mnt/POINT` attaches an explicitly identified filesystem and normally prints nothing on success; a wrong device or mountpoint yields a diagnostic. `/etc/fstab` declares persistent mount rules, often using UUIDs rather than unstable device names. External-drive mounting may be mediated by a desktop service and per-user policy. Read the device identity, filesystem and mount state before changing anything. This course never formats, repartitions or mounts a drive.

`dd` copies bytes between named inputs and outputs. Its danger is precision: a reversed `of=` can overwrite a block device or valuable file immediately. No block-device writing exercise belongs on the daily-driver Spark. Use ordinary small owned files for transfer experiments. SMART tools report device health information through supported interfaces; **[expected]** `smartctl -a /dev/nvme0` yields NVMe identity/health fields or an access/support error. No privileged device-health command was run, and a clean health report would not replace backups.

The fixture copies with rsync, compares bytes, archives with tar and compresses/tests with zstd. Rsync trailing slashes change tree semantics. Metadata, ACL and sparse preservation require appropriate options; see [§27b.6](27b_networking_for_ml.md) (portable overview) for remote transfer depth.

Inotify (the kernel's file-change notification interface) watches can exhaust limits; the storage probe in storage.json (local/historical artifact omitted) captured the ceilings `max_user_watches=65536` and `max_user_instances=128`. Diagnose the consumer before changing policy. `swapon --show` found a swap file, not zram. Swap is neither memory planning nor a guarantee of GPU allocation success.

A backup contract includes successful restore of bytes and required metadata. Another directory on the same NVMe does not protect against device loss. Use [§28b.11](28b_spark_workstation_setup.md) (portable overview), then test a small restore into a fresh directory.

**Drills:** 41 sparse allocation, 42 archive roundtrip, 43 df/du, 44 TRIM.

## L.12 Networking and remote, in brief

> **Mental model:** `name → address → route → transport → listener → application → reply`.
> Success at one layer does not prove the next layer or the return path.
> **Replace:** “Ping worked, so my training service is reachable and correct.”
> **One-command proof:** the network probe records an HTTP connection attempt that fails before any HTTP response.

Locate each endpoint by host and namespace. Loopback is namespace-local; a listener binds an address/port. Resolution, routes, transport, authentication and application correctness require separate evidence. Continue through [§27.5](27_linux_and_ssh.md) (portable overview) and [Chapter 27b](27b_networking_for_ml.md) (portable overview).

The following fifteen commands were run in one bounded probe; exact individual stdout is retained in network.json (local/historical artifact omitted). The chapter excerpt below retains the actual beginning and final refusal rather than presenting a universal network configuration.

| Reflexive command | What it answers |
|---|---|
| `ip -br addr` | Which interfaces and local addresses are visible? |
| `ip route show default` | What default routes exist? |
| `ip route get 127.0.0.1` | Which route would this destination use? |
| `ip neigh show` | What neighbour-cache observations exist? |
| `ss -ltnp` | Which TCP listeners and permitted process associations are visible? |
| `ss -s` | What aggregate socket state is present? |
| `resolvectl status` | What system resolver configuration is reported? |
| `getent hosts localhost` | What does the configured NSS lookup return? |
| `hostname -I` | Which host addresses does this utility report? |
| `curl --version` | Which client and protocol features are installed? |
| `ssh -V` | Which SSH client version is actually selected? |
| `ssh -G -F /dev/null localhost` | What client configuration results from this isolated input? |
| `cat /proc/net/dev` | What interface counters are visible in this namespace? |
| `ip -s link show lo` | What link counters and flags exist for loopback? |
| `curl --noproxy '*' --max-time 3 -I http://127.0.0.1:9` | Does this controlled local endpoint produce a transport/HTTP result? |

**[run on the Spark]** Exact output: network.json (local/historical artifact omitted).

```bash
ip -br addr; ip route show default; ip route get 127.0.0.1; ip neigh show | head -2; ss -ltnp | head -6; ss -s; resolvectl status | head -15; getent hosts localhost; hostname -I; curl --version | head -1; ssh -V; ssh -G -F /dev/null localhost 2>/dev/null | awk '$1=="hostname" || $1=="port" || $1=="forwardagent"'; cat /proc/net/dev | head -4; ip -s link show lo | head -8; curl --noproxy '*' --max-time 3 -I http://127.0.0.1:9
```

```output
lo               UNKNOWN        127.0.0.1/8 ::1/128 
enP7s7           UP             192.0.2.11/24 2001:db8::10/128 2001:db8::10/64 2001:db8::10/64 2001:db8::10/64 
wlP9s9           DOWN           
docker0          DOWN           172.17.0.1/16 2001:db8::10/64 
default via 192.0.2.12 dev enP7s7 proto dhcp src 192.0.2.11 metric 100 
local 127.0.0.1 dev lo src 127.0.0.1 uid 1000 
    cache <local> 
192.168.1.192 dev enP7s7 lladdr 02:00:00:00:00:01 REACHABLE 
192.0.2.12 dev enP7s7 lladdr 02:00:00:00:00:01 DELAY 
State  Recv-Q Send-Q Local Address:Port  Peer Address:PortProcess
LISTEN 0      4096         0.0.0.0:22         0.0.0.0:*          
LISTEN 0      4096         0.0.0.0:3142       0.0.0.0:*          
LISTEN 0      4096   127.0.0.53%lo:53         0.0.0.0:*          
LISTEN 0      4096      127.0.0.54:53         0.0.0.0:*          
LISTEN 0      4096       127.0.0.1:631        0.0.0.0:*          
Total: 757
TCP:   113 (estab 74, closed 29, orphaned 0, timewait 29)

Transport Total     IP        IPv6
RAW	  1         0         1        
UDP	  4         3         1        
TCP	  84        14        70       
INET	  89        17        72       
FRAG	  0         0         0        

Global
         Protocols: -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported
  resolv.conf mode: stub

Link 2 (enP7s7)
    Current Scopes: DNS
         Protocols: +DefaultRoute -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported
Current DNS Server: 192.0.2.12
       DNS Servers: 192.0.2.12 2001:db8::10
        DNS Domain: attlocal.net

Link 7 (wlP9s9)
    Current Scopes: none
         Protocols: -DefaultRoute -LLMNR -mDNS -DNSOverTLS DNSSEC=no/unsupported

127.0.0.1       localhost
192.0.2.11 172.17.0.1 2001:db8::10 2001:db8::10 2001:db8::10 
curl 8.5.0 (aarch64-unknown-linux-gnu) libcurl/8.5.0 OpenSSL/3.0.13 zlib/1.3 brotli/1.1.0 zstd/1.5.5 libidn2/2.3.7 libpsl/0.21.2 (+libidn2/2.3.7) libssh/0.10.6/openssl/zlib nghttp2/1.59.0 librtmp/2.3 OpenLDAP/2.6.10
OpenSSH_9.6p1 Ubuntu-3ubuntu13.19, OpenSSL 3.0.13 30 Jan 2024
hostname localhost
port 22
forwardagent no
Inter-|   Receive                                                |  Transmit
 face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed
    lo: 133806824   28835    0    0    0     0          0         0 133806824   28835    0    0    0     0       0          0
enP7s7: 25220954962 17888387    0    0    0     0          0     22079 6829385288 7039356    0    0    0     0       0          0
1: lo: <LOOPBACK,UP,LOWER_UP> mtu 65536 qdisc noqueue state UNKNOWN mode DEFAULT group default qlen 1000
    link/loopback 02:00:00:00:00:01 brd 02:00:00:00:00:01
    RX:  bytes packets errors dropped  missed   mcast           
     133806824   28835      0       0       0       0 
    TX:  bytes packets errors dropped carrier collsns           
     133806824   28835      0       0       0       0 
  % Total    % Received % Xferd  Average Speed   Time    Time     Time  Current
                                 Dload  Upload   Total   Spent    Left  Speed

  0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0
  0     0    0     0    0     0      0      0 --:--:-- --:--:-- --:--:--     0
curl: (7) Failed to connect to 127.0.0.1 port 9 after 0 ms: Couldn't connect to server
```

Recorded command status: `7`.


The last command intentionally targets a locally unused endpoint and returned status 7. This establishes failure to connect in that context, not a DNS incident or an HTTP 404. `--noproxy '*'` keeps proxy environment from changing this local test. Do not generalize the same failure code to an arbitrary remote incident without checking its stderr and context.

User keys authenticate users; host keys authenticate servers. Client `Host` stanzas cannot grant server authorization. Local forwarding listens on the client and connects from the server side; remote forwarding reverses roles. Loopback binding limits exposure. L.5 preserves the authentication failure.

The imported networking curriculum is deeper than this section. Follow units [01 address bits](../prereq/linux/networking/units/01_address_bits_and_prefixes.md), [02 routes and neighbours](../prereq/linux/networking/units/02_frames_neighbors_and_bidirectional_routes.md), [03 socket/stream contracts](../prereq/linux/networking/units/03_sockets_tcp_udp_and_stream_contracts.md), [04 DNS/DHCP/TLS](../prereq/linux/networking/units/04_dns_dhcp_tls_and_application_identity.md), [05 SSH ownership](../prereq/linux/networking/units/05_ssh_forwarding_and_connection_ownership.md), [06 forwarding policy](../prereq/linux/networking/units/06_kernel_forwarding_and_nftables_policy.md), [07 NAT/reply paths](../prereq/linux/networking/units/07_nat_conntrack_and_inverse_reply_paths.md), [08 namespaces](../prereq/linux/networking/units/08_namespaces_links_vlans_and_container_paths.md), [09 MTU/capacity](../prereq/linux/networking/units/09_tunnels_mtu_and_capacity.md) and [10 diagnosis](../prereq/linux/networking/units/10_diagnosis_and_reversible_repair.md). Their worked models are not claims that their future guest-network lab protocols ran on this Spark.

**Drills:** 45 loopback, 46 listeners, 47 forwarding endpoint, 48 refusal.

## L.13 Security baseline

> **Mental model:** `identity + least authority + narrow exposure + recoverable evidence`.
> Security is the ability to control and explain access, including during failure.
> **Replace:** “A firewall or a 600 mode proves the entire workload is safe.”
> **One-command proof:** inspect the permissions probe: Docker-group authority and GPU device access differ despite belonging to the same account.

Use individual accounts, authenticated SSH keys, trustworthy host identity and narrow listener exposure. Shared accounts weaken attribution. Same-UID processes can generally access each other’s data; a project directory is not a security boundary.

**[expected, administrator review only]** an SSH hardening candidate includes `PermitRootLogin no`, `PubkeyAuthentication yes`, `PasswordAuthentication no` and an appropriate keyboard-interactive policy. The effective result depends on included files, `Match` blocks and authentication combinations. `sshd -t` is the syntax check, normally silent on success; `sshd -T` reports effective settings, with connection context needed for conditional rules ([sshd(8)](https://man.openbsd.org/sshd) [from docs]). Preserve a working authenticated session and recovery route before any future change. No sshd configuration was read wholesale, edited or reloaded for this course. [OpenSSH's configuration manual](https://man.openbsd.org/sshd_config) explains the relevant controls.

**[expected, not run]** `ufw status verbose` reports active policy or inactive state; `nft list ruleset` reports kernel rules when authorized. These are different representations and management paths, and Docker can install its own networking rules. Do not infer effective packet handling from one attractive summary. The Ubuntu [firewall documentation](https://ubuntu.com/server/docs/how-to/security/firewalls/) explains UFW's administrative role. A future policy change needs a defined source, destination, port, namespace and reply path plus an explicit recovery plan.

Schedule kernel/driver maintenance around GPU work; no update ran here. Rootful Docker authority and sudo policy deserve explicit review. A single sudo-allowed executable may still offer arbitrary writes or shell escapes, so count actual authority rather than command names.

**[from docs, unverified locally]** fail2ban monitors configured log patterns and applies configured banning actions. It can reduce repeated authentication attempts but is not a substitute for sound SSH authentication, patching or recovery. Different jails, backends and firewall integrations require validation. No fail2ban service or ban was installed or exercised here; consult its [upstream README](https://github.com/fail2ban/fail2ban) and [wiki](https://github.com/fail2ban/fail2ban/wiki) before operational use.

Preserve timestamps, identity and relevant login/process/listener records. Accounting and journal coverage have limits. For credible compromise, stop experimentation, involve the administrator, preserve evidence and plan containment/recovery from a trusted environment. Do not delete speculative matches or treat a clean process list as proof of safety.

**Drills:** 49 private secret fixture, 50 Docker authority, 51 server identity, 52 preserve evidence.

## L.14 Diagnosis: the method

> **Mental model:** `symptom → competing hypotheses → discriminating observation → scoped repair → original retest`.
> Diagnose the mechanism before changing persistent state.
> **Replace:** “Try increasingly broad fixes until the error disappears.”
> **One-command proof:** run `.venv/bin/python code/day0/linux/diagnose.py`; each controlled fault has a paired observation and repair.

Use seven steps, with enough written detail that another engineer can challenge the conclusion.

1. **What changed?** Record time, launcher, software version and last known working context. A remembered working shell is not a baseline until identified.
2. **Reproduce.** Capture exact command, directory, status and stderr. If repeating would be destructive, preserve the first evidence and use an owned analogue.
3. **Isolate.** Separate user/groups, shell mode, environment, PATH and permissions. Change one factor at a time.
4. **Observe.** Choose `strace`, `lsof`, `ss`, metadata or `journalctl` to separate specific hypotheses. More output is not automatically better evidence.
5. **Hypothesize.** State a mechanism and a prediction that could fail. “Linux is broken” does not predict a discriminating result.
6. **Fix.** Change the smallest authorized state. Preserve the previous configuration and a recovery route when persistence is involved.
7. **Verify.** Repeat the original operation through the original launcher, check relevant denied cases and confirm cleanup. A successful substitute may only narrow the failure.

**Case 1: a user service command cannot reach its manager.** The original host CLI command `systemctl --user is-system-running` returned `Failed to connect to bus: No medium found`. Hypotheses included a stopped manager and missing runtime environment. We observed the existing `/run/user/1000/bus` socket, then supplied the matching runtime and bus variables only to the inspection command. It returned `running`, and the later service fixture successfully created a unit. This identifies missing connection context as sufficient to explain the original failure. It does not prove all user services are healthy or repair the separate `Linger=no` lifetime policy. Logging the user out to provoke that policy would be inappropriate here.

**Case 2: `nvcc` lookup differs between launchers.** An old course snapshot said nvcc was missing. The author's current shell's `type -a nvcc` found `/usr/local/cuda/bin/nvcc`; its version command worked. The clean `/usr/bin:/bin` control could not find it, and the real user timer's path omitted CUDA. Thus tool installation and launcher PATH are distinct. A service needing nvcc should use a deliberate toolkit path or explicit environment. The requested localhost SSH test first failed host-key verification, then authentication after we supplied the verified local public host key. Its PATH is **unverified**: we cannot claim the SSH shell has the same missing-CUDA fault. Preserve that distinction in your incident notes.

**Case 3: a cron-like command cannot find Python.** This controlled reproduction launches `/bin/sh` with `/usr/bin:/bin` and asks for `python`, which is absent. The command fails with status 127. The paired repair uses the repository's absolute interpreter path in an empty environment and prints a success marker. This demonstrates executable resolution, not a broken Python installation. A real cron incident still requires the actual crontab, identity, directory and logs; this course neither installs nor claims an executed cron job. The lesson is to encode the project interpreter rather than rely on interactive activation.

**Case 4: a checkpoint path returns permission denied.** The fixture creates an owned file containing `weights`, sets mode 000, and captures the denied read. Restoring exactly 600 makes the same read succeed. This is a real permission failure on this box, used as a controlled analogue of a bind-mounted checkpoint. A real container case additionally requires host numeric owner/group, container effective UID/GID, ancestor traversal, mount mode and possible ID mapping. No container was launched, and no root-owned checkpoint was changed. [§30.9](30_containers_and_ngc.md#309-the-file-ownership-gotcha-and---user) supplies that context; do not substitute `chmod -R 777` for it.

**Case 5: space survives pathname deletion.** The fixture writes a small file, holds it open and unlinks its last pathname. `fstat` still reports its logical bytes through the held descriptor while link count is zero; `lsof +L1` identifies the deleted reference. Closing that owned descriptor releases the reference. This proves one mechanism by which `df` can report allocated space that a normal `du` tree walk cannot reach. We did **not** fill the real disk. Other explanations include permission gaps, different mount scope, reserved blocks, metadata and files hidden beneath mounts. Never signal unrelated writers based on this toy alone.

**[run on the Spark]** Exact output: diagnosis.json (local/historical artifact omitted).

```bash
.venv/bin/python code/day0/linux/diagnose.py
```

```output
CASE cron-like PATH (controlled)
/bin/sh: 1: python: not found
status=127
explicit project interpreter works
status=0
CASE mode denial (owned analogue of bind mount permission failure)
/bin/cat: /home/learner/file.transformer/runs/day0_linux/diagnose-upyexxzd/model: Permission denied
status=1
weights
status=0
CASE deleted open file (controlled, not a full disk)
pathname exists=False held links=0 held bytes=1048576
fd target=/home/learner/file.transformer/runs/day0_linux/diagnose-upyexxzd/unlinked (deleted)
lsof: WARNING: can't stat() tracefs file system /sys/kernel/debug/tracing
      Output information may be incomplete.
lsof: WARNING: can't stat() nsfs file system /run/docker/netns/default
      Output information may be incomplete.
lsof: WARNING: can't stat() fuse.gvfsd-fuse file system /run/user/130/gvfs
      Output information may be incomplete.
lsof: WARNING: can't stat() fuse.portal file system /run/user/130/doc
      Output information may be incomplete.
p479971
n/home/learner/file.transformer/runs/day0_linux/diagnose-upyexxzd/unlinked (deleted)
status=0
descriptor closed; no owned pathname remains
```

Recorded command status: `0`.

Label incidents, controlled reproductions and untested hypotheses separately. The imported [diagnosis unit](../prereq/linux/networking/units/10_diagnosis_and_reversible_repair.md) expands return-path evidence and reversible repair; drills 53–56 adapt that discipline locally.

**Drills:** 53 minimal environment repair, 54 permission repair, 55 absent evidence, 56 original-context verification.

## L.15 Performance tools

> **Mental model:** `work completed / elapsed time`, explained by CPU, memory, I/O and wait evidence.
> Utilization is a clue about resource activity, not a direct measure of useful throughput.
> **Replace:** “A busy GPU or a high load average proves the bottleneck.”
> **One-command proof:** the performance probe samples vmstat and PSI (pressure stall information, defined below) while the locked GPU telemetry records a mostly idle device.

Choose a useful-work metric: batches/second, tokens/second or fixed-shard load time. Hold inputs and cache assumptions stable, then measure suspected resources during bounded representative work. Utilization alone cannot distinguish startup, waiting and productive computation.

`vmstat 1 3` reports an initial summary followed by interval samples. Its runnable queue, blocked tasks, memory, swap, block I/O and CPU columns support hypotheses; do not compare the first since-boot-style summary directly with a one-second workload interval. `iostat -xz` adds device-level extended I/O statistics, if sysstat is installed. `pidstat` attributes CPU and related activity to processes over intervals. `top -H` reveals whether one worker thread is hot while the others wait. The full read-only output is in performance.json (local/historical artifact omitted).

**[run on the Spark]** Selected complete lines; full command/output: performance.json (local/historical artifact omitted).

```bash
vmstat 1 3; top -b -H -n 1 -p $$ | head -12; for p in /proc/pressure/*; do printf '%s\n' "$p"; cat "$p"; done; iostat -xz 1 2; pidstat -p $$ 1 1
```

```output
procs -----------memory---------- ---swap-- -----io---- -system-- -------cpu-------
 r  b   swpd   free   buff  cache   si   so    bi    bo   in   cs us sy id wa st gu
 4  0 185604 104701840 381464 16862360  261  732  2154  4760 2479    0  2  0 97  0  0  0
 0  0 185604 104910968 381464 16863788    0    0     0     4 3794 1924  4  1 96  0  0  0
 0  0 185604 104910712 381464 16863804    0    0     0     0 1284  529  0  0 100  0  0  0
top - 14:03:48 up  5:47,  3 users,  load average: 0.79, 0.49, 0.43
Threads:   1 total,   0 running,   1 sleeping,   0 stopped,   0 zombie
%Cpu(s):  0.0 us,  0.5 sy,  0.0 ni, 99.5 id,  0.0 wa,  0.0 hi,  0.0 si,  0.0 st 
MiB Mem : 124608.2 total, 102451.4 free,   6681.1 used,  16841.1 buff/cache     
MiB Swap:  16384.0 total,  16202.7 free,    181.3 used. 117927.1 avail Mem 

    PID USER      PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
/proc/pressure/cpu
some avg10=0.00 avg60=0.04 avg300=0.05 total=15774874
full avg10=0.00 avg60=0.00 avg300=0.00 total=0
/proc/pressure/io
some avg10=1.77 avg60=0.42 avg300=0.11 total=86098787
full avg10=1.77 avg60=0.42 avg300=0.11 total=85571834
/proc/pressure/memory
some avg10=0.00 avg60=0.00 avg300=0.00 total=22984135
full avg10=0.00 avg60=0.00 avg300=0.00 total=22896266
```

Recorded command status: `0`.


**Load average** is an exponentially smoothed measure including runnable work and tasks in uninterruptible sleep on Linux ([proc_loadavg(5)](https://man7.org/linux/man-pages/man5/proc_loadavg.5.html) [from docs]). It is not a CPU percentage. Compare it with usable CPU capacity, affinity and cgroup quotas, then inspect task states. A high load with low CPU use can be consistent with I/O waits. The Spark's heterogeneous cores also make a crude “load divided by core count” heuristic incomplete.

**Pressure Stall Information**, or PSI, records time tasks lose because resources are unavailable. `/proc/pressure/cpu`, `memory` and `io` expose averages over 10, 60 and 300 seconds and cumulative totals in microseconds; `some` means at least some tasks stalled, `full` means all non-idle tasks stalled at once ([kernel PSI documentation](https://www.kernel.org/doc/html/latest/accounting/psi.html) [from docs]). A memory-pressure increase can indicate reclaim or contention even before a process is killed. Correlate time windows and throughput; a host-wide PSI value does not identify the guilty dataloader. A cgroup-specific view can narrow attribution where available.

**[run on the Spark]** Exact output: gpu.json (local/historical artifact omitted).

```bash
flock -w 10 /home/learner/file.transformer/.gpu.lock timeout 300 nvidia-smi dmon -c 1
```

```output
# gpu    pwr  gtemp  mtemp     sm    mem    enc    dec    jpg    ofa   mclk   pclk 
# Idx      W      C      C      %      %      %      %      %      %    MHz    MHz 
    0      5     37      -      0      0      0      0      0      0      -    214 
```

Recorded command status: `0`.

GPU telemetry used the required lock and timeout, without a compute workload. Unsupported fields are `-`, not zeros. This idle snapshot cannot diagnose a hypothetical training bottleneck.

A slow dataloader can show high CPU with idle GPU (decoding or transforms), heavy device reads (storage), memory pressure (too many workers/prefetch buffers), low activity everywhere (synchronization or remote waits), or an intermittently starved GPU (uneven batch delivery). Each is a hypothesis. Measure batch-ready latency and training-step latency separately, change one factor, and compare useful throughput. [Chapter 32](32_profiling_and_optimization.md) provides the GPU profiling methodology and bounded benchmark context.

**[expected, not profiled here]** `perf stat -- COMMAND` reports hardware/software event statistics where kernel policy and hardware support allow, otherwise an access or event-support diagnostic. `sar` reads periodic system activity when collection is configured; an installed binary alone does not mean historical records exist. Neither command was used to claim a workload speedup. No performance claim in this course depends on speculative peak hardware figures.

**Drills:** 57 allowed CPUs, 58 load interpretation, 59 PSI, 60 bottleneck evidence.

## L.16 The drill set and the mastery ladder

> **Mental model:** `task contract → learner artifact → independent check → explanation → transfer`.
> A checker can reject a wrong artifact; it cannot prove you understand the mechanism.
> **Replace:** “Reading solutions and seeing green checks completes mastery.”
> **One-command proof:** reference-solution replay below executes all sixty contracts and reports 60/60.

The [catalog](../code/day0/linux/drills/catalog.json) defines sixty tasks, levels, section mappings, solution commands, checker predicates and provenance. The runner prints a task and initializes its numbered workspace without overwriting existing answers. `--solution` prints the reference commands without executing them. `--check` checks the existing workspace without secretly solving the exercise. Workspaces stay under `work/day0/linux/` (default `work/day0/linux/practice/NN`); an outside override or a symlink numbered workspace is rejected. The recorded outputs in this course show `runs/day0_linux/…` paths because the author's run predates the move of reader work to `work/`; your paths start with `work/day0/linux/`. For existing workstation command patterns also inspect the §28b command record (local/historical artifact omitted). These trusted scripts are not hostile-code containment.

**[run on the Spark]** Exact output: drill_usage.json (local/historical artifact omitted).

```bash
bash code/day0/linux/drills/drill.sh 1; bash code/day0/linux/drills/drill.sh 1 --solution
```

```output
Drill 01: Kernel identity (level 1, L.1)
Use uname to record the running kernel name. Write the answer, one line, to answer.
Workspace: /home/learner/file.transformer/runs/day0_linux/practice/01
Provenance: original
printf '%s\n' Linux > answer
```

Recorded command status: `0`.

Enter the printed workspace, perform the task and invoke the absolute runner with `--check`. Solutions assume fresh workspaces; repeated creations may fail. Use another allowed `LINUX_DRILL_ROOT` for replays. One-line-answer tasks test predictions, not full mastery; explain mechanisms and changed conditions aloud.

**[run on the Spark]** Exact output: checks.json (local/historical artifact omitted).

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/linux/check_all.py | tail -4
```

```output
PASS 58: Load interpretation
PASS 59: Pressure interpretation
PASS 60: Optimization evidence
60/60
```

Recorded command status: `0`.

This verifies reference solutions, not learner mastery. Tests reject empty workspaces, accept solutions, then reject corrupted answers or removed artifacts. They also check shell syntax, invalid inputs and health-report execution. Some tasks verify artifacts rather than the exact command typed; explanation remains a separate gate.

| Level and proof drills | You can now demonstrate | Additional closed-book gate |
|---|---|---|
| 1: 01–12 | Layers, names, links and permissions | Explain unlink versus write and predict a changed mode |
| 2: 13–24 | Identity, resolution and environment construction | Reproduce one command under a different launcher |
| 3: 25–36 | Lifetimes, terminal/startup boundaries and package provenance | Diagnose a failed launch without reinstalling |
| 4: 37–48 | Service definitions, storage and endpoint ownership | Draw the path from timer to interpreter to data |
| 5: 49–60 | Authority, repair evidence and performance hypotheses | Defend a diagnosis with alternatives and limitations |

After the closed-book gates, take the [imported assessment](../prereq/linux/assessments/01_bash.md) and shell/terminal projects. Their contracts exceed these small checks. Read historical receipt protocols before replaying against a changed runtime.

| Week | Approximately five hours | Concrete evidence to keep |
|---|---|---|
| 1 | L.1–L.4; drills 01–16; revisit the primer as needed | Filesystem drawing, permission puzzle answers, first log |
| 2 | L.5–L.8; drills 17–32; imported descriptor reading | PATH table, startup traces, zombie/reaping explanation |
| 3 | L.9–L.12; drills 33–48; imported networking route | Unit specification, storage restore, endpoint diagram |
| 4 | L.13–L.17; drills 49–60; closed-book retries | Health report, diagnosis write-up, critique response |

Spread practice across sessions and revisit older drills without solutions. Change one condition: traversal permission, environment, retained pipe writer or PATH order. Predict, retain evidence and restore owned fixtures. Use imported synchronization protocols rather than sleep-based success tests.

### 🔬 Do: an experiment, end to end

**Hypothesis:** launch context changes command resolution because it constructs a different environment. **Prediction:** CUDA will appear in an interactive shell and be absent from at least one managed context. Write your own prediction first; the current host may change. Add a second, numeric one: how many PATH entries the login context has, and how many of them are duplicates.

**Research move: an observational comparison with a repeat.** Nothing here is random, so no seed is needed, but "deterministic" is itself a claim to test: run the comparison twice and check whether every context prints the same PATH. A difference between two identical runs means some context depends on state you did not control.

**Design:** compare an inherited noninteractive shell, actual login Bash, actual interactive non-login Bash, a new private tmux server and an actual user timer. Keep host, account and installed toolkit fixed. The empty-environment shell is a deliberately constrained control; SSH is an additional attempted context with an explicit failed-authentication result.

**Metric:** per context, the number of PATH entries, the number of duplicate entries, and whether `/usr/local/cuda/bin` is on PATH.

**Variance source (the error bar):** the run-to-run difference between two runs of the same script (expected to be zero; any nonzero difference is a finding).

**[run on the Spark]** Run the service fixture first, because it creates the timer observation; then (a few seconds). `2>&1` keeps the failed SSH attempt's message in the file. Without it the `ssh localhost:` label and the tmux line share one line, and the metric script loses the tmux context:

```bash
mkdir -p work/day0/linux_mastery
for i in 1 2; do bash code/day0/linux/path_contexts.sh 2>&1 | tee work/day0/linux_mastery/contexts_run$i.txt; done
diff work/day0/linux_mastery/contexts_run1.txt work/day0/linux_mastery/contexts_run2.txt && echo "runs identical"
.venv/bin/python - work/day0/linux_mastery/contexts_run1.txt <<'EOF' | tee work/day0/linux_mastery/path_metrics.txt
import re, sys
for line in open(sys.argv[1]):
    m = re.match(r"([a-z ()-]+?): (/\S*)$", line.strip())
    if m:
        parts = m[2].split(":")
        print(f"{m[1]:<45} entries={len(parts):>2} duplicates={len(parts) - len(set(parts)):>2} "
              f"cuda_on_path={'/usr/local/cuda/bin' in parts}")
    elif line.strip():
        print(f"{line.strip()[:45]:<45} (no PATH: a result category, not an empty PATH)")
EOF
```

<details><summary>Author's reference output (open after you have written your predictions and run yours)</summary>

One run on the Spark **[run on the Spark]**. Exact output: contexts.json (local/historical artifact omitted).

```output
noninteractive inherited: /home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/home/learner/.cargo/bin:/usr/local/cuda/bin:/opt/bin/:/home/learner/.codex/tmp/arg0/codex-arg05d75Cv:/home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:/home/learner/ngc-cli/ngc-cli:/home/learner/ngc-cli
login: /usr/local/cuda/bin:/opt/bin/:/home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/home/learner/.cargo/bin:/usr/local/cuda/bin:/opt/bin/:/home/learner/.codex/tmp/arg0/codex-arg05d75Cv:/home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:/home/learner/ngc-cli/ngc-cli:/home/learner/ngc-cli:/home/learner/ngc-cli/ngc-cli:/home/learner/ngc-cli
interactive nonlogin: /home/learner/.local/bin:/home/learner/.azure-functions:/home/learner/.local/share/nvim/mason/bin:/home/learner/.local/bin:/home/learner/.nvm/versions/node/v24.14.1/bin:/home/learner/.local/bin:/home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/home/learner/.cargo/bin:/usr/local/cuda/bin:/opt/bin/:/home/learner/.codex/tmp/arg0/codex-arg05d75Cv:/home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:/home/learner/ngc-cli/ngc-cli:/home/learner/ngc-cli
ssh localhost: No ED25519 host key is known for localhost and you have requested strict checking.
Host key verification failed.
new private tmux: /home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/home/learner/.cargo/bin:/usr/local/cuda/bin:/opt/bin/:/home/learner/.codex/tmp/arg0/codex-arg05d75Cv:/home/learner/.codex/packages/standalone/releases/0.160.1-aarch64-unknown-linux-musl/codex-path:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:/home/learner/ngc-cli/ngc-cli:/home/learner/ngc-cli
cron-like clean control (not actual cron): /usr/bin:/bin
actual user timer: /usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/games:/usr/local/games:/snap/bin:/snap/bin
```

Recorded command status: `0`. The metric script applied to that transcript **[run here]** (a recomputation, not a new Spark run):

```text
noninteractive inherited                      entries=17 duplicates= 1 cuda_on_path=True
login                                         entries=21 duplicates= 5 cuda_on_path=True
interactive nonlogin                          entries=23 duplicates= 3 cuda_on_path=True
ssh localhost: No ED25519 host key is known f (no PATH: a result category, not an empty PATH)
Host key verification failed.                 (no PATH: a result category, not an empty PATH)
new private tmux                              entries=17 duplicates= 1 cuda_on_path=True
cron-like clean control (not actual cron)     entries= 2 duplicates= 0 cuda_on_path=False
actual user timer                             entries=10 duplicates= 1 cuda_on_path=False
```

The author's inherited PATH contains a per-session temporary directory (`…/tmp/arg0/codex-arg05d75Cv`) from the tool that launched it: a run from a different terminal would differ there. The new two-run comparison is pasted below.

</details>

The tmux server uses a repository-owned socket and is stopped on exit; no personal tmux session is attached or modified. Copy a table with columns context, entries, duplicates, CUDA discoverability, status and limitation into your log. Missing SSH evidence is a result category, not an empty PATH. Identify which mechanism could introduce each added path.

**What would change your mind:** an unexpected login PATH would falsify that context's prediction. Two runs that differ mean some context inherits uncontrolled state; find which line changed before interpreting any other difference.

**What this does not show:** absolute `nvcc` success bypasses PATH; equal PATH strings do not prove equal functions, credentials, namespaces or files. Keep these limitations beside your results.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.0000 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
day0-path-repeat (exit 0):
runs identical
run 1
noninteractive inherited entries=21 duplicates=5 cuda_on_path=True
login entries=25 duplicates=9 cuda_on_path=True
interactive nonlogin entries=27 duplicates=7 cuda_on_path=True
cron-like clean control (not actual cron) entries=2 duplicates=0 cuda_on_path=False
actual user timer entries=10 duplicates=1 cuda_on_path=False
run 2
noninteractive inherited entries=21 duplicates=5 cuda_on_path=True
login entries=25 duplicates=9 cuda_on_path=True
interactive nonlogin entries=27 duplicates=7 cuda_on_path=True
cron-like clean control (not actual cron) entries=2 duplicates=0 cuda_on_path=False
actual user timer entries=10 duplicates=1 cuda_on_path=False
contexts_run1: parsed new private tmux entries=21 duplicates=5 cuda_on_path=True; SSH has no PATH result
contexts_run2: parsed new private tmux entries=21 duplicates=5 cuda_on_path=True; SSH has no PATH result
contexts_run1.stderr (verbatim):
No ED25519 host key is known for localhost and you have requested strict checking.
Host key verification failed.
contexts_run2.stderr (verbatim):
No ED25519 host key is known for localhost and you have requested strict checking.
Host key verification failed.
```

### 🛠 Build: the artefact

Keep the drill runner, your practice artifacts and [linux_report.sh](../code/day0/linux/linux_report.sh). The report prints a compact host/kernel identity, memory, filesystem space, cgroup, limits, executable locations, PSI, user-manager state and listener count. It avoids credentials, arbitrary process command lines and GPU access. “Done” means it executes successfully and you can explain every line, including why its user-manager result may differ between launcher contexts.

**[run on the Spark]** Exact output: health.json (local/historical artifact omitted).

```bash
bash code/day0/linux/linux_report.sh
```

```output
LINUX HEALTH 2026-10-06T19:04:50Z
host=example-gpu-host kernel=7.0.0-1019-nvidia arch=aarch64
identity: uid=1000(learner) gid=1000(learner) groups=1000(learner),4(adm),27(sudo),29(audio),30(dip),46(plugdev),100(users),122(lpadmin),988(docker)
PID1: systemd
 14:04:50 up  5:48,  3 users,  load average: 0.68, 0.51, 0.44
               total        used        free      shared  buff/cache   available
Mem:           121Gi       6.9Gi        99Gi       245Mi        16Gi       114Gi
Swap:           15Gi       179Mi        15Gi
Mounted on  Size  Used Avail Use%
/           3.7T  384G  3.2T  11%
cgroup: 0::/user.slice/user-1000.slice/session-1499.scope
fd soft/hard: 500000/500000
python3: /usr/bin/python3
nvcc: /usr/local/cuda/bin/nvcc
cpu PSI: some avg10=0.00 avg60=0.01 avg300=0.03 total=15848629
memory PSI: some avg10=0.00 avg60=0.00 avg300=0.00 total=22984135
io PSI: some avg10=0.48 avg60=0.29 avg300=0.12 total=86292624
user manager: running
listeners: 10
```

Recorded command status: `0`.

Keep this chapter’s result table and portfolio entry under `work/day0/linux/`; the research log entry goes in your Day 0 log (📓 below). The health report is triage, not a security audit or proof that training fits in memory.

### 🗣 Speak: explain it out loud

Give a two-minute explanation of “everything is a file.” **Claim:** Linux unifies many resources through descriptors and operations. **Why:** this allows composition and inheritance. **Evidence:** describe the real `/dev/null` trace and the held-open deleted file. **Caveat:** sockets may lack pathnames, devices may reject seeking, and ordinary memory loads are not syscalls. On a whiteboard draw two hard-link directory entries, one inode, an open descriptor and the state after one name is removed. Then explain which object an unlink changes.

Write a roughly 150-word abstract of your measured PATH experiment: question, contexts, observations, failed SSH attempt, interpretation and one limitation. Do not claim all shells or services behave like this machine. Senior-researcher questions: **“Why not export the entire shell environment into systemd?”** *That hides dependencies and can copy secrets; explicit required settings are easier to test.* **“What would falsify your PATH explanation?”** *The same failed command with verified identical resolution but different permissions or runtime dependencies.* **“Does 60/60 establish mastery?”** *It establishes reference artifacts satisfy finite checks; transfer and independent explanation require further evidence.*

### 📓 Act: the researcher's log

Append an entry to your Day 0 log, `work/day0/log.md` on the laptop, in the [research-log template](../code/research/research_log_template.md); bring the Spark files home with `rsync -ai learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/from-spark/`. Add execution surface, relevant source paths and the command status. Record the immediate `/proc` count and why it differs from your descriptor count. Record five successful PATH contexts separately from the SSH attempt.

```text
### Day 0: Linux mastery, PATH by launch context
Date (with timezone), execution surface:
Question: does launch context change PATH and CUDA discoverability, and is the observation repeatable?
Prediction (written before running): CUDA absent from ____ ; login entries ____ , duplicates ____ ; /proc/$$ entries ____
Result: per-context entries / duplicates / cuda ____ ; runs identical: ____ ; /proc count ____ vs descriptors ____ ; raw: work/day0/from-spark/linux_mastery/
Surprise:
Prediction score (hit = CUDA contexts right and counts within 2; near = one of the two; miss = neither): ____
Next (one narrow observation, e.g. which startup file adds each duplicate):
Critique and my response:
```

Score the prediction as hit, near or miss against what you wrote first, and explain why; a wrong prediction with a sound update is progress.

Open questions: How do duplicate descriptors share offsets? Follow the [descriptor lesson](../prereq/linux/lessons/07_descriptors/015_descriptor_references_and_exec_inheritance.md). How does a shell safely manage foreground groups? Follow the [job-control lesson](../prereq/linux/lessons/08_job_control/016_process_groups_sessions_and_terminal_ownership.md). Which dataloader resource limits throughput? Continue to [Chapter 32](32_profiling_and_optimization.md). What evidence makes a public reproduction credible? Continue to [Chapter 49](49_reproducing_papers.md).

**Submit for critique:** save your 🗣 abstract as `work/day0/linux_mastery/abstract.md`, then render the prompt and paste it into Claude or Codex, asking for review against [the rubric](../code/research/rubric.md):

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: Linux mastery/,$p' work/day0/log.md)" \
  ABSTRACT=work/day0/linux_mastery/abstract.md \
  RESULTS=work/day0/from-spark/linux_mastery/path_metrics.txt \
  RAW=work/day0/from-spark/linux_mastery/contexts_run1.txt > work/day0/linux_mastery_critique_prompt.txt
```

Record the critique and your response: agree, disagree with evidence, next step. Keep the reviewer from replacing missing measurements with plausible prose. Rerun the narrow failed observation if the critique identifies an actual gap.

**Done when** this prints `ok` on the laptop (it fails on a fresh clone):

```bash
test -s work/day0/from-spark/linux_mastery/contexts_run2.txt \
  && test -s work/day0/linux_mastery_critique_prompt.txt \
  && sed -n '/^### Day 0: Linux mastery/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

**Drills to revisit:** 07 framing, 26 terminal control, 53 repair, 60 inference limits. Explain changed conditions before checking again.

## L.17 Troubleshooting index and ✅ Check yourself

> **Mental model:** `symptom → narrow first observation → section with mechanism`.
> An index chooses the next observation; it does not prescribe an automatic repair.
> **Replace:** “The same error text always has the same cause.”
> **One-command proof:** run `bash code/day0/linux/linux_report.sh`; locate the relevant subsystem before collecting more data.

| Symptom | First discriminating observation | Return to |
|---|---|---|
| Command not found | `type -a`, actual PATH and executable existence | L.5 |
| Different Python in service | Absolute interpreter and unit environment | L.5–6 |
| CUDA command absent | Toolkit path versus launcher PATH | L.5, L.14 |
| Variable missing in child | Export state and child launch context | L.6 |
| Old variable in tmux | Server/session environment versus new shell | L.6, L.8 |
| `.profile` edits ignored | Earlier `.bash_profile` and login mode | L.8 |
| Directory lists but child denied | Ancestor search bits | L.3 |
| File writable but unlink denied | Parent mode and sticky restrictions | L.3 |
| Group change appears ineffective | Current process supplementary groups | L.4 |
| ACL entry seems ignored | Effective ACL mask | L.3 |
| Container checkpoint denied | Numeric host/container IDs and mount mode | L.3, §30.9 |
| SSH key rejected | Client key modes, server StrictModes/authentication log | L.3, §27.5 |
| SSH host verification failed | Expected server key and selected known-hosts input | L.5, L.12 |
| User bus unreachable | Runtime directory, bus socket and scoped environment | L.10, L.14 |
| Service ends after logout | Manager lifetime, other sessions and Linger | L.4, L.10 |
| Timer invokes wrong directory | WorkingDirectory and absolute paths | L.10 |
| No journal records | Unit, manager, time range, access and retention | L.10 |
| Process remains zombie | Parent's wait/collection behaviour | L.7 |
| SIGKILL appears ineffective | State D and kernel wait, verified current identity | L.7 |
| Too many open files | Per-process soft/hard limits and descriptors | L.7 |
| High load, little CPU | Runnable versus uninterruptible tasks and I/O | L.15 |
| Process killed without traceback | Cgroup result/events and authorized OOM logs | L.7, L.10 |
| Disk full, small du | Mount scope, permissions, inodes and deleted-open files | L.2, L.14 |
| Checksum mismatch | Correct artifact/digest pairing and complete transfer | L.9, L.11 |
| GPU idle during slow training | Batch-ready timing, CPU/I/O/PSI and synchronization | L.15, Chapter 32 |

### ✅ Check yourself

1. **What is the distinction between Linux and Ubuntu?** *Linux is the kernel; Ubuntu supplies an integrated distribution of kernel, userland, package management and policy. DGX OS adds NVIDIA's platform integration.*
2. **Why can deleting one hard-link name leave the bytes accessible?** *Another directory entry or open reference still refers to the object; removing a name is not erasing every reference.*
3. **Why does directory execute permission matter to reading a file?** *Path traversal requires search permission on each ancestor; final-file read permission is only one part of the check.*
4. **Why can a variable appear in Bash but not in Python?** *It may not be exported into the executed child's environment, or Python may have a different launcher/parent.*
5. **Why can `which` disagree with the shell?** *An external PATH search does not fully represent current aliases, functions, reserved-word parsing and builtins; use shell-aware inspection.*
6. **Why does killing a zombie not solve it?** *The child already terminated. Its parent or appropriate reaper must collect the retained exit status.*
7. **Why did the confined allocation fail despite ample host RAM?** *The verified cgroup hard limit restricted that workload independently of the host's total available memory.*
8. **What must follow a proposed diagnosis fix?** *Repeat the original failing operation in its original context, verify the predicted result and relevant boundaries, then retain evidence and clean up owned fixtures.*

**Final retrieval drills:** 11 unlink authority, 24 environment limits, 55 missing evidence, 58 load. Answer without the chapter, then explain one counterexample to each tempting misconception.

## Sources

Accessed 2026-12-08. For the tools installed on the laptop, the local manual pages are the primary source and were read for each option named in this course: bash(1), find(1), xargs(1), lsblk(8), timeout(1), nice(1), free(1), top(1), uptime(1), vmstat(8), pgrep(1), killall(1), ss(8), lsof(8), chattr(1), flock(2), loginctl(1), systemd-run(1), systemd.resource-control(5). The fixtures in L.2, L.3, L.5, L.6, L.7, L.11, L.14 and L.16 were rerun on the laptop on the same date.

**Primary sources**

1. Bash Reference Manual, GNU: "Bash Startup Files", <https://www.gnu.org/software/bash/manual/html_node/Bash-Startup-Files.html>, and "Command Search and Execution", <https://www.gnu.org/software/bash/manual/html_node/Command-Search-and-Execution.html>. L.5 (functions, then builtins, then the hash table and PATH; status 127), L.8 (startup-file table), L.14 case 3.
2. hier(7), Linux man-pages project, <https://man7.org/linux/man-pages/man7/hier.7.html>. L.2 directory table. The Filesystem Hierarchy Standard 3.0 itself (Linux Foundation, refspecs.linuxfoundation.org) refused the automated fetch and was not read.
3. inode(7), <https://man7.org/linux/man-pages/man7/inode.7.html>. Inode numbers are unique only within a filesystem; `mtime` and `ctime`; `st_blocks` in 512-byte units. L.2, L.11.
4. path_resolution(7), <https://man7.org/linux/man-pages/man7/path_resolution.7.html>. Search permission on each directory; one class of permission bits applies. L.3.
5. execve(2), <https://man7.org/linux/man-pages/man2/execve.2.html>. Set-user-ID and set-group-ID bits are ignored on scripts. L.3.
6. capabilities(7), <https://man7.org/linux/man-pages/man7/capabilities.7.html>. Superuser privilege divided into units; `CAP_NET_RAW`. L.3.
7. "Linux post-installation steps for Docker Engine", Docker documentation, <https://docs.docker.com/engine/install/linux-postinstall/>: "The docker group grants root-level privileges to the user." L.3, L.13.
8. XDG Base Directory Specification, freedesktop.org, <https://specifications.freedesktop.org/basedir/latest/>. L.4.
9. proc_pid_environ(5), <https://man7.org/linux/man-pages/man5/proc_pid_environ.5.html>. Initial environment, NUL-separated, later changes not reflected. L.6.
10. signal(7), <https://man7.org/linux/man-pages/man7/signal.7.html>. SIGKILL and SIGSTOP cannot be caught, blocked or ignored. L.7.
11. fork(2), <https://man7.org/linux/man-pages/man2/fork.2.html>, and pipe(7), <https://man7.org/linux/man-pages/man7/pipe.7.html>. Inherited descriptors, end of file. L.1, L.6, L.7.
12. Control Group v2, Linux kernel documentation, <https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html>, and cgroups(7), <https://man7.org/linux/man-pages/man7/cgroups.7.html>. `memory.max` hard limit and in-cgroup OOM kill; `memory.swap.max`. L.7, L.10.
13. systemd-run(1), systemd project, <https://www.freedesktop.org/software/systemd/man/latest/systemd-run.html>. Transient units, `--user`, `--on-active`, `--collect`. L.10.
14. Linux allocated devices, Linux kernel documentation, <https://www.kernel.org/doc/html/latest/admin-guide/devices.html>. Block major 7 is the loopback driver. L.9.
15. proc_loadavg(5), <https://man7.org/linux/man-pages/man5/proc_loadavg.5.html>, and "PSI - Pressure Stall Information", Linux kernel documentation, <https://www.kernel.org/doc/html/latest/accounting/psi.html>. L.15.
16. sshd(8) and sshd_config(5), OpenBSD manual pages, <https://man.openbsd.org/sshd> and <https://man.openbsd.org/sshd_config>. `-t`, `-T`, `PermitRootLogin`, `PasswordAuthentication`, `PubkeyAuthentication`, `StrictModes`, `AcceptEnv`. L.3, L.6, L.13.
17. "Firewall", Ubuntu Server documentation, <https://ubuntu.com/server/docs/how-to/security/firewalls/>: ufw is a host-based firewall front end and "is initially disabled". L.13.
18. Fail2Ban README, <https://github.com/fail2ban/fail2ban>: it "scans log files … and bans IP addresses conducting too many failed login attempts". L.13.
19. strace(1), <https://man7.org/linux/man-pages/man1/strace.1.html>. `-f`, `-p`, `-c`. L.1, L.7, L.8.

**Secondary sources to expand with**

- Michael Kerrisk, *The Linux Programming Interface* (No Starch Press, 2010): the reference text for every mechanism in L.2–L.7.
- Brian Ward, *How Linux Works*, 3rd edition (No Starch Press, 2021): boot, systemd, devices, networking at this course's level.
- Evi Nemeth and others, *UNIX and Linux System Administration Handbook*, 5th edition: packages, storage, security, services.
- Brendan Gregg, *Systems Performance*, 2nd edition (2020): L.15's method, load average, PSI and `perf`.
- Remzi and Andrea Arpaci-Dusseau, *Operating Systems: Three Easy Pieces* (free online): processes, memory, filesystems.
- MIT "The Missing Semester of Your CS Education": shell, job control, debugging and profiling lectures.
- Debian Reference and the Ubuntu Server Guide: APT, dpkg and distribution policy for L.9.

**Unverified claims**

- Everything labelled **[expected]** in the text is documented behaviour that was not executed (sudo, `chattr +i`, `mount`, `smartctl`, `ufw`, `nft`, `perf`, `sar`, `gpg --verify`, `apt list`).
- The OpenSSH diagnostic strings quoted in L.3 (`UNPROTECTED PRIVATE KEY FILE`, `bad ownership or modes`) were not checked against the OpenSSH source in this pass.
- PATH inside an SSH session to localhost (L.5, L.14 case 2) stays unverified: authentication failed.
- The outputs labelled **[run on the Spark]** cannot be rerun on the laptop; `strace` is not installed there, so `demo.sh trace` and `startup.sh` were not rerun.

Next: [Chapter 0: Foundations →](00_foundations_ai_ml_deep_learning.md)
