# Day 0 primer: Linux and bash

> **Time:** ~90 min · **You need:** a laptop terminal, access to `learner@192.0.2.11`, and the course at `~/file.transformer` on the Spark · **Deep dive:** Chapter 27, Chapter 27b §27b.6, Chapter 28b §§28b.3–28b.5. · notebook: [notebooks/nb00p_linux_bash.ipynb](../notebooks/nb00p_linux_bash.ipynb)

Today you learn to reach your machine, find files, read a log, and leave a harmless command running while you disconnect. **Linux** is the operating system: software managing files, memory, and running programs. **Bash** interprets your commands.

Spend half an hour on the model and entries, half an hour on “Do it now,” and the remainder on the experiment and questions. Before Enter, explain where a command runs, what it reads, and what it changes.

**Evidence labels:** **[run on the Spark]** means the author actually ran the command on `example-gpu-host`, an `aarch64` machine, on 2026-10-06. **[run here]** identifies your laptop. **[expected] (unverified)** marks reader instructions not completed by the author. Outputs are observations, not targets to reproduce character for character. The practice folder moved from `runs/day0/` to `work/day0/` after the Spark run; the path strings inside the pasted outputs were updated to match the commands on 2026-12-08, and the entries were rerun **[run here]** in a scratch copy to confirm them. Notes about the author's own setup are collected in the Author's note at the end; you can skip them.

Start at `~/file.transformer` and follow the entries in order. They write under `work/day0/linux-primer/`; if that contains personal work, choose another practice directory consistently. Never practise deletion on source or existing training runs.

## 1. Mental model

> **Mental model — a terminal shows a shell; the shell chooses where programs run.**
>
> ```text
> laptop terminal → laptop Bash → ssh connection → Spark Bash
>                                                  ├─ files on Spark
>                                                  └─ programs on Spark
> ```
>
> **One-sentence model:** a shell interprets your command in its current directory on the machine hosting that shell.
>
> **Misconception:** opening a terminal automatically puts you on the Spark, or changing directories on the laptop changes the Spark's directory.
>
> **One-command proof [run on the Spark]:**

**[run on the Spark]**

```bash
type cd
```

```text
cd is a shell builtin
```

A **terminal** accepts keyboard input and displays text. A **shell builtin** is implemented inside Bash. `cd` changes Bash's own directory; a separate program cannot change its parent's directory. Ordinary programs such as `ls` run as children of the shell.

The **prompt** means “ready for another command.” It often shows a username, host, directory, and dollar sign. Its appearance is configurable: prove your location with `hostname` and `pwd`. Do not type the prompt. A **host** is a computer; laptop and Spark are separate hosts.

## 2. The 20 things you will use every day

Each entry gives the action, a measured example, and one gotcha. An **argument** is a value following a command name; an **option**, often beginning with `-`, changes its behavior. A **path** names a file or directory. A **directory** is a container for names, commonly called a folder.

### 1. Identify your terminal and shell

**Does:** prints your user, host, and Bash version. `printf` prints formatted text; `\n` ends a line.
**Read:** `$USER` and `$BASH_VERSION` ask Bash for named values; `$(hostname)` inserts that command's output.
**Gotcha:** a familiar-looking prompt is not proof of which computer you control.

**[run on the Spark]**

```bash
printf "user=%s host=%s bash=%s\n" "$USER" "$(hostname)" "$BASH_VERSION"
```

```text
user=learner host=example-gpu-host bash=5.2.21(1)-release
```

### 2. Ask “where am I?” with `pwd` and `ls`

**Does:** `pwd` prints the current working directory; `ls` lists names. Here `-d` lists directories themselves.
**Read:** `code`, `tutorial`, and `runs` are names inside the current directory. `ls -a` also reveals names beginning with a dot.
**Gotcha:** a command using `runs/...` depends on where you start.

**[run on the Spark]**

```bash
pwd
ls -d code tutorial runs
```

```text
/home/learner/file.transformer
code
runs
tutorial
```

### 3. Move with `cd`; distinguish paths

**Does:** `cd` changes directory; `..` means the parent directory.
**Read:** `/home/learner/file.transformer` is absolute, starting at `/`; `work/day0` is relative to your working directory. `~` means your home directory.
**Gotcha:** `cd` alone goes home; `cd -` returns to the previous directory, not necessarily the parent.

**[run on the Spark]**

```bash
cd work/day0
pwd
cd ../..
pwd
```

```text
/home/learner/file.transformer/work/day0
/home/learner/file.transformer
```

### 4. Make a directory and read a tiny file

**Does:** `mkdir -p` creates missing directories; `cat` prints a file's entire contents.
**Read:** `>` saves the printed text to a file. This example deliberately creates the note used below.
**Gotcha:** `cat` is for small text; a huge or binary file can flood your terminal.

**[run on the Spark]**

```bash
mkdir -p work/day0/linux-primer
printf 'hello Spark\nstep=1\nstep=2\n' > work/day0/linux-primer/note.txt
cat work/day0/linux-primer/note.txt
```

```text
hello Spark
step=1
step=2
```

### 5. Read a little with `head`, `tail`, and `less`

**Does:** `head -n 1` reads the first line; `tail -n 1` reads the last. `less` is a pager: a scrollable text viewer.
**Read:** try `less work/day0/linux-primer/note.txt`; Space advances, `/step` searches, `q` exits. `tail -f` follows a growing log; Ctrl-C stops the viewer.
**Gotcha:** quitting a log viewer does not stop the program writing the log.

**[run on the Spark]**

```bash
head -n 1 work/day0/linux-primer/note.txt
tail -n 1 work/day0/linux-primer/note.txt
less --version | head -n 1
```

```text
hello Spark
step=2
less 590 (GNU regular expressions)
```

### 6. Copy with `cp`, rename with `mv`, compare with `cmp`

**Does:** copies the note, renames the copy, then compares the bytes.
**Read:** `--` ends options so a following name is treated as data; `&&` runs the next command only if the previous one succeeds.
**Gotcha:** `cp` and `mv` can replace a destination; inspect it first or use `-i` to ask before replacement.

**[run on the Spark]**

```bash
cp -- work/day0/linux-primer/note.txt work/day0/linux-primer/copy.txt
mv -- work/day0/linux-primer/copy.txt work/day0/linux-primer/moved.txt
cmp work/day0/linux-primer/note.txt work/day0/linux-primer/moved.txt && printf 'copy matches\n'
```

```text
copy matches
```

### 7. Delete deliberately with `rm` and `rm -I`

**Does:** removes the specific practice files just created. The loop creates four disposable files; `{a,b,c,d}` expands to those four names.
**Read:** uppercase `-I` asks once for more than three operands or recursive deletion; lowercase `-i` asks for each file ([from docs](https://www.gnu.org/software/coreutils/manual/html_node/rm-invocation.html), also `man rm`). The measured automation answers only its own four-file prompt.
**Gotcha:** `rm` has no ordinary undo; `-I` does not ask for every small deletion. At your terminal, inspect the names and answer manually.

**[run on the Spark]**

```bash
printf 'temporary\n' > work/day0/linux-primer/delete-me.txt
rm -- work/day0/linux-primer/delete-me.txt
for name in a b c d; do printf x > "work/day0/linux-primer/delete-$name.txt"; done
printf 'y\n' | rm -I -- work/day0/linux-primer/delete-{a,b,c,d}.txt
printf 'owned temporary files removed\n'
```

```text
owned temporary files removed
```

**Standard error:**

```text
rm: remove 4 arguments?
```

### 8. Edit with nano's survival keys

**Does:** `nano work/day0/linux-primer/note.txt` opens the editor; the measured command below checks its version.
**Read:** Ctrl-O saves, Enter confirms the filename, Ctrl-X exits, Ctrl-W searches, Ctrl-K cuts a line, Ctrl-U pastes it, Alt-U undoes. `^` on nano's help bar means Ctrl.
**Gotcha:** Ctrl-O asks for a filename; finish that prompt before trying to exit.

**[run on the Spark]**

```bash
nano --version | head -n 1
```

```text
 GNU nano, version 7.2
```

### 9. Search contents with `grep`, names with `find`

**Does:** `grep -n` prints matching lines with line numbers; `find` walks directories looking for matching names.
**Read:** `-type f` selects regular files, meaning ordinary stored content. For Python names, use `find code -name '*.py' -type f`.
**Gotcha:** quote `'*.py'` so Bash leaves the pattern for `find` to interpret.

**[run on the Spark]**

```bash
grep -n 'step=' work/day0/linux-primer/note.txt
find work/day0/linux-primer -name 'note.txt' -type f
```

```text
2:step=1
3:step=2
work/day0/linux-primer/note.txt
```

### 10. Connect programs with a pipe, `|`

**Does:** sends `grep`'s output into `wc -l`, which counts newline characters.
**Read:** a pipe connects **standard output**, the usual result stream, to **standard input**, the next program's incoming stream.
**Gotcha:** the last program can succeed even if an earlier program failed; see the experiment's failure check.

**[run on the Spark]**

```bash
grep 'step=' work/day0/linux-primer/note.txt | wc -l
```

```text
2
```

### 11. Save output with `>`; add with `>>`

**Does:** writes a first line, appends another, and reads both.
**Read:** **redirection** changes a program's input or output destination. Bash performs this setup before starting the program.
**Gotcha:** `>` truncates an existing file, meaning it discards its previous contents; `>>` appends.

**[run on the Spark]**

```bash
printf 'first\n' > work/day0/linux-primer/output.txt
printf 'second\n' >> work/day0/linux-primer/output.txt
cat work/day0/linux-primer/output.txt
```

```text
first
second
```

### 12. Keep diagnostics with `2>&1`

**Does:** saves ordinary results and **standard error**, the diagnostic stream, in one file.
**Read:** stream `1` is standard output; `2` is standard error. `2>&1` makes stream 2 use stream 1's current destination.
**Gotcha:** order matters: `> file 2>&1` combines both in the file; `2>&1 > file` leaves error on the old output destination ([from docs](https://www.gnu.org/software/bash/manual/html_node/Redirections.html)).

**[run on the Spark]**

```bash
bash -c 'printf "result\n"; printf "diagnostic\n" >&2' > work/day0/linux-primer/both.txt 2>&1
cat work/day0/linux-primer/both.txt
```

```text
result
diagnostic
```

### 13. Pass variables to children with `export`

**Does:** demonstrates a shell variable becoming an **environment variable**, a named string inherited by child programs.
**Read:** `${DAY0_NAME-}` substitutes an empty value when the name is unset; `export` changes inheritance for future children.
**Gotcha:** assignment uses no spaces around `=`; an export does not reconfigure an already-running program.

**[run on the Spark]**

```bash
unset DAY0_NAME
DAY0_NAME=Spark
bash -c 'printf "before=[%s]\n" "${DAY0_NAME-}"'
export DAY0_NAME
bash -c 'printf "after=[%s]\n" "$DAY0_NAME"'
```

```text
before=[]
after=[Spark]
```

### 14. Quote paths that contain spaces

**Does:** preserves a spaced path as one argument. Single quotes keep literal text; double quotes allow variable expansion.
**Read:** `"$DAY0_DIR"` becomes one path even though its value contains a space.
**Gotcha:** unquoted variable expansion can split a path into several arguments. This practice comes from `prereq/linux/labs/01_bash/README.md`'s filename contract.

**[run on the Spark]**

```bash
mkdir -p 'work/day0/linux-primer/two words'
DAY0_DIR='work/day0/linux-primer/two words'
printf 'literal: $DAY0_DIR\n'
printf 'expanded: %s\n' "$DAY0_DIR"
ls -d -- "$DAY0_DIR"
```

```text
literal: $DAY0_DIR
expanded: work/day0/linux-primer/two words
work/day0/linux-primer/two words
```

### 15. Allow a script to run with `chmod +x`

**Does:** adds execute permission, then runs the tiny practice script. A **script** is a text file containing commands.
**Read:** its first line, the **shebang**, selects Bash; `./` means a file in the current directory rather than a command searched for elsewhere.
**Gotcha:** executable permission is separate from readable permission; `bash file.sh` and `./file.sh` start it differently.

**[run on the Spark]**

```bash
printf '#!/usr/bin/env bash\nprintf "I can run\\n"\n' > work/day0/linux-primer/executable.sh
chmod +x work/day0/linux-primer/executable.sh
./work/day0/linux-primer/executable.sh
```

```text
I can run
```

### 16. Find and stop your process with `ps` and `kill`

**Does:** starts `sleep` in the background with `&`, identifies it, and sends the termination signal with `kill -TERM`.
**Read:** a **process** is a running program; its **PID** is its identifier. `$!` gives the last background PID; `wait` collects its exit status.
**Gotcha:** identify your own process before stopping it; never kill a matching name just because it looks familiar.

**[run on the Spark]**

```bash
sleep 60 &
DAY0_PID=$!
ps -o comm= -p "$DAY0_PID"
kill -TERM "$DAY0_PID"
wait "$DAY0_PID"
DAY0_STATUS=$?
printf 'wait status=%s\n' "$DAY0_STATUS"
```

```text
sleep
wait status=143
```

An **exit status** is the number a finished command returns: zero means success. `$?` holds the most recent status; read it immediately. Here `wait` returned 143 after termination; the later `printf` succeeded separately.

### 17. Watch resources with `top`

**Does:** `top` refreshes a process display; `-b -n 1` produces one printable snapshot.
**Read:** CPU means the general-purpose processor; memory holds active data; `available` estimates memory usable without swapping data to disk. In interactive `top`, press `q` to quit.
**Gotcha:** this snapshot's task count sees only the author's shell, while its memory and uptime come from the host.

**[run on the Spark]**

```bash
top -b -n 1 | head -n 5
```

```text
top - 14:05:00 up  5:48,  3 users,  load average: 0.65, 0.51, 0.44
Tasks:   6 total,   1 running,   5 sleeping,   0 stopped,   0 zombie
%Cpu(s):  6.0 us,  1.5 sy,  0.0 ni, 92.5 id,  0.0 wa,  0.0 hi,  0.0 si,  0.0 st
MiB Mem : 124608.2 total, 101779.3 free,   7102.3 used,  17092.8 buff/cache
MiB Swap:  16384.0 total,  16204.6 free,    179.4 used. 117505.8 avail Mem
```

### 18. Keep a terminal alive with tmux, in five keys

**Does:** tmux keeps a terminal session on the Spark while your viewing connection comes and goes. The measured version was `tmux 3.4`.
**Read:** press Ctrl-b, release, then **d** detach, **c** new window, **n** next window, **p** previous window, **[** scroll mode; `q` exits scroll mode ([from docs](https://man.openbsd.org/tmux.1), section “Default key bindings”; tmux calls scroll mode “copy mode”).
**Gotcha:** detach leaves programs alive; it does not finish them. “Do it now” includes explicit cleanup.

**[run on the Spark]**

```bash
tmux -V
```

```text
tmux 3.4
```

### 19. Reach and copy between hosts: SSH, scp, rsync

**Does:** SSH opens an encrypted remote connection; scp copies files; rsync updates directory contents.
**Read:** `ssh -G` prints effective settings without connecting ([from docs](https://man.openbsd.org/ssh.1)). Here `awk` selects the user and hostname rows; the Spark shell has no configured `spark` shortcut.
**Gotcha:** `ssh spark` requires that name to resolve or an SSH configuration entry; a shortcut on your laptop is not automatically present here.

**[run on the Spark]**

```bash
ssh -G spark 2>/dev/null | awk '/^(hostname|user) /'
rsync --version | head -n 1
```

```text
user learner
hostname spark
rsync  version 3.2.7  protocol version 31
```

Use `ssh spark` on a configured laptop; otherwise use `ssh learner@192.0.2.11`. Our transfers use the full address. A **key** is an authentication credential; reachability does not prove your login key is accepted.

### 20. Ask for help; reuse typing carefully

**Does:** `man` opens a program's manual; `--help` usually gives a shorter option list. `man -f` gives the one-line description.
**Read:** in `man ls`, `/word` searches and `q` exits. Bash's Ctrl-R searches old commands: type part, inspect, then Enter; Ctrl-G cancels. Tab completes names; press twice to list ambiguous choices.
**Gotcha:** history recalls commands, including destructive ones; edit or cancel before executing.

**[run on the Spark]**

```bash
man -f ls
ls --help | head -n 2
```

```text
ls (1)               - list directory contents
Usage: ls [OPTION]... [FILE]...
List information about the FILEs (the current directory by default).
```

**Startup files, one paragraph.** `~/.bashrc` configures interactive non-login Bash, such as many terminal tabs; a login Bash reads `/etc/profile` and the first available `~/.bash_profile`, `~/.bash_login`, or `~/.profile`. Ubuntu's `.profile` commonly includes `.bashrc`. Ordinary scripts inherit exported values and may read the file named by `BASH_ENV`; they do not universally read `.profile`. Bash invoked for an SSH command has an additional `.bashrc` startup exception, often stopped by an interactive-only guard ([from docs](https://www.gnu.org/software/bash/manual/html_node/Bash-Startup-Files.html), also `man bash`, section INVOCATION). Do not edit these files today. Use the explicit interpreter path when later chapters ask for Python. Go deeper: [Chapter 28b §28b.3](28b_spark_workstation_setup.md) (portable overview).

## 3. Do it now — a 30-minute guided sequence

### Minutes 0–5: connect and establish where you are

Open a laptop terminal. **[run here] [expected] (unverified laptop connection):**

```bash
ssh learner@192.0.2.11
```

If your existing laptop shortcut is configured, `ssh spark` is the same daily entry point. On a first connection, SSH may ask whether to trust the remote host's identity. A **host key** identifies the server, while your login key identifies you. Check the identity with your existing setup record or the machine's console; a changed-key warning needs investigation rather than blind acceptance. Chapter 27 §27.5 teaches that setup.

After connecting interactively, type `hostname`, `uname -m`, then `cd ~/file.transformer` and `pwd`. Confirm host and directory before writing. Already at the Spark's own terminal? Begin here.

### Minutes 5–12: create your workspace and visible survey

**[run on the Spark] [expected] (reader's research-directory sequence unverified):**

```bash
cd ~/file.transformer
mkdir -p work/day0
code/day0/hello_spark.sh > work/day0/hello.txt 2>&1
printf 'survey status=%s\n' "$?"
cat work/day0/hello.txt
```

The script prints the host, architecture, uptime, memory, GPU identity, and the filesystem containing the project. **Architecture** describes the processor's instruction family; `aarch64` means 64-bit Arm. **Uptime** is time since boot. A **GPU** is a processor used for highly parallel calculations; today we only ask its name. A **filesystem** organizes files on storage; `df` reports its overall capacity rather than the size of this directory.

The script uses the shared **lock**, preventing cooperating commands from entering the same protected operation together. A **timeout** bounds execution duration. Lock acquisition waits at most ten seconds; `timeout 300` bounds the identity query, which normally completes immediately. Retry a lock failure later; do not bypass it.

This is the author's real successful run. The two output files were not kept in this checkout; the pasted text below is the record:

**[run on the Spark; host environment]**

```bash
OMP_NUM_THREADS=4 code/day0/hello_spark.sh > work/day0/hello_spark.txt 2> work/day0/hello_spark.err
cat work/day0/hello_spark.txt work/day0/hello_spark.err
```

```text
== host ==
example-gpu-host
aarch64

== uptime ==
 14:03:28 up  5:46,  3 users,  load average: 0.72, 0.46, 0.42

== memory (GiB, rounded down) ==
               total        used        free      shared  buff/cache   available
Mem:             121           6         100           0          16         115
Swap:             15           0          15

== GPU identity (no training) ==
GPU 0: NVIDIA GB10 (UUID: GPU-00000000-0000-0000-0000-000000000000)

== disk containing the repo ==
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p2  3.7T  384G  3.2T  11% /
```

`free -g` uses GiB, units based on powers of two, rounded down. Read **available**, not just **free**: Linux keeps useful file data in a cache and can reclaim some of it. The script's GPU name does not prove a Python training environment works; that is Chapter 29's job. Your numbers will differ as other work starts and finishes. Treat the survey as the answer to the first question every experiment on a shared machine must ask: is the machine free, and what state is it in? The evidence is the load average, the available memory and the GPU line; what it rules out is starting a measurement on top of someone else's job. Record it beside every timing you take, including section 4's.

### Minutes 12–17: edit and practise reading your own note

**[run on the Spark] [expected] (interactive editor sequence unverified):**

```bash
nano work/day0/note.txt
```

Write one sentence naming your host and one naming your project path. Save with Ctrl-O, confirm the name with Enter, and exit with Ctrl-X. Then read the note with `cat`, `head -n 1`, and `less`. Search for the host name inside `less`, then quit. Your visible result is a file you wrote yourself and can read without opening a graphical application.

Practise completion: type `cat work/da`, press Tab, and continue to `note.txt`. Press Ctrl-R, type `hello_spark`, inspect the recalled command, then cancel with Ctrl-G. Retrieve it without accidentally rerunning it.

### Minutes 17–25: detach, reconnect, stop only your sleep

A tmux **session** groups terminal windows. Its **socket** connects tmux to viewing clients. Use a private socket under your research directory to avoid other sessions. The bounded sleep finishes even if you forget cleanup.

**[run on the Spark] [expected] (full SSH reconnect sequence unverified):**

```bash
tmux -f /dev/null -S ~/file.transformer/work/day0/linux.sock new-session -s day0-linux
```

`-f /dev/null` starts this separate server with no personal tmux configuration, making the five default keys predictable. Inside its window, type:

```bash
sleep 120
```

While it sleeps, press Ctrl-b, release, then `d`. You should return to the outer Spark shell. Type `exit` to end SSH; you are back at the laptop. Reconnect with the same SSH command, then:

```bash
tmux -S ~/file.transformer/work/day0/linux.sock list-sessions
tmux -S ~/file.transformer/work/day0/linux.sock attach-session -t day0-linux
```

Reattachment shows either the waiting sleep or Bash's prompt if it finished. Both show session survival. Press Ctrl-C if needed to stop sleep, then `exit` inside tmux. From the outer shell, explicit cleanup is:

```bash
tmux -S ~/file.transformer/work/day0/linux.sock kill-session -t day0-linux
```

If the last window already exited, tmux reports that no server is running; that is consistent with cleanup. Never use `kill-server` against a shared server. Once this private server is gone, remove only its socket if it remains, using `rm -i -- ~/file.transformer/work/day0/linux.sock` and confirming the exact path.

The author separately tested local interactive detach, reattach, and Ctrl-C termination with a private socket. The automated CPU check also observed a detached session and its sleep, then ended only that session:

**[run on the Spark; excerpt from `runs/day0/linux_evidence.json`]**

```text
day0-linux: attached=0
command=sleep
day0-linux ended
```

### Minutes 25–30: copy the visible result home

Use another laptop terminal, or exit the remaining SSH connection. The left-hand source below is remote; the destination is your laptop's current project directory. First run `pwd` and ensure you are inside your laptop course copy. **[run here] [expected] (unverified transfers):**

```bash
mkdir -p work/day0/from-spark
scp learner@192.0.2.11:~/file.transformer/work/day0/hello.txt work/day0/from-spark/hello.txt
cat work/day0/from-spark/hello.txt
rsync -ani learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/from-spark/
rsync -ai learner@192.0.2.11:~/file.transformer/work/day0/ work/day0/from-spark/
```

Rsync's `-a` preserves attributes and copies recursively; `-n` previews; `-i` describes changes. Inspect the preview before copying. Each `-i` line is a code, then a name. In `>f+++++++++ hello.txt`, `>` means the file is received (copied to this side), `f` means a regular file (`d` a directory, and `cd` a directory being created), and the nine `+` mean "new item, every attribute is new". An existing file that changed reads like `>f.st...... hello.txt`: `s` the size differs, `t` the modification time differs, `.` that attribute is unchanged. No line for a file means rsync found nothing to do for it. **[run here]** (rsync 3.5.0, a scratch copy, then one appended line) printed exactly those three lines. A source's final `/` means “copy its contents” ([from docs](https://download.samba.org/pub/rsync/rsync.1); the `-i` codes are under `--itemize-changes` in `man rsync`). No destination deletion is requested. Never copy a laptop's `.venv` onto the Spark; its programs may have a different architecture.

Finish with a saved Spark survey, your readable note, no day0 sleep session, and the survey readable on your laptop. If authentication blocks the laptop part, record the limitation alongside successful local evidence.

## 4. Two small researcher habits

### 🔬 Do: time two directory walks

**Question.** Which takes longer on the Spark's checkout, `ls -R | wc -l` or `find | wc -l`, and does the answer survive running them in the other order?

**Research move: counterbalancing.** When two commands run one after the other, the second benefits from whatever the first left in memory (**caching** means remembering recently accessed data). Running them in both orders, and repeating the pair, separates "this command is faster" from "whichever runs second is faster".

**Hypothesis and prediction (write both in your log before running).** Name the command you expect to take longer, and predict yes/no: "it is slower in every one of the six pairings (three runs × two orders), with no overlap between the two commands' ranges."

**Design.** The **variable** is the command; the **controls** are host, tree and output consumer (`wc -l` avoids terminal-rendering costs). The script times `ls -R | wc -l` and `find | wc -l` on the checkout that holds the script (`~/file.transformer` on the Spark), then reverses the order. Do not clear host caches. This uses CPU and storage only.

**Metric.** Elapsed seconds per command (elapsed time includes waiting), and the line count each prints.

**Variance source (the error bar).** Six timings per command: three runs of the script, two orders each. Report the min–max range per command.

**Command [run on the Spark]** (about two seconds):

```bash
mkdir -p work/day0
for i in 1 2 3; do OMP_NUM_THREADS=4 timeout 120 bash code/day0/benchmark_paths.sh; done \
  > work/day0/benchmark_paths.txt 2>&1
awk '/^(ls -R|find) \| wc -l$/{cmd=$1} /^elapsed=/{split($1,a,"="); t[cmd]=t[cmd] " " a[2]} END{for (c in t) print c " seconds:" t[c]}' \
  work/day0/benchmark_paths.txt
```

The `awk` line collects each command's six elapsed times on one line. The author's three-run reference is in `runs/research/reference/ch00/primer_linux_bash/`; do not write there.

| Command | Six elapsed times (s) | Min–max | Slower in every pairing? |
|---|---|---|---|
| `ls -R \| wc -l` | | | |
| `find \| wc -l` | | | |

<details><summary>Author's reference output (open after you have written your prediction and run yours)</summary>

One run of the script on the Spark, 2026-10-06 (the transcript file is not kept in this checkout; this text is the record):

```text
first pair
ls -R | wc -l
147190
elapsed=0.101 seconds
find | wc -l
211859
elapsed=0.186 seconds

second pair
find | wc -l
211863
elapsed=0.196 seconds
ls -R | wc -l
147197
elapsed=0.092 seconds
```

The summary line applied to that transcript **[run here]** on a copy: `find seconds: 0.186 0.196` and `ls seconds: 0.101 0.092`. In both orders `ls` took less time, with no overlap, in this single run. The new three-run replication is pasted below.

</details>

**Analysis questions.** Was the slower command slower in all six pairings? Did either command get faster when it ran second? Why do the two commands print different line counts, and why did the counts change between passes?

**What would change your mind.** If the faster command flips between orders or runs, the timing difference is mostly cache and order, not the commands. Agreement in all six pairings with separated ranges supports a real difference *for these two display pipelines on this tree*.

**What this does not show.** That `ls` is a better inventory tool. `ls -R` prints directory headings and blank lines and normally omits dot names; `find` includes dot names and the starting directory; names can themselves contain newlines. The counts also changed between passes while other authors changed this shared tree: there is no snapshot, meaning no frozen single-moment view of all files. Keep the conclusion narrow.

**The second habit: check every stage of a pipeline.** Reuse the failure-checking habit **from `prereq/linux/labs/01_bash/README.md`, exercise 8**, and **`prereq/linux/labs/02_inventory/README.md`, exercise 2**. `false` deliberately returns failure. `pipefail` makes a pipeline report a failing stage rather than only the last stage ([from docs](https://www.gnu.org/software/bash/manual/html_node/Pipelines.html)):

**[run on the Spark]**

```bash
set +o pipefail
false | wc -l
printf 'without pipefail=%s\n' "$?"
set -o pipefail
false | wc -l
printf 'with pipefail=%s\n' "$?"
```

```text
0
without pipefail=0
0
with pipefail=1
```

The printed zero counts did not establish producer success. The benchmark enables `pipefail` so a failed traversal cannot silently become an accepted successful run. For arbitrary filenames, the imported inventory lab uses **NUL framing**, a zero byte between fields that filenames cannot contain. That is deeper than today's line-count experiment; do not turn this experiment into a deletion list.

**[run on the Spark] — new author reference, 2026-10-06 (America/Chicago).** Measured output from the new reference folder (local/historical artifact omitted); 0.0000 GPU-minutes (CPU-only work counts as zero). Full stdout/stderr and timing receipts are retained.

```text
day0-paths1 (exit 0):

first pair
ls -R | wc -l
179600
find | wc -l
237082

second pair
find | wc -l
237082
ls -R | wc -l
179600
elapsed timings, in the same command order:
elapsed=1.604 seconds
elapsed=0.895 seconds
elapsed=0.159 seconds
elapsed=0.097 seconds
day0-paths2 (exit 0):

first pair
ls -R | wc -l
179642
find | wc -l
237120

second pair
find | wc -l
237120
ls -R | wc -l
179642
elapsed timings, in the same command order:
elapsed=0.111 seconds
elapsed=0.159 seconds
elapsed=0.168 seconds
elapsed=0.099 seconds
day0-paths3 (exit 0):

first pair
ls -R | wc -l
179678
find | wc -l
237152

second pair
find | wc -l
237152
ls -R | wc -l
179678
elapsed timings, in the same command order:
elapsed=0.107 seconds
elapsed=0.158 seconds
elapsed=0.155 seconds
elapsed=0.094 seconds
```

### 📓 Act: the researcher's log

Keep **one Day 0 log, on the laptop**: create or open `work/day0/log.md` there (the laptop is where you commit; every Day 0 primer appends to this same file). Raw Spark output stays under `work/day0/` on the Spark and comes home with the scp/rsync step above, so the raw path can name `work/day0/from-spark/benchmark_paths.txt`. Before measuring, fill the Question and Prediction lines; afterwards finish the rest. Use the [research log format](../code/research/research_log_template.md); this is a template, not measured output:

```text
### Day 0: Linux and Bash, two directory walks
Date (with timezone), host:
Question: is one directory walk slower in every pairing, whichever runs first?
Prediction (written before running): slower command ____ because ____ ; slower in 6/6 pairings: yes / no
Result: ls ____ s; find ____ s (six each); counts ____ ; raw: work/day0/from-spark/benchmark_paths.txt
Surprise:
Prediction score (hit = command and yes/no both right; near = one right; miss = neither): ____
Next (one question, e.g. the same pair on the laptop's checkout, or with find -printf to make the counts comparable):
Critique and my response:
```

**Score the prediction** against what you wrote before measuring. A changed prediction is useful when you can explain what the observation taught you.

**Open questions** (one line each):

1. What does a cold cache cost, and why should you not clear the Spark's caches to find out? [Chapter 27 §27.4](27_linux_and_ssh.md) (portable overview) covers shared-machine resources.
2. How would you count files so that `ls` and `find` agree exactly? The [Bash fluency course](00_bash_fluency.md) section B.9 builds the text toolkit for it.
3. How should a run directory record which files existed when a measurement was made? [Chapter 36](36_experiments_one_gpu_to_many.md).

**Submit for critique.** This is the primer the Day 0 variant in [critique_prompt.md](../code/research/critique_prompt.md) was written for. Render it on the laptop, replace its `TASK:` line with that variant, and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5; ask especially about the scope of your conclusion:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: Linux and Bash/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/from-spark/benchmark_paths.txt > work/day0/critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry. This follows the evidence-and-critique habit in [MENTOR.md](../MENTOR.md), reduced to the two Day 0 blocks.

**Done when** this prints `ok` on the laptop (it fails on a fresh clone):

```bash
test "$(grep -sc '^elapsed=' work/day0/from-spark/benchmark_paths.txt)" -ge 12 2>/dev/null \
  && test -s work/day0/critique_prompt.txt \
  && sed -n '/^### Day 0: Linux and Bash/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

| Symptom | First check | Meaning and next action |
|---|---|---|
| `No such file or directory` | `pwd`; `ls` the parent | You may be on the wrong host or using the wrong relative path; correct that first. |
| `Permission denied` running a script | `ls -l code/day0/hello_spark.sh` | Check its execute permission; use `chmod +x` on that specific owned script. |
| `ssh spark` cannot resolve | `ssh -G spark` | Inspect `hostname`; use the full LAN address and follow Chapter 27 §27.5 for the shortcut. |
| SSH says `Permission denied (publickey,password)` | Which user/host did you request? | Reachability succeeded; authentication failed. Use the laptop's established access or inspect Chapter 27 §27.5. |
| SSH times out or refuses | Address and network connection | Timeout and refusal are different from rejected credentials; follow Chapter 27b §27b.4. |
| No tmux server/session | Correct socket path; `list-sessions` | You may be querying another server, or your last window finished. Recreate only your practice session if needed. |
| GPU survey fails or lock wait expires | Read `hello.txt` and its status | Query may lack host-driver access, or the lock is already held. Retry in the host terminal or later; do not reinstall anything from this symptom. |
| A command seems to wait forever | Is it `less`, `nano`, `sleep`, or a follower? | Use the relevant quit key; Ctrl-C stops a foreground command. Identify any background process before sending a signal. |

## 6. Go deeper

| When you need more | Read |
|---|---|
| Shell expansion, history, startup, streams | [Chapter 27 §27.2](27_linux_and_ssh.md) (portable overview) and [28b §28b.3](28b_spark_workstation_setup.md) (portable overview) |
| Permissions, filesystem, disk accounting | [27 §27.3](27_linux_and_ssh.md) (portable overview) and [28b §28b.5](28b_spark_workstation_setup.md) (portable overview) |
| Processes, signals, long-running sessions | [27 §§27.4–27.6](27_linux_and_ssh.md) (portable overview) |
| SSH keys, `ssh spark`, editor setup | [27 §§27.5–27.7](27_linux_and_ssh.md) (portable overview) |
| Transfer recovery and byte verification | [27b §27b.6](27b_networking_for_ml.md) (portable overview) |
| Export scope and launcher configuration | [28b §28b.4](28b_spark_workstation_setup.md) (portable overview) |
| Strict Bash input and pipeline contracts | [Imported lab 01](../prereq/linux/labs/01_bash/README.md): quoted filenames, producer failure, validation before publishing results |
| Filename-safe inventory and changing trees | [Imported lab 02](../prereq/linux/labs/02_inventory/README.md): NUL records, independent checks, and limits of metadata observations |

The [imported Linux course](../prereq/linux/README.md) distinguishes built from planned material and supplies worked assessments. Return to its deeper labs after Chapter 27. Reused habits and exercise numbers are identified above; imported source remains unchanged.

## 7. ✅ Check yourself

1. **You SSH to the Spark and run `cd`. Where does the directory change?** In the remote Bash only. Your laptop shell keeps its own current directory. Prove both with `hostname` and `pwd`.
2. **Will `rm -I note.txt` necessarily ask before deletion?** No. Uppercase `-I` is a once-per-operation safeguard for more than three operands or recursive removal. Use lowercase `-i` when you want this one file confirmed.
3. **What does `command > log.txt 2>&1` capture?** Standard output goes to the file; standard error is then attached to that same destination. The file is truncated first. This says nothing about whether the command succeeded; inspect its status.
4. **Does detaching tmux stop its command?** No. The session and command remain on the Spark. Reattach using the same socket and session name, then stop your command deliberately. This does not guarantee survival across reboot.
5. **A directory pipeline prints a count and returns success. Is the inventory necessarily complete?** No. By default only the final stage decides pipeline status. The imported labs teach checking required producers; filenames also require proper framing and a changing tree is not a snapshot.

You are ready for the next primer when you can reproduce the visible finish condition, explain which host owns each file, and identify what remains unverified in your own log.

## Sources

Accessed 2026-12-08. The local manual pages (`man bash`, `man rm`, `man rsync`, `man ssh`) say the same and are the fastest check; this pass compared them on the laptop (bash 5.2.37). tmux is not installed on the laptop, so its claims were checked against the online page only.

**Primary sources**

1. *Bash Reference Manual*, GNU Project. [Bash Startup Files](https://www.gnu.org/software/bash/manual/html_node/Bash-Startup-Files.html) (the startup-files paragraph in section 2), [Redirections](https://www.gnu.org/software/bash/manual/html_node/Redirections.html) (entries 11 and 12), [Pipelines](https://www.gnu.org/software/bash/manual/html_node/Pipelines.html) (entry 10, the `pipefail` habit in section 4, Check yourself 5).
2. *GNU Coreutils manual*, GNU Project, [rm invocation](https://www.gnu.org/software/coreutils/manual/html_node/rm-invocation.html) (entry 7, Check yourself 2).
3. *rsync(1)* manual page, the rsync project, <https://download.samba.org/pub/rsync/rsync.1> (entry 19, “Minutes 25–30”: `-a`, `-n`, `-i`, the trailing slash).
4. *tmux(1)* manual page, OpenBSD, <https://man.openbsd.org/tmux.1> (entry 18, “Minutes 17–25”: default keys, `-S`, `-f`, `kill-session`, `kill-server`).
5. *ssh(1)* manual page, OpenBSD (OpenSSH), <https://man.openbsd.org/ssh.1> (entry 19: `-G`; the Author's note: `-o` options).

**Secondary sources to expand with**

- *The Missing Semester of Your CS Education* (MIT): the shell, editors and command-line environment lectures; mirrored under `courses/`.
- William Shotts, *The Linux Command Line* (No Starch Press): a book-length treatment of every entry in section 2.
- Michael Kerrisk, *The Linux Programming Interface* (No Starch Press): processes, signals and exit statuses behind entry 16.

**Unverified claims**

- “Ubuntu's `.profile` commonly includes `.bashrc`” (section 2): confirmed in the Debian laptop's `/etc/skel/.profile`; Ubuntu's own file was not opened in this pass (unverified).
- nano's key list (entry 8) was checked against the [nano manual](https://www.nano-editor.org/dist/latest/nano.html) for the current release, not the Spark's version 7.2.
- `q` leaving tmux scroll mode (entry 18): the manual lists `q` for vi-style keys and Escape for emacs-style keys; `q` under the default emacs-style keys was not run in this pass (unverified).

Next: [Day 0 primer: Python, uv and virtual environments →](00_primer_python_uv.md) (the required Day 0 chain is Linux/bash → Python/uv → Git → GPU, then [Chapter 0](00_foundations_ai_ml_deep_learning.md)).

---

**Author's note** (skip this; it describes the authoring sandbox, not your setup). The author ran the [run on the Spark] commands in a restricted CLI shell on the Spark; its process list differs from a normal host terminal, and the GPU survey was verified from the host environment. That shell reaches the Spark's own LAN address but cannot authenticate to it: `ssh -o BatchMode=yes -o ConnectTimeout=5 -o StrictHostKeyChecking=yes -o UpdateHostKeys=no learner@192.0.2.11 hostname` printed `learner@192.0.2.11: Permission denied (publickey,password).` This is not evidence that your laptop will fail. (`BatchMode=yes` disables interactive prompts, such as a password question, so a script fails instead of waiting.)
