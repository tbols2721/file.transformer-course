# Day 0 course: Git from the inside out, then Git for teams and enterprises

> **Level:** 101 → 301. Assumes the [90-minute Git primer](00_primer_git.md). Uses, but re-explains, parts of [Git and GitHub for research](00_git_and_github_for_research.md).
> **Goal:** explain every everyday Git command as a change to a small set of files and objects you can open and read with Python; then design, defend and operate the Git rules a team or an enterprise relies on: branching model, review, branch rules, code owners, signing, hooks, large files, releases, CI and audit.
> **Code:** [git_steps.py](../code/day0/git_teams/git_steps.py) (command line), [git_sandbox.py](../code/day0/git_teams/git_sandbox.py) (throwaway repositories and `.git` readers), [team_rules.py](../code/day0/git_teams/team_rules.py) (CODEOWNERS, commit-message and version rules), the 35 [examples](../code/day0/git_teams/examples/), and [test_git_steps.py](../code/day0/git_teams/test_git_steps.py). · notebook: [notebooks/nb00p_git_for_teams.ipynb](../notebooks/nb00p_git_for_teams.ipynb)
> **Time:** about 14–18 hours. Part A (Git from the inside) takes 7–9 hours at one section per sitting; Part B (teams and enterprises) takes 5–7 hours; the experiment, artefact and log take 2 hours.

This is the first of four lessons that form one section on building software the way companies do. Read them in this order:

1. **This lesson:** Git from the inside out, then Git for teams and enterprises.
2. [AWS from zero](00_aws_from_zero.md): accounts, identities, regions and the services an AI application uses.
3. [Terraform from zero](00_terraform_from_zero.md): infrastructure written as code and kept in a repository.
4. [AWS + Terraform + Git for enterprises](00_aws_terraform_git_enterprise.md): organisations, platforms, Bedrock and applications, held together by the Git rules you learn here.

The later lessons assume this one. Section B.15 (GitOps) is the bridge: it explains why the repository becomes the source of truth for infrastructure, which is the starting point of the Terraform lesson.

## How this lesson differs from the two Git lessons you already have

The [primer](00_primer_git.md) taught twenty everyday commands in a scratch repository. The [three-week research course](00_git_and_github_for_research.md) taught recovery, history rewriting, the `gh` command-line client and research workflows. This lesson does two things they do not do.

**Part A goes slower and deeper.** It rebuilds Git from its storage upward. You compute an object ID by hand, open the compressed object files with Python's `zlib`, read a branch as a plain text file, and print the commit graph before and after every command. The aim is that you never memorise a command again: you predict what it will do to the files under `.git`, then check.

**Part B is about other people.** A team needs rules about who may change what, how a change is reviewed, how a release is named, and how a mistake is found and undone. An enterprise needs the same rules enforced by a server, recorded in an audit log, and applied to hundreds of repositories. Part B teaches those rules and demonstrates each one locally.

Where the research course already covers a command well, this lesson links to its section and adds a slower or deeper view instead of repeating it.

**What you need to know first, in three sentences.** A *repository* is a folder of files plus Git's stored history, kept in a hidden `.git` folder. A *commit* is a saved snapshot of the files, with a message, an author and a link to the commit before it. A *branch* is a movable name that points at one commit. If any of those sentences is new, do the [primer](00_primer_git.md) first; it takes 90 minutes.

## How to run the examples, and why they are safe

Every example in this lesson is a Python program. Each one makes a new temporary folder (a *sandbox*), creates one or more practice repositories inside it, runs real Git commands there with Python's `subprocess` module, prints what happened, and deletes the folder. Nothing touches this tutorial's repository, your home folder or your Git settings. Section A.2 shows exactly how.

Run any example from the repository root in either of two ways. Both run the same file.

**[run here]**

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git_teams/git_steps.py --list
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git_teams/git_steps.py --demo three-areas
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git_teams/examples/a03_three_areas.py
```

The first command lists the 35 demonstration names. The second runs one demonstration by name. The third runs the file directly. You can also copy a Python block from this page into a file, or paste it into `.venv/bin/python` started at the repository root; the first line of every block, `sys.path.insert(0, "code/day0/git_teams")`, tells Python where to find the helper module.

**Labels.** **[run here]** marks output captured on the laptop on 2026-12-08 with Git 2.47.3 and Python 3.13.5. Every transcript in this lesson was printed by the example shown above it; the evidence folder (local/historical artifact omitted) keeps a copy of each, and the tests rerun every example and compare. **[from docs]** marks a fact taken from official documentation, with a link to the page and the access date 2026-12-08. **(unverified)** marks something not run or not confirmed in a primary source. **(my estimate)** marks a judgment. Blocks headed **In the shell** show the same Git commands the Python example ran, as you would type them in a terminal inside a throwaway repository; they were not run a second time, and their output is the transcript printed above them. Do not type them in this tutorial's own repository.

**Your object IDs will match these exactly.** A commit's ID depends on its author name, email and timestamp. The sandbox fixes all three: the author is `Ada Example <ada@example.invalid>`, and the clock starts at 2026-12-08 12:00:00 UTC and moves one minute forward each time a command can create a commit. So when you run an example you get the same IDs printed here. Rewriting an earlier commit with different file content, a message or an author creates a replacement commit. Replaying its descendants creates replacement IDs too, because each names its new parent. Editing a file and appending a commit leaves every existing commit unchanged. That property is the subject of Section A.4.

**Cost and undo.** These examples cost nothing but a few megabytes of temporary disk, for well under a second each. Each example deletes its own sandbox with `box.remove()`. If you stop an example halfway, delete the leftover folder: its name starts with `git-teams-` inside your system's temporary directory (`python -c "import tempfile; print(tempfile.gettempdir())"` prints where that is).

### 🧠 Think: the question behind this lesson

Who asked for Git, and why? **[from docs]** In 2005 the free licence of BitKeeper, the tool the Linux kernel used, was revoked, which "prompted the Linux development community (and in particular Linus Torvalds, the creator of Linux) to develop their own tool"; its goals were speed, a simple design, "strong support for non-linear development (thousands of parallel branches)", being "fully distributed", and handling projects as large as the kernel (Chacon and Straub (2014), [Pro Git, "A Short History of Git"](https://git-scm.com/book/en/v2/Getting-Started-A-Short-History-of-Git), accessed 2026-12-08). A common interpretation (mine, not the book's wording) is that a fully distributed tool cannot trust any one server, so it needs a way to check that two copies of history are identical. Naming every stored object by a hash of its content gives exactly that check, and that one decision explains most of Part A.

Part B asks a different question: once many people can each change a repository, what stops a careless or malicious change from reaching production? The answer is not "Git" alone. It is Git plus review, plus server-side rules, plus an audit trail.

The lesson's experiment (the 🔬 Do block near the end) measures one consequence of the design: how many test runs `git bisect` needs to find the commit that introduced a bug in a history of a given length.

Prediction: ____ (write it in your log before continuing). For a straight history of 64 commits where commits stay bad after one good-to-bad transition, the first is known good and the last known bad, what is the largest number of test runs `git bisect run` will need, over every possible position of the bad commit? Write one whole number and one sentence explaining why.

## Reading route

Part A, Git from the inside: [A.1 What version control is for](#a1) · [A.2 The sandbox](#a2) · [A.3 The three areas](#a3) · [A.4 A blob by hand](#a4) · [A.5 Trees and commits with zlib](#a5) · [A.6 A branch is a file](#a6) · [A.7 Tags](#a7) · [A.8 add and commit](#a8) · [A.9 switch](#a9) · [A.10 Fast-forward merge](#a10) · [A.11 Three-way merge](#a11) · [A.12 A conflict on purpose](#a12) · [A.13 rebase](#a13) · [A.14 reset](#a14) · [A.15 restore](#a15) · [A.16 revert](#a16) · [A.17 cherry-pick](#a17) · [A.18 stash](#a18) · [A.19 The reflog](#a19) · [A.20 Remotes](#a20) · [A.21 .gitignore](#a21) · [A.22 What Git must never store](#a22)

Part B, teams and enterprises: [B.1 Branching models](#b1) · [B.2 Commit messages](#b2) · [B.3 Pull requests and review](#b3) · [B.4 Branch rules](#b4) · [B.5 CODEOWNERS](#b5) · [B.6 Merge methods](#b6) · [B.7 Signing](#b7) · [B.8 Hooks](#b8) · [B.9 Monorepos, sparse and partial clones](#b9) · [B.10 Submodules and subtrees](#b10) · [B.11 Large files and LFS](#b11) · [B.12 Versions and releases](#b12) · [B.13 bisect](#b13) · [B.14 CI from Git events](#b14) · [B.15 GitOps](#b15) · [B.16 Access control and audit](#b16) · [B.17 Recovery playbook](#b17)

Each section follows the same pattern: **In plain words** (the idea before the jargon), **Say it aloud** (how to speak the command), **How to think** (the questions an experienced engineer asks, in order), **Worked example**, a **Python** example with its real output and the same commands as you would type them in a shell, **Common mistake** (with the real error message), and **Check yourself** with a worked solution hidden until you try.

# Part A — Git from the inside

<a id="a1"></a>
## A.1 What a version-control system is for

**In plain words.** A *version-control system* (VCS) keeps every saved version of a set of files, records who saved each version and why, and lets several people change the files at the same time without overwriting each other. Git is one VCS. Others you may meet are Subversion and Mercurial.

Without a VCS, people copy folders: `project_final`, `project_final2`, `project_final_REALLY`. That habit fails in four ways. You cannot tell what changed between two copies without comparing every file. You do not know why a change was made. Two people editing the same copy overwrite each other. And when something breaks, you cannot find which change broke it.

A VCS answers four questions, and every Git command serves one of them:

| Question | Git's answer | Where in this lesson |
|---|---|---|
| What exactly did the files contain at a given moment? | A commit is a complete snapshot, named by a hash of its content | A.4–A.8 |
| Who changed what, when and why? | Each commit records author, committer, timestamps and a message | A.5, B.2 |
| How do several people work at once? | Branches, merges, remotes | A.9–A.13, A.20 |
| How do I undo or find a mistake? | reset, restore, revert, the reflog, bisect | A.14–A.19, B.13 |

**Say it aloud.** "Git keeps snapshots, not differences. Every snapshot is named by a hash of what it contains."

**How to think.** Before any Git command, ask: (1) Which of the three areas (working tree, index, repository; Section A.3) will this read, and which will it change? (2) Will it create objects, move names, change the index or working files, or only read state? (3) Is the thing I am changing already shared with other people? The third question decides whether a command is safe, as later sections show.

**Worked example.** You edit `train.py`, run an experiment, and get a better score. A week later the score is worse and you do not know why. With a VCS you list the commits since the good run, compare the snapshot of the good day with today's, and read the messages. Without one, you guess.

**Python.** This section has no Git command yet. The sandbox in A.2 is the first example.

**Common mistake.** Treating Git as a backup system. Git keeps history only for what you commit, only on the machines that have a copy, and it does not keep ignored files (A.21). A laptop with uncommitted work and no remote has no backup.

**Check yourself.** Name the four questions a VCS answers, and say which one `git log` serves.

<details><summary>Worked solution</summary>

What did the files contain; who changed what, when and why; how do several people work at once; how do I undo or find a mistake. `git log` lists commits with their author, date and message, so it serves the second question, and by naming commits it gives you the handles you need for the first and fourth.

</details>

<a id="a2"></a>
## A.2 The sandbox: Git from Python without touching your setup

**In plain words.** Git reads settings from three places: a *system* file for every user of the machine, a *global* file for you (normally `~/.gitconfig`), and a *local* file inside each repository (`.git/config`). A practice script must not change the first two. Git lets a program redirect them with environment variables. An *environment variable* is a named text value that a program inherits from the program that started it.

**[from docs]** `GIT_CONFIG_GLOBAL` names a file to use "instead from global or system-level configuration files", and when it is set "neither `$HOME/.gitconfig` nor `$XDG_CONFIG_HOME/git/config` will be read". `GIT_CONFIG_NOSYSTEM` skips "the system-wide `$(prefix)/etc/gitconfig` file" and is meant "to create a predictable environment for a picky script" ([git manual, environment variables](https://git-scm.com/docs/git#_environment_variables), accessed 2026-12-08). `GIT_AUTHOR_DATE` sets "the date used for the author identity when creating commit or tag objects" (same page).

The sandbox in [git_sandbox.py](../code/day0/git_teams/git_sandbox.py) sets these variables for every Git command it runs:

| Variable | Sandbox value | Why |
|---|---|---|
| `HOME`, `XDG_CONFIG_HOME` | folders inside the sandbox | Git and SSH cannot find your real home files |
| `GIT_CONFIG_GLOBAL` | an empty file inside the sandbox | `git config --global` writes there, not to your `~/.gitconfig` |
| `GIT_CONFIG_NOSYSTEM` | `1` | `/etc/gitconfig` is ignored |
| `GIT_AUTHOR_*`, `GIT_COMMITTER_*` | `Ada Example`, `ada@example.invalid`, a fixed clock | IDs are reproducible |
| `GIT_EDITOR`, `GIT_PAGER`, `GIT_TERMINAL_PROMPT` | `true`, `cat`, `0` | Git never waits for you to type |
| `LC_ALL`, `TZ` | `C`, `UTC` | messages and dates print the same everywhere |

It also removes variables such as `GIT_DIR`, `GIT_COMMON_DIR` and `GIT_WORK_TREE` from the inherited environment, because they would redirect Git to a different repository.

**Say it aloud.** "`GIT_CONFIG_GLOBAL` equals a temp file" reads as "Git's global settings live in this temporary file for this process only."

**How to think.** Before running anything that changes Git state in a script, ask: which repository will it act on (the current directory, or `GIT_DIR`)? Which configuration files will it read and write? Can it prompt for input and hang? The sandbox answers all three explicitly.

**The core of the helper, line by line.** Here is the heart of `Sandbox.run`, simplified. Read it once; every later example calls it.

```text
env = {k: v for k, v in os.environ.items() if k not in _REDIRECTING}   # copy, minus GIT_DIR etc.
env.update({"HOME": ..., "GIT_CONFIG_GLOBAL": ..., "GIT_CONFIG_NOSYSTEM": "1", ...})
proc = subprocess.run(["git", *args], cwd=repo_folder, env=env,
                      capture_output=True, text=True)
```

Line one copies your environment but drops the variables that could redirect Git. Line two overrides the settings in the table. Line three starts `git` as a separate program: `cwd` is the folder it runs in, `env` is its environment, `capture_output=True` collects what it prints instead of showing it, and `text=True` decodes the bytes to a Python string. `proc.returncode` is Git's exit status: 0 means success.

On top of that, the `Repo` object gives four conveniences: `repo.git(...)` runs Git and returns its output as text; `repo.show(...)` prints `$ git ...` and the output, like a terminal; `repo.graph()` prints the commit graph; `repo.areas(...)` prints the three-areas table of A.3. `box.clean()` replaces the random temporary path with `$SANDBOX` so transcripts are stable.

**Worked example.** The example below asks Git to write a *global* setting. In a normal shell, that line would edit your `~/.gitconfig`. Here it writes into the sandbox's file, and `--show-origin` proves it by printing the file each setting came from.

**Python** ([a01_isolation.py](../code/day0/git_teams/examples/a01_isolation.py), demo `isolation`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
env = box.env()
for name in ("HOME", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "GIT_AUTHOR_DATE"):
    print(f"{name:20} = {box.clean(env[name])}")
repo = box.init("first")
repo.show("config", "--global", "user.name", "Should Stay In The Sandbox")
repo.show("config", "--show-origin", "--global", "--list")
print("real ~/.gitconfig touched?", "no: the global file is", box.clean(str(box.global_config)))
box.remove()
```

**[run here]** `git_steps.py --demo isolation` printed:

```text
HOME                 = $SANDBOX/home
GIT_CONFIG_GLOBAL    = $SANDBOX/global.gitconfig
GIT_CONFIG_NOSYSTEM  = 1
GIT_AUTHOR_DATE      = 1796731200 +0000
$ git config --global user.name 'Should Stay In The Sandbox'
$ git config --show-origin --global --list
file:$SANDBOX/global.gitconfig	user.name=Should Stay In The Sandbox
real ~/.gitconfig touched? no: the global file is $SANDBOX/global.gitconfig
```

The same settings in a self-contained shell example **(unverified as a shell run)**. The Python sandbox has already been deleted; it did not set a variable in your shell. Create a separate temporary folder, and pass an empty environment with only the settings below to a child shell. Its settings disappear when it exits:

```bash
git_teams_sandbox=$(mktemp -d)
mkdir -p "$git_teams_sandbox/home"
env -i PATH="$PATH" HOME="$git_teams_sandbox/home" \
  XDG_CONFIG_HOME="$git_teams_sandbox/home/.config" \
  GIT_CONFIG_GLOBAL="$git_teams_sandbox/global.gitconfig" GIT_CONFIG_NOSYSTEM=1 \
  bash --noprofile --norc -c '
    git config --global user.name "Should Stay In The Sandbox"
    git config --show-origin --global --list
  '
rm "$git_teams_sandbox/global.gitconfig"
rmdir "$git_teams_sandbox/home" "$git_teams_sandbox"
```

The date `1796731200 +0000` is the number of seconds since 1970-01-01 00:00 UTC (the *Unix epoch*) followed by the time-zone offset; it is 2026-12-08 12:00:00 UTC. Git stores dates in that form inside commits, as A.5 shows.

Next, an empty repository. `git init` creates the `.git` folder and nothing else.

**Python** ([a02_init.py](../code/day0/git_teams/examples/a02_init.py), demo `init`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
box.run(["git", "init", "-b", "main", "demo"])
repo = box.init("demo")          # running init again on the same folder is safe
top = sorted(p.name for p in repo.git_dir.iterdir())
print("inside .git:", top)
print("HEAD file  :", (repo.git_dir / "HEAD").read_text().strip())
objects = [p for p in (repo.git_dir / "objects").rglob("*") if p.is_file()]
print("object files so far:", len(objects))
repo.show("status")
box.remove()
```

**[run here]** `git_steps.py --demo init` printed:

```text
inside .git: ['HEAD', 'branches', 'config', 'description', 'hooks', 'info', 'objects', 'refs']
HEAD file  : ref: refs/heads/main
object files so far: 0
$ git status
On branch main

No commits yet

nothing to commit (create/copy files and use "git add" to track)
```

Read the list: `HEAD` (which branch you are on), `config` (local settings), `objects` (the content store, empty so far), `refs` (branch and tag names), `hooks` (sample scripts, Section B.8), `info` (local ignore rules, A.21). Running `git init` a second time on the same folder printed nothing harmful: it "reinitialises" and keeps existing data.

**Common mistake.** Running practice commands inside another repository. If your scratch folder sits inside this tutorial's folder, `git status` there may report the *outer* repository, and `git add` may stage files in it. The sandbox avoids this by creating folders under the system temporary directory. Always check with `git rev-parse --show-toplevel`, which prints the root of the repository Git thinks you are in.

**Check yourself.** A script sets `GIT_CONFIG_GLOBAL=/tmp/x.cfg` and runs `git config --global core.editor nano`. Which file changes? Does `~/.gitconfig` still affect that script's Git commands?

<details><summary>Worked solution</summary>

`/tmp/x.cfg` changes. `~/.gitconfig` is not read at all for that process, because when `GIT_CONFIG_GLOBAL` is set "neither `$HOME/.gitconfig` nor `$XDG_CONFIG_HOME/git/config` will be read". Other processes, such as your normal shell, still use `~/.gitconfig`, because environment variables apply only to the process that has them and the programs it starts.

</details>

<a id="a3"></a>
## A.3 The three areas: working tree, index, repository

**In plain words.** A file in a Git project can exist in three places at once, with three different contents:

- the **working tree**: the ordinary file on disk that your editor opens;
- the **index** (also called the **staging area**): Git's proposal for the next commit, stored in the file `.git/index`;
- the **repository**: the committed snapshots in `.git/objects`; **HEAD** names the commit you are on.

`git add` copies a file from the working tree into the index. `git commit` turns the whole index into a new snapshot and moves the branch to it. Nothing else happens automatically. The research course shows the three areas in its [§1.1](00_git_and_github_for_research.md#11-objects-the-database-beneath-your-files); here you watch them change after every command.

**Say it aloud.** `git add notes.txt` is "stage notes dot t-x-t", meaning "copy its current contents into the index". `git status --short` prints two letters per file: **[from docs]** "X shows the status of the index, and Y shows the status of the working tree" ([git-status, short format](https://git-scm.com/docs/git-status#_short_format), accessed 2026-12-08). Read `MM` as "modified in the index, and modified again in the working tree".

**How to think.** For each command, ask: which area does it read from, and which does it write to? `add`: reads working tree, writes index. `commit`: reads index, writes repository and moves the branch. `restore` (A.15): writes working tree or index from another area. `reset` (A.14): moves the branch and optionally overwrites index and working tree.

**Worked example.** Write a file, stage it, commit it, then edit, stage, and edit again. After step 4 the three areas hold three different texts: `draft three` on disk, `draft two` staged, `draft one` committed. A commit made now would save `draft two`, not what you see in the editor.

**Python** ([a03_three_areas.py](../code/day0/git_teams/examples/a03_three_areas.py), demo `three-areas`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("areas")

print("1. write notes.txt in the editor (working tree only)")
repo.write("notes.txt", "draft one\n")
repo.areas("notes.txt")
repo.show("status", "--short")

print("\n2. git add notes.txt (copy the working version into the index)")
repo.git("add", "notes.txt")
repo.areas("notes.txt")
repo.show("status", "--short")

print("\n3. git commit (save the index as a snapshot; HEAD now has it)")
repo.git("commit", "-q", "-m", "Add notes")
repo.areas("notes.txt")
repo.show("status", "--short")

print("\n4. edit, add, then edit again: three different versions at once")
repo.write("notes.txt", "draft two\n")
repo.git("add", "notes.txt")
repo.write("notes.txt", "draft three\n")
repo.areas("notes.txt")
repo.show("status", "--short")
box.remove()
```

**[run here]** `git_steps.py --demo three-areas` printed:

```text
1. write notes.txt in the editor (working tree only)
| path      | working tree | index (staged) | HEAD commit |
|-----------|--------------|----------------|-------------|
| notes.txt | draft one\n  | -              | -           |
$ git status --short
?? notes.txt

2. git add notes.txt (copy the working version into the index)
| path      | working tree | index (staged) | HEAD commit |
|-----------|--------------|----------------|-------------|
| notes.txt | draft one\n  | draft one\n    | -           |
$ git status --short
A  notes.txt

3. git commit (save the index as a snapshot; HEAD now has it)
| path      | working tree | index (staged) | HEAD commit |
|-----------|--------------|----------------|-------------|
| notes.txt | draft one\n  | draft one\n    | draft one\n |
$ git status --short

4. edit, add, then edit again: three different versions at once
| path      | working tree  | index (staged) | HEAD commit |
|-----------|---------------|----------------|-------------|
| notes.txt | draft three\n | draft two\n    | draft one\n |
$ git status --short
MM notes.txt
```

The table is printed by `repo.areas("notes.txt")`. It reads the working file with Python, the index with `git show :notes.txt` (a colon with no commit means "the index"), and the commit with `git show HEAD:notes.txt`. A dash means the file does not exist there.

The same steps in a shell:

```bash
printf 'draft one\n' > notes.txt;   git status --short
git add notes.txt;                   git status --short
git commit -q -m 'Add notes';        git status --short
printf 'draft two\n' > notes.txt;  git add notes.txt;  printf 'draft three\n' > notes.txt
git status --short
```

**Common mistake.** Believing `git commit` saves what is on screen. In step 4, `git commit -m ...` would record `draft two`. Use `git diff` (working tree against index) and `git diff --cached` (index against HEAD) before committing; both differences show up as `MM`.

**Check yourself.** After step 4, you run `git add notes.txt` once more. Fill in the three columns of the table.

<details><summary>Worked solution</summary>

`add` copies the working tree into the index, so working tree `draft three\n`, index `draft three\n`, HEAD `draft one\n`. `git status --short` would print `M ` (modified in the index, nothing more in the working tree).

</details>

<a id="a4"></a>
## A.4 Content-addressed objects: compute a blob's ID by hand

**In plain words.** Git stores file contents as **blobs** (short for binary large object). A blob holds the bytes of a file and nothing else: no name, no date. Git names each blob by a *hash* of its content. A **hash function** turns any sequence of bytes into a fixed-length number; the same input always gives the same number, and a small change usually changes many output bits. Different inputs can still share a hash; that is a **collision**. A **bit** is a binary digit, 0 or 1. A **byte** holds 8 bits. A **hexadecimal digit** is one of `0`–`9` or `a`–`f`: 16 possible values, the same as 4 bits (`2⁴ = 16`). Git's classic hash is SHA-1, which produces 160 bits. Thus its written form needs `160 / 4 = 40` hexadecimal digits. Storing things under names computed from their content is called **content addressing**.

**[from docs]** Git "constructs a header which starts by identifying the type of object — in this case, a blob. To that first part of the header, Git adds a space followed by the size in bytes of the content, and adding a final null byte"; it then hashes header plus content ([Pro Git, Git Objects](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects#_objects), accessed 2026-12-08). `git hash-object` "computes the object ID value for an object with specified type with the contents of the named file" ([git-hash-object](https://git-scm.com/docs/git-hash-object#_description), accessed 2026-12-08).

**Say it aloud.** The stored bytes `blob 6\0hello\n` read as "the word blob, a space, six, a null byte, then h-e-l-l-o newline". "The blob ID is the SHA-1 of the header plus the content."

**How to think.** (1) What exact bytes does the file contain, including the final newline? (2) What is their length in bytes? (3) Build the header. (4) Hash header plus content. If two files have identical bytes, they have the same blob, whatever their names. If one byte differs, the hash usually changes in many places; this is not a guarantee that collisions cannot occur.

**Worked example.** `hello\n` is six bytes: `h`, `e`, `l`, `l`, `o`, and the newline character. The header is `blob 6` followed by one zero byte. The stored bytes are `blob 6\0hello\n`, thirteen bytes in total. Their SHA-1 is the blob ID.

**Python** ([a04_blob_by_hand.py](../code/day0/git_teams/examples/a04_blob_by_hand.py), demo `blob-by-hand`):

```python
import hashlib
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

content = b"hello\n"                                  # 6 bytes: h e l l o newline
header = b"blob " + str(len(content)).encode() + b"\0"
store = header + content
print("stored bytes :", store)
print("by hand sha1 :", hashlib.sha1(store).hexdigest())

box = Sandbox.create()
repo = box.init("hash")
repo.write("greeting.txt", "hello\n")
print("git says     :", repo.git("hash-object", "greeting.txt"))
print("one byte more:", repo.git("hash-object", "--stdin", stdin="hello!\n"))
box.remove()
```

**[run here]** `git_steps.py --demo blob-by-hand` printed:

```text
stored bytes : b'blob 6\x00hello\n'
by hand sha1 : ce013625030ba8dba906f756967f9e9ca394464a
git says     : ce013625030ba8dba906f756967f9e9ca394464a
one byte more: 4effa19f4f75f846c3229b9dbdbad14eff362f32
```

Python and Git agree: `ce01362...`. Adding a single `!` gives `4effa19...`, unrelated to the first. In the shell:

```bash
printf 'hello\n' | git hash-object --stdin
printf 'blob 6\0hello\n' | sha1sum
```

**SHA-1 and SHA-256 repositories.** SHA-1 is no longer considered collision-resistant, so Git can also create repositories that use SHA-256, which produces 64 hexadecimal digits. **[from docs]** `git init --object-format` accepts "`sha1` and (if enabled) `sha256`. `sha1` is the default", and "At present, there is no interoperability between SHA-256 repositories and SHA-1 repositories" ([git-init](https://git-scm.com/docs/git-init#Documentation/git-init.txt---object-formatformat), accessed 2026-12-08). The design document adds: "Until Git protocol gains SHA-256 support, using SHA-256 based storage on public-facing Git servers is strongly discouraged" ([hash-function-transition](https://git-scm.com/docs/hash-function-transition#_overview), accessed 2026-12-08). The same recipe works with the other hash:

**Python** ([a05_sha256_repo.py](../code/day0/git_teams/examples/a05_sha256_repo.py), demo `sha256-repo`):

```python
import hashlib
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, blob_id

box = Sandbox.create()
repo = box.init("modern", "--object-format=sha256")
print("object format:", repo.git("rev-parse", "--show-object-format"))
repo.write("greeting.txt", "hello\n")
print("git says     :", repo.git("hash-object", "greeting.txt"))
print("by hand      :", blob_id(b"hello\n", "sha256"))
print("hex digits   :", len(blob_id(b"hello\n", "sha256")), "vs", len(blob_id(b"hello\n")), "for sha1")
box.remove()
```

**[run here]** `git_steps.py --demo sha256-repo` printed:

```text
object format: sha256
git says     : 2cf8d83d9ee29543b34a87727421fdecb7e3f3a183d337639025de576db9ebb4
by hand      : 2cf8d83d9ee29543b34a87727421fdecb7e3f3a183d337639025de576db9ebb4
hex digits   : 64 vs 40 for sha1
```

So a team cannot mix the two formats in one project today; choose before the first commit. Whether your hosting service accepts SHA-256 repositories is a question for its own documentation (unverified here).

**Common mistake.** Forgetting the trailing newline. `echo hello` prints `hello\n`, but many editors can save a file without the last newline, which gives a five-byte blob with a different ID. Another: hashing the file's *name*; names live in trees (A.5), not in blobs.

**Check yourself.** Write, by hand, the exact header for a blob whose content is the 12 bytes `print('hi')\n`. Then confirm with `blob_id(b"print('hi')\n")` from `git_sandbox`.

<details><summary>Worked solution</summary>

Count: `p r i n t ( ' h i ' )` is 11 characters plus the newline, 12 bytes. The header is `blob 12\0`. The ID is `hashlib.sha1(b"blob 12\0print('hi')\n").hexdigest()`; `blob_id` computes exactly this. Section A.5's tree shows the same file inside `src/`.

</details>

<a id="a5"></a>
## A.5 Trees and commits, read twice: with `git cat-file` and with `zlib`

**In plain words.** A **tree** is a directory listing: for each entry it stores a *mode* (file, executable file, directory, link), a name, and the ID of a blob or another tree. A **commit** stores the ID of one root tree, the IDs of its parent commits, the author and committer with timestamps, and the message. Git writes each object to `.git/objects/` as a *loose object*: the header and content, compressed with zlib, in a file whose path is the ID split after two characters.

**[from docs]** Pro Git: "Git compresses the new content with zlib", and the path is "the first two characters of the SHA-1 value being the subdirectory name, and the last 38 characters being the filename within that directory" ([Pro Git, Git Objects](https://git-scm.com/book/en/v2/Git-Internals-Git-Objects#_objects), accessed 2026-12-08). Later, `git gc` packs many objects into *packfiles* to save space ([Pro Git, Packfiles](https://git-scm.com/book/en/v2/Git-Internals-Packfiles#_packfiles), accessed 2026-12-08), so on an old repository not every object is a loose file.

**Say it aloud.** "A commit points to a tree; a tree points to blobs and other trees; a commit also points to its parents." `git cat-file -p HEAD` reads as "print the object HEAD names, pretty-printed".

**How to think.** To read any object: find its ID, open `.git/objects/<first two>/<rest>`, inflate with zlib, split at the first null byte into header and body, then interpret the body by type. A tree body is binary (each entry is `mode name\0` followed by 20 raw ID bytes); a commit body is text.

**Worked example.** Commit `greeting.txt` and `src/app.py`. The root tree has two entries: the blob `greeting.txt` and the tree `src`. The commit has no parent line because it is the first commit.

**Python** ([a06_loose_objects.py](../code/day0/git_teams/examples/a06_loose_objects.py), demo `loose-objects`):

```python
import zlib
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, loose_path, read_object, parse_tree

box = Sandbox.create()
repo = box.init("objects")
repo.write("greeting.txt", "hello\n")
repo.write("src/app.py", "print('hi')\n")
repo.git("add", ".")
repo.git("commit", "-q", "-m", "First snapshot")

blob = repo.git("rev-parse", "HEAD:greeting.txt")
path = loose_path(repo, blob)
print("blob file    :", path.relative_to(repo.path))
print("on disk      :", len(path.read_bytes()), "compressed bytes")
print("inflated     :", zlib.decompress(path.read_bytes()))

tree = repo.git("rev-parse", "HEAD^{tree}")
kind, size, body = read_object(repo, tree)
print("\ntree", tree[:7], "read by Python:")
for mode, name, oid in parse_tree(body):
    print(f"  {mode:>6} {name:14} {oid[:7]}")
repo.show("cat-file", "-p", "HEAD^{tree}")

kind, size, body = read_object(repo, repo.git("rev-parse", "HEAD"))
print("\ncommit read by Python (", kind, size, "bytes ):")
print(body.decode().rstrip())
repo.show("cat-file", "-p", "HEAD")
box.remove()
```

**[run here]** `git_steps.py --demo loose-objects` printed:

```text
blob file    : .git/objects/ce/013625030ba8dba906f756967f9e9ca394464a
on disk      : 21 compressed bytes
inflated     : b'blob 6\x00hello\n'

tree fd7ce3c read by Python:
  100644 greeting.txt   ce01362
   40000 src            755d89e
$ git cat-file -p HEAD^{tree}
100644 blob ce013625030ba8dba906f756967f9e9ca394464a	greeting.txt
040000 tree 755d89e1c086583a7bef11c39dbdd6859858a3f6	src

commit read by Python ( commit 181 bytes ):
tree fd7ce3c11d71645839dad0f727b00e1d50608ce6
author Ada Example <ada@example.invalid> 1796731260 +0000
committer Ada Example <ada@example.invalid> 1796731260 +0000

First snapshot
$ git cat-file -p HEAD
tree fd7ce3c11d71645839dad0f727b00e1d50608ce6
author Ada Example <ada@example.invalid> 1796731260 +0000
committer Ada Example <ada@example.invalid> 1796731260 +0000

First snapshot
```

Five things to notice. The blob file `.git/objects/ce/0136...` holds 21 compressed bytes, which inflate to exactly the 13 bytes you hashed in A.4. Python's tree reader prints mode `40000` for the directory; `cat-file` pads it to `040000` for display, but the stored bytes have no leading zero. The commit holds a tree ID, not a list of files. The author line ends with the epoch time `1796731260`, one minute after the sandbox start, because the commit advanced the clock. And Python's reading of the commit equals `git cat-file -p` byte for byte.

In the shell:

```bash
git rev-parse HEAD:greeting.txt          # the blob's ID
git cat-file -t HEAD^{tree}              # prints: tree
git cat-file -p HEAD^{tree}
git cat-file -p HEAD
python3 -c "import zlib,sys; print(zlib.decompress(open(sys.argv[1],'rb').read()))" \
    .git/objects/ce/013625030ba8dba906f756967f9e9ca394464a
```

`HEAD^{tree}` reads "the tree of the commit HEAD names".

**Common mistake.** Expecting a commit to store differences. It stores a full snapshot (through trees). Diffs are computed when you ask for them. A second commit that changes only `greeting.txt` reuses the `src` tree object unchanged, which is why snapshots are cheap.

**Check yourself.** You change `src/app.py` and commit. Which objects are new: the `greeting.txt` blob, the `app.py` blob, the `src` tree, the root tree, the commit?

<details><summary>Worked solution</summary>

New: the `app.py` blob (new content), the `src` tree (one entry's ID changed), the root tree (the `src` entry's ID changed), and the commit. Reused: the `greeting.txt` blob. A change ripples upward from the file to the root, and nowhere else.

</details>

<a id="a6"></a>
## A.6 A branch is a file containing a commit ID; HEAD points at a branch

**In plain words.** A **ref** (reference) is a name for an object. A branch is a ref stored as a small text file under `.git/refs/heads/`; the file contains one commit ID. **HEAD** is a file that normally contains not an ID but the name of a branch, such as `ref: refs/heads/main`. A ref that contains another ref's name is a **symbolic ref**. When you commit, Git writes the new commit's ID into the branch file that HEAD names. If HEAD contains a raw commit ID instead, you are in **detached HEAD** state: new commits belong to no branch.

**[from docs]** Pro Git: "a branch in Git is a simple pointer or reference to the head of a line of work"; the HEAD file "is a symbolic reference to the branch you're currently on" ([Pro Git, Git References](https://git-scm.com/book/en/v2/Git-Internals-Git-References#_git_refs), accessed 2026-12-08).

**Say it aloud.** "HEAD points to main; main points to commit af80633." "Detached HEAD" is "HEAD points straight at a commit, not at a branch."

**How to think.** Creating a branch writes one small file; it copies no project files. Switching branches rewrites HEAD and updates your working tree. Committing advances only the branch HEAD names. So ask: what does HEAD contain right now? That tells you which name a commit will move.

**Worked example.** One commit on `main`. `git branch experiment` creates `refs/heads/experiment` with the same ID. `git switch experiment` rewrites HEAD. A commit then moves `experiment` and leaves `main` behind. `git switch --detach af80633` writes the bare ID into HEAD.

**Python** ([a07_refs_head.py](../code/day0/git_teams/examples/a07_refs_head.py), demo `refs-head`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, read_ref

box = Sandbox.create()
repo = box.init("refs")
first = repo.commit_file("a.txt", "one\n", "First")
print("HEAD              :", read_ref(repo, "HEAD"))
print("refs/heads/main   :", read_ref(repo, "refs/heads/main"))

repo.git("branch", "experiment")
print("\nafter `git branch experiment`:")
print("refs/heads/experiment:", read_ref(repo, "refs/heads/experiment"))

repo.git("switch", "-q", "experiment")
print("\nafter `git switch experiment`:")
print("HEAD              :", read_ref(repo, "HEAD"))

repo.commit_file("a.txt", "two\n", "Second, on experiment")
print("\nafter one commit on experiment:")
print("refs/heads/experiment:", read_ref(repo, "refs/heads/experiment")[:7])
print("refs/heads/main      :", read_ref(repo, "refs/heads/main")[:7])

repo.git("switch", "-q", "--detach", first)
print(f"\nafter `git switch --detach {first}`:")
print("HEAD              :", read_ref(repo, "HEAD")[:7], "(a raw commit ID: detached)")
repo.show("status")
box.remove()
```

**[run here]** `git_steps.py --demo refs-head` printed:

```text
HEAD              : ref: refs/heads/main
refs/heads/main   : af80633abaabffd955c2189cc30e923ac0796c54

after `git branch experiment`:
refs/heads/experiment: af80633abaabffd955c2189cc30e923ac0796c54

after `git switch experiment`:
HEAD              : ref: refs/heads/experiment

after one commit on experiment:
refs/heads/experiment: 975facc
refs/heads/main      : af80633

after `git switch --detach af80633`:
HEAD              : af80633 (a raw commit ID: detached)
$ git status
HEAD detached at af80633
nothing to commit, working tree clean
```

`read_ref` opens `.git/HEAD` or `.git/refs/heads/<name>` with plain Python. In a large repository Git may move refs into a single file, `.git/packed-refs`; `read_ref` falls back to it, and `git rev-parse <name>` always works.

In the shell:

```bash
cat .git/HEAD;  cat .git/refs/heads/main
git branch experiment;  git switch experiment;  cat .git/HEAD
git switch --detach af80633;  cat .git/HEAD;  git status
```

**Common mistake.** Committing in detached HEAD state and then switching away. Those commits are reachable from no branch and will eventually be deleted (A.19). Git warns you; the fix is `git switch -c rescue` *before* leaving, which creates a branch at the current commit.

**Check yourself.** HEAD contains `ref: refs/heads/main`, and `refs/heads/main` contains commit C. You run `git commit` and Git creates commit D. Which files change?

<details><summary>Worked solution</summary>

`refs/heads/main` now contains D. `HEAD` still contains `ref: refs/heads/main`, unchanged. New object files appear for D, its tree and any new blobs. The index file is rewritten too, but its content already matched D's tree.

</details>

<a id="a7"></a>
## A.7 Tags: a fixed name, or a signed-off object

**In plain words.** A **tag** is a ref under `.git/refs/tags/` that is not supposed to move. A **lightweight tag** is just that file, containing a commit ID. An **annotated tag** is a fourth kind of object (after blob, tree and commit): it records the target ID, the tag name, the tagger, a date and a message, and the ref points at this tag object.

**[from docs]** "Annotated tags are meant for release while lightweight tags are meant for private or temporary object labels" ([git-tag](https://git-scm.com/docs/git-tag#_description), accessed 2026-12-08).

**Say it aloud.** `git tag -a v0.1.0 -m "First tagged result"` reads "create an annotated tag named v-zero-point-one-point-zero with this message". "Peel the tag" means "follow it to the commit it names": `v0.1.0^{commit}`.

**How to think.** Will other people rely on this name, for a release or a paper result? Use an annotated tag (or a signed one, B.7). Is it a private bookmark? A lightweight tag is fine.

**Worked example.** Both tags below name the same commit `0c06e36`. The lightweight ref file contains that commit ID; the annotated ref contains `31e78c8`, the ID of a tag object, which in turn names the commit.

**Python** ([a08_tags.py](../code/day0/git_teams/examples/a08_tags.py), demo `tags`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, read_ref, read_object

box = Sandbox.create()
repo = box.init("tags")
repo.commit_file("model.cfg", "layers=2\n", "Add config")
commit = repo.git("rev-parse", "HEAD")

repo.git("tag", "light-v0")                                   # lightweight
repo.git("tag", "-a", "v0.1.0", "-m", "First tagged result")  # annotated

print("commit ID              :", commit[:7])
print("refs/tags/light-v0     :", read_ref(repo, "refs/tags/light-v0")[:7])
tag_id = read_ref(repo, "refs/tags/v0.1.0")
print("refs/tags/v0.1.0       :", tag_id[:7])
print("type of each           :", repo.git("cat-file", "-t", "light-v0"), "/", repo.git("cat-file", "-t", "v0.1.0"))
kind, size, body = read_object(repo, tag_id)
print("\nannotated tag object read by Python:")
print(body.decode().rstrip())
print("\npeeled to a commit     :", repo.git("rev-parse", "v0.1.0^{commit}")[:7])
box.remove()
```

**[run here]** `git_steps.py --demo tags` printed:

```text
commit ID              : 0c06e36
refs/tags/light-v0     : 0c06e36
refs/tags/v0.1.0       : 31e78c8
type of each           : commit / tag

annotated tag object read by Python:
object 0c06e3680b4d68f569dd462421748eb23eb41e4f
type commit
tag v0.1.0
tagger Ada Example <ada@example.invalid> 1796731380 +0000

First tagged result

peeled to a commit     : 0c06e36
```

In the shell:

```bash
git tag light-v0
git tag -a v0.1.0 -m 'First tagged result'
cat .git/refs/tags/light-v0 .git/refs/tags/v0.1.0
git cat-file -t light-v0;  git cat-file -t v0.1.0;  git cat-file -p v0.1.0
```

**Common mistake.** Moving a published tag (`git tag -f`). Anyone who already fetched the old tag keeps it, so two people now mean different code by one name. Make a new version (B.12) instead.

**Check yourself.** Why does the annotated tag have a different ID from the commit, while the lightweight tag does not?

<details><summary>Worked solution</summary>

The annotated tag is its own object with its own content (target, name, tagger, date, message), so it hashes to its own ID. The lightweight tag creates no object; its ref file simply contains the commit's ID.

</details>

<a id="a8"></a>
## A.8 `add` and `commit` grow a graph of commits

**In plain words.** Every commit except the first names one or more parents. Following parent links from a branch backwards visits the branch's whole history. Drawn on paper, commits are dots and parent links are lines; this drawing is the **commit graph**. `git add` creates blob objects; `git commit` creates trees and one commit object, then moves the current branch to it. No existing object changes: these commands add objects, update the index and move the branch name.

**Say it aloud.** `git log --graph --oneline` is "show the commit graph, one line per commit". In the graph, `(HEAD -> main)` reads "HEAD points to main, and main points here".

**How to think.** After any command, ask: which new objects exist, and which names moved? For a commit: one new commit object (plus trees and blobs), and the current branch moved forward by one.

**Worked example.** Two commits exist. A third commit adds one row to `data.csv`. The graph gains one dot at the top; `main` moves to it; the older commits keep their IDs. Then the example walks the parent links by hand, reading each commit's `parent` line, until it reaches the root commit, which has none.

**Python** ([a09_commit_graph.py](../code/day0/git_teams/examples/a09_commit_graph.py), demo `commit-graph`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("graph")
repo.commit_file("data.csv", "x\n1\n", "Add data")
repo.commit_file("data.csv", "x\n1\n2\n", "Add a second row")
print("graph before:")
repo.graph()

repo.write("data.csv", "x\n1\n2\n3\n")
repo.git("add", "data.csv")
repo.show("commit", "-m", "Add a third row")
print("\ngraph after:")
repo.graph()

print("\nfollow the parent pointers by hand:")
oid = repo.git("rev-parse", "HEAD")
while True:
    body = repo.git("cat-file", "-p", oid)
    parents = [line.split()[1] for line in body.splitlines() if line.startswith("parent ")]
    print(oid[:7], body.splitlines()[-1], "-> parents:", [p[:7] for p in parents])
    if not parents:
        break
    oid = parents[0]
box.remove()
```

**[run here]** `git_steps.py --demo commit-graph` printed:

```text
graph before:
* 487b9e5 Add a second row (HEAD -> main)
* 613d2c1 Add data
$ git commit -m 'Add a third row'
[main db813df] Add a third row
 1 file changed, 1 insertion(+)

graph after:
* db813df Add a third row (HEAD -> main)
* 487b9e5 Add a second row
* 613d2c1 Add data

follow the parent pointers by hand:
db813df Add a third row -> parents: ['487b9e5']
487b9e5 Add a second row -> parents: ['613d2c1']
613d2c1 Add data -> parents: []
```

`repo.graph()` runs `git log --graph --all --format='%h %s%d'`: `%h` is the short ID, `%s` the subject line of the message, `%d` the names pointing at that commit. In the shell:

```bash
git log --graph --oneline --all --decorate
git add data.csv && git commit -m 'Add a third row'
git cat-file -p HEAD | grep '^parent'
```

**Common mistake.** Thinking `git commit --amend` edits a commit. Objects never change, because changing content would change the ID. `--amend` makes a *new* commit with the old one's parent and moves the branch to it; the old commit still exists until it is cleaned up (A.19).

**Check yourself.** In the transcript, the commit `db813df` has parent `487b9e5`. If you had committed the same change with a different message, would `487b9e5` change? Would `db813df`?

<details><summary>Worked solution</summary>

`487b9e5` would not change: it already exists, and nothing about it is recomputed. The new commit would get a different ID than `db813df`, because the message is part of the commit object that is hashed.

</details>

<a id="a9"></a>
## A.9 `switch`: move HEAD and rewrite the working tree

**In plain words.** `git switch <branch>` points HEAD at another branch and makes the index and working tree match that branch's snapshot. **[from docs]** Its manual says: "Switch to a specified branch. The working tree and the index are updated to match the branch." ([git-switch](https://git-scm.com/docs/git-switch), accessed 2026-12-08). `git switch -c <name>` creates the branch first. The older command `git checkout` does this too, among several other jobs; `switch` and `restore` (A.15) split those jobs into two clearer commands.

**Say it aloud.** `git switch -c tune` is "create the branch tune here and switch to it".

**How to think.** Before switching, ask: do I have uncommitted changes, and would the switch overwrite them? If a file you edited differs between the two branches, Git refuses rather than destroy your edit. If the edit does not conflict, Git carries it over to the new branch, still uncommitted.

**Worked example.** `config.txt` says `lr=0.1` on `main` and `lr=0.01` on `tune`. Switching rewrites the file on disk each time. Then an uncommitted edit (`lr=0.05`) makes the switch to `main` unsafe, and Git refuses.

**Python** ([a10_switch.py](../code/day0/git_teams/examples/a10_switch.py), demo `switch`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("switch")
repo.commit_file("config.txt", "lr=0.1\n", "Add config")
repo.git("switch", "-q", "-c", "tune")
repo.commit_file("config.txt", "lr=0.01\n", "Lower the learning rate")

repo.show("switch", "main")
print("config.txt on main :", repo.read("config.txt").strip())
repo.show("switch", "tune")
print("config.txt on tune :", repo.read("config.txt").strip())

print("\nan uncommitted edit that would be overwritten blocks the switch:")
repo.write("config.txt", "lr=0.05\n")
repo.show("switch", "main", check=False)
box.remove()
```

**[run here]** `git_steps.py --demo switch` printed:

```text
$ git switch main
Switched to branch 'main'
config.txt on main : lr=0.1
$ git switch tune
Switched to branch 'tune'
config.txt on tune : lr=0.01

an uncommitted edit that would be overwritten blocks the switch:
$ git switch main
error: Your local changes to the following files would be overwritten by checkout:
	config.txt
Please commit your changes or stash them before you switch branches.
Aborting
(exit status 1)
```

In the shell:

```bash
git switch main;  cat config.txt
git switch tune;  cat config.txt
printf 'lr=0.05\n' > config.txt;  git switch main    # refused, exit status 1
```

**Common mistake and its message.** The refusal reads `error: Your local changes to the following files would be overwritten by checkout`, then lists the files and suggests to "commit your changes or stash them". Read it as: "your edit and the target branch disagree about this file". Choose: commit the edit on the current branch, stash it (A.18), or discard it with `git restore config.txt` (A.15) if you really do not want it.

**Check yourself.** You edit `notes.md`, which is identical on `main` and `tune`, and switch to `main`. What happens to your edit?

<details><summary>Worked solution</summary>

The switch succeeds and the edit comes with you: `notes.md` is still modified in the working tree on `main`. Git only refuses when the switch would have to overwrite the edited file.

</details>

<a id="a10"></a>
## A.10 `merge`, case 1: fast-forward

**In plain words.** To **merge** is to combine another branch's work into the current branch. If the current branch has not moved since the other branch started, then the other branch's tip already contains everything. Git simply moves the current branch's name forward to that tip. This is a **fast-forward**: no new commit is made.

**[from docs]** "Often the current branch head is an ancestor of the named commit." In that case "a new commit is not needed to store the combined history; instead, the HEAD (along with the index) is updated to point at the named commit, without creating an extra merge commit." "With `--no-ff`, create a merge commit in all cases", and `--ff-only` means that when a fast-forward is not possible, Git will "refuse to merge and exit with a non-zero status" ([git-merge, fast-forward merge](https://git-scm.com/docs/git-merge#_fast_forward_merge), accessed 2026-12-08).

**Say it aloud.** `git merge feature` on `main` reads "bring feature into main". Output `Fast-forward` reads "main just moved forward; nothing new was made".

**How to think.** Ask: is my branch's tip an ancestor of the other tip? `git merge-base --is-ancestor main feature` answers it (exit 0 means yes). If yes, the merge is a name move.

**Worked example.** `main` sits at `Start`; `feature` has two commits on top. Merging moves `main` to `3c63120`. Both names now point at the same commit.

**Python** ([a11_merge_ff.py](../code/day0/git_teams/examples/a11_merge_ff.py), demo `merge-ff`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("ff")
repo.commit_file("README", "v1\n", "Start")
repo.git("switch", "-q", "-c", "feature")
repo.commit_file("feature.py", "x = 1\n", "Add feature")
repo.commit_file("feature.py", "x = 2\n", "Tune feature")
repo.git("switch", "-q", "main")
print("before (main has not moved since feature started):")
repo.graph()
repo.show("merge", "feature")
print("\nafter: main simply moved forward; no new commit was made")
repo.graph()
print("\nmain and feature point at the same commit:",
      repo.git("rev-parse", "--short", "main") == repo.git("rev-parse", "--short", "feature"))
box.remove()
```

**[run here]** `git_steps.py --demo merge-ff` printed:

```text
before (main has not moved since feature started):
* 3c63120 Tune feature (feature)
* b444919 Add feature
* 8e26254 Start (HEAD -> main)
$ git merge feature
Updating 8e26254..3c63120
Fast-forward
 feature.py | 1 +
 1 file changed, 1 insertion(+)
 create mode 100644 feature.py

after: main simply moved forward; no new commit was made
* 3c63120 Tune feature (HEAD -> main, feature)
* b444919 Add feature
* 8e26254 Start

main and feature point at the same commit: True
```

In the shell:

```bash
git switch main
git merge feature            # Fast-forward
git rev-parse main feature   # the same ID twice
```

**Common mistake.** Expecting a record of the merge. After a fast-forward, history shows no sign that `feature` ever existed as a separate line. Teams that want that record use `--no-ff` or a merge commit on pull requests (B.6).

**Check yourself.** After the fast-forward, you delete the `feature` branch with `git branch -d feature`. Are any commits lost?

<details><summary>Worked solution</summary>

No. `main` points at `3c63120`, so both feature commits are reachable from `main`. Deleting a branch deletes only the name file.

</details>

<a id="a11"></a>
## A.11 `merge`, case 2: a three-way merge commit

**In plain words.** If both branches have new commits since they split, neither tip contains the other. Git then finds the **merge base** (the most recent common ancestor), compares each side with it, and combines the two sets of changes. The result is a **merge commit**: a commit with two parents. The method is called a *three-way merge* because it uses three snapshots: the base, ours and theirs.

**Say it aloud.** "The merge base of main and feature is 8e26254." "A merge commit has two parents: the first is the branch you were on, the second is the branch you merged in."

**How to think.** For each file, Git asks: did only one side change it since the base? Take that side. Did neither? Keep it. Did both change the same lines? That is a conflict (A.12). Three snapshots make this decision possible; two would not, because with two you cannot tell who changed what.

**Worked example.** `main` added `docs.md`; `feature` added `feature.py`. Each changed a different file, so the merge needs no human decision. The new commit `e24e350` lists two `parent` lines: first `edb0694` (main's old tip), then `b444919` (feature).

**Python** ([a12_merge_3way.py](../code/day0/git_teams/examples/a12_merge_3way.py), demo `merge-3way`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("threeway")
repo.commit_file("README", "v1\n", "Start")
repo.git("switch", "-q", "-c", "feature")
repo.commit_file("feature.py", "x = 1\n", "Add feature")
repo.git("switch", "-q", "main")
repo.commit_file("docs.md", "usage\n", "Add docs on main")
print("before (both branches moved since they split):")
repo.graph()
print("merge base:", repo.git("merge-base", "main", "feature")[:7])
repo.show("merge", "--no-edit", "feature")
print("\nafter: a new merge commit with two parents")
repo.graph()
repo.show("cat-file", "-p", "HEAD")
box.remove()
```

**[run here]** `git_steps.py --demo merge-3way` printed:

```text
before (both branches moved since they split):
* edb0694 Add docs on main (HEAD -> main)
| * b444919 Add feature (feature)
|/
* 8e26254 Start
merge base: 8e26254
$ git merge --no-edit feature
Merge made by the 'ort' strategy.
 feature.py | 1 +
 1 file changed, 1 insertion(+)
 create mode 100644 feature.py

after: a new merge commit with two parents
*   e24e350 Merge branch 'feature' (HEAD -> main)
|\
| * b444919 Add feature (feature)
* | edb0694 Add docs on main
|/
* 8e26254 Start
$ git cat-file -p HEAD
tree 20f61b567a6f51d3f854f0d2150c9bd0a654b72c
parent edb069476a278a7058a20444ebd445003376c2ec
parent b444919a84f29f010bfeaf8db37ea62c24aaa3ca
author Ada Example <ada@example.invalid> 1796731440 +0000
committer Ada Example <ada@example.invalid> 1796731440 +0000

Merge branch 'feature'
```

In the shell:

```bash
git merge-base main feature
git merge --no-edit feature
git cat-file -p HEAD        # two parent lines
```

`--no-edit` accepts Git's default message, `Merge branch 'feature'`, instead of opening an editor. The message line `Merge made by the 'ort' strategy` names Git's default merge algorithm.

**Common mistake.** Reading the graph upside down. The newest commit is at the top. The `|\` and `|/` lines show where history split and joined.

**Check yourself.** Why does Git need the merge base? Imagine `main` deleted a line that `feature` kept. With only the two tips, what would Git be unable to decide?

<details><summary>Worked solution</summary>

With only two tips, Git sees "line present in feature, absent in main" but cannot tell whether main deleted it or feature added it. The base settles it: if the base had the line, main deleted it and feature did not touch it, so the deletion wins.

</details>

<a id="a12"></a>
## A.12 A merge conflict, produced on purpose and resolved

**In plain words.** A **conflict** happens when both sides changed the same lines since the merge base. Git cannot know which change is right, so it stops halfway, writes both versions into the file between **conflict markers**, and records three versions in the index. A person decides, edits the file, stages it and commits.

**[from docs]** "The area where a pair of conflicting changes happened is marked with markers `<<<<<<<`, `=======`, and `>>>>>>>`"; our side comes before `=======` and their side after it. `git merge --abort` will "try to reconstruct the pre-merge state" ([git-merge](https://git-scm.com/docs/git-merge#_how_conflicts_are_presented), accessed 2026-12-08).

**Say it aloud, reading the markers in the transcript below.**

- `<<<<<<< HEAD`: "from here, the version on HEAD, the branch I am on (main)".
- `lr=0.3`: "main says the learning rate is 0.3".
- `=======`: "end of my version; start of theirs".
- `lr=0.01`: "alice says the learning rate is 0.01".
- `>>>>>>> alice`: "end of the version from the branch alice".
- `epochs=10` above the markers: "this line was not in conflict; both sides agree".

**How to think.** (1) Which commits made each side's change, and why? Read `git log --merge` or both commit messages. (2) What should the result be? It can be one side, the other, both, or something new. (3) Does the result still work? Run the tests before committing. Never pick a side just to make the markers go away.

**Worked example.** The base config says `lr=0.1`. `main` raised it to `0.3`; `alice` lowered it to `0.01`. The merge stops with `CONFLICT (content)`. `git status --short` shows `UU`: "unmerged, both modified". The index holds three stages of `train.cfg`: stage 1 the base, stage 2 ours (main), stage 3 theirs (alice). The team decides on `lr=0.03`, writes the file without markers, stages it, and commits.

**Python** ([a13_conflict.py](../code/day0/git_teams/examples/a13_conflict.py), demo `conflict`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("conflict")
repo.commit_file("train.cfg", "epochs=10\nlr=0.1\n", "Add training config")
repo.git("switch", "-q", "-c", "alice")
repo.commit_file("train.cfg", "epochs=10\nlr=0.01\n", "Alice lowers lr")
repo.git("switch", "-q", "main")
repo.commit_file("train.cfg", "epochs=10\nlr=0.3\n", "Main raises lr")

repo.show("merge", "alice", check=False)
repo.show("status", "--short")
print("--- train.cfg now contains ---")
print(repo.read("train.cfg"), end="")
print("--- index stages: 1 = base, 2 = ours (main), 3 = theirs (alice) ---")
print(repo.git("ls-files", "-u"))

print("\nresolve: a person decides lr=0.03, removes every marker, stages, commits")
repo.write("train.cfg", "epochs=10\nlr=0.03\n")
repo.git("add", "train.cfg")
repo.show("commit", "--no-edit")
repo.graph()
box.remove()
```

**[run here]** `git_steps.py --demo conflict` printed:

```text
$ git merge alice
Auto-merging train.cfg
CONFLICT (content): Merge conflict in train.cfg
Automatic merge failed; fix conflicts and then commit the result.
(exit status 1)
$ git status --short
UU train.cfg
--- train.cfg now contains ---
epochs=10
<<<<<<< HEAD
lr=0.3
=======
lr=0.01
>>>>>>> alice
--- index stages: 1 = base, 2 = ours (main), 3 = theirs (alice) ---
100644 2f3613962f75b24930b00c0697a03d48118163ed 1	train.cfg
100644 033ce3e4584b22af8add871a80a21f5be93cd78a 2	train.cfg
100644 c0684f9a32d1cbb688a384e888c1e01ce17806c3 3	train.cfg

resolve: a person decides lr=0.03, removes every marker, stages, commits
$ git commit --no-edit
[main b8c125f] Merge branch 'alice'
*   b8c125f Merge branch 'alice' (HEAD -> main)
|\
| * cb5331a Alice lowers lr (alice)
* | 433e07b Main raises lr
|/
* 3f234c7 Add training config
```

In the shell:

```bash
git merge alice                 # CONFLICT, exit status 1
git status --short              # UU train.cfg
cat train.cfg                   # read the markers
git ls-files -u                 # stages 1, 2, 3
printf 'epochs=10\nlr=0.03\n' > train.cfg
git add train.cfg
git commit --no-edit
```

**Common mistake.** Committing a file that still contains markers. Git does not stop you once the file is staged, and the result usually fails to parse. Search before staging: `git diff --check` reports leftover markers (`train.cfg:2: leftover conflict marker`). After `git add`, use `git diff --cached --check` to check the staged patch before committing. Plain `git diff --check` checks working-tree edits since staging; it can still report markers if you edit the file again. To give up instead, `git merge --abort` returns to the pre-merge state.

**Check yourself.** In the stage listing, which blob ID holds `lr=0.1`, and how do you print it?

<details><summary>Worked solution</summary>

Stage 1 is the merge base, so `2f36139...` holds `epochs=10\nlr=0.1\n`. Print it with `git show :1:train.cfg` (or `git cat-file -p 2f36139`). `:2:` and `:3:` print ours and theirs.

</details>

<a id="a13"></a>
## A.13 `rebase`: replaying commits creates new commits

**In plain words.** `git rebase main` takes the commits on your branch that are not on `main`, and replays each one on top of `main`'s tip, as if you had started your work there. Because each replayed commit has a different parent, it is a different object with a new ID. The old commits are not changed; the branch name is moved to the new copies.

**[from docs]** git-rebase reapplies commits on top of another base tip ([git-rebase](https://git-scm.com/docs/git-rebase#_description), accessed 2026-12-08). Pro Git's rule: "Do not rebase commits that exist outside your repository and that people may have based work on" ([Pro Git, The Perils of Rebasing](https://git-scm.com/book/en/v2/Git-Branching-Rebasing#_rebase_peril), accessed 2026-12-08).

**Say it aloud.** `git rebase main` on `feature` reads "replay feature's commits onto the tip of main".

**How to think.** (1) Has anyone else fetched these commits? If yes, do not rebase them: their copies keep the old IDs and the histories diverge. (2) What will the new base be? (3) After rebasing, run the tests: each replayed commit is a snapshot nobody has tested.

**Worked example.** `feature` has `Add a` and `Add b` on top of `Start`; `main` added `Docs on main`. After the rebase, the history is a straight line, and both feature commits have new IDs (`510de1b → bf9f898`, `d6f9ba1 → 0b15c3b`). `ORIG_HEAD` remembers the old tip.

**Python** ([a14_rebase.py](../code/day0/git_teams/examples/a14_rebase.py), demo `rebase`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("rebase")
repo.commit_file("README", "v1\n", "Start")
repo.git("switch", "-q", "-c", "feature")
repo.commit_file("a.py", "a = 1\n", "Add a")
repo.commit_file("b.py", "b = 1\n", "Add b")
repo.git("switch", "-q", "main")
repo.commit_file("docs.md", "usage\n", "Docs on main")
repo.git("switch", "-q", "feature")
old = repo.git("log", "--format=%h %s", "main..feature")
print("before:")
repo.graph()
repo.show("rebase", "main")
print("\nafter: the same two changes, replayed on top of main, with NEW IDs")
repo.graph()
print("\nold feature commits:", old.replace("\n", " | "))
print("new feature commits:", repo.git("log", "--format=%h %s", "main..feature").replace("\n", " | "))
print("ORIG_HEAD keeps the old tip:", repo.git("rev-parse", "--short", "ORIG_HEAD"))
box.remove()
```

**[run here]** `git_steps.py --demo rebase` printed:

```text
before:
* fbc5f3c Docs on main (main)
| * d6f9ba1 Add b (HEAD -> feature)
| * 510de1b Add a
|/
* 8e26254 Start
$ git rebase main
Rebasing (1/2)
Rebasing (2/2)
Successfully rebased and updated refs/heads/feature.

after: the same two changes, replayed on top of main, with NEW IDs
* 0b15c3b Add b (HEAD -> feature)
* bf9f898 Add a
* fbc5f3c Docs on main (main)
* 8e26254 Start

old feature commits: d6f9ba1 Add b | 510de1b Add a
new feature commits: 0b15c3b Add b | bf9f898 Add a
ORIG_HEAD keeps the old tip: d6f9ba1
```

In the shell:

```bash
git switch feature
git log --oneline main..feature     # the commits that will be replayed
git rebase main
git rev-parse --short ORIG_HEAD     # the old tip
```

`main..feature` reads "commits reachable from feature but not from main".

**Common mistake.** Rebasing a branch that is already pushed and shared, then force-pushing. Collaborators' next pull then sees two copies of every commit. The research course's [§2.6](00_git_and_github_for_research.md#26-reviews-merge-methods-and-protected-branches) shows `--force-with-lease` refusing a stale overwrite; protected branches (B.4) usually forbid force pushes entirely.

**Check yourself.** After the rebase, does the old commit `d6f9ba1` still exist? How would you get back to it?

<details><summary>Worked solution</summary>

Yes. Rebase created new objects and moved the branch name; the old ones stay in the object store until garbage collection removes unreachable objects. `git reset --hard ORIG_HEAD` (or `git reset --hard d6f9ba1`, or a reflog entry, A.19) puts the branch back.

</details>

<a id="a14"></a>
## A.14 `reset`: three modes as moves of three pointers

**In plain words.** `git reset <commit>` moves the *current branch* to `<commit>`. Its mode decides what else it overwrites. Think of three things that can point at a snapshot: the branch (through HEAD), the index, and the working tree.

**[from docs]** `--soft`: "Leave your working tree files and the index unchanged." `--mixed` (the default): "Leave your working directory unchanged. Update the index to match the new HEAD". `--hard`: "Overwrite all files and directories with the version from `<commit>`" ([git-reset](https://git-scm.com/docs/git-reset#Documentation/git-reset.txt---soft), accessed 2026-12-08).

| Mode | Branch moves to `<commit>` | Index set to `<commit>` | Working tree set to `<commit>` |
|---|---|---|---|
| `--soft` | yes | no | no |
| `--mixed` (default) | yes | yes | no |
| `--hard` | yes | yes | yes (uncommitted edits are lost) |

**Say it aloud.** `git reset --soft HEAD~1` reads "move the branch back one commit and keep everything staged". `HEAD~1` is "the first parent of HEAD".

**How to think.** Which of the three should end up at the older commit? Only the branch: `--soft` (to redo the commit, for example with a better message). Branch and index: `--mixed` (to restage selectively). All three: `--hard` (to throw away work). Before `--hard`, ask: is there anything uncommitted I want? Edits that Git never stored cannot be recovered from Git. If you staged the lost content, its blob may still exist even without a commit; A.19 explains how to inspect it. Do not rely on that possibility instead of saving work.

**Worked example.** Three commits put `v1`, `v2`, `v3` into `f.txt`. The example resets back to the `v3` commit before each mode, then runs `git reset <mode> HEAD~1`. Read the tables: soft leaves `v3` staged (`M `), mixed leaves `v3` only on disk (` M`), hard puts `v2` everywhere (clean).

**Python** ([a15_reset_modes.py](../code/day0/git_teams/examples/a15_reset_modes.py), demo `reset-modes`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("reset")
repo.commit_file("f.txt", "v1\n", "One")
repo.commit_file("f.txt", "v2\n", "Two")
repo.commit_file("f.txt", "v3\n", "Three")
three = repo.git("rev-parse", "--short", "HEAD")

def pointers(label):
    print(f"{label:28} main -> {repo.git('rev-parse', '--short', 'main')} "
          f"({repo.git('log', '-1', '--format=%s')})")
    repo.areas("f.txt")

pointers("start")
for mode in ("--soft", "--mixed", "--hard"):
    repo.git("reset", "-q", "--hard", three)        # back to the same start each time
    repo.git("reset", "-q", mode, "HEAD~1")
    print()
    pointers(f"after git reset {mode} HEAD~1")
    repo.show("status", "--short")
box.remove()
```

**[run here]** `git_steps.py --demo reset-modes` printed:

```text
start                        main -> ac6baa5 (Three)
| path  | working tree | index (staged) | HEAD commit |
|-------|--------------|----------------|-------------|
| f.txt | v3\n         | v3\n           | v3\n        |

after git reset --soft HEAD~1 main -> 3db9157 (Two)
| path  | working tree | index (staged) | HEAD commit |
|-------|--------------|----------------|-------------|
| f.txt | v3\n         | v3\n           | v2\n        |
$ git status --short
M  f.txt

after git reset --mixed HEAD~1 main -> 3db9157 (Two)
| path  | working tree | index (staged) | HEAD commit |
|-------|--------------|----------------|-------------|
| f.txt | v3\n         | v2\n           | v2\n        |
$ git status --short
 M f.txt

after git reset --hard HEAD~1 main -> 3db9157 (Two)
| path  | working tree | index (staged) | HEAD commit |
|-------|--------------|----------------|-------------|
| f.txt | v2\n         | v2\n           | v2\n        |
$ git status --short
```

In the shell, start at the clean third commit (`v3`) in a throwaway repository. Restore that starting point before each trial **(unverified as a shell run)**:

```bash
three=$(git rev-parse HEAD)
git reset --soft HEAD~1
git status --short                 # M  f.txt
git reset --hard "$three"
git reset --mixed HEAD~1
git status --short                 #  M f.txt
git reset --hard "$three"
git reset --hard HEAD~1
git status --short                 # (clean)
```

**Common mistake.** Using `reset --hard` to "undo" a commit that is already pushed. Your branch moves back, but the server still has the commit; your next push is rejected as a non-fast-forward (A.20). For shared history use `revert` (A.16).

**Check yourself.** You committed too early and want to add one more file to the same commit. Which mode do you use, and what do you type next?

<details><summary>Worked solution</summary>

`git reset --soft HEAD~1` moves the branch back and keeps the commit's content staged. Then `git add other_file` and `git commit -m '...'`. (`git commit --amend` does the same in one step, making a new commit as A.8 explains.)

</details>

<a id="a15"></a>
## A.15 `restore`: copy a file between areas

**In plain words.** `git restore` copies one or more files from one area to another, without moving any branch. **[from docs]** It restores "specified paths in the working tree with some contents from a restore source" ([git-restore](https://git-scm.com/docs/git-restore), accessed 2026-12-08). By default the source for the working tree is the index; `--staged` restores the index from HEAD; `--source=<commit>` picks any commit.

**Say it aloud.** `git restore --staged f.txt` reads "unstage f.txt" (index ← HEAD). `git restore f.txt` reads "discard my edits to f.txt" (working tree ← index).

**How to think.** Name the destination and the source. Unstage: index ← HEAD. Discard edit: working tree ← index. Fetch an old version: working tree ← some commit. Ask whether the destination holds anything you need; the current working-tree version may never have been staged or otherwise saved.

**Worked example.** `f.txt` is `good` in HEAD, `bad edit` staged and `worse edit` on disk. `restore --staged` resets only the index column; plain `restore` then resets the working tree. The graph does not change.

**Python** ([a16_restore.py](../code/day0/git_teams/examples/a16_restore.py), demo `restore`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("restore")
repo.commit_file("f.txt", "good\n", "Good version")

repo.write("f.txt", "bad edit\n")
repo.git("add", "f.txt")
repo.write("f.txt", "worse edit\n")
print("start: staged 'bad edit', working 'worse edit'")
repo.areas("f.txt")

repo.show("restore", "--staged", "f.txt")     # index <- HEAD
repo.areas("f.txt")
repo.show("restore", "f.txt")                 # working tree <- index
repo.areas("f.txt")
print("graph unchanged (restore moves no branch):")
repo.graph()
box.remove()
```

**[run here]** `git_steps.py --demo restore` printed:

```text
start: staged 'bad edit', working 'worse edit'
| path  | working tree | index (staged) | HEAD commit |
|-------|--------------|----------------|-------------|
| f.txt | worse edit\n | bad edit\n     | good\n      |
$ git restore --staged f.txt
| path  | working tree | index (staged) | HEAD commit |
|-------|--------------|----------------|-------------|
| f.txt | worse edit\n | good\n         | good\n      |
$ git restore f.txt
| path  | working tree | index (staged) | HEAD commit |
|-------|--------------|----------------|-------------|
| f.txt | good\n       | good\n         | good\n      |
graph unchanged (restore moves no branch):
* 2449101 Good version (HEAD -> main)
```

In the shell:

```bash
git restore --staged f.txt     # index <- HEAD
git restore f.txt              # working tree <- index
git restore --source=HEAD~3 f.txt   # working tree <- an older commit (not run here)
```

**Common mistake.** Running `git restore f.txt` when the edit is the only copy of an afternoon's work. If Git never stored those bytes, it cannot recover them. A version staged earlier may still survive as a blob (A.19), but edits made after staging are not saved by `git add`. If unsure, first `git stash` (A.18) or copy the file.

**Check yourself.** What is the difference between `git restore --staged f.txt` and `git reset f.txt`?

<details><summary>Worked solution</summary>

For a single path they do the same thing: copy HEAD's version into the index and leave the working tree alone. `reset` with a path never moves the branch. `restore` was added to make that intent obvious and to keep `reset` for moving branches.

</details>

<a id="a16"></a>
## A.16 `revert`: undo a commit by adding its opposite

**In plain words.** `git revert <commit>` computes the change that commit introduced, applies the opposite change to the current snapshot, and records it as a *new* commit. The mistaken commit stays in history; a later commit cancels its effect. **[from docs]** "Given one or more existing commits, revert the changes that the related patches introduce, and record some new commits that record them" ([git-revert](https://git-scm.com/docs/git-revert), accessed 2026-12-08).

**Say it aloud.** `git revert HEAD~1` reads "make a new commit that undoes the commit before HEAD".

**How to think.** Is the commit shared? If yes, revert: it only adds, so nobody's copy is invalidated. If the commit is local and unpushed, `reset` (A.14) is also an option. Reverting a merge commit needs `-m 1` to say which parent to keep; the research course explains this in [§1.10](00_git_and_github_for_research.md#110-cherry-pick-merge-reverts-and-evidence-preserving-changes).

**Worked example.** `Record a wrong result` added `bug.txt`; a later commit did other work. Reverting creates `ad03103`, which deletes `bug.txt`. The graph grew by one; nothing was removed, and `git show HEAD~2:bug.txt` still prints the wrong result.

**Python** ([a17_revert.py](../code/day0/git_teams/examples/a17_revert.py), demo `revert`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("revert")
repo.commit_file("f.txt", "keep\n", "Keep this")
repo.commit_file("bug.txt", "wrong result\n", "Record a wrong result")
repo.commit_file("g.txt", "later\n", "Later work")
print("before:")
repo.graph()
repo.show("revert", "--no-edit", "HEAD~1")
print("\nafter: history grew; nothing was removed")
repo.graph()
print("\nbug.txt in the working tree?", (repo.path / "bug.txt").exists())
print("still in history?           ", repo.git("show", "HEAD~2:bug.txt"))
box.remove()
```

**[run here]** `git_steps.py --demo revert` printed:

```text
before:
* a52ba06 Later work (HEAD -> main)
* 3c34e45 Record a wrong result
* 0a2d8f5 Keep this
$ git revert --no-edit HEAD~1
[main ad03103] Revert "Record a wrong result"
 Date: Tue Dec 8 12:04:00 2026 +0000
 1 file changed, 1 deletion(-)
 delete mode 100644 bug.txt

after: history grew; nothing was removed
* ad03103 Revert "Record a wrong result" (HEAD -> main)
* a52ba06 Later work
* 3c34e45 Record a wrong result
* 0a2d8f5 Keep this

bug.txt in the working tree? False
still in history?            wrong result
```

In the shell:

```bash
git revert --no-edit HEAD~1
git log --oneline
git show HEAD~2:bug.txt     # history still has it
```

**Common mistake.** Using revert to remove a leaked secret. The secret stays in history and every clone (A.22). Revert repairs *behaviour*, not *exposure*.

**Check yourself.** Your team pushed a commit that broke production an hour ago, and five people have pulled since. Revert or reset? Why?

<details><summary>Worked solution</summary>

Revert. Five people have the commit; a reset would rewrite shared history, their next pushes would be rejected or would reintroduce the commit, and a protected branch would refuse the force push anyway. A revert is a normal new commit that everyone fetches.

</details>

<a id="a17"></a>
## A.17 `cherry-pick`: copy one change onto another branch

**In plain words.** `git cherry-pick <commit>` takes the change one commit introduced and applies it to the current branch as a new commit. **[from docs]** "Given one or more existing commits, apply the change each one introduces, recording a new commit for each" ([git-cherry-pick](https://git-scm.com/docs/git-cherry-pick), accessed 2026-12-08). The new commit has a different parent and date, so a different ID, but the same *change*.

**Say it aloud.** `git cherry-pick 0364f94` reads "apply commit 0364f94's change here".

**How to think.** Do I want one change, or the whole branch? One change: cherry-pick. The whole branch: merge or rebase. To prove two commits carry the same change, compare their **patch IDs**: `git patch-id` hashes the diff itself, ignoring parents, dates and line numbers.

**Worked example.** On `experiment`, one commit is an idea and the next is a crash fix. `main` needs the fix only. After the pick, `main` has `90a4cc1 Fix a crash`; the original is `0364f94`. The IDs differ; the patch IDs are both `ae4ce0b76e2e`.

**Python** ([a18_cherry_pick.py](../code/day0/git_teams/examples/a18_cherry_pick.py), demo `cherry-pick`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("pick")
repo.commit_file("app.py", "version = 1\n", "Start")
repo.git("switch", "-q", "-c", "experiment")
repo.commit_file("noise.py", "try = 'idea'\n", "Try an idea")
repo.commit_file("fix.py", "safe = True\n", "Fix a crash")
fix = repo.git("rev-parse", "--short", "HEAD")
repo.git("switch", "-q", "main")
repo.commit_file("app.py", "version = 2\n", "Bump version")
print("before:")
repo.graph()
repo.show("cherry-pick", fix)
print("\nafter: main has the fix but not the idea")
repo.graph()
new = repo.git("rev-parse", "--short", "HEAD")

def patch_id(commit):  # a hash of the change itself, ignoring parents and dates
    return repo.git("patch-id", "--stable", stdin=repo.git("show", commit) + "\n")[:12]

print(f"\nIDs differ: {fix} vs {new}; patch-id {patch_id(fix)} vs {patch_id(new)}")
box.remove()
```

**[run here]** `git_steps.py --demo cherry-pick` printed:

```text
before:
* fbd3bee Bump version (HEAD -> main)
| * 0364f94 Fix a crash (experiment)
| * 181c760 Try an idea
|/
* fcd80ef Start
$ git cherry-pick 0364f94
[main 90a4cc1] Fix a crash
 Date: Tue Dec 8 12:03:00 2026 +0000
 1 file changed, 1 insertion(+)
 create mode 100644 fix.py

after: main has the fix but not the idea
* 90a4cc1 Fix a crash (HEAD -> main)
* fbd3bee Bump version
| * 0364f94 Fix a crash (experiment)
| * 181c760 Try an idea
|/
* fcd80ef Start

IDs differ: 0364f94 vs 90a4cc1; patch-id ae4ce0b76e2e vs ae4ce0b76e2e
```

In the shell:

```bash
git switch main
git cherry-pick 0364f94
git show 0364f94 | git patch-id --stable
git show HEAD    | git patch-id --stable    # same first field
```

**Common mistake.** Cherry-picking many commits back and forth between long-lived branches. Each copy is a separate commit; a later merge of the two branches can conflict with itself. Section B.1 shows the disciplined use: fix on `main` first, then pick onto a release branch with `-x`, which records the original ID.

**Check yourself.** Why is the cherry-picked commit's ID different even though its change is identical?

<details><summary>Worked solution</summary>

The commit object contains its parent ID and its committer date. Both differ from the original's, so the bytes differ and the hash differs. The tree may also differ, because the target branch has other files (here `app.py` says `version = 2`).

</details>

<a id="a18"></a>
## A.18 `stash`: save unfinished work as commits on a side reference

**In plain words.** `git stash` saves your uncommitted changes and returns the working tree and index to HEAD's state. **[from docs]** "Use `git stash` when you want to record the current state of the working directory and the index, but want to go back to a clean working directory" ([git-stash](https://git-scm.com/docs/git-stash), accessed 2026-12-08). Under the hood, a stash is made of ordinary commits: one for the index and one for the working tree, reachable from the special ref `refs/stash`, not from any branch.

**Say it aloud.** `git stash push -m "idea in progress"` reads "put my changes aside, labelled idea in progress". `git stash pop` reads "bring the latest stash back and drop it".

**How to think.** Is this a short interruption (stash is fine) or work worth keeping (commit it on a branch)? A stash is local, unnamed in the graph, and easy to forget.

**Worked example.** The graph after `stash push` shows two new commits: `e3deb68 index on main` (the staged state) and `2ae01d3 On main: idea in progress` (the working-tree state, with two parents). `refs/stash` points at the latter. `pop` reapplies the change and deletes the ref.

**Python** ([a19_stash.py](../code/day0/git_teams/examples/a19_stash.py), demo `stash`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, read_ref

box = Sandbox.create()
repo = box.init("stash")
repo.commit_file("f.txt", "base\n", "Base")
repo.write("f.txt", "half-finished idea\n")
repo.show("stash", "push", "-m", "idea in progress")
print("working tree now:", repo.read("f.txt").strip())
print("refs/stash      :", read_ref(repo, "refs/stash")[:7])
print("the stash is made of commits:")
repo.graph()
repo.show("stash", "pop")
print("working tree now:", repo.read("f.txt").strip())
box.remove()
```

**[run here]** `git_steps.py --demo stash` printed:

```text
$ git stash push -m 'idea in progress'
Saved working directory and index state On main: idea in progress
working tree now: base
refs/stash      : 2ae01d3
the stash is made of commits:
*   2ae01d3 On main: idea in progress (refs/stash)
|\
| * e3deb68 index on main: 968ef38 Base
|/
* 968ef38 Base (HEAD -> main)
$ git stash pop
On branch main
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   f.txt

no changes added to commit (use "git add" and/or "git commit -a")
Dropped refs/stash@{0} (2ae01d3a5f873c01bf8f5305f565fcafeace2a82)
working tree now: half-finished idea
```

In the shell:

```bash
git stash push -m 'idea in progress'
cat .git/refs/stash
git log --graph --oneline --all
git stash pop
```

**Common mistake.** Expecting untracked files to be stashed. By default they are not; use `git stash push -u` ([research course §1.8](00_git_and_github_for_research.md#18-recover-branches-resets-rebases-and-stashes)). A `pop` that conflicts keeps the stash entry; resolve, then `git stash drop`.

**Check yourself.** Why does the stash commit `2ae01d3` have two parents?

<details><summary>Worked solution</summary>

One parent is HEAD (`968ef38`), the commit the work was based on; the other is the index commit (`e3deb68`). Recording both lets Git restore the staged and unstaged parts separately, but only if you ask: `git stash pop --index`. Plain `git stash pop` brings every change back unstaged. The transcript shows this: after the pop, `f.txt` is under `Changes not staged for commit`. (Checked on Git 2.47.3: stage one edit, make a second edit, stash; a plain pop gives status ` M`, and `pop --index` gives `MM`.)

</details>

<a id="a19"></a>
## A.19 The reflog: Git's safety net

**In plain words.** Every time a branch or HEAD moves, Git appends a line to a **reflog** (reference log): the old ID, the new ID and why. **[from docs]** "Reference logs, or 'reflogs', record when the tips of branches and other references were updated in the local repository." Entries expire: by default after "90 days" (`gc.reflogExpire`), or "30 days" for entries no longer reachable from the branch tip (`gc.reflogExpireUnreachable`) ([git-reflog](https://git-scm.com/docs/git-reflog#_description), accessed 2026-12-08). So a commit you "lost" with `reset --hard`, a bad rebase or a deleted branch is usually still there, and the reflog tells you its ID.

**Say it aloud.** `HEAD@{1}` reads "where HEAD was one move ago". `git branch rescued HEAD@{1}` reads "create a branch named rescued at where HEAD was one move ago".

**How to think.** (1) Stop and do not run cleanup commands such as `git gc --prune=now`. (2) Read `git reflog` to find the ID from before the accident. (3) Put a *new* name on it (`git branch rescued <id>`), then inspect. (4) Only then move existing names. The reflog is local: it is not pushed, and a fresh clone has none of your history of moves.

**Worked example.** The good result commit `d83d15a` is removed from `main` by `reset --hard HEAD~1`. The graph no longer shows it. The reflog's line `HEAD@{1}: commit: Record the good result` does. A branch at `HEAD@{1}` brings it back.

**Python** ([a20_reflog_rescue.py](../code/day0/git_teams/examples/a20_reflog_rescue.py), demo `reflog-rescue`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("rescue")
repo.commit_file("f.txt", "v1\n", "Safe start")
repo.commit_file("result.txt", "accuracy=0.91\n", "Record the good result")
print("before the accident:")
repo.graph()
repo.show("reset", "--hard", "HEAD~1")
print("\nafter: the result commit is in no branch")
repo.graph()
print("\nthe reflog remembers where HEAD has been:")
repo.show("reflog", "-3")
repo.show("branch", "rescued", "HEAD@{1}")
print("\nrecovered:", repo.git("show", "rescued:result.txt"))
repo.graph()
box.remove()
```

**[run here]** `git_steps.py --demo reflog-rescue` printed:

```text
before the accident:
* d83d15a Record the good result (HEAD -> main)
* 739f4e5 Safe start
$ git reset --hard HEAD~1
HEAD is now at 739f4e5 Safe start

after: the result commit is in no branch
* 739f4e5 Safe start (HEAD -> main)

the reflog remembers where HEAD has been:
$ git reflog -3
739f4e5 HEAD@{0}: reset: moving to HEAD~1
d83d15a HEAD@{1}: commit: Record the good result
739f4e5 HEAD@{2}: commit (initial): Safe start
$ git branch rescued HEAD@{1}

recovered: accuracy=0.91
* d83d15a Record the good result (rescued)
* 739f4e5 Safe start (HEAD -> main)
```

In the shell:

```bash
git reset --hard HEAD~1         # the accident
git reflog -3
git branch rescued HEAD@{1}
git show rescued:result.txt
```

**Common mistake.** Expecting the reflog to save uncommitted edits. It records only movements of refs, so it can only point at commits (and stashes). Staged content is different: `git add` already wrote a blob (A.8), even if you never committed it. **[from docs]** `git fsck --unreachable` lists objects that exist but are no longer reachable ([git-fsck](https://git-scm.com/docs/git-fsck), accessed 2026-12-08). Inspect a reported blob with `git cat-file -p <blob-id>` before giving up; the blob has no filename, and recovery fails if it has been pruned. These recovery commands were not rerun for this repair (unverified). The research course practises deleted-branch and lost-found recovery in [§1.8](00_git_and_github_for_research.md#18-recover-branches-resets-rebases-and-stashes).

**Check yourself.** You deleted branch `exp` (tip `a1b2c3d`) ten minutes ago. Which two commands bring it back, and what is the first thing you check?

<details><summary>Worked solution</summary>

`git reflog` (find `a1b2c3d`, for example on the line where you last switched away from `exp`), then `git branch exp a1b2c3d`. First check `git log --oneline exp` and the files you care about, before deleting or moving anything else.

</details>

<a id="a20"></a>
## A.20 Remotes: fetch vs pull, tracking branches, push and its rejection

**In plain words.** A **remote** is a named address of another copy of the repository; `origin` is the conventional name for the one you cloned from. A **bare repository** has a `.git` store but no working tree; servers such as GitHub hold bare repositories. When you fetch, Git copies new objects and updates **remote-tracking branches** such as `origin/main`: your local record of where the remote's `main` was last time you looked. Your own `main` does not move. A **tracking** (upstream) relation tells `git status` which remote-tracking branch to compare your branch with.

**[from docs]** "First, `git pull` runs `git fetch` with the same arguments... to fetch remote branch(es)"; then `git pull --rebase` runs `git rebase`, and `git pull --no-rebase` runs `git merge` ([git-pull](https://git-scm.com/docs/git-pull#_description), accessed 2026-12-08). "The command by default does not allow an update that is not a fast-forward to prevent such loss of history" ([git-push, note about fast-forwards](https://git-scm.com/docs/git-push#_note_about_fast_forwards), accessed 2026-12-08).

**Say it aloud.** `git fetch origin` reads "download what origin has and update origin-slash-branches; touch nothing of mine". `git pull` reads "fetch, then merge (or rebase) into my branch". `[ahead 1, behind 1]` reads "I have one commit the remote lacks, and it has one I lack".

**How to think.** Before pushing, ask: is the server's current tip an ancestor of the local tip I want to push? If not, replacing the server's tip would discard history from that branch; Git refuses a normal push. A check against `origin/main` uses only the last fetched state; someone can push again after that check. Then: fetch, look (`git log --graph --all`), integrate (merge or rebase), test, push.

**Worked example.** A bare repository `server.git` plays GitHub. Alice and Bob clone it. Alice pushes `v = 2`: a fast-forward for the server, accepted. Bob, who has not fetched, commits and pushes: rejected with `(fetch first)`. Bob fetches: only `origin/main` moves; status says ahead 1, behind 1. `git pull --rebase` replays Bob's commit on Alice's; the push then succeeds, and the server's history is a straight line of three commits.

**Python** ([a21_remotes.py](../code/day0/git_teams/examples/a21_remotes.py), demo `remotes`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
server = box.bare("server.git")            # plays the role of GitHub: no working tree
seed = box.init("seed")
seed.commit_file("app.py", "v = 1\n", "Start")
seed.git("remote", "add", "origin", str(server.path))
seed.git("push", "-q", "origin", "main")

alice = box.clone(server, "alice")
bob = box.clone(server, "bob")
print("alice's remote and tracking branch:")
alice.show("remote", "-v")
alice.show("branch", "-vv")

print("\n1. alice commits and pushes (a fast-forward for the server)")
alice.commit_file("app.py", "v = 2\n", "Alice: v = 2")
alice.show("push", "origin", "main")

print("\n2. bob commits without fetching, then tries to push")
bob.commit_file("notes.md", "bob's notes\n", "Bob: add notes")
bob.show("push", "origin", "main", check=False)

print("\n3. bob fetches: only refs/remotes/origin/main moves; his main and files do not")
bob.show("fetch", "origin")
bob.show("status", "-sb")
bob.graph()

print("\n4. bob integrates (pull = fetch + merge; here --rebase replays his commit)")
bob.show("pull", "--rebase", "origin", "main")
bob.graph()
bob.show("push", "origin", "main")
print("\nserver now:")
server.graph()
box.remove()
```

**[run here]** `git_steps.py --demo remotes` printed:

```text
alice's remote and tracking branch:
$ git remote -v
origin	$SANDBOX/server.git (fetch)
origin	$SANDBOX/server.git (push)
$ git branch -vv
* main c67868d [origin/main] Start

1. alice commits and pushes (a fast-forward for the server)
$ git push origin main
To $SANDBOX/server.git
   c67868d..26bd9f8  main -> main

2. bob commits without fetching, then tries to push
$ git push origin main
To $SANDBOX/server.git
 ! [rejected]        main -> main (fetch first)
error: failed to push some refs to '$SANDBOX/server.git'
hint: Updates were rejected because the remote contains work that you do not
hint: have locally. This is usually caused by another repository pushing to
hint: the same ref. If you want to integrate the remote changes, use
hint: 'git pull' before pushing again.
hint: See the 'Note about fast-forwards' in 'git push --help' for details.
(exit status 1)

3. bob fetches: only refs/remotes/origin/main moves; his main and files do not
$ git fetch origin
From $SANDBOX/server
   c67868d..26bd9f8  main       -> origin/main
$ git status -sb
## main...origin/main [ahead 1, behind 1]
* dd17af7 Bob: add notes (HEAD -> main)
| * 26bd9f8 Alice: v = 2 (origin/main, origin/HEAD)
|/
* c67868d Start

4. bob integrates (pull = fetch + merge; here --rebase replays his commit)
$ git pull --rebase origin main
From $SANDBOX/server
 * branch            main       -> FETCH_HEAD
Rebasing (1/1)
Successfully rebased and updated refs/heads/main.
* fe25a5e Bob: add notes (HEAD -> main)
* 26bd9f8 Alice: v = 2 (origin/main, origin/HEAD)
* c67868d Start
$ git push origin main
To $SANDBOX/server.git
   26bd9f8..fe25a5e  main -> main

server now:
* fe25a5e Bob: add notes (HEAD -> main)
* 26bd9f8 Alice: v = 2
* c67868d Start
```

In the shell, start in a fresh throwaway directory with isolated Git settings (A.2). Seed the local server before cloning, then write and stage the changes **(unverified as a shell run; IDs depend on your clock)**:

```bash
git init --bare -b main server.git
git init -b main seed
git -C seed config user.name 'Ada Example'
git -C seed config user.email ada@example.invalid
printf 'v = 1\n' > seed/app.py
git -C seed add app.py
git -C seed commit -m 'Start'
git -C seed remote add origin ../server.git
git -C seed push origin main
git clone server.git alice
git clone server.git bob
for repo in alice bob; do
  git -C "$repo" config user.name 'Ada Example'
  git -C "$repo" config user.email ada@example.invalid
done
printf 'v = 2\n' > alice/app.py
git -C alice commit -am 'Alice: v = 2'
git -C alice push origin main
printf "bob's notes\n" > bob/notes.md
git -C bob add notes.md
git -C bob commit -m 'Bob: add notes'
git -C bob push origin main           # expected rejection; continue below
git -C bob fetch origin
git -C bob status -sb
git -C bob pull --rebase origin main
git -C bob push origin main
```

**Common mistake and its message.** `! [rejected] main -> main (fetch first)` and `hint: Updates were rejected because the remote contains work that you do not have locally`. Read it as "someone pushed first; integrate their work before yours". The wrong reaction is `git push --force`, which deletes Alice's commit from the server. A second message you will meet at this point: if Bob types plain `git pull` (no `--rebase`, and no `pull.rebase` or `pull.ff` setting), Git 2.47.3 stops with `fatal: Need to specify how to reconcile divergent branches.` and changes nothing. Read it as "your branch and the remote branch each have a commit the other lacks; say whether to merge or to rebase". Answer once per command (`git pull --rebase` or `git pull --no-rebase`), or once per machine with `git config --global pull.rebase true` (or `false` for a merge). The research course demonstrates the safer `--force-with-lease` for the rare legitimate rewrite ([§2.6](00_git_and_github_for_research.md#26-reviews-merge-methods-and-protected-branches)).

**Check yourself.** After `git fetch`, Bob's `main` and his working tree did not change. Which file under `.git` did change?

<details><summary>Worked solution</summary>

`refs/remotes/origin/main` (or its line in `packed-refs`): it moved from `c67868d` to `26bd9f8`, as the fetch output `c67868d..26bd9f8  main -> origin/main` says. New objects for Alice's commit also arrived in `.git/objects`.

</details>

<a id="a21"></a>
## A.21 `.gitignore`: rules and precedence

**In plain words.** An ignore rule tells Git not to offer an *untracked* file for adding. Rules come from four places, and a path is decided by the most specific source that has a matching rule. **[from docs]** The sources, from highest to lowest precedence: patterns on the command line; `.gitignore` files, "with patterns in the higher level files being overridden by those in lower level files down to the directory containing the file"; `$GIT_COMMON_DIR/info/exclude` (this clone only); and the file named by `core.excludesFile` (your machine). "Within one level of precedence, the last matching pattern decides the outcome." "It is not possible to re-include a file if a parent directory of that file is excluded." A trailing `/` matches only directories; a leading or middle `/` anchors the pattern to the `.gitignore` file's folder. "Files already tracked by Git are not affected" ([gitignore](https://git-scm.com/docs/gitignore#_description), accessed 2026-12-08).

**Say it aloud.** `!tiny.pt` reads "but do not ignore tiny.pt". `/build` reads "the file or folder named build at this level only". Use `/build/` to match only a folder. `weights/` reads "any folder named weights, and everything in it".

**How to think.** For a surprising path, run `git check-ignore -v --no-index <path>`: it prints the file, line and pattern that decided. Then ask: is the file already tracked (rules do nothing)? Is a parent directory excluded (a negation cannot help)? Which source should own this rule: the team (`.gitignore`, committed), this clone (`info/exclude`), or me on every project (`core.excludesFile`, for editor files)?

**Worked example.** The example installs all four sources and asks about nine paths. Read the table: `train.log` is ignored by the global file; `data/keep.log` is kept because `data/.gitignore` is closer than the global rule; `tiny.pt` is kept by the later `!tiny.pt`; but `weights/tiny.pt` stays ignored because its parent folder is excluded; `/build` catches `build/out.o` but not `src/build/out.o`. Then a tracked weight file shows that ignore rules do not apply to tracked files, and `git rm --cached` stops tracking it while keeping it on disk.

**Python** ([a22_gitignore.py](../code/day0/git_teams/examples/a22_gitignore.py), demo `gitignore`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("ignore")
# four sources of ignore rules, from lowest to highest precedence
box.global_config.write_text(f"[core]\n\texcludesFile = {box.root / 'global-ignore'}\n")
(box.root / "global-ignore").write_text("*.log\n")                 # your machine (core.excludesFile)
(repo.git_dir / "info" / "exclude").write_text("scratch/\n")      # this clone only, never shared
repo.write(".gitignore", "*.pt\n!tiny.pt\nweights/\n/build\n")    # shared with the team
repo.write("data/.gitignore", "!keep.log\n")                       # closer file beats parent rules

paths = ["train.log", "data/keep.log", "scratch/a.txt", "model.pt", "tiny.pt",
         "weights/tiny.pt", "build/out.o", "src/build/out.o", "src/app.py"]
for path in paths:
    repo.write(path, "x\n")
print(f"{'path':16} {'verdict':8} deciding rule (file:line:pattern)")
for path in paths:
    ignored = box.run(["git", "check-ignore", "-q", "--no-index", path], cwd=repo.path,
                      check=False).returncode == 0
    rule = repo.git("check-ignore", "-v", "--no-index", path, check=False).split("\t")[0]
    print(f"{path:16} {'IGNORED' if ignored else 'kept':8} {rule or '(no rule matches)'}")

print("\nignore rules never touch a file that is already tracked:")
repo.git("add", "-f", "model.pt")
repo.git("commit", "-q", "-m", "Accidentally track a weight")
repo.write("model.pt", "changed\n")
repo.show("status", "--short", "model.pt")
repo.show("rm", "--cached", "-q", "model.pt")
repo.show("status", "--short", "model.pt")
print("file still on disk:", (repo.path / "model.pt").exists())
box.remove()
```

**[run here]** `git_steps.py --demo gitignore` printed:

```text
path             verdict  deciding rule (file:line:pattern)
train.log        IGNORED  $SANDBOX/global-ignore:1:*.log
data/keep.log    kept     data/.gitignore:1:!keep.log
scratch/a.txt    IGNORED  .git/info/exclude:1:scratch/
model.pt         IGNORED  .gitignore:1:*.pt
tiny.pt          kept     .gitignore:2:!tiny.pt
weights/tiny.pt  IGNORED  .gitignore:3:weights/
build/out.o      IGNORED  .gitignore:4:/build
src/build/out.o  kept     (no rule matches)
src/app.py       kept     (no rule matches)

ignore rules never touch a file that is already tracked:
$ git status --short model.pt
 M model.pt
$ git rm --cached -q model.pt
$ git status --short model.pt
D  model.pt
file still on disk: True
```

In the shell:

```bash
git check-ignore -v --no-index weights/tiny.pt
git check-ignore -q --no-index tiny.pt; echo $?      # 1 means not ignored
git rm --cached model.pt                             # stop tracking, keep the file
```

**Common mistake.** Adding `*.pt` to `.gitignore` after committing `model.pt` and expecting it to vanish from the repository. It stays tracked, and every later edit still shows ` M`. Untrack it with `git rm --cached`, and remember the old commits still contain it (A.22, B.11).

**Check yourself.** You want to ignore everything in `results/` except `results/summary.csv`. Why does `results/` followed by `!results/summary.csv` fail, and what works?

<details><summary>Worked solution</summary>

`results/` excludes the directory itself, and "it is not possible to re-include a file if a parent directory of that file is excluded", so Git never looks inside. Ignore the contents instead: `results/*` then `!results/summary.csv`. The directory is no longer excluded, only its entries, so the negation can apply.

</details>

<a id="a22"></a>
## A.22 What Git stores, what it must never store, and a committed secret

**In plain words.** Git keeps every committed byte in every clone, forever, unless history is rewritten everywhere. That is excellent for source code, configuration, small data and documentation. It is wrong for two kinds of file. **Secrets** (passwords, API keys, cloud credentials, private keys): anyone with any clone, now or later, can read them. **Large binaries** (model weights, datasets, videos): every version stays in every clone, so the repository grows with each change (measured in B.11).

**Say it aloud.** "Deleting a file in a new commit removes it from the snapshot, not from history."

**How to think when a secret has been committed.** The order matters.

1. **Rotate first.** Treat the secret as compromised. Revoke it at the service that issued it and create a new one. **[from docs]** GitHub: "If the sensitive data is a secret, such as a password, token, or credential, first revoke or rotate the secret", and "Once the secret has been revoked or rotated and can no longer be used for access, you generally don't need to rewrite repository history" ([Removing sensitive data](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository#about-removing-sensitive-data-from-a-repository), accessed 2026-12-08).
2. **Check where it was used.** Use the issuing service's access logs to see whether the old secret was used after the leak.
3. **Only then consider rewriting history**, for data that cannot be rotated (personal data, for example). Rewriting "will change the hashes of the commits that introduced the sensitive data and all commits that came after" (same page), every collaborator must reclone, and forks, clones and cached views can still hold the data; GitHub's page describes contacting GitHub Support for cached views. **[from docs]** Git's own manual recommends against its old tool: "its use is not recommended. Please use an alternative history filtering tool such as git filter-repo" ([git-filter-branch, warning](https://git-scm.com/docs/git-filter-branch#_warning), accessed 2026-12-08).

This lesson does not run a history rewrite. The research course runs one on a throwaway fixture with a verified backup ([§1.6–1.7](00_git_and_github_for_research.md#16-rewrite-history-without-confusing-content-and-identity)) and gives the secrets procedure in [§3.9](00_git_and_github_for_research.md#39-secrets-rotate-first-then-repair-storage).

**Worked example.** A fake key (the string `FAKE-KEY-0000-for-teaching-only`, not a credential) is committed in `.env` and removed in the next commit. Today's files list only `app.py`. Searching every commit with `git grep` finds the key in `4d29f26`, and `git show HEAD~1:.env` prints it.

**Python** ([a23_secret_history.py](../code/day0/git_teams/examples/a23_secret_history.py), demo `secret-history`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

FAKE = "FAKE-KEY-0000-for-teaching-only"        # not a real credential
box = Sandbox.create()
repo = box.init("leak")
repo.commit_file("app.py", "print('hi')\n", "Start")
repo.commit_file(".env", f"API_KEY={FAKE}\n", "Add local settings")
repo.git("rm", "-q", ".env")
repo.git("commit", "-q", "-m", "Remove .env")
print("today's files:", repo.git("ls-files").split())
print("\nbut every commit is still reachable, and so is the blob:")
repo.graph()
for commit in repo.git("rev-list", "--all").split():
    hit = repo.git("grep", "-l", "API_KEY", commit, check=False)
    print(commit[:7], "contains:", hit.replace(commit + ":", "") or "-")
print("\nanyone with a clone can read it:", repo.git("show", "HEAD~1:.env"))
box.remove()
```

**[run here]** `git_steps.py --demo secret-history` printed:

```text
today's files: ['app.py']

but every commit is still reachable, and so is the blob:
* 2aa89e5 Remove .env (HEAD -> main)
* 4d29f26 Add local settings
* ec41807 Start
2aa89e5 contains: -
4d29f26 contains: .env
ec41807 contains: -

anyone with a clone can read it: API_KEY=FAKE-KEY-0000-for-teaching-only
```

In the shell:

```bash
git ls-files                                    # today's snapshot
git grep -l API_KEY $(git rev-list --all)       # every commit that contains it
git show HEAD~1:.env
```

**Prevention, in layers.** Keep secrets out of the repository entirely (environment variables, a secrets manager; the [AWS lesson](00_aws_from_zero.md) and [enterprise lesson](00_aws_terraform_git_enterprise.md) use short-lived credentials instead of stored keys). Ignore `.env` and commit a `.env.example` with placeholder values. Run a pre-commit check (B.8). Turn on server-side scanning: **[from docs]** "push protection blocks pushes that contain secrets before they reach your repository" ([Push protection](https://docs.github.com/en/code-security/concepts/secret-security/push-protection#what-is-push-protection), accessed 2026-12-08).

**Common mistake.** Making the repository private and considering the problem solved. Everyone with read access, every fork and every past clone keeps the secret; private is an access setting, not a vault.

**Check yourself.** You pushed an API key twenty minutes ago and nobody has pulled. Put these in order and justify the first: rewrite history; revoke the key; check the provider's access log for use of the key; create a new key and store it in a secrets manager.

<details><summary>Worked solution</summary>

Revoke the key first: you cannot know that nobody copied it: the server held it for twenty minutes, where anyone with read access, or an automated scanner on a public repository, could read it (my estimate of the risk). Only revocation ends that risk. Then create the replacement in a secrets manager, then check the access log for use of the old key during the window. Rewriting history comes last and is often unnecessary once the key is dead.

</details>

# Part B — Git for teams and enterprises

Part A treated one repository and one person. From here on, many people share a repository, and a server (GitHub in this lesson's examples; GitLab, Bitbucket and others have equivalents) enforces rules on it. Every GitHub feature below is described from GitHub's documentation and labelled **[from docs]**; no real GitHub repository was created or changed for this lesson. What can be demonstrated locally (merge methods, CODEOWNERS matching, hooks, signing, sparse clones, bisect) is run for real in the sandbox.

<a id="b1"></a>
## B.1 Branching models compared honestly

**In plain words.** A **branching model** is a team's agreement about which long-lived branches exist, where new work starts, how it returns, and how releases are cut.

**Continuous integration (CI)** runs automated checks when code changes (B.14). A **feature flag** is a setting that switches a feature on or off while its code stays deployed. A team can merge unfinished code with its flag off.

The four models you will meet:

| Model | Long-lived branches | How work flows | Fits | Costs |
|---|---|---|---|---|
| **Trunk-based development** | one (`main`, the trunk) | tiny branches or direct commits merged at least daily; unfinished features hidden behind flags | services deployed continuously; strong automated tests | needs fast CI, feature flags and discipline about small changes |
| **GitHub flow** | one (`main`) | branch → pull request → review → merge → deploy → delete branch | most web services and internal tools | no built-in place for supporting several released versions |
| **Release branches** (added to either model above) | `main` plus `release/X.Y` per supported version | fixes land on `main` first, then are cherry-picked to the release branches that need them | software customers install and run for years: libraries, SDKs, models with versions | every fix may need several backports |
| **Gitflow** | `main` and `develop`, plus feature, release and hotfix branches | features merge to `develop`; release branches stabilise; `main` holds only releases | scheduled releases of installed software with several versions in the field | many merges, long-lived divergence, slow integration |

**[from docs]** DORA describes trunk-based development as "each developer divides their own work into small batches and merges that work into trunk at least once (and potentially several times) a day", and recommends "three or fewer active branches" ([DORA, trunk-based development](https://dora.dev/capabilities/trunk-based-development/), accessed 2026-12-08). GitHub flow "is a lightweight, branch-based workflow": create a branch, make changes, create a pull request, address review comments, merge, delete the branch ([GitHub flow](https://docs.github.com/en/get-started/using-github/github-flow#following-github-flow), accessed 2026-12-08). Gitflow's author added a note in 2020: web apps are "continuously delivered, not rolled back... This is not the class of software that I had in mind", and "If your team is doing continuous delivery of software, I would suggest to adopt a much simpler workflow (like GitHub flow)" ([Driessen, A successful Git branching model, note of reflection](https://nvie.com/posts/a-successful-git-branching-model/#note-of-reflection-march-5-2020), accessed 2026-12-08). Gitflow's original post names the production branch `master`; this lesson says `main`.

**Say it aloud.** "We work trunk-based with release branches" means "everyone merges small changes into main daily, and we cut release/1.0 when we ship 1.0, then backport fixes to it".

**How to think.** Ask, in order: (1) How many versions of this software must we support at once? One: trunk-based or GitHub flow. Several: add release branches. (2) How fast and reliable is CI? Slow or flaky CI pushes teams toward longer branches, which makes integration harder; fix the CI rather than the model if you can. (3) Who deploys, and when? (4) Can we hide unfinished work behind a flag? (my estimate) Most teams new to this should start with GitHub flow and add release branches only when a customer needs an old version fixed.

**Worked example: a release branch and an upstream-first fix.** Version 1.0.0 is tagged and `release/1.0` is cut at the tag. `main` continues with a 1.1 feature. A crash fix lands on `main` first (so the next release cannot lose it), then is cherry-picked with `-x` onto `release/1.0`, which is tagged `v1.0.1`. The 1.1 feature never reaches the release branch.

**Python** ([b01_release_branch.py](../code/day0/git_teams/examples/b01_release_branch.py), demo `release-branch`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("release")
repo.commit_file("app.py", "version = '1.0.0'\n", "Prepare 1.0.0")
repo.git("tag", "-a", "v1.0.0", "-m", "Release 1.0.0")
repo.git("branch", "release/1.0")                  # cut the release branch at the tag
repo.commit_file("feature.py", "new = True\n", "Start the 1.1 feature")
fix = repo.commit_file("parse.py", "strict = True\n", "Fix a parsing crash")   # fixed on main first

repo.git("switch", "-q", "release/1.0")
repo.show("cherry-pick", "-x", fix)                 # -x records where the fix came from
repo.write("app.py", "version = '1.0.1'\n")
repo.git("commit", "-q", "-am", "Release 1.0.1")
repo.git("tag", "-a", "v1.0.1", "-m", "Release 1.0.1")
repo.graph()
print("\nmessage of the backported fix:")
print(repo.git("log", "-1", "--format=%B", "HEAD~1"))
print("feature.py on release/1.0?", (repo.path / "feature.py").exists())
box.remove()
```

**[run here]** `git_steps.py --demo release-branch` printed:

```text
$ git cherry-pick -x 9f6d871
[release/1.0 f3ad504] Fix a parsing crash
 Date: Tue Dec 8 12:04:00 2026 +0000
 1 file changed, 1 insertion(+)
 create mode 100644 parse.py
* 3238202 Release 1.0.1 (HEAD -> release/1.0, tag: v1.0.1)
* f3ad504 Fix a parsing crash
| * 9f6d871 Fix a parsing crash (main)
| * de29c38 Start the 1.1 feature
|/
* 11fc7e2 Prepare 1.0.0 (tag: v1.0.0)

message of the backported fix:
Fix a parsing crash

(cherry picked from commit 9f6d87191c0a8968465ff1a2873fbf18d542f430)
feature.py on release/1.0? False
```

In the shell:

```bash
git tag -a v1.0.0 -m 'Release 1.0.0';  git branch release/1.0
git commit ...                     # feature, then the fix, on main
git switch release/1.0
git cherry-pick -x 9f6d871         # adds "(cherry picked from commit ...)"
git commit -am 'Release 1.0.1';  git tag -a v1.0.1 -m 'Release 1.0.1'
```

**[from docs]** The `-x` option appends "(cherry picked from commit ...)" and is meant for "cherry-picking between two publicly visible branches (e.g. backporting a fix to a maintenance branch for an older release from a development branch)" ([git-cherry-pick](https://git-scm.com/docs/git-cherry-pick), accessed 2026-12-08).

**Common mistake.** Fixing on the release branch only. The next release, cut from `main`, ships the bug again. Fix on `main` first, then backport.

**Check yourself.** A team deploys its web service ten times a day and never supports old versions. Which model fits, and which column of the table rules out Gitflow?

<details><summary>Worked solution</summary>

Trunk-based development or GitHub flow. Gitflow's "fits" column assumes several released versions in the field and scheduled releases; its costs (long-lived `develop`, many merges) buy nothing when every commit to `main` deploys. Its own author says the same in the 2020 note.

</details>

<a id="b2"></a>
## B.2 Commit message conventions

**In plain words.** A commit message is the only explanation that travels with a change forever. Git suggests a shape, and many teams add a machine-readable convention on top.

**[from docs]** Git: "Though not required, it's a good idea to begin the commit message with a single short (no more than 50 characters) line summarizing the change, followed by a blank line and then a more thorough description" ([git-commit, discussion](https://git-scm.com/docs/git-commit#_discussion), accessed 2026-12-08). Conventional Commits 1.0.0 defines the header `<type>[optional scope]: <description>`; "a commit of the type `fix` patches a bug" (correlating with a PATCH release), "a commit of the type `feat` introduces a new feature" (a MINOR release), and a `BREAKING CHANGE:` footer or a `!` after the type or scope marks a breaking change (a MAJOR release) ([Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/#summary), accessed 2026-12-08).

**Say it aloud.** `feat(api)!: remove the v1 endpoint` reads "a feature in the api area, breaking: remove the v1 endpoint".

**How to think.** The subject says *what* changed, in the imperative ("Fix", "Add"), short enough to read in `git log --oneline`. The body says *why*, and links evidence: the issue, the failing test, the measurement. Ask: could someone running `git blame` in two years understand why this line exists from the message alone?

**Worked example.** [team_rules.py](../code/day0/git_teams/team_rules.py) contains `parse_commit_message` (a strict Conventional Commits header parser) and `bump_for` (the version bump a list of messages implies). The example parses four messages, then reads the real messages since tag `v1.4.2` from a sandbox repository and computes the next version.

**Python** ([b02_commit_messages.py](../code/day0/git_teams/examples/b02_commit_messages.py), demo `commit-messages`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox
from team_rules import parse_commit_message, bump_for, bump

for msg in ["fix(parser): handle empty lines",
            "feat: add a --dry-run flag",
            "feat(api)!: remove the v1 endpoint",
            "Updated stuff"]:
    try:
        print(f"{msg:38} -> {parse_commit_message(msg)}")
    except ValueError as err:
        print(f"{msg:38} -> rejected: {err}")

box = Sandbox.create()
repo = box.init("changelog")
repo.commit_file("a.py", "1\n", "feat: first public version")
repo.git("tag", "-a", "v1.4.2", "-m", "Release 1.4.2")
repo.commit_file("a.py", "2\n", "fix: close the file after reading")
repo.commit_file("b.py", "1\n", "feat(cli): add --quiet")
last = repo.git("describe", "--tags", "--abbrev=0")
raw = repo.git("log", "-z", "--format=%B", f"{last}..HEAD")
messages = [m.strip("\n") for m in raw.split("\0") if m.strip("\n")]
level = bump_for(messages)
print(f"\nsince {last}: {messages}")
print(f"implied bump: {level} -> next version {bump(last.lstrip('v'), level)}")
box.remove()
```

**[run here]** `git_steps.py --demo commit-messages` printed:

```text
fix(parser): handle empty lines        -> {'type': 'fix', 'scope': 'parser', 'breaking': False, 'description': 'handle empty lines'}
feat: add a --dry-run flag             -> {'type': 'feat', 'scope': None, 'breaking': False, 'description': 'add a --dry-run flag'}
feat(api)!: remove the v1 endpoint     -> {'type': 'feat', 'scope': 'api', 'breaking': True, 'description': 'remove the v1 endpoint'}
Updated stuff                          -> rejected: not a conventional commit header: 'Updated stuff'

since v1.4.2: ['feat(cli): add --quiet', 'fix: close the file after reading']
implied bump: minor -> next version 1.5.0
```

`git describe --tags --abbrev=0` prints the most recent tag reachable from HEAD; `git log -z --format=%B v1.4.2..HEAD` prints their complete messages, separated by NUL bytes. `%B` keeps the body and any `BREAKING CHANGE:` footer; `%s` would lose that footer. Split on NUL (`"\0"`), not on newlines inside each message. **[from docs]** See [git-log](https://git-scm.com/docs/git-log), accessed 2026-12-08. The revised extraction passed pure tests; a fresh Git execution remains unverified. The saved transcript uses messages without bodies, so its expected output is unchanged.

**Common mistake.** Messages such as `Updated stuff`, `fix`, `wip`. The parser rejects the first; a reviewer should reject all three. A convention that a machine checks (for example in the server-side hook of B.8 or a CI job) survives deadlines better than a guideline.

**Check yourself.** Messages since `v2.3.1`: `fix: off-by-one in sampler`, `docs: explain the config`, `fix(io)!: rename load() to read()`. What is the next version?

<details><summary>Worked solution</summary>

The third message has `!`, so it is breaking: a MAJOR bump, `3.0.0`. `bump_for` returns `"major"` as soon as it sees a breaking change, and `bump("2.3.1", "major")` returns `3.0.0`.

</details>

<a id="b3"></a>
## B.3 Pull requests and code review as a control

**In plain words.** A **pull request** (PR; GitLab calls it a *merge request*) is a request to merge one branch (the *head*) into another (the *base*), together with a discussion, a review and automated checks. The research course covers creating and merging PRs with `gh` ([§2.5–2.6](00_git_and_github_for_research.md#25-pull-requests-a-proposal-with-a-base-and-a-head)). Here the focus is why an organisation relies on review.

A **control**, in audit language, is a procedure that prevents or detects a mistake or misuse. Review is a *preventive* control when the server requires an approval before merging (B.4), and a *detective* one when it leaves a record of who approved what. It works only if the reviewer is independent of the author and actually reads the change.

**Say it aloud.** "Merge feature into main after one approving review and green checks."

**How to think, as a reviewer.** (1) What is the change supposed to do, and does the description say why? (2) Is it small enough to review? (my estimate) Changes over a few hundred lines get skimmed. (3) Are there tests that would fail without it? (4) What could it break: interfaces, permissions, data, cost? (5) Is anything here that should not be in Git (A.22)?

**Review etiquette.** Review the code, not the person. Say what would resolve a comment ("this reads the ignored checkpoint; can the test use the fixture instead?"). Label optional remarks as optional ("nit:"). Approve when your blocking concerns are resolved, rather than holding a PR for preferences. As an author, keep PRs small and self-contained, answer every comment with a change or a reason, and never resolve a thread silently.

**Worked example.** The CODEOWNERS example in B.5 computes the teams requested for review from the files a PR changes. Listing several owners on one line does not require all their approvals.

**Common mistake.** Treating approval as a rubber stamp. An approval from someone who did not read the diff gives the organisation false assurance, which is worse than none.

**Check yourself.** Why is a self-approval worthless as a control, even if the author is the most senior engineer?

<details><summary>Worked solution</summary>

A control must be able to catch the author's own mistake or misuse. Independence is the point: a second person with different assumptions reads the change. The author approving their own change adds no check. **[from docs]** "Pull request authors cannot approve their own pull requests" ([Approving a pull request with required reviews](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/reviewing-changes-in-pull-requests/approving-a-pull-request-with-required-reviews), accessed 2026-12-08); branch rules (B.4) decide how many approvals from others are required.

</details>

<a id="b4"></a>
## B.4 Protected branches, rulesets, required reviews and required status checks

**In plain words.** A **protected branch** has server-side rules that ordinary pushes cannot break. A **ruleset** is GitHub's newer, named collection of rules that can target many branches or tags and, on some plans, many repositories. A **status check** is a pass/fail result reported on a commit by CI or another tool; a **required** check must pass before merging.

**[from docs]** Protection settings include requiring pull-request reviews before merging ("Optionally, you can choose to require reviews from code owners"; "Dismiss stale pull request approvals when new commits are pushed"), requiring status checks, conversation resolution, signed commits, linear history, merge queues, deployments, locking the branch and restricting who can push; "By default, GitHub blocks force pushes on all protected branches" and "By default, you cannot delete a protected branch". The rules do not apply to administrators unless you choose "Do not allow bypassing the above settings" ([About protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches#about-branch-protection-settings), accessed 2026-12-08). For rulesets: "all applicable rules are enforced"; "If the same rule is defined in different ways across the aggregated rulesets, the most restrictive version of the rule applies"; rulesets also layer with branch protection rules; a ruleset can have a bypass list; "For organizations on the GitHub Enterprise plan, you can set up rulesets at the organization level"; rulesets are available on public repositories with GitHub Free and on public and private repositories with Pro, Team and Enterprise Cloud ([About rulesets](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets#about-rulesets), accessed 2026-12-08).

**Say it aloud.** "main is protected: two approvals including a code owner, required checks `tests` and `lint`, no force pushes, no bypass."

**How to think, as the person setting rules.** (1) What must never happen on `main`? (Unreviewed code, failing tests, rewritten history.) Each answer maps to a rule. (2) Who can bypass, and is every bypass logged (B.16)? Keep the bypass list empty or tiny. (3) Do the required checks actually test what matters, and are they fast enough that people do not route around them? (4) Are the rules defined once (an organisation ruleset) or copied by hand into hundreds of repositories, where they drift?

**Worked example (a rule set written down, not applied).** For a repository that holds Terraform for production (the [Terraform lesson](00_terraform_from_zero.md)): require a pull request; require 2 approvals; require review from code owners; dismiss stale approvals; require status checks `fmt`, `validate`, `plan`; require conversation resolution; require linear history; block force pushes and deletion; do not allow bypassing. Each rule closes a specific path: stale approval dismissal, for example, stops an author from getting approval for a harmless diff and then pushing a different one.

**What you can demonstrate locally.** The server-side enforcement mechanism is the same idea as the `pre-receive` hook in B.8: the server decides, and the client cannot skip it. Hosted rules themselves are **[from docs]**; none were configured for this lesson.

**Common mistake.** Requiring a status check by a name that no workflow reports. The PR then waits forever; or, worse, the rule is quietly removed to unblock a release. Check the exact check names a workflow produces before requiring them.

**Check yourself.** An author gets an approval, then pushes one more commit that adds a new dependency. Which setting makes the approval no longer count?

<details><summary>Worked solution</summary>

"Dismiss stale pull request approvals when new commits are pushed." With it, the new commit invalidates the earlier approval, and the change needs a fresh review.

</details>

<a id="b5"></a>
## B.5 CODEOWNERS: a file, a precedence rule, and a resolver you can test

**In plain words.** A `CODEOWNERS` file maps path patterns to the people or teams responsible for them. When a PR changes a matching file, GitHub requests a review from those owners, and a branch rule can require their approval.

**[from docs]** The file can live in `.github/`, the repository root or `docs/`, and "GitHub will search for them in that order and use the first one it finds". Patterns follow most `.gitignore` rules, but "the last matching pattern takes the most precedence"; "Using `!` to negate a pattern doesn't work" and "Using `[ ]` to define a character range doesn't work". "CODEOWNERS paths are case sensitive." Owners "must have explicit `write` access to the repository". A pattern with no owners means that, for example, "changes to `apps/github` can be made with the approval of any user who has write access to the repository". To make owner review mandatory, "enable the option 'Require review from Code Owners'" in the branch rule. One approval is then enough, even when a line lists several owners: "When reviews from code owners are required, an approval from any of the owners is sufficient to meet this requirement", and of its two-owner example, "approvals from both are not required" ([About code owners](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners#codeowners-file-location), accessed 2026-12-08). The same page's example states that `docs/*` matches `docs/getting-started.md` but not files nested deeper such as `docs/build-app/troubleshooting.md`.

**IAM** means *identity and access management*: rules about who can access which resources. **SRE** means *site reliability engineering*: the work of keeping services reliable; `@acme/sre` names that team here.

**Say it aloud.** `/infra/modules/iam/ @acme/security @acme/sre` reads "anything under infra-slash-modules-slash-iam at the root is owned by the security team and the SRE team". Owned by both does not mean approved by both. With required code-owner review, an approval from security *or* from SRE satisfies this line. If the security team must approve every IAM change, list only `@acme/security` on that line and require code-owner approval. A two-approval minimum does not choose the reviewers’ teams; two eligible SRE reviewers could satisfy it without security.

**How to think.** For a path, read the file top to bottom and keep the *last* line whose pattern matches. That is the whole precedence rule, and it is the opposite of a firewall's "first match wins". So put the broad fallback (`*`) first and the most specific rules last.

**The resolver.** `owners_for(path, text)` in [team_rules.py](../code/day0/git_teams/team_rules.py) implements that rule. It translates each pattern into a regular expression: a pattern without a `/` (except a trailing one) matches at any depth; a leading or inner `/` anchors it at the root; `*` matches within one path segment, `**` across segments; a pattern that matches a directory also matches every file below it, except that a trailing `/*` matches direct children only, as GitHub's `docs/*` example states. It raises an error for `!` and `[ ]`, which GitHub does not support. It is a teaching model written from the documentation, tested against the documented examples, not GitHub's own code.

**Worked example.** Read the file in the example and predict each owner before reading the output. `infra/scripts/plan.py` matches both `*.py` (line 3) and `/infra/` (line 4); line 4 is later, so SRE owns it, not the Python reviewers. `docs/api/auth.md` is nested below `docs/`, so `docs/*` does not match and the `*` fallback applies. `models/weights.md` matches the last line, which lists no owners. Finally the example computes the reviewers a branch's PR needs from `git diff --name-only main...change-iam`.

**Python** ([b04_codeowners.py](../code/day0/git_teams/examples/b04_codeowners.py), demo `codeowners`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox
from team_rules import owners_for

CODEOWNERS = """\
# Lines are read top to bottom; the LAST matching line wins.
*                     @acme/platform
*.py                  @acme/python-reviewers
/infra/               @acme/sre
/infra/modules/iam/   @acme/security @acme/sre
docs/*                @acme/writers
**/migrations         @acme/dba
/models/weights.md
"""
box = Sandbox.create()
repo = box.init("owners")
repo.write(".github/CODEOWNERS", CODEOWNERS)
repo.commit_file("README.md", "hi\n", "Start")
repo.git("add", ".github/CODEOWNERS")
repo.git("commit", "-q", "-m", "Add CODEOWNERS")

text = repo.read(".github/CODEOWNERS")
for path in ["README.md", "train.py", "infra/main.tf", "infra/modules/iam/role.tf",
             "infra/scripts/plan.py", "docs/intro.md", "docs/api/auth.md",
             "app/db/migrations/0001.sql", "models/weights.md"]:
    owners, line = owners_for(path, text)
    print(f"{path:28} line {line}: {' '.join(owners) or '(no owners)'}")

print("\nreviewers a pull request would need, from its changed files:")
repo.git("switch", "-q", "-c", "change-iam")
repo.commit_file("infra/modules/iam/role.tf", "# role\n", "Tighten the role")
repo.commit_file("train.py", "lr = 0.1\n", "Tune lr")
changed = repo.git("diff", "--name-only", "main...change-iam").splitlines()
needed = sorted({o for p in changed for o in owners_for(p, text)[0]})
print(changed, "->", needed)
box.remove()
```

**[run here]** `git_steps.py --demo codeowners` printed:

```text
README.md                    line 2: @acme/platform
train.py                     line 3: @acme/python-reviewers
infra/main.tf                line 4: @acme/sre
infra/modules/iam/role.tf    line 5: @acme/security @acme/sre
infra/scripts/plan.py        line 4: @acme/sre
docs/intro.md                line 6: @acme/writers
docs/api/auth.md             line 2: @acme/platform
app/db/migrations/0001.sql   line 7: @acme/dba
models/weights.md            line 8: (no owners)

reviewers a pull request would need, from its changed files:
['infra/modules/iam/role.tf', 'train.py'] -> ['@acme/python-reviewers', '@acme/security', '@acme/sre']
```

`main...change-iam` (three dots) reads "changes on change-iam since it split from main", which is exactly the diff a PR shows.

**Common mistake.** Writing the specific rule first and the fallback last. `/infra/ @acme/sre` followed by `* @acme/platform` gives *everything*, including infra, to platform, because the later `*` matches every path. Another: listing a team that lacks write access; GitHub then does not treat it as an owner.

**Check yourself.** Add the line `*.tf @acme/terraform` at the end of the example file. Who owns `infra/modules/iam/role.tf` now? Who owns `infra/main.tf`? Check with `owners_for`.

<details><summary>Worked solution</summary>

Both `.tf` files now match the new last line, so both belong to `@acme/terraform` alone, and the security team is no longer requested on the IAM module. That is probably not what the security team wants: put `*.tf` *before* the `/infra/` lines so the more specific rules still win.

</details>

<a id="b6"></a>
## B.6 Merge methods on a pull request: merge commit, squash, rebase

**In plain words.** When a PR is merged on GitHub, the repository's settings allow up to three methods, and each leaves different history.

**[from docs]** Merge commit: "The pull request is merged using the --no-ff option." Squash: "the pull request's commits are squashed into a single commit." Rebase and merge: it "always updates the committer information and creates new commit SHAs, whereas git rebase does not change the committer information when the rebase happens on top of an ancestor commit" ([About pull request merges](https://docs.github.com/en/pull-requests/reference/pull-request-merges#merge-your-commits), accessed 2026-12-08). Administrators can "enforce one type of merge method... by only enabling the desired method for your repository" ([About merge methods on GitHub](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/about-merge-methods-on-github), accessed 2026-12-08).

**Say it aloud.** "Squash and merge" reads "turn the whole PR into one new commit on main".

**How to think.** What will people need from `main`'s history later? To see that a feature arrived as a unit with its original commits: merge commit. One clean commit per PR, easy to revert in one step: squash. A straight line that keeps each (well-made) commit, good for bisect: rebase. Whatever you choose, the original branch commits may stop being ancestors of `main`; that matters for tooling that asks "is this commit on main?".

**Worked example.** The same PR (three commits `WIP`, `Fix typo`, `Add tests`, while `main` gained `Docs`) is merged three ways locally. All three end with identical files. Only the merge commit keeps the original feature tip as an ancestor of `main`; squash leaves one commit; rebase leaves three copies with new IDs.

**Python** ([b03_merge_methods.py](../code/day0/git_teams/examples/b03_merge_methods.py), demo `merge-methods`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

def build(box, name):
    repo = box.init(name)
    repo.commit_file("app.py", "v1\n", "Start")
    repo.git("switch", "-q", "-c", "feature")
    repo.commit_file("f1.py", "1\n", "WIP")
    repo.commit_file("f2.py", "2\n", "Fix typo")
    repo.commit_file("f3.py", "3\n", "Add tests")
    repo.git("switch", "-q", "main")
    repo.commit_file("docs.md", "d\n", "Docs")
    return repo

box = Sandbox.create()
for method in ("merge commit", "squash", "rebase"):
    repo = build(box, method.replace(" ", "-"))
    tip = repo.git("rev-parse", "feature")
    if method == "merge commit":
        repo.git("merge", "--no-ff", "--no-edit", "feature")
    elif method == "squash":
        repo.git("merge", "--squash", "feature")
        repo.git("commit", "-q", "-m", "Add feature (#12)")
    else:
        repo.git("rebase", "-q", "main", "feature")
        repo.git("switch", "-q", "main")
        repo.git("merge", "-q", "--ff-only", "feature")
    ancestor = box.run(["git", "merge-base", "--is-ancestor", tip, "main"],
                       cwd=repo.path, check=False).returncode == 0
    print(f"== {method}: original feature tip is an ancestor of main: {ancestor}")
    repo.graph("main")
    print("files on main:", repo.git("ls-files").split(), "\n")
box.remove()
```

**[run here]** `git_steps.py --demo merge-methods` printed:

```text
== merge commit: original feature tip is an ancestor of main: True
*   3d6d481 Merge branch 'feature' (HEAD -> main)
|\
| * afb472c Add tests (feature)
| * 4a53674 Fix typo
| * baf168a WIP
* | f9188cc Docs
|/
* b2966a0 Start
files on main: ['app.py', 'docs.md', 'f1.py', 'f2.py', 'f3.py']

== squash: original feature tip is an ancestor of main: False
* 71a1aaa Add feature (#12) (HEAD -> main)
* ab46c75 Docs
* 0fbacd9 Start
files on main: ['app.py', 'docs.md', 'f1.py', 'f2.py', 'f3.py']

== rebase: original feature tip is an ancestor of main: False
* 281f4cf Add tests (HEAD -> main, feature)
* ad5e6c5 Fix typo
* 7f13f68 WIP
* 463be10 Docs
* 98986d5 Start
files on main: ['app.py', 'docs.md', 'f1.py', 'f2.py', 'f3.py']
```

The local commands that model each method:

```bash
git merge --no-ff feature                                 # merge commit
git merge --squash feature && git commit -m 'Add feature (#12)'   # squash
git rebase main feature && git switch main && git merge --ff-only feature   # rebase
git merge-base --is-ancestor <old feature tip> main; echo $?      # 0 = yes
```

**Common mistake.** Deleting a squash-merged branch with `git branch -d`. **[run here]** in a sandbox, after `git merge --squash f` and a commit, `git branch -d f` printed `error: the branch 'f' is not fully merged` and `hint: If you are sure you want to delete it, run 'git branch -D f'` (saved in squash_branch_delete.txt (local/historical artifact omitted)). Git is right: the branch's commits are not ancestors of `main`; their *change* arrived as a different commit. Confirm the PR merged, then use `git branch -D`.

**Check yourself.** A team uses squash merging and wants to bisect regressions down to the individual commit an engineer wrote inside the PR. Why can't it, and what would it change?

<details><summary>Worked solution</summary>

After a squash, `main` contains one commit per PR; the inside commits are not on `main`, so bisect can narrow down only to the PR. To bisect finer, use rebase merging (each commit lands on `main`) and require each commit to build and pass tests; or keep PRs small enough that one PR is a fine enough answer.

</details>

<a id="b7"></a>
## B.7 Signed commits and tags: what a signature proves, and what it does not

**In plain words.** Anyone can set `user.name` and `user.email` to anything (the sandbox calls itself Ada Example). A **signature** adds cryptographic evidence: the holder of a particular private key signed exactly this commit or tag object. A verifier with the matching public key, and a list of keys it trusts, can check it.

**What a valid signature proves:** these exact bytes (tree, parents, author, message) were signed by that key, and have not changed since. **What it does not prove:** that the named person typed the code, that the code is correct or safe, that it was reviewed, or that the key was not stolen. Trust comes from your policy about which keys you accept.

**[from docs]** `gpg.format` defaults to "openpgp"; "Other possible values are 'x509', 'ssh'". With `ssh`, `user.signingKey` "can contain the path to either your private ssh key or the public key when ssh-agent is used", and `gpg.ssh.allowedSignersFile` is "A file containing ssh public keys which you are willing to trust" ([git-config, gpg.format](https://git-scm.com/docs/git-config#Documentation/git-config.txt-gpgformat), accessed 2026-12-08). GitHub: "Using GPG, SSH, or S/MIME, you can sign tags and commits locally", and it marks them "Verified" or "Partially verified"; "By default vigilant mode is not enabled" ([About commit signature verification](https://docs.github.com/en/authentication/managing-commit-signature-verification/about-commit-signature-verification#about-commit-signature-verification), accessed 2026-12-08). Signed tags: `git tag -s` makes "a cryptographically signed tag, using the default signing key" ([git-tag](https://git-scm.com/docs/git-tag#_description), accessed 2026-12-08).

**SSH or GPG?** SSH signing reuses a key type most engineers already manage, and the trust list is a simple text file. GPG (OpenPGP) has its own keyring, expiry and web-of-trust machinery. (my estimate) For a team starting today on GitHub, SSH signing is simpler; organisations with an existing OpenPGP or S/MIME (x509) infrastructure keep using it.

**Say it aloud.** `%G?` printing `G` reads "good signature"; `N` reads "no signature".

**How to think.** (1) Which keys do we trust, and where is that list kept and reviewed? (2) What happens when someone leaves or a key leaks? (Remove it from the trust list and from the hosting account; old signatures stay mathematically valid, but the policy now rejects the key.) (3) Is signing *required* (a branch rule, B.4) or merely encouraged?

**Worked example.** The example makes a throwaway Ed25519 key *inside the sandbox* (never in your `~/.ssh`), configures signing for that one repository, signs one commit, and leaves the next unsigned. `git log --format='%G? %GS'` shows `G ada@example.invalid` and `N`. The signature is stored inside the commit object as a `gpgsig` header, which the zlib reader shows. Rewriting the commit (here, changing its message) creates a new object with no signature. The key and signature bytes differ on every run, so the example prints only lines that do not depend on them.

**Python** ([b06_signing.py](../code/day0/git_teams/examples/b06_signing.py), demo `signing`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox, read_object

box = Sandbox.create()
keys = box.root / "keys"                       # a throwaway key, never in your ~/.ssh
keys.mkdir()
box.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "ada@example.invalid",
         "-f", str(keys / "signing")])
public = (keys / "signing.pub").read_text().split()
(keys / "allowed_signers").write_text(f"ada@example.invalid {public[0]} {public[1]}\n")

repo = box.init("signed")
repo.git("config", "gpg.format", "ssh")                         # repository-local settings
repo.git("config", "user.signingKey", str(keys / "signing"))
repo.git("config", "gpg.ssh.allowedSignersFile", str(keys / "allowed_signers"))

repo.write("a.txt", "signed content\n")
repo.git("add", "a.txt")
repo.git("commit", "-q", "-S", "-m", "A signed commit")
repo.commit_file("b.txt", "unsigned\n", "An unsigned commit")

print("%G? = signature status (G good, N none), %GS = signer")
print(repo.git("log", "--format=%G? %GS | %s"))
kind, size, body = read_object(repo, repo.git("rev-parse", "HEAD~1"))
header_lines = body.decode().splitlines()
print("\nthe signature lives inside the commit object:")
print("\n".join(header_lines[:4]))
print("   ... (signature lines) ...")
ok = box.run(["git", "verify-commit", "HEAD~1"], cwd=repo.path, check=False)
print("\ngit verify-commit HEAD~1 -> exit", ok.returncode, "|", ok.stderr.split(" with ")[0])

print("\nrewriting the commit (here: a new message) drops the signature:")
repo.git("switch", "-q", "--detach", "HEAD~1")
repo.git("commit", "-q", "--amend", "-m", "A signed commit, reworded")
print(repo.git("log", "-1", "--format=%G? | %s"))
box.remove()
```

**[run here]** `git_steps.py --demo signing` printed:

```text
%G? = signature status (G good, N none), %GS = signer
N  | An unsigned commit
G ada@example.invalid | A signed commit

the signature lives inside the commit object:
tree 4588a5c622c7b494a501343b782d2d928c5e447f
author Ada Example <ada@example.invalid> 1796731260 +0000
committer Ada Example <ada@example.invalid> 1796731260 +0000
gpgsig -----BEGIN SSH SIGNATURE-----
   ... (signature lines) ...

git verify-commit HEAD~1 -> exit 0 | Good "git" signature for ada@example.invalid

rewriting the commit (here: a new message) drops the signature:
N | A signed commit, reworded
```

In the shell, start in a fresh throwaway directory with isolated Git settings (A.2). Create the repository, key folder and staged file **(unverified as a shell run)**:

```bash
git init -b main
git config user.name 'Ada Example'
git config user.email ada@example.invalid
mkdir -p keys
ssh-keygen -q -t ed25519 -N '' -C ada@example.invalid -f keys/signing
echo "ada@example.invalid $(cut -d' ' -f1,2 keys/signing.pub)" > keys/allowed_signers
git config gpg.format ssh
git config user.signingKey "$PWD/keys/signing"
git config gpg.ssh.allowedSignersFile "$PWD/keys/allowed_signers"
printf 'signed example\n' > example.txt
git add example.txt
git commit -S -m 'A signed commit'
git verify-commit HEAD
```

The research course runs the same local check as drill 21 ([§3.8](00_git_and_github_for_research.md#38-signed-commits-verify-content-without-overstating-trust)). Whether GitHub shows "Verified" for such a commit was not tested (unverified): that needs the public key registered on an account as a signing key.

**Common mistake.** Reading "Verified" as "safe to deploy". It says who signed, not what the code does. Another: putting an unencrypted signing key on a shared machine; the demonstration key is unencrypted only because it lives for a fraction of a second in a temporary folder.

**Check yourself.** A branch rule requires signed commits, and the team uses rebase merging done by the server. Who signs the rebased commits?

<details><summary>Worked solution</summary>

Rebasing creates new commit objects (A.13), so the original signatures do not carry over; the transcript shows the same effect for an amend. The new commits are made by the server, so only the server could sign them, and on GitHub it does not. **[from docs]** With "Rebase and Merge", "the commits in the head branch are added to the base branch without commit signature verification", because "GitHub doesn't have access to the committer's private signing keys, so it can't sign the commit on the user's behalf"; the documented workaround "is to rebase and merge locally, and then push the changes to the pull request's base branch" ([About commit signature verification](https://docs.github.com/en/authentication/managing-commit-signature-verification/about-commit-signature-verification), accessed 2026-12-08). So on GitHub, do not combine required signed commits with server-side rebase merging; use merge commits or squash merges. GitHub signs the one commit it creates for those, but it still checks the pull request's own commits, so "unsigned commits on the head branch can block a squash merge" ([About protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches), accessed 2026-12-08): every author must sign too. Other hosts differ; check yours.

</details>

<a id="b8"></a>
## B.8 Hooks: client-side help, server-side enforcement

**In plain words.** A **hook** is a program Git runs at a fixed moment, from `.git/hooks/` (or the folder named by `core.hooksPath`). Client-side hooks run on a developer's machine (`pre-commit` before a commit is recorded, `commit-msg` on the message, `pre-push` before a push). Server-side hooks run on the server during a push (`pre-receive`, `update`, `post-receive`).

**[from docs]** `pre-commit` "is invoked by git-commit, and can be bypassed with the `--no-verify` option"; "Exiting with a non-zero status from this script causes the `git commit` command to abort before creating a commit." For `pre-receive`: "If the hook exits with non-zero status, none of the refs will be updated" ([githooks](https://git-scm.com/docs/githooks#_pre_commit), accessed 2026-12-08). Pro Git: "client-side hooks are not copied when you clone a repository", so "If your intent with these scripts is to enforce a policy, you'll probably want to do that on the server side" ([Pro Git, Git Hooks](https://git-scm.com/book/en/v2/Customizing-Git-Git-Hooks#_client_side_hooks), accessed 2026-12-08).

**Say it aloud.** "pre-commit is a courtesy; pre-receive is a rule."

**How to think.** A client hook gives fast feedback to an honest developer, but anyone can skip it with `--no-verify`, delete it, or never install it. Anything the organisation *relies on* must run where the developer cannot skip it: a server-side hook on a self-hosted server, or on GitHub, branch rules, required status checks and push protection (B.4, A.22). On GitHub, your own pre-receive scripts are a feature of the self-hosted product: **[from docs]** "Pre-receive hooks are scripts that run on the GitHub Enterprise Server appliance that you can use to implement quality checks" ([About pre-receive hooks, GitHub Enterprise Server](https://docs.github.com/en/enterprise-server@latest/admin/enforcing-policies/enforcing-policy-with-pre-receive-hooks/about-pre-receive-hooks), accessed 2026-12-08). That github.com offers no way to upload such a script is my reading of that page's scope, not a sentence on it.

**Worked example.** Both hooks below are written in Python. The client `pre-commit` reads the staged diff and refuses lines containing the fake secret marker. The server `pre-receive`, installed in a bare repository, reads one `old new refname` line per updated branch from standard input, lists the new commits with `git rev-list`, and searches each commit’s `git show` text, refusing the whole push if that display contains the marker. These are text-patch demonstrations, not complete content scanners: binary blobs can pass both hooks. The hooks also do not check subprocess failures. A production scanner must inspect blob bytes and reject read failures explicitly. The transcript shows the client hook stopping an ordinary commit, the developer bypassing it with `--no-verify`, and the server refusing the push anyway: `! [remote rejected] main -> main (pre-receive hook declined)`.

**Python** ([b05_hooks.py](../code/day0/git_teams/examples/b05_hooks.py), demo `hooks`):

```python
import os, sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

PRE_COMMIT = f"""#!{sys.executable}
# Client-side pre-commit hook: refuse staged lines that look like a secret.
import re, subprocess, sys
staged = subprocess.run(["git", "diff", "--cached", "-U0"], capture_output=True, text=True).stdout
hits = [l for l in staged.splitlines() if l.startswith("+") and re.search(r"FAKE-KEY-", l)]
if hits:
    print("pre-commit: refusing a staged secret:", hits[0][1:])
    sys.exit(1)
"""
PRE_RECEIVE = f"""#!{sys.executable}
# Server-side pre-receive hook: the same rule, applied to every pushed commit.
import subprocess, sys
for line in sys.stdin:                       # one line per updated ref: old new refname
    old, new, ref = line.split()
    span = new if set(old) == {{"0"}} else f"{{old}}..{{new}}"
    commits = subprocess.run(["git", "rev-list", span], capture_output=True, text=True).stdout.split()
    for c in commits:
        diff = subprocess.run(["git", "show", c], capture_output=True, text=True).stdout
        if "FAKE-KEY-" in diff:
            print(f"pre-receive: commit {{c[:7]}} on {{ref}} contains a secret; push refused")
            sys.exit(1)
"""

def install(repo, name, text):
    hook = repo.git_dir / "hooks" / name
    hook.write_text(text)
    os.chmod(hook, 0o755)          # Git runs a hook only if it is executable

box = Sandbox.create()
server = box.bare("server.git")
install(server, "pre-receive", PRE_RECEIVE)
dev = box.init("dev")
install(dev, "pre-commit", PRE_COMMIT)
dev.commit_file("app.py", "print('hi')\n", "Start")
dev.git("remote", "add", "origin", str(server.path))
dev.git("push", "-q", "origin", "main")

print("1. the client hook stops an ordinary commit:")
dev.write("settings.py", "KEY = 'FAKE-KEY-1234'\n")
dev.git("add", "settings.py")
dev.show("commit", "-m", "Add settings", check=False)

print("\n2. anyone can skip client hooks:")
dev.show("commit", "--no-verify", "-q", "-m", "Add settings anyway")

print("\n3. the server hook still refuses the push:")
dev.show("push", "origin", "main", check=False)
print("\nserver main is unchanged:", server.git("log", "--format=%s", "main").splitlines())
box.remove()
```

**[run here]** `git_steps.py --demo hooks` printed:

```text
1. the client hook stops an ordinary commit:
$ git commit -m 'Add settings'
pre-commit: refusing a staged secret: KEY = 'FAKE-KEY-1234'
(exit status 1)

2. anyone can skip client hooks:
$ git commit --no-verify -q -m 'Add settings anyway'

3. the server hook still refuses the push:
$ git push origin main
remote: pre-receive: commit 86b0bdc on refs/heads/main contains a secret; push refused
To $SANDBOX/server.git
 ! [remote rejected] main -> main (pre-receive hook declined)
error: failed to push some refs to '$SANDBOX/server.git'
(exit status 1)

server main is unchanged: ['Start']
```

Lines printed by a server hook reach the client prefixed with `remote:`. The hook file must be executable (`chmod 755`), which is what `os.chmod(hook, 0o755)` does; a non-executable hook is skipped, and the commit goes through. Git 2.47.3 does print a hint when that happens: `hint: The '.git/hooks/pre-commit' hook was ignored because it's not set as executable.` It is only a hint; the exit status is still 0, so a script that checks the status will not notice.

**Common mistake.** Committing hook scripts into the repository and assuming they run. Cloning does not install them. Teams that want shared client hooks commit them to a folder and ask each developer to set `core.hooksPath`, or use a hook manager; either way they remain optional for the developer, so the server must enforce the rule again.

**Check yourself.** In the transcript, the bypassed commit exists in the developer's repository but not on the server. Which line of the `pre-receive` script decided that, and what does "none of the refs will be updated" mean if the push had included two branches?

<details><summary>Worked solution</summary>

`sys.exit(1)` after finding `FAKE-KEY-` in a pushed commit's diff. A non-zero exit from `pre-receive` rejects the push as a whole: if two branches were pushed together and the hook detected the marker in only one, neither branch would be updated on the server.

</details>

<a id="b9"></a>
## B.9 Monorepo vs polyrepo; sparse checkout and partial clone

**In plain words.** A **monorepo** keeps many projects (services, libraries, infrastructure) in one repository. A **polyrepo** setup gives each project its own repository.

| | Monorepo | Polyrepo |
|---|---|---|
| A change across projects | one commit, one PR, one review | several PRs that must land in order |
| Ownership and access | CODEOWNERS per folder; repository-wide read access by default | per-repository permissions |
| Tooling | needs build tools that test only what changed; clones grow large | each repository is small; versions between them must be managed |
| Consistency of rules | one set of branch rules | rules copied or applied by organisation rulesets |

(my estimate) Neither is right in general. Small organisations often do well with a few repositories grouped by deployment; a monorepo pays off when many changes span projects and the team invests in build tooling.

Two Git features make a large monorepo workable on one laptop. **Sparse checkout** puts only chosen folders in your working tree. **[from docs]** "The subset of files is chosen by providing a list of directories in cone mode (the default), or by providing a list of patterns in non-cone mode" ([git-sparse-checkout](https://git-scm.com/docs/git-sparse-checkout#_description), accessed 2026-12-08). **Partial clone** downloads commits and trees but delays file contents until needed. **[from docs]** "`--filter=blob:none` will filter out all blobs (file contents) until needed by Git" ([git-clone, --filter](https://git-scm.com/docs/git-clone#Documentation/git-clone.txt---filterfilter-spec), accessed 2026-12-08); the server must allow filtering (`uploadpack.allowFilter`, from the installed Git 2.47.3 manual, `man git-config`).

**Say it aloud.** `git clone --filter=blob:none --sparse <url>` reads "clone the history, but no file contents yet, and check out only the top-level files". `git sparse-checkout set services/api` reads "now give me the api service folder too".

**How to think.** What do I need: the whole history of every file (full clone), the history of commits but only some contents (partial clone), and which folders on disk (sparse checkout)? Partial clone needs a server that supports it and a network connection when Git later needs a missing blob.

**Worked example.** A monorepo has 60 files in three service folders plus a README. A full clone holds 61 blobs. A partial, sparse clone starts with 1 blob (the README) and an index with 61 entries, 60 marked skip-worktree (`S`). After `sparse-checkout set services/api`, Git fetches the 20 api blobs on demand: 21 blobs present, one folder on disk.

**Python** ([b07_partial_sparse.py](../code/day0/git_teams/examples/b07_partial_sparse.py), demo `partial-sparse`):

```python
import random
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
mono = box.init("monorepo")
rng = random.Random(0)
for team in ("api", "web", "ml"):
    for n in range(20):
        mono.write(f"services/{team}/file{n:02d}.txt", rng.randbytes(2000).hex())
mono.write("README.md", "one repository, many teams\n")
mono.git("add", ".")
mono.git("commit", "-q", "-m", "Three services")
mono.git("config", "uploadpack.allowFilter", "true")   # let clients ask for a filter
url = "file://" + str(mono.path)                       # file:// uses the real transfer protocol

def blobs_present(repo):
    lines = repo.git("cat-file", "--batch-all-objects", "--batch-check=%(objecttype)").split()
    return lines.count("blob")

box.run(["git", "clone", "-q", url, "full"])
full = type(mono)(box, box.root / "full")
box.run(["git", "clone", "-q", "--filter=blob:none", "--sparse", url, "slim"])
slim = type(mono)(box, box.root / "slim")
print("full clone : blobs present =", blobs_present(full))
tags = [line[0] for line in slim.git("ls-files", "-t").splitlines()]
print("slim clone : blobs present =", blobs_present(slim),
      f"| index entries {len(tags)}, marked skip-worktree (S): {tags.count('S')}")
print("slim files :", sorted(p.name for p in slim.path.iterdir() if p.name != ".git"))

slim.show("sparse-checkout", "set", "services/api")
print("after set  : blobs present =", blobs_present(slim))
print("slim files :", sorted(str(p.relative_to(slim.path)) for p in slim.path.glob("services/*")))
print("sparse cone:", slim.git("sparse-checkout", "list"))
box.remove()
```

**[run here]** `git_steps.py --demo partial-sparse` printed:

```text
full clone : blobs present = 61
slim clone : blobs present = 1 | index entries 61, marked skip-worktree (S): 60
slim files : ['README.md']
$ git sparse-checkout set services/api
after set  : blobs present = 21
slim files : ['services/api']
sparse cone: services/api
```

`file://` makes Git use its network transfer protocol even for a local folder; a plain path would copy the object files directly and ignore the filter. `git cat-file --batch-all-objects --batch-check` lists every object present locally.

**Common mistake.** Expecting a sparse checkout to restrict *access*. Every file is still in the repository and fetchable by anyone who can clone it. Sparse checkout saves disk and attention, not secrets.

**Check yourself.** In the slim clone, you run `git log -p services/web/file00.txt`. What does Git need to do that the earlier commands did not?

<details><summary>Worked solution</summary>

`-p` shows file contents, so Git must fetch the missing `web` blobs from the remote (the "promisor") on demand. Without network access to the remote, the command fails for the missing blobs.

</details>

<a id="b10"></a>
## B.10 Submodules vs subtrees, in brief

**In plain words.** Both bring another repository's code into yours. A **submodule** records *one commit ID* of the other repository at a path; the other repository's files are fetched separately. A **subtree** copies the other repository's files into ordinary folders of yours, so they are part of your history.

**[from docs]** Pro Git: Git sees a submodule directory "as a particular commit from that repository", recorded in "a special mode in Git that basically means you're recording a commit as a directory entry", and `.gitmodules` "stores the mapping between the project's URL and the local subdirectory you've pulled it into" ([Pro Git, Submodules](https://git-scm.com/book/en/v2/Git-Tools-Submodules#_starting_submodules), accessed 2026-12-08). `git subtree` ships in Git's `contrib/` folder ([git-subtree documentation](https://github.com/git/git/blob/master/contrib/subtree/git-subtree.adoc), accessed 2026-12-08), so some installations lack it.

**Say it aloud.** "vendor/tok is a submodule pinned at 8555255" means "our commit says: use the tokenizer repository exactly at commit 8555255".

**How to think.** Do consumers need to change the dependency often and push changes back? Subtree is simpler for them (files are just there). Do you need a precise, reviewable pin to another repository's exact commit, and can every consumer run `git submodule update --init`? Submodule. (my estimate) For Python dependencies, a package manager with a pinned version is usually better than either.

**Worked example.** The tree entry for `vendor/tok` has mode `160000` and type `commit`, and its ID equals the library's HEAD commit. The subtree version shows the library file as an ordinary path `third_party/tok/tok.py`.

**Python** ([b08_submodule.py](../code/day0/git_teams/examples/b08_submodule.py), demo `submodule`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
lib = box.init("tokenizer-lib")
lib.commit_file("tok.py", "def split(s): return s.split()\n", "Tokenizer v1")

app = box.init("app")
app.commit_file("main.py", "import tok\n", "Start app")
# Git refuses local-path submodules by default (protocol.file.allow); allow it for one command.
app.git("-c", "protocol.file.allow=always", "submodule", "add", "-q", "../tokenizer-lib", "vendor/tok")
app.git("commit", "-q", "-m", "Add tokenizer as a submodule")
print(".gitmodules:")
print(app.read(".gitmodules"))
print("the tree stores ONE commit ID for the whole submodule (mode 160000):")
app.show("ls-tree", "-r", "HEAD")
print("lib commit:", lib.git("rev-parse", "HEAD")[:12])

app.git("subtree", "add", "-q", "--prefix=third_party/tok", str(lib.path), "main", "--squash")
print("\nsubtree: the library's files are copied into ordinary trees:")
app.show("ls-tree", "-r", "--name-only", "HEAD", "third_party")
box.remove()
```

**[run here]** `git_steps.py --demo submodule` printed:

```text
.gitmodules:
[submodule "vendor/tok"]
	path = vendor/tok
	url = ../tokenizer-lib

the tree stores ONE commit ID for the whole submodule (mode 160000):
$ git ls-tree -r HEAD
100644 blob 61d158cd8bf93804791c50bbbe4b395d70e36cf2	.gitmodules
100644 blob ff418602c63c3150fe67688baba4e7d7f5936517	main.py
160000 commit 8555255a6e51f9d830af1b16ba13a41d3aae184c	vendor/tok
lib commit: 8555255a6e51

subtree: the library's files are copied into ordinary trees:
$ git ls-tree -r --name-only HEAD third_party
third_party/tok/tok.py
```

Git refuses submodules from local paths by default; **[from the installed Git 2.47.3 manual, `man git-config`]** the `file` protocol has the default policy `user`, unlike `http`, `https`, `git` and `ssh`, which default to `always`. The example allows it for one command with `-c protocol.file.allow=always`.

**Common mistake.** Cloning a repository with submodules and finding empty folders. Run `git submodule update --init --recursive` (or clone with `--recurse-submodules`).

**Check yourself.** The library gets a new commit. Does the app's `vendor/tok` change automatically?

<details><summary>Worked solution</summary>

No. The app's tree records commit `8555255`. Someone must update the submodule to the new commit and commit that change in the app, which then shows in review as a one-line change of the recorded ID.

</details>

<a id="b11"></a>
## B.11 Large files, Git LFS, and why model weights do not belong in plain Git

**In plain words.** Every committed version of a file stays in every clone (A.22). For a 1 MiB source file that changes rarely, that is fine. For model weights, which change completely at every checkpoint and compress poorly, the repository grows by roughly the full size of each version. **Git LFS** (Large File Storage) replaces each large file in Git with a small *pointer file* and stores the real bytes on a separate server.

**[from docs]** GitHub warns above 50 MiB and "blocks files larger than 100 MiB" ([About large files on GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github#file-size-limits), accessed 2026-12-08). "Git LFS handles large files by storing references to the file in the repository, but not the actual file itself" ([About Git LFS](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage#about-git-large-file-storage), accessed 2026-12-08). The pointer format is three lines, `version https://git-lfs.github.com/spec/v1`, `oid sha256:<hash>` and `size <bytes>` ([Git LFS specification, the pointer](https://github.com/git-lfs/git-lfs/blob/main/docs/spec.md), accessed 2026-12-08). The research course's [§1.4](00_git_and_github_for_research.md#14-large-files-choose-where-the-bytes-belong) covers LFS billing and when an object store or the Hugging Face Hub fits better.

**Say it aloud.** "The pointer says: the real file has SHA-256 d019... and is 1,048,576 bytes; fetch it from LFS."

**How to think.** (1) How big is the file, and how often does it change? (2) Who needs it: everyone who clones, or only the training job? (3) Can it be regenerated or downloaded from a pinned, checksummed source instead? For weights, (my estimate) the usual answer is: not in Git at all; store them in an object store or model registry, and commit a manifest (name, revision, SHA-256, size) so the code and the weights stay linked.

**Worked example.** Three checkpoints of a 1 MiB random "weights" file are committed. The object store grows by about 1 MiB each time (random bytes do not compress), and `git gc` cannot shrink it, because every version is reachable: `size-pack` is 3074 KiB. The LFS pointer for the same file is 132 bytes. Git LFS is not installed on this laptop, so the pointer is computed by Python from the specification; no LFS server was used.

**Python** ([b09_weights_growth.py](../code/day0/git_teams/examples/b09_weights_growth.py), demo `weights-growth`):

```python
import hashlib, random
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

def object_bytes(repo):
    return sum(p.stat().st_size for p in (repo.git_dir / "objects").rglob("*") if p.is_file())

box = Sandbox.create()
repo = box.init("weights")
rng = random.Random(0)
pointers = []
print("commit  object store after commit")
for step in range(1, 4):
    weights = rng.randbytes(1_048_576)                 # 1 MiB of "trained" numbers
    (repo.path / "model.bin").write_bytes(weights)
    repo.git("add", "model.bin")
    repo.git("commit", "-q", "-m", f"Checkpoint {step}")
    print(f"  {step}     {object_bytes(repo):>9,} bytes")
    oid = hashlib.sha256(weights).hexdigest()
    pointers.append(f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(weights)}\n")

repo.git("gc", "-q")
pack = dict(l.split(": ") for l in repo.git("count-objects", "-v").splitlines())
print("after git gc, size-pack:", pack["size-pack"], "KiB")
print("\nwhat an LFS pointer file for checkpoint 3 would contain instead:")
print(pointers[-1], end="")
print("pointer size:", len(pointers[-1].encode()), "bytes")
box.remove()
```

**[run here]** `git_steps.py --demo weights-growth` printed:

```text
commit  object store after commit
  1     1,049,099 bytes
  2     2,098,227 bytes
  3     3,147,356 bytes
after git gc, size-pack: 3074 KiB

what an LFS pointer file for checkpoint 3 would contain instead:
version https://git-lfs.github.com/spec/v1
oid sha256:d019a4aa06313f7aa7f95b5d6efe8381d09368a511d4d2ca8d9688b51281ff0d
size 1048576
pointer size: 132 bytes
```

**Common mistake.** Starting to track `*.bin` with LFS after the weights are already committed. Old commits still contain the full files; converting them is a history rewrite with the costs of A.22.

**Check yourself.** A repository has ten 200 MiB checkpoints committed over a month and then deleted from the working tree. Roughly how much does a new full clone download, and why does GitHub's 100 MiB limit already prevent this?

<details><summary>Worked solution</summary>

About 2,000 MiB of mostly incompressible blobs, because every version is reachable from history. GitHub blocks any single file over 100 MiB, so the first push containing a 200 MiB checkpoint would have been refused.

</details>

<a id="b12"></a>
## B.12 Tags, semantic versioning and releases

**In plain words.** A **version number** tells users what kind of change to expect. **Semantic Versioning** (SemVer) writes it `MAJOR.MINOR.PATCH`. **[from docs]** Increment "MAJOR version when you make incompatible API changes", MINOR for backward-compatible features, PATCH for backward-compatible fixes; "Major version zero (0.y.z) is for initial development. Anything MAY change at any time"; "A pre-release version MAY be denoted by appending a hyphen and a series of dot separated identifiers" ([Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html#summary), accessed 2026-12-08). A **release** on GitHub packages a tag with notes and files: "Releases are based on Git tags, which mark a specific point in your repository's history" ([About releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#about-releases), accessed 2026-12-08).

**Say it aloud.** `v1.0.0-rc.1` reads "version one-point-oh-point-oh, release candidate one", a pre-release that comes *before* 1.0.0.

**How to think.** (1) Did the public interface break? MAJOR. Add a feature? MINOR. Only fix? PATCH (B.2 automates this from commit messages). (2) Tag the exact commit you built and tested, with an annotated or signed tag (A.7, B.7). (3) Never move a published tag.

**Worked example.** Five tags are sorted four ways. Plain `git tag` sorts as text, so `v1.10.0` comes before `v1.2.0`. `--sort=v:refname` sorts numbers properly but puts `v1.0.0-rc.1` after `v1.0.0`. **[from the installed Git 2.47.3 manual, `man git-config`]** `versionsort.suffix` exists because otherwise "prerelease tags appearing after the main release (e.g. '1.0-rc1' after '1.0')"; with `versionsort.suffix=-` Git's order matches SemVer precedence, which `version_key` in team_rules.py implements. `git describe --tags` names a later commit as `v1.10.0-1-gb261050`: one commit after `v1.10.0`, at commit `b261050` (`g` stands for git).

**Python** ([b10_semver_tags.py](../code/day0/git_teams/examples/b10_semver_tags.py), demo `semver-tags`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox
from team_rules import version_key

box = Sandbox.create()
repo = box.init("versions")
for n, tag in enumerate(["v0.9.0", "v1.0.0-rc.1", "v1.0.0", "v1.2.0", "v1.10.0"]):
    repo.commit_file("VERSION", tag + "\n", f"Release {tag}")
    repo.git("tag", "-a", tag, "-m", f"Release {tag}")
print("git tag (plain text order)     :", repo.git("tag").split())
print("git tag --sort=v:refname       :", repo.git("tag", "--sort=v:refname").split())
print("with versionsort.suffix=-      :",
      repo.git("-c", "versionsort.suffix=-", "tag", "--sort=v:refname").split())
print("SemVer 2.0.0 precedence (ours) :", sorted(repo.git("tag").split(), key=version_key))
print("\ngit describe on a later commit:")
repo.commit_file("x.py", "1\n", "Work after 1.10.0")
print(repo.git("describe", "--tags"))
box.remove()
```

**[run here]** `git_steps.py --demo semver-tags` printed:

```text
git tag (plain text order)     : ['v0.9.0', 'v1.0.0', 'v1.0.0-rc.1', 'v1.10.0', 'v1.2.0']
git tag --sort=v:refname       : ['v0.9.0', 'v1.0.0', 'v1.0.0-rc.1', 'v1.2.0', 'v1.10.0']
with versionsort.suffix=-      : ['v0.9.0', 'v1.0.0-rc.1', 'v1.0.0', 'v1.2.0', 'v1.10.0']
SemVer 2.0.0 precedence (ours) : ['v0.9.0', 'v1.0.0-rc.1', 'v1.0.0', 'v1.2.0', 'v1.10.0']

git describe on a later commit:
v1.10.0-1-gb261050
```

**Common mistake.** Comparing version strings as text in a script (`"1.10.0" < "1.2.0"` is `True` in Python). Parse them into numbers first.

**Check yourself.** Order these by SemVer precedence: `2.0.0`, `2.0.0-beta.2`, `2.0.0-beta.10`, `2.0.0-alpha`.

<details><summary>Worked solution</summary>

`2.0.0-alpha` < `2.0.0-beta.2` < `2.0.0-beta.10` < `2.0.0`. Pre-releases come before the release; identifiers compare left to right; `alpha` < `beta` as text; numeric identifiers compare as numbers, so 2 < 10. `sorted(..., key=version_key)` gives the same order.

</details>

<a id="b13"></a>
## B.13 `git bisect`: binary search through history with a Python test

**In plain words.** You know a good commit (the bug is absent) and a bad commit (the bug is present). `git bisect` checks out the commit halfway between, you (or a script) say good or bad, and it halves the range again, until one commit remains. To call it the first bad commit in a straight history, assume one transition: all earlier commits are good and all later commits stay bad. A bug that appears, is fixed and returns can make bisect miss the earlier bad region. With a script, `git bisect run` does the whole search unattended.

**[from docs]** The script must "exit with code 0 if the current source code is good/old, and exit with a code between 1 and 127 (inclusive), except 125, if the current source code is bad/new"; "The special exit code 125 should be used when the current source code cannot be tested"; "Any other exit code will abort the bisect process" ([git-bisect, bisect run](https://git-scm.com/docs/git-bisect#_bisect_run), accessed 2026-12-08). `git bisect reset` returns to "the commit that was checked out before `git bisect start`" (same page).

**Say it aloud.** `git bisect start HEAD 5163322` reads "start bisecting: HEAD is bad, 5163322 is good". `git bisect run python check_mean.py` reads "let the script decide at each step".

**How to think.** (1) Does the interval have one good-to-bad transition, with no intervening fix? Is the test deterministic? A flaky test gives a wrong answer with full confidence. (2) Does the test exist at every commit? Keep it *outside* the repository (as here) so old commits can run it. (3) Can some commits not be tested at all (do not build)? Exit 125 for those. The research course runs a shell-based bisect in [§1.9](00_git_and_github_for_research.md#19-worktrees-and-bisect-run-experiments-without-moving-the-floor); this one uses a Python test.

**Worked example.** Sixteen commits; revision 11 changes `mean` to divide by `len(xs) + 1`. The test asserts `mean([2, 4]) == 3`. Bisect marks revision 8 good, 12 bad, 10 good and 11 bad, and reports `3198d93` (revision 11), which is the planted culprit.

**Python** ([b11_bisect.py](../code/day0/git_teams/examples/b11_bisect.py), demo `bisect`):

```python
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root
from git_sandbox import Sandbox

box = Sandbox.create()
repo = box.init("bisect")
for n in range(1, 17):                       # 16 commits; commit 11 plants the bug
    body = "def mean(xs):\n    return sum(xs) / len(xs)\n"
    if n >= 11:
        body = "def mean(xs):\n    return sum(xs) / (len(xs) + 1)\n"
    repo.write("stats.py", body + f"# revision {n}\n")
    repo.git("add", "stats.py")
    repo.git("commit", "-q", "-m", f"Revision {n}")
culprit = repo.git("rev-parse", "--short", "HEAD~5")

test = box.root / "check_mean.py"            # the test lives OUTSIDE the repository
test.write_text("import os, sys\nsys.path.insert(0, os.getcwd())   # bisect runs us inside the repository\n"
                "from stats import mean\nsys.exit(0 if mean([2, 4]) == 3 else 1)\n")

first = repo.git("rev-list", "--max-parents=0", "HEAD")
repo.git("bisect", "start", "HEAD", first)   # bad = HEAD, good = the first commit
out = repo.git("bisect", "run", sys.executable, "-B", str(test))   # -B: no stale .pyc files
print("\n".join(l for l in out.splitlines() if "first bad commit" in l or l.startswith("[")))
found = repo.git("rev-parse", "--short", "refs/bisect/bad")
print(f"found {found}; planted culprit {culprit}; same: {found == culprit}")
print("\nthe decisions bisect recorded:")
print("\n".join(l for l in repo.git("bisect", "log").splitlines() if not l.startswith("#")))
repo.git("bisect", "reset")
box.remove()
```

**[run here]** `git_steps.py --demo bisect` printed:

```text
[755d85a74cf8c0c3eb060335cef1113bb19828a0] Revision 12
[db81df0495dfb087b17ff603400cba0ee087fe4e] Revision 10
[3198d93d59f65ec6f8e844fe17de41e9207b3f78] Revision 11
3198d93d59f65ec6f8e844fe17de41e9207b3f78 is the first bad commit
bisect found first bad commit
found 3198d93; planted culprit 3198d93; same: True

the decisions bisect recorded:
git bisect start 'HEAD' '51633228afc54ea8e02103a1569434ef46d1bc5a'
git bisect good d804c83de4306e16502e67d5331681f3b56f71eb
git bisect bad 755d85a74cf8c0c3eb060335cef1113bb19828a0
git bisect good db81df0495dfb087b17ff603400cba0ee087fe4e
git bisect bad 3198d93d59f65ec6f8e844fe17de41e9207b3f78
```

In the shell:

```bash
git bisect start HEAD "$(git rev-list --max-parents=0 HEAD)"
git bisect run python3 -B /path/outside/repo/check_mean.py
git bisect log
git bisect reset
```

`-B` stops Python writing `.pyc` cache files; without it, a cached copy of `stats.py` from one revision could be reused at another revision with the same file size and timestamp, which would corrupt the search.

**Common mistake.** Writing a test that fails for an unrelated reason at old commits (a missing file, an import that did not exist yet). Bisect then reports the first commit where the *test* starts working, not where the bug starts. Exit 125 for "cannot test here".

**Check yourself.** The search above used four tests for sixteen commits. How many would 1,024 commits need, at most? Explain without running anything.

<details><summary>Worked solution</summary>

Each test halves the candidates. Starting with commit 1 good and commit 1,024 bad leaves 1,023 candidates; halving reaches one candidate after ⌈log₂ 1,023⌉ = 10 tests. The 🔬 Do block below measures this relationship for smaller histories.

</details>

<a id="b14"></a>
## B.14 CI triggered by Git events: a workflow file read line by line

**In plain words.** **Continuous integration** (CI) runs automated checks whenever the repository changes. On GitHub, a workflow is a YAML file in `.github/workflows/`; Git events such as a push or a pull request start it; its result is reported as a status check, which a branch rule can require (B.4). The research course discusses CI as a reproducibility test and keeps an inactive example in [§3.4–3.5](00_git_and_github_for_research.md#34-cpu-continuous-integration-as-a-reproducibility-test).

**The file, line by line [from docs].** Every key below is from [Workflow syntax for GitHub Actions](https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax) (accessed 2026-12-08). The workflow itself was parsed locally and never run on GitHub (unverified as a hosted run).

| Line | Say it aloud | Meaning |
|---|---|---|
| `name: tests` | "the workflow is called tests" | "The name of the workflow." |
| `on:` with `pull_request` and `push`, `branches: [main]` | "run on pull requests to main and pushes to main" | "use `on` to define which events can cause the workflow to run" |
| `permissions: contents: read` | "the job's token may only read the code" | "use `permissions` to modify the default permissions granted to the `GITHUB_TOKEN`" |
| `jobs: test:` | "one job, named test" | jobs run in parallel unless they declare dependencies |
| `runs-on: ubuntu-latest` | "on a GitHub-hosted Ubuntu machine" | "define the type of machine to run the job on" |
| `timeout-minutes: 15` | "kill it after 15 minutes" | a cap on wasted runner time |
| `steps:` | "do these in order" | "A job contains a sequence of tasks called `steps`." |
| `- uses: actions/checkout@v4` | "use the checkout action, version 4" | `uses` "Selects an action to run as part of a step" |
| `with: python-version: "3.13"` | "give the action this input" | inputs for the action |
| `- run: python -m pytest -q` | "run this shell command" | `run` runs command-line programs |

**[from docs]** "At the start of each workflow job, GitHub automatically creates a unique `GITHUB_TOKEN`", which "expires when the job finishes or after its effective maximum lifetime" ([About the GITHUB_TOKEN](https://docs.github.com/en/actions/concepts/security/github_token#about-the-github_token), accessed 2026-12-08). For deploying to a cloud, a job can instead request a short-lived OpenID Connect token: "Without `id-token: write`, the OIDC JWT ID token cannot be requested" ([OIDC reference, required permission](https://docs.github.com/en/actions/reference/security/oidc#required-permission), accessed 2026-12-08). The [AWS lesson](00_aws_from_zero.md) and the [enterprise lesson](00_aws_terraform_git_enterprise.md) use that token to reach AWS without storing any access key in GitHub.

**How to think.** (1) Which events start it, and could an untrusted pull request trigger a job that holds secrets? (2) What can its token do? Start from `contents: read` and add only what a job needs. (3) Are third-party actions pinned (a version tag, or for stricter control a full commit ID)? (4) Is the check's name exactly what the branch rule requires?

**Worked example.** The example parses the workflow with PyYAML and prints its structure. It also shows a real trap: YAML 1.1 parsers such as PyYAML read the bare key `on` as the boolean `True`. GitHub reads it as the trigger key; your own scripts that inspect workflows must handle both.

**Python** ([b12_workflow_anatomy.py](../code/day0/git_teams/examples/b12_workflow_anatomy.py), demo `workflow-anatomy`):

```python
import yaml
import sys; sys.path.insert(0, "code/day0/git_teams")  # run from the repository root

WORKFLOW = """\
name: tests
on:
  pull_request:
    branches: [main]
  push:
    branches: [main]
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.13"
      - run: python -m pip install -r requirements.txt
      - run: python -m pytest -q
"""
doc = yaml.safe_load(WORKFLOW)
print("top-level keys as PyYAML sees them:", list(doc))
print("note: YAML 1.1 reads the bare key `on` as the boolean", repr(list(doc)[1]))
triggers = doc[True]
print("events that start the workflow     :", list(triggers))
job = doc["jobs"]["test"]
print("job 'test' runs on                 :", job["runs-on"])
print("token permissions                  :", doc["permissions"])
for n, step in enumerate(job["steps"], 1):
    print(f"step {n}: {'uses ' + step['uses'] if 'uses' in step else 'run  ' + step['run']}")
```

**[run here]** `git_steps.py --demo workflow-anatomy` printed:

```text
top-level keys as PyYAML sees them: ['name', True, 'permissions', 'jobs']
note: YAML 1.1 reads the bare key `on` as the boolean True
events that start the workflow     : ['pull_request', 'push']
job 'test' runs on                 : ubuntu-latest
token permissions                  : {'contents': 'read'}
step 1: uses actions/checkout@v4
step 2: uses actions/setup-python@v5
step 3: run  python -m pip install -r requirements.txt
step 4: run  python -m pytest -q
```

**Common mistake.** Giving every workflow write permissions "to be safe". A compromised or malicious step can then push code or change releases. Least privilege applies to CI tokens exactly as to people (B.16).

**Check yourself.** A job needs to comment on pull requests and deploy to AWS through OIDC. Which `permissions` keys does it need beyond `contents: read`?

<details><summary>Worked solution</summary>

`pull-requests: write` to comment, and `id-token: write` to request the OIDC token. Nothing else. The exact permission names are listed on the workflow syntax page.

</details>

<a id="b15"></a>
## B.15 GitOps: the repository as the source of truth

**In plain words.** **GitOps** applies Part B's rules to running systems. The desired state of infrastructure and deployments is written as files in a repository; changes happen only by PR (review, checks, CODEOWNERS, signed commits); and automated agents attempt to make the real system match the repository. A failed deployment can leave actual state different from the merged files. A revert does not restore data destroyed by an earlier deployment.

**[from docs]** The OpenGitOps principles: "A system managed by GitOps must have its desired state expressed declaratively"; "Desired state is stored in a way that enforces immutability, versioning and retains a complete version history"; software agents automatically pull the desired state declarations from the source; and they continuously observe actual state and attempt to apply the desired state ([OpenGitOps principles](https://opengitops.dev/#principles), accessed 2026-12-08).

**Say it aloud.** "Merged to main requests a deployment. Reverting main requests the earlier desired state; check whether deployment succeeded and runtime changes are reversible."

**How to think.** For each part of a system, ask: where is its desired state written? If the answer is "in someone's console session", it is not reviewed, not versioned and not reproducible. GitOps answers "in this repository, at this commit". Then: what applies it (a CI job, or an agent inside the cluster), with which credentials, and what happens when someone changes the real system by hand (*drift*)?

**The bridge to the next lessons.** [Terraform from zero](00_terraform_from_zero.md) writes AWS resources as declarative files. Combined with this lesson: the Terraform code lives in a repository protected by B.4 rules; CODEOWNERS sends IAM changes to the security team (B.5); a workflow runs `terraform plan` on every PR and posts it for review, and applies on merge, authenticating to AWS through OIDC (B.14); tags mark released module versions (B.12). [AWS + Terraform + Git for enterprises](00_aws_terraform_git_enterprise.md) builds that pipeline for an organisation.

**Worked example.** The CODEOWNERS example (B.5) already models a GitOps repository: `/infra/` belongs to SRE and `/infra/modules/iam/` to security plus SRE. When "Require review from Code Owners" is on, a PR that touches the IAM module cannot merge without an approval from one of those two teams. It does not need both: GitHub's rule is that an approval from any listed owner is sufficient (B.5). A team that wants security to approve every IAM change must list security alone on that line.

**Common mistake.** "Emergency" changes made by hand in the cloud console and never written back. The next automated apply silently reverts them, or the repository stops describing reality. Write the fix as a PR, even in an emergency, or record it as an exception and reconcile it immediately afterwards.

**Check yourself.** Which two Part A facts make a Git repository a good audit record for infrastructure?

<details><summary>Worked solution</summary>

Content addressing (A.4–A.5): a commit ID identifies its stored snapshot; committing a change adds objects instead of editing existing ones, so "the infrastructure at commit X" is unambiguous. And history only grows on protected branches (A.16, B.4): changes are added as new commits, with authors, messages, reviews and optionally signatures, rather than edited in place.

</details>

<a id="b16"></a>
## B.16 Access control and audit in an organisation

**In plain words.** An **organisation** on GitHub owns repositories and has members. **Teams** group members; you grant a team a **role** on a repository. **Least privilege** means giving each person or program only the access its job needs. An **audit log** records who did what and when.

**[from docs]** Repository roles for organisations are Read ("Recommended for non-code contributors who want to view or discuss your project"), Triage (manage issues and pull requests "without write access"), Write ("Recommended for contributors who actively push to your project"), Maintain (manage the repository "without access to sensitive or destructive actions") and Admin ([Repository roles for an organization](https://docs.github.com/en/organizations/managing-user-access-to-your-organizations-repositories/managing-repository-roles/repository-roles-for-an-organization#repository-roles-for-organizations), accessed 2026-12-08). "Teams are groups of organization members that reflect your company or group's structure with cascading access permissions and mentions", and "Child teams inherit the parent's access permissions" ([About teams](https://docs.github.com/en/organizations/organizing-members-into-teams/about-teams#about-teams), accessed 2026-12-08). The organisation audit log includes "who performed the action, what the action was, and when it was performed", and "lists events triggered by activities that affect your organization within the last 180 days"; "By default, only events from the past three months are displayed" ([Reviewing the audit log for your organization](https://docs.github.com/en/organizations/keeping-your-organization-secure/managing-security-settings-for-your-organization/reviewing-the-audit-log-for-your-organization), accessed 2026-12-08). An organisation that must keep records longer than that has to export them elsewhere; how is plan-dependent and not covered here (unverified).

**Say it aloud.** "The ml-platform team has Write on the training repo; the security team has Maintain on the infra repo; nobody has Admin day to day."

**How to think.** (1) Grant access to teams, not individuals, so joining and leaving is one change. (2) Default to Read; give Write to people who push; keep Admin to a small group used only for administration. (3) Machines get their own narrow credentials (a deploy key, a GitHub App, the job's `GITHUB_TOKEN`), never a person's token. (4) Ask what the audit log would show if something went wrong: a bypassed branch rule, a role change, a deleted repository. If you would not notice, alert on it.

**Worked example (a written access design, not applied).**

| Who | Training repo | Infra repo | Why |
|---|---|---|---|
| `ml-researchers` team | Write | Read | they push experiments; they read infra |
| `sre` team | Read | Maintain | they own infra; Maintain manages settings without destructive actions |
| `security` team | Read | Write (code owner of IAM) | reviews IAM changes; its approval is mandatory only if it is the sole owner on the IAM line (B.5) |
| CI deploy job | (none) | `contents: read` token + OIDC to AWS | no stored keys; scoped per job |
| Org owners (2 people) | Admin via organisation | Admin via organisation | break-glass only, every use reviewed in the audit log |

**Common mistake.** Giving a whole company Admin "until we sort out permissions". Admin can change branch rules and delete repositories; the audit log will tell you afterwards, but nothing prevents it.

**Check yourself.** A contractor needs to label and close issues but must not push code. Which role?

<details><summary>Worked solution</summary>

Triage: it can manage issues and pull requests without write access to the code.

</details>

<a id="b17"></a>
## B.17 Recovery playbook

**How to use it.** Stop. Read the symptom column, confirm what happened with the read-only command first, then apply the safe command, then verify. Every safe command below was demonstrated in this lesson's sandbox or the research course's drills; the section says where. When history is shared, prefer commands that add (revert) over commands that rewrite (reset, rebase, force push).

| Symptom | What happened | Safe command | How to verify |
|---|---|---|---|
| "My commit vanished" after `reset --hard`, a rebase or `--amend` | the branch moved; the commit still exists (A.19) | `git reflog`, then `git branch rescued <id>` | `git log --oneline rescued` shows it; then move names deliberately |
| Deleted a branch by mistake | only the name file was removed (A.6) | `git reflog` → `git branch <name> <id>` | `git log <name>` matches what you expected |
| Committed in detached HEAD and switched away | commits are reachable from no branch (A.6) | find the ID in `git reflog`, `git branch rescue <id>` | `git branch --contains <id>` lists `rescue` |
| `CONFLICT` during a merge | both sides changed the same lines (A.12) | edit, remove markers, `git add`, `git commit`; or `git merge --abort` | before `git add`: `git diff --check` prints nothing; after staging, before committing: `git diff --cached --check` prints nothing (plain `git diff --check` checks edits made after staging); tests pass |
| A rebase went wrong halfway | replay stopped on a conflict (A.13) | `git rebase --abort` | `git rev-parse HEAD` equals the pre-rebase tip |
| A finished rebase gave a wrong result | branch now points at new copies (A.13) | `git reset --hard ORIG_HEAD` (or a reflog ID) on your unshared branch | `git log` shows the old IDs |
| A pushed commit broke main | bad change is shared (A.16) | `git revert <id>` and push via PR | the revert commit is on `main`; tests pass |
| Push rejected `(fetch first)` / non-fast-forward | someone pushed first (A.20) | `git fetch`, then `git pull --rebase` (or merge), test, push | `git status -sb` shows not behind; push succeeds |
| `Your local changes ... would be overwritten` | switch would destroy an edit (A.9) | commit, or `git stash push`, then switch | `git stash list` / `git status` |
| Staged the wrong file | index differs from intent (A.15) | `git restore --staged <file>` | `git diff --cached` no longer lists it |
| Ignored file still shows as modified | it was already tracked (A.21) | `git rm --cached <file>` and commit | `git ls-files <file>` prints nothing; file still on disk |
| A secret was committed | anyone with a clone can read it (A.22) | **rotate the secret first**; then follow the provider's and GitHub's removal guidance | old secret rejected by the provider; scanning alert closed |
| Repository is huge after committing weights | every version is reachable (B.11) | stop committing them; move to object storage or LFS; a rewrite only with a tested backup ([research §1.5–1.7](00_git_and_github_for_research.md#15-backups-you-have-actually-restored)) | `git count-objects -vH`; largest-blob audit |
| `git branch -d` says not fully merged after a squash merge | change arrived as a different commit (B.6) | confirm the PR merged, then `git branch -D <name>` | PR shows merged; `git log main` has the squash commit |
| A regression, cause unknown | some commit between good and bad (B.13) | `git bisect start BAD GOOD`; `git bisect run <test>`; `git bisect reset` | the reported commit's diff explains the failure |

**Check yourself.** Which rows of the table rewrite history, and what single question decides whether you may run them?

<details><summary>Worked solution</summary>

`reset --hard ORIG_HEAD` after a rebase, and any history rewrite for large files or secrets (the rebase itself and `--amend` too). The question is: has anyone else got these commits (were they pushed or shared)? If yes, prefer an adding command (revert) or coordinate a rewrite with everyone who has a copy.

</details>

# Practise the research loop

### 🔬 Do: how many tests does `git bisect` need?

**Question.** Section B.13 found a planted bug in sixteen commits with four tests. Does the number of tests grow with the logarithm of the history length, and is it the same wherever the bad commit sits?

**Hypothesis and prediction.** Write both in your log before running. Hypothesis: for a straight history of N commits with commit 1 good, commit N bad and one good-to-bad transition, `git bisect run` never needs more than ⌈log₂(N − 1)⌉ tests, and the number varies by at most one with the culprit's position. Your prediction is the number you wrote in the 🧠 Think block for N = 64; add a prediction for N = 8.

**Design.** The variable is N (8, 16, 32, 64). For each N the script builds one history in a sandbox, then plants the culprit at every position from 2 to N in turn, by telling the test (through the environment variable `CULPRIT`) which revision is the first bad one. The control is the fixed good and bad endpoints and a deterministic test that stays bad from the culprit onwards. One *test* is one `good` or `bad` decision recorded in `git bisect log`; the start command is not counted. The script also checks that bisect named the planted commit every time.

**Metric.** Tests per search: minimum, mean and maximum over culprit positions, compared with ⌈log₂(N − 1)⌉.

**Variance source.** There is no randomness here: the same inputs give the same counts on every run. The spread comes from the culprit's position, so report the range across positions (minimum to maximum), not a standard deviation over repeated runs. A second, smaller source is Git's choice of midpoint when the candidate count is odd.

**Command [run here]** (about eight seconds on the laptop; it writes only into your `work/` folder and the system temporary directory):

```bash
mkdir -p work/day0/git_teams
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git_teams/git_steps.py --experiment \
  --sizes 8 16 32 64 --out work/day0/git_teams/bisect_steps.csv | tee work/day0/git_teams/bisect_steps.txt
```

Fill in this table from your output:

| commits N | positions tried | tests min | tests mean | tests max | ⌈log₂(N − 1)⌉ | all correct? |
|---|---|---|---|---|---|---|
| 8 | | | | | | |
| 16 | | | | | | |
| 32 | | | | | | |
| 64 | | | | | | |

<details><summary>Author's reference output (open only after your prediction is written and your own run is done)</summary>

**[run here]** 2026-12-08, Git 2.47.3; full per-position data in bisect_experiment.csv (local/historical artifact omitted):

```text
commits  positions  tests_min  tests_mean  tests_max  ceil_log2(commits-1)  all_correct
      8          7          2        2.86          3                     3  True
     16         15          3        3.93          4                     4  True
     32         31          4        4.97          5                     5  True
     64         63          5        5.98          6                     6  True
wrote runs/git_teams_20261208/bisect_experiment.csv
```

</details>

**Analysis questions.** Does the maximum equal ⌈log₂(N − 1)⌉ for every N? Why is the mean just below the maximum, rather than half of it? Which culprit positions needed one test fewer, and why would those be the positions the halving reaches early? What does doubling N cost, in tests?

**What would change your mind.** A maximum above ⌈log₂(N − 1)⌉ for any N would refute the hypothesis as stated; a spread of two or more tests between positions would refute the "at most one" part; any `False` in the last column would mean the search, not the counting, is wrong, and nothing else in the table could be trusted.

**What this does not show.** Real histories contain bugs that disappear and return, merges, flaky tests and untestable commits (exit 125); each can add tests or mislead the search. The experiment measures the number of tests, not their wall-clock time, which on a real project is dominated by building and running the test at each step.

### 🛠 Build: your team's Git policy, in two files

Create your own folder `work/day0/git_teams/team_policy/` with two files for a real or imagined project of yours (for example, your capstone code plus its training configs and an `infra/` folder):

1. `CODEOWNERS`: at least four rules, starting with a `*` fallback, using only syntax GitHub supports (no `!`, no `[ ]`). Owners can be invented team names. Order the rules so the most specific come last, then test three paths of your own with `owners_for` from [team_rules.py](../code/day0/git_teams/team_rules.py) and record the results as comments.
2. `playbook.md`: a Markdown table with the columns `Symptom | What happened | Safe command | How to verify` and at least six rows, written for your project in your own words. At least two rows must come from mistakes you actually made during this lesson.

Do not copy the lesson's CODEOWNERS example or playbook; the check refuses the example's rules.

**Done when** this prints `ok` (it fails on a fresh clone, because the folder does not exist yet):

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git_teams/git_steps.py --check-build work/day0/git_teams/team_policy
```

### 🗣 Speak: explain it out loud

**2-minute explanation.** Record yourself explaining "what a Git command does" to a colleague who has only memorised commands. Use the skeleton: **claim** (a command reads state and may change objects, refs, the index or working files; some commands only inspect); **why** (objects are named by a hash of their content, so they never change; names are small files); **evidence** (the blob ID you computed by hand equals `git hash-object`; a branch file contains a commit ID; rebase produced new IDs; your bisect table); **caveat** (packfiles and hosted features such as branch rules need more detail than this local state model). Save the recording or its transcript under `work/day0/git_teams/speak/`.

**Whiteboard task, from memory.** Draw a three-commit history with one branch and HEAD. Then draw, on the same board, what `git reset --soft HEAD~1`, `git revert HEAD` and `git rebase main` (with a diverged `main`) each do: which new objects appear and which names move. Check your drawing against Sections A.13, A.14 and A.16.

**Abstract (at most 150 words, paper voice, about your measured result).** Write one paragraph stating the question, the method (sandboxed histories, every culprit position, `git bisect run`), the result (your numbers: maximum and mean tests per N, and whether the search was always correct), and the limit (straight, deterministic histories with one good-to-bad transition only). Keep the precise claim and its hedge in the same sentence.

**Senior follow-up questions** (answer aloud first, then compare):

1. "Your count is logarithmic. Why would a real bisect still take hours?" *Each step builds and tests the project; the number of steps is small, but each step costs a full build and test run, and flaky tests force repeats.*
2. "Why not just require signed commits and skip review?" *A signature says which key signed the bytes; it says nothing about whether the change is correct or safe. Review and required checks test the change; signatures attribute it. They answer different questions.*
3. "If client-side hooks can be skipped, why have them at all?" *They give honest developers fast feedback before a push, which saves CI time and embarrassment. The organisation's guarantee must still come from server-side rules, which the transcript in B.8 shows refusing what the client let through.*

### 📓 Act: the researcher's log

Append this entry to `work/day0/git_teams/log.md` and fill every blank from your own run:

```text
### Day 0: Git from the inside, bisect cost
Date (with timezone):                    Git version (git --version):
Question: does git bisect need at most ceil(log2(N-1)) tests, for every culprit position?
Prediction (written before running): N=64 max tests ____ ; N=8 max tests ____ ; reason:
Result: N=8 ____ / N=16 ____ / N=32 ____ / N=64 ____ (min-mean-max); all correct: ____
Raw: work/day0/git_teams/bisect_steps.csv
Surprise:
Prediction score (hit = both numbers right; near = one right; miss = neither): ____
Next (one question for the next session):
Critique and my response:
```

**Score the prediction** against what you wrote before running, not against what now seems obvious.

**Open questions.**

1. How does bisect choose a midpoint when history contains merges? Read `git help bisect` on `--first-parent`, and connect it to the merge methods of B.6.
2. Which tests in this program are deterministic enough to bisect? [Chapter 60](60_testing_ml_code.md) on testing ML code discusses seeds and tolerances.
3. How would the GitOps pipeline of B.15 record who applied which commit to production? [AWS + Terraform + Git for enterprises](00_aws_terraform_git_enterprise.md) builds that record.

**Submit for critique.** Paste your log entry, your abstract and your results table into Claude or Codex using [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md): claim precision, design validity, evidence, communication and next step. Record the critique and a three-line response (agree / disagree with evidence / next step) in the same log entry. Do not submit the author's reference output as your own.

## ✅ Check yourself

These questions span the whole lesson; each section's own question tests that section.

1. **Why does rewriting an earlier commit with different file content require new IDs for recreated descendants?** *The replacement blob changes its containing trees and commit (A.4–A.5). Each replayed descendant names a new parent, so its bytes and ID change too. Editing the working tree and appending a commit leaves existing commits unchanged (A.8).*
2. **Classify commands by their effects on objects, refs, the index and working files.** *Commit, three-way merge, revert, cherry-pick, rebase and stash can create commits. Branch creation adds a ref; fast-forward merge, reset and switch can also update the index or working files. Fetch can receive objects and update remote-tracking refs. `git merge --squash` prepares the index and working tree; the later `git commit` creates the commit. Restore copies into the index or working files without moving branches. Log only reads state.*
3. **A teammate says "Git lost my work". List the three questions you ask, in order.** *Was the content committed, stashed or at least staged? What do the reflog and, for lost staged blobs, `git fsck --unreachable` show? Has pruning removed the objects? Git cannot recover bytes it never stored; staged blobs may survive without a commit (A.19).*
4. **Why must an enterprise enforce rules on the server, with examples from this lesson?** *Client-side controls can be skipped: `--no-verify` bypassed the pre-commit hook (B.8); anyone can set any author name (B.7). Server rules (pre-receive, branch protection, required checks, push protection) apply to every push regardless of the client.*
5. **Your organisation wants every production infrastructure change reviewed by security and recorded. Which features of Part B combine to do it?** *Infrastructure as code in a repository (B.15); CODEOWNERS for every production infrastructure path, with security as the sole owner: for this layout, `/infra/ @acme/security`, with no later rule replacing security (B.5). Protect `.github/CODEOWNERS` with security review too; protected branch or ruleset requiring code-owner review, status checks and no bypass (B.4); CI that plans on PRs and applies on merge with OIDC credentials (B.14); the audit log for settings changes and bypasses (B.16).*
6. **When is `git push --force` acceptable?** *On a branch only you use, after a rebase or amend, ideally as `--force-with-lease`. Never on a shared protected branch; such branches block force pushes by default (B.4).*

Next: [AWS from zero →](00_aws_from_zero.md) (section order: this lesson → AWS → [Terraform from zero](00_terraform_from_zero.md) → [AWS + Terraform + Git for enterprises](00_aws_terraform_git_enterprise.md)).

## Sources

All web pages below were opened on 2026-12-08; the sentence on each page that supports each claim is recorded in sources_checked.md (local/historical artifact omitted).

### Primary sources (official documentation, specifications)

1. Git project, *git* manual, environment variables. https://git-scm.com/docs/git#_environment_variables. A.2 (`GIT_CONFIG_GLOBAL`, `GIT_CONFIG_NOSYSTEM`, `GIT_AUTHOR_DATE`).
2. Git project, *git-config* manual (web page; plus the installed Git 2.47.3 manual page `man git-config` for `versionsort.suffix`, `protocol.allow` and `uploadpack.allowFilter`). https://git-scm.com/docs/git-config. A.2, B.7, B.9, B.10, B.12.
3. Chacon, S. and Straub, B., *Pro Git*, 2nd ed., Apress 2014, online edition at git-scm.com: "A Short History of Git", "Git Objects", "Git References", "Packfiles", "Rebasing", "Submodules", "Git Hooks". https://git-scm.com/book/en/v2. Think block, A.4–A.7, A.13, B.8, B.10.
4. Git project, *git-hash-object*. https://git-scm.com/docs/git-hash-object. A.4.
5. Git project, *git-init* and *hash-function-transition*. https://git-scm.com/docs/git-init ; https://git-scm.com/docs/hash-function-transition. A.4.
6. Git project, *git-status* (short format). https://git-scm.com/docs/git-status#_short_format. A.3.
7. Git project, *git-switch*, *git-restore*, *git-revert*, *git-cherry-pick*, *git-stash*, *git-rebase*. https://git-scm.com/docs. A.9, A.13, A.15–A.18, B.1.
8. Git project, *git-merge* (fast-forward; how conflicts are presented; `--abort`). https://git-scm.com/docs/git-merge. A.10–A.12.
9. Git project, *git-reset*. https://git-scm.com/docs/git-reset. A.14.
10. Git project, *git-reflog* and *git-gc*. https://git-scm.com/docs/git-reflog ; https://git-scm.com/docs/git-gc. A.19.
11. Git project, *git-pull* and *git-push* (note about fast-forwards). https://git-scm.com/docs/git-pull ; https://git-scm.com/docs/git-push#_note_about_fast_forwards. A.20.
12. Git project, *gitignore*. https://git-scm.com/docs/gitignore. A.21.
13. Git project, *git-filter-branch* (warning). https://git-scm.com/docs/git-filter-branch#_warning. A.22.
14. Git project, *git-tag*, *git-commit* (discussion), *git-bisect*, *githooks*, *git-sparse-checkout*, *git-clone* (`--filter`). https://git-scm.com/docs. A.7, B.2, B.7, B.8, B.9, B.12, B.13.
15. Git project, *git-subtree* documentation (contrib). https://github.com/git/git/blob/master/contrib/subtree/git-subtree.adoc. B.10.
16. GitHub Docs, "Removing sensitive data from a repository". https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository. A.22.
17. GitHub Docs, "Push protection". https://docs.github.com/en/code-security/concepts/secret-security/push-protection. A.22.
18. GitHub Docs, "GitHub flow". https://docs.github.com/en/get-started/using-github/github-flow. B.1.
19. GitHub Docs, "Approving a pull request with required reviews". https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/reviewing-changes-in-pull-requests/approving-a-pull-request-with-required-reviews. B.3.
20. GitHub Docs, "About protected branches" and "About rulesets". https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches ; https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets. B.4.
21. GitHub Docs, "About code owners". https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners. B.5.
22. GitHub Docs, "About pull request merges" and "About merge methods on GitHub". https://docs.github.com/en/pull-requests/reference/pull-request-merges ; https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/about-merge-methods-on-github. B.6.
23. GitHub Docs, "About commit signature verification". https://docs.github.com/en/authentication/managing-commit-signature-verification/about-commit-signature-verification. B.7.
24. GitHub Docs, "About large files on GitHub" and "About Git Large File Storage"; Git LFS specification. https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github ; https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage ; https://github.com/git-lfs/git-lfs/blob/main/docs/spec.md. B.11.
25. GitHub Docs, "About releases". https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases. B.12.
26. GitHub Docs, "Workflow syntax for GitHub Actions", "About the GITHUB_TOKEN", "OpenID Connect reference". https://docs.github.com/en/actions/reference/workflows-and-actions/workflow-syntax ; https://docs.github.com/en/actions/concepts/security/github_token ; https://docs.github.com/en/actions/reference/security/oidc. B.14.
27. GitHub Docs, "Repository roles for an organization", "About teams", "Reviewing the audit log for your organization". https://docs.github.com/en/organizations. B.16.
28. Preston-Werner, T., *Semantic Versioning 2.0.0*. https://semver.org/spec/v2.0.0.html. B.12.
29. *Conventional Commits 1.0.0* specification. https://www.conventionalcommits.org/en/v1.0.0/. B.2.
30. OpenGitOps (CNCF), *GitOps principles v1.0.0*. https://opengitops.dev/#principles. B.15.
31. Driessen, V., "A successful Git branching model" (2010, with the 2020 note of reflection), the original description of Gitflow. https://nvie.com/posts/a-successful-git-branching-model/. B.1.
32. GitHub Docs (Enterprise Server), "About pre-receive hooks". https://docs.github.com/en/enterprise-server@latest/admin/enforcing-policies/enforcing-policy-with-pre-receive-hooks/about-pre-receive-hooks. B.8.

### Secondary sources to expand with

- DORA (Google Cloud), "Capabilities: trunk-based development" (https://dora.dev/capabilities/trunk-based-development/): research-backed practices and pitfalls behind B.1's trunk-based row.
- Hammant, P., *trunkbaseddevelopment.com*: the most detailed practitioner guide to trunk-based development, release branches and feature flags.
- Chacon and Straub, *Pro Git*, chapters 5 ("Distributed Git") and 10 ("Git Internals"): the longer treatment of team workflows and of Part A's object model.
- Forsgren, N., Humble, J. and Kim, G., *Accelerate* (IT Revolution, 2018): the research programme that links trunk-based development and fast delivery to organisational performance.
- Humble, J. and Farley, D., *Continuous Delivery* (Addison-Wesley, 2010): deployment pipelines, the idea behind B.14 and B.15.
- GitHub Docs, "Security hardening for GitHub Actions": how untrusted pull-request code, secrets and tokens interact; read before adding deployment jobs.
- The research course in this program, [Git and GitHub for research](00_git_and_github_for_research.md): recovery drills, a real history rewrite and the `gh` client.

### Unverified claims

- That GitHub (or another host) accepts SHA-256 repositories (A.4).
- That GitHub marks a commit signed with the sandbox method "Verified" once the key is registered (B.7). (How GitHub's rebase merges interact with signatures, listed here before, was confirmed in GitHub's documentation on 2026-12-08; see B.7.)
- That github.com has no way to install your own pre-receive script (B.8). The other half, that GitHub Enterprise Server has them, was confirmed in its documentation on 2026-12-08.
- How an organisation exports audit-log data beyond the 180-day window (B.16).
- Every hosted GitHub feature in Part B was read in documentation; none was configured or exercised for this lesson. The CI workflow in B.14 was parsed, not run.
