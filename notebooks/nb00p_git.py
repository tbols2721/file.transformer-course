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
# # Notebook 0p-git: Git, one command at a time, from Python
#
# Companion to [Day 0 primer: Git](../tutorial/00_primer_git.md).
# Every `git` command here runs for real, through Python's `subprocess.run(["git", ...])`, inside a scratch
# repository made with `tempfile.mkdtemp()` and deleted at the end. The notebook never runs Git inside this tutorial
# repository, never contacts a remote, and switches off your personal Git settings for its commands, so nothing of
# yours can change. Next to several commands it prints what the lesson recorded for the same command (read from
# [`runs/day0/transcripts_p0b.json`](../runs/day0/transcripts_p0b.json)), so you can compare.
#
# Git's objects are also rebuilt **by hand** with `hashlib` and `zlib`: you compute a file's identifier, a folder's
# identifier and a commit's identifier yourself and check that Git prints the same string.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the text of every file written into the scratch repository, and every commit message
# - the scratch identity (`NAME`, `EMAIL`) and the clock (`START_HOUR`, `STEP_MINUTES`) that stamps each commit
# - the two competing edits that produce the merge conflict, and the text you resolve it to
# - any `git(...)` call: change the arguments, predict the output, rerun
#
# **Run time:** a few seconds. No network, no GPU.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line (the command in words you could speak) and a *Predict first* prompt. Write your prediction down, then run the
# cell. After it, *What to notice* points at the result.

# %% [markdown]
# ## 0. Setup: a scratch folder, a safe environment, and a helper that reads each command aloud
#
# Three things happen here.
#
# 1. `tempfile.mkdtemp()` makes a new empty folder under the system's temporary directory. That is `WORK`.
# 2. We build the **environment** (the named settings a child process inherits) for every Git command:
#    `GIT_CONFIG_GLOBAL=/dev/null` makes Git read an empty file instead of your `~/.gitconfig`;
#    `GIT_CONFIG_NOSYSTEM=1` makes it skip the machine-wide settings file; `GIT_CEILING_DIRECTORIES` forbids Git from
#    looking for a repository above the scratch folder; `GIT_TERMINAL_PROMPT=0` forbids password prompts. Any `GIT_*`
#    variable already set in your session is dropped first.
# 3. `git(*args, says=...)` prints `$ git ...` as you would type it, prints `# says` (how to read it aloud), runs
#    it with `WORK` as the current directory, and prints the output and the **exit code** (0 means success).
#
# Commits record the time they were made, and the time is part of a commit's identifier. So that this notebook
# prints the same identifiers on every run, the helper gives Git a pretend clock: it starts at `START_HOUR` on a
# fixed date and moves forward `STEP_MINUTES` each time a command creates a commit.
#
# **Say it aloud:** "`subprocess.run(['git', 'status'], cwd=WORK, env=ENV)` starts Git as a child process whose
# current directory is WORK and whose settings are exactly the ones in ENV."
#
# **Predict first:** with the global settings file replaced by `/dev/null`, how many settings will
# `git config --global --list` print?

# %%
import datetime
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from nbhelpers import CODE

# %matplotlib inline
ROOT = CODE.parent
LESSON = ROOT / "tutorial" / "00_primer_git.md"
RECORDED = json.loads((ROOT / "runs" / "day0" / "transcripts_p0b.json").read_text())

NAME, EMAIL = "Day 0 learner", "day0@example.invalid"          # <- edit me (the lesson's scratch identity)
START_HOUR = 9                                                 # <- edit me: the pretend clock starts at this hour (UTC)
STEP_MINUTES = 25                                              # <- edit me: the clock advances this much per commit

WORK = Path(tempfile.mkdtemp(prefix="nb00p_git_")).resolve()
ENV = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
ENV.update(GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1", GIT_CEILING_DIRECTORIES=str(WORK.parent),
           GIT_TERMINAL_PROMPT="0", GIT_PAGER="cat", GIT_EDITOR="true", LC_ALL="C", TZ="UTC")
CLOCK = [int(datetime.datetime(2026, 10, 6, START_HOUR, tzinfo=datetime.timezone.utc).timestamp())]
MAKES_A_COMMIT = {"commit", "merge", "revert"}


class Result(subprocess.CompletedProcess):
    """The finished command (.stdout, .stderr, .returncode). The empty method below only stops Jupyter from
    echoing the whole object under a cell whose last line is a git(...) call; the helper has printed it already."""

    def _ipython_display_(self):
        pass


def git(*args, says="", show=True, stdin=None):
    """Run `git <args>` in the scratch repository; print the command, how to say it, the output, the exit code."""
    if args[0] in MAKES_A_COMMIT:
        CLOCK[0] += STEP_MINUTES * 60
    stamp = f"{CLOCK[0]} +0000"                                # seconds since 1970-01-01 UTC, then the UTC offset
    env = dict(ENV, GIT_AUTHOR_DATE=stamp, GIT_COMMITTER_DATE=stamp)
    r = subprocess.run(["git", *args], cwd=WORK, env=env, capture_output=True, text=True, timeout=30, input=stdin)
    if show:
        print("$ git", shlex.join(args))
        if says:
            print("#", says)
        for line in r.stdout.rstrip("\n").splitlines():
            print("  " + line)
        for line in r.stderr.rstrip("\n").splitlines():
            print("  [stderr] " + line)
        print(f"  [exit code {r.returncode}]\n")
    return Result(r.args, r.returncode, r.stdout, r.stderr)


def out(*args):
    """Run a git command quietly and return its output as a stripped string."""
    return git(*args, show=False).stdout.strip()


def write(name, text, mode="w"):
    """Write (mode 'w') or append (mode 'a') text to a file in the scratch folder, and say so."""
    path = WORK / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode) as f:
        f.write(text)
    print(f"[python] {'wrote' if mode == 'w' else 'appended to'} {name}: {text!r}\n")


def recorded(key):
    """Print what the lesson's author recorded for the same command (from runs/day0/transcripts_p0b.json)."""
    entry = RECORDED[key]
    print(f"--- the lesson recorded (key {key!r}, exit {entry['exit']}):")
    for line in entry["output"].rstrip("\n").splitlines():
        print("  | " + line)
    print()


print("scratch folder :", WORK)
print("inside the tutorial repository?", ROOT in WORK.parents)
print("git version    :", out("--version"))
r = git("config", "--global", "--list", says="list my personal settings (we pointed Git at an empty file)")
print("number of global settings Git can see:", len(r.stdout.splitlines()))

# %% [markdown]
# **What to notice.** The scratch folder is outside the tutorial repository (`False`), and Git sees no personal
# settings at all. Whatever name, email, aliases or signing keys you have configured cannot leak into this exercise,
# and nothing here can change them.

# %% [markdown]
# ## 1. `git init`: a repository is a folder with a `.git` folder inside
#
# `git init -b main` turns the current folder into a **repository**: it creates a hidden folder `.git`, Git's own
# store, and names the first branch `main`. Then we give this one repository a name and an email, the lesson's
# entry 20. Without `--global`, `git config` writes into `.git/config`, a plain text file we can read.
#
# **Say it aloud:** "`git config user.name 'Day 0 learner'` writes the name into this repository's own settings
# file, and nowhere else."
#
# **Predict first:** before any commit, will `.git/objects` contain any saved files?

# %%
git("init", "-b", "main", says="make this folder a repository whose first branch is called main")
git("config", "user.name", NAME, says="set the author name, for this repository only")
git("config", "user.email", EMAIL, says="set the author email, for this repository only")
git("config", "core.hooksPath", "/dev/null", says="run no hook scripts here")
git("config", "commit.gpgsign", "false", says="do not sign commits here")
git("config", "user.name", says="read the name back")
recorded("git_config")

print("--- .git/config, read as a plain text file:")
print((WORK / ".git" / "config").read_text())
print("--- what is inside .git:", sorted(p.name for p in (WORK / ".git").iterdir()))
n_objects = sum(1 for p in (WORK / ".git" / "objects").rglob("*") if p.is_file())
print("files under .git/objects:", n_objects)
print(".git/HEAD contains:", repr((WORK / ".git" / "HEAD").read_text()))

# %% [markdown]
# **What to notice.** The identity sits under `[user]` in `.git/config`. The object store is empty: nothing has been
# saved yet. `.git/HEAD` is a one-line text file that says `ref: refs/heads/main`: "the current branch is main".
# That branch does not exist as a file yet, because a branch is a pointer to a commit and there is no commit.

# %% [markdown]
# ## 2. The object model: a file's identifier is a hash of its content
#
# Git stores each version of a file's content as a **blob** (binary large object). The blob's name is a **hash**: a
# fixed-length fingerprint computed from the bytes. Git's rule is short enough to do by hand:
#
# 1. take the content as bytes;
# 2. put a header in front: the word `blob`, a space, the content's length in bytes as decimal digits, then one
#    zero byte (`\0`);
# 3. compute the SHA-1 hash of header + content and write it as 40 hexadecimal digits.
#
# `git hash-object --stdin` computes the same thing for whatever we send it on standard input.
#
# **Say it aloud:** "The blob id is SHA-1 of: the word blob, a space, the byte count, a zero byte, then the bytes."
#
# **Predict first:** if two files in different folders have identical content, how many blobs does Git need?

# %%
CONTENT = "question: can I recover a file?\n"                  # <- edit me (the lesson's first line of notes.txt)

data = CONTENT.encode()                                        # step 1: text -> bytes
header = b"blob " + str(len(data)).encode() + b"\0"            # step 2: 'blob', space, length, zero byte
by_hand = hashlib.sha1(header + data).hexdigest()              # step 3: SHA-1, as 40 hex digits
print("content bytes :", data)
print("length        :", len(data), "bytes")
print("header        :", header)
print("hashed bytes  :", header + data)
print("by hand       :", by_hand, f"({len(by_hand)} hex digits = {len(by_hand) * 4} bits)")

r = git("hash-object", "--stdin", stdin=CONTENT, says="ask Git for the blob id of the text on standard input")
print("Git agrees with the hand computation:", r.stdout.strip() == by_hand)

changed = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data.replace(b"?", b"!")).hexdigest()
print("\none character changed ('?' -> '!'):", changed)
print("hex digits that stayed the same, position by position:",
      sum(a == b for a, b in zip(by_hand, changed)), "of", len(by_hand))

# %% [markdown]
# **What to notice.** Our three lines of Python and Git print the same identifier. The file's *name* was never part
# of the computation, so identical content always gives the identical blob, wherever it lives: one blob is enough.
# Changing a single character changes the identifier almost everywhere; a hash is not "a little different" for
# content that is a little different.

# %% [markdown]
# ## 3. Untracked: the file exists, but Git has not been told about it
#
# We write `notes.txt` into the working folder and ask `git status --short` what changed (lesson entry 1). The
# **working tree** is the ordinary files you edit. `??` means **untracked**: the file is there, but it is in neither
# the staging area nor any commit.
#
# **Say it aloud:** "`git status --short` prints one line per file that differs; two question marks mean Git is not
# tracking it."
#
# **Predict first:** did writing the file put anything into `.git/objects`?

# %%
write("notes.txt", CONTENT)
git("status", "--short", says="what changed, one line per file")
recorded("git_status")
print("files under .git/objects:", sum(1 for p in (WORK / ".git" / "objects").rglob("*") if p.is_file()))

# %% [markdown]
# **What to notice.** Same `?? notes.txt` as the lesson. The object store is still empty. Saving a file in an
# editor (here: `write_text` in Python) saves it on disk, not in Git. This is the lesson's named misconception.

# %% [markdown]
# ## 4. `git add`: copy the file's current content into the staging area
#
# The **staging area** (also called the **index**) is the proposed content of the next commit. `git add notes.txt`
# does two things: it stores the file's current bytes as a blob in `.git/objects`, and it writes "notes.txt → that
# blob" into the index. `git ls-files --stage` prints the index: mode, blob id, a stage number, the file name.
#
# A stored object is the header + content from section 2, compressed with zlib, in a file whose folder is the first
# two hex digits of the id and whose name is the other 38. We open that file with Python and decompress it.
#
# **Say it aloud:** "`git add` takes a snapshot of this file *as it is right now* and proposes it for the next commit."
#
# **Predict first:** will the blob id in the index equal the one we computed by hand in section 2?

# %%
git("add", "notes.txt", says="stage notes.txt: copy its current content into the index")
r = git("ls-files", "--stage", says="print the index: mode, blob id, stage number, name")
mode, staged_id, stage_no, staged_name = r.stdout.split()
print("index blob id == hand-computed id:", staged_id == by_hand)

obj_path = WORK / ".git" / "objects" / staged_id[:2] / staged_id[2:]
raw = obj_path.read_bytes()
print("\nobject file   :", obj_path.relative_to(WORK), f"({len(raw)} bytes on disk, compressed)")
print("decompressed  :", zlib.decompress(raw))
git("cat-file", "-t", staged_id, says="ask Git for the object's type")
git("cat-file", "-p", staged_id, says="ask Git to print the object's content")
git("diff", "--cached", "--stat", says="summarize what the next commit would change (lesson entry 2)")
git("status", "--short", says="status again")

# %% [markdown]
# **What to notice.** The index names exactly the blob we hashed by hand, and the object file on disk decompresses
# to `blob <length>\0` followed by the text. `100644` is the file's mode: an ordinary, non-executable file. The
# status letter moved from `??` to `A` in the **first** column. The short status has two columns: the first describes
# the staging area, the second the working tree.

# %% [markdown]
# ## 5. Editing after `git add`: the staged copy does not follow
#
# The lesson's gotcha: "Adding a file copies its current contents into the index. Later edits need another
# `git add`." We append a line *after* staging and look at three versions of the file: the working tree, the index,
# and what `git diff` (working tree versus index) reports.
#
# **Say it aloud:** "`git diff` compares my working files with the staging area; `git diff --cached` compares the
# staging area with the last commit."
#
# **Predict first:** which two letters will `git status --short` print for `notes.txt` now?

# %%
EXTRA = "scribble added after staging\n"                       # <- edit me
write("notes.txt", EXTRA, mode="a")
git("status", "--short", says="first column: staging area; second column: working tree")
print("working tree :", (WORK / "notes.txt").read_text().splitlines())
print("staged copy  :", out("show", ":notes.txt").splitlines(), " (git show :notes.txt prints the index version)\n")
git("diff", "--", "notes.txt", says="working tree versus staging area")
git("restore", "--", "notes.txt", says="throw the unstaged edit away: copy the staged version back into the working tree")
git("status", "--short", says="status after the restore")
print("working tree :", (WORK / "notes.txt").read_text().splitlines())

# %% [markdown]
# **What to notice.** `AM`: **A**dded in the staging area, **M**odified again in the working tree. The staged copy
# still has one line. `git restore -- notes.txt` copied the staged version over the working file, so the scribble is
# gone for good: Git never stored it. That is lesson entry 11, and the reason to read `git diff` before `git restore`.

# %% [markdown]
# ## 6. `git commit`: save the staged snapshot, and look inside the commit
#
# `git commit -m '...'` saves what is staged (lesson entry 3). It creates two more objects:
#
# - a **tree**: the list of names in the folder, each with its mode and the id of its blob (or of a sub-tree);
# - a **commit**: the id of the top tree, the parent commit(s), the author and committer with their times, a blank
#   line, and the message.
#
# `git cat-file -p <id>` pretty-prints any object. `HEAD^{tree}` means "the tree of the commit HEAD points to".
#
# **Say it aloud:** "A commit points to one tree; the tree points to blobs; the commit also points back to its
# parent."
#
# **Predict first:** the very first commit has how many `parent` lines?

# %%
MESSAGE_1 = "Record the recovery question"                     # <- edit me
git("commit", "-m", MESSAGE_1, says="save the staged snapshot with this message")
recorded("git_commit")
commit_1 = out("rev-parse", "HEAD")
tree_1 = out("rev-parse", "HEAD^{tree}")
git("cat-file", "-p", "HEAD", says="print the commit object")
git("cat-file", "-p", "HEAD^{tree}", says="print the tree object the commit points to")
print("objects now stored:", sorted(out("cat-file", "-t", p.parent.name + p.name) for p in (WORK / ".git" / "objects").rglob("*")
                                    if p.is_file() and len(p.parent.name) == 2))

# %% [markdown]
# **What to notice.** The summary line has the same shape as the lesson's, `[main (root-commit) <short id>] ...`.
# If you kept the default identity, message and clock, the identifier differs from the lesson's only because the
# recorded time differs: "creation time contributes to identity", as the lesson says. The commit has a `tree` line
# and no `parent` line (it is the **root** commit). Three objects exist: one blob, one tree, one commit.

# %% [markdown]
# ## 7. Rebuild the tree id and the commit id by hand
#
# The same recipe as for a blob, `SHA-1(type + space + length + \0 + body)`, gives every object's id.
#
# - A tree's body is, for each entry: the mode as text, a space, the file name, a zero byte, then the entry's id as
#   **20 raw bytes** (not 40 hex characters).
# - A commit's body is exactly the text `git cat-file -p HEAD` printed, with a newline after the message.
#
# **Say it aloud:** "The commit id is a hash of the tree id, the parent ids, who, when and the message. Change any
# one of them and the id changes."
#
# **Predict first:** if you committed the same file with the same message one second later, would the commit id be
# the same? Would the tree id?

# %%
def object_id(kind, body):
    """Git's object id: SHA-1 of '<kind> <length>\\0' followed by the body."""
    return hashlib.sha1(kind.encode() + b" " + str(len(body)).encode() + b"\0" + body).hexdigest()


tree_body = b"100644 notes.txt\0" + bytes.fromhex(by_hand)
print("tree body bytes :", tree_body)
print("tree id by hand :", object_id("tree", tree_body))
print("tree id from Git:", tree_1, "-> equal:", object_id("tree", tree_body) == tree_1)

when = f"{CLOCK[0]} +0000"
commit_body = (f"tree {tree_1}\n"
               f"author {NAME} <{EMAIL}> {when}\n"
               f"committer {NAME} <{EMAIL}> {when}\n"
               f"\n{MESSAGE_1}\n").encode()
print("\ncommit body:\n" + commit_body.decode())
print("commit id by hand :", object_id("commit", commit_body))
print("commit id from Git:", commit_1, "-> equal:", object_id("commit", commit_body) == commit_1)

one_second_later = commit_body.replace(when.encode(), f"{CLOCK[0] + 1} +0000".encode())
print("\nsame commit, one second later:", object_id("commit", one_second_later))
print("the clock value", CLOCK[0], "is", datetime.datetime.fromtimestamp(CLOCK[0], datetime.timezone.utc).isoformat())

# %% [markdown]
# **What to notice.** Both identifiers match Git's. Nothing about a commit id is a counter or a random number: it is
# a fingerprint of the snapshot, its history and its label. One second later the commit id is completely different,
# while the tree id would be unchanged, because the tree depends only on file names, modes and contents. This is why
# your identifiers never match the lesson's, and why two people with the same files still have the same tree id.

# %% [markdown]
# ## 8. A second commit, and the pointers `HEAD` and `main`
#
# We append the lesson's prediction line, read the diff (lesson entry 5), stage and commit. Then we read the two
# pointer files directly. `.git/HEAD` names the current branch; `.git/refs/heads/main` holds the id of the latest
# commit on `main`. Committing wrote a new commit whose `parent` is the old one and then overwrote that one small
# file.
#
# **Say it aloud:** "HEAD points to main; main points to the newest commit; the newest commit points to its parent."
#
# **Predict first:** after this commit, which id will the new commit's `parent` line show?

# %%
write("notes.txt", "prediction: snapshots preserve committed text\n", mode="a")     # <- edit me
git("diff", "--", "notes.txt", says="show the unstaged change line by line")
git("add", "notes.txt", says="stage it")
git("commit", "-m", "Add a prediction to the notes", says="save the second snapshot")
commit_2 = out("rev-parse", "HEAD")

head_file = (WORK / ".git" / "HEAD").read_text()
main_file = (WORK / ".git" / "refs" / "heads" / "main").read_text()
print(".git/HEAD            :", repr(head_file))
print(".git/refs/heads/main :", repr(main_file), f"({len(main_file)} bytes: {len(main_file) - 1} hex digits and a newline)")
print("main points at the new commit:", main_file.strip() == commit_2)
parent_line = [l for l in out("cat-file", "-p", "HEAD").splitlines() if l.startswith("parent")]
print("the new commit's parent line :", parent_line)
print("parent is the first commit   :", parent_line[0].split()[1] == commit_1, "\n")
git("log", "--oneline", says="the timeline, newest first (lesson entry 4)")
git("ls-tree", "--name-only", "HEAD", says="the file names in the saved snapshot (the lesson's one-command proof)")

# %% [markdown]
# **What to notice.** In the diff, a line starting with `+` was added; lines starting with a space are unchanged
# context. A branch is one tiny text file holding a commit id. "Making a commit on main" means: write the commit
# object, then replace the id in `refs/heads/main`. The history is the chain of `parent` lines, which `git log`
# follows backwards from `HEAD`.

# %% [markdown]
# ## 9. `.gitignore`: keep generated files out of history
#
# Model weights are large generated files; they do not belong in Git. A `.gitignore` file lists patterns Git should
# not offer to track (lesson entry 7). `git check-ignore -v` says which pattern, on which line, ignores a path.
#
# **Say it aloud:** "`weights/` ignores that folder; `*.pt` ignores any file whose name ends in dot p t."
#
# **Predict first:** after creating `.gitignore` and `weights/toy.pt`, how many lines will `git status --short` print?

# %%
write(".gitignore", "weights/\n*.pt\n")                                             # <- edit me
write("weights/toy.pt", "demo only\n")
git("check-ignore", "-v", "weights/toy.pt", says="which rule ignores this path?")
git("status", "--short", says="what does Git see?")
git("add", ".gitignore", says="stage the ignore file itself")
git("commit", "-m", "Ignore generated model weights", says="third commit")
git("status", "--short", says="clean: no output")
git("status", "--short", "--ignored", says="ask to see ignored files too")

# %% [markdown]
# **What to notice.** Only `.gitignore` showed as untracked; the fake weight file never appeared. After the commit,
# plain `git status --short` prints nothing ("clean"), yet `--ignored` shows `!! weights/`: clean status means no
# pending tracked changes, not "no other files exist".

# %% [markdown]
# ## 10. A branch is a second pointer
#
# `git checkout -b explain-snapshot` creates a new branch **at the current commit** and switches to it (lesson
# entry 8). Creating it writes one more small file under `.git/refs/heads/` and changes `.git/HEAD`. No file content
# is copied. Then we commit on the new branch and compare the two pointers.
#
# **Say it aloud:** "A new branch starts as a second name for the commit I am on. Only the branch I am on moves when
# I commit."
#
# **Predict first:** right after creating the branch, do `main` and `explain-snapshot` hold the same id? After the
# commit?

# %%
def pointers():
    heads = WORK / ".git" / "refs" / "heads"
    print("  HEAD ->", (WORK / ".git" / "HEAD").read_text().strip())
    for p in sorted(heads.iterdir()):
        print(f"  {p.name:18s} -> {p.read_text().strip()[:10]}")
    print()


git("checkout", "-b", "explain-snapshot", says="create a branch here and switch to it")
print("pointers right after creating the branch:")
pointers()
write("explanation.txt", "A commit names a saved tree of files.\n")                 # <- edit me
git("add", "explanation.txt", says="stage the new file")
git("commit", "-m", "Explain the snapshot model", says="commit on the new branch")
print("pointers after the commit:")
pointers()
git("checkout", "main", says="switch back to main")
print("files in the working tree on main:", sorted(p.name for p in WORK.iterdir() if p.name != ".git"))

# %% [markdown]
# **What to notice.** At creation both names held the same id. After the commit only `explain-snapshot` moved;
# `main` did not. Switching back to `main` removed `explanation.txt` from the working tree, because main's snapshot
# does not contain it. The file is not lost: it is in the commit that `explain-snapshot` points to. (`weights` is
# still there because Git ignores it and therefore never touches it.)

# %% [markdown]
# ## 11. Merge: one commit with two parents
#
# A **merge** combines two histories (lesson entry 9). `--no-ff` ("no fast-forward") asks for a real merge commit
# even when Git could simply slide `main` forward. A merge commit is an ordinary commit with **two** `parent` lines.
# `git log --graph` draws the shape.
#
# **Say it aloud:** "Merge explain-snapshot into main: make a new commit on main whose parents are main's old tip
# and the branch's tip."
#
# **Predict first:** how many files will main's snapshot contain after the merge?

# %%
git("merge", "--no-ff", "explain-snapshot", "-m", "Merge the snapshot explanation", says="merge the branch into main")
recorded("git_merge")
parents = [l for l in out("cat-file", "-p", "HEAD").splitlines() if l.startswith("parent")]
print("parent lines of the merge commit:", len(parents))
for l in parents:
    print("  ", l[:17], "=", out("log", "-1", "--format=%s", l.split()[1]))
print()
git("log", "--oneline", "--graph", says="draw the history as a graph")
git("ls-tree", "--name-only", "HEAD", says="names in main's snapshot now")

# %% [markdown]
# **What to notice.** Git printed `Merge made by the 'ort' strategy.`, as in the lesson. The merge commit has two
# parents. In the graph, `*` marks a commit and the `|\` and `|/` strokes show the side branch leaving and rejoining.
# No conflict arose, because the two sides changed different files.

# %% [markdown]
# ## 12. A merge conflict, produced on purpose
#
# A **conflict** happens when both sides changed the same lines and Git cannot know which version you want. We make
# one deliberately: on a branch `reword`, line 2 of `notes.txt` becomes one sentence; on `main`, the same line
# becomes a different sentence. Then we merge.
#
# **Say it aloud:** "Both branches rewrote line two, so Git stops and asks me to decide."
#
# **Predict first:** what exit code will `git merge` return, and what two letters will `git status --short` show?

# %%
LINE_1 = "question: can I recover a file?\n"
THEIRS = "prediction: a commit keeps every file exactly as staged\n"                # <- edit me (branch 'reword')
OURS = "prediction: committed text can always be read back\n"                       # <- edit me (branch 'main')

git("checkout", "-b", "reword", says="new branch for one side of the disagreement")
write("notes.txt", LINE_1 + THEIRS)
git("commit", "-am", "Reword the prediction (branch version)", says="-a stages every tracked file that changed, then commits")
git("checkout", "main", says="back to main")
write("notes.txt", LINE_1 + OURS)
git("commit", "-am", "Reword the prediction (main version)", says="main changes the same line differently")
r = git("merge", "reword", "-m", "Merge the reworded prediction", says="try to merge: both sides changed line 2")
print("merge exit code:", r.returncode)
git("status", "--short", says="what state are we in?")
print("--- notes.txt as Git left it:")
print((WORK / "notes.txt").read_text())
git("ls-files", "--stage", "notes.txt", says="the index now holds three versions of the file")

# %% [markdown]
# **What to notice.** The merge returned exit code 1 and printed `CONFLICT (content)`. `UU` means "unmerged, both
# modified". Git wrote **conflict markers** into the file: between `<<<<<<< HEAD` and `=======` is our side (the
# branch we are on, `main`); between `=======` and `>>>>>>> reword` is their side. The first line, unchanged on both
# sides, merged without any marker. The index holds three stages of the file: 1 is the common ancestor, 2 is ours,
# 3 is theirs. Nothing is broken; Git is waiting for a decision.

# %% [markdown]
# ## 13. Resolve the conflict
#
# Resolving means: edit the file until it contains what you want and **no markers**, `git add` it to tell Git the
# decision is made, then `git commit` to finish the merge. You are free to keep one side, the other, or write a new
# line that combines both; here we combine them. (`git merge --abort` would instead return to the state before the
# merge.)
#
# **Say it aloud:** "I decide the content, I stage it to mark it resolved, I commit to conclude the merge."
#
# **Predict first:** how many parents will the concluding commit have?

# %%
RESOLVED = "prediction: a commit keeps every staged file, and its text can always be read back\n"   # <- edit me
write("notes.txt", LINE_1 + RESOLVED)
leftover = [m for m in ("<<<<<<<", "=======", ">>>>>>>") if m in (WORK / "notes.txt").read_text()]
print("conflict markers left in the file:", leftover, "\n")
git("add", "notes.txt", says="mark the conflict as resolved")
git("status", "--short", says="the file is now simply modified and staged")
git("commit", "--no-edit", says="conclude the merge, keeping the prepared message")
print("parents of the concluding commit:", len(out("rev-list", "--parents", "-1", "HEAD").split()) - 1, "\n")
git("log", "--oneline", "--graph", says="the whole history as a graph")
print("notes.txt:", (WORK / "notes.txt").read_text().splitlines())

# %% [markdown]
# **What to notice.** The graph now shows two side branches that left and rejoined `main`. The concluding commit is
# a merge commit with two parents, and its content is the line *we* wrote, which neither side had. Always search the
# file for leftover markers before `git add`: Git does not check that for you.

# %% [markdown]
# ## 14. Undo a saved mistake in the open: `git revert`
#
# `git restore` (section 5) discards edits that were never committed. For a mistake that **was** committed, the
# lesson's entry 12 uses `git revert`: it adds a new commit that reverses an earlier one, so the history shows both
# the mistake and the correction.
#
# **Say it aloud:** "Revert HEAD: make a new commit that undoes what the newest commit did."
#
# **Predict first:** after the revert, is the wrong commit still visible in `git log`?

# %%
write("mistake.txt", "wrong result\n")
git("add", "mistake.txt", says="stage the mistake")
git("commit", "-m", "Record a deliberately wrong result", says="commit it")
git("revert", "--no-edit", "HEAD", says="add a commit that reverses the newest commit")
git("log", "--oneline", "-3", says="the three newest commits")
print("mistake.txt exists in the working tree:", (WORK / "mistake.txt").exists())
git("status", "--short", says="clean?")

# %% [markdown]
# **What to notice.** The file is gone from the working tree and from the newest snapshot, yet both commits remain
# in the log. The record stays honest: anyone can see that a wrong result was recorded and then withdrawn.

# %% [markdown]
# ## 15. The lesson's 🔬 experiment, on the scratch history
#
# The lesson asks whether a repository's commits are concentrated in some hours by more than chance. For each hour
# that has commits it compares the busiest hour's count with an even spread, in units of the square root of the
# expectation: `z = (count − expectation) / √expectation`. The lesson runs this on the tutorial repository; here we
# run it on the scratch repository, whose commit times come from our pretend clock.
#
# The small counting program is **not retyped**: this cell cuts it out of the lesson's command block and runs it,
# feeding it `git log --date=format:%H --format=%ad` (one line per commit: the hour of its author date).
#
# **Say it aloud:** "z is how many chance fluctuations the busiest hour sits above an even spread."
#
# **Predict first:** with a commit every `STEP_MINUTES` minutes, about how many commits fall in each hour? Will z
# be large?

# %%
lesson_text = LESSON.read_text()
program = lesson_text.split(".venv/bin/python -c '\n", 1)[1].split("' \"$field\"", 1)[0]
print("--- the lesson's counting program, cut from the lesson:")
print(program)

hours = git("log", "--date=format:%H", "--format=%ad", show=False).stdout
for field in ("ad", "cd"):                                     # author date, committer date
    lines = git("log", "--date=format:%H", f"--format=%{field}", show=False).stdout
    r = subprocess.run([sys.executable, "-c", program, field], input=lines, capture_output=True, text=True)
    print(r.stdout.strip())

counts = {}
for h in hours.split():
    counts[h] = counts.get(h, 0) + 1
n, active = sum(counts.values()), len(counts)
busiest = max(counts, key=counts.get)
expectation = n / active
z = (counts[busiest] - expectation) / expectation ** 0.5
print(f"\nby hand: {n} commits over {active} active hours -> expectation {n}/{active} = {expectation:.2f} per hour")
print(f"         busiest hour {busiest} has {counts[busiest]}; noise sqrt({expectation:.2f}) = {expectation ** 0.5:.2f}; "
      f"z = ({counts[busiest]} - {expectation:.2f}) / {expectation ** 0.5:.2f} = {z:.1f}")
print("         past the lesson's z > 3 threshold:", z > 3)

reference = lesson_text.split("The full command later the same day", 1)[1].split("```text", 1)[1].split("```", 1)[0]
print("\n--- the author's reference output, from the lesson:" + reference.rstrip())

fig, ax = plt.subplots(figsize=(6, 2.8))
ax.bar(sorted(counts), [counts[h] for h in sorted(counts)], color="tab:blue")
ax.axhline(expectation, color="tab:red", linestyle="--", label=f"even spread = {expectation:.2f}")
ax.set_xlabel("hour of the author date (UTC)")
ax.set_ylabel("commits")
ax.set_title("Scratch repository: commits per hour")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# **What to notice.** The lesson's program and the by-hand lines print the same count, expectation and z. Author and
# committer dates agree because no commit was rewritten. Our pretend clock ticks evenly, so the bars sit close to the
# dashed even-spread line and z is small: no concentration, as it should be for a clock with no preferences. The
# author's reference run on the real history printed z = 3.9, past the threshold. Change `STEP_MINUTES` in the first
# cell, rerun everything, and watch the bars and z move.

# %% [markdown]
# ## Try it
#
# 1. **Hash by hand.** What is the blob id of an *empty* file? Write the bytes that get hashed first.
# 2. **Stage, then edit.** Stage a file, edit it again, and commit without a second `git add`. Which version is in
#    the commit?
# 3. **Fast-forward.** Make a branch, commit on it, switch back and run `git merge` *without* `--no-ff`. How many
#    parents does `HEAD` have afterwards, and what did Git print?
# 4. **Recover an old version.** Print `notes.txt` as it was in the very first commit, then bring that version back
#    into the working tree and put the current one back again.
# 5. **Two edits that do not collide.** On a five-line file, change line 1 on a branch and line 5 on `main`, then
#    merge. Conflict or not?
#
# Clean-up comes last, after the answers.

# %% [markdown]
# **Answer 1.** The content is zero bytes, so the hashed bytes are just the header `blob 0\0`.

# %%
empty = hashlib.sha1(b"blob 0\0").hexdigest()
print("hashed bytes:", b"blob 0\0")
print("by hand     :", empty)
print("from Git    :", git("hash-object", "--stdin", stdin="", show=False).stdout.strip(),
      "-> equal:", git("hash-object", "--stdin", stdin="", show=False).stdout.strip() == empty)

# %% [markdown]
# **Answer 2.** The staged version. The commit saves the index, and the index was filled when `git add` ran.

# %%
write("try2.txt", "version staged\n")
git("add", "try2.txt")
write("try2.txt", "version edited after staging\n")
git("commit", "-m", "Try it 2: commit after a later edit")
print("in the commit   :", out("show", "HEAD:try2.txt"))
print("in working tree :", (WORK / "try2.txt").read_text().strip())
git("status", "--short", says="the later edit is still only in the working tree")
git("restore", "--", "try2.txt", says="discard it so the tree is clean again")

# %% [markdown]
# **Answer 3.** One parent. `main` had no commits of its own since the branch point, so Git only moved the `main`
# pointer forward to the branch's commit ("Fast-forward"); no merge commit was needed.

# %%
git("checkout", "-b", "ff-demo")
write("ff.txt", "a commit that main does not have yet\n")
git("add", "ff.txt")
git("commit", "-m", "Try it 3: one commit on a side branch")
git("checkout", "main")
git("merge", "ff-demo", says="merge without --no-ff")
print("parents of HEAD:", len(out("rev-list", "--parents", "-1", "HEAD").split()) - 1)
print("main and ff-demo point to the same commit:", out("rev-parse", "main") == out("rev-parse", "ff-demo"))

# %% [markdown]
# **Answer 4.** `git show <commit>:<path>` prints a file from any commit without changing anything.
# `git restore --source=<commit> -- <path>` copies that version into the working tree; `git restore -- <path>`
# copies the staged (here: latest committed) version back. This answers the question the first commit recorded: yes,
# you can recover a file.

# %%
print("first commit:", commit_1[:10])
git("show", f"{commit_1}:notes.txt", says="print notes.txt as saved in the first commit")
git("restore", f"--source={commit_1}", "--", "notes.txt", says="bring that old version into the working tree")
print("working tree now:", (WORK / "notes.txt").read_text().splitlines())
git("status", "--short", says="Git sees it as a modification")
git("restore", "--", "notes.txt", says="put the current version back")
print("working tree now:", (WORK / "notes.txt").read_text().splitlines())

# %% [markdown]
# **Answer 5.** No conflict. The two changes are far enough apart that Git can apply both, and the merged file has
# both new lines. A conflict needs overlapping (or directly neighbouring) lines.

# %%
five = [f"line {i}\n" for i in range(1, 6)]
write("five.txt", "".join(five))
git("add", "five.txt", show=False)
git("commit", "-m", "Try it 5: a five-line file", show=False)
git("checkout", "-b", "top-edit", show=False)
write("five.txt", "".join(["line 1, changed on the branch\n"] + five[1:]))
git("commit", "-am", "Try it 5: change line 1", show=False)
git("checkout", "main", show=False)
write("five.txt", "".join(five[:4] + ["line 5, changed on main\n"]))
git("commit", "-am", "Try it 5: change line 5", show=False)
r = git("merge", "top-edit", "-m", "Try it 5: merge two edits that do not collide")
print("merge exit code:", r.returncode)
print((WORK / "five.txt").read_text())
git("log", "--oneline", "--graph", "-6", says="the newest part of the graph")

# %% [markdown]
# ## Clean up
#
# The scratch repository was the only place any Git command ran. This cell checks that it is still outside the
# tutorial repository, counts what it holds, deletes it, and confirms it is gone.
#
# **Say it aloud:** "`shutil.rmtree(WORK)` deletes the scratch folder and everything in it, including its `.git`."

# %%
print("repository root reported by Git:", out("rev-parse", "--show-toplevel"))
print("that is the scratch folder     :", Path(out("rev-parse", "--show-toplevel")).resolve() == WORK)
print("inside the tutorial repository :", ROOT in WORK.parents)
print("remotes configured             :", out("remote", "-v").splitlines())
print("commits made in the scratch repository:", out("rev-list", "--count", "--all"))
shutil.rmtree(WORK)
print("scratch folder removed:", not WORK.exists())
