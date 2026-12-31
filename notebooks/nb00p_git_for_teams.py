# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Notebook 0p-git-teams: Git for a team, two people and a server, from Python
#
# Companion to [Day 0 course: Git from the inside out, then Git for teams and enterprises](../tutorial/00_git_for_teams_and_enterprises.md).
# The earlier notebook [nb00p_git](nb00p_git.ipynb) covers one person and one repository: object ids by hand,
# staging, a first merge. This notebook is the **team half**. It does not repeat that material.
#
# Two people, Alice and Bob, each have their own copy of a project (a **clone**). Between them sits a third
# repository that nobody edits directly, the **server** (the part GitHub plays). Here all three are folders inside
# one scratch directory on this machine, so nothing touches the network.
#
# The code comes from the lesson: `code/day0/git_teams/git_sandbox.py` (the scratch-repository helper) and
# `code/day0/git_teams/team_rules.py` (the CODEOWNERS, commit-message and version rules). Every `git` command runs
# for real through Python's `subprocess`, inside a directory made by `tempfile.mkdtemp()`, with your personal and
# machine-wide Git settings switched off and a fixed clock, so the commit ids stored in this notebook come out the
# same on every run. No Git command runs in this tutorial repository. The last cell proves the clean-up.
#
# **What you can tinker with** (look for `# <- edit me`)
# - the two people's names and emails, every file's text and every commit message
# - which of the three merge methods the team uses (`METHOD`): merge commit, squash or rebase
# - the two competing edits that make the conflict, and the text Bob resolves it to
# - which commit carries the planted bug that `git bisect run` must find (`BAD`), and the history length
# - the CODEOWNERS file and the changed path whose required reviewers are looked up (`CHANGED_PATH`)
# - the pattern the pre-commit hook refuses, and the line that trips it
# - the version tag and the release note built from the log
#
# **Run time:** a few seconds. No network, no GPU.
#
# **How to read this notebook.** Before each code cell a text cell says what the cell does, gives a *Say it aloud*
# line (the command in words you could speak) and a *Predict first* prompt. Write your prediction down, then run the
# cell. After it, *What to notice* points at the result. Each command is printed as `[who] $ git ...`: the name in
# brackets is the folder (the person, or the server) in which it ran. The remarks describe the default values.

# %% [markdown]
# ## 0. Setup: a scratch directory, a locked-down environment, and a helper that says who runs what
#
# The lesson's `Sandbox` class makes a new empty directory with `tempfile.mkdtemp()` and runs every command with
# `subprocess.run(...)` and a prepared **environment** (the named settings a child process inherits). This notebook
# tightens that environment a little further in a subclass, `SafeSandbox`:
#
# - every `GIT_*` variable inherited from your session is dropped;
# - `GIT_CONFIG_GLOBAL=/dev/null`: Git reads an empty file instead of your `~/.gitconfig`;
# - `GIT_CONFIG_NOSYSTEM=1`: Git skips the machine-wide settings file;
# - `GIT_CEILING_DIRECTORIES=<the scratch directory>`: Git may not search for a repository above it;
# - `GIT_ALLOW_PROTOCOL=file`: Git may only talk to repositories that are folders on this disk;
# - `GIT_AUTHOR_DATE` and `GIT_COMMITTER_DATE` come from the sandbox's pretend clock, which starts at a fixed
#   moment and moves one minute forward for each command that can create a commit or a tag.
#
# No author name is put in the environment: each person's clone gets its **own** identity with `git config`, as on
# a real team.
#
# Three helpers: `g(repo, ...)` prints who runs the command, how to say it, the output and the **exit code** (0
# means success); `q(repo, ...)` runs quietly and returns the output; `put(repo, name, text)` writes a file.
# The random scratch path is printed as `$SANDBOX`, and the full path of this notebook's Python as `python`.
#
# **Say it aloud:** "`subprocess.run(['git', 'status'], cwd=folder, env=settings)` starts Git as a child process in
# that folder, with exactly those settings."
#
# **Predict first:** inside the scratch directory, in a plain folder that is not a repository, what will
# `git rev-parse --show-toplevel` ("where is the top of this repository?") answer?

# %%
import hashlib
import inspect
import math
import os
import shlex
import subprocess
import sys
from itertools import zip_longest
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from nbhelpers import CODE

sys.path.insert(0, str(CODE / "day0" / "git_teams"))
import team_rules
from git_sandbox import Sandbox

# %matplotlib inline
ROOT = CODE.parent                                             # the tutorial repository: we never run Git here

ALICE = ("Alice Example", "alice@example.invalid")             # <- edit me
BOB = ("Bob Example", "bob@example.invalid")                   # <- edit me


def fingerprint():
    """Hashes of the Git settings files this notebook must not change (None = the file does not exist)."""
    files = {"this repository's .git/config": ROOT / ".git" / "config",
             "~/.gitconfig": Path.home() / ".gitconfig",
             "~/.config/git/config": Path.home() / ".config" / "git" / "config"}
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            for name, path in files.items()}


BEFORE = fingerprint()
COMMANDS = []                                                  # (folder, command) of everything the sandbox runs


class SafeSandbox(Sandbox):
    """The lesson's Sandbox with a stricter environment and a record of every command."""

    def env(self):
        lesson = super().env()
        env = {k: v for k, v in lesson.items() if not k.startswith("GIT_")}       # drop every GIT_* variable
        env.update(GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1",
                   GIT_CEILING_DIRECTORIES=os.path.realpath(self.root), GIT_ALLOW_PROTOCOL="file",
                   GIT_TERMINAL_PROMPT="0", GIT_PAGER="cat", GIT_EDITOR="true",
                   GIT_AUTHOR_DATE=lesson["GIT_AUTHOR_DATE"], GIT_COMMITTER_DATE=lesson["GIT_COMMITTER_DATE"])
        return env

    def run(self, args, cwd=None, check=True, stdin=None):
        where = Path(os.path.realpath(cwd or self.root))
        top = Path(os.path.realpath(self.root))
        if where != top and top not in where.parents:
            raise RuntimeError(f"refusing to run {args[:2]} outside the scratch directory")
        COMMANDS.append((where, args[:2]))
        return super().run(args, cwd=cwd, check=check, stdin=stdin)


class Result(subprocess.CompletedProcess):
    """The finished command. The empty method stops Jupyter from echoing it under a cell that ends in g(...)."""

    def _ipython_display_(self):
        pass


def g(repo, *args, says="", stdin=None):
    """Run `git <args>` in one repository; print who ran it, how to say it, the output and the exit code."""
    proc = box.run(["git", *args], cwd=repo.path, check=False, stdin=stdin)
    out, err = tidy(proc.stdout), tidy(proc.stderr)
    print(f"[{repo.path.name}] $ git {tidy(shlex.join(args))}")
    if says:
        print("    #", says)
    for line in (out + err).rstrip("\n").splitlines():
        print("    " + line)
    print(f"    [exit code {proc.returncode}]\n")
    return Result(proc.args, proc.returncode, out, err)


def tidy(text):
    """Make output the same on every machine: the scratch path prints as $SANDBOX, this Python as 'python'."""
    return box.clean(text).replace(sys.executable, "python")


def q(repo, *args):
    """Run a git command quietly; return its output as text. Raises if the command fails."""
    return repo.git(*args)


def put(repo, name, text, mode="w"):
    """Write (or with mode 'a' append) text to a file in one person's working folder, and say so."""
    path = repo.path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode) as f:
        f.write(text)
    print(f"[{repo.path.name}] python {'wrote' if mode == 'w' else 'appended to'} {name}: {text!r}\n")


def identify(repo, person):
    """Give one clone its own author name and email (stored in that clone's .git/config only)."""
    q(repo, "config", "user.name", person[0])
    q(repo, "config", "user.email", person[1])


def side_by_side(columns, width=44):
    """Print several blocks of text next to each other, one column per title."""
    print("".join(title.ljust(width) for title in columns))
    print("".join(("-" * (width - 2)).ljust(width) for _ in columns))
    for row in zip_longest(*[text.splitlines() for text in columns.values()], fillvalue=""):
        print("".join(cell[:width - 2].ljust(width) for cell in row).rstrip())


box = SafeSandbox.create(prefix="nb00p-git-teams-")
env = box.env()
print("scratch directory is printed as:", box.clean(str(box.root)))
print("inside the tutorial repository? ", ROOT.resolve() in Path(os.path.realpath(box.root)).parents)
print("GIT_* settings every command gets:")
for key in sorted(k for k in env if k.startswith("GIT_")):
    print(f"    {key} = {box.clean(env[key])}")
print("HOME for Git =", box.clean(env["HOME"]), "(an empty folder in the scratch directory)\n")

print("how the lesson's Sandbox runs a command (code/day0/git_teams/git_sandbox.py):")
print(inspect.getsource(Sandbox.run))

plain = box.root / "not_a_repository"
plain.mkdir()
probe = box.run(["git", "rev-parse", "--show-toplevel"], cwd=plain, check=False)
print("$ git rev-parse --show-toplevel   (in a plain folder inside the scratch directory)")
print("   ", box.clean(probe.stderr.strip()), f"[exit code {probe.returncode}]")
settings = box.run(["git", "config", "--global", "--list"], cwd=plain, check=False)
print("number of personal settings Git can see:", len(settings.stdout.splitlines()))
print("git version:", box.run(["git", "--version"], cwd=plain).stdout.strip())

# %% [markdown]
# **What to notice.** The scratch directory is outside the tutorial repository. In a plain folder Git answers "not
# a git repository" and stops: it is not allowed to climb above the scratch directory to look for one. It sees no
# personal settings. Whatever name, aliases, hooks or signing keys you have configured cannot leak into this
# exercise, and nothing here can change them. The printed `run` method is the whole trick: build the argument list,
# call `subprocess.run` with a folder and an environment, read back the text.

# %% [markdown]
# ## 1. A server and two people
#
# A **bare** repository is a repository with no working files: only what would normally sit inside `.git`. Nobody
# edits in it; people **push** commits to it and **fetch** commits from it. That is what a server holds.
#
# Alice starts the project in her own folder, tells her repository where the server is (`git remote add origin
# <path>`; **origin** is the conventional name for "the server I share with"), and pushes. She also marks this
# first state with a tag, which section 8 uses. Then Bob makes his copy with `git clone`.
#
# **Say it aloud:** "`git push -u origin main` sends my branch main to the remote called origin, and remembers that
# pairing for later." "`git clone` copies a whole repository and names where it came from origin."
#
# **Predict first:** will the server's folder contain `stats.py`? After the clone, whose name will be on the commit
# in Bob's copy: Alice's or Bob's?

# %%
STATS_V1 = "def total(xs):\n    return sum(xs)\n"                                   # <- edit me
SETTINGS_V1 = "ROUND_TO = 2\n"                                                      # <- edit me

server = box.bare("server.git")
alice = box.init("alice")
identify(alice, ALICE)
put(alice, "stats.py", STATS_V1)
put(alice, "settings.py", SETTINGS_V1)
put(alice, "README.md", "# stats\nSmall statistics helpers.\n")
g(alice, "add", ".", says="stage every new file")
g(alice, "commit", "-m", "feat: start the stats module", says="Alice's first commit")
g(alice, "remote", "add", "origin", str(server.path), says="name the server 'origin'")
g(alice, "push", "-u", "origin", "main", says="send main to origin and remember the pairing")
g(alice, "tag", "-a", "v0.1.0", "-m", "First release", says="mark this commit as version 0.1.0 (section 8)")
g(alice, "push", "origin", "v0.1.0", says="tags are not pushed unless you ask")

bob = box.clone(server, "bob")
identify(bob, BOB)
print("[python] Bob cloned the server into his own folder: git clone $SANDBOX/server.git bob\n")
g(bob, "remote", "-v", says="where does Bob's copy fetch from and push to?")
g(bob, "branch", "-vv", says="Bob's branches, and which server branch each one follows")
g(bob, "log", "--format=%h %an: %s", says="the history Bob received: short id, author, subject")

print("what the server's folder holds:", sorted(p.name for p in server.path.iterdir()))
print("is there a stats.py on the server?", (server.path / "stats.py").exists())
print("Bob's working files:", sorted(p.name for p in bob.path.iterdir() if p.name != ".git"))
print("same commit id in all three:", len({q(r, "rev-parse", "main") for r in (alice, bob, server)}) == 1)

# %% [markdown]
# **What to notice.** The server holds `HEAD`, `objects`, `refs` and the like, and no `stats.py`: the file's
# content is stored there as an object, but there is no working copy to edit. Bob's history shows **Alice** as the
# author. A clone copies commits exactly; their ids, authors and dates do not change, which is why all three
# repositories report the same id for `main`. `[origin/main]` in Bob's branch list is his **remote-tracking
# branch**: his record of where `main` was on the server the last time he asked.

# %% [markdown]
# ## 2. A feature branch, pushed for review
#
# Teams do not commit new work straight to `main`. Bob makes a **feature branch**, commits there in small steps and
# pushes the branch to the server. On GitHub he would then open a **pull request** (PR): a request that his branch
# be merged into `main`, with a page where others review the change. Meanwhile Alice adds a commit to `main`, so the
# two lines of work have **diverged**.
#
# A pull request page shows two things, and both are plain Git commands. `git log main..branch` (two dots) lists
# the commits that are on the branch and not on `main`. `git diff main...branch` (three dots) shows what the branch
# changed since the point where it left `main`, ignoring what `main` did in the meantime.
#
# **Say it aloud:** "`git log main..feature` reads: the commits reachable from feature that are not reachable from
# main." "`git fetch` downloads new commits and updates my remote-tracking branches; it changes none of my files."
#
# **Predict first:** after Alice runs `git fetch`, does her `main` move? Does her working folder gain
# `test_stats.py`?

# %%
FEATURE = "feature/mean"                                                            # <- edit me: the branch name
MEAN_V1 = STATS_V1 + "\n\ndef mean(xs):\n    return total(xs) / len(xs)\n"          # <- edit me
MEAN_V2 = STATS_V1 + ("\n\ndef mean(xs):\n    if not xs:\n        raise ValueError('mean of no numbers')\n"
                      "    return total(xs) / len(xs)\n")
TESTS = "from stats import mean\n\n\ndef test_mean():\n    assert mean([2, 4]) == 3\n"

g(bob, "switch", "-c", FEATURE, says=f"create the branch {FEATURE} and switch to it")
for text, name, message in [(MEAN_V1, "stats.py", "feat: add mean()"),                     # <- edit me: the messages
                            (MEAN_V2, "stats.py", "fix: refuse the mean of an empty list"),
                            (TESTS, "test_stats.py", "test: cover mean()")]:
    put(bob, name, text)
    q(bob, "add", name)
    g(bob, "commit", "-m", message)
g(bob, "push", "-u", "origin", FEATURE, says="publish the branch on the server so it can be reviewed")

put(alice, "README.md", "Run the tests with: python -m pytest\n", mode="a")
g(alice, "commit", "-am", "docs: say how to run the tests", says="-a stages every tracked file that changed")
g(alice, "push", "origin", "main", says="Alice's commit goes to main on the server")

print("--- Alice reviews Bob's branch ---\n")
g(alice, "fetch", "origin", says="download what is new on the server")
print("Alice's working files after the fetch:", sorted(p.name for p in alice.path.iterdir() if p.name != ".git"), "\n")
g(alice, "log", "--format=%h %an: %s", f"main..origin/{FEATURE}", says="the commits the pull request contains")
g(alice, "diff", "--stat", f"main...origin/{FEATURE}", says="what the branch changed since it left main")
g(alice, "log", "--graph", "--format=%h %s%d", "--all", says="every branch, drawn as a graph")

# %% [markdown]
# **What to notice.** `git fetch` printed `[new branch]` and created `origin/feature/mean` in Alice's repository,
# and that is all: her `main` did not move and her folder has no `test_stats.py`. Fetching is always safe. The
# two-dot log lists Bob's three commits; the three-dot diff shows only his changes, not Alice's README line. In the
# graph the two lines split after the first commit: `main` has Alice's docs commit, the feature branch has Bob's
# three. Reviewing means reading exactly this diff before anything is merged.

# %% [markdown]
# ## 3. Merging the reviewed branch three ways
#
# When a pull request is approved, GitHub's merge button offers up to three **merge methods**. Each leaves a
# different history on `main`:
#
# - **merge commit**: `git merge --no-ff`. One new commit with two parents joins the two lines; Bob's commits stay
#   as they are.
# - **squash**: `git merge --squash`, then one `git commit`. All of the branch's changes become a single new commit
#   on `main`; Bob's individual commits are not part of `main`'s history.
# - **rebase**: `git rebase main`, then a fast-forward. Each of Bob's commits is **replayed** on top of the current
#   `main`, which makes new commits with new ids, in a straight line.
#
# To compare them fairly, three extra clones of the server each press one "button" on the same starting state. The
# graphs are printed side by side.
#
# **Say it aloud:** "Merge commit keeps the branch and ties it in. Squash turns the whole pull request into one new
# commit. Rebase copies each commit onto the tip of main."
#
# **Predict first:** how many commits does each method add to `main`? Will the three resulting `main`s contain the
# same files? For which method is Bob's original last commit still an ancestor of `main`?

# %%
PR_TITLE = "feat: add mean() (#12)"                                                 # <- edit me: the squash commit's message

feature_tip = q(bob, "rev-parse", FEATURE)
before = int(q(alice, "rev-list", "--count", "main"))
buttons, graphs, facts = {}, {}, {}
for method in ("merge commit", "squash", "rebase"):
    button = box.clone(server, "button-" + method.replace(" ", "-"))
    identify(button, ("Merge Button", "button@example.invalid"))
    if method == "merge commit":
        q(button, "merge", "--no-ff", f"origin/{FEATURE}", "-m", f"Merge pull request #12 from {FEATURE}")
    elif method == "squash":
        q(button, "merge", "--squash", f"origin/{FEATURE}")
        q(button, "commit", "-m", PR_TITLE)
    else:
        q(button, "switch", "-c", FEATURE, f"origin/{FEATURE}")
        q(button, "rebase", "main")
        q(button, "switch", "main")
        q(button, "merge", "--ff-only", FEATURE)
    buttons[method] = button
    graphs[method] = q(button, "log", "--graph", "--format=%h %s", "main")
    is_ancestor = box.run(["git", "merge-base", "--is-ancestor", feature_tip, "main"],
                          cwd=button.path, check=False).returncode == 0
    facts[method] = {"commits added to main": int(q(button, "rev-list", "--count", "main")) - before,
                     "parents of main's tip": len(q(button, "rev-list", "--parents", "-1", "main").split()) - 1,
                     "Bob's tip is an ancestor": is_ancestor,
                     "tree id of main": q(button, "rev-parse", "--short", "main^{tree}")}

print("the three commands, as you would type them on main:")
print("  merge commit:  git merge --no-ff origin/" + FEATURE)
print("  squash      :  git merge --squash origin/" + FEATURE + "  &&  git commit -m '" + PR_TITLE + "'")
print("  rebase      :  git rebase main " + FEATURE + "  &&  git switch main  &&  git merge --ff-only " + FEATURE + "\n")
side_by_side(graphs)
print()
print(f"{'':26}" + "".join(f"{m:<16}" for m in facts))
for fact in facts["squash"]:
    print(f"{fact:26}" + "".join(f"{str(facts[m][fact]):<16}" for m in facts))
print("\nBob's original last commit:", feature_tip[:7])
print("same files on main in all three:", len({facts[m]["tree id of main"] for m in facts}) == 1)

# %% [markdown]
# **What to notice.** The three `main`s have the **same tree id**: identical files. Only the history differs.
# The merge commit keeps Bob's three commits with their original ids and adds a fourth commit with two parents; in
# the graph the side line leaves and rejoins. Squash adds exactly one commit with one parent; the graph is a
# straight line and the individual steps are gone from `main`. Rebase adds three commits in a straight line: same
# messages as Bob's, but **new ids**, because each has a new parent. Only with a merge commit is Bob's original tip
# an ancestor of `main`. That matters afterwards: after a squash or a rebase, Git no longer sees Bob's old branch
# as merged, so he should delete it and start the next branch from the new `main`.

# %% [markdown]
# ### The team picks one method, and everyone catches up
#
# One of the three results is pushed to the server; the other two clones are thrown away. Then Alice and Bob bring
# their own `main` up to date. `git pull` is two steps, done here separately so each is visible: `git fetch`
# (download) and `git merge --ff-only origin/main` (move my `main` forward to the server's, and refuse if that
# would need a real merge).
#
# **Say it aloud:** "Fast-forward only: slide my branch pointer forward along commits I do not have yet; if my
# branch has commits of its own, stop."
#
# **Predict first:** Bob's `main` has not moved since he cloned. When he switches to it, Git will tell him whether
# his branch is up to date with `origin/main`. Will that be true of the server at that moment?

# %%
METHOD = "squash"                                              # <- edit me: "merge commit", "squash" or "rebase"

g(buttons[METHOD], "push", "origin", "main", says=f"the '{METHOD}' result becomes main on the server")
g(alice, "fetch", "origin", says="Alice downloads")
g(alice, "merge", "--ff-only", "origin/main", says="Alice moves her main forward")
g(bob, "switch", "main", says="Bob leaves his feature branch")
g(bob, "fetch", "origin", says="Bob downloads")
g(bob, "merge", "--ff-only", "origin/main", says="Bob moves his main forward")
g(bob, "log", "--graph", "--format=%h %an: %s", "main", says="main as everyone now sees it")
print("all three agree on main:", len({q(r, "rev-parse", "main") for r in (alice, bob, server)}) == 1)

# %% [markdown]
# **What to notice.** When Bob switched to `main`, Git said `Your branch is up to date with 'origin/main'`, and that
# was out of date: the sentence compares his `main` with his **remote-tracking branch**, his last knowledge of the
# server, and he had not fetched yet. The very next command, `git fetch`, shows the server had moved. "Up to date"
# always means "as of my last fetch". Both fast-forwards print `Fast-forward` and a list of changed files: no new
# commit is created, a pointer moves. Everyone ends on the same commit id. Change `METHOD` and rerun the notebook
# from the top to see the other two histories flow through every later section.

# %% [markdown]
# ## 4. Two people change the same line
#
# Alice and Bob both start from the same `main` and both edit the one line of `settings.py`, differently. Alice
# pushes first. When Bob pushes, the server refuses: accepting his `main` would throw away Alice's commit.
#
# **Say it aloud:** "The push is rejected as non-fast-forward: the server has a commit I do not have. Fetch first,
# integrate, then push."
#
# **Predict first:** what exit code will Bob's `git push` return? After he fetches, how many commits is his `main`
# ahead of the server's, and how many behind?

# %%
ALICE_LINE = "ROUND_TO = 3\n"                                                       # <- edit me
BOB_LINE = "ROUND_TO = 4\n"                                                         # <- edit me

put(alice, "settings.py", ALICE_LINE)
g(alice, "commit", "-am", "feat: round results to three places")
g(alice, "push", "origin", "main", says="Alice is first: accepted")

put(bob, "settings.py", BOB_LINE)
g(bob, "commit", "-am", "feat: round results to four places")
rejected = g(bob, "push", "origin", "main", says="Bob has not seen Alice's commit yet")
print("Bob's push exit code:", rejected.returncode)
g(bob, "fetch", "origin", says="Bob downloads Alice's commit; his files do not change")
g(bob, "status", "-sb", says="short status with the branch line")
g(bob, "log", "--graph", "--format=%h %an: %s%d", "-4", "main", "origin/main", says="the two tips side by side")

# %% [markdown]
# **What to notice.** `! [rejected] main -> main (fetch first)` and exit code 1. Nothing was lost and nothing is
# broken: the server simply will not move `main` to a commit that does not contain its current tip. After the
# fetch, the status line reads `ahead 1, behind 1`: Bob has one commit the server lacks, and the server has one he
# lacks. The graph shows the fork. The wrong reaction is `git push --force`, which would delete Alice's commit from
# the server. The right one is to integrate her work first.

# %% [markdown]
# ### Bob merges, meets the conflict, and resolves it
#
# Bob merges `origin/main` into his `main`. Both sides changed the same line, so Git cannot choose: it stops with a
# **conflict**, writes both versions into the file between **conflict markers**, and waits. Resolving means: edit
# the file to the content the team wants, with no markers left; `git add` it to say "decided"; `git commit` to
# finish the merge. The honest way to choose is to ask the other person, which is why this is a team topic.
#
# **Say it aloud:** "Between the less-than signs and the equals signs is my side; between the equals signs and the
# greater-than signs is theirs. I write the line we agree on, stage it, and commit."
#
# **Predict first:** after Bob's resolved merge is pushed, can Alice catch up with a fast-forward, or does she need
# a merge of her own?

# %%
RESOLVED = "ROUND_TO = 4  # agreed with Alice: four places\n"                       # <- edit me

merge = g(bob, "merge", "origin/main", says="bring Alice's commit into Bob's main")
if merge.returncode != 0:
    print("--- settings.py as Git left it in Bob's folder:")
    print(bob.read("settings.py"))
    g(bob, "status", "--short", says="UU means: unmerged, both sides modified")
    put(bob, "settings.py", RESOLVED)
    leftover = [m for m in ("<<<<<<<", "=======", ">>>>>>>") if m in bob.read("settings.py")]
    print("conflict markers left in the file:", leftover, "\n")
    g(bob, "add", "settings.py", says="mark the conflict as resolved")
    g(bob, "commit", "--no-edit", says="conclude the merge with the prepared message")
else:
    print("No conflict: the two edits were compatible, so Git merged them by itself.\n")
g(bob, "push", "origin", "main", says="now the server's tip is an ancestor of Bob's main: accepted")
g(alice, "fetch", "origin")
g(alice, "merge", "--ff-only", "origin/main", says="Alice catches up")
g(alice, "log", "--graph", "--format=%h %an: %s", "-4", says="the newest part of main")
print("settings.py for everyone:", repr(alice.read("settings.py")))
print("parents of main's tip:", len(q(alice, "rev-list", "--parents", "-1", "main").split()) - 1)

# %% [markdown]
# **What to notice.** The merge stopped with `CONFLICT (content)` and exit code 1. In the file, the part under
# `<<<<<<< HEAD` is Bob's line (he is the one merging) and the part above `>>>>>>> origin/main` is Alice's. After
# the resolution the push is accepted, because Bob's merge commit has the server's old tip as one of its two
# parents. Alice then needs only a fast-forward: her commit is already inside the history she receives. The merge
# commit records that two people's work met here and who decided the outcome.

# %% [markdown]
# ## 5. `git bisect run`: find the commit that broke something
#
# A test passed some time ago and fails today, and many commits lie between. `git bisect` does a **binary search**
# through the history: it checks out a commit in the middle, a test says good or bad, and half of the candidates
# are discarded each time. `git bisect run <command>` does the whole search by itself, using the command's exit
# code: 0 means good, 1 means bad.
# To interpret the result as the first bad commit, assume one good-to-bad transition: once bad,
# every later commit stays bad. A deterministic test alone does not rule out a bug being fixed and returning.
#
# The cell builds a separate small repository with `N_COMMITS` commits. From commit number `BAD` onwards, `mean`
# divides by one too many. The test script lives **outside** the repository (so that checking out old commits
# cannot remove it) and adds a line to a counter file each time it runs.
#
# **Say it aloud:** "`git bisect start HEAD <first commit>` says: HEAD is bad, the first commit is good. `git bisect
# run python check.py` lets the script's exit code answer good or bad at every step."
#
# **Predict first:** with 16 commits, checking them one by one from the oldest would need up to 15 tests. How many
# tests does halving need?

# %%
N_COMMITS = 16                                                 # <- edit me: length of the history
BAD = 11                                                       # <- edit me: the commit that plants the bug (2 .. N_COMMITS)

if not 2 <= BAD <= N_COMMITS:
    raise ValueError("BAD must be between 2 and N_COMMITS: commit 1 is declared good and the last commit bad")

GOOD_BODY = "def mean(xs):\n    return sum(xs) / len(xs)\n"
BAD_BODY = "def mean(xs):\n    return sum(xs) / (len(xs) + 1)\n"
history = box.init("bisect-demo")
identify(history, BOB)
for n in range(1, N_COMMITS + 1):
    history.write("stats.py", (BAD_BODY if n >= BAD else GOOD_BODY) + f"# revision {n}\n")
    q(history, "add", "stats.py")
    q(history, "commit", "-q", "-m", f"Revision {n}")

counter = box.root / "tests_run.txt"
check = box.root / "check_mean.py"
check.write_text("import os, sys\n"
                 "sys.path.insert(0, os.getcwd())          # bisect runs this script inside the repository\n"
                 f"open({str(counter)!r}, 'a').write('x\\n')  # count this run\n"
                 "from stats import mean\n"
                 "sys.exit(0 if mean([2, 4]) == 3 else 1)  # exit code 0 = good, 1 = bad\n")
print("--- the test script, stored outside the repository:")
print(box.clean(check.read_text()))

first = q(history, "rev-list", "--max-parents=0", "HEAD")      # the commit with no parent: the first one
g(history, "bisect", "start", "HEAD", first, says="HEAD is bad, the first commit is good")
ran = g(history, "bisect", "run", sys.executable, "-B", str(check), says="let the script decide at every step")
found = q(history, "log", "-1", "--format=%h %s", "refs/bisect/bad")
tests = len(counter.read_text().splitlines())
print("bisect found            :", found)
print("planted bug in          : Revision", BAD, "-> correct?", found.endswith(f"Revision {BAD}"))
print("tests run               :", tests)
print("candidates at the start :", N_COMMITS - 1, f"-> halving needs at most ceil(log2({N_COMMITS - 1})) =",
      math.ceil(math.log2(N_COMMITS - 1)) if N_COMMITS > 2 else 0)
print("checking one by one from the oldest would have needed:", BAD - 1, "tests\n")
print("the decisions bisect recorded:")
print("\n".join("    " + line for line in q(history, "bisect", "log").splitlines() if not line.startswith("#")))
g(history, "bisect", "reset", says="leave bisect mode and return to the branch")

# %% [markdown]
# **What to notice.** Each line `[<id>] Revision n` in the run is a commit Git checked out and tested. The search
# names the planted revision as `the first bad commit` after a handful of tests, far fewer than testing every
# commit, and about the logarithm (base 2) of the number of candidates. The test must answer the same question at
# every old commit; a test that fails for an unrelated reason at old commits would send the search to the wrong
# place. `-B` stops Python from leaving cache files in the repository between checkouts. *Try it 1* measures the
# number of tests for every possible position of the bug.

# %% [markdown]
# ## 6. CODEOWNERS: who must review a change to this path?
#
# A **CODEOWNERS** file maps path patterns to the people or teams who must review changes there. On GitHub, with
# "require review from code owners" switched on for a protected branch, a pull request cannot be merged until an
# owner of every changed file has approved. The rule that surprises people: the file is read top to bottom and the
# **last** matching line wins. Approval from any eligible owner on that line suffices.
# IAM means identity and access management: who may access which resources. SRE means site reliability
# engineering: keeping services reliable. These names identify the teams in the example.
#
# The parser is the lesson's `team_rules.py` (a teaching model written from GitHub's documentation, not GitHub's
# code). The cell first shows, rule by rule, which lines match `CHANGED_PATH`. Then Alice commits the file, Bob
# makes a branch that changes several files, and the reviewers that pull request would need are computed from
# `git diff --name-only`.
#
# **Say it aloud:** "Later lines override earlier ones. The owners of a file are the owners on the last line whose
# pattern matches its path."
#
# **Predict first:** `infra/iam/role.tf` matches the lines `*`, `/infra/` and `/infra/iam/`. Who must review it?
# Is `@acme/sre` required for it because of the `/infra/` line?

# %%
CODEOWNERS = """\
# Lines are read top to bottom; the LAST matching line wins.
*               @alice
*.py            @bob
/docs/          @acme/writers
/infra/         @acme/sre
/infra/iam/     @acme/security
"""                                                            # <- edit me
CHANGED_PATH = "infra/iam/role.tf"                             # <- edit me: try "stats.py", "infra/main.tf", "docs/a/b.md"
BRANCH_FILES = ["stats.py", "infra/iam/role.tf", "docs/usage.md"]      # <- edit me: files Bob's next branch changes

print(f"which lines match {CHANGED_PATH!r}?")
for rule in team_rules.parse_codeowners(CODEOWNERS):
    print(f"    line {rule.line}: {rule.pattern:<14} {' '.join(rule.owners):<16} matches: "
          f"{team_rules.rule_matches(rule, CHANGED_PATH)}")
owners, line = team_rules.owners_for(CHANGED_PATH, CODEOWNERS)
print(f"last matching line: {line} -> required reviewers: {' '.join(owners) or '(nobody)'}\n")

put(alice, ".github/CODEOWNERS", CODEOWNERS)
q(alice, "add", ".github/CODEOWNERS")
g(alice, "commit", "-m", "chore: add CODEOWNERS")
g(alice, "push", "origin", "main")

g(bob, "fetch", "origin")
g(bob, "merge", "--ff-only", "origin/main", says="Bob catches up before starting new work")
g(bob, "switch", "-c", "fix/rounding", says="a new branch for the next pull request")
for name in BRANCH_FILES:
    (bob.path / name).parent.mkdir(parents=True, exist_ok=True)
    with open(bob.path / name, "a") as f:
        f.write("# touched by the rounding fix\n")
q(bob, "add", ".")
g(bob, "commit", "-m", "fix: apply rounding everywhere")
changed = g(bob, "diff", "--name-only", "main...fix/rounding", says="the files this pull request changes").stdout.split()

text = bob.read(".github/CODEOWNERS")                           # the rules as committed on main
needed = set()
for path in changed:
    path_owners, path_line = team_rules.owners_for(path, text)
    needed.update(path_owners)
    print(f"    {path:<22} line {path_line}: {' '.join(path_owners) or '(nobody)'}")
print("reviewers this pull request needs:", sorted(needed))
g(bob, "push", "-u", "origin", "fix/rounding", says="publish the branch; it stays open, waiting for those reviews")
g(bob, "switch", "main", says="back to main")

# %% [markdown]
# **What to notice.** Several lines match the path, and only the last one counts: `infra/iam/role.tf` needs
# `@acme/security`, and `@acme/sre` is **not** required for it, although `/infra/` matches. If the security team
# should review *in addition to* the SRE team, both names must be on the `/infra/iam/` line. Both teams are then
# *asked* to review, but GitHub needs only one approval: with two owners on one line, an approval from either
# listed owner is enough (lesson B.5). To make the security approval necessary, keep `@acme/security` alone on
# that line. The reviewers of a
# pull request are the union over its changed files, and the changed files are a plain `git diff --name-only` with
# three dots. Because order decides everything, the general `*` line belongs at the top and the most specific
# lines at the bottom.

# %% [markdown]
# ## 7. A pre-commit hook that blocks a commit
#
# This teaching hook scans added text lines, not all file bytes. Binary content can pass it.
#
# A **hook** is a program Git runs at a fixed moment. The **pre-commit** hook runs after `git commit` is typed and
# before the commit is made; if it exits with a code other than 0, the commit does not happen. Hooks are files in
# `.git/hooks/`, they must be executable, and they are **not** copied by `git clone`: each person installs their
# own.
#
# Bob installs a small Python hook that reads the staged changes (`git diff --cached`) and refuses any added line
# that contains the pattern `SECRET_PATTERN`, a stand-in for an API key. The key below is fake.
#
# **Say it aloud:** "The pre-commit hook inspects what is staged. Exit code zero lets the commit through; anything
# else stops it."
#
# **Predict first:** after the hook refuses, is the file still staged? Is there a new commit in the log? Does
# Alice's clone have the hook?

# %%
SECRET_PATTERN = "FAKE-KEY-"                                                        # <- edit me: what the hook refuses
LEAKY_LINE = "API_KEY = 'FAKE-KEY-1234'\n"                                          # <- edit me: the line Bob tries to commit
SAFE_LINE = "API_KEY = os.environ['API_KEY']  # read at run time, never stored\n"   # <- edit me

PRE_COMMIT = f"""#!{sys.executable}
# Client-side pre-commit hook: refuse staged lines that look like a secret.
import subprocess, sys
staged = subprocess.run(["git", "diff", "--cached", "-U0"], capture_output=True, text=True).stdout
hits = [l for l in staged.splitlines() if l.startswith("+") and not l.startswith("+++") and {SECRET_PATTERN!r} in l]
if hits:
    print("pre-commit: refusing a staged secret:", hits[0][1:])
    sys.exit(1)
"""
hook = bob.git_dir / "hooks" / "pre-commit"
hook.write_text(PRE_COMMIT)
os.chmod(hook, 0o755)                                          # Git runs a hook only if it is executable
print("--- .git/hooks/pre-commit in Bob's clone (first line shortened):")
print("#!<this notebook's python>\n" + PRE_COMMIT.split("\n", 1)[1])
print("Bob has the hook:", hook.exists(), "  Alice has it:", (alice.git_dir / "hooks" / "pre-commit").exists(), "\n")

commits_before = q(bob, "rev-list", "--count", "main")
put(bob, "settings.py", LEAKY_LINE, mode="a")
g(bob, "add", "settings.py")
blocked = g(bob, "commit", "-m", "feat: add the API key", says="the hook runs first")
g(bob, "status", "--short", says="what state is Bob in?")
print("commits on main before and after the attempt:", commits_before, "and", q(bob, "rev-list", "--count", "main"), "\n")

put(bob, "settings.py", "import os\n" + bob.read("settings.py").replace(LEAKY_LINE, SAFE_LINE))
g(bob, "add", "settings.py")
g(bob, "commit", "-m", "feat: read the API key from the environment", says="the hook runs again and finds nothing")
g(bob, "push", "origin", "main")

# %% [markdown]
# **What to notice.** The first commit printed the hook's message and returned exit code 1; the number of commits
# did not change, and the file is still staged (`M` in the first column), waiting for Bob to fix it. The corrected
# version passes. Alice's clone has no such hook, and Bob himself can skip his with `git commit --no-verify`: a
# client-side hook is a helpful reminder, not a control. A rule that must hold for everyone has to be enforced on
# the server, where people cannot skip it. *Try it 2* shows both halves of that sentence.

# %% [markdown]
# ## 8. An annotated tag and a release note built from the log
#
# A **tag** is a fixed name for one commit, used for versions. An **annotated** tag (`git tag -a`) is a real
# object in the repository with its own author, date and message; a release should use one. Section 1 created
# `v0.1.0`. Everything committed to `main` since then is what the next release contains, and
# `git log v0.1.0..main` lists it.
#
# The commit messages in this notebook follow the **Conventional Commits** form `type: description` (`feat` for a
# new feature, `fix` for a bug fix, `docs`, `test`, `chore`). The lesson's `team_rules.py` parses that form, and
# from the types derives the next version number by **semantic versioning** (`MAJOR.MINOR.PATCH`): a breaking
# change raises MAJOR, a `feat` raises MINOR, a `fix` alone raises PATCH. A `BREAKING CHANGE:` footer
# also marks a breaking change; read full messages (`%B`), separated by NUL (`-z`), to keep that footer.
# The revised extraction is tested with synthetic messages; executing this revised cell with Git remains unverified.
#
# **Say it aloud:** "`git log v0.1.0..main` reads: the commits on main that the tag v0.1.0 does not reach."
#
# **Predict first:** the log since `v0.1.0` contains at least one `feat`. Which of the three numbers goes up? What
# type of object will `git cat-file -t` report for the new tag?

# %%
LAST_TAG = "v0.1.0"
HEADINGS = {"feat": "Features", "fix": "Fixes", "docs": "Documentation", "test": "Tests"}    # <- edit me

g(alice, "fetch", "origin")
g(alice, "merge", "--ff-only", "origin/main", says="Alice, who cuts the release, catches up")
log = q(alice, "log", "--no-merges", "--reverse", "-z", "--format=%h%x09%an%x09%B", f"{LAST_TAG}..main")
records = [record.split("\t", 2) for record in log.split("\0") if record.strip("\n")]
print(f"commits on main since {LAST_TAG} (merge commits left out), oldest first:")
print("\n".join("    " + "  ".join((short, author, message.splitlines()[0]))
                for short, author, message in records), "\n")

groups, conventional = {}, []
for short, author, message in records:
    subject = message.splitlines()[0]
    try:
        info = team_rules.parse_commit_message(message)
        conventional.append(message)
        heading, entry = HEADINGS.get(info["type"], "Other changes"), info["description"]
    except ValueError:                                          # a message that is not 'type: description'
        heading, entry = "Other changes", subject
    groups.setdefault(heading, []).append(f"- {entry} ({short}, {author})")

level = team_rules.bump_for(conventional) or "patch"
NEW_TAG = "v" + team_rules.bump(LAST_TAG, level)               # <- edit me: or choose the tag name yourself
print(f"largest change type -> {level} bump: {LAST_TAG} -> {NEW_TAG}\n")

note = f"Release {NEW_TAG}\n"
for heading in [*HEADINGS.values(), "Other changes"]:
    if heading in groups:
        note += f"\n{heading}\n" + "\n".join(groups[heading]) + "\n"
print("--- the release note ---")
print(note)

g(alice, "tag", "-a", NEW_TAG, "-m", note, says="create an annotated tag whose message is the release note")
g(alice, "cat-file", "-t", NEW_TAG, says="what type of object is the tag?")
g(alice, "cat-file", "-p", NEW_TAG, says="print the tag object")
print("id of the tag object :", q(alice, "rev-parse", "--short", NEW_TAG))
print("id of the commit it names:", q(alice, "rev-parse", "--short", NEW_TAG + "^{commit}"), "\n")
g(alice, "push", "origin", NEW_TAG, says="publish the tag")
g(bob, "fetch", "origin", "--tags", says="Bob receives it")
g(bob, "tag", "--sort=v:refname", "-n1", says="Bob's tags in version order, with the first line of each message")
g(bob, "describe", says="name the current commit by the nearest annotated tag")

# %% [markdown]
# **What to notice.** The release note was not written by hand: it is the log since the last tag, grouped by the
# type each message declared. That is the practical reason for a commit-message convention. The tag is an object of
# type `tag` with its own id, a `tagger` line, the date and the note; it *points to* the commit, whose id is
# different. Tags travel only when pushed or fetched explicitly. `git describe` answers "which version is this?"
# for any commit: the nearest annotated tag, then, if commits were added since, how many and the commit's short id.

# %% [markdown]
# ## Try it
#
# 1. **How many tests does bisect need?** For a history of 16 commits, plant the bug at every position from 2 to 16
#    and count the tests each search needs. Is the count the same everywhere? Compare with checking one by one.
# 2. **Skipping a hook.** Commit the leaky line with `git commit --no-verify`. Does the client hook stop it? Then
#    install the same check on the server as a `pre-receive` hook and push.
# 3. **Order in CODEOWNERS.** Move the `*` line from the top of the file to the bottom. Who must now review
#    `infra/iam/role.tf`?
# 4. **Lightweight or annotated?** Create a tag without `-a`. What type does `git cat-file -t` report for it? Does
#    plain `git describe` use it?
#
# Clean-up comes last, after the answers.

# %% [markdown]
# **Answer 1.** The count is nearly constant: the ceiling of log2 of the number of candidates, or one fewer for
# the positions the halving happens to reach early. Checking one by one from the oldest needs as many tests as the
# bug's position minus one. This follows the lesson's 🔬 Do block: one history, and the test is told through a
# small file which revision is the first bad one.

# %%
N_SWEEP = 16                                                   # <- edit me (32 takes a few seconds longer)

sweep = box.init("bisect-sweep")
identify(sweep, BOB)
for rev in range(1, N_SWEEP + 1):
    sweep.write("rev.txt", f"{rev}\n")
    q(sweep, "add", "rev.txt")
    q(sweep, "commit", "-q", "-m", f"Revision {rev}")
culprit_file = box.root / "culprit.txt"
sweep_check = box.root / "check_rev.py"
sweep_check.write_text("import sys\n"
                       "rev = int(open('rev.txt').read())\n"
                       f"sys.exit(1 if rev >= int(open({str(culprit_file)!r}).read()) else 0)\n")
ids = q(sweep, "rev-list", "--reverse", "HEAD").split()
counts, all_correct = [], True
for culprit in range(2, N_SWEEP + 1):
    culprit_file.write_text(str(culprit))
    q(sweep, "bisect", "start", ids[-1], ids[0])
    q(sweep, "bisect", "run", sys.executable, "-B", str(sweep_check))
    decisions = [l for l in q(sweep, "bisect", "log").splitlines() if l.startswith(("git bisect good", "git bisect bad"))]
    all_correct &= q(sweep, "rev-parse", "refs/bisect/bad") == ids[culprit - 1]
    q(sweep, "bisect", "reset")
    counts.append(len(decisions))

positions = list(range(2, N_SWEEP + 1))
bound = math.ceil(math.log2(N_SWEEP - 1))
print(f"{N_SWEEP} commits, bug planted at each of {len(positions)} positions; every search correct: {all_correct}")
print("tests per position:", dict(zip(positions, counts)))
print(f"min {min(counts)}, mean {sum(counts) / len(counts):.2f}, max {max(counts)};  ceil(log2({N_SWEEP - 1})) = {bound}")
print(f"one by one from the oldest: mean {sum(p - 1 for p in positions) / len(positions):.2f}, max {positions[-1] - 1}")

fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(positions, [p - 1 for p in positions], color="lightgray", label="checking one by one from the oldest")
ax.bar(positions, counts, color="tab:blue", label="git bisect")
ax.axhline(bound, color="tab:red", linestyle="--", label=f"ceil(log2({N_SWEEP - 1})) = {bound}")
ax.set_xlabel("position of the first bad commit"); ax.set_ylabel("tests needed")
ax.set_title(f"Finding one bad commit among {N_SWEEP}")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Answer 2.** `--no-verify` skips the client hook, so the commit is made. The server's `pre-receive` hook runs
# inside the server's repository when a push arrives, reads which commits are new, and refuses the whole push if
# a displayed text patch contains the pattern. Binary blobs can pass: this example searches `git show`
# text, not every blob’s bytes, and does not handle read failures. Bob cannot skip the server hook. Afterwards Bob throws his unpublished commit away with
# `git reset --hard origin/main`, which is safe here only because the commit was never accepted anywhere else.

# %%
PRE_RECEIVE = f"""#!{sys.executable}
# Server-side pre-receive hook: the same rule, applied to every pushed commit.
import subprocess, sys
for line in sys.stdin:                       # one line per updated ref: old-id new-id refname
    old, new, ref = line.split()
    span = new if set(old) == {{"0"}} else f"{{old}}..{{new}}"
    for commit in subprocess.run(["git", "rev-list", span], capture_output=True, text=True).stdout.split():
        if {SECRET_PATTERN!r} in subprocess.run(["git", "show", commit], capture_output=True, text=True).stdout:
            print(f"pre-receive: commit {{commit[:7]}} on {{ref}} contains a secret; push refused")
            sys.exit(1)
"""
server_hook = server.git_dir / "hooks" / "pre-receive"
server_hook.write_text(PRE_RECEIVE)
os.chmod(server_hook, 0o755)

put(bob, "settings.py", LEAKY_LINE, mode="a")
g(bob, "commit", "-a", "--no-verify", "-m", "feat: add the API key anyway", says="skip the client hook")
g(bob, "push", "origin", "main", says="the server runs its own check")
print("the server's main still ends with:", q(server, "log", "-1", "--format=%s", "main"), "\n")
g(bob, "reset", "--hard", "origin/main", says="drop the unpublished commit and its change")
print("Bob and the server agree on main again:", q(bob, "rev-parse", "main") == q(server, "rev-parse", "main"))
server_hook.unlink()

# %% [markdown]
# **Answer 3.** With `*` last, it is the last matching line for **every** path, so its owner must review
# everything and the specific lines above it never apply. A general rule placed at the bottom silently switches
# off the whole file.

# %%
lines = CODEOWNERS.splitlines()
star = [l for l in lines if l.split()[:1] == ["*"]]
reordered = "\n".join([l for l in lines if l not in star] + star) + "\n"
print(reordered)
for path in ["infra/iam/role.tf", "stats.py", "docs/usage.md"]:
    was, was_line = team_rules.owners_for(path, CODEOWNERS)
    now, now_line = team_rules.owners_for(path, reordered)
    print(f"{path:<20} before: line {was_line} {' '.join(was):<16} after: line {now_line} {' '.join(now)}")

# %% [markdown]
# **Answer 4.** A tag made without `-a` is **lightweight**: only a name for a commit, with no object, author, date
# or message of its own, so `cat-file -t` reports `commit`. To see the difference in `git describe`, Alice first
# adds one commit after the release and puts the lightweight tag there. Plain `git describe` considers annotated
# tags only, so it answers with the release tag, the number of commits since, and `g` plus the commit's short id.
# `git describe --tags` also accepts lightweight tags and answers with the new name.

# %%
put(alice, "README.md", "Nightly builds are tagged 'nightly'.\n", mode="a")
g(alice, "commit", "-am", "docs: mention the nightly tag", says="one commit after the release")
g(alice, "tag", "nightly", says="a lightweight tag on the current commit")
g(alice, "cat-file", "-t", "nightly", says="the type behind the lightweight tag")
g(alice, "cat-file", "-t", NEW_TAG, says="the type behind the annotated tag")
g(alice, "describe", says="annotated tags only")
g(alice, "describe", "--tags", says="lightweight tags allowed")
print("tag files in Alice's .git/refs/tags:", sorted(p.name for p in (alice.git_dir / "refs" / "tags").iterdir()))

# %% [markdown]
# ## Clean up, and proof that nothing outside the scratch directory was touched
#
# Every command above went through `SafeSandbox.run`, which recorded the folder it ran in and refuses any folder
# outside the scratch directory. This cell checks that record, shows that every remote is a folder inside the
# scratch directory, compares the fingerprints of your real Git settings files with the ones taken in the first
# cell, deletes the scratch directory and confirms it is gone.
#
# **Say it aloud:** "`box.remove()` deletes the scratch directory and everything in it: the server, both clones
# and their `.git` folders."

# %%
top = Path(os.path.realpath(box.root))
git_commands = [c for c in COMMANDS if c[1][:1] == ["git"]]
print("git commands run by this notebook        :", len(git_commands))
print("all of them inside the scratch directory :", all(w == top or top in w.parents for w, _ in COMMANDS))
print("any of them inside the tutorial repository:", any(w == ROOT.resolve() or ROOT.resolve() in w.parents for w, _ in COMMANDS))
print("repositories in the scratch directory     :",
      sorted(p.name for p in box.root.iterdir() if (p / ".git").exists() or (p / "HEAD").exists()))
for repo in (alice, bob):
    urls = {line.split()[1] for line in q(repo, "remote", "-v").splitlines()}
    print(f"remotes of {repo.path.name:<5}: {sorted(urls)}  (a folder on this disk, inside the scratch directory)")
print("remotes of the server:", q(server, "remote", "-v").splitlines())
after = fingerprint()
for name in BEFORE:
    print(f"{name:<30} unchanged (or still absent): {BEFORE[name] == after[name]}")
box.remove()
print("scratch directory removed:", not box.root.exists())
