# 06: Version Control (Git) — exercises and worked solutions

> [from docs] Exercise quotations: Anish Athalye, Jon Gjengset, Jose Javier Gonzalez Ortiz, MIT Missing Semester, 2020, CC BY-NC-SA 4.0. [Attribution and changes](../README.md#attribution-and-licence).

**Program additions:** every explanation, solution, limitation and run transcript below. The quotations retain original wording; only local link destinations change. Nested questions are kept together. Upstream Jekyll comments were not visible exercises and are excluded.

[Lecture](../lectures/06_version-control.md) · [Map](../MAP.md) · [Run conventions](../README.md#running-the-exercises-and-drills)

## Exercise 1

> 1. If you don't have any past experience with Git, either try reading the first
>    couple chapters of [Pro Git](https://git-scm.com/book/en/v2) or go through a
>    tutorial like [Learn Git Branching](https://learngitbranching.js.org/). As
>    you're working through it, relate Git commands to the data model.

**Program solution — solved.** Offline model: a blob stores file bytes, a tree maps names to objects, and a commit stores a tree plus parent IDs and metadata. A branch points to a commit and HEAD normally names the current branch. `add` updates the index; commit would save it. Inspect those layers in the existing upstream history.

[Runnable script](../solutions/06_version-control/06-01.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 06-01
```

Executed body:

```bash
git clone -q "$COURSE/assets/course-history.bundle" repo
cd repo
git cat-file -t HEAD
git cat-file -p HEAD | head -5
git ls-tree HEAD README.md
```

[run here] Captured stdout (exit 0):

```text
commit
tree d53a44f60cb9b6c8f6ee8b1ad3c183546e0ee174
parent 664a33289e294820ab371bb16115d25ff513d67e
parent 14c03df9d086e2dedcb3c97d651bb3f1d018ceed
author Anish Athalye <git@anish.io> 1790606330 -0700
committer GitHub <noreply@github.com> 1790606330 -0700
100644 blob 442093d8e5c3128426a6c410a29ed7ee38fa33e9	README.md
```

Captured stderr (kept separate):

```text
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint:
hint: 	git config --global init.defaultBranch <name>
hint:
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint:
hint: 	git branch -m <name>
```

## Exercise 2

> 1. Clone the [repository for the
> class website](https://github.com/missing-semester/missing-semester).
>     1. Explore the version history by visualizing it as a graph.
>     1. Who was the last person to modify `README.md`? (Hint: use `git log` with
>        an argument).
>     1. What was the commit message associated with the last modification to the
>        `collections:` line of `_config.yml`? (Hint: use `git blame` and `git
>        show`).

**Program solution — solved.** The bundle is a full offline clone of the fetched course repository. `log -- README.md` restricts history by path. `blame -L` finds the commit responsible for a line; `show` reads its message. A shallow clone would give misleading attribution at its boundary.

[Runnable script](../solutions/06_version-control/06-02.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 06-02
```

Executed body:

```bash
git clone -q "$COURSE/assets/course-history.bundle" repo
cd repo
git log --all --graph --decorate --oneline -8
git log -1 --format='%h %an: %s' -- README.md
hash=$(git blame -L '/collections:/,+1' -- _config.yml | awk '{print $1}')
git show -s --format='%h %s' "$hash"
```

[run here] Captured stdout (exit 0):

```text
*   80fd81c (HEAD -> master, origin/master, origin/HEAD) Merge pull request #406 from missing-semester-my/l10n-my
|\  
| * 14c03df ADD Burmese Translation URL: missing-semester-my.github.io
|/  
*   664a332 Merge branch 'ags-thomas/master'
|\  
| * e35b552 fix: os customization, tiling window management phrasing
|/  
*   7baa3e7 Merge branch 'ayrmoney/printvsreturn'
|\  
| * bd9d5d1 Fix code and align to lecture video
|/  
*   5a52b36 Merge branch 'Matte-Olivs/fix/markdown-syntax'
|\  
| * 04b8eed Add a missing word and fixed the markdown syntax
|/  
49f676c Anish Athalye: Tweak text about license
a88b4ea Redo lectures as a collection
```

Captured stderr (kept separate):

```text
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint:
hint: 	git config --global init.defaultBranch <name>
hint:
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint:
hint: 	git branch -m <name>
```

## Exercise 3

> 1. One common mistake when learning Git is to commit large files that should
>    not be managed by Git or adding sensitive information. Try adding a file to
>    a repository, making some commits and then deleting that file from history
>    (you may want to look at
>    [this](https://help.github.com/articles/removing-sensitive-data-from-a-repository/)).

**Program solution — limited (unverified portions below).** Deleting a working file or adding .gitignore does not erase historical blobs. History rewriting creates new commit identities and may leave old objects in clones, reflogs, forks or caches. A leaked credential must be revoked immediately; rewriting is not revocation. An offline reader procedure is supplied separately; this run only demonstrates that history retains content.

**Limitation (unverified):** Creating commits and rewriting history are excluded. See the supplied history-rewrite walkthrough; it was not executed.

[Runnable script](../solutions/06_version-control/06-03.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 06-03
```

Executed body:

```bash
git clone -q "$COURSE/assets/course-history.bundle" repo
cd repo
git show HEAD:README.md | head -3
printf 'Existing historical blob remains accessible by commit:path.
'
```

[run here] Captured stdout (exit 0):

```text
# The Missing Semester of Your CS Education

[![Build Status](https://github.com/missing-semester/missing-semester/actions/workflows/build.yml/badge.svg)](https://github.com/missing-semester/missing-semester/actions/workflows/build.yml) [![Links Status](https://github.com/missing-semester/missing-semester/actions/workflows/links.yml/badge.svg)](https://github.com/missing-semester/missing-semester/actions/workflows/links.yml)
Existing historical blob remains accessible by commit:path.
```

Captured stderr (kept separate):

```text
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint:
hint: 	git config --global init.defaultBranch <name>
hint:
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint:
hint: 	git branch -m <name>
```

## Exercise 4

> 1. Clone some repository from GitHub, and modify one of its existing files.
>    What happens when you do `git stash`? What do you see when running `git log
>    --all --oneline`? Run `git stash pop` to undo what you did with `git stash`.
>    In what scenario might this be useful?

**Program solution — limited (unverified portions below).** A stash normally saves tracked working/index changes in commit objects and restores a clean worktree. `stash pop` reapplies them and drops the entry only on success. This helps switch tasks; it is not a durable backup. To avoid creating stash commits here, the run exports a diff, restores the file, and reapplies the diff, demonstrating the same working-tree transition only.

**Limitation (unverified):** Actual `git stash`/`git stash pop` was not run because it creates commits. Reader commands and interpretation are in the explanation.

[Runnable script](../solutions/06_version-control/06-04.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 06-04
```

Executed body:

```bash
git clone -q "$COURSE/assets/course-history.bundle" repo
cd repo
printf '
Offline practice edit.
' >>README.md
git diff >../pending.patch
git restore README.md
git diff --stat
git apply ../pending.patch
git diff --stat
```

[run here] Captured stdout (exit 0):

```text
 README.md | 2 ++
 1 file changed, 2 insertions(+)
```

Captured stderr (kept separate):

```text
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint:
hint: 	git config --global init.defaultBranch <name>
hint:
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint:
hint: 	git branch -m <name>
```

## Exercise 5

> 1. Like many command line tools, Git provides a configuration file (or dotfile)
>    called `~/.gitconfig`. Create an alias in `~/.gitconfig` so that when you
>    run `git graph`, you get the output of `git log --all --graph --decorate
>    --oneline`. You can do this by directly
>    [editing](https://git-scm.com/docs/git-config#Documentation/git-config.txt-alias)
>    the `~/.gitconfig` file, or you can use the `git config` command to add the
>    alias. Information about git aliases can be found
>    [here](https://git-scm.com/book/en/v2/Git-Basics-Git-Aliases).

**Program solution — solved.** A Git alias expands inside Git; it differs from a Bash alias. The isolated HOME safely demonstrates a global config without changing personal settings.

[Runnable script](../solutions/06_version-control/06-05.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 06-05
```

Executed body:

```bash
git clone -q "$COURSE/assets/course-history.bundle" repo
cd repo
git config --global alias.graph 'log --all --graph --decorate --oneline'
git graph -4
```

[run here] Captured stdout (exit 0):

```text
*   80fd81c (HEAD -> master, origin/master, origin/HEAD) Merge pull request #406 from missing-semester-my/l10n-my
|\  
| * 14c03df ADD Burmese Translation URL: missing-semester-my.github.io
|/  
*   664a332 Merge branch 'ags-thomas/master'
|\  
| * e35b552 fix: os customization, tiling window management phrasing
|/  
```

Captured stderr (kept separate):

```text
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint:
hint: 	git config --global init.defaultBranch <name>
hint:
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint:
hint: 	git branch -m <name>
```

## Exercise 6

> 1. You can define global ignore patterns in` ~/.gitignore_global` after running
>    `git config --global core.excludesfile ~/.gitignore_global`. This sets the
>    location of the global ignore file that Git will use, but you still need to
>    manually create the file at that path. Set up your global gitignore file to
>    ignore OS-specific or editor-specific temporary files, like `.DS_Store`.

**Program solution — solved.** Global exclusions suit machine/editor debris; project exclusions belong in .gitignore. Neither prevents a force-add or removes tracked files. The isolated HOME contains the sample global file.

[Runnable script](../solutions/06_version-control/06-06.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 06-06
```

Executed body:

```bash
git clone -q "$COURSE/assets/course-history.bundle" repo
cd repo
printf '.DS_Store
*.swp
' >"$HOME/.gitignore_global"
git config --global core.excludesfile "$HOME/.gitignore_global"
touch .DS_Store
git check-ignore .DS_Store
```

[run here] Captured stdout (exit 0):

```text
.DS_Store
```

Captured stderr (kept separate):

```text
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint:
hint: 	git config --global init.defaultBranch <name>
hint:
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint:
hint: 	git branch -m <name>
```

## Exercise 7

> 1. Fork the [repository for the class
>    website](https://github.com/missing-semester/missing-semester), find a typo
>    or some other improvement you can make, and submit a pull request on GitHub
>    (you may want to look at [this](https://github.com/firstcontributions/first-contributions)).
>    Please only submit PRs that are useful (don't spam us, please!). If you
>    can't find an improvement to make, you can skip this exercise.

**Program solution — limited (unverified portions below).** A useful contribution starts with a reproducible problem and a minimal patch, then tests and a clear description. Upstream explicitly allows skipping when no real improvement is found; do not invent a typo or send a practice PR.

**Limitation (unverified):** No fork or PR was created; no upstream messages were sent.

[Runnable script](../solutions/06_version-control/06-07.sh). Inspect it first; the launcher creates a temporary work directory and HOME, then removes them. Variables `$COURSE` and `$PY` name the local course and Python interpreter.

[run here] From the repository root:

```bash
bash courses/missing_semester/solutions/run.sh 06-07
```

Executed body:

```bash
git clone -q "$COURSE/assets/course-history.bundle" repo
cd repo
git status --short
printf 'No justified upstream change identified; exercise skip option used.
'
```

[run here] Captured stdout (exit 0):

```text
No justified upstream change identified; exercise skip option used.
```

Captured stderr (kept separate):

```text
hint: Using 'master' as the name for the initial branch. This default branch name
hint: is subject to change. To configure the initial branch name to use in all
hint: of your new repositories, which will suppress this warning, call:
hint:
hint: 	git config --global init.defaultBranch <name>
hint:
hint: Names commonly chosen instead of 'master' are 'main', 'trunk' and
hint: 'development'. The just-created branch can be renamed via this command:
hint:
hint: 	git branch -m <name>
```

