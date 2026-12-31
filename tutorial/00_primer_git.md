# Day 0 primer: Git

> **Time:** ~90 min · **You need:** your x86 workstation (called “the laptop” here), a terminal, Git, this repository; GitHub account only for later publishing · **Deep dive:** Chapter 28b §28b.13 “Git for ML”, Chapter 50 §§50.2 and 50.6b, Chapter 51 §51.4. · notebook: [notebooks/nb00p_git.ipynb](../notebooks/nb00p_git.ipynb)

Git helps you inspect changes and recover saved versions. Today’s changes stay in `~/day0-git-demo`, a scratch repository in your home directory, outside the tutorial tree; the tutorial repo is inspected read-only. (A repository created *inside* another one is recorded by the outer one, when you `git add` it, as a pointer to one commit, a “gitlink”, not as its files ([from docs](https://git-scm.com/docs/gitsubmodules)), so practice repositories belong outside it.) You need no publishing account for this exercise.

A **repository**, often shortened to **repo**, is a collection of files plus Git's stored history. A **commit** records a named snapshot and information about its author, message and parent commits. A **branch** is a movable name pointing to a commit. These definitions are enough to begin; the guided exercise will turn them into objects you can inspect.

Read, practise, inspect. Check your working directory before every mutation.

**[run here]** means the laptop; catalogue commands run inside `~/day0-git-demo` unless stated otherwise. **[expected]** means not executed. `transcripts_p0b.json` (local/historical artifact omitted) preserves full outputs and exit statuses. Your commit identifiers will differ: creation time contributes to identity.

## 1. Mental model

> ```text
> working files ──git add──→ staging area ──git commit──→ saved snapshot
>                                                        ↑
>                                                     main
>                                                        ↑
>                                                     HEAD
> branch: another movable name pointing into the same history
> ```
>
> **One-sentence model:** Git stores snapshots and moves pointers to say which history you are working on.
>
> **Misconception:** “Saving a file in the editor saves it in Git history.” It changes the working file; you still need to stage and commit it.
>
> **One-command proof:** after the scratch exercise, list the filenames in the saved snapshot, independently of any unsaved edits.

**[run here; from any directory]**

```bash
git -C ~/day0-git-demo ls-tree --name-only HEAD
```

**[run here; observed output]**

```text
.gitignore
explanation.txt
local.txt
notes.txt
```

The **working tree** is the ordinary files you edit. The **staging area**, also called the **index**, is the proposed content of your next commit. `git add` copies the current version of a file into that proposal. Editing it again afterward does not automatically update the staged copy ([from docs](https://git-scm.com/docs/git-add)). `git commit` saves the staged content. A **pointer** is a name referring to an object; `HEAD` normally points to your current branch, and that branch points to the latest commit on its history.

A **parent** is a commit from which another continues. Normal commits have one parent; a merge can connect two. A **hash** identifies an object from its content. The short log strings abbreviate commit hashes; they are not sequential revision numbers.

Inspect working changes, stage what belongs together, inspect that selection, then commit it. Clean status means no pending tracked changes or ordinary untracked files; ignored files may remain.

## 2. The 20 things you will use every day

Read these entries before following section 3. Mutations belong only in the scratch repo. An **option** controls behavior; a **path** identifies a file. `--` separates options from filenames.

### 1. Ask what changed

`git status --short` reports file state. `??` means an untracked file: it exists but has not been added to Git ([from docs](https://git-scm.com/docs/git-status), “Short Format”).

**[run here]**

```bash
printf 'question: can I recover a file?\n' > notes.txt
git status --short
```

**[run here; observed output]**

```text
?? notes.txt
```

**Gotcha:** A file can be saved in the editor and still be untracked. Always check the repository directory before staging.

### 2. Choose the next snapshot

`git add notes.txt` stages that file; `git diff --cached --stat` summarizes the proposed commit. A **diff** is a comparison between versions.

**[run here]**

```bash
git add notes.txt && git diff --cached --stat
```

**[run here; observed output]**

```text
 notes.txt | 1 +
 1 file changed, 1 insertion(+)
```

**Gotcha:** Adding a file copies its current contents into the index. Later edits need another `git add` if they should be included.

### 3. Save a commit

`git commit -m` stores the staged snapshot with the supplied message. The scratch identity is configured in section 3.

**[run here]**

```bash
git commit -m 'Record the recovery question'
```

**[run here; observed output]**

```text
[main (root-commit) 2e85de4] Record the recovery question
 1 file changed, 1 insertion(+)
 create mode 100644 notes.txt
```

**Gotcha:** An ordinary commit includes staged changes, not every edited file. Read `git diff --cached` before saving.

### 4. Read the timeline

`git log --oneline` prints a short commit identifier and subject for each commit reachable from the current history.

**[run here]**

```bash
git log --oneline
```

**[run here; observed output]**

```text
7ea64d9 Ignore generated model weights
ccd454a Add a prediction to the notes
2e85de4 Record the recovery question
```

**Gotcha:** This is not every file saved on disk or every possible branch. Newest commits normally appear first.

### 5. Inspect unstaged edits

Plain `git diff -- notes.txt` compares the working file with its staged version ([from docs](https://git-scm.com/docs/git-diff)). Lines beginning `+` were added.

**[run here]**

```bash
printf 'prediction: snapshots preserve committed text\n' >> notes.txt
git diff -- notes.txt
```

**[run here; observed output]**

```text
diff --git a/notes.txt b/notes.txt
index 929477d..8ffec6c 100644
--- a/notes.txt
+++ b/notes.txt
@@ -1 +1,2 @@
 question: can I recover a file?
+prediction: snapshots preserve committed text
```

**Gotcha:** Once an edit is staged it disappears from plain `git diff`; inspect `git diff --cached` to see the staged change.

### 6. Inspect one saved change

`git show --stat HEAD` describes the current commit and summarizes its affected files. `HEAD` is the current history position.

**[run here]**

```bash
git show --stat HEAD
```

**[run here; observed output]**

```text
commit 7ea64d91e25d06bc2b0badd8549498fa86a007ef
Author: Day 0 learner <day0@example.invalid>
Date:   Tue Oct 6 14:03:30 2026 -0500

    Ignore generated model weights

 .gitignore | 2 ++
 1 file changed, 2 insertions(+)
```

**Gotcha:** A stat counts changed lines; it does not explain their meaning. Drop `--stat` when you need the actual patch.

### 7. Ignore generated weights

`.gitignore` contains patterns for files Git should leave out of ordinary untracked-file discovery. `check-ignore` proves the scratch pattern matches.

**[run here]**

```bash
printf 'weights/\n*.pt\n' > .gitignore
mkdir weights
printf 'demo only\n' > weights/toy.pt
git check-ignore weights/toy.pt
```

**[run here; observed output]**

```text
weights/toy.pt
```

**Gotcha:** Ignore rules do not remove files already tracked ([from docs](https://git-scm.com/docs/gitignore)), do not encrypt secrets, and do not configure rsync.

### 8. Create a branch

`git checkout -b explain-snapshot` creates a branch at the current commit and switches to it. The following commands save one explanatory file.

**[run here]**

```bash
git checkout -b explain-snapshot
printf 'A commit names a saved tree of files.\n' > explanation.txt
git add explanation.txt
git commit -m 'Explain the snapshot model'
```

**[run here; observed output]**

```text
Switched to a new branch 'explain-snapshot'
[explain-snapshot 89eafc6] Explain the snapshot model
 1 file changed, 1 insertion(+)
 create mode 100644 explanation.txt
```

**Gotcha:** Uncommitted changes do not become safely stored merely because you make a branch. Inspect status first.

### 9. Merge a completed branch

A **merge** combines histories. Switch back to main and merge the explanatory branch with an explicit message.

**[run here]**

```bash
git checkout main && git merge --no-ff explain-snapshot -m "Merge the snapshot explanation"
```

**[run here; observed output]**

```text
Switched to branch 'main'
Merge made by the 'ort' strategy.
 explanation.txt | 1 +
 1 file changed, 1 insertion(+)
 create mode 100644 explanation.txt
```

**Gotcha:** A merge conflict means Git needs your decision about overlapping edits. Do not choose a side blindly.

### 10. Put unfinished work aside

A **stash** temporarily stores changes so you can work with a cleaner tree. `stash pop` reapplies that saved work.

**[run here]**

```bash
printf 'unfinished thought\n' >> notes.txt
git stash push -m 'Day 0 unfinished note'
git stash pop
```

**[run here; observed output]**

```text
Saved working directory and index state On main: Day 0 unfinished note
On branch main
Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
  (use "git restore <file>..." to discard changes in working directory)
	modified:   notes.txt

no changes added to commit (use "git add" and/or "git commit -a")
Dropped refs/stash@{0} (e073193d097e7ba2c5af883201c20f8b6ac3769b)
```

**Gotcha:** Applying a stash can conflict; the stash then stays in the list ([from docs](https://git-scm.com/docs/git-stash)). It is temporary storage, not a substitute for understandable commits and backups.

### 11. Discard an unwanted file edit

`git restore -- notes.txt` restores the tracked working file from the index ([from docs](https://git-scm.com/docs/git-restore)). Here its staged version matches the last commit.

**[run here]**

```bash
printf 'unwanted edit\n' >> notes.txt
git restore -- notes.txt
cat notes.txt
```

**[run here; observed output]**

```text
question: can I recover a file?
prediction: snapshots preserve committed text
```

**Gotcha:** This throws away the unstaged edit in that file. Inspect the diff first; ordinary Git history did not save that edit.

### 12. Undo a saved mistake openly

`git revert --no-edit HEAD` creates a new commit that reverses the current commit. `--no-edit` accepts the generated message.

**[run here]**

```bash
git revert --no-edit HEAD && git status --short
```

**[run here; observed output]**

```text
[main f039c23] Revert "Record a deliberately wrong result"
 Date: Tue Oct 6 14:03:30 2026 -0500
 1 file changed, 1 deletion(-)
 delete mode 100644 mistake.txt
```

**Gotcha:** Use it on the intended commit, with a clean working tree. Reverting a merge requires extra parent decisions beyond this primer.

### 13. Rework an unpublished commit

`git reset --soft HEAD~1` moves the branch back one first-parent step while preserving the changes in the index and working tree ([from docs](https://git-scm.com/docs/git-reset)).

**[run here]**

```bash
printf 'A local message can be rewritten before sharing.\n' > local.txt
git add local.txt
git commit -m 'Temporary local message'
git reset --soft HEAD~1
git status --short
```

**[run here; observed output]**

```text
[main 39c7602] Temporary local message
 1 file changed, 1 insertion(+)
 create mode 100644 local.txt
A  local.txt
```

**Gotcha:** Use this only on your scratch or understood unpublished work. It rewrites the branch history; inspect and recommit the staged changes.

### 14. Inspect remotes

A **remote** is a named address for another Git repository. `remote -v` lists addresses; our scratch repo has none, so only the branch name is printed.

**[run here]**

```bash
git remote -v; git branch --show-current
```

**[run here; observed output]**

```text
main
```

**Gotcha:** An empty remote list is normal for a local exercise. The name `origin` is a convention, not a built-in destination.

### 15. Learn the GitHub login command

**GitHub** hosts repositories. `gh` is its command-line client. Inspecting `gh auth login --help` does not log in or expose a credential.

**[run here]**

```bash
gh auth login --help | head -12
```

**[run here; exact output excerpt]**

```text
Authenticate with a GitHub host.

The default authentication mode is a web-based browser flow. After completion, an
authentication token will be stored securely in the system credential store.
If a credential store is not found or there is an issue using it gh will fallback
to writing the token to a plain text file. See `gh auth status` for its
stored location.
```

**Gotcha:** Actual `gh auth login` is an interactive owner action. Review where it stores credentials; never paste tokens into a log.

### 16. Understand a push destination

`git push` sends commits to a configured remote. This measured scratch invocation fails because there is no destination.

**[run here]**

```bash
git push
```

**[run here; observed output]**

```text
fatal: No configured push destination.
Either specify the URL from the command-line or configure a remote repository using

    git remote add <name> <url>

and then push using the remote name

    git push <name>
```

**Gotcha:** Do not fix this exercise by adding the real project remote. Publishing belongs to your deliberately configured repository.

### 17. Understand an SSH key pair

An SSH key pair has a private key you protect and a public key you can register. This disposable example is made from the laptop repository root.

**[run here]**

```bash
test ! -e work/day0/day0-github-key && ssh-keygen -q -t ed25519 -N '' -C 'day0-demo-only' -f work/day0/day0-github-key && ssh-keygen -lf work/day0/day0-github-key.pub
```

**[run here; observed output]**

```text
256 SHA256:EXAMPLE_FINGERPRINT day0-demo-only (ED25519)
```

**Gotcha:** The empty passphrase is for the throwaway demonstration only. It was deleted; do not use it as a permanent GitHub credential.

### 18. Find the last editor of a line

`git blame notes.txt` annotates each line with the commit that last changed it ([from docs](https://git-scm.com/docs/git-blame)). It helps find the associated reasoning. In the output, the `^` before `2e85de4` marks a boundary commit: here, the first commit of the history.

**[run here]**

```bash
git blame notes.txt
```

**[run here; observed output]**

```text
^2e85de4 (Day 0 learner 2026-10-06 14:03:30 -0500 1) question: can I recover a file?
ccd454ac (Day 0 learner 2026-10-06 14:03:30 -0500 2) prediction: snapshots preserve committed text
```

**Gotcha:** The last editor is not necessarily the original author or the person responsible for a bug. Read the commit before drawing conclusions.

### 19. Read how a file evolved

`git log -1 -p -- notes.txt` shows the most recent relevant commit and its patch. `-p` means include the patch.

**[run here]**

```bash
git log -1 -p -- notes.txt
```

**[run here; observed output]**

```text
commit ccd454ac85654f01b8eead2189f11ff9dad1302a
Author: Day 0 learner <day0@example.invalid>
Date:   Tue Oct 6 14:03:30 2026 -0500

    Add a prediction to the notes

diff --git a/notes.txt b/notes.txt
index 929477d..8ffec6c 100644
--- a/notes.txt
+++ b/notes.txt
@@ -1 +1,2 @@
 question: can I recover a file?
+prediction: snapshots preserve committed text
```

**Gotcha:** Formatting or file moves can obscure the change you seek. Start with the nearby message and neighboring history.

### 20. Set an identity for this exercise

Repository-local configuration supplies the name and email used in scratch commits. The invalid example address is intentional.

**[run here]**

```bash
git config user.name 'Day 0 learner'
git config user.email 'day0@example.invalid'
git config core.hooksPath /dev/null
git config commit.gpgsign false
git config user.name
```

**[run here; observed output]**

```text
Day 0 learner
```

**Gotcha:** Do not set this fictional identity globally or reuse it for real work. Signing and hooks are disabled only in the scratch repo.

Entry 17 runs from `/home/learner/Research/file.transformer`. Its **fingerprint** identifies the public key without displaying private contents. Cleanup was measured:

**[run here]**

```bash
.venv/bin/python -c 'from pathlib import Path; [Path(p).unlink() for p in ("work/day0/day0-github-key", "work/day0/day0-github-key.pub")]; print("demonstration key pair removed")'
```

**[run here; observed output]**

```text
demonstration key pair removed
```

For GitHub SSH, use a passphrase-protected key you control. A **passphrase** protects the private key on disk. Inspect existing public-key filenames before creating one. Register only `.pub` contents using [GitHub’s key guide](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account). Git’s name/email label commits; they do not authenticate you.

**[expected; account login, key registration and publishing unverified]** In a repository you intend to publish, run `gh auth login` and follow its browser prompts, inspect `git remote -v`, and then use `git push -u origin main` if `origin` really names your destination and `main` is your chosen branch. `-u` sets the branch's upstream association for later pushes and pulls ([from docs](https://git-scm.com/docs/git-push)). A remote can use HTTPS or SSH. The [GitHub CLI login reference](https://cli.github.com/manual/gh_auth_login) explains the authentication flow and credential storage. This primer executed help and a no-destination failure; it did not authenticate or publish.

## 3. Do it now: thirty minutes of recoverable history

Finish with a clean scratch repo containing the merged explanation and a visible correction of a committed mistake. Then read the real tutorial history.

**Minutes 0–5: make the practice repository.** Make it in your home directory, outside the tutorial tree, so the tutorial repository never records it. Check first that `~/day0-git-demo` does not already exist (`ls -d ~/day0-git-demo` should fail with “No such file or directory”). If it does exist from an earlier attempt, choose another unused name such as `~/day0-git-demo-2` and substitute it consistently. Do not initialize Git over an existing directory or delete one you have not inspected.

**[run here]**

```bash
mkdir -p ~/day0-git-demo
cd ~/day0-git-demo
git init -b main
```

**[expected; the author's run used an earlier in-tree path and printed the same line for it]**

```text
Initialized empty Git repository in /home/<you>/day0-git-demo/.git/
```

Run entry 20 inside the scratch repo. Without `--global`, `git config` writes locally under `.git`, Git’s internal store. A **hook** is a script triggered by a Git event; disabling hooks and signing avoids unrelated scripts or key prompts during practice. Neither setting changes the real repo.

**Minutes 5–12: make three initial commits.** Run entries 1–3, inspecting `git diff --cached` before committing. “Record the recovery question” describes the resulting change. Prefer such messages to “stuff” or a description of how long you worked.

Now run entry 5 to append the prediction and view its diff. The file has changed in the working tree, while the first snapshot remains recoverable. Save the second commit:

**[run here]**

```bash
git add notes.txt && git commit -m 'Add a prediction to the notes'
```

**[run here; observed output]**

```text
[main ccd454a] Add a prediction to the notes
 1 file changed, 1 insertion(+)
```

Run entry 7 to create the ignore file and a fake weight file. **Weights** are the numeric parameters learned during model training; real weight files can be large. This demonstration file is just text, not a usable model. Run `git status --short`: the ignore file needs staging, while the generated weight is ignored. Save the third initial commit:

**[run here]**

```bash
git add .gitignore && git commit -m 'Ignore generated model weights'
```

**[run here; observed output]**

```text
[main 7ea64d9] Ignore generated model weights
 1 file changed, 2 insertions(+)
 create mode 100644 .gitignore
```

Your three initial commits separately record the question, prediction and ignore policy. Read entries 4 and 6 and match each message to its change. `.gitignore` belongs in history; the fake weight stays on disk outside it.

**Minutes 12–18: branch and merge.** Run entries 8–9. The branch starts at main’s snapshot, then advances with the explanation commit. It does not copy your directory. `--no-ff` requests a merge commit. A **fast-forward** instead moves a branch to a descendant without a new combined snapshot ([from docs](https://git-scm.com/docs/git-merge)).

Our new-file merge avoids overlapping edits. A real conflict marks affected files in status and inserts conflict markers. Read both meanings, edit the desired result, remove markers, stage it and complete the merge. To cancel an unfinished merge deliberately, inspect status before `git merge --abort`. Resolution and abort are **(unverified)** here; go deeper in Chapter 51 §51.4.

**Minutes 18–25: practise recovery.** Run entry 11 to discard an unstaged mistake. For a staged mistake, `git restore --staged -- filename` unstages it while retaining the working edit. Inspect before discarding content.

Run entry 10 to stash the unfinished note and bring it back. Its output shows the reapplied edit is still an edit, not a commit. Now clear only that scratch edit with the measured command:

**[run here]**

```bash
git restore -- notes.txt && git status --short
```

**[run here; observed output]**

```text

```

Next make the deliberate committed mistake:

**[run here]**

```bash
printf 'wrong result\n' > mistake.txt
git add mistake.txt
git commit -m 'Record a deliberately wrong result'
```

**[run here; observed output]**

```text
[main f2ee3db] Record a deliberately wrong result
 1 file changed, 1 insertion(+)
 create mode 100644 mistake.txt
```

Run entry 12. `git revert` records a new correction instead of making the mistake disappear from the timeline. That is useful when another person may already have the mistaken commit. The [Git revert reference](https://git-scm.com/docs/git-revert) describes this recorded reversal. Both the error and correction remain inspectable, which is often the honest research history you want.

Finally run entry 13, then inspect `git diff --cached`. A soft reset has moved the branch back but kept `local.txt` staged. Complete the correction to its message:

**[run here]**

```bash
git commit -m 'Document local message revision'
```

**[run here; observed output]**

```text
[main 2e72feb] Document local message revision
 1 file changed, 1 insertion(+)
 create mode 100644 local.txt
```

Soft reset rewrites an unpublished branch; revert records an inverse change; restore discards selected working edits. Choose according to the state you intend to change. A scratch success does not justify rewriting a shared branch.

**Minutes 25–30: verify, then read real history.** `git status --short` should be empty. Run the mental-model proof: `explanation.txt` is tracked and `mistake.txt` absent. Entries 18–19 trace the prediction to its commit; the ignored fake weight remains outside the snapshot.

Return to `/home/learner/Research/file.transformer`. These are the requested real-repository inspections, measured during authoring:

**[run here]**

```bash
git log --oneline | head
```

**[run here; exact output excerpt]**

```text
44af2e4 Linux mastery course (00_linux_mastery.md); primers/courses mine prereq/ (file.oai); launcher
7095872 Bash fluency course (00_bash_fluency.md) replaces the bash primer; p0e is the Python-language primer
5dea018 Day 0 primers: CUDA, NVIDIA ecosystem, internet, Linux systems programming
80eb673 Day 0 primers: math, graphing, bash scripting, Python language, C
c9615fe Day 0 primers (Linux/bash, Python/uv, git, Docker/Compose, GPU quick-start) + whole-program cheat sheet: prompts and numbering
```

**[run here]**

```bash
git show --stat HEAD
```

**[run here; exact output excerpt]**

```text

 AUTHORING.md                      |  2 +-
 runs/codex_bash_prompt.md         |  4 ++++
 runs/codex_ch38_prompt.md         |  1 +
 runs/codex_cheat_prompt.md        |  1 +
 runs/codex_integration2_prompt.md |  1 +
 runs/codex_launch.sh              |  3 ++-
 runs/codex_linux_prompt.md        | 29 +++++++++++++++++++++++++++++
 runs/codex_p0a_prompt.md          |  4 ++++
 runs/codex_p0d_prompt.md          |  4 ++++
 runs/codex_p0e_prompt.md          |  4 ++++
 runs/codex_p0f_prompt.md          |  4 ++++
 runs/codex_p0g_prompt.md          |  4 ++++
 runs/codex_p0h_prompt.md          |  4 ++++
 13 files changed, 63 insertions(+), 2 deletions(-)
```

**[run here]**

```bash
git diff HEAD~1 --stat
```

**[run here; exact output excerpt]**

```text
 AUTHORING.md                                      |  2 +-
 runs/codex_bash_prompt.md                         |  4 +
 runs/codex_ch38_prompt.md                         |  1 +
 runs/codex_cheat_prompt.md                        |  1 +
 runs/codex_integration2_prompt.md                 |  1 +
 runs/codex_launch.sh                              |  3 +-
 runs/codex_linux_prompt.md                        | 29 +++++++
 runs/codex_p0a_prompt.md                          |  4 +
```

The last two blocks are explicitly excerpts; the complete output is in the transcript file. `git diff HEAD~1 --stat` compares the previous commit with the **current working tree**, so it includes uncommitted changes too. During authoring, other tutorial edits existed, and the full stat included them. To compare two saved snapshots, use `git diff HEAD~1 HEAD --stat` instead. The `~1` spelling follows one first-parent link ([from docs](https://git-scm.com/docs/gitrevisions)). It needs an earlier commit; a brand-new repository may not have one.

### This repository's everyday workflow

The laptop is the Git repository you commit in. The Spark's `~/file.transformer` is an rsync mirror for execution. **rsync** synchronizes selected filesystem contents; it does not create commits. Mirror source when a chapter calls for it and exclude `.venv` so the target keeps its native environment. This primer performs no synchronization. Chapter 28b §28b.13 distinguishes Git's ignore rules from transfer exclusions, and Chapter 29 explains the Spark environment.

After each chapter, inspect status and diff, run the relevant checks, stage explicit paths, inspect the staged diff, then commit. Avoid `git add .` amid unrelated edits or generated files. Save coherent source, tests and documentation together; keep models and credentials out.

A commit identifies source; it cannot recover missing data or describe the runtime environment. Preserve commands, versions, inputs and raw measurements in run directories. Put as a research question: given a number in a log, can you say exactly which code produced it? The evidence that answers it is a commit hash recorded beside the measurement; what it rules out is the silent drift between the code you ran and the code you later read. Section 4 uses the history itself as data, and records `HEAD` for that reason. Chapter 50 §50.2 connects that evidence to reproducible public work.

## 4. Practise the research loop

### 🔬 Do: count commits per day, then per hour

**Question.** This repository's history is a record of how the tutorial was built. Are its commits spread evenly over the hours of the day, or concentrated in some hours by more than chance would produce?

**Research move: compare a count with its chance fluctuation.** A count of events has noise even when nothing interesting is going on. For counts of independent events, the typical chance fluctuation is about the square root of the expected count (the Poisson rule of thumb): if you expect 16 commits in an hour, 12 or 20 is unremarkable. A concentration claim needs a count well outside that.

**Hypothesis and prediction (write both in your log before running).** Predict how many distinct dates the history spans, and predict yes/no: "the busiest hour holds more commits than the even-spread expectation plus three times its square root (z > 3)."

**Design.** The unit is one commit reachable from your current `HEAD`. The grouping variable is the hour of the commit's recorded date. The comparison (the "null" model) is an even spread over the hours that have any commits. Measured twice, under two definitions of "when": the **author date** (when the change was first written, `%ad`) and the **committer date** (when it was last rewritten, for example by a rebase, `%cd`); both placeholders follow `--date=` ([from docs](https://git-scm.com/docs/git-log), “PRETTY FORMATS”). If the two definitions disagree, the result depends on a choice you made, and you must report both.

**Metric.** The busiest hour's count, the even-spread expectation, and `z = (count − expectation) / √expectation`.

**Variance source (the error bar).** The Poisson fluctuation `√expectation`, and the range of the result across the two date definitions. One honest correction: you pick the *busiest* hour after looking, and the largest of nine chance counts typically sits 1.5–2 fluctuations above the mean. That is why the threshold is z > 3, not z > 2.

**Command [run here]** (from the laptop repository root; a fraction of a second):

```bash
mkdir -p work/day0/git
{ git rev-parse --short HEAD
  git log --date=short --format=%ad | sort | uniq -c
  for field in ad cd; do
    git log --date=format:%H --format=%$field | .venv/bin/python -c '
import collections, math, sys
c = collections.Counter(line.strip() for line in sys.stdin)
n = sum(c.values()); hour, k = c.most_common(1)[0]; e = n / len(c)
print(f"date=%{sys.argv[1]} commits={n} active_hours={len(c)} busiest_hour={hour} count={k} "
      f"even_expectation={e:.1f} noise_sqrt={math.sqrt(e):.1f} z={(k - e) / math.sqrt(e):.1f}")' "$field"
  done
} | tee work/day0/git/commit_hours.txt
```

A **pipeline** passes one command's printed output to the next. Here Git prints each reachable commit's date or hour, `sort | uniq -c` counts equal dates, and the short Python program counts hours and computes `z`. These are dates recorded in the commits, not measurements of time spent working, and merge commits also count.

| Date definition | Commits | Active hours | Busiest hour (count) | Expectation ± √ | z |
|---|---|---|---|---|---|
| author `%ad` | | | | | |
| committer `%cd` | | | | | |

<details><summary>Author's reference outputs (open after you have written your prediction and run yours)</summary>

The per-day count when this primer was first written **[run here; observed output]**:

```text
     39 2026-10-06
```

The full command later the same day, at `HEAD` `f3667aa` **[run here]**:

```text
f3667aa
    123 2026-10-06
date=%ad commits=123 active_hours=9 busiest_hour=13 count=28 even_expectation=13.7 noise_sqrt=3.7 z=3.9
date=%cd commits=123 active_hours=9 busiest_hour=13 count=28 even_expectation=13.7 noise_sqrt=3.7 z=3.9
```

The history grew from 39 to 123 commits between the two runs: a repository is a moving target, which is why your log records `HEAD`. Both date definitions agree (no commit was rewritten), and 28 commits in the 13:00 hour is z = 3.9 above an even spread, past the z > 3 threshold. Your numbers will differ.

</details>

**Analysis questions.** Did the two date definitions agree? If not, which commits were rewritten? Is your busiest hour past z > 3, or only past the z ≈ 2 that picking the maximum produces by chance? What does "even spread over *active* hours" assume that might be wrong (for example, that every active hour was a working hour)?

**What would change your mind.** z below 3 means "concentrated" is not supported: the busiest hour is what chance alone often produces. A disagreement between author and committer dates means the answer depends on the definition, and the claim must name which one it uses.

**What this does not show.** When the tutorial was written in any deeper sense, how much work a commit contains, or productivity. All commits on one date can come from imported history or batch committing. Revise the observation if another checkout differs. Scratch commits belong to their own independent repository; record the real `HEAD` with your counts.

### 📓 Act: the researcher's log

Append an entry to your one Day 0 log, `work/day0/log.md` (create the parent directory if needed), in the [research log format](../code/research/research_log_template.md). Replace every blank with your own evidence.

```text
### Day 0: Git, commits per hour
Date (with timezone), inspected HEAD:
Question: are this history's commits concentrated in some hours beyond chance (z > 3)?
Prediction (written before running): distinct dates ____ ; busiest hour z > 3: yes / no
Result: dates ____ ; busiest hour ____ with ____ commits; expectation ____ ± ____ ; z ____ (author) / ____ (committer); raw: work/day0/git/commit_hours.txt
Surprise:
Prediction score (hit = both parts right; near = one right; miss = neither): ____
Next (one history question, e.g. the same test by weekday once the history spans weeks):
Critique and my response:
```

**Score the prediction** against what you wrote before running, not against what you now think was obvious.

**Open questions** (one line each):

1. What does a commit history *not* record about how research was done (failed runs, abandoned branches)? [Chapter 36](36_experiments_one_gpu_to_many.md) designs run directories that record what Git does not.
2. How would you tie a measurement to the exact code that produced it? Chapter 36 §36.1–36.5 uses the commit hash as part of every run's identity.
3. Is "z > 3 after choosing the maximum" a fair rule, or should the threshold depend on how many hours you looked at? [Chapter 63's section on multiple comparisons](63_evaluating_research_claims.md#multiple-comparisons-the-family-belongs-in-the-protocol) answers exactly this.

**Submit for critique.** Render the prompt, replace its `TASK:` line with the Day 0 variant from [critique_prompt.md](../code/research/critique_prompt.md), and ask for a review against [rubric.md](../code/research/rubric.md) dimensions 1 and 5:

```bash
.venv/bin/python code/research/render_template.py code/research/critique_prompt.md \
  LOG_ENTRY="$(sed -n '/^### Day 0: Git/,$p' work/day0/log.md)" ABSTRACT=none RESULTS=none \
  RAW=work/day0/git/commit_hours.txt > work/day0/git_critique_prompt.txt
```

Record the critique and a three-line response (agree / disagree with evidence / next step) in the entry. The minimal form prepares you for [`MENTOR.md`](../MENTOR.md); later chapter logs add an abstract and a results table.

**Done when** this prints `ok` (it fails on a fresh clone):

```bash
test -s work/day0/git/commit_hours.txt && test -s work/day0/git_critique_prompt.txt \
  && sed -n '/^### Day 0: Git/,/^### /p' work/day0/log.md | grep -Eq '^Prediction score[^:]*: *(hit|near|miss)' && echo ok
```

## 5. When it breaks

Stop before trying a second undo command. `status`, the relevant diff, and the recent log usually tell you which of Git's three states (working tree, index, last commit) needs attention.

| Symptom | Likely cause | First action |
|---|---|---|
| `not a git repository` | Wrong working directory | Use `pwd`; return to the intended laptop repo or scratch directory. |
| `Author identity unknown` | No name/email configured | Configure them locally in the intended repo; use a real identity for real work. |
| Commit says nothing to commit | No staged change | Read status, then inspect working and staged diffs; add only the intended path. |
| Changed lines vanish from plain diff | Changes are staged | Inspect `git diff --cached`, which compares index to HEAD. |
| Ignored weight still appears tracked | Ignore rule added after tracking | Inspect `git ls-files -- path`; plan untracking deliberately rather than deleting data. |
| Merge reports conflicts | Histories overlap incompatibly | Read status and both edits; resolve meaning, stage files, complete or deliberately abort. |
| Push has no configured destination | No remote or upstream | Inspect `git remote -v`; configure only your intended publishing repo. |
| SSH says `Permission denied (publickey)` | Key/account/remote mismatch | Verify remote URL and public-key registration; never print the private key. |

## 6. Go deeper

| Need | Chapter pointer | What it adds |
|---|---|---|
| Research history, recovery, the GitHub CLI and CI | [Git and GitHub for research](00_git_and_github_for_research.md) | The full three-week course after this 90-minute primer. |
| Git, large weights and mirror policy | [Chapter 28b §28b.13, Git for ML](28b_spark_workstation_setup.md) (portable overview) | Ignore policy, storage choices and operational safety. |
| Reproducible repository layout | [Chapter 50 §50.2](50_producing_public_work.md#502-the-repository-standard-make-the-evidence-executable) | Connect commits to commands, environments and evidence. |
| Coherent engineering changes | [Chapter 50 §50.6b](50_producing_public_work.md#506b-engineering-practice-for-research-code) | Tests, refactoring and usable research artifacts. |
| Branches, reviews and contribution mechanics | [Chapter 51 §51.4](51_contributing_to_open_source.md#514-the-mechanics-make-the-work-reproducible-and-reviewable) | Forks, upstream policy, rebasing and reviewer communication. |

## 7. ✅ Check yourself

1. **What is the difference between saving, staging and committing?** Saving changes a working file; staging selects its content for the next snapshot; committing stores that staged snapshot in history.
2. **What does a branch contain?** A name pointing to a commit. Its reachable history determines its snapshots; creating the branch does not duplicate your whole project directory.
3. **Which undo should preserve a public record of a mistake?** `git revert` creates a new inverse commit. `restore` discards selected working edits; `reset --soft` moves the branch and keeps changes staged.
4. **Does `.gitignore` protect a secret or exclude it from rsync?** No. It affects Git's untracked-file handling. Do not store secrets in tracked files; transfer rules are separate.
5. **Where do you commit after a tutorial chapter?** On the laptop's authoritative repo, after inspecting changes and relevant checks. The Spark mirror is where you execute the selected source with its own environment.

## Sources

Accessed 2026-12-08. `git help <command>` opens the same reference pages offline; this pass replayed sections 2 and 3 with Git 2.47.3 in a throwaway repository.

**Primary sources**

1. *Git reference manual*, the Git project, <https://git-scm.com/docs>: [git-add](https://git-scm.com/docs/git-add) (section 1, entry 2), [git-status](https://git-scm.com/docs/git-status) (entries 1 and 13), [git-diff](https://git-scm.com/docs/git-diff) (entries 2 and 5, “Minutes 25–30”), [gitignore](https://git-scm.com/docs/gitignore) (entry 7), [git-merge](https://git-scm.com/docs/git-merge) (entry 9, “Minutes 12–18”), [git-stash](https://git-scm.com/docs/git-stash) (entry 10), [git-restore](https://git-scm.com/docs/git-restore) (entry 11, “Minutes 18–25”), [git-revert](https://git-scm.com/docs/git-revert) (entry 12), [git-reset](https://git-scm.com/docs/git-reset) (entry 13), [git-push](https://git-scm.com/docs/git-push) (entry 16), [git-blame](https://git-scm.com/docs/git-blame) (entry 18), [git-log](https://git-scm.com/docs/git-log) (entries 4 and 19, section 4), [gitrevisions](https://git-scm.com/docs/gitrevisions) (`HEAD~1`), [gitsubmodules](https://git-scm.com/docs/gitsubmodules) (the gitlink note in the introduction).
2. *gh auth login*, GitHub CLI manual, <https://cli.github.com/manual/gh_auth_login> (entry 15).
3. *Adding a new SSH key to your GitHub account*, GitHub Docs, <https://docs.github.com/en/authentication/connecting-to-github-with-ssh/adding-a-new-ssh-key-to-your-github-account> (entry 17).

**Secondary sources to expand with**

- Scott Chacon and Ben Straub, *Pro Git*, 2nd edition (free at git-scm.com/book): chapters 2, 3 and 7 cover every entry in section 2.
- *The Missing Semester of Your CS Education* (MIT), “Version Control (Git)” lecture: the object model behind the mental model.
- Any introductory statistics text on the Poisson distribution, for the `√expectation` rule in section 4.

**Unverified claims**

- “the largest of nine chance counts typically sits 1.5–2 fluctuations above the mean” (section 4): a 20,000-trial simulation with nine standard normal draws in this pass gave a mean maximum of 1.49; no published source was opened (unverified).
- The `ssh-keygen` command in entry 17 was not replayed in this pass; its flags (`-q`, `-t ed25519`, `-N`, `-C`, `-f`, `-l`) match the local `man ssh-keygen`.

Next: [Day 0 primer: your GPU in 90 minutes →](00_primer_gpu_quickstart.md) (required chain: Linux/bash → Python/uv → Git → **GPU** → Chapter 0).
