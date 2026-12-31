# Day 0 course: Git and GitHub for research

> **Level:** 101 → 301. Assumes the [90-minute Git primer](00_primer_git.md) and basic terminal fluency.
> **Goal:** inspect and repair research history, recover experiments, use GitHub through `gh`, and connect a published result to the exact source and evidence that produced it.
> **Code:** [Git course tools](../code/day0/git/): `drills.sh`, `repo_audit.py`, `gh_drill.sh`, `experiment.py`, `tests.yml`, and `test_git_course.py`.
> **Time:** approximately 20–25 hours over three weeks: 8 hours for Git internals and recovery, 7 hours for GitHub, 7 hours for research workflows and the final experiment.

On 2026-10-07 this program first reached GitHub. Before that push, an inspection found a 498 MB weights file that a job had committed. Deleting its visible working file did not remove its historical bytes. The repair backed up the repository with a Git bundle, rewrote 174 commits, removed backup references, expired reflogs, repacked the database, and checked object integrity. The reported pack shrank from 594 MB to 159 MB. Only then did `gh repo create file.transformer --private --source=. --remote=origin --push` publish it.

Those figures are the supplied historical case record, **not a new measurement in this course**. The exact historical command output was not independently recovered here, so its transcript is **(unverified)**. Our new evidence consists of a read-only audit of the current repository, executable repairs in disposable repositories, a three-repeat size experiment, and observed CLI help. Keeping that distinction is part of learning research Git. A plausible reconstruction must never become a fabricated terminal receipt.

The question that prompted this course was whether the Git lesson covered those commands and scenarios, including the GitHub CLI. The primer did not. Its twenty items remain your introduction; this course extends them instead of repeating the sequence. Return to the [primer](00_primer_git.md) for your first status, diff, staging, commit, branch, merge, remote, and push exercises. Use [Bash fluency](00_bash_fluency.md) when quoting and pipelines are unfamiliar, and [Linux mastery](00_linux_mastery.md) when files, processes, permissions, or disk measurements need explanation. For contribution judgment and review etiquette, continue into [Chapter 51 §51.4](51_contributing_to_open_source.md#514-the-mechanics-make-the-work-reproducible-and-reviewable).

## How to work through the course

Read each mental model before typing. Predict which objects, names, and files will change. Run the matching drill, inspect its check, then repeat without reading the implementation. A PASS line is evidence that a particular invariant held in the fixture. It is not evidence that you could recover an arbitrary repository without understanding its history. Your final practice is explaining why the check is sufficient and what it leaves out.

**[run here]** identifies actual laptop execution. Command receipts appear below and in the command notebook near the end. A silent command has an exit status rather than invented output. Hashes and temporary directories vary between runs. **[from docs]** identifies behavior sourced from official documentation; an adjacent **(unverified)** means the operation itself was not performed. **[run on the Spark]** is reserved for actual Spark execution; no Spark commands were run for this course. Remote-machine examples are explicitly documentation recipes, not Spark receipts.

Every Git mutation in these exercises belongs to a newly allocated repository under `/tmp` or `work/day0/git/`. The wrapper defaults to temporary repositories and never commits in the tutorial checkout. Never run the historical cleanup directly in this checkout as an exercise. Do not push to this checkout's `origin`. Commands naming the tutorial repository in the audit section are read-only. Scratch repositories inside a parent worktree are still dangerous to stage accidentally: inspect the parent diff and never use a broad add of `work/day0/git/`.

Reader work goes in `work/day0/git.md` and supporting files under `work/day0/`. Author receipts live separately in the evidence directory (local/historical artifact omitted). Do not substitute those receipts for your predictions. Use a fresh experiment output directory for each attempt; the program refuses to overwrite an earlier prediction.

Remote practice has a stricter boundary. Its only permitted repository name is `learner/day0-git-drill-<date>`. The first authoring run had no `delete_repo` scope and used the permitted help-only fallback; the same day, after `gh auth refresh -h github.com -s delete_repo`, the live lifecycle ran once **[run here]**: it created the private throwaway repository, exercised issue, draft pull request, squash merge, secret, tag and release, deleted the repository, and recorded the failed view and the API 404 as deletion proof. Gists and forks stayed help-only by design. The lifecycle section pastes that run; its full transcript is gh_live.txt (local/historical artifact omitted).

The three weeks are deliberately uneven. Spend the first week moving slowly through object inspection and recovery: these concepts make the later commands legible. In week two, separate local Git operations from GitHub API operations every time you name a command. In week three, work backward from a claimed result to its code, configuration, data revision, machine, and evidence folder. Reserve time to redo one failed drill from memory rather than adding another topic.

## Week 1 — Git beyond the primer: a repository that holds research

### 1.1 Objects: the database beneath your files

> **Mental model**
>
> Git stores immutable objects and changes names that point at them. A checkout is a view of one snapshot, not the complete repository.

A **blob** stores file content. It does not store its filename. A **tree** records names, modes, and object identifiers for a directory. A **commit** points at a root tree and records parent identifiers, author and committer information, timestamps, and a message. A **ref**, short for reference, is a name pointing at an object. Branch references usually point at commits. Annotated tags introduce another object containing a target, message, and metadata. An object identifier is a content-derived name; changing the serialized object changes that name.

The simplest useful example is two files containing identical bytes. The files can have different names and share the same blob identifier, because their names live in the tree. Rename a file without changing its content and Git can reuse the blob. Change a parent commit while retaining exactly the same files and you can obtain a new commit identifier with the same tree identifier. This distinction explains much of rewriting: identical visible source does not imply identical historical identity.

The **index**, also called the staging area, is the proposed next snapshot. It can differ from both the previous commit and the working files. In drill 1, the committed file contains `base`, the staged file contains `staged`, and the working file contains `working`. Asking to display `HEAD:data`, `:data`, and the filesystem file gives three different answers. A commit records the index, not every file you can currently see in your editor. This is why adding a file, editing it again, and committing does not necessarily save the last edit.

Read the actual commit with `git cat-file -p HEAD`; its `tree` and `parent` lines are links in the object graph. Then inspect the tree with `git cat-file -p HEAD^{tree}`. A tree entry with mode `100644` is an ordinary nonexecutable file; executable files have a different mode. Symlinks store their link text. A submodule entry records a commit in a different repository, not the nested repository's complete files. This matters when accidentally adding scratch repositories under a research tree.

**[run here]** The first drill verifies the three object types and independent index contents:

```bash
bash code/day0/git/drills.sh 1
```

```text
PASS 01 objects and index
```

To make this more than vocabulary, draw a commit pointing to a tree with two names pointing to one blob. Add a second commit that changes one name's content. Identify which objects can be reused. You should need no story about patches being replayed: commits describe snapshots even though tools display differences between them. Packfiles may store compressed deltas internally, but that storage choice does not turn the conceptual model into a sequence of editor operations.

The formal recovery question is therefore not merely “does the file exist?” It is “does an object containing the desired bytes exist, and can I find a path from a surviving name or recovery record to it?” Week one's recovery units keep returning to that question.

### 1.2 Reachability, packfiles, and finding expensive history

> **Mental model**
>
> Working-directory size, uncompressed blob size, and packed history size answer different questions. Measure the one your decision needs.

A repository can look small in a file manager yet contain large historical blobs. Start from its refs, walk their commits, visit the commits' trees, and visit the trees' blobs. Those visited objects are **reachable**. Deleting a file in today's tree leaves the old tree and blob reachable through yesterday's commit. A remote can reject a push because of a historical blob even when today's checkout has no large files.

The historical investigation used `git rev-list --objects --all | git cat-file --batch-check`. The first command enumerates objects reachable from all refs; the second asks Git for each object's type and uncompressed size. A robust audit should filter for blobs and sort numerically by size. Do not assume every output row is a file: commits and trees are objects too. Do not use shell whitespace splitting as a complete filename parser; paths can contain spaces, tabs, and newlines. Our audit uses object identifiers for size inspection and NUL-delimited tree diffs when finding introduction paths.

`git count-objects -vH` reports loose-object counts and packed storage. Loose objects are stored separately; packs combine objects and can compress them relative to other objects. The human-readable `size-pack` includes pack-related index storage, so it differs from summing only `.pack` file lengths. The experiment later reports both and names their units. Compressible zeros are a poor stand-in for random model-like data when predicting disk savings: a large logical file can compress to a tiny pack.

“Who added it?” has two meanings. You may want the author of the first commit introducing a blob, or the person who physically pushed the history. Git's commit metadata helps answer the first, with the caveat that names and email fields are not authenticated merely by appearing in a commit. Hosting audit logs may help with the second, but are a different evidence source. Our `repo_audit.py` reports an introduction commit, not a judgment about responsibility.

The audit considers blobs reachable from `--all`, not every unreachable object retained in the object database. It walks commits in reverse topological order and finds a parent-relative addition of each selected blob. Identical bytes may be independently introduced on multiple branches; a single displayed introduction is not a unique causal origin in that case. Use the commit identifier to inspect the surrounding change and message before deciding how to repair anything.

**[run here]** The complete audit receipt is pasted in the evidence notebook below:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git/repo_audit.py .
```

The observed audit found 18,660 reachable blobs and no blobs above 50 MiB. That result describes the already-cleaned repository at this run. It cannot independently reproduce the earlier 498 MB finding. Large ignored working assets remain on disk and appear in the directory table, which is expected. Record both statements together: “history below the threshold” does not mean “small working directory.”

### 1.3 Ignore rules as a research-data policy

> **Mental model**
>
> Ignore rules guide the discovery of untracked files. They neither erase tracked content nor protect a secret already committed.

An ML repository contains several kinds of files with different lifetimes. Source, small configurations, dataset schemas, environment declarations, and concise result tables usually belong in Git. Downloaded model weights, caches, tokenized corpora, intermediate checkpoints, generated audio, and mirrored PDFs usually need another storage policy. The useful distinction is not simply text versus binary. A tiny deterministic binary fixture may be essential to a regression test; an enormous text log can be an expensive accidental artifact.

Write ignore rules by meaning when possible: a dedicated model-cache directory is easier to explain than a sweeping wildcard that hides every file ending in `.bin`. Keep raw datasets in an explicit data directory and keep small licensed fixtures in a separate tracked directory. Prefer a tracked manifest specifying source, revision, size, checksum, license, and restoration command. A collaborator should be able to distinguish “intentionally absent until fetched” from “forgotten during synchronization.”

Negation uses `!` to re-include a match, but directory traversal matters. If the parent directory itself is excluded, Git may never examine its children to discover an exception. A common approach is to ignore a directory's contents rather than the directory, then re-include the specific fixture. Test rules against concrete paths. `git check-ignore -v` identifies the ignore file, rule line, pattern, and matching path. That provenance is more useful than guessing which of several `.gitignore` files is active.

Drill 4 writes `*.pt` followed by `!tiny.pt`. It confirms that a larger fixture name matches the exclusion and that `tiny.pt` is not ignored. It intentionally tests `check-ignore` without verbose mode for the exception's exit status: verbose output can explain a negative rule, while the presence of printed text alone is not a reliable ignored/not-ignored predicate. Read the status and the rule together.

**[run here]**

```bash
bash code/day0/git/drills.sh 4
bash code/day0/git/drills.sh 5
```

```text
PASS 04 ignore negation
PASS 05 stop tracking
```

The second drill starts with a tracked file, adds an ignore rule, removes the file from the index with `git rm --cached`, and commits that removal in the scratch repository. The working file survives. Its earlier committed content also survives. This is precisely the difference between preventing future additions and purging past additions.

This repository's generated course ignore file (external course copy omitted) records a concrete policy: binaries over 100 KB, text over 2 MB, and OmniGraffle sources are not tracked; folder documentation points to a source revision or fetch script. Root rules additionally exclude course and paper PDFs. Generated rules are data derived from an inventory. When the inventory changes, regenerate and inspect the diff rather than treating the generated list as an independent source of truth. A file can cross a threshold as it grows, and a renamed path can escape a literal path rule.

### 1.4 Large files: choose where the bytes belong

> **Mental model**
>
> Git records provenance well. A model distribution service or object store often serves bulk bytes better. Connect them with immutable identifiers and checksums.

**[from docs]** GitHub warns for regular Git files larger than **50 MiB** and blocks files larger than **100 MiB**. People often call these “50 MB” and “100 MB,” including the historical case, but the documented units are binary MiB. A MiB is 1,048,576 bytes. GitHub recommends repositories ideally below 1 GB and strongly recommends keeping them below 5 GB; those are repository-health guidance, not a promise that any repository below the recommendation will be healthy. See [GitHub's large-file documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).

A push-size problem is not solved by compressing the working file into another tracked artifact unless the history being pushed is also repaired. Nor is a hard file limit the only criterion: repeated medium-sized checkpoints can produce unpleasant clones long before any single file crosses a hard threshold. Ask how often content changes, who downloads it, whether all revisions must remain accessible, and who pays for storage and transfer.

**Git LFS**, Large File Storage, keeps a small pointer in Git while storing payload bytes separately. That gives the source history a stable association with large assets, but collaborators need the LFS client and access to the LFS service. Existing ordinary Git blobs are not retroactively converted just because you start tracking a filename through LFS. Migration is itself a history operation that needs coordination and verification. **[from docs]** [Git LFS billing](https://docs.github.com/en/billing/concepts/product-billing/git-lfs) accounts for storage and downloads; changed versions can add storage use and downloads consume bandwidth. Consult the current plan and budget rather than copying a stale price into a research protocol. No LFS purchase or migration was performed here.

LFS can be a good fit for a small set of versioned assets that a team routinely checks out with the code. It can be a poor fit for huge, frequently changing training checkpoints or public weights with many downloads. It also does not replace a model card, evaluation record, access policy, or license review. Conversely, a cloud bucket without versioning or a manifest can be cheaper and still scientifically unusable if a filename is silently replaced.

The local pattern is ignore plus restoration. [Missing Semester's fetch script](https://missing.csail.mit.edu/) obtains absent artifacts, verifies expected hashes, and retains mismatches for inspection instead of silently accepting changed bytes. Its Git-bundle handling also checks bundle structure and the pinned source commit, because regenerated bundle bytes need not have an identical serialization. [The cited-paper downloader](../paper/README.md) is another restoration pattern: it records source metadata and validates documents. Do not claim that every downloader here already implements the same SHA-256 contract; inspect each verifier.

For weights, a `fetch.sh` should download to a temporary path, compare SHA-256 against a reviewed manifest, and rename into place only on success. A checksum verifies byte identity, not that the model is trustworthy or licensed for your use. Pin a revision as well as a filename. **[from docs]** The [`huggingface_hub` download guide](https://huggingface.co/docs/huggingface_hub/guides/download) documents a `revision` parameter that takes a branch, a tag, or a full-length commit hash; the shorter [Hub model-download page](https://huggingface.co/docs/hub/models-downloading) does not mention revisions. A Hub model or dataset repository offers domain-specific metadata; an object store offers another place for immutable versioned objects. Neither was written to in this course. Keep the code commit, weight revision, and checksum together in the evidence record so future readers can reconstruct the pairing.

### 1.5 Backups you have actually restored

> **Mental model**
>
> A backup is a recovery claim. Cloning it and inspecting the recovered state tests that claim before you destroy the easy recovery path.

Before rewriting, establish what must be preserved. A Git bundle packages reachable Git objects and named references. It is useful for transferring or backing up a repository's history without a server. It does not include every ignored dataset, untracked notebook, local configuration value, hook, credential, or remote LFS payload. A bundle of `--all` also should not be mistaken for a guaranteed archive of every dangling commit known only to an old reflog. If an otherwise unreachable commit matters, give it an explicit backup reference before bundling.

Put the bundle outside the repository being rewritten. Otherwise it can be accidentally staged, deleted with the worktree, or confused with an object-store artifact during size measurement. Choose a filename that includes the date and purpose. Record the original HEAD and relevant branch and tag identifiers in an accompanying text receipt. Preserve the dirty working diff and untracked files separately if they matter. “All commits are backed up” is not the same claim as “all my current work is backed up.”

Drill 6 creates a bundle and clones it into another temporary directory. It then checks that the restored HEAD equals the original HEAD. This is a small, direct proof of the recovery path for that fixture. A production check should also examine the specific branches and tags you intend to keep and open the files that motivated the backup. If an experiment depended on an ignored checkpoint, restore that checkpoint through its storage manifest and verify its hash separately.

**[run here]**

```bash
bash code/day0/git/drills.sh 6
```

```text
PASS 06 bundle restore
```

What if the bundle command succeeds but the clone does not? Stop. Read the failure before rewriting. An incremental bundle can depend on prerequisite commits unavailable to a new empty clone. The `--all` bundle used here is intended as a self-contained history backup; do not substitute a recent range without understanding those prerequisites. Disk exhaustion and permission problems can also leave an incomplete artifact. A successful shell exit and a nonzero file length are useful checks, but they are weaker than a successful restoration.

A restored bundle may contain remote-tracking references that are not automatically presented as local branches in the way you expected. Inspect its advertised heads and compare the names you care about. If the purpose is archival recovery, retain the original bundle and the reference inventory rather than assuming one checkout has materialized every possible branch. Backups should also have a retention and access policy: a pre-rewrite bundle containing an exposed credential is a sensitive artifact, even after the public repository has been cleaned.

The practice question is simple: if you lost the original directory immediately after the backup, what exact objects and non-Git assets could you reconstruct? Write that answer before advancing to the rewrite unit. Confidence should follow a tested restoration, not a familiar filename extension.

### 1.6 Rewrite history without confusing content and identity

> **Mental model**
>
> Rewriting builds a new graph. It does not edit an immutable commit in place. Any descendant whose parent changes gets a new identity too.

The historical cleanup used an index filter: for each selected commit, remove named paths from the temporary index and write a replacement snapshot. An index filter avoids checking out every file for every commit, which is useful when the goal is removing paths rather than transforming file contents. It still needs exact path coverage. If the same weights appeared under multiple names or were copied into another directory, removing one spelling is not enough.

**[from docs]** [Git's filter-branch manual](https://git-scm.com/docs/git-filter-branch) warns about performance and correctness pitfalls and points readers toward alternatives. [git-filter-repo](https://github.com/newren/git-filter-repo) is the preferred modern tool for many rewrites. Installing it with `uv pip install --python .venv/bin/python git-filter-repo` is a package installation and is therefore **not performed in this course**. That installation command is a documentation recipe, **(unverified)** here. The exercised fixture uses the already-installed `git filter-branch` after an external bundle backup.

The command form is `git filter-branch --index-filter 'git rm -r --cached --ignore-unmatch PATH' -- --all`. The single quotes preserve the inner Git command for the filter. `--cached` edits the index, `--ignore-unmatch` allows commits where the path does not exist, and the final `--all` selects the ref-reachable histories supplied to revision traversal. None of those flags make an incorrect path harmless to the scientific meaning of the result. Review the audited paths and the intended retained files first.

**[run here]**

```bash
bash code/day0/git/drills.sh 7
```

```text
PASS 07 purge history
```

Drill 7 verifies both absence and preservation: the unwanted blob is no longer reachable or present after cleanup, while the retained file still has its expected contents. A realistic repair should compare trees with the removed paths excluded and run the relevant tests. “All hashes changed” is not a failure by itself. “An unrelated configuration disappeared” is.

Be precise about the phrase “trees do not change.” Removing a file necessarily changes each affected tree. Unaffected subtrees and blobs can retain their identities; retained file content should remain equal. A commit whose parent changes can receive a new hash even when its own root tree is unchanged. If a rewrite only changes metadata, trees may remain identical throughout. Our weights-removal case changes affected trees, so a promise that all trees remain unchanged would be false.

After publication, rewriting also has a social dimension. Agree on a pause in pushes, preserve each collaborator's unpublished work, publish the new branch tips, and ask people to reclone or carefully transplant selected work. A normal merge from an old clone can make the purged history reachable again. Cherry-picking reviewed source changes onto the new base is often easier to reason about than mixing old and new graphs. The safe local fixture does not authorize rewriting anyone else's shared branch.

### 1.7 Original refs, reflogs, collection, and integrity

> **Mental model**
>
> Removing a path from current history and removing its bytes from storage are separate steps. Retention mechanisms deliberately keep recovery paths alive.

`filter-branch` saves old references under `refs/original`. Those references can keep the pre-rewrite history reachable, which is helpful until you have verified the replacement graph and backup. Reflogs also record previous values of local references. A reflog is not a branch and does not travel with an ordinary clone, but Git can retain objects for it. Therefore the first rewrite may succeed while disk usage barely changes. That is not automatically a compression bug.

After verifying the rewrite and restored backup, the scratch procedure enumerates `refs/original` and deletes each exact reference with `git update-ref -d`. Enumeration is preferable to deleting loose files under `.git/refs`: references may be packed, and worktree layouts can differ. Next, `git reflog expire --expire=now --all` removes the reflog retention path. Finally, `git gc --prune=now --aggressive` repacks and prunes. These are deliberately destructive retention changes in the isolated experiment, not routine daily housekeeping advice.

Do not perform immediate pruning while another process may be creating objects in the same repository. Research jobs, editors, background fetches, and other worktrees may share the same object store. The course's temporary fixtures have no concurrent writers. In a real repair, stop writers and establish exclusive control before expiring recovery records. The point is not ritual caution; it is preserving objects between creation and the reference update that makes them reachable.

`git fsck` checks connectivity and object integrity. A clean fsck does not prove that you removed the intended secret, kept every necessary file, or preserved a model's scientific provenance. It answers a narrower structural question. Pair it with the large-blob audit, a retained-content comparison, a restored-backup check, and relevant tests. Likewise, a `dangling` report is not necessarily corruption: it can be recoverable content that no live ref names.

In the historical case, removing retention paths and collecting garbage reduced the reported pack from 594 MB to 159 MB. Do not expect the reduction to equal the weight file's nominal 498 MB byte-for-byte. Compression, delta choices, index overhead, other unreachable objects, and rounding affect the relationship. Our own experiment uses incompressible random bytes precisely to make the prediction easier, while still measuring rather than assuming the result.

A good cleanup report states the repository state before and after, the paths removed, the backup location and restoration check, the remaining refs, the largest surviving blobs, the integrity result, and what was not checked. It should also say when the old backup will be destroyed or retained. Recovery and permanent erasure have opposing goals; pretending one command maximizes both is a mistake.

### 1.8 Recover branches, resets, rebases, and stashes

> **Mental model**
>
> First preserve the object you want; then repair the convenient branch name. Recovery should reduce uncertainty before it moves more pointers.

A deleted branch name does not instantly destroy its commits. If the commits remain in the object database, a new branch can point at the old tip. The HEAD reflog often remembers checking out or leaving that tip. Drill 8 creates a branch containing a discovery, deletes the branch after switching away, locates the saved tip in the reflog, recreates a name, and checks the discovery's contents. The important recovery artifact is the commit identifier, not the original spelling of the branch.

A hard reset moves a branch and replaces index and working files. If you committed the desired state beforehand, its old tip may appear in the reflog. Drill 9 resets away from a result, finds the old tip, and restores it. If you never staged or committed the lost working bytes, Git may have no copy. Avoid teaching reflog as a filesystem time machine. Its scope is reference movement, with implementation-specific retention and expiry, not every edit made in a text editor.

For a bad rebase still in progress, aborting can restore the pre-rebase state. Drill 18 forces a rebase conflict and checks that `git rebase --abort` returns to the saved tip. For a completed bad rebase, create a safety branch at the current tip, inspect the reflog to find the original branch tip, and compare before resetting or rebuilding. `ORIG_HEAD` can be useful, but subsequent operations may overwrite it; the reflog and your explicit backup name are often better durable breadcrumbs.

**[run here]**

```bash
bash code/day0/git/drills.sh 8
bash code/day0/git/drills.sh 9
bash code/day0/git/drills.sh 18
```

```text
PASS 08 recover deleted branch
PASS 09 reflog undo reset
PASS 18 rebase recovery
```

Stash saves a local work-in-progress state. By default it does not sweep in every untracked or ignored file. Drill 10 uses `git stash push -u` to include an untracked note and then restores it. Including ignored files requires a broader option and can accidentally scoop up caches or large weights; inspect what you are asking to store. A stash belongs to this local repository and is not a collaboration protocol or long-term evidence archive.

Drill 11 demonstrates a conflict during `git stash pop`. The command fails to apply cleanly and the stash entry remains. Resolve the conflict and inspect the result before dropping the retained entry. Repeating pop without understanding the state can make the confusion worse. Prefer an explicit stash message naming the task and keep research results in ordinary reviewed commits or external evidence storage when they must survive machine loss.

Finally, `git fsck --lost-found` can expose dangling commits after reflog expiry if garbage collection has not deleted them. Drill 22 makes that situation deliberately. It cannot recover objects already pruned. A recovery sequence should begin with stopping destructive cleanup, preserving the repository directory, and investigating. Collection belongs at the end of a verified purge, not the start of a rescue.

### 1.9 Worktrees and bisect: run experiments without moving the floor

> **Mental model**
>
> A worktree separates working files and index while sharing history. Bisect turns a reproducible yes/no test into a search over that history.

A long-running job should not discover that its source files changed underneath it because you switched branches in the same directory. A worktree provides a second checkout with its own index and HEAD, while sharing the object database and most refs. Drill 12 creates a `run` branch in another worktree, edits its data, and verifies that the original worktree remains unchanged. This is a source-isolation tool, not a container: environments, datasets, GPUs, and absolute output paths may still be shared.

Before launching, record the worktree's commit and dirty state, configuration, and output directory. Keep outputs unique per run. Do not assume a running Python process has already loaded every source file or configuration it will use; lazy imports and subprocesses can read later. An immutable committed checkout is easier to defend than “I think the job started before I edited it.” Remove a worktree through Git after the job ends, and inspect dirty files first.

A **bisect** searches for the first commit where a property changes from good to bad. It needs a known good revision, a known bad revision, and a test whose result means the same thing at each tested revision. Drill 13 creates a small history with a known breaking commit and runs a shell test through `git bisect run`. The test exits successfully before the word `broken` appears and fails afterward. The check compares Git's identified bad commit with the deliberately planted culprit.

**[run here]**

```bash
bash code/day0/git/drills.sh 12
bash code/day0/git/drills.sh 13
```

```text
PASS 12 parallel worktree
PASS 13 bisect breaking commit
```

In a research repository the property might be a regression test, a deterministic numerical tolerance, or an import failure. It should not be “a training run happened to score worse once.” Noisy metrics need a decision protocol and repeat budget. A non-monotonic history can also complicate the interpretation: a bug introduced, fixed, and reintroduced is not the simple single transition drawn on a whiteboard. State the searched interval and what the result means within it.

Return code 125 tells bisect to skip a revision that cannot be tested, for example because a historical dependency cannot be built. Do not classify every environment failure as bad; that searches for environment incompatibility rather than the scientific regression. On the other hand, excessive skips can prevent a unique culprit. Record skip reasons and preserve the bisect log so a collaborator can see the actual decisions.

A subtle implementation lesson appeared while writing this drill: the last revision checked out during a bisect need not equal the final identified first bad revision. The check therefore reads the bisect bad reference and the reported result, rather than assuming HEAD alone is the answer. End with `git bisect reset` to leave the search state. Preserve the culprit and its test before investigating the fix.

### 1.10 Cherry-pick, merge reverts, and evidence-preserving changes

> **Mental model**
>
> Copying a change, undoing its effect, and erasing its history are different operations. Choose based on the shared record you need to preserve.

Cherry-pick applies the change represented by a commit onto the current branch and creates a new commit when it succeeds. It is useful for moving a small fix from an experiment branch to the branch that should receive it. It does not transplant an entire branch's ancestry, and it can fail or subtly change behavior if the target context differs. Drill 14 creates an independent change on main before cherry-picking a fix, so the resulting commit has a different identity while containing the desired file.

For a commit accidentally made on the wrong local branch, first preserve it with a branch name. Drill 3 creates the intended experiment branch at the new tip, then resets the original branch to its earlier tip. That sequence is appropriate only for the isolated unpublished fixture. If the mistaken commit has already been shared, consider a revert or a coordinated repair rather than assuming you may rewrite the shared name. The difference is not syntax; it is who relies on the published graph.

A revert creates a new commit that counteracts a previous change while keeping the old commit in history. This makes it useful for shared branches and auditable corrections. Reverting a merge requires choosing a **mainline parent**: the parent relative to which the merge's change should be undone. `git revert -m 1 MERGE` means retain the first parent's line as the reference, not “revert branch number one.” Inspect the merge's parents and understand which integration you are undoing.

**[run here]**

```bash
bash code/day0/git/drills.sh 14
bash code/day0/git/drills.sh 15
```

```text
PASS 14 cherry-pick evidence
PASS 15 revert merge
```

Drill 15 forces a merge commit, reverts relative to its first parent, then proves two things: the resulting tree matches the pre-merge tree, and the merge commit remains an ancestor. These checks distinguish effect reversal from historical deletion. A reverted merge also affects future merges: Git still knows that the earlier branch history was integrated. Reintroducing the same feature can require reverting the revert or adding genuinely new changes, not merely merging the same unchanged branch again.

Research evidence benefits from this distinction. Suppose a published table used an incorrect preprocessing rule. A corrective commit and a replacement evidence folder can show what changed, which numbers were affected, and why the earlier claim is superseded. Silently rewriting the old result tag would destroy that trail. History rewriting is justified for unwanted bulk data or exposed secrets, but it is not a general tool for making scientific mistakes disappear.

Before choosing an operation, answer three questions in your log: is the work published, do I want to preserve the old claim as an auditable record, and which content must survive? Then name the operation and the check. If you cannot name the check, you have not yet made the intended state precise enough to repair it safely.

## Week 2 — GitHub and the `gh` CLI, end to end

### 2.1 Authentication: a credential is not a Git identity

> **Mental model**
>
> Git's author fields describe a commit. Authentication grants access to a server. Signing connects content to a key. These are three separate mechanisms.

Your Git `user.name` and `user.email` do not log you into GitHub. They are commit metadata. `gh` authenticates API requests to GitHub and can help configure credentials for Git transport. A machine can create commits offline without any GitHub account, and it can have permission to fetch a repository without permission to edit its settings. When an operation fails, identify which boundary failed rather than changing all configuration at once.

**[from docs]** [The auth-login manual](https://cli.github.com/manual/gh_auth_login) describes the interactive browser flow and token input through standard input. The browser flow lets you authorize the CLI without pasting the credential into a shell command. A classic token supplied through `--with-token` needs suitable scopes; the manual identifies `repo`, `read:org`, and `gist` as its minimum classic-token scope set. Fine-grained tokens have different resource permissions and can produce confusing limitations when used outside their selected resources. No new login was performed here.

Where does the credential live? Prefer the operating system credential store. If unavailable, `gh` may fall back to a plaintext configuration file; inspect the storage description in `gh auth status`, not the file's secret contents. The observed laptop login uses a keyring. Environment variables such as `GH_TOKEN` can also select a credential for an individual process. They can be useful for automation but should never be printed, pasted into logs, or embedded in a remote URL.

**[run here]**

```bash
gh auth status
```

```text
github.com
  ✓ Logged in to github.com account learner (keyring)
  - Active account: true
  - Git operations protocol: https
  - Token: gho_************************************
  - Token scopes: 'gist', 'read:org', 'repo', 'workflow'
```

The output masks the token, but it still reveals account and scope information. Check it before sharing. Never add `--show-token`, call a token-printing subcommand, or dump the credential configuration as part of a troubleshooting transcript. Our scope inspection is enough to explain why the first remote-drill run did not create anything: deletion needs a scope absent from this observed list. The later live run in §2.10 shows the same command after the scope was added.

**[from docs]** [`gh auth setup-git`](https://cli.github.com/manual/gh_auth_setup-git) configures Git to use `gh` as a credential helper. That connects HTTPS Git operations to the CLI credential; it is not required for every SSH-based clone. Its configuration effects were not applied to the real machine for this course. Use its help receipt below to inspect the available options. In an environment you administer, review existing credential helpers before replacing or layering them. Multiple helpers can create confusing precedence when one returns an old credential.

A practical diagnosis separates account, hostname, protocol, and permission. Confirm the intended host and active account, inspect the remote address without exposing an embedded secret, then ask whether the operation requires read, write, workflow, or administration access. A successful `gh auth status` is a starting point, not proof that every repository operation will succeed.

### 2.2 HTTPS, SSH, and credentials on the Spark

> **Mental model**
>
> Each machine needs its own access path. Copying source files is not the same as copying authentication, and a compute machine rarely needs your broadest credential.

HTTPS Git uses a credential helper or another token mechanism to authorize transport. SSH Git uses an SSH key and the server's association between its public key and an account or repository. Both can securely transport Git objects when configured correctly. The choice should fit your machine-management practices rather than a belief that one protocol automatically makes a repository private or public. Visibility is a hosting setting; transport authentication determines who can use a particular connection.

A DGX Spark can be used as an interactive development machine or a more limited execution machine. In the first case, a separate `gh auth login` on the Spark can support cloning and everyday PR work there. In the second, a read-only deploy key for one repository can be a narrower access path. Do not copy the laptop's private key or entire CLI configuration merely because rsync is convenient. Device-specific credentials are easier to revoke when a machine changes hands or is reinstalled.

**[from docs]** [GitHub's deploy-key documentation](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/managing-deploy-keys) describes repository-scoped SSH keys; read-only access is the default, while write access is an explicit choice. Deploy keys are not equivalent to a human account's complete API permissions. A job that only clones source should not need permission to delete repositories or administer every project. No deploy key was registered in this run.

The documentation-only setup sequence is to generate a dedicated key on the intended machine, register only its public key for the permitted repository, test access, and clone into a fresh directory. For `gh`, inspect `gh repo deploy-key add --help`; for human SSH account keys, inspect `gh ssh-key add --help`. These command families address different scopes. Do not confuse an SSH authentication key with the SSH signing key used in week three, even if the underlying key format is the same.

The Spark copy used by this program historically arrived through rsync without `.git`. That copy can execute Python and hold evidence, but it is not a clone with branches, reflogs, or a recoverable Git database. Running `git status` there may fail or discover an unrelated parent repository. Verify the repository root explicitly before trusting any Git output on a remote machine. A file-transfer mirror does not inherit the laptop's version-control semantics just because the files look identical.

The hands-on work for this unit is an access design, not a credential transfer. In your log, state whether the Spark must read source, push a branch, open PRs, or only return result files. Choose a mechanism that satisfies that list. Then name its revocation procedure and the evidence you would use to prove the machine no longer has access. This is the same logic as the throwaway drill's deletion preflight: plan the end of access before creating it.

### 2.3 Repository creation, cloning, editing, and deletion

> **Mental model**
>
> A local repository and a hosted repository are separate objects. Creating one does not automatically establish the relationship you intended with the other.

**[from docs]** [`gh repo create`](https://cli.github.com/manual/gh_repo_create) can create a private repository, use an existing local directory with `--source`, add a named remote, push existing commits with `--push`, start from a template using `--template`, and disable the wiki with `--disable-wiki`. Treat these as choices about initial state, not a spell to run from any directory. A template supplies starter content; it is not a fork with an upstream contribution relationship.

In the historical first-publication sequence, `--source=.` meant the current local repository, `--remote=origin` installed its new hosting address, and `--push` uploaded the cleaned history. In our live-capable drill the analogous remote is deliberately named `drill`, and the current directory is a new temporary repository. The name `origin` is a convention, not a privileged Git keyword. The course never changes this program's actual `origin`.

**[from docs]** [`gh repo clone`](https://cli.github.com/manual/gh_repo_clone) makes a local copy; [`gh repo view`](https://cli.github.com/manual/gh_repo_view) reads hosted metadata; [`gh repo edit`](https://cli.github.com/manual/gh_repo_edit) changes settings. Read the account/repository argument carefully. Omitting it can infer a repository from the current directory, which is convenient in daily use and unacceptable for an ambiguous destructive drill. Our remote script always names the throwaway repository for API operations.

Deletion removes the hosted repository and associated resources; it is not `git remote remove`, which only removes a local address. **[from docs]** [`gh repo delete`](https://cli.github.com/manual/gh_repo_delete) requires deletion authorization and accepts `--yes` to bypass the interactive confirmation. That flag is confirmation, not a permission grant. It does not magically add a missing scope and should never be used with an inferred target in an automated tutorial. **[from docs]** Newer `gh` releases enforce this: the [current manual](https://cli.github.com/manual/gh_repo_delete) says that with no repository argument `--yes` is ignored and you are prompted. The installed gh 2.46 help below does not have that sentence, so always name the repository.

**[run here]** The decisive help excerpt was:

```bash
gh repo delete --help
```

```text
Delete a GitHub repository.

With no argument, deletes the current repository. Otherwise, deletes the specified repository.

Deletion requires authorization with the "delete_repo" scope.
```

The full help receipt includes the refresh command and `--yes` flag. The first run did not refresh scopes. A request to teach deletion does not require widening a personal credential when the course explicitly permits help-only fallback. The live run in §2.10 came later, after a deliberate `gh auth refresh -h github.com -s delete_repo`. The script checks for deletion scope before creation and refuses to reuse a preexisting name. It distinguishes an API 404 from a network failure when checking absence.

If you later run the live mode with suitable authorization, its cleanup trap attempts deletion even if a middle step fails. It then requires both a failed `gh repo view` and an API 404 after successful deletion. A failed view alone could mean a network outage or lost access. Keep the successful deletion response and the follow-up proof in the same transcript. The first run has no deletion receipt because it created nothing; it says so rather than turning absence into a fictional lifecycle. The live run's deletion proof is pasted in §2.10.

### 2.4 Issues, labels, templates, and a useful research question

> **Mental model**
>
> An issue is a durable conversation about a problem or planned change. A label organizes that conversation; neither is evidence that the problem has been solved.

An effective research issue states a concrete observation, the expected behavior or open question, a minimal reproduction, and links to evidence. “Training is broken” is difficult to act on. “At revision X, the CPU fixture diverges after the mask change; the command and two result tables are in folder Y” gives someone a starting point. Do not upload private datasets, credentials, or giant raw logs just to make an issue look complete. Keep the smallest useful evidence and a retrieval path for controlled artifacts.

**[from docs]** The [`gh issue` manual](https://cli.github.com/manual/gh_issue) provides `create`, `list`, `view`, and `close`. Creation can accept title and body options or a body file; listing supports filters. Use `--repo ACCOUNT/REPO` in teaching scripts so a change of working directory cannot redirect the issue. A body file is especially useful for multiline descriptions because it avoids shell expansion of backticks and dollar signs inside prose.

Labels such as `research`, `bug`, and `reproduction` should mean something actionable. The live-capable script creates a `research` label on the throwaway repository and uses it for the fixture issue. In the live run the server accepted the label and the issue: `gh issue list` printed `1  OPEN  Record fixture evidence  research  2026-10-07T13:04:32Z`, and `gh issue view --json` returned the label with its colour `0075ca` **[run here]**.

Issue templates help request evidence consistently. A repository can supply Markdown templates or structured issue forms under `.github/ISSUE_TEMPLATE/`. **[from docs]** [GitHub's issue-template guidance](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/configuring-issue-templates-for-your-repository) explains the supported forms. A research template could ask for commit, environment, command, expected result, observed result, evidence directory, and whether sensitive data has been removed. Avoid asking users to paste entire environment dumps, which may contain credentials.

Closing an issue should explain the disposition: fixed by a merged change, answered by a measurement, superseded, or intentionally deferred. Closing because you got tired of it destroys the usefulness of the issue list as a record. A linked PR can close an issue automatically when its closing keyword and merge target meet the hosting rules; confirm the resulting issue state rather than assuming the prose worked. The PR unit explains this linkage.

Your exercise is to write a local issue body for the 498 MB incident. Include the symptom, the audited object/path, the desired publishable history, the verified backup requirement, and the post-rewrite checks. Keep blame out of it: the important failure was that the repository policy allowed bulk weights into history. Propose one preventive check, such as auditing staged or outgoing objects before publishing, and explain its blind spots. A file-size hook on today's checkout alone would not catch a previously committed historical blob.

### 2.5 Pull requests: a proposal with a base and a head

> **Mental model**
>
> A pull request compares a proposed head with a base branch. Its review is about the resulting change and evidence, not merely a list of commits.

A **base** is the branch you want to change. A **head** is the branch containing your proposal. When the repositories differ, account names become part of the address. Confusing base and head can make a tiny fix look like an enormous reverse change. Before opening a PR, inspect the diff against the actual base and record the test result at the proposal's current commit. An attractive description cannot rescue a diff that contains unrelated generated artifacts.

**[from docs]** [`gh pr create`](https://cli.github.com/manual/gh_pr_create) supports an explicit base and head, draft status, commit-derived text through `--fill`, and supplied title/body text. A draft communicates that you want early visibility or feedback before the change is ready for final review. `--fill` is a starting point, not proof that the generated description explains the final behavior. If several commits narrate false starts, rewrite the description around the final change.

The live-capable drill creates an `evidence` branch in its scratch repository, pushes it to the throwaway remote, and opens a draft PR with `--fill`. It then views the PR, inspects checks, records a comment-only self-review, marks it ready, and squash-merges it. The live run did all of that **[run here]**: the draft PR was number 2 (`isDraft: true`, `evidence` → `main`), `gh pr checks` reported `no checks reported on the 'evidence' branch`, `gh pr ready` marked it ready, and the squash merge fast-forwarded `main` from `aaabc90` to `6765002` with `result.txt` added. One detail worth knowing: `gh issue view` and `gh pr view` without `--json` fail on current GitHub with `GraphQL: Projects (classic) is being deprecated … (repository.issue.projectCards)` on gh 2.46, so the script asks for explicit JSON fields. A PR *from a fork* was not exercised and stays **(unverified)**.

**[from docs]** [`gh pr view`](https://cli.github.com/manual/gh_pr_view) retrieves PR details, and [`gh pr checks`](https://cli.github.com/manual/gh_pr_checks) reports checks associated with it. No checks configured is not the same as checks passing. The manual also lists an extra exit code, 8, for checks still pending. A repository with no workflow can have a mergeable PR and zero evidence of automated testing. Conversely, a pending check is not a failed test; inspect the state and job logs before deciding what action is needed.

A useful PR body starts with the concrete problem and resulting behavior. For this course's toy result, that might say the fixture previously lacked a recorded metric and now includes one, with the scratch test proving the file is present. For a real scientific change, name the evidence folder, the measured comparison, the command, and any limit such as a CPU-only run. Do not claim a Spark validation based on a laptop result.

Link related issues using an explicit reference and, when appropriate, a closing keyword. **[from docs]** [GitHub's issue-linking rules](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue) govern automatic closure, including how the default branch affects it. The safe lesson is to inspect the issue after merge. A commit message saying “fixes” is not itself proof that either the software problem or the issue lifecycle has been resolved.

### 2.6 Reviews, merge methods, and protected branches

> **Mental model**
>
> Review supplies judgment; checks supply bounded measurements; branch rules enforce a process. None can stand in for the other two.

**[from docs]** [`gh pr review`](https://cli.github.com/manual/gh_pr_review) can submit comments, approval, or requested changes. A self-review comment can record your own inspection, but it is not independent approval. The live-capable fixture intentionally uses comment mode and says that in the body. Hosted approval restrictions and branch rules may prevent actions that seem available from a help page. State whether you observed a server result or only read the interface.

A review comment should identify the concern and the condition under which it would be resolved. “This seems wrong” asks the author to guess. “The test uses an ignored local checkpoint; can a fresh clone reproduce it, or should this test declare an asset requirement?” points to a concrete reproducibility boundary. Respond with a change plus evidence, or explain why the alternative is preferable. Do not silently resolve a thread because it is uncomfortable.

**[from docs]** [`gh pr merge`](https://cli.github.com/manual/gh_pr_merge) exposes squash, merge, and rebase choices subject to repository policy. A merge commit retains the branch topology. A squash creates one combined change on the target branch and does not preserve each proposal commit as an ancestor. Rebase-style integration replays changes onto the target and changes identities. Choose a method consistent with how the team wants to inspect regressions and evidence. None automatically improves scientific validity.

For a messy experiment branch with many checkpoint commits, squash can present a coherent change. For a carefully structured series where each commit is independently testable, retaining those commits may help future bisect. For a branch with meaningful parallel development, a merge commit can preserve context. Whatever the method, result tags should identify the integrated commit that actually corresponds to the quoted evidence, not a discarded provisional hash from an earlier review iteration.

**[from docs]** [Protected-branch documentation](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches) describes required reviews, status checks, and restrictions. Some settings depend on the plan and visibility: the page offers push restrictions in public repositories owned by a GitHub Free organization, and in all repositories of GitHub Team or Enterprise Cloud organizations. Rulesets provide related policy mechanisms. No protection settings were changed here. Do not run a destructive administration API call merely to confirm that a plan does not support it; inspect documentation and read-only settings first.

Force-pushing rewrites a remote branch's value. In drill 24, two local clones share a bare scratch remote; one advances it while the other still has a stale view. `--force-with-lease` rejects the stale overwrite. This is a real local demonstration of the protection the lease provides. A lease is not blanket permission to rewrite shared work, and background fetches can update the local expected value. For especially deliberate rewrites, specify the expected old object explicitly and coordinate with collaborators. No force-push was sent to GitHub in this course.

### 2.7 Tags, releases, archives, and gists

> **Mental model**
>
> A tag identifies source history. A release presents a named result and assets. A gist is a separate sharing object with a separate cleanup lifecycle.

A lightweight tag is a reference; an annotated tag also has a tag object with a message and metadata. For a result intended to appear in a paper, an annotated tag can state what the result represents and where its evidence lives. Drill 19 verifies the object type and dereferenced target. Do not silently move a published result tag when the number changes. Create a new result version and explain why it supersedes the old one.

**[from docs]** [`gh release create`](https://cli.github.com/manual/gh_release_create) can attach files as release assets. Use an existing pushed tag and `--verify-tag` when the goal is to publish a particular source revision; otherwise default tag creation behavior may not identify what you intended. The live-capable fixture archives a tiny result file, pushes its annotated `results-v1` tag, and creates a release against it. The live run published it **[run here]**: the push printed `* [new tag] results-v1 -> results-v1`, and `gh release view` showed `asset: results.tar.gz` under the release URL in the §2.10 receipt. The release disappeared with the repository when the drill deleted it.

Release assets should be self-describing. Include the source commit, configuration, environment, data revision, metric units, and checksums inside a results archive, not only in the web page around it. A downloaded archive may outlive the page or be detached from its URL. Keep raw observations separate from derived summaries so a reader can regenerate the figure and detect transcription mistakes. Record whether the asset can be reproduced from the tag or merely associated with it.

`git archive` creates a source snapshot from a tree or tag; it does not automatically include ignored model weights, local data, or every external dependency. Drill 29 opens the resulting tar archive and checks the fixture's content. That is a useful packaging primitive, but it is not a complete reproducibility claim. If the source needs fetched assets, include the manifest and retrieval script and say which network or access permissions are required.

**[from docs]** [`gh gist create`](https://cli.github.com/manual/gh_gist_create) shares files as a gist; [`gh gist delete`](https://cli.github.com/manual/gh_gist_delete) manages its separate deletion. A gist does not belong to the throwaway repository and will not disappear when that repository is deleted. Therefore the strict remote boundary in this course keeps gist creation help-only even in the live-capable script. We did not create a secret gist and pretend that “secret” means access-controlled private storage.

A log prepared for sharing should remove credentials, personal paths when unnecessary, and unrelated data. Keep enough environment and command context to diagnose the issue. If redaction changes lines, say so; do not edit a log to make a failing command look successful. Your local exercise is to prepare a small sanitized log file and a checksum for it, then decide whether a repository issue attachment, release asset, or gist best matches its audience and retention requirement.

### 2.8 The API, pagination, Actions, and secrets

> **Mental model**
>
> `gh` subcommands are friendly interfaces to hosted state. The API exposes more state, but you must still identify the endpoint, method, pagination, and permissions.

**[from docs]** [`gh api`](https://cli.github.com/manual/gh_api) calls GitHub API endpoints and can paginate responses and filter JSON with `--jq`. A first page is not a complete dataset unless you know the result fits. `--paginate` follows supported pagination; `--jq` selects fields from the returned JSON. Read-only collection is a good starting point. Adding fields or changing the method can turn an apparently similar command into a mutation, so examine the exact request semantics before reusing an example.

The live-capable fixture lists issue numbers through `repos/ACCOUNT/REPO/issues?state=all&per_page=100`. **[from docs]** That REST endpoint includes pull requests as issue-like entries ([the REST reference](https://docs.github.com/en/rest/issues/issues#list-repository-issues) says the API “considers every pull request an issue” and marks them with a `pull_request` key; `per_page` defaults to 30 with a maximum of 100), so an “issue count” derived from it needs a filter if it intends to exclude PRs. This is a small example of a general research problem: the API's data model may not match your colloquial category. Record the endpoint and filter with the derived number.

**[from docs]** [`gh run list`](https://cli.github.com/manual/gh_run_list) and [`gh run view`](https://cli.github.com/manual/gh_run_view) inspect Actions runs. A useful failure diagnosis starts with the run's commit, event, workflow, job, and conclusion, then reads `gh run view RUN_ID --log-failed`. A run for an older commit does not validate the branch currently in your editor. A skipped GPU job does not establish GPU correctness. A cancelled run may have stopped because a newer run superseded it, not because a test failed.

**[from docs]** [`gh secret set`](https://cli.github.com/manual/gh_secret_set) stores a secret for supported Actions or other scopes; list and delete commands manage its metadata and lifecycle. A secret value should enter through an interactive prompt or standard input, not a literal token in shell history. The live-capable fixture uses only a harmless string named `DAY0_FIXTURE` and removes it before cleanup. No secret was stored in the help-only run. In the live run `gh secret list` printed `DAY0_FIXTURE	2026-10-07T13:04:50Z` before the script deleted it **[run here]**.

Secrets are not a way to make untrusted code safe. A workflow that gives credentials to arbitrary pull-request code can leak them despite log masking. Keep CPU tests read-only and avoid privileged triggers that combine trusted credentials with unreviewed source. The course workflow uses ordinary push and pull-request events, read-only contents permission, and no secrets. Its asset policy is explicit so missing local PDFs do not tempt someone to add broad personal credentials just to make the job green.

Notifications can be inspected through the notifications API, but the response may include unrelated private repository information. **[from docs]** [The notifications endpoint](https://docs.github.com/en/rest/activity/notifications) describes filtering and state. This course reads only `gh api --help`; it does not export the account's notification inbox into a teaching log. Your practice task is to identify the smallest endpoint and fields needed for a question before making the request.

### 2.9 Forks, code search, and extensions

> **Mental model**
>
> A fork provides a separate hosted namespace for a proposal. Search finds candidate evidence. An extension is executable software, not merely a new spelling of a built-in command.

A fork is distinct from a clone. The fork lives on the hosting service; a clone lives on your machine. In a common contribution setup, your clone's `origin` points at your fork and `upstream` points at the project you want to contribute to. Those names are conventions. Before pushing, inspect the actual destination. Before creating a PR, explicitly identify the target repository and the account-qualified head branch.

**[from docs]** [`gh repo fork`](https://cli.github.com/manual/gh_repo_fork) creates or uses a fork and can help clone it. [`gh pr create`](https://cli.github.com/manual/gh_pr_create) accepts `--repo` for the target repository and `--head ACCOUNT:BRANCH` for a cross-repository proposal. A typical recipe is to fork the intended upstream, clone the fork, add/fetch upstream, create a branch from the right base, commit and test, push the branch to the fork, then create the PR against upstream. That hosted workflow is **(unverified)** in this course.

Why not create a real fork for the drill? It would introduce another remote repository outside the single authorized throwaway lifecycle, and a personal account cannot use its own repository exactly like an independent contributor's fork. We therefore rehearse the Git mechanics with local bare repositories. Drill 23 pushes a proposal branch to an isolated bare remote. Drill 30 checks that proposal and its base locally: the bare remote's `main` must equal the fork point, and the proposal must sit exactly one commit above it. The hosted PR form stays a documentation recipe, `gh pr create --repo ACCOUNT/REPO --head CONTRIBUTOR:proposal --base main`. Its PASS is labeled “preflight,” not a claim that a GitHub PR existed.

**[run here]**

```bash
bash code/day0/git/drills.sh 23
bash code/day0/git/drills.sh 30
```

```text
PASS 23 local fork proposal
Hosted PR: help-only; local fork branch and base checked.
PASS 30 PR from a fork preflight
```

**[from docs]** [`gh search code`](https://cli.github.com/manual/gh_search_code) searches indexed code with filters such as repository. Search is useful for finding configuration examples or where a function is used, but indexing and access rules affect results. An empty search does not prove that a newly pushed file does not exist. For a precise source question, fetch or clone the specific revision and inspect it locally. Record the revision rather than citing a mutable search result.

**[from docs]** [`gh extension`](https://cli.github.com/manual/gh_extension) manages CLI extensions. Inspect `list`, `install`, and removal help before deciding to add one. Installing an extension brings code from another project into your execution environment. In this no-install course we only read help, and no extension is installed. Prefer the built-in command when it meets the need; when an extension adds a useful workflow, review its source, maintenance, permissions, and pinning strategy as you would any dependency.

### 2.10 A complete CLI session needs an ending

> **Mental model**
>
> Remote practice is complete only when its outputs and cleanup state are known. A failed middle command does not cancel the need to account for created resources.

The [remote drill script](../code/day0/git/gh_drill.sh) begins in help-only mode by default. Its `--live` path checks authentication and deletion scope, confirms the intended account, proves the dated repository name is absent, creates a new local repository, and only then attempts remote creation. A preexisting repository with the same name causes refusal. Reusing it would make the cleanup script unable to distinguish practice data from someone else's work.

After creation, a trap handles cleanup on ordinary exit or command failure. The script records cleanup responsibility before sending the creation request because a network interruption can leave the server-side creation outcome ambiguous. It never treats a request timeout as proof that nothing was created. A cleanup failure is reported as a failure, with the exact remote target retained for investigation. The script also keeps the local scratch directory for inspection instead of deleting the only local evidence.

The intended live sequence covers create, view, edit, clone, a label and issue, a branch and draft PR, checks, comment review, readiness, squash merge, issue closure, paginated API reading, run listing, a harmless secret lifecycle, an annotated tag and release asset, and final repository deletion. Gists, forks, account key registration, extension installation, and protection changes remain help-only because their effects either extend beyond that repository or require a different permission and lifecycle boundary.

**[run here]** The actual authoring invocation was:

```bash
bash code/day0/git/gh_drill.sh --live
```

The first invocation, before the token had the scope, stopped at the guard: `FALLBACK: delete_repo scope not observed; created no remote objects.` (help output preserved in gh.txt (local/historical artifact omitted)). The second, after `gh auth refresh -h github.com -s delete_repo`, ran the whole lifecycle in 25 seconds. Its receipt, trimmed to the lines that prove each step (full transcript (local/historical artifact omitted)):

```text
  - Token scopes: 'delete_repo', 'gist', 'read:org', 'repo', 'workflow'
https://github.com/
 * [new branch]      HEAD -> main
{"isPrivate":true,"nameWithOwner":"learner/day0-git-drill-2026-10-07"}
Cloning into '/tmp/day0-gh-p033fv/clone'...
1	OPEN	Record fixture evidence	research	2026-10-07T13:04:32Z
{"labels":[{"name":"research","color":"0075ca"}],"number":1,"state":"OPEN","title":"Record fixture evidence"}
 * [new branch]      evidence -> evidence
{"baseRefName":"main","headRefName":"evidence","isDraft":true,"number":2,"state":"OPEN"}
no checks reported on the 'evidence' branch
✓ Pull request learner/day0-git-drill-2026-10-07#2 is marked as "ready for review"
   aaabc90..6765002  main       -> drill/main
 result.txt | 1 +
✓ Closed issue learner/day0-git-drill-2026-10-07#1 (Record fixture evidence)
2
1
DAY0_FIXTURE	2026-10-07T13:04:50Z
 * [new tag]         results-v1 -> results-v1
https://github.com/
asset:	results.tar.gz
$ gh repo view learner/day0-git-drill-2026-10-07
GraphQL: Could not resolve to a Repository with the name 'learner/day0-git-drill-2026-10-07'. (repository)
exit=1
PROOF: successful deletion followed by view failure and API HTTP 404.
```

The two bare numbers are the paginated `gh api` listing of issue numbers (the PR counts as issue 2). The deletion proof is the last three lines: the delete command succeeded inside the cleanup trap, then the view failed and the REST call returned 404. When you run your own cycle, append the real creation URL, object identifiers, deletion exit, and failed view to your log. Never fill in expected URLs or success text from imagination.

The completion question is broader than “did the last command exit zero?” Ask which objects were created, which were modified, which were removed, and how each claim was checked. That habit transfers directly to cloud experiments, storage buckets, deployment keys, and temporary credentials. The GitHub lesson is a small controlled environment for learning to account for state.

## Week 3 — Workflows for this program

### 3.1 Laptop ↔ Spark: a clone and a mirror are different contracts

> **Mental model**
>
> A clone transfers version-control state. An rsync mirror transfers selected files. Reproducibility depends on knowing which contract a machine actually has.

This program's laptop checkout is authoritative for source authoring. Its Spark history includes periods where selected files were copied with rsync and `.git` was absent. That is a valid execution arrangement if the copied revision and exceptions are recorded. It is not a clone, and it cannot provide local branch operations, reflog recovery, or a complete object audit. Do not teach the reader to use Git commands on that mirror without first creating a genuine clone in a separate directory.

The historical consequences appear in the final integration notes (local/historical artifact omitted) and GPU test record (local/historical artifact omitted). A partial sync excluded tracked `runs/` artifacts that tests expected. Another run lacked ignored course and shelf assets and a pair of checkpoint-dependent fixtures. These were environmental differences, not evidence that source code behaved differently on the GPU. The lesson is to inventory test inputs rather than classify every file under `runs/` as disposable output.

A clone brings tracked files and Git metadata. It still does not fetch ignored PDFs, weights, caches, or external datasets. An rsync command can bring those if its selection includes them, but it can also silently omit tracked files through broad exclusions. For a trustworthy handoff, record the source commit, generate an explicit file inventory, and describe the extra ignored assets copied or fetched. Compare checksums for critical inputs. “The directory looks right” is a weak check.

A documentation-only Spark clone workflow uses a credential established on the Spark, then `gh repo clone` into a fresh directory, followed by checking the current commit and fetching declared assets. This is **[from docs]**, **(unverified)** on the Spark in this course; see the [clone manual](https://cli.github.com/manual/gh_repo_clone). A mirror workflow uses a reviewed transfer plan, avoids overwriting the remote environment and active output files, and records the originating commit locally with the copied source. No remote copy was made while writing this course.

Before selecting a workflow, ask whether you need bidirectional source development. If all edits happen on the laptop and the Spark only executes fixed jobs, a one-way mirror with explicit provenance may be sufficient. If both machines edit source frequently, genuine clones and ordinary branches usually provide clearer merge history. Mixing occasional remote edits into an undocumented mirror is what creates the need for the next unit's three-way file merge.

Your practice task is to build a small transfer manifest locally with three classes: tracked source, required ignored assets, and generated outputs. Give each a direction and retention rule. Include a tracked evidence file under `runs/` to force yourself to avoid a simplistic directory-wide exclusion. Then explain how you would detect a stale Spark copy before spending GPU time. The answer should include a specific source identifier and input check, not just another rsync command.

### 3.2 Three-way merging a file edited on another machine

> **Mental model**
>
> A three-way merge compares both edits to a shared base. Without the correct base, a merge algorithm cannot know which differences represent independent work.

Suppose the laptop has a local edit and the Spark mirror has another edit to the same source file. A two-way diff tells you they differ but not which lines each side intentionally changed from their shared starting point. If the Spark copy began at a known committed version, save that version as the base, preserve both current copies, and merge those three files. This is the pattern the repository used: base from the committed source, theirs from the Spark copy, ours from the laptop copy.

`git merge-file OURS BASE THEIRS` operates on files; it does not require the three files themselves to be branches in a shared repository. By default it writes the merged result to the first file. That makes copies essential: use a temporary ours file until the result has been inspected and tested. A nonzero result can indicate conflicts, and the working file may contain conflict markers. Do not equate a produced file with a successful semantic merge.

Drill 16 uses a five-line base, changes the first line on one side and the last line on the other, and checks that both independent changes survive. The spacing between edits makes the textual example deliberately clear. A second useful practice is to change the same line on both sides and inspect the conflict markers. The markers identify alternative text; they do not decide which scientific assumption is correct.

**[run here]**

```bash
bash code/day0/git/drills.sh 16
```

```text
PASS 16 three-way merge-file
```

The base must be the actual common starting content. Using today's committed HEAD as a substitute when the remote copy started from an older version can produce misleading results. Preserve the original copy's commit identifier during transfer so the base can be recovered later. If you do not know the base, acknowledge the uncertainty and perform a careful manual comparison rather than inventing ancestry.

After resolving text, run the relevant tests and inspect the resulting behavior. Independent edits can merge cleanly while jointly breaking an interface: one side changes a configuration name and the other adds a consumer of the old name. Numerical research code adds another risk: two locally plausible changes can alter the experimental control and the measurement simultaneously. Compare the merged code's experimental contract, not only its syntax.

Finally, commit the reviewed result in the appropriate real development workflow when authorized, naming the evidence and origin of the remote edits. In this course all such commits remain in scratch repositories. Retain the three input copies and merge receipt in your own evidence folder until you are confident the result is correct. That gives you a small reproducible example if a later discrepancy appears.

### 3.3 Keep a run stable while development continues

> **Mental model**
>
> A running experiment needs a stable source and input snapshot. A worktree solves only the source-directory part of that requirement.

The worktree unit in week one established that two checkouts can have independent working files. Here the purpose is operational: keep one checkout fixed for a long run while another is used for authoring. Name the run branch or detached commit, assign a unique output directory, and record the exact launch command before starting. Avoid mutable relative paths that point into a different checkout's configuration or cache.

A worktree shares the repository object database and refs. History rewrites and aggressive garbage collection therefore need coordination across all worktrees. A “safe scratch branch” within the same repository is not the same as a wholly independent temporary repository. Our destructive course drills allocate independent repositories, while an ordinary run-in-progress worktree is appropriate for nondestructive parallel development. Know which isolation boundary you are relying on.

The environment is another input. A shared `.venv` can change while a job is running if packages are installed. This course forbids package installation, but your later workflow should also avoid changing a running experiment's dependencies without a deliberate plan. Record Python and package versions, the hardware, and relevant environment variables. Do not dump all environment variables because they may contain secrets; select the ones that affect the computation.

For an ML run, source stability also does not imply data stability. A dataset file overwritten in place can change between epochs. A symlink named `latest` can select a different model. A remote model name without a pinned revision can resolve differently next month. Pair the source tag with data and weight checksums or immutable storage revisions. Make the output log state those identities before the expensive computation begins.

When a job finishes, inspect the worktree's dirty state before removing it. Generated files may have been written next to source despite your intended output directory. Preserve needed evidence and verify that the run's source commit still matches the log. A clean worktree does not prove reproducibility, but an unexplained dirty worktree is a concrete reason to narrow the claim.

Your exercise is to adapt drill 12's layout on paper into a run protocol: source worktree, environment, inputs, command, output, and teardown. Explain what a simultaneous edit on the development worktree can and cannot affect. Include one counterexample, such as a shared absolute configuration file, to demonstrate that you understand the boundary rather than merely the command. Then repeat the local drill with `--keep` and inspect both directories before cleaning them up yourself.

### 3.4 CPU continuous integration as a reproducibility test

> **Mental model**
>
> Continuous integration asks whether declared source and dependencies are enough to run a stated check in a fresh environment. It does not recreate your entire workstation by implication.

**Continuous integration**, or CI, runs automated checks when source changes. Its value here is partly finding ordinary code regressions and partly revealing undeclared dependencies on a warm laptop cache, ignored assets, or local Git metadata. A workflow should state its environment and test scope clearly enough that a green result has a specific meaning. “Everything passes” is meaningless if half the required artifacts never existed on the runner and failures were broadly suppressed.

The example is [tests.yml](../code/day0/git/tests.yml). It is deliberately stored under course code, **not activated under `.github/workflows/`**. It checks out source, selects Python 3.13, sets up `uv`, caches `.venv`, installs CPU PyTorch and the declared requirements, and runs the requested CPU command. Its job timeout is 20 minutes. It sets `OMP_NUM_THREADS=4`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1` during tests. Dependency installation is part of the future hosted workflow; no packages were installed during authoring.

**[from docs]** The interfaces are documented by [actions/checkout](https://github.com/actions/checkout), [actions/setup-python](https://github.com/actions/setup-python), [actions/cache](https://github.com/actions/cache), and [uv's GitHub Actions guide](https://docs.astral.sh/uv/guides/integration/github/). The example uses established major action versions rather than claiming they are the newest available versions. They are not the newest: on 2026-12-08 the checkout README's usage example shows `actions/checkout@v7`, and uv's guide pins `astral-sh/setup-uv` v10.4.0 by commit, while the example file still names `checkout@v4` and `setup-uv@v6`. For a maintained production workflow, review updates and pin reviewed action commits according to the project's policy. The YAML was parsed locally; hosted execution remains **(unverified)**.

The cache key includes operating system, architecture, Python series, and the requirements hash. A cached virtual environment can still become stale when an unpinned dependency resolves differently or a runner image changes. Installation runs again even after a cache hit to satisfy the current requirements. A lockfile and an exact interpreter patch version would improve reproducibility further; this course preserves the repository's existing requirements contract rather than silently inventing a lockfile.

Course and shelf tests can require ignored assets. The companion [CI asset policy](../code/day0/git/ci_assets.py) explicitly marks and skips a named set of asset-contract modules only when `DAY0_CI_NO_ASSETS=1`. It prints how many checks were skipped and says this is not full-suite equivalence. It does not swallow arbitrary `FileNotFoundError` exceptions or skip every test under `code/day0`. The full laptop asset suite remains a separate acceptance obligation.

This is a conservative template, not proof that the entire repository passes in a fresh GitHub environment. Other tests can expose additional undeclared assets, platform assumptions, or missing optional dependencies. Treat the first hosted run as a diagnostic and resolve each failure explicitly. Do not respond by broadening skip rules until the badge turns green. The report distinguishes local YAML validation, course tests, and the still-unverified hosted full CPU suite.

### 3.5 Enable CI, read a failure, and keep GPU jobs elsewhere

> **Mental model**
>
> A workflow file is a program with permissions and triggers. Enabling it is a publishing action; understanding a failed job requires matching the log to its source revision.

When ready to enable the example in your own repository, review the file and companion asset policy, copy the YAML into `.github/workflows/tests.yml`, commit it through the normal reviewed workflow, and push the branch. Those activation steps are a reader procedure, **(unverified)** here, not actions taken on this program's `origin`. Keep the example copy for comparison or make the active workflow the maintained source once the project adopts it; do not let two copies drift silently.

The workflow's exact test command is `OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m pytest code/ -q --ignore=code/hf`. The optional Hugging Face integration directory is excluded as requested. The explicit asset plugin is loaded through `PYTEST_ADDOPTS` and a course-code `PYTHONPATH`. Its skip reason appears in the test report, allowing a reviewer to see the reduced scope. Offline flags affect model retrieval, not package installation earlier in the job.

**[from docs]** After a push, [`gh run list`](https://cli.github.com/manual/gh_run_list) helps identify the run, and [`gh run view`](https://cli.github.com/manual/gh_run_view) with `--log-failed` extracts failed-step logs. Check the commit identifier and event before interpreting the failure. In a pull-request workflow, the checked-out state may be a merge-related test revision rather than the exact branch tip you expected; the checkout documentation explains event-dependent behavior. Record what actually ran.

Read failures from the earliest causal error. A dependency installation error makes later missing-import messages uninformative. A missing asset is different from a numerical assertion failure. A timeout is different from a failed test. Reproduce the narrow failing test locally in an environment matching the runner before changing unrelated code. Attach the command and result to the PR so the fix has a traceable reason.

No GPU job appears in this workflow. It uses a hosted CPU runner, clears CUDA visibility, and sets none of the repository's opt-in Spark/GPU test flags. It contains no SSH command, no self-hosted runner label, and no training launch. The program's GPU validation remains a deliberate manual operation on the Spark under its lock and time limits. Do not add a self-hosted Spark runner to untrusted PR workflows merely to make hardware tests automatic.

A skipped hardware test means the CPU CI result cannot support a GPU claim. The historical GPU test record (local/historical artifact omitted) documents separate hardware evidence and its exclusions. Your own report should follow the same distinction: CPU checks passed at one revision, GPU checks ran at another specified revision, or GPU checks were not run. If those revisions differ, explain why the comparison is still meaningful or repeat the relevant validation.

### 3.6 Commit messages, evidence folders, and result tags

> **Mental model**
>
> A research commit should help a future reader connect a code change to the observation that justified it. A result tag freezes the source side of a scientific claim.

A useful convention is `kind: concrete change [work/path/]`, followed by a body explaining why the change was needed and what evidence supports it. Kinds might include `fix`, `research`, `test`, or `docs`; consistency matters more than a fashionable prefix taxonomy. The subject should say what changed, not merely “updates” or “more work.” The evidence path should contain a command, configuration, result, and interpretation rather than a pile of unindexed logs.

For example, a commit correcting a mask should say which masking behavior changed and link the failing/passing fixture. A commit changing an experiment setting should identify the control and measured outcome. A documentation-only commit can link a validation receipt or source citation rather than inventing an experiment. Keep large artifacts out of Git unless the repository's storage policy deliberately accepts them; the evidence folder can hold a manifest and concise summaries pointing to external bytes.

Create an annotated tag for every number you intend to quote in a paper, or a clearly defined result set containing those numbers. `results-v1` is the fixture name, not a universal naming scheme. A real tag message should identify the experiment, evidence folder, and scope. Tags identify source; they do not automatically capture dirty files, model downloads, or machine configuration. Record those separately and verify that the tag points at the source actually used.

**[run here]**

```bash
bash code/day0/git/drills.sh 19
bash code/day0/git/drills.sh 20
```

```text
PASS 19 annotated results tag
PASS 20 describe dirty tree
```

`git describe --always --dirty` can add a readable source label to logs. With an annotated tag nearby, it describes the relationship to that tag; `--always` supplies a fallback, and `--dirty` signals tracked working-tree differences. It is a useful breadcrumb, not a full provenance record: untracked and ignored inputs may still affect the run. Log the full commit identifier as well when ambiguity matters.

A scientific correction should produce a new evidence version. If a plotted number changes because the evaluation code was wrong, retain the old receipt with a clear superseded note, add the corrected result, and tag the corrected source. This is different from retaining a leaked credential, which must be revoked and may need history removal. Distinguish error correction from sensitive-data remediation so transparency does not become an excuse to keep secrets accessible.

At the end of a session, ask whether someone could follow the commit message to the evidence without your memory. If the path is only on a personal machine, include the storage location and access procedure in a tracked manifest. If the experiment is unfinished, say so. A provisional observation can be useful without being promoted to a paper claim.

### 3.7 Reproduce a figure from a tag

> **Mental model**
>
> Reproduction is a chain of identities: source, environment, inputs, command, and output. A tag secures one link, not the whole chain.

Start by checking out the result tag in a fresh worktree or clone. Inspect its commit and whether its source matches the evidence manifest. Restore the declared environment and inputs using pinned revisions and verified checksums. Run the recorded command into a new output directory, preserving the original result for comparison. Never overwrite the archived figure and then announce that it matches itself.

For a deterministic plotting script over a fixed table, exact output hashes may be practical, although rendering libraries and metadata can still change image bytes. For a stochastic training experiment, exact model or figure identity may be unrealistic across hardware. Define the comparison before running: perhaps a table recomputation within a numerical tolerance, or a distributional comparison across specified seeds. The Git tag tells you which implementation to test; the scientific protocol tells you what agreement means.

Drill 29 demonstrates a smaller version of this chain by creating an archive from an annotated tag and reading a known file from it. The exercise does not claim to reproduce a model or a figure. Use it to understand why a source archive can be inspected independently of the original checkout, then extend the idea to your own evidence folder. Include the plotting source and input table in the manifest even when the final PDF is ignored.

**[run here]**

```bash
bash code/day0/git/drills.sh 29
```

```text
PASS 29 archive from tag
```

A results README should distinguish raw measurements, cleaned data, derived tables, and rendered figures. Record transformations between them. If a figure uses a manually edited CSV, explain the edit or replace it with a script. Git history helps inspect changes to the table, but it does not tell you whether a cell was copied correctly from a log. Checks that recompute summaries can catch mistakes that version control faithfully preserves.

When reproducing someone else's tagged result, write down every deviation: different hardware, newer library, inaccessible dataset, shorter training, or an unavailable checkpoint. These deviations narrow the claim. “I regenerated the plot from the archived table” is valuable and much more precise than “I reproduced the paper” when training was not repeated. Link the log to [Chapter 50](50_producing_public_work.md) when preparing public work so the published artifact carries the same distinctions.

Your practice output is a miniature reproduction manifest for the Git size experiment. It should identify this course's experiment script, the random-file construction, the byte size, the bundle-derived repeats, the GC options, the metrics, and the observed timing variance. Explain why repeating with new random bytes is a replication of the procedure rather than a byte-identical restoration of the original fixture.

### 3.8 Signed commits: verify content without overstating trust

> **Mental model**
>
> A signature binds an object to a key under a verification policy. It does not prove that the code is correct, the experiment was run, or the named person personally typed every line.

Commit author and committer fields are ordinary metadata. Signing adds cryptographic evidence that someone with access to a private key signed the commit object. SSH signing uses an SSH key format; local verification also needs a policy mapping allowed identities to public keys. Hosting services can display verification based on registered keys and account metadata, but that hosted display is a separate check from local verification.

Drill 21 generates a disposable Ed25519 key inside the scratch directory, configures SSH signing only in the scratch repository, writes an allowed-signers file, creates one signed empty commit, and verifies it with `git verify-commit`. The private key is never printed and is removed with the temporary directory. It is intentionally unencrypted because it is a short-lived isolated test key, not a recommendation for protecting a persistent personal identity.

**[run here]**

```bash
bash code/day0/git/drills.sh 21
```

```text
PASS 21 SSH signed commit
```

The command notebook includes the actual verification output containing `Good "git" signature`. Its fingerprint is specific to the generated key and will differ on your run. The test proves that the local signing and verification path works in this environment. It does not prove that GitHub would mark the commit Verified, because no key was registered and no signed commit was pushed.

**[from docs]** [GitHub's signing-key setup guide](https://docs.github.com/en/authentication/managing-commit-signature-verification/telling-git-about-your-signing-key) describes `gpg.format=ssh` and the signing-key configuration. [`gh ssh-key add`](https://cli.github.com/manual/gh_ssh-key_add) supports registering public keys with the appropriate type, including signing. That account-level mutation stays help-only here because it lies outside the throwaway repository lifecycle. A real setup should use a persistent protected key and a deliberate revocation plan.

Do not confuse `--signoff` with a cryptographic signature. Sign-off adds a textual certification line under a project's contribution policy; it does not perform the SSH signing operation above. Likewise, a valid signature does not imply a trusted dependency or safe code. A reviewer still needs the diff, tests, and evidence. If the key is compromised, previously signed objects retain their mathematical signatures while the trust decision about the key changes.

History rewriting changes signed commit objects and generally invalidates or removes the old signature relationship for the replacement commits. Signed tags pointing at old objects also require a deliberate policy after a rewrite. Preserve the old verification evidence where appropriate, communicate the rewrite, and avoid presenting newly created hashes as though their old signatures automatically carried over.

### 3.9 Secrets: rotate first, then repair storage

> **Mental model**
>
> A leaked credential is an access problem before it is a history problem. Rewriting a repository cannot revoke a credential someone already copied.

Keep tokens out of source, command lines, logs, notebooks, and remote URLs. A `.env` file can be convenient for local configuration, but it needs an ignore rule and disciplined handling. Track a `.env.example` containing names and harmless placeholders, not working credentials. Negation rules can accidentally expose an example copied from a real file, so inspect staged contents rather than trusting a suffix.

A pre-commit or secret-scanning check can help catch mistakes, but no detector finds every secret or every sensitive dataset. Review diffs before publishing, especially generated logs and configuration dumps. The course's masked `gh auth status` receipt is a deliberately narrow inspection; it is not a general recommendation to copy authentication files into evidence. A private repository is still shared storage with access and retention boundaries, not a secret vault.

After an accidental commit of a credential, revoke or rotate it first. Verify that the old credential no longer works through the provider's safe management interface. Then identify where it was exposed: branches, tags, PR diffs, Actions logs, release assets, forks, local bundles, and other copies. Only after addressing active access should you rewrite the source history if needed. **[from docs]** [GitHub's sensitive-data removal guidance](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository) discusses the coordinated cleanup and limits of rewriting.

The large-file procedure is not a complete secret-remediation procedure. A weights blob is expensive data; a token can authorize external actions while you are busy cleaning Git. A bundle created before removal can preserve the secret, so store it with appropriate access restrictions and retention. If you need a forensic record, avoid casually distributing that bundle as a normal development backup.

`gh secret` stores a value for an intended service use, but the workflow that consumes it still matters. Only provide the credentials a job needs and avoid printing values. GitHub's masking is a useful last line of defense, not a way to make deliberate logging safe. Rotated secrets must be updated wherever legitimate jobs depend on them; otherwise a successful security response can leave unexplained operational failures.

Your local exercise is a response plan using a fake string, never a real token. List the provider revocation step, affected storage locations, coordinated rewrite plan, collaborator recovery plan, and verification criteria. Then run the history-purge drill with its harmless fixture and state exactly which parts of the incident response it did **not** simulate. A good report resists collapsing “blob absent from one clone” into “secret removed everywhere.”

### 3.10 The 500 MB incident as a reusable procedure

> **Mental model**
>
> Publish only after you can account for the outgoing object graph, restore the old state, verify the new state, and explain the storage policy that prevents recurrence.

The case began with a job committing a 498 MB weights file. The informal request was “get the repository onto GitHub.” The actual work required identifying historical bulk data, protecting recoverability, deciding what belonged outside Git, rewriting references, cleaning retained objects, checking integrity, and finally creating the remote. Each step had a purpose that the next step depended on. Omitting the purpose turns a successful incident response into a dangerous copy-and-paste recipe.

First, stop repository writers and inspect the current worktree and refs. Preserve uncommitted source and any assets not covered by Git. Audit reachable blob sizes and identify the commits and paths that introduced unwanted data. In this repository's historical cleanup note, the targets included `runs/karpathy2/llmc/gpt2_124M.bin` and several model-cache directories under `runs/56/` and the reference evidence tree. Their exact inclusion comes from the integration record (local/historical artifact omitted); review current paths rather than assuming a later checkout has the same problem.

Second, create a bundle outside the working repository and clone it to prove restoration. Record the original refs and inspect the needed files in the restored clone. Third, run the reviewed rewrite in an isolated copy when possible. Confirm that unwanted paths and oversized blobs are absent from the replacement history and that retained source contents and relevant tests still agree with the intended state.

Fourth, once the external backup and new history are verified, remove `refs/original`, expire reflogs, and collect garbage in the controlled repository. Check `git count-objects -vH`, the largest surviving blobs, and `git fsck`. These checks answer different questions and should all appear in the record. The historical 174-commit rewrite and 594 MB → 159 MB pack change are the supplied case figures, **(unverified)** as a fresh rerun. The smaller scratch experiment below is the new measured evidence for the mechanism.

Finally, create the private GitHub repository and push only after the audit passes. In the actual first publication, `gh repo create file.transformer --private --source=. --remote=origin --push` completed that step. It is shown as a historical command, not executed again. A future collaborator should receive the cleaned history and asset-restoration instructions. If the history had already been shared, include a coordinated reclone or transplant plan to prevent old refs from reintroducing the bulk data.

The following historical reconstruction is **[from docs]**, **(unverified)** as an exact terminal replay; the filter paths are from the integration record. Run the supplied scratch drills instead of pasting this into the program checkout:

```bash
# Historical recipe only: NOT a course execution command.
git rev-list --objects --all | git cat-file --batch-check
git bundle create /tmp/pre-publish.bundle --all
git clone /tmp/pre-publish.bundle /tmp/pre-publish-restored
git filter-branch --index-filter 'git rm -r --cached --ignore-unmatch runs/karpathy2/llmc/gpt2_124M.bin runs/56/general-cache runs/56/qwen-cache runs/research/reference/ch56/spark-20261006/general-cache runs/research/reference/ch57/spark-20261006/cache' -- --all
git for-each-ref --format='%(refname)' refs/original |
  while IFS= read -r ref; do git update-ref -d "$ref"; done
git reflog expire --expire=now --all
git gc --prune=now --aggressive
git count-objects -vH
git fsck --full
gh repo create file.transformer --private --source=. --remote=origin --push
```

There is intentionally no fabricated output under this reconstruction. See the [filter-branch manual](https://git-scm.com/docs/git-filter-branch), [bundle manual](https://git-scm.com/docs/git-bundle), and [repo-create manual](https://cli.github.com/manual/gh_repo_create) for the command contracts. The command notebook's scratch transcript supplies observed output for the repair operations without touching the real repository's history.

### 🔬 Do: predict and measure the purge

The hypothesis is that removing the only references to a known incompressible blob, then expiring retention records and collecting garbage, reduces packed storage below that blob's logical size. The **metric** is packed storage before and after, with `.pack` bytes and `count-objects -vH` reported separately. The timing metric is elapsed wall-clock seconds for garbage collection. The **variance** source is operating-system scheduling and filesystem/cache behavior across three independent clones of the same backed-up fixture; report the range and sample SD, not an invented confidence interval from repeated timing of an already-cleaned repository.

**Prediction: ____ (write it in your log before running).** Predict the final pack size and the direction of change. State whether you mean decimal MB, binary MiB, or exact bytes. The fixture commits **60,000,000 random bytes**, makes five subsequent commits, and packs the source repository. Each repeat clones the same bundle, removes the weights path from every selected ref, drops original refs, expires reflogs, and times a fresh GC. The random file is created locally and is never pushed. Random bytes avoid the misleading compression of a zero-filled file; their exact contents are not a scientific seed-controlled model input.

The control is the packed fixture before removal. The experimental variable is reachability of the weights blob after the rewrite and retention cleanup. The three repeats reuse the same starting bundle, not a progressively cleaned repository. Every repeat checks that the blob cannot be read, `fsck` succeeds, and the final pack is below 60,000,000 bytes. The **falsifier** is a pack that does not fall below the blob's size after the claimed purge. What would change your mind? A surviving ref to the blob, a failed object-absence check, or evidence that another large object explains the remaining storage would force a revised explanation.

Reader command, using your own prediction and a fresh output path; the identical script was **[run here]** with the author path and prediction shown in the pasted receipt below:

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git/experiment.py \
  --out work/day0/git-size-01 \
  --prediction 'Write your numeric prediction here before measuring.'
```

Do not leave the placeholder as your prediction. The author invocation used `runs/gitcourse/evidence/size`; your work belongs under `work/day0/`. The program creates its Git repositories under `/tmp` and deletes them after saving measurements. It refuses to overwrite `prediction.txt`, preserving the order of prediction and observation.

Fill this table from your own result JSON:

| Repeat | Before size-pack | After size-pack | Final .pack bytes | GC seconds | Blob absent? | fsck passed? |
|---|---|---|---|---|---|---|
| 1 | record | record | record | record | record | record |
| 2 | same baseline | record | record | record | record | record |
| 3 | same baseline | record | record | record | record | record |

Ask why `size-pack` is larger than the `.pack` file alone, why the old bundle still contains the weights, and why an ordinary new commit deleting the file would not produce the same result. Distinguish reclamation in the rewritten clone from total disk use including backups. Do not delete the backup to improve a graph of savings; state the storage boundary honestly.

### 📓 Act: the researcher's log

Write `work/day0/git.md` with Date, Question, Prediction, Design, Result, Surprise, Open question, and Next action. Include the command, source revision, machine, byte units, before/after measurements, three timings, mean and sample SD, and the object-absence and integrity checks. Score your prediction as hit, near, or miss using a tolerance chosen before inspecting results. A correct direction with a wildly wrong magnitude is useful evidence about your model, not a reason to rewrite the prediction afterward.

Keep the prediction timestamp or the script's preserved prediction file. Explain the difference between a repeat from the original bundle and running GC three times on the same cleaned directory. State whether your conclusion concerns reachable history, on-disk object retention, working files, or total storage including backups. These distinctions should appear in the claim itself, not be hidden in a footnote after an overbroad conclusion.

Open questions: how would delta-compressible checkpoints change the size prediction? How would a shared collaborator ref preserve the unwanted object? What additional artifacts would you need to reproduce a tagged figure after losing the laptop? Connect the last question to [Chapter 50](50_producing_public_work.md) and the collaboration question to [Chapter 51](51_contributing_to_open_source.md). Choose one next experiment, such as retaining a backup ref intentionally and testing whether the blob survives GC.

**Submit for critique:** paste your log entry, a short abstract of the measured result, and the result table into Claude or Codex using [the critique prompt](../code/research/critique_prompt.md) and [rubric](../code/research/rubric.md). Record the critique and your response in the same log. Do not submit a copy of the author receipt as your experiment. A useful response identifies one claim you narrowed, one design weakness you accept or dispute with evidence, and the next action that resolves the most important uncertainty.

## Drill ladder: thirty checked scenarios

The wrapper allocates a fresh temporary repository for each scenario. Use `--keep` when you want to inspect a fixture afterward; its printed path tells you exactly where to work. By default, cleanup removes the temporary repository after the assertions pass or fail. No scenario depends on a previous scenario's state. This independence lets you repeat a difficult recovery without accidentally testing the wrong history.

For each row, first predict the state after the named operation. Then run the scenario number, read the implementation in `drills.py`, and explain the assertion in ordinary language. Finally, rebuild the situation manually in a fresh scratch repository. The automated ladder demonstrates a solution; your manual repeat tests whether you can choose that solution without being told the next command.

| # | Scenario | Reader challenge | Check that makes it concrete |
|---|---|---|---|
| 1 | Objects and index | Predict committed, staged, and working contents separately | Object types and index contents differ as intended |
| 2 | Detached HEAD, get back | Preserve a detached commit before leaving | Rescue branch names its exact commit |
| 3 | Wrong branch committed | Move the work without losing it | Experiment keeps the file; main returns to base |
| 4 | Ignore negation | Keep a tiny fixture while ignoring weights | Positive match and exception exit status |
| 5 | Already tracked | Stop future tracking without deleting local bytes | Index omits path, old commit still contains it |
| 6 | Bundle restore | Prove the backup before changing history | Restored HEAD equals source HEAD |
| 7 | Purge a file from history | Remove reachability and retained bytes | Blob lookup fails; kept file survives; fsck passes |
| 8 | Recover deleted branch | Locate the tip after deleting its name | Recovered branch contains the discovery |
| 9 | Undo hard reset | Recover a committed result from the reflog | Restored content matches saved result |
| 10 | Stash untracked work | Include an untracked notebook intentionally | File disappears into stash and returns |
| 11 | Stash conflict | Explain why pop did not discard the stash | Conflict stages exist and entry remains |
| 12 | Worktree | Edit a run checkout independently | Original checkout retains its bytes |
| 13 | Bisect breaking commit | Find the planted regression automatically | Bisect bad ref equals known culprit |
| 14 | Cherry-pick | Transfer a fix onto a changed base | Content arrives with a different commit identity |
| 15 | Revert merge | Choose the mainline parent deliberately | Tree matches baseline; merge remains in ancestry |
| 16 | Three-way file merge | Combine independent machine edits | Both edits survive in merged content |
| 17 | Abort conflict | Return to a known pre-merge state | Topic tip equals saved tip after abort |
| 18 | Bad rebase | Abort a conflicting replay | Original branch tip is restored |
| 19 | Results tag | Annotate a scientific source snapshot | Tag object dereferences to intended commit |
| 20 | Describe in a log | Detect tracked edits after tagging | Description includes the dirty suffix |
| 21 | SSH signing | Sign and verify with a disposable key | Local verifier reports a good Git signature |
| 22 | Lost-found | Rescue unreachable but unpruned work | fsck exposes tip; rescue branch restores file |
| 23 | Local fork proposal | Push a proposal to a separate bare repository | Remote advertises proposal branch |
| 24 | Stale force lease | Refuse to overwrite unseen remote work | Push exits nonzero after another clone advances |
| 25 | Remote-tracking ref | Observe local knowledge of a remote update | Tracking tip moves after successful push |
| 26 | Rename history | Follow a file across a rename | Original commit appears in followed log |
| 27 | Restore index separately | Unstage without discarding working edits | Staged diff empty; working bytes preserved |
| 28 | Binary identity | Show names are not part of blob content | Two equal byte sequences share an object ID |
| 29 | Archive from tag | Package the recorded source snapshot | Archive member has the expected bytes |
| 30 | PR from a fork preflight | Separate local mechanics from hosted submission | Local branch checked; hosted PR explicitly help-only |

**[run here]**

```bash
OMP_NUM_THREADS=4 bash code/day0/git/drills.sh all
```

```text
PASS 01 objects and index
PASS 02 detached HEAD get back
PASS 03 wrong branch committed
PASS 04 ignore negation
PASS 05 stop tracking
PASS 06 bundle restore
PASS 07 purge history
PASS 08 recover deleted branch
PASS 09 reflog undo reset
PASS 10 stash untracked
PASS 11 stash conflict retains entry
PASS 12 parallel worktree
PASS 13 bisect breaking commit
PASS 14 cherry-pick evidence
PASS 15 revert merge
PASS 16 three-way merge-file
PASS 17 conflict abort
PASS 18 rebase recovery
PASS 19 annotated results tag
PASS 20 describe dirty tree
PASS 21 SSH signed commit
PASS 22 lost-found recovery
PASS 23 local fork proposal
PASS 24 lease rejects stale push
PASS 25 remote tracking is local
PASS 26 rename history
PASS 27 restore index separately
PASS 28 binary content identity
PASS 29 archive from tag
Hosted PR: help-only; local fork branch and base checked.
PASS 30 PR from a fork preflight
```

## Troubleshooting index

Start with the smallest diagnostic that distinguishes two plausible causes. Preserve recovery information before trying a destructive repair. These rows are an index into the course, not permission to apply every repair to the program checkout.

| # | Symptom | Distinction to check | Next action and course unit |
|---|---|---|---|
| 1 | Deleted file still makes push too large | Checkout versus reachable history | Audit blobs across all refs; §1.2 |
| 2 | Ignore rule does nothing | Tracked versus untracked | Inspect index, then deliberate cached removal; §1.3 |
| 3 | Negated fixture still ignored | Excluded parent versus child pattern | Inspect rule provenance and parent traversal; §1.3 |
| 4 | Disk remains large after rewrite | New refs versus retained original refs | Enumerate refs/original before cleanup; §1.7 |
| 5 | GC keeps unwanted blob | Ref/reflog reachability versus loose storage | Inventory refs and reflogs; §1.7 |
| 6 | Bundle will not clone | Complete versus prerequisite-dependent bundle | Verify bundle prerequisites before rewriting; §1.5 |
| 7 | HEAD detached | Commit identity versus branch name | Create a rescue branch before leaving; §1.8 |
| 8 | Commit on wrong branch | Unpublished pointer move versus shared correction | Preserve tip and choose reset or revert; §1.10 |
| 9 | Branch deleted | Name removed versus object pruned | Inspect reflog and name surviving tip; §1.8 |
| 10 | Rebase produced wrong result | In-progress versus completed rebase | Abort or inspect saved original tip; §1.8 |
| 11 | Stash missed notebook | Tracked versus untracked stash scope | Inspect stash options and untracked files; §1.8 |
| 12 | Stash pop conflicted | Apply failure versus stash deletion | Resolve state and check retained entry; §1.8 |
| 13 | Bisect finds environment break | Testable revision versus product failure | Use documented skip decisions; §1.9 |
| 14 | Bisect HEAD seems wrong | Last test versus identified culprit | Inspect bad ref and bisect output; §1.9 |
| 15 | Worktree branch already checked out | Shared refs versus independent directory | Use a separate branch or detached run commit; §3.3 |
| 16 | Merge-file produces markers | Text conflict versus valid combined behavior | Resolve deliberately and test semantics; §3.2 |
| 17 | Auth works but push fails | API identity versus transport permission | Check account, remote protocol, helper; §2.1 |
| 18 | Repo delete denied | Confirmation versus authorization | Inspect scope; use help fallback; §2.3 |
| 19 | PR includes unrelated history | Wrong base or head | Compare explicit base/head before submission; §2.5 |
| 20 | PR has no checks | Missing workflow versus passing tests | Inspect Actions configuration; §2.5 |
| 21 | Code search returns nothing | Index availability versus file existence | Inspect a clone at the exact revision; §2.9 |
| 22 | CI lacks PDFs or checkpoints | Declared input versus local cache | Fetch verified assets or report explicit skip; §3.4 |
| 23 | Spark tests fail after rsync | Mirror selection versus clone contents | Compare tracked inputs and extra assets; §3.1 |
| 24 | Signature cannot be verified | Signature bytes versus trusted signer policy | Check allowed signers and key registration separately; §3.8 |
| 25 | Token accidentally committed | Live access versus stored historical bytes | Revoke/rotate first, then coordinated cleanup; §3.9 |

## Git cheat table

These are operation reminders for a verified scratch directory or an authorized real workflow. The command notebook supplies executed examples for the local operations. Placeholder names represent your inspected state; they are not commands to paste into the tutorial repository.

| Command shape | Question it answers or change it makes | Verification |
|---|---|---|
| `git cat-file -t OBJECT` | What kind of object is this? | commit, tree, blob, or tag |
| `git cat-file -p OBJECT` | What are its contents or links? | Inspect tree/parent or file bytes |
| `git rev-list --objects --all` | What is reachable from refs? | Compare object IDs before/after |
| `git count-objects -vH` | How is object storage packed? | Separate loose, pack, and working bytes |
| `git check-ignore -v PATH` | Which ignore rule applies? | Read rule source and negation |
| `git rm --cached PATH` | Stop tracking a working file | Working file exists; staged deletion |
| `git bundle create BACKUP --all` | Save reachable history and refs | Clone and inspect backup |
| `git filter-branch --index-filter ... -- --all` | Build replacement history | Audit removed and retained content |
| `git for-each-ref refs/original` | Find saved pre-rewrite refs | Review exact names before deleting |
| `git reflog` | Find previous local ref values | Identify and preserve desired tip |
| `git fsck --lost-found` | Find surviving unreachable objects | Inspect before making a rescue ref |
| `git fsck --full` | Check object integrity/connectivity | Read output and exit status |
| `git gc --prune=now --aggressive` | Repack and immediately prune | Only isolated verified purge; measure |
| `git worktree add -b RUN PATH` | Give a run an independent checkout | Inspect worktree list and source |
| `git bisect run COMMAND` | Search history with a test | Preserve bad ref and decision log |
| `git cherry-pick COMMIT` | Apply one recorded change here | Inspect resulting diff and tests |
| `git revert -m 1 MERGE` | Counteract a merge relative to parent 1 | Inspect parents first and final tree |
| `git merge-file OURS BASE THEIRS` | Combine edits from common content | Check conflicts and behavior |
| `git stash push -u` | Store tracked and untracked WIP | Inspect stash; ignored files excluded |
| `git tag -a results-v1 -m MESSAGE` | Name a source result snapshot | Dereference tag and inspect message |
| `git describe --always --dirty` | Label tracked source state | Also record full commit and inputs |
| `git verify-commit HEAD` | Verify signature under local policy | Key, identity, and good signature |
| `git archive --format=tar TAG` | Package a tracked tree | Inspect archive and external inputs |
| `git push --force-with-lease REMOTE BRANCH` | Rewrite with expected-remote guard | Coordinate and inspect expected tip |

## gh cheat table

All commands below have **[run here]** help receipts in the notebook or complete help log. Rows marked “live run” were also exercised once against the throwaway repository (gh_live.txt (local/historical artifact omitted)). Hosted behaviors not exercised are **[from docs]**, **(unverified)**, with the linked manual for each command family. No generic dry-run promise is made: not every `gh` command has one, and a nominal dry-run can still have side effects such as pushing a branch in some workflows. This course uses `--help` when it cannot establish a complete cleanup lifecycle.

| Command family | Purpose | Manual / evidence boundary |
|---|---|---|
| `gh auth login` | Browser or token authentication | [login](https://cli.github.com/manual/gh_auth_login); help-only |
| `gh auth status` | Account, protocol, masked credential state | [status](https://cli.github.com/manual/gh_auth_status); real masked run |
| `gh auth setup-git` | Configure Git credential helper | [setup-git](https://cli.github.com/manual/gh_auth_setup-git); help-only |
| `gh repo create` | Create hosted repository from selected source | [create](https://cli.github.com/manual/gh_repo_create); live run |
| `gh repo clone` | Clone hosted source locally | [clone](https://cli.github.com/manual/gh_repo_clone); live run |
| `gh repo view` | Inspect repository metadata | [view](https://cli.github.com/manual/gh_repo_view); live run, then failed after deletion |
| `gh repo edit` | Edit repository settings | [edit](https://cli.github.com/manual/gh_repo_edit); live run |
| `gh repo delete ... --yes` | Confirm deletion of explicit target | [delete](https://cli.github.com/manual/gh_repo_delete); live run after scope refresh |
| `gh issue create/list/view/close` | Track a problem through its lifecycle | [issue](https://cli.github.com/manual/gh_issue); live run |
| `gh label create` | Define issue/PR classification | [label](https://cli.github.com/manual/gh_label_create); live run |
| `gh pr create --draft --fill` | Open proposal with generated starting text | [create](https://cli.github.com/manual/gh_pr_create); live run, same-repository head |
| `gh pr view/checks` | Inspect proposal and CI state | [checks](https://cli.github.com/manual/gh_pr_checks); live run |
| `gh pr review` | Comment, approve, or request changes | [review](https://cli.github.com/manual/gh_pr_review); live run, comment only |
| `gh pr merge` | Integrate according to permitted strategy | [merge](https://cli.github.com/manual/gh_pr_merge); live run, squash |
| `gh release create` | Publish tag-associated notes and assets | [release](https://cli.github.com/manual/gh_release_create); live run |
| `gh gist create/delete` | Share and remove separate log object | [gist](https://cli.github.com/manual/gh_gist); outside repo lifecycle |
| `gh api --paginate --jq FILTER` | Read API pages and select JSON fields | [api](https://cli.github.com/manual/gh_api); live run, read-only |
| `gh run list/view --log-failed` | Inspect Actions and failed steps | [run](https://cli.github.com/manual/gh_run); live `list` printed nothing; `view` help-only |
| `gh secret set/list/delete` | Manage secret value and metadata | [secret](https://cli.github.com/manual/gh_secret); live run, harmless value |
| `gh repo fork` | Create a hosted contribution namespace | [fork](https://cli.github.com/manual/gh_repo_fork); local analogue only |
| `gh search code` | Search indexed source | [search](https://cli.github.com/manual/gh_search_code); help-only |
| `gh extension list/install` | Inspect or install additional CLI code | [extension](https://cli.github.com/manual/gh_extension); no install |
| `gh ssh-key add` | Register public authentication/signing key | [key](https://cli.github.com/manual/gh_ssh-key_add); help-only |

## ✅ Check yourself

1. Why can two filenames share one blob identifier? *Names live in trees; the blob stores content. Equal bytes can reuse the same blob.*
2. Why does deleting a weights file today not fix an oversized historical push? *Earlier reachable commits still point to its tree and blob.*
3. What does an ignore rule do to an already tracked file? *It does not remove it from the index or history; deliberate cached removal only changes future snapshots.*
4. What does cloning a bundle prove, and what does it not prove? *It tests restoration of the bundled Git history; it does not restore ignored datasets, credentials, or external LFS payloads automatically.*
5. Why might a rewrite leave disk usage unchanged? *Original refs, reflogs, or other references can retain the old objects, and collection may not yet have repacked or pruned them.*
6. Do all trees remain identical after removing weights from history? *No. Affected trees change; retained content and unaffected subtrees can remain identical. Parent changes also alter descendant commit IDs.*
7. When can reflog fail to rescue an edit? *If the bytes were never stored in Git, or the relevant records and objects have already expired and been pruned.*
8. What does the stale-lease drill establish? *A force-with-lease push rejects an unexpected remote tip in that fixture; it does not authorize rewriting shared work.*
9. Why did the first run create no throwaway GitHub repository? *The observed credential lacked deletion scope, so the authorized help-only fallback avoided an unproven cleanup lifecycle. The live run happened only after the scope was added.*
10. Why is a gist not covered by repository deletion? *It is a separate hosted object and requires its own deletion and proof.*
11. Why can CPU CI pass while a Spark claim remains unverified? *The CI environment and selected tests do not execute the separately gated GPU experiment or necessarily include its assets.*
12. What is the first action after a real token is committed? *Revoke or rotate the credential, then investigate and clean historical copies; rewriting alone cannot revoke access.*

## Evidence notebook: actual commands and outputs

The following receipts are **[run here]**. The audit is read-only against the tutorial checkout. All mutation receipts below come from independently allocated `/tmp/day0-git-*` repositories. The displayed temporary paths are actual paths from the run and are already cleaned up. Do not try to enter them now; use the wrapper to create your own fixture. Output labeled `(no output; exit 0)` is an annotation for a silent successful command, not text produced by Git.

### Read-only repository audit

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git/repo_audit.py .
```

```text
Reachable blobs: 18660
Largest blobs: bytes | object | introduction commit | path
7175565 | b9f34638e672 | 5a65ec52059e | 'code/evals/suite/goldens/translation.pt'
5096858 | dbf737ff4dd7 | 9f889f427063 | 'runs/57/checkpoint.json'
3190685 | 5d4e8523e795 | ed74311ff61b | 'prereq/projects/07_numerical_svd/results.json'
3078226 | 079a8fb71b26 | d92009f25188 | 'runs/fix/baseline.json'
2852160 | 82e80792b0b6 | eb8706cc9303 | 'runs/review/codex.log'
2851014 | 2480eda368b6 | 0431cbf915d4 | 'runs/57/codex.log'
2392492 | a2d54b37341a | fed1bba23aaf | 'runs/63/sources/swebench.txt'
2292390 | c7b1108d5ed0 | ed74311ff61b | 'prereq/research/neural_networks/generalization/results.json'
2248928 | f37a11b9e535 | 8f4fb6b70e0e | 'code/nvidia/runs_ch32/mem_10M.pickle'
2132732 | 0cf3440a8c32 | fbb579043f00 | 'runs/spark_runs/codex.log'
1968010 | 00120b2b0340 | 4ea01c1134c8 | 'courses/islp/code/upstream/book_images/Cape_Weaver.jpg'
1954489 | a9664f9dd5f2 | 59645696cb7f | 'runs/craft/codex.log'
1919755 | 0b00149d30b3 | e2d39e4c5eb8 | 'courses/thornton_uci/cosmos_python/code/~thornton/cosmos/Lab5/Francisella.txt'
1841129 | 97db97943dc4 | 4ea01c1134c8 | 'courses/boyd_convex_optimization/code/upstream/julia/B_matrix_deconv_data.jl'
1798538 | 40e3b73a2d4e | 011aed8398e5 | 'runs/integration3/codex.log'
1779652 | 49450c99d944 | fed1bba23aaf | 'runs/58/codex.log'
1717153 | 2efdfa6fc565 | 35ff7a5ac952 | 'paper/10_cited_in_chapters/extraction.json'
1699099 | bba9df1d2b95 | 4ea01c1134c8 | 'courses/islp/code/upstream/book_images/Hawk_cropped.jpg'
1694016 | abdbe0671d36 | 71f83b390ca8 | 'runs/papers_08/codex.log'
1671853 | 31349551d90c | fed1bba23aaf | 'runs/59/model_cache/models--Qwen--Qwen3-0.6B/blobs/31349551d90c7606f325fe0f11bbb8bd5fa0d7c7'
Directory | tracked bytes | ignored bytes | untracked bytes | missing tracked
(root) | 106320 | 0 | 0 | 0
.hypothesis | 0 | 129342 | 0 | 0
.pytest_cache | 0 | 140545 | 0 | 0
.ruff_cache | 0 | 728 | 0 | 0
.venv | 0 | 2893132324 | 0 | 0
code | 14254627 | 245455764 | 15477 | 0
courses | 206730939 | 2386788833 | 0 | 0
notebooks | 3856007 | 61981 | 0 | 0
paper | 4753745 | 1299599603 | 0 | 0
prereq | 15345637 | 119900766 | 0 | 0
research_notes | 159961 | 0 | 0 | 0
runs | 206749255 | 11283451307 | 323624 | 1
tutorial | 19658256 | 0 | 0 | 0
Above 50 MiB: 0; above 100 MiB: 0
Scope: objects reachable from --all; disk totals exclude .git; ignored files are not historical objects.
```

The directory totals are a snapshot before the course draft was complete. They count present working-file bytes by top-level directory, classify tracked/ignored/untracked paths through Git, do not follow symlinks, and exclude `.git`. One tracked path was missing locally; this is reported rather than silently assigned a size. These are not additive estimates of historical pack contribution. A large ignored cache explains disk use without explaining reachable Git history.

### Three independent size trials

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git/experiment.py --out runs/gitcourse/evidence/size --prediction 'Each purged pack will be below 10000 bytes; GC below 1 second, with nonzero timing spread.'
```

```text
Prediction recorded before measurement: Each purged pack will be below 10000 bytes; GC below 1 second, with nonzero timing spread.
Before:
count: 0
size: 0 bytes
in-pack: 19
packs: 1
size-pack: 57.24 MiB
prune-packable: 0
garbage: 0
size-garbage: 0 bytes
Trial 1: gc=0.008205 seconds pack=1257 bytes
count: 0
size: 0 bytes
in-pack: 18
packs: 1
size-pack: 2.77 KiB
prune-packable: 0
garbage: 0
size-garbage: 0 bytes
Trial 2: gc=0.008229 seconds pack=1257 bytes
count: 0
size: 0 bytes
in-pack: 18
packs: 1
size-pack: 2.77 KiB
prune-packable: 0
garbage: 0
size-garbage: 0 bytes
Trial 3: gc=0.008434 seconds pack=1257 bytes
count: 0
size: 0 bytes
in-pack: 18
packs: 1
size-pack: 2.77 KiB
prune-packable: 0
garbage: 0
size-garbage: 0 bytes
GC mean=0.008289 seconds; sample SD=0.000126 seconds
PASS: bundle clone matched HEAD; blob absent; fsck passed; all packs below 60000000 bytes
```

The 60,000,000-byte fixture appears as 57.24 MiB before removal. The final `.pack` files are 1,257 bytes each, while Git reports 2.77 KiB for packed storage including index overhead. The three timings are observations on this laptop, not a promised performance bound. The pre-rewrite bundle retained the unwanted bytes until the temporary experiment directory was removed; the claim concerns the rewritten clones, not simultaneous elimination of every backup.

### Remote lifecycle boundary

```bash
gh repo view learner/day0-git-drill-2026-10-07
```

```text
GraphQL: Could not resolve to a Repository with the name 'learner/day0-git-drill-2026-10-07'. (repository)
exit=1
```

In the first (help-only) run this was an absence check. In the live run the same failing view came *after* a successful `gh repo delete --yes` inside the cleanup trap, followed by `gh api repos/…` returning HTTP 404, so there it is deletion proof. The two runs are kept apart in the evidence directory: gh.txt (local/historical artifact omitted) (fallback) and gh_live.txt (local/historical artifact omitted) (live).

### Scratch command notebook

These are the actual commands behind the thirty checked scenarios. Each group starts from a newly created empty directory. The wrapper supplies a local fixture identity and disables global Git configuration; it creates files through Python as described in `drills.py`. Thus the command sequence must be read with the fixture source, not pasted as an independent file-creation script. Failed operations are intentional only where the scenario tests rejection or recovery. These thirty receipts were regenerated on 2026-12-08 with Git 2.47.3. The fixture's default commit message had changed from `[runs/research/day0/]` to `[work/day0/]`, and a commit's identifier depends on its message, so the earlier hashes no longer matched the commands shown. The fixture pins author, committer and dates, so your hashes should equal these wherever the files and messages are the same; the signing fingerprint in scenario 21 and the temporary paths will differ. The first authoring trace, with the old message, is git_commands.jsonl (local/historical artifact omitted).

#### Scenario 01: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 1.

```text
working directory: /tmp/day0-git-j23o7xsk/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git cat-file -t 937b2bf7a41fa778a4784d10fb0726f5aca255b3
commit
exit=0
$ git cat-file -t 'HEAD^{tree}'
tree
exit=0
$ git cat-file -t HEAD:data
blob
exit=0
$ git add data
(no output)
exit=0
$ git show :data
staged
exit=0
$ git show HEAD:data
base
exit=0
```

#### Scenario 02: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 2.

```text
working directory: /tmp/day0-git-tsuefc0c/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git switch --detach 937b2bf7a41fa778a4784d10fb0726f5aca255b3
HEAD is now at 937b2bf base
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
3a59f8e00c334431903db15e796808fc10a84503
exit=0
$ git switch -c rescue
Switched to a new branch 'rescue'
exit=0
$ git rev-parse rescue
3a59f8e00c334431903db15e796808fc10a84503
exit=0
$ git switch main
Switched to branch 'main'
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
```

#### Scenario 03: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 3.

```text
working directory: /tmp/day0-git-rknwi673/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
bcadddd79bfe8a7a49b261bd0c3cf2c2202858ac
exit=0
$ git branch experiment bcadddd79bfe8a7a49b261bd0c3cf2c2202858ac
(no output)
exit=0
$ git reset --hard 937b2bf7a41fa778a4784d10fb0726f5aca255b3
HEAD is now at 937b2bf base
exit=0
$ git show experiment:experiment
keep
exit=0
$ git rev-parse main
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
```

#### Scenario 04: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 4.

```text
working directory: /tmp/day0-git-2w8304sh/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git check-ignore -v large.pt
.gitignore:1:*.pt	large.pt
exit=0
$ git check-ignore tiny.pt
(no output)
exit=1
```

#### Scenario 05: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 5.

```text
working directory: /tmp/day0-git-qr_4ln7l/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git rm --cached data
rm 'data'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
ab91ad13ad4020bc7765662d5a3f8b4cd61e97a9
exit=0
$ git ls-files data
(no output)
exit=0
$ git show 937b2bf7a41fa778a4784d10fb0726f5aca255b3:data
base
exit=0
```

#### Scenario 06: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 6.

```text
working directory: /tmp/day0-git-_57p_xm5/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git bundle create /tmp/day0-git-_57p_xm5/backup.bundle --all
(no output)
exit=0
working directory: /tmp/day0-git-_57p_xm5
$ git clone -q /tmp/day0-git-_57p_xm5/backup.bundle restored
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
exit=0
working directory: /tmp/day0-git-_57p_xm5/restored
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
```

#### Scenario 07: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 7.

```text
working directory: /tmp/day0-git-lvie9aif/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
8650d7f8f4dd105aeacb83e020548d9c96f8ef88
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
6b7e94141f23c55322dffcdab7a0d2bf9731c61f
exit=0
$ git rev-parse HEAD:weights.bin
84ed8f9fc6ffa86015184f2926801180227e421d
exit=0
$ git filter-branch --index-filter 'git rm --cached --ignore-unmatch weights.bin' -- --all

Rewrite 937b2bf7a41fa778a4784d10fb0726f5aca255b3 (1/3) (0 seconds passed, remaining 0 predicted)    
Rewrite 8650d7f8f4dd105aeacb83e020548d9c96f8ef88 (2/3) (0 seconds passed, remaining 0 predicted)    rm 'weights.bin'

Rewrite 6b7e94141f23c55322dffcdab7a0d2bf9731c61f (3/3) (0 seconds passed, remaining 0 predicted)    rm 'weights.bin'

Ref 'refs/heads/main' was rewritten
exit=0
$ git for-each-ref '--format=%(refname)' refs/original
refs/original/refs/heads/main
exit=0
$ git update-ref -d refs/original/refs/heads/main
(no output)
exit=0
$ git reflog expire --expire=now --all
(no output)
exit=0
$ git gc --prune=now
(no output)
exit=0
$ git rev-list --objects --all
7d5716efc0ee4f766cda8dfe7da7a04cd1f89b52
be783a7ab690565b396bbade9e8c9fe9f4a15906
937b2bf7a41fa778a4784d10fb0726f5aca255b3
286a511ac496b90fcac146362a19039d4f6e1db8 
df967b96a579e45a18b8251732d16804b2e56a55 data
396a0ba2698c6a26f17a1e0141f9d1e7a6a56d46 keep
2afe35078ec4b13a9604de7506b2c2af6925d201 
exit=0
$ git cat-file -e 84ed8f9fc6ffa86015184f2926801180227e421d
(no output)
exit=1
$ git fsck --full
(no output)
exit=0
```

#### Scenario 08: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 8.

```text
working directory: /tmp/day0-git-q0i2xlne/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git switch -c lost
Switched to a new branch 'lost'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
57fdcde065781f02c77862048416934a82dc4a22
exit=0
$ git switch main
Switched to branch 'main'
exit=0
$ git branch -D lost
Deleted branch lost (was 57fdcde).
exit=0
$ git reflog --format=%H
937b2bf7a41fa778a4784d10fb0726f5aca255b3
57fdcde065781f02c77862048416934a82dc4a22
937b2bf7a41fa778a4784d10fb0726f5aca255b3
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git branch recovered 57fdcde065781f02c77862048416934a82dc4a22
(no output)
exit=0
$ git show recovered:discovery
42
exit=0
```

#### Scenario 09: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 9.

```text
working directory: /tmp/day0-git-b029ziih/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
781216d655363b8c5e8271716a093986449f4c70
exit=0
$ git reset --hard 937b2bf7a41fa778a4784d10fb0726f5aca255b3
HEAD is now at 937b2bf base
exit=0
$ git reflog --format=%H
937b2bf7a41fa778a4784d10fb0726f5aca255b3
781216d655363b8c5e8271716a093986449f4c70
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git reset --hard 781216d655363b8c5e8271716a093986449f4c70
HEAD is now at 781216d evidence: fixture [work/day0/]
exit=0
```

#### Scenario 10: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 10.

```text
working directory: /tmp/day0-git-446xzgqy/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git stash push -u -m notebook
Saved working directory and index state On main: notebook
exit=0
$ git stash pop
Already up to date.
On branch main
Untracked files:
  (use "git add <file>..." to include in what will be committed)
	note

nothing added to commit but untracked files present (use "git add" to track)
Dropped refs/stash@{0} (a5284a6e856f2d6d4a824b555236d6a31c87af9a)
exit=0
```

#### Scenario 11: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 11.

```text
working directory: /tmp/day0-git-6in9jr5o/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git stash push
Saved working directory and index state WIP on main: 937b2bf base
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
ba0510382eb7ffcd290b4a781ecb6cc940248e8d
exit=0
$ git stash pop
Auto-merging data
CONFLICT (content): Merge conflict in data
On branch main
Unmerged paths:
  (use "git restore --staged <file>..." to unstage)
  (use "git add <file>..." to mark resolution)
	both modified:   data

no changes added to commit (use "git add" and/or "git commit -a")
The stash entry is kept in case you need it again.
exit=1
$ git stash list
stash@{0}: WIP on main: 937b2bf base
exit=0
$ git ls-files -u
100644 df967b96a579e45a18b8251732d16804b2e56a55 1	data
100644 80858c1ab821392fd59a897dbaedd7d07e1ac403 2	data
100644 589fc734369035b1ef572fd16f8d4f3461e0f551 3	data
exit=0
```

#### Scenario 12: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 12.

```text
working directory: /tmp/day0-git-banald2y/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git worktree add -b run /tmp/day0-git-banald2y/run
Preparing worktree (new branch 'run')
HEAD is now at 937b2bf base
exit=0
$ git worktree list
/tmp/day0-git-banald2y/repo  937b2bf [main]
/tmp/day0-git-banald2y/run   937b2bf [run]
exit=0
```

#### Scenario 13: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 13.

```text
working directory: /tmp/day0-git-0wy0se1n/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'test fixture'
(no output)
exit=0
$ git rev-parse HEAD
233363b4cd5fa98500b107f3595fdc65b4978155
exit=0
$ git rev-parse HEAD
233363b4cd5fa98500b107f3595fdc65b4978155
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'step 0'
(no output)
exit=0
$ git rev-parse HEAD
241ba7db6f7ea302e788ef6e5eb51425214a1797
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'step 1'
(no output)
exit=0
$ git rev-parse HEAD
85da88c016fd64a837455933c423852776c677f4
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'step 2'
(no output)
exit=0
$ git rev-parse HEAD
714e587691cfe9ab19eb7f4905557155bb91565e
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'step 3'
(no output)
exit=0
$ git rev-parse HEAD
cf0c4e0d8b652dd35e02f2f6ffebf5d5b830a698
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'step 4'
(no output)
exit=0
$ git rev-parse HEAD
eddafb6e1b429ec7bc7549a0239eb42278ec3349
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'step 5'
(no output)
exit=0
$ git rev-parse HEAD
d1ac2b1110364cd29bbed210aed4f70e6f9ba0c5
exit=0
$ git bisect start HEAD 233363b4cd5fa98500b107f3595fdc65b4978155
Bisecting: 2 revisions left to test after this (roughly 2 steps)
[714e587691cfe9ab19eb7f4905557155bb91565e] step 2
exit=0
$ git bisect run sh test.sh
running 'sh' 'test.sh'
Bisecting: 0 revisions left to test after this (roughly 1 step)
[85da88c016fd64a837455933c423852776c677f4] step 1
running 'sh' 'test.sh'
714e587691cfe9ab19eb7f4905557155bb91565e is the first bad commit
commit 714e587691cfe9ab19eb7f4905557155bb91565e
Author: Day0 <day0@example.invalid>
Date:   Wed Oct 7 12:00:00 2026 +0000

    step 2

 data | 2 +-
 1 file changed, 1 insertion(+), 1 deletion(-)
bisect found first bad commit
exit=0
$ git rev-parse refs/bisect/bad
714e587691cfe9ab19eb7f4905557155bb91565e
exit=0
$ git bisect reset
Previous HEAD position was 85da88c step 1
Switched to branch 'main'
exit=0
```

#### Scenario 14: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 14.

```text
working directory: /tmp/day0-git-yt3uyaya/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git switch -c fix
Switched to a new branch 'fix'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
282fa50b70dd13a39c407739a5ea62931cb6cc9e
exit=0
$ git switch main
Switched to branch 'main'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
baa0a99d2ce517da05719ce101012addbfec0d39
exit=0
$ git cherry-pick 282fa50b70dd13a39c407739a5ea62931cb6cc9e
[main ce1de45] evidence: fixture [work/day0/]
 Date: Wed Oct 7 12:00:00 2026 +0000
 1 file changed, 1 insertion(+)
 create mode 100644 fix
exit=0
$ git rev-parse HEAD
ce1de451720cb62a94b8a2438657731840dbc37e
exit=0
```

#### Scenario 15: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 15.

```text
working directory: /tmp/day0-git-l4uul2um/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git switch -c feature
Switched to a new branch 'feature'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
6489babbff0c32c5b8dd2b5492b912f6d436752b
exit=0
$ git switch main
Switched to branch 'main'
exit=0
$ git merge --no-ff feature -m merge
Merge made by the 'ort' strategy.
 feature | 1 +
 1 file changed, 1 insertion(+)
 create mode 100644 feature
exit=0
$ git rev-parse HEAD
8d46f1e83e95b9bc2ba52e4eee5bf9e13ed412b7
exit=0
$ git revert -m 1 --no-edit 8d46f1e83e95b9bc2ba52e4eee5bf9e13ed412b7
[main 4a77fe1] Revert "merge"
 Date: Wed Oct 7 12:00:00 2026 +0000
 1 file changed, 1 deletion(-)
 delete mode 100644 feature
exit=0
$ git rev-parse 'HEAD^{tree}'
2afe35078ec4b13a9604de7506b2c2af6925d201
exit=0
$ git rev-parse '937b2bf7a41fa778a4784d10fb0726f5aca255b3^{tree}'
2afe35078ec4b13a9604de7506b2c2af6925d201
exit=0
$ git rev-list HEAD
4a77fe15f139194525f8319417c2ab197ff8380c
8d46f1e83e95b9bc2ba52e4eee5bf9e13ed412b7
937b2bf7a41fa778a4784d10fb0726f5aca255b3
6489babbff0c32c5b8dd2b5492b912f6d436752b
exit=0
```

#### Scenario 16: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 16.

```text
working directory: /tmp/day0-git-4ljahqls/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git merge-file ours base theirs
(no output)
exit=0
```

#### Scenario 17: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 17.

```text
working directory: /tmp/day0-git-milqdql9/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git switch -c topic
Switched to a new branch 'topic'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
3f83bdb34136120107fc87b9caf99a631ec19457
exit=0
$ git switch main
Switched to branch 'main'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
7527f6dd1428ebf456a0035feb0b2e49add08819
exit=0
$ git switch topic
Switched to branch 'topic'
exit=0
$ git merge main
Auto-merging data
CONFLICT (content): Merge conflict in data
Automatic merge failed; fix conflicts and then commit the result.
exit=1
$ git merge --abort
(no output)
exit=0
$ git rev-parse HEAD
3f83bdb34136120107fc87b9caf99a631ec19457
exit=0
```

#### Scenario 18: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 18.

```text
working directory: /tmp/day0-git-4dgyje5k/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git switch -c topic
Switched to a new branch 'topic'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
3f83bdb34136120107fc87b9caf99a631ec19457
exit=0
$ git switch main
Switched to branch 'main'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
7527f6dd1428ebf456a0035feb0b2e49add08819
exit=0
$ git switch topic
Switched to branch 'topic'
exit=0
$ git rebase main
Rebasing (1/1)
Auto-merging data
CONFLICT (content): Merge conflict in data
error: could not apply 3f83bdb... evidence: fixture [work/day0/]
hint: Resolve all conflicts manually, mark them as resolved with
hint: "git add/rm <conflicted_files>", then run "git rebase --continue".
hint: You can instead skip this commit: run "git rebase --skip".
hint: To abort and get back to the state before "git rebase", run "git rebase --abort".
hint: Disable this message with "git config advice.mergeConflict false"
Could not apply 3f83bdb... evidence: fixture [work/day0/]
exit=1
$ git rebase --abort
(no output)
exit=0
$ git rev-parse HEAD
3f83bdb34136120107fc87b9caf99a631ec19457
exit=0
```

#### Scenario 19: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 19.

```text
working directory: /tmp/day0-git-62vnwcfu/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git tag -a results-v1 -m 'CPU fixture evidence work/day0/'
(no output)
exit=0
$ git cat-file -t results-v1
tag
exit=0
$ git rev-parse 'results-v1^{}'
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
```

#### Scenario 20: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 20.

```text
working directory: /tmp/day0-git-k9rb3_sx/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git tag -a results-v1 -m evidence
(no output)
exit=0
$ git describe --always --dirty
results-v1-dirty
exit=0
```

#### Scenario 21: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 21.

```text
working directory: /tmp/day0-git-jix57ro4/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
working directory: /tmp/day0-git-jix57ro4
$ ssh-keygen -q -t ed25519 -N '' -f /tmp/day0-git-jix57ro4/signing
(no output)
exit=0
working directory: /tmp/day0-git-jix57ro4/repo
$ git config gpg.format ssh
(no output)
exit=0
$ git config user.signingkey /tmp/day0-git-jix57ro4/signing
(no output)
exit=0
$ git config gpg.ssh.allowedSignersFile /tmp/day0-git-jix57ro4/allowed
(no output)
exit=0
$ git commit --allow-empty -S -m signed
[main fb6c2a8] signed
exit=0
$ git verify-commit HEAD
Good "git" signature for day0@example.invalid with ED25519 key SHA256:EXAMPLE_FINGERPRINT
exit=0
```

#### Scenario 22: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 22.

```text
working directory: /tmp/day0-git-zwkr9fk8/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
7dc3ebea0b74e5769ba5833ccfc7266371478d10
exit=0
$ git reset --hard 937b2bf7a41fa778a4784d10fb0726f5aca255b3
HEAD is now at 937b2bf base
exit=0
$ git reflog expire --expire=now --all
(no output)
exit=0
$ git fsck --lost-found
dangling commit 7dc3ebea0b74e5769ba5833ccfc7266371478d10
exit=0
$ git branch rescue 7dc3ebea0b74e5769ba5833ccfc7266371478d10
(no output)
exit=0
$ git show rescue:lost
research
exit=0
```

#### Scenario 23: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 23.

```text
working directory: /tmp/day0-git-vq_r2vfj/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
working directory: /tmp/day0-git-vq_r2vfj
$ git clone -q --bare /tmp/day0-git-vq_r2vfj/repo /tmp/day0-git-vq_r2vfj/remote.git
(no output)
exit=0
working directory: /tmp/day0-git-vq_r2vfj/repo
$ git remote add scratch /tmp/day0-git-vq_r2vfj/remote.git
(no output)
exit=0
$ git fetch scratch
From /tmp/day0-git-vq_r2vfj/remote
 * [new branch]      main       -> scratch/main
exit=0
$ git switch -c proposal
Switched to a new branch 'proposal'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
9f5f06c8075695981aab8aacbc74af730a338df1
exit=0
$ git push scratch proposal
To /tmp/day0-git-vq_r2vfj/remote.git
 * [new branch]      proposal -> proposal
exit=0
$ git ls-remote --heads scratch
937b2bf7a41fa778a4784d10fb0726f5aca255b3	refs/heads/main
9f5f06c8075695981aab8aacbc74af730a338df1	refs/heads/proposal
exit=0
```

#### Scenario 24: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 24.

```text
working directory: /tmp/day0-git-v_3gy03u/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
working directory: /tmp/day0-git-v_3gy03u
$ git clone -q --bare /tmp/day0-git-v_3gy03u/repo /tmp/day0-git-v_3gy03u/remote.git
(no output)
exit=0
working directory: /tmp/day0-git-v_3gy03u/repo
$ git remote add scratch /tmp/day0-git-v_3gy03u/remote.git
(no output)
exit=0
$ git fetch scratch
From /tmp/day0-git-v_3gy03u/remote
 * [new branch]      main       -> scratch/main
exit=0
working directory: /tmp/day0-git-v_3gy03u
$ git clone -q /tmp/day0-git-v_3gy03u/remote.git /tmp/day0-git-v_3gy03u/other
(no output)
exit=0
working directory: /tmp/day0-git-v_3gy03u/other
$ git add .
(no output)
exit=0
$ git commit -qm other
(no output)
exit=0
$ git push origin main
To /tmp/day0-git-v_3gy03u/remote.git
   937b2bf..bffdfc2  main -> main
exit=0
working directory: /tmp/day0-git-v_3gy03u/repo
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
69469d2c790714f806980102f6512d361ebe441b
exit=0
working directory: /tmp/day0-git-v_3gy03u/other
$ git rev-parse HEAD
bffdfc25782e63652b5846b85882491c8b79f02a
exit=0
working directory: /tmp/day0-git-v_3gy03u/repo
$ git push --force-with-lease scratch main
To /tmp/day0-git-v_3gy03u/remote.git
 ! [rejected]        main -> main (stale info)
error: failed to push some refs to '/tmp/day0-git-v_3gy03u/remote.git'
exit=1
working directory: /tmp/day0-git-v_3gy03u/remote.git
$ git rev-parse refs/heads/main
bffdfc25782e63652b5846b85882491c8b79f02a
exit=0
```

#### Scenario 25: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 25.

```text
working directory: /tmp/day0-git-swm4_5hm/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
working directory: /tmp/day0-git-swm4_5hm
$ git clone -q --bare /tmp/day0-git-swm4_5hm/repo /tmp/day0-git-swm4_5hm/remote.git
(no output)
exit=0
working directory: /tmp/day0-git-swm4_5hm/repo
$ git remote add scratch /tmp/day0-git-swm4_5hm/remote.git
(no output)
exit=0
$ git fetch scratch
From /tmp/day0-git-swm4_5hm/remote
 * [new branch]      main       -> scratch/main
exit=0
$ git rev-parse scratch/main
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
a67790471073b217a1388fab91f26b83759dad45
exit=0
$ git push scratch main
To /tmp/day0-git-swm4_5hm/remote.git
   937b2bf..a677904  main -> main
exit=0
$ git rev-parse scratch/main
a67790471073b217a1388fab91f26b83759dad45
exit=0
```

#### Scenario 26: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 26.

```text
working directory: /tmp/day0-git-w1_lse7p/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git mv data renamed
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm rename
(no output)
exit=0
$ git rev-parse HEAD
87911fcd2d42125c7a152f5cd300ed0799d90e77
exit=0
$ git log --follow --format=%s -- renamed
rename
base
exit=0
```

#### Scenario 27: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 27.

```text
working directory: /tmp/day0-git-_39yp3pi/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git add data
(no output)
exit=0
$ git restore --staged data
(no output)
exit=0
$ git diff --cached
(no output)
exit=0
```

#### Scenario 28: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 28.

```text
working directory: /tmp/day0-git-jgcf66jy/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
2277edd21950115bbabfa73c55aa902f446ca904
exit=0
$ git rev-parse HEAD:a.bin
c86626638e0bc8cf47ca49bb1525b40e9737ee64
exit=0
$ git rev-parse HEAD:b.bin
c86626638e0bc8cf47ca49bb1525b40e9737ee64
exit=0
```

#### Scenario 29: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 29.

```text
working directory: /tmp/day0-git-10fpa6p6/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git tag -a results-v1 -m result
(no output)
exit=0
$ git archive --format=tar -o /tmp/day0-git-10fpa6p6/results.tar results-v1
(no output)
exit=0
```

#### Scenario 30: command receipt

**[run here]**; fixture implementation: `drills.py`, scenario 30.

```text
working directory: /tmp/day0-git-qz7pli65/repo
$ git init -q -b main
(no output)
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm base
(no output)
exit=0
$ git rev-parse HEAD
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
working directory: /tmp/day0-git-qz7pli65
$ git clone -q --bare /tmp/day0-git-qz7pli65/repo /tmp/day0-git-qz7pli65/remote.git
(no output)
exit=0
working directory: /tmp/day0-git-qz7pli65/repo
$ git remote add scratch /tmp/day0-git-qz7pli65/remote.git
(no output)
exit=0
$ git fetch scratch
From /tmp/day0-git-qz7pli65/remote
 * [new branch]      main       -> scratch/main
exit=0
$ git switch -c proposal
Switched to a new branch 'proposal'
exit=0
$ git add .
(no output)
exit=0
$ git commit -qm 'evidence: fixture [work/day0/]'
(no output)
exit=0
$ git rev-parse HEAD
9f5f06c8075695981aab8aacbc74af730a338df1
exit=0
$ git push scratch proposal
To /tmp/day0-git-qz7pli65/remote.git
 * [new branch]      proposal -> proposal
exit=0
$ git ls-remote --heads scratch
937b2bf7a41fa778a4784d10fb0726f5aca255b3	refs/heads/main
9f5f06c8075695981aab8aacbc74af730a338df1	refs/heads/proposal
exit=0
$ git merge-base scratch/main proposal
937b2bf7a41fa778a4784d10fb0726f5aca255b3
exit=0
$ git rev-list --count scratch/main..proposal
1
exit=0
```

### Installed gh help receipts

**[run here]** Excerpts below preserve each command’s observed usage line. Full descriptions and options are in the unabridged help log (local/historical artifact omitted). These receipts validate installed syntax only; no hosted success is implied.

```bash
gh auth login --help
```

```text
gh auth login [flags]
```

```bash
gh auth status --help
```

```text
gh auth status [flags]
```

```bash
gh auth setup-git --help
```

```text
gh auth setup-git [flags]
```

```bash
gh repo create --help
```

```text
gh repo create [<name>] [flags]
```

```bash
gh repo clone --help
```

```text
gh repo clone <repository> [<directory>] [-- <gitflags>...]
```

```bash
gh repo view --help
```

```text
gh repo view [<repository>] [flags]
```

```bash
gh repo edit --help
```

```text
gh repo edit [<repository>] [flags]
```

```bash
gh repo delete --help
```

```text
gh repo delete [<repository>] [flags]
```

```bash
gh repo fork --help
```

```text
gh repo fork [<repository>] [-- <gitflags>...] [flags]
```

```bash
gh repo deploy-key add --help
```

```text
gh repo deploy-key add <key-file> [flags]
```

```bash
gh label create --help
```

```text
gh label create <name> [flags]
```

```bash
gh issue create --help
```

```text
gh issue create [flags]
```

```bash
gh issue list --help
```

```text
gh issue list [flags]
```

```bash
gh issue view --help
```

```text
gh issue view {<number> | <url>} [flags]
```

```bash
gh issue close --help
```

```text
gh issue close {<number> | <url>} [flags]
```

```bash
gh pr create --help
```

```text
gh pr create [flags]
```

```bash
gh pr view --help
```

```text
gh pr view [<number> | <url> | <branch>] [flags]
```

```bash
gh pr checks --help
```

```text
gh pr checks [<number> | <url> | <branch>] [flags]
```

```bash
gh pr review --help
```

```text
gh pr review [<number> | <url> | <branch>] [flags]
```

```bash
gh pr merge --help
```

```text
gh pr merge [<number> | <url> | <branch>] [flags]
```

```bash
gh pr ready --help
```

```text
gh pr ready [<number> | <url> | <branch>] [flags]
```

```bash
gh release create --help
```

```text
gh release create [<tag>] [<files>...]
```

```bash
gh release view --help
```

```text
gh release view [<tag>] [flags]
```

```bash
gh gist create --help
```

```text
gh gist create [<filename>... | -] [flags]
```

```bash
gh gist delete --help
```

```text
gh gist delete {<id> | <url>} [flags]
```

```bash
gh api --help
```

```text
gh api <endpoint> [flags]
```

```bash
gh run list --help
```

```text
gh run list [flags]
```

```bash
gh run view --help
```

```text
gh run view [<run-id>] [flags]
```

```bash
gh secret set --help
```

```text
gh secret set <secret-name> [flags]
```

```bash
gh secret list --help
```

```text
gh secret list [flags]
```

```bash
gh secret delete --help
```

```text
gh secret delete <secret-name> [flags]
```

```bash
gh search code --help
```

```text
gh search code <query> [flags]
```

```bash
gh extension list --help
```

```text
gh extension list [flags]
```

```bash
gh extension install --help
```

```text
gh extension install <repository> [flags]
```

```bash
gh ssh-key add --help
```

```text
gh ssh-key add [<key-file>] [flags]
```

### Course verification receipts

**[run here]** These gates validate the local course artifacts, not a hosted Actions run. The thread audit's course-specific result is 100/100 under the Day 0 two-block convention.

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/day0/git -q -p no:cacheprovider
```

```text
........................................                                 [100%]
40 passed in 1.90s
```

```bash
OMP_NUM_THREADS=4 .venv/bin/python code/research/thread_audit.py --min 95
```

```text
file                                                           kind       score  missing

105 lessons scored; mean 100.0; 0 below 70
```

```bash
OMP_NUM_THREADS=4 .venv/bin/python runs/integration2/check_links.py
```

```text
Checked 5414 local paths in 115 files (fragments excluded).
0 missing targets.
```

## Sources

Every page below was opened on 2026-12-08 and compared with the sentence that relies on it. The Git pages were also compared with the local Git 2.47.3 manual pages. The checked phrases are in sources_checked.md (local/historical artifact omitted).

**Primary sources**

1. Git project, [git-filter-branch](https://git-scm.com/docs/git-filter-branch). Warning that recommends git-filter-repo, `refs/original/`, `--index-filter`, and the checklist for shrinking a repository. Used in §1.6, §1.7, §3.10.
2. Git project, [git-bundle](https://git-scm.com/docs/git-bundle). A bundle holds refs and the commits reachable from them, not the index, stash, configuration or hooks; a range bundle needs its prerequisite commits; a bundle can be cloned. Used in §1.5.
3. Git project, [gitignore](https://git-scm.com/docs/gitignore) and [git-check-ignore](https://git-scm.com/docs/git-check-ignore). Tracked files are unaffected; `!` negation; no re-include under an excluded parent directory; exit status 0 or 1. Used in §1.3.
4. Git project, [git-count-objects](https://git-scm.com/docs/git-count-objects). Meaning of `size-pack` and `-H`. Used in §1.2. The manual does not say that `size-pack` includes pack index files; the lesson's statement rests on the measured 1,257-byte pack against 2.77 KiB.
5. Git project, [git-stash](https://git-scm.com/docs/git-stash). `--include-untracked`, `--all`, and a conflicting `pop` keeping the entry. Used in §1.8.
6. Git project, [git-fsck](https://git-scm.com/docs/git-fsck). `--lost-found`, dangling objects, reflogs counted as heads. Used in §1.7, §1.8.
7. Git project, [git-worktree](https://git-scm.com/docs/git-worktree). Shared refs, per-worktree `HEAD` and index. Used in §1.9, §3.3.
8. Git project, [git-bisect](https://git-scm.com/docs/git-bisect). Exit codes for `bisect run`, including 125 to skip. Used in §1.9.
9. Git project, [git-revert](https://git-scm.com/docs/git-revert). `-m parent-number` and the effect on later merges. Used in §1.10.
10. Git project, [git-merge-file](https://git-scm.com/docs/git-merge-file). Result goes into the first file; exit value counts conflicts. Used in §3.2.
11. Git project, [git-push](https://git-scm.com/docs/git-push). The three forms of `--force-with-lease` and the background-fetch caveat. Used in §2.6.
12. Git project, [git-describe](https://git-scm.com/docs/git-describe). `--dirty`, `--always`, annotated tags by default. Used in §3.6.
13. GitHub Docs, [About large files on GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github). 50 MiB warning, 100 MiB block, 1 GB and 5 GB repository guidance. Used in §1.4.
14. GitHub Docs, [Git Large File Storage billing](https://docs.github.com/en/billing/concepts/product-billing/git-lfs). Storage and bandwidth billing; each changed version counts in full. Used in §1.4.
15. GitHub Docs, [Managing deploy keys](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/managing-deploy-keys). Single-repository SSH key, read-only by default. Used in §2.2.
16. GitHub Docs, [Linking a pull request to an issue](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue). Closing keywords work only for pull requests into the default branch. Used in §2.5.
17. GitHub Docs, [About protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches) and [Managing a branch protection rule](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/managing-a-branch-protection-rule). Named protection settings and where push restrictions are offered. Used in §2.6.
18. GitHub Docs, [Configuring issue templates](https://docs.github.com/en/communities/using-templates-to-encourage-useful-issues-and-pull-requests/configuring-issue-templates-for-your-repository). `.github/ISSUE_TEMPLATE`, Markdown templates and YAML issue forms. Used in §2.4.
19. GitHub Docs, [REST API endpoints for issues](https://docs.github.com/en/rest/issues/issues#list-repository-issues). Pull requests are returned as issues; `per_page` default 30, maximum 100. Used in §2.8.
20. GitHub Docs, [Events that trigger workflows](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows). For `pull_request`, the tested commit is the merge commit of `refs/pull/N/merge`; secrets are not passed to runs from forks. Used in §2.8, §3.5.
21. GitHub Docs, [Telling Git about your signing key](https://docs.github.com/en/authentication/managing-commit-signature-verification/telling-git-about-your-signing-key). `gpg.format ssh`, `user.signingkey`; SSH signature verification needs Git 2.34 or later. Used in §3.8.
22. GitHub Docs, [Removing sensitive data from a repository](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository). Revoke or rotate first; forks, other clones, cached views and pull-request refs keep the data. Used in §3.9.
23. GitHub CLI manual: [auth login](https://cli.github.com/manual/gh_auth_login), [auth setup-git](https://cli.github.com/manual/gh_auth_setup-git), [repo create](https://cli.github.com/manual/gh_repo_create), [repo delete](https://cli.github.com/manual/gh_repo_delete), [pr create](https://cli.github.com/manual/gh_pr_create), [pr checks](https://cli.github.com/manual/gh_pr_checks), [pr merge](https://cli.github.com/manual/gh_pr_merge), [release create](https://cli.github.com/manual/gh_release_create), [gist create](https://cli.github.com/manual/gh_gist_create), [api](https://cli.github.com/manual/gh_api), [run view](https://cli.github.com/manual/gh_run_view), [secret set](https://cli.github.com/manual/gh_secret_set), [ssh-key add](https://cli.github.com/manual/gh_ssh-key_add). Flags and scope statements in Week 2 and §3.8. The online manual describes the newest release; the installed version here is gh 2.46.0, whose own help text is pasted above.
24. Hugging Face, [Download files from the Hub](https://huggingface.co/docs/huggingface_hub/guides/download). The `revision` parameter. Used in §1.4.
25. Astral, [Using uv in GitHub Actions](https://docs.astral.sh/uv/guides/integration/github/), and the [actions/checkout README](https://github.com/actions/checkout). Current action versions, `fetch-depth`, `persist-credentials`. Used in §3.4.

**Secondary sources to expand with**

- Scott Chacon and Ben Straub, *Pro Git*, 2nd edition, especially the chapters “Git Internals” and “Git Tools”: <https://git-scm.com/book/en/v2>.
- MIT, *The Missing Semester of Your CS Education*, the version-control lecture; mirrored notes are described in [courses/missing_semester/](https://missing.csail.mit.edu/).
- Elijah Newren, the git-filter-repo manual, for a modern rewrite tool: <https://github.com/newren/git-filter-repo>.

**Unverified claims**

- The historical cleanup figures (498 MB file, 174 commits, 594 MB → 159 MB) remain a supplied case record, as the introduction says.
- Inline links that were not reopened on 2026-12-08: `gh repo clone`, `gh repo view`, `gh repo edit`, `gh repo fork`, `gh issue`, `gh pr view`, `gh pr review`, `gh gist delete`, `gh run list`, `gh search code`, `gh extension`, the notifications endpoint, actions/setup-python and actions/cache. Their installed help text is in the receipts above; the online wording was not rechecked.
- Hosted behaviour of the example workflow, a pull request from a fork, deploy-key registration, and GitHub's “Verified” badge were not exercised.

Next: [Chapter 50: Producing public work →](50_producing_public_work.md)
