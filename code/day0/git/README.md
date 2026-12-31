# Day 0 Git course tools

From the tutorial repository root:

```bash
OMP_NUM_THREADS=4 bash code/day0/git/drills.sh all
OMP_NUM_THREADS=4 .venv/bin/python code/day0/git/repo_audit.py .
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/day0/git -q -p no:cacheprovider
```

All drills use new `/tmp/day0-git-*` repositories. Pass a number from 1 to 30
instead of `all`; add `--keep` to inspect a retained fixture. `--list` prints the
ladder. No drill requires the network. Scenario 30 checks a local fork analogue
and explicitly does not submit a hosted PR.

`repo_audit.py` is read-only. It reports reachable blobs, one topological
introduction for each largest blob, and present tracked/ignored/untracked bytes
by top-level directory. `--json` provides structured output. It does not inspect
secrets or read ignored files' contents. It does stat their sizes.

`experiment.py --out work/day0/git-size-01 --prediction 'YOUR PREDICTION'`
records the prediction before measuring three independent bundle-cloned purges.
It creates a 60,000,000-byte random fixture and removes temporary repositories
after saving results. Use a fresh output directory on every attempt.

`gh_drill.sh` defaults to `--help-only`. `--live` requires an observed
`delete_repo` scope, the expected account, and API proof that the dated throwaway
name is absent. Otherwise it falls back to help or refuses. A preexisting
repository is never reused or deleted. Gists, forks, extensions, and account
keys remain help-only because they fall outside that repository lifecycle.
The first authoring run lacked the deletion scope and fell back to help
(`runs/gitcourse/evidence/gh.txt`). After `gh auth refresh -s delete_repo` the
live sequence ran once on 2026-10-07 (`runs/gitcourse/evidence/gh_live.txt`).
Read the course before enabling it on your own account.

`tests.yml` is an inactive workflow example. Review it, then copy it to
`.github/workflows/tests.yml` in a separately authorized publishing workflow.
`ci_assets.py` explicitly skips named local-asset test modules only when its
workflow opts in. It reports the reduced scope; hosted full-suite execution is
unverified. No packages were installed while authoring these tools.
