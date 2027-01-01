# Pipeline, architecture and maintenance guide

## Scope and architecture

file.transformer course. First-party course spans mathematical foundations, neural networks, implementation chapters, research craft and interactive teaching labs. `tutorial/` explains concepts, `code/` contains reference implementations, `notebooks/` and `prereq/` support practice, `interactive/` is the offline lab surface. [PUBLIC_EDITION.md](PUBLIC_EDITION.md), [AUTHORING.md](AUTHORING.md), [MENTOR.md](MENTOR.md) and [README.md](README.md) describe the public edition and learning workflow. `paper/PDF-MANIFEST.tsv` and `paper/PDF-REVIEW.json` track reviewed PDF metadata, not a blanket license grant. `courses/README.md` describes the course shelf.

This page records the committed workflow, source checks and branch policy, not a guarantee that all teaching materials, dependencies, hardware or external services have been tested. Read [README.md](README.md) and [AGENTS.md](AGENTS.md) before changes. Configuration reviewed 2027-01-01 at [514946272a58](https://github.com/tbols2721/file.transformer-course/tree/514946272a58723238ba6c8a821b271f75bcf537).

## CI workflow and scope

[Offline source integrity](.github/workflows/source-integrity.yml) triggers on pull requests, pushes to main, and manual dispatch. One job `static` on Ubuntu 24.04, timeout 10 minutes, checks out the reviewed snapshot through a SHA-pinned Actions checkout with `persist-credentials: false`, then runs `python3 .github/check_source.py`. Workflow permissions are `contents: read`. There is no build, test-execution, release, signing, deployment or publication job. Manual dispatch only repeats the static checker.

[Source integrity scope](.github/SOURCE-INTEGRITY.md): `.github/`, only top-level `code/*.py` (not recursively every `code/` file), `interactive/`, `README.md`, `PUBLIC_EDITION.md`, `paper/PDF-REVIEW.json`, `paper/PDF-MANIFEST.tsv`, `paper/README.md`, `courses/README.md`, and `PIPELINE.md`. `actions/checkout` uses non-cone sparse checkout over these exact allowed paths (the new doc is added explicitly). The checker enumerates all tracked paths to validate manifest membership without materializing PDF bytes. Other curriculum content, notebooks and heavy artifacts are outside the CI's checked source scope.

## Local checks and dependencies

Use Python 3.11+ (standard library including tomllib), Git and Bash in an isolated source checkout. The check is a safe static entry point, without model/runtime imports or training.

```sh
python3 .github/check_source.py
git diff --check
```

Use the static checker from a sparse checkout as defined by the workflow. For a fresh maintenance clone, request `git clone --filter=blob:none --no-checkout` and set non-cone sparse checkout to the exact workflow patterns before materializing files. Never initialize external LFS/model downloads. README's CPU Python environment/requirements, PyTorch/NumPy and course Makefile are for separately reviewed learning/testing tasks, not required or installed by this pipeline.

## Security, provenance and known limitations

The checker enumerates tracked paths, rejects unsafe/symlink paths within the configured text scope, reads UTF-8 text and fails on selected high-confidence credential signatures (credential type and filename only, value withheld). Its self-test uses synthetic signatures. It parses Python AST, JSON/notebook structure, TOML and shell syntax, but does not execute course or model code, validate YAML semantics or check every possible security issue. It does not scan history, ignored files, all possible credential formats or binary inputs. No dedicated Gitleaks, CodeQL, dependency/advisory or runner OS vulnerability scan is configured. Do not call a green static result a complete security audit.

The manifest checker validates safe relative tracked paths, `.pdf` suffix, declared HTTPS URL host without URL credentials, lowercase 64-hex digest syntax, integer-like size/page strings, duplicate path detection and duplicate-reference hash consistency. The review JSON must be a list; reviewed path, declared source and staged hash/size must match its manifest record. This is metadata consistency only: it does not open, hash, fetch or certify PDF content or source rights. Do not full-checkout or download course/PDF artifacts merely to test a docs change. Do not claim mathematical correctness, actual notebook execution or coverage of the full course from this small scoped job.

No custom secret name is referenced by the workflow. Only GitHub's implicit short-lived checkout token is used under contents-read permissions with no retention; do not print it or add broad credentials. No cloud API key, model provider key, learner data, credentials, private paths or real outputs belong in source or test logs. If a credential is confirmed exposed, revoke or rotate it and separately review history. Preserve source notices and original license terms; do not infer redistribution permission from an existing URL, hash or public repository.

## Protected branch and release policy

Main has active default-branch deletion/non-fast-forward protections. The Verified merge checks ruleset requires normal pull requests, resolved review threads, and successful up-to-date `static` check; the approval count is zero but independent review remains normal project practice. There are no bypass actors. Version-tag patterns `v*`, `rust-v*` and numeric-leading tags cannot be updated/deleted. No version or release is created for a documentation change.

A main merge publishes the reviewed source/documentation, not automated training, cloud deployment, package publication, or PDF rebuild. Preserve the current public-edition provenance and rights records; `paper` metadata checks cannot establish permission to redistribute, verify hashes of local files or validate a release. Review any authorized additions through their own publication gate. Do not import private study records or replicate external course mirrors.

## Failure handling

Inspect the exact failing job and its candidate SHA. Fix the underlying invalid path, parsing error, manifest inconsistency or confirmed credential problem; never add an ignore pattern to conceal an actual finding. If a legitimate new document is added, extend only the exact intended scope entry, not the broad scope or credential rules. Revalidate before normal PR merge and verify main checks separately. Revert through a reviewed PR instead of rewriting history. Keep previous known-good source, current local data, rights metadata and learner state intact. Document what was actually checked and what was outside scope.
