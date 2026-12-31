# Project 07 staging-to-publication mapping candidate

This document proposes a concrete package; it does not authorize canonical
copies or mark textbook publication complete. The independently accepted
science receipt (local/historical artifact omitted) binds five scientific
files and the initial journal (not included in this public edition). New learner docs, demo and portability
tool need independent review. Final destination is proposed as
`projects/07_numerical_svd/`; it is named here as text, not a link to an absent file.

## Byte-preserving copy inventory

| Existing staging item | Proposed final relative item | Required handling |
| --- | --- | --- |
| svd.py | svd.py | identical accepted bytes |
| test_svd_development.py | test_svd_development.py | identical accepted bytes |
| fixtures.py | fixtures.py | identical accepted bytes |
| PROTOCOL.md | PROTOCOL.md | identical historical frozen protocol |
| experiment.py | experiment.py | identical accepted runner |
| results.json | results.json | identical initial 368-event JSONL journal |
| evidence/ | evidence/ | copy original receipt/guidance bytes unchanged |
| prestudy_failures/ | prestudy_failures/ | retain exact failed candidate archives and development notes |
| demo.py | demo.py | separate learner review; unchanged after acceptance |
| DEMO_EVIDENCE.json | DEMO_EVIDENCE.json | preserve actual stage stdout/commands as historical metadata |
| replay_portable.py | replay_portable.py | separate relocation-tool review |
| README.md, REPORT.md | same filenames | stage links resolve now; remap root prerequisite links explicitly at final copy, then re-review docs |
| PUBLICATION_MAPPING.md | PUBLICATION_MAPPING.md | preserve mapping/provenance or explicitly approved final addendum |

The stage-to-root prerequisite prefix `../../../` in new learner/report Markdown
becomes `../../` at the proposed final directory. This transformation concerns
new documentation only, never the five scientific files or recorded journal.
The original frozen protocol's plain staging paths are historical guidance
identifiers, not runtime dependencies; byte-identical guidance is packaged in
evidence/ (not included in public edition). No path substitutions occur inside the approved protocol,
approval JSON, source hashes, input hashes, observations, or failed scientific archives.

## Why an ordinary moved --check needs explicit handling

The accepted runner resolves its colocated five files via `Path(__file__)`,
so source hashes and fixture imports work from any directory. The approved plan
does not hash BASE's absolute path. However, the initial journal stores an
absolute path to the original approval receipt. `experiment.main --check`
compares the entire receipt metadata, including that path. Passing a copied
byte-identical receipt at its new location therefore fails that comparison.
This fact must not be concealed by rewriting the journal, copying modified
scientific source, creating staging symlinks, or depending on the original tree.

The concrete [replay_portable.py](replay_portable.py) candidate handles this
single portability distinction transparently. It checks exact six accepted
file hashes, original approval and acceptance hashes, structured source/plan
binding and journal/observation seals. It keeps the original receipt path solely
as historical metadata after verifying that the locally read receipt differs
from recorded receipt metadata in **that path alone**. The unchanged approved
runner's preflight and collector then execute against the colocated package.
Its entire observation comparison is unchanged; it never rewrites any artifact.
This is reviewed-workflow provenance handling, not a claim of protection from
hostile local processes or an attempt to reinterpret scientific outcomes.

Default execution is inspection only. Full `--replay` remains explicit and
requires separate relocation-tool acceptance before use. The original direct
runner is retained as recorded; no new --write is part of publication.

## Current staged commands and observed evidence

From the repository root, these commands are executable now:

```console
.venv/bin/python -B staging/math/project07/demo.py
.venv/bin/python -B staging/math/project07/replay_portable.py
```

From an external working directory:

```console
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/staging/math/project07/demo.py
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/staging/math/project07/replay_portable.py
```

The hand demo's actual stdout is in [DEMO_EVIDENCE.json](DEMO_EVIDENCE.json).
Stage root/external execution and package inspection do not establish actual
final-directory imports or replay. No full relocation replay has been executed
by this author before separate tooling review. Accepted original root/external
scientific replay is recorded in the report (not included in public edition).

## Required final-location audit after authorized copy

The integration owner must first preserve every accepted source/result/receipt
hash listed in the report and approve the new learner/replay files. Then copy
only this package to the proposed final directory and independently validate:

1. Exact byte matches for six scientific artifacts, receipts, and failed archives;
   unchanged whole plan hash and journal/observation seals.
2. No absent stage-only imports, symlinks or working-directory assumptions; use
   the actual final path, with imports in isolated Python from `/tmp`.
3. Root and external hand-demo stdout equals accepted demonstration evidence;
   each shown import and factor shape matches the final script.
4. Default portable inspection passes at the actual final path, without importing
   principal fixtures or decomposing them.
5. Separately authorized final-path portable `--replay` compares the entire
   initial observation, including runtime, all factors and every failure gate;
   input/source/journal hashes before/after remain unchanged.
6. Wrong receipt/source/plan and changed journal controls reject before collection;
   a historical-path distinction alone is the only relocation metadata adjustment.
7. Markdown links resolve after explicit new-document prefix remapping. Original
   lesson070, code/demo/exercises/solutions/protocol/report/evidence links are
   discoverable through integration-owned textbook navigation, with desktop
   source rendering, math-first placement, native controls and link verification.

The proposed final commands, shown as text until the copy is authorized, are:

```console
.venv/bin/python -B projects/07_numerical_svd/demo.py
.venv/bin/python -B projects/07_numerical_svd/replay_portable.py
.venv/bin/python -B projects/07_numerical_svd/replay_portable.py --replay
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/projects/07_numerical_svd/demo.py
/home/learner/file.oai/.venv/bin/python -I -B /home/learner/file.oai/projects/07_numerical_svd/replay_portable.py --replay
```

These final commands have **not** been executed at an actual canonical location
by this author. Their execution and independently bound relocation/publication
receipt are required before claiming delivery. No principal overwrite, retune,
new scientific inventory, report relabelling, or hidden stage dependency is allowed.
