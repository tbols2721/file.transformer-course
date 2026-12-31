# Terminal reader progress across course revisions

The reader saves `.progress.json` inside the selected lesson's work folder.
Version 2 keeps the existing zero-based `section`, `read`, `runs` and `check`
fields and adds `version: 2` and `section_manifest`. The manifest is an ordered
list of SHA-256 hashes of the exact UTF-8 text returned by `split_sections`.
It binds each navigation index to the content seen during that session.
Lesson IDs, section numbering in commands and prediction gates stay the same.

When the manifest is unchanged, navigation uses the saved index. When sections
are inserted, reordered or deleted, the reader maps the saved place and read
coverage only through exact content present once in each manifest. Duplicate
headings with different bodies remain distinct. Identical duplicate sections
can keep their positions in an unchanged course, but cannot be matched across
a changed manifest. Missing headings need no special identifier.

Renaming a heading or editing a section changes its hash. If the saved section
has changed, disappeared or become ambiguous, resume starts at section 1 and
prints an explanation. Use `g` or `--section` to choose your place after reviewing
the revised course. Unmatched read coverage is removed from the active count.
The complete previous record (including its manifest and old indices) stays
in `revision_history`. Snapshots are independent of later runs and navigation.
A matching hash identifies unchanged content, not completion of new material.

Old records contain only numeric indices. Their historical content cannot be
recovered from those numbers, even when an index is in range today. On the first
writable session the reader retains the entire original JSON object in
`legacy_progress`, starts at section 1 and explains the ambiguity. Old run
records and done-when checks remain historical evidence; they are not relabeled
as new sections. Historical check evidence stays intact; current completion
is evaluated separately as described below. New run records also carry
`section_id`.
This migration preserves parsed values and unknown fields, not original JSON
whitespace. The original file is untouched until the normal atomic progress
save succeeds. No other learner file is migrated.

`list` and `--print-section` never save progress. Unknown explicit versions,
invalid manifests and malformed state fail with a repair message without
rewriting the record. Stale resume indices restart at section 1 with a retained
snapshot. Invalid read indices are not counted; their original record is also
snapshotted when the saved section itself is valid. Repeated reconciliation
does not add another snapshot once those indices have been removed. A revision does not bypass
prediction gates or change execution confirmation rules.

This is deliberately conservative tracking, not a persistent author-assigned
ID scheme. Even a small text edit can require choosing a place again. It avoids
silently associating edited content with old completion. Run the offline
regression tests with:

```bash
OMP_NUM_THREADS=4 .venv/bin/python -m pytest code/research/test_lesson.py -q -p no:cacheprovider
```

The fixtures create temporary portfolios; they do not use actual learner state.

Use the updated reader for version 2 state. Older readers can still parse the
numeric fields but cannot maintain the manifest; writing with an older reader
can make that binding stale. Keep a backup before downgrading the reader.

## Current completion and historical evidence

A passed `check` is current only when it carries a valid completion binding
(version 1), its exact fingerprint matches today's lesson/readiness definition,
and its input snapshots matched before and after execution. `list`, `next`
and the final section summary share this interpretation. An unversioned pass
is historical evidence, even when its numeric navigation indices or v2 section
manifest happen to match. Those fields cannot tell us which version was checked.
The reader explains unknown or stale evidence and `next` selects that lesson
for review. It does not execute its check automatically.

The fingerprint uses canonical UTF-8 JSON (sorted keys, compact separators)
and SHA-256. It binds the lesson ID, catalogued relative source filename,
exact lesson text, parsed section identities, the resolved done-when command,
local/Spark execution route and an authored readiness-definition digest.
The readiness digest covers every tracked or non-ignored file under `code/`
(including imported helpers, test definitions and goldens) and the present root
`pytest.ini`, `Makefile` and `requirements.txt`. Files are ordered by relative
name and hashed by bytes. Explicit repository paths under `code/`, `runs/`,
`courses/` or `prereq/` in the command are included too. This covers ignored
explicit checker scripts as well as scripts outside the ordinary code tree.
Symlinked or missing definition inputs make the evidence unverifiable; no
source symlink is followed into learner or external files.

Git supplies the authored inventory with `ls-files`; this read-only command
runs no checks or downloads. A portable copy without `.git` walks its code
and explicitly referenced directories while excluding hidden paths and
`__pycache__`. Different inventories conservatively require verification again.
Listing and `next` reuse one readiness snapshot within that invocation; no
persistent cache or learner-file rewrite is used. Learner notes, artifacts,
progress, the journal, virtualenv contents and ordinary ignored caches are
not hashed. Existing README fallback checks contribute their resolved command,
not the learner README's other contents.

The broad `code/` scope is deliberate: it avoids guessing which imported helper
or saved test definition affects a shell command. An unrelated authored code
edit can therefore require another explicit done-when run. Changes to teaching,
check commands, local readiness definitions or the catalogued source filename
also require review. A missing linked lesson blocks listing/selection with a
restore/update-hub message instead of announcing that its path is complete.
An intentionally retired lesson's records remain in its old folder. A lesson
renamed to a new ID starts separately; history is never transferred by guessing.

Before replacing `check` on an explicit rerun, the reader appends a deep copy
of the complete previous record to `check_history`, including unknown fields.
Both passed and failed records are preserved. New records include the raw
output path and completion binding. A failed latest rerun makes completion
not current while retaining earlier achievements. If lesson/readiness inputs
change or become unavailable during a check, even a zero exit is retained as
historical evidence and does not count as current completion. Merely reading,
listing or printing never appends history, alters a pass, or saves progress.
Normal interactive navigation still saves its usual place/read coverage.

This is conservative version tracking, not a mastery score or a dependency
analysis of arbitrary shell commands. It does not attest external executables,
installed package versions, dynamically resolved files, transitive dependencies
outside the authored code inventory and explicit paths, or the present contents
of learner artifacts. A current pass means a successful explicit check was
bound to the declared local lesson/readiness version at that time. It does not
prove that artifacts still exist or that the learner has retained the material.
Before/after snapshots are not a transactional repository lock. Spark checks
retain their normal execution/confirmation policy and their outcomes, but local
snapshots cannot attest remote readiness versions. Their passes remain
unverifiable for current completion; `next` may continue selecting them until
remote version attestation is supported. No automatic SSH inspection is added.

Use the updated reader for these records. Older readers ignore completion
bindings and check history; they cannot maintain these freshness guarantees.

Explicit local definition paths accept literal repository spellings with leading
`./` (including repeated `./`) and shell-quoted filenames, under `code/`,
`runs/`, `courses/` and `prereq/`. Ignored checker files are still fingerprinted
when named explicitly. Normalization never removes `..`; traversal, symlinks,
external paths and learner paths remain unavailable without reading their data.
Visible Python/shell script dependencies outside these author roots, unknown
Python modules, and dynamic/glob repository inputs cannot certify a current
completion. This recognition does not expand shell variables or execute commands.
Checks retain their normal execution policy and historical outcomes.

Python's `-` stdin marker can certify a complete heredoc with a quoted literal
identifier delimiter and an exact closing delimiter line. Its inline source is
part of the original command hash; it is removed before shell tokenization,
while literal author paths in that source remain tracked. Unquoted/dynamic or
unterminated heredocs and stdin without this recognized source remain
unverified. This limited recognition does not evaluate or expand the heredoc.

Inline command languages have separate recognition rules. `bash`/`sh` command
strings (`-c`, including short flag combinations) remain unverified because the
reader does not recursively analyze their shell source. They still execute under
the normal policy and retain their outcomes/history. A previous reader's pass
for such a wrapper is retained but cannot count as current completion.

Python `-c` and recognized literal Python heredocs are parsed with the standard
Python AST, without evaluation. Author-root string literals are tracked as exact
filenames: shell metacharacters in them do not expand. Unrelated regex or indexing
syntax does not make a literal path dynamic. Recognizable constructed author
paths (f-strings, concatenation, root-only paths and common join/format/replace
forms) remain unverified. Invalid Python cannot certify completion. Tracking
retains traversal/symlink/learner-data guards; it is not arbitrary Python dataflow
or dependency analysis, and opaque/dynamically resolved dependencies remain
outside the declared attestation scope.

Python `-c` source must also pass a conservative check on the original shell
text, before quote removal. Unprotected variable expansion, command/backtick
substitution, unquoted glob/brace/tilde expansion and ambiguous escaped expansion
markers remain unverified; the reader never evaluates them. Single-quoted
literal metacharacter filenames remain supported. Ordinary double-quoted literal
Python and its quoted-string escapes remain supported. This proof can reject
otherwise safe commands when other shell words are expandable or ambiguous.
Quoted literal heredoc bodies are exempt from shell expansion and retain their
separate Python AST recognition. Prior passes for newly rejected forms remain
historical; reading, listing and selection do not rewrite them.
