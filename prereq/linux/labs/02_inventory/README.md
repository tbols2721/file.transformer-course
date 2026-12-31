# Read-only pathname inventory lab

Prerequisites: [lesson 013](../../lessons/06_files/013_paths_traversal_and_race_windows.md), especially the difference between a pathname and an open reference, and [lesson 010](../../lessons/04_bash_data/010_records_bytes_and_argument_parsing.md) on NUL framing and status. [Lesson 014](../../lessons/06_files/014_text_processing_and_relational_streams.md) explains why a filename inventory cannot be treated as an ordinary newline/TSV table.

Build a report that preserves each pathname's bytes and accepts output only after its required observations succeed. Explain each failure boundary before extending this into any mutation workflow. This is an educational Bash implementation for small, cooperative, owned local trees; it is not a filesystem snapshot, confinement mechanism, or privileged update queue.

## Interface contract

Invoke the script as a program, not with `source`:

```console
env -i PATH=/usr/bin:/bin LC_ALL=C HOME=/tmp \
  /bin/bash --noprofile --norc linux/labs/02_inventory/inventory.sh \
  --work-dir /absolute/owned/work -- /absolute/owned/tree > report.nul
```

The paths in that recipe must already exist and be owned or explicitly authorized. Keep `report.nul` outside the surveyed tree too: shell redirection creates the file before the program starts, so the script cannot validate the caller's stdout destination. A clean environment excludes `BASH_ENV`, exported functions, and inherited shell options; `--noprofile --norc` alone does not disable noninteractive `BASH_ENV`. The implementation trusts the invoked `/usr/bin` GNU tools. No root, networking, installations, or host configuration changes are required.

The grammar has exactly four arguments: `--work-dir`, one nonempty directory pathname, `--`, and one nonempty root pathname. `--help` alone prints help. The root and work directory are resolved with GNU `realpath -e`, so caller-supplied root symlinks and ancestor symlinks are intentionally resolved. The resolved root must be a directory. `find -P` then selects regular-file entries and does not follow symlinks encountered during traversal. Hidden files are included; directories, FIFOs, and encountered links are excluded. Hard-linked files contribute separate pathname observations; their device/inode values may match. Mount boundaries are not excluded.

The work directory must be physically outside the resolved root according to this initial pathname comparison. Root `/` cannot meet that condition. A private directory with mode governed by `umask 077` holds all candidate files and sort's spill files. The work directory and its ancestors must be trusted against concurrent renaming, symlink substitution, or writes by another actor. The comparison is an ordinary observation, not kernel-enforced containment. No persistent configuration is changed.

The program's **stdout is binary**. Each observation is four NUL-terminated fields in this order:

| Field | Meaning |
| --- | --- |
| relative path | Exact bytes relative to the resolved root; no initial `./` |
| size | Observed regular-file size in bytes, ASCII decimal |
| device | Observed filesystem device number, ASCII decimal |
| inode | Observed inode number, ASCII decimal |

Records are ordered by pathname bytes under `LC_ALL=C`, not by metadata. There is no header or trailer. A successful empty tree emits zero bytes. The path may contain tabs, newlines, quotes, backslashes, glob characters, a leading hyphen, or non-UTF-8 bytes. Never display this stream directly or parse it as lines. NUL is framing, not part of any field. Size/device/inode remain validated text and are not evaluated as Bash arithmetic expressions. The validated hexadecimal mode is short enough for the declared Bash integer type; its file-type bits must indicate a regular file before the observation is written.

| Status | Contract |
| --- | --- |
| 0 | Required traversal, sorting, metadata calls, candidate writes, final stream copy, and normal cleanup succeeded under the stated I/O assumptions |
| 64 | Invalid CLI, nondirectory operand, or work directory overlapping the root |
| 65 | Staged pathname/metadata validation or an acceptance bound failed |
| 74 | Resolution, traversal, sorting, metadata, staging, delivery, or normal cleanup failed |

The exact nonzero find and sort statuses appear separately in a fixed diagnostic. Raw utility diagnostics are staged privately and removed during normal cleanup; they are not copied to a terminal with uncontrolled filename bytes. Other failures use a fixed phase diagnostic. This small CLI sacrifices detailed retained diagnosis for a compact interface; a durable evidence bundle is a later extension. Do not infer a detailed underlying cause merely from status 74.

All collection failures with successful normal cleanup leave stdout empty. Final delivery can fail **after a prefix has already been written**; normal cleanup can also fail after delivery. A caller must check exit status before accepting the stream. If used in a pipeline, capture every relevant `PIPESTATUS` immediately; the final consumer's status alone does not recover this producer's result. The program does not atomically publish a named output file or promise crash durability.

## Walk the implementation

1. `resolve` appends a non-newline sentinel after realpath's output. Command substitution therefore keeps any trailing pathname newlines. Removing the sentinel and exactly one realpath-added newline recovers the pathname. Failure before the sentinel returns nonzero. This is a narrow trusted-output technique, not a NUL stream in a Bash variable.
2. Validation checks the argument grammar, directory types, and initial staging separation before creating the private staging directory. The fixed quoted pattern prefix treats literal wildcard bytes in the root as data. No filename becomes shell source.
3. Find and sort run as a foreground pipeline. Saving `PIPESTATUS` immediately preserves both results, including a producer that emitted valid prefix records and then failed. Sort's `-T` places its own temporary files in the private external staging directory too.
4. The staged path stream must fit 16 MiB, contain at most 10,000 records, and have at most 4095 bytes per relative path. A first read pass checks records before any per-file metadata subprocess. These are **acceptance bounds**: find/sort may already have used more memory, disk, or time. There is no deadline or whole-process resource containment. The per-path stat can fail if the complete lookup exceeds platform limits even when the relative spelling fits.
5. A second pass asks GNU stat for size, device, inode, and hexadecimal mode. Its default does not follow the final symlink, allowing detection of an observed replacement by a symlink or another nonregular type. The stat metadata format contains no untrusted pathname text. Write the four fields only to a private candidate, checking each write.
6. After collection succeeds, cat copies the candidate to stdout and its status is checked. The EXIT trap removes only the generated private directory and preserves an earlier failure status. It reports cleanup failure, but it cannot guarantee cleanup after SIGKILL, a machine crash, or all unexpected signal schedules. This lab is not a cancellation-safe process supervisor.

The two read loops assume ordinary successful reads from private regular staging files with no competing writer. Bash `read` does not reliably classify every possible I/O error separately from EOF. The leftover-tail checks are defensive checks on the staged file; GNU `sort -z` can add a missing terminator, so they do not validate an arbitrary upstream framing protocol. The producer is the trusted GNU find action whose output contract is known. Source, tools, and staging files are not hostile inputs to be contained.

## Build an owned fixture and inspect its result

From the workspace root, the following recipe runs the lab in a fresh directory. The work and report files are siblings of the surveyed tree. It prints escaped human diagnostics after a successful run; it does not evaluate them as shell source.

```console
lab_root=$(mktemp -d /tmp/inventory-study.XXXXXXXX) || exit 1
mkdir -- "$lab_root/tree" "$lab_root/work" || exit 1
printf abc > "$lab_root/tree/two words"
printf x > "$lab_root/tree/"$'line\nbreak'
env -i PATH=/usr/bin:/bin LC_ALL=C HOME="$lab_root" \
  /bin/bash --noprofile --norc linux/labs/02_inventory/inventory.sh \
  --work-dir "$lab_root/work" -- "$lab_root/tree" > "$lab_root/report.nul" || exit 1
while IFS= read -r -d '' path && IFS= read -r -d '' size && \
      IFS= read -r -d '' device && IFS= read -r -d '' inode; do
    printf 'path=%q size=%s\n' "$path" "$size"
done < "$lab_root/report.nul"
rm -rf -- "$lab_root"
```

Predict two observations: the newline-containing name with size 1 first, followed by `two words` with size 3. Device/inode values are deliberately omitted from the human display because they vary across runs. The presentation loop trusts a successfully produced report; it is not a general malformed-stream validator. The test suite's independent byte decoder checks complete four-field framing.

## Invariants and defect model

Before publication, every accepted record corresponds to a pathname selected by the successful traversal and a successful later regular-file metadata observation. These are separate observations. Fixed argv boundaries preserve path bytes at every stat call. Matching device/inode values for two names demonstrate an observed hard-link identity, not two independent copies or a permanent identity.

The suite in [verify.py](verify.py) builds byte filenames from [fixture.json](fixture.json), compares exact NUL records with independently acquired `os.stat` metadata, and checks that normal private staging is removed. Fault wrappers are installed only in inspected temporary source copies; the production CLI has no fault-injection options. The suite exercises actual 10,001-record, 4096-byte-path, and over-16-MiB staging rejections. It also proves that deliberately removing the find-status check makes a known failed-prefix case wrongly succeed, so the ordinary contract assertion rejects that broken control.

No write is intentionally made to surveyed entries or contents. Traversal/lookup may update access-time metadata depending on the filesystem. The kernel enforces the invoking user's ordinary permissions; Bash and GNU tools retain that user's authority. This design does not protect a privileged caller from an attacker who can change source ancestors or staging paths.

The deterministic regular-file replacement test documents a limit: after find emits a name, the wrapper replaces its regular file; stat observes the replacement's size and the command succeeds. All local checks hold, but the observations are not one snapshot. Ancestor changes, inode reuse, in-place writes, mount changes, and mixed-time metadata remain outside the guarantee. A later action must not treat these strings as stable object handles or durable authorization.

## Exercises and worked solutions

1. **Decode before running.** Write the exact record for relative path `a` with size 3, device 8, inode 21. Explain what changes for a newline in the path. **Solution:** the bytes are `a\0` then `3\0` then `8\0` then `21\0`, where `\0` denotes one NUL byte. A newline is part of the first field and changes no framing boundary. Four text lines would be a different, invalid representation.
2. **Recover the hidden failure.** Find emits a complete path and returns 7; sort returns 0. What is stdout and the result? **Solution:** collection is rejected before stat/report copy; stdout is empty, status is 74, and the diagnostic includes `find=7 sort=0`. Sort's complete record says nothing about find finishing its intended traversal.
3. **Explain the root symlink.** Why does a symlink supplied as ROOT work while an encountered link below it is skipped? **Solution:** realpath intentionally resolves the starting operand before traversal. Find then receives that canonical spelling with `-P`; its entry-following policy is distinct from initial path resolution. Neither implies confinement under later changes.
4. **Repair a caller.** A caller redirects output to `ROOT/report.nul`. Why is that wrong even though the lab uses external staging? **Solution:** the caller's shell creates the file before the script starts. Find can select that new regular entry. Put the final stream file outside the source and check the script's status; the program cannot infer or undo arbitrary inherited descriptor destinations.
5. **Challenge identity.** Two names have equal device/inode values. Can you safely delete one tomorrow on that basis? **Solution:** no. They identify an observed object now; path mappings and inode lifetimes can change. Deletion also needs current authorization and a defined lookup boundary. This report is read-only evidence, not a mutation capability.
6. **Interpret a delivery failure.** Cat writes a prefix then fails. Can a downstream parser accept the complete-looking observations in that prefix? **Solution:** only as explicitly partial diagnostic data, never as this run's successful inventory. The producer's nonzero result invalidates acceptance even when the prefix has whole records. Named atomic publication and crash durability require further design.

## Verification and remaining work

Run `python3 linux/labs/02_inventory/verify.py --check` from the workspace root. The report (not included in public edition) states the observed coverage and results.json (not included in this public edition) binds it to source hashes and local GNU versions. Source changes require diagnosing any evidence mismatch before recording new evidence. These tests do not prove every interleaving, filesystem, I/O failure, resource bound, or learner mastery.

Later work must teach and implement descriptor-constrained lookup in C, richer retained diagnostic bundles, cancellation-safe ownership, a named-output publication protocol with explicit durability, permission/ACL policy, and any eventual mutation journal/rollback. Those requirements remain in the [full Linux map](../../COURSE_MAP.md).
