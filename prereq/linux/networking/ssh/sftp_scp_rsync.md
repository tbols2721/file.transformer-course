# SFTP, scp and rsync: paths, protocols and evidence

Source02 candidate. Prerequisites: sessions/quoting, host/user trust, configuration and [forwarding ownership](local_remote_dynamic_forwarding.md). Next: [connection lifetime](multiplexing_keepalives_cleanup.md). All file names/content markers are declared hand fixtures; no files were transferred or remote directories inspected.

## Terms, arguments and acceptance layers

A **sender** supplies source bytes; a **receiver** creates/updates the target under destination policy. An **SFTP subsystem** carries file operations over SSH. Current upstream scp uses SFTP by default; legacy `-O` selects a different SCP/remote-shell path. **rsync remote-shell transport** runs cooperating processes over a selected shell such as SSH; a daemon/module syntax is a different design excluded here. File transfer status, content identity, metadata and atomic publication are distinct predicates.

A path's namespace and interpretation matter. A colon in scp syntax can indicate a remote specification; explicitly prefixing a local colon-containing file with `./` avoids calling it a host. Local quotes preserve one argv operand but do not establish legacy remote-shell glob meaning. Remote permissions/subsystem, space and symlink behavior need explicit contracts. The finite transfer control supports named files/directories, fixed existing destination directory and selected tools/directions; it refuses legacy ambiguous remote wildcard/multi-remote subsets rather than implementing general shell/path parsing.

Hypothetical upload recipes:

```text
scp -P 2222 ./report.txt reader@HOST:owned_dest/
sftp -P 2222 reader@HOST
rsync -an -e 'ssh -p 2222' src/ reader@HOST:owned_dest/
```

scp/sftp uppercase-P selects the port. scp lowercase-p requests metadata preservation. rsync-a selects archive options, -n a dry run and -e the selected remote-shell command; trailing slash belongs to the source operand. Arguments choose operations and namespaces, not evidence that they ran. No deletion option, global credentials or untrusted path is accepted by these controls.

## Worked cases

### ST-01 — Authentication succeeds, subsystem fails

C can authenticate H, but H's declared SFTP subsystem is unavailable. Current scp/SFTP transfer cannot complete merely because SSH login works. A permitted remote shell is another interface, not proof SFTP is installed/authorized. Legacy-O might use a different path only under its own reviewed contract, not as an automatic silent fallback.

| Gate | Declared value | Remaining evidence |
| --- | --- | --- |
|Host/user trust |Ready |Actual selected host/account |
|File service |SFTP unavailable |Transfer failure stage |
|Destination |Owned path |Permission/readiness/content |
|Output |No accepted transfer |No fabricated file bytes |

The positive pairs a ready allowed subsystem/destination with exact content. Forbidden destination policy needs a real ready denied target under a future fixture, not a nonexistent directory counted as authorization denial.

### ST-02 — Literal path versus legacy wildcard

Source is local `./file:tag`, destination H's owned directory. The `./` prefix fixes local interpretation; quotes alone do not remove colon syntax. A space-containing file is one local argv operand when appropriately quoted, but legacy SCP remote-shell wildcard expansion has another parsing stage.

The control declares literal report/colon/directory choices only. Unsupported wildcard/legacy multi-remote modes refuse before a proposed result. An accepted status with content marker mismatch fails the independent file predicate. It does not repair by disabling filename checks or trusting every remote filename. Record exact source/destination interpretation, tool/protocol/version and actual resulting content in a later released transfer.

### ST-03 — rsync src versus src/ with an existing destination

C src contains a.txt; H dest already exists as a directory. Source `src/` proposes dest/a.txt; source `src` proposes dest/src/a.txt. The directory-name/content distinction follows the explicitly existing-directory premise. It does not claim every nonexistent destination is treated identically.

| Source operand | Proposed target | Meaning |
| --- | --- | --- |
|src/ |dest/a.txt |Contents into dest |
|src |dest/src/a.txt |Include source directory name |
|Either with dry run |Proposal only |No actual copied-byte claim |

Sender/receiver can swap for download. For an SSH transport, C/H authentication and processes must be owned; daemon/module syntax is not simulated. A dry run cannot attest later transfer atomicity, unchanged source, metadata restoration or backup recoverability.

### ST-04 — Two remote endpoints can use local relay

For the selected current scp default, copying H1→H2 can carry file bytes through C, with separate authenticated connections to both. C may therefore be an intermediate data/trust/availability owner rather than the sender of the source file itself. A different direct-origin option is a separate selected design, not inferred from two remote operand names.

| Role | Owner | Independent gate |
| --- | --- | --- |
|Source file |H1 |Ready authorized read/content |
|Default relay |C |Two transport identities/lifetime |
|Destination file |H2 |Ready authorized write/exact content |

The finite model supports this default current-SFTP relay only and refuses unsupported legacy combinations. Bytes received from H1 are not automatically accepted at H2; preserve partials, each raw status and cleanup. No real hash/file operation or socket occurs here.

## Exercises and complete solutions

**P1:** Existing dest, rsync source src/: final a.txt location? **Solution:**dest/a.txt. Without slash, dest/src/a.txt. The declared destination premise is necessary.

**P2:** scp-P2222 versus scp-p: same meaning? **Solution:**no; uppercase chooses port, lowercase preserves selected metadata. Neither validates content or grants filesystem authority.

**D1:** SFTP failure is fixed by assuming every authenticated shell allows files. **Solution:**identify subsystem/path/permission stage. Different transfer protocols require separate reviewed authority and behavior; do not silently fallback.

**D2:** rsync dry-run proposal is labeled transferred backup. **Solution:**no bytes were copied by that proposal. Real transfer/content/metadata/restore predicates remain unobserved, as does source stability between preview and run.

**G1:** Design exact file acceptance. **Solution:**freeze tool/version/protocol/direction/path/host trust, ready authorized source/destination, bounded bytes, independent content and selected metadata, raw statuses/partials and owned collection. Exact content and atomic publication are separate if readers can observe partial files.

**G2:** Design multi-remote trust scope. **Solution:**name sender H1, receiver H2 and relay C or explicitly direct-origin mechanism. Verify both server identities/accounts and data exposure/lifetime; absence of real private keys in source does not prove every delegated authority is safe.

## Checkpoint

Speak source/destination/tool/transport and derive the two slash outcomes without executing a transfer. [scp](https://man.openbsd.org/scp.1), [sftp](https://man.openbsd.org/sftp.1) and [rsync](https://download.samba.org/pub/rsync/rsync.1) define selected current interfaces. Native transfer results and recovery projects remain separate; the model is a finite path/acceptance ledger.
