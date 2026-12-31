# Recovery protocol v1

This experiment is a local persistence component for a future coding-agent harness. It contains no model, transport adapter, arbitrary command executor, or real financial operation. Its effect is adding positive integers to a toy counter. Read [lesson 002](../../lessons/002_persistence_retries_and_idempotency.md) before changing the protocol.

## Contract and state

Use Python 3.12 or later with SQLite supporting STRICT tables (3.37 or later). `initialize(new_directory)` creates a private directory and two new stores. It refuses an existing directory. Initialization is outside the recovery experiment: partial initialization is an operator-visible error, with no automatic reconstruction or deletion. `Lab(directory)` opens existing stores using SQLite URI `mode=rw`; a missing store is an error. A journal identity binds a generated client namespace to the ledger's generated identity. Replacing the ledger with a fresh one is detected. This is accident detection, not authentication or tamper resistance.

Call IDs are 1–32 ASCII letters/digits/underscore/hyphen. Amounts are plain Python integers, excluding bool, from 1 to 1,000,000. There are at most 100 accepted journal IDs, including pending calls. A retry of an existing ID remains possible at the budget limit. Each ID is permanently bound to its original amount. A successful response has exactly `id`, `amount`, and `balance_after`; the last value is the original receipt, not a fresh balance query.

The journal has either no row, a pending row whose result is SQL NULL, or a row with a recorded receipt. The ledger stores its counter and keyed receipts in one database. A key is the persisted client namespace, a slash, and the call ID. Slash cannot occur in an ID. A new key increases the counter and stores its arguments and receipt in one transaction. An existing key with identical arguments returns its original receipt; changed arguments are rejected. The ledger total is bounded by 100,000,000.

The ordered path is validate → commit intent → ledger transaction → commit journal receipt. There is no transaction spanning both databases. `resume()` snapshots pending journal IDs in insertion order and retries those requests using their original keys. It stops on the first exception; later pending requests remain available for another attempt. With multiple workers, ledger commit order determines receipts and need not match journal order. `status()` reads the two stores separately and is not an atomic global snapshot during concurrent activity.

## Implementation assumptions

The code uses explicit SQL BEGIN IMMEDIATE / COMMIT / ROLLBACK with Python `autocommit=True`. Each connection requests SQLite DELETE journal mode and EXTRA synchronization. Database transactions serialize writers; a 0.25-second SQLite busy timeout may end in a surfaced lock error. There is no unbounded application retry loop or hard wall-clock deadline. Exceptions roll back the currently open transaction when possible; abrupt process exit bypasses Python cleanup and SQLite recovers its journal on reopen. A reported error does not imply that a previously committed tool effect was undone.

Paths, database files, interpreter, SQLite library, and callback code are trusted. The owner must preserve both stores and stable IDs. Database schemas and identity checks do not provide a hostile-file parser boundary. Other processes with write access could corrupt data. No protection against symlink races, compromised callbacks, disk tampering, administrative writes, disk loss, or inconsistent backups is claimed. Recovery cannot reconstruct requests that were never committed or arbitrary lost effects. Do not treat these local database operations as a sandbox.

## Fixed tests and acceptance

Seventeen named test methods must all pass without skips, expected failures, or unexpected errors. The verifier fixes their inventory and hashes implementation, tests, verifier, and this protocol. The crash matrix uses fresh stores for each of these stages:

| Worker exits with code 73 at | Journal on reopen | Tool on reopen |
| --- | --- | --- |
| before_intent | No accepted request | No effect |
| after_intent | Pending | No effect |
| ledger_after_update | Pending | Rolled back counter; no receipt |
| ledger_before_commit | Pending | Rolled back counter and receipt |
| after_effect | Pending | One committed effect and receipt |
| journal_before_commit | Pending after rollback | One committed effect and receipt |
| after_result | Completed | One committed effect and receipt |

Each worker calls `os._exit(73)` at the named boundary. The parent checks its exit status and empty output, reopens the stores, asserts the expected intermediate state, resumes pending work, repeats recovery, and checks one final effect of seven. At before_intent, resume correctly does nothing; the test explicitly resubmits the supplied request afterward. That is a resubmission, not evidence that the harness remembered it.

Further tests cover argument/key binding at both stores, original receipts after later operations, input bounds, multiple pending calls, Python interruption and receipt failure, a persisted budget across reopen, missing/replaced/corrupt stores, initialization preservation, four competing processes, and an actual SQLite writer lock followed by recovery.

Two wrong controls must be detected: retrying the same action with a new key produces 14 instead of 7; committing a counter update before recording its receipt produces balance 7 with zero keyed effects. The controls deliberately violate different assumptions. Their detection demonstrates that the checks distinguish those defects, not all possible implementations.

## Evidence and limits

The source-hashed record includes Python/SQLite/platform identities, exact test names, seven intermediate/final crash observations, two control outcomes, counts, and success status. `verify.py --check` reruns the tests and compares the complete record; an interpreter or source change intentionally causes mismatch until reviewed and recorded separately.

Named process exits do not simulate every instruction boundary, kernel panic, machine power loss, disk-full behavior, filesystem fault, or torn sector. SQLite's durability depends on its documented storage assumptions. This experiment establishes observed local process-crash recovery at seven boundaries and a conditional at-most-once effect argument for this particular tool. It does not establish exactly-once network delivery, guaranteed eventual completion, or idempotency of shell commands and file edits.

## Primary sources

Checked 2026-10-04: Python's [sqlite3 transaction control](https://docs.python.org/3.12/library/sqlite3.html#transaction-control) documents the distinction between Python transaction modes and explicit SQL transactions. SQLite's [transaction documentation](https://www.sqlite.org/lang_transaction.html) describes writer serialization and BEGIN IMMEDIATE. Its [synchronization settings](https://www.sqlite.org/pragma.html#pragma_synchronous) and [atomic commit account](https://www.sqlite.org/atomiccommit.html) define storage guarantees and assumptions. These sources describe mechanisms; the recorded subprocess tests establish only the local observations above.
