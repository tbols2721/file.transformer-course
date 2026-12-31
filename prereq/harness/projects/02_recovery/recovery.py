"""A local, two-database recovery lab. No model API or arbitrary OS tool.

The journal records intent/result; the toy ledger atomically deduplicates effects.
Database paths and all Python callbacks are trusted. See PROTOCOL.md for limits.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import uuid


MAX_CALLS = 100
MAX_AMOUNT = 1_000_000
MAX_TOTAL = MAX_CALLS * MAX_AMOUNT
CRASH_STAGES = ("before_intent", "after_intent", "ledger_after_update",
                "ledger_before_commit", "after_effect", "journal_before_commit",
                "after_result")


class ContractError(ValueError):
    """The proposed operation conflicts with the persistent lab contract."""


def validate_call(call_id, amount):
    if type(call_id) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", call_id):
        raise ContractError("call ID must be 1..32 ASCII letters, digits, _ or -")
    if type(amount) is not int or not 1 <= amount <= MAX_AMOUNT:
        raise ContractError("amount must be a plain integer from 1 through 1000000")


@contextmanager
def transaction(connection):
    """Explicit transactions: autocommit=True makes .commit() a no-op."""
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield
        connection.execute("COMMIT")
    except BaseException:
        if connection.in_transaction:
            connection.execute("ROLLBACK")
        raise


def connect(path, *, create=False):
    # mode=rw rejects missing stores during recovery instead of recreating them.
    uri = Path(path).resolve().as_uri() + ("?mode=rwc" if create else "?mode=rw")
    connection = sqlite3.connect(uri, uri=True, timeout=0.25, autocommit=True)
    try:
        if create:
            connection.execute("PRAGMA journal_mode=DELETE")
        if connection.execute("PRAGMA journal_mode").fetchone()[0] != "delete":
            raise ContractError("this lab requires DELETE journal mode")
        connection.execute("PRAGMA synchronous=EXTRA")
        if connection.execute("PRAGMA synchronous").fetchone()[0] != 3:
            raise ContractError("EXTRA synchronization was not configured")
        return connection
    except BaseException:
        connection.close()
        raise


def initialize(directory):
    """Create two stores in a new private directory; initialization is not resumed."""
    directory = Path(directory)
    directory.mkdir(mode=0o700)  # Fail if it exists; do not overwrite an old lab.
    ledger_id, client_id = uuid.uuid4().hex, uuid.uuid4().hex
    ledger = connect(directory / "ledger.sqlite3", create=True)
    try:
        with transaction(ledger):
            ledger.execute("CREATE TABLE identity (role TEXT, version INTEGER, id TEXT) STRICT")
            ledger.execute("INSERT INTO identity VALUES ('ledger', 1, ?)", (ledger_id,))
            ledger.execute("CREATE TABLE counter (id INTEGER PRIMARY KEY CHECK(id=1), "
                           "value INTEGER NOT NULL CHECK(value BETWEEN 0 AND 100000000)) STRICT")
            ledger.execute("INSERT INTO counter VALUES (1, 0)")
            ledger.execute("CREATE TABLE effects (key TEXT PRIMARY KEY, amount INTEGER NOT NULL "
                           "CHECK(amount BETWEEN 1 AND 1000000), balance_after INTEGER NOT NULL "
                           "CHECK(balance_after BETWEEN amount AND 100000000)) STRICT")
    finally:
        ledger.close()
    journal = connect(directory / "journal.sqlite3", create=True)
    try:
        with transaction(journal):
            journal.execute("CREATE TABLE identity (role TEXT, version INTEGER, "
                            "id TEXT, ledger_id TEXT) STRICT")
            journal.execute("INSERT INTO identity VALUES ('journal', 1, ?, ?)",
                            (client_id, ledger_id))
            journal.execute("CREATE TABLE calls (id TEXT PRIMARY KEY, amount INTEGER NOT NULL "
                            "CHECK(amount BETWEEN 1 AND 1000000), balance_after INTEGER "
                            "CHECK(balance_after BETWEEN amount AND 100000000)) STRICT")
    finally:
        journal.close()


class Lab:
    def __init__(self, directory):
        directory = Path(directory)
        self.journal = connect(directory / "journal.sqlite3")
        self.ledger = None
        try:
            self.ledger = connect(directory / "ledger.sqlite3")
            journal_identity = self.journal.execute("SELECT * FROM identity").fetchall()
            ledger_identity = self.ledger.execute("SELECT * FROM identity").fetchall()
            if (len(journal_identity) != 1 or len(ledger_identity) != 1
                    or len(journal_identity[0]) != 4 or len(ledger_identity[0]) != 3):
                raise ContractError("invalid store identity")
            j_role, j_version, self.client_id, bound_id = journal_identity[0]
            l_role, l_version, ledger_id = ledger_identity[0]
            if ((j_role, j_version, l_role, l_version) != ("journal", 1, "ledger", 1)
                    or bound_id != ledger_id
                    or any(type(value) is not str or not re.fullmatch(r"[0-9a-f]{32}", value)
                           for value in (self.client_id, ledger_id))):
                raise ContractError("wrong store role, version, or ledger identity")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.journal.close()
        if self.ledger is not None:
            self.ledger.close()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()

    def _intent(self, call_id, amount):
        with transaction(self.journal):
            row = self.journal.execute("SELECT amount, balance_after FROM calls WHERE id=?",
                                       (call_id,)).fetchone()
            if row is not None:
                if row[0] != amount:
                    raise ContractError("call ID was already bound to different arguments")
                return row[1]
            if self.journal.execute("SELECT COUNT(*) FROM calls").fetchone()[0] >= MAX_CALLS:
                raise ContractError("journal call budget exhausted")
            self.journal.execute("INSERT INTO calls VALUES (?, ?, NULL)", (call_id, amount))
            return None

    def _apply(self, call_id, amount, hook):
        key = self.client_id + "/" + call_id
        with transaction(self.ledger):
            old = self.ledger.execute("SELECT amount, balance_after FROM effects WHERE key=?",
                                      (key,)).fetchone()
            if old is not None:
                if old[0] != amount:
                    raise ContractError("ledger key was already bound to different arguments")
                return old[1]  # Original receipt, not today's counter value.
            total = self.ledger.execute("SELECT value FROM counter WHERE id=1").fetchone()[0]
            if total + amount > MAX_TOTAL:
                raise ContractError("ledger total budget exhausted")
            total += amount
            self.ledger.execute("UPDATE counter SET value=? WHERE id=1", (total,))
            hook("ledger_after_update")
            self.ledger.execute("INSERT INTO effects VALUES (?, ?, ?)", (key, amount, total))
            hook("ledger_before_commit")
            return total  # The context manager commits before the caller receives this.

    def execute(self, call_id, amount, *, hook=lambda stage: None):
        """Persist/reuse intent, request the keyed effect, then persist its receipt.

        Exceptions leave either no intent, pending intent, or a committed result.
        A caller must retain the call ID across retries. Hooks are trusted test code.
        """
        validate_call(call_id, amount)
        hook("before_intent")
        total = self._intent(call_id, amount)
        hook("after_intent")
        if total is None:
            total = self._apply(call_id, amount, hook)
            hook("after_effect")
            with transaction(self.journal):
                old = self.journal.execute("SELECT balance_after FROM calls WHERE id=?",
                                           (call_id,)).fetchone()[0]
                if old is not None and old != total:
                    raise ContractError("receipt conflicts with saved result")
                self.journal.execute("UPDATE calls SET balance_after=? WHERE id=?",
                                     (total, call_id))
                hook("journal_before_commit")
            hook("after_result")
        return {"id": call_id, "amount": amount, "balance_after": total}

    def resume(self):
        pending = self.journal.execute("SELECT id, amount FROM calls "
                                       "WHERE balance_after IS NULL ORDER BY rowid").fetchall()
        return [self.execute(call_id, amount) for call_id, amount in pending]

    def status(self):
        """Diagnostic reads, not one atomic snapshot across the two stores."""
        return {
            "calls": [{"id": call_id, "amount": amount, "balance_after": total}
                      for call_id, amount, total in self.journal.execute(
                          "SELECT id, amount, balance_after FROM calls ORDER BY rowid")],
            "balance": self.ledger.execute("SELECT value FROM counter WHERE id=1").fetchone()[0],
            "effects": self.ledger.execute("SELECT COUNT(*) FROM effects").fetchone()[0],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, help="test worker: existing owned lab directory")
    parser.add_argument("--call-id", default="request_1")
    parser.add_argument("--amount", type=int, default=7)
    parser.add_argument("--crash-at", choices=CRASH_STAGES)
    args = parser.parse_args()
    if args.worker is not None:
        def hook(stage):
            if stage == args.crash_at:
                os._exit(73)  # Abrupt process termination: no Python finally/close.
        with Lab(args.worker) as lab:
            print(json.dumps(lab.execute(args.call_id, args.amount, hook=hook), sort_keys=True))
    else:
        if args.crash_at:
            parser.error("--crash-at requires --worker")
        with tempfile.TemporaryDirectory(prefix="harness-recovery-demo-") as temporary:
            path = Path(temporary) / "lab"
            initialize(path)
            with Lab(path) as lab:
                first = lab.execute("first", 7)
                second = lab.execute("second", 5)
                retry = lab.execute("first", 7)
                print(json.dumps({"first": first, "second": second, "retry": retry,
                                  "status": lab.status()}, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
