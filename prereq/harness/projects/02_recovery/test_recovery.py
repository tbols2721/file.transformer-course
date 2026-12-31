"""Real subprocess termination and owned temporary SQLite stores."""

import json
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from recovery import (CRASH_STAGES, MAX_AMOUNT, MAX_CALLS, ContractError, Lab,
                      initialize)


ROOT = Path(__file__).resolve().parent
CRASH_OBSERVATIONS = {}
CONTROL_OBSERVATIONS = {}


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="recovery-test-")
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / "lab"
        initialize(self.directory)

    def worker(self, stage=None, call_id="request_1", amount=7):
        command = [sys.executable, "-B", str(ROOT / "recovery.py"), "--worker",
                   str(self.directory), "--call-id", call_id, "--amount", str(amount)]
        if stage:
            command.extend(["--crash-at", stage])
        return subprocess.run(command, text=True, capture_output=True, timeout=10,
                              cwd=self.temporary.name)

    def test_01_receipts_are_original_results_not_current_balance(self):
        with Lab(self.directory) as lab:
            self.assertEqual(lab.execute("a", 7), {"id": "a", "amount": 7, "balance_after": 7})
            self.assertEqual(lab.execute("b", 5)["balance_after"], 12)
            self.assertEqual(lab.execute("a", 7)["balance_after"], 7)
            self.assertEqual(lab.resume(), [])
            self.assertEqual(lab.status()["balance"], 12)
            self.assertEqual(lab.status()["effects"], 2)

    def test_02_all_named_crash_boundaries_and_repeated_resume(self):
        for index, stage in enumerate(CRASH_STAGES):
            with self.subTest(stage=stage):
                self.directory = Path(self.temporary.name) / f"crash-{index}"
                initialize(self.directory)
                child = self.worker(stage)
                self.assertEqual((child.returncode, child.stdout, child.stderr), (73, "", ""))
                with Lab(self.directory) as lab:
                    before = lab.status()
                    expected_effects = int(stage in {"after_effect", "journal_before_commit", "after_result"})
                    self.assertEqual(before["effects"], expected_effects)
                    self.assertEqual(before["balance"], 7 * expected_effects)
                    self.assertEqual(len(before["calls"]), int(stage != "before_intent"))
                    if before["calls"]:
                        self.assertEqual(before["calls"][0]["balance_after"],
                                         7 if stage == "after_result" else None)
                    resumed = lab.resume()
                    if stage == "before_intent":
                        self.assertEqual(resumed, [])
                        self.assertEqual(lab.status()["balance"], 0)
                        # The request was not accepted durably: resubmit supplied input.
                        lab.execute("request_1", 7)
                    elif stage == "after_result":
                        self.assertEqual(resumed, [])
                    else:
                        self.assertEqual(resumed, [{"id": "request_1", "amount": 7,
                                                    "balance_after": 7}])
                    self.assertEqual(lab.resume(), [])
                    self.assertEqual(lab.execute("request_1", 7)["balance_after"], 7)
                    after = lab.status()
                    self.assertEqual((after["balance"], after["effects"]), (7, 1))
                    CRASH_OBSERVATIONS[stage] = {
                        "worker_exit": child.returncode, "before": before,
                        "resumed_count": len(resumed), "after": after,
                    }

    def test_03_journal_rejects_changed_arguments(self):
        with Lab(self.directory) as lab:
            lab.execute("fixed", 7)
            with self.assertRaises(ContractError):
                lab.execute("fixed", 8)
            self.assertEqual((lab.status()["balance"], lab.status()["effects"]), (7, 1))

    def test_04_ledger_also_binds_key_to_arguments(self):
        with Lab(self.directory) as lab:
            lab.execute("fixed", 7)
            with self.assertRaises(ContractError):
                lab._apply("fixed", 8, lambda _: None)
            self.assertEqual(lab._apply("fixed", 7, lambda _: None), 7)
            self.assertEqual(lab.status()["effects"], 1)

    def test_05_invalid_inputs_have_no_persisted_intent(self):
        bad_ids = ("", "x" * 33, "a/b", "a\n", "a\x00b", "é", 1, None,
                   "x'); DROP TABLE calls;--")
        bad_amounts = (True, False, 0, -1, MAX_AMOUNT + 1, 1.0, "7", None, float("nan"))
        with Lab(self.directory) as lab:
            for call_id in bad_ids:
                with self.subTest(call_id=repr(call_id)), self.assertRaises(ContractError):
                    lab.execute(call_id, 1)
            for amount in bad_amounts:
                with self.subTest(amount=repr(amount)), self.assertRaises(ContractError):
                    lab.execute("valid", amount)
            self.assertEqual(lab.status(), {"calls": [], "balance": 0, "effects": 0})

    def test_06_pending_calls_resume_in_journal_order(self):
        def pause(stage):
            if stage == "after_intent":
                raise RuntimeError("simulated unavailable tool")
        with Lab(self.directory) as lab:
            for call_id, amount in (("z", 3), ("a", 5), ("m", 2)):
                with self.assertRaises(RuntimeError):
                    lab.execute(call_id, amount, hook=pause)
            self.assertEqual(lab.status()["balance"], 0)
        with Lab(self.directory) as lab:
            resumed = lab.resume()
            self.assertEqual([(r["id"], r["balance_after"]) for r in resumed],
                             [("z", 3), ("a", 8), ("m", 10)])
            self.assertEqual(lab.resume(), [])

    def test_07_python_baseexception_rolls_back_open_effect(self):
        def interrupt(stage):
            if stage == "ledger_after_update":
                raise KeyboardInterrupt
        with Lab(self.directory) as lab:
            with self.assertRaises(KeyboardInterrupt):
                lab.execute("a", 4, hook=interrupt)
            self.assertEqual((lab.status()["balance"], lab.status()["effects"]), (0, 0))
            self.assertEqual(lab.resume()[0]["balance_after"], 4)

    def test_08_result_exception_does_not_undo_committed_effect(self):
        def fail(stage):
            if stage == "journal_before_commit":
                raise OSError("injected receipt failure")
        with Lab(self.directory) as lab:
            with self.assertRaises(OSError):
                lab.execute("a", 4, hook=fail)
            state = lab.status()
            self.assertIsNone(state["calls"][0]["balance_after"])
            self.assertEqual((state["balance"], state["effects"]), (4, 1))
            self.assertEqual(lab.resume()[0]["balance_after"], 4)
            self.assertEqual(lab.status()["effects"], 1)

    def test_09_persisted_budget_includes_pending_calls_and_allows_retries(self):
        def pause(stage):
            if stage == "after_intent":
                raise RuntimeError("pause")
        with Lab(self.directory) as lab:
            for index in range(MAX_CALLS):
                with self.assertRaises(RuntimeError):
                    lab.execute(f"id_{index}", MAX_AMOUNT, hook=pause)
            with self.assertRaises(ContractError):
                lab.execute("overflow", 1)
            self.assertEqual(lab.status()["balance"], 0)
        with Lab(self.directory) as lab:
            self.assertEqual(len(lab.resume()), MAX_CALLS)
            self.assertEqual(lab.status()["balance"], MAX_CALLS * MAX_AMOUNT)
            self.assertEqual(lab.execute("id_0", MAX_AMOUNT)["balance_after"], MAX_AMOUNT)
            with self.assertRaises(ContractError):
                lab.execute("overflow", 1)

    def test_10_missing_store_is_not_silently_recreated(self):
        ledger = self.directory / "ledger.sqlite3"
        ledger.unlink()
        with self.assertRaises(sqlite3.OperationalError):
            Lab(self.directory)
        self.assertFalse(ledger.exists())

    def test_11_replacement_ledger_identity_is_rejected(self):
        other = Path(self.temporary.name) / "other"
        initialize(other)
        shutil.copyfile(other / "ledger.sqlite3", self.directory / "ledger.sqlite3")
        with self.assertRaises(ContractError):
            Lab(self.directory)

    def test_12_wrong_roles_versions_and_corrupt_files_are_rejected(self):
        for index, statement in enumerate(("UPDATE identity SET role='other'",
                                            "UPDATE identity SET version=2")):
            directory = Path(self.temporary.name) / f"bad-{index}"
            initialize(directory)
            with sqlite3.connect(directory / "journal.sqlite3") as connection:
                connection.execute(statement)
            with self.assertRaises(ContractError):
                Lab(directory)
        (self.directory / "ledger.sqlite3").write_bytes(b"not a database")
        with self.assertRaises(sqlite3.DatabaseError):
            Lab(self.directory)

    def test_13_initialization_does_not_overwrite_existing_directory(self):
        with Lab(self.directory) as lab:
            lab.execute("kept", 9)
        with self.assertRaises(FileExistsError):
            initialize(self.directory)
        with Lab(self.directory) as lab:
            self.assertEqual(lab.status()["balance"], 9)

    def test_14_competing_processes_return_one_effect(self):
        command = [sys.executable, "-B", str(ROOT / "recovery.py"), "--worker",
                   str(self.directory), "--call-id", "same", "--amount", "7"]
        children = []
        try:
            for _ in range(4):
                children.append(subprocess.Popen(command, stdout=subprocess.PIPE,
                                                  stderr=subprocess.PIPE, text=True))
            for child in children:
                stdout, stderr = child.communicate(timeout=10)
                self.assertEqual((child.returncode, stderr), (0, ""))
                self.assertEqual(json.loads(stdout), {"id": "same", "amount": 7,
                                                      "balance_after": 7})
        finally:
            for child in children:
                if child.poll() is None:
                    child.kill()
                child.wait()
        with Lab(self.directory) as lab:
            self.assertEqual((lab.status()["balance"], lab.status()["effects"]), (7, 1))

    def test_15_changed_retry_key_control_exposes_duplicate_effect(self):
        self.assertEqual(self.worker("after_effect", "first").returncode, 73)
        with Lab(self.directory) as lab:
            # Deliberately wrong recovery: invent a fresh key for the same action.
            lab.execute("fresh_retry", 7)
            observed = lab.status()["balance"]
            self.assertEqual(observed, 14)
            self.assertNotEqual(observed, 7)
            CONTROL_OBSERVATIONS["changed_retry_key"] = {"expected_once": 7, "observed": observed,
                                                          "defect_detected": True}

    def test_16_split_effect_and_receipt_control_exposes_orphan_effect(self):
        # Deliberately wrong tool: commit counter update before recording its key.
        source = ("import os, sqlite3, sys\n"
                  "c=sqlite3.connect(sys.argv[1])\n"
                  "c.execute('UPDATE counter SET value=value+7 WHERE id=1')\n"
                  "c.commit()\n"
                  "os._exit(73)\n")
        child = subprocess.run([sys.executable, "-B", "-c", source,
                                str(self.directory / "ledger.sqlite3")],
                               capture_output=True, timeout=10)
        self.assertEqual((child.returncode, child.stdout, child.stderr), (73, b"", b""))
        with Lab(self.directory) as lab:
            state = lab.status()
            self.assertEqual((state["balance"], state["effects"]), (7, 0))
            self.assertNotEqual(state["balance"], 0)
            CONTROL_OBSERVATIONS["split_effect_and_receipt"] = {
                "balance": state["balance"], "effects": state["effects"], "defect_detected": True}

    def test_17_sqlite_lock_failure_is_observable_and_recoverable(self):
        with Lab(self.directory) as lab:
            blocker = sqlite3.connect(self.directory / "ledger.sqlite3", autocommit=True)
            try:
                blocker.execute("BEGIN IMMEDIATE")
                with self.assertRaises(sqlite3.OperationalError):
                    lab.execute("blocked", 6)
                self.assertIsNone(lab.status()["calls"][0]["balance_after"])
            finally:
                blocker.execute("ROLLBACK")
                blocker.close()
            self.assertEqual(lab.resume()[0]["balance_after"], 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
