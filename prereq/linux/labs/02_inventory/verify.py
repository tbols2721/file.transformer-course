#!/usr/bin/env python3
"""Run owned inventory fixtures and compare source-hashed evidence.

GNU utility faults are injected into an inspected temporary source copy, never
through the production CLI. This executes trusted code; it is not a sandbox.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SOURCE = (HERE / "inventory.sh").read_text()
FIXTURE = json.loads((HERE / "fixture.json").read_text())["files"]


def decode_report(data):
    if not data:
        return []
    if not data.endswith(b"\0"):
        raise AssertionError("unterminated report")
    fields = data[:-1].split(b"\0")
    if len(fields) % 4:
        raise AssertionError("incomplete four-field observation")
    rows = [tuple(fields[n:n + 4]) for n in range(0, len(fields), 4)]
    for path, size, device, inode in rows:
        if not path or not all(v.isdigit() for v in (size, device, inode)):
            raise AssertionError("invalid report field")
    return rows


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="inventory-contract-")
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "root"
        self.work = self.base / "work"
        self.root.mkdir()
        self.work.mkdir()
        self.script = self.base / "inventory.sh"
        self.script.write_text(SOURCE)
        self.env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C",
                    "HOME": str(self.base)}

    def run_inventory(self, args=None, stdout=subprocess.PIPE):
        if args is None:
            args = ["--work-dir", str(self.work), "--", str(self.root)]
        child = subprocess.run(["/bin/bash", "--noprofile", "--norc", str(self.script), *args],
                               cwd=self.base, env=self.env, stdout=stdout,
                               stderr=subprocess.PIPE, timeout=15)
        self.assertEqual(list(self.work.iterdir()), [], "private staging was not cleaned")
        return child

    def put(self, name, data=b"data"):
        path = os.fsencode(self.root) + b"/" + name
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as file:
            file.write(data)
        return path

    def assert_rejected(self, child, status, diagnostic):
        self.assertEqual((child.returncode, child.stdout, child.stderr),
                         (status, b"", diagnostic))

    def inject(self, utility, body):
        wrapper = self.base / (utility + "-wrapper")
        wrapper.write_text("#!/bin/bash\n" + body + "\n")
        wrapper.chmod(0o700)
        text = self.script.read_text().replace("/usr/bin/" + utility, str(wrapper))
        self.script.write_text(text)

    def test_exact_filename_bytes_and_metadata(self):
        expected = []
        for item in FIXTURE:
            name = bytes.fromhex(item["hex"])
            path = self.put(name, b"x" * item["size"])
            info = os.stat(path)
            expected.append((name, str(item["size"]).encode(), str(info.st_dev).encode(),
                             str(info.st_ino).encode()))
        child = self.run_inventory()
        self.assertEqual((child.returncode, child.stderr), (0, b""))
        self.assertEqual(decode_report(child.stdout), sorted(expected))
        self.assertFalse((self.base / "injected").exists())

    def test_empty_tree(self):
        child = self.run_inventory()
        self.assertEqual((child.returncode, child.stdout, child.stderr), (0, b"", b""))

    def test_hardlinks_are_two_names_one_identity(self):
        first = self.put(b"first", b"abc")
        os.link(first, self.root / "second")
        child = self.run_inventory()
        self.assertEqual(child.returncode, 0)
        rows = decode_report(child.stdout)
        self.assertEqual([r[0] for r in rows], [b"first", b"second"])
        self.assertEqual(rows[0][1:], rows[1][1:])

    def test_encountered_links_and_special_entries_excluded(self):
        self.put(b"plain")
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "other").write_bytes(b"not selected")
        (self.root / "directory-link").symlink_to(outside, target_is_directory=True)
        (self.root / "file-link").symlink_to("plain")
        (self.root / "dangling").symlink_to("absent")
        os.mkfifo(self.root / "fifo")
        child = self.run_inventory()
        self.assertEqual(child.returncode, 0)
        self.assertEqual([r[0] for r in decode_report(child.stdout)], [b"plain"])

    def test_root_symlink_is_resolved_by_declared_policy(self):
        self.put(b"plain")
        alias = self.base / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        child = self.run_inventory(["--work-dir", str(self.work), "--", str(alias)])
        self.assertEqual(child.returncode, 0)
        self.assertEqual(decode_report(child.stdout)[0][0], b"plain")

    def test_newlines_in_root_and_work_directory(self):
        renamed = self.base / "root\n"
        self.root.rename(renamed)
        self.root = renamed
        renamed = self.base / "work\n"
        self.work.rename(renamed)
        self.work = renamed
        self.put(b"tail\n", b"abc")
        child = self.run_inventory()
        self.assertEqual(child.returncode, 0)
        self.assertEqual(decode_report(child.stdout)[0][:2], (b"tail\n", b"3"))

    def test_relative_hyphen_root(self):
        renamed = self.base / "-n"
        self.root.rename(renamed)
        self.root = renamed
        self.put(b"entry")
        child = self.run_inventory(["--work-dir", "work", "--", "-n"])
        self.assertEqual(child.returncode, 0)
        self.assertEqual(decode_report(child.stdout)[0][0], b"entry")

    def test_unknown_options_and_empty_operands(self):
        for args in ([], ["--bad"], ["--work-dir", "", "--", "root"],
                     ["--work-dir", "work", "--", ""],
                     ["--work-dir", "work", "--", "root", "extra"]):
            with self.subTest(args=args):
                child = self.run_inventory(args)
                self.assertEqual((child.returncode, child.stdout), (64, b""))
                self.assertTrue(child.stderr.startswith(b"usage:"))

    def test_help(self):
        child = self.run_inventory(["--help"])
        self.assertEqual((child.returncode, child.stderr), (0, b""))
        self.assertTrue(child.stdout.startswith(b"usage:"))

    def test_missing_root(self):
        child = self.run_inventory(["--work-dir", str(self.work), "--", "absent"])
        self.assert_rejected(child, 74, b"inventory: cannot resolve root\n")

    def test_missing_work_directory(self):
        child = self.run_inventory(["--work-dir", "absent", "--", str(self.root)])
        self.assert_rejected(child, 74, b"inventory: cannot resolve work directory\n")

    def test_regular_file_root_rejected(self):
        path = self.put(b"file")
        child = self.run_inventory(["--work-dir", str(self.work), "--", os.fsdecode(path)])
        self.assert_rejected(child, 64, b"inventory: root and work directory must be directories\n")

    def test_work_directory_overlap_and_alias_rejected_before_staging(self):
        inner = self.root / "inner"
        inner.mkdir()
        alias = self.base / "alias"
        alias.symlink_to(inner, target_is_directory=True)
        for directory in (self.root, inner, alias):
            with self.subTest(directory=directory.name):
                child = self.run_inventory(["--work-dir", str(directory), "--", str(self.root)])
                self.assert_rejected(child, 64, b"inventory: work directory must be outside root\n")
        self.assertEqual(list(inner.iterdir()), [])

    def test_failed_find_prefix_is_not_published(self):
        self.put(b"present")
        self.inject("find", '/usr/bin/find "$@"; exit 7')
        self.assert_rejected(self.run_inventory(), 74,
                             b"inventory: traversal failed find=7 sort=0\n")

    def test_failed_sort_prefix_is_not_published(self):
        self.put(b"present")
        self.inject("sort", '/usr/bin/sort "$@"; exit 9')
        self.assert_rejected(self.run_inventory(), 74,
                             b"inventory: traversal failed find=0 sort=9\n")

    def test_metadata_failure_is_not_published(self):
        self.put(b"present")
        self.inject("stat", 'if [[ $1 == --printf ]]; then exit 4; fi\nexec /usr/bin/stat "$@"')
        self.assert_rejected(self.run_inventory(), 74, b"inventory: metadata lookup failed\n")

    def test_deterministic_final_symlink_replacement_rejected(self):
        self.put(b"present")
        # find's argv is -P ROOT ...; replacement occurs before metadata lookup.
        self.inject("find", '/usr/bin/find "$@" || exit\n'
                    '/usr/bin/rm -- "$2/present"\n/usr/bin/ln -s -- absent "$2/present"')
        self.assert_rejected(self.run_inventory(), 74, b"inventory: entry is no longer regular\n")

    def test_regular_replacement_is_observed_not_a_snapshot(self):
        self.put(b"present", b"old")
        self.inject("find", '/usr/bin/find "$@" || exit\n'
                    'printf replacement > "$2/new"\n/usr/bin/mv -- "$2/new" "$2/present"')
        child = self.run_inventory()
        self.assertEqual((child.returncode, child.stderr), (0, b""))
        self.assertEqual(decode_report(child.stdout)[0][:2], (b"present", b"11"))

    def test_malformed_metadata_rejected(self):
        self.put(b"present")
        self.inject("stat", "if [[ $1 == --printf ]]; then printf '%s' '1:2:$(touch injected):8000'; "
                    'else exec /usr/bin/stat "$@"; fi')
        self.assert_rejected(self.run_inventory(), 65, b"inventory: invalid metadata record\n")
        self.assertFalse((self.base / "injected").exists())

    def test_record_count_bound(self):
        # One trusted producer writes 10,001 repeated valid names. Duplicates
        # never arise in this quiescent tree; injection tests the count boundary.
        self.put(b"x")
        self.inject("find", "for ((i=0; i<10001; i++)); do printf 'x\\0'; done")
        self.assert_rejected(self.run_inventory(), 65, b"inventory: record limit exceeded\n")

    def test_path_length_bound(self):
        self.inject("find", "printf '%4096s\\0' x")
        self.assert_rejected(self.run_inventory(), 65, b"inventory: record limit exceeded\n")

    def test_empty_path_rejected(self):
        self.inject("find", "printf '\\0'")
        self.assert_rejected(self.run_inventory(), 65, b"inventory: empty pathname record\n")

    def test_staging_size_bound(self):
        self.inject("find", "/usr/bin/head -c 16777217 /dev/zero | /usr/bin/tr '\\0' x")
        self.assert_rejected(self.run_inventory(), 65, b"inventory: staged paths exceed 16 MiB\n")

    def test_output_failure_status(self):
        self.put(b"present")
        with open("/dev/full", "wb") as sink:
            child = self.run_inventory(stdout=sink)
        self.assertEqual(child.returncode, 74)
        self.assertIn(b"inventory: report delivery failed\n", child.stderr)

    def test_negative_control_ignoring_failed_find_is_detected(self):
        self.put(b"present")
        self.inject("find", '/usr/bin/find "$@"; exit 7')
        self.script.write_text(self.script.read_text().replace(
            'stages[0] != 0 || stages[1] != 0', 'stages[1] != 0'))
        child = self.run_inventory()
        # The normal failure assertion must reject this deliberately broken CLI.
        with self.assertRaises(AssertionError):
            self.assert_rejected(child, 74, b"inventory: traversal failed find=7 sort=0\n")
        self.assertEqual(child.returncode, 0)
        self.assertTrue(child.stdout)


def run():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(InventoryTests)
    result = unittest.TestResult()
    suite.run(result)
    names = unittest.defaultTestLoader.getTestCaseNames(InventoryTests)
    sources = [p for p in HERE.iterdir() if p.suffix in (".sh", ".py", ".md") or p.name == "fixture.json"]
    versions = {}
    for program in ("bash", "find", "sort", "stat", "realpath", "mktemp", "cat", "rm"):
        versions[program] = subprocess.check_output(["/usr/bin/" + program, "--version"],
                                                     env={"LC_ALL": "C"}, text=True).splitlines()[0]
    return {"schema_version": 1, "tests_run": result.testsRun, "tests": names,
            "failures": [str(case) + "\n" + error for case, error in result.failures + result.errors],
            "all_passed": result.wasSuccessful(), "versions": versions,
            "host": os.uname().nodename,
            "source_sha256": {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(sources)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--record", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    target = HERE / "results.json"
    if args.record:
        target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not result["all_passed"]:
        raise SystemExit("\n".join(result["failures"]))
    if args.check and json.loads(target.read_text()) != result:
        raise SystemExit("saved inventory evidence differs from current sources or run")
    print(f"PASS: {result['tests_run']} inventory contract tests, including a rejected negative control")


if __name__ == "__main__":
    main()
