#!/usr/bin/env python3
"""Fault-test the delivered Linux course checker using disposable course copies.

Only copied Linux files are mutated. Workspace siblings are linked read-only by
convention so relative links into the adjacent mathematics course still resolve.
This tests authored course validation, not containment of malicious submissions.
"""
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
FENCES = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)


class CourseCheckerTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="linux-checker-fault-")
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name) / "workspace"
        self.workspace.mkdir()
        self.root = self.workspace / "linux"
        shutil.copytree(ROOT, self.root, ignore=shutil.ignore_patterns("__pycache__"))
        for sibling in ROOT.parent.iterdir():
            if sibling.name != ROOT.name:
                (self.workspace / sibling.name).symlink_to(sibling, target_is_directory=sibling.is_dir())
        self.manifest_path = self.root / "course_manifest.json"
        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.lesson = self.root / self.manifest["delivered_lessons"][0]
        self.original = self.lesson.read_text(encoding="utf-8")
        fences = list(FENCES.finditer(self.original))
        index = next(i for i, match in enumerate(fences) if match[1] == "bash")
        self.program, self.output = fences[index:index + 2]
        self.assertEqual(self.output[1], "output")

    def run_checker(self, *arguments):
        return subprocess.run(
            [sys.executable, "-B", str(self.root / "tools/check_course.py"), *arguments],
            cwd=self.workspace, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
            capture_output=True, text=True, timeout=30,
        )

    def rejected(self, explanation):
        result = self.run_checker()
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn(explanation, result.stdout)
        self.assertEqual(result.stderr, "", result.stderr)

    def write_lesson(self, text):
        self.lesson.write_text(text, encoding="utf-8")

    def replace_program(self, program):
        self.write_lesson(self.original[:self.program.start(2)] + program
                          + self.original[self.program.end(2):])

    def write_manifest(self):
        self.manifest_path.write_text(json.dumps(self.manifest, indent=2) + "\n", encoding="utf-8")

    def test_untouched_copy_passes_and_cross_course_links_resolve(self):
        self.assertTrue((self.workspace / "lessons").is_symlink())
        result = self.run_checker()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(result.stderr, "")
        self.assertNotIn("FAIL:", result.stdout)
        count = sum(self.manifest["bash_example_counts"].values())
        self.assertIn(f"bash_examples: {count}\n", result.stdout)

    def test_missing_registered_lesson_rejected(self):
        self.lesson.unlink()
        self.rejected("lesson inventory differs:")

    def test_missing_required_artifact_rejected(self):
        (self.root / "START_HERE.md").unlink()
        self.rejected("missing or empty artifact: START_HERE.md")

    def test_empty_required_artifact_rejected(self):
        (self.root / "START_HERE.md").write_text("", encoding="utf-8")
        self.rejected("missing or empty artifact: START_HERE.md")

    def test_missing_required_section_rejected(self):
        self.assertIn("## Checkpoint\n", self.original)
        self.write_lesson(self.original.replace("## Checkpoint\n", "## Removed checkpoint\n", 1))
        self.rejected("missing Checkpoint")

    def test_missing_expected_output_rejected(self):
        self.write_lesson(self.original[:self.output.start()] + self.original[self.output.end():])
        self.rejected("missing adjacent expected output")

    def test_wrong_expected_output_rejected(self):
        self.write_lesson(self.original[:self.output.start(2)] + "wrong fixture\n"
                          + self.original[self.output.end(2):])
        self.rejected("expected=b'wrong fixture\\n'")

    def test_unexpected_stdout_rejected(self):
        self.replace_program(self.program[2] + "printf 'unexpected stdout\\n'\n")
        self.rejected("unexpected stdout\\n")

    def test_stderr_even_with_zero_status_rejected(self):
        self.replace_program(self.program[2] + "printf 'unexpected stderr\\n' >&2\n")
        self.rejected("stderr=b'unexpected stderr\\n'")

    def test_nonzero_even_with_exact_stdout_rejected(self):
        self.replace_program(self.program[2] + "exit 7\n")
        self.rejected("status=7,")

    def test_unregistered_lesson_rejected(self):
        self.lesson.with_name("999_unregistered.md").write_text(self.original, encoding="utf-8")
        self.rejected("lesson inventory differs:")

    def test_removed_program_and_fixture_pair_rejected(self):
        self.write_lesson(self.original[:self.program.start()] + self.original[self.output.end():])
        self.rejected("Bash example count 8 differs from declared 9")

    def test_program_relabelled_as_console_rejected(self):
        self.write_lesson(self.original[:self.program.start(1)] + "console"
                          + self.original[self.program.end(1):])
        self.rejected("Bash example count 8 differs from declared 9")

    def test_missing_closing_fence_rejected(self):
        self.write_lesson(self.original[:self.program.end(2)] + self.original[self.program.end():])
        self.rejected("new fence before closing fence")

    def test_missing_count_inventory_rejected(self):
        del self.manifest["bash_example_counts"]
        self.write_manifest()
        self.rejected("manifest: bash_example_counts")

    def test_count_inventory_missing_a_lesson_rejected(self):
        del self.manifest["bash_example_counts"][self.manifest["delivered_lessons"][0]]
        self.write_manifest()
        self.rejected("manifest: bash_example_counts")

    def test_boolean_count_rejected(self):
        self.manifest["bash_example_counts"][self.manifest["delivered_lessons"][0]] = True
        self.write_manifest()
        self.rejected("manifest: bash_example_counts")

    def test_duplicate_json_keys_rejected(self):
        source = self.manifest_path.read_text(encoding="utf-8")
        self.manifest_path.write_text(source.replace("{", '{"schema_version": 1,', 1), encoding="utf-8")
        self.rejected("manifest: duplicate JSON key: schema_version")

    def test_duplicate_lesson_registration_rejected(self):
        self.manifest["delivered_lessons"].append(self.manifest["delivered_lessons"][0])
        self.write_manifest()
        self.rejected("manifest: duplicate registration in delivered_lessons")

    def test_manifest_parent_path_rejected(self):
        self.manifest["required_artifacts"].append("../README.md")
        self.write_manifest()
        self.rejected("manifest: required_artifacts requires normalized relative paths")

    def test_invalid_manifest_rejected_without_traceback(self):
        self.manifest_path.write_text("{not JSON", encoding="utf-8")
        self.rejected("manifest:")

    def test_missing_manifest_rejected_without_traceback(self):
        self.manifest_path.unlink()
        self.rejected("manifest:")

    def test_record_hashes_authoritative_manifest(self):
        destination = self.workspace / "record.json"
        result = self.run_checker("--record", str(destination))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        record = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(record["failures"], [])
        self.assertIn("course_manifest.json", record["sha256"])

    def test_timeout_kills_descendant_and_reaps_direct_child(self):
        specification = importlib.util.spec_from_file_location(
            "copied_course_checker", self.root / "tools/check_course.py")
        checker = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(checker)
        real_popen = subprocess.Popen
        children = []

        def launch(*args, **kwargs):
            child = real_popen(*args, **kwargs)
            children.append(child)
            return child

        def deadline(_signum, _frame):
            raise AssertionError("timeout cleanup itself exceeded three seconds")

        previous = signal.signal(signal.SIGALRM, deadline)
        started = time.monotonic()
        try:
            signal.setitimer(signal.ITIMER_REAL, 3)
            with patch.object(checker.subprocess, "Popen", side_effect=launch):
                with self.assertRaises(subprocess.TimeoutExpired):
                    checker.run_example("sleep 60 &\nprintf '%s\\n' \"$!\" > descendant.pid\nwait\n",
                                        str(self.workspace), timeout=0.1)
            self.assertLess(time.monotonic() - started, 3)
            self.assertEqual(len(children), 1)
            self.assertEqual(children[0].returncode, -signal.SIGKILL)
            with self.assertRaises(ChildProcessError):
                os.waitpid(children[0].pid, os.WNOHANG)
            descendant = int((self.workspace / "descendant.pid").read_text())
            # Orphan reaping belongs to the host's subreaper/init. An absent
            # process or a terminated zombie both establish no running sleep.
            status_path = Path(f"/proc/{descendant}/status")
            try:
                state = next(line for line in status_path.read_text().splitlines()
                             if line.startswith("State:"))
            except FileNotFoundError:
                pass
            else:
                self.assertIn("Z", state, state)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)
            # These handles were created by this test. Cleanup also runs if a
            # regression leaves the descendant holding a captured pipe open.
            for child in children:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.communicate(timeout=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
