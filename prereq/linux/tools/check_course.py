#!/usr/bin/env python3
"""Check delivered Linux lesson inventory, links, syntax and exact Bash examples.

Executes authored examples, not untrusted submissions. A temporary cwd is not a sandbox.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
FENCES = re.compile(r"^```([^\n]*)\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
LINKS = re.compile(r"(?<!!)\[[^\]\n]+\]\(([^)\n]+)\)")
SECTIONS = ("Prerequisites", "Learning goals", "Mental model", "Speaking the language",
            "Translation practice", "Worked examples", "Exercises", "Worked solutions", "Checkpoint")
EXAMPLE_TIMEOUT = 10


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def validate_manifest(manifest):
    if (not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"] != 1):
        raise ValueError("manifest schema_version must be 1")
    for field in ("delivered_lessons", "required_artifacts"):
        values = manifest.get(field)
        if not isinstance(values, list) or not values:
            raise ValueError(field + " must be a nonempty list")
        for value in values:
            if (not isinstance(value, str) or not value or Path(value).is_absolute()
                    or ".." in Path(value).parts or str(Path(value)) != value):
                raise ValueError(field + " requires normalized relative paths")
        if len(values) != len(set(values)):
            raise ValueError("duplicate registration in " + field)
    candidates = manifest.get("publication_candidate_lessons", [])
    if not isinstance(candidates, list):
        raise ValueError("publication_candidate_lessons must be a list")
    for value in candidates:
        if (not isinstance(value, str) or not value or Path(value).is_absolute()
                or ".." in Path(value).parts or str(Path(value)) != value):
            raise ValueError("publication_candidate_lessons requires normalized relative paths")
    if len(candidates) != len(set(candidates)):
        raise ValueError("duplicate registration in publication_candidate_lessons")
    if set(candidates) & set(manifest["delivered_lessons"]):
        raise ValueError("delivered and publication candidate lessons overlap")
    lessons = manifest["delivered_lessons"] + candidates
    if any(not name.startswith("lessons/") or not name.endswith(".md") for name in lessons):
        raise ValueError("delivered lessons must be Markdown paths under lessons/")
    counts = manifest.get("bash_example_counts")
    if (not isinstance(counts, dict) or set(counts) != set(lessons)
            or any(type(value) is not int or value < 0 for value in counts.values())):
        raise ValueError("bash_example_counts must map every delivered lesson to a nonnegative integer")


def fence_errors(source):
    """Reject broken course fences instead of letting the block regex skip them."""
    errors = []
    opened = None
    for number, line in enumerate(source.splitlines(), 1):
        if not re.match(r"^[ \t]*`{3,}", line):
            continue
        if not re.fullmatch(r"```[^`]*", line):
            errors.append(f"line {number}: course fences require exactly three unindented backticks")
            continue
        information = line[3:].strip()
        if opened is None:
            opened = number
        elif information:
            errors.append(f"line {number}: new fence before closing fence opened at line {opened}")
        else:
            opened = None
    if opened is not None:
        errors.append(f"line {opened}: unclosed fenced block")
    return errors


def run_example(program, directory, timeout=EXAMPLE_TIMEOUT):
    """Run an owned example and kill its ordinary process group on timeout.

    Examples are trusted course source; neither a new session nor a temporary
    directory contains deliberately escaping programs.
    """
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C", "HOME": str(directory)}
    argv = ["/bin/bash", "--noprofile", "--norc", "-c", program]
    child = subprocess.Popen(argv, cwd=directory, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, start_new_session=True)
    try:
        stdout, stderr = child.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.communicate()
        raise
    return subprocess.CompletedProcess(argv, child.returncode, stdout, stderr)


def check():
    failures = []
    try:
        manifest = json.loads((ROOT / "course_manifest.json").read_text(encoding="utf-8"),
                              object_pairs_hook=unique_keys)
        validate_manifest(manifest)
    except (OSError, UnicodeError, ValueError) as error:
        return {"lessons": 0, "delivered_lessons": 0, "candidate_lessons": 0, "bash_examples": 0, "local_links": 0,
                "shell_files": 0, "python_files": 0, "failures": [f"manifest: {error}"]}
    lesson_paths = manifest["delivered_lessons"] + manifest.get("publication_candidate_lessons", [])
    discovered = {str(p.relative_to(ROOT)) for p in (ROOT / "lessons").rglob("*.md")}
    if discovered != set(lesson_paths):
        failures.append("lesson inventory differs: " + str(sorted(discovered ^ set(lesson_paths))))
    required = set(lesson_paths + manifest["required_artifacts"])
    for name in sorted(required):
        path = ROOT / name
        if not path.is_file() or path.stat().st_size == 0:
            failures.append("missing or empty artifact: " + name)
    count, links = 0, 0
    for path in sorted(ROOT.rglob("*.md")):
        relative = str(path.relative_to(ROOT))
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as error:
            failures.append(f"{relative}: cannot read Markdown: {error}")
            continue
        malformed = fence_errors(source)
        if malformed:
            failures.extend(f"{relative}: {error}" for error in malformed)
        fences = list(FENCES.finditer(source))
        if relative in lesson_paths:
            for section in SECTIONS:
                if f"## {section}\n" not in source:
                    failures.append(f"{relative}: missing {section}")
            example_count = sum(fence[1].strip() == "bash" for fence in fences)
            declared = manifest["bash_example_counts"][relative]
            if example_count != declared:
                failures.append(f"{relative}: Bash example count {example_count} differs from declared {declared}")
            for index, fence in enumerate(fences):
                if fence[1].strip() != "bash":
                    continue
                count += 1
                label = f"{relative}: Bash block {count}"
                if (index + 1 >= len(fences) or fences[index + 1][1].strip() != "output"
                        or source[fence.end():fences[index + 1].start()].strip()):
                    failures.append(label + ": missing adjacent expected output")
                    continue
                expected = fences[index + 1][2]
                if malformed:
                    continue
                with tempfile.TemporaryDirectory(prefix="linux-course-example-") as work:
                    try:
                        result = run_example(fence[2], work)
                    except subprocess.TimeoutExpired:
                        failures.append(label + ": deadline exceeded")
                        continue
                    if (result.returncode != 0 or result.stderr
                            or result.stdout != expected.encode()):
                        failures.append(label + f": status={result.returncode}, "
                                        f"stdout={result.stdout!r}, stderr={result.stderr!r}, "
                                        f"expected={expected.encode()!r}")
        for link in LINKS.finditer(FENCES.sub("", source)):
            target = urlsplit(link[1].strip().strip("<>"))
            if target.scheme or target.netloc or not target.path:
                continue
            links += 1
            if not (path.parent / unquote(target.path)).exists():
                failures.append(f"{relative}: broken link {link[1]}")
    shells = list(ROOT.rglob("*.sh"))
    for path in shells:
        result = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-n", str(path)],
                                env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
                                capture_output=True, timeout=10)
        if result.returncode:
            failures.append(f"{path.relative_to(ROOT)}: shell syntax {result.stderr!r}")
    python_files = list(ROOT.rglob("*.py"))
    for path in python_files:
        try:
            compile(path.read_text(encoding="utf-8"), str(path), "exec")
        except (SyntaxError, UnicodeError, OSError) as error:
            failures.append(f"{path.relative_to(ROOT)}: Python syntax {error}")
    report = {"lessons": len(lesson_paths), "delivered_lessons": len(manifest["delivered_lessons"]),
              "candidate_lessons": len(manifest.get("publication_candidate_lessons", [])), "bash_examples": count, "local_links": links,
              "shell_files": len(shells), "python_files": len(python_files), "failures": failures}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, help="write actual check results and current source hashes")
    args = parser.parse_args()
    report = check()
    if args.record:
        sources = [p for p in ROOT.rglob("*") if p.is_file()
                   and (p.suffix in (".md", ".py", ".sh") or p == ROOT / "course_manifest.json")
                   and "__pycache__" not in p.parts]
        report["sha256"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in sorted(sources)}
        report["bash"] = subprocess.check_output(["/bin/bash", "--version"], text=True).splitlines()[0]
        report["host"] = os.uname().nodename
        args.record.write_text(json.dumps(report, indent=2) + "\n")
    for key in ("lessons", "delivered_lessons", "candidate_lessons", "bash_examples", "local_links", "shell_files", "python_files"):
        print(f"{key}: {report[key]}")
    for failure in report["failures"]:
        print("FAIL:", failure)
    if report["failures"]:
        return 1
    print("Registered delivered/candidate files and exact Bash outputs pass; candidate publication and project behavior require their separate gates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
