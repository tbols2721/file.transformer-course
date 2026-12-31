"""Check the exact short/long parser contracts taught in Linux lesson 010.

Only trusted authored Bash is extracted and executed. Temporary working areas
provide test independence; this is not a sandbox for untrusted shell programs.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[1]
LESSON = ROOT / "lessons/04_bash_data/010_records_bytes_and_argument_parsing.md"
RECORD = ROOT / "verification/bash_data_check.json"
# Inputs and outputs were specified from the written contract, independently of
# the extracted function bodies. Every case also requires no created files.
CASES = (
    ("short", [], 0, "verbose=no output=<> operands=0\n", ""),
    ("short", ["-o", ""], 0, "verbose=no output=<> operands=0\n", ""),
    ("short", ["-o", "first", "-o", "last"], 0, "verbose=no output=<last> operands=0\n", ""),
    ("short", ["-vvv", "item"], 0, "verbose=yes output=<> operands=1\noperand=<item>\n", ""),
    ("short", ["-q"], 64, "", "unknown option -q\n"),
    ("short", ["-o"], 64, "", "missing value for -o\n"),
    ("short", ["--", "-o", "x"], 0, "verbose=no output=<> operands=2\noperand=<-o>\noperand=<x>\n", ""),
    ("short", ["-o", "--", "file"], 0, "verbose=no output=<--> operands=1\noperand=<file>\n", ""),
    ("short", ["file", "-v"], 0, "verbose=no output=<> operands=2\noperand=<file>\noperand=<-v>\n", ""),
    ("short", ["-o", "$(touch injected)", "a b"], 0,
     "verbose=no output=<$(touch injected)> operands=1\noperand=<a b>\n", ""),
    ("long", [], 64, "", "at least one operand required\n"),
    ("long", ["--"], 64, "", "at least one operand required\n"),
    ("long", ["--label"], 64, "", "missing --label value\n"),
    ("long", ["--qui", "file"], 64, "", "unknown option: --qui\n"),
    ("long", ["--label=", "--label=second", "file"], 64, "", "duplicate --label\n"),
    ("long", ["file", "--unknown"], 0,
     "quiet=no label-seen=no label=<> operands=2\noperand=<file>\noperand=<--unknown>\n", ""),
    ("long", ["--label=a=b", "file"], 0,
     "quiet=no label-seen=yes label=<a=b> operands=1\noperand=<file>\n", ""),
    ("long", ["--label", "", "file"], 0,
     "quiet=no label-seen=yes label=<> operands=1\noperand=<file>\n", ""),
    ("long", ["--", "--quiet"], 0,
     "quiet=no label-seen=no label=<> operands=1\noperand=<--quiet>\n", ""),
    ("long", ["--label", "--", "item"], 0,
     "quiet=no label-seen=yes label=<--> operands=1\noperand=<item>\n", ""),
    ("long", ["--quiet", "--quiet", ""], 0,
     "quiet=yes label-seen=no label=<> operands=1\noperand=<>\n", ""),
    ("long", ["--label", "$(touch injected)", "a\nb"], 0,
     "quiet=no label-seen=yes label=<$(touch injected)> operands=1\noperand=<a\nb>\n", ""),
)


def extract_functions():
    text = LESSON.read_text(encoding="utf-8")
    blocks = re.findall(r"^```bash\n(.*?)^```$", text, re.MULTILINE | re.DOTALL)
    functions = {}
    for kind in ("short", "long"):
        candidates = [b for b in blocks if b.startswith(f"parse_{kind}() {{\n")]
        if len(candidates) != 1 or "\n}\n" not in candidates[0]:
            raise ValueError(f"expected one complete parse_{kind} teaching example")
        functions[kind] = candidates[0].split("\n}\n", 1)[0] + "\n}\n"
    return functions


def record():
    functions = extract_functions()
    results = []
    for kind, args, expected_status, expected_stdout, expected_stderr in CASES:
        with tempfile.TemporaryDirectory(prefix="bash-data-contract-") as temporary:
            # HOME here belongs only to the controlled child environment.
            env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C", "HOME": temporary}
            child = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c",
                                    functions[kind] + f'parse_{kind} "$@"', "parser-review", *args],
                                   cwd=temporary, env=env, capture_output=True,
                                   text=True, encoding="utf-8", timeout=3)
            unchanged = not any(Path(temporary).iterdir())
            passed = ((child.returncode, child.stdout, child.stderr)
                      == (expected_status, expected_stdout, expected_stderr) and unchanged)
            results.append({"parser": kind, "argv": args, "status": child.returncode,
                            "stdout": child.stdout, "stderr": child.stderr,
                            "no_created_files": unchanged, "passed": passed})
    version = subprocess.run(["/bin/bash", "--version"], check=True, capture_output=True,
                             text=True, env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"}).stdout.splitlines()[0]
    sources = (LESSON, Path(__file__).resolve())
    return {"schema_version": 1, "bash": version, "cases_run": len(results),
            "all_passed": all(case["passed"] for case in results), "cases": results,
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sources}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--output", type=Path)
    action.add_argument("--check", nargs="?", const=RECORD, type=Path)
    args = parser.parse_args()
    result = record()
    if args.output is not None:
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not result["all_passed"]:
        raise SystemExit("parser contract failure: " + str([r for r in result["cases"] if not r["passed"]]))
    if args.check is not None and json.loads(args.check.read_text(encoding="utf-8")) != result:
        raise SystemExit("saved parser evidence differs from current sources or run")
    print(f"PASS: {result['cases_run']} parser contract cases; literal arguments and no created files")


if __name__ == "__main__":
    main()
