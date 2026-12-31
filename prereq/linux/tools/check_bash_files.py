#!/usr/bin/env python3
"""Exercise the full report function taught in lesson 014, with independent inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
LESSON = ROOT / "lessons/06_files/014_text_processing_and_relational_streams.md"
RECORD = ROOT / "verification/bash_files_check.json"
REQUESTS = b"amy\t200\t10\nbob\t500\t0\namy\t200\t15\ncara\t404\t0\nbob\t200\t7\namy\t500\t0\n"
ACCOUNTS = b"amy\tresearch\nbob\tresearch\ncara\tops\ndan\tsupport\n"
EXPECTED = b"ops requests=1 ok=0 bytes=0\nresearch requests=5 ok=3 bytes=32\n"
STALE = b"previous accepted report\n"
# Expected values come from the written schemas and arithmetic, not the AWK.
CASES = [
    ("six hand-derived requests", REQUESTS, ACCOUNTS, 0, EXPECTED),
    ("unterminated final records allowed", REQUESTS.rstrip(b"\n"), ACCOUNTS.rstrip(b"\n"), 0, EXPECTED),
    ("added successful Cara", REQUESTS + b"cara\t200\t9\n", ACCOUNTS, 0,
     b"ops requests=2 ok=1 bytes=9\nresearch requests=5 ok=3 bytes=32\n"),
    ("empty requests", b"", ACCOUNTS, 2, b""),
    ("empty accounts", REQUESTS, b"", 2, b""),
    ("empty status field", b"amy\t\t0\n", ACCOUNTS, 2, b""),
    ("extra request field", b"amy\t200\t0\tx\n", ACCOUNTS, 2, b""),
    ("bad decimal suffix", b"amy\t200\t2x\n", ACCOUNTS, 2, b""),
    ("leading zero", b"amy\t200\t00\n", ACCOUNTS, 2, b""),
    ("exponent syntax", b"amy\t200\t1e2\n", ACCOUNTS, 2, b""),
    ("negative bytes", b"amy\t200\t-1\n", ACCOUNTS, 2, b""),
    ("unsupported status", b"amy\t201\t0\n", ACCOUNTS, 2, b""),
    ("CRLF rejected", b"amy\t200\t0\r\n", ACCOUNTS, 2, b""),
    ("NUL rejected", b"amy\t200\t0\0\n", ACCOUNTS, 2, b""),
    ("non-ASCII ID", b"am\xff\t200\t0\n", ACCOUNTS, 2, b""),
    ("zero accepted", b"amy\t404\t0\n", ACCOUNTS, 0, b"research requests=1 ok=0 bytes=0\n"),
    ("maximum bytes", b"amy\t200\t9999\n", ACCOUNTS, 0, b"research requests=1 ok=1 bytes=9999\n"),
    ("bytes above maximum", b"amy\t200\t10000\n", ACCOUNTS, 2, b""),
    ("maximum records and sum", b"amy\t200\t9999\n" * 1000, ACCOUNTS, 0,
     b"research requests=1000 ok=1000 bytes=9999000\n"),
    ("too many requests", b"amy\t200\t0\n" * 1001, ACCOUNTS, 2, b""),
    ("duplicate identical account", REQUESTS, ACCOUNTS + b"amy\tresearch\n", 2, b""),
    ("duplicate conflicting account", REQUESTS, ACCOUNTS + b"amy\tops\n", 2, b""),
    ("missing Bob account", REQUESTS, b"amy\tresearch\ncara\tops\n", 3, b""),
    ("extra unique account allowed", REQUESTS, ACCOUNTS + b"ed\tother\n", 0, EXPECTED),
    ("empty team", REQUESTS, b"amy\t\nbob\tresearch\ncara\tops\n", 2, b""),
    ("long team", REQUESTS, b"amy\taaaaaaaaaaaaaaaaa\nbob\tresearch\ncara\tops\n", 2, b""),
    ("source-looking ID", b"$(touch injected)\t200\t0\n", ACCOUNTS, 2, b""),
    ("maximum ID and team length", b"a1234567\t200\t1\n", b"a1234567\taaaaaaaaaaaaaaaa\n", 0,
     b"aaaaaaaaaaaaaaaa requests=1 ok=1 bytes=1\n"),
    ("ID too long", b"a12345678\t200\t1\n", b"a12345678\tops\n", 2, b""),
    ("account ID too long", REQUESTS, ACCOUNTS + b"a12345678\tops\n", 2, b""),
    ("maximum account records", REQUESTS,
     b"amy\tresearch\nbob\tresearch\ncara\tops\n" +
     b"".join(f"u{n:04d}\tunused\n".encode() for n in range(997)), 0, EXPECTED),
    ("too many account records", REQUESTS,
     b"amy\tresearch\nbob\tresearch\ncara\tops\n" +
     b"".join(f"u{n:04d}\tunused\n".encode() for n in range(998)), 2, b""),
]


def extract():
    blocks = re.findall(r"^```bash\n(.*?)^```$", LESSON.read_text(), re.MULTILINE | re.DOTALL)
    candidates = [block for block in blocks if "\nbuild_report() {\n" in block]
    if len(candidates) != 1:
        raise ValueError("expected one build_report example")
    return "build_report() {\n" + candidates[0].split("\nbuild_report() {\n", 1)[1].split("\n}\n", 1)[0] + "\n}\n"


def execute(source, requests, accounts):
    with tempfile.TemporaryDirectory(prefix="bash-files-contract-") as temporary:
        work = Path(temporary)
        (work / "requests.tsv").write_bytes(requests)
        (work / "accounts.tsv").write_bytes(accounts)
        (work / "report.txt").write_bytes(STALE)
        env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C", "HOME": temporary}
        command = ("tab=$'\\t'\n" + source + "\nif build_report; then cat -- report.txt; "
                   "else status=$?; exit \"$status\"; fi\n")
        result = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", command],
                                cwd=work, env=env, capture_output=True, timeout=4)
        return result, (work / "report.txt").read_bytes(), not (work / "injected").exists()


def run():
    source = extract()
    results = []
    for name, requests, accounts, status, output in CASES:
        actual, published, no_injection = execute(source, requests, accounts)
        passed = ((actual.returncode, actual.stdout, actual.stderr) == (status, output, b"")
                  and published == (output if status == 0 else STALE) and no_injection)
        results.append({"name": name, "status": actual.returncode,
                        "stdout": actual.stdout.decode("ascii"),
                        "stderr": actual.stderr.decode("ascii"),
                        "publication_correct": published == (output if status == 0 else STALE),
                        "no_injection": no_injection, "passed": passed})
    mutant = source.replace("seen[$1]++ { bad=1; exit 2 }", "")
    if mutant == source:
        raise ValueError("negative-control mutation did not match")
    actual, _, _ = execute(mutant, REQUESTS, ACCOUNTS + b"amy\tresearch\n")
    rejected_control = actual.returncode != 2
    files = [LESSON, Path(__file__).resolve()]
    return {"schema_version": 1, "cases_run": len(results), "cases": results,
            "duplicate-check-negative-control-detected": rejected_control,
            "all_passed": rejected_control and all(case["passed"] for case in results),
            "bash": subprocess.check_output(["/bin/bash", "--version"], text=True).splitlines()[0],
            "awk": subprocess.check_output(["/usr/bin/awk", "--version"], text=True).splitlines()[0],
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--record", action="store_true")
    action.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = run()
    if args.record:
        RECORD.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not result["all_passed"]:
        raise SystemExit("report contract failed: " + repr(result))
    if args.check and json.loads(RECORD.read_text()) != result:
        raise SystemExit("saved report evidence differs from current source or run")
    print(f"PASS: {result['cases_run']} report cases and duplicate-check negative control")


if __name__ == "__main__":
    main()
