#!/usr/bin/env python3
"""Check the Bash audit CLI against an independent byte-oriented contract oracle."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "labs/01_bash/record_audit.sh"
SAVED = SCRIPT.parent / "results.json"
ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "LANG": "C"}
HEADER = b"id\tstatus\tbytes\n"
MAX_INPUT = 480016


def oracle(data):
    """Independent whole-input bytes model: no shell parsing/chunking/arithmetic."""
    if len(data) > MAX_INPUT or b"\0" in data or b"\r" in data:
        raise ValueError("invalid bytes or bound")
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    if not lines or lines[0] != b"id\tstatus\tbytes" or not 1 <= len(lines) - 1 <= 10000:
        raise ValueError("header or record count")
    values = []
    for line in lines[1:]:
        parts = line.split(b"\t")
        if len(line) > 47 or len(parts) != 3:
            raise ValueError("record shape")
        identifier, status, digits = parts
        if not re.fullmatch(rb"[A-Za-z0-9][A-Za-z0-9_.-]{0,31}", identifier):
            raise ValueError("identifier")
        if status not in (b"ok", b"fail") or not re.fullmatch(rb"[0-9]{1,9}", digits):
            raise ValueError("status or decimal")
        values.append((status, int(digits, 10)))
    good = sum(status == b"ok" for status, _ in values)
    return (f"records={len(values)}\nok={good}\nfail={len(values) - good}\n"
            f"bytes={sum(number for _, number in values)}\n").encode("ascii")


def invoke(arguments, directory, data=None, script=SCRIPT, stdin=None):
    return subprocess.run([str(script), *arguments], input=data, stdin=stdin,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          cwd=directory, env=ENV, timeout=15, check=False)


def verify():
    checks = []

    def record(name, result, status, stdout, stderr_required):
        if result.returncode != status or result.stdout != stdout:
            raise AssertionError(f"{name}: status/stdout mismatch: "
                                 f"{result.returncode}, {result.stdout!r}, {result.stderr!r}")
        if bool(result.stderr) != stderr_required:
            raise AssertionError(f"{name}: unexpected stderr: {result.stderr!r}")
        checks.append({"name": name, "status": status, "stdout_bytes": len(stdout),
                       "diagnostic": stderr_required})

    valid = {
        "minimum_zero": HEADER + b"a\tok\t0\n",
        "unterminated_last": HEADER + b"a\tok\t0008\nb\tfail\t09",
        "leading_zero_and_duplicates": HEADER + b"same\tok\t000000008\nsame\tfail\t000000009\n",
        "identifier_punctuation": HEADER + b"A0_.-\tfail\t123\n",
        "maximum_identifier": HEADER + b"A" * 32 + b"\tok\t1\n",
        "maximum_total_and_input": HEADER + (b"Z" * 32 + b"\tfail\t999999999\n") * 10000,
        "maximum_records_short": HEADER + b"a\tok\t1\n" * 10000,
        "chunk_boundary_multiple": HEADER + b"a\tok\t1\n" * 1168 + b"b\tok\t0002",
        "exact_4096_byte_eof": HEADER + b"a\tok\t1\n" * 582 + b"b\tok\t2",
        "exact_8192_byte_eof": HEADER + b"a\tok\t1\n" * 1168,
    }
    rng = random.Random(90210)
    for case in range(12):
        rows = []
        for index in range(1 + case * 3):
            number = rng.randrange(1000000000)
            digits = str(number).zfill(rng.randrange(len(str(number)), 10))
            rows.append(f"id{index}\t{rng.choice(('ok', 'fail'))}\t{digits}".encode())
        valid[f"seeded_valid_{case:02}"] = HEADER + b"\n".join(rows) + (b"\n" if case % 2 else b"")

    injection = b"a[$(printf hit>injected)]"
    invalid = {
        "empty": b"", "header_only": HEADER,
        "header_unterminated_only": HEADER[:-1], "wrong_header": b"ID\tstatus\tbytes\na\tok\t1\n",
        "header_crlf": HEADER.replace(b"\n", b"\r\n") + b"a\tok\t1\n",
        "data_crlf": HEADER + b"a\tok\t1\r\n",
        "missing_field": HEADER + b"a\tok\n",
        "empty_identifier": HEADER + b"\tok\t1\n",
        "empty_middle": HEADER + b"a\t\t1\n",
        "adjacent_empty_extra": HEADER + b"a\t\tok\t1\n",
        "empty_bytes": HEADER + b"a\tok\t\n",
        "extra_column": HEADER + b"a\tok\t1\textra\n",
        "trailing_tab": HEADER + b"a\tok\t1\t\n",
        "blank_record": HEADER + b"a\tok\t1\n\n",
        "identifier_leading_dot": HEADER + b".a\tok\t1\n",
        "identifier_leading_hyphen": HEADER + b"-a\tok\t1\n",
        "identifier_too_long": HEADER + b"a" * 33 + b"\tok\t1\n",
        "status_case": HEADER + b"a\tOK\t1\n",
        "decimal_sign": HEADER + b"a\tok\t+1\n",
        "decimal_negative": HEADER + b"a\tok\t-1\n",
        "decimal_fraction": HEADER + b"a\tok\t1.0\n",
        "decimal_space": HEADER + b"a\tok\t 1\n",
        "decimal_hex": HEADER + b"a\tok\t0xff\n",
        "decimal_expression": HEADER + b"a\tok\t1+2\n",
        "decimal_overflow_length": HEADER + b"a\tok\t9999999999\n",
        "decimal_unicode": HEADER + "a\tok\t１２\n".encode(),
        "non_ascii_identifier": HEADER + b"\xff\tok\t1\n",
        "control_byte": HEADER + b"a\tok\t1\x1b\n",
        "arithmetic_injection": HEADER + b"a\tok\t" + injection + b"\n",
        "command_substitution_literal": HEADER + b"a\tok\t$(>owned)\n",
        "nul_header": b"id\0\tstatus\tbytes\na\tok\t1\n",
        "nul_record": HEADER + b"a\tok\t1\0\n",
        "nul_after_valid": HEADER + b"a\tok\t1\n\0",
        "late_invalid_no_partial_summary": HEADER + b"a\tok\t1\n" * 1000 + b"z\tbad\t2\n",
        "record_limit": HEADER + b"a\tok\t1\n" * 10001,
        "line_limit": HEADER + b"a" * 48 + b"\n",
        "unbounded_line_stops": HEADER + b"a" * 20000,
        "input_limit": valid["maximum_total_and_input"] + b"x",
    }
    # Explicit NUL positions around the reader's 4096-byte boundaries.
    for offset in (4095, 4096, 4097, 8191, 8192):
        data = valid["maximum_records_short"]
        invalid[f"nul_at_{offset}"] = data[:offset] + b"\0" + data[offset:]

    with tempfile.TemporaryDirectory(prefix="record-audit-check-") as temporary:
        directory = Path(temporary)
        for name, data in valid.items():
            expected = oracle(data)
            result = invoke(["-"], directory, data=data)
            record(name, result, 0, expected, False)
        for name, data in invalid.items():
            try:
                oracle(data)
            except ValueError:
                pass
            else:
                raise AssertionError(f"invalid fixture accepted by independent oracle: {name}")
            record(name, invoke(["-"], directory, data=data), 65, b"", True)
            if (directory / "injected").exists() or (directory / "owned").exists():
                raise AssertionError(f"payload executed in {name}")
        data = valid["unterminated_last"]
        hostile_names = ("ordinary.tsv", "two words.tsv", "-n", "--help", "a\tb.tsv", "a\nb.tsv",
                         "*.tsv", "$(printf hit>filename_injected).tsv", "quotes'\".tsv", "-")
        for index, name in enumerate(hostile_names):
            source = directory / name
            source.write_bytes(data)
            source.chmod(0o400)
            before = (source.read_bytes(), source.stat().st_mtime_ns, source.stat().st_mode)
            argument = "./-" if name == "-" else name
            record(f"hostile_filename_{index}", invoke(["--", argument], directory), 0, oracle(data), False)
            after = (source.read_bytes(), source.stat().st_mtime_ns, source.stat().st_mode)
            if before != after or (directory / "filename_injected").exists():
                raise AssertionError("input mutation or filename execution")
        record("bare_space_filename", invoke(["two words.tsv"], directory), 0, oracle(data), False)
        for index, arguments in enumerate(([], ["--"], ["--unknown"], ["-n"], ["--help", "extra"],
                                            ["ordinary.tsv", "extra"], ["--", "ordinary.tsv", "extra"])):
            record(f"usage_{index}", invoke(arguments, directory, data=b""), 64, b"", True)
        for name, arguments in (("missing_file", ["missing.tsv"]), ("directory_file", ["."]),
                                ("empty_filename", [""])):
            record(name, invoke(arguments, directory), 74, b"", True)
        sample = SCRIPT.parent / "sample.tsv"
        record("packaged_sample_external_directory", invoke([str(sample)], directory),
               0, oracle(sample.read_bytes()), False)
        help_result = invoke(["--help"], directory)
        expected_help = ("Usage: record_audit.sh [--] FILE\n"
                         "       record_audit.sh --help\n"
                         "Use - as FILE to read standard input.\n"
                         "Input: exact id<TAB>status<TAB>bytes header; 1..10000 records.\n"
                         "ID: 1..32 ASCII letters/digits/underscore/dot/hyphen; starts alphanumeric.\n"
                         "Status: ok or fail. Bytes: 1..9 ASCII decimal digits, including leading zeros.\n"
                         "Limits: 47 bytes per record; 480016 input bytes. NUL and CR are rejected.\n"
                         "Output after full validation: records=, ok=, fail=, bytes= on four lines.\n"
                         "Exit: 0 success/help; 64 usage; 65 malformed input; 74 I/O/runtime failure.\n").encode()
        record("help_contract", help_result, 0, expected_help, False)
        # /dev/full is a Linux error sink: writes fail with ENOSPC; no user file
        # is created or changed. Exercise both help and final-summary writes.
        for name, arguments, payload in (("help_output_failure", ["--help"], b""),
                                         ("summary_output_failure", ["-"], data)):
            with open("/dev/full", "wb") as sink:
                result = subprocess.run([str(SCRIPT), *arguments], input=payload,
                                        stdout=sink, stderr=subprocess.PIPE, cwd=directory,
                                        env=ENV, timeout=15, check=False)
            if result.returncode != 74 or not result.stderr:
                raise AssertionError(f"{name}: output failure was not reported")
            checks.append({"name": name, "status": 74, "stdout_sink": "/dev/full",
                           "diagnostic": True})

        # Linux directory descriptors cannot be read as byte streams by cat.
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            result = invoke(["-"], directory, stdin=descriptor)
        finally:
            os.close(descriptor)
        record("real_source_read_error_and_parser_failure", result, 65, b"", True)
        if b"Is a directory" not in result.stderr:
            raise AssertionError("source error fixture did not exercise cat read failure")

        # Fault injection: a producer delivers fully valid bytes, then fails.
        # This copy tests the publication gate; it is not a claim of an actual
        # storage-device fault after a successful partial read.
        source_text = SCRIPT.read_text()
        old = '/bin/cat <&"$1" | parse_records'
        if source_text.count(old) != 1:
            raise AssertionError("source-stage fault injection anchor changed")
        fault = directory / "source_failure.sh"
        fault.write_text(source_text.replace(old, '{ /bin/cat <&"$1"; exit 9; } | parse_records'))
        fault.chmod(0o700)
        record("valid_prefix_then_producer_failure", invoke(["-"], directory, data=data, script=fault),
               74, b"", True)

        # Deliberately unsafe control: evaluating a string as arithmetic can
        # execute the fixed owned marker payload. It never receives user text.
        control = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c",
                                  'value=$1; number=$((value)); printf "%s\\n" "$number"',
                                  "owned-control", injection.decode("ascii")],
                                 cwd=directory, env=ENV, capture_output=True, timeout=5)
        if (control.returncode, control.stdout, control.stderr) != (0, b"0\n", b""):
            raise AssertionError("arithmetic control did not execute as expected")
        if (directory / "injected").read_bytes() != b"hit":
            raise AssertionError("arithmetic injection detector did not detect the wrong control")
        checks.append({"name": "unsafe_arithmetic_control_detected", "status": 0,
                       "stdout_bytes": 2, "diagnostic": False, "owned_marker_created": True})

    bash = subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", 'printf "%s" "$BASH_VERSION"'],
                          capture_output=True, env=ENV, check=True).stdout.decode("ascii")
    return {"schema": 1, "passed": True,
            "runtime": {"python": platform.python_version(), "bash": bash,
                        "system": platform.system(), "machine": platform.machine()},
            "source_sha256": {"linux/labs/01_bash/record_audit.sh": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
                              "linux/tools/check_bash_lab.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                              "linux/labs/01_bash/sample.tsv": hashlib.sha256((SCRIPT.parent / "sample.tsv").read_bytes()).hexdigest()},
            "summary": {"checks": len(checks), "valid_stdin_cases": len(valid),
                        "invalid_stdin_cases": len(invalid), "hostile_filenames": len(hostile_names),
                        "detected_unsafe_controls": 1},
            "checks": checks,
            "limits": ["GNU/Linux and Bash 5.2 target; trusted executable/startup environment",
                       "Input producer completion is checked; upstream writers feeding stdin are owned by caller",
                       "Memory bound follows source structure; no memory/performance benchmark",
                       "Fault-injected producer tests publication gate, not physical storage-fault behavior"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, help="write actual evidence after successful checks")
    group.add_argument("--check", nargs="?", type=Path, const=SAVED, help="compare a fresh run to saved evidence")
    args = parser.parse_args()
    try:
        result = verify()
        if args.check and json.loads(args.check.read_text()) != result:
            raise AssertionError("saved evidence differs from fresh runtime, source, or checks")
        if args.output:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(f'PASS: {result["summary"]["checks"]} Bash CLI contract checks; '
              f'{result["summary"]["detected_unsafe_controls"]} unsafe control detected')
        if args.check:
            print("PASS: exact saved evidence match")
        return 0
    except (AssertionError, OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
