"""Check a mathematics worksheet plus foundation labs and data validation.

Without --reference, incomplete answers intentionally produce a failing exit
status. With --reference, check the supplied solutions and the runnable project.
No packages, accounts, GPU, or network access are required.
"""

import argparse
from fractions import Fraction
import importlib.util
import math
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED_LABS = (
    "01_arithmetic.py",
    "02_fractions.py",
    "03_rates_and_scale.py",
    "04_lines.py",
)
EXPECTED = {
    "addition": 127,
    "quotient": 12,
    "remainder": 7,
    "signed_expression": 22,
    "fraction_sum": Fraction(13, 24),
    "remaining_fraction": Fraction(8, 21),
    "pooled_accuracy": Fraction(13, 25),
    "relative_increase": Fraction(1, 2),
    "seconds": 144,
    "raw_bytes": 8000000,
    "equation_solution": 7,
    "inequality_boundary": -3,
    "inequality_comparison": "<=",
    "slope": 2,
    "intercept": 4,
    "prediction": 14,
}


# Added 2026-12-09: Q4 requires an exact Fraction; Q5-Q7 also allow floats.
# Float tolerance covers rounding in these short calculations, not exact equality.
def answer_matches(name, actual, expected):
    if name == "fraction_sum":
        return isinstance(actual, Fraction) and actual == expected
    if name in {"remaining_fraction", "pooled_accuracy", "relative_increase"}:
        if isinstance(actual, float):
            return math.isclose(actual, float(expected), rel_tol=1e-12, abs_tol=0.0)
        return actual == expected
    if name == "inequality_comparison":
        return isinstance(actual, str) and actual.strip().replace("≤", "<=") == expected
    return actual == expected


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_project():
    project = load_module(ROOT / "projects/01_measurement/analyze.py", "measurement_reference")
    runs = project.read_runs(ROOT / "projects/01_measurement/measurements.csv")
    report = project.summarize(runs)
    expected = {"runs": 5, "records": 140, "correct": 100,
                "elapsed_seconds_exact": "40", "pooled_accuracy_exact": "5/7",
                "pooled_records_per_second_exact": "7/2", "equal_run_accuracy_exact": "17/25",
                "equal_run_records_per_second_exact": "208/45"}
    for key, value in expected.items():
        if report.get(key) != value:
            raise AssertionError(f"Project field {key}: {report.get(key)!r} != {value!r}")

    invalid = {
        "zero time": "A,10,0,9\n",
        "negative time": "A,10,-1,9\n",
        "nonfinite time": "A,10,NaN,9\n",
        "too many correct": "A,10,1,11\n",
        "negative correct": "A,10,1,-1\n",
        "zero records": "A,0,1,0\n",
        "noninteger count": "A,10.5,1,9\n",
        "duplicate ID": "A,10,1,9\nA,10,2,8\n",
        "empty ID": ",10,1,9\n",
        "missing time": "A,10,,9\n",
        "extra field": "A,10,1,9,unexpected\n",
        "missing field": "A,10,1\n",
        "no runs": "",
        "unterminated quote": 'A,10,1,"9\n',
        "characters after closing quote": 'A,10,1,"9"unexpected\n',
    }
    header = "run_id,records,elapsed_seconds,correct\n"
    with tempfile.TemporaryDirectory(prefix="foundation-data-check-") as directory:
        path = Path(directory) / "input.csv"
        for description, rows in invalid.items():
            path.write_text(header + rows, encoding="utf-8")
            try:
                project.read_runs(path)
            except ValueError:
                continue
            raise AssertionError("Project accepted invalid case: " + description)
        path.write_text("run_id,records,elapsed_seconds\nA,10,1\n", encoding="utf-8")
        try:
            project.read_runs(path)
        except ValueError:
            pass
        else:
            raise AssertionError("Project accepted an invalid header")

        # Blank physical lines must not shift the reported location of bad data.
        path.write_text(header + "A,10,1,9\n\nB,10,0,9\n", encoding="utf-8")
        try:
            project.read_runs(path)
        except ValueError as error:
            if not str(error).startswith("line 4:"):
                raise AssertionError(f"Wrong physical line for invalid row: {error}") from error
        else:
            raise AssertionError("Project accepted zero time after a blank line")

        # Malformed quoting must produce the CLI's normal validation failure.
        path.write_text(header + 'A,10,1,"9\n', encoding="utf-8")
        result = subprocess.run([sys.executable, "-I",
                                 str(ROOT / "projects/01_measurement/analyze.py"), str(path)],
                                cwd=directory, capture_output=True, text=True,
                                timeout=10, check=False)
        if (result.returncode != 2 or result.stdout
                or "Invalid measurements: line 2: invalid CSV:" not in result.stderr
                or "Traceback" in result.stderr):
            raise AssertionError(f"Malformed CSV had unexpected CLI behavior: {result}")

        # Exact decimal conversion and zero successes are valid boundary cases.
        path.write_text(header + "A,1,0.1,0\nB,2,2e-1,2\n", encoding="utf-8")
        decimal_report = project.summarize(project.read_runs(path))
        if decimal_report["elapsed_seconds_exact"] != "3/10":
            raise AssertionError("Decimal time was not preserved exactly")
        if decimal_report["pooled_records_per_second_exact"] != "10":
            raise AssertionError("Exact decimal throughput is wrong")
        if decimal_report["pooled_accuracy_exact"] != "2/3":
            raise AssertionError("Valid zero-success run was handled incorrectly")
    try:
        project.summarize([])
    except ValueError:
        pass
    else:
        raise AssertionError("Project accepted an empty summary")
    return len(invalid) + 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="check supplied worked answers")
    args = parser.parse_args()
    relative = "solutions/foundations.py" if args.reference else "exercises/foundations.py"
    try:
        worksheet = load_module(ROOT / relative, "foundation_worksheet")
    except Exception as error:
        print(f"Could not load {relative}: {type(error).__name__}: {error}")
        return 1
    incorrect = incomplete = 0
    for name, expected in EXPECTED.items():
        actual = getattr(worksheet, name, None)
        if actual is None:
            incomplete += 1
            print("INCOMPLETE:", name)
        elif not answer_matches(name, actual, expected):
            incorrect += 1
            print(f"INCORRECT: {name}; review its question and units")
        else:
            print("CORRECT:", name)

    try:
        paths = [ROOT / "labs/foundations" / name for name in REQUIRED_LABS]
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise AssertionError("Missing required calculator labs: " + ", ".join(missing))
        for path in paths:
            result = subprocess.run([sys.executable, "-I", str(path)], cwd=ROOT,
                                    capture_output=True, text=True, timeout=10, check=False)
            if result.returncode:
                raise AssertionError(f"Lab failed: {path.name}: {result.stderr}")
        rejected = check_project()
    except (AssertionError, ValueError, subprocess.TimeoutExpired) as error:
        print("REFERENCE FAILURE:", error)
        return 1
    print(f"{len(REQUIRED_LABS)} calculator labs and project checks passed, "
          f"including {rejected} invalid inputs.")
    print(f"Worksheet: {len(EXPECTED) - incorrect - incomplete} correct, "
          f"{incorrect} incorrect, {incomplete} incomplete.")
    return 1 if incorrect or incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
