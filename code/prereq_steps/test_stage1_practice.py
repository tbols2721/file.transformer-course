"""Stage 1 answer contracts and published calculator output, without reader writes."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
COURSE = ROOT / "prereq"


def run_python(path, cwd, *args):
    return subprocess.run(
        [sys.executable, "-B", str(path), *args], cwd=cwd,
        env={**os.environ, "OMP_NUM_THREADS": "4", "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True, text=True, timeout=20, check=False,
    )


@pytest.fixture
def sandbox(tmp_path):
    """Copy just the files the checker needs; all imports stay in tmp_path."""
    course = tmp_path / "prereq"
    for relative in (
        "exercises/foundations.py", "solutions/foundations.py", "tools/check_foundations.py",
        "labs/foundations/01_arithmetic.py", "labs/foundations/02_fractions.py",
        "labs/foundations/03_rates_and_scale.py", "labs/foundations/04_lines.py",
        "projects/01_measurement/analyze.py", "projects/01_measurement/measurements.csv",
    ):
        destination = course / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(COURSE / relative, destination)
    return course


def check_filled(sandbox, name, expression, correct):
    source = (sandbox / "solutions/foundations.py").read_text()
    source, count = re.subn(rf"^{name} = .*", f"{name} = {expression}", source, flags=re.M)
    assert count == 1
    (sandbox / "exercises/foundations.py").write_text(source)
    result = run_python(sandbox / "tools/check_foundations.py", sandbox.parent)
    expected = ("Worksheet: 16 correct, 0 incorrect, 0 incomplete." if correct else
                "Worksheet: 15 correct, 1 incorrect, 0 incomplete.")
    assert result.returncode == (0 if correct else 1), result.stderr + result.stdout
    assert result.stdout.splitlines()[-1] == expected
    assert not result.stderr


def test_empty_worksheet(sandbox):
    result = run_python(sandbox / "tools/check_foundations.py", sandbox.parent)
    assert result.returncode == 1
    assert result.stdout.splitlines()[-1] == "Worksheet: 0 correct, 0 incorrect, 16 incomplete."
    assert not result.stderr


def test_reference_worksheet(sandbox):
    result = run_python(sandbox / "tools/check_foundations.py", sandbox.parent, "--reference")
    assert result.returncode == 0, result.stderr + result.stdout
    assert result.stdout.splitlines()[-1] == "Worksheet: 16 correct, 0 incorrect, 0 incomplete."
    assert not result.stderr


def test_exact_fraction_question(sandbox):
    for expression in ("Fraction(13, 24)", "Fraction(26, 48)",
                       "Fraction(5, 12) + Fraction(1, 8)", "Fraction('13/24')"):
        check_filled(sandbox, "fraction_sum", expression, True)
    for expression in ("5 / 12 + 1 / 8", "Fraction(13, 25)",
                       "Fraction(13, 24) + Fraction(1, 10**14)"):
        check_filled(sandbox, "fraction_sum", expression, False)


def test_remaining_fraction_forms(sandbox):
    for expression in ("Fraction(8, 21)", "1 - (Fraction(2, 7) + Fraction(1, 3))",
                       "8 / 21", "1 - 2 / 7 - 1 / 3", "float(Fraction(8, 21))"):
        check_filled(sandbox, "remaining_fraction", expression, True)
    for expression in ("8 / 21 + 1e-10", "Fraction(8, 21) + Fraction(1, 10**14)",
                       "(1 - 2 / 7) * (1 - 1 / 3)", "float('nan')", "float('inf')"):
        check_filled(sandbox, "remaining_fraction", expression, False)


def test_pooled_accuracy_forms(sandbox):
    for expression in ("Fraction(13, 25)", "Fraction(52, 100)", "Fraction('0.52')",
                       "0.52", "52 / 100", "(7 + 45) / (10 + 90)"):
        check_filled(sandbox, "pooled_accuracy", expression, True)
    for expression in ("0.52 + 1e-10", "Fraction(13, 25) + Fraction(1, 10**14)",
                       "(7 / 10 + 45 / 90) / 2", "52", "float('nan')", "float('-inf')"):
        check_filled(sandbox, "pooled_accuracy", expression, False)


def test_relative_increase_forms(sandbox):
    for expression in ("Fraction(1, 2)", "Fraction('0.5')", "Fraction(45-30, 30)",
                       "0.5", "(45 - 30) / 30", "(0.45 - 0.30) / 0.30"):
        check_filled(sandbox, "relative_increase", expression, True)
    for expression in ("0.5 + 1e-10", "Fraction(1, 2) + Fraction(1, 10**14)",
                       "15", "50", "0.15", "float('nan')", "float('inf')"):
        check_filled(sandbox, "relative_increase", expression, False)


def test_comparison_strings(sandbox):
    for expression in ('"<="', '"≤"', '" <= "', '" ≤ "'):
        check_filled(sandbox, "inequality_comparison", expression, True)
    for expression in ('">="', '"≥"', '"<"', '" < "', '"=<"', '"x <= -3"', 'True'):
        check_filled(sandbox, "inequality_comparison", expression, False)


@pytest.mark.parametrize("filename", (
    "01_arithmetic.py", "02_fractions.py", "03_rates_and_scale.py", "04_lines.py",
))
def test_labs_match_published_output(filename, tmp_path):
    readme = (COURSE / "labs/foundations/README.md").read_text()
    quoted = re.search(rf"<summary>{re.escape(filename)}: supplied-input output</summary>"
                       r"\s+```text\n(.*?)```", readme, re.S)
    assert quoted, filename
    result = run_python(COURSE / "labs/foundations" / filename, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == quoted.group(1)
    assert not result.stderr


def test_project_matches_worked_report(tmp_path):
    project = COURSE / "projects/01_measurement"
    report = (project / "REPORT.md").read_text()
    quoted = re.search(r"```json\n(.*?)```", report, re.S).group(1)
    result = run_python(project / "analyze.py", tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout == quoted
    assert json.loads(result.stdout)["pooled_records_per_second_exact"] == "7/2"
    assert not result.stderr
