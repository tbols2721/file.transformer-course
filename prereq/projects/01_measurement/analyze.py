"""Validate and summarize synthetic measurements using exact arithmetic.

Run from the course root:
    uv run --offline python projects/01_measurement/analyze.py
# Added 2026-12-09: The preceding command belongs to the author's copy.
# From prereq/: OMP_NUM_THREADS=4 ../.venv/bin/python -B projects/01_measurement/analyze.py
# From the repository root: OMP_NUM_THREADS=4 .venv/bin/python -B prereq/projects/01_measurement/analyze.py
An optional CSV path can replace the bundled practice data. No network or
external packages are used. The program rejects invalid data rather than
silently dropping records. See README.md for the schema and report meaning.
"""

import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import re

HEADER = ["run_id", "records", "elapsed_seconds", "correct"]
DECIMAL_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def read_runs(path):
    """Return validated rows. Time text is interpreted exactly as a decimal."""
    runs = []
    seen_ids = set()
    with Path(path).open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            if reader.fieldnames != HEADER:
                raise ValueError("CSV header must be: " + ",".join(HEADER))
            for row in reader:
                line = reader.line_num
                if set(row) != set(HEADER) or any(value is None for value in row.values()):
                    raise ValueError(f"line {line}: wrong number of fields")
                run_id = row["run_id"].strip()
                if not run_id or run_id in seen_ids:
                    raise ValueError(f"line {line}: run_id must be nonempty and unique")
                try:
                    records = int(row["records"])
                    correct = int(row["correct"])
                    time_text = row["elapsed_seconds"].strip()
                    if not DECIMAL_TEXT.fullmatch(time_text):
                        raise ValueError("elapsed_seconds must be decimal text")
                    elapsed = Fraction(time_text)
                except (ValueError, ZeroDivisionError) as error:
                    raise ValueError(f"line {line}: invalid numeric field: {error}") from error
                if records <= 0:
                    raise ValueError(f"line {line}: records must be positive")
                if not 0 <= correct <= records:
                    raise ValueError(f"line {line}: correct must be between 0 and records")
                if elapsed <= 0:
                    raise ValueError(f"line {line}: elapsed_seconds must be positive")
                runs.append({"run_id": run_id, "records": records,
                             "elapsed_seconds": elapsed, "correct": correct})
                seen_ids.add(run_id)
        except csv.Error as error:
            # A parsing error can precede DictReader's own line-number update.
            raise ValueError(f"line {reader.reader.line_num}: invalid CSV: {error}") from error
    if not runs:
        raise ValueError("CSV must contain at least one run")
    return runs


def summarize(runs):
    """Summarize rows from read_runs; fractional outputs stay exact internally."""
    count = len(runs)
    if count == 0:
        raise ValueError("Cannot summarize an empty collection")
    records = sum(run["records"] for run in runs)
    correct = sum(run["correct"] for run in runs)
    elapsed = sum((run["elapsed_seconds"] for run in runs), Fraction(0))
    pooled_accuracy = Fraction(correct, records)
    pooled_throughput = records / elapsed
    equal_run_accuracy = sum((Fraction(run["correct"], run["records"])
                              for run in runs), Fraction(0)) / count
    equal_run_throughput = sum((run["records"] / run["elapsed_seconds"]
                                for run in runs), Fraction(0)) / count
    return {
        "runs": count,
        "records": records,
        "correct": correct,
        "elapsed_seconds_exact": str(elapsed),
        "pooled_accuracy_exact": str(pooled_accuracy),
        "pooled_accuracy_percent_display": round(float(pooled_accuracy * 100), 6),
        "pooled_records_per_second_exact": str(pooled_throughput),
        "equal_run_accuracy_exact": str(equal_run_accuracy),
        "equal_run_records_per_second_exact": str(equal_run_throughput),
        "scope": "Synthetic practice runs; pooled time assumes sequential runs.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", nargs="?", type=Path,
                        default=Path(__file__).with_name("measurements.csv"))
    args = parser.parse_args()
    try:
        report = summarize(read_runs(args.csv_path))
    except (OSError, ValueError) as error:
        parser.exit(2, f"Invalid measurements: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
