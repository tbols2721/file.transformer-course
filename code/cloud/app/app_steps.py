#!/usr/bin/env python3
"""Run the numbered items of "Build and ship an AI application on AWS", offline.

Every item is a standalone script in ``code/cloud/app/items/``. The lesson
(tutorial/00_aws_applications_from_zero.md) quotes each script and its output,
and the tests keep them identical. Items that use boto3 run against moto (an
in-process fake of AWS) or botocore's Stubber, with dummy credentials and empty
config files set before boto3 is imported. Nothing here reads ~/.aws or
contacts AWS.

Usage (from the repository root):
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --list
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --item handler-plain
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --item all
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --check
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --experiment --out work/day0/aws_app
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/app/app_steps.py --check-work work/day0/aws_app

Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ITEMS_DIR = HERE / "items"
EVIDENCE = ROOT / "runs" / "aws_applications_from_zero_20261208"

# (item name, script file, lesson section) in reading order.
ITEMS = [
    ("request-path", "s01_request_path.py", "1"),
    ("handler-plain", "s02_handler_plain.py", "2"),
    ("package-and-configure", "s03_package_and_configure.py", "2"),
    ("api-event", "s04_api_event.py", "3"),
    ("dynamodb-design", "s05_dynamodb_design.py", "4"),
    ("s3-documents", "s06_s3_documents.py", "4"),
    ("retrieval", "s07_retrieval.py", "5"),
    ("model-call", "s08_model_call.py", "5"),
    ("ask-end-to-end", "s09_ask_end_to_end.py", "5"),
    ("execution-role", "s10_execution_role.py", "6"),
    ("caller-auth", "s11_caller_auth.py", "6"),
    ("queue-at-least-once", "s12_queue_at_least_once.py", "7"),
    ("worker-batch", "s13_worker_batch.py", "7"),
    ("terraform-parse", "s14_terraform_parse.py", "8"),
    ("terraform-rehearsal", "s15_terraform_rehearsal.py", "8"),
    ("pipeline-check", "s16_pipeline_check.py", "9"),
    ("logs-and-metrics", "s17_logs_and_metrics.py", "10"),
    ("cost-model", "s18_cost_model.py", "11"),
    ("capacity", "s19_capacity.py", "11"),
    ("review", "s20_review.py", "12"),
    ("teardown", "s21_teardown.py", "13"),
]
NAMES = [name for name, _, _ in ITEMS]
NEEDS_TERRAFORM = {"terraform-rehearsal"}
# Items that import boto3 (and so must be proved to open no socket).
BOTO_ITEMS = ["package-and-configure", "dynamodb-design", "s3-documents", "model-call", "ask-end-to-end",
              "queue-at-least-once", "worker-batch", "logs-and-metrics", "teardown"]

_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")


def item_path(name: str) -> Path:
    for item, filename, _ in ITEMS:
        if item == name:
            return ITEMS_DIR / filename
    raise KeyError(f"unknown item {name!r}; try --list")


def normalise(text: str) -> str:
    """Replace run-specific identifiers so two runs can be compared."""
    return _UUID.sub("<uuid>", text)


def run_item(name: str, timeout: float = 300) -> str:
    """Run one item in a fresh Python process and return its stdout."""
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"), PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, str(item_path(name))], capture_output=True, text=True,
                          timeout=timeout, env=env, cwd=str(ITEMS_DIR))
    if done.returncode != 0:
        raise RuntimeError(f"item {name} failed:\n{done.stderr}")
    return normalise(done.stdout)


REVIEW_EVIDENCE = EVIDENCE / "outside_review_20261208"


def transcript(name: str) -> Path:
    """Current transcripts supersede the original evidence, which stays unchanged."""
    version = "-v2" if name in {"retrieval", "package-and-configure"} else ""
    return REVIEW_EVIDENCE / "items" / f"{name}{version}.txt"


def can_run(name: str) -> bool:
    return name not in NEEDS_TERRAFORM or shutil.which("terraform") is not None


def check() -> int:
    """Run every item and compare it with the transcript recorded for the lesson."""
    bad = 0
    for name in NAMES:
        if not can_run(name):
            print(f"skip       {name} (terraform is not installed)")
            continue
        same = run_item(name) == transcript(name).read_text()
        bad += not same
        print(f"{'ok        ' if same else 'DIFFERENT '} {name}")
    print(f"{len(NAMES) - bad} of {len(NAMES)} items match the recorded transcripts")
    return 1 if bad else 0


# ------------------------------------------------------------ the experiment
def experiment_rows() -> list[dict]:
    sys.path.insert(0, str(HERE))
    import sim_queue
    return sim_queue.experiment()


def experiment_table(rows: list[dict]) -> str:
    lines = [f"{'p_crash':>8} {'consumer':<11}{'duplicate rate':>15}{'range across 5 seeds':>24}{'predicted':>10}"
             f"{'DLQ rate':>10}{'predicted':>10}"]
    for r in rows:
        lines.append(f"{r['p_crash']:>8} {r['consumer']:<11}{r['dup_mean']:>15.4f}"
                     f"{f'{r['dup_min']:.4f} to {r['dup_max']:.4f}':>24}{r['predicted_dup']:>10.4f}"
                     f"{r['dlq_mean']:>10.5f}{r['predicted_dlq']:>10.5f}")
    return "\n".join(lines)


def _refuse_runs(path: Path) -> None:
    resolved, runs = path.resolve(), (ROOT / "runs").resolve()
    if resolved == runs or runs in resolved.parents:
        raise SystemExit(f"refusing to write under runs/ (author evidence): {path}")


def write_experiment(out_dir: Path) -> Path:
    _refuse_runs(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "queue_experiment.json"
    if target.exists():
        raise SystemExit(f"{target} exists; keep your earlier result and choose a new --out")
    rows = experiment_rows()
    target.write_text(json.dumps({"metric": "duplicate rate", "seeds": 5, "rows": rows}, indent=1) + "\n")
    return target


REQUIRED_WORK = ["prediction.md", "queue_experiment.json", "design.md", "lab_note.md"]


def check_work(folder: Path) -> int:
    """Check the reader's Build folder: the files exist and the lab note has every field."""
    missing = [name for name in REQUIRED_WORK if not (folder / name).is_file()]
    for name in REQUIRED_WORK:
        print(f"{'MISSING' if name in missing else 'found  '} {folder / name}")
    note = (folder / "lab_note.md").read_text() if "lab_note.md" not in missing else ""
    fields = [f for f in ("Date", "Question", "Prediction", "Result", "Surprise", "Next") if f"{f}:" not in note]
    if fields:
        print("lab_note.md lacks the fields:", ", ".join(fields))
    ok = not missing and not fields
    print("work folder complete" if ok else "work folder NOT complete")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="list the items")
    parser.add_argument("--item", help="run one item by name, or 'all'")
    parser.add_argument("--check", action="store_true", help="run every item and compare with the recorded transcripts")
    parser.add_argument("--experiment", action="store_true", help="print the queue experiment's table")
    parser.add_argument("--out", type=Path, help="with --experiment: also write queue_experiment.json there")
    parser.add_argument("--check-work", type=Path, metavar="FOLDER", help="check your Build folder")
    args = parser.parse_args(argv)
    if args.list:
        for name, filename, section in ITEMS:
            print(f"{name:<24} section {section:<3} items/{filename}")
        return 0
    if args.item:
        for name in (NAMES if args.item == "all" else [args.item]):
            if args.item == "all":
                print(f"===== {name} =====")
            if not can_run(name):
                print("skipped: terraform is not installed")
                continue
            print(run_item(name), end="")
        return 0
    if args.check:
        return check()
    if args.experiment:
        print(experiment_table(experiment_rows()))
        if args.out:
            print("wrote", write_experiment(args.out))
        return 0
    if args.check_work:
        return check_work(args.check_work)
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
