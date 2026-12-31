#!/usr/bin/env python3
"""Run the numbered items of the "AWS from zero" Day 0 course, offline.

Every item is a standalone script in ``code/cloud/aws/items/``. The lesson
(tutorial/00_aws_from_zero.md) quotes each script byte for byte, and the
tests keep the two identical. Items that use boto3 run against moto, an
in-process fake of AWS, with dummy credentials and empty config files set
before boto3 is imported. Nothing here reads ~/.aws or contacts AWS.

Usage (from the repository root):
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --list
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item arn-parser
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --item all
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --check
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --estimate \
        work/day0/aws/prices.json work/day0/aws/usage.json --out work/day0/aws
    OMP_NUM_THREADS=4 .venv/bin/python code/cloud/aws/aws_steps.py --check-work work/day0/aws

Importing this module has no side effects.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ITEMS_DIR = HERE / "items"
EVIDENCE = ROOT / "runs" / "aws_from_zero_20261208"
REVIEW_EVIDENCE = EVIDENCE / "review_fix_20261208"

# (item name, script file, lesson section) in reading order.
ITEMS = [
    ("forgotten-resource", "s01_forgotten_resource.py", "1"),
    ("arn-parser", "s02_arn_parser.py", "2"),
    ("regions-and-zones", "s03_regions_and_zones.py", "2"),
    ("policy-read-aloud", "s04_policy_read_aloud.py", "3"),
    ("policy-evaluator", "s05_policy_evaluator.py", "3"),
    ("iam-users-groups-roles", "s06_iam_users_groups_roles.py", "3"),
    ("sts-assume-role", "s07_sts_assume_role.py", "3"),
    ("who-am-i", "s08_who_am_i.py", "4"),
    ("credential-precedence", "s24_credential_precedence.py", "4"),
    ("errors-and-retries", "s09_errors_and_retries.py", "4"),
    ("s3-walkthrough", "s10_s3_walkthrough.py", "5"),
    ("s3-protect-and-share", "s11_s3_protect_and_share.py", "5"),
    ("ec2-launch", "s12_ec2_launch.py", "6"),
    ("lambda-handler-local", "s13_lambda_handler_local.py", "6"),
    ("lambda-deploy-mock", "s14_lambda_deploy_mock.py", "6"),
    ("cidr-arithmetic", "s15_cidr_arithmetic.py", "7"),
    ("vpc-build", "s16_vpc_build.py", "7"),
    ("dynamodb", "s17_dynamodb.py", "8"),
    ("messaging", "s18_messaging.py", "8"),
    ("cloudwatch", "s19_cloudwatch.py", "9"),
    ("cloudtrail", "s20_cloudtrail.py", "9"),
    ("cost-estimator", "s21_cost_estimator.py", "10"),
    ("budget-alerts", "s22_budget_alerts.py", "10"),
    ("inventory-teardown", "s23_inventory_teardown.py", "14"),
]
NAMES = [name for name, _, _ in ITEMS]

# Values that differ from run to run: resource IDs and the like.
_ID = re.compile(r"\b(i|vpc|subnet|sg|igw|rtb|nat|eipalloc|ami|eni|acl|vpce|vol|r)-[0-9a-f]{8,17}\b")


def item_path(name: str) -> Path:
    for item, filename, _ in ITEMS:
        if item == name:
            return ITEMS_DIR / filename
    raise KeyError(f"unknown item {name!r}; try --list")


def normalise(text: str) -> str:
    """Replace run-specific identifiers so two runs can be compared."""
    text = _ID.sub(lambda m: f"{m.group(1)}-<id>", text)
    return re.sub(r"\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b", "<uuid>", text)


def transcript_path(name: str) -> Path:
    """Prefer a superseding run; keep the original evidence immutable."""
    revised = REVIEW_EVIDENCE / "items" / f"{name}.txt"
    return revised if revised.is_file() else EVIDENCE / "items" / f"{name}.txt"


def run_item(name: str, timeout: float = 120) -> str:
    """Run one item in a fresh Python process and return its stdout."""
    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"),
               PYTHONDONTWRITEBYTECODE="1")
    done = subprocess.run([sys.executable, str(item_path(name))], capture_output=True,
                          text=True, timeout=timeout, env=env, cwd=str(ITEMS_DIR))
    if done.returncode != 0:
        raise RuntimeError(f"item {name} failed:\n{done.stderr}")
    return done.stdout


# ---------------------------------------------------------------- cost model
HOURS_PER_MONTH = 730


def lambda_gb_seconds(requests: float, avg_seconds: float, memory_mb: float) -> float:
    """Duration is billed in GB-seconds: requests x seconds x memory in GB."""
    return requests * avg_seconds * (memory_mb / 1024)


def estimate(usage: dict, prices: dict) -> tuple[list, list]:
    """Return (lines, missing). Same rule as the lesson's cost-estimator item."""
    lines, missing = [], []
    for name, quantity in usage.items():
        price = prices.get(name, {}).get("usd_per_unit")
        if price is None:
            missing.append(name)
            continue
        billable = max(0.0, quantity - prices[name].get("free_units", 0))
        lines.append((name, quantity, billable, billable * price))
    return lines, missing


def sensitivity(usage: dict, prices: dict, factors=(0.5, 1.0, 1.5)) -> dict:
    """Total and largest line when every usage figure is scaled by each factor."""
    out = {}
    for factor in factors:
        lines, _ = estimate({k: v * factor for k, v in usage.items()}, prices)
        total = sum(line[3] for line in lines)
        top = max(lines, key=lambda line: line[3]) if lines else (None, 0, 0, 0.0)
        out[str(factor)] = {"total_usd": round(total, 4), "largest": top[0],
                            "largest_share": round(top[3] / total, 4) if total else 0.0}
    return out


def _refuse_runs(path: Path) -> None:
    resolved = path.resolve()
    runs = (ROOT / "runs").resolve()
    if resolved == runs or runs in resolved.parents:
        raise SystemExit(f"refusing to write under runs/ (author evidence): {path}")


def render_estimate(usage: dict, prices: dict) -> tuple[dict, str]:
    """Compute all saved evidence from the same inputs, without writing files."""
    lines, missing = estimate(usage, prices)
    result = {"lines": [{"item": n, "usage": q, "billable": b, "usd": round(c, 4)}
                        for n, q, b, c in lines],
              "missing": missing,
              "total_usd": round(sum(c for *_, c in lines), 4),
              "sensitivity": sensitivity(usage, prices)}
    rows = ["| item | usage | billable | USD |", "|---|---:|---:|---:|"]
    rows += [f"| {n} | {q:,.0f} | {b:,.0f} | {c:.2f} |"
             for n, q, b, c in sorted(lines, key=lambda line: -line[3])]
    rows.append(f"| **total (priced)** | | | **{result['total_usd']:.2f}** |")
    sens = "\n".join(f"- usage x{f}: total {v['total_usd']:.2f} USD, largest {v['largest']}"
                     f" ({100 * v['largest_share']:.0f}%)"
                     for f, v in result["sensitivity"].items())
    markdown = (
        "# Monthly estimate\n\n" + "\n".join(rows) + "\n\nNot priced: "
        + (", ".join(missing) or "none") + "\n\nSensitivity (all usage scaled):\n\n" + sens + "\n")
    return result, markdown


def write_estimate(prices_file: Path, usage_file: Path, out_dir: Path) -> Path:
    prices = json.loads(prices_file.read_text())
    usage = json.loads(usage_file.read_text())
    _refuse_runs(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "estimate.json"
    if target.exists():
        raise SystemExit(f"{target} exists; keep your earlier result and choose a new --out")
    result, markdown = render_estimate(usage, prices)
    target.write_text(json.dumps(result, indent=2) + "\n")
    (out_dir / "estimate.md").write_text(markdown)
    return target


def check_work(directory: Path) -> list[str]:
    """Return a list of problems with the reader's cost artefact (empty = done)."""
    problems = []
    need = ["prices.json", "usage.json", "estimate.json", "estimate.md"]
    for name in need:
        if not (directory / name).is_file():
            problems.append(f"missing {directory / name}")
    if problems:
        return problems
    raw = (directory / "prices.json").read_bytes()
    example = EVIDENCE / "example_prices.json"
    if example.is_file() and raw == example.read_bytes():
        problems.append("prices.json is a byte copy of the author's example: look the prices up yourself")
    prices = json.loads(raw)
    usage = json.loads((directory / "usage.json").read_text())
    priced = {k: v for k, v in prices.items() if v.get("usd_per_unit") is not None}
    if len(priced) < 3:
        problems.append("price at least three usage items")
    official = ("https://aws.amazon.com/", "https://docs.aws.amazon.com/", "https://calculator.aws/")
    for key, entry in priced.items():
        if not str(entry.get("source", "")).startswith(official):
            problems.append(f"{key}: source must be an official AWS pricing URL")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(entry.get("read", ""))):
            problems.append(f"{key}: add the date you read the price as read: YYYY-MM-DD")
    saved = json.loads((directory / "estimate.json").read_text())
    expected, markdown = render_estimate(usage, prices)
    if saved != expected:
        problems.append("estimate.json does not match prices.json and usage.json: rerun --estimate")
    if (directory / "estimate.md").read_text() != markdown:
        problems.append("estimate.md does not match prices.json and usage.json: rerun --estimate")
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="list the items in order")
    group.add_argument("--item", help="run one item by name, or 'all'")
    group.add_argument("--check", action="store_true",
                       help="rerun every item and compare with the saved transcripts")
    group.add_argument("--estimate", nargs=2, metavar=("PRICES", "USAGE"),
                       help="price a workload from your own price and usage JSON files")
    group.add_argument("--check-work", metavar="DIR", help="done-when check for the Build block")
    parser.add_argument("--out", help="output directory for --estimate")
    args = parser.parse_args(argv)

    if args.list:
        for name, filename, section in ITEMS:
            print(f"section {section:>2}  {name:<24} items/{filename}")
        return 0
    if args.item:
        names = NAMES if args.item == "all" else [args.item]
        for name in names:
            if len(names) > 1:
                print(f"=== {name}")
            print(run_item(name), end="")
        return 0
    if args.check:
        failures = 0
        for name in NAMES:
            saved = transcript_path(name)
            ok = saved.is_file() and normalise(run_item(name)) == normalise(saved.read_text())
            failures += not ok
            print(("PASS " if ok else "FAIL ") + name)
        print(f"{len(NAMES) - failures}/{len(NAMES)} items match their transcripts")
        return 1 if failures else 0
    if args.estimate:
        if not args.out:
            parser.error("--estimate needs --out DIR (for example work/day0/aws)")
        target = write_estimate(Path(args.estimate[0]), Path(args.estimate[1]), Path(args.out))
        print(f"wrote {target} and {target.with_suffix('.md')}")
        print(target.read_text(), end="")
        return 0
    problems = check_work(Path(args.check_work))
    for problem in problems:
        print("NOT DONE:", problem)
    if not problems:
        print("DONE: prices are sourced and dated, and the estimate recomputes")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
