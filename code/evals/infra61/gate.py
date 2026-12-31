"""Fail-closed paired binary eval gate; fixed-sample Hoeffding CIs."""

import argparse
import hashlib
import json
import math
from pathlib import Path


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def interval(values, alpha=0.05, width=1):
    if not values or not 0 < alpha < 1:
        raise ValueError("nonempty sample and 0 < alpha < 1 required")
    mean = sum(values) / len(values)
    radius = width * math.sqrt(math.log(2 / alpha) / (2 * len(values)))
    return mean, mean - radius, mean + radius


def validate(record):
    for key in ("suite_hash", "scorer_hash", "protocol_hash", "model", "rows"):
        if not record.get(key):
            raise ValueError(f"missing {key}")
    rows = record["rows"]
    ids = [r["id"] for r in rows]
    if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("unique nonempty string item IDs required")
    for row in rows:
        if type(row["score"]) not in (int, float) or row["score"] not in (0, 1):
            raise ValueError("binary score required; errors must be scored zero")
        if not row.get("item_hash"):
            raise ValueError("item_hash required")
    for key in ("elapsed_s", "tokens"):
        value = record[key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}")
    return {r["id"]: r for r in rows}


def gate(candidate, baseline, config):
    c, b = validate(candidate), validate(baseline)
    for key in ("suite_hash", "scorer_hash", "protocol_hash"):
        if candidate[key] != baseline[key]:
            raise ValueError(f"incompatible {key}")
    if c.keys() != b.keys():
        raise ValueError("item ID sets differ")
    if any(c[i]["item_hash"] != b[i]["item_hash"] for i in c):
        raise ValueError("item content differs")
    alpha = config["alpha"]
    if (
        not 0 < alpha < 1
        or not 0 <= config["floor"] <= 1
        or not 0 <= config["margin"] <= 1
    ):
        raise ValueError("invalid gate policy")
    # Two simultaneous intervals: union bound allocates alpha / 2 to each.
    scores = [c[i]["score"] for i in sorted(c)]
    diffs = [c[i]["score"] - b[i]["score"] for i in sorted(c)]
    absolute = interval(scores, alpha / 2, width=1)
    paired = interval(diffs, alpha / 2, width=2)
    budgets = (
        candidate["elapsed_s"] <= config["max_seconds"]
        and candidate["tokens"] <= config["max_tokens"]
    )
    passed = (
        absolute[1] >= config["floor"] and paired[1] >= -config["margin"] and budgets
    )
    return {
        "decision": "PASS" if passed else "FAIL",
        "n": len(c),
        "accuracy_ci": [absolute[0], max(0, absolute[1]), min(1, absolute[2])],
        "paired_ci": [paired[0], max(-1, paired[1]), min(1, paired[2])],
        "budget_ok": budgets,
        "policy": config,
        "policy_hash": digest(config),
        "candidate_hash": digest(candidate),
        "baseline_hash": digest(baseline),
        "method": "fixed-sample Hoeffding, alpha split across two intervals",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--ci", action="store_true", required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    try:
        result = gate(
            *(
                json.loads(p.read_text())
                for p in (args.candidate, args.baseline, args.config)
            )
        )
        status = 0 if result["decision"] == "PASS" else 1
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result, status = {"decision": "ERROR", "reason": str(exc)}, 2
    text = json.dumps(result, sort_keys=True, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    print(text)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
