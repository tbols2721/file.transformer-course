"""Export Chapter 58 per-item reports into the Chapter 61 gate record format.

Read-only on the Chapter 58 evidence (runs/58/<label>/<task>/report.json). Writes one
gate record per model to --out (default work/chapters/ch61/ch58/), never under runs/58
or runs/research/reference. Run from the repository root:

  .venv/bin/python code/evals/export_ch58.py --task arithmetic

Identity policy (Chapter 61 section 61.2):
  suite_hash    = sha256 of the frozen task file, as recorded by the harness
  scorer_hash   = digest of (scorers.py sha256, scorer name, task version)
  protocol_hash = digest of (generation params, batch size, task file sha256)
  item_hash     = the harness's per-item sha256
Harness source hashes are kept in `provenance`, not in the protocol hash: the two
reference runs used harness revisions that differ only in how a cached snapshot is
located (runs/58/source_versions/), which cannot change a generated token. A real
difference in prompt, decoding or batching changes protocol_hash and the gate refuses
the comparison. Errors stay in the denominator as score 0; aggregate-only files are
rejected because they cannot be paired.
"""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def export(report):
    if not isinstance(report.get("rows"), list) or not report["rows"]:
        raise ValueError("per-item rows required; an aggregate cannot be paired")
    task, params = report["task"], report["params"]
    rows = []
    for row in report["rows"]:
        if row["score"] not in (0, 1, 0.0, 1.0):
            raise ValueError(f"{row['id']}: binary score required")
        score = 0 if row.get("error") else int(row["score"])
        rows.append({"id": row["id"], "item_hash": row["item_sha256"], "score": score})
    completion_tokens = sum((r.get("response") or {}).get("tokens", 0) for r in report["rows"])
    return {
        "suite_hash": task["sha256"],
        "scorer_hash": digest(
            {"scorers.py": report["code_sha256"]["scorers.py"], "scorer": task["scorer"], "version": task["version"]}
        ),
        "protocol_hash": digest(
            {"params": params, "batch_size": report["batch_size"], "task_sha256": task["sha256"]}
        ),
        "model": report["model"]["model"],
        "elapsed_s": report["seconds"],
        "tokens": completion_tokens,
        "rows": rows,
        "provenance": {
            "source": None,
            "snapshot": report["model"].get("snapshot"),
            "device": report["model"].get("device"),
            "dtype": report["model"].get("dtype"),
            "harness_sha256": report["code_sha256"].get("harness.py"),
            "tokens_counted": "completion tokens only; Chapter 58 reports do not record prompt tokens",
            "reported_accuracy": report["accuracy"],
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default="arithmetic", choices=["arithmetic", "instructions", "papers"])
    ap.add_argument("--labels", nargs="+", default=["qwen25", "qwen3"])
    ap.add_argument("--source", type=Path, default=ROOT / "runs/58", help="Chapter 58 run directory (read only)")
    ap.add_argument("--out", type=Path, default=ROOT / "work/chapters/ch61/ch58")
    a = ap.parse_args()
    out = a.out.resolve()
    for protected in ("runs",):
        if out.is_relative_to(ROOT / protected):
            ap.error(f"--out must not be under {protected} (author evidence); use work/chapters/ch61/...")
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for label in a.labels:
        source = a.source / label / a.task / "report.json"
        record = export(json.loads(source.read_text()))
        record["provenance"]["source"] = str(source.resolve().relative_to(ROOT)) if source.resolve().is_relative_to(ROOT) else str(source)
        path = out / f"{label}-{a.task}.json"
        path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        summary[label] = {
            "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
            "n": len(record["rows"]),
            "successes": sum(r["score"] for r in record["rows"]),
            "protocol_hash": record["protocol_hash"][:12],
            "harness_sha256": record["provenance"]["harness_sha256"][:12],
        }
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
